package app

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"net/http"
	"net/url"
	"os/exec"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode"

	"github.com/Lore-Hex/AllRouter/internal/brand"
	"github.com/Lore-Hex/AllRouter/internal/config"
)

const (
	doctorTotalTimeout  = 8 * time.Second
	doctorCheckTimeout  = 3 * time.Second
	doctorToolTimeout   = 2 * time.Second
	maxDoctorCloudBytes = 64 << 10
	maxDoctorErrChars   = 300
)

type checkStatus string

const (
	statusOK   checkStatus = "ok"
	statusWarn checkStatus = "warn"
	statusFail checkStatus = "FAIL"
)

type doctorCheck struct {
	Name    string      `json:"name"`
	Status  checkStatus `json:"status"`
	Message string      `json:"message"`
	Fix     string      `json:"fix,omitempty"`
}

func ok(name, msg string) doctorCheck { return doctorCheck{Name: name, Status: statusOK, Message: msg} }
func warn(name, msg, fix string) doctorCheck {
	return doctorCheck{Name: name, Status: statusWarn, Message: msg, Fix: fix}
}
func fail(name, msg, fix string) doctorCheck {
	return doctorCheck{Name: name, Status: statusFail, Message: msg, Fix: fix}
}

type doctorReport struct {
	Brand  string        `json:"brand"`
	OK     bool          `json:"ok"`
	Checks []doctorCheck `json:"checks"`
}

func runDoctor(args []string, version string, deps runtimeDeps) error {
	var asJSON bool
	cfg, _, done, err := parseCommandConfig(args, version, deps, config.ParseOptions{
		Command:             "doctor",
		Extra:               func(fs *flag.FlagSet) { fs.BoolVar(&asJSON, "json", false, "print checks as JSON") },
		UsageLine:           fmt.Sprintf("%s doctor [flags]", brand.Active().Slug),
		AllowInsecureListen: true,
	})
	if done || err != nil {
		return err
	}

	ctx, cancel := context.WithTimeout(context.Background(), doctorTotalTimeout)
	defer cancel()
	secrets := []string{cfg.TRAPIKey, cfg.Token}

	var (
		localChecks                           []doctorCheck
		discovered                            []discoveredModel
		reachableLoc                          int
		cloudCheck, proxyCheck, claude, codex doctorCheck
		wg                                    sync.WaitGroup
	)
	wg.Go(func() { localChecks, discovered, reachableLoc = doctorCheckLocals(ctx, cfg, deps, secrets) })
	wg.Go(func() { cloudCheck = doctorCheckCloud(ctx, cfg, deps, secrets) })
	wg.Go(func() { proxyCheck = doctorCheckProxy(ctx, cfg, deps) })
	wg.Go(func() { claude = doctorCheckTool(ctx, toolClaude, deps, secrets) })
	wg.Go(func() { codex = doctorCheckTool(ctx, toolCodex, deps, secrets) })
	wg.Wait()

	if !cfg.HasTrustedRouter() && reachableLoc == 0 {
		cloudCheck = fail("cloud", "TRUSTEDROUTER_API_KEY is not set and no local server is reachable", "export TRUSTEDROUTER_API_KEY=<key> or start a local model server")
	}

	checks := make([]doctorCheck, 0, len(localChecks)+7)
	checks = append(checks, localChecks...)
	if reachableLoc > 0 {
		checks = append(checks, doctorCheckModelsAndContext(discovered, cfg.HasTrustedRouter() && cfg.Cloud != config.CloudOff)...)
	}
	checks = append(checks, cloudCheck, proxyCheck, doctorCheckNetwork(cfg), claude, codex)

	allOK := !slices.ContainsFunc(checks, func(c doctorCheck) bool { return c.Status == statusFail })
	if asJSON {
		enc := json.NewEncoder(deps.stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(doctorReport{Brand: brand.Active().Slug, OK: allOK, Checks: checks}); err != nil {
			return err
		}
	} else {
		for _, c := range checks {
			if c.Fix != "" {
				fmt.Fprintf(deps.stdout, "%-5s %s: %s — fix: %s\n", c.Status, c.Name, c.Message, c.Fix)
			} else {
				fmt.Fprintf(deps.stdout, "%-5s %s: %s\n", c.Status, c.Name, c.Message)
			}
		}
	}
	if !allOK {
		return &exitError{code: 1}
	}
	return nil
}

func doctorCheckLocals(ctx context.Context, cfg config.Config, deps runtimeDeps, secrets []string) ([]doctorCheck, []discoveredModel, int) {
	servers, discovered := discoverLocalServers(ctx, &cfg, doctorCheckTimeout, true, deps)
	if len(servers) == 0 {
		switch {
		case cfg.NoAutodetect && cfg.HasTrustedRouter():
			return []doctorCheck{ok("local", "disabled (-no-autodetect; using cloud)")}, nil, 0
		case cfg.NoAutodetect:
			return []doctorCheck{fail("local", "disabled (-no-autodetect) and TRUSTEDROUTER_API_KEY is unset", "remove -no-autodetect, pass -local-url http://127.0.0.1:11434, or export TRUSTEDROUTER_API_KEY=<key>")}, nil, 0
		case cfg.HasTrustedRouter():
			return []doctorCheck{warn("local", "no local server found (will use cloud)", "start Ollama (ollama serve), LM Studio, llama.cpp, or vLLM, or pass -local-url")}, nil, 0
		default:
			return []doctorCheck{fail("local", "no local server found and TRUSTEDROUTER_API_KEY is unset", "start Ollama (ollama serve) or export TRUSTEDROUTER_API_KEY=<key>")}, nil, 0
		}
	}

	checks := make([]doctorCheck, 0, len(servers))
	reachable := 0
	for _, srv := range servers {
		name, address := fmt.Sprintf("local (%s)", srv.Flavor), config.DisplayURL(srv.URL)
		if !srv.ModelCountKnown {
			msg := fmt.Sprintf("%s unreachable (%s)", address, cleanError(srv.probeErr, secrets...))
			checks = append(checks, fail(name, msg, localStartFix(srv.Flavor, address)))
			continue
		}
		reachable++
		checks = append(checks, ok(name, fmt.Sprintf("%s reachable (%d models)", address, srv.ModelCount)))
	}
	return checks, discovered, reachable
}

func doctorCheckModelsAndContext(discovered []discoveredModel, hasCloud bool) []doctorCheck {
	usable, noTools, embeddings := partitionChatModels(discovered)
	if len(usable) == 0 {
		msg := "no chat models found"
		if len(noTools) > 0 {
			msg = fmt.Sprintf("no tool-capable chat models found (cannot use tools: %s)", formatDoctorModels(noTools))
		} else if embeddings > 0 {
			msg = fmt.Sprintf("no chat models found (%d embedding models skipped)", embeddings)
		}
		check := fail("models", msg, "load a chat model that supports tool calls (for Ollama: ollama pull qwen3:8b)")
		if hasCloud {
			check.Status = statusWarn
		}
		return []doctorCheck{check}
	}

	msg := formatDoctorModels(usable)
	if len(noTools) > 0 {
		msg += "; cannot use tools: " + formatDoctorModels(noTools)
	}
	return []doctorCheck{ok("models", msg), doctorCheckContext(usable)}
}

func doctorCheckContext(usable []discoveredModel) doctorCheck {
	var okList, smallList []discoveredModel
	for _, item := range usable {
		if item.Model.ContextWindow >= minRecommendedContext {
			okList = append(okList, item)
		} else if item.Model.ContextWindow > 0 || (item.Model.MaxContextWindow > 0 && item.Model.MaxContextWindow < minRecommendedContext) {
			smallList = append(smallList, item)
		}
	}
	if len(smallList) > 0 {
		first := smallList[0]
		detail := fmt.Sprintf("%s has %d token context (< 32k)", first.Model.Name, first.Model.ContextWindow)
		if first.Model.ContextWindow == 0 {
			detail = fmt.Sprintf("%s supports at most %d tokens (< 32k)", first.Model.Name, first.Model.MaxContextWindow)
		}
		if len(smallList) > 1 {
			detail += fmt.Sprintf(" (+%d more)", len(smallList)-1)
		}
		return warn("context", detail, contextRaiseHint(first.ServerKind, first.Model.Name, first.Model.MaxContextWindow))
	}
	if len(okList) > 0 {
		first := okList[0]
		if len(okList) > 1 {
			return ok("context", fmt.Sprintf("%d models have >= 32k context (e.g. %s: %d)", len(okList), first.Model.Name, first.Model.ContextWindow))
		}
		return ok("context", fmt.Sprintf("%s has %d token context (>= 32k)", first.Model.Name, first.Model.ContextWindow))
	}
	first := usable[0]
	msg := fmt.Sprintf("active context unknown for %s", first.Model.Name)
	if isOllamaFlavor(first.ServerKind) {
		msg += " (not loaded; Ollama default may be under 32k)"
	}
	return warn("context", msg, contextRaiseHint(first.ServerKind, first.Model.Name, first.Model.MaxContextWindow))
}

func formatDoctorModels(models []discoveredModel) string {
	const shown = 5
	parts := make([]string, 0, shown+1)
	for i, item := range models {
		if i == shown {
			parts = append(parts, fmt.Sprintf("and %d more", len(models)-shown))
			break
		}
		ctxStr := "context unknown"
		if item.Model.ContextWindow > 0 {
			ctxStr = fmt.Sprintf("context %d", item.Model.ContextWindow)
		} else if item.Model.MaxContextWindow > 0 {
			ctxStr = fmt.Sprintf("context unknown/max %d", item.Model.MaxContextWindow)
		}
		parts = append(parts, fmt.Sprintf("%s (%s, tools %s)", item.Model.Name, ctxStr, item.Model.Tools))
	}
	return strings.Join(parts, ", ")
}

func doctorCheckCloud(ctx context.Context, cfg config.Config, deps runtimeDeps, secrets []string) doctorCheck {
	if cfg.Cloud == config.CloudOff {
		if cfg.HasTrustedRouter() {
			return ok("cloud", "disabled (-cloud=off; TRUSTEDROUTER_API_KEY is set)")
		}
		return ok("cloud", "disabled (-cloud=off)")
	}
	if !cfg.HasTrustedRouter() {
		return warn("cloud", "TRUSTEDROUTER_API_KEY not set (local-only mode)", "export TRUSTEDROUTER_API_KEY=<key> to enable cloud burst")
	}
	if cfg.VerifyCloud == config.VerifyCloudAlways {
		return ok("cloud", "key not checked: with -verify-cloud=always it is only sent over a verified connection")
	}

	baseURL := strings.TrimRight(strings.TrimSpace(cfg.TRBaseURL), "/")
	parsed, err := url.Parse(baseURL)
	if err != nil || parsed.Scheme == "" || parsed.Host == "" {
		return fail("cloud", fmt.Sprintf("invalid -tr-base-url %q", config.DisplayURL(cfg.TRBaseURL)), "set -tr-base-url to a valid https://.../v1 URL")
	}
	host := parsed.Host

	status, _, body, err := httpGET(ctx, deps.httpClient, baseURL+"/key", strings.TrimSpace(cfg.TRAPIKey), doctorCheckTimeout, maxDoctorCloudBytes)
	if err != nil {
		return fail("cloud", fmt.Sprintf("cannot reach %s (%s)", host, cleanError(err, secrets...)), "check network access or -tr-base-url")
	}
	serverMsg := cleanErrorText(extractCloudErrorMessage(body), secrets...)
	statusText := strings.TrimSpace(fmt.Sprintf("%d %s", status, http.StatusText(status)))

	switch {
	case status == http.StatusOK:
		return ok("cloud", fmt.Sprintf("TrustedRouter key accepted by %s", host))
	case status >= 300 && status < 400:
		return fail("cloud", fmt.Sprintf("%s redirected (%s); wrong -tr-base-url", host, statusText), "set -tr-base-url to the final https://.../v1 URL")
	case status == http.StatusNotFound:
		return warn("cloud", fmt.Sprintf("TrustedRouter key cannot be checked here (%s returned 404 for /key)", host), "verify TRUSTEDROUTER_API_KEY with your provider or use the default -tr-base-url")
	case status == http.StatusUnauthorized || status == http.StatusForbidden:
		if serverMsg == "" {
			serverMsg = "(" + statusText + ")"
		}
		return fail("cloud", fmt.Sprintf("TrustedRouter key rejected by %s: %s", host, serverMsg), "check TRUSTEDROUTER_API_KEY or pass -tr-api-key")
	default:
		msg := fmt.Sprintf("%s returned %s", host, statusText)
		if serverMsg != "" {
			msg += ": " + serverMsg
		}
		return fail("cloud", msg, "check -tr-base-url or try again later")
	}
}

func doctorCheckProxy(ctx context.Context, cfg config.Config, deps runtimeDeps) doctorCheck {
	product := brand.Active()
	probed := probeProxy(ctx, cfg.Listen, cfg.Token, deps, true)
	switch probed.Status {
	case proxyRunning:
		return ok("proxy", fmt.Sprintf("%s running at %s", product.Name, probed.RootURL))
	case proxyNeedsToken:
		return warn("proxy", fmt.Sprintf("%s running at %s, but requires a token", product.Name, probed.RootURL), fmt.Sprintf("export %s=<token> or pass -token", brand.Env("ALLROUTER_TOKEN")))
	case proxyPortTaken:
		return fail("proxy", fmt.Sprintf("port %s is in use by another program", cfg.Listen), fmt.Sprintf("stop the other program or pass -listen 127.0.0.1:8384 (or %s)", brand.Env("ALLROUTER_LISTEN")))
	default:
		return ok("proxy", fmt.Sprintf("not running at %s (port free; %s claude/codex starts one automatically)", cfg.Listen, product.Slug))
	}
}

func doctorCheckNetwork(cfg config.Config) doctorCheck {
	if config.IsLoopback(cfg.Listen) {
		return ok("network", fmt.Sprintf("%s accepts connections only from this computer", cfg.Listen))
	}
	if strings.TrimSpace(cfg.Token) != "" {
		return ok("network", fmt.Sprintf("%s is exposed to the network with a token", cfg.Listen))
	}
	return fail("network", fmt.Sprintf("-listen %s is exposed to the network without a token", cfg.Listen), fmt.Sprintf("set %s (or -token) or pass -listen %s", brand.Env("ALLROUTER_TOKEN"), config.DefaultListen))
}

func doctorCheckTool(ctx context.Context, tool toolSpec, deps runtimeDeps, secrets []string) doctorCheck {
	path, err := deps.lookPath(tool.name)
	if err != nil {
		return warn(tool.name, "not found on PATH", "install from "+tool.installPage)
	}
	cmdCtx, cancel := context.WithTimeout(ctx, doctorToolTimeout)
	defer cancel()
	out, err := deps.commandOutput(cmdCtx, path, buildChildEnv(deps.environ(), nil), "--version")
	if err != nil {
		return warn(tool.name, fmt.Sprintf("found at %s, but --version failed (%s)", path, cleanErrorText(err.Error(), secrets...)), "reinstall from "+tool.installPage)
	}
	firstLine, _, _ := strings.Cut(strings.TrimSpace(string(out)), "\n")
	ver := cleanErrorText(firstLine, secrets...)
	if ver == "" {
		ver = "version unknown"
	}
	return ok(tool.name, fmt.Sprintf("%s (%s)", ver, path))
}

func defaultCommandOutput(ctx context.Context, path string, env []string, args ...string) ([]byte, error) {
	cmd := exec.CommandContext(ctx, path, args...)
	cmd.Env = env
	var buf bytes.Buffer
	w := &cappedWriter{w: &buf, limit: 16 << 10}
	cmd.Stdout, cmd.Stderr = w, w
	err := cmd.Run()
	return buf.Bytes(), err
}

func extractCloudErrorMessage(body []byte) string {
	var obj struct{ Error any }
	if json.Unmarshal(body, &obj) != nil {
		return ""
	}
	switch e := obj.Error.(type) {
	case string:
		return e
	case map[string]any:
		msg, _ := e["message"].(string)
		return msg
	}
	return ""
}

// cleanError strips any userinfo from a *url.Error before cleaning the text.
func cleanError(err error, secrets ...string) string {
	msg := err.Error()
	if ue, ok := errors.AsType[*url.Error](err); ok {
		msg = fmt.Sprintf("%s %q: %s", ue.Op, config.DisplayURL(ue.URL), ue.Err)
	}
	return cleanErrorText(msg, secrets...)
}

// cleanErrorText reduces external error text to a single control-free line,
// redacts any configured secrets, and caps its length at maxDoctorErrChars.
func cleanErrorText(s string, secrets ...string) string {
	s = strings.Map(func(r rune) rune {
		if unicode.IsSpace(r) {
			return ' '
		}
		if unicode.IsControl(r) {
			return -1
		}
		return r
	}, s)
	s = strings.Join(strings.Fields(s), " ")
	for _, secret := range secrets {
		if secret = strings.TrimSpace(secret); secret != "" {
			s = strings.ReplaceAll(s, secret, "[redacted]")
		}
	}
	if runes := []rune(s); len(runes) > maxDoctorErrChars {
		return string(runes[:maxDoctorErrChars-3]) + "..."
	}
	return s
}

func localStartFix(flavor, rawURL string) string {
	hints := map[string]string{
		"ollama":    "Ollama (ollama serve)",
		"llama.cpp": "llama-server", "llamacpp": "llama-server",
		"lm studio": "the LM Studio local server", "lmstudio": "the LM Studio local server",
		"vllm": "vLLM",
	}
	if target, ok := hints[strings.ToLower(strings.TrimSpace(flavor))]; ok {
		return "start " + target + " or update -local-url"
	}
	return fmt.Sprintf("start the server at %s or update -local-url", rawURL)
}
