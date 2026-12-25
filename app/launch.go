package app

import (
	"bufio"
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"net/url"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall"

	"github.com/Lore-Hex/AllRouter/internal/autodetect"
	"github.com/Lore-Hex/AllRouter/internal/brand"
	"github.com/Lore-Hex/AllRouter/internal/config"
	"github.com/Lore-Hex/AllRouter/internal/localinfo"
	"github.com/Lore-Hex/AllRouter/internal/policy"
	"github.com/Lore-Hex/AllRouter/internal/proxy"
)

const minRecommendedContext = 32768

type toolSpec struct{ name, installPage, logFile string }

var (
	toolClaude = toolSpec{"claude", "https://code.claude.com/docs/en/setup", config.ClaudeLogFile}
	toolCodex  = toolSpec{"codex", "https://developers.openai.com/codex/cli", config.CodexLogFile}
)

// toolInvocation describes one child tool process to execute.
type toolInvocation struct {
	Path   string
	Args   []string
	Env    []string
	Stdin  io.Reader
	Stdout io.Writer
	Stderr io.Writer
}

type discoveredModel struct {
	Model      localinfo.Model
	ServerURL  string
	ServerKind string
}

type modelChoice struct {
	// ToolModel is the model id passed to claude/codex (keeps "local/" when the user typed it).
	ToolModel string
	discoveredModel
	CloudOnly bool
}

// defaultRunTool starts the child with the terminal attached and keeps Ctrl-C
// for the tool rather than terminating the wrapper.
func defaultRunTool(inv toolInvocation) (int, error) {
	cmd := exec.Command(inv.Path, inv.Args...)
	cmd.Env, cmd.Stdin, cmd.Stdout, cmd.Stderr = inv.Env, inv.Stdin, inv.Stdout, inv.Stderr

	// Use signal.Notify rather than signal.Ignore so the child inherits default
	// signal handling while this parent waits for the tool to exit and cleans up.
	// stopSignals leaves SIGHUP alone when already ignored (for example under nohup).
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, stopSignals()...)
	defer signal.Stop(sigCh)

	if err := cmd.Start(); err != nil {
		return 1, err
	}
	done := make(chan struct{})
	go func() {
		for {
			select {
			case sig := <-sigCh:
				if sig != os.Interrupt {
					_ = cmd.Process.Signal(sig)
				}
			case <-done:
				return
			}
		}
	}()

	err := cmd.Wait()
	close(done)
	if exitErr, ok := errors.AsType[*exec.ExitError](err); ok {
		if code := exitErr.ExitCode(); code >= 0 {
			return code, nil
		}
		if ws, ok := exitErr.Sys().(syscall.WaitStatus); ok && ws.Signaled() {
			return 128 + int(ws.Signal()), nil
		}
		return 1, nil
	}
	if err != nil {
		return 1, err
	}
	return 0, nil
}

func runLaunch(tool toolSpec, args []string, version string, deps runtimeDeps) error {
	var flagModel string
	cfg, toolArgs, done, err := parseCommandConfig(args, version, deps, config.ParseOptions{
		Command:   tool.name,
		Extra:     func(fs *flag.FlagSet) { fs.StringVar(&flagModel, "model", "", "model name to use") },
		UsageLine: fmt.Sprintf("%s %s [flags] [-- arguments for %s]", brand.Active().Slug, tool.name, tool.name),
	})
	if done || err != nil {
		return err
	}
	if err := cfg.CleanCloudURLs(); err != nil { // also when another copy answers
		return err
	}

	toolPath, err := deps.lookPath(tool.name)
	if err != nil {
		return fmt.Errorf("%s is not on PATH; install it from %s", tool.name, tool.installPage)
	}

	ctx := context.Background()
	probed := probeProxy(ctx, cfg.Listen, cfg.Token, deps, false)
	if probed.Status == proxyNeedsToken {
		return fmt.Errorf("%s is already running at %s and requires a token: set %s or pass -token",
			brand.Active().Name, probed.RootURL, brand.Env("ALLROUTER_TOKEN"))
	}
	reusing := probed.Status == proxyRunning
	settingsDiffer := cfg.HasRoutingSettings() && (probed.SettingsHash == "" || probed.SettingsHash != cfg.SettingsHash())
	key := cfg.CloudKeyFingerprint()
	keysDiffer := key != "" && probed.CloudKey != "" && probed.CloudKey != key
	if reusing && (settingsDiffer || keysDiffer) {
		reusing = false
		fmt.Fprintf(deps.stderr, "%s: starting a separate %s for this session: its settings differ from the one at %s\n",
			brand.Active().Slug, brand.Active().Name, probed.RootURL)
	}

	localCfg := cfg
	if reusing && len(probed.LocalServers) > 0 {
		localCfg.LocalURL = strings.Join(restoreLocalCredentials(probed.LocalServers, cfg.LocalURLs()), ",")
	}
	locals, discovered := discoverLocalServers(ctx, &localCfg, autodetect.DefaultProbeTimeout, true, deps)
	if reusing && !probed.Local && len(probed.LocalServers) == 0 && len(locals) > 0 {
		reusing = false
	}
	if !reusing {
		cfg.LocalURL = localCfg.LocalURL
		cfg.LocalURLAutodetected = localCfg.LocalURLAutodetected
	}
	hasCloud := cfg.HasTrustedRouter() && cfg.Cloud != config.CloudOff
	if reusing {
		hasCloud = probed.TrustedRouter && probed.CloudMode != string(config.CloudOff)
	} else if err := config.ValidateRuntime(cfg); err != nil {
		return err
	}

	choice, err := selectModel(tool, flagModel, cfg, len(locals) > 0 || (reusing && probed.Local), hasCloud, discovered, deps)
	if err != nil {
		return err
	}
	// The user picked a model on their own server; without an alias, its Claude
	// name alone would send the prompts to the cloud.
	if tool.name == "claude" && choice.Model.Name != "" && proxy.IsCloudClaudeModel(choice.ToolModel) {
		if _, aliased, _ := policy.ResolveModel(choice.ToolModel, policy.Options{Aliases: cfg.Aliases}); !aliased {
			choice.ToolModel = "local/" + choice.ToolModel
		}
	}

	// Ollama's effective default window depends on the host and OLLAMA_CONTEXT_LENGTH;
	// loading the chosen model once lets /api/ps report the real value.
	if !choice.CloudOnly && choice.Model.Name != "" && isOllamaFlavor(choice.ServerKind) && choice.Model.ContextWindow == 0 {
		if ctxLen, loadErr := localinfo.LoadOllamaContext(ctx, choice.ServerURL, choice.Model.Name, deps.httpClient); loadErr == nil && ctxLen > 0 {
			choice.Model.ContextWindow = smallestKnownContext(ctxLen, choice.Model.MaxContextWindow)
		}
	}

	proxyRootURL, proxyToken, beforeSavings := probed.RootURL, cfg.Token, probed.Savings
	var (
		embedded       *startedProxy
		logPath        string
		restoreLogs    = func() {}
		failedRequests atomic.Int64
	)
	if !reusing {
		var raw [24]byte
		if _, err := io.ReadFull(deps.randReader, raw[:]); err != nil {
			return fmt.Errorf("generate run token: %w", err)
		}
		proxyToken = hex.EncodeToString(raw[:])
		cfg.Listen, cfg.Token = "127.0.0.1:0", proxyToken

		logPath, restoreLogs = openProxyLog(cfg.StateFile, tool.logFile)
		defer restoreLogs()
		embedded, err = startProxyServer(cfg, deps, &failedRequests)
		if err != nil {
			return err
		}
		defer embedded.stop()
		embedded.handler.SeedLocalModels(startupModels(locals))
		proxyRootURL = "http://" + embedded.addr
		beforeSavings = embedded.handler.SavingsTotals()
	} else if proxyToken == "" {
		proxyToken = brand.Active().Slug + "-local"
	}

	if last := stripLocalPrefix(choice.ToolModel); last != "" {
		_ = saveLastModel(cfg.StateFile, tool.name, last)
	}
	printLaunchSummary(deps.stderr, tool, cfg, reusing, proxyRootURL, locals, choice, hasCloud, userSetContextWindow(tool, toolArgs, deps.lookupEnv))

	inv, cleanupTool, err := buildToolInvocation(tool, toolPath, toolArgs, proxyRootURL, proxyToken, choice, deps)
	if err != nil {
		return err
	}
	defer cleanupTool()
	exitCode, runErr := deps.runTool(inv)
	cleanupTool()

	afterSavings := beforeSavings
	if reusing {
		var snap runningProxyInfo
		if probeProxyStats(ctx, proxyRootURL, cfg.Token, deps.httpClient, &snap) == proxyRunning {
			afterSavings = snap.Savings
		}
	} else {
		afterSavings = embedded.handler.SavingsTotals()
		_ = embedded.stop()
		restoreLogs()
	}

	printRunSavings(deps.stderr, beforeSavings, afterSavings)
	if logPath != "" {
		if failed := failedRequests.Load(); failed > 0 {
			fmt.Fprintf(deps.stderr, "%s: %d failed request(s); proxy log: %s\n", brand.Active().Slug, failed, logPath)
		} else if runErr != nil || exitCode != 0 {
			fmt.Fprintf(deps.stderr, "%s: proxy log: %s\n", brand.Active().Slug, logPath)
		}
	}

	if runErr == nil && exitCode != 0 {
		return &exitError{code: exitCode}
	}
	return runErr
}

// restoreLocalCredentials matches credential-stripped addresses from a running
// proxy's /stats back to this process's configured URLs so model discovery can
// authenticate to those servers.
func restoreLocalCredentials(probed, configured []string) []string {
	// One address can be listed twice with different users, in the same order on both sides.
	byDisplay := make(map[string][]string, len(configured))
	seen := make(map[string]bool, len(configured))
	for _, raw := range configured {
		full, err := autodetect.NormalizeBase(raw)
		if err != nil || seen[full] {
			continue // the proxy lists it once, too
		}
		seen[full] = true
		display := normalizedDisplayURL(raw)
		byDisplay[display] = append(byDisplay[display], raw)
	}
	out := slices.Clone(probed)
	for i, raw := range probed {
		display := normalizedDisplayURL(raw)
		if matches := byDisplay[display]; len(matches) > 0 {
			out[i], byDisplay[display] = matches[0], matches[1:]
		}
	}
	return out
}

func normalizedDisplayURL(raw string) string {
	if normalized, err := autodetect.NormalizeBase(raw); err == nil {
		raw = normalized
	}
	return config.DisplayURL(raw)
}

// partitionChatModels filters out embedding models and splits chat models into
// usable (tool-capable first, then unknown) and non-tool-capable.
func partitionChatModels(discovered []discoveredModel) (usable, noTools []discoveredModel, embeddings int) {
	var unknown []discoveredModel
	for _, item := range discovered {
		switch {
		case item.Model.Embedding == localinfo.Supported:
			embeddings++
		case item.Model.Tools == localinfo.Supported:
			usable = append(usable, item)
		case item.Model.Tools == localinfo.Unsupported:
			noTools = append(noTools, item)
		default:
			unknown = append(unknown, item)
		}
	}
	return append(usable, unknown...), noTools, embeddings
}

func selectModel(tool toolSpec, flagModel string, cfg config.Config, hasLocal, hasCloud bool, discovered []discoveredModel, deps runtimeDeps) (modelChoice, error) {
	if !hasLocal {
		if hasLocalPrefix(flagModel) {
			return modelChoice{}, fmt.Errorf("model %q requires a local server, but none was found", strings.TrimSpace(flagModel))
		}
		if !hasCloud {
			return modelChoice{}, errors.New("no local server found and cloud is disabled (-cloud=off)")
		}
		name := strings.TrimSpace(flagModel)
		if name == "" && tool.name == "codex" {
			name = "trustedrouter/auto"
		}
		return modelChoice{ToolModel: name, CloudOnly: true}, nil
	}

	if trimmed := strings.TrimSpace(flagModel); trimmed != "" {
		pinnedLocal := hasLocalPrefix(trimmed)
		name := stripLocalPrefix(trimmed)
		if pinnedLocal {
			if name == "" {
				return modelChoice{}, errors.New(`model "local/" requires a model name after the prefix`)
			}
			if idx := findModelIndex(name, discovered); idx >= 0 {
				return modelChoice{ToolModel: "local/" + name, discoveredModel: discovered[idx]}, nil
			}
			return modelChoice{}, missingModelError(name, discovered)
		}
		choice := choiceForExplicitName(name, cfg.Aliases, discovered)
		if choice.Model.Name != "" {
			return choice, nil
		}
		opts := policy.Options{Aliases: cfg.Aliases, BurstFallbackModel: cfg.BurstFallbackModel}
		if _, _, canCloud := policy.ResolveModel(trimmed, opts); hasCloud && canCloud {
			return choice, nil
		}
		return modelChoice{}, missingModelError(servedModel(name, cfg.Aliases), discovered)
	}

	if tool.name == "claude" {
		if target, ok := claudeAliasTarget(cfg.Aliases); ok {
			return choiceForExplicitName(stripLocalPrefix(target), cfg.Aliases, discovered), nil
		}
	}

	usable, noTools, skippedEmbeddings := partitionChatModels(discovered)
	ordered := append(slices.Clone(usable), noTools...)
	if len(ordered) == 0 {
		if skippedEmbeddings > 0 {
			return modelChoice{}, fmt.Errorf("no local chat models found (%d embedding models skipped); pull a chat model or pass -model NAME", skippedEmbeddings)
		}
		return modelChoice{}, errors.New("no local chat models found; load a model on your local server or pass -model NAME")
	}
	if len(usable) == 0 {
		return modelChoice{}, fmt.Errorf("no local model supports tool calls (%s requires tools): %s — pull a tool-capable model or pass -model NAME to override", tool.name, formatModelList(ordered))
	}
	if len(usable) == 1 {
		return modelChoice{ToolModel: stripLocalPrefix(usable[0].Model.Name), discoveredModel: usable[0]}, nil
	}
	if !deps.isTerminal() {
		return modelChoice{}, fmt.Errorf("multiple local models available; pass -model NAME: %s", formatModelList(ordered))
	}
	picked, err := promptModelChoice(tool, ordered, len(usable), loadLastModel(cfg.StateFile, tool.name), deps.stdin, deps.stderr)
	if err != nil {
		return modelChoice{}, err
	}
	return modelChoice{ToolModel: stripLocalPrefix(picked.Model.Name), discoveredModel: picked}, nil
}

func missingModelError(name string, discovered []discoveredModel) error {
	usable, noTools, _ := partitionChatModels(discovered)
	available := append(usable, noTools...)
	if len(available) == 0 {
		available = discovered
	}
	if len(available) == 0 {
		return fmt.Errorf("model %q not found locally (no local models available)", name)
	}
	hint := ""
	if suggestion := closestModelName(name, available); suggestion != "" {
		hint = fmt.Sprintf(" (did you mean %s?)", suggestion)
	}
	return fmt.Errorf("model %q not found locally%s; available: %s", name, hint, formatModelList(available))
}

func closestModelName(want string, models []discoveredModel) string {
	wantLower := strings.ToLower(strings.TrimSpace(want))
	if wantLower == "" {
		return ""
	}
	best, bestDiff := "", -1
	for _, item := range models {
		cand := strings.ToLower(item.Model.Name)
		if cand == "" || (!strings.Contains(cand, wantLower) && !strings.Contains(wantLower, cand)) {
			continue
		}
		if diff := max(len(cand)-len(wantLower), len(wantLower)-len(cand)); bestDiff < 0 || diff < bestDiff {
			best, bestDiff = item.Model.Name, diff
		}
	}
	return best
}

// servedModel is the local model that answers for name: the proxy replaces an
// alias before it looks for the model.
func servedModel(name string, aliases map[string]string) string {
	if target, aliased, _ := policy.ResolveModel(name, policy.Options{Aliases: aliases}); aliased {
		return stripLocalPrefix(target)
	}
	return name
}

func choiceForExplicitName(name string, aliases map[string]string, discovered []discoveredModel) modelChoice {
	if idx := findModelIndex(servedModel(name, aliases), discovered); idx >= 0 {
		return modelChoice{ToolModel: name, discoveredModel: discovered[idx]}
	}
	return modelChoice{ToolModel: name}
}

func findModelIndex(name string, discovered []discoveredModel) int {
	fuzzy := -1
	for i, item := range discovered {
		if item.Model.Name == name {
			return i
		}
		if fuzzy < 0 && name != "" && localinfo.CanonicalName(item.Model.Name) == localinfo.CanonicalName(name) {
			fuzzy = i
		}
	}
	return fuzzy
}

func claudeAliasTarget(aliases map[string]string) (string, bool) {
	if target := strings.TrimSpace(aliases["claude-*"]); target != "" {
		return target, true
	}
	var fallback string
	for _, k := range slices.Sorted(maps.Keys(aliases)) {
		if strings.HasPrefix(k, "claude-sonnet") {
			return aliases[k], true
		}
		if fallback == "" && strings.HasPrefix(k, "claude-") {
			fallback = aliases[k]
		}
	}
	return fallback, fallback != ""
}

func hasLocalPrefix(model string) bool {
	return strings.HasPrefix(strings.ToLower(strings.TrimSpace(model)), "local/")
}

func stripLocalPrefix(model string) string {
	s := strings.TrimSpace(model)
	if strings.HasPrefix(strings.ToLower(s), "local/") {
		return strings.TrimSpace(s[len("local/"):])
	}
	return s
}

func formatModelList(models []discoveredModel) string {
	parts := make([]string, 0, len(models))
	for _, item := range models {
		label := item.Model.Name
		if item.Model.Tools == localinfo.Unsupported {
			label += " (cannot use tools)"
		}
		parts = append(parts, label)
	}
	return strings.Join(parts, ", ")
}

func promptModelChoice(tool toolSpec, models []discoveredModel, usableCount int, lastChoice string, in io.Reader, out io.Writer) (discoveredModel, error) {
	defaultIdx := 1
	if idx := findModelIndex(lastChoice, models[:usableCount]); idx >= 0 {
		defaultIdx = idx + 1
	}

	fmt.Fprintf(out, "Choose a model for %s:\n", tool.name)
	for i, item := range models {
		line := fmt.Sprintf("  %d. %s", i+1, item.Model.Name)
		if n := item.Model.ContextWindow; n >= 1024 && n%1024 == 0 {
			line += fmt.Sprintf(" (%dk context)", n/1024)
		} else if n > 0 {
			line += fmt.Sprintf(" (%d context)", n)
		}
		if item.Model.Tools == localinfo.Unsupported {
			line += " (cannot use tools)"
		}
		if i+1 == defaultIdx {
			line += " [default]"
		}
		fmt.Fprintln(out, line)
	}

	scanner := bufio.NewScanner(in)
	for range 5 {
		fmt.Fprintf(out, "Model [%d]: ", defaultIdx)
		if !scanner.Scan() {
			if err := scanner.Err(); err != nil {
				return discoveredModel{}, fmt.Errorf("read model selection: %w", err)
			}
			return discoveredModel{}, errors.New("no model selected (pass -model NAME)")
		}
		reply := strings.TrimSpace(scanner.Text())
		if reply == "" {
			return models[defaultIdx-1], nil
		}
		if n, err := strconv.Atoi(reply); err == nil && n >= 1 && n <= len(models) {
			return models[n-1], nil
		}
		if idx := findModelIndex(reply, models); idx >= 0 {
			return models[idx], nil
		}
		fmt.Fprintf(out, "Enter a number from 1 to %d.\n", len(models))
	}
	return discoveredModel{}, errors.New("invalid model selection (pass -model NAME)")
}

var claudeClearedEnv = []string{
	"ANTHROPIC_API_KEY",
	"ANTHROPIC_CUSTOM_HEADERS",
	"ANTHROPIC_SMALL_FAST_MODEL",
	"CLAUDE_CODE_SUBAGENT_MODEL",
	"CLAUDE_CODE_USE_BEDROCK",
	"CLAUDE_CODE_USE_VERTEX",
	"CLAUDE_CODE_USE_FOUNDRY",
	"CLAUDE_CODE_USE_ANTHROPIC_AWS",
	"CLAUDE_CODE_USE_MANTLE",
}

func buildToolInvocation(tool toolSpec, toolPath string, toolArgs []string, proxyRootURL, proxyToken string, choice modelChoice, deps runtimeDeps) (toolInvocation, func(), error) {
	product := brand.Active()
	inv := toolInvocation{Path: toolPath, Stdin: deps.stdin, Stdout: deps.stdout, Stderr: deps.stderr}
	base := strings.TrimRight(proxyRootURL, "/")
	baseEnv := deps.environ()
	noProxy := mergeNoProxy(baseEnv, base)

	if tool.name == "claude" {
		set := map[string]string{
			"ANTHROPIC_BASE_URL":                       base,
			"ANTHROPIC_AUTH_TOKEN":                     proxyToken,
			"CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
			"NO_PROXY": noProxy,
			"no_proxy": noProxy,
		}
		if choice.ToolModel != "" {
			for _, k := range []string{
				"ANTHROPIC_MODEL",
				"ANTHROPIC_DEFAULT_HAIKU_MODEL",
				"ANTHROPIC_DEFAULT_SONNET_MODEL",
				"ANTHROPIC_DEFAULT_OPUS_MODEL",
				"ANTHROPIC_DEFAULT_FABLE_MODEL",
			} {
				set[k] = choice.ToolModel
			}
		}
		if v, ok := deps.lookupEnv("CLAUDE_CODE_MAX_CONTEXT_TOKENS"); ok && strings.TrimSpace(v) != "" {
			set["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = strings.TrimSpace(v)
		} else if choice.Model.ContextWindow > 0 {
			set["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = strconv.Itoa(choice.Model.ContextWindow)
		}

		remove := slices.Clone(claudeClearedEnv)
		var extraUse []string
		for _, entry := range baseEnv {
			if k, _, ok := strings.Cut(entry, "="); ok && strings.HasPrefix(strings.ToUpper(k), "CLAUDE_CODE_USE_") {
				remove = append(remove, k)
				extraUse = append(extraUse, k)
			}
		}
		inv.Env = buildChildEnv(baseEnv, set, remove...)

		if hasClaudeSettingsArg(toolArgs) {
			fmt.Fprintf(deps.stderr, "%s: using your --settings; an env block in it can send Claude Code past %s\n", product.Slug, product.Name)
			inv.Args = slices.Clone(toolArgs)
			return inv, func() {}, nil
		}

		settingsEnv := maps.Clone(set)
		for _, k := range claudeClearedEnv {
			settingsEnv[k] = ""
		}
		for _, k := range extraUse {
			settingsEnv[k] = ""
		}
		settingsPath, cleanup, err := writeClaudeSettingsFile(product.Slug, settingsEnv)
		if err != nil {
			return toolInvocation{}, func() {}, err
		}
		inv.Args = append([]string{"--settings", settingsPath}, toolArgs...)
		return inv, cleanup, nil
	}

	envKey := brand.Env("ALLROUTER_TOKEN")
	providerDef := fmt.Sprintf("model_providers.%s={name=%s,base_url=%s,env_key=%s,wire_api=%s}",
		tomlKey(product.Slug), tomlString(product.Name), tomlString(base+"/v1"), tomlString(envKey), tomlString("responses"))
	inv.Args = []string{"-c", "model_provider=" + tomlString(product.Slug), "-c", providerDef}
	if choice.Model.ContextWindow > 0 {
		inv.Args = append(inv.Args, "-c", fmt.Sprintf("model_context_window=%d", choice.Model.ContextWindow))
	}
	if choice.ToolModel != "" {
		inv.Args = append(inv.Args, "-c", "model="+tomlString(choice.ToolModel))
	}
	inv.Args = append(inv.Args, toolArgs...)
	inv.Env = buildChildEnv(baseEnv, map[string]string{
		envKey:     proxyToken,
		"NO_PROXY": noProxy,
		"no_proxy": noProxy,
	})
	return inv, func() {}, nil
}

func hasClaudeSettingsArg(args []string) bool {
	for _, a := range args {
		if a == "--" {
			return false
		}
		if a == "--settings" || strings.HasPrefix(a, "--settings=") {
			return true
		}
	}
	return false
}

// writeClaudeSettingsFile writes an overrides file in a private temp folder
// (0700 dir, 0600 file) so the run token never appears on the command line and
// our values outrank ~/.claude/settings.json without modifying it.
func writeClaudeSettingsFile(slug string, env map[string]string) (string, func(), error) {
	dir, err := os.MkdirTemp("", slug+"-claude-*")
	if err != nil {
		return "", func() {}, fmt.Errorf("create Claude settings directory: %w", err)
	}
	cleanup := func() { _ = os.RemoveAll(dir) }
	if err := os.Chmod(dir, 0o700); err != nil {
		cleanup()
		return "", func() {}, fmt.Errorf("protect Claude settings directory: %w", err)
	}
	path := filepath.Join(dir, "settings.json")
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_EXCL, 0o600)
	if err != nil {
		cleanup()
		return "", func() {}, fmt.Errorf("create Claude settings file: %w", err)
	}
	data, err := json.Marshal(struct {
		Env map[string]string `json:"env"`
	}{Env: env})
	if err != nil {
		_ = f.Close()
		cleanup()
		return "", func() {}, fmt.Errorf("encode Claude settings: %w", err)
	}
	if _, err := f.Write(data); err != nil {
		_ = f.Close()
		cleanup()
		return "", func() {}, fmt.Errorf("write Claude settings: %w", err)
	}
	if err := f.Close(); err != nil {
		cleanup()
		return "", func() {}, fmt.Errorf("close Claude settings: %w", err)
	}
	if err := os.Chmod(path, 0o600); err != nil {
		cleanup()
		return "", func() {}, fmt.Errorf("protect Claude settings file: %w", err)
	}
	return path, cleanup, nil
}

// mergeNoProxy preserves existing NO_PROXY / no_proxy entries and adds
// loopback addresses plus the proxy's own host so tools behind a corporate
// proxy reach the local proxy directly.
func mergeNoProxy(base []string, proxyRootURL string) string {
	var items []string
	seen := map[string]bool{}
	add := func(raw string) {
		for _, part := range strings.Split(raw, ",") {
			entry := strings.TrimSpace(part)
			if entry == "" {
				continue
			}
			key := strings.ToLower(entry)
			if !seen[key] {
				seen[key] = true
				items = append(items, entry)
			}
		}
	}
	var lowerValues []string
	for _, entry := range base {
		k, v, ok := strings.Cut(entry, "=")
		if !ok {
			continue
		}
		if k == "NO_PROXY" {
			add(v)
		} else if strings.EqualFold(k, "no_proxy") {
			lowerValues = append(lowerValues, v)
		}
	}
	for _, v := range lowerValues {
		add(v)
	}
	add("127.0.0.1")
	add("localhost")
	add("::1")
	if parsed, err := url.Parse(proxyRootURL); err == nil {
		add(parsed.Hostname())
	}
	return strings.Join(items, ",")
}

// ownSecretEnv lists keys and tokens for both products that child programs
// must not inherit unless explicitly placed in set.
var ownSecretEnv = []string{
	"TRUSTEDROUTER_API_KEY",
	"ALLROUTER_TOKEN",
	"BURSTY_TOKEN",
}

// ownURLEnv lists URL settings for both products that are dropped from child
// environments when an address in them may carry a user name or password.
var ownURLEnv = []string{
	"ALLROUTER_LOCAL_URL",
	"BURSTY_LOCAL_URL",
	"ALLROUTER_TR_BASE_URL",
	"BURSTY_TR_BASE_URL",
	"ALLROUTER_TR_CATALOG_URL",
	"BURSTY_TR_CATALOG_URL",
}

func isEnvName(names []string, key string) bool {
	return slices.ContainsFunc(names, func(s string) bool { return strings.EqualFold(s, key) })
}

func buildChildEnv(base []string, set map[string]string, remove ...string) []string {
	out := make([]string, 0, len(base)+len(set))
	for _, entry := range base {
		if key, val, ok := strings.Cut(entry, "="); ok {
			if _, replaced := set[key]; replaced || slices.Contains(remove, key) ||
				isEnvName(ownSecretEnv, key) ||
				(isEnvName(ownURLEnv, key) && strings.Contains(val, "@")) {
				continue
			}
		}
		out = append(out, entry)
	}
	for _, k := range slices.Sorted(maps.Keys(set)) {
		out = append(out, k+"="+set[k])
	}
	return out
}

func userSetContextWindow(tool toolSpec, toolArgs []string, lookupEnv func(string) (string, bool)) bool {
	if tool.name == "claude" {
		v, ok := lookupEnv("CLAUDE_CODE_MAX_CONTEXT_TOKENS")
		return ok && strings.TrimSpace(v) != ""
	}
	isCtx := func(val string) bool {
		k, v, ok := strings.Cut(val, "=")
		return ok && strings.TrimSpace(k) == "model_context_window" && strings.TrimSpace(v) != ""
	}
	for i := 0; i < len(toolArgs); i++ {
		switch a := toolArgs[i]; {
		case a == "--":
			return false
		case a == "-c" || a == "--config":
			if i+1 < len(toolArgs) && isCtx(toolArgs[i+1]) {
				return true
			}
			i++
		case strings.HasPrefix(a, "-c") && len(a) > 2:
			if isCtx(strings.TrimPrefix(a[2:], "=")) {
				return true
			}
		case strings.HasPrefix(a, "--config="):
			if isCtx(a[len("--config="):]) {
				return true
			}
		}
	}
	return false
}

func printLaunchSummary(w io.Writer, tool toolSpec, cfg config.Config, reusing bool, proxyRootURL string, locals []localBannerInfo, choice modelChoice, hasCloud, userSetContext bool) {
	slug := brand.Active().Slug
	if choice.CloudOnly {
		modelPart := ""
		if choice.ToolModel != "" {
			modelPart = fmt.Sprintf(" (model %s)", choice.ToolModel)
		}
		fmt.Fprintf(w, "%s: no local server found; running on cloud (%s) via %s%s\n", slug, cloudDisplay(cfg), proxyRootURL, modelPart)
		return
	}

	where := proxyRootURL
	if reusing {
		where = "running proxy at " + proxyRootURL
	}
	if choice.ServerKind != "" && choice.ServerURL != "" {
		where += fmt.Sprintf(" -> %s (%s)", choice.ServerKind, config.DisplayURL(choice.ServerURL))
	} else if len(locals) > 0 {
		where += fmt.Sprintf(" -> %s (%s)", locals[0].Flavor, config.DisplayURL(locals[0].URL))
	}

	var notes []string
	// A running proxy may have its own aliases or -burst-fallback-model.
	if !reusing {
		opts := policy.Options{Aliases: cfg.Aliases, BurstFallbackModel: cfg.BurstFallbackModel}
		if _, _, canCloud := policy.ResolveModel(choice.ToolModel, opts); hasCloud && choice.ToolModel != "" && !hasLocalPrefix(choice.ToolModel) && !canCloud {
			notes = append(notes, fmt.Sprintf("note: to let long or failed requests for %s use the cloud, pass -burst-fallback-model", choice.ToolModel))
		}
	}
	if choice.Model.ContextWindow > 0 && choice.Model.ContextWindow < minRecommendedContext {
		notes = append(notes, fmt.Sprintf("warning: context window is %d tokens (< 32k; %s needs more) — %s",
			choice.Model.ContextWindow, tool.name, contextRaiseHint(choice.ServerKind, choice.Model.Name, choice.Model.MaxContextWindow)))
	} else if choice.Model.Name != "" && choice.Model.ContextWindow == 0 && !userSetContext {
		hint := fmt.Sprintf("CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768 %s claude", slug)
		if tool.name == "codex" {
			hint = fmt.Sprintf("%s codex -- -c model_context_window=32768", slug)
		}
		notes = append(notes, "note: this server doesn't say how much context the model has. Set it: "+hint)
	}

	ctxDesc := formatContextSummary(choice.Model)
	// Keep start text to at most three lines when several notes apply.
	if len(notes) > 1 {
		fmt.Fprintf(w, "%s: %s | model %s (%s)\n", slug, where, choice.ToolModel, ctxDesc)
	} else {
		fmt.Fprintf(w, "%s: %s\nmodel: %s (%s)\n", slug, where, choice.ToolModel, ctxDesc)
	}
	for _, line := range notes[:min(len(notes), 2)] {
		fmt.Fprintln(w, line)
	}
}

func printRunSavings(w io.Writer, before, after proxy.SavingsTotals) {
	deltaSaved := after.SavedUSDMicro - before.SavedUSDMicro
	if deltaSaved <= 0 {
		return
	}
	line := fmt.Sprintf("%s: saved $%s this run", brand.Active().Slug, formatUSDCompact(deltaSaved))
	if after.TopReference != "" && after.TopReference != "none" {
		line += fmt.Sprintf(" (ref: %s)", after.TopReference)
	}
	if deltaCloud := after.CloudSpendUSDMicro - before.CloudSpendUSDMicro; deltaCloud > 0 {
		line += fmt.Sprintf(", cloud spend $%s", formatUSDCompact(deltaCloud))
	}
	fmt.Fprintln(w, line)
}

func formatContextSummary(m localinfo.Model) string {
	switch {
	case m.ContextWindow > 0 && m.MaxContextWindow > 0 && m.MaxContextWindow != m.ContextWindow:
		return fmt.Sprintf("%d token context, max %d", m.ContextWindow, m.MaxContextWindow)
	case m.ContextWindow > 0:
		return fmt.Sprintf("%d token context", m.ContextWindow)
	case m.MaxContextWindow > 0:
		return fmt.Sprintf("context unknown, max %d", m.MaxContextWindow)
	default:
		return "context unknown"
	}
}

func formatUSDCompact(micro int64) string {
	prec := 6
	if micro >= 10_000 {
		prec = 2
	} else if micro >= 100 {
		prec = 4
	}
	return fmt.Sprintf("%.*f", prec, float64(micro)/1_000_000)
}

func contextRaiseHint(serverKind, modelName string, maxCtx int) string {
	if maxCtx > 0 && maxCtx < minRecommendedContext {
		return fmt.Sprintf("model supports at most %d tokens; choose a model with at least 32k context", maxCtx)
	}
	target := min(65536, maxCtx)
	if target < minRecommendedContext {
		target = 65536
	}
	switch strings.ToLower(strings.TrimSpace(serverKind)) {
	case "ollama":
		return fmt.Sprintf("restart Ollama with OLLAMA_CONTEXT_LENGTH=%d (or set PARAMETER num_ctx %d in a Modelfile)", target, target)
	case "llama.cpp", "llamacpp":
		return fmt.Sprintf("restart llama-server with -c %d", target)
	case "lm studio", "lmstudio":
		if modelName != "" {
			return fmt.Sprintf("raise Context Length in LM Studio (or run: lms load %s --context-length %d)", modelName, target)
		}
		return fmt.Sprintf("raise Context Length to %d in LM Studio", target)
	case "vllm":
		return fmt.Sprintf("restart vLLM with --max-model-len %d", target)
	default:
		return fmt.Sprintf("raise the server's context window to at least %d", target)
	}
}

func isOllamaFlavor(kind string) bool { return strings.EqualFold(strings.TrimSpace(kind), "ollama") }

var tomlEscapes = map[rune]string{
	'\b': `\b`, '\t': `\t`, '\n': `\n`, '\f': `\f`, '\r': `\r`, '"': `\"`, '\\': `\\`,
}

// tomlString encodes s as a TOML 1.0 basic string.
func tomlString(s string) string {
	var b strings.Builder
	b.Grow(len(s) + 2)
	b.WriteByte('"')
	for _, r := range s {
		if esc, ok := tomlEscapes[r]; ok {
			b.WriteString(esc)
		} else if r < 0x20 || r == 0x7f {
			fmt.Fprintf(&b, `\u%04X`, r)
		} else {
			b.WriteRune(r)
		}
	}
	b.WriteByte('"')
	return b.String()
}

// tomlKey encodes a TOML key, keeping simple ASCII bare keys unquoted.
func tomlKey(s string) string {
	if s == "" || strings.ContainsFunc(s, func(r rune) bool {
		return !((r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '-' || r == '_')
	}) {
		return tomlString(s)
	}
	return s
}
