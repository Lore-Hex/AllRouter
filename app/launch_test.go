package app

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"maps"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Lore-Hex/AllRouter/internal/brand"
	"github.com/Lore-Hex/AllRouter/internal/config"
	"github.com/Lore-Hex/AllRouter/internal/proxy"
)

// Windows protects a file through its folder and reports no such modes.
const hasFileModes = runtime.GOOS != "windows"

func fakeJSONResp(req *http.Request, status int, body string, headers map[string]string) *http.Response {
	rec := httptest.NewRecorder()
	rec.Header().Set("Content-Type", "application/json")
	for k, v := range headers {
		rec.Header().Set(k, v)
	}
	rec.WriteHeader(status)
	_, _ = io.WriteString(rec, body)
	resp := rec.Result()
	resp.Request = req
	return resp
}

// fakeListener satisfies net.Listener without opening an OS socket.
type fakeListener struct {
	addr   *net.TCPAddr
	closed chan struct{}
	once   sync.Once
	isDown atomic.Bool
}

func newFakeListener(port int) *fakeListener {
	return &fakeListener{
		addr:   &net.TCPAddr{IP: net.IPv4(127, 0, 0, 1), Port: port},
		closed: make(chan struct{}),
	}
}

func (l *fakeListener) Accept() (net.Conn, error) {
	<-l.closed
	return nil, net.ErrClosed
}

func (l *fakeListener) Close() error {
	l.once.Do(func() {
		l.isDown.Store(true)
		close(l.closed)
	})
	return nil
}

func (l *fakeListener) Addr() net.Addr { return l.addr }

type testHarness struct {
	deps      runtimeDeps
	stdout    *bytes.Buffer
	stderr    *bytes.Buffer
	stdin     *bytes.Buffer
	invoked   *toolInvocation
	listenLog []string
	listeners []*fakeListener
	exitCode  int
	runErr    error
	onRun     func(toolInvocation)
}

func newTestHarness(t *testing.T, env map[string]string, rt http.RoundTripper) *testHarness {
	t.Helper()
	h := &testHarness{
		stdout: &bytes.Buffer{},
		stderr: &bytes.Buffer{},
		stdin:  &bytes.Buffer{},
	}
	envCopy := map[string]string{}
	for k, v := range env {
		envCopy[k] = v
	}
	if _, hasXDG := envCopy["XDG_STATE_HOME"]; !hasXDG && envCopy["HOME"] == "" && envCopy["ALLROUTER_STATE_FILE"] == "" && envCopy["BURSTY_STATE_FILE"] == "" {
		envCopy["XDG_STATE_HOME"] = t.TempDir()
	}
	h.deps = runtimeDeps{
		stdin:      h.stdin,
		stdout:     h.stdout,
		stderr:     h.stderr,
		isTerminal: func() bool { return false },
		lookupEnv: func(k string) (string, bool) {
			v, ok := envCopy[k]
			return v, ok
		},
		environ: func() []string {
			out := make([]string, 0, len(envCopy))
			for k, v := range envCopy {
				out = append(out, k+"="+v)
			}
			return out
		},
		lookPath: func(bin string) (string, error) {
			return "/usr/local/bin/" + bin, nil
		},
		runTool: func(inv toolInvocation) (int, error) {
			cp := inv
			h.invoked = &cp
			if h.onRun != nil {
				h.onRun(inv)
			}
			return h.exitCode, h.runErr
		},
		commandOutput: func(_ context.Context, path string, _ []string, _ ...string) ([]byte, error) {
			return []byte(filepath.Base(path) + " 1.0.0\n"), nil
		},
		httpClient: &http.Client{Transport: rt},
		listen: func(network, address string) (net.Listener, error) {
			h.listenLog = append(h.listenLog, network+":"+address)
			ln := newFakeListener(45678 + len(h.listeners))
			h.listeners = append(h.listeners, ln)
			return ln, nil
		},
		randReader:  strings.NewReader("0123456789abcdef0123456789abcdef"),
		warmPricing: false,
	}
	return h
}

func envToMap(env []string) map[string]string {
	out := make(map[string]string, len(env))
	for _, entry := range env {
		if k, v, ok := strings.Cut(entry, "="); ok {
			out[k] = v
		}
	}
	return out
}

func ollamaSingleModelRT(modelName string, psCtx, maxCtx int, caps []string) http.RoundTripper {
	return roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.URL.Host != "127.0.0.1:11434" {
			return nil, errors.New("connection refused")
		}
		switch r.URL.Path {
		case "/v1/models":
			body, _ := json.Marshal(map[string]any{"data": []map[string]string{{"id": modelName}}})
			return fakeJSONResp(r, 200, string(body), nil), nil
		case "/api/tags":
			body, _ := json.Marshal(map[string]any{"models": []map[string]string{{"name": modelName}}})
			return fakeJSONResp(r, 200, string(body), nil), nil
		case "/api/ps":
			if psCtx > 0 {
				body, _ := json.Marshal(map[string]any{"models": []map[string]any{{"name": modelName, "context_length": psCtx}}})
				return fakeJSONResp(r, 200, string(body), nil), nil
			}
			return fakeJSONResp(r, 200, `{"models":[]}`, nil), nil
		case "/api/show":
			body, _ := json.Marshal(map[string]any{
				"capabilities": caps,
				"model_info":   map[string]any{"general.architecture": "qwen2", "qwen2.context_length": maxCtx},
			})
			return fakeJSONResp(r, 200, string(body), nil), nil
		default:
			return fakeJSONResp(r, 404, `{"error":"not found"}`, nil), nil
		}
	})
}

func TestClaudeLaunchExactEnvArgsAndSecretsStripped(t *testing.T) {
	rt := ollamaSingleModelRT("qwen2.5-coder:32b", 65536, 131072, []string{"completion", "tools"})
	h := newTestHarness(t, map[string]string{
		"TRUSTEDROUTER_API_KEY": "tr_super_secret",
		"ANTHROPIC_API_KEY":     "sk-ant-user-secret",
		"USER_CUSTOM":           "keepme",
	}, rt)

	var settingsFile string
	var settingsData []byte
	var settingsMode, dirMode os.FileMode
	h.onRun = func(inv toolInvocation) {
		if len(inv.Args) >= 2 && inv.Args[0] == "--settings" {
			settingsFile = inv.Args[1]
			if info, err := os.Stat(settingsFile); err == nil {
				settingsMode = info.Mode().Perm()
			}
			if info, err := os.Stat(filepath.Dir(settingsFile)); err == nil {
				dirMode = info.Mode().Perm()
			}
			settingsData, _ = os.ReadFile(settingsFile)
		}
	}

	err := runWithDeps([]string{
		"claude", "-burst-fallback-model", "openai/gpt-4o-mini", "--", "--resume", "-p", "fix bug",
	}, "v1.0.0", h.deps)
	if err != nil {
		t.Fatalf("runWithDeps(claude) error = %v", err)
	}
	if h.invoked == nil {
		t.Fatal("claude was not invoked")
	}
	if h.invoked.Path != "/usr/local/bin/claude" {
		t.Fatalf("Path = %q", h.invoked.Path)
	}
	if settingsFile == "" {
		t.Fatalf("Args = %q, want leading --settings FILE", h.invoked.Args)
	}
	wantArgs := []string{"--settings", settingsFile, "--resume", "-p", "fix bug"}
	if !reflect.DeepEqual(h.invoked.Args, wantArgs) {
		t.Fatalf("Args = %q, want %q", h.invoked.Args, wantArgs)
	}
	if hasFileModes && (dirMode != 0o700 || settingsMode != 0o600) {
		t.Fatalf("settings dir/file modes = %o/%o, want 700/600", dirMode, settingsMode)
	}
	if _, err := os.Stat(settingsFile); !os.IsNotExist(err) {
		t.Fatalf("settings file %s was not deleted after tool exit", settingsFile)
	}
	env := envToMap(h.invoked.Env)
	if _, leaked := env["TRUSTEDROUTER_API_KEY"]; leaked {
		t.Fatal("TRUSTEDROUTER_API_KEY leaked to claude")
	}
	if _, leaked := env["ANTHROPIC_API_KEY"]; leaked {
		t.Fatal("ANTHROPIC_API_KEY leaked to claude")
	}
	wantEnv := map[string]string{
		"ANTHROPIC_BASE_URL":                       "http://127.0.0.1:45678",
		"ANTHROPIC_MODEL":                          "qwen2.5-coder:32b",
		"ANTHROPIC_DEFAULT_HAIKU_MODEL":            "qwen2.5-coder:32b",
		"ANTHROPIC_DEFAULT_SONNET_MODEL":           "qwen2.5-coder:32b",
		"ANTHROPIC_DEFAULT_OPUS_MODEL":             "qwen2.5-coder:32b",
		"ANTHROPIC_DEFAULT_FABLE_MODEL":            "qwen2.5-coder:32b",
		"CLAUDE_CODE_MAX_CONTEXT_TOKENS":           "65536",
		"CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
		"USER_CUSTOM":                              "keepme",
	}
	for k, want := range wantEnv {
		if got := env[k]; got != want {
			t.Errorf("env[%q] = %q, want %q", k, got, want)
		}
	}
	if strings.HasSuffix(env["ANTHROPIC_BASE_URL"], "/v1") {
		t.Fatalf("ANTHROPIC_BASE_URL must not end in /v1: %q", env["ANTHROPIC_BASE_URL"])
	}
	if len(env["ANTHROPIC_AUTH_TOKEN"]) != 48 {
		t.Fatalf("ANTHROPIC_AUTH_TOKEN = %q, want 48-char random hex token", env["ANTHROPIC_AUTH_TOKEN"])
	}
	for _, arg := range h.invoked.Args {
		if strings.Contains(arg, env["ANTHROPIC_AUTH_TOKEN"]) {
			t.Fatalf("run token appeared on claude command line: %q", arg)
		}
	}
	var parsedSettings struct {
		Env map[string]string `json:"env"`
	}
	if err := json.Unmarshal(settingsData, &parsedSettings); err != nil {
		t.Fatalf("invalid --settings JSON: %v\n%s", err, settingsData)
	}
	if parsedSettings.Env["ANTHROPIC_AUTH_TOKEN"] != env["ANTHROPIC_AUTH_TOKEN"] ||
		parsedSettings.Env["ANTHROPIC_DEFAULT_FABLE_MODEL"] != "qwen2.5-coder:32b" ||
		parsedSettings.Env["ANTHROPIC_API_KEY"] != "" {
		t.Fatalf("unexpected --settings env: %#v", parsedSettings.Env)
	}
	if !reflect.DeepEqual(h.listenLog, []string{"tcp:127.0.0.1:0"}) {
		t.Fatalf("listenLog = %v, want [tcp:127.0.0.1:0]", h.listenLog)
	}
	if !h.listeners[0].isDown.Load() {
		t.Fatal("embedded proxy listener was not closed after tool exit")
	}
	lines := nonEmptyLines(h.stderr.String())
	if len(lines) > 3 {
		t.Fatalf("stderr printed %d lines (want <= 3):\n%s", len(lines), h.stderr.String())
	}
	if strings.Contains(h.stderr.String(), "warning:") || strings.Contains(h.stderr.String(), "saved $") {
		t.Fatalf("unexpected warning or savings line:\n%s", h.stderr.String())
	}
}

func TestCodexLaunchExactArgsTOMLAndSecretsStripped(t *testing.T) {
	rt := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.URL.Host != "127.0.0.1:8080" {
			return nil, errors.New("connection refused")
		}
		switch r.URL.Path {
		case "/v1/models":
			return fakeJSONResp(r, 200, `{"data":[{"id":"qwen-coder.gguf","owned_by":"llamacpp","meta":{"n_ctx_train":131072}}]}`, nil), nil
		case "/props":
			return fakeJSONResp(r, 200, `{"default_generation_settings":{"n_ctx":49152}}`, nil), nil
		default:
			return fakeJSONResp(r, 404, `{}`, nil), nil
		}
	})
	h := newTestHarness(t, map[string]string{
		"TRUSTEDROUTER_API_KEY": "tr_secret_codex",
		"ALLROUTER_TOKEN":       "stale-token",
	}, rt)

	err := runWithDeps([]string{"codex", "fix tests", "--full-auto"}, "v1.0.0", h.deps)
	if err != nil {
		t.Fatalf("runWithDeps(codex) error = %v", err)
	}
	if h.invoked == nil {
		t.Fatal("codex was not invoked")
	}
	wantArgs := []string{
		"-c", `model_provider="allrouter"`,
		"-c", `model_providers.allrouter={name="AllRouter",base_url="http://127.0.0.1:45678/v1",env_key="ALLROUTER_TOKEN",wire_api="responses"}`,
		"-c", "model_context_window=49152",
		"-c", `model="qwen-coder.gguf"`,
		"fix tests", "--full-auto",
	}
	if !reflect.DeepEqual(h.invoked.Args, wantArgs) {
		t.Fatalf("Args =\n%#v\nwant:\n%#v", h.invoked.Args, wantArgs)
	}
	env := envToMap(h.invoked.Env)
	if _, leaked := env["TRUSTEDROUTER_API_KEY"]; leaked {
		t.Fatal("TRUSTEDROUTER_API_KEY leaked to codex")
	}
	runTok := env["ALLROUTER_TOKEN"]
	if len(runTok) != 48 || runTok == "stale-token" {
		t.Fatalf("ALLROUTER_TOKEN = %q, want fresh 48-char random token", runTok)
	}
	for _, arg := range h.invoked.Args {
		if strings.Contains(arg, runTok) || strings.Contains(arg, "tr_secret") {
			t.Fatalf("secret appeared on codex command line: %q", arg)
		}
	}
}

func TestTOMLQuoting(t *testing.T) {
	t.Parallel()
	tests := []struct {
		in   string
		want string
	}{
		{in: `AllRouter`, want: `"AllRouter"`},
		{in: `a"b\c`, want: `"a\"b\\c"`},
		{in: "line1\nline2\t\r\b\f", want: `"line1\nline2\t\r\b\f"`},
		{in: "\x00\x1f\x7f", want: `"\u0000\u001F\u007F"`},
	}
	for _, tt := range tests {
		if got := tomlString(tt.in); got != tt.want {
			t.Errorf("tomlString(%q) = %q, want %q", tt.in, got, tt.want)
		}
	}
	if got := tomlKey("allrouter"); got != "allrouter" {
		t.Errorf("tomlKey(allrouter) = %q", got)
	}
	if got := tomlKey("my.provider"); got != `"my.provider"` {
		t.Errorf("tomlKey(my.provider) = %q", got)
	}
}

func TestMissingToolOnPATHFailsBeforeStartingAnything(t *testing.T) {
	for _, tc := range []struct {
		cmd     string
		wantURL string
	}{
		{cmd: "claude", wantURL: "https://code.claude.com/docs/en/setup"},
		{cmd: "codex", wantURL: "https://developers.openai.com/codex/cli"},
	} {
		t.Run(tc.cmd, func(t *testing.T) {
			var httpCalls atomic.Int32
			rt := roundTripFunc(func(r *http.Request) (*http.Response, error) {
				httpCalls.Add(1)
				return nil, errors.New("should not probe")
			})
			h := newTestHarness(t, nil, rt)
			h.deps.lookPath = func(string) (string, error) { return "", errors.New("not found") }

			err := runWithDeps([]string{tc.cmd}, "v1.0.0", h.deps)
			if err == nil || !strings.Contains(err.Error(), tc.wantURL) {
				t.Fatalf("err = %v, want containing %q", err, tc.wantURL)
			}
			if httpCalls.Load() != 0 {
				t.Fatalf("made %d HTTP calls before PATH check failed", httpCalls.Load())
			}
			if len(h.listenLog) != 0 {
				t.Fatalf("called listen %v before PATH check failed", h.listenLog)
			}
		})
	}
}

func TestReuseRunningProxyAndSavingsDelta(t *testing.T) {
	t.Run("reuses proxy identified by header and prints run savings delta", func(t *testing.T) {
		var statsCalls atomic.Int32
		rt := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			switch r.URL.Host {
			case "127.0.0.1:8383":
				switch r.URL.Path {
				case "/healthz":
					return fakeJSONResp(r, 200, `{"ok":true,"local":true,"trustedrouter":false,"preset":"","backup_models":null}`, map[string]string{
						"X-AllRouter-Proxy": "allrouter",
					}), nil
				case "/stats":
					n := statsCalls.Add(1)
					saved := 1.00
					if n >= 2 {
						saved = 1.35
					}
					body, _ := json.Marshal(map[string]any{
						"requests_total":  n,
						"routes":          map[string]any{"local": n, "trustedrouter": 0},
						"endpoint_routes": map[string]any{},
						"cloud_mode":      "auto",
						"local_servers":   []map[string]any{{"url": "http://127.0.0.1:11434/v1"}},
						"savings": map[string]any{
							"saved_usd":       saved,
							"cloud_spend_usd": 0.0,
							"references":      map[string]int64{"gpt-4o": 2},
						},
					})
					return fakeJSONResp(r, 200, string(body), nil), nil
				}
			case "127.0.0.1:11434":
				return ollamaSingleModelRT("qwen3:32b", 65536, 131072, []string{"completion", "tools"}).RoundTrip(r)
			}
			return nil, errors.New("connection refused")
		})
		h := newTestHarness(t, nil, rt)

		if err := runWithDeps([]string{"claude"}, "v1.0.0", h.deps); err != nil {
			t.Fatalf("error = %v", err)
		}
		if len(h.listenLog) != 0 {
			t.Fatalf("should reuse running proxy, but listened on %v", h.listenLog)
		}
		env := envToMap(h.invoked.Env)
		if env["ANTHROPIC_BASE_URL"] != "http://127.0.0.1:8383" {
			t.Fatalf("ANTHROPIC_BASE_URL = %q", env["ANTHROPIC_BASE_URL"])
		}
		if env["ANTHROPIC_AUTH_TOKEN"] != "allrouter-local" {
			t.Fatalf("ANTHROPIC_AUTH_TOKEN = %q", env["ANTHROPIC_AUTH_TOKEN"])
		}
		if !strings.Contains(h.stderr.String(), "saved $0.35 this run (ref: gpt-4o)") {
			t.Fatalf("stderr missing savings delta:\n%s", h.stderr.String())
		}
	})

	t.Run("reuses proxy identified by header and forwards token", func(t *testing.T) {
		rt := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			switch r.URL.Host {
			case "127.0.0.1:8383":
				switch r.URL.Path {
				case "/healthz":
					return fakeJSONResp(r, 200, `{"ok":true,"local":true,"trustedrouter":false}`, map[string]string{
						"X-AllRouter-Proxy": "allrouter",
					}), nil
				case "/stats":
					if r.Header.Get("Authorization") != "Bearer my-token" {
						return fakeJSONResp(r, 401, `{"error":{"source":"allrouter"}}`, nil), nil
					}
					return fakeJSONResp(r, 200, `{"local_servers":[{"url":"http://127.0.0.1:11434/v1"}]}`, nil), nil
				}
			case "127.0.0.1:11434":
				return ollamaSingleModelRT("qwen3:32b", 65536, 131072, []string{"completion", "tools"}).RoundTrip(r)
			}
			return nil, errors.New("connection refused")
		})
		h := newTestHarness(t, nil, rt)

		// Without token: reports that running proxy requires ALLROUTER_TOKEN.
		err := runWithDeps([]string{"claude"}, "v1.0.0", h.deps)
		if err == nil || !strings.Contains(err.Error(), "ALLROUTER_TOKEN") {
			t.Fatalf("without token err = %v, want ALLROUTER_TOKEN hint", err)
		}

		// With token: reuses running proxy and passes token to tool.
		err = runWithDeps([]string{"claude", "-token", "my-token"}, "v1.0.0", h.deps)
		if err != nil {
			t.Fatalf("with token err = %v", err)
		}
		if len(h.listenLog) != 0 {
			t.Fatalf("should reuse running proxy, got listenLog=%v", h.listenLog)
		}
		if got := envToMap(h.invoked.Env)["ANTHROPIC_AUTH_TOKEN"]; got != "my-token" {
			t.Fatalf("ANTHROPIC_AUTH_TOKEN = %q, want my-token", got)
		}
	})

	t.Run("server without matching brand header never receives token and starts embedded proxy", func(t *testing.T) {
		var sawAuth, sawStats atomic.Bool
		rt := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			switch r.URL.Host {
			case "127.0.0.1:8383":
				if r.Header.Get("Authorization") != "" {
					sawAuth.Store(true)
				}
				if r.URL.Path == "/stats" {
					sawStats.Store(true)
				}
				// Even if /healthz mimics our JSON shape, missing header means another program.
				return fakeJSONResp(r, 200, `{"ok":true,"local":true,"trustedrouter":false}`, nil), nil
			case "127.0.0.1:11434":
				return ollamaSingleModelRT("qwen3:32b", 65536, 131072, []string{"completion", "tools"}).RoundTrip(r)
			}
			return nil, errors.New("connection refused")
		})
		h := newTestHarness(t, map[string]string{"ALLROUTER_TOKEN": "secret-do-not-send"}, rt)

		if err := runWithDeps([]string{"claude"}, "v1.0.0", h.deps); err != nil {
			t.Fatalf("err = %v", err)
		}
		if sawAuth.Load() || sawStats.Load() {
			t.Fatalf("sent Authorization (%v) or /stats (%v) to server without brand header", sawAuth.Load(), sawStats.Load())
		}
		if !reflect.DeepEqual(h.listenLog, []string{"tcp:127.0.0.1:0"}) {
			t.Fatalf("expected embedded proxy on free port, listenLog = %v", h.listenLog)
		}
		if got := envToMap(h.invoked.Env)["ANTHROPIC_BASE_URL"]; got != "http://127.0.0.1:45678" {
			t.Fatalf("ANTHROPIC_BASE_URL = %q, want embedded port", got)
		}
	})
}

func TestModelSelectionAllBranches(t *testing.T) {
	multiOllama := func(models []struct {
		name string
		ctx  int
		caps []string
	}) http.RoundTripper {
		return roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if r.URL.Host != "127.0.0.1:11434" {
				return nil, errors.New("connection refused")
			}
			switch r.URL.Path {
			case "/v1/models":
				data := make([]map[string]string, 0, len(models))
				for _, m := range models {
					data = append(data, map[string]string{"id": m.name})
				}
				raw, _ := json.Marshal(map[string]any{"data": data})
				return fakeJSONResp(r, 200, string(raw), nil), nil
			case "/api/tags":
				list := make([]map[string]string, 0, len(models))
				for _, m := range models {
					list = append(list, map[string]string{"name": m.name})
				}
				raw, _ := json.Marshal(map[string]any{"models": list})
				return fakeJSONResp(r, 200, string(raw), nil), nil
			case "/api/ps":
				var ps []map[string]any
				for _, m := range models {
					if m.ctx > 0 {
						ps = append(ps, map[string]any{"name": m.name, "context_length": m.ctx})
					}
				}
				raw, _ := json.Marshal(map[string]any{"models": ps})
				return fakeJSONResp(r, 200, string(raw), nil), nil
			case "/api/show":
				var req struct {
					Model string `json:"model"`
				}
				_ = json.NewDecoder(r.Body).Decode(&req)
				for _, m := range models {
					if m.name == req.Model {
						raw, _ := json.Marshal(map[string]any{"capabilities": m.caps})
						return fakeJSONResp(r, 200, string(raw), nil), nil
					}
				}
				return fakeJSONResp(r, 404, `{}`, nil), nil
			}
			return fakeJSONResp(r, 404, `{}`, nil), nil
		})
	}

	t.Run("explicit -model keeps local/ prefix", func(t *testing.T) {
		rt := multiOllama([]struct {
			name string
			ctx  int
			caps []string
		}{
			{"alpha:7b", 65536, []string{"completion", "tools"}},
			{"beta:32b", 65536, []string{"completion", "tools"}},
		})
		h := newTestHarness(t, nil, rt)
		if err := runWithDeps([]string{"claude", "-model", "local/beta:32b"}, "v1", h.deps); err != nil {
			t.Fatalf("err = %v", err)
		}
		if got := envToMap(h.invoked.Env)["ANTHROPIC_MODEL"]; got != "local/beta:32b" {
			t.Fatalf("ANTHROPIC_MODEL = %q, want local/beta:32b", got)
		}
	})

	t.Run("claude-* alias applies to claude only, not codex", func(t *testing.T) {
		rt := multiOllama([]struct {
			name string
			ctx  int
			caps []string
		}{
			{"alpha:7b", 65536, []string{"completion", "tools"}},
			{"beta:32b", 65536, []string{"completion", "tools"}},
		})
		hClaude := newTestHarness(t, nil, rt)
		if err := runWithDeps([]string{"claude", "-alias", "claude-*=beta:32b"}, "v1", hClaude.deps); err != nil {
			t.Fatalf("claude err = %v", err)
		}
		if got := envToMap(hClaude.invoked.Env)["ANTHROPIC_MODEL"]; got != "beta:32b" {
			t.Fatalf("claude ANTHROPIC_MODEL = %q, want beta:32b", got)
		}

		// Same alias must NOT pick beta:32b for codex when two models exist.
		hCodex := newTestHarness(t, nil, rt)
		err := runWithDeps([]string{"codex", "-alias", "claude-*=beta:32b"}, "v1", hCodex.deps)
		if err == nil || !strings.Contains(err.Error(), "alpha:7b") || !strings.Contains(err.Error(), "beta:32b") {
			t.Fatalf("codex err = %v, want multiple-model error listing both models", err)
		}
	})

	t.Run("excludes embeddings and prefers tool-capable model over non-tool model", func(t *testing.T) {
		rt := multiOllama([]struct {
			name string
			ctx  int
			caps []string
		}{
			{"nomic-embed:latest", 8192, []string{"embedding"}},
			{"no-tools:7b", 65536, []string{"completion"}},
			{"coder:32b", 65536, []string{"completion", "tools"}},
		})
		h := newTestHarness(t, nil, rt)
		if err := runWithDeps([]string{"claude"}, "v1", h.deps); err != nil {
			t.Fatalf("err = %v", err)
		}
		if got := envToMap(h.invoked.Env)["ANTHROPIC_MODEL"]; got != "coder:32b" {
			t.Fatalf("ANTHROPIC_MODEL = %q, want coder:32b", got)
		}
	})

	t.Run("refuses to pick a non-tool model silently", func(t *testing.T) {
		rt := multiOllama([]struct {
			name string
			ctx  int
			caps []string
		}{
			{"gemma:2b", 65536, []string{"completion"}},
		})
		h := newTestHarness(t, nil, rt)
		h.deps.isTerminal = func() bool { return true }
		err := runWithDeps([]string{"claude"}, "v1", h.deps)
		if err == nil || !strings.Contains(err.Error(), "gemma:2b (cannot use tools)") {
			t.Fatalf("err = %v, want refusal mentioning gemma:2b (cannot use tools)", err)
		}
		if h.invoked != nil {
			t.Fatal("must not launch tool when only non-tool model exists")
		}
	})

	t.Run("non-terminal with multiple models fails and lists names with non-tool mark", func(t *testing.T) {
		rt := multiOllama([]struct {
			name string
			ctx  int
			caps []string
		}{
			{"no-tools:7b", 65536, []string{"completion"}},
			{"coder-a:32b", 65536, []string{"completion", "tools"}},
			{"coder-b:14b", 65536, []string{"completion", "tools"}},
		})
		h := newTestHarness(t, nil, rt)
		err := runWithDeps([]string{"claude"}, "v1", h.deps)
		if err == nil {
			t.Fatal("expected error for multiple models off terminal")
		}
		for _, want := range []string{"coder-a:32b", "coder-b:14b", "no-tools:7b (cannot use tools)"} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("err = %q, missing %q", err.Error(), want)
			}
		}
	})

	t.Run("terminal prompt remembers last choice per tool and offers it as default", func(t *testing.T) {
		rt := multiOllama([]struct {
			name string
			ctx  int
			caps []string
		}{
			{"no-tools:7b", 65536, []string{"completion"}},
			{"coder-a:32b", 65536, []string{"completion", "tools"}},
			{"coder-b:14b", 65536, []string{"completion", "tools"}},
		})
		stateFile := filepath.Join(t.TempDir(), "state.json")
		env := map[string]string{"ALLROUTER_STATE_FILE": stateFile}

		// First interactive claude run: pick #2 (coder-b:14b).
		h1 := newTestHarness(t, env, rt)
		h1.deps.isTerminal = func() bool { return true }
		h1.stdin.WriteString("2\n")
		if err := runWithDeps([]string{"claude"}, "v1", h1.deps); err != nil {
			t.Fatalf("first run err = %v", err)
		}
		if got := envToMap(h1.invoked.Env)["ANTHROPIC_MODEL"]; got != "coder-b:14b" {
			t.Fatalf("first run picked %q, want coder-b:14b", got)
		}
		if !strings.Contains(h1.stderr.String(), "3. no-tools:7b (64k context) (cannot use tools)") {
			t.Fatalf("prompt should list tool-capable models first and mark non-tool last:\n%s", h1.stderr.String())
		}
		// Verify state file saved in folder next to state.json with mode 0600.
		lastInfo, err := os.Stat(filepath.Join(filepath.Dir(stateFile), "allrouter-last-models.json"))
		if err != nil {
			t.Fatalf("last-models.json not created next to state.json: %v", err)
		}
		if hasFileModes && lastInfo.Mode().Perm() != 0o600 {
			t.Fatalf("last-models.json mode = %o, want 600", lastInfo.Mode().Perm())
		}

		// Second interactive claude run: press Enter -> picks remembered default #2 (coder-b:14b).
		h2 := newTestHarness(t, env, rt)
		h2.deps.isTerminal = func() bool { return true }
		h2.stdin.WriteString("\n")
		if err := runWithDeps([]string{"claude"}, "v1", h2.deps); err != nil {
			t.Fatalf("second run err = %v", err)
		}
		if got := envToMap(h2.invoked.Env)["ANTHROPIC_MODEL"]; got != "coder-b:14b" {
			t.Fatalf("second run picked %q, want remembered default coder-b:14b", got)
		}
		if !strings.Contains(h2.stderr.String(), "Model [2]:") {
			t.Fatalf("second prompt did not offer [2] as default:\n%s", h2.stderr.String())
		}

		// Codex has its own remembered choice: pressing Enter picks #1 (coder-a:32b).
		h3 := newTestHarness(t, env, rt)
		h3.deps.isTerminal = func() bool { return true }
		h3.stdin.WriteString("\n")
		if err := runWithDeps([]string{"codex"}, "v1", h3.deps); err != nil {
			t.Fatalf("codex run err = %v", err)
		}
		if !containsPair(h3.invoked.Args, "-c", `model="coder-a:32b"`) {
			t.Fatalf("codex args = %q, want -c model=\"coder-a:32b\"", h3.invoked.Args)
		}
	})

	t.Run("no local server with TrustedRouter key runs on cloud in one line", func(t *testing.T) {
		noLocal := roundTripFunc(func(*http.Request) (*http.Response, error) {
			return nil, errors.New("connection refused")
		})
		h := newTestHarness(t, map[string]string{"TRUSTEDROUTER_API_KEY": "tr_cloud_only"}, noLocal)
		if err := runWithDeps([]string{"claude"}, "v1", h.deps); err != nil {
			t.Fatalf("claude cloud-only err = %v", err)
		}
		lines := nonEmptyLines(h.stderr.String())
		if len(lines) != 1 || !strings.Contains(lines[0], "running on cloud") {
			t.Fatalf("cloud-only stderr = %q, want single cloud line", h.stderr.String())
		}
		env := envToMap(h.invoked.Env)
		if _, leaked := env["TRUSTEDROUTER_API_KEY"]; leaked {
			t.Fatal("TRUSTEDROUTER_API_KEY leaked in cloud-only mode")
		}
		if _, set := env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"]; set {
			t.Fatal("CLAUDE_CODE_MAX_CONTEXT_TOKENS should not be set when context is unknown")
		}

		hCodex := newTestHarness(t, map[string]string{"TRUSTEDROUTER_API_KEY": "tr_cloud_only"}, noLocal)
		if err := runWithDeps([]string{"codex"}, "v1", hCodex.deps); err != nil {
			t.Fatalf("codex cloud-only err = %v", err)
		}
		if !containsPair(hCodex.invoked.Args, "-c", `model="trustedrouter/auto"`) {
			t.Fatalf("codex cloud-only args = %q, want -c model=\"trustedrouter/auto\"", hCodex.invoked.Args)
		}
	})
}

func TestOllamaLazyContextLoadOnlyForChosenModel(t *testing.T) {
	var (
		mu         sync.Mutex
		generated  []string
		loadedName string
	)
	rt := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.URL.Host != "127.0.0.1:11434" {
			return nil, errors.New("connection refused")
		}
		switch r.URL.Path {
		case "/v1/models":
			return fakeJSONResp(r, 200, `{"data":[{"id":"chosen:8b"},{"id":"other:8b"}]}`, nil), nil
		case "/api/tags":
			return fakeJSONResp(r, 200, `{"models":[{"name":"chosen:8b"},{"name":"other:8b"}]}`, nil), nil
		case "/api/show":
			return fakeJSONResp(r, 200, `{"capabilities":["completion","tools"],"model_info":{"general.architecture":"qwen3","qwen3.context_length":131072}}`, nil), nil
		case "/api/generate":
			var req map[string]any
			_ = json.NewDecoder(r.Body).Decode(&req)
			name, _ := req["model"].(string)
			mu.Lock()
			generated = append(generated, name)
			loadedName = name
			mu.Unlock()
			return fakeJSONResp(r, 200, `{"done":true,"done_reason":"load"}`, nil), nil
		case "/api/ps":
			mu.Lock()
			cur := loadedName
			mu.Unlock()
			if cur == "" {
				return fakeJSONResp(r, 200, `{"models":[]}`, nil), nil
			}
			return fakeJSONResp(r, 200, `{"models":[{"name":"`+cur+`","context_length":16384}]}`, nil), nil
		}
		return fakeJSONResp(r, 404, `{}`, nil), nil
	})
	h := newTestHarness(t, nil, rt)

	if err := runWithDeps([]string{"claude", "-model", "chosen:8b"}, "v1", h.deps); err != nil {
		t.Fatalf("err = %v", err)
	}
	if !reflect.DeepEqual(generated, []string{"chosen:8b"}) {
		t.Fatalf("/api/generate called for %v, want only [chosen:8b]", generated)
	}
	if got := envToMap(h.invoked.Env)["CLAUDE_CODE_MAX_CONTEXT_TOKENS"]; got != "16384" {
		t.Fatalf("CLAUDE_CODE_MAX_CONTEXT_TOKENS = %q, want 16384", got)
	}
	if !strings.Contains(h.stderr.String(), "OLLAMA_CONTEXT_LENGTH=65536") {
		t.Fatalf("stderr missing Ollama <32k warning:\n%s", h.stderr.String())
	}
}

func TestSmallContextWarningsUnmappedCloudNoteAndThreeLineBudget(t *testing.T) {
	tests := []struct {
		name     string
		port     string
		rt       http.RoundTripper
		wantHint string
	}{
		{
			name:     "Ollama",
			port:     "11434",
			rt:       ollamaSingleModelRT("small:8b", 8192, 131072, []string{"completion", "tools"}),
			wantHint: "OLLAMA_CONTEXT_LENGTH=65536",
		},
		{
			name: "llama.cpp",
			port: "8080",
			rt: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				if r.URL.Host != "127.0.0.1:8080" {
					return nil, errors.New("refused")
				}
				switch r.URL.Path {
				case "/v1/models":
					return fakeJSONResp(r, 200, `{"data":[{"id":"small.gguf","meta":{"n_ctx_train":131072}}]}`, nil), nil
				case "/props":
					return fakeJSONResp(r, 200, `{"default_generation_settings":{"n_ctx":8192}}`, nil), nil
				}
				return fakeJSONResp(r, 404, `{}`, nil), nil
			}),
			wantHint: "llama-server with -c 65536",
		},
		{
			name: "LM Studio",
			port: "1234",
			rt: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				if r.URL.Host != "127.0.0.1:1234" {
					return nil, errors.New("refused")
				}
				switch r.URL.Path {
				case "/v1/models":
					return fakeJSONResp(r, 200, `{"data":[{"id":"small-lms"}]}`, nil), nil
				case "/api/v0/models":
					return fakeJSONResp(r, 200, `{"data":[{"id":"small-lms","type":"llm","loaded_context_length":8192,"max_context_length":65536,"capabilities":["tool_use"]}]}`, nil), nil
				}
				return fakeJSONResp(r, 404, `{}`, nil), nil
			}),
			wantHint: "lms load small-lms --context-length 65536",
		},
		{
			name: "vLLM",
			port: "8000",
			rt: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				if r.URL.Host != "127.0.0.1:8000" {
					return nil, errors.New("refused")
				}
				return fakeJSONResp(r, 200, `{"data":[{"id":"small-vllm","owned_by":"vllm","max_model_len":8192}]}`, nil), nil
			}),
			wantHint: "--max-model-len 65536",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Also set TRUSTEDROUTER_API_KEY without -burst-fallback-model so BOTH
			// the unmapped-cloud note and the <32k warning fire within <= 3 lines.
			h := newTestHarness(t, map[string]string{"TRUSTEDROUTER_API_KEY": "tr_key"}, tt.rt)
			if err := runWithDeps([]string{"claude"}, "v1", h.deps); err != nil {
				t.Fatalf("err = %v", err)
			}
			out := h.stderr.String()
			lines := nonEmptyLines(out)
			if len(lines) > 3 {
				t.Fatalf("stderr printed %d lines (want <= 3):\n%s", len(lines), out)
			}
			if !strings.Contains(out, tt.wantHint) {
				t.Errorf("stderr missing %q:\n%s", tt.wantHint, out)
			}
			if !strings.Contains(out, "-burst-fallback-model") {
				t.Errorf("stderr missing -burst-fallback-model note:\n%s", out)
			}
		})
	}
}

func TestChildExitCodePropagation(t *testing.T) {
	rt := ollamaSingleModelRT("qwen3:32b", 65536, 131072, []string{"completion", "tools"})
	for _, wantCode := range []int{0, 1, 2, 42} {
		h := newTestHarness(t, nil, rt)
		h.exitCode = wantCode
		err := runWithDeps([]string{"claude"}, "v1", h.deps)
		if wantCode == 0 {
			if err != nil {
				t.Fatalf("exit 0 returned err = %v", err)
			}
			continue
		}
		var ee *exitError
		if !errors.As(err, &ee) || ee.code != wantCode || ee.msg != "" {
			t.Fatalf("exit %d returned err = %#v, want exitError{code:%d, msg:\"\"}", wantCode, err, wantCode)
		}
	}
}

func TestBurstyRouterBrandingAcrossCommands(t *testing.T) {
	brand.Use(brand.BurstyRouter)
	t.Cleanup(func() { brand.Use(brand.AllRouter) })

	rt := ollamaSingleModelRT("qwen3:32b", 65536, 131072, []string{"completion", "tools"})
	h := newTestHarness(t, nil, rt)
	if err := runWithDeps([]string{"codex"}, "v1", h.deps); err != nil {
		t.Fatalf("codex err = %v", err)
	}
	wantProvider := `model_providers.burstyrouter={name="BurstyRouter",base_url="http://127.0.0.1:45678/v1",env_key="BURSTY_TOKEN",wire_api="responses"}`
	if !containsPair(h.invoked.Args, "-c", `model_provider="burstyrouter"`) || !containsPair(h.invoked.Args, "-c", wantProvider) {
		t.Fatalf("codex args = %q, want BurstyRouter provider", h.invoked.Args)
	}
	env := envToMap(h.invoked.Env)
	if env["BURSTY_TOKEN"] == "" {
		t.Fatal("BURSTY_TOKEN not set for BurstyRouter codex")
	}
	assertNoAllRouter(t, "codex stderr", h.stderr.String())
	assertNoAllRouter(t, "codex args", strings.Join(h.invoked.Args, " "))

	hDoc := newTestHarness(t, nil, rt)
	if err := runWithDeps([]string{"doctor", "-json"}, "v1", hDoc.deps); err != nil {
		t.Fatalf("doctor err = %v", err)
	}
	assertNoAllRouter(t, "doctor -json", hDoc.stdout.String())
	if !strings.Contains(hDoc.stdout.String(), `"brand": "burstyrouter"`) {
		t.Fatalf("doctor -json missing burstyrouter brand:\n%s", hDoc.stdout.String())
	}
}

func TestHelpVersionAndRunSavingsFormatting(t *testing.T) {
	noNet := roundTripFunc(func(*http.Request) (*http.Response, error) {
		return nil, errors.New("should not call network")
	})
	h := newTestHarness(t, nil, noNet)
	if err := runWithDeps([]string{"-version"}, "v9.9.9", h.deps); err != nil {
		t.Fatalf("-version err = %v", err)
	}
	if got := strings.TrimSpace(h.stdout.String()); got != "v9.9.9" {
		t.Fatalf("-version stdout = %q, want v9.9.9", got)
	}

	for args, want := range map[string]string{"help": "allrouter claude", "version": "v9.9.9"} {
		hWord := newTestHarness(t, nil, noNet)
		if err := runWithDeps([]string{args}, "v9.9.9", hWord.deps); err != nil {
			t.Fatalf("%s err = %v", args, err)
		}
		if out := hWord.stdout.String() + hWord.stderr.String(); !strings.Contains(out, want) {
			t.Fatalf("%s printed %q, want %q in it", args, out, want)
		}
	}
	hTypo := newTestHarness(t, nil, noNet)
	if err := runWithDeps([]string{"cluade"}, "v9.9.9", hTypo.deps); err == nil || !strings.Contains(err.Error(), `unknown command "cluade"`) {
		t.Fatalf("a mistyped command gave err = %v, want it named", err)
	}

	hHelp := newTestHarness(t, nil, noNet)
	if err := runWithDeps([]string{"claude", "-h"}, "v9.9.9", hHelp.deps); err != nil {
		t.Fatalf("claude -h err = %v", err)
	}
	if !strings.Contains(hHelp.stderr.String(), "-model") || hHelp.invoked != nil {
		t.Fatalf("claude -h stderr = %q invoked=%v", hHelp.stderr.String(), hHelp.invoked)
	}

	hDocHelp := newTestHarness(t, nil, noNet)
	if err := runWithDeps([]string{"doctor", "-h"}, "v9.9.9", hDocHelp.deps); err != nil {
		t.Fatalf("doctor -h err = %v", err)
	}
	if !strings.Contains(hDocHelp.stderr.String(), "-json") {
		t.Fatalf("doctor -h stderr = %q", hDocHelp.stderr.String())
	}

	// Zero delta prints nothing; positive delta prints one line with delta only.
	var buf bytes.Buffer
	printRunSavings(&buf, proxy.SavingsTotals{SavedUSDMicro: 500_000}, proxy.SavingsTotals{SavedUSDMicro: 500_000})
	if buf.Len() != 0 {
		t.Fatalf("zero delta printed %q, want empty", buf.String())
	}
	printRunSavings(&buf,
		proxy.SavingsTotals{SavedUSDMicro: 500_000, CloudSpendUSDMicro: 10_000},
		proxy.SavingsTotals{SavedUSDMicro: 505_500, CloudSpendUSDMicro: 30_000, TopReference: "gpt-4o"},
	)
	want := "allrouter: saved $0.0055 this run (ref: gpt-4o), cloud spend $0.02\n"
	if buf.String() != want {
		t.Fatalf("printRunSavings() = %q, want %q", buf.String(), want)
	}
}

func TestUnknownFlagModelFailsBeforeLaunchAndSuggestsClosest(t *testing.T) {
	multiRT := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.URL.Host != "127.0.0.1:11434" {
			return nil, errors.New("connection refused")
		}
		switch r.URL.Path {
		case "/v1/models":
			return fakeJSONResp(r, 200, `{"data":[{"id":"qwen3:32b"},{"id":"qwen3:8b"},{"id":"llama3.1:70b"},{"id":"nomic-embed:latest"}]}`, nil), nil
		case "/api/tags":
			return fakeJSONResp(r, 200, `{"models":[{"name":"qwen3:32b"},{"name":"qwen3:8b"},{"name":"llama3.1:70b"},{"name":"nomic-embed:latest"}]}`, nil), nil
		case "/api/ps":
			return fakeJSONResp(r, 200, `{"models":[{"name":"qwen3:32b","context_length":65536},{"name":"qwen3:8b","context_length":65536}]}`, nil), nil
		case "/api/show":
			var req struct{ Model string }
			_ = json.NewDecoder(r.Body).Decode(&req)
			if req.Model == "nomic-embed:latest" {
				return fakeJSONResp(r, 200, `{"capabilities":["embedding"]}`, nil), nil
			}
			return fakeJSONResp(r, 200, `{"capabilities":["completion","tools"]}`, nil), nil
		}
		return fakeJSONResp(r, 404, `{}`, nil), nil
	})

	tests := []struct {
		name           string
		args           []string
		env            map[string]string
		wantErr        bool
		wantSuggestion string
		wantNoSuggest  bool
	}{
		{
			name:           "no cloud key suggests closest when local contains query",
			args:           []string{"claude", "-model", "qwen3"},
			wantErr:        true,
			wantSuggestion: "did you mean qwen3:8b?",
		},
		{
			name:           "no cloud key suggests closest when query contains local",
			args:           []string{"claude", "-model", "qwen3:32b-instruct"},
			wantErr:        true,
			wantSuggestion: "did you mean qwen3:32b?",
		},
		{
			name:          "no containment match lists local names without suggestion",
			args:          []string{"claude", "-model", "mistral:7b"},
			wantErr:       true,
			wantNoSuggest: true,
		},
		{
			name:          "cloud key with -cloud=off still fails before launch",
			args:          []string{"claude", "-cloud=off", "-model", "openai/gpt-4o"},
			env:           map[string]string{"TRUSTEDROUTER_API_KEY": "tr_key"},
			wantErr:       true,
			wantNoSuggest: true,
		},
		{
			name:          "cloud key with unmapped model name fails before launch",
			args:          []string{"claude", "-model", "ghost"},
			env:           map[string]string{"TRUSTEDROUTER_API_KEY": "tr_key"},
			wantErr:       true,
			wantNoSuggest: true,
		},
		{
			name:          "local/ prefix with cloud fallback still fails when missing locally",
			args:          []string{"claude", "-burst-fallback-model", "openai/gpt-4o-mini", "-model", "local/ghost"},
			env:           map[string]string{"TRUSTEDROUTER_API_KEY": "tr_key"},
			wantErr:       true,
			wantNoSuggest: true,
		},
		{
			name:    "cloud key with slash cloud model is allowed",
			args:    []string{"claude", "-model", "openai/gpt-4o"},
			env:     map[string]string{"TRUSTEDROUTER_API_KEY": "tr_key"},
			wantErr: false,
		},
		{
			name:    "cloud key with -burst-fallback-model is allowed",
			args:    []string{"claude", "-burst-fallback-model", "openai/gpt-4o-mini", "-model", "ghost"},
			env:     map[string]string{"TRUSTEDROUTER_API_KEY": "tr_key"},
			wantErr: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			h := newTestHarness(t, tt.env, multiRT)
			err := runWithDeps(tt.args, "v1", h.deps)
			if !tt.wantErr {
				if err != nil {
					t.Fatalf("err = %v, want nil", err)
				}
				if h.invoked == nil {
					t.Fatal("tool was not launched")
				}
				return
			}
			if err == nil {
				t.Fatal("expected error before tool start, got nil")
			}
			if h.invoked != nil {
				t.Fatal("tool must not start when -model cannot resolve")
			}
			if len(h.listenLog) != 0 {
				t.Fatalf("proxy must not listen before -model validation fails: %v", h.listenLog)
			}
			for _, name := range []string{"qwen3:32b", "qwen3:8b", "llama3.1:70b"} {
				if !strings.Contains(err.Error(), name) {
					t.Errorf("err = %q, missing local model %q", err.Error(), name)
				}
			}
			if tt.wantSuggestion != "" && !strings.Contains(err.Error(), tt.wantSuggestion) {
				t.Errorf("err = %q, want %q", err.Error(), tt.wantSuggestion)
			}
			if tt.wantNoSuggest && strings.Contains(err.Error(), "did you mean") {
				t.Errorf("err = %q, should not suggest unrelated model", err.Error())
			}
		})
	}
}

// pipeListener serves in-memory net.Pipe connections without opening OS sockets.
type pipeListener struct {
	addr   *net.TCPAddr
	conns  chan net.Conn
	closed chan struct{}
	once   sync.Once
}

func newPipeListener(port int) *pipeListener {
	return &pipeListener{
		addr:   &net.TCPAddr{IP: net.IPv4(127, 0, 0, 1), Port: port},
		conns:  make(chan net.Conn),
		closed: make(chan struct{}),
	}
}

func (l *pipeListener) Accept() (net.Conn, error) {
	select {
	case c := <-l.conns:
		return c, nil
	case <-l.closed:
		return nil, net.ErrClosed
	}
}

func (l *pipeListener) Close() error {
	l.once.Do(func() { close(l.closed) })
	return nil
}

func (l *pipeListener) Addr() net.Addr { return l.addr }

func (l *pipeListener) DialContext(ctx context.Context, _, _ string) (net.Conn, error) {
	c1, c2 := net.Pipe()
	select {
	case l.conns <- c2:
		return c1, nil
	case <-l.closed:
		_ = c1.Close()
		_ = c2.Close()
		return nil, net.ErrClosed
	case <-ctx.Done():
		_ = c1.Close()
		_ = c2.Close()
		return nil, ctx.Err()
	}
}

func TestProxyLogFileModesReplacementCapAndReporting(t *testing.T) {
	rt := ollamaSingleModelRT("qwen3:32b", 65536, 131072, []string{"completion", "tools"})

	t.Run("writes 0600 log replaced on restart and stays quiet on clean exit", func(t *testing.T) {
		stateFile := filepath.Join(t.TempDir(), "state.json")
		logFile := filepath.Join(filepath.Dir(stateFile), "allrouter-claude.log")
		if err := os.WriteFile(logFile, []byte("STALE_OLD_RUN_MARKER\n"), 0o644); err != nil {
			t.Fatal(err)
		}

		h := newTestHarness(t, map[string]string{"ALLROUTER_STATE_FILE": stateFile}, rt)
		if err := runWithDeps([]string{"claude"}, "v1", h.deps); err != nil {
			t.Fatalf("err = %v", err)
		}
		info, err := os.Stat(logFile)
		if err != nil {
			t.Fatalf("stat %s: %v", logFile, err)
		}
		if hasFileModes && info.Mode().Perm() != 0o600 {
			t.Fatalf("log mode = %o, want 600", info.Mode().Perm())
		}
		data, err := os.ReadFile(logFile)
		if err != nil {
			t.Fatal(err)
		}
		if strings.Contains(string(data), "STALE_OLD_RUN_MARKER") {
			t.Fatalf("old log content was not replaced on start:\n%s", data)
		}
		if len(data) == 0 {
			t.Fatal("proxy wrote nothing to claude.log")
		}
		if strings.Contains(h.stderr.String(), logFile) {
			t.Fatalf("clean run should not name log file on stderr:\n%s", h.stderr.String())
		}
	})

	t.Run("names log file on non-zero tool exit", func(t *testing.T) {
		stateFile := filepath.Join(t.TempDir(), "state.json")
		logFile := filepath.Join(filepath.Dir(stateFile), "allrouter-codex.log")
		h := newTestHarness(t, map[string]string{"ALLROUTER_STATE_FILE": stateFile}, rt)
		h.exitCode = 2
		err := runWithDeps([]string{"codex"}, "v1", h.deps)
		var ee *exitError
		if !errors.As(err, &ee) || ee.code != 2 {
			t.Fatalf("err = %v, want exit 2", err)
		}
		if !strings.Contains(h.stderr.String(), logFile) {
			t.Fatalf("stderr missing %q:\n%s", logFile, h.stderr.String())
		}
	})

	t.Run("names log file when proxy requests failed even if tool exits 0", func(t *testing.T) {
		stateFile := filepath.Join(t.TempDir(), "state.json")
		logFile := filepath.Join(filepath.Dir(stateFile), "allrouter-claude.log")
		pl := newPipeListener(45699)

		h := newTestHarness(t, map[string]string{"ALLROUTER_STATE_FILE": stateFile}, rt)
		h.deps.listen = func(string, string) (net.Listener, error) { return pl, nil }
		h.onRun = func(inv toolInvocation) {
			client := &http.Client{Transport: &http.Transport{DialContext: pl.DialContext}}
			base := envToMap(inv.Env)["ANTHROPIC_BASE_URL"]
			// Send an unauthenticated request to trigger HTTP 401 from embedded proxy.
			resp, err := client.Get(base + "/v1/models")
			if err != nil {
				t.Errorf("request to embedded proxy failed: %v", err)
				return
			}
			_ = resp.Body.Close()
			if resp.StatusCode != http.StatusUnauthorized {
				t.Errorf("status = %d, want 401", resp.StatusCode)
			}
		}

		if err := runWithDeps([]string{"claude"}, "v1", h.deps); err != nil {
			t.Fatalf("err = %v", err)
		}
		if !strings.Contains(h.stderr.String(), logFile) || !strings.Contains(h.stderr.String(), "1 failed request") {
			t.Fatalf("stderr missing failed-request log line:\n%s", h.stderr.String())
		}
	})

	t.Run("without state folder discards logs and prints no log path", func(t *testing.T) {
		h := newTestHarness(t, map[string]string{"ALLROUTER_STATE_FILE": ""}, rt)
		h.exitCode = 1
		err := runWithDeps([]string{"claude", "-state-file", ""}, "v1", h.deps)
		var ee *exitError
		if !errors.As(err, &ee) || ee.code != 1 {
			t.Fatalf("err = %v, want exit 1", err)
		}
		if strings.Contains(h.stderr.String(), ".log") {
			t.Fatalf("should not name a log file without state folder:\n%s", h.stderr.String())
		}
	})

	t.Run("cappedWriter stops writing after 10 MB", func(t *testing.T) {
		var dst bytes.Buffer
		w := &cappedWriter{w: &dst, limit: maxProxyLogBytes}
		chunk := bytes.Repeat([]byte("a"), 1<<20)
		for range 12 {
			n, err := w.Write(chunk)
			if err != nil || n != len(chunk) {
				t.Fatalf("Write() = %d, %v; want %d, nil", n, err, len(chunk))
			}
		}
		if dst.Len() != maxProxyLogBytes {
			t.Fatalf("written = %d, want %d", dst.Len(), maxProxyLogBytes)
		}
	})
}

func TestIsTerminalFileAndDevNullPromptEOF(t *testing.T) {
	if isTerminalFile(nil) {
		t.Fatal("isTerminalFile(nil) = true, want false")
	}
	tmp, err := os.CreateTemp(t.TempDir(), "reg-*")
	if err != nil {
		t.Fatal(err)
	}
	defer tmp.Close()
	if isTerminalFile(tmp) {
		t.Fatal("regular file counted as terminal")
	}
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	defer w.Close()
	if isTerminalFile(r) {
		t.Fatal("pipe counted as terminal")
	}

	devNull, err := os.Open(os.DevNull)
	if err != nil {
		t.Fatal(err)
	}
	defer devNull.Close()
	if !isTerminalFile(devNull) {
		t.Fatalf("%s did not report ModeCharDevice", os.DevNull)
	}

	rt := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.URL.Host != "127.0.0.1:11434" {
			return nil, errors.New("connection refused")
		}
		switch r.URL.Path {
		case "/v1/models":
			return fakeJSONResp(r, 200, `{"data":[{"id":"a:7b"},{"id":"b:7b"}]}`, nil), nil
		case "/api/tags":
			return fakeJSONResp(r, 200, `{"models":[{"name":"a:7b"},{"name":"b:7b"}]}`, nil), nil
		case "/api/ps":
			return fakeJSONResp(r, 200, `{"models":[]}`, nil), nil
		case "/api/show":
			return fakeJSONResp(r, 200, `{"capabilities":["completion","tools"]}`, nil), nil
		}
		return fakeJSONResp(r, 404, `{}`, nil), nil
	})
	h := newTestHarness(t, nil, rt)
	h.deps.stdin = devNull
	h.deps.isTerminal = func() bool { return isTerminalFile(devNull) }
	err = runWithDeps([]string{"claude"}, "v1", h.deps)
	if err == nil || !strings.Contains(err.Error(), "-model") {
		t.Fatalf("EOF on /dev/null prompt err = %v, want message telling user to pass -model", err)
	}
}

func TestDiscoverLocalServersConcurrentAndMergedOnce(t *testing.T) {
	// Two local servers synchronize on a barrier during localinfo.Inspect.
	// Sequential inspection would time out; concurrent inspection releases both immediately.
	enteredOllama := make(chan struct{})
	enteredVLLM := make(chan struct{})
	var ollamaOnce sync.Once
	var vllmCalls atomic.Int32

	rt := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		switch r.URL.Host {
		case "127.0.0.1:11434":
			switch r.URL.Path {
			case "/v1/models":
				return fakeJSONResp(r, 200, `{"data":[{"id":"shared-model"}]}`, nil), nil
			case "/api/tags":
				ollamaOnce.Do(func() { close(enteredOllama) })
				select {
				case <-enteredVLLM:
				case <-time.After(2 * time.Second):
					return nil, errors.New("sequential inspection detected")
				}
				return fakeJSONResp(r, 200, `{"models":[{"name":"shared-model"}]}`, nil), nil
			case "/api/ps":
				return fakeJSONResp(r, 200, `{"models":[{"name":"shared-model","context_length":65536}]}`, nil), nil
			case "/api/show":
				return fakeJSONResp(r, 200, `{"capabilities":["completion","tools"],"model_info":{"qwen3.context_length":131072}}`, nil), nil
			}
		case "127.0.0.1:8000":
			if r.URL.Path == "/v1/models" {
				// First call is ProbeServer; second call is localinfo.Inspect.
				if vllmCalls.Add(1) == 2 {
					close(enteredVLLM)
					select {
					case <-enteredOllama:
					case <-time.After(2 * time.Second):
						return nil, errors.New("sequential inspection detected")
					}
				}
				return fakeJSONResp(r, 200, `{"data":[{"id":"shared-model","owned_by":"vllm"}]}`, nil), nil
			}
		}
		return nil, errors.New("connection refused")
	})

	h := newTestHarness(t, nil, rt)
	if err := runWithDeps([]string{"claude", "-local-url", "http://127.0.0.1:11434,http://127.0.0.1:8000"}, "v1", h.deps); err != nil {
		t.Fatalf("concurrent launch err = %v", err)
	}
	// Richer Ollama metadata (65536 context) must win over vLLM's unknown context.
	if got := envToMap(h.invoked.Env)["CLAUDE_CODE_MAX_CONTEXT_TOKENS"]; got != "65536" {
		t.Fatalf("CLAUDE_CODE_MAX_CONTEXT_TOKENS = %q, want 65536 from richer merged entry", got)
	}
}

func TestUnknownContextNonOllamaLeavesContextUnset(t *testing.T) {
	servers := []struct {
		name string
		rt   http.RoundTripper
	}{
		{
			name: "LM Studio unloaded model with max_context_length only",
			rt: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				if r.URL.Host != "127.0.0.1:1234" {
					return nil, errors.New("connection refused")
				}
				switch r.URL.Path {
				case "/v1/models":
					return fakeJSONResp(r, 200, `{"data":[{"id":"qwen-lms"}]}`, nil), nil
				case "/api/v0/models":
					return fakeJSONResp(r, 200, `{"data":[{"id":"qwen-lms","type":"llm","max_context_length":131072,"capabilities":["tool_use"]}]}`, nil), nil
				}
				return fakeJSONResp(r, 404, `{}`, nil), nil
			}),
		},
		{
			name: "llama.cpp without /props and n_ctx_train only",
			rt: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				if r.URL.Host != "127.0.0.1:8080" {
					return nil, errors.New("connection refused")
				}
				switch r.URL.Path {
				case "/v1/models":
					return fakeJSONResp(r, 200, `{"data":[{"id":"qwen.gguf","owned_by":"llamacpp","meta":{"n_ctx_train":131072}}]}`, nil), nil
				case "/props":
					return fakeJSONResp(r, 404, `{}`, nil), nil
				}
				return fakeJSONResp(r, 404, `{}`, nil), nil
			}),
		},
	}

	for _, srv := range servers {
		t.Run(srv.name+"/claude", func(t *testing.T) {
			h := newTestHarness(t, nil, srv.rt)
			if err := runWithDeps([]string{"claude"}, "v1", h.deps); err != nil {
				t.Fatalf("claude err = %v", err)
			}
			if _, set := envToMap(h.invoked.Env)["CLAUDE_CODE_MAX_CONTEXT_TOKENS"]; set {
				t.Fatal("CLAUDE_CODE_MAX_CONTEXT_TOKENS must be omitted when active window is unknown")
			}
			if !strings.Contains(h.stderr.String(), "context unknown") {
				t.Fatalf("stderr missing 'context unknown':\n%s", h.stderr.String())
			}
		})
		t.Run(srv.name+"/codex", func(t *testing.T) {
			h := newTestHarness(t, nil, srv.rt)
			if err := runWithDeps([]string{"codex"}, "v1", h.deps); err != nil {
				t.Fatalf("codex err = %v", err)
			}
			for _, arg := range h.invoked.Args {
				if strings.Contains(arg, "model_context_window") {
					t.Fatalf("codex args must omit model_context_window when active window is unknown: %q", h.invoked.Args)
				}
			}
			if !strings.Contains(h.stderr.String(), "context unknown") {
				t.Fatalf("stderr missing 'context unknown':\n%s", h.stderr.String())
			}
		})
	}
}

func assertNoAllRouter(t *testing.T, label, text string) {
	t.Helper()
	if strings.Contains(strings.ToLower(text), "allrouter") {
		t.Fatalf("%s leaked AllRouter name under BurstyRouter brand:\n%s", label, text)
	}
}

func nonEmptyLines(s string) []string {
	var out []string
	for _, line := range strings.Split(strings.TrimSpace(s), "\n") {
		if strings.TrimSpace(line) != "" {
			out = append(out, line)
		}
	}
	return out
}

func containsPair(args []string, a, b string) bool {
	for i := 0; i+1 < len(args); i++ {
		if args[i] == a && args[i+1] == b {
			return true
		}
	}
	return false
}

func TestRunningProxySettingsMismatchStartsSeparateProxy(t *testing.T) {
	ollama := ollamaSingleModelRT("openai/gpt-oss-20b", 65536, 65536, []string{"completion", "tools"})

	startRunning := func(t *testing.T, extra []string) (*startedProxy, *pipeListener) {
		t.Helper()
		pl := newPipeListener(45800)
		args := append([]string{
			"-listen", "127.0.0.1:45800", "-state-file", "", "-config-file", "",
			"-local-url", "http://127.0.0.1:11434",
			"-tr-api-key", "k", "-tr-base-url", "http://127.0.0.1:1/v1", "-tr-catalog-url", "http://127.0.0.1:1/v1",
		}, extra...)
		cfg, err := config.Parse(args, func(string) (string, bool) { return "", false }, io.Discard)
		if err != nil {
			t.Fatal(err)
		}
		deps := defaultDeps()
		deps.warmPricing = false
		deps.listen = func(string, string) (net.Listener, error) { return pl, nil }
		srv, err := startProxyServer(cfg, deps, nil)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = srv.stop() })
		return srv, pl
	}

	makeTransport := func(runningAddr string, runningPL *pipeListener) http.RoundTripper {
		pipeRT := &http.Transport{DialContext: runningPL.DialContext}
		return roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if r.URL.Host == runningAddr {
				return pipeRT.RoundTrip(r)
			}
			return ollama.RoundTrip(r)
		})
	}

	dialEither := func(runningAddr string, runningPL, sessionPL *pipeListener) *http.Client {
		return &http.Client{Transport: &http.Transport{
			DisableKeepAlives: true,
			DialContext: func(ctx context.Context, network, addr string) (net.Conn, error) {
				if addr == runningAddr {
					return runningPL.DialContext(ctx, network, addr)
				}
				return sessionPL.DialContext(ctx, network, addr)
			},
		}}
	}

	t.Run("flag -cloud=off starts separate proxy with cloud off", func(t *testing.T) {
		running, runningPL := startRunning(t, nil)
		sessionPL := newPipeListener(45801)
		h := newTestHarness(t, nil, makeTransport(running.addr, runningPL))
		h.deps.listen = func(network, address string) (net.Listener, error) {
			h.listenLog = append(h.listenLog, network+":"+address)
			return sessionPL, nil
		}
		var statsMode string
		var cloudStatus int
		h.onRun = func(inv toolInvocation) {
			e := envToMap(inv.Env)
			client := dialEither(running.addr, runningPL, sessionPL)
			req, _ := http.NewRequest("GET", e["ANTHROPIC_BASE_URL"]+"/stats", nil)
			req.Header.Set("Authorization", "Bearer "+e["ANTHROPIC_AUTH_TOKEN"])
			resp, err := client.Do(req)
			if err != nil {
				t.Errorf("GET /stats error = %v", err)
				return
			}
			var payload struct {
				CloudMode string `json:"cloud_mode"`
			}
			_ = json.NewDecoder(resp.Body).Decode(&payload)
			resp.Body.Close()
			statsMode = payload.CloudMode

			// Sending an unmapped Claude model hits the cloud path; -cloud=off must block with 503.
			mreq, _ := http.NewRequest("POST", e["ANTHROPIC_BASE_URL"]+"/v1/messages",
				strings.NewReader(`{"model":"claude-sonnet-5-5","max_tokens":9,"messages":[{"role":"user","content":"hi"}]}`))
			mreq.Header.Set("Authorization", "Bearer "+e["ANTHROPIC_AUTH_TOKEN"])
			mresp, err := client.Do(mreq)
			if err != nil {
				t.Errorf("POST /v1/messages error = %v", err)
				return
			}
			cloudStatus = mresp.StatusCode
			mresp.Body.Close()
		}

		args := []string{
			"claude", "-listen", running.addr,
			"-local-url", "http://127.0.0.1:11434",
			"-tr-api-key", "k", "-tr-base-url", "http://127.0.0.1:1/v1", "-tr-catalog-url", "http://127.0.0.1:1/v1",
			"-cloud=off",
		}
		if err := runWithDeps(args, "v1", h.deps); err != nil {
			t.Fatalf("runWithDeps() error = %v", err)
		}
		if len(h.listenLog) != 1 {
			t.Fatalf("expected separate embedded proxy, listenLog = %v", h.listenLog)
		}
		if statsMode != "off" || cloudStatus != http.StatusForbidden {
			t.Fatalf("session proxy cloud_mode=%q cloudStatus=%d, want off / 403", statsMode, cloudStatus)
		}
		wantNotice := "starting a separate AllRouter for this session: its settings differ from the one at http://" + running.addr
		if !strings.Contains(h.stderr.String(), wantNotice) {
			t.Fatalf("stderr missing %q:\n%s", wantNotice, h.stderr.String())
		}
	})

	t.Run("flag -max-cloud-spend starts separate proxy with daily budget", func(t *testing.T) {
		running, runningPL := startRunning(t, nil)
		sessionPL := newPipeListener(45802)
		h := newTestHarness(t, nil, makeTransport(running.addr, runningPL))
		h.deps.listen = func(network, address string) (net.Listener, error) {
			h.listenLog = append(h.listenLog, network+":"+address)
			return sessionPL, nil
		}
		var budget float64
		h.onRun = func(inv toolInvocation) {
			e := envToMap(inv.Env)
			client := dialEither(running.addr, runningPL, sessionPL)
			req, _ := http.NewRequest("GET", e["ANTHROPIC_BASE_URL"]+"/stats", nil)
			req.Header.Set("Authorization", "Bearer "+e["ANTHROPIC_AUTH_TOKEN"])
			resp, err := client.Do(req)
			if err != nil {
				t.Errorf("GET /stats error = %v", err)
				return
			}
			var payload struct {
				Budget float64 `json:"cloud_budget_usd"`
			}
			_ = json.NewDecoder(resp.Body).Decode(&payload)
			resp.Body.Close()
			budget = payload.Budget
		}

		args := []string{
			"claude", "-listen", running.addr,
			"-local-url", "http://127.0.0.1:11434",
			"-tr-api-key", "k", "-tr-base-url", "http://127.0.0.1:1/v1", "-tr-catalog-url", "http://127.0.0.1:1/v1",
			"-max-cloud-spend", "1",
		}
		if err := runWithDeps(args, "v1", h.deps); err != nil {
			t.Fatalf("runWithDeps() error = %v", err)
		}
		if len(h.listenLog) != 1 || budget != 1 {
			t.Fatalf("listenLog=%v budget=%v, want separate proxy with budget=1", h.listenLog, budget)
		}
	})

	t.Run("env ALLROUTER_CLOUD=off starts separate proxy", func(t *testing.T) {
		running, runningPL := startRunning(t, nil)
		h := newTestHarness(t, map[string]string{"ALLROUTER_CLOUD": "off"}, makeTransport(running.addr, runningPL))
		if err := runWithDeps([]string{"claude", "-listen", running.addr}, "v1", h.deps); err != nil {
			t.Fatalf("runWithDeps() error = %v", err)
		}
		if len(h.listenLog) != 1 {
			t.Fatalf("expected separate proxy when ALLROUTER_CLOUD=off differs, listenLog=%v", h.listenLog)
		}
	})

	t.Run("matching settings reuse running proxy", func(t *testing.T) {
		running, runningPL := startRunning(t, []string{"-cloud=off"})
		h := newTestHarness(t, nil, makeTransport(running.addr, runningPL))
		args := []string{
			"claude", "-listen", running.addr, "-state-file", "",
			"-local-url", "http://127.0.0.1:11434",
			"-tr-api-key", "k", "-tr-base-url", "http://127.0.0.1:1/v1", "-tr-catalog-url", "http://127.0.0.1:1/v1",
			"-cloud=off",
		}
		if err := runWithDeps(args, "v1", h.deps); err != nil {
			t.Fatalf("runWithDeps() error = %v", err)
		}
		if len(h.listenLog) != 0 {
			t.Fatalf("matching settings should reuse running proxy, got listenLog=%v", h.listenLog)
		}
		if got := envToMap(h.invoked.Env)["ANTHROPIC_BASE_URL"]; got != "http://"+running.addr {
			t.Fatalf("ANTHROPIC_BASE_URL = %q, want http://%s", got, running.addr)
		}
	})

	t.Run("running proxy without settings_hash starts separate proxy when settings given", func(t *testing.T) {
		rt := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			switch {
			case r.URL.Host == "127.0.0.1:8383" && r.URL.Path == "/healthz":
				return fakeJSONResp(r, 200, `{"ok":true,"local":true,"trustedrouter":true}`, map[string]string{"X-AllRouter-Proxy": "allrouter"}), nil
			case r.URL.Host == "127.0.0.1:8383" && r.URL.Path == "/stats":
				return fakeJSONResp(r, 200, `{"cloud_mode":"auto","local_servers":[{"url":"http://127.0.0.1:11434/v1"}]}`, nil), nil
			case r.URL.Host == "127.0.0.1:11434":
				return ollama.RoundTrip(r)
			}
			return nil, errors.New("connection refused")
		})
		h := newTestHarness(t, nil, rt)
		if err := runWithDeps([]string{"claude", "-cloud=off"}, "v1", h.deps); err != nil {
			t.Fatalf("runWithDeps() error = %v", err)
		}
		if len(h.listenLog) != 1 {
			t.Fatalf("expected separate proxy when running proxy reports no hash, listenLog=%v", h.listenLog)
		}
	})
}

func TestRunningProxyWithoutLocalStartsSeparateWhenLocalAppears(t *testing.T) {
	ollama := ollamaSingleModelRT("qwen3:8b", 65536, 65536, []string{"completion", "tools"})
	rt := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		switch {
		case r.URL.Host == "127.0.0.1:11434":
			return ollama.RoundTrip(r)
		case r.URL.Host == "127.0.0.1:8383" && r.URL.Path == "/healthz":
			return fakeJSONResp(r, 200, `{"ok":true,"local":false,"trustedrouter":true}`, map[string]string{"X-AllRouter-Proxy": "allrouter"}), nil
		case r.URL.Host == "127.0.0.1:8383" && r.URL.Path == "/stats":
			return fakeJSONResp(r, 200, `{"cloud_mode":"auto","local_capacity":0}`, nil), nil
		}
		return nil, errors.New("connection refused")
	})
	h := newTestHarness(t, nil, rt)
	if err := runWithDeps([]string{"claude"}, "v1", h.deps); err != nil {
		t.Fatal(err)
	}
	e := envToMap(h.invoked.Env)
	if e["ANTHROPIC_MODEL"] != "qwen3:8b" {
		t.Fatalf("ANTHROPIC_MODEL = %q, want qwen3:8b\n%s", e["ANTHROPIC_MODEL"], h.stderr)
	}
	if len(h.listenLog) != 1 || e["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8383" {
		t.Fatalf("expected private proxy, listenLog=%v base=%q", h.listenLog, e["ANTHROPIC_BASE_URL"])
	}

	// If no local server is running anywhere, still reuse the running cloud-only proxy.
	cloudOnlyRT := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.URL.Host == "127.0.0.1:8383" {
			return rt.RoundTrip(r)
		}
		return nil, errors.New("connection refused")
	})
	hReuse := newTestHarness(t, nil, cloudOnlyRT)
	if err := runWithDeps([]string{"claude"}, "v1", hReuse.deps); err != nil {
		t.Fatal(err)
	}
	if len(hReuse.listenLog) != 0 || envToMap(hReuse.invoked.Env)["ANTHROPIC_BASE_URL"] != "http://127.0.0.1:8383" {
		t.Fatalf("expected reuse of cloud-only running proxy when no local server exists: listenLog=%v", hReuse.listenLog)
	}
}

func TestClaudeSanitizesProviderVarsFableModelAndSettingsFile(t *testing.T) {
	ollama := ollamaSingleModelRT("qwen3", 65536, 65536, []string{"completion", "tools"})
	dirtyEnv := map[string]string{
		"CLAUDE_CODE_USE_BEDROCK":       "1",
		"CLAUDE_CODE_USE_VERTEX":        "1",
		"CLAUDE_CODE_USE_FOUNDRY":       "1",
		"CLAUDE_CODE_USE_ANTHROPIC_AWS": "1",
		"CLAUDE_CODE_USE_MANTLE":        "1",
		"CLAUDE_CODE_USE_CUSTOM_GW":     "1",
		"ANTHROPIC_CUSTOM_HEADERS":      "X-Corp-Key: corp-secret",
		"ANTHROPIC_SMALL_FAST_MODEL":    "claude-haiku-4-5",
		"CLAUDE_CODE_SUBAGENT_MODEL":    "claude-sonnet-5-5",
		"ANTHROPIC_API_KEY":             "sk-ant-user",
	}

	t.Run("strips conflicting vars, writes 0600 settings file, routes all four model slots locally", func(t *testing.T) {
		pl := newPipeListener(45810)
		h := newTestHarness(t, dirtyEnv, ollama)
		h.deps.listen = func(string, string) (net.Listener, error) { return pl, nil }

		var settingsPath string
		var settingsEnv map[string]string
		h.onRun = func(inv toolInvocation) {
			if len(inv.Args) < 2 || inv.Args[0] != "--settings" {
				t.Errorf("expected --settings FILE in args, got %q", inv.Args)
				return
			}
			settingsPath = inv.Args[1]
			raw, err := os.ReadFile(settingsPath)
			if err != nil {
				t.Errorf("read settings file: %v", err)
				return
			}
			var parsed struct {
				Env map[string]string `json:"env"`
			}
			if err := json.Unmarshal(raw, &parsed); err != nil {
				t.Errorf("unmarshal settings file: %v", err)
				return
			}
			settingsEnv = parsed.Env

			// Send requests for all four Claude Code model slots through the real proxy.
			// With -cloud=off, any request routed to cloud returns 503 with X-AllRouter-Route=trustedrouter.
			e := envToMap(inv.Env)
			client := &http.Client{Transport: &http.Transport{DialContext: pl.DialContext}}
			for _, slot := range [][2]string{
				{"ANTHROPIC_DEFAULT_SONNET_MODEL", "claude-sonnet-5-5"},
				{"ANTHROPIC_DEFAULT_OPUS_MODEL", "claude-opus-5-5"},
				{"ANTHROPIC_DEFAULT_FABLE_MODEL", "claude-fable-5-1"},
				{"ANTHROPIC_SMALL_FAST_MODEL", "qwen3"},
			} {
				model := e[slot[0]]
				if model == "" {
					model = slot[1]
				}
				req, _ := http.NewRequest("POST", e["ANTHROPIC_BASE_URL"]+"/v1/messages",
					strings.NewReader(`{"model":"`+model+`","max_tokens":9,"messages":[{"role":"user","content":"hi"}]}`))
				req.Header.Set("Authorization", "Bearer "+e["ANTHROPIC_AUTH_TOKEN"])
				resp, err := client.Do(req)
				if err != nil {
					t.Errorf("%s request failed: %v", slot[0], err)
					continue
				}
				resp.Body.Close()
				if route := resp.Header.Get("X-AllRouter-Route"); route != "local" {
					t.Errorf("%s=%q (model %q) routed to %q, want local", slot[0], e[slot[0]], model, route)
				}
			}
		}

		if err := runWithDeps([]string{"claude", "-cloud=off", "-tr-api-key", "k"}, "v1", h.deps); err != nil {
			t.Fatalf("runWithDeps() error = %v", err)
		}
		if _, err := os.Stat(settingsPath); !os.IsNotExist(err) {
			t.Fatalf("settings file %q still exists after tool exit", settingsPath)
		}
		if _, err := os.Stat(filepath.Dir(settingsPath)); !os.IsNotExist(err) {
			t.Fatalf("settings temp dir still exists after tool exit")
		}

		e := envToMap(h.invoked.Env)
		for k := range dirtyEnv {
			if _, present := e[k]; present {
				t.Errorf("env still has %s=%q", k, e[k])
			}
			v, inSettings := settingsEnv[k]
			if !inSettings || v != "" {
				t.Errorf("settings.env[%q] = %q (present=%v), want empty string", k, v, inSettings)
			}
		}
		for _, k := range []string{
			"ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL",
			"ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_FABLE_MODEL",
		} {
			if e[k] != "qwen3" || settingsEnv[k] != "qwen3" {
				t.Errorf("%s: env=%q settings=%q, want qwen3", k, e[k], settingsEnv[k])
			}
		}
	})

	t.Run("user --settings after -- omits ours and prints one-line note", func(t *testing.T) {
		for _, userArgs := range [][]string{
			{"--settings", "/tmp/my-settings.json", "-p", "hi"},
			{"--settings=/tmp/my-settings.json"},
		} {
			h := newTestHarness(t, dirtyEnv, ollama)
			args := append([]string{"claude", "--"}, userArgs...)
			if err := runWithDeps(args, "v1", h.deps); err != nil {
				t.Fatalf("runWithDeps(%v) error = %v", userArgs, err)
			}
			if !reflect.DeepEqual(h.invoked.Args, userArgs) {
				t.Fatalf("Args = %q, want %q (without our --settings)", h.invoked.Args, userArgs)
			}
			if !strings.Contains(h.stderr.String(), "using your --settings") {
				t.Fatalf("stderr missing user --settings notice:\n%s", h.stderr.String())
			}
		}
	})
}

func TestNoProxyExemptsLoopbackAndProxyHost(t *testing.T) {
	ollama := ollamaSingleModelRT("qwen3:8b", 65536, 65536, []string{"completion", "tools"})
	for _, tool := range []string{"claude", "codex"} {
		h := newTestHarness(t, map[string]string{
			"HTTPS_PROXY": "http://corp:3128",
			"HTTP_PROXY":  "http://corp:3128",
			"NO_PROXY":    ".corp.example",
			"no_proxy":    ".internal.example",
		}, ollama)
		if err := runWithDeps([]string{tool}, "v1", h.deps); err != nil {
			t.Fatalf("%s error = %v", tool, err)
		}
		e := envToMap(h.invoked.Env)
		for _, key := range []string{"NO_PROXY", "no_proxy"} {
			entries := strings.Split(e[key], ",")
			for _, want := range []string{".corp.example", ".internal.example", "127.0.0.1", "localhost", "::1"} {
				if !slices.Contains(entries, want) {
					t.Errorf("%s %s=%q missing %q", tool, key, e[key], want)
				}
			}
		}
	}

	// Custom host of a reused proxy is also added to NO_PROXY / no_proxy.
	rt := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		switch {
		case r.URL.Host == "mybox.local:8383" && r.URL.Path == "/healthz":
			return fakeJSONResp(r, 200, `{"ok":true,"local":true,"trustedrouter":false}`, map[string]string{"X-AllRouter-Proxy": "allrouter"}), nil
		case r.URL.Host == "mybox.local:8383" && r.URL.Path == "/stats":
			return fakeJSONResp(r, 200, `{"cloud_mode":"auto","local_servers":[{"url":"http://127.0.0.1:11434/v1"}]}`, nil), nil
		case r.URL.Host == "127.0.0.1:11434":
			return ollama.RoundTrip(r)
		}
		return nil, errors.New("connection refused")
	})
	h := newTestHarness(t, map[string]string{"HTTPS_PROXY": "http://corp:3128"}, rt)
	if err := runWithDeps([]string{"claude", "-listen", "mybox.local:8383", "-token", "tok"}, "v1", h.deps); err != nil {
		t.Fatal(err)
	}
	e := envToMap(h.invoked.Env)
	for _, key := range []string{"NO_PROXY", "no_proxy"} {
		if !slices.Contains(strings.Split(e[key], ","), "mybox.local") {
			t.Errorf("%s=%q missing mybox.local", key, e[key])
		}
	}
}

func TestLocalPrefixPinsSessionAndRefusesWithoutLocalServer(t *testing.T) {
	for _, tt := range []struct {
		name, model string
		extra       []string
	}{
		{"slash model name", "openai/gpt-oss-20b", nil},
		{"plain name with fallback", "qwen3", []string{"-burst-fallback-model", "z-ai/glm-5.4"}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			pl := newPipeListener(45820)
			h := newTestHarness(t, nil, ollamaSingleModelRT(tt.model, 65536, 65536, []string{"completion", "tools"}))
			h.deps.listen = func(string, string) (net.Listener, error) { return pl, nil }

			var gotRoute, gotReason string
			h.onRun = func(inv toolInvocation) {
				e := envToMap(inv.Env)
				if e["ANTHROPIC_MODEL"] != "local/"+tt.model {
					t.Errorf("ANTHROPIC_MODEL = %q, want local/%s", e["ANTHROPIC_MODEL"], tt.model)
				}
				client := &http.Client{Transport: &http.Transport{DialContext: pl.DialContext}}
				req, _ := http.NewRequest("POST", e["ANTHROPIC_BASE_URL"]+"/v1/messages",
					strings.NewReader(`{"model":"`+e["ANTHROPIC_MODEL"]+`","max_tokens":9,"messages":[{"role":"user","content":"private"}]}`))
				req.Header.Set("Authorization", "Bearer "+e["ANTHROPIC_AUTH_TOKEN"])
				resp, err := client.Do(req)
				if err != nil {
					t.Errorf("request error = %v", err)
					return
				}
				gotRoute = resp.Header.Get("X-AllRouter-Route")
				gotReason = resp.Header.Get("X-AllRouter-Reason")
				resp.Body.Close()
			}

			args := append([]string{
				"claude", "-model", "local/" + tt.model,
				"-tr-api-key", "k", "-tr-base-url", "http://127.0.0.1:1/v1", "-tr-catalog-url", "http://127.0.0.1:1/v1",
			}, tt.extra...)
			if err := runWithDeps(args, "v1", h.deps); err != nil {
				t.Fatalf("runWithDeps() error = %v", err)
			}
			// Even when the local upstream fails, local/ must stay forced local and never burst to cloud.
			if gotRoute != "local" || gotReason != "forced" {
				t.Fatalf("route=%q reason=%q, want local/forced", gotRoute, gotReason)
			}
			if strings.Contains(h.stderr.String(), "-burst-fallback-model") {
				t.Fatalf("stderr should not advise -burst-fallback-model for a local/-pinned model:\n%s", h.stderr.String())
			}
		})
	}

	t.Run("refuses when no local server exists", func(t *testing.T) {
		h := newTestHarness(t, map[string]string{"TRUSTEDROUTER_API_KEY": "k"}, roundTripFunc(func(*http.Request) (*http.Response, error) {
			return nil, errors.New("connection refused")
		}))
		err := runWithDeps([]string{"claude", "-no-autodetect", "-model", "local/openai/gpt-oss-20b"}, "v1", h.deps)
		if err == nil || !strings.Contains(err.Error(), "local") {
			t.Fatalf("err = %v, want clear refusal for local/ without a local server", err)
		}
		if h.invoked != nil {
			t.Fatal("tool must not be launched when local/ has no local server")
		}
	})
}

func TestContextWindowDetectedIndependentOfPort(t *testing.T) {
	for _, tt := range []struct {
		name, host, want, wantHint string
		args                       []string
		paths                      map[string]string
	}{
		{
			name:     "Ollama on 11500 via owned_by",
			host:     "127.0.0.1:11500",
			want:     "4096",
			wantHint: "OLLAMA_CONTEXT_LENGTH",
			args:     []string{"claude", "-local-url", "http://127.0.0.1:11500"},
			paths: map[string]string{
				"/v1/models": `{"object":"list","data":[{"id":"qwen3:8b","object":"model","created":1,"owned_by":"library"}]}`,
				"/api/tags":  `{"models":[{"name":"qwen3:8b"}]}`,
				"/api/ps":    `{"models":[{"name":"qwen3:8b","context_length":4096}]}`,
				"/api/show":  `{"capabilities":["completion","tools"]}`,
			},
		},
		{
			name:     "Ollama on 11501 via /api/version",
			host:     "127.0.0.1:11501",
			want:     "8192",
			wantHint: "OLLAMA_CONTEXT_LENGTH",
			args:     []string{"claude", "-local-url", "http://127.0.0.1:11501"},
			paths: map[string]string{
				"/v1/models":   `{"object":"list","data":[{"id":"me/qwen3:8b","owned_by":"me"}]}`,
				"/api/version": `{"version":"0.40.21"}`,
				"/api/tags":    `{"models":[{"name":"me/qwen3:8b"}]}`,
				"/api/ps":      `{"models":[{"name":"me/qwen3:8b","context_length":8192}]}`,
				"/api/show":    `{"capabilities":["completion","tools"]}`,
			},
		},
		{
			name:     "llama.cpp on 8000",
			host:     "127.0.0.1:8000",
			want:     "4096",
			wantHint: "llama-server with -c",
			args:     []string{"claude"},
			paths: map[string]string{
				"/v1/models": `{"data":[{"id":"q.gguf","owned_by":"llamacpp","meta":{"n_ctx_train":131072}}]}`,
				"/props":     `{"default_generation_settings":{"n_ctx":4096}}`,
			},
		},
		{
			name:     "vLLM on 8080",
			host:     "127.0.0.1:8080",
			want:     "8192",
			wantHint: "--max-model-len",
			args:     []string{"claude"},
			paths: map[string]string{
				"/v1/models": `{"data":[{"id":"Qwen/Qwen3","owned_by":"vllm","max_model_len":8192}]}`,
			},
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			h := newTestHarness(t, nil, roundTripFunc(func(r *http.Request) (*http.Response, error) {
				if r.URL.Host != tt.host {
					return nil, errors.New("connection refused")
				}
				if body, ok := tt.paths[r.URL.Path]; ok {
					return fakeJSONResp(r, 200, body, nil), nil
				}
				return fakeJSONResp(r, 404, `{}`, nil), nil
			}))
			if err := runWithDeps(tt.args, "v1", h.deps); err != nil {
				t.Fatalf("error = %v", err)
			}
			if got := envToMap(h.invoked.Env)["CLAUDE_CODE_MAX_CONTEXT_TOKENS"]; got != tt.want {
				t.Fatalf("CLAUDE_CODE_MAX_CONTEXT_TOKENS = %q, want %s\n%s", got, tt.want, h.stderr)
			}
			if !strings.Contains(h.stderr.String(), tt.wantHint) {
				t.Errorf("stderr missing %q warning hint:\n%s", tt.wantHint, h.stderr)
			}
		})
	}
}

func TestCodexUsesConfigModelSoUserModelFlagWins(t *testing.T) {
	for _, own := range [][]string{{"-m", "gpt-oss:20b", "fix tests"}, {"--model=gpt-oss:20b"}} {
		h := newTestHarness(t, nil, ollamaSingleModelRT("gpt-oss:20b", 65536, 65536, []string{"completion", "tools"}))
		if err := runWithDeps(append([]string{"codex", "--"}, own...), "v1", h.deps); err != nil {
			t.Fatal(err)
		}
		if !containsPair(h.invoked.Args, "-c", `model="gpt-oss:20b"`) {
			t.Fatalf("codex args missing -c model=\"gpt-oss:20b\": %q", h.invoked.Args)
		}
		n := 0
		for _, a := range h.invoked.Args {
			if a == "-m" || a == "--model" || strings.HasPrefix(a, "--model=") {
				n++
			}
		}
		if n != 1 {
			t.Errorf("codex gets the -m/--model option %d times: %q", n, h.invoked.Args)
		}
	}

	// Model name with quotes and backslashes is quoted for TOML.
	h := newTestHarness(t, nil, ollamaSingleModelRT(`odd"name\1`, 65536, 65536, []string{"completion", "tools"}))
	if err := runWithDeps([]string{"codex"}, "v1", h.deps); err != nil {
		t.Fatal(err)
	}
	if !containsPair(h.invoked.Args, "-c", `model="odd\"name\\1"`) {
		t.Fatalf("codex TOML model quoting failed: %q", h.invoked.Args)
	}
}

func TestLaunchSeedsLocalModelsBeforeFirstRequest(t *testing.T) {
	rt := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		switch r.URL.Host {
		case "127.0.0.1:1":
			if r.URL.Path == "/v1/models" {
				return fakeJSONResp(r, 200, `{"data":[{"id":"alpha-only","owned_by":"vllm","max_model_len":65536}]}`, nil), nil
			}
		case "127.0.0.1:2":
			if r.URL.Path == "/v1/models" {
				return fakeJSONResp(r, 200, `{"data":[{"id":"beta-only","owned_by":"vllm","max_model_len":65536}]}`, nil), nil
			}
		}
		return nil, errors.New("connection refused")
	})

	pl := newPipeListener(45830)
	h := newTestHarness(t, nil, rt)
	h.deps.listen = func(string, string) (net.Listener, error) { return pl, nil }

	var servers []struct {
		URL       string `json:"url"`
		Reachable bool   `json:"reachable"`
	}
	h.onRun = func(inv toolInvocation) {
		e := envToMap(inv.Env)
		client := &http.Client{Transport: &http.Transport{DialContext: pl.DialContext}}
		// First request asks for beta-only, which lives only on the second server.
		req, _ := http.NewRequest("POST", e["ANTHROPIC_BASE_URL"]+"/v1/messages",
			strings.NewReader(`{"model":"local/beta-only","max_tokens":9,"messages":[{"role":"user","content":"hi"}]}`))
		req.Header.Set("Authorization", "Bearer "+e["ANTHROPIC_AUTH_TOKEN"])
		resp, err := client.Do(req)
		if err != nil {
			t.Errorf("POST /v1/messages err = %v", err)
			return
		}
		resp.Body.Close()

		sreq, _ := http.NewRequest("GET", e["ANTHROPIC_BASE_URL"]+"/stats", nil)
		sreq.Header.Set("Authorization", "Bearer "+e["ANTHROPIC_AUTH_TOKEN"])
		sresp, err := client.Do(sreq)
		if err != nil {
			t.Errorf("GET /stats err = %v", err)
			return
		}
		defer sresp.Body.Close()
		var payload struct {
			LocalServers []struct {
				URL       string `json:"url"`
				Reachable bool   `json:"reachable"`
			} `json:"local_servers"`
		}
		if err := json.NewDecoder(sresp.Body).Decode(&payload); err != nil {
			t.Errorf("decode /stats: %v", err)
		}
		servers = payload.LocalServers
	}

	err := runWithDeps([]string{
		"claude", "-model", "local/beta-only",
		"-local-url", "http://127.0.0.1:1,http://127.0.0.1:2",
	}, "v1", h.deps)
	if err != nil {
		t.Fatalf("runWithDeps() err = %v", err)
	}
	if len(servers) != 2 {
		t.Fatalf("local_servers = %#v, want 2 entries", servers)
	}
	// Startup seeding must skip server 1 (alpha-only) and go straight to server 2 (beta-only).
	if !servers[0].Reachable || servers[1].Reachable {
		t.Fatalf("local_servers = %#v, want server 1 untouched (reachable=true) and server 2 tried (reachable=false)", servers)
	}
}

func TestLaunchStripsOwnSecretsForBothProducts(t *testing.T) {
	ollama := ollamaSingleModelRT("qwen3:32b", 65536, 131072, []string{"completion", "tools"})
	secretEnv := map[string]string{
		"TRUSTEDROUTER_API_KEY": "tr_perm_secret",
		"ALLROUTER_TOKEN":       "all_perm_secret",
		"BURSTY_TOKEN":          "bursty_perm_secret",
	}

	for _, prod := range []Brand{AllRouter, BurstyRouter} {
		t.Run(prod.Slug+"/claude", func(t *testing.T) {
			brand.Use(prod)
			t.Cleanup(func() { brand.Use(AllRouter) })

			h := newTestHarness(t, secretEnv, ollama)
			if err := runWithDeps([]string{"claude"}, "v1", h.deps); err != nil {
				t.Fatalf("err = %v", err)
			}
			env := envToMap(h.invoked.Env)
			for _, k := range []string{"TRUSTEDROUTER_API_KEY", "ALLROUTER_TOKEN", "BURSTY_TOKEN"} {
				if _, present := env[k]; present {
					t.Errorf("%s claude inherited %s=%q", prod.Slug, k, env[k])
				}
			}
			if tok := env["ANTHROPIC_AUTH_TOKEN"]; len(tok) != 48 || tok == "all_perm_secret" || tok == "bursty_perm_secret" {
				t.Errorf("ANTHROPIC_AUTH_TOKEN = %q, want fresh run token", tok)
			}
		})

		t.Run(prod.Slug+"/codex", func(t *testing.T) {
			brand.Use(prod)
			t.Cleanup(func() { brand.Use(AllRouter) })

			h := newTestHarness(t, secretEnv, ollama)
			if err := runWithDeps([]string{"codex"}, "v1", h.deps); err != nil {
				t.Fatalf("err = %v", err)
			}
			env := envToMap(h.invoked.Env)
			if _, present := env["TRUSTEDROUTER_API_KEY"]; present {
				t.Errorf("%s codex inherited TRUSTEDROUTER_API_KEY", prod.Slug)
			}
			keepKey, dropKey := "ALLROUTER_TOKEN", "BURSTY_TOKEN"
			if prod.Slug == BurstyRouter.Slug {
				keepKey, dropKey = "BURSTY_TOKEN", "ALLROUTER_TOKEN"
			}
			if _, present := env[dropKey]; present {
				t.Errorf("%s codex inherited %s", prod.Slug, dropKey)
			}
			if tok := env[keepKey]; len(tok) != 48 || tok == "all_perm_secret" || tok == "bursty_perm_secret" {
				t.Errorf("%s = %q, want fresh run token", keepKey, tok)
			}
		})
	}
}

func TestRunningProxyStateFileAndCloudKeyReuse(t *testing.T) {
	ollama := ollamaSingleModelRT("qwen3:32b", 65536, 131072, []string{"completion", "tools"})

	startRunning := func(t *testing.T, port int, stateFile, apiKey string) (*startedProxy, *pipeListener) {
		t.Helper()
		pl := newPipeListener(port)
		args := []string{
			"-listen", pl.Addr().String(),
			"-state-file", stateFile, "-config-file", "",
			"-local-url", "http://127.0.0.1:11434",
			"-tr-base-url", "http://127.0.0.1:1/v1", "-tr-catalog-url", "http://127.0.0.1:1/v1",
		}
		if apiKey != "" {
			args = append(args, "-tr-api-key", apiKey)
		}
		cfg, err := config.Parse(args, func(string) (string, bool) { return "", false }, io.Discard)
		if err != nil {
			t.Fatal(err)
		}
		deps := defaultDeps()
		deps.warmPricing = false
		deps.listen = func(string, string) (net.Listener, error) { return pl, nil }
		srv, err := startProxyServer(cfg, deps, nil)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = srv.stop() })
		return srv, pl
	}

	makeRT := func(addr string, pl *pipeListener) http.RoundTripper {
		pipeRT := &http.Transport{DialContext: pl.DialContext}
		return roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if r.URL.Host == addr {
				return pipeRT.RoundTrip(r)
			}
			return ollama.RoundTrip(r)
		})
	}

	t.Run("/stats exposes cloud_key fingerprint and empty without key", func(t *testing.T) {
		withKey, plWith := startRunning(t, 45840, "", "tr_key_alpha")
		withoutKey, plWithout := startRunning(t, 45841, "", "")

		for _, tc := range []struct {
			name string
			srv  *startedProxy
			pl   *pipeListener
			want string
		}{
			{"with key", withKey, plWith, (config.Config{TRAPIKey: "tr_key_alpha"}).CloudKeyFingerprint()},
			{"without key", withoutKey, plWithout, ""},
		} {
			client := &http.Client{Transport: &http.Transport{DialContext: tc.pl.DialContext}}
			resp, err := client.Get("http://" + tc.srv.addr + "/stats")
			if err != nil {
				t.Fatalf("%s GET /stats err = %v", tc.name, err)
			}
			var payload struct {
				CloudKey string `json:"cloud_key"`
			}
			err = json.NewDecoder(resp.Body).Decode(&payload)
			resp.Body.Close()
			if err != nil {
				t.Fatalf("%s decode: %v", tc.name, err)
			}
			if payload.CloudKey != tc.want {
				t.Fatalf("%s cloud_key = %q, want %q", tc.name, payload.CloudKey, tc.want)
			}
		}
	})

	t.Run("different state file starts separate proxy; equivalent relative path reuses", func(t *testing.T) {
		dir := t.TempDir()
		stateA := filepath.Join(dir, "a.json")
		stateB := filepath.Join(dir, "b.json")
		running, pl := startRunning(t, 45842, stateA, "tr_key_same")

		// Different state file via flag starts separate proxy.
		hDiffFlag := newTestHarness(t, nil, makeRT(running.addr, pl))
		if err := runWithDeps([]string{"claude", "-listen", running.addr, "-state-file", stateB}, "v1", hDiffFlag.deps); err != nil {
			t.Fatal(err)
		}
		if len(hDiffFlag.listenLog) != 1 {
			t.Fatalf("different -state-file should start separate proxy, listenLog=%v", hDiffFlag.listenLog)
		}

		// Different state file via env starts separate proxy.
		hDiffEnv := newTestHarness(t, map[string]string{"ALLROUTER_STATE_FILE": stateB}, makeRT(running.addr, pl))
		if err := runWithDeps([]string{"claude", "-listen", running.addr}, "v1", hDiffEnv.deps); err != nil {
			t.Fatal(err)
		}
		if len(hDiffEnv.listenLog) != 1 {
			t.Fatalf("different ALLROUTER_STATE_FILE should start separate proxy, listenLog=%v", hDiffEnv.listenLog)
		}

		// Same state file via non-clean path with matching settings reuses running proxy.
		sameUnclean := filepath.Join(dir, ".", "a.json")
		hSame := newTestHarness(t, nil, makeRT(running.addr, pl))
		args := []string{
			"claude", "-listen", running.addr, "-state-file", sameUnclean,
			"-local-url", "http://127.0.0.1:11434",
			"-tr-base-url", "http://127.0.0.1:1/v1", "-tr-catalog-url", "http://127.0.0.1:1/v1",
		}
		if err := runWithDeps(args, "v1", hSame.deps); err != nil {
			t.Fatal(err)
		}
		if len(hSame.listenLog) != 0 {
			t.Fatalf("same state file should reuse running proxy, listenLog=%v", hSame.listenLog)
		}
	})

	t.Run("cloud key mismatch starts separate proxy; matching or one-sided key reuses", func(t *testing.T) {
		runningWithKey, plWithKey := startRunning(t, 45843, "", "tr_key_one")
		runningNoKey, plNoKey := startRunning(t, 45844, "", "")

		cases := []struct {
			name        string
			srv         *startedProxy
			pl          *pipeListener
			envKey      string
			wantPrivate bool
		}{
			{"different keys start separate proxy", runningWithKey, plWithKey, "tr_key_two", true},
			{"same key reuses running proxy", runningWithKey, plWithKey, "tr_key_one", false},
			{"only running copy has key reuses", runningWithKey, plWithKey, "", false},
			{"only launcher has key reuses", runningNoKey, plNoKey, "tr_key_two", false},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				env := map[string]string{}
				if tc.envKey != "" {
					env["TRUSTEDROUTER_API_KEY"] = tc.envKey
				}
				h := newTestHarness(t, env, makeRT(tc.srv.addr, tc.pl))
				if err := runWithDeps([]string{"claude", "-listen", tc.srv.addr}, "v1", h.deps); err != nil {
					t.Fatalf("err = %v", err)
				}
				gotPrivate := len(h.listenLog) == 1
				if gotPrivate != tc.wantPrivate {
					t.Fatalf("started separate proxy = %v, want %v (listenLog=%v)", gotPrivate, tc.wantPrivate, h.listenLog)
				}
			})
		}
	})
}

func TestUnknownContextWindowNoteAndUserOverride(t *testing.T) {
	unknownCtxRT := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.URL.Host != "127.0.0.1:8080" {
			return nil, errors.New("connection refused")
		}
		switch r.URL.Path {
		case "/v1/models":
			return fakeJSONResp(r, 200, `{"data":[{"id":"qwen.gguf","owned_by":"llamacpp","meta":{"n_ctx_train":131072}}]}`, nil), nil
		case "/props":
			return fakeJSONResp(r, 404, `{}`, nil), nil
		}
		return fakeJSONResp(r, 404, `{}`, nil), nil
	})

	for _, prod := range []Brand{AllRouter, BurstyRouter} {
		t.Run(prod.Slug+"/claude prints note", func(t *testing.T) {
			brand.Use(prod)
			t.Cleanup(func() { brand.Use(AllRouter) })

			h := newTestHarness(t, nil, unknownCtxRT)
			if err := runWithDeps([]string{"claude"}, "v1", h.deps); err != nil {
				t.Fatal(err)
			}
			want := "note: this server doesn't say how much context the model has. Set it: CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768 " + prod.Slug + " claude"
			if !strings.Contains(h.stderr.String(), want) {
				t.Fatalf("stderr missing %q:\n%s", want, h.stderr.String())
			}
			if lines := nonEmptyLines(h.stderr.String()); len(lines) > 3 {
				t.Fatalf("stderr has %d lines, want <= 3:\n%s", len(lines), h.stderr.String())
			}
		})

		t.Run(prod.Slug+"/codex prints note", func(t *testing.T) {
			brand.Use(prod)
			t.Cleanup(func() { brand.Use(AllRouter) })

			h := newTestHarness(t, nil, unknownCtxRT)
			if err := runWithDeps([]string{"codex"}, "v1", h.deps); err != nil {
				t.Fatal(err)
			}
			want := "note: this server doesn't say how much context the model has. Set it: " + prod.Slug + " codex -- -c model_context_window=32768"
			if !strings.Contains(h.stderr.String(), want) {
				t.Fatalf("stderr missing %q:\n%s", want, h.stderr.String())
			}
			if lines := nonEmptyLines(h.stderr.String()); len(lines) > 3 {
				t.Fatalf("stderr has %d lines, want <= 3:\n%s", len(lines), h.stderr.String())
			}
		})
	}

	t.Run("claude user-set CLAUDE_CODE_MAX_CONTEXT_TOKENS suppresses note and reaches settings file", func(t *testing.T) {
		h := newTestHarness(t, map[string]string{"CLAUDE_CODE_MAX_CONTEXT_TOKENS": "32768"}, unknownCtxRT)
		var settingsEnv map[string]string
		h.onRun = func(inv toolInvocation) {
			raw, err := os.ReadFile(inv.Args[1])
			if err != nil {
				t.Errorf("read settings file: %v", err)
				return
			}
			var parsed struct {
				Env map[string]string `json:"env"`
			}
			if err := json.Unmarshal(raw, &parsed); err != nil {
				t.Errorf("unmarshal settings file: %v", err)
				return
			}
			settingsEnv = parsed.Env
		}
		if err := runWithDeps([]string{"claude"}, "v1", h.deps); err != nil {
			t.Fatal(err)
		}
		if strings.Contains(h.stderr.String(), "this server doesn't say") {
			t.Fatalf("stderr printed unknown-context note despite user env:\n%s", h.stderr.String())
		}
		if got := envToMap(h.invoked.Env)["CLAUDE_CODE_MAX_CONTEXT_TOKENS"]; got != "32768" {
			t.Fatalf("env CLAUDE_CODE_MAX_CONTEXT_TOKENS = %q, want 32768", got)
		}
		if got := settingsEnv["CLAUDE_CODE_MAX_CONTEXT_TOKENS"]; got != "32768" {
			t.Fatalf("settings.env CLAUDE_CODE_MAX_CONTEXT_TOKENS = %q, want 32768", got)
		}
	})

	t.Run("codex user-set model_context_window suppresses note", func(t *testing.T) {
		for _, extra := range [][]string{
			{"--", "-c", "model_context_window=32768"},
			{"--", "-c=model_context_window=32768"},
			{"--", "--config", "model_context_window=32768"},
			{"--", "--config=model_context_window=32768"},
		} {
			h := newTestHarness(t, nil, unknownCtxRT)
			if err := runWithDeps(append([]string{"codex"}, extra...), "v1", h.deps); err != nil {
				t.Fatalf("args %v err = %v", extra, err)
			}
			if strings.Contains(h.stderr.String(), "this server doesn't say") {
				t.Fatalf("args %v printed unknown-context note:\n%s", extra, h.stderr.String())
			}
		}
	})

	t.Run("unknown context plus unmapped cloud note stays within three lines", func(t *testing.T) {
		h := newTestHarness(t, map[string]string{"TRUSTEDROUTER_API_KEY": "tr_key"}, unknownCtxRT)
		if err := runWithDeps([]string{"claude"}, "v1", h.deps); err != nil {
			t.Fatal(err)
		}
		out := h.stderr.String()
		if lines := nonEmptyLines(out); len(lines) > 3 {
			t.Fatalf("stderr has %d lines, want <= 3:\n%s", len(lines), out)
		}
		if !strings.Contains(out, "-burst-fallback-model") || !strings.Contains(out, "CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768") {
			t.Fatalf("stderr missing one of the two notes:\n%s", out)
		}
	})

	t.Run("explicit cloud model does not print local unknown-context note", func(t *testing.T) {
		h := newTestHarness(t, map[string]string{"TRUSTEDROUTER_API_KEY": "tr_key"}, unknownCtxRT)
		if err := runWithDeps([]string{"claude", "-model", "openai/gpt-4o"}, "v1", h.deps); err != nil {
			t.Fatal(err)
		}
		if strings.Contains(h.stderr.String(), "this server doesn't say") {
			t.Fatalf("cloud model printed local unknown-context note:\n%s", h.stderr.String())
		}
	})
}

func TestReusingRunningProxyOmitsLocalOnlyNote(t *testing.T) {
	ollama := ollamaSingleModelRT("qwen3:32b", 65536, 131072, []string{"completion", "tools"})

	startRunning := func(t *testing.T, port int, extra ...string) (*startedProxy, *pipeListener) {
		t.Helper()
		pl := newPipeListener(port)
		args := append([]string{
			"-listen", pl.Addr().String(),
			"-state-file", "", "-config-file", "",
			"-local-url", "http://127.0.0.1:11434",
			"-tr-api-key", "k", "-tr-base-url", "http://127.0.0.1:1/v1", "-tr-catalog-url", "http://127.0.0.1:1/v1",
		}, extra...)
		cfg, err := config.Parse(args, func(string) (string, bool) { return "", false }, io.Discard)
		if err != nil {
			t.Fatal(err)
		}
		deps := defaultDeps()
		deps.warmPricing = false
		deps.listen = func(string, string) (net.Listener, error) { return pl, nil }
		srv, err := startProxyServer(cfg, deps, nil)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = srv.stop() })
		return srv, pl
	}

	makeRT := func(addr string, pl *pipeListener) http.RoundTripper {
		pipeRT := &http.Transport{DialContext: pl.DialContext}
		return roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if r.URL.Host == addr {
				return pipeRT.RoundTrip(r)
			}
			return ollama.RoundTrip(r)
		})
	}

	t.Run("reusing running proxy with burst fallback does not suggest one", func(t *testing.T) {
		running, pl := startRunning(t, 45850, "-burst-fallback-model", "openai/gpt-4o-mini")
		h := newTestHarness(t, nil, makeRT(running.addr, pl))
		if err := runWithDeps([]string{"claude", "-listen", running.addr}, "v1", h.deps); err != nil {
			t.Fatalf("runWithDeps() error = %v", err)
		}
		if len(h.listenLog) != 0 {
			t.Fatalf("expected reuse of running proxy, listenLog=%v", h.listenLog)
		}
		if strings.Contains(h.stderr.String(), "-burst-fallback-model") {
			t.Fatalf("reusing running proxy should not suggest a setting that it may have:\n%s", h.stderr.String())
		}
	})

	t.Run("starting own proxy suggests a fallback when the cloud has none", func(t *testing.T) {
		h := newTestHarness(t, map[string]string{"TRUSTEDROUTER_API_KEY": "tr_key"}, ollama)
		if err := runWithDeps([]string{"claude"}, "v1", h.deps); err != nil {
			t.Fatalf("runWithDeps() error = %v", err)
		}
		if len(h.listenLog) != 1 {
			t.Fatalf("expected embedded proxy, listenLog=%v", h.listenLog)
		}
		if !strings.Contains(h.stderr.String(), "to let long or failed requests for qwen3:32b use the cloud, pass -burst-fallback-model") {
			t.Fatalf("embedded proxy missing local-only note:\n%s", h.stderr.String())
		}
	})
}

func TestLaunchRedactsLocalURLCredentialsAndStripsChildEnv(t *testing.T) {
	t.Run("fallback locals[0].URL in launch summary hides credentials", func(t *testing.T) {
		rt := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if r.URL.Host != "127.0.0.1:1234" {
				return nil, errors.New("connection refused")
			}
			switch r.URL.Path {
			case "/v1/models":
				return fakeJSONResp(r, 200, `{"data":[{"id":"local-llm"}]}`, nil), nil
			case "/api/v0/models":
				return fakeJSONResp(r, 200, `{"data":[{"id":"local-llm","type":"llm","loaded_context_length":65536,"capabilities":["tool_use"]}]}`, nil), nil
			}
			return fakeJSONResp(r, 404, `{}`, nil), nil
		})
		// Choosing an explicit cloud model leaves choice.ServerURL empty so
		// printLaunchSummary falls back to locals[0].URL.
		h := newTestHarness(t, map[string]string{
			"ALLROUTER_LOCAL_URL":   "http://alice:secretpw@127.0.0.1:1234",
			"TRUSTEDROUTER_API_KEY": "tr_key",
		}, rt)
		if err := runWithDeps([]string{"claude", "-model", "openai/gpt-4o"}, "v1", h.deps); err != nil {
			t.Fatalf("runWithDeps() error = %v", err)
		}
		out := h.stderr.String()
		if strings.Contains(out, "alice") || strings.Contains(out, "secretpw") {
			t.Fatalf("launch summary leaked credentials:\n%s", out)
		}
		if !strings.Contains(out, "http://127.0.0.1:1234/v1") {
			t.Fatalf("launch summary missing redacted local URL:\n%s", out)
		}
	})

	t.Run("strips brand URL vars with userinfo from child env and keeps plain ones", func(t *testing.T) {
		ollama := ollamaSingleModelRT("qwen3:32b", 65536, 131072, []string{"completion", "tools"})
		credEnv := map[string]string{
			"ALLROUTER_LOCAL_URL":      "http://alice:pw1@127.0.0.1:11434",
			"BURSTY_LOCAL_URL":         "http://127.0.0.1:11434,http://bob:pw2@127.0.0.1:1234",
			"ALLROUTER_TR_BASE_URL":    "https://carol:pw3@tr.example/v1",
			"BURSTY_TR_BASE_URL":       "https://useronly@tr.example/v1",
			"ALLROUTER_TR_CATALOG_URL": "https://:pw4@catalog.example/v1",
			"BURSTY_TR_CATALOG_URL":    "https://dave:pw5@catalog.example/v1",
		}
		plainEnv := map[string]string{
			"ALLROUTER_LOCAL_URL":      "http://127.0.0.1:11434,http://127.0.0.1:1234",
			"BURSTY_LOCAL_URL":         "http://127.0.0.1:11434/v1",
			"ALLROUTER_TR_BASE_URL":    "https://api.trustedrouter.com/v1",
			"BURSTY_TR_BASE_URL":       "HTTP://127.0.0.1:9000/v1",
			"ALLROUTER_TR_CATALOG_URL": "https://trustedrouter.com/v1",
			"BURSTY_TR_CATALOG_URL":    "https://trustedrouter.com/v1",
		}

		for _, prod := range []Brand{AllRouter, BurstyRouter} {
			for _, tool := range []string{"claude", "codex"} {
				t.Run(prod.Slug+"/"+tool+"/strips credentials", func(t *testing.T) {
					brand.Use(prod)
					t.Cleanup(func() { brand.Use(AllRouter) })

					// The other program's settings are not read, so they may be broken.
					credEnv, other := maps.Clone(credEnv), "BURSTY_TR_CATALOG_URL"
					if prod == BurstyRouter {
						other = "ALLROUTER_TR_CATALOG_URL"
					}
					credEnv[other] = "https://dave:sec%zz@catalog.example/v1"
					h := newTestHarness(t, credEnv, ollama)
					if err := runWithDeps([]string{tool, "-local-url", "http://127.0.0.1:11434"}, "v1", h.deps); err != nil {
						t.Fatalf("err = %v", err)
					}
					env := envToMap(h.invoked.Env)
					for k := range credEnv {
						if v, present := env[k]; present {
							t.Errorf("%s %s inherited %s=%q", prod.Slug, tool, k, v)
						}
					}
				})

				t.Run(prod.Slug+"/"+tool+"/keeps plain URLs", func(t *testing.T) {
					brand.Use(prod)
					t.Cleanup(func() { brand.Use(AllRouter) })

					h := newTestHarness(t, plainEnv, ollama)
					if err := runWithDeps([]string{tool, "-local-url", "http://127.0.0.1:11434"}, "v1", h.deps); err != nil {
						t.Fatalf("err = %v", err)
					}
					env := envToMap(h.invoked.Env)
					for k, want := range plainEnv {
						if got := env[k]; got != want {
							t.Errorf("%s %s env[%s] = %q, want %q", prod.Slug, tool, k, got, want)
						}
					}
				})
			}
		}
	})
}

func TestLaunchRefusesABrokenCloudAddress(t *testing.T) {
	for _, bad := range []string{" ", "htps://me:samplepw@tr.example/v1"} {
		for _, name := range []string{"ALLROUTER_TR_BASE_URL", "ALLROUTER_TR_CATALOG_URL"} {
			// Even asking for a running copy would be too much: it would answer with its own address.
			h := newTestHarness(t, map[string]string{name: bad, "TRUSTEDROUTER_API_KEY": "tr_key"}, roundTripFunc(func(r *http.Request) (*http.Response, error) {
				t.Errorf("%s=%q: asked %s", name, bad, r.URL)
				return nil, errors.New("not expected")
			}))
			err := runWithDeps([]string{"claude", "-model", "vendor/m"}, "v1", h.deps)
			if err == nil || !strings.HasPrefix(err.Error(), "-tr-") || strings.Contains(err.Error(), "samplepw") {
				t.Errorf("%s=%q: err = %v", name, bad, err)
			}
			if h.invoked != nil {
				t.Errorf("%s=%q: started %s", name, bad, h.invoked.Path)
			}
		}
	}
}

func TestReuseRunningProxyRestoresLocalCredentials(t *testing.T) {
	// Serve an authenticated local server over an in-memory pipeListener so Go's
	// real http.Transport encodes Basic auth on the wire.
	localPL := newPipeListener(45861)
	localMux := http.NewServeMux()
	localMux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		user, pass, ok := r.BasicAuth()
		if !ok || user != "alice" || pass != "secretpw" {
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = io.WriteString(w, `{"error":"unauthorized"}`)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"data":[{"id":"private-coder","owned_by":"vllm","max_model_len":65536}]}`)
	})
	localSrv := &http.Server{Handler: localMux}
	go func() { _ = localSrv.Serve(localPL) }()
	t.Cleanup(func() { _ = localSrv.Close() })

	// Start a real proxy configured with the same credentials; its /stats
	// returns local_servers with credentials stripped.
	proxyPL := newPipeListener(45860)
	localURLWithCreds := "http://alice:secretpw@" + localPL.Addr().String()
	cfg, err := config.Parse([]string{
		"-listen", proxyPL.Addr().String(),
		"-state-file", "", "-config-file", "",
		"-local-url", localURLWithCreds,
	}, func(string) (string, bool) { return "", false }, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	pDeps := defaultDeps()
	pDeps.warmPricing = false
	pDeps.listen = func(string, string) (net.Listener, error) { return proxyPL, nil }
	running, err := startProxyServer(cfg, pDeps, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = running.stop() })

	rt := &http.Transport{
		DisableKeepAlives: true,
		DialContext: func(ctx context.Context, network, addr string) (net.Conn, error) {
			switch addr {
			case proxyPL.Addr().String():
				return proxyPL.DialContext(ctx, network, addr)
			case localPL.Addr().String():
				return localPL.DialContext(ctx, network, addr)
			}
			return nil, errors.New("connection refused")
		},
	}

	h := newTestHarness(t, map[string]string{
		"ALLROUTER_LOCAL_URL": localURLWithCreds,
	}, rt)
	if err := runWithDeps([]string{"claude", "-listen", running.addr, "-state-file", ""}, "v1", h.deps); err != nil {
		t.Fatalf("runWithDeps() error = %v\nstderr:\n%s", err, h.stderr.String())
	}
	if len(h.listenLog) != 0 {
		t.Fatalf("expected reuse of running proxy, listenLog=%v", h.listenLog)
	}
	env := envToMap(h.invoked.Env)
	if env["ANTHROPIC_BASE_URL"] != "http://"+running.addr {
		t.Fatalf("ANTHROPIC_BASE_URL = %q, want http://%s", env["ANTHROPIC_BASE_URL"], running.addr)
	}
	if env["ANTHROPIC_MODEL"] != "private-coder" {
		t.Fatalf("ANTHROPIC_MODEL = %q, want private-coder", env["ANTHROPIC_MODEL"])
	}
	if _, leaked := env["ALLROUTER_LOCAL_URL"]; leaked {
		t.Fatal("ALLROUTER_LOCAL_URL with credentials leaked into child env")
	}
	if out := h.stderr.String(); strings.Contains(out, "alice") || strings.Contains(out, "secretpw") {
		t.Fatalf("stderr leaked credentials:\n%s", out)
	}
}

func TestSharedModelUsesSmallestKnownContextWindow(t *testing.T) {
	// Server 1 (Ollama, richer metadata: tools=yes, max=131072) reports 65536
	// for shared-coder and also carries a non-tool model to confirm tools=yes
	// from Ollama is preserved when merging.
	// Server 2 (vLLM, less metadata) reports 4096 for shared-coder.
	makeRT := func(ollamaCtx, vllmCtx int) http.RoundTripper {
		return roundTripFunc(func(r *http.Request) (*http.Response, error) {
			switch r.URL.Host {
			case "127.0.0.1:11434":
				switch r.URL.Path {
				case "/v1/models":
					return fakeJSONResp(r, 200, `{"data":[{"id":"shared-coder"},{"id":"chat-only"}]}`, nil), nil
				case "/api/tags":
					return fakeJSONResp(r, 200, `{"models":[{"name":"shared-coder"},{"name":"chat-only"}]}`, nil), nil
				case "/api/ps":
					if ollamaCtx > 0 {
						body, _ := json.Marshal(map[string]any{"models": []map[string]any{
							{"name": "shared-coder", "context_length": ollamaCtx},
							{"name": "chat-only", "context_length": 65536},
						}})
						return fakeJSONResp(r, 200, string(body), nil), nil
					}
					return fakeJSONResp(r, 200, `{"models":[]}`, nil), nil
				case "/api/show":
					var req struct{ Model string }
					_ = json.NewDecoder(r.Body).Decode(&req)
					if req.Model == "chat-only" {
						return fakeJSONResp(r, 200, `{"capabilities":["completion"],"model_info":{"qwen3.context_length":131072}}`, nil), nil
					}
					return fakeJSONResp(r, 200, `{"capabilities":["completion","tools"],"model_info":{"qwen3.context_length":131072}}`, nil), nil
				}
			case "127.0.0.1:8000":
				if r.URL.Path == "/v1/models" {
					item := map[string]any{"id": "shared-coder", "owned_by": "vllm"}
					if vllmCtx > 0 {
						item["max_model_len"] = vllmCtx
					}
					body, _ := json.Marshal(map[string]any{"data": []any{item}})
					return fakeJSONResp(r, 200, string(body), nil), nil
				}
			}
			return nil, errors.New("connection refused")
		})
	}

	orders := []struct {
		name string
		urls string
	}{
		{"richer-larger first", "http://127.0.0.1:11434,http://127.0.0.1:8000"},
		{"smaller-leaner first", "http://127.0.0.1:8000,http://127.0.0.1:11434"},
	}

	for _, ord := range orders {
		t.Run(ord.name+"/claude", func(t *testing.T) {
			h := newTestHarness(t, nil, makeRT(65536, 4096))
			var settingsCtx string
			h.onRun = func(inv toolInvocation) {
				raw, err := os.ReadFile(inv.Args[1])
				if err != nil {
					t.Errorf("read settings: %v", err)
					return
				}
				var parsed struct {
					Env map[string]string `json:"env"`
				}
				if err := json.Unmarshal(raw, &parsed); err != nil {
					t.Errorf("unmarshal settings: %v", err)
					return
				}
				settingsCtx = parsed.Env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"]
			}
			if err := runWithDeps([]string{"claude", "-local-url", ord.urls}, "v1", h.deps); err != nil {
				t.Fatalf("claude err = %v", err)
			}
			env := envToMap(h.invoked.Env)
			if env["ANTHROPIC_MODEL"] != "shared-coder" {
				t.Fatalf("ANTHROPIC_MODEL = %q, want shared-coder (tools=yes preserved)", env["ANTHROPIC_MODEL"])
			}
			if env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] != "4096" || settingsCtx != "4096" {
				t.Fatalf("context env=%q settings=%q, want 4096", env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], settingsCtx)
			}
			if !strings.Contains(h.stderr.String(), "4096 token") {
				t.Fatalf("stderr missing 4096 context warning:\n%s", h.stderr.String())
			}
		})

		t.Run(ord.name+"/codex", func(t *testing.T) {
			h := newTestHarness(t, nil, makeRT(65536, 4096))
			if err := runWithDeps([]string{"codex", "-local-url", ord.urls}, "v1", h.deps); err != nil {
				t.Fatalf("codex err = %v", err)
			}
			if !containsPair(h.invoked.Args, "-c", `model="shared-coder"`) {
				t.Fatalf("codex args missing model=shared-coder: %q", h.invoked.Args)
			}
			if !containsPair(h.invoked.Args, "-c", "model_context_window=4096") {
				t.Fatalf("codex args = %q, want -c model_context_window=4096", h.invoked.Args)
			}
		})

		t.Run(ord.name+"/unloaded richer server still keeps tools and uses known smaller window", func(t *testing.T) {
			h := newTestHarness(t, nil, makeRT(0, 4096))
			if err := runWithDeps([]string{"claude", "-local-url", ord.urls}, "v1", h.deps); err != nil {
				t.Fatalf("claude err = %v", err)
			}
			env := envToMap(h.invoked.Env)
			if env["ANTHROPIC_MODEL"] != "shared-coder" || env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] != "4096" {
				t.Fatalf("model=%q ctx=%q, want shared-coder / 4096", env["ANTHROPIC_MODEL"], env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"])
			}
			if !strings.Contains(h.stderr.String(), "max 131072") {
				t.Fatalf("stderr missing richer server max context 131072:\n%s", h.stderr.String())
			}
		})
	}
}

func TestSmallestServerSetsTheContextWindow(t *testing.T) {
	for name, small := range map[string]string{
		"same model with a tag": `{"id":"q:latest","owned_by":"vllm","max_model_len":4096}`,
		"only a maximum":        `{"id":"q","owned_by":"vllm","max_context_length":4096}`,
	} {
		t.Run(name, func(t *testing.T) {
			rt := roundTripFunc(func(r *http.Request) (*http.Response, error) {
				if r.URL.Path != "/v1/models" {
					return fakeJSONResp(r, 404, `{}`, nil), nil
				}
				if r.URL.Host == "127.0.0.1:8001" {
					return fakeJSONResp(r, 200, `{"data":[`+small+`]}`, nil), nil
				}
				return fakeJSONResp(r, 200, `{"data":[{"id":"q","owned_by":"vllm","max_model_len":65536}]}`, nil), nil
			})
			for _, model := range []string{"q", "q:latest"} {
				h := newTestHarness(t, nil, rt)
				if err := runWithDeps([]string{"codex", "-model", model, "-local-url", "http://127.0.0.1:8000,http://127.0.0.1:8001"}, "v1", h.deps); err != nil {
					t.Fatalf("runWithDeps() error = %v", err)
				}
				if !slices.Contains(h.invoked.Args, "model_context_window=4096") {
					t.Fatalf("-model %s: args = %q, want the smaller server's 4096", model, h.invoked.Args)
				}
			}
		})
	}
}

func TestRestoreLocalCredentialsKeepsUsersOfOneAddressApart(t *testing.T) {
	configured := []string{"http://alice:pw1@127.0.0.1:8000", "http://alice:pw1@127.0.0.1:8000/v1", "http://bob:pw2@127.0.0.1:8000", "127.0.0.1:9000"}
	probed := []string{"http://127.0.0.1:8000/v1", "http://127.0.0.1:8000/v1", "http://127.0.0.1:7000/v1"}
	want := []string{configured[0], configured[2], probed[2]}
	if got := restoreLocalCredentials(probed, configured); !slices.Equal(got, want) {
		t.Fatalf("restoreLocalCredentials() = %q, want %q", got, want)
	}
}

func TestVersionNeedsNoValidSettings(t *testing.T) {
	for _, arg := range []string{"version", "-version", "--version"} {
		h := newTestHarness(t, map[string]string{"ALLROUTER_LOCAL_SLOW_AFTER": "soon"}, nil)
		if err := runWithDeps([]string{arg}, "v1.2.3", h.deps); err != nil || strings.TrimSpace(h.stdout.String()) != "v1.2.3" {
			t.Fatalf("%s: err=%v stdout=%q", arg, err, h.stdout.String())
		}
	}
}

func TestLocalModelWithAClaudeNameStaysLocal(t *testing.T) {
	const plain, full = "claude-sonnet-5", "anthropic/claude-sonnet-5"
	for _, tc := range []struct {
		model string // on the local server
		args  []string
		want  string // the model that the tool asks for
		hint  bool   // that -burst-fallback-model lets it use the cloud
	}{
		{plain, []string{"claude"}, "local/" + plain, false},
		{full, []string{"claude"}, "local/" + full, false},
		{plain, []string{"claude", "-model", plain}, "local/" + plain, false},
		{plain, []string{"claude", "-model", "local/" + plain}, "local/" + plain, false},
		{plain, []string{"claude", "-burst-fallback-model", "z-ai/glm-5.4"}, "local/" + plain, false},
		{plain, []string{"claude", "-model", plain, "-alias", "claude-*=" + plain}, plain, false},
		{plain, []string{"codex"}, plain, true}, // /v1/responses has no special names
	} {
		h := newTestHarness(t, map[string]string{"TRUSTEDROUTER_API_KEY": "tr_key"},
			ollamaSingleModelRT(tc.model, 65536, 131072, []string{"completion", "tools"}))
		if err := runWithDeps(tc.args, "v1", h.deps); err != nil {
			t.Fatalf("%q: runWithDeps() error = %v", tc.args, err)
		}
		got := envToMap(h.invoked.Env)["ANTHROPIC_MODEL"]
		if tc.args[0] == "codex" {
			for _, arg := range h.invoked.Args {
				if name, ok := strings.CutPrefix(arg, "model="); ok {
					got = strings.Trim(name, `"`)
				}
			}
		}
		hint := strings.Contains(h.stderr.String(), "-burst-fallback-model")
		if hint && !strings.Contains(h.stderr.String(), "requests for "+got+" use the cloud, pass -burst-fallback-model") {
			t.Errorf("%q: the hint is not about %q:\n%s", tc.args, got, h.stderr.String())
		}
		if got != tc.want || hint != tc.hint {
			t.Errorf("%q: model = %q, hint = %v, want %q, %v:\n%s", tc.args, got, hint, tc.want, tc.hint, h.stderr.String())
		}
	}
}

func TestLauncherFilesHaveTheProgramsName(t *testing.T) {
	for _, b := range []brand.Brand{brand.AllRouter, brand.BurstyRouter} {
		brand.Use(b)
		t.Cleanup(func() { brand.Use(brand.AllRouter) })
		dir := t.TempDir()
		foreign := []string{"claude.log", "codex.log", "last-models.json"} // someone else's
		for _, name := range foreign {
			if err := os.WriteFile(filepath.Join(dir, name), []byte("keep"), 0o600); err != nil {
				t.Fatal(err)
			}
		}
		for _, tool := range []string{"claude", "codex"} {
			h := newTestHarness(t, nil, ollamaSingleModelRT("qwen3:32b", 65536, 131072, []string{"completion", "tools"}))
			if err := runWithDeps([]string{tool, "-state-file", filepath.Join(dir, "state.json")}, "v1", h.deps); err != nil {
				t.Fatalf("%s %s: %v", b.Slug, tool, err)
			}
		}
		for _, name := range foreign {
			if data, err := os.ReadFile(filepath.Join(dir, name)); err != nil || string(data) != "keep" {
				t.Errorf("%s: %s = %q, %v, want it untouched", b.Slug, name, data, err)
			}
			if _, err := os.Stat(filepath.Join(dir, b.Slug+"-"+name)); err != nil {
				t.Errorf("%s: %v", b.Slug, err)
			}
		}
	}
}

func TestAliasTargetSetsTheContextWindow(t *testing.T) {
	rt := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.URL.Path != "/v1/models" {
			return fakeJSONResp(r, 404, `{}`, nil), nil
		}
		return fakeJSONResp(r, 200, `{"data":[{"id":"q:latest","owned_by":"vllm","max_model_len":65536},{"id":"small","owned_by":"vllm","max_model_len":4096}]}`, nil), nil
	})
	h := newTestHarness(t, nil, rt)
	if err := runWithDeps([]string{"codex", "-model", "q", "-alias", "q=small", "-local-url", "127.0.0.1:8000"}, "v1", h.deps); err != nil {
		t.Fatalf("runWithDeps() error = %v", err)
	}
	if !slices.Contains(h.invoked.Args, "model_context_window=4096") {
		t.Fatalf("args = %q, want the window of the model that answers", h.invoked.Args)
	}
}

func TestMissingAliasTargetIsNamed(t *testing.T) {
	rt := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.URL.Path != "/v1/models" {
			return fakeJSONResp(r, 404, `{}`, nil), nil
		}
		return fakeJSONResp(r, 200, `{"data":[{"id":"q:latest","owned_by":"vllm"},{"id":"small","owned_by":"vllm"}]}`, nil), nil
	})
	h := newTestHarness(t, nil, rt)
	err := runWithDeps([]string{"codex", "-model", "q", "-alias", "q=missing", "-local-url", "127.0.0.1:8000"}, "v1", h.deps)
	if err == nil || !strings.Contains(err.Error(), `model "missing" not found`) {
		t.Fatalf("err = %v, want the alias target named", err)
	}
}

func TestLoadedOllamaModelKeepsTheSmallestContextWindow(t *testing.T) {
	loaded := false
	rt := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		switch r.URL.Host + r.URL.Path {
		case "127.0.0.1:11434/v1/models", "127.0.0.1:1234/v1/models":
			return fakeJSONResp(r, 200, `{"data":[{"id":"q"}]}`, nil), nil
		case "127.0.0.1:11434/api/tags":
			return fakeJSONResp(r, 200, `{"models":[{"name":"q:latest"}]}`, nil), nil
		case "127.0.0.1:11434/api/show":
			return fakeJSONResp(r, 200, `{"capabilities":["completion","tools"],"model_info":{"qwen3.context_length":131072}}`, nil), nil
		case "127.0.0.1:11434/api/generate":
			loaded = true
			return fakeJSONResp(r, 200, `{}`, nil), nil
		case "127.0.0.1:11434/api/ps":
			if loaded {
				return fakeJSONResp(r, 200, `{"models":[{"name":"q:latest","context_length":65536}]}`, nil), nil
			}
			return fakeJSONResp(r, 200, `{"models":[]}`, nil), nil
		case "127.0.0.1:1234/api/v0/models":
			return fakeJSONResp(r, 200, `{"data":[{"id":"q","type":"llm","max_context_length":4096}]}`, nil), nil
		}
		return fakeJSONResp(r, 404, `{}`, nil), nil
	})
	h := newTestHarness(t, nil, rt)
	if err := runWithDeps([]string{"codex", "-model", "q", "-local-url", "127.0.0.1:11434,127.0.0.1:1234"}, "v1", h.deps); err != nil {
		t.Fatalf("runWithDeps() error = %v", err)
	}
	if !loaded || !slices.Contains(h.invoked.Args, "model_context_window=4096") {
		t.Fatalf("loaded=%v args=%q, want LM Studio's 4096", loaded, h.invoked.Args)
	}
}
