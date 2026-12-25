package app

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Lore-Hex/AllRouter/internal/brand"
	"github.com/Lore-Hex/AllRouter/internal/proxy"
)

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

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
	if _, hasState := envCopy["ALLROUTER_STATE_FILE"]; !hasState && envCopy["BURSTY_STATE_FILE"] == "" {
		stateFile := filepath.Join(t.TempDir(), "state.json")
		envCopy["ALLROUTER_STATE_FILE"] = stateFile
		envCopy["BURSTY_STATE_FILE"] = stateFile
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
		commandOutput: func(_ context.Context, path string, _ ...string) ([]byte, error) {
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
			return fakeJSONResp(r, 200, `{"data":[{"id":"`+modelName+`"}]}`, nil), nil
		case "/api/tags":
			return fakeJSONResp(r, 200, `{"models":[{"name":"`+modelName+`"}]}`, nil), nil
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
	wantArgs := []string{"--resume", "-p", "fix bug"}
	if !reflect.DeepEqual(h.invoked.Args, wantArgs) {
		t.Fatalf("Args = %q, want %q", h.invoked.Args, wantArgs)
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
		"-m", "qwen-coder.gguf",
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

	t.Run("explicit -model strips local/ prefix", func(t *testing.T) {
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
		if got := envToMap(h.invoked.Env)["ANTHROPIC_MODEL"]; got != "beta:32b" {
			t.Fatalf("ANTHROPIC_MODEL = %q, want beta:32b", got)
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
		lastInfo, err := os.Stat(filepath.Join(filepath.Dir(stateFile), "last-models.json"))
		if err != nil {
			t.Fatalf("last-models.json not created next to state.json: %v", err)
		}
		if lastInfo.Mode().Perm() != 0o600 {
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
		if !containsPair(h3.invoked.Args, "-m", "coder-a:32b") {
			t.Fatalf("codex args = %q, want -m coder-a:32b", h3.invoked.Args)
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
		if !containsPair(hCodex.invoked.Args, "-m", "trustedrouter/auto") {
			t.Fatalf("codex cloud-only args = %q, want -m trustedrouter/auto", hCodex.invoked.Args)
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
		conns:  make(chan net.Conn, 4),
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

func (l *pipeListener) DialContext(context.Context, string, string) (net.Conn, error) {
	c1, c2 := net.Pipe()
	select {
	case l.conns <- c2:
		return c1, nil
	case <-l.closed:
		_ = c1.Close()
		_ = c2.Close()
		return nil, net.ErrClosed
	}
}

func TestProxyLogFileModesReplacementCapAndReporting(t *testing.T) {
	rt := ollamaSingleModelRT("qwen3:32b", 65536, 131072, []string{"completion", "tools"})

	t.Run("writes 0600 log replaced on restart and stays quiet on clean exit", func(t *testing.T) {
		stateFile := filepath.Join(t.TempDir(), "state.json")
		logFile := filepath.Join(filepath.Dir(stateFile), "claude.log")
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
		if info.Mode().Perm() != 0o600 {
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
		logFile := filepath.Join(filepath.Dir(stateFile), "codex.log")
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
		logFile := filepath.Join(filepath.Dir(stateFile), "claude.log")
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
