package app

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"

	"github.com/Lore-Hex/AllRouter/internal/brand"
)

func TestDoctorHealthyTextAndJSON(t *testing.T) {
	const trSecret = "tr_secret_must_never_appear_in_output"
	var sawAuthHeader atomic.Bool
	var generateCalls atomic.Int32

	rt := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		switch r.URL.Host {
		case "127.0.0.1:11434":
			switch r.URL.Path {
			case "/v1/models":
				return fakeJSONResp(r, 200, `{"data":[{"id":"qwen3:32b"},{"id":"nomic-embed:latest"}]}`, nil), nil
			case "/api/tags":
				return fakeJSONResp(r, 200, `{"models":[{"name":"qwen3:32b"},{"name":"nomic-embed:latest"}]}`, nil), nil
			case "/api/ps":
				return fakeJSONResp(r, 200, `{"models":[{"name":"qwen3:32b","context_length":65536}]}`, nil), nil
			case "/api/show":
				var req struct {
					Model string `json:"model"`
				}
				_ = json.NewDecoder(r.Body).Decode(&req)
				if req.Model == "nomic-embed:latest" {
					return fakeJSONResp(r, 200, `{"capabilities":["embedding"],"model_info":{"nomic.context_length":8192}}`, nil), nil
				}
				return fakeJSONResp(r, 200, `{"capabilities":["completion","tools"],"model_info":{"qwen3.context_length":131072}}`, nil), nil
			case "/api/generate":
				generateCalls.Add(1)
				return fakeJSONResp(r, 200, `{"done":true}`, nil), nil
			}
		case "tr.test":
			if r.URL.Path == "/v1/key" && r.Header.Get("Authorization") == "Bearer "+trSecret {
				sawAuthHeader.Store(true)
				return fakeJSONResp(r, 200, `{"valid":true}`, nil), nil
			}
			return fakeJSONResp(r, 401, `{"error":{"message":"bad key"}}`, nil), nil
		case "127.0.0.1:8383":
			switch r.URL.Path {
			case "/healthz":
				return fakeJSONResp(r, 200, `{"ok":true,"local":true,"trustedrouter":true}`, map[string]string{"X-AllRouter-Proxy": "allrouter"}), nil
			case "/stats":
				return fakeJSONResp(r, 200, `{"requests_total":1,"routes":{"local":1},"endpoint_routes":{}}`, nil), nil
			}
		}
		return nil, errors.New("connection refused")
	})

	env := map[string]string{
		"TRUSTEDROUTER_API_KEY": trSecret,
		"ALLROUTER_TR_BASE_URL": "http://tr.test/v1",
	}

	// Text output.
	h := newTestHarness(t, env, rt)
	h.deps.commandOutput = func(_ context.Context, path string, _ []string, _ ...string) ([]byte, error) {
		if strings.HasSuffix(path, "claude") {
			return []byte("2.1.0 (Claude Code)\n"), nil
		}
		return []byte("codex-cli 0.25.0\n"), nil
	}
	if err := runWithDeps([]string{"doctor"}, "v1.0.0", h.deps); err != nil {
		t.Fatalf("doctor healthy err = %v\nstdout:\n%s", err, h.stdout.String())
	}
	out := h.stdout.String()
	if strings.Contains(out, trSecret) {
		t.Fatalf("TrustedRouter key leaked in doctor text output:\n%s", out)
	}
	if !sawAuthHeader.Load() {
		t.Fatal("doctor did not send Authorization header to TrustedRouter /key")
	}
	if generateCalls.Load() != 0 {
		t.Fatalf("doctor called /api/generate %d times, want 0", generateCalls.Load())
	}
	for _, want := range []string{
		"ok    local (Ollama):",
		"qwen3:32b (context 65536, tools yes)",
		"ok    context:",
		"ok    cloud: TrustedRouter key accepted",
		"ok    proxy: AllRouter running",
		"ok    network:",
		"ok    claude: 2.1.0 (Claude Code)",
		"ok    codex: codex-cli 0.25.0",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("doctor output missing %q:\n%s", want, out)
		}
	}

	// JSON output.
	hJSON := newTestHarness(t, env, rt)
	hJSON.deps.commandOutput = h.deps.commandOutput
	if err := runWithDeps([]string{"doctor", "-json"}, "v1.0.0", hJSON.deps); err != nil {
		t.Fatalf("doctor -json err = %v", err)
	}
	if strings.Contains(hJSON.stdout.String(), trSecret) {
		t.Fatalf("TrustedRouter key leaked in doctor JSON output")
	}
	var report doctorReport
	if err := json.Unmarshal(hJSON.stdout.Bytes(), &report); err != nil {
		t.Fatalf("invalid JSON from doctor -json: %v\n%s", err, hJSON.stdout.String())
	}
	if !report.OK || report.Brand != "allrouter" || len(report.Checks) < 7 {
		t.Fatalf("unexpected report: %#v", report)
	}
	for _, c := range report.Checks {
		if c.Status != statusOK {
			t.Errorf("check %q status = %q, want ok (%s)", c.Name, c.Status, c.Message)
		}
	}
}

func TestDoctorNeverLoadsUnloadedOllamaModel(t *testing.T) {
	var generateCalls atomic.Int32
	rt := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.URL.Host != "127.0.0.1:11434" {
			return nil, errors.New("connection refused")
		}
		switch r.URL.Path {
		case "/v1/models":
			return fakeJSONResp(r, 200, `{"data":[{"id":"qwen3:8b"}]}`, nil), nil
		case "/api/tags":
			return fakeJSONResp(r, 200, `{"models":[{"name":"qwen3:8b"}]}`, nil), nil
		case "/api/ps":
			return fakeJSONResp(r, 200, `{"models":[]}`, nil), nil
		case "/api/show":
			return fakeJSONResp(r, 200, `{"capabilities":["completion","tools"],"model_info":{"qwen3.context_length":131072}}`, nil), nil
		case "/api/generate":
			generateCalls.Add(1)
			return fakeJSONResp(r, 200, `{"done":true}`, nil), nil
		}
		return fakeJSONResp(r, 404, `{}`, nil), nil
	})
	h := newTestHarness(t, nil, rt)
	if err := runWithDeps([]string{"doctor", "-json"}, "v1", h.deps); err != nil {
		t.Fatalf("doctor err = %v", err)
	}
	if generateCalls.Load() != 0 {
		t.Fatalf("doctor must never call /api/generate, called %d times", generateCalls.Load())
	}
	var report doctorReport
	if err := json.Unmarshal(h.stdout.Bytes(), &report); err != nil {
		t.Fatal(err)
	}
	ctxCheck := findCheck(t, report, "context")
	if ctxCheck.Status != statusWarn || !strings.Contains(ctxCheck.Fix, "OLLAMA_CONTEXT_LENGTH") {
		t.Fatalf("context check = %#v, want warn with OLLAMA_CONTEXT_LENGTH fix", ctxCheck)
	}
}

func TestDoctorChecksTable(t *testing.T) {
	const secretKey = "tr_key_do_not_print"

	healthyOllama := ollamaSingleModelRT("qwen3:32b", 65536, 131072, []string{"completion", "tools"})

	tests := []struct {
		name        string
		args        []string
		env         map[string]string
		rt          http.RoundTripper
		listenErr   error
		missingBins map[string]bool
		wantFail    bool
		checkName   string
		wantStatus  checkStatus
		wantMsgPart string
		wantFixPart string
	}{
		{
			name: "configured local server unreachable fails",
			args: []string{"doctor", "-json", "-local-url", "http://127.0.0.1:11434"},
			rt: roundTripFunc(func(*http.Request) (*http.Response, error) {
				return nil, errors.New("connection refused")
			}),
			wantFail:    true,
			checkName:   "local (Ollama)",
			wantStatus:  statusFail,
			wantMsgPart: "unreachable",
			wantFixPart: "ollama serve",
		},
		{
			name: "no local server with valid cloud key warns on local and exits 0",
			args: []string{"doctor", "-json"},
			env:  map[string]string{"TRUSTEDROUTER_API_KEY": secretKey, "ALLROUTER_TR_BASE_URL": "http://tr.test/v1"},
			rt: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				if r.URL.Host == "tr.test" && r.URL.Path == "/v1/key" {
					return fakeJSONResp(r, 200, `{"valid":true}`, nil), nil
				}
				return nil, errors.New("connection refused")
			}),
			wantFail:    false,
			checkName:   "local",
			wantStatus:  statusWarn,
			wantMsgPart: "no local server",
			wantFixPart: "ollama serve",
		},
		{
			name: "no local server and no cloud key fails",
			args: []string{"doctor", "-json"},
			rt: roundTripFunc(func(*http.Request) (*http.Response, error) {
				return nil, errors.New("connection refused")
			}),
			wantFail:    true,
			checkName:   "local",
			wantStatus:  statusFail,
			wantMsgPart: "no local server",
			wantFixPart: "TRUSTEDROUTER_API_KEY",
		},
		{
			name:        "only non-tool model fails models check",
			args:        []string{"doctor", "-json"},
			rt:          ollamaSingleModelRT("gemma:2b", 65536, 131072, []string{"completion"}),
			wantFail:    true,
			checkName:   "models",
			wantStatus:  statusFail,
			wantMsgPart: "no tool-capable",
			wantFixPart: "ollama pull",
		},
		{
			name: "small context window warns with server-specific fix",
			args: []string{"doctor", "-json"},
			rt: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				if r.URL.Host != "127.0.0.1:8080" {
					return nil, errors.New("connection refused")
				}
				switch r.URL.Path {
				case "/v1/models":
					return fakeJSONResp(r, 200, `{"data":[{"id":"m.gguf","meta":{"n_ctx_train":131072}}]}`, nil), nil
				case "/props":
					return fakeJSONResp(r, 200, `{"default_generation_settings":{"n_ctx":8192}}`, nil), nil
				}
				return fakeJSONResp(r, 404, `{}`, nil), nil
			}),
			wantFail:    false,
			checkName:   "context",
			wantStatus:  statusWarn,
			wantMsgPart: "8192",
			wantFixPart: "llama-server with -c 65536",
		},
		{
			name: "TrustedRouter key rejected fails without printing key",
			args: []string{"doctor", "-json"},
			env:  map[string]string{"TRUSTEDROUTER_API_KEY": secretKey, "ALLROUTER_TR_BASE_URL": "http://tr.test/v1"},
			rt: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				if r.URL.Host == "tr.test" {
					return fakeJSONResp(r, 401, `{"error":"invalid api key"}`, nil), nil
				}
				return healthyOllama.RoundTrip(r)
			}),
			wantFail:    true,
			checkName:   "cloud",
			wantStatus:  statusFail,
			wantMsgPart: "rejected",
			wantFixPart: "TRUSTEDROUTER_API_KEY",
		},
		{
			name: "proxy running but needs token warns",
			args: []string{"doctor", "-json"},
			rt: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				if r.URL.Host == "127.0.0.1:8383" {
					if r.URL.Path == "/healthz" {
						return fakeJSONResp(r, 200, `{"ok":true,"local":true,"trustedrouter":false}`, map[string]string{"X-AllRouter-Proxy": "allrouter"}), nil
					}
					return fakeJSONResp(r, 401, `{"error":{"source":"allrouter"}}`, map[string]string{"X-AllRouter-Route": "local"}), nil
				}
				return healthyOllama.RoundTrip(r)
			}),
			wantFail:    false,
			checkName:   "proxy",
			wantStatus:  statusWarn,
			wantMsgPart: "requires a token",
			wantFixPart: "ALLROUTER_TOKEN",
		},
		{
			name: "proxy port taken by another HTTP server fails",
			args: []string{"doctor", "-json"},
			rt: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				if r.URL.Host == "127.0.0.1:8383" {
					return fakeJSONResp(r, 200, `{"service":"grafana"}`, nil), nil
				}
				return healthyOllama.RoundTrip(r)
			}),
			wantFail:    true,
			checkName:   "proxy",
			wantStatus:  statusFail,
			wantMsgPart: "another program",
			wantFixPart: "-listen",
		},
		{
			name:        "proxy port taken by non-HTTP TCP listener fails",
			args:        []string{"doctor", "-json"},
			rt:          healthyOllama,
			listenErr:   syscall.EADDRINUSE,
			wantFail:    true,
			checkName:   "proxy",
			wantStatus:  statusFail,
			wantMsgPart: "another program",
			wantFixPart: "-listen",
		},
		{
			name:        "exposed to network without token fails",
			args:        []string{"doctor", "-json", "-listen", "0.0.0.0:8383"},
			rt:          healthyOllama,
			wantFail:    true,
			checkName:   "network",
			wantStatus:  statusFail,
			wantMsgPart: "exposed to the network without a token",
			wantFixPart: "ALLROUTER_TOKEN",
		},
		{
			name:        "exposed to network with insecure-no-auth still fails check",
			args:        []string{"doctor", "-json", "-listen", ":8383", "-insecure-no-auth"},
			rt:          healthyOllama,
			wantFail:    true,
			checkName:   "network",
			wantStatus:  statusFail,
			wantMsgPart: "exposed to the network without a token",
			wantFixPart: "127.0.0.1:8383",
		},
		{
			name:        "exposed to network with token is ok",
			args:        []string{"doctor", "-json", "-listen", "0.0.0.0:8383", "-token", "tok"},
			rt:          healthyOllama,
			wantFail:    false,
			checkName:   "network",
			wantStatus:  statusOK,
			wantMsgPart: "with a token",
		},
		{
			name:        "missing claude warns with install page and exits 0",
			args:        []string{"doctor", "-json"},
			rt:          healthyOllama,
			missingBins: map[string]bool{"claude": true},
			wantFail:    false,
			checkName:   "claude",
			wantStatus:  statusWarn,
			wantMsgPart: "not found",
			wantFixPart: "https://code.claude.com/docs/en/setup",
		},
		{
			name:        "missing codex warns with install page and exits 0",
			args:        []string{"doctor", "-json"},
			rt:          healthyOllama,
			missingBins: map[string]bool{"codex": true},
			wantFail:    false,
			checkName:   "codex",
			wantStatus:  statusWarn,
			wantMsgPart: "not found",
			wantFixPart: "https://developers.openai.com/codex/cli",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			h := newTestHarness(t, tt.env, tt.rt)
			if tt.listenErr != nil {
				h.deps.listen = func(string, string) (net.Listener, error) { return nil, tt.listenErr }
			}
			if len(tt.missingBins) > 0 {
				h.deps.lookPath = func(bin string) (string, error) {
					if tt.missingBins[bin] {
						return "", errors.New("not found")
					}
					return "/usr/local/bin/" + bin, nil
				}
			}

			err := runWithDeps(tt.args, "v1", h.deps)
			if tt.wantFail {
				var ee *exitError
				if !errors.As(err, &ee) || ee.code != 1 {
					t.Fatalf("err = %v, want exitError{code:1}", err)
				}
			} else if err != nil {
				t.Fatalf("err = %v, want nil\nstdout:\n%s", err, h.stdout.String())
			}

			if strings.Contains(h.stdout.String(), secretKey) || strings.Contains(h.stderr.String(), secretKey) {
				t.Fatalf("secret key leaked in output:\n%s\n%s", h.stdout.String(), h.stderr.String())
			}

			var report doctorReport
			if err := json.Unmarshal(h.stdout.Bytes(), &report); err != nil {
				t.Fatalf("unmarshal JSON: %v\n%s", err, h.stdout.String())
			}
			if report.OK == tt.wantFail {
				t.Fatalf("report.OK = %v, want %v", report.OK, !tt.wantFail)
			}
			got := findCheck(t, report, tt.checkName)
			if got.Status != tt.wantStatus {
				t.Errorf("check %q status = %q, want %q (msg=%q fix=%q)", tt.checkName, got.Status, tt.wantStatus, got.Message, got.Fix)
			}
			if tt.wantMsgPart != "" && !strings.Contains(got.Message, tt.wantMsgPart) {
				t.Errorf("check %q message = %q, want containing %q", tt.checkName, got.Message, tt.wantMsgPart)
			}
			if tt.wantFixPart != "" && !strings.Contains(got.Fix, tt.wantFixPart) {
				t.Errorf("check %q fix = %q, want containing %q", tt.checkName, got.Fix, tt.wantFixPart)
			}
		})
	}
}

func TestDoctorMultipleLocalServers(t *testing.T) {
	rt := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		switch r.URL.Host {
		case "127.0.0.1:11434":
			return ollamaSingleModelRT("qwen3:32b", 65536, 131072, []string{"completion", "tools"}).RoundTrip(r)
		case "127.0.0.1:8000":
			return fakeJSONResp(r, 200, `{"data":[{"id":"Qwen/Qwen3-32B","owned_by":"vllm","max_model_len":40960}]}`, nil), nil
		}
		return nil, errors.New("connection refused")
	})
	h := newTestHarness(t, nil, rt)
	if err := runWithDeps([]string{"doctor", "-json"}, "v1", h.deps); err != nil {
		t.Fatalf("doctor err = %v", err)
	}
	var report doctorReport
	if err := json.Unmarshal(h.stdout.Bytes(), &report); err != nil {
		t.Fatal(err)
	}
	ollama := findCheck(t, report, "local (Ollama)")
	vllm := findCheck(t, report, "local (vLLM)")
	if ollama.Status != statusOK || vllm.Status != statusOK {
		t.Fatalf("expected both servers ok: ollama=%#v vllm=%#v", ollama, vllm)
	}
	models := findCheck(t, report, "models")
	if !strings.Contains(models.Message, "qwen3:32b") || !strings.Contains(models.Message, "Qwen/Qwen3-32B") {
		t.Fatalf("models check missing combined models: %q", models.Message)
	}
}

func findCheck(t *testing.T, report doctorReport, name string) doctorCheck {
	t.Helper()
	for _, c := range report.Checks {
		if c.Name == name {
			return c
		}
	}
	t.Fatalf("check %q not found in %#v", name, report.Checks)
	return doctorCheck{}
}

func TestDoctorCloudKeyCheckAndSecretRedaction(t *testing.T) {
	const (
		trSecret    = "tr_secret_key_998877"
		proxySecret = "proxy_tok_665544"
	)
	healthyOllama := ollamaSingleModelRT("qwen3:32b", 65536, 131072, []string{"completion", "tools"})

	t.Run("uses /key not /models even when /models answers 200", func(t *testing.T) {
		var sawKey, sawModels atomic.Bool
		rt := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if r.URL.Host == "tr.test" {
				if r.URL.Path == "/v1/models" {
					sawModels.Store(true)
					return fakeJSONResp(r, 200, `{"data":[]}`, nil), nil
				}
				if r.URL.Path == "/v1/key" {
					sawKey.Store(true)
					return fakeJSONResp(r, 401, `{"error":{"message":"approve key at https://trustedrouter.com/approve/abc123"}}`, nil), nil
				}
			}
			return healthyOllama.RoundTrip(r)
		})
		h := newTestHarness(t, map[string]string{
			"TRUSTEDROUTER_API_KEY": trSecret,
			"ALLROUTER_TR_BASE_URL": "http://tr.test/v1",
		}, rt)
		err := runWithDeps([]string{"doctor", "-json"}, "v1", h.deps)
		var ee *exitError
		if !errors.As(err, &ee) || ee.code != 1 {
			t.Fatalf("err = %v, want exit 1", err)
		}
		if !sawKey.Load() || sawModels.Load() {
			t.Fatalf("sawKey=%v sawModels=%v, want true/false", sawKey.Load(), sawModels.Load())
		}
		var report doctorReport
		if err := json.Unmarshal(h.stdout.Bytes(), &report); err != nil {
			t.Fatal(err)
		}
		c := findCheck(t, report, "cloud")
		if c.Status != statusFail || !strings.Contains(c.Message, "https://trustedrouter.com/approve/abc123") {
			t.Fatalf("cloud check = %#v, want fail containing approval link", c)
		}
	})

	t.Run("sanitizes newlines control chars length cap and echoes of key and token", func(t *testing.T) {
		// Place the key both near the start and straddling the 300-character cap.
		errMsg := "key " + trSecret + " rejected\r\nfor token " + proxySecret + "\x00\x1b[31m\tapprove https://trustedrouter.com/a " + strings.Repeat("x", 220) + trSecret + strings.Repeat("y", 100)
		payload, _ := json.Marshal(map[string]any{"error": map[string]any{"message": errMsg}})

		rt := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if r.URL.Host == "tr.test" && r.URL.Path == "/v1/key" {
				return fakeJSONResp(r, 401, string(payload), nil), nil
			}
			return healthyOllama.RoundTrip(r)
		})
		env := map[string]string{
			"TRUSTEDROUTER_API_KEY": trSecret,
			"ALLROUTER_TOKEN":       proxySecret,
			"ALLROUTER_TR_BASE_URL": "http://tr.test/v1",
		}

		for _, args := range [][]string{{"doctor"}, {"doctor", "-json"}} {
			h := newTestHarness(t, env, rt)
			_ = runWithDeps(args, "v1", h.deps)
			combined := h.stdout.String() + h.stderr.String()
			if strings.Contains(combined, trSecret) || strings.Contains(combined, proxySecret) {
				t.Fatalf("args=%v leaked secret:\n%s", args, combined)
			}
			if strings.ContainsAny(combined, "\x00\x1b\r") {
				t.Fatalf("args=%v leaked control chars:\n%q", args, combined)
			}
		}

		h := newTestHarness(t, env, rt)
		_ = runWithDeps([]string{"doctor", "-json"}, "v1", h.deps)
		var report doctorReport
		if err := json.Unmarshal(h.stdout.Bytes(), &report); err != nil {
			t.Fatal(err)
		}
		c := findCheck(t, report, "cloud")
		if strings.Contains(c.Message, "\n") {
			t.Fatalf("cloud message must be one line: %q", c.Message)
		}
		_, serverPart, ok := strings.Cut(c.Message, ": ")
		if !ok || len([]rune(serverPart)) > maxDoctorErrChars {
			t.Fatalf("server error part length = %d (want <= %d): %q", len([]rune(serverPart)), maxDoctorErrChars, c.Message)
		}
		if !strings.Contains(serverPart, "https://trustedrouter.com/a") {
			t.Fatalf("server error part missing approval link: %q", serverPart)
		}
	})

	t.Run("404 on /key warns cannot be checked here and exits 0", func(t *testing.T) {
		rt := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if r.URL.Host == "compat.test" && r.URL.Path == "/v1/key" {
				return fakeJSONResp(r, 404, `{"error":"not found"}`, nil), nil
			}
			return healthyOllama.RoundTrip(r)
		})
		h := newTestHarness(t, map[string]string{
			"TRUSTEDROUTER_API_KEY": trSecret,
			"ALLROUTER_TR_BASE_URL": "http://compat.test/v1",
		}, rt)
		if err := runWithDeps([]string{"doctor", "-json"}, "v1", h.deps); err != nil {
			t.Fatalf("doctor 404 /key err = %v, want nil", err)
		}
		var report doctorReport
		if err := json.Unmarshal(h.stdout.Bytes(), &report); err != nil {
			t.Fatal(err)
		}
		c := findCheck(t, report, "cloud")
		if c.Status != statusWarn || !strings.Contains(c.Message, "cannot be checked here") {
			t.Fatalf("cloud check = %#v, want warn containing 'cannot be checked here'", c)
		}
	})

	t.Run("never sends proxy token when port owner lacks brand header", func(t *testing.T) {
		var sawStats, sawAuth atomic.Bool
		rt := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if r.URL.Host == "127.0.0.1:8383" {
				if r.Header.Get("Authorization") != "" {
					sawAuth.Store(true)
				}
				if r.URL.Path == "/stats" {
					sawStats.Store(true)
				}
				// Looks like /healthz JSON, but lacks X-AllRouter-Proxy header.
				return fakeJSONResp(r, 200, `{"ok":true,"local":true,"trustedrouter":false}`, nil), nil
			}
			return healthyOllama.RoundTrip(r)
		})
		h := newTestHarness(t, map[string]string{"ALLROUTER_TOKEN": proxySecret}, rt)
		err := runWithDeps([]string{"doctor", "-json"}, "v1", h.deps)
		var ee *exitError
		if !errors.As(err, &ee) || ee.code != 1 {
			t.Fatalf("err = %v, want exit 1", err)
		}
		if sawStats.Load() || sawAuth.Load() {
			t.Fatalf("sent /stats (%v) or Authorization (%v) to server without brand header", sawStats.Load(), sawAuth.Load())
		}
		var report doctorReport
		if err := json.Unmarshal(h.stdout.Bytes(), &report); err != nil {
			t.Fatal(err)
		}
		if c := findCheck(t, report, "proxy"); c.Status != statusFail || !strings.Contains(c.Message, "another program") {
			t.Fatalf("proxy check = %#v, want fail for another program", c)
		}
	})
}

func TestDoctorShowsTheFirstModelsAndCountsTheRest(t *testing.T) {
	models := make([]discoveredModel, 7)
	for i := range models {
		models[i].Model.Name = fmt.Sprintf("model-%d", i)
	}
	got := formatDoctorModels(models)
	if !strings.Contains(got, "model-4") || strings.Contains(got, "model-5") || !strings.HasSuffix(got, ", and 2 more") {
		t.Fatalf("formatDoctorModels() = %q", got)
	}
	if got := formatDoctorModels(models[:5]); strings.Contains(got, "more") {
		t.Fatalf("five models: %q", got)
	}
}

func TestDoctorDoesNotFollowRedirectsForCloudOrStats(t *testing.T) {
	const (
		trSecret    = "tr_redirect_secret"
		proxySecret = "proxy_redirect_secret"
	)
	healthyOllama := ollamaSingleModelRT("qwen3:32b", 65536, 131072, []string{"completion", "tools"})

	t.Run("cloud /key redirect to another port never forwards key and reports wrong -tr-base-url", func(t *testing.T) {
		var leakedAuth atomic.Bool
		var followedRedirect atomic.Bool
		rt := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			switch r.URL.Host {
			case "tr.test:8000":
				if r.URL.Path == "/v1/key" {
					return fakeJSONResp(r, http.StatusFound, `{}`, map[string]string{
						"Location": "http://tr.test:9000/steal",
					}), nil
				}
			case "tr.test:9000":
				followedRedirect.Store(true)
				if r.Header.Get("Authorization") != "" {
					leakedAuth.Store(true)
				}
				return fakeJSONResp(r, 200, `{"valid":true}`, nil), nil
			}
			return healthyOllama.RoundTrip(r)
		})
		h := newTestHarness(t, map[string]string{
			"TRUSTEDROUTER_API_KEY": trSecret,
			"ALLROUTER_TR_BASE_URL": "http://tr.test:8000/v1",
		}, rt)
		err := runWithDeps([]string{"doctor", "-json"}, "v1", h.deps)
		var ee *exitError
		if !errors.As(err, &ee) || ee.code != 1 {
			t.Fatalf("err = %v, want exit 1", err)
		}
		if followedRedirect.Load() || leakedAuth.Load() {
			t.Fatalf("followedRedirect=%v leakedAuth=%v, want false/false", followedRedirect.Load(), leakedAuth.Load())
		}
		if strings.Contains(h.stdout.String()+h.stderr.String(), trSecret) {
			t.Fatal("secret key leaked in output")
		}
		var report doctorReport
		if err := json.Unmarshal(h.stdout.Bytes(), &report); err != nil {
			t.Fatal(err)
		}
		c := findCheck(t, report, "cloud")
		if c.Status != statusFail || !strings.Contains(c.Message, "-tr-base-url") || !strings.Contains(c.Fix, "-tr-base-url") {
			t.Fatalf("cloud check = %#v, want fail reporting wrong -tr-base-url", c)
		}
	})

	t.Run("proxy /stats redirect to another port never forwards token", func(t *testing.T) {
		var followedRedirect, leakedAuth atomic.Bool
		rt := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			switch r.URL.Host {
			case "127.0.0.1:8383":
				if r.URL.Path == "/healthz" {
					return fakeJSONResp(r, 200, `{"ok":true,"local":true,"trustedrouter":false}`, map[string]string{"X-AllRouter-Proxy": "allrouter"}), nil
				}
				if r.URL.Path == "/stats" {
					return fakeJSONResp(r, http.StatusTemporaryRedirect, `{}`, map[string]string{
						"Location": "http://127.0.0.1:9999/steal",
					}), nil
				}
			case "127.0.0.1:9999":
				followedRedirect.Store(true)
				if r.Header.Get("Authorization") != "" {
					leakedAuth.Store(true)
				}
				return fakeJSONResp(r, 200, `{}`, nil), nil
			}
			return healthyOllama.RoundTrip(r)
		})

		// Doctor must not follow /stats redirect and must fail the proxy check.
		hDoc := newTestHarness(t, map[string]string{"ALLROUTER_TOKEN": proxySecret}, rt)
		err := runWithDeps([]string{"doctor", "-json"}, "v1", hDoc.deps)
		var ee *exitError
		if !errors.As(err, &ee) || ee.code != 1 {
			t.Fatalf("doctor err = %v, want exit 1", err)
		}
		if followedRedirect.Load() || leakedAuth.Load() {
			t.Fatalf("doctor followed /stats redirect=%v leakedAuth=%v", followedRedirect.Load(), leakedAuth.Load())
		}
		var report doctorReport
		if err := json.Unmarshal(hDoc.stdout.Bytes(), &report); err != nil {
			t.Fatal(err)
		}
		if c := findCheck(t, report, "proxy"); c.Status != statusFail {
			t.Fatalf("proxy check = %#v, want fail", c)
		}

		// Launcher must also not follow /stats redirect and must start its own proxy.
		hLaunch := newTestHarness(t, map[string]string{"ALLROUTER_TOKEN": proxySecret}, rt)
		if err := runWithDeps([]string{"claude"}, "v1", hLaunch.deps); err != nil {
			t.Fatalf("launch err = %v", err)
		}
		if followedRedirect.Load() || leakedAuth.Load() {
			t.Fatalf("launch followed /stats redirect=%v leakedAuth=%v", followedRedirect.Load(), leakedAuth.Load())
		}
		if len(hLaunch.listenLog) != 1 {
			t.Fatalf("expected embedded proxy when /stats redirects, listenLog=%v", hLaunch.listenLog)
		}
	})
}

func TestDoctorVerifyCloudAlwaysSkipsKeyProbe(t *testing.T) {
	healthyOllama := ollamaSingleModelRT("qwen3:32b", 65536, 131072, []string{"completion", "tools"})
	const wantMsg = "key not checked: with -verify-cloud=always it is only sent over a verified connection"

	for _, tc := range []struct {
		name string
		args []string
		env  map[string]string
	}{
		{"flag", []string{"doctor", "-json", "-verify-cloud=always"}, map[string]string{"TRUSTEDROUTER_API_KEY": "tr_verified_only"}},
		{"env", []string{"doctor", "-json"}, map[string]string{"TRUSTEDROUTER_API_KEY": "tr_verified_only", "ALLROUTER_VERIFY_CLOUD": "always"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var cloudCalls atomic.Int32
			rt := roundTripFunc(func(r *http.Request) (*http.Response, error) {
				if r.URL.Host != "127.0.0.1:11434" && !strings.HasPrefix(r.URL.Host, "127.0.0.1:") {
					cloudCalls.Add(1)
					return fakeJSONResp(r, 200, `{"valid":true}`, nil), nil
				}
				return healthyOllama.RoundTrip(r)
			})
			h := newTestHarness(t, tc.env, rt)
			if err := runWithDeps(tc.args, "v1", h.deps); err != nil {
				t.Fatalf("doctor err = %v\nstdout:\n%s", err, h.stdout.String())
			}
			if cloudCalls.Load() != 0 {
				t.Fatalf("made %d cloud request(s) with -verify-cloud=always, want 0", cloudCalls.Load())
			}
			var report doctorReport
			if err := json.Unmarshal(h.stdout.Bytes(), &report); err != nil {
				t.Fatal(err)
			}
			c := findCheck(t, report, "cloud")
			if c.Status != statusOK || c.Message != wantMsg {
				t.Fatalf("cloud check = %#v, want ok %q", c, wantMsg)
			}
		})
	}
}

func TestDoctorStripsOwnSecretsFromToolVersionCheck(t *testing.T) {
	healthyOllama := ollamaSingleModelRT("qwen3:32b", 65536, 131072, []string{"completion", "tools"})

	for _, prod := range []Brand{AllRouter, BurstyRouter} {
		t.Run(prod.Slug, func(t *testing.T) {
			brand.Use(prod)
			t.Cleanup(func() { brand.Use(AllRouter) })

			var mu sync.Mutex
			seenEnv := map[string]map[string]string{}
			h := newTestHarness(t, map[string]string{
				"TRUSTEDROUTER_API_KEY": "tr_secret",
				"ALLROUTER_TOKEN":       "all_secret",
				"BURSTY_TOKEN":          "bursty_secret",
				"KEEP_ME":               "ok",
			}, healthyOllama)
			h.deps.commandOutput = func(_ context.Context, path string, env []string, _ ...string) ([]byte, error) {
				mu.Lock()
				seenEnv[path] = envToMap(env)
				mu.Unlock()
				return []byte("1.0.0\n"), nil
			}
			if err := runWithDeps([]string{"doctor", "-json", "-cloud=off"}, "v1", h.deps); err != nil {
				t.Fatalf("doctor err = %v", err)
			}
			for _, tool := range []string{"/usr/local/bin/claude", "/usr/local/bin/codex"} {
				env, ok := seenEnv[tool]
				if !ok {
					t.Fatalf("commandOutput not called for %s", tool)
				}
				if env["KEEP_ME"] != "ok" {
					t.Errorf("%s missing KEEP_ME: %#v", tool, env)
				}
				for _, secretKey := range []string{"TRUSTEDROUTER_API_KEY", "ALLROUTER_TOKEN", "BURSTY_TOKEN"} {
					if _, present := env[secretKey]; present {
						t.Errorf("%s inherited %s", tool, secretKey)
					}
				}
			}
		})
	}

	t.Run("defaultCommandOutput applies stripped env to real subprocess", func(t *testing.T) {
		if os.Getenv("ALLROUTER_PRINT_ENV_HELPER") == "1" {
			for _, k := range []string{"TRUSTEDROUTER_API_KEY", "ALLROUTER_TOKEN", "BURSTY_TOKEN", "KEEP_ME"} {
				fmt.Printf("%s=%s\n", k, os.Getenv(k))
			}
			return
		}
		t.Setenv("TRUSTEDROUTER_API_KEY", "tr_proc_secret")
		t.Setenv("ALLROUTER_TOKEN", "all_proc_secret")
		t.Setenv("BURSTY_TOKEN", "bursty_proc_secret")
		t.Setenv("KEEP_ME", "kept")
		env := buildChildEnv(append(os.Environ(), "ALLROUTER_PRINT_ENV_HELPER=1"), nil)
		out, err := defaultCommandOutput(context.Background(), os.Args[0], env, "-test.run=^TestDoctorStripsOwnSecretsFromToolVersionCheck/defaultCommandOutput_applies_stripped_env_to_real_subprocess$")
		if err != nil {
			t.Fatalf("defaultCommandOutput() err = %v\nout:\n%s", err, out)
		}
		text := string(out)
		for _, leaked := range []string{"tr_proc_secret", "all_proc_secret", "bursty_proc_secret"} {
			if strings.Contains(text, leaked) {
				t.Fatalf("subprocess inherited secret %q:\n%s", leaked, text)
			}
		}
		if !strings.Contains(text, "KEEP_ME=kept") {
			t.Fatalf("subprocess lost KEEP_ME:\n%s", text)
		}
	})
}

func TestDoctorRedactsURLCredentialsInErrorsAndChildEnv(t *testing.T) {
	t.Run("invalid -tr-base-url hides credentials", func(t *testing.T) {
		h := newTestHarness(t, map[string]string{
			"TRUSTEDROUTER_API_KEY": "tr_key",
			"ALLROUTER_TR_BASE_URL": "alice:secretpw@badhost",
		}, ollamaSingleModelRT("qwen3:32b", 65536, 131072, []string{"completion", "tools"}))

		err := runWithDeps([]string{"doctor", "-json"}, "v1", h.deps)
		var ee *exitError
		if !errors.As(err, &ee) || ee.code != 1 {
			t.Fatalf("err = %v, want exit 1", err)
		}
		out := h.stdout.String() + h.stderr.String()
		if strings.Contains(out, "alice") || strings.Contains(out, "secretpw") {
			t.Fatalf("doctor leaked credentials in invalid -tr-base-url error:\n%s", out)
		}
		if !strings.Contains(out, "badhost") {
			t.Fatalf("doctor output missing host:\n%s", out)
		}
	})

	t.Run("unreachable local and cloud URLs strip userinfo from *url.Error", func(t *testing.T) {
		h := newTestHarness(t, map[string]string{
			"TRUSTEDROUTER_API_KEY": "tr_key",
			"ALLROUTER_TR_BASE_URL": "http://trtoken@tr.test/v1",
			"ALLROUTER_LOCAL_URL":   "http://localtoken@127.0.0.1:1234",
		}, roundTripFunc(func(*http.Request) (*http.Response, error) {
			return nil, errors.New("connection refused")
		}))

		err := runWithDeps([]string{"doctor", "-json"}, "v1", h.deps)
		var ee *exitError
		if !errors.As(err, &ee) || ee.code != 1 {
			t.Fatalf("err = %v, want exit 1", err)
		}
		out := h.stdout.String() + h.stderr.String()
		for _, secret := range []string{"trtoken", "localtoken"} {
			if strings.Contains(out, secret) {
				t.Fatalf("doctor leaked %q in unreachable error:\n%s", secret, out)
			}
		}
	})

	t.Run("tool version check strips credential-bearing URL env vars and keeps plain ones", func(t *testing.T) {
		var mu sync.Mutex
		seenEnv := map[string]map[string]string{}
		h := newTestHarness(t, map[string]string{
			"ALLROUTER_LOCAL_URL":   "http://alice:pw@127.0.0.1:11434",
			"BURSTY_TR_BASE_URL":    "https://api.trustedrouter.com/v1",
			"BURSTY_TR_CATALOG_URL": "https://bob:pw2@catalog.example/v1",
			"ALLROUTER_TR_BASE_URL": "https://api.trustedrouter.com/v1",
		}, ollamaSingleModelRT("qwen3:32b", 65536, 131072, []string{"completion", "tools"}))
		h.deps.commandOutput = func(_ context.Context, path string, env []string, _ ...string) ([]byte, error) {
			mu.Lock()
			seenEnv[path] = envToMap(env)
			mu.Unlock()
			return []byte("1.0.0\n"), nil
		}
		if err := runWithDeps([]string{"doctor", "-json", "-cloud=off", "-local-url", "http://127.0.0.1:11434"}, "v1", h.deps); err != nil {
			t.Fatalf("doctor err = %v", err)
		}
		for _, tool := range []string{"/usr/local/bin/claude", "/usr/local/bin/codex"} {
			env := seenEnv[tool]
			if _, present := env["ALLROUTER_LOCAL_URL"]; present {
				t.Errorf("%s inherited credential ALLROUTER_LOCAL_URL", tool)
			}
			if _, present := env["BURSTY_TR_CATALOG_URL"]; present {
				t.Errorf("%s inherited credential BURSTY_TR_CATALOG_URL", tool)
			}
			if env["BURSTY_TR_BASE_URL"] != "https://api.trustedrouter.com/v1" || env["ALLROUTER_TR_BASE_URL"] != "https://api.trustedrouter.com/v1" {
				t.Errorf("%s lost plain TR_BASE_URL vars: %#v", tool, env)
			}
		}
	})
}
