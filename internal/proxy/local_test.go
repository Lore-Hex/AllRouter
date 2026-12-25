package proxy

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Lore-Hex/AllRouter/internal/config"
	"github.com/Lore-Hex/AllRouter/internal/upstream"
)

const okChat = `{"id":"c","model":"m","choices":[{"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}]}`

func jsonHandler(status int, body string, hits *atomic.Int64) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		if hits != nil && r.Method == http.MethodPost {
			hits.Add(1)
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	})
}

// withPool replaces the server's local pool with one server per handler.
func withPool(t *testing.T, server *Server, capacity int, handlers ...http.RoundTripper) *localPool {
	t.Helper()
	var locals []*upstream.Local
	for i, transport := range handlers {
		local, err := upstream.NewLocalWithHTTPClient("http://local"+string(rune('a'+i))+".test", &http.Client{Transport: transport})
		if err != nil {
			t.Fatal(err)
		}
		locals = append(locals, local)
	}
	server.pool = newLocalPool(capacity, locals...)
	return server.pool
}

func (p *localPool) setModels(index int, models ...string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	backend := p.backends[index]
	backend.models = map[string]struct{}{}
	for _, model := range models {
		backend.models[model] = struct{}{}
	}
	backend.modelsKnown = true
	backend.modelsAt = time.Now()
}

type refusingTransport struct{ dials atomic.Int64 }

func (r *refusingTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.Body != nil {
		_ = req.Body.Close()
	}
	r.dials.Add(1)
	return nil, errors.New("connection refused")
}

func route(resp *http.Response) string {
	return resp.Header.Get("X-AllRouter-Route") + "/" + resp.Header.Get("X-AllRouter-Reason")
}

func TestContextOverflowMovesToTheCloud(t *testing.T) {
	for name, body := range map[string]string{
		"llama.cpp and Ollama": `{"error":{"code":400,"message":"request (40174 tokens) exceeds the available context size (4096 tokens), try increasing it","type":"exceed_context_size_error"}}`,
		"vLLM":                 `{"object":"error","message":"This model's maximum context length is 8192 tokens. However, you requested 9000 tokens","type":"BadRequestError","code":400}`,
		"LM Studio":            `{"error":"The number of tokens to keep from the initial prompt is greater than the context length."}`,
		"OpenAI style":         `{"error":{"message":"too long","code":"context_length_exceeded"}}`,
	} {
		t.Run(name, func(t *testing.T) {
			var cloud atomic.Int64
			proxy := newProxyWithHandlers(t, config.Config{BurstOnError: true}, jsonHandler(400, body, nil), jsonHandler(200, okChat, &cloud))
			resp, got := postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, "")
			if resp.StatusCode != 200 || route(resp) != "trustedrouter/burst-context" || cloud.Load() != 1 {
				t.Fatalf("status=%d route=%s cloud=%d body=%s", resp.StatusCode, route(resp), cloud.Load(), got)
			}
			if proxy.stats.burstsContext.Value() != 1 {
				t.Fatal("bursts_context was not counted")
			}
		})
	}
}

func TestContextOverflowKeepsTheLocalErrorWhenItCannotMove(t *testing.T) {
	body := `{"error":{"message":"request exceeds the available context size","type":"exceed_context_size_error"}}`
	for name, model := range map[string]string{"pinned to local": "local/m", "no cloud name": "m"} {
		t.Run(name, func(t *testing.T) {
			var cloud atomic.Int64
			proxy := newProxyWithHandlers(t, config.Config{BurstOnError: true}, jsonHandler(400, body, nil), jsonHandler(200, okChat, &cloud))
			resp, got := postChat(t, proxy, `{"model":"`+model+`","messages":[]}`, "")
			if resp.StatusCode != 400 || !strings.Contains(string(got), "exceed_context_size_error") || cloud.Load() != 0 {
				t.Fatalf("status=%d cloud=%d body=%s", resp.StatusCode, cloud.Load(), got)
			}
		})
	}
}

func TestOrdinaryLocalBadRequestIsNotRetriedElsewhere(t *testing.T) {
	var cloud atomic.Int64
	proxy := newProxyWithHandlers(t, config.Config{BurstOnError: true}, jsonHandler(400, `{"error":{"message":"messages must be an array"}}`, nil), jsonHandler(200, okChat, &cloud))
	resp, got := postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, "")
	if resp.StatusCode != 400 || cloud.Load() != 0 || !strings.Contains(string(got), "messages must be an array") {
		t.Fatalf("status=%d cloud=%d body=%s", resp.StatusCode, cloud.Load(), got)
	}
}

func TestSecondLocalServerIsTriedBeforeTheCloud(t *testing.T) {
	for name, first := range map[string]http.RoundTripper{
		"refuses connections": &refusingTransport{},
		"returns 503":         handlerTransport{handler: jsonHandler(503, `{"error":{"message":"loading"}}`, nil)},
	} {
		t.Run(name, func(t *testing.T) {
			var second, cloud atomic.Int64
			proxy := newProxyWithHandlers(t, config.Config{BurstOnError: true, LocalURL: "http://a,http://b"}, jsonHandler(200, okChat, nil), jsonHandler(200, okChat, &cloud))
			pool := withPool(t, proxy, 1, first, handlerTransport{handler: jsonHandler(200, okChat, &second)})
			pool.setModels(0, "m")
			pool.setModels(1, "m")
			resp, got := postChat(t, proxy, `{"model":"openai/m","messages":[]}`, "")
			if resp.StatusCode != 200 || route(resp) != "local/policy" || second.Load() != 1 || cloud.Load() != 0 {
				t.Fatalf("status=%d route=%s second=%d cloud=%d body=%s", resp.StatusCode, route(resp), second.Load(), cloud.Load(), got)
			}
			for _, server := range pool.snapshot() {
				if server.InFlight != 0 {
					t.Fatalf("slot leaked: %+v", server)
				}
			}
		})
	}
}

func TestPoolPrefersTheServerThatHasTheModel(t *testing.T) {
	var a, b atomic.Int64
	proxy := newProxyWithHandlers(t, config.Config{LocalURL: "http://a,http://b"}, jsonHandler(200, okChat, nil), nil)
	pool := withPool(t, proxy, 4, handlerTransport{handler: jsonHandler(200, okChat, &a)}, handlerTransport{handler: jsonHandler(200, okChat, &b)})
	pool.setModels(0, "small")
	pool.setModels(1, "big")
	for range 3 {
		if resp, got := postChat(t, proxy, `{"model":"local/big","messages":[]}`, ""); resp.StatusCode != 200 {
			t.Fatalf("status=%d body=%s", resp.StatusCode, got)
		}
	}
	if a.Load() != 0 || b.Load() != 3 {
		t.Fatalf("hits a=%d b=%d, want 0 and 3", a.Load(), b.Load())
	}
}

func TestPoolSpreadsLoadAndWaitsForAFreeSlot(t *testing.T) {
	pool := newLocalPool(1)
	for _, url := range []string{"http://a", "http://b"} {
		local, err := upstream.NewLocal(url)
		if err != nil {
			t.Fatal(err)
		}
		pool.backends = append(pool.backends, &localBackend{upstream: local, capacity: 1})
	}
	ctx := context.Background()
	first, _ := pool.acquire(ctx, "m", 0, nil, true)
	second, _ := pool.acquire(ctx, "m", 0, nil, true)
	if first == nil || second == nil || first == second {
		t.Fatal("two requests should use two servers")
	}
	if _, result := pool.acquire(ctx, "m", 0, nil, true); result != localSlotFull {
		t.Fatalf("result = %v, want full", result)
	}
	got := make(chan *localBackend, 1)
	go func() {
		backend, _ := pool.acquire(ctx, "m", time.Minute, nil, true)
		got <- backend
	}()
	pool.release(second)
	if backend := <-got; backend != second {
		t.Fatal("the waiter should take the slot that was released")
	}
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	if _, result := pool.acquire(canceled, "m", time.Minute, nil, true); result != localSlotCanceled {
		t.Fatalf("result = %v, want canceled", result)
	}
}

func TestDeadLocalServerIsSkippedThenRetried(t *testing.T) {
	var cloud atomic.Int64
	dead := &refusingTransport{}
	proxy := newProxyWithHandlers(t, config.Config{BurstOnError: true}, jsonHandler(200, okChat, nil), jsonHandler(200, okChat, &cloud))
	pool := withPool(t, proxy, 4, dead)
	now := time.Unix(1_000, 0)
	pool.now = func() time.Time { return now }
	ask := func() {
		t.Helper()
		if resp, got := postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, ""); resp.StatusCode != 200 || route(resp) != "trustedrouter/burst-error" {
			t.Fatalf("status=%d route=%s body=%s", resp.StatusCode, route(resp), got)
		}
	}
	ask()
	ask()
	if dead.dials.Load() != 1 {
		t.Fatalf("dials = %d, want 1: a dead server must not slow every request", dead.dials.Load())
	}
	now = now.Add(breakerBaseDelay)
	ask()
	if dead.dials.Load() != 2 {
		t.Fatalf("dials = %d, want 2 after the pause", dead.dials.Load())
	}
	// With nowhere else to go, the server is always tried.
	resp, _ := postChat(t, proxy, `{"model":"local/m","messages":[]}`, "")
	if resp.StatusCode != http.StatusBadGateway || dead.dials.Load() != 3 {
		t.Fatalf("pinned request: status=%d dials=%d", resp.StatusCode, dead.dials.Load())
	}
}

func TestSlowLocalMessagesRequestMovesToTheCloud(t *testing.T) {
	stuck := make(chan struct{})
	t.Cleanup(func() { close(stuck) })
	local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		select {
		case <-stuck:
		case <-r.Context().Done():
		}
	})
	cloud := jsonHandler(200, `{"id":"msg","type":"message","role":"assistant","content":[{"type":"text","text":"hi"}]}`, nil)
	proxy := newProxyWithHandlers(t, config.Config{
		BurstOnError:   true,
		LocalSlowAfter: time.Millisecond,
		Aliases:        map[string]string{"claude-*": "m"},
	}, local, cloud)
	resp, got := postJSON(t, proxy, messagesPath, `{"model":"claude-sonnet-9-9","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`, "")
	if resp.StatusCode != 200 || route(resp) != "trustedrouter/burst-slow" {
		t.Fatalf("status=%d route=%s body=%s", resp.StatusCode, route(resp), got)
	}
}

func TestMessagesErrorsAlwaysHaveTheAnthropicShape(t *testing.T) {
	message := `{"model":"claude-sonnet-5.6","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`
	forcedCloud := `{"model":"claude-sonnet-5.6","provider":{"only":["anthropic"]},"max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`
	cases := map[string]struct {
		cfg    config.Config
		cloud  http.Handler
		body   string
		status int
		typ    string
	}{
		"cloud off":      {config.Config{Cloud: config.CloudOff}, jsonHandler(200, okChat, nil), forcedCloud, 503, "overloaded_error"},
		"cloud error":    {config.Config{}, jsonHandler(500, `{"error":{"message":"boom"}}`, nil), message, 500, "api_error"},
		"no such route":  {config.Config{}, jsonHandler(404, `{"error":{"message":"nope"}}`, nil), message, 501, "invalid_request_error"},
		"local overload": {config.Config{Aliases: map[string]string{"claude-*": "m"}, LocalMaxConcurrency: 1}, nil, message, 429, "rate_limit_error"},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			proxy := newProxyWithHandlers(t, tc.cfg, jsonHandler(200, okChat, nil), tc.cloud)
			if name == "local overload" {
				proxy.pool.backends[0].inFlight = 1
			}
			resp, got := postJSON(t, proxy, messagesPath, tc.body, "")
			var payload struct {
				Type  string `json:"type"`
				Error struct {
					Type    string `json:"type"`
					Message string `json:"message"`
				} `json:"error"`
			}
			if err := json.Unmarshal(got, &payload); err != nil {
				t.Fatalf("not JSON: %s", got)
			}
			if resp.StatusCode != tc.status || payload.Type != "error" || payload.Error.Type != tc.typ || payload.Error.Message == "" {
				t.Fatalf("status=%d body=%s, want %d %s", resp.StatusCode, got, tc.status, tc.typ)
			}
		})
	}
}

func TestOtherWebsitesCannotUseATokenlessProxy(t *testing.T) {
	for name, tc := range map[string]struct {
		token  string
		header http.Header
		want   int
	}{
		"command line":               {"", http.Header{}, 200},
		"own dashboard":              {"", http.Header{"Origin": {"http://example.com"}, "Sec-Fetch-Site": {"same-origin"}}, 200},
		"another website":            {"", http.Header{"Origin": {"https://evil.test"}, "Sec-Fetch-Site": {"cross-site"}}, 403},
		"another website, no fetch":  {"", http.Header{"Origin": {"https://evil.test"}}, 403},
		"opaque origin":              {"", http.Header{"Origin": {"null"}}, 403},
		"browser app with the token": {"secret", http.Header{"Origin": {"https://app.test"}, "Sec-Fetch-Site": {"cross-site"}, "Authorization": {"Bearer secret"}}, 200},
	} {
		t.Run(name, func(t *testing.T) {
			var hits atomic.Int64
			proxy := newProxyWithHandlers(t, config.Config{Token: tc.token}, jsonHandler(200, okChat, &hits), nil)
			req := httptest.NewRequest(http.MethodPost, chatCompletionsPath, strings.NewReader(`{"model":"m","messages":[]}`))
			req.Header = tc.header
			recorder := httptest.NewRecorder()
			proxy.ServeHTTP(recorder, req)
			if recorder.Code != tc.want || (tc.want != 200 && hits.Load() != 0) {
				t.Fatalf("status = %d hits = %d, want %d: %s", recorder.Code, hits.Load(), tc.want, recorder.Body)
			}
		})
	}
}

func TestTokenlessProxyOnlyAnswersToLocalNames(t *testing.T) {
	for host, want := range map[string]int{
		"localhost:8383": 200, "127.0.0.1:8383": 200, "[::1]:8383": 200, "app.localhost": 200, "host.docker.internal:8383": 200,
		"evil.test:8383": 403, "abc.ngrok.app": 403, "localhost.evil.test": 403, "192.168.1.9:8383": 403,
	} {
		for _, origin := range []string{"", "http://" + host} {
			var hits atomic.Int64
			proxy := newProxyWithHandlers(t, config.Config{Listen: config.DefaultListen}, jsonHandler(200, okChat, &hits), nil)
			req := httptest.NewRequest(http.MethodPost, "http://"+host+chatCompletionsPath, strings.NewReader(`{"model":"m","messages":[]}`))
			if origin != "" {
				req.Header.Set("Origin", origin)
			}
			recorder := httptest.NewRecorder()
			proxy.ServeHTTP(recorder, req)
			if recorder.Code != want || (want != 200 && hits.Load() != 0) {
				t.Errorf("Host %s, Origin %q: status = %d, want %d: %s", host, origin, recorder.Code, want, recorder.Body)
			}

			proxy.cfg.Token = "secret"
			req = httptest.NewRequest(http.MethodPost, "http://"+host+chatCompletionsPath, strings.NewReader(`{"model":"m","messages":[]}`))
			req.Header.Set("Authorization", "Bearer secret")
			recorder = httptest.NewRecorder()
			proxy.ServeHTTP(recorder, req)
			if recorder.Code != 200 {
				t.Errorf("Host %s with the token: status = %d", host, recorder.Code)
			}
		}
	}
}
