package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"log"
	"net/http"
	"net/http/httptest"
	"net/url"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/Lore-Hex/AllRouter/internal/autodetect"
	"github.com/Lore-Hex/AllRouter/internal/brand"
	"github.com/Lore-Hex/AllRouter/internal/config"
	"github.com/Lore-Hex/AllRouter/internal/policy"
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
	backend.modelsAt = p.now()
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
			pool.setModels(0, "openai/m")
			pool.setModels(1, "openai/m")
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
	resp, got := postJSON(t, proxy, messagesPath, `{"model":"claude-sonnet-9-9","stream":true,"max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`, "")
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
		"cloud off":      {config.Config{Cloud: config.CloudOff}, jsonHandler(200, okChat, nil), forcedCloud, 403, "permission_error"},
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

func TestCloudOffReturns403WithoutCloudKey(t *testing.T) {
	t.Parallel()

	local := jsonHandler(200, okChat, nil)

	t.Run("OpenAI endpoints with provider.only return 403 cloud_disabled", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name string
			path string
			body string
		}{
			{"chat", chatCompletionsPath, `{"model":"openai/gpt-4o","provider":{"only":["openai"]},"messages":[]}`},
			{"responses", responsesPath, `{"model":"openai/gpt-4o","provider":{"only":["openai"]},"input":"hi"}`},
			{"embeddings", embeddingsPath, `{"model":"openai/text-embedding-3-small","provider":{"only":["openai"]},"input":"hi"}`},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				p := newProxyWithHandlers(t, config.Config{Cloud: config.CloudOff}, local, nil)
				resp, body := postJSON(t, p, tc.path, tc.body, "")
				var payload struct {
					Error struct {
						Code    string `json:"code"`
						Type    string `json:"type"`
						Message string `json:"message"`
					} `json:"error"`
				}
				if err := json.Unmarshal(body, &payload); err != nil {
					t.Fatalf("not JSON: %s", body)
				}
				if resp.StatusCode != http.StatusForbidden || payload.Error.Code != "cloud_disabled" || payload.Error.Type != "permission_error" || route(resp) != "trustedrouter/forced" {
					t.Fatalf("status=%d route=%s body=%s", resp.StatusCode, route(resp), body)
				}
				if p.stats.cloudBlockedMode.Value() != 1 {
					t.Fatalf("cloud_blocked_mode = %d, want 1", p.stats.cloudBlockedMode.Value())
				}
			})
		}
	})

	t.Run("messages returns 403 in Anthropic error shape", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name      string
			mode      config.CloudMode
			body      string
			wantRoute string
		}{
			{
				name:      "provider.only with cloud off",
				mode:      config.CloudOff,
				body:      `{"model":"claude-sonnet-5.6","provider":{"only":["anthropic"]},"max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`,
				wantRoute: "trustedrouter/forced",
			},
			{
				name:      "unmapped Claude model with cloud off",
				mode:      config.CloudOff,
				body:      `{"model":"claude-sonnet-5.6","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`,
				wantRoute: "trustedrouter/policy",
			},
			{
				name:      "unmapped Claude model with cloud explicit",
				mode:      config.CloudExplicit,
				body:      `{"model":"claude-sonnet-5.6","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`,
				wantRoute: "trustedrouter/policy",
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				p := newProxyWithHandlers(t, config.Config{Cloud: tc.mode}, local, nil)
				resp, body := postJSON(t, p, messagesPath, tc.body, "")
				errType, errMsg := decodeAnthropicError(t, body)
				if resp.StatusCode != http.StatusForbidden || errType != "permission_error" || !strings.Contains(errMsg, "-cloud="+string(tc.mode)) || route(resp) != tc.wantRoute {
					t.Fatalf("status=%d route=%s error=(%q, %q) body=%s", resp.StatusCode, route(resp), errType, errMsg, body)
				}
			})
		}
	})

	t.Run("explicit provider under -cloud=explicit without key still returns 502", func(t *testing.T) {
		t.Parallel()
		p := newProxyWithHandlers(t, config.Config{Cloud: config.CloudExplicit}, local, nil)
		resp, body := postChat(t, p, `{"model":"openai/gpt-4o","provider":{"only":["openai"]},"messages":[]}`, "")
		if resp.StatusCode != http.StatusBadGateway || !strings.Contains(string(body), "no_trustedrouter_upstream") {
			t.Fatalf("status=%d body=%s", resp.StatusCode, body)
		}
	})

	t.Run("local-pinned request with no local server under -cloud=off still returns 502", func(t *testing.T) {
		t.Parallel()
		p := newProxyWithHandlers(t, config.Config{Cloud: config.CloudOff}, nil, nil)
		resp, body := postChat(t, p, `{"model":"local/qwen","messages":[]}`, "")
		if resp.StatusCode != http.StatusBadGateway || !strings.Contains(string(body), "no_local_upstream") {
			t.Fatalf("status=%d body=%s", resp.StatusCode, body)
		}
	})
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

func TestLocalOnlyMarksNeverReachCloudAcrossAllEndpoints(t *testing.T) {
	t.Parallel()

	endpoints := []struct {
		name  string
		path  string
		extra string
	}{
		{name: "chat", path: chatCompletionsPath, extra: `,"messages":[]`},
		{name: "responses", path: responsesPath, extra: `,"input":"hi"`},
		{name: "messages", path: messagesPath, extra: `,"max_tokens":8,"messages":[{"role":"user","content":"hi"}]`},
		{name: "embeddings", path: embeddingsPath, extra: `,"input":"hi"`},
	}
	marks := []struct {
		name  string
		model string
		prov  string
	}{
		{name: "local prefix + non-local order", model: "local/m", prov: `,"provider":{"order":["openai"]}`},
		{name: "mixed-case local prefix + non-local only", model: "Local/m", prov: `,"provider":{"only":["openai"]}`},
		{name: "padded local prefix + bare non-local provider", model: " local/m ", prov: `,"provider":"anthropic"`},
		{name: "local claude prefix + non-local order", model: "local/claude-sonnet-4", prov: `,"provider":{"order":["anthropic"]}`},
		{name: "provider only local + non-local order", model: "m", prov: `,"provider":{"only":["local"],"order":["openai"]}`},
		{name: "provider only local comma string + non-local order", model: "m", prov: `,"provider":{"only":"local","order":"openai,anthropic"}`},
		{name: "provider only Local + empty + claude model + non-local order", model: "claude-sonnet-4", prov: `,"provider":{"only":[" Local ",""],"order":["anthropic"]}`},
		{name: "bare provider local + claude model", model: "anthropic/claude-sonnet-4", prov: `,"provider":"local"`},
	}

	for _, ep := range endpoints {
		for _, mark := range marks {
			t.Run(ep.name+"/"+mark.name, func(t *testing.T) {
				t.Parallel()
				body := `{"model":"` + mark.model + `"` + mark.prov + ep.extra + `}`

				var localHits, cloudHits atomic.Int64
				local := allEndpoints{jsonHandler(200, okChat, &localHits)}
				cloud := jsonHandler(200, okChat, &cloudHits)
				proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", BurstOnError: true}, local, cloud)

				resp, got := postJSON(t, proxy, ep.path, body, "")
				if resp.StatusCode != http.StatusOK || route(resp) != "local/forced" || localHits.Load() != 1 || cloudHits.Load() != 0 {
					t.Fatalf("with local: status=%d route=%s local=%d cloud=%d body=%s", resp.StatusCode, route(resp), localHits.Load(), cloudHits.Load(), got)
				}

				// Without a local server, a local-marked request fails closed and still never calls the cloud.
				var noLocalCloud atomic.Int64
				cloudOnly := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", BurstOnError: true}, nil, jsonHandler(200, okChat, &noLocalCloud))
				resp, got = postJSON(t, cloudOnly, ep.path, body, "")
				if resp.StatusCode != http.StatusBadGateway || resp.Header.Get("X-AllRouter-Route") != "local" || noLocalCloud.Load() != 0 {
					t.Fatalf("without local: status=%d route=%s cloud=%d body=%s", resp.StatusCode, route(resp), noLocalCloud.Load(), got)
				}
			})
		}
	}
}

func TestChatOnlyFieldsStayOutOfOtherAPIsAndPreserveStreamOptions(t *testing.T) {
	t.Parallel()

	t.Run("streamed responses keeps max_output_tokens without max_tokens or stream_options", func(t *testing.T) {
		t.Parallel()
		server := &apiServer{answers: map[string]func(http.ResponseWriter){
			responsesPath: answer(200, "text/event-stream", "event: response.completed\ndata: {\"type\":\"response.completed\"}\n\n"),
		}}
		proxy := newProxyWithHandlers(t, config.Config{}, allEndpoints{server}, nil)
		resp, body := postJSON(t, proxy, responsesPath, `{"model":"local/m","stream":true,"max_output_tokens":128,"input":"hi"}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status=%d body=%s", resp.StatusCode, body)
		}
		var sent map[string]any
		if err := json.Unmarshal([]byte(server.bodies[0]), &sent); err != nil {
			t.Fatalf("unmarshal sent body: %v", err)
		}
		if _, leaked := sent["stream_options"]; leaked {
			t.Fatalf("stream_options leaked into /v1/responses body: %s", server.bodies[0])
		}
		if _, leaked := sent["max_tokens"]; leaked {
			t.Fatalf("max_tokens leaked into /v1/responses body: %s", server.bodies[0])
		}
		if sent["max_output_tokens"] != float64(128) {
			t.Fatalf("max_output_tokens = %v, want 128", sent["max_output_tokens"])
		}
	})

	t.Run("streamed messages does not receive stream_options", func(t *testing.T) {
		t.Parallel()
		server := &apiServer{answers: map[string]func(http.ResponseWriter){
			messagesPath: answer(200, "text/event-stream", "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"),
		}}
		proxy := newProxyWithHandlers(t, config.Config{}, allEndpoints{server}, nil)
		resp, body := postJSON(t, proxy, messagesPath, `{"model":"local/m","stream":true,"max_tokens":32,"messages":[{"role":"user","content":"hi"}]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status=%d body=%s", resp.StatusCode, body)
		}
		var sent map[string]any
		if err := json.Unmarshal([]byte(server.bodies[0]), &sent); err != nil {
			t.Fatalf("unmarshal sent body: %v", err)
		}
		if _, leaked := sent["stream_options"]; leaked {
			t.Fatalf("stream_options leaked into /v1/messages body: %s", server.bodies[0])
		}
	})

	t.Run("streamed chat keeps other stream_options fields and folds max_completion_tokens", func(t *testing.T) {
		t.Parallel()
		server := &apiServer{answers: map[string]func(http.ResponseWriter){
			chatCompletionsPath: answer(200, "text/event-stream", "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"),
		}}
		proxy := newProxyWithHandlers(t, config.Config{}, allEndpoints{server}, nil)
		reqBody := `{"model":"local/m","stream":true,"max_completion_tokens":256,"stream_options":{"continuous_usage_stats":true,"include_usage":false},"messages":[]}`
		resp, body := postJSON(t, proxy, chatCompletionsPath, reqBody, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status=%d body=%s", resp.StatusCode, body)
		}
		var sent map[string]any
		if err := json.Unmarshal([]byte(server.bodies[0]), &sent); err != nil {
			t.Fatalf("unmarshal sent body: %v", err)
		}
		if sent["max_tokens"] != float64(256) {
			t.Fatalf("max_tokens = %v, want 256 (%s)", sent["max_tokens"], server.bodies[0])
		}
		opts, _ := sent["stream_options"].(map[string]any)
		if opts["include_usage"] != true || opts["continuous_usage_stats"] != true {
			t.Fatalf("stream_options = %#v, want include_usage:true and continuous_usage_stats:true", opts)
		}
	})
}

// stallingBody blocks Read until the request context is canceled or Close is called.
type stallingBody struct {
	ctx    context.Context
	closed atomic.Bool
}

func (b *stallingBody) Read([]byte) (int, error) {
	<-b.ctx.Done()
	return 0, b.ctx.Err()
}

func (b *stallingBody) Close() error {
	b.closed.Store(true)
	return nil
}

// countingBody serves unlimited zeros and records how many bytes were read.
type countingBody struct {
	read   atomic.Int64
	closed atomic.Bool
}

func (b *countingBody) Read(p []byte) (int, error) {
	b.read.Add(int64(len(p)))
	return len(p), nil
}

func (b *countingBody) Close() error {
	b.closed.Store(true)
	return nil
}

func TestFailedLocalServerReleasesSlotAndCancelsStalledBody(t *testing.T) {
	t.Parallel()

	t.Run("stalled error body is canceled and first slot is freed before second server runs", func(t *testing.T) {
		t.Parallel()
		var firstBody *stallingBody
		var proxy *Server
		first := roundTripFunc(func(req *http.Request) (*http.Response, error) {
			if req.Body != nil {
				_ = req.Body.Close()
			}
			firstBody = &stallingBody{ctx: req.Context()}
			return &http.Response{
				StatusCode: http.StatusServiceUnavailable,
				Header:     http.Header{"Content-Type": {"application/json"}},
				Body:       firstBody,
			}, nil
		})
		var firstInFlightDuringSecond, totalInFlightDuringSecond int
		second := handlerTransport{handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			snap := proxy.pool.snapshot()
			firstInFlightDuringSecond = snap[0].InFlight
			totalInFlightDuringSecond = int(proxy.stats.inFlightLocal.Value())
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, okChat)
		})}

		proxy = newProxyWithHandlers(t, config.Config{BurstOnError: true, LocalURL: "http://a,http://b"}, jsonHandler(200, okChat, nil), nil)
		proxy.errorBodyTimeout = time.Millisecond
		pool := withPool(t, proxy, 1, first, second)
		pool.setModels(0, "m")
		pool.setModels(1, "m")

		resp, body := postChat(t, proxy, `{"model":"local/m","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status=%d body=%s", resp.StatusCode, body)
		}
		if firstBody == nil || !firstBody.closed.Load() {
			t.Fatal("failed server body was not closed")
		}
		if firstInFlightDuringSecond != 0 || totalInFlightDuringSecond != 1 {
			t.Fatalf("during second attempt: first.inFlight=%d total=%d, want 0 and 1", firstInFlightDuringSecond, totalInFlightDuringSecond)
		}
		for _, st := range pool.snapshot() {
			if st.InFlight != 0 {
				t.Fatalf("slot leaked: %+v", st)
			}
		}
	})

	t.Run("discard bounds bytes read from a huge error body", func(t *testing.T) {
		t.Parallel()
		huge := &countingBody{}
		first := roundTripFunc(func(req *http.Request) (*http.Response, error) {
			if req.Body != nil {
				_ = req.Body.Close()
			}
			return &http.Response{
				StatusCode: http.StatusInternalServerError,
				Header:     http.Header{"Content-Type": {"application/json"}},
				Body:       huge,
			}, nil
		})
		second := handlerTransport{handler: jsonHandler(200, okChat, nil)}
		proxy := newProxyWithHandlers(t, config.Config{BurstOnError: true, LocalURL: "http://a,http://b"}, jsonHandler(200, okChat, nil), nil)
		pool := withPool(t, proxy, 1, first, second)
		pool.setModels(0, "m")
		pool.setModels(1, "m")

		resp, body := postChat(t, proxy, `{"model":"local/m","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status=%d body=%s", resp.StatusCode, body)
		}
		if !huge.closed.Load() {
			t.Fatal("huge error body was not closed")
		}
		if got := huge.read.Load(); got > max404SniffBytes {
			t.Fatalf("failed error read %d bytes, want <= %d", got, max404SniffBytes)
		}
	})
}

func TestPinnedLocalPassesThrough4xxStatusMessageAndRetryAfter(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name       string
		path       string
		reqBody    string
		status     int
		retryAfter string
		respBody   string
		wantMsg    string
	}{
		{
			name:       "chat 429 with Retry-After",
			path:       chatCompletionsPath,
			reqBody:    `{"model":"local/m","messages":[]}`,
			status:     http.StatusTooManyRequests,
			retryAfter: "7",
			respBody:   `{"error":{"message":"too many requests locally"}}`,
			wantMsg:    "too many requests locally",
		},
		{
			name:     "chat 404 model not found",
			path:     chatCompletionsPath,
			reqBody:  `{"model":"local/missing-model","messages":[]}`,
			status:   http.StatusNotFound,
			respBody: `{"error":{"message":"model 'missing-model' not found"}}`,
			wantMsg:  "model 'missing-model' not found",
		},
		{
			name:       "messages 429 with Retry-After in Anthropic shape",
			path:       messagesPath,
			reqBody:    `{"model":"local/m","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`,
			status:     http.StatusTooManyRequests,
			retryAfter: "12",
			respBody:   `{"error":{"message":"local rate limit hit"}}`,
			wantMsg:    "local rate limit hit",
		},
		{
			name:     "messages 404 model not found in Anthropic shape",
			path:     messagesPath,
			reqBody:  `{"model":"local/missing-model","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`,
			status:   http.StatusNotFound,
			respBody: `{"error":{"message":"model 'missing-model' not found"}}`,
			wantMsg:  "model 'missing-model' not found",
		},
		{
			name:     "responses 422 other 4xx",
			path:     responsesPath,
			reqBody:  `{"model":"local/m","input":"hi"}`,
			status:   http.StatusUnprocessableEntity,
			respBody: `{"error":{"message":"invalid parameter"}}`,
			wantMsg:  "invalid parameter",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			var cloudHits atomic.Int64
			local := allEndpoints{http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				if tc.retryAfter != "" {
					w.Header().Set("Retry-After", tc.retryAfter)
				}
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(tc.status)
				_, _ = io.WriteString(w, tc.respBody)
			})}
			proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", BurstOnError: true}, local, jsonHandler(200, okChat, &cloudHits))

			resp, got := postJSON(t, proxy, tc.path, tc.reqBody, "")
			if resp.StatusCode != tc.status {
				t.Fatalf("status=%d, want %d; body=%s", resp.StatusCode, tc.status, got)
			}
			if cloudHits.Load() != 0 {
				t.Fatalf("cloudHits=%d, want 0", cloudHits.Load())
			}
			if tc.retryAfter != "" && resp.Header.Get("Retry-After") != tc.retryAfter {
				t.Fatalf("Retry-After=%q, want %q", resp.Header.Get("Retry-After"), tc.retryAfter)
			}
			if !strings.Contains(string(got), tc.wantMsg) {
				t.Fatalf("body=%s, want message %q", got, tc.wantMsg)
			}
			if tc.path == messagesPath {
				var payload struct {
					Type  string `json:"type"`
					Error struct {
						Type    string `json:"type"`
						Message string `json:"message"`
					} `json:"error"`
				}
				if err := json.Unmarshal(got, &payload); err != nil || payload.Type != "error" || payload.Error.Message == "" {
					t.Fatalf("expected Anthropic error shape, got %s", got)
				}
			}
		})
	}
}

func TestPoolSelectionRankingRoundRobinAndStartupSeed(t *testing.T) {
	t.Parallel()

	t.Run("7a failing server with model never falls back to server known not to have it", func(t *testing.T) {
		t.Parallel()
		var firstServer, wrongServer, cloud atomic.Int64
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", BurstOnError: true, LocalURL: "http://a,http://b"}, jsonHandler(200, okChat, nil), jsonHandler(200, okChat, &cloud))
		pool := withPool(t, proxy, 4,
			handlerTransport{handler: jsonHandler(503, `{"error":{"message":"down"}}`, &firstServer)},
			handlerTransport{handler: jsonHandler(200, okChat, &wrongServer)},
		)
		now := time.Unix(1_000, 0)
		pool.now = func() time.Time { return now }
		pool.setModels(0, "openai/wanted")
		pool.setModels(1, "other")

		resp, body := postChat(t, proxy, `{"model":"openai/wanted","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK || route(resp) != "trustedrouter/burst-error" || firstServer.Load() != 1 || wrongServer.Load() != 0 || cloud.Load() != 1 {
			t.Fatalf("status=%d route=%s first=%d wrongServer=%d cloud=%d body=%s", resp.StatusCode, route(resp), firstServer.Load(), wrongServer.Load(), cloud.Load(), body)
		}

		// Even when server B's list is older than localModelsTTL, server A is
		// still known to have the model, so B must still not be called.
		pool.mu.Lock()
		pool.backends[1].modelsAt = now.Add(-2 * localModelsTTL)
		pool.mu.Unlock()
		resp, body = postChat(t, proxy, `{"model":"local/openai/wanted","messages":[]}`, "")
		if resp.StatusCode != http.StatusBadGateway || firstServer.Load() != 2 || wrongServer.Load() != 0 {
			t.Fatalf("pinned after failure: status=%d first=%d wrongServer=%d body=%s", resp.StatusCode, firstServer.Load(), wrongServer.Load(), body)
		}
	})

	t.Run("7b resting server with model falls back to healthy unknown instead of cloud", func(t *testing.T) {
		t.Parallel()
		var unknownHits, cloudHits atomic.Int64
		dead := &refusingTransport{}
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", BurstOnError: true, LocalURL: "http://a,http://b"}, jsonHandler(200, okChat, nil), jsonHandler(200, okChat, &cloudHits))
		pool := withPool(t, proxy, 4, dead, handlerTransport{handler: jsonHandler(200, okChat, &unknownHits)})
		now := time.Unix(1_000, 0)
		pool.now = func() time.Time { return now }
		pool.setModels(0, "openai/m")
		// Backend 1 keeps modelsKnown=false; mark refreshing so refreshModels doesn't populate it during the test.
		pool.mu.Lock()
		pool.backends[1].refreshed = make(chan struct{})
		pool.mu.Unlock()
		pool.connectFailed(pool.backends[0])

		resp, body := postChat(t, proxy, `{"model":"openai/m","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK || route(resp) != "local/policy" || unknownHits.Load() != 1 || cloudHits.Load() != 0 || dead.dials.Load() != 0 {
			t.Fatalf("status=%d route=%s unknown=%d cloud=%d dead=%d body=%s", resp.StatusCode, route(resp), unknownHits.Load(), cloudHits.Load(), dead.dials.Load(), body)
		}
	})

	t.Run("7b without cloud healthy server still beats resting server", func(t *testing.T) {
		t.Parallel()
		var healthyHits atomic.Int64
		dead := &refusingTransport{}
		proxy := newProxyWithHandlers(t, config.Config{LocalURL: "http://a,http://b"}, jsonHandler(200, okChat, nil), nil)
		pool := withPool(t, proxy, 4, dead, handlerTransport{handler: jsonHandler(200, okChat, &healthyHits)})
		now := time.Unix(1_000, 0)
		pool.now = func() time.Time { return now }
		pool.setModels(0, "m")
		pool.mu.Lock()
		pool.backends[1].refreshed = make(chan struct{})
		pool.mu.Unlock()
		pool.connectFailed(pool.backends[0])

		resp, body := postChat(t, proxy, `{"model":"local/m","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK || healthyHits.Load() != 1 || dead.dials.Load() != 0 {
			t.Fatalf("status=%d healthy=%d dead=%d body=%s", resp.StatusCode, healthyHits.Load(), dead.dials.Load(), body)
		}

		// When all candidates are resting and there is no cloud, resting-with-model beats resting-unknown.
		pool.connectFailed(pool.backends[1])
		got, slot := pool.acquire(context.Background(), "m", 0, nil, true)
		if slot != localSlotAcquired || got != pool.backends[0] {
			t.Fatalf("all resting: got=%v slot=%v, want backend 0", got, slot)
		}
		pool.release(got)
	})

	t.Run("7c equal load rotates in turn", func(t *testing.T) {
		t.Parallel()
		var a, b, c atomic.Int64
		proxy := newProxyWithHandlers(t, config.Config{LocalURL: "http://a,http://b,http://c"}, jsonHandler(200, okChat, nil), nil)
		pool := withPool(t, proxy, 4,
			handlerTransport{handler: jsonHandler(200, okChat, &a)},
			handlerTransport{handler: jsonHandler(200, okChat, &b)},
			handlerTransport{handler: jsonHandler(200, okChat, &c)},
		)
		pool.setModels(0, "m")
		pool.setModels(1, "m")
		pool.setModels(2, "m")

		for range 6 {
			resp, body := postChat(t, proxy, `{"model":"local/m","messages":[]}`, "")
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("status=%d body=%s", resp.StatusCode, body)
			}
		}
		if a.Load() != 2 || b.Load() != 2 || c.Load() != 2 {
			t.Fatalf("hits a=%d b=%d c=%d, want 2/2/2", a.Load(), b.Load(), c.Load())
		}
	})

	t.Run("missing model across all servers returns localSlotNoModel", func(t *testing.T) {
		t.Parallel()
		proxy := newProxyWithHandlers(t, config.Config{LocalURL: "http://a,http://b"}, jsonHandler(200, okChat, nil), nil)
		pool := withPool(t, proxy, 4,
			handlerTransport{handler: jsonHandler(200, okChat, nil)},
			handlerTransport{handler: jsonHandler(200, okChat, nil)},
		)
		now := time.Unix(1_000, 0)
		pool.now = func() time.Time { return now }
		pool.setModels(0, "x")
		pool.setModels(1, "y")

		if _, slot := pool.acquire(context.Background(), "z", 0, nil, true); slot != localSlotNoModel {
			t.Fatalf("missing model: slot=%v, want localSlotNoModel", slot)
		}
	})

	t.Run("startup seeded models steer the very first request", func(t *testing.T) {
		t.Parallel()
		var a, b atomic.Int64
		proxy := newProxyWithHandlers(t, config.Config{LocalURL: "http://locala.test,http://localb.test"}, jsonHandler(200, okChat, nil), nil)
		withPool(t, proxy, 4,
			handlerTransport{handler: jsonHandler(200, okChat, &a)},
			handlerTransport{handler: jsonHandler(200, okChat, &b)},
		)
		proxy.SeedLocalModels(map[string][]string{
			"http://locala.test/v1": {"small"},
			"http://localb.test/v1": {"big"},
		})

		resp, body := postChat(t, proxy, `{"model":"local/big","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK || a.Load() != 0 || b.Load() != 1 {
			t.Fatalf("status=%d a=%d b=%d body=%s", resp.StatusCode, a.Load(), b.Load(), body)
		}
	})
}

func TestMessagesRefusedTokenAndPlainTextCloudErrorUseAnthropicShape(t *testing.T) {
	t.Parallel()

	assertAnthropicErr := func(t *testing.T, resp *http.Response, body []byte, wantStatus int, wantType, wantSubstr string) {
		t.Helper()
		if resp.StatusCode != wantStatus {
			t.Fatalf("status=%d, want %d; body=%s", resp.StatusCode, wantStatus, body)
		}
		if ct := resp.Header.Get("Content-Type"); !strings.Contains(ct, "application/json") {
			t.Fatalf("Content-Type=%q, want application/json; body=%s", ct, body)
		}
		var payload struct {
			Type  string `json:"type"`
			Error struct {
				Type    string `json:"type"`
				Message string `json:"message"`
			} `json:"error"`
		}
		if err := json.Unmarshal(body, &payload); err != nil {
			t.Fatalf("not valid JSON: %v\n%s", err, body)
		}
		if payload.Type != "error" || payload.Error.Type != wantType || !strings.Contains(payload.Error.Message, wantSubstr) {
			t.Fatalf("body=%s, want Anthropic error type=%q containing %q", body, wantType, wantSubstr)
		}
	}

	t.Run("missing or wrong token on /v1/messages", func(t *testing.T) {
		t.Parallel()
		proxy := newProxyWithHandlers(t, config.Config{Token: "secret"}, jsonHandler(200, okChat, nil), nil)
		resp, body := postJSON(t, proxy, messagesPath, `{"model":"local/m","max_tokens":8,"messages":[]}`, "wrong")
		assertAnthropicErr(t, resp, body, http.StatusUnauthorized, "authentication_error", "missing or invalid")

		// /v1/chat/completions still uses the OpenAI error shape.
		chatResp, chatBody := postJSON(t, proxy, chatCompletionsPath, `{"model":"m","messages":[]}`, "wrong")
		if chatResp.StatusCode != http.StatusUnauthorized {
			t.Fatalf("chat status=%d body=%s", chatResp.StatusCode, chatBody)
		}
		assertErrorEnvelope(t, chatBody)
	})

	t.Run("tokenless cross-site refusal on /v1/messages", func(t *testing.T) {
		t.Parallel()
		proxy := newProxyWithHandlers(t, config.Config{Listen: config.DefaultListen}, jsonHandler(200, okChat, nil), nil)
		req := httptest.NewRequest(http.MethodPost, "http://evil.test:8383"+messagesPath, strings.NewReader(`{"model":"local/m","max_tokens":8,"messages":[]}`))
		rec := httptest.NewRecorder()
		proxy.ServeHTTP(rec, req)
		assertAnthropicErr(t, rec.Result(), rec.Body.Bytes(), http.StatusForbidden, "permission_error", "evil.test")
	})

	t.Run("plain-text error from cloud reaches /v1/messages in Anthropic shape", func(t *testing.T) {
		t.Parallel()
		for _, stream := range []bool{false, true} {
			name := "json"
			reqBody := `{"model":"claude-sonnet-4","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`
			if stream {
				name = "stream"
				reqBody = `{"model":"claude-sonnet-4","stream":true,"max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`
			}
			t.Run(name, func(t *testing.T) {
				t.Parallel()
				cloud := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					_, _ = io.Copy(io.Discard, r.Body)
					w.Header().Set("Content-Type", "text/plain; charset=utf-8")
					w.WriteHeader(http.StatusBadGateway)
					_, _ = io.WriteString(w, "upstream connect error")
				})
				proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, nil, cloud)
				resp, body := postJSON(t, proxy, messagesPath, reqBody, "")
				assertAnthropicErr(t, resp, body, http.StatusBadGateway, "api_error", "upstream connect error")
			})
		}
	})
}

func TestDashboardSavedBackupModelsSurviveRestartWithoutPreset(t *testing.T) {
	t.Parallel()

	configFile := filepath.Join(t.TempDir(), "config.json")
	catalogModel := pricedModel("moonshotai/kimi-k3", "0.000001", "0.000002")

	// Start without -preset=backuprouter and save backup models through the dashboard API.
	first := newProxyWithHandlers(t, config.Config{
		TRAPIKey:   "tr-key",
		ConfigFile: configFile,
	}, nil, jsonHandler(200, okChat, nil))
	setCatalogModels(first, catalogModel)

	putReq := httptest.NewRequest(http.MethodPut, backupConfigPath, strings.NewReader(`{"backup_models":["moonshotai/kimi-k3"]}`))
	putRec := httptest.NewRecorder()
	first.ServeHTTP(putRec, putReq)
	if putRec.Code != http.StatusOK {
		t.Fatalf("PUT /config/backups status=%d body=%s", putRec.Code, putRec.Body.String())
	}

	// Simulate restart without -preset=backuprouter.
	restartedCfg, err := config.Parse(
		[]string{"-config-file", configFile, "-state-file", "", "-token", "secret"},
		func(k string) (string, bool) {
			if k == "TRUSTEDROUTER_API_KEY" {
				return "tr-key", true
			}
			return "", false
		},
		&bytes.Buffer{},
	)
	if err != nil {
		t.Fatalf("config.Parse() error = %v", err)
	}

	var seenCloudBody []byte
	cloud := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == modelsPath {
			http.Error(w, "", http.StatusServiceUnavailable)
			return
		}
		seenCloudBody, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, okChat)
	})
	second := newProxyWithHandlers(t, restartedCfg, nil, cloud)
	resp, body := postChat(t, second, `{"model":"anthropic/claude-sonnet-4","messages":[]}`, "secret")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status=%d body=%s", resp.StatusCode, body)
	}
	if !strings.Contains(string(seenCloudBody), `"models":["moonshotai/kimi-k3"]`) {
		t.Fatalf("restarted server dropped saved backup models: %s", seenCloudBody)
	}
}

func TestOllamaLatestTagMatchesUntaggedModelName(t *testing.T) {
	t.Parallel()

	var a, b atomic.Int64
	proxy := newProxyWithHandlers(t, config.Config{LocalURL: "http://a,http://b"}, jsonHandler(200, okChat, nil), nil)
	pool := withPool(t, proxy, 4,
		handlerTransport{handler: jsonHandler(200, okChat, &a)},
		handlerTransport{handler: jsonHandler(200, okChat, &b)},
	)
	pool.setModels(0, "llama3:latest", "mistral", "library/qwen3:latest")
	pool.setModels(1, "other:latest")

	for _, model := range []string{"local/llama3", "local/mistral:latest", "local/library/qwen3"} {
		resp, body := postChat(t, proxy, `{"model":"`+model+`","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("model %s: status=%d body=%s", model, resp.StatusCode, body)
		}
	}
	if a.Load() != 3 || b.Load() != 0 {
		t.Fatalf("hits a=%d b=%d, want 3 and 0", a.Load(), b.Load())
	}

	// Explicit non-latest tags must not match :latest or untagged entries.
	resp, body := postChat(t, proxy, `{"model":"local/llama3:8b","messages":[]}`, "")
	if resp.StatusCode != http.StatusNotFound || a.Load() != 3 || b.Load() != 0 {
		t.Fatalf("llama3:8b: status=%d a=%d b=%d body=%s", resp.StatusCode, a.Load(), b.Load(), body)
	}
}

func TestBareClaudeOnMessagesKeepsOriginalModelWithBurstFallbackSet(t *testing.T) {
	t.Parallel()

	var localHits atomic.Int64
	var seenCloudBody []byte
	cloud := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == modelsPath {
			http.NotFound(w, r)
			return
		}
		seenCloudBody, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", jsonType)
		_, _ = io.WriteString(w, okMessage)
	})
	proxy := newProxyWithHandlers(t, config.Config{
		TRAPIKey:           "tr-key",
		BurstOnError:       true,
		BurstFallbackModel: "z-ai/glm-5.4",
	}, allEndpoints{jsonHandler(200, okMessage, &localHits)}, cloud)

	resp, body := postJSON(t, proxy, messagesPath, `{"model":"claude-sonnet-5","max_tokens":32,"messages":[{"role":"user","content":"hi"}]}`, "")
	if resp.StatusCode != http.StatusOK || route(resp) != "trustedrouter/policy" || localHits.Load() != 0 {
		t.Fatalf("status=%d route=%s localHits=%d body=%s", resp.StatusCode, route(resp), localHits.Load(), body)
	}
	var forwarded struct {
		Model string `json:"model"`
	}
	if err := json.Unmarshal(seenCloudBody, &forwarded); err != nil {
		t.Fatalf("decode cloud body: %v (%s)", err, seenCloudBody)
	}
	if forwarded.Model != "claude-sonnet-5" {
		t.Fatalf("cloud received model %q, want claude-sonnet-5 (body=%s)", forwarded.Model, seenCloudBody)
	}

	// A 404 from the cloud for that Claude model must also stay 404 (not 501).
	cloud404 := answerHandler(http.StatusNotFound, jsonType, `{"type":"error","error":{"type":"not_found_error","message":"model 'claude-sonnet-5' not found"}}`)
	proxy404 := newProxyWithHandlers(t, config.Config{
		TRAPIKey:           "tr-key",
		BurstOnError:       true,
		BurstFallbackModel: "z-ai/glm-5.4",
	}, allEndpoints{jsonHandler(200, okMessage, nil)}, cloud404)
	resp, body = postJSON(t, proxy404, messagesPath, `{"model":"claude-sonnet-5","max_tokens":32,"messages":[{"role":"user","content":"hi"}]}`, "")
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("cloud 404 status=%d, want 404 (body=%s)", resp.StatusCode, body)
	}
}

func TestLocalSlowAfterAppliesOnlyToStreams(t *testing.T) {
	t.Parallel()

	var cloudHits atomic.Int64
	enteredLocal := make(chan struct{})
	releaseLocal := make(chan struct{})
	local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		close(enteredLocal)
		select {
		case <-releaseLocal:
		case <-r.Context().Done():
			return
		}
		w.Header().Set("Content-Type", jsonType)
		_, _ = io.WriteString(w, okChat)
	})
	proxy := newProxyWithHandlers(t, config.Config{
		TRAPIKey:       "tr-key",
		BurstOnError:   true,
		LocalSlowAfter: time.Nanosecond,
	}, local, jsonHandler(200, okChat, &cloudHits))

	// Check hedgeAfter directly for deterministic non-stream vs stream gating.
	nonStreamDec := policy.Decision{Route: policy.RouteLocal, Reason: policy.ReasonPolicy, BurstAllowed: true, View: policy.RequestView{Model: "openai/gpt-4o", Stream: false}}
	streamDec := policy.Decision{Route: policy.RouteLocal, Reason: policy.ReasonPolicy, BurstAllowed: true, View: policy.RequestView{Model: "openai/gpt-4o", Stream: true}}
	if got := proxy.hedgeAfter(nonStreamDec); got != 0 {
		t.Fatalf("hedgeAfter(non-stream) = %v, want 0", got)
	}
	if got := proxy.hedgeAfter(streamDec); got != time.Nanosecond {
		t.Fatalf("hedgeAfter(stream) = %v, want 1ns", got)
	}

	// Verify through the real handler that a non-streaming request waits on local.
	done := make(chan struct{})
	var resp *http.Response
	var body []byte
	go func() {
		defer close(done)
		resp, body = postChat(t, proxy, `{"model":"openai/gpt-4o","stream":false,"messages":[]}`, "")
	}()
	<-enteredLocal
	close(releaseLocal)
	<-done
	if resp.StatusCode != http.StatusOK || route(resp) != "local/policy" || cloudHits.Load() != 0 {
		t.Fatalf("non-stream: status=%d route=%s cloud=%d body=%s", resp.StatusCode, route(resp), cloudHits.Load(), body)
	}
}

func TestConcurrentConnectionFailuresCountAsOnePause(t *testing.T) {
	t.Parallel()

	const parallel = 4
	arrived := make(chan struct{}, parallel)
	release := make(chan struct{})
	var dials atomic.Int64
	flaky := roundTripFunc(func(req *http.Request) (*http.Response, error) {
		if req.Body != nil {
			_ = req.Body.Close()
		}
		if dials.Add(1) <= parallel {
			arrived <- struct{}{}
			<-release
		}
		return nil, errors.New("connection refused")
	})

	var cloud atomic.Int64
	proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", BurstOnError: true}, jsonHandler(200, okChat, nil), jsonHandler(200, okChat, &cloud))
	pool := withPool(t, proxy, parallel, flaky)
	now := time.Unix(1_000, 0)
	var clockMu sync.Mutex
	pool.now = func() time.Time {
		clockMu.Lock()
		defer clockMu.Unlock()
		return now
	}

	var wg sync.WaitGroup
	for range parallel {
		wg.Add(1)
		go func() {
			defer wg.Done()
			resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, "")
			if resp.StatusCode != http.StatusOK || route(resp) != "trustedrouter/burst-error" {
				t.Errorf("status=%d route=%s body=%s", resp.StatusCode, route(resp), body)
			}
		}()
	}
	for range parallel {
		<-arrived
	}
	close(release)
	wg.Wait()

	pool.mu.Lock()
	failures := pool.backends[0].failures
	openUntil := pool.backends[0].openUntil
	pool.mu.Unlock()
	if failures != 1 {
		t.Fatalf("failures = %d after %d simultaneous failures, want 1", failures, parallel)
	}
	if !openUntil.Equal(now.Add(breakerBaseDelay)) {
		t.Fatalf("openUntil = %v, want %v (+%s)", openUntil, now.Add(breakerBaseDelay), breakerBaseDelay)
	}

	// Advancing by one base delay (2s) must retry the local server, not wait 16s.
	clockMu.Lock()
	now = now.Add(breakerBaseDelay)
	clockMu.Unlock()
	resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, "")
	if resp.StatusCode != http.StatusOK || dials.Load() != parallel+1 {
		t.Fatalf("after 2s pause: status=%d dials=%d, want %d; body=%s", resp.StatusCode, dials.Load(), parallel+1, body)
	}
}

type failingFirstByteBody struct{ err error }

func (b failingFirstByteBody) Read([]byte) (int, error) { return 0, b.err }
func (b failingFirstByteBody) Close() error             { return nil }

func TestSlowAfterDeathBeforeFirstTokenFailsOver(t *testing.T) {
	t.Parallel()

	dyingLocal := roundTripFunc(func(req *http.Request) (*http.Response, error) {
		if req.Body != nil {
			_ = req.Body.Close()
		}
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": {"text/event-stream"}},
			Body:       failingFirstByteBody{err: io.ErrUnexpectedEOF},
		}, nil
	})

	t.Run("tries next local server first", func(t *testing.T) {
		t.Parallel()
		var secondHits, cloudHits atomic.Int64
		secondLocal := handlerTransport{handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			secondHits.Add(1)
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: from-second\n\n")
		})}
		proxy := newProxyWithHandlers(t, config.Config{
			TRAPIKey:       "tr-key",
			BurstOnError:   true,
			LocalSlowAfter: time.Minute,
			LocalURL:       "http://a,http://b",
		}, jsonHandler(200, okChat, nil), jsonHandler(200, okChat, &cloudHits))
		pool := withPool(t, proxy, 1, dyingLocal, secondLocal)
		pool.setModels(0, "openai/gpt-4o")
		pool.setModels(1, "openai/gpt-4o")

		resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","stream":true,"messages":[]}`, "")
		if resp.StatusCode != http.StatusOK || route(resp) != "local/policy" || secondHits.Load() != 1 || cloudHits.Load() != 0 {
			t.Fatalf("status=%d route=%s second=%d cloud=%d body=%s", resp.StatusCode, route(resp), secondHits.Load(), cloudHits.Load(), body)
		}
		if !strings.Contains(string(body), "from-second") {
			t.Fatalf("body = %q, want from-second", body)
		}
	})

	t.Run("falls back to cloud when no other local server exists", func(t *testing.T) {
		t.Parallel()
		var cloudHits atomic.Int64
		cloud := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			if r.URL.Path == modelsPath {
				http.Error(w, "", http.StatusServiceUnavailable)
				return
			}
			cloudHits.Add(1)
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: from-cloud\n\n")
		})
		proxy := newProxyWithHandlers(t, config.Config{
			TRAPIKey:       "tr-key",
			BurstOnError:   true,
			LocalSlowAfter: time.Minute,
		}, jsonHandler(200, okChat, nil), cloud)
		withPool(t, proxy, 1, dyingLocal)

		resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","stream":true,"messages":[]}`, "")
		if resp.StatusCode != http.StatusOK || route(resp) != "trustedrouter/burst-error" || cloudHits.Load() != 1 {
			t.Fatalf("status=%d route=%s cloud=%d body=%s", resp.StatusCode, route(resp), cloudHits.Load(), body)
		}
		if !strings.Contains(string(body), "from-cloud") {
			t.Fatalf("body = %q, want from-cloud", body)
		}
	})
}

func TestCORSPreflightAndResponsesRequireConfiguredToken(t *testing.T) {
	t.Run("with token preflight returns 204 and real request still requires token", func(t *testing.T) {
		upstreamWithCORS := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			// Upstream CORS headers must never override ours or enable credentials.
			w.Header().Set("Access-Control-Allow-Origin", "*")
			w.Header().Set("Access-Control-Allow-Credentials", "true")
			w.Header().Set("Vary", "Accept-Encoding")
			w.Header().Set("Content-Type", jsonType)
			_, _ = io.WriteString(w, okChat)
		})
		proxy := newProxyWithHandlers(t, config.Config{Token: "secret"}, upstreamWithCORS, nil)

		// Browser preflight OPTIONS has no token.
		optReq := httptest.NewRequest(http.MethodOptions, messagesPath, nil)
		optReq.Header.Set("Origin", "https://app.example")
		optReq.Header.Set("Access-Control-Request-Method", "POST")
		optReq.Header.Set("Access-Control-Request-Headers", "authorization, content-type, x-api-key, anthropic-version, anthropic-beta, anthropic-dangerous-direct-browser-access, x-stainless-os")
		optRec := httptest.NewRecorder()
		proxy.ServeHTTP(optRec, optReq)
		if optRec.Code != http.StatusNoContent {
			t.Fatalf("OPTIONS status = %d, want 204: %s", optRec.Code, optRec.Body)
		}
		if got := optRec.Header().Get("Access-Control-Allow-Origin"); got != "https://app.example" {
			t.Fatalf("Allow-Origin = %q", got)
		}
		if got := optRec.Header().Get("Access-Control-Allow-Credentials"); got != "" {
			t.Fatalf("Allow-Credentials = %q, want empty", got)
		}
		if !strings.Contains(strings.Join(optRec.Header().Values("Vary"), ","), "Origin") {
			t.Fatalf("Vary = %v, want Origin", optRec.Header().Values("Vary"))
		}
		allowHeaders := strings.ToLower(optRec.Header().Get("Access-Control-Allow-Headers"))
		if strings.Contains(allowHeaders, "*") {
			t.Fatalf("Allow-Headers must not use wildcard: %q", allowHeaders)
		}
		for _, want := range []string{"authorization", "content-type", "x-api-key", "anthropic-version", "anthropic-beta", "anthropic-dangerous-direct-browser-access", "x-stainless-os"} {
			if !strings.Contains(allowHeaders, want) {
				t.Fatalf("Allow-Headers missing %q: %q", want, allowHeaders)
			}
		}
		expose := optRec.Header().Get("Access-Control-Expose-Headers")
		for _, want := range []string{"X-AllRouter-Route", "X-AllRouter-Reason", "X-AllRouter-Saved-USD"} {
			if !strings.Contains(expose, want) {
				t.Fatalf("Expose-Headers missing %q: %q", want, expose)
			}
		}

		// Real request without token still gets 401, with CORS headers.
		unauthReq := httptest.NewRequest(http.MethodPost, chatCompletionsPath, strings.NewReader(`{"model":"m","messages":[]}`))
		unauthReq.Header.Set("Origin", "https://app.example")
		unauthRec := httptest.NewRecorder()
		proxy.ServeHTTP(unauthRec, unauthReq)
		if unauthRec.Code != http.StatusUnauthorized {
			t.Fatalf("unauthenticated POST status = %d, want 401", unauthRec.Code)
		}
		if unauthRec.Header().Get("Access-Control-Allow-Origin") != "https://app.example" || unauthRec.Header().Get("Access-Control-Allow-Credentials") != "" {
			t.Fatalf("401 CORS headers = %v", unauthRec.Header())
		}

		// Real request with token succeeds and keeps our CORS headers (no credentials).
		authReq := httptest.NewRequest(http.MethodPost, chatCompletionsPath, strings.NewReader(`{"model":"m","messages":[]}`))
		authReq.Header.Set("Origin", "https://app.example")
		authReq.Header.Set("Authorization", "Bearer secret")
		authRec := httptest.NewRecorder()
		proxy.ServeHTTP(authRec, authReq)
		if authRec.Code != http.StatusOK {
			t.Fatalf("authenticated POST status = %d, want 200: %s", authRec.Code, authRec.Body)
		}
		if got := authRec.Header().Get("Access-Control-Allow-Origin"); got != "https://app.example" {
			t.Fatalf("POST Allow-Origin = %q", got)
		}
		if got := authRec.Header().Get("Access-Control-Allow-Credentials"); got != "" {
			t.Fatalf("POST Allow-Credentials = %q, want empty", got)
		}
		vary := strings.Join(authRec.Header().Values("Vary"), ",")
		if !strings.Contains(vary, "Origin") {
			t.Fatalf("POST Vary = %q, want Origin", vary)
		}
		if got := authRec.Header().Get("Access-Control-Expose-Headers"); !strings.Contains(got, "X-AllRouter-Route") {
			t.Fatalf("POST Expose-Headers = %q", got)
		}
	})

	t.Run("without token OPTIONS from another origin is still refused with 403", func(t *testing.T) {
		proxy := newProxyWithHandlers(t, config.Config{}, jsonHandler(200, okChat, nil), nil)
		req := httptest.NewRequest(http.MethodOptions, chatCompletionsPath, nil)
		req.Header.Set("Origin", "https://evil.test")
		req.Header.Set("Access-Control-Request-Method", "POST")
		rec := httptest.NewRecorder()
		proxy.ServeHTTP(rec, req)
		if rec.Code != http.StatusForbidden {
			t.Fatalf("status = %d, want 403", rec.Code)
		}
		if got := rec.Header().Get("Access-Control-Allow-Origin"); got != "" {
			t.Fatalf("tokenless proxy sent Allow-Origin = %q", got)
		}
	})

	t.Run("BurstyRouter exposes its own headers", func(t *testing.T) {
		brand.Use(brand.BurstyRouter)
		t.Cleanup(func() { brand.Use(brand.AllRouter) })
		proxy := newProxyWithHandlers(t, config.Config{Token: "secret"}, jsonHandler(200, okChat, nil), nil)
		req := httptest.NewRequest(http.MethodOptions, chatCompletionsPath, nil)
		req.Header.Set("Origin", "https://app.example")
		rec := httptest.NewRecorder()
		proxy.ServeHTTP(rec, req)
		expose := rec.Header().Get("Access-Control-Expose-Headers")
		if rec.Code != http.StatusNoContent || !strings.Contains(expose, "X-Bursty-Route") || strings.Contains(expose, "AllRouter") {
			t.Fatalf("BurstyRouter preflight status=%d expose=%q", rec.Code, expose)
		}
	})
}

func TestUnknownSlashedLocalModelStaysLocalWhenCloudListIsInMemory(t *testing.T) {
	t.Parallel()

	t.Run("stays local when cached cloud list lacks the model", func(t *testing.T) {
		t.Parallel()
		var cloudHits, catalogHits atomic.Int64
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", BurstOnError: true},
			jsonHandler(http.StatusServiceUnavailable, `{"error":{"message":"local gpu busy"}}`, nil),
			// Names a model with a known price, so that no price is looked up in the background.
			jsonHandler(200, strings.Replace(okChat, `"model":"m"`, `"model":"openai/gpt-4o"`, 1), &cloudHits),
		)
		proxy.catalog = &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
			catalogHits.Add(1)
			return nil, errors.New("must not fetch catalog")
		})}
		setCatalogModels(proxy, pricedModel("openai/gpt-4o", "0.000001", "0.000002"))

		resp, body := postChat(t, proxy, `{"model":"lmstudio-community/qwen3-coder","messages":[]}`, "")
		if resp.StatusCode != http.StatusServiceUnavailable || cloudHits.Load() != 0 || catalogHits.Load() != 0 {
			t.Fatalf("status=%d cloud=%d catalog=%d body=%s", resp.StatusCode, cloudHits.Load(), catalogHits.Load(), body)
		}
		if !strings.Contains(string(body), "local gpu busy") {
			t.Fatalf("body = %s, want local error preserved", body)
		}

		// A cloud model with a routing suffix like ":nitro" still matches and bursts.
		resp, body = postChat(t, proxy, `{"model":"openai/gpt-4o:nitro","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK || route(resp) != "trustedrouter/burst-error" || cloudHits.Load() != 1 || catalogHits.Load() != 0 {
			t.Fatalf(":nitro burst: status=%d route=%s cloud=%d catalog=%d body=%s", resp.StatusCode, route(resp), cloudHits.Load(), catalogHits.Load(), body)
		}
	})

	t.Run("keeps existing burst behavior when fetching unknown cloud list fails", func(t *testing.T) {
		t.Parallel()
		var cloudHits, modelHits atomic.Int64
		cloud := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == modelsPath {
				modelHits.Add(1)
				http.Error(w, "down", http.StatusServiceUnavailable)
				return
			}
			jsonHandler(200, okChat, &cloudHits).ServeHTTP(w, r)
		})
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", BurstOnError: true},
			jsonHandler(http.StatusServiceUnavailable, `{"error":{"message":"local down"}}`, nil),
			cloud,
		)

		resp, body := postChat(t, proxy, `{"model":"lmstudio-community/qwen3-coder","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK || route(resp) != "trustedrouter/burst-error" || cloudHits.Load() != 1 || modelHits.Load() != 1 {
			t.Fatalf("unknown list: status=%d route=%s cloud=%d models=%d body=%s", resp.StatusCode, route(resp), cloudHits.Load(), modelHits.Load(), body)
		}
	})
}

func TestBackgroundLocalDiscoveryAdoptsServerAndStopsLooking(t *testing.T) {
	var localHits, cloudHits, probeCalls atomic.Int64
	proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", BurstOnError: true}, nil, jsonHandler(200, okChat, &cloudHits))

	// Before any local server appears, plain models go to the cloud as before.
	resp, body := postChat(t, proxy, `{"model":"llama3","messages":[]}`, "")
	if resp.StatusCode != http.StatusOK || route(resp) != "trustedrouter/policy" || cloudHits.Load() != 1 {
		t.Fatalf("before discovery: status=%d route=%s cloud=%d body=%s", resp.StatusCode, route(resp), cloudHits.Load(), body)
	}
	proxy.pricer.wait()

	var logBuf bytes.Buffer
	origOut := log.Writer()
	log.SetOutput(&logBuf)
	t.Cleanup(func() { log.SetOutput(origOut) })

	ticks := make(chan time.Time)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	var ready atomic.Bool
	probeDone := make(chan struct{}, 2)
	done := make(chan struct{})
	go func() {
		defer close(done)
		proxy.watchLocalServers(ctx, ticks, func(context.Context) []autodetect.Result {
			probeCalls.Add(1)
			defer func() { probeDone <- struct{}{} }()
			if !ready.Load() {
				return nil
			}
			return []autodetect.Result{{
				Name:       "Ollama",
				URL:        "http://127.0.0.1:11434/v1",
				ModelCount: 1,
				Models:     []string{"llama3"},
			}}
		}, func(rawURL string) (*upstream.Local, error) {
			return upstream.NewLocalWithHTTPClient(rawURL, &http.Client{
				Transport: handlerTransport{handler: jsonHandler(200, okChat, &localHits)},
			})
		})
	}()

	// First tick: still nothing running; requests stay on cloud.
	ticks <- time.Unix(30, 0)
	<-probeDone
	resp, body = postChat(t, proxy, `{"model":"llama3","messages":[]}`, "")
	if resp.StatusCode != http.StatusOK || route(resp) != "trustedrouter/policy" || cloudHits.Load() != 2 {
		t.Fatalf("after empty tick: status=%d route=%s cloud=%d body=%s", resp.StatusCode, route(resp), cloudHits.Load(), body)
	}

	// Second tick: Ollama starts; watcher adopts it, logs one line, and stops.
	ready.Store(true)
	ticks <- time.Unix(60, 0)
	<-probeDone
	<-done

	if probeCalls.Load() != 2 {
		t.Fatalf("probeCalls = %d, want 2 (must stop once found)", probeCalls.Load())
	}
	if lines := strings.Count(logBuf.String(), "local: detected "); lines != 1 {
		t.Fatalf("expected 1 detection log line, got %d:\n%s", lines, logBuf.String())
	}

	resp, body = get(t, proxy, "/healthz", "")
	if resp.StatusCode != http.StatusOK || !strings.Contains(string(body), `"local":true`) {
		t.Fatalf("/healthz = %d %s, want local:true", resp.StatusCode, body)
	}

	resp, body = postChat(t, proxy, `{"model":"llama3","messages":[]}`, "")
	if resp.StatusCode != http.StatusOK || route(resp) != "local/policy" || localHits.Load() != 1 || cloudHits.Load() != 2 {
		t.Fatalf("after discovery: status=%d route=%s local=%d cloud=%d body=%s", resp.StatusCode, route(resp), localHits.Load(), cloudHits.Load(), body)
	}

	// With NoAutodetect enabled, the watcher exits immediately without probing.
	var skippedProbes atomic.Int64
	noAuto := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", NoAutodetect: true}, nil, jsonHandler(200, okChat, nil))
	noAuto.watchLocalServers(ctx, ticks, func(context.Context) []autodetect.Result {
		skippedProbes.Add(1)
		return nil
	}, upstream.NewLocal)
	if skippedProbes.Load() != 0 {
		t.Fatalf("NoAutodetect still probed %d times", skippedProbes.Load())
	}
}

func TestLocalCredentialsNeverLeakInStatsLogsOrErrors(t *testing.T) {
	var logBuf bytes.Buffer
	origOut := log.Writer()
	log.SetOutput(&logBuf)
	t.Cleanup(func() { log.SetOutput(origOut) })

	var fail atomic.Bool
	fail.Store(true)
	transport := roundTripFunc(func(req *http.Request) (*http.Response, error) {
		if req.Body != nil {
			_ = req.Body.Close()
		}
		if fail.Load() {
			return nil, &url.Error{Op: "Post", URL: req.URL.String(), Err: errors.New("connection refused")}
		}
		rec := httptest.NewRecorder()
		jsonHandler(200, okChat, nil).ServeHTTP(rec, req)
		resp := rec.Result()
		resp.Request = req
		return resp, nil
	})
	local, err := upstream.NewLocalWithHTTPClient("http://alice:secret@locala.test/v1", &http.Client{Transport: transport})
	if err != nil {
		t.Fatal(err)
	}
	proxy := newProxyWithHandlers(t, config.Config{}, jsonHandler(200, okChat, nil), nil)
	proxy.pool = newLocalPool(1, local)

	// /stats must show the URL without user and password.
	resp, statsBody := get(t, proxy, "/stats", "")
	if resp.StatusCode != http.StatusOK || !strings.Contains(string(statsBody), `"http://locala.test/v1"`) {
		t.Fatalf("/stats = %d %s", resp.StatusCode, statsBody)
	}
	if strings.Contains(string(statsBody), "alice") || strings.Contains(string(statsBody), "secret") {
		t.Fatalf("/stats leaked credentials: %s", statsBody)
	}

	// Failure log and 502 error body must hide user and password.
	resp, errBody := postChat(t, proxy, `{"model":"local/m","messages":[]}`, "")
	if resp.StatusCode != http.StatusBadGateway {
		t.Fatalf("status = %d body = %s", resp.StatusCode, errBody)
	}
	if strings.Contains(string(errBody), "alice") || strings.Contains(string(errBody), "secret") {
		t.Fatalf("error body leaked credentials: %s", errBody)
	}

	// Recovery log must also hide user and password.
	fail.Store(false)
	resp, okBody := postChat(t, proxy, `{"model":"local/m","messages":[]}`, "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("recovery status = %d body = %s", resp.StatusCode, okBody)
	}
	logs := logBuf.String()
	if !strings.Contains(logs, "http://locala.test/v1") {
		t.Fatalf("logs missing redacted URL:\n%s", logs)
	}
	if strings.Contains(logs, "alice") || strings.Contains(logs, "secret") {
		t.Fatalf("logs leaked credentials:\n%s", logs)
	}
}

func TestForcedLocalFailurePassesOnWhatTheServerSaid(t *testing.T) {
	t.Parallel()
	proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", BurstOnError: true}, jsonHandler(500, `{"error":{"message":"model requires more memory"}}`, nil), jsonHandler(200, okChat, nil))
	for path, body := range map[string]string{
		chatCompletionsPath: `{"model":"local/m","messages":[]}`,
		messagesPath:        `{"model":"local/m","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`,
	} {
		resp, answer := postJSON(t, proxy, path, body, "")
		if resp.StatusCode != http.StatusBadGateway || !strings.Contains(string(answer), "local upstream returned status 500: model requires more memory") {
			t.Fatalf("%s: status=%d body=%s", path, resp.StatusCode, answer)
		}
	}
}

func TestNoLocalServerHasModelReturns404InEndpointShapeOrBursts(t *testing.T) {
	t.Parallel()

	t.Run("a model added since the lists were read is found", func(t *testing.T) {
		t.Parallel()
		var a, b, cloud atomic.Int64
		withNewModel := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if strings.HasSuffix(r.URL.Path, "/models") {
				jsonHandler(200, `{"data":[{"id":"big"},{"id":"lmstudio-community/new"}]}`, nil).ServeHTTP(w, r)
				return
			}
			jsonHandler(200, okChat, &b).ServeHTTP(w, r)
		})
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", BurstOnError: true, LocalURL: "http://a,http://b"}, jsonHandler(200, okChat, nil), jsonHandler(200, okChat, &cloud))
		pool := withPool(t, proxy, 4, handlerTransport{handler: jsonHandler(200, `{"data":[{"id":"small"}]}`, &a)}, handlerTransport{handler: withNewModel})
		now := time.Unix(1_000, 0)
		pool.now = func() time.Time { return now }
		pool.setModels(0, "small")
		pool.setModels(1, "big")
		now = now.Add(localModelsMinAge)

		resp, body := postChat(t, proxy, `{"model":"lmstudio-community/new","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK || route(resp) != "local/policy" || b.Load() != 1 || cloud.Load() != 0 {
			t.Fatalf("status=%d route=%s b=%d cloud=%d body=%s", resp.StatusCode, route(resp), b.Load(), cloud.Load(), body)
		}
	})

	t.Run("chat and responses return 404 model_not_found", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name string
			path string
			body string
		}{
			{"chat", chatCompletionsPath, `{"model":"local/missing-model","messages":[]}`},
			{"responses", responsesPath, `{"model":"local/missing-model","input":"hi"}`},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				var a, b atomic.Int64
				proxy := newProxyWithHandlers(t, config.Config{LocalURL: "http://a,http://b"}, jsonHandler(200, okChat, nil), nil)
				pool := withPool(t, proxy, 4,
					handlerTransport{handler: jsonHandler(200, okChat, &a)},
					handlerTransport{handler: jsonHandler(200, okChat, &b)},
				)
				pool.setModels(0, "small")
				pool.setModels(1, "big")

				resp, body := postJSON(t, proxy, tc.path, tc.body, "")
				if resp.StatusCode != http.StatusNotFound || a.Load() != 0 || b.Load() != 0 {
					t.Fatalf("status=%d a=%d b=%d body=%s", resp.StatusCode, a.Load(), b.Load(), body)
				}
				var payload struct {
					Error struct {
						Code    string `json:"code"`
						Message string `json:"message"`
					} `json:"error"`
				}
				if err := json.Unmarshal(body, &payload); err != nil {
					t.Fatalf("decode error: %v (%s)", err, body)
				}
				if payload.Error.Code != "model_not_found" || payload.Error.Message != "no local server has the model missing-model" {
					t.Fatalf("error = %+v", payload.Error)
				}
			})
		}
	})

	t.Run("messages returns 404 in Anthropic shape", func(t *testing.T) {
		t.Parallel()
		var a, b atomic.Int64
		proxy := newProxyWithHandlers(t, config.Config{LocalURL: "http://a,http://b"}, jsonHandler(200, okMessage, nil), nil)
		pool := withPool(t, proxy, 4,
			handlerTransport{handler: jsonHandler(200, okMessage, &a)},
			handlerTransport{handler: jsonHandler(200, okMessage, &b)},
		)
		pool.setModels(0, "small")
		pool.setModels(1, "big")

		resp, body := postJSON(t, proxy, messagesPath, `{"model":"local/missing-model","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`, "")
		if resp.StatusCode != http.StatusNotFound || a.Load() != 0 || b.Load() != 0 {
			t.Fatalf("status=%d a=%d b=%d body=%s", resp.StatusCode, a.Load(), b.Load(), body)
		}
		var payload struct {
			Type  string `json:"type"`
			Error struct {
				Type    string `json:"type"`
				Message string `json:"message"`
			} `json:"error"`
		}
		if err := json.Unmarshal(body, &payload); err != nil {
			t.Fatalf("decode error: %v (%s)", err, body)
		}
		if payload.Type != "error" || payload.Error.Type != "not_found_error" || payload.Error.Message != "no local server has the model missing-model" {
			t.Fatalf("error = %+v", payload)
		}
	})

	t.Run("cloud still takes the request when allowed", func(t *testing.T) {
		t.Parallel()
		var a, b, cloud atomic.Int64
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", BurstOnError: true, LocalURL: "http://a,http://b"},
			jsonHandler(200, okChat, nil),
			jsonHandler(200, okChat, &cloud),
		)
		pool := withPool(t, proxy, 4,
			handlerTransport{handler: jsonHandler(200, okChat, &a)},
			handlerTransport{handler: jsonHandler(200, okChat, &b)},
		)
		pool.setModels(0, "small")
		pool.setModels(1, "big")

		resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK || route(resp) != "trustedrouter/burst-error" || a.Load() != 0 || b.Load() != 0 || cloud.Load() != 1 {
			t.Fatalf("status=%d route=%s a=%d b=%d cloud=%d body=%s", resp.StatusCode, route(resp), a.Load(), b.Load(), cloud.Load(), body)
		}
	})
}

func TestPoolDoesNotPickRestingServerWhileHealthyServerIsFull(t *testing.T) {
	t.Parallel()

	proxy := newProxyWithHandlers(t, config.Config{LocalURL: "http://a,http://b"}, jsonHandler(200, okChat, nil), nil)
	pool := withPool(t, proxy, 1,
		handlerTransport{handler: jsonHandler(200, okChat, nil)},
		handlerTransport{handler: jsonHandler(200, okChat, nil)},
	)
	now := time.Unix(1_000, 0)
	pool.now = func() time.Time { return now }
	pool.setModels(0, "m")
	pool.setModels(1, "m")
	pool.connectFailed(pool.backends[1])

	first, slot := pool.acquire(context.Background(), "m", 0, nil, true)
	if slot != localSlotAcquired || first != pool.backends[0] {
		t.Fatalf("first acquire: got=%v slot=%v, want backend 0", first, slot)
	}
	// Backend 0 is healthy and full; backend 1 is resting and free.
	// Even with ignoreBreaker=true, resting must not be picked while a healthy server exists.
	if got, slot := pool.acquire(context.Background(), "m", 0, nil, true); slot != localSlotFull || got != nil {
		t.Fatalf("second acquire: got=%v slot=%v, want localSlotFull", got, slot)
	}
	pool.release(first)
}

func TestBackupRouterPresetRoutesCodexPlainModelToCloudWithBackups(t *testing.T) {
	t.Parallel()

	cfg, err := config.Parse(
		[]string{"-preset", "backuprouter", "-state-file", "", "-config-file", "", "-token", "secret"},
		func(k string) (string, bool) {
			if k == "TRUSTEDROUTER_API_KEY" {
				return "tr-key", true
			}
			return "", false
		},
		&bytes.Buffer{},
	)
	if err != nil {
		t.Fatalf("config.Parse() error = %v", err)
	}
	if !cfg.NoAutodetect {
		t.Fatal("backuprouter preset without -local-url must set NoAutodetect")
	}

	var seenCloudBody []byte
	cloud := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == modelsPath {
			http.NotFound(w, r)
			return
		}
		seenCloudBody, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", jsonType)
		_, _ = io.WriteString(w, `{"id":"resp_1","object":"response","status":"completed"}`)
	})
	proxy := newProxyWithHandlers(t, cfg, nil, cloud)

	// Background discovery must not adopt Ollama when the preset disabled autodetect.
	ticks := make(chan time.Time, 1)
	ticks <- time.Unix(30, 0)
	var probes atomic.Int64
	proxy.watchLocalServers(context.Background(), ticks, func(context.Context) []autodetect.Result {
		probes.Add(1)
		return []autodetect.Result{{Name: "Ollama", URL: "http://127.0.0.1:11434/v1", ModelCount: 1, Models: []string{"gpt-5"}}}
	}, upstream.NewLocal)
	if probes.Load() != 0 {
		t.Fatalf("watcher probed %d times despite preset disabling autodetect", probes.Load())
	}

	resp, body := postJSON(t, proxy, responsesPath, `{"model":"gpt-5","input":"hi"}`, "secret")
	if resp.StatusCode != http.StatusOK || route(resp) != "trustedrouter/policy" {
		t.Fatalf("status=%d route=%s body=%s", resp.StatusCode, route(resp), body)
	}
	if !strings.Contains(string(seenCloudBody), `"models":["moonshotai/kimi-k3.1-pro","z-ai/glm-5.4","trustedrouter/auto"]`) {
		t.Fatalf("cloud body missing backup models: %s", seenCloudBody)
	}
}

func TestMostUsefulLocalFailureIsKept(t *testing.T) {
	t.Parallel()

	const overflow = `{"error":{"code":400,"message":"request (40174 tokens) exceeds the available context size (4096 tokens), try increasing it","type":"exceed_context_size_error"}}`

	t.Run("overflow survives a switched-off second server", func(t *testing.T) {
		t.Parallel()
		var bOff atomic.Bool
		serverA := chatOnly(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method == http.MethodGet {
				jsonHandler(200, `{"data":[{"id":"qwen3-coder:latest"}]}`, nil).ServeHTTP(w, r)
				return
			}
			jsonHandler(http.StatusBadRequest, overflow, nil).ServeHTTP(w, r)
		}))
		transportB := roundTripFunc(func(req *http.Request) (*http.Response, error) {
			if req.Body != nil {
				_ = req.Body.Close()
			}
			if bOff.Load() {
				return nil, errors.New("connection refused")
			}
			rec := httptest.NewRecorder()
			if req.Method == http.MethodGet {
				jsonHandler(200, `{"data":[{"id":"other"}]}`, nil).ServeHTTP(rec, req)
			} else {
				jsonHandler(200, okChat, nil).ServeHTTP(rec, req)
			}
			resp := rec.Result()
			resp.Request = req
			return resp, nil
		})
		p := newProxyWithHandlers(t, config.Config{LocalMaxConcurrency: 4, BurstOnError: true}, jsonHandler(200, okChat, nil), nil)
		pool := withPool(t, p, 4, handlerTransport{handler: serverA}, transportB)
		now := time.Unix(1_000, 0)
		pool.now = func() time.Time { return now }
		pool.setModels(0, "qwen3-coder:latest")
		pool.setModels(1, "other")

		check := func(when string) {
			t.Helper()
			for range 2 {
				resp, body := postJSON(t, p, messagesPath, `{"model":"qwen3-coder","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`, "")
				if resp.StatusCode != http.StatusBadRequest || !strings.Contains(string(body), "prompt is too long: 40174 tokens") {
					t.Errorf("%s: status=%d body=%s", when, resp.StatusCode, body)
				}
			}
		}
		check("both servers on")
		bOff.Store(true)
		now = now.Add(localModelsTTL + time.Second)
		pool.refreshModels(localModelsTTL, fetchLocalModelIDs)(context.Background())
		check("second server off")
	})

	t.Run("http answer beats connection error and closes body before next server", func(t *testing.T) {
		t.Parallel()
		var firstClosed atomic.Bool
		var closedBeforeSecond atomic.Bool
		first := roundTripFunc(func(req *http.Request) (*http.Response, error) {
			if req.Body != nil {
				_ = req.Body.Close()
			}
			return &http.Response{
				StatusCode: http.StatusTooManyRequests,
				Header:     http.Header{"Content-Type": {jsonType}, "Retry-After": {"9"}},
				Body: closeNotifyReadCloser{
					Reader: strings.NewReader(`{"error":{"message":"gpu busy"}}`),
					close:  func() { firstClosed.Store(true) },
				},
			}, nil
		})
		second := roundTripFunc(func(req *http.Request) (*http.Response, error) {
			if req.Body != nil {
				_ = req.Body.Close()
			}
			closedBeforeSecond.Store(firstClosed.Load())
			return nil, errors.New("connection refused")
		})
		p := newProxyWithHandlers(t, config.Config{BurstOnError: true}, jsonHandler(200, okChat, nil), nil)
		pool := withPool(t, p, 1, first, second)
		pool.setModels(0, "m")
		pool.setModels(1, "m")

		resp, body := postChat(t, p, `{"model":"m","messages":[]}`, "")
		if !closedBeforeSecond.Load() {
			t.Fatal("first failed server body was not closed before trying second server")
		}
		if resp.StatusCode != http.StatusTooManyRequests || resp.Header.Get("Retry-After") != "9" || !strings.Contains(string(body), "gpu busy") {
			t.Fatalf("status=%d retry-after=%q body=%s", resp.StatusCode, resp.Header.Get("Retry-After"), body)
		}
	})

	t.Run("context overflow beats server 500 even when seen second", func(t *testing.T) {
		t.Parallel()
		p := newProxyWithHandlers(t, config.Config{BurstOnError: true}, jsonHandler(200, okChat, nil), nil)
		pool := withPool(t, p, 1,
			handlerTransport{handler: jsonHandler(http.StatusInternalServerError, `{"error":{"message":"crash"}}`, nil)},
			handlerTransport{handler: chatOnly(jsonHandler(http.StatusBadRequest, overflow, nil))},
		)
		pool.setModels(0, "m")
		pool.setModels(1, "m")

		resp, body := postJSON(t, p, messagesPath, `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`, "")
		if resp.StatusCode != http.StatusBadRequest || !strings.Contains(string(body), "prompt is too long: 40174 tokens") {
			t.Fatalf("status=%d body=%s", resp.StatusCode, body)
		}
	})
}

func TestOfflineCloudKeepsLocalAnswer(t *testing.T) {
	offline := roundTripFunc(func(req *http.Request) (*http.Response, error) {
		if req.Body != nil {
			_ = req.Body.Close()
		}
		return nil, errors.New("dial tcp: no such host")
	})
	mk := func(t *testing.T, slowAfter time.Duration, local http.Handler) *Server {
		p := newProxyWithTransports(t, config.Config{
			BurstOnError:        true,
			LocalSlowAfter:      slowAfter,
			LocalMaxConcurrency: 1,
			LocalURL:            "http://local.test",
			TRAPIKey:            "k",
			Aliases:             map[string]string{"claude-*": "m"},
		}, handlerTransport{handler: chatOnly(local)}, offline)
		p.catalog = &http.Client{Transport: offline}
		return p
	}
	const request = `{"model":"claude-x","stream":true,"max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`

	captureLogs := func(t *testing.T) *bytes.Buffer {
		t.Helper()
		var buf bytes.Buffer
		orig := log.Writer()
		log.SetOutput(&buf)
		t.Cleanup(func() { log.SetOutput(orig) })
		return &buf
	}

	t.Run("prompt too long keeps local 400 and logs unreachable once", func(t *testing.T) {
		logs := captureLogs(t)
		p := mk(t, 0, jsonHandler(http.StatusBadRequest, `{"error":{"code":400,"message":"request (40174 tokens) exceeds the available context size (4096 tokens), try increasing it","type":"exceed_context_size_error"}}`, nil))
		resp, body := postJSON(t, p, messagesPath, request, "")
		if resp.StatusCode != http.StatusBadRequest || !strings.Contains(string(body), "prompt is too long") {
			t.Fatalf("status=%d route=%s body=%s", resp.StatusCode, route(resp), body)
		}
		if got := strings.Count(logs.String(), "cloud: unreachable"); got != 1 {
			t.Fatalf("unreachable log lines = %d, want 1:\n%s", got, logs.String())
		}
		if p.stats.burstsContext.Value() != 0 {
			t.Fatalf("bursts_context = %d, want 0 when cloud unreachable", p.stats.burstsContext.Value())
		}
	})

	t.Run("local full keeps 429 with Retry-After and logs unreachable once", func(t *testing.T) {
		logs := captureLogs(t)
		p := mk(t, 0, jsonHandler(200, okChat, nil))
		p.pool.backends[0].inFlight = 1
		resp, body := postJSON(t, p, messagesPath, request, "")
		if resp.StatusCode != http.StatusTooManyRequests || resp.Header.Get("Retry-After") == "" || !strings.Contains(string(body), "full") {
			t.Fatalf("status=%d retry-after=%q route=%s body=%s", resp.StatusCode, resp.Header.Get("Retry-After"), route(resp), body)
		}
		if got := strings.Count(logs.String(), "cloud: unreachable"); got != 1 {
			t.Fatalf("unreachable log lines = %d, want 1:\n%s", got, logs.String())
		}
		if p.stats.burstsFull.Value() != 0 {
			t.Fatalf("bursts_full = %d, want 0 when cloud unreachable", p.stats.burstsFull.Value())
		}
	})

	t.Run("slow local attempt keeps waiting when cloud is unreachable", func(t *testing.T) {
		logs := captureLogs(t)
		synctest.Test(t, func(t *testing.T) {
			gaveUp := false
			p := mk(t, 20*time.Second, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				select {
				case <-time.After(40 * time.Second):
					jsonHandler(200, okChat, nil).ServeHTTP(w, r)
				case <-r.Context().Done():
					gaveUp = true
				}
			}))
			resp, body := postJSON(t, p, messagesPath, request, "")
			synctest.Wait()
			if resp.StatusCode != http.StatusOK || gaveUp || route(resp) != "local/policy" {
				t.Fatalf("status=%d route=%s gaveUp=%v body=%s", resp.StatusCode, route(resp), gaveUp, body)
			}
			if got := strings.Count(logs.String(), "cloud: unreachable"); got != 1 {
				t.Fatalf("unreachable log lines = %d, want 1:\n%s", got, logs.String())
			}
			if p.stats.burstsSlow.Value() != 0 {
				t.Fatalf("bursts_slow = %d, want 0 when cloud unreachable", p.stats.burstsSlow.Value())
			}
		})
	})

	t.Run("direct cloud request still returns error when offline", func(t *testing.T) {
		p := newProxyWithTransports(t, config.Config{TRAPIKey: "k"}, nil, offline)
		resp, body := postChat(t, p, `{"model":"openai/gpt-4o","messages":[]}`, "")
		if resp.StatusCode != http.StatusServiceUnavailable && resp.StatusCode != http.StatusBadGateway {
			t.Fatalf("direct offline cloud status=%d body=%s", resp.StatusCode, body)
		}
	})

	t.Run("client disconnect during burst stops without logging unreachable", func(t *testing.T) {
		logs := captureLogs(t)
		synctest.Test(t, func(t *testing.T) {
			inCloud := make(chan struct{})
			localDone := make(chan struct{})
			p := newProxyWithTransports(t, config.Config{
				BurstOnError:   true,
				LocalSlowAfter: time.Second,
				LocalURL:       "http://local.test",
				TRAPIKey:       "k",
			}, handlerTransport{handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				<-r.Context().Done()
				close(localDone)
			})}, roundTripFunc(func(req *http.Request) (*http.Response, error) {
				close(inCloud)
				<-req.Context().Done()
				return nil, req.Context().Err()
			}))
			ctx, cancel := context.WithCancel(context.Background())
			done := make(chan struct{})
			go func() {
				defer close(done)
				req := httptest.NewRequest(http.MethodPost, chatCompletionsPath, strings.NewReader(`{"model":"openai/gpt-4o","stream":true,"messages":[]}`)).WithContext(ctx)
				p.ServeHTTP(httptest.NewRecorder(), req)
			}()
			<-inCloud
			cancel()
			<-done
			<-localDone
			if logs.Len() != 0 {
				t.Fatalf("client cancel logged unreachable:\n%s", logs.String())
			}
		})
	})
}

func TestQueueWaitSurvivesSwitchedOffServer(t *testing.T) {
	t.Parallel()

	for name, withCloud := range map[string]bool{"no cloud": false, "cloud allowed": true} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			synctest.Test(t, func(t *testing.T) {
				var hitsA, cloud atomic.Int64
				var cloudHandler http.Handler
				if withCloud {
					cloudHandler = jsonHandler(200, okChat, &cloud)
				}
				p := newProxyWithHandlers(t, config.Config{BurstOnError: true, LocalQueueWait: time.Minute}, jsonHandler(200, okChat, nil), cloudHandler)
				pool := withPool(t, p, 1, handlerTransport{handler: jsonHandler(200, okChat, &hitsA)}, &refusingTransport{})
				pool.setModels(0, "openai/m")
				pool.backends[1].modelsAt = pool.now() // model list unreadable
				busy, _ := pool.acquire(context.Background(), "openai/m", 0, nil, true)
				if busy != pool.backends[0] {
					t.Fatal("setup")
				}
				type answer struct {
					status int
					route  string
					body   string
				}
				done := make(chan answer, 1)
				go func() {
					resp, body := postChat(t, p, `{"model":"openai/m","messages":[]}`, "")
					done <- answer{resp.StatusCode, route(resp), string(body)}
				}()
				synctest.Wait()
				select {
				case got := <-done:
					t.Fatalf("answered at once instead of waiting: status=%d route=%s cloud=%d body=%s", got.status, got.route, cloud.Load(), got.body)
				default:
				}
				time.Sleep(10 * time.Second)
				pool.release(busy)
				if got := <-done; got.status != http.StatusOK || got.route != "local/policy" || hitsA.Load() != 1 || cloud.Load() != 0 {
					t.Fatalf("status=%d route=%s A=%d cloud=%d body=%s", got.status, got.route, hitsA.Load(), cloud.Load(), got.body)
				}
			})
		})
	}

	t.Run("when busy server stays full until deadline report full instead of connection error", func(t *testing.T) {
		t.Parallel()
		synctest.Test(t, func(t *testing.T) {
			// No cloud -> 429 with Retry-After, not 502 connection refused.
			p := newProxyWithHandlers(t, config.Config{BurstOnError: true, LocalQueueWait: 5 * time.Second}, jsonHandler(200, okChat, nil), nil)
			pool := withPool(t, p, 1, handlerTransport{handler: jsonHandler(200, okChat, nil)}, &refusingTransport{})
			pool.setModels(0, "openai/m")
			pool.backends[1].modelsAt = pool.now()
			busy, _ := pool.acquire(context.Background(), "openai/m", 0, nil, true)
			defer pool.release(busy)

			resp, body := postChat(t, p, `{"model":"openai/m","messages":[]}`, "")
			if resp.StatusCode != http.StatusTooManyRequests || resp.Header.Get("Retry-After") == "" || !strings.Contains(string(body), "full") {
				t.Fatalf("no cloud: status=%d retry-after=%q route=%s body=%s", resp.StatusCode, resp.Header.Get("Retry-After"), route(resp), body)
			}

			// With cloud -> burst-full, not burst-error.
			var cloud atomic.Int64
			pCloud := newProxyWithHandlers(t, config.Config{BurstOnError: true, LocalQueueWait: 5 * time.Second}, jsonHandler(200, okChat, nil), jsonHandler(200, okChat, &cloud))
			pool2 := withPool(t, pCloud, 1, handlerTransport{handler: jsonHandler(200, okChat, nil)}, &refusingTransport{})
			pool2.setModels(0, "openai/m")
			pool2.backends[1].modelsAt = pool2.now()
			busy2, _ := pool2.acquire(context.Background(), "openai/m", 0, nil, true)
			defer pool2.release(busy2)

			resp, body = postChat(t, pCloud, `{"model":"openai/m","messages":[]}`, "")
			if resp.StatusCode != http.StatusOK || route(resp) != "trustedrouter/burst-full" || cloud.Load() != 1 {
				t.Fatalf("with cloud: status=%d route=%s cloud=%d body=%s", resp.StatusCode, route(resp), cloud.Load(), body)
			}
		})
	})
}

func TestBrowserOriginAndFetchHeadersDoNotReachOllama(t *testing.T) {
	t.Parallel()

	ollama := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if o := r.Header.Get("Origin"); o != "" && !strings.Contains(o, "localhost") && !strings.Contains(o, "127.0.0.1") {
			w.WriteHeader(http.StatusForbidden)
			return
		}
		for _, hdr := range []string{"Origin", "Referer", "Sec-Fetch-Site", "Sec-Fetch-Mode", "Sec-Fetch-Dest"} {
			if got := r.Header.Get(hdr); got != "" {
				t.Errorf("%s leaked to local server: %q", hdr, got)
			}
		}
		jsonHandler(200, okChat, nil).ServeHTTP(w, r)
	})
	p := newProxyWithHandlers(t, config.Config{Token: "secret", BurstOnError: true}, ollama, nil)
	for _, path := range []string{chatCompletionsPath, messagesPath} {
		for _, origin := range []string{"https://app.example", "http://192.168.1.5:3000"} {
			resp, body := postJSONWithHeaders(t, p, path, `{"model":"m","max_tokens":5,"messages":[{"role":"user","content":"hi"}]}`, http.Header{
				"Authorization":  {"Bearer secret"},
				"Origin":         {origin},
				"Referer":        {origin + "/chat"},
				"Sec-Fetch-Site": {"cross-site"},
				"Sec-Fetch-Mode": {"cors"},
				"Sec-Fetch-Dest": {"empty"},
			})
			if resp.StatusCode != http.StatusOK {
				t.Errorf("%s from %s: status=%d route=%s body=%q", path, origin, resp.StatusCode, route(resp), body)
			}
		}
	}
}

func TestAliasTargetWithLocalPrefixServesLocally(t *testing.T) {
	t.Parallel()

	cfg, err := config.Parse([]string{"-alias", "claude-*=local/qwen3-coder", "-state-file", "", "-config-file", ""}, func(string) (string, bool) { return "", false }, &bytes.Buffer{})
	if err != nil {
		t.Fatal(err)
	}
	var cloud atomic.Int64
	ollama := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		if strings.Contains(string(b), `"model":"qwen3-coder"`) {
			jsonHandler(200, okChat, nil).ServeHTTP(w, r)
			return
		}
		jsonHandler(http.StatusNotFound, `{"error":{"message":"model 'local/qwen3-coder' not found","type":"not_found_error","param":null,"code":null}}`, nil).ServeHTTP(w, r)
	})
	p := newProxyWithHandlers(t, config.Config{BurstOnError: true, Aliases: cfg.Aliases}, ollama, jsonHandler(200, okMessage, &cloud))
	p.catalog = &http.Client{Transport: handlerTransport{handler: jsonHandler(200, `{"data":[]}`, nil)}}
	resp, body := postJSON(t, p, messagesPath, `{"model":"claude-sonnet-5.6","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`, "")
	if resp.StatusCode != http.StatusOK || route(resp) != "local/policy" || cloud.Load() != 0 {
		t.Fatalf("status=%d route=%s cloud=%d body=%.200s", resp.StatusCode, route(resp), cloud.Load(), body)
	}
}

func TestBurstFallbackModelMissingModelAndEmbeddings(t *testing.T) {
	t.Parallel()

	t.Run("request without model name works locally and adds fallback on burst", func(t *testing.T) {
		t.Parallel()
		var local atomic.Int64
		p := newProxyWithHandlers(t, config.Config{BurstOnError: true, BurstFallbackModel: "z-ai/glm-5.4"}, jsonHandler(200, okChat, &local), jsonHandler(200, okChat, nil))
		resp, body := postChat(t, p, `{"messages":[{"role":"user","content":"hi"}]}`, "")
		if resp.StatusCode != http.StatusOK || route(resp) != "local/policy" || local.Load() != 1 {
			t.Fatalf("local: status=%d route=%s local=%d body=%s", resp.StatusCode, route(resp), local.Load(), body)
		}

		// When local fails, cloud receives the injected fallback model.
		var cloudBody string
		cloud := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == modelsPath {
				http.Error(w, "", http.StatusServiceUnavailable)
				return
			}
			b, _ := io.ReadAll(r.Body)
			cloudBody = string(b)
			jsonHandler(200, okChat, nil).ServeHTTP(w, r)
		})
		pBurst := newProxyWithHandlers(t, config.Config{BurstOnError: true, BurstFallbackModel: "z-ai/glm-5.4"}, jsonHandler(http.StatusServiceUnavailable, `{"error":"busy"}`, nil), cloud)
		resp, body = postChat(t, pBurst, `{"messages":[{"role":"user","content":"hi"}]}`, "")
		if resp.StatusCode != http.StatusOK || route(resp) != "trustedrouter/burst-error" || !strings.Contains(cloudBody, `"model":"z-ai/glm-5.4"`) {
			t.Fatalf("burst: status=%d route=%s cloudBody=%s body=%s", resp.StatusCode, route(resp), cloudBody, body)
		}
	})

	t.Run("embeddings never use chat burst fallback model", func(t *testing.T) {
		t.Parallel()
		var sent string
		cloud := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			b, _ := io.ReadAll(r.Body)
			sent = r.URL.Path + " " + string(b)
			jsonHandler(http.StatusBadRequest, `{"error":{"message":"not an embedding model"}}`, nil).ServeHTTP(w, r)
		})
		p := newProxyWithHandlers(t, config.Config{BurstOnError: true, BurstFallbackModel: "z-ai/glm-5.4", LocalMaxConcurrency: 1}, jsonHandler(200, `{"data":[]}`, nil), cloud)
		p.pool.backends[0].inFlight = 1
		resp, body := postJSON(t, p, embeddingsPath, `{"model":"nomic-embed-text","input":"private text"}`, "")
		if sent != "" || resp.StatusCode != http.StatusTooManyRequests || resp.Header.Get("Retry-After") == "" {
			t.Fatalf("status=%d route=%s sent=%q body=%s", resp.StatusCode, route(resp), sent, body)
		}
	})
}

func TestLocalURLWithoutSchemeStartsProxy(t *testing.T) {
	t.Parallel()

	for _, address := range []string{"127.0.0.1:11434", "localhost:11434"} {
		t.Run(address, func(t *testing.T) {
			t.Parallel()
			cfg := config.Config{LocalURL: address, Listen: "127.0.0.1:0", LocalMaxConcurrency: 4, Cloud: config.CloudAuto}
			if err := config.ValidateRuntime(cfg); err != nil {
				t.Fatal(err)
			}
			p, err := New(cfg)
			if err != nil {
				t.Fatalf("New(%q) error = %v", address, err)
			}
			defer p.Close()
			if got, want := p.pool.backends[0].upstream.BaseURL(), "http://"+address+"/v1"; got != want {
				t.Fatalf("BaseURL = %q, want %q", got, want)
			}
			p.SeedLocalModels(map[string][]string{address: {"qwen3:8b"}})
			if !p.pool.backends[0].hasModel("qwen3:8b") {
				t.Fatalf("SeedLocalModels(%q) did not match normalized backend", address)
			}
		})
	}
}

func TestOneRequestAsksCloudAtMostOnce(t *testing.T) {
	t.Parallel()

	t.Run("slow burst cloud failure followed by local failure does not call cloud again", func(t *testing.T) {
		t.Parallel()
		synctest.Test(t, func(t *testing.T) {
			cloudFailed := make(chan struct{})
			var cloudCalls atomic.Int64
			local := roundTripFunc(func(r *http.Request) (*http.Response, error) {
				<-cloudFailed
				return &http.Response{
					StatusCode: http.StatusInternalServerError,
					Header:     http.Header{"Content-Type": {jsonType}},
					Body:       io.NopCloser(strings.NewReader(`{"error":{"message":"local oom"}}`)),
					Request:    r,
				}, nil
			})
			cloud := roundTripFunc(func(r *http.Request) (*http.Response, error) {
				if r.URL.Path == modelsPath {
					return nil, errors.New("models unavailable")
				}
				if cloudCalls.Add(1) == 1 {
					close(cloudFailed)
				}
				return nil, errors.New("connection reset by peer")
			})
			p := newProxyWithTransports(t, config.Config{
				BurstOnError:   true,
				LocalSlowAfter: 20 * time.Second,
				LocalURL:       "http://local.test",
				TRAPIKey:       "k",
			}, local, cloud)

			resp, body := postChat(t, p, `{"model":"openai/gpt-4o","stream":true,"messages":[]}`, "")
			if resp.StatusCode != http.StatusInternalServerError || !strings.Contains(string(body), "local oom") {
				t.Fatalf("status=%d route=%s body=%s", resp.StatusCode, route(resp), body)
			}
			if got := cloudCalls.Load(); got != 1 {
				t.Fatalf("cloud calls = %d, want at most 1", got)
			}
		})
	})

	t.Run("after failed slow cloud attempt remaining servers stay local without hedging again", func(t *testing.T) {
		t.Parallel()
		synctest.Test(t, func(t *testing.T) {
			cloudFailed := make(chan struct{})
			var cloudCalls, secondLocal atomic.Int64
			first := roundTripFunc(func(r *http.Request) (*http.Response, error) {
				<-cloudFailed
				return &http.Response{
					StatusCode: http.StatusServiceUnavailable,
					Header:     http.Header{"Content-Type": {jsonType}},
					Body:       io.NopCloser(strings.NewReader(`{"error":{"message":"busy"}}`)),
					Request:    r,
				}, nil
			})
			second := roundTripFunc(func(r *http.Request) (*http.Response, error) {
				secondLocal.Add(1)
				// Slower than LocalSlowAfter; must not hedge to cloud a second time.
				time.Sleep(30 * time.Second)
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": {"text/event-stream"}},
					Body:       io.NopCloser(strings.NewReader("data: {\"choices\":[{\"delta\":{\"content\":\"from-second\"}}]}\n\ndata: [DONE]\n\n")),
					Request:    r,
				}, nil
			})
			cloud := roundTripFunc(func(r *http.Request) (*http.Response, error) {
				if r.URL.Path == modelsPath {
					return nil, errors.New("models unavailable")
				}
				if cloudCalls.Add(1) == 1 {
					close(cloudFailed)
				}
				return nil, errors.New("connection reset by peer")
			})
			p := newProxyWithTransports(t, config.Config{
				BurstOnError:   true,
				LocalSlowAfter: 20 * time.Second,
				LocalURL:       "http://locala.test",
				TRAPIKey:       "k",
			}, first, cloud)
			pool := withPool(t, p, 1, first, second)
			pool.setModels(0, "openai/gpt-4o")
			pool.setModels(1, "openai/gpt-4o")

			resp, body := postChat(t, p, `{"model":"openai/gpt-4o","stream":true,"messages":[]}`, "")
			if resp.StatusCode != http.StatusOK || route(resp) != "local/policy" || !strings.Contains(string(body), "from-second") {
				t.Fatalf("status=%d route=%s body=%s", resp.StatusCode, route(resp), body)
			}
			if cloudCalls.Load() != 1 || secondLocal.Load() != 1 {
				t.Fatalf("cloud=%d second=%d, want 1 and 1", cloudCalls.Load(), secondLocal.Load())
			}
		})
	})
}

func TestSlowBurstSequence(t *testing.T) {
	t.Parallel()

	t.Run("cloud below 400 wins even if local became ready in the meantime", func(t *testing.T) {
		t.Parallel()
		synctest.Test(t, func(t *testing.T) {
			cloudStarted := make(chan struct{})
			localReady := make(chan struct{})
			cloudDone := make(chan struct{})
			var localClosed atomic.Bool
			var p *Server
			local := roundTripFunc(func(r *http.Request) (*http.Response, error) {
				<-cloudStarted
				defer close(localReady)
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": {"text/event-stream"}},
					Body: closeNotifyReadCloser{
						Reader: strings.NewReader("data: {\"choices\":[{\"delta\":{\"content\":\"from-local\"}}]}\n\ndata: [DONE]\n\n"),
						close:  func() { localClosed.Store(true) },
					},
					Request: r,
				}, nil
			})
			var inFlightDuringCloudStream int
			cloud := roundTripFunc(func(r *http.Request) (*http.Response, error) {
				defer close(cloudDone)
				close(cloudStarted)
				<-localReady
				synctest.Wait()
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": {"text/event-stream"}},
					Body: closeNotifyReadCloser{
						Reader: funcReader(func(b []byte) (int, error) {
							inFlightDuringCloudStream = p.pool.snapshot()[0].InFlight
							return 0, io.EOF
						}),
						close: func() {},
					},
					Request: r,
				}, nil
			})
			p = newProxyWithTransports(t, config.Config{
				BurstOnError:   true,
				LocalSlowAfter: 20 * time.Second,
				LocalURL:       "http://local.test",
				TRAPIKey:       "k",
			}, local, cloud)
			setCatalogModels(p, pricedModel("openai/gpt-4o", "0.000001", "0.000002"))

			resp, body := postChat(t, p, `{"model":"openai/gpt-4o","stream":true,"messages":[]}`, "")
			<-cloudDone
			synctest.Wait()
			if resp.StatusCode != http.StatusOK || route(resp) != "trustedrouter/burst-slow" || strings.Contains(string(body), "from-local") {
				t.Fatalf("status=%d route=%s body=%q", resp.StatusCode, route(resp), body)
			}
			if p.stats.burstsSlow.Value() != 1 {
				t.Fatalf("bursts_slow = %d, want 1", p.stats.burstsSlow.Value())
			}
			if !localClosed.Load() {
				t.Fatal("local body was not closed")
			}
			if inFlightDuringCloudStream != 0 {
				t.Fatalf("local slot held while serving cloud: inFlight=%d", inFlightDuringCloudStream)
			}
			if snap := p.pool.snapshot(); snap[0].InFlight != 0 {
				t.Fatalf("local slot leaked: %+v", snap[0])
			}
		})
	})

	t.Run("local failure does not cancel cloud request", func(t *testing.T) {
		t.Parallel()
		for name, failLocal := range map[string]func(*http.Request) (*http.Response, error){
			"http 500": func(r *http.Request) (*http.Response, error) {
				return &http.Response{
					StatusCode: http.StatusInternalServerError,
					Header:     http.Header{"Content-Type": {jsonType}},
					Body:       io.NopCloser(strings.NewReader(`{"error":{"message":"boom"}}`)),
					Request:    r,
				}, nil
			},
			"transport error": func(*http.Request) (*http.Response, error) {
				return nil, errors.New("broken pipe")
			},
		} {
			t.Run(name, func(t *testing.T) {
				t.Parallel()
				synctest.Test(t, func(t *testing.T) {
					cloudStarted := make(chan struct{})
					localReturned := make(chan struct{})
					var cloudCalls atomic.Int64
					local := roundTripFunc(func(r *http.Request) (*http.Response, error) {
						<-cloudStarted
						defer close(localReturned)
						return failLocal(r)
					})
					cloud := roundTripFunc(func(r *http.Request) (*http.Response, error) {
						cloudCalls.Add(1)
						close(cloudStarted)
						<-localReturned
						synctest.Wait()
						if r.Context().Err() != nil {
							t.Errorf("cloud context canceled after local failure: %v", r.Context().Err())
							return nil, r.Context().Err()
						}
						return &http.Response{
							StatusCode: http.StatusOK,
							Header:     http.Header{"Content-Type": {"text/event-stream"}},
							Body:       io.NopCloser(strings.NewReader("data: {\"choices\":[{\"delta\":{\"content\":\"from-cloud\"}}]}\n\ndata: [DONE]\n\n")),
							Request:    r,
						}, nil
					})
					p := newProxyWithTransports(t, config.Config{
						BurstOnError:   true,
						LocalSlowAfter: 20 * time.Second,
						LocalURL:       "http://local.test",
						TRAPIKey:       "k",
					}, local, cloud)
					setCatalogModels(p, pricedModel("openai/gpt-4o", "0.000001", "0.000002"))

					resp, body := postChat(t, p, `{"model":"openai/gpt-4o","stream":true,"messages":[]}`, "")
					synctest.Wait()
					if resp.StatusCode != http.StatusOK || route(resp) != "trustedrouter/burst-slow" || !strings.Contains(string(body), "from-cloud") {
						t.Fatalf("status=%d route=%s body=%s", resp.StatusCode, route(resp), body)
					}
					if cloudCalls.Load() != 1 {
						t.Fatalf("cloudCalls = %d, want 1", cloudCalls.Load())
					}
					if snap := p.pool.snapshot(); snap[0].InFlight != 0 {
						t.Fatalf("local slot leaked: %+v", snap[0])
					}
				})
			})
		}
	})

	t.Run("cloud error counts its cost and waits for local", func(t *testing.T) {
		t.Parallel()
		synctest.Test(t, func(t *testing.T) {
			cloudAnswered := make(chan struct{})
			local := roundTripFunc(func(r *http.Request) (*http.Response, error) {
				<-cloudAnswered
				synctest.Wait()
				if r.Context().Err() != nil {
					return nil, r.Context().Err()
				}
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": {"text/event-stream"}},
					Body:       io.NopCloser(strings.NewReader("data: {\"choices\":[{\"delta\":{\"content\":\"from-local\"}}]}\n\ndata: [DONE]\n\n")),
					Request:    r,
				}, nil
			})
			cloud := roundTripFunc(func(r *http.Request) (*http.Response, error) {
				if r.URL.Path == modelsPath {
					return nil, errors.New("models unavailable")
				}
				defer close(cloudAnswered)
				return &http.Response{
					StatusCode: http.StatusTooManyRequests,
					Header:     http.Header{"Content-Type": {jsonType}},
					Body:       io.NopCloser(strings.NewReader(`{"error":{"message":"busy"},"usage":{"cost_microdollars":7}}`)),
					Request:    r,
				}, nil
			})
			p := newProxyWithTransports(t, config.Config{
				BurstOnError:   true,
				LocalSlowAfter: 20 * time.Second,
				LocalURL:       "http://local.test",
				TRAPIKey:       "k",
			}, local, cloud)
			now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
			p.savings = newSavingsMeterForTest("", func() time.Time { return now })

			resp, body := postChat(t, p, `{"model":"openai/gpt-4o","stream":true,"messages":[]}`, "")
			if resp.StatusCode != http.StatusOK || route(resp) != "local/policy" || !strings.Contains(string(body), "from-local") {
				t.Fatalf("status=%d route=%s body=%s", resp.StatusCode, route(resp), body)
			}
			if got := p.savings.TodayCloudSpendMicro(now); got != 7 {
				t.Fatalf("cloud spend = %d, want the 7 that the error named", got)
			}
			if p.stats.burstsSlow.Value() != 0 {
				t.Fatalf("bursts_slow = %d, want 0", p.stats.burstsSlow.Value())
			}
		})
	})

	t.Run("cloud error followed by local failure returns local failure without retrying cloud", func(t *testing.T) {
		t.Parallel()
		synctest.Test(t, func(t *testing.T) {
			cloudAnswered := make(chan struct{})
			var cloudCalls atomic.Int64
			local := roundTripFunc(func(r *http.Request) (*http.Response, error) {
				<-cloudAnswered
				return &http.Response{
					StatusCode: http.StatusInternalServerError,
					Header:     http.Header{"Content-Type": {jsonType}},
					Body:       io.NopCloser(strings.NewReader(`{"error":{"message":"local oom"}}`)),
					Request:    r,
				}, nil
			})
			cloud := roundTripFunc(func(r *http.Request) (*http.Response, error) {
				cloudCalls.Add(1)
				defer close(cloudAnswered)
				return &http.Response{
					StatusCode: http.StatusServiceUnavailable,
					Header:     http.Header{"Content-Type": {jsonType}},
					Body:       io.NopCloser(strings.NewReader(`{"error":{"message":"cloud busy"}}`)),
					Request:    r,
				}, nil
			})
			p := newProxyWithTransports(t, config.Config{
				BurstOnError:   true,
				LocalSlowAfter: 20 * time.Second,
				LocalURL:       "http://local.test",
				TRAPIKey:       "k",
			}, local, cloud)
			setCatalogModels(p, pricedModel("openai/gpt-4o", "0.000001", "0.000002"))

			resp, body := postChat(t, p, `{"model":"openai/gpt-4o","stream":true,"messages":[]}`, "")
			if resp.StatusCode != http.StatusInternalServerError || !strings.Contains(string(body), "local oom") {
				t.Fatalf("status=%d route=%s body=%s", resp.StatusCode, route(resp), body)
			}
			if cloudCalls.Load() != 1 {
				t.Fatalf("cloudCalls = %d, want 1", cloudCalls.Load())
			}
		})
	})

	t.Run("client disconnect cancels both requests, releases slot, and writes nothing", func(t *testing.T) {
		t.Parallel()
		synctest.Test(t, func(t *testing.T) {
			inCloud := make(chan struct{})
			localCanceled := make(chan struct{})
			cloudCanceled := make(chan struct{})
			local := roundTripFunc(func(r *http.Request) (*http.Response, error) {
				<-r.Context().Done()
				close(localCanceled)
				return nil, r.Context().Err()
			})
			cloud := roundTripFunc(func(r *http.Request) (*http.Response, error) {
				close(inCloud)
				<-r.Context().Done()
				close(cloudCanceled)
				return nil, r.Context().Err()
			})
			p := newProxyWithTransports(t, config.Config{
				BurstOnError:   true,
				LocalSlowAfter: 20 * time.Second,
				LocalURL:       "http://local.test",
				TRAPIKey:       "k",
			}, local, cloud)
			setCatalogModels(p, pricedModel("openai/gpt-4o", "0.000001", "0.000002"))

			ctx, cancel := context.WithCancel(context.Background())
			rec := httptest.NewRecorder()
			done := make(chan struct{})
			go func() {
				defer close(done)
				req := httptest.NewRequest(http.MethodPost, chatCompletionsPath, strings.NewReader(`{"model":"openai/gpt-4o","stream":true,"messages":[]}`)).WithContext(ctx)
				p.ServeHTTP(rec, req)
			}()
			<-inCloud
			cancel()
			<-done
			<-localCanceled
			<-cloudCanceled
			synctest.Wait()
			if rec.Flushed || rec.Body.Len() != 0 {
				t.Fatalf("client disconnect wrote response: flushed=%v body=%q", rec.Flushed, rec.Body.String())
			}
			if snap := p.pool.snapshot(); snap[0].InFlight != 0 {
				t.Fatalf("local slot leaked: %+v", snap[0])
			}
		})
	})

	t.Run("unpreparable cloud body returns 400 and gives up local", func(t *testing.T) {
		t.Parallel()
		synctest.Test(t, func(t *testing.T) {
			localCanceled := make(chan struct{})
			local := roundTripFunc(func(r *http.Request) (*http.Response, error) {
				<-r.Context().Done()
				close(localCanceled)
				return nil, r.Context().Err()
			})
			var cloudCalls atomic.Int64
			cloud := roundTripFunc(func(r *http.Request) (*http.Response, error) {
				cloudCalls.Add(1)
				return nil, errors.New("unexpected cloud call")
			})
			p := newProxyWithTransports(t, config.Config{
				BurstOnError:   true,
				LocalSlowAfter: 20 * time.Second,
				LocalURL:       "http://local.test",
				TRAPIKey:       "k",
			}, local, cloud)
			setCatalogModels(p, pricedModel("openai/gpt-4o", "0.000001", "0.000002"))

			decision := policy.Decision{
				Route:        policy.RouteLocal,
				Reason:       policy.ReasonPolicy,
				LocalModel:   "openai/gpt-4o",
				TRModel:      "openai/gpt-4o",
				TRBody:       []byte("{bad"),
				BurstAllowed: true,
				View:         policy.RequestView{Model: "openai/gpt-4o", Stream: true},
			}
			rec := httptest.NewRecorder()
			req := httptest.NewRequest(http.MethodPost, chatCompletionsPath, strings.NewReader(`{"model":"openai/gpt-4o","stream":true,"messages":[]}`))
			p.serveLocal(rec, req, decision, []byte(`{"model":"openai/gpt-4o","stream":true,"messages":[]}`), localEndpoint{
				family: endpointChatCompletions,
				trPath: trChatPath,
				post: func(ctx context.Context, backend *localBackend, body []byte, header http.Header) (*http.Response, func() usageCapture, error) {
					resp, err := backend.upstream.Chat(ctx, body, header)
					return resp, nil, err
				},
				respond: p.respondLocal(endpointChatCompletions, false),
			})
			<-localCanceled
			synctest.Wait()
			if rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), "invalid_request_body") {
				t.Fatalf("status=%d body=%s", rec.Code, rec.Body.String())
			}
			if cloudCalls.Load() != 0 {
				t.Fatalf("cloudCalls = %d, want 0", cloudCalls.Load())
			}
			if snap := p.pool.snapshot(); snap[0].InFlight != 0 {
				t.Fatalf("local slot leaked: %+v", snap[0])
			}
		})
	})
}

type funcReader func([]byte) (int, error)

func (f funcReader) Read(p []byte) (int, error) { return f(p) }

func TestStallingLocalErrorBodyBoundedFromHeadersThroughWrite(t *testing.T) {
	t.Parallel()

	t.Run("stalled error body in judgeNative releases slot and fails over", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			path    string
			reqBody string
			okBody  string
		}{
			{messagesPath, `{"model":"local/m","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`, okMessage},
			{responsesPath, `{"model":"local/m","input":"hi"}`, `{"id":"r1","object":"response","status":"completed","model":"m","output":[]}`},
		} {
			t.Run(tc.path, func(t *testing.T) {
				t.Parallel()
				synctest.Test(t, func(t *testing.T) {
					var firstBody *stallingBody
					var p *Server
					first := roundTripFunc(func(req *http.Request) (*http.Response, error) {
						if req.Body != nil {
							_ = req.Body.Close()
						}
						firstBody = &stallingBody{ctx: req.Context()}
						return &http.Response{
							StatusCode: http.StatusBadRequest,
							Header:     http.Header{"Content-Type": {jsonType}},
							Body:       firstBody,
							Request:    req,
						}, nil
					})
					var firstInFlightDuringSecond int
					second := handlerTransport{handler: allEndpoints{http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
						_, _ = io.Copy(io.Discard, r.Body)
						firstInFlightDuringSecond = p.pool.snapshot()[0].InFlight
						w.Header().Set("Content-Type", jsonType)
						_, _ = io.WriteString(w, tc.okBody)
					})}}

					p = newProxyWithHandlers(t, config.Config{BurstOnError: true, LocalURL: "http://a,http://b"}, allEndpoints{jsonHandler(200, tc.okBody, nil)}, nil)
					p.errorBodyTimeout = 2 * time.Second
					pool := withPool(t, p, 1, first, second)
					pool.setModels(0, "m")
					pool.setModels(1, "m")

					resp, body := postJSON(t, p, tc.path, tc.reqBody, "")
					if resp.StatusCode != http.StatusOK {
						t.Fatalf("status=%d body=%s", resp.StatusCode, body)
					}
					if firstBody == nil || !firstBody.closed.Load() {
						t.Fatal("stalled judgeNative error body was not closed")
					}
					if firstInFlightDuringSecond != 0 {
						t.Fatalf("first server still had inFlight=%d during second attempt", firstInFlightDuringSecond)
					}
					for _, st := range pool.snapshot() {
						if st.InFlight != 0 {
							t.Fatalf("slot leaked: %+v", st)
						}
					}
				})
			})
		}
	})

	t.Run("stalled pass-through 400 body after initial sniff releases slot", func(t *testing.T) {
		t.Parallel()
		synctest.Test(t, func(t *testing.T) {
			var stalled *stallingBody
			prefix := `{"error":{"message":"invalid param ` + strings.Repeat("x", max404SniffBytes)
			local := roundTripFunc(func(req *http.Request) (*http.Response, error) {
				if req.Body != nil {
					_ = req.Body.Close()
				}
				stalled = &stallingBody{ctx: req.Context()}
				return &http.Response{
					StatusCode: http.StatusBadRequest,
					Header:     http.Header{"Content-Type": {jsonType}},
					Body:       readCloser{Reader: io.MultiReader(strings.NewReader(prefix), stalled), Closer: stalled},
					Request:    req,
				}, nil
			})
			p := newProxyWithTransports(t, config.Config{LocalURL: "http://local.test"}, local, nil)
			p.errorBodyTimeout = 2 * time.Second

			resp, _ := postChat(t, p, `{"model":"local/m","messages":[]}`, "")
			if resp.StatusCode != http.StatusBadGateway {
				t.Fatalf("status = %d, want 502 on timed-out error body read", resp.StatusCode)
			}
			if stalled == nil || !stalled.closed.Load() {
				t.Fatal("stalled pass-through error body was not closed")
			}
			if snap := p.pool.snapshot(); snap[0].InFlight != 0 {
				t.Fatalf("slot leaked: %+v", snap[0])
			}
		})
	})
}

func TestPoolDropsDuplicateNormalizedAddresses(t *testing.T) {
	t.Parallel()

	p, err := New(config.Config{
		LocalURL:            "127.0.0.1:11434,http://127.0.0.1:11434/v1,http://127.0.0.1:11434/,HTTP://127.0.0.1:11434/v1/",
		Listen:              "127.0.0.1:0",
		LocalMaxConcurrency: 2,
		Cloud:               config.CloudAuto,
		Token:               "tok",
	})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	defer p.Close()

	if len(p.pool.backends) != 1 || p.pool.capacity() != 2 {
		t.Fatalf("backends=%d capacity=%d, want 1 and 2", len(p.pool.backends), p.pool.capacity())
	}

	resp, body := get(t, p, "/stats", "tok")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("/stats status=%d body=%s", resp.StatusCode, body)
	}
	var stats struct {
		LocalCapacity int                 `json:"local_capacity"`
		LocalServers  []localServerStatus `json:"local_servers"`
	}
	if err := json.Unmarshal(body, &stats); err != nil {
		t.Fatalf("unmarshal /stats: %v", err)
	}
	if stats.LocalCapacity != 2 || len(stats.LocalServers) != 1 {
		t.Fatalf("stats capacity=%d servers=%+v, want 2 and 1 server", stats.LocalCapacity, stats.LocalServers)
	}

	p2, err := New(config.Config{
		LocalURL:            "127.0.0.1:11434,http://127.0.0.1:1234/v1,http://127.0.0.1:11434/v1",
		Listen:              "127.0.0.1:0",
		LocalMaxConcurrency: 3,
		Cloud:               config.CloudAuto,
	})
	if err != nil {
		t.Fatalf("New(two distinct) error = %v", err)
	}
	defer p2.Close()
	if len(p2.pool.backends) != 2 || p2.pool.capacity() != 6 {
		t.Fatalf("two distinct: backends=%d capacity=%d, want 2 and 6", len(p2.pool.backends), p2.pool.capacity())
	}
}

func Test422ContextOverflowAndModelNotFoundFailOverLike400(t *testing.T) {
	t.Parallel()

	const overflow422 = `{"error":{"message":"prompt is too long: 40000 tokens > 8192 maximum"}}`
	const missingModel422 = `{"error":{"code":"model_not_found","message":"model missing"}}`
	const ordinary422 = `{"error":{"message":"invalid parameter"}}`

	for _, tc := range []struct {
		name     string
		path     string
		reqBody  string
		okBody   string
		respBody string
		want     string
	}{
		{"chat 422 overflow bursts", chatCompletionsPath, `{"model":"openai/gpt-4o","messages":[]}`, okChat, overflow422, "trustedrouter/burst-context"},
		{"messages 422 overflow bursts", messagesPath, `{"model":"anthropic/claude-sonnet-5.6","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`, okMessage, overflow422, "trustedrouter/burst-context"},
		{"responses 422 overflow bursts", responsesPath, `{"model":"openai/gpt-4o","input":"hi"}`, `{"id":"r1","object":"response","output":[]}`, overflow422, "trustedrouter/burst-context"},
		{"chat 422 model_not_found bursts", chatCompletionsPath, `{"model":"openai/gpt-4o","messages":[]}`, okChat, missingModel422, "trustedrouter/burst-error"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			var cloud atomic.Int64
			p := newProxyWithHandlers(t, config.Config{
				BurstOnError: true,
				Aliases:      map[string]string{"anthropic/claude-*": "qwen"},
			}, allEndpoints{jsonHandler(http.StatusUnprocessableEntity, tc.respBody, nil)}, jsonHandler(200, tc.okBody, &cloud))
			setCatalogModels(p, pricedModel("openai/gpt-4o", "0.000001", "0.000002"))

			resp, body := postJSON(t, p, tc.path, tc.reqBody, "")
			if resp.StatusCode != http.StatusOK || route(resp) != tc.want || cloud.Load() != 1 {
				t.Fatalf("status=%d route=%s cloud=%d body=%s", resp.StatusCode, route(resp), cloud.Load(), body)
			}
		})
	}

	t.Run("422 overflow tries second local server before cloud", func(t *testing.T) {
		t.Parallel()
		var second, cloud atomic.Int64
		p := newProxyWithHandlers(t, config.Config{BurstOnError: true, LocalURL: "http://a,http://b"}, allEndpoints{jsonHandler(200, okChat, nil)}, jsonHandler(200, okChat, &cloud))
		pool := withPool(t, p, 1,
			handlerTransport{handler: allEndpoints{jsonHandler(http.StatusUnprocessableEntity, overflow422, nil)}},
			handlerTransport{handler: allEndpoints{jsonHandler(200, okChat, &second)}},
		)
		pool.setModels(0, "openai/gpt-4o")
		pool.setModels(1, "openai/gpt-4o")

		resp, body := postChat(t, p, `{"model":"openai/gpt-4o","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK || route(resp) != "local/policy" || second.Load() != 1 || cloud.Load() != 0 {
			t.Fatalf("status=%d route=%s second=%d cloud=%d body=%s", resp.StatusCode, route(resp), second.Load(), cloud.Load(), body)
		}
	})

	t.Run("ordinary 422 does not burst", func(t *testing.T) {
		t.Parallel()
		var cloud atomic.Int64
		p := newProxyWithHandlers(t, config.Config{BurstOnError: true}, allEndpoints{jsonHandler(http.StatusUnprocessableEntity, ordinary422, nil)}, jsonHandler(200, okChat, &cloud))
		resp, body := postChat(t, p, `{"model":"openai/gpt-4o","messages":[]}`, "")
		if resp.StatusCode != http.StatusUnprocessableEntity || cloud.Load() != 0 || !strings.Contains(string(body), "invalid parameter") {
			t.Fatalf("status=%d cloud=%d body=%s", resp.StatusCode, cloud.Load(), body)
		}
	})
}

func TestSlashedLocalModelFetchesUnknownCloudListOnceOnBurst(t *testing.T) {
	t.Parallel()

	const localModel = "Qwen/Qwen3-Coder-30B-A3B-Instruct"

	t.Run("fetches unknown cloud model list once and rewrites to fallback model", func(t *testing.T) {
		t.Parallel()
		var modelFetches atomic.Int64
		var asked []string
		cloud := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == modelsPath {
				modelFetches.Add(1)
				writeTestJSON(w, http.StatusOK, map[string]any{
					"data": []map[string]any{pricedModel("z-ai/glm-5.4", "0.000001", "0.000001")},
				})
				return
			}
			var req struct{ Model string }
			_ = json.NewDecoder(r.Body).Decode(&req)
			asked = append(asked, req.Model)
			writeTestJSON(w, http.StatusOK, map[string]any{"id": "cloud"})
		})
		p := newProxyWithHandlers(t, config.Config{
			BurstOnError:       true,
			BurstFallbackModel: "z-ai/glm-5.4",
		}, jsonHandler(http.StatusServiceUnavailable, `{"error":{"message":"busy"}}`, nil), cloud)

		for range 2 {
			resp, body := postChat(t, p, `{"model":"`+localModel+`","messages":[]}`, "")
			if resp.StatusCode != http.StatusOK || route(resp) != "trustedrouter/burst-error" {
				t.Fatalf("status=%d route=%s body=%s", resp.StatusCode, route(resp), body)
			}
		}
		if modelFetches.Load() != 1 {
			t.Fatalf("model list fetches = %d, want 1", modelFetches.Load())
		}
		if strings.Join(asked, ",") != "z-ai/glm-5.4,z-ai/glm-5.4" {
			t.Fatalf("cloud asked for %v, want fallback z-ai/glm-5.4 twice", asked)
		}
	})

	t.Run("without fallback model fetched list keeps local-only slashed model local", func(t *testing.T) {
		t.Parallel()
		var modelFetches, postCalls atomic.Int64
		cloud := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == modelsPath {
				modelFetches.Add(1)
				writeTestJSON(w, http.StatusOK, map[string]any{
					"data": []map[string]any{pricedModel("openai/gpt-4o", "0.000001", "0.000001")},
				})
				return
			}
			postCalls.Add(1)
			writeTestJSON(w, http.StatusOK, map[string]any{"id": "cloud"})
		})
		p := newProxyWithHandlers(t, config.Config{BurstOnError: true},
			jsonHandler(http.StatusServiceUnavailable, `{"error":{"message":"busy"}}`, nil), cloud)

		resp, body := postChat(t, p, `{"model":"`+localModel+`","messages":[]}`, "")
		if resp.StatusCode != http.StatusServiceUnavailable || postCalls.Load() != 0 || modelFetches.Load() != 1 {
			t.Fatalf("status=%d posts=%d fetches=%d body=%s", resp.StatusCode, postCalls.Load(), modelFetches.Load(), body)
		}
		if p.stats.burstsSkippedUnmapped.Value() != 1 {
			t.Fatalf("bursts_skipped_unmapped = %d, want 1", p.stats.burstsSkippedUnmapped.Value())
		}
	})

	t.Run("failed or timed-out model list fetch falls back to existing burst behavior", func(t *testing.T) {
		t.Parallel()
		synctest.Test(t, func(t *testing.T) {
			var modelFetches atomic.Int64
			var sentModel string
			cloud := roundTripFunc(func(r *http.Request) (*http.Response, error) {
				if r.URL.Path == modelsPath {
					modelFetches.Add(1)
					<-r.Context().Done()
					return nil, r.Context().Err()
				}
				var req struct{ Model string }
				_ = json.NewDecoder(r.Body).Decode(&req)
				sentModel = req.Model
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": {jsonType}},
					Body:       io.NopCloser(strings.NewReader(`{"id":"cloud"}`)),
					Request:    r,
				}, nil
			})
			p := newProxyWithTransports(t, config.Config{
				LocalURL:           "http://local.test",
				TRAPIKey:           "k",
				BurstOnError:       true,
				BurstFallbackModel: "z-ai/glm-5.4",
			}, handlerTransport{handler: jsonHandler(http.StatusServiceUnavailable, `{"error":"busy"}`, nil)}, cloud)
			p.catalogTimeout = 2 * time.Second

			resp, body := postChat(t, p, `{"model":"`+localModel+`","messages":[]}`, "")
			if resp.StatusCode != http.StatusOK || route(resp) != "trustedrouter/burst-error" {
				t.Fatalf("status=%d route=%s body=%s", resp.StatusCode, route(resp), body)
			}
			if modelFetches.Load() != 1 || sentModel != localModel {
				t.Fatalf("fetches=%d sentModel=%q, want 1 and %q", modelFetches.Load(), sentModel, localModel)
			}
		})
	})

	t.Run("healthy local request does not fetch cloud model list", func(t *testing.T) {
		t.Parallel()
		var modelFetches atomic.Int64
		cloud := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			modelFetches.Add(1)
			http.Error(w, "should not be called", http.StatusInternalServerError)
		})
		p := newProxyWithHandlers(t, config.Config{
			BurstOnError:       true,
			BurstFallbackModel: "z-ai/glm-5.4",
		}, jsonHandler(http.StatusOK, okChat, nil), cloud)

		resp, body := postChat(t, p, `{"model":"`+localModel+`","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK || modelFetches.Load() != 0 {
			t.Fatalf("status=%d fetches=%d body=%s", resp.StatusCode, modelFetches.Load(), body)
		}
	})
}
