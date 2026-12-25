package proxy

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Lore-Hex/AllRouter/internal/config"
	"github.com/Lore-Hex/AllRouter/internal/policy"
)

// apiServer is a fake local server that records the paths it was asked for.
type apiServer struct {
	mu      sync.Mutex
	asked   []string
	bodies  []string
	answers map[string]func(w http.ResponseWriter)
}

func (a *apiServer) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	body, _ := io.ReadAll(r.Body)
	if r.Method == http.MethodPost {
		a.mu.Lock()
		a.asked = append(a.asked, strings.TrimPrefix(r.URL.Path, "/v1"))
		a.bodies = append(a.bodies, string(body))
		a.mu.Unlock()
	}
	if answer, ok := a.answers[r.URL.Path]; ok {
		answer(w)
		return
	}
	http.NotFound(w, r)
}

func (a *apiServer) paths() string { return strings.Join(a.asked, " ") }

func answer(status int, contentType, body string) func(http.ResponseWriter) {
	return func(w http.ResponseWriter) {
		w.Header().Set("Content-Type", contentType)
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	}
}

const (
	jsonType    = "application/json"
	okMessage   = `{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"native"}],"usage":{"input_tokens":3,"output_tokens":2}}`
	askMessages = `{"model":"local/m","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`
)

func TestLocalServerIsAskedInTheClientsOwnAPI(t *testing.T) {
	server := &apiServer{answers: map[string]func(http.ResponseWriter){
		messagesPath:        answer(200, jsonType, okMessage),
		chatCompletionsPath: answer(200, jsonType, okChat),
	}}
	proxy := newProxyWithHandlers(t, config.Config{}, allEndpoints{server}, nil)
	resp, body := postJSON(t, proxy, messagesPath, askMessages, "")
	if resp.StatusCode != 200 || server.paths() != "/messages" || !strings.Contains(string(body), `"native"`) {
		t.Fatalf("status=%d asked=%q body=%s", resp.StatusCode, server.paths(), body)
	}
	if !strings.Contains(server.bodies[0], `"model":"m"`) {
		t.Fatalf("the local/ prefix reached the server: %s", server.bodies[0])
	}
}

func TestServerWithoutTheAPIIsTranslatedForAndRemembered(t *testing.T) {
	for name, missing := range map[string]func(http.ResponseWriter){
		"404":       answer(404, "text/plain", "404 page not found"),
		"405":       answer(405, "text/plain", "method not allowed"),
		"501":       answer(501, jsonType, `{"error":{"message":"not supported"}}`),
		"LM Studio": answer(200, jsonType, `{"error":"Unexpected endpoint or method. (POST /v1/messages)"}`),
	} {
		t.Run(name, func(t *testing.T) {
			server := &apiServer{answers: map[string]func(http.ResponseWriter){
				messagesPath:        missing,
				chatCompletionsPath: answer(200, jsonType, okChat),
			}}
			proxy := newProxyWithHandlers(t, config.Config{}, allEndpoints{server}, nil)
			for range 2 {
				resp, body := postJSON(t, proxy, messagesPath, askMessages, "")
				if resp.StatusCode != 200 || !strings.Contains(string(body), `"type":"message"`) {
					t.Fatalf("status=%d body=%s", resp.StatusCode, body)
				}
			}
			if server.paths() != "/messages /chat/completions /chat/completions" {
				t.Fatalf("asked %q, want one look for the native API", server.paths())
			}
			// Later it looks again, in case the server was upgraded.
			proxy.pool.backends[0].missing.Store(endpointMessages, time.Now().Add(-nativeRecheck))
			server.answers[messagesPath] = answer(200, jsonType, okMessage)
			if _, body := postJSON(t, proxy, messagesPath, askMessages, ""); !strings.Contains(string(body), `"native"`) {
				t.Fatalf("the upgraded server was not used natively: %s", body)
			}
		})
	}
}

func TestRequestTheServerRefusesNativelyIsTranslated(t *testing.T) {
	refusal := answer(400, jsonType, `{"type":"error","error":{"type":"invalid_request_error","message":"unknown tool type"}}`)
	server := &apiServer{answers: map[string]func(http.ResponseWriter){
		messagesPath:        refusal,
		chatCompletionsPath: answer(200, jsonType, okChat),
	}}
	proxy := newProxyWithHandlers(t, config.Config{}, allEndpoints{server}, nil)
	if resp, body := postJSON(t, proxy, messagesPath, askMessages, ""); resp.StatusCode != 200 {
		t.Fatalf("status=%d body=%s", resp.StatusCode, body)
	}
	if server.paths() != "/messages /chat/completions" {
		t.Fatalf("asked %q", server.paths())
	}
	// When neither way works, the client sees the native reason.
	server.answers[chatCompletionsPath] = answer(400, jsonType, `{"error":{"message":"something about chat"}}`)
	resp, body := postJSON(t, proxy, messagesPath, askMessages, "")
	if resp.StatusCode != 400 || !strings.Contains(string(body), "unknown tool type") {
		t.Fatalf("status=%d body=%s", resp.StatusCode, body)
	}
}

func TestNativeContextOverflowMovesToTheCloud(t *testing.T) {
	server := &apiServer{answers: map[string]func(http.ResponseWriter){
		messagesPath: answer(400, jsonType, `{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 9000 tokens > 4096 maximum"}}`),
	}}
	proxy := newProxyWithHandlers(t, config.Config{BurstOnError: true, Aliases: map[string]string{"claude-*": "m"}}, allEndpoints{server}, jsonHandler(200, okMessage, nil))
	resp, body := postJSON(t, proxy, messagesPath, strings.Replace(askMessages, "local/m", "claude-sonnet-5.6", 1), "")
	if resp.StatusCode != 200 || route(resp) != "trustedrouter/burst-context" || server.paths() != "/messages" {
		t.Fatalf("status=%d route=%s asked=%q body=%s", resp.StatusCode, route(resp), server.paths(), body)
	}
}

func TestClientDisconnectStopsATranslatedStream(t *testing.T) {
	closed := make(chan struct{})
	source := &blockingBody{first: "data: x\n\n", closed: closed}
	resp, _ := translateStream(&http.Response{Header: http.Header{}, Body: source}, func(r io.Reader, w io.Writer) (usageCapture, error) {
		_, err := io.Copy(w, r)
		return usageCapture{}, err
	})
	buf := make([]byte, 16)
	if n, err := resp.Body.Read(buf); err != nil || string(buf[:n]) != source.first {
		t.Fatalf("read %q, %v", buf[:n], err)
	}
	_ = resp.Body.Close()
	<-closed
}

// blockingBody returns one chunk and then waits to be closed.
type blockingBody struct {
	first  string
	sent   bool
	closed chan struct{}
	once   sync.Once
}

func (b *blockingBody) Read(p []byte) (int, error) {
	if !b.sent {
		b.sent = true
		return copy(p, b.first), nil
	}
	<-b.closed
	return 0, io.ErrClosedPipe
}

func (b *blockingBody) Close() error {
	b.once.Do(func() { close(b.closed) })
	return nil
}

// Claude Code and Codex stream, and each API reports usage in its own place.
// If any of these were missed, -max-cloud-spend would not stop them.
func TestCloudSpendCountsEveryAPI(t *testing.T) {
	sse := func(events ...string) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			answer(200, "text/event-stream", "data: "+strings.Join(events, "\n\ndata: ")+"\n\n")(w)
		})
	}
	const model = "anthropic/claude-sonnet-5.6"
	cases := map[string]struct {
		path, body string
		cloud      http.Handler
		wantMicro  int64
	}{
		"messages stream, priced by tokens": {messagesPath, `{"model":"` + model + `","stream":true,"messages":[]}`, sse(
			`{"type":"message_start","message":{"id":"m","model":"`+model+`","usage":{"input_tokens":100,"cache_read_input_tokens":900,"output_tokens":1}}}`,
			`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":50}}`,
			`{"type":"message_stop"}`), 1000*2 + 50*10},
		"messages stream, exact cost": {messagesPath, `{"model":"` + model + `","stream":true,"messages":[]}`, sse(
			`{"type":"message_start","message":{"id":"m","model":"`+model+`","usage":{"input_tokens":1000,"output_tokens":1}}}`,
			`{"type":"message_delta","delta":{},"usage":{"output_tokens":50,"cost":0.000777}}`), 777},
		"responses stream, priced by tokens": {responsesPath, `{"model":"` + model + `","stream":true,"input":"hi"}`, sse(
			`{"type":"response.created","response":{"id":"r","model":"`+model+`","usage":null}}`,
			`{"type":"response.completed","response":{"id":"r","model":"`+model+`","usage":{"input_tokens":1000,"input_tokens_details":{"cached_tokens":900},"output_tokens":50}}}`), 1000*2 + 50*10},
		"responses, exact cost": {responsesPath, `{"model":"` + model + `","input":"hi"}`, jsonHandler(200,
			`{"id":"r","object":"response","model":"`+model+`","usage":{"input_tokens":1000,"output_tokens":50,"cost":0.0009}}`, nil), 900},
		"chat stream, exact cost": {chatCompletionsPath, `{"model":"` + model + `","stream":true,"messages":[]}`, sse(
			`{"id":"c","model":"`+model+`","choices":[{"delta":{"content":"hi"}}]}`,
			`{"id":"c","model":"`+model+`","choices":[],"usage":{"prompt_tokens":1000,"completion_tokens":50,"cost":0.0005}}`, `[DONE]`), 500},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "k", MaxCloudSpendMicro: tc.wantMicro}, nil, tc.cloud)
			setCatalogModels(proxy, pricedModel(model, "0.000002", "0.00001"))
			if resp, body := postJSON(t, proxy, tc.path, tc.body, ""); resp.StatusCode != 200 {
				t.Fatalf("status=%d body=%s", resp.StatusCode, body)
			}
			if got := proxy.savings.TodayCloudSpendMicro(time.Now()); got != tc.wantMicro {
				t.Fatalf("spend = %d micro-dollars, want %d", got, tc.wantMicro)
			}
			resp, body := postJSON(t, proxy, tc.path, tc.body, "")
			if resp.StatusCode != http.StatusTooManyRequests {
				t.Fatalf("the budget did not stop the next request: status=%d body=%s", resp.StatusCode, body)
			}
		})
	}
}

func TestNativeRequestReachesARealServer(t *testing.T) {
	server := httptest.NewServer(&apiServer{answers: map[string]func(http.ResponseWriter){
		responsesPath: answer(200, "text/event-stream", "event: response.completed\ndata: {\"type\":\"response.completed\"}\n\n"),
	}})
	defer server.Close()
	proxy, err := New(config.Config{Listen: ":0", LocalURL: server.URL, LocalMaxConcurrency: 1, Cloud: config.CloudAuto})
	if err != nil {
		t.Fatal(err)
	}
	defer proxy.Close()
	resp, body := postJSON(t, proxy, responsesPath, `{"model":"m","stream":true,"input":"hi"}`, "")
	if resp.StatusCode != 200 || !strings.Contains(string(body), "event: response.completed") {
		t.Fatalf("status=%d body=%s", resp.StatusCode, body)
	}
}

func TestModelNotFound404ChecksRewrittenLocalAndCloudModels(t *testing.T) {
	t.Parallel()

	t.Run("aliased local 404 does not mark Messages API missing", func(t *testing.T) {
		t.Parallel()
		server := &apiServer{answers: map[string]func(http.ResponseWriter){
			messagesPath:        answer(404, jsonType, `{"error":{"message":"model 'qwen3-coder' not found"}}`),
			chatCompletionsPath: answer(200, jsonType, okChat),
		}}
		var cloudHits atomic.Int64
		proxy := newProxyWithHandlers(t, config.Config{
			TRAPIKey:     "tr-key",
			BurstOnError: true,
			Aliases:      map[string]string{"claude-*": "qwen3-coder"},
		}, allEndpoints{server}, jsonHandler(200, okMessage, &cloudHits))

		resp, body := postJSON(t, proxy, messagesPath, `{"model":"claude-sonnet-4","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`, "")
		if resp.StatusCode != http.StatusOK || route(resp) != "trustedrouter/burst-error" || cloudHits.Load() != 1 {
			t.Fatalf("status=%d route=%s cloud=%d body=%s", resp.StatusCode, route(resp), cloudHits.Load(), body)
		}
		if !proxy.pool.backends[0].speaks(endpointMessages) {
			t.Fatal("aliased model-not-found 404 mistakenly marked Messages API missing")
		}
		if server.paths() != "/messages" {
			t.Fatalf("asked %q, want only /messages", server.paths())
		}

		// Once the model is available, the next request still tries native /messages.
		server.answers[messagesPath] = answer(200, jsonType, okMessage)
		resp, body = postJSON(t, proxy, messagesPath, `{"model":"claude-sonnet-4","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`, "")
		if resp.StatusCode != http.StatusOK || route(resp) != "local/policy" || server.paths() != "/messages /messages" {
			t.Fatalf("second request: status=%d route=%s asked=%q body=%s", resp.StatusCode, route(resp), server.paths(), body)
		}
	})

	t.Run("rewritten cloud fallback model 404 stays 404 instead of 501", func(t *testing.T) {
		t.Parallel()
		local := allEndpoints{answerHandler(http.StatusServiceUnavailable, jsonType, `{"error":{"message":"busy"}}`)}
		cloud := answerHandler(http.StatusNotFound, jsonType, `{"type":"error","error":{"type":"not_found_error","message":"model 'anthropic/claude-sonnet-4' not found"}}`)
		proxy := newProxyWithHandlers(t, config.Config{
			TRAPIKey:           "tr-key",
			BurstOnError:       true,
			BurstFallbackModel: "anthropic/claude-sonnet-4",
		}, local, cloud)

		resp, body := postJSON(t, proxy, messagesPath, `{"model":"local-coder","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`, "")
		if resp.StatusCode != http.StatusNotFound {
			t.Fatalf("status=%d, want 404; body=%s", resp.StatusCode, body)
		}
		if !strings.Contains(string(body), "anthropic/claude-sonnet-4") {
			t.Fatalf("body=%s, want cloud model 404 preserved", body)
		}
	})
}

func answerHandler(status int, contentType, body string) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		answer(status, contentType, body)(w)
	})
}

func TestUnexpectedEndpointInNormalAnswerIsNotDiscarded(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name      string
		path      string
		reqBody   string
		native200 string
	}{
		{
			name:      "messages answer quotes Unexpected endpoint",
			path:      messagesPath,
			reqBody:   askMessages,
			native200: `{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"LM Studio returns Unexpected endpoint for unknown paths"}],"usage":{"input_tokens":3,"output_tokens":2}}`,
		},
		{
			name:      "responses answer quotes Unexpected endpoint with null error",
			path:      responsesPath,
			reqBody:   `{"model":"local/m","input":"hi"}`,
			native200: `{"id":"resp_1","object":"response","status":"completed","error":null,"output":[{"type":"message","content":[{"type":"output_text","text":"Unexpected endpoint"}]}]}`,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			server := &apiServer{answers: map[string]func(http.ResponseWriter){
				tc.path:             answer(200, jsonType, tc.native200),
				chatCompletionsPath: answer(200, jsonType, okChat),
			}}
			proxy := newProxyWithHandlers(t, config.Config{}, allEndpoints{server}, nil)
			resp, body := postJSON(t, proxy, tc.path, tc.reqBody, "")
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("status=%d body=%s", resp.StatusCode, body)
			}
			wantPath := strings.TrimPrefix(tc.path, "/v1")
			if server.paths() != wantPath {
				t.Fatalf("asked %q, want only %q", server.paths(), wantPath)
			}
			if !strings.Contains(string(body), "Unexpected endpoint") {
				t.Fatalf("body=%s, want original answer preserved", body)
			}
		})
	}
}

func TestNativeRefusalFollowedByTranslatedFailoverErrorMovesToNextServer(t *testing.T) {
	t.Parallel()

	refusal := answer(400, jsonType, `{"type":"error","error":{"type":"invalid_request_error","message":"unknown tool type"}}`)

	for name, secondLeg := range map[string]http.RoundTripper{
		"translated 503": roundTripFunc(func(req *http.Request) (*http.Response, error) {
			_, _ = io.Copy(io.Discard, req.Body)
			_ = req.Body.Close()
			rec := httptest.NewRecorder()
			if req.URL.Path == messagesPath {
				refusal(rec)
			} else {
				answer(http.StatusServiceUnavailable, jsonType, `{"error":{"message":"loading"}}`)(rec)
			}
			resp := rec.Result()
			resp.Request = req
			return resp, nil
		}),
		"translated connection refused": roundTripFunc(func(req *http.Request) (*http.Response, error) {
			_, _ = io.Copy(io.Discard, req.Body)
			_ = req.Body.Close()
			if req.URL.Path == messagesPath {
				rec := httptest.NewRecorder()
				refusal(rec)
				resp := rec.Result()
				resp.Request = req
				return resp, nil
			}
			return nil, errors.New("connection refused")
		}),
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			var secondHits atomic.Int64
			secondServer := handlerTransport{handler: allEndpoints{jsonHandler(200, okMessage, &secondHits)}}
			proxy := newProxyWithHandlers(t, config.Config{BurstOnError: true, LocalURL: "http://a,http://b"}, allEndpoints{jsonHandler(200, okMessage, nil)}, nil)
			pool := withPool(t, proxy, 1, secondLeg, secondServer)
			pool.setModels(0, "m")
			pool.setModels(1, "m")

			resp, body := postJSON(t, proxy, messagesPath, askMessages, "")
			if resp.StatusCode != http.StatusOK || secondHits.Load() != 1 {
				t.Fatalf("status=%d secondHits=%d body=%s", resp.StatusCode, secondHits.Load(), body)
			}
		})
	}
}

func TestTranslatedLocalAnswersCountServerUsageInSavings(t *testing.T) {
	t.Parallel()

	readLocalTokens := func(t *testing.T, proxy *Server) (prompt, completion int64) {
		t.Helper()
		proxy.pricer.wait() // tokens are counted once their price is known
		resp, body := get(t, proxy, "/stats", "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("stats status=%d body=%s", resp.StatusCode, body)
		}
		var stats struct {
			Savings struct {
				Prompt     int64 `json:"local_tokens_prompt"`
				Completion int64 `json:"local_tokens_completion"`
			} `json:"savings"`
		}
		if err := json.Unmarshal(body, &stats); err != nil {
			t.Fatalf("decode stats: %v\n%s", err, body)
		}
		return stats.Savings.Prompt, stats.Savings.Completion
	}

	t.Run("translated messages JSON and stream use server prompt_tokens directly", func(t *testing.T) {
		t.Parallel()
		// Report cached_tokens > prompt_tokens to verify savings reads the
		// server's own usage (100) rather than summing translated Anthropic
		// input_tokens + cache_read_input_tokens (0 + 150 = 150).
		chatJSON := `{"id":"c1","model":"m","choices":[{"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":150}}}`
		chatSSE := strings.Join([]string{
			`data: {"id":"c2","model":"m","choices":[{"delta":{"role":"assistant","content":"hi"}}]}`,
			`data: {"id":"c2","model":"m","choices":[{"delta":{},"finish_reason":"stop"}]}`,
			`data: {"id":"c2","model":"m","choices":[],"usage":{"prompt_tokens":100,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":150}}}`,
			`data: [DONE]`,
		}, "\n\n") + "\n\n"

		server := &apiServer{answers: map[string]func(http.ResponseWriter){
			messagesPath:        answer(404, "text/plain", "not found"),
			chatCompletionsPath: answer(200, jsonType, chatJSON),
		}}
		proxy := newProxyWithHandlers(t, config.Config{
			Aliases:        map[string]string{"claude-*": "m"},
			LocalSlowAfter: time.Minute,
		}, allEndpoints{server}, nil)

		resp, body := postJSON(t, proxy, messagesPath, `{"model":"claude-sonnet-4","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("json status=%d body=%s", resp.StatusCode, body)
		}
		if p, c := readLocalTokens(t, proxy); p != 100 || c != 20 {
			t.Fatalf("after json: prompt=%d completion=%d, want 100/20", p, c)
		}

		server.answers[chatCompletionsPath] = answer(200, "text/event-stream", chatSSE)
		resp, body = postJSON(t, proxy, messagesPath, `{"model":"claude-sonnet-4","stream":true,"max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("stream status=%d body=%s", resp.StatusCode, body)
		}
		if p, c := readLocalTokens(t, proxy); p != 200 || c != 40 {
			t.Fatalf("after stream: prompt=%d completion=%d, want 200/40", p, c)
		}
	})

	t.Run("translated responses JSON and stream use server chat usage directly", func(t *testing.T) {
		t.Parallel()
		chatJSON := `{"id":"c1","model":"m","choices":[{"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":320,"completion_tokens":45,"prompt_tokens_details":{"cached_tokens":200}}}`
		// Send usage then an upstream error chunk so responses.TranslateStream
		// emits response.failed with usage:null, proving counting reads the
		// server's chat usage rather than the translated Responses events.
		chatSSE := strings.Join([]string{
			`data: {"id":"c2","model":"m","choices":[{"delta":{"role":"assistant","content":"hi"}}]}`,
			`data: {"id":"c2","model":"m","choices":[],"usage":{"prompt_tokens":500,"completion_tokens":60}}`,
			`data: {"error":{"message":"aborted"}}`,
		}, "\n\n") + "\n\n"

		server := &apiServer{answers: map[string]func(http.ResponseWriter){
			responsesPath:       answer(404, "text/plain", "not found"),
			chatCompletionsPath: answer(200, jsonType, chatJSON),
		}}
		proxy := newProxyWithHandlers(t, config.Config{LocalSlowAfter: time.Minute}, allEndpoints{server}, nil)

		resp, body := postJSON(t, proxy, responsesPath, `{"model":"local/m","input":"hi"}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("json status=%d body=%s", resp.StatusCode, body)
		}
		if p, c := readLocalTokens(t, proxy); p != 320 || c != 45 {
			t.Fatalf("after json: prompt=%d completion=%d, want 320/45", p, c)
		}

		server.answers[chatCompletionsPath] = answer(200, "text/event-stream", chatSSE)
		resp, body = postJSON(t, proxy, responsesPath, `{"model":"local/m","stream":true,"input":"hi"}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("stream status=%d body=%s", resp.StatusCode, body)
		}
		if p, c := readLocalTokens(t, proxy); p != 820 || c != 105 {
			t.Fatalf("after stream: prompt=%d completion=%d, want 820/105", p, c)
		}
	})

	t.Run("translated stream ignores zero input_tokens in translated events", func(t *testing.T) {
		t.Parallel()
		server := &apiServer{answers: map[string]func(http.ResponseWriter){
			messagesPath:        answer(404, "text/plain", "not found"),
			chatCompletionsPath: answer(200, "text/event-stream", "data: [DONE]\n\n"),
		}}
		proxy := newProxyWithHandlers(t, config.Config{LocalSlowAfter: time.Minute}, allEndpoints{server}, nil)
		custom := translation{
			needed: func([]byte) bool { return false },
			request: func(body []byte) ([]byte, reply, error) {
				return body, reply{
					response: func(body []byte, _ string) ([]byte, usageCapture, error) {
						return body, usageCapture{}, nil
					},
					stream: func(r io.Reader, w io.Writer, _ string) (usageCapture, error) {
						_, _ = io.Copy(io.Discard, r)
						// Emit translated events with 0 input_tokens while returning the server's real usage.
						_, _ = io.WriteString(w, "event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":33}}\n\n")
						return usageCapture{Usage: tokenUsage{PromptTokens: 777, CompletionTokens: 33}, HasUsage: true}, nil
					},
				}, nil
			},
		}
		decision := policy.Decision{
			Route:      policy.RouteLocal,
			Reason:     policy.ReasonForced,
			LocalModel: "m",
			View:       policy.RequestView{Model: "local/m", Stream: true},
		}
		req := httptest.NewRequest(http.MethodPost, messagesPath, strings.NewReader(`{"model":"local/m","stream":true}`))
		rec := httptest.NewRecorder()
		proxy.serveLocal(rec, req, decision, []byte(`{"model":"m","stream":true}`), localEndpoint{
			family:  endpointMessages,
			trPath:  trMessagesPath,
			post:    nativeFirst(endpointMessages, "/messages", custom, decision),
			respond: proxy.respondLocalMessages,
		})
		if rec.Code != http.StatusOK {
			t.Fatalf("status=%d body=%s", rec.Code, rec.Body.String())
		}
		if p, c := readLocalTokens(t, proxy); p != 777 || c != 33 {
			t.Fatalf("prompt=%d completion=%d, want 777/33", p, c)
		}
	})

	t.Run("arbitrary body wrapper does not break translated server usage counting", func(t *testing.T) {
		t.Parallel()
		type opaqueWrapper struct{ io.ReadCloser }
		chatSSE := strings.Join([]string{
			`data: {"id":"c1","model":"m","choices":[{"delta":{"role":"assistant","content":"hi"}}]}`,
			`data: {"id":"c1","model":"m","choices":[],"usage":{"prompt_tokens":100,"completion_tokens":25,"prompt_tokens_details":{"cached_tokens":150}}}`,
			`data: [DONE]`,
		}, "\n\n") + "\n\n"
		server := &apiServer{answers: map[string]func(http.ResponseWriter){
			messagesPath:        answer(404, "text/plain", "not found"),
			chatCompletionsPath: answer(200, "text/event-stream", chatSSE),
		}}
		proxy := newProxyWithHandlers(t, config.Config{}, allEndpoints{server}, nil)
		decision := policy.Decision{
			Route:      policy.RouteLocal,
			Reason:     policy.ReasonForced,
			LocalModel: "m",
			View:       policy.RequestView{Model: "local/m", Stream: true},
		}
		basePost := nativeFirst(endpointMessages, "/messages", messagesTranslation, decision)
		wrappedPost := func(ctx context.Context, backend *localBackend, body []byte, header http.Header) (*http.Response, func() usageCapture, error) {
			resp, usage, err := basePost(ctx, backend, body, header)
			if resp != nil {
				resp.Body = opaqueWrapper{ReadCloser: resp.Body}
			}
			return resp, usage, err
		}
		req := httptest.NewRequest(http.MethodPost, messagesPath, strings.NewReader(`{"model":"local/m","stream":true,"max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`))
		rec := httptest.NewRecorder()
		proxy.serveLocal(rec, req, decision, []byte(`{"model":"m","stream":true,"max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`), localEndpoint{
			family:  endpointMessages,
			trPath:  trMessagesPath,
			post:    wrappedPost,
			respond: proxy.respondLocalMessages,
		})
		if rec.Code != http.StatusOK {
			t.Fatalf("status=%d body=%s", rec.Code, rec.Body.String())
		}
		if p, c := readLocalTokens(t, proxy); p != 100 || c != 25 {
			t.Fatalf("prompt=%d completion=%d, want 100/25", p, c)
		}
	})
}
