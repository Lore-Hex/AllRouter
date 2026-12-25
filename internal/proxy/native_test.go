package proxy

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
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
		for _, message := range []string{"model 'anthropic/claude-sonnet-4' not found", "model: anthropic/claude-sonnet-4", "Not found: anthropic/claude-sonnet-4"} {
			cloud := answerHandler(http.StatusNotFound, jsonType, `{"type":"error","error":{"type":"not_found_error","message":"`+message+`"}}`)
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
		}
	})
}

func TestModelNotFoundCodeMovesOnWithoutMarkingAPIMissing(t *testing.T) {
	t.Parallel()

	responses := map[string]struct {
		status int
		body   string
	}{
		"400 invalid identifier": {http.StatusBadRequest, `{"error":{"message":"Invalid model identifier \"openai/gpt-5\". Please specify a valid downloaded model (e.g. qwen/qwen3-8b).","type":"invalid_request_error","param":"model","code":"model_not_found"}}`},
		"404 no models loaded":   {http.StatusNotFound, `{"error":{"message":"No models loaded. Please load a model in the developer page or use the lms load command.","type":"invalid_request_error","param":"model","code":"model_not_found"}}`},
	}
	endpoints := []struct {
		name   string
		path   string
		family endpointFamily
		req    string
		okBody string
	}{
		{"chat", chatCompletionsPath, endpointChatCompletions, `{"model":"openai/gpt-5","messages":[{"role":"user","content":"hi"}]}`, okChat},
		{"messages", messagesPath, endpointMessages, `{"model":"openai/gpt-5","max_tokens":5,"messages":[{"role":"user","content":"hi"}]}`, okMessage},
		{"responses", responsesPath, endpointResponses, `{"model":"openai/gpt-5","input":"hi"}`, `{"id":"r","object":"response","status":"completed"}`},
	}
	for respName, tc := range responses {
		for _, ep := range endpoints {
			t.Run(respName+"/"+ep.name, func(t *testing.T) {
				t.Parallel()
				var cloud atomic.Int64
				server := &apiServer{answers: map[string]func(http.ResponseWriter){
					ep.path:             answer(tc.status, jsonType, tc.body),
					chatCompletionsPath: answer(tc.status, jsonType, tc.body),
				}}
				p := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", BurstOnError: true}, allEndpoints{server}, jsonHandler(200, ep.okBody, &cloud))
				resp, body := postJSON(t, p, ep.path, ep.req, "")
				if resp.StatusCode != http.StatusOK || route(resp) != "trustedrouter/burst-error" || cloud.Load() != 1 {
					t.Fatalf("status=%d route=%s cloud=%d body=%s", resp.StatusCode, route(resp), cloud.Load(), body)
				}
				if !p.pool.backends[0].speaks(ep.family) {
					t.Fatalf("model_not_found %d mistakenly marked %s API missing", tc.status, ep.family)
				}
				wantPath := strings.TrimPrefix(ep.path, "/v1")
				if server.paths() != wantPath {
					t.Fatalf("asked %q, want only %q (must not translate on model_not_found)", server.paths(), wantPath)
				}

				// Once a model is loaded, the native endpoint is still used.
				server.answers[ep.path] = answer(200, jsonType, ep.okBody)
				resp, body = postJSON(t, p, ep.path, ep.req, "")
				if resp.StatusCode != http.StatusOK || route(resp) != "local/policy" {
					t.Fatalf("after reload: status=%d route=%s body=%s", resp.StatusCode, route(resp), body)
				}
			})
		}
	}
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
			chatCompletionsPath: answer(200, "text/event-stream", "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"),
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
			post:    proxy.nativeFirst(endpointMessages, "/messages", custom, decision),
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
		basePost := proxy.nativeFirst(endpointMessages, "/messages", messagesTranslation, decision)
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

func TestStreamOpeningErrorFailsOverAndFormatsPerAPI(t *testing.T) {
	const overflowSSE = "event: error\ndata: {\"error\":{\"message\":\"The number of tokens to keep from the initial prompt is greater than the context length.\"}}\n\n"
	const nonOverflowSSE = "data: {\"error\":{\"message\":\"model runner crashed\"}}\n\n"
	const cloudOK = `{"id":"r","object":"response","status":"completed","model":"openai/gpt-5.5","output":[]}`
	noAPI := answer(404, "text/plain", "404 page not found")

	t.Run("context overflow as first event bursts to cloud across all APIs", func(t *testing.T) {
		cases := map[string]struct {
			path, body string
			native     func(http.ResponseWriter)
			chat       func(http.ResponseWriter)
		}{
			"chat": {
				chatCompletionsPath,
				`{"model":"openai/gpt-5.5","messages":[],"stream":true}`,
				answer(200, "text/event-stream", ": keepalive\n\ndata: {\"id\":\"c1\",\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n"+overflowSSE),
				nil,
			},
			"responses native": {
				responsesPath,
				`{"model":"openai/gpt-5.5","input":"hi","stream":true}`,
				answer(200, "text/event-stream", "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"r\"}}\n\nevent: response.in_progress\ndata: {\"type\":\"response.in_progress\",\"response\":{\"id\":\"r\"}}\n\n"+overflowSSE),
				nil,
			},
			"responses translated": {
				responsesPath,
				`{"model":"openai/gpt-5.5","input":"hi","stream":true}`,
				noAPI,
				answer(200, "text/event-stream", overflowSSE),
			},
			"messages native": {
				messagesPath,
				`{"model":"claude-sonnet-5.6","max_tokens":8,"messages":[{"role":"user","content":"hi"}],"stream":true}`,
				answer(200, "text/event-stream", "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m\"}}\n\nevent: ping\ndata: {\"type\":\"ping\"}\n\n"+overflowSSE),
				nil,
			},
			"messages translated": {
				messagesPath,
				`{"model":"claude-sonnet-5.6","max_tokens":8,"messages":[{"role":"user","content":"hi"}],"stream":true}`,
				noAPI,
				answer(200, "text/event-stream", overflowSSE),
			},
		}
		aliases := map[string]string{"openai/gpt-5.5": "qwen", "claude-*": "qwen"}
		for name, tc := range cases {
			t.Run(name, func(t *testing.T) {
				var cloudCalls atomic.Int64
				answers := map[string]func(http.ResponseWriter){tc.path: tc.native}
				if tc.chat != nil {
					answers[chatCompletionsPath] = tc.chat
				}
				server := &apiServer{answers: answers}
				proxy := newProxyWithHandlers(t, config.Config{BurstOnError: true, Aliases: aliases}, allEndpoints{server}, jsonHandler(200, cloudOK, &cloudCalls))
				resp, body := postJSON(t, proxy, tc.path, tc.body, "")
				if resp.StatusCode != http.StatusOK || cloudCalls.Load() != 1 || route(resp) != "trustedrouter/burst-context" {
					t.Fatalf("status=%d route=%s cloud=%d body=%.300s", resp.StatusCode, route(resp), cloudCalls.Load(), body)
				}
			})
		}
	})

	t.Run("non-overflow opening stream error bursts as 502 error and fails over to next local server", func(t *testing.T) {
		var cloudCalls atomic.Int64
		server := &apiServer{answers: map[string]func(http.ResponseWriter){
			chatCompletionsPath: answer(200, "text/event-stream", nonOverflowSSE),
		}}
		proxy := newProxyWithHandlers(t, config.Config{BurstOnError: true, Aliases: map[string]string{"openai/gpt-5.5": "qwen"}}, allEndpoints{server}, jsonHandler(200, cloudOK, &cloudCalls))
		resp, body := postJSON(t, proxy, chatCompletionsPath, `{"model":"openai/gpt-5.5","messages":[],"stream":true}`, "")
		if resp.StatusCode != http.StatusOK || cloudCalls.Load() != 1 || route(resp) != "trustedrouter/burst-error" {
			t.Fatalf("status=%d route=%s cloud=%d body=%s", resp.StatusCode, route(resp), cloudCalls.Load(), body)
		}

		// Without cloud, a second local server takes the request.
		failing := &apiServer{answers: map[string]func(http.ResponseWriter){
			responsesPath: answer(200, "text/event-stream", "event: response.failed\ndata: {\"type\":\"response.failed\",\"response\":{\"error\":{\"message\":\"backend died\"}}}\n\n"),
		}}
		healthy := &apiServer{answers: map[string]func(http.ResponseWriter){
			responsesPath: answer(200, "text/event-stream", "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"ok\"}\n\n"),
		}}
		localOnly := newProxyWithHandlers(t, config.Config{LocalURL: "http://a,http://b"}, allEndpoints{failing}, nil)
		pool := withPool(t, localOnly, 2, handlerTransport{handler: allEndpoints{failing}}, handlerTransport{handler: allEndpoints{healthy}})
		pool.setModels(0, "q")
		pool.setModels(1, "q")
		resp, body = postJSON(t, localOnly, responsesPath, `{"model":"q","input":"hi","stream":true}`, "")
		if resp.StatusCode != http.StatusOK || !strings.Contains(string(body), `"delta":"ok"`) {
			t.Fatalf("second local server did not take over: status=%d body=%s", resp.StatusCode, body)
		}
	})

	t.Run("when nothing else can take the request each API gets an HTTP error in its own format", func(t *testing.T) {
		cases := []struct {
			name       string
			path, body string
			native     func(http.ResponseWriter)
			chat       func(http.ResponseWriter)
			wantStatus int
			wantSub    string
		}{
			{
				name:       "responses translated context overflow",
				path:       responsesPath,
				body:       `{"model":"q","input":"hi","stream":true}`,
				native:     noAPI,
				chat:       answer(200, "text/event-stream", overflowSSE),
				wantStatus: http.StatusBadRequest,
				wantSub:    `"code":"context_length_exceeded"`,
			},
			{
				name:       "responses native non-overflow error",
				path:       responsesPath,
				body:       `{"model":"q","input":"hi","stream":true}`,
				native:     answer(200, "text/event-stream", nonOverflowSSE),
				wantStatus: http.StatusBadGateway,
				wantSub:    `"model runner crashed"`,
			},
			{
				name:       "chat context overflow",
				path:       chatCompletionsPath,
				body:       `{"model":"q","messages":[],"stream":true}`,
				native:     answer(200, "text/event-stream", overflowSSE),
				wantStatus: http.StatusBadRequest,
				wantSub:    `"code":"context_length_exceeded"`,
			},
			{
				name:       "messages translated context overflow uses Anthropic error shape",
				path:       messagesPath,
				body:       `{"model":"local/q","max_tokens":8,"messages":[{"role":"user","content":"hi"}],"stream":true}`,
				native:     noAPI,
				chat:       answer(200, "text/event-stream", overflowSSE),
				wantStatus: http.StatusBadRequest,
				wantSub:    `"type":"error"`,
			},
			{
				name:       "messages native non-overflow error uses Anthropic error shape",
				path:       messagesPath,
				body:       `{"model":"local/q","max_tokens":8,"messages":[{"role":"user","content":"hi"}],"stream":true}`,
				native:     answer(200, "text/event-stream", nonOverflowSSE),
				wantStatus: http.StatusBadGateway,
				wantSub:    `"type":"error"`,
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				answers := map[string]func(http.ResponseWriter){tc.path: tc.native}
				if tc.chat != nil {
					answers[chatCompletionsPath] = tc.chat
				}
				server := &apiServer{answers: answers}
				proxy := newProxyWithHandlers(t, config.Config{}, allEndpoints{server}, nil)
				resp, body := postJSON(t, proxy, tc.path, tc.body, "")
				if resp.StatusCode != tc.wantStatus || !isJSONResponse(resp.Header) || !strings.Contains(string(body), tc.wantSub) {
					t.Fatalf("status=%d ct=%q body=%s (want status=%d containing %s)", resp.StatusCode, resp.Header.Get("Content-Type"), body, tc.wantStatus, tc.wantSub)
				}
			})
		}
	})

	t.Run("stops holding back when nothing meaningful comes for too long", func(t *testing.T) {
		bigComment := ":" + strings.Repeat("x", maxStreamSniffBytes+256) + "\n\n"
		sse := bigComment + overflowSSE
		var cloudCalls atomic.Int64
		server := &apiServer{answers: map[string]func(http.ResponseWriter){
			chatCompletionsPath: answer(200, "text/event-stream", sse),
		}}
		proxy := newProxyWithHandlers(t, config.Config{BurstOnError: true, Aliases: map[string]string{"openai/gpt-5.5": "q"}}, allEndpoints{server}, jsonHandler(200, cloudOK, &cloudCalls))
		resp, body := postJSON(t, proxy, chatCompletionsPath, `{"model":"openai/gpt-5.5","messages":[],"stream":true}`, "")
		if resp.StatusCode != http.StatusOK || cloudCalls.Load() != 0 || string(body) != sse {
			t.Fatalf("status=%d cloud=%d len(body)=%d want=%d", resp.StatusCode, cloudCalls.Load(), len(body), len(sse))
		}
	})
}

type silentAfterReader struct {
	io.Reader
	done <-chan struct{}
}

func (b silentAfterReader) Read(p []byte) (int, error) {
	if n, _ := b.Reader.Read(p); n > 0 {
		return n, nil
	}
	<-b.done
	return 0, context.Canceled
}

func (silentAfterReader) Close() error { return nil }

func TestSlowAfterWaitsForFirstMeaningfulEvent(t *testing.T) {
	const (
		responsesCreated = "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"r\"}}\n\nevent: response.in_progress\ndata: {\"type\":\"response.in_progress\",\"response\":{\"id\":\"r\"}}\n\n"
		messagesStart    = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m\"}}\n\nevent: ping\ndata: {\"type\":\"ping\"}\n\n"
		chatRoleOnly     = ": keepalive\n\ndata: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n"
		cloudOK          = `{"id":"r","object":"response","status":"completed","model":"openai/gpt-5.5","output":[]}`
	)

	cases := map[string]struct {
		path, body string
		first      string
		translated bool
	}{
		"responses silent":        {responsesPath, `{"model":"openai/gpt-5.5","stream":true,"input":"hi"}`, "", false},
		"responses created first": {responsesPath, `{"model":"openai/gpt-5.5","stream":true,"input":"hi"}`, responsesCreated, false},
		"messages start first":    {messagesPath, `{"model":"claude-sonnet-5.6","max_tokens":8,"stream":true,"messages":[{"role":"user","content":"hi"}]}`, messagesStart, false},
		"chat role-only first":    {chatCompletionsPath, `{"model":"openai/gpt-5.5","stream":true,"messages":[]}`, chatRoleOnly, false},
		"responses translated":    {responsesPath, `{"model":"openai/gpt-5.5","stream":true,"input":"hi"}`, chatRoleOnly, true},
	}

	aliases := map[string]string{"openai/gpt-5.5": "q", "claude-*": "q"}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				var cloudCalls atomic.Int64
				local := roundTripFunc(func(r *http.Request) (*http.Response, error) {
					if tc.translated && r.URL.Path == responsesPath {
						return &http.Response{
							StatusCode: http.StatusNotFound,
							Header:     http.Header{"Content-Type": {"text/plain"}},
							Body:       io.NopCloser(strings.NewReader("404 page not found")),
							Request:    r,
						}, nil
					}
					return &http.Response{
						StatusCode:    http.StatusOK,
						Header:        http.Header{"Content-Type": {"text/event-stream"}},
						Body:          silentAfterReader{strings.NewReader(tc.first), r.Context().Done()},
						ContentLength: -1,
						Request:       r,
					}, nil
				})
				proxy := newProxyWithTransports(t, config.Config{
					TRAPIKey:       "k",
					LocalURL:       "http://local.test",
					BurstOnError:   true,
					LocalSlowAfter: 20 * time.Second,
					Aliases:        aliases,
				}, local, handlerTransport{handler: jsonHandler(200, cloudOK, &cloudCalls)})
				ctx, cancel := context.WithTimeout(context.Background(), time.Hour)
				defer cancel()
				w := httptest.NewRecorder()
				proxy.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "http://allrouter.test"+tc.path, strings.NewReader(tc.body)).WithContext(ctx))
				if cloudCalls.Load() != 1 || route(w.Result()) != "trustedrouter/burst-slow" {
					t.Fatalf("did not burst slow stream: route=%s cloud=%d", route(w.Result()), cloudCalls.Load())
				}
			})
		})
	}

	t.Run("meaningful event after preamble within deadline stays local with all events intact", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			var cloudCalls atomic.Int64
			full := responsesCreated + "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"hello\"}\n\n"
			local := roundTripFunc(func(r *http.Request) (*http.Response, error) {
				return &http.Response{
					StatusCode:    http.StatusOK,
					Header:        http.Header{"Content-Type": {"text/event-stream"}},
					Body:          io.NopCloser(strings.NewReader(full)),
					ContentLength: -1,
					Request:       r,
				}, nil
			})
			proxy := newProxyWithTransports(t, config.Config{
				TRAPIKey:       "k",
				LocalURL:       "http://local.test",
				BurstOnError:   true,
				LocalSlowAfter: 20 * time.Second,
				Aliases:        aliases,
			}, local, handlerTransport{handler: jsonHandler(200, cloudOK, &cloudCalls)})
			w := httptest.NewRecorder()
			proxy.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "http://allrouter.test"+responsesPath, strings.NewReader(`{"model":"openai/gpt-5.5","stream":true,"input":"hi"}`)))
			if cloudCalls.Load() != 0 || route(w.Result()) != "local/policy" || w.Body.String() != full {
				t.Fatalf("route=%s cloud=%d body=%q", route(w.Result()), cloudCalls.Load(), w.Body.String())
			}
		})
	})
}

func TestEmptyOpeningSSEEventsHeldBackForFailover(t *testing.T) {
	t.Parallel()

	const (
		messagesEmptyStart = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"model\":\"q\",\"usage\":{\"input_tokens\":1}}}\n\n" +
			"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n"
		responsesEmptyAdded = "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"status\":\"in_progress\"}}\n\n" +
			"event: response.in_progress\ndata: {\"type\":\"response.in_progress\",\"response\":{\"id\":\"r1\",\"status\":\"in_progress\"}}\n\n" +
			"event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"msg_1\",\"type\":\"message\",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}}\n\n"
	)

	t.Run("error after empty opening event fails over to second local server", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name    string
			path    string
			reqBody string
			sse     string
			okBody  string
		}{
			{
				name:    "messages empty content_block_start then error",
				path:    messagesPath,
				reqBody: `{"model":"local/q","max_tokens":8,"stream":true,"messages":[{"role":"user","content":"hi"}]}`,
				sse:     messagesEmptyStart + "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"backend crashed\"}}\n\n",
				okBody:  okMessage,
			},
			{
				name:    "responses empty output_item.added then response.failed",
				path:    responsesPath,
				reqBody: `{"model":"local/q","stream":true,"input":"hi"}`,
				sse:     responsesEmptyAdded + "event: response.failed\ndata: {\"type\":\"response.failed\",\"response\":{\"error\":{\"message\":\"backend crashed\"}}}\n\n",
				okBody:  `{"id":"r2","object":"response","status":"completed","output":[]}`,
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				var secondHits atomic.Int64
				first := allEndpoints{http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					_, _ = io.Copy(io.Discard, r.Body)
					w.Header().Set("Content-Type", "text/event-stream")
					_, _ = io.WriteString(w, tc.sse)
				})}
				second := allEndpoints{jsonHandler(200, tc.okBody, &secondHits)}
				p := newProxyWithHandlers(t, config.Config{BurstOnError: true, LocalURL: "http://a,http://b"}, first, nil)
				pool := withPool(t, p, 1, handlerTransport{handler: first}, handlerTransport{handler: second})
				pool.setModels(0, "q")
				pool.setModels(1, "q")

				resp, body := postJSON(t, p, tc.path, tc.reqBody, "")
				if resp.StatusCode != http.StatusOK || secondHits.Load() != 1 {
					t.Fatalf("status=%d secondHits=%d body=%s", resp.StatusCode, secondHits.Load(), body)
				}
			})
		}
	})

	t.Run("normal content after empty opening events stays local with all events intact", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name    string
			path    string
			reqBody string
			sse     string
		}{
			{
				name:    "messages",
				path:    messagesPath,
				reqBody: `{"model":"local/q","max_tokens":8,"stream":true,"messages":[{"role":"user","content":"hi"}]}`,
				sse:     messagesEmptyStart + "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}\n\n",
			},
			{
				name:    "responses",
				path:    responsesPath,
				reqBody: `{"model":"local/q","stream":true,"input":"hi"}`,
				sse:     responsesEmptyAdded + "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"hello\"}\n\n",
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				local := allEndpoints{http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					_, _ = io.Copy(io.Discard, r.Body)
					w.Header().Set("Content-Type", "text/event-stream")
					_, _ = io.WriteString(w, tc.sse)
				})}
				p := newProxyWithHandlers(t, config.Config{BurstOnError: true}, local, nil)
				resp, body := postJSON(t, p, tc.path, tc.reqBody, "")
				if resp.StatusCode != http.StatusOK || string(body) != tc.sse {
					t.Fatalf("status=%d body=%q, want %q", resp.StatusCode, body, tc.sse)
				}
			})
		}
	})

	t.Run("non-empty content_block_start and output_item.added are treated as content", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name  string
			block string
		}{
			{"text with content", "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"hi\"}}\n\n"},
			{"tool_use block", "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t1\",\"name\":\"read\",\"input\":{}}}\n\n"},
			{"message with content", "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"hi\"}]}}\n\n"},
			{"function_call item", "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"read\",\"arguments\":\"\"}}\n\n"},
			{"content_part with text", "event: response.content_part.added\ndata: {\"type\":\"response.content_part.added\",\"output_index\":0,\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"hi\"}}\n\n"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				if verdict, _, _ := classifySSEEvent([]byte(tc.block)); verdict != sseContent {
					t.Fatalf("verdict = %v, want sseContent", verdict)
				}
			})
		}
	})
}

func TestEmptyStreamFailsOverAndFinishedEmptyPasses(t *testing.T) {
	t.Parallel()

	const (
		chatOpeningOnly = "data: {\"id\":\"c1\",\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n" +
			"data: {\"id\":\"c1\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":0}}\n\n"
		messagesOpeningOnly = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"model\":\"q\",\"usage\":{\"input_tokens\":1}}}\n\n" +
			"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n"
		responsesOpeningOnly = "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"status\":\"in_progress\"}}\n\n" +
			"event: response.in_progress\ndata: {\"type\":\"response.in_progress\",\"response\":{\"id\":\"r1\",\"status\":\"in_progress\"}}\n\n" +
			"event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"msg_1\",\"type\":\"message\",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}}\n\n" +
			"event: response.content_part.added\ndata: {\"type\":\"response.content_part.added\",\"output_index\":0,\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\"}}\n\n"
		okResp = `{"id":"r2","object":"response","status":"completed","output":[]}`
	)

	t.Run("error after empty content_part.added or empty choices fails over", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name    string
			path    string
			reqBody string
			sse     string
			okBody  string
		}{
			{
				name:    "responses empty content_part.added then response.failed",
				path:    responsesPath,
				reqBody: `{"model":"local/q","stream":true,"input":"hi"}`,
				sse:     responsesOpeningOnly + "event: response.failed\ndata: {\"type\":\"response.failed\",\"response\":{\"error\":{\"message\":\"boom\"}}}\n\n",
				okBody:  okResp,
			},
			{
				name:    "chat empty choices then error",
				path:    chatCompletionsPath,
				reqBody: `{"model":"local/q","stream":true,"messages":[{"role":"user","content":"hi"}]}`,
				sse:     chatOpeningOnly + "data: {\"error\":{\"message\":\"boom\"}}\n\n",
				okBody:  okChat,
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				var secondHits atomic.Int64
				first := allEndpoints{answerHandler(200, "text/event-stream", tc.sse)}
				second := allEndpoints{jsonHandler(200, tc.okBody, &secondHits)}
				p := newProxyWithHandlers(t, config.Config{BurstOnError: true, LocalURL: "http://a,http://b"}, first, nil)
				pool := withPool(t, p, 1, handlerTransport{handler: first}, handlerTransport{handler: second})
				pool.setModels(0, "q")
				pool.setModels(1, "q")

				resp, body := postJSON(t, p, tc.path, tc.reqBody, "")
				if resp.StatusCode != http.StatusOK || secondHits.Load() != 1 {
					t.Fatalf("status=%d secondHits=%d body=%s", resp.StatusCode, secondHits.Load(), body)
				}
			})
		}
	})

	t.Run("stream ending without an answer turns into 502 and fails over", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name    string
			path    string
			reqBody string
			sse     string
			okBody  string
		}{
			{"chat DONE after opening events", chatCompletionsPath, `{"model":"q","stream":true,"messages":[]}`, chatOpeningOnly + "data: [DONE]\n\n", okChat},
			{"chat EOF after opening events", chatCompletionsPath, `{"model":"q","stream":true,"messages":[]}`, chatOpeningOnly, okChat},
			{"chat completely empty EOF", chatCompletionsPath, `{"model":"q","stream":true,"messages":[]}`, "", okChat},
			{"messages EOF after opening events", messagesPath, `{"model":"q","max_tokens":8,"stream":true,"messages":[{"role":"user","content":"hi"}]}`, messagesOpeningOnly, okMessage},
			{"responses EOF after content_part.added", responsesPath, `{"model":"q","stream":true,"input":"hi"}`, responsesOpeningOnly, okResp},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				// Without another server, returns 502 with the expected message.
				single := allEndpoints{answerHandler(200, "text/event-stream", tc.sse)}
				pSingle := newProxyWithHandlers(t, config.Config{}, single, nil)
				resp, body := postJSON(t, pSingle, tc.path, tc.reqBody, "")
				if resp.StatusCode != http.StatusBadGateway || !strings.Contains(string(body), "the stream ended without an answer") {
					t.Fatalf("single: status=%d body=%s", resp.StatusCode, body)
				}

				// With a second local server, fails over cleanly.
				var secondHits atomic.Int64
				second := allEndpoints{jsonHandler(200, tc.okBody, &secondHits)}
				pFailover := newProxyWithHandlers(t, config.Config{BurstOnError: true, LocalURL: "http://a,http://b"}, single, nil)
				pool := withPool(t, pFailover, 1, handlerTransport{handler: single}, handlerTransport{handler: second})
				pool.setModels(0, "q")
				pool.setModels(1, "q")
				resp, body = postJSON(t, pFailover, tc.path, tc.reqBody, "")
				if resp.StatusCode != http.StatusOK || secondHits.Load() != 1 {
					t.Fatalf("failover: status=%d secondHits=%d body=%s", resp.StatusCode, secondHits.Load(), body)
				}
			})
		}
	})

	t.Run("empty but finished streams still pass", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name    string
			path    string
			reqBody string
			sse     string
		}{
			{
				name:    "chat finish_reason stop",
				path:    chatCompletionsPath,
				reqBody: `{"model":"local/q","stream":true,"messages":[]}`,
				sse:     chatOpeningOnly + "data: {\"id\":\"c1\",\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
			},
			{
				name:    "messages message_delta and message_stop",
				path:    messagesPath,
				reqBody: `{"model":"local/q","max_tokens":8,"stream":true,"messages":[{"role":"user","content":"hi"}]}`,
				sse:     messagesOpeningOnly + "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
			},
			{
				name:    "messages message_stop only",
				path:    messagesPath,
				reqBody: `{"model":"local/q","max_tokens":8,"stream":true,"messages":[{"role":"user","content":"hi"}]}`,
				sse:     messagesOpeningOnly + "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
			},
			{
				name:    "responses response.completed",
				path:    responsesPath,
				reqBody: `{"model":"local/q","stream":true,"input":"hi"}`,
				sse:     responsesOpeningOnly + "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"status\":\"completed\",\"output\":[]}}\n\n",
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				local := allEndpoints{answerHandler(200, "text/event-stream", tc.sse)}
				p := newProxyWithHandlers(t, config.Config{}, local, nil)
				resp, body := postJSON(t, p, tc.path, tc.reqBody, "")
				if resp.StatusCode != http.StatusOK || !strings.Contains(string(body), "data:") {
					t.Fatalf("status=%d body=%q", resp.StatusCode, body)
				}
			})
		}
	})
}

func TestModelNotFoundRequiresMissingPhraseWithoutCode(t *testing.T) {
	t.Parallel()

	t.Run("non-missing error mentioning model still translates and does not burst", func(t *testing.T) {
		t.Parallel()
		for _, status := range []int{http.StatusBadRequest, http.StatusNotFound} {
			for _, message := range []string{
				"model qwen does not support the Responses API",
				"The Responses API is not available for model qwen",
				"For model qwen, the Responses API is not available",
				"model: qwen does not support the Responses API",
				"The Responses API for model qwen is currently not available.",
				"The endpoint for qwen does not exist",
				"The Messages API for the requested model: 'qwen' is not available",
				`","type":"not_found_error","message":"The Responses API is not available for model qwen`,
			} {
				t.Run(http.StatusText(status)+" "+message, func(t *testing.T) {
					t.Parallel()
					var cloudCalls atomic.Int64
					server := &apiServer{answers: map[string]func(http.ResponseWriter){
						responsesPath:       answer(status, jsonType, `{"error":{"message":"`+message+`"}}`),
						chatCompletionsPath: answer(200, jsonType, okChat),
					}}
					p := newProxyWithHandlers(t, config.Config{
						TRAPIKey:           "tr-key",
						BurstOnError:       true,
						BurstFallbackModel: "openai/gpt-4o",
					}, allEndpoints{server}, jsonHandler(200, `{"id":"r","object":"response","output":[]}`, &cloudCalls))

					resp, body := postJSON(t, p, responsesPath, `{"model":"qwen","input":"hi"}`, "")
					if resp.StatusCode != http.StatusOK || route(resp) != "local/policy" || cloudCalls.Load() != 0 {
						t.Fatalf("status=%d route=%s cloud=%d body=%s", resp.StatusCode, route(resp), cloudCalls.Load(), body)
					}
					if got, want := server.paths(), "/responses /chat/completions"; got != want {
						t.Fatalf("paths = %q, want %q", got, want)
					}
				})
			}
		}

		// On chat completions, a 404/400 naming the model without saying it is
		// missing must stay local instead of bursting to the cloud.
		for _, status := range []int{http.StatusBadRequest, http.StatusNotFound} {
			var cloudCalls atomic.Int64
			local := answerHandler(status, jsonType, `{"error":{"message":"model openai/gpt-4o does not support this feature"}}`)
			p := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", BurstOnError: true}, local, jsonHandler(200, okChat, &cloudCalls))
			resp, body := postChat(t, p, `{"model":"openai/gpt-4o","messages":[]}`, "")
			if resp.StatusCode != status || cloudCalls.Load() != 0 {
				t.Fatalf("status=%d want %d cloud=%d body=%s", resp.StatusCode, status, cloudCalls.Load(), body)
			}
		}
	})

	t.Run("known missing-model texts and phrases burst without translating", func(t *testing.T) {
		t.Parallel()
		cases := []struct {
			name   string
			status int
			model  string
			body   string
		}{
			{"Ollama", http.StatusNotFound, "x", `{"error":{"message":"model \"x\" not found, try pulling it first"}}`},
			{"Ollama string error", http.StatusNotFound, "x", `{"error":"model \"x\" not found, try pulling it first"}`},
			{"vLLM", http.StatusNotFound, "x", `{"object":"error","message":"The model ` + "`x`" + ` does not exist.","type":"NotFoundError","code":404}`},
			{"LM Studio", http.StatusNotFound, "x", `{"error":{"message":"Model \"x\" not found"}}`},
			{"no such model", http.StatusBadRequest, "qwen", `{"error":{"message":"No Such Model: qwen"}}`},
			{"tag added", http.StatusNotFound, "x", `{"error":{"message":"model 'x:latest' not found"}}`},
			{"name last", http.StatusNotFound, "x", `{"error":{"message":"model not found: x"}}`},
			{"cannot be found", http.StatusNotFound, "x", `{"error":{"message":"Model x cannot be found."}}`},
			{"currently not", http.StatusNotFound, "x", `{"error":{"message":"Model 'x' is currently not available."}}`},
			{"not currently", http.StatusNotFound, "x", `{"error":{"message":"Model 'x' is not currently loaded."}}`},
			{"with a folder", http.StatusNotFound, "x", `{"error":{"message":"The model org/x does not exist"}}`},
			{"API error", http.StatusNotFound, "x", `{"error":{"message":"API error: model 'x' not found"}}`},
			{"endpoint error", http.StatusNotFound, "x", `{"error":{"message":"The chat endpoint says: x does not exist"}}`},
			{"unknown model", http.StatusBadRequest, "qwen", `{"error":{"message":"UNKNOWN MODEL qwen"}}`},
			{"not loaded", http.StatusBadRequest, "qwen", `{"error":{"message":"model qwen is not loaded"}}`},
			{"not available", http.StatusUnprocessableEntity, "qwen", `{"error":{"message":"model qwen is not available"}}`},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				var cloudCalls atomic.Int64
				server := &apiServer{answers: map[string]func(http.ResponseWriter){
					responsesPath:       answer(tc.status, jsonType, tc.body),
					chatCompletionsPath: answer(200, jsonType, okChat),
				}}
				p := newProxyWithHandlers(t, config.Config{
					TRAPIKey:           "tr-key",
					BurstOnError:       true,
					BurstFallbackModel: "openai/gpt-4o",
				}, allEndpoints{server}, jsonHandler(200, `{"id":"r","object":"response","output":[]}`, &cloudCalls))

				resp, body := postJSON(t, p, responsesPath, `{"model":"`+tc.model+`","input":"hi"}`, "")
				if resp.StatusCode != http.StatusOK || route(resp) != "trustedrouter/burst-error" || cloudCalls.Load() != 1 {
					t.Fatalf("status=%d route=%s cloud=%d body=%s", resp.StatusCode, route(resp), cloudCalls.Load(), body)
				}
				if got := server.paths(); got != "/responses" {
					t.Fatalf("paths = %q, want only \"/responses\" (must not translate missing model)", got)
				}
			})
		}
	})
}

func TestNewChecksTheAddressesOfTheCloud(t *testing.T) {
	t.Parallel()

	const bad, good = "https://me:samplepw/x@cloud.test/v1", "https://me:samplepw@cloud.test/v1"
	for _, tc := range []struct{ key, base, catalog, wantErr string }{
		{"", bad, good, "-tr-base-url"},
		{"", good, good, ""},
		{"", good, bad, "-tr-catalog-url"},
		{"k", good, bad, "-tr-catalog-url"},
		{"k", bad, good, "-tr-base-url"},
		{"k", " ", good, "-tr-base-url"},
		{"k", good, good, ""},
	} {
		s, err := New(config.Config{LocalMaxConcurrency: 1, TRAPIKey: tc.key, TRBaseURL: tc.base, TRCatalogURL: tc.catalog})
		if tc.wantErr != "" {
			if err == nil || !strings.HasPrefix(err.Error(), tc.wantErr) || strings.Contains(err.Error(), "samplepw") {
				t.Errorf("%+v: err = %v", tc, err)
			}
			continue
		}
		if err != nil {
			t.Fatalf("%+v: %v", tc, err)
		}
		t.Cleanup(s.Close)
		if got := s.catalogModelsURL(); got != "https://cloud.test/v1/models" {
			t.Errorf("%+v: catalog = %s", tc, got)
		}
		if s.cfg.TRBaseURL != "https://cloud.test/v1" {
			t.Errorf("%+v: base = %s", tc, s.cfg.TRBaseURL)
		}
	}
}

func TestMissingModelIsNotReadOutOfAnotherName(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		model, message string
		want           bool
	}{
		{"my-model", "The Responses API for model my-model is currently not available.", false},
		{"qwen:model", "The Responses API for model qwen:model is currently not available.", false},
		{"org/model", "The endpoint for org/model does not exist", false},
		{"model", "The endpoint for org/model does not exist", false},
		{"qwen", "The endpoint for /models/日本語/qwen does not exist", false},
		{"qwen", "The endpoint for:qwen is not available", false},
		{"qwen", "The endpoint for:org/qwen is not available", false},
		{"qwen", "[Model not found: qwen]", true},
		{"qwen", "(model qwen not found)", true},
		{"qwen", "Path /v1/model not found, asked for qwen", false},
		{"qwen", "Path /v1/日本語model not found, asked for qwen", false},
		{"qwen", "The Responses API for model 'org/qwen' is not available", false},
		{"my-model", "API error: model my-model not found", true},
		{"my-model", "The requested model does not exist: my-model", true},
		{"model", "The model org/model does not exist", true},
	} {
		body, _ := json.Marshal(map[string]any{"error": map[string]string{"message": tc.message}})
		if got := bodyMentionsModelNotFound(body, tc.model); got != tc.want {
			t.Errorf("%s: %q: missing = %v, want %v", tc.model, tc.message, got, tc.want)
		}
	}
}

func TestCloudErrorsHideTheUserOfAnAddress(t *testing.T) {
	t.Parallel()

	_, message := trustedRouterError(&url.Error{Op: "Get", URL: "https://samplepw@cloud.test/v1/models", Err: errors.New("offline")})
	if strings.Contains(message, "samplepw") || !strings.Contains(message, "cloud.test") {
		t.Fatalf("message = %q", message)
	}
}

func TestOpeningEventsAreNotAnswers(t *testing.T) {
	t.Parallel()

	for data, want := range map[string]sseVerdict{
		`{"usage":{"prompt_tokens":1}}`:                                                                                      sseIgnore,
		`{"choices":null,"usage":{"prompt_tokens":1}}`:                                                                       sseIgnore,
		`{"type":"usage","usage":{"prompt_tokens":1}}`:                                                                       sseIgnore,
		`{"type":"message","content":[ ],"usage":{"input_tokens":1}}`:                                                        sseIgnore,
		`{"type":"message","content":"","usage":{"input_tokens":1}}`:                                                         sseIgnore,
		`{"type":"message","content":" ","usage":{"input_tokens":1}}`:                                                        sseContent,
		`{"type":"message","content":[{"type":"text","text":""}],"usage":{"input_tokens":1}}`:                                sseIgnore,
		`{"type":"message","content":[{"type":"text","text":""},{"type":"tool_use","name":"x"}],"usage":{"input_tokens":1}}`: sseContent,
		`{"type":"message","content":[{"type":"text","text":""}],"stop_reason":"end_turn","usage":{"input_tokens":1}}`:       sseContent,
		`{"type":"message","content":[],"stop_reason":null,"usage":{"input_tokens":1}}`:                                      sseIgnore,
		`{"type":"message","content":null,"usage":{"input_tokens":1}}`:                                                       sseIgnore,
		`{"type":"message","content":"hello","usage":{"input_tokens":1}}`:                                                    sseContent,
		`{"type":"message","content":[{"type":"text","text":"hello"}],"usage":{"input_tokens":1}}`:                           sseContent,
		`{"type":"message","usage":{"prompt_tokens":1}}`:                                                                     sseIgnore,
		`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}`:                            sseContent,
		`{"choices":[],"usage":{"prompt_tokens":1}}`:                                                                         sseIgnore,
		`{"type":"response.content_part.added","part":{"type":"refusal","refusal":""}}`:                                      sseIgnore,
		`{"type":"response.output_item.added","item":{"type":"reasoning","summary":[],"status":"in_progress"}}`:              sseIgnore,
		`{"type":"response.output_item.added","item":{"type":"message","content":[{"type":"output_text","text":""}]}}`:       sseIgnore,
		`{"type":"response.output_item.added","item":{"type":"reasoning","summary":[{"type":"summary_text","text":""}]}}`:    sseIgnore,
		`{"type":"response.reasoning_summary_part.added","part":{"type":"summary_text","text":""}}`:                          sseIgnore,
		`{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}`:                         sseIgnore,
		`{"choices":[{"delta":{},"finish_reason":"stop"}]}`:                                                                  sseContent,
		`{"type":"response.content_part.added","part":{"type":"refusal","refusal":"no"}}`:                                    sseContent,
		`{"type":"response.output_item.added","item":{"type":"reasoning","summary":[{"text":"so"}]}}`:                        sseContent,
		`{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"so"}}`:                       sseContent,
		`{"type":"response.completed","response":{"output":[]}}`:                                                             sseContent,
		`{"type":"message_stop"}`: sseContent,
	} {
		for _, event := range []string{"data: " + data + "\n\n", "event: message\ndata: " + data + "\n\n"} {
			if got, _, _ := classifySSEEvent([]byte(event)); got != want {
				t.Errorf("%s: verdict = %v, want %v", event, got, want)
			}
		}
	}
}
