package proxy

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/Lore-Hex/AllRouter/internal/config"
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
	resp := translateStream(&http.Response{Header: http.Header{}, Body: source}, func(r io.Reader, w io.Writer) error {
		_, err := io.Copy(w, r)
		return err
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
	proxy, err := New(config.Config{Listen: config.DefaultListen, LocalURL: server.URL, LocalMaxConcurrency: 1, Cloud: config.CloudAuto})
	if err != nil {
		t.Fatal(err)
	}
	defer proxy.Close()
	resp, body := postJSON(t, proxy, responsesPath, `{"model":"m","stream":true,"input":"hi"}`, "")
	if resp.StatusCode != 200 || !strings.Contains(string(body), "event: response.completed") {
		t.Fatalf("status=%d body=%s", resp.StatusCode, body)
	}
}
