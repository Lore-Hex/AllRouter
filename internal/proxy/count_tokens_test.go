package proxy

import (
	"encoding/json"
	"io"
	"net/http"
	"os"
	"strings"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/Lore-Hex/AllRouter/internal/config"
)

func TestCountTokensLocalNativeDoesNotTakeSlotOrCountSavings(t *testing.T) {
	var seenModel string
	local := &apiServer{answers: map[string]func(http.ResponseWriter){
		countTokensPath: answer(200, jsonType, `{"input_tokens":321}`),
	}}
	// Wrap apiServer to check sanitized model rewrite too.
	handler := allEndpoints{http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == countTokensPath {
			body, _ := io.ReadAll(r.Body)
			var req struct {
				Model string `json:"model"`
			}
			_ = json.Unmarshal(body, &req)
			seenModel = req.Model
			answer(200, jsonType, `{"input_tokens":321}`)(w)
			return
		}
		local.ServeHTTP(w, r)
	})}
	var trHits atomic.Int64
	proxy := newProxyWithHandlers(t, config.Config{
		TRAPIKey:            "tr-key",
		LocalMaxConcurrency: 1,
		Aliases:             map[string]string{"claude-*": "qwen3"},
	}, handler, jsonHandler(200, `{"input_tokens":999}`, &trHits))

	// Occupy the single local slot so any slot acquisition would block or 429.
	proxy.pool.backends[0].inFlight = 1

	resp, body := postJSON(t, proxy, countTokensPath, `{"model":"claude-sonnet-5-6","messages":[{"role":"user","content":"hello"}]}`, "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d body = %s", resp.StatusCode, body)
	}
	var got struct {
		InputTokens int64 `json:"input_tokens"`
	}
	if err := json.Unmarshal(body, &got); err != nil {
		t.Fatalf("invalid JSON: %s", body)
	}
	if got.InputTokens != 321 {
		t.Fatalf("input_tokens = %d, want 321", got.InputTokens)
	}
	if seenModel != "qwen3" {
		t.Fatalf("local saw model = %q, want qwen3", seenModel)
	}
	if trHits.Load() != 0 {
		t.Fatalf("cloud hits = %d, want 0", trHits.Load())
	}
	if proxy.pool.backends[0].inFlight != 1 {
		t.Fatalf("inFlight changed to %d", proxy.pool.backends[0].inFlight)
	}
	if proxy.stats.routes.local.Value() != 0 || proxy.stats.routes.tr.Value() != 0 {
		t.Fatalf("count_tokens must not count in route/savings stats: %+v", proxy.stats.snapshot())
	}
	if proxy.savings.HasHistory() {
		t.Fatal("count_tokens must not record savings history")
	}
}

func TestCountTokensLocalMissingIsRememberedAndFallsBackToEstimate(t *testing.T) {
	for name, missing := range map[string]func(http.ResponseWriter){
		"404":       answer(404, "text/plain", "not found"),
		"405":       answer(405, "text/plain", "method not allowed"),
		"501":       answer(501, jsonType, `{"error":"not implemented"}`),
		"LM Studio": answer(200, jsonType, `{"error":"Unexpected endpoint or method. (POST /v1/messages/count_tokens)"}`),
	} {
		t.Run(name, func(t *testing.T) {
			server := &apiServer{answers: map[string]func(http.ResponseWriter){
				countTokensPath: missing,
			}}
			proxy := newProxyWithHandlers(t, config.Config{}, allEndpoints{server}, nil)

			reqBody := `{"model":"local/m","messages":[{"role":"user","content":"1234567"}]}`
			for range 2 {
				resp, body := postJSON(t, proxy, countTokensPath, reqBody, "")
				if resp.StatusCode != http.StatusOK {
					t.Fatalf("status = %d body = %s", resp.StatusCode, body)
				}
				var got struct {
					InputTokens int64 `json:"input_tokens"`
				}
				if err := json.Unmarshal(body, &got); err != nil {
					t.Fatal(err)
				}
				// 7 ASCII bytes -> ceil(7/3.5)=2, +4 per message = 6.
				if got.InputTokens != 6 {
					t.Fatalf("input_tokens = %d, want 6", got.InputTokens)
				}
			}
			if server.paths() != "/messages/count_tokens" {
				t.Fatalf("asked %q, want a single probe before remembering missing", server.paths())
			}

			// After nativeRecheck, an upgraded server is used.
			proxy.pool.backends[0].missing.Store(endpointCountTokens, time.Now().Add(-nativeRecheck))
			server.answers[countTokensPath] = answer(200, jsonType, `{"input_tokens":77}`)
			resp, body := postJSON(t, proxy, countTokensPath, reqBody, "")
			if resp.StatusCode != http.StatusOK || !strings.Contains(string(body), `"input_tokens":77`) {
				t.Fatalf("upgraded server not used: status=%d body=%s", resp.StatusCode, body)
			}
		})
	}
}

func TestCountTokensAliasedModelNotFoundDoesNotMarkEndpointMissing(t *testing.T) {
	server := &apiServer{answers: map[string]func(http.ResponseWriter){
		countTokensPath: answer(404, jsonType, `{"error":{"message":"model 'qwen3-coder' not found"}}`),
	}}
	proxy := newProxyWithHandlers(t, config.Config{
		Aliases: map[string]string{"claude-*": "qwen3-coder"},
	}, allEndpoints{server}, nil)

	reqBody := `{"model":"claude-sonnet-5-6","messages":[{"role":"user","content":"1234567"}]}`
	resp, body := postJSON(t, proxy, countTokensPath, reqBody, "")
	if resp.StatusCode != http.StatusOK || !strings.Contains(string(body), `"input_tokens":6`) {
		t.Fatalf("first call status=%d body=%s", resp.StatusCode, body)
	}
	if !proxy.pool.backends[0].speaks(endpointCountTokens) {
		t.Fatal("aliased model-not-found 404 mistakenly marked count_tokens endpoint missing")
	}

	// Once the local model is available, count_tokens asks the server again.
	server.answers[countTokensPath] = answer(200, jsonType, `{"input_tokens":456}`)
	resp, body = postJSON(t, proxy, countTokensPath, reqBody, "")
	if resp.StatusCode != http.StatusOK || !strings.Contains(string(body), `"input_tokens":456`) {
		t.Fatalf("second call status=%d body=%s", resp.StatusCode, body)
	}
	if server.paths() != "/messages/count_tokens /messages/count_tokens" {
		t.Fatalf("asked %q, want both requests to reach count_tokens", server.paths())
	}

	// LM Studio's error.code == "model_not_found" without naming the model also
	// must not mark count_tokens missing.
	server.answers[countTokensPath] = answer(404, jsonType, `{"error":{"message":"No models loaded.","code":"model_not_found"}}`)
	resp, body = postJSON(t, proxy, countTokensPath, reqBody, "")
	if resp.StatusCode != http.StatusOK || !proxy.pool.backends[0].speaks(endpointCountTokens) {
		t.Fatalf("model_not_found code marked endpoint missing: status=%d speaks=%v body=%s", resp.StatusCode, proxy.pool.backends[0].speaks(endpointCountTokens), body)
	}
}

func TestCountTokensConnectFailureOpensBreakerButTimeoutDoesNot(t *testing.T) {
	t.Run("switched-off server is skipped after first connection error", func(t *testing.T) {
		p := newProxyWithHandlers(t, config.Config{}, jsonHandler(200, okChat, nil), nil)
		dead := &refusingTransport{}
		pool := withPool(t, p, 4, handlerTransport{handler: http.NotFoundHandler()}, dead)
		now := time.Unix(1_000, 0)
		pool.now = func() time.Time { return now }
		pool.setModels(0, "m")
		pool.backends[1].modelsAt = now // its model list could not be read
		for range 5 {
			resp, body := postJSON(t, p, countTokensPath, `{"model":"m","messages":[{"role":"user","content":"hi"}]}`, "")
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("status=%d body=%s", resp.StatusCode, body)
			}
		}
		if got := dead.dials.Load(); got != 1 {
			t.Fatalf("5 count_tokens calls dialed the switched-off server %d times, want 1", got)
		}
	})

	t.Run("short timeout does not open breaker", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			var calls atomic.Int64
			slow := roundTripFunc(func(r *http.Request) (*http.Response, error) {
				calls.Add(1)
				<-r.Context().Done()
				return nil, r.Context().Err()
			})
			p := newProxyWithTransports(t, config.Config{LocalURL: "http://local.test"}, slow, nil)
			for range 2 {
				resp, body := postJSON(t, p, countTokensPath, `{"model":"m","messages":[{"role":"user","content":"hi"}]}`, "")
				if resp.StatusCode != http.StatusOK {
					t.Fatalf("status=%d body=%s", resp.StatusCode, body)
				}
			}
			if calls.Load() != 2 {
				t.Fatalf("calls = %d, want 2 (timeout must not open breaker)", calls.Load())
			}
			if !p.pool.snapshot()[0].Reachable {
				t.Fatal("timeout marked reachable server as failed")
			}
		})
	})
}

func TestCountTokensCloudRouteEstimatesWithoutCallingCloud(t *testing.T) {
	var trHits atomic.Int64
	tr := jsonHandler(200, `{"input_tokens":999}`, &trHits)
	local := allEndpoints{jsonHandler(200, `{"input_tokens":888}`, nil)}
	proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, local, tr)

	fixture, err := os.ReadFile("../anthropic/testdata/claude-code.json")
	if err != nil {
		t.Fatal(err)
	}
	resp, body := postJSON(t, proxy, countTokensPath, string(fixture), "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d body = %s", resp.StatusCode, body)
	}
	if trHits.Load() != 0 {
		t.Fatalf("cloud hits = %d, want 0 (TrustedRouter has no count_tokens)", trHits.Load())
	}
	var got struct {
		InputTokens int64 `json:"input_tokens"`
	}
	if err := json.Unmarshal(body, &got); err != nil {
		t.Fatal(err)
	}
	if got.InputTokens <= 100 {
		t.Fatalf("input_tokens = %d, expected tool schemas + messages to produce a substantial count", got.InputTokens)
	}
}

func TestCountTokensNeverFailsWhenUpstreamsMissingOrErroring(t *testing.T) {
	t.Run("no cloud configured for cloud model", func(t *testing.T) {
		proxy := newProxyWithHandlers(t, config.Config{}, nil, nil)
		resp, body := postJSON(t, proxy, countTokensPath, `{"model":"claude-sonnet-5-6","messages":[{"role":"user","content":"hello world"}]}`, "")
		if resp.StatusCode != http.StatusOK || !strings.Contains(string(body), `"input_tokens":8`) {
			t.Fatalf("status=%d body=%s", resp.StatusCode, body)
		}
	})

	t.Run("local server returns 500 falls back to estimate", func(t *testing.T) {
		local := allEndpoints{jsonHandler(500, `{"error":"boom"}`, nil)}
		proxy := newProxyWithHandlers(t, config.Config{}, local, nil)
		resp, body := postJSON(t, proxy, countTokensPath, `{"model":"local/m","messages":[{"role":"user","content":"hello world"}]}`, "")
		if resp.StatusCode != http.StatusOK || !strings.Contains(string(body), `"input_tokens":8`) {
			t.Fatalf("status=%d body=%s", resp.StatusCode, body)
		}
	})

	t.Run("oversized local count_tokens body stops at limit and closes", func(t *testing.T) {
		streamBody := &neverEndingBody{fill: ' '}
		proxy := newProxyWithTransports(t, config.Config{LocalURL: "http://local.test"}, roundTripFunc(func(req *http.Request) (*http.Response, error) {
			return &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": {jsonType}}, Body: streamBody}, nil
		}), nil)
		resp, body := postJSON(t, proxy, countTokensPath, `{"model":"local/m","messages":[{"role":"user","content":"hello world"}]}`, "")
		if resp.StatusCode != http.StatusOK || !strings.Contains(string(body), `"input_tokens":8`) {
			t.Fatalf("status=%d body=%s", resp.StatusCode, body)
		}
		if !streamBody.closed.Load() {
			t.Fatal("count_tokens response body was not closed")
		}
		if got := streamBody.readBytes.Load(); got > max404SniffBytes {
			t.Fatalf("read %d bytes, exceeded limit %d", got, max404SniffBytes)
		}
	})
}

func TestEstimateAnthropicInputTokens(t *testing.T) {
	hugeBase64 := strings.Repeat("QUFB", 25000) // 100 KB of base64

	tests := []struct {
		name string
		body string
		want int64
	}{
		{
			name: "ASCII 1 per 3.5 bytes rounded up plus 4 per message",
			body: `{"model":"m","messages":[{"role":"user","content":"12345678"}]}`, // ceil(8/3.5)=3, +4 = 7
			want: 7,
		},
		{
			name: "non-ASCII 1 per 1.5 chars rounded up plus 4 per message",
			body: `{"model":"m","messages":[{"role":"user","content":"你好世界你好"}]}`, // 6 runes -> ceil(6/1.5)=4, +4 = 8
			want: 8,
		},
		{
			name: "system, tools, tool_use and tool_result text all counted",
			body: `{
				"model":"m",
				"system":"1234567",
				"tools":[{"name":"abc","description":"defg","input_schema":{"a":1}}],
				"messages":[
					{"role":"assistant","content":[{"type":"tool_use","id":"1","name":"abc","input":{"x":1}}]},
					{"role":"user","content":[{"type":"tool_result","tool_use_id":"1","content":"1234567"}]}
				]
			}`,
			// ASCII bytes: system "1234567"(7) + tool name "abc"(3) + desc "defg"(4) + schema `{"a":1}`(7)
			// + tool_use name "abc"(3) + input `{"x":1}`(7) + tool_result "1234567"(7) = 38 bytes
			// ceil(38/3.5)=11, + 2*4 = 19.
			want: 19,
		},
		{
			name: "image costs fixed 1600 and never counts base64 text",
			body: `{"model":"m","messages":[{"role":"user","content":[
				{"type":"image","source":{"type":"base64","media_type":"image/png","data":"` + hugeBase64 + `"}}
			]}]}`,
			want: 1604, // 0 text + 4 message + 1600 image
		},
		{
			name: "image inside tool_result costs fixed 1600 and never counts base64 text",
			body: `{"model":"m","messages":[{"role":"user","content":[
				{"type":"tool_result","tool_use_id":"1","content":[
					{"type":"text","text":"1234567"},
					{"type":"image","source":{"type":"base64","media_type":"image/png","data":"` + hugeBase64 + `"}}
				]}
			]}]}`,
			want: 1606, // ceil(7/3.5)=2 + 4 message + 1600 image
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := estimateAnthropicInputTokens([]byte(tt.body)); got != tt.want {
				t.Fatalf("estimateAnthropicInputTokens() = %d, want %d", got, tt.want)
			}
		})
	}
}
