package proxy

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"os"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/Lore-Hex/AllRouter/internal/config"
)

func TestClaudeCodeFixtureRoundTripNativeTranslatedAndCloud(t *testing.T) {
	fixture, err := os.ReadFile("../anthropic/testdata/claude-code.json")
	if err != nil {
		t.Fatal(err)
	}

	t.Run("cloud-bound body is sent byte for byte unchanged", func(t *testing.T) {
		var seenTR []byte
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/v1/models" {
				http.NotFound(w, r)
				return
			}
			seenTR, _ = io.ReadAll(r.Body)
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"model\":\"claude-sonnet-5-6\",\"usage\":{\"input_tokens\":10,\"output_tokens\":0}}}\n\n")
			_, _ = io.WriteString(w, "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n")
		})
		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			t.Fatal("local must not be called for unaliased cloud Claude model")
		})
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, local, tr)

		resp, body := postJSON(t, proxy, messagesPath, string(fixture), "")
		if resp.StatusCode != http.StatusOK || route(resp) != "trustedrouter/policy" {
			t.Fatalf("status=%d route=%s body=%s", resp.StatusCode, route(resp), body)
		}
		if !bytes.Equal(seenTR, fixture) {
			t.Fatalf("cloud body changed!\ngot len=%d want len=%d", len(seenTR), len(fixture))
		}
	})

	t.Run("native local path sanitizes and round-trips through real handler", func(t *testing.T) {
		var mu sync.Mutex
		var seenPath string
		var seenBody []byte
		local := allEndpoints{http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			mu.Lock()
			seenPath = r.URL.Path
			seenBody, _ = io.ReadAll(r.Body)
			mu.Unlock()
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m_native\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-sonnet-5-6\",\"content\":[],\"usage\":{\"input_tokens\":42,\"output_tokens\":0}}}\n\n")
			_, _ = io.WriteString(w, "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n")
			_, _ = io.WriteString(w, "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello native\"}}\n\n")
			_, _ = io.WriteString(w, "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n")
			_, _ = io.WriteString(w, "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":3}}\n\n")
			_, _ = io.WriteString(w, "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n")
		})}
		proxy := newProxyWithHandlers(t, config.Config{
			Aliases: map[string]string{"claude-*": "qwen3-coder"},
		}, local, nil)

		resp, body := postJSON(t, proxy, messagesPath, string(fixture), "")
		if resp.StatusCode != http.StatusOK || route(resp) != "local/policy" {
			t.Fatalf("status=%d route=%s body=%s", resp.StatusCode, route(resp), body)
		}
		if seenPath != messagesPath {
			t.Fatalf("local path = %q, want %q", seenPath, messagesPath)
		}
		for _, forbidden := range []string{"context_management", "output_config", "metadata", "cache_control", "defer_loading", "DeferredToolPlaceholder", "stream_options", `"adaptive"`, `"display"`} {
			if bytes.Contains(seenBody, []byte(forbidden)) {
				t.Fatalf("native local body contains %s:\n%s", forbidden, seenBody)
			}
		}
		var req struct {
			Model    string `json:"model"`
			System   []any  `json:"system"`
			Tools    []any  `json:"tools"`
			Thinking struct {
				Type         string `json:"type"`
				BudgetTokens int    `json:"budget_tokens"`
			} `json:"thinking"`
			Messages []struct {
				Role    string `json:"role"`
				Content []any  `json:"content"`
			} `json:"messages"`
		}
		if err := json.Unmarshal(seenBody, &req); err != nil {
			t.Fatal(err)
		}
		if req.Model != "qwen3-coder" || len(req.System) != 3 || len(req.Messages) != 1 || req.Messages[0].Role != "user" || len(req.Messages[0].Content) != 4 || len(req.Tools) != 11 {
			t.Fatalf("unexpected sanitized native req: model=%q sys=%d msgs=%+v tools=%d", req.Model, len(req.System), req.Messages, len(req.Tools))
		}
		if req.Thinking.Type != "enabled" || req.Thinking.BudgetTokens != 16000 {
			t.Fatalf("thinking = %+v, want enabled/16000", req.Thinking)
		}
		if !strings.Contains(string(body), "hello native") || !strings.Contains(string(body), "event: message_stop") {
			t.Fatalf("unexpected native SSE response:\n%s", body)
		}
	})

	t.Run("translated local path round-trips through real handler", func(t *testing.T) {
		var seenChatBody []byte
		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != chatCompletionsPath {
				http.NotFound(w, r)
				return
			}
			seenChatBody, _ = io.ReadAll(r.Body)
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"plan\"}}]}\n\n")
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"checking\"}}]}\n\n")
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"Read\",\"arguments\":\"{\\\"file_path\\\":\\\"a.go\\\"}\"}}]}}]}\n\n")
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"\",\"type\":\"function\",\"function\":{\"name\":\"Bash\",\"arguments\":{\"command\":\"ls\"}}}]},\"finish_reason\":\"tool_calls\"}]}\n\n")
			_, _ = io.WriteString(w, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":25,\"prompt_tokens_details\":{\"cached_tokens\":60}}}\n\n")
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
		})
		proxy := newProxyWithHandlers(t, config.Config{
			Aliases: map[string]string{"claude-*": "qwen3-coder"},
		}, local, nil)

		resp, body := postJSON(t, proxy, messagesPath, string(fixture), "")
		if resp.StatusCode != http.StatusOK || route(resp) != "local/policy" {
			t.Fatalf("status=%d route=%s body=%s", resp.StatusCode, route(resp), body)
		}
		var chatReq struct {
			Model           string `json:"model"`
			ReasoningEffort string `json:"reasoning_effort"`
			Messages        []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
			Tools []any `json:"tools"`
		}
		if err := json.Unmarshal(seenChatBody, &chatReq); err != nil {
			t.Fatalf("chat body JSON: %v\n%s", err, seenChatBody)
		}
		if chatReq.Model != "qwen3-coder" || chatReq.ReasoningEffort != "high" || len(chatReq.Tools) != 11 {
			t.Fatalf("chatReq = model:%q effort:%q tools:%d", chatReq.Model, chatReq.ReasoningEffort, len(chatReq.Tools))
		}
		if len(chatReq.Messages) != 2 ||
			chatReq.Messages[0].Role != "system" || chatReq.Messages[0].Content != "text text\ntext text\ntext text" ||
			chatReq.Messages[1].Role != "user" || chatReq.Messages[1].Content != "text text\ntext text\ntext text\ntext text" {
			t.Fatalf("chatReq.Messages = %+v", chatReq.Messages)
		}
		if !bytes.Contains(seenChatBody, []byte("9007199254740991")) {
			t.Fatal("large integer in tool schema was not preserved")
		}
		stream := string(body)
		for _, want := range []string{
			"event: message_start",
			`"type":"thinking_delta","thinking":"plan"`,
			`"type":"text_delta","text":"checking"`,
			`"name":"Read"`,
			`"name":"Bash"`,
			`"partial_json":"{\"command\":\"ls\"}"`,
			`"stop_reason":"tool_use"`,
			`"input_tokens":40`,
			`"cache_read_input_tokens":60`,
			`"output_tokens":25`,
			"event: message_stop",
		} {
			if !strings.Contains(stream, want) {
				t.Fatalf("translated stream missing %q:\n%s", want, stream)
			}
		}
	})

	t.Run("burst to cloud from aliased local route keeps original body unchanged", func(t *testing.T) {
		var seenTR []byte
		local := allEndpoints{http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			answer(400, jsonType, `{"type":"error","error":{"type":"invalid_request_error","message":"request exceeds the available context size"}}`)(w)
		})}
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/v1/models" {
				http.NotFound(w, r)
				return
			}
			seenTR, _ = io.ReadAll(r.Body)
			answer(200, jsonType, okMessage)(w)
		})
		proxy := newProxyWithHandlers(t, config.Config{
			TRAPIKey:     "tr-key",
			BurstOnError: true,
			Aliases:      map[string]string{"claude-*": "qwen3-coder"},
		}, local, tr)

		resp, body := postJSON(t, proxy, messagesPath, string(fixture), "")
		if resp.StatusCode != http.StatusOK || route(resp) != "trustedrouter/burst-context" {
			t.Fatalf("status=%d route=%s body=%s", resp.StatusCode, route(resp), body)
		}
		if !bytes.Equal(seenTR, fixture) {
			t.Fatalf("burst cloud body was modified (got len=%d want len=%d)", len(seenTR), len(fixture))
		}
	})
}

func TestLocalMessagesErrorsAndContextOverflowShape(t *testing.T) {
	t.Run("local context overflow that cannot burst becomes 400 prompt is too long", func(t *testing.T) {
		cases := []struct {
			name       string
			status     int
			body       string
			wantExact  string
			wantSubstr string
			native     bool
		}{
			{
				name:      "llama.cpp chat overflow",
				status:    400,
				body:      `{"error":{"code":400,"message":"request (40174 tokens) exceeds the available context size (4096 tokens)","type":"exceed_context_size_error"}}`,
				wantExact: "prompt is too long: 40174 tokens > 4096 maximum",
			},
			{
				name:      "vLLM overflow",
				status:    400,
				body:      `{"object":"error","message":"This model's maximum context length is 8192 tokens. However, you requested 9000 tokens","type":"BadRequestError","code":400}`,
				wantExact: "prompt is too long: 9000 tokens > 8192 maximum",
			},
			{
				name:      "SGLang overflow",
				status:    400,
				body:      `{"error":{"message":"The input (45000 tokens) is longer than the model's context length (32768 tokens)."}}`,
				wantExact: "prompt is too long: 45000 tokens > 32768 maximum",
			},
			{
				name:      "single-number message with numbered model name stays verbatim",
				status:    400,
				body:      `{"error":{"message":"model qwen2.5-coder:32b exceeds the context window of 4096"}}`,
				wantExact: "prompt is too long: model qwen2.5-coder:32b exceeds the context window of 4096",
			},
			{
				name:       "LM Studio string error overflow",
				status:     400,
				body:       `{"error":"The number of tokens to keep from the initial prompt is greater than the context length."}`,
				wantSubstr: "greater than the context length",
			},
			{
				name:       "native Anthropic JSON overflow without prefix",
				status:     413,
				body:       `{"type":"error","error":{"type":"request_too_large","message":"input exceeds the context window of 4096"}}`,
				wantSubstr: "input exceeds the context window of 4096",
				native:     true,
			},
			{
				name:      "native message already starting with Prompt is too long",
				status:    400,
				body:      `{"type":"error","error":{"type":"invalid_request_error","message":"Prompt is too long: 9000 > 4096"}}`,
				wantExact: "prompt is too long: 9000 tokens > 4096 maximum",
				native:    true,
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				var local http.Handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					answer(tc.status, jsonType, tc.body)(w)
				})
				if tc.native {
					local = allEndpoints{local}
				}
				proxy := newProxyWithHandlers(t, config.Config{BurstOnError: true}, local, nil)
				resp, body := postJSON(t, proxy, messagesPath, `{"model":"local/m","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`, "")
				if resp.StatusCode != http.StatusBadRequest {
					t.Fatalf("status = %d, want 400: %s", resp.StatusCode, body)
				}
				errType, errMsg := decodeAnthropicError(t, body)
				if errType != "invalid_request_error" {
					t.Fatalf("error.type = %q, want invalid_request_error (%s)", errType, body)
				}
				if !strings.HasPrefix(errMsg, "prompt is too long") {
					t.Fatalf("message %q does not start with 'prompt is too long'", errMsg)
				}
				if tc.wantExact != "" && errMsg != tc.wantExact {
					t.Fatalf("message = %q, want %q", errMsg, tc.wantExact)
				}
				if !strings.Contains(errMsg, tc.wantSubstr) {
					t.Fatalf("message %q missing server text %q", errMsg, tc.wantSubstr)
				}
			})
		}
	})

	t.Run("plain text and retryable statuses keep Anthropic error shape", func(t *testing.T) {
		cases := []struct {
			status   int
			ct       string
			body     string
			wantType string
			wantMsg  string
		}{
			{429, "text/plain", "slow down", "rate_limit_error", "slow down"},
			{500, "text/plain", "internal crash", "api_error", "internal crash"},
			{503, jsonType, `{"error":"loading weights"}`, "overloaded_error", "loading weights"},
			{529, "text/plain", "", "overloaded_error", "overloaded"},
		}
		for _, tc := range cases {
			local := allEndpoints{http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				answer(tc.status, tc.ct, tc.body)(w)
			})}
			proxy := newProxyWithHandlers(t, config.Config{Aliases: map[string]string{"claude-*": "m"}}, local, nil)
			resp, body := postJSON(t, proxy, messagesPath, `{"model":"claude-sonnet-5","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`, "")
			if resp.StatusCode != tc.status {
				t.Fatalf("status = %d, want %d: %s", resp.StatusCode, tc.status, body)
			}
			errType, errMsg := decodeAnthropicError(t, body)
			if errType != tc.wantType || errMsg != tc.wantMsg {
				t.Fatalf("status %d error = (%q, %q), want (%q, %q)", tc.status, errType, errMsg, tc.wantType, tc.wantMsg)
			}
		}
	})

	t.Run("error body read stops at limit and closes without draining", func(t *testing.T) {
		body := &neverEndingBody{fill: 'x'}
		resp := &http.Response{StatusCode: http.StatusInternalServerError, Header: http.Header{}, Body: body}
		normalizeLocalAnthropicErrorResponse(resp)
		if !body.closed.Load() {
			t.Fatal("error body was not closed")
		}
		if got := body.readBytes.Load(); got > maxLocalErrorBodyBytes {
			t.Fatalf("read %d bytes, exceeded limit %d", got, maxLocalErrorBodyBytes)
		}
	})

	t.Run("budget exhausted returns 400 prompt is too long instead of 429", func(t *testing.T) {
		var cloudHits int
		local := allEndpoints{http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			answer(400, jsonType, `{"error":{"code":400,"message":"request (45000 tokens) exceeds the available context size (32768 tokens)","type":"exceed_context_size_error"}}`)(w)
		})}
		cloud := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			cloudHits++
			answer(200, jsonType, okMessage)(w)
		})
		proxy := newProxyWithHandlers(t, config.Config{
			TRAPIKey:           "tr-key",
			BurstOnError:       true,
			Aliases:            map[string]string{"claude-*": "qwen3"},
			MaxCloudSpendMicro: 100,
		}, local, cloud)
		// Exhaust today's cloud budget.
		proxy.savings.RecordCloudUsage(tokenUsage{ChargedMicro: 100, Charged: true}, priceQuote{})

		resp, body := postJSON(t, proxy, messagesPath, `{"model":"claude-sonnet-5","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`, "")
		if resp.StatusCode != http.StatusBadRequest || cloudHits != 0 {
			t.Fatalf("status=%d cloudHits=%d, want 400 and 0: %s", resp.StatusCode, cloudHits, body)
		}
		errType, errMsg := decodeAnthropicError(t, body)
		if errType != "invalid_request_error" || errMsg != "prompt is too long: 45000 tokens > 32768 maximum" {
			t.Fatalf("error = (%q, %q), want invalid_request_error with exact counts", errType, errMsg)
		}
	})
}

func decodeAnthropicError(t *testing.T, body []byte) (string, string) {
	t.Helper()
	var payload struct {
		Type  string `json:"type"`
		Error struct {
			Type    string `json:"type"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal(body, &payload); err != nil || payload.Type != "error" {
		t.Fatalf("not an Anthropic error envelope: %s", body)
	}
	return payload.Error.Type, payload.Error.Message
}

type neverEndingBody struct {
	fill      byte
	readBytes atomic.Int64
	closed    atomic.Bool
}

func (b *neverEndingBody) Read(p []byte) (int, error) {
	if b.closed.Load() {
		return 0, io.EOF
	}
	for i := range p {
		p[i] = b.fill
	}
	b.readBytes.Add(int64(len(p)))
	return len(p), nil
}

func (b *neverEndingBody) Close() error {
	b.closed.Store(true)
	return nil
}

func TestUnsupportedAnthropicMessageRoles(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		body string
		want []string
	}{
		{name: "standard roles", body: `{"messages":[{"role":"user"},{"role":"assistant"}]}`},
		{name: "deduplicates and sorts unsupported roles", body: `{"messages":[{"role":"tool"},{"role":" developer "},{"role":"tool"}]}`, want: []string{"developer", "tool"}},
		{name: "reports empty role", body: `{"messages":[{"role":""}]}`, want: []string{"<empty>"}},
		{name: "invalid JSON is ignored", body: `{`},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			if got := unsupportedAnthropicMessageRoles([]byte(tt.body)); !slices.Equal(got, tt.want) {
				t.Fatalf("roles = %q, want %q", got, tt.want)
			}
		})
	}
}
