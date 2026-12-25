package proxy

import (
	"bytes"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/Lore-Hex/AllRouter/internal/config"
)

func TestStreamUsageScannerIgnoresTrailingZeroUsage(t *testing.T) {
	t.Parallel()

	// A provider attaches real usage to its last content chunk, then sends a
	// spec-compliant trailing choices:[] chunk with usage:{0,0}. The true totals
	// must survive.
	frames := []string{
		`data: {"model":"m","choices":[{"delta":{"content":"hi"}}],"usage":{"prompt_tokens":8,"completion_tokens":3}}` + "\n",
		`data: {"choices":[],"usage":{"prompt_tokens":0,"completion_tokens":0}}` + "\n",
		"data: [DONE]\n",
	}
	var scanner streamUsageScanner
	for _, frame := range frames {
		scanner.Feed([]byte(frame))
	}
	got := scanner.Finish()
	if !got.HasUsage {
		t.Fatalf("HasUsage = false, want true")
	}
	if got.Usage.PromptTokens != 8 || got.Usage.CompletionTokens != 3 {
		t.Fatalf("usage = %+v, want prompt 8 completion 3", got.Usage)
	}
	if got.Model != "m" {
		t.Fatalf("model = %q, want m", got.Model)
	}
}

func TestExtractUsageAndModelInputOutputFallback(t *testing.T) {
	t.Parallel()

	got := extractUsageAndModel([]byte(`{"model":"m","usage":{"input_tokens":11,"output_tokens":4}}`))
	if !got.HasUsage {
		t.Fatalf("HasUsage = false, want true")
	}
	if got.Usage.PromptTokens != 11 || got.Usage.CompletionTokens != 4 {
		t.Fatalf("usage = %+v, want prompt 11 completion 4", got.Usage)
	}
}

func TestStreamUsageScannerHandlesLargeLineWithoutRetainingBuffer(t *testing.T) {
	t.Parallel()

	var scanner streamUsageScanner
	big := `data: {"type":"response.completed","response":{"model":"openai/gpt-5","text":"` + strings.Repeat("x", 2<<20) + `","usage":{"input_tokens":10,"output_tokens":20,"cost":0.0099}}}` + "\n\n"
	scanner.Feed([]byte(big))
	if scanner.dec.BufferCap() > maxRetainedSSELineBytes {
		t.Fatalf("scanner retained %d-byte buffer after large event, want <= %d", scanner.dec.BufferCap(), maxRetainedSSELineBytes)
	}
	got := scanner.Finish()
	if !got.HasUsage || !got.Usage.Charged || got.Usage.ChargedMicro != 9900 || got.Model != "openai/gpt-5" {
		t.Fatalf("got = %+v, want charged 9900 model openai/gpt-5", got)
	}

	// Events over 16 MiB are bounded/discarded without retaining the buffer, and
	// subsequent events still parse.
	var bounded streamUsageScanner
	huge := append([]byte("data: "), bytes.Repeat([]byte("y"), maxSSELineBytes+128)...)
	huge = append(huge, '\n', '\n')
	bounded.Feed(huge)
	if bounded.dec.BufferCap() > maxRetainedSSELineBytes {
		t.Fatalf("scanner retained %d-byte buffer after oversized event", bounded.dec.BufferCap())
	}
	bounded.Feed([]byte(`data: {"model":"m2","usage":{"prompt_tokens":4,"completion_tokens":6}}` + "\n\n"))
	got = bounded.Finish()
	if !got.HasUsage || got.Usage.PromptTokens != 4 || got.Usage.CompletionTokens != 6 || got.Model != "m2" {
		t.Fatalf("after oversized event got = %+v", got)
	}
}

func TestSSEUsageFilterHandlesOversizedEventAndSplitCRLF(t *testing.T) {
	t.Parallel()

	var out bytes.Buffer
	scanner := &streamUsageScanner{}
	filter := &sseUsageFilter{dst: &out, scanner: scanner}

	// Oversized content event (>64 KiB) followed by a split \r\n\r\n boundary
	// and an injected empty-choices usage chunk.
	bigContent := `data: {"choices":[{"delta":{"content":"` + strings.Repeat("z", maxFilterEventBytes+100) + `"}}]}`
	usageChunk := "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":9,\"cost\":0.0011}}\r\n\r\n"
	doneChunk := "data: [DONE]\r\n\r\n"

	for _, part := range []string{bigContent + "\r\n\r", "\n" + usageChunk, doneChunk} {
		if _, err := filter.Write([]byte(part)); err != nil {
			t.Fatalf("Write() error = %v", err)
		}
	}
	if err := filter.Close(); err != nil {
		t.Fatalf("Close() error = %v", err)
	}
	got := scanner.Finish()
	if !got.Usage.Charged || got.Usage.ChargedMicro != 1100 {
		t.Fatalf("usage = %+v, want charged 1100", got)
	}
	if bytes.Contains(out.Bytes(), []byte(`"usage"`)) {
		t.Fatalf("empty-choices usage chunk leaked after oversized event")
	}
	if !bytes.Contains(out.Bytes(), []byte(bigContent)) || !bytes.Contains(out.Bytes(), []byte(doneChunk)) {
		t.Fatalf("oversized content or [DONE] missing from output")
	}
}

func TestEstimateRequestTokensEmbeddings(t *testing.T) {
	t.Parallel()

	var textEst tokenEstimator
	textEst.addText("hello world")
	wantText := textEst.total()

	cases := []struct {
		name string
		body string
		want int64
	}{
		{name: "single string", body: `{"model":"m","input":"hello world"}`, want: wantText},
		{name: "list of strings", body: `{"model":"m","input":["hello ","world"]}`, want: wantText},
		{name: "list of token ids", body: `{"model":"m","input":[101,202,303,404]}`, want: 4},
		{name: "list of token id lists", body: `{"model":"m","input":[[1,2],[3,4,5]]}`, want: 5},
		{name: "empty string", body: `{"model":"m","input":""}`, want: 0},
		{name: "empty list", body: `{"model":"m","input":[]}`, want: 0},
		{name: "invalid json", body: `{`, want: 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if got := estimateRequestTokens(endpointEmbeddings, []byte(tc.body)); got != tc.want {
				t.Fatalf("estimateRequestTokens(embeddings, %s) = %d, want %d", tc.body, got, tc.want)
			}
		})
	}
}

func TestMultilineSSEEventsThroughHandler(t *testing.T) {
	t.Parallel()

	t.Run("cloud stream counts multi-line usage and cost", func(t *testing.T) {
		t.Parallel()
		multilineSSE := "" +
			"data: {\r\n" +
			"data:   \"id\": \"c1\",\r\n" +
			"data:   \"model\": \"openai/gpt-4o\",\r\n" +
			"data:   \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"hello\"}}]\r\n" +
			"data: }\r\n\r\n" +
			"data: {\n" +
			"data:   \"id\": \"c1\",\n" +
			"data:   \"model\": \"openai/gpt-4o\",\n" +
			"data:   \"choices\": [],\n" +
			"data:   \"usage\": {\"prompt_tokens\": 10, \"completion_tokens\": 5, \"cost\": 0.0042}\n" +
			"data: }\n\n" +
			"data: [DONE]\n\n"

		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, multilineSSE)
		})
		now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, nil, tr)
		proxy.savings = newSavingsMeterForTest("", func() time.Time { return now })

		resp, _ := postChat(t, proxy, `{"model":"openai/gpt-4o","stream":true,"messages":[{"role":"user","content":"hi"}]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d", resp.StatusCode)
		}
		if got := proxy.savings.TodayCloudSpendMicro(now); got != 4200 {
			t.Fatalf("cloud spend = %d microdollars, want 4200", got)
		}
	})

	t.Run("local chat translation preserves multi-line SSE text and usage for responses and messages", func(t *testing.T) {
		t.Parallel()
		multilineChatSSE := "" +
			"data: {\n" +
			"data:   \"id\": \"c1\",\n" +
			"data:   \"choices\": [{\"delta\": {\"content\": \"multi-line ok\"}, \"finish_reason\": \"stop\"}]\n" +
			"data: }\n\n" +
			"data: {\n" +
			"data:   \"id\": \"c1\",\n" +
			"data:   \"choices\": [],\n" +
			"data:   \"usage\": {\"prompt_tokens\": 9, \"completion_tokens\": 3}\n" +
			"data: }\n\n" +
			"data: [DONE]\n\n"

		server := &apiServer{answers: map[string]func(http.ResponseWriter){
			responsesPath:       answer(404, "text/plain", "not found"),
			messagesPath:        answer(404, "text/plain", "not found"),
			chatCompletionsPath: answer(200, "text/event-stream", multilineChatSSE),
		}}
		proxy := newProxyWithHandlers(t, config.Config{}, allEndpoints{server}, nil)

		resp, body := postJSON(t, proxy, responsesPath, `{"model":"local/m","stream":true,"input":"hi"}`, "")
		if resp.StatusCode != http.StatusOK || !bytes.Contains(body, []byte("multi-line ok")) || !bytes.Contains(body, []byte(`"output_tokens":3`)) {
			t.Fatalf("responses status=%d body=%s", resp.StatusCode, body)
		}

		resp, body = postJSON(t, proxy, messagesPath, `{"model":"local/m","stream":true,"max_tokens":16,"messages":[{"role":"user","content":"hi"}]}`, "")
		if resp.StatusCode != http.StatusOK || !bytes.Contains(body, []byte("multi-line ok")) || !bytes.Contains(body, []byte(`"output_tokens":3`)) {
			t.Fatalf("messages status=%d body=%s", resp.StatusCode, body)
		}
	})
}

func TestMessagesCleanEarlyEndEstimatesOutputTokens(t *testing.T) {
	t.Parallel()

	const model = "claude-sonnet-5"
	streamed := "This is a substantial streamed Claude answer whose message_delta usage never arrived."
	var est tokenEstimator
	est.addText(streamed)
	estOut := est.total()
	if estOut <= 10 {
		t.Fatalf("expected substantial estimate, got %d", estOut)
	}

	cases := []struct {
		name    string
		sse     string
		wantOut int64
	}{
		{
			name: "ends cleanly after message_start and deltas without message_delta usage",
			sse: "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"model\":\"" + model + "\",\"usage\":{\"input_tokens\":1000,\"output_tokens\":1}}}\n\n" +
				"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"" + streamed + "\"}}\n\n",
			wantOut: estOut,
		},
		{
			name: "message_start output larger than streamed estimate keeps larger",
			sse: "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"model\":\"" + model + "\",\"usage\":{\"input_tokens\":1000,\"output_tokens\":10}}}\n\n" +
				"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\n\n",
			wantOut: 10,
		},
		{
			name: "final message_delta usage is trusted over streamed estimate",
			sse: "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"model\":\"" + model + "\",\"usage\":{\"input_tokens\":1000,\"output_tokens\":1}}}\n\n" +
				"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"" + streamed + "\"}}\n\n" +
				"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":5}}\n\n" +
				"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
			wantOut: 5,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.WriteString(w, tc.sse)
			})
			now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
			proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, nil, tr)
			proxy.savings = newSavingsMeterForTest("", func() time.Time { return now })
			setCatalogModels(proxy, pricedModel(model, "0.000002", "0.00001"))

			resp, _ := postJSON(t, proxy, messagesPath, `{"model":"`+model+`","stream":true,"max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`, "")
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("status = %d", resp.StatusCode)
			}
			wantMicro := int64(1000*2) + tc.wantOut*10
			if got := proxy.savings.TodayCloudSpendMicro(now); got != wantMicro {
				t.Fatalf("cloud spend = %d microdollars, want %d (wantOut=%d)", got, wantMicro, tc.wantOut)
			}
		})
	}
}

func TestEstimateRequestTokensObjectArgumentsAndOddItems(t *testing.T) {
	t.Parallel()

	const model = "openai/gpt-5"
	reqBody := `{
		"model": "` + model + `",
		"stream": true,
		"input": [
			{"type": "message", "role": "user", "content": "find github tools for issue tracking"},
			{"type": "tool_search_call", "call_id": "call_1", "execution": "client", "arguments": {"query": "github issue tracker", "limit": 5}},
			{"type": 123, "unexpected": true},
			{"type": "message", "role": "user", "content": "now open one"}
		]
	}`

	var wantEst tokenEstimator
	wantEst.messages = 2
	wantEst.addText("find github tools for issue tracking")
	wantEst.addText(`{"query": "github issue tracker", "limit": 5}`)
	wantEst.addText("now open one")
	wantTokens := wantEst.total()

	if got := estimateRequestTokens(endpointResponses, []byte(reqBody)); got != wantTokens {
		t.Fatalf("estimateRequestTokens(responses) = %d, want %d", got, wantTokens)
	}

	// Verify through the real /v1/responses handler on a cloud stream with no usage.
	tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"done\"}\n\n")
	})
	now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
	proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, nil, tr)
	proxy.savings = newSavingsMeterForTest("", func() time.Time { return now })
	setCatalogModels(proxy, pricedModel(model, "0.000002", "0.00001"))

	resp, _ := postJSON(t, proxy, responsesPath, reqBody, "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d", resp.StatusCode)
	}
	var outEst tokenEstimator
	outEst.addText("done")
	wantMicro := wantTokens*2 + outEst.total()*10
	if got := proxy.savings.TodayCloudSpendMicro(now); got != wantMicro {
		t.Fatalf("cloud spend = %d microdollars, want %d (prompt=%d)", got, wantMicro, wantTokens)
	}
}

func TestHTTP200ErrorAndEmptyChoicesThroughHandler(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		name     string
		chatBody string
		wantMsg  string
	}{
		{"200 with error object", `{"error":{"message":"model crashed"}}`, "model crashed"},
		{"200 without choices", `{"id":"c1","choices":[]}`, "choices"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			server := &apiServer{answers: map[string]func(http.ResponseWriter){
				responsesPath:       answer(404, "text/plain", "not found"),
				messagesPath:        answer(404, "text/plain", "not found"),
				chatCompletionsPath: answer(200, jsonType, tc.chatBody),
			}}
			proxy := newProxyWithHandlers(t, config.Config{}, allEndpoints{server}, nil)

			// /v1/responses returns 502 in OpenAI error shape.
			resp, body := postJSON(t, proxy, responsesPath, `{"model":"q","input":"hi"}`, "")
			if resp.StatusCode != http.StatusBadGateway || !bytes.Contains(body, []byte(`"error"`)) || !bytes.Contains(body, []byte(tc.wantMsg)) {
				t.Fatalf("responses status=%d body=%s", resp.StatusCode, body)
			}

			// /v1/messages returns 502 in Anthropic error shape.
			resp, body = postJSON(t, proxy, messagesPath, `{"model":"q","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}`, "")
			if resp.StatusCode != http.StatusBadGateway || !bytes.Contains(body, []byte(`"type":"error"`)) || !bytes.Contains(body, []byte(tc.wantMsg)) {
				t.Fatalf("messages status=%d body=%s", resp.StatusCode, body)
			}
		})
	}
}

func TestResponsesCompletedOutputOrderThroughHandler(t *testing.T) {
	t.Parallel()

	chatSSE := strings.Join([]string{
		`data: {"id":"c1","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_0","function":{"name":"first","arguments":"{\"a\":1}"}}]}}]}`,
		`data: {"id":"c1","choices":[{"delta":{"content":"after tool"},"finish_reason":"tool_calls"}]}`,
		`data: [DONE]`,
	}, "\n\n") + "\n\n"

	server := &apiServer{answers: map[string]func(http.ResponseWriter){
		responsesPath:       answer(404, "text/plain", "not found"),
		chatCompletionsPath: answer(200, "text/event-stream", chatSSE),
	}}
	proxy := newProxyWithHandlers(t, config.Config{}, allEndpoints{server}, nil)

	resp, body := postJSON(t, proxy, responsesPath, `{"model":"local/m","stream":true,"input":"hi"}`, "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status=%d body=%s", resp.StatusCode, body)
	}
	idx := bytes.Index(body, []byte("event: response.completed\ndata: "))
	if idx < 0 {
		t.Fatalf("missing response.completed in %s", body)
	}
	line := body[idx+len("event: response.completed\ndata: "):]
	if nl := bytes.IndexByte(line, '\n'); nl >= 0 {
		line = line[:nl]
	}
	fcPos := bytes.Index(line, []byte(`"type":"function_call"`))
	msgPos := bytes.Index(line, []byte(`"type":"message"`))
	if fcPos < 0 || msgPos < 0 || fcPos >= msgPos {
		t.Fatalf("output out of output_index order in response.completed: %s", line)
	}
}

func TestAnthropicStreamTextBetweenToolPartsThroughHandler(t *testing.T) {
	t.Parallel()

	chatSSE := strings.Join([]string{
		`data: {"id":"c1","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"read","arguments":"{\"path\":"}}]}}]}`,
		`data: {"id":"c1","choices":[{"delta":{"content":"reading now"}}]}`,
		`data: {"id":"c1","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"go.mod\"}"}}]},"finish_reason":"tool_calls"}]}`,
		`data: [DONE]`,
	}, "\n\n") + "\n\n"

	server := &apiServer{answers: map[string]func(http.ResponseWriter){
		messagesPath:        answer(404, "text/plain", "not found"),
		chatCompletionsPath: answer(200, "text/event-stream", chatSSE),
	}}
	proxy := newProxyWithHandlers(t, config.Config{}, allEndpoints{server}, nil)

	resp, body := postJSON(t, proxy, messagesPath, `{"model":"local/m","stream":true,"max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`, "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status=%d body=%s", resp.StatusCode, body)
	}
	if !bytes.Contains(body, []byte(`"partial_json":"{\"path\":"`)) || !bytes.Contains(body, []byte(`"partial_json":"\"go.mod\"}"`)) {
		t.Fatalf("tool arguments cut off in stream:\n%s", body)
	}
	if !bytes.Contains(body, []byte(`"text":"reading now"`)) {
		t.Fatalf("interleaved text missing from stream:\n%s", body)
	}
}

func TestResponsesSavedPromptRejectedThroughHandler(t *testing.T) {
	t.Parallel()

	// Chat-only local server refuses saved prompt with 400 before calling chat.
	chatOnly := &apiServer{answers: map[string]func(http.ResponseWriter){
		responsesPath:       answer(404, "text/plain", "not found"),
		chatCompletionsPath: answer(200, jsonType, okChat),
	}}
	p1 := newProxyWithHandlers(t, config.Config{}, allEndpoints{chatOnly}, nil)
	resp, body := postJSON(t, p1, responsesPath, `{"model":"q","input":"hi","prompt":{"id":"pmpt_123"}}`, "")
	if resp.StatusCode != http.StatusBadRequest || !bytes.Contains(body, []byte("prompt")) {
		t.Fatalf("chat-only status=%d body=%s", resp.StatusCode, body)
	}

	// Native local server that ignores prompt also returns 400.
	nativeIgnoring := &apiServer{answers: map[string]func(http.ResponseWriter){
		responsesPath: answer(200, jsonType, `{"id":"resp_2","object":"response","status":"completed","output":[]}`),
	}}
	p2 := newProxyWithHandlers(t, config.Config{}, allEndpoints{nativeIgnoring}, nil)
	resp, body = postJSON(t, p2, responsesPath, `{"model":"q","input":"hi","prompt":{"id":"pmpt_123"}}`, "")
	if resp.StatusCode != http.StatusBadRequest || !bytes.Contains(body, []byte("prompt")) {
		t.Fatalf("native ignoring prompt status=%d body=%s", resp.StatusCode, body)
	}
}
