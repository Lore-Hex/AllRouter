package proxy

import (
	"bufio"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/Lore-Hex/AllRouter/internal/config"
)

func TestChatOnlyLocalServerAnswersStreamedCodexRequest(t *testing.T) {
	codexRaw, err := os.ReadFile(filepath.Join("..", "responses", "testdata", "codex.json"))
	if err != nil {
		t.Fatalf("read codex.json: %v", err)
	}

	chatSSE := strings.Join([]string{
		`data: {"id":"chatcmpl-local","created":1700000200,"choices":[{"delta":{"role":"assistant","content":""}}]}`,
		`data: {"id":"chatcmpl-local","created":1700000200,"choices":[{"delta":{"reasoning_content":"Planning the next step."}}]}`,
		`data: {"id":"chatcmpl-local","created":1700000200,"choices":[{"delta":{"content":"Creating a goal."}}]}`,
		`data: {"id":"chatcmpl-local","created":1700000200,"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_g1","function":{"name":"goals__create_goal","arguments":"{\"objective\":"}}]}}]}`,
		`data: {"id":"chatcmpl-local","created":1700000200,"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"verify local proxy\"}"}}]}}]}`,
		`data: {"id":"chatcmpl-local","created":1700000200,"choices":[{"delta":{},"finish_reason":"tool_calls"}]}`,
		`data: {"id":"chatcmpl-local","created":1700000200,"choices":[],"usage":{"prompt_tokens":320,"completion_tokens":45,"total_tokens":365}}`,
		`data: [DONE]`,
	}, "\n\n") + "\n\n"

	server := &apiServer{answers: map[string]func(http.ResponseWriter){
		responsesPath:       answer(404, "text/plain", "404 page not found"),
		chatCompletionsPath: answer(200, "text/event-stream", chatSSE),
	}}
	proxy := newProxyWithHandlers(t, config.Config{}, allEndpoints{server}, nil)

	resp, body := postJSON(t, proxy, responsesPath, string(codexRaw), "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status=%d body=%s", resp.StatusCode, body)
	}
	if !strings.Contains(resp.Header.Get("Content-Type"), "text/event-stream") {
		t.Fatalf("content-type=%q", resp.Header.Get("Content-Type"))
	}
	if server.paths() != "/responses /chat/completions" {
		t.Fatalf("asked %q, want native probe then chat completions", server.paths())
	}

	// Verify the translated chat request sent to the local server.
	var sentChat map[string]any
	if err := json.Unmarshal([]byte(server.bodies[1]), &sentChat); err != nil {
		t.Fatalf("unmarshal sent chat request: %v", err)
	}
	msgs := sentChat["messages"].([]any)
	if len(msgs) != 3 || msgs[0].(map[string]any)["role"] != "system" {
		t.Fatalf("unexpected chat messages: %#v", msgs)
	}
	if len(sentChat["tools"].([]any)) != 13 {
		t.Fatalf("sent tools len = %d, want 13", len(sentChat["tools"].([]any)))
	}

	// Parse the Responses SSE events returned to the Codex client.
	type event struct {
		name string
		data map[string]any
	}
	var events []event
	scanner := bufio.NewScanner(strings.NewReader(string(body)))
	var curName string
	for scanner.Scan() {
		line := scanner.Text()
		if strings.HasPrefix(line, "event: ") {
			curName = strings.TrimPrefix(line, "event: ")
		} else if strings.HasPrefix(line, "data: ") {
			var payload map[string]any
			if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &payload); err != nil {
				t.Fatalf("unmarshal SSE payload: %v", err)
			}
			events = append(events, event{name: curName, data: payload})
			curName = ""
		}
	}
	if len(events) < 4 {
		t.Fatalf("too few events (%d):\n%s", len(events), body)
	}
	for i, ev := range events {
		if int(ev.data["sequence_number"].(float64)) != i {
			t.Fatalf("event[%d] (%s) sequence_number = %v, want %d", i, ev.name, ev.data["sequence_number"], i)
		}
	}
	if events[0].name != "response.created" || events[1].name != "response.in_progress" {
		t.Fatalf("opening events = %s, %s", events[0].name, events[1].name)
	}
	last := events[len(events)-1]
	if last.name != "response.completed" {
		t.Fatalf("last event = %q, want response.completed\n%s", last.name, body)
	}
	finalResp := last.data["response"].(map[string]any)
	if finalResp["model"] != "openai/gpt-oss-120b" || finalResp["status"] != "completed" {
		t.Fatalf("final response = %#v", finalResp)
	}
	output := finalResp["output"].([]any)
	if len(output) != 3 {
		t.Fatalf("len(output) = %d, want 3: %#v", len(output), output)
	}
	if output[0].(map[string]any)["type"] != "reasoning" || output[1].(map[string]any)["type"] != "message" {
		t.Fatalf("unexpected leading output items: %#v", output[:2])
	}
	call := output[2].(map[string]any)
	if call["type"] != "function_call" || call["namespace"] != "goals" || call["name"] != "create_goal" || call["arguments"] != `{"objective":"verify local proxy"}` {
		t.Fatalf("tool call item = %#v", call)
	}
	usage := finalResp["usage"].(map[string]any)
	if usage["input_tokens"].(float64) != 320 || usage["output_tokens"].(float64) != 45 {
		t.Fatalf("usage = %#v", usage)
	}

	// Confirm the local server is remembered as chat-only and a 400 translation
	// error reaches the client with HTTP 400.
	errResp, errBody := postJSON(t, proxy, responsesPath, `{"model":"local/m","input":"hi","background":true}`, "")
	if errResp.StatusCode != http.StatusBadRequest || !strings.Contains(string(errBody), "background") {
		t.Fatalf("400 error status=%d body=%s", errResp.StatusCode, errBody)
	}
}

func TestChatOnlyLocalServerAnswersNonStreamingResponsesRequest(t *testing.T) {
	chatResp := `{"id":"c1","created":1700000300,"choices":[{"finish_reason":"tool_calls","message":{"content":"Done.","tool_calls":[{"id":"call_1","type":"function","function":{"name":"apply_patch","arguments":"{\"input\":\"*** Begin Patch\"}"}}]}}],"usage":{"prompt_tokens":12,"completion_tokens":8,"total_tokens":20}}`
	server := &apiServer{answers: map[string]func(http.ResponseWriter){
		responsesPath:       answer(404, "text/plain", "not found"),
		chatCompletionsPath: answer(200, jsonType, chatResp),
	}}
	proxy := newProxyWithHandlers(t, config.Config{}, allEndpoints{server}, nil)

	req := `{"model":"local/qwen","input":"patch it","tools":[{"type":"custom","name":"apply_patch"}]}`
	resp, body := postJSON(t, proxy, responsesPath, req, "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status=%d body=%s", resp.StatusCode, body)
	}
	var parsed map[string]any
	if err := json.Unmarshal(body, &parsed); err != nil {
		t.Fatalf("unmarshal response: %v", err)
	}
	if parsed["object"] != "response" || parsed["model"] != "local/qwen" || parsed["status"] != "completed" {
		t.Fatalf("response header = %#v", parsed)
	}
	output := parsed["output"].([]any)
	if len(output) != 2 {
		t.Fatalf("len(output) = %d, want 2: %#v", len(output), output)
	}
	ctc := output[1].(map[string]any)
	if ctc["type"] != "custom_tool_call" || ctc["name"] != "apply_patch" || ctc["input"] != "*** Begin Patch" {
		t.Fatalf("custom_tool_call = %#v", ctc)
	}
}

func TestCustomAndLocalShellToolsRouteThroughChatTranslation(t *testing.T) {
	t.Run("custom tool stays custom_tool_call even when server has native responses", func(t *testing.T) {
		const tool = `[{"type":"custom","name":"apply_patch","format":{"type":"grammar","syntax":"lark","definition":"start: x"}}]`
		// Mirrors Ollama 0.40.21 returning a function_call for a custom tool.
		native := `{"id":"resp_1","object":"response","status":"completed","model":"q","output":[{"id":"fc_1","type":"function_call","status":"completed","call_id":"call_1","name":"apply_patch","arguments":"{\"patch\":\"*** Begin Patch\"}"}]}`
		chat := `{"id":"c","choices":[{"finish_reason":"tool_calls","message":{"tool_calls":[{"id":"call_1","type":"function","function":{"name":"apply_patch","arguments":"{\"input\":\"*** Begin Patch\"}"}}]}}]}`
		server := &apiServer{answers: map[string]func(http.ResponseWriter){
			responsesPath:       answer(200, jsonType, native),
			chatCompletionsPath: answer(200, jsonType, chat),
		}}
		proxy := newProxyWithHandlers(t, config.Config{}, allEndpoints{server}, nil)
		resp, body := postJSON(t, proxy, responsesPath, `{"model":"q","input":"hi","tools":`+tool+`}`, "")
		if resp.StatusCode != http.StatusOK || server.paths() != "/chat/completions" {
			t.Fatalf("status=%d asked=%q body=%s", resp.StatusCode, server.paths(), body)
		}
		if !strings.Contains(string(body), `"type":"custom_tool_call"`) || strings.Contains(string(body), `"function_call"`) {
			t.Fatalf("expected custom_tool_call only, got %s", body)
		}
	})

	t.Run("local_shell tool routes straight to chat translation", func(t *testing.T) {
		native := `{"id":"resp_1","object":"response","status":"completed","model":"q","output":[{"id":"fc_1","type":"function_call","status":"completed","call_id":"call_1","name":"local_shell","arguments":"{}"}]}`
		chat := `{"id":"c","choices":[{"finish_reason":"tool_calls","message":{"tool_calls":[{"id":"call_1","type":"function","function":{"name":"local_shell","arguments":"{\"command\":[\"pwd\"]}"}}]}}]}`
		server := &apiServer{answers: map[string]func(http.ResponseWriter){
			responsesPath:       answer(200, jsonType, native),
			chatCompletionsPath: answer(200, jsonType, chat),
		}}
		proxy := newProxyWithHandlers(t, config.Config{}, allEndpoints{server}, nil)
		resp, body := postJSON(t, proxy, responsesPath, `{"model":"q","input":"hi","tools":[{"type":"local_shell"}]}`, "")
		if resp.StatusCode != http.StatusOK || server.paths() != "/chat/completions" {
			t.Fatalf("status=%d asked=%q body=%s", resp.StatusCode, server.paths(), body)
		}
		if !strings.Contains(string(body), `"type":"local_shell_call"`) {
			t.Fatalf("expected local_shell_call, got %s", body)
		}
	})
}

func TestNativeStatefulResponsesRequireEchoedReference(t *testing.T) {
	t.Run("ignored previous_response_id in JSON returns 400", func(t *testing.T) {
		ollama := `{"id":"resp_2","object":"response","status":"completed","previous_response_id":null,"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"I don't know your name"}]}]}`
		server := &apiServer{answers: map[string]func(http.ResponseWriter){
			responsesPath:       answer(200, jsonType, ollama),
			chatCompletionsPath: answer(200, jsonType, okChat),
		}}
		proxy := newProxyWithHandlers(t, config.Config{}, allEndpoints{server}, nil)
		resp, body := postJSON(t, proxy, responsesPath, `{"model":"q","previous_response_id":"resp_1","input":"What is my name?"}`, "")
		if resp.StatusCode != http.StatusBadRequest || !strings.Contains(string(body), "previous_response_id") {
			t.Fatalf("status=%d body=%s", resp.StatusCode, body)
		}
		if server.paths() != "/responses" {
			t.Fatalf("asked %q, want only /responses", server.paths())
		}
	})

	t.Run("ignored previous_response_id in stream returns 400", func(t *testing.T) {
		sse := "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_2\",\"previous_response_id\":null,\"output\":[]}}\n\nevent: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"no history\"}\n\n"
		server := &apiServer{answers: map[string]func(http.ResponseWriter){
			responsesPath: answer(200, "text/event-stream", sse),
		}}
		proxy := newProxyWithHandlers(t, config.Config{}, allEndpoints{server}, nil)
		resp, body := postJSON(t, proxy, responsesPath, `{"model":"q","previous_response_id":"resp_1","stream":true,"input":"What is my name?"}`, "")
		if resp.StatusCode != http.StatusBadRequest || !strings.Contains(string(body), "previous_response_id") {
			t.Fatalf("status=%d body=%s", resp.StatusCode, body)
		}
	})

	t.Run("ignored conversation returns 400 in JSON and stream", func(t *testing.T) {
		for name, tc := range map[string]struct {
			stream string
			native func(http.ResponseWriter)
		}{
			"json":   {"false", answer(200, jsonType, `{"id":"resp_2","output":[]}`)},
			"stream": {"true", answer(200, "text/event-stream", "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_2\",\"conversation\":null}}\n\ndata: {\"tail\":1}\n\n")},
		} {
			t.Run(name, func(t *testing.T) {
				server := &apiServer{answers: map[string]func(http.ResponseWriter){responsesPath: tc.native}}
				proxy := newProxyWithHandlers(t, config.Config{}, allEndpoints{server}, nil)
				resp, body := postJSON(t, proxy, responsesPath, `{"model":"q","conversation":"conv_1","stream":`+tc.stream+`,"input":"hi"}`, "")
				if resp.StatusCode != http.StatusBadRequest || !strings.Contains(string(body), "conversation") {
					t.Fatalf("%s: status=%d body=%s", name, resp.StatusCode, body)
				}
			})
		}
	})

	t.Run("servers that keep previous_response_id or conversation keep working", func(t *testing.T) {
		keptPrev := `{"id":"resp_2","previous_response_id":"resp_1","output":[]}`
		keptConv := `{"id":"resp_2","conversation":{"id":"conv_1"},"output":[]}`
		cases := []struct {
			name   string
			req    string
			native func(http.ResponseWriter)
			stream bool
		}{
			{"previous_response_id json", `{"model":"q","previous_response_id":"resp_1","input":"hi"}`, answer(200, jsonType, keptPrev), false},
			{"previous_response_id stream", `{"model":"q","previous_response_id":"resp_1","stream":true,"input":"hi"}`, answer(200, "text/event-stream", "event: response.created\ndata: {\"type\":\"response.created\",\"response\":"+keptPrev+"}\n\ndata: {\"tail\":1}\n\n"), true},
			{"conversation json", `{"model":"q","conversation":"conv_1","input":"hi"}`, answer(200, jsonType, keptConv), false},
			{"conversation stream", `{"model":"q","conversation":{"id":"conv_1"},"stream":true,"input":"hi"}`, answer(200, "text/event-stream", "event: response.created\ndata: {\"type\":\"response.created\",\"response\":"+keptConv+"}\n\ndata: {\"tail\":1}\n\n"), true},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				server := &apiServer{answers: map[string]func(http.ResponseWriter){responsesPath: tc.native}}
				proxy := newProxyWithHandlers(t, config.Config{}, allEndpoints{server}, nil)
				resp, body := postJSON(t, proxy, responsesPath, tc.req, "")
				if resp.StatusCode != http.StatusOK || !strings.Contains(string(body), "resp_2") || (tc.stream && !strings.Contains(string(body), "tail")) {
					t.Fatalf("status=%d body=%s", resp.StatusCode, body)
				}
			})
		}
	})

	t.Run("opening stream error on stateful request still bursts to cloud", func(t *testing.T) {
		sse := "event: error\ndata: {\"error\":{\"message\":\"prompt is too long\"}}\n\n"
		server := &apiServer{answers: map[string]func(http.ResponseWriter){
			responsesPath: answer(200, "text/event-stream", sse),
		}}
		proxy := newProxyWithHandlers(t, config.Config{
			BurstOnError: true,
			Aliases:      map[string]string{"openai/gpt-5.5": "q"},
		}, allEndpoints{server}, jsonHandler(200, `{"id":"r","object":"response","status":"completed","output":[]}`, nil))
		resp, body := postJSON(t, proxy, responsesPath, `{"model":"openai/gpt-5.5","previous_response_id":"resp_1","stream":true,"input":"hi"}`, "")
		if resp.StatusCode != http.StatusOK || route(resp) != "trustedrouter/burst-context" {
			t.Fatalf("status=%d route=%s body=%s", resp.StatusCode, route(resp), body)
		}
	})
}

func TestTranslatedCodexToolSearchReasoningAndMidStreamOverflow(t *testing.T) {
	t.Run("tool_search and replayed reasoning survive end-to-end translation", func(t *testing.T) {
		req := `{"model":"q","stream":true,
			"tools":[
				{"type":"custom","name":"apply_patch"},
				{"type":"tool_search","execution":"client","description":"Search tools","parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}
			],
			"input":[
				{"type":"message","role":"user","content":"open an issue"},
				{"type":"reasoning","summary":[{"type":"summary_text","text":"PLAN"}]},
				{"type":"tool_search_call","call_id":"call_t","status":"completed","execution":"client","arguments":{"query":"github issue"}},
				{"type":"tool_search_output","call_id":"call_t","status":"completed","execution":"client","tools":[{"type":"namespace","name":"mcp__gh","description":"GitHub","tools":[{"type":"function","name":"create_issue","description":"Create issue","defer_loading":true,"parameters":{"type":"object"}}]}]}
			]}`
		chatSSE := strings.Join([]string{
			`data: {"id":"c1","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_2","function":{"name":"tool_search","arguments":"{\"query\":\"more\"}"}}]}}]}`,
			`data: {"id":"c1","choices":[{"delta":{},"finish_reason":"tool_calls"}]}`,
			`data: [DONE]`,
		}, "\n\n") + "\n\n"
		server := &apiServer{answers: map[string]func(http.ResponseWriter){
			responsesPath:       answer(200, jsonType, `{"id":"bad"}`),
			chatCompletionsPath: answer(200, "text/event-stream", chatSSE),
		}}
		proxy := newProxyWithHandlers(t, config.Config{}, allEndpoints{server}, nil)
		resp, body := postJSON(t, proxy, responsesPath, req, "")
		if resp.StatusCode != http.StatusOK || server.paths() != "/chat/completions" {
			t.Fatalf("status=%d asked=%q body=%s", resp.StatusCode, server.paths(), body)
		}
		var sentChat map[string]any
		if err := json.Unmarshal([]byte(server.bodies[0]), &sentChat); err != nil {
			t.Fatalf("unmarshal chat request: %v", err)
		}
		toolNames := map[string]bool{}
		for _, rawTool := range sentChat["tools"].([]any) {
			toolNames[rawTool.(map[string]any)["function"].(map[string]any)["name"].(string)] = true
		}
		for _, want := range []string{"apply_patch", "tool_search", "mcp__gh__create_issue"} {
			if !toolNames[want] {
				t.Fatalf("chat tools missing %q: %v", want, toolNames)
			}
		}
		for _, want := range []string{`"tool_call_id":"call_t"`, `"reasoning":"PLAN"`, `"reasoning_content":"PLAN"`} {
			if !strings.Contains(server.bodies[0], want) {
				t.Fatalf("chat request missing %s: %s", want, server.bodies[0])
			}
		}
		if !strings.Contains(string(body), `"type":"tool_search_call"`) || !strings.Contains(string(body), `"arguments":{"query":"more"}`) {
			t.Fatalf("streamed response lost tool_search_call: %s", body)
		}
	})

	t.Run("mid-stream context overflow sets context_length_exceeded on response.failed", func(t *testing.T) {
		chatSSE := strings.Join([]string{
			`data: {"id":"c1","choices":[{"delta":{"content":"partial"}}]}`,
			`data: {"error":{"message":"The number of tokens to keep from the initial prompt is greater than the context length."}}`,
		}, "\n\n") + "\n\n"
		server := &apiServer{answers: map[string]func(http.ResponseWriter){
			responsesPath:       answer(404, "text/plain", "not found"),
			chatCompletionsPath: answer(200, "text/event-stream", chatSSE),
		}}
		proxy := newProxyWithHandlers(t, config.Config{}, allEndpoints{server}, nil)
		resp, body := postJSON(t, proxy, responsesPath, `{"model":"q","input":"hi","stream":true}`, "")
		if resp.StatusCode != http.StatusOK || !strings.Contains(string(body), `"type":"response.failed"`) || !strings.Contains(string(body), `"code":"context_length_exceeded"`) {
			t.Fatalf("status=%d body=%s", resp.StatusCode, body)
		}
	})
}
