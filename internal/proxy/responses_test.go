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
