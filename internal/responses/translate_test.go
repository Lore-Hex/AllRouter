package responses

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/Lore-Hex/AllRouter/internal/sse"
)

func decodeJSONMap(t *testing.T, data []byte) map[string]any {
	t.Helper()
	var out map[string]any
	if err := decodeUseNumber(data, &out); err != nil {
		t.Fatalf("decode JSON: %v\nbody: %s", err, data)
	}
	return out
}

func mustTranslateReq(t *testing.T, raw string) (map[string]any, *State) {
	t.Helper()
	chatBytes, state, err := TranslateRequest([]byte(raw))
	if err != nil {
		t.Fatalf("TranslateRequest: %v", err)
	}
	return decodeJSONMap(t, chatBytes), state
}

func mustTranslateResp(t *testing.T, chat, model string, state *State) map[string]any {
	t.Helper()
	out, err := TranslateResponse([]byte(chat), model, state)
	if err != nil {
		t.Fatalf("TranslateResponse: %v", err)
	}
	return decodeJSONMap(t, out)
}

func mustJSONInt(v any) int {
	n, ok := v.(json.Number)
	if !ok {
		return -1
	}
	i, err := n.Int64()
	if err != nil {
		return -1
	}
	return int(i)
}

type sseEvent struct {
	Event string
	Data  map[string]any
}

func parseResponsesSSE(t *testing.T, raw string) []sseEvent {
	t.Helper()
	var events []sseEvent
	scanner := bufio.NewScanner(strings.NewReader(raw))
	scanner.Buffer(make([]byte, 0, 64*1024), 4<<20)
	var curEvent string
	for scanner.Scan() {
		line := scanner.Text()
		if ev, ok := strings.CutPrefix(line, "event: "); ok {
			curEvent = ev
		} else if payload, ok := strings.CutPrefix(line, "data: "); ok {
			var m map[string]any
			if err := decodeUseNumber([]byte(payload), &m); err != nil {
				t.Fatalf("decode SSE data %q: %v", payload, err)
			}
			if curEvent == "" || stringVal(m["type"]) != curEvent {
				t.Fatalf("SSE event header %q != data.type %q", curEvent, m["type"])
			}
			events = append(events, sseEvent{Event: curEvent, Data: m})
			curEvent = ""
		}
	}
	if err := scanner.Err(); err != nil {
		t.Fatalf("scan SSE: %v", err)
	}
	return events
}

func assertSequenceNumbers(t *testing.T, events []sseEvent) {
	t.Helper()
	for i, ev := range events {
		if got := mustJSONInt(ev.Data["sequence_number"]); got != i {
			t.Fatalf("event[%d] (%s) sequence_number = %v, want %d", i, ev.Event, ev.Data["sequence_number"], i)
		}
	}
}

func runStream(t *testing.T, lines []string, model string, state *State) []sseEvent {
	t.Helper()
	var buf bytes.Buffer
	sse := strings.Join(lines, "\n\n") + "\n\n"
	if err := TranslateStream(strings.NewReader(sse), &buf, model, state); err != nil {
		t.Fatalf("TranslateStream: %v", err)
	}
	events := parseResponsesSSE(t, buf.String())
	assertSequenceNumbers(t, events)
	return events
}

func finalStreamOutput(t *testing.T, events []sseEvent) []any {
	t.Helper()
	return events[len(events)-1].Data["response"].(map[string]any)["output"].([]any)
}

func TestTranslateRequestErrors(t *testing.T) {
	tests := []struct {
		name, body, wantSub string
	}{
		{"invalid json", `{not json`, "decode"},
		{"missing model", `{"input":"hi"}`, "model"},
		{"background true", `{"model":"m","input":"hi","background":true}`, "background"},
		{"previous_response_id", `{"model":"m","input":"hi","previous_response_id":"resp_123"}`, "previous_response_id"},
		{"conversation", `{"model":"m","input":"hi","conversation":"conv_123"}`, "conversation"},
		{"item_reference", `{"model":"m","input":[{"type":"item_reference","id":"item_1"}]}`, "item_reference"},
		{"input_file in message", `{"model":"m","input":[{"role":"user","content":[{"type":"input_file","file_id":"f1"}]}]}`, "input_file"},
		{"input_file in tool output", `{"model":"m","input":[{"type":"function_call","call_id":"c1","name":"f","arguments":"{}"},{"type":"function_call_output","call_id":"c1","output":[{"type":"input_file","filename":"a.pdf"}]}]}`, "input_file"},
		{"input_image with file_id only", `{"model":"m","input":[{"role":"user","content":[{"type":"input_image","file_id":"file_1"}]}]}`, "file_id"},
		{"forced hosted web_search", `{"model":"m","input":"hi","tools":[{"type":"web_search"}],"tool_choice":{"type":"web_search"}}`, "web_search"},
		{"forced hosted file_search", `{"model":"m","input":"hi","tools":[{"type":"file_search"}],"tool_choice":{"type":"file_search"}}`, "file_search"},
		{"forced hosted mcp", `{"model":"m","input":"hi","tools":[{"type":"mcp","server_label":"s"}],"tool_choice":{"type":"mcp","server_label":"s"}}`, "mcp"},
		{"required choice with only hosted tools", `{"model":"m","input":"hi","tools":[{"type":"web_search"},{"type":"code_interpreter"}],"tool_choice":"required"}`, "required"},
		{"allowed_tools required with only hosted tools", `{"model":"m","input":"hi","tools":[{"type":"web_search"}],"tool_choice":{"type":"allowed_tools","mode":"required","tools":[{"type":"web_search"}]}}`, "allowed"},
		{"json_schema without schema", `{"model":"m","input":"hi","text":{"format":{"type":"json_schema","name":"bad"}}}`, "schema"},
		{"call missing call_id", `{"model":"m","input":[{"type":"function_call","name":"f"}]}`, "call_id"},
		{"call missing name", `{"model":"m","input":[{"type":"custom_tool_call","call_id":"c1","input":"x"}]}`, "name"},
		{"forced function naming custom tool", `{"model":"m","input":"hi","tools":[{"type":"custom","name":"patch"}],"tool_choice":{"type":"function","name":"patch"}}`, "undeclared"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, _, err := TranslateRequest([]byte(tc.body))
			var re *Error
			if !errors.As(err, &re) || re.HTTPStatus() != 400 {
				t.Fatalf("expected 400 *Error, got %T: %v", err, err)
			}
			if !strings.Contains(strings.ToLower(re.Error()), strings.ToLower(tc.wantSub)) {
				t.Fatalf("error %q does not mention %q", re.Error(), tc.wantSub)
			}
		})
	}
}

func TestTranslateRequestSystemJoiningAndInputItems(t *testing.T) {
	reqJSON := `{
		"model": "qwen",
		"instructions": "Lead instruction.",
		"store": true,
		"unknown_client_flag": {"nested": 123},
		"input": [
			{"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Dev rule 1"}, {"type": "input_text", "text": "Dev rule 2"}]},
			{"type": "message", "role": "system", "content": "Sys rule 3"},
			{"type": "message", "role": "user", "content": [
				{"type": "input_text", "text": "Look at <this> & that"},
				{"type": "input_image", "image_url": "https://example.com/a.png", "detail": "high"},
				{"type": "input_image", "image_url": "data:image/png;base64,AAAA", "detail": "low"}
			]},
			{"type": "reasoning", "summary": [], "encrypted_content": "enc_only_drop_me"},
			{"type": "reasoning", "summary": [{"type": "summary_text", "text": "Thinking about it."}]},
			{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Running checks."}]},
			{"type": "function_call", "call_id": "c1", "name": "run", "arguments": "{\"b\":2, \"a\":1}"},
			{"type": "custom_tool_call", "call_id": "c2", "name": "patch", "input": "diff <a&b>\nline2"},
			{"type": "local_shell_call", "call_id": "c3", "action": {"type": "exec", "command": ["echo", "hi"], "working_directory": "/tmp"}},
			{"type": "function_call_output", "call_id": "c3", "output": "hi\n"},
			{"type": "custom_tool_call_output", "call_id": "c1", "output": [
				{"type": "input_text", "text": "done"},
				{"type": "input_image", "image_url": "data:image/png;base64,BBBB", "detail": "auto"}
			]},
			{"type": "function_call_output", "call_id": "orphan_1", "output": "stray result"},
			{"type": "message", "role": "developer", "content": "Late developer reminder"},
			{"type": "web_search_call", "id": "ws_1", "status": "completed"}
		],
		"tools": [
			{"type": "function", "name": "run", "strict": false, "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}}},
			{"type": "custom", "name": "patch", "description": "Apply a patch", "format": {"type": "grammar", "syntax": "lark", "definition": "start: TEXT"}},
			{"type": "local_shell"},
			{"type": "web_search"}
		]
	}`

	chat, state := mustTranslateReq(t, reqJSON)
	msgs := chat["messages"].([]any)
	// 0: joined leading system, 1: multimodal user, 2: merged assistant (reasoning+text+3 calls),
	// 3-5: tool outputs ordered c1, c2(placeholder), c3, 6: c1 image user msg, 7: orphan user msg, 8: late developer note.
	if len(msgs) != 9 {
		t.Fatalf("len(messages) = %d, want 9: %#v", len(msgs), msgs)
	}

	m0 := msgs[0].(map[string]any)
	wantSys := "Lead instruction.\n\nDev rule 1\nDev rule 2\n\nSys rule 3"
	if m0["role"] != "system" || m0["content"] != wantSys {
		t.Fatalf("msg[0] = %#v, want system %q", m0, wantSys)
	}

	parts1 := msgs[1].(map[string]any)["content"].([]any)
	img1 := parts1[1].(map[string]any)["image_url"].(map[string]any)
	img2 := parts1[2].(map[string]any)["image_url"].(map[string]any)
	if len(parts1) != 3 || parts1[0].(map[string]any)["text"] != "Look at <this> & that" ||
		img1["url"] != "https://example.com/a.png" || img1["detail"] != "high" ||
		img2["url"] != "data:image/png;base64,AAAA" || img2["detail"] != "low" {
		t.Fatalf("msg[1] parts = %#v", parts1)
	}

	m2 := msgs[2].(map[string]any)
	tcs := m2["tool_calls"].([]any)
	if m2["role"] != "assistant" || m2["content"] != "Running checks." || m2["reasoning_content"] != "Thinking about it." || len(tcs) != 3 {
		t.Fatalf("msg[2] = %#v", m2)
	}
	if tcs[0].(map[string]any)["function"].(map[string]any)["arguments"] != `{"b":2, "a":1}` {
		t.Fatalf("tc0 args not preserved byte-for-byte: %#v", tcs[0])
	}
	var tc1Args map[string]any
	if err := json.Unmarshal([]byte(tcs[1].(map[string]any)["function"].(map[string]any)["arguments"].(string)), &tc1Args); err != nil || tc1Args["input"] != "diff <a&b>\nline2" {
		t.Fatalf("tc1 args = %#v", tcs[1])
	}
	if tcs[2].(map[string]any)["function"].(map[string]any)["name"] != "local_shell" {
		t.Fatalf("tc2 = %#v", tcs[2])
	}

	m3, m4, m5 := msgs[3].(map[string]any), msgs[4].(map[string]any), msgs[5].(map[string]any)
	if m3["role"] != "tool" || m3["tool_call_id"] != "c1" || m3["content"] != "done" ||
		m4["role"] != "tool" || m4["tool_call_id"] != "c2" || stringVal(m4["content"]) == "" ||
		m5["role"] != "tool" || m5["tool_call_id"] != "c3" || m5["content"] != "hi\n" {
		t.Fatalf("tool msgs = %#v %#v %#v", m3, m4, m5)
	}

	imgParts := msgs[6].(map[string]any)["content"].([]any)
	if msgs[6].(map[string]any)["role"] != "user" || len(imgParts) != 1 || imgParts[0].(map[string]any)["image_url"].(map[string]any)["url"] != "data:image/png;base64,BBBB" {
		t.Fatalf("msg[6] = %#v", msgs[6])
	}
	if m7 := msgs[7].(map[string]any); m7["role"] != "user" || !strings.Contains(stringVal(m7["content"]), "stray result") {
		t.Fatalf("msg[7] = %#v", m7)
	}
	if m8 := msgs[8].(map[string]any); m8["role"] != "user" || !strings.Contains(strings.ToLower(stringVal(m8["content"])), "system note") || !strings.Contains(stringVal(m8["content"]), "Late developer reminder") {
		t.Fatalf("msg[8] = %#v", m8)
	}

	tools := chat["tools"].([]any)
	if len(tools) != 3 {
		t.Fatalf("len(tools) = %d, want 3", len(tools))
	}
	if _, hasStrict := tools[0].(map[string]any)["function"].(map[string]any)["strict"]; hasStrict {
		t.Fatalf("strict:false was not stripped")
	}
	patchFn := tools[1].(map[string]any)["function"].(map[string]any)
	if !strings.Contains(stringVal(patchFn["description"]), "start: TEXT") || !strings.Contains(stringVal(patchFn["description"]), "lark") ||
		patchFn["parameters"].(map[string]any)["properties"].(map[string]any)["input"].(map[string]any)["type"] != "string" {
		t.Fatalf("custom tool = %#v", patchFn)
	}
	// local_shell tool offers only command, working_directory, and timeout_ms.
	shellProps := tools[2].(map[string]any)["function"].(map[string]any)["parameters"].(map[string]any)["properties"].(map[string]any)
	if len(shellProps) != 3 || shellProps["command"].(map[string]any)["type"] != "array" || shellProps["working_directory"] == nil || shellProps["timeout_ms"] == nil {
		t.Fatalf("local_shell properties = %#v, want only command, working_directory, timeout_ms", shellProps)
	}

	resp := mustTranslateResp(t, `{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}`, "qwen", state)
	if resp["store"] != false {
		t.Fatalf("store = %v, want false", resp["store"])
	}
}

func TestTranslateRequestReasoningAndHostedDrop(t *testing.T) {
	chat, _ := mustTranslateReq(t, `{
		"model": "m",
		"input": [
			{"type": "reasoning", "content": [{"type": "reasoning_text", "text": "deep thought"}]},
			{"type": "message", "role": "assistant", "content": "answer"},
			{"type": "message", "role": "user", "content": "next"},
			{"type": "reasoning", "summary": [], "encrypted_content": "opaque"},
			{"type": "message", "role": "assistant", "content": "second answer"}
		]
	}`)
	msgs := chat["messages"].([]any)
	if len(msgs) != 3 || msgs[0].(map[string]any)["reasoning_content"] != "deep thought" {
		t.Fatalf("messages = %#v", msgs)
	}
	if _, hasRC := msgs[2].(map[string]any)["reasoning_content"]; hasRC {
		t.Fatalf("encrypted-only reasoning not dropped: %#v", msgs[2])
	}

	hostedChat, _ := mustTranslateReq(t, `{
		"model": "m", "input": "hello", "tool_choice": "auto", "parallel_tool_calls": true,
		"tools": [
			{"type": "web_search"}, {"type": "web_search_preview"}, {"type": "image_generation"},
			{"type": "file_search"}, {"type": "code_interpreter"}, {"type": "mcp", "server_label": "gh"},
			{"type": "future_hosted_tool"}
		]
	}`)
	for _, field := range []string{"tools", "tool_choice", "parallel_tool_calls"} {
		if _, ok := hostedChat[field]; ok {
			t.Fatalf("expected %q omitted when no callable tools remain: %#v", field, hostedChat)
		}
	}
}

func TestTranslateRequestToolChoicesAndOptions(t *testing.T) {
	baseTools := `[
		{"type": "function", "name": "top_fn", "strict": true, "parameters": {"type": "object", "properties": {}, "additionalProperties": false}},
		{"type": "namespace", "name": "ns", "description": "NS desc", "tools": [{"type": "function", "name": "inner_fn", "parameters": {"type": "object", "properties": {}}}]},
		{"type": "custom", "name": "apply_patch"},
		{"type": "local_shell"},
		{"type": "web_search"}
	]`
	allTools := []string{"top_fn", "ns__inner_fn", "apply_patch", "local_shell"}
	forced := func(name string) map[string]any {
		return map[string]any{"type": "function", "function": map[string]any{"name": name}}
	}

	tests := []struct {
		name       string
		toolChoice string
		wantChoice any
		wantTools  []string
	}{
		{"auto", `"auto"`, "auto", allTools},
		{"none", `"none"`, "none", allTools},
		{"required", `"required"`, "required", allTools},
		{"named top function", `{"type":"function","name":"top_fn"}`, forced("top_fn"), allTools},
		{"named namespaced function", `{"type":"function","namespace":"ns","name":"inner_fn"}`, forced("ns__inner_fn"), allTools},
		{"named custom tool", `{"type":"custom","name":"apply_patch"}`, forced("apply_patch"), allTools},
		{"local_shell", `{"type":"local_shell"}`, forced("local_shell"), allTools},
		{"allowed_tools subset", `{"type":"allowed_tools","mode":"required","tools":[{"type":"function","namespace":"ns","name":"inner_fn"},{"type":"custom","name":"apply_patch"},{"type":"web_search"}]}`, "required", []string{"ns__inner_fn", "apply_patch"}},
		{"allowed_tools hosted only", `{"type":"allowed_tools","mode":"auto","tools":[{"type":"web_search"}]}`, nil, nil},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			chat, _ := mustTranslateReq(t, `{"model":"m","input":"hi","tools":`+baseTools+`,"tool_choice":`+tc.toolChoice+`}`)
			if !reflect.DeepEqual(chat["tool_choice"], tc.wantChoice) {
				t.Fatalf("tool_choice = %#v, want %#v", chat["tool_choice"], tc.wantChoice)
			}
			var gotNames []string
			if rawTools, ok := chat["tools"].([]any); ok {
				for _, item := range rawTools {
					gotNames = append(gotNames, item.(map[string]any)["function"].(map[string]any)["name"].(string))
				}
			}
			if !reflect.DeepEqual(gotNames, tc.wantTools) {
				t.Fatalf("tool names = %v, want %v", gotNames, tc.wantTools)
			}
			if len(tc.wantTools) > 0 && tc.wantTools[0] == "top_fn" {
				if chat["tools"].([]any)[0].(map[string]any)["function"].(map[string]any)["strict"] != true {
					t.Fatalf("strict:true was not kept")
				}
			}
		})
	}
}

func TestTranslateRequestOptionsAndNumbers(t *testing.T) {
	chat, state := mustTranslateReq(t, `{
		"model": "m", "input": "hi", "stream": true, "max_output_tokens": 512,
		"temperature": 0.25, "top_p": 0.9, "seed": 9007199254740993,
		"stop": ["END", "STOP"], "user": "u_42", "top_logprobs": 3,
		"reasoning": {"effort": "high", "summary": "auto"},
		"text": {"format": {"type": "json_schema", "name": "answer", "description": "structured", "strict": true,
			"schema": {"type": "object", "properties": {"id": {"type": "integer", "maximum": 9007199254740993}}}}},
		"metadata": {"trace": "abc", "big": 9007199254740993}
	}`)
	if chat["max_tokens"] != json.Number("512") || chat["seed"] != json.Number("9007199254740993") ||
		chat["temperature"] != json.Number("0.25") || chat["top_p"] != json.Number("0.9") ||
		chat["reasoning_effort"] != "high" || chat["user"] != "u_42" ||
		!reflect.DeepEqual(chat["stop"], []any{"END", "STOP"}) ||
		chat["stream_options"].(map[string]any)["include_usage"] != true {
		t.Fatalf("options mismatch: %#v", chat)
	}
	if _, hasTopLP := chat["top_logprobs"]; hasTopLP {
		t.Fatalf("top_logprobs must not be sent to chat completions: %#v", chat)
	}
	if _, hasLP := chat["logprobs"]; hasLP {
		t.Fatalf("logprobs must not be sent to chat completions: %#v", chat)
	}
	js := chat["response_format"].(map[string]any)["json_schema"].(map[string]any)
	schemaMax := js["schema"].(map[string]any)["properties"].(map[string]any)["id"].(map[string]any)["maximum"]
	if js["name"] != "answer" || js["strict"] != true || js["description"] != "structured" || schemaMax != json.Number("9007199254740993") {
		t.Fatalf("json_schema = %#v", js)
	}

	joChat, _ := mustTranslateReq(t, `{"model":"m","input":"hi","text":{"format":{"type":"json_object"}}}`)
	if !reflect.DeepEqual(joChat["response_format"], map[string]any{"type": "json_object"}) {
		t.Fatalf("json_object response_format = %#v", joChat["response_format"])
	}

	resp := mustTranslateResp(t, `{"choices":[{"message":{"content":"{}"},"finish_reason":"stop"}]}`, "visible-m", state)
	if resp["metadata"].(map[string]any)["big"] != json.Number("9007199254740993") {
		t.Fatalf("echoed metadata = %#v", resp["metadata"])
	}
	if _, hasTopLP := resp["top_logprobs"]; hasTopLP {
		t.Fatalf("top_logprobs must not be echoed on translated response: %#v", resp)
	}
}

func TestNamespaceNameConstraintsAndFuzzyResolution(t *testing.T) {
	longNS, longFn := strings.Repeat("a", 45), strings.Repeat("b", 45)
	chat, state := mustTranslateReq(t, `{
		"model": "m", "input": "hi",
		"tools": [
			{"type": "function", "name": "collision__fn"},
			{"type": "namespace", "name": "collision", "tools": [{"type": "function", "name": "fn"}]},
			{"type": "namespace", "name": "`+longNS+`", "tools": [{"type": "function", "name": "`+longFn+`"}]},
			{"type": "namespace", "name": "my.ns/v1", "tools": [{"type": "function", "name": "do:work"}]},
			{"type": "namespace", "name": "alpha", "tools": [{"type": "function", "name": "dup"}, {"type": "function", "name": "unique_fn"}]},
			{"type": "namespace", "name": "beta", "tools": [{"type": "function", "name": "dup"}]}
		]
	}`)
	tools := chat["tools"].([]any)
	seen := map[string]bool{}
	sentNames := make([]string, len(tools))
	for i, item := range tools {
		name := item.(map[string]any)["function"].(map[string]any)["name"].(string)
		sentNames[i] = name
		if !isValidToolName(name) || seen[name] {
			t.Fatalf("invalid or duplicate chat tool name %q", name)
		}
		seen[name] = true
	}
	if sentNames[0] != "collision__fn" {
		t.Fatalf("top-level tool renamed unexpectedly: %q", sentNames[0])
	}

	// Exact round-trip, unique bare name, ambiguous bare name, and case/separator normalization (. / : -).
	cases := []struct{ called, ns, name string }{
		{sentNames[1], "collision", "fn"},
		{sentNames[2], longNS, longFn},
		{sentNames[3], "my.ns/v1", "do:work"},
		{"unique_fn", "alpha", "unique_fn"},
		{"dup", "", "dup"},
		{"DUP", "", "DUP"},
		{"ALPHA.UNIQUE_FN", "alpha", "unique_fn"},
		{"alpha/unique_fn", "alpha", "unique_fn"},
		{"alpha:unique_fn", "alpha", "unique_fn"},
		{"alpha-unique_fn", "alpha", "unique_fn"},
		{"ALPHA.DUP", "alpha", "dup"},
	}
	tcs := make([]map[string]any, len(cases))
	for i, c := range cases {
		tcs[i] = map[string]any{"id": "c", "type": "function", "function": map[string]any{"name": c.called, "arguments": "{}"}}
	}
	rawChatResp, _ := marshalJSON(map[string]any{"choices": []any{map[string]any{"finish_reason": "tool_calls", "message": map[string]any{"tool_calls": tcs}}}})
	output := mustTranslateResp(t, string(rawChatResp), "m", state)["output"].([]any)
	for i, c := range cases {
		item := output[i].(map[string]any)
		if stringVal(item["namespace"]) != c.ns || stringVal(item["name"]) != c.name {
			t.Fatalf("called %q -> (%q, %q), want (%q, %q)", c.called, item["namespace"], item["name"], c.ns, c.name)
		}
	}
}

func TestTranslateResponseShapesAndFinishReasons(t *testing.T) {
	_, state := mustTranslateReq(t, `{
		"model": "m", "instructions": "Be brief.", "input": "hi",
		"temperature": 0.5, "top_p": 0.8, "max_output_tokens": 100,
		"parallel_tool_calls": false, "reasoning": {"effort": "medium", "summary": "auto"},
		"metadata": {"k": "v"},
		"tools": [{"type": "function", "name": "f1"}, {"type": "custom", "name": "c1"}, {"type": "local_shell"}]
	}`)

	tests := []struct {
		name, chatResp, wantStatus, wantIncomplete, wantReasoning string
		wantTypes                                                 []string
	}{
		{
			name: "reasoning_content + text + all tool kinds + shell string command",
			chatResp: `{"id":"chatcmpl-1","created":1700000000,"choices":[{"finish_reason":"tool_calls","message":{` +
				`"reasoning_content":"step one","content":"hello","tool_calls":[` +
				`{"id":"","type":"function","function":{"name":"f1","arguments":{"x":1}}},` +
				`{"id":"call_c","type":"function","function":{"name":"c1","arguments":"{\"input\":\"plain\\ntext\"}"}},` +
				`{"id":"call_s1","type":"function","function":{"name":"local_shell","arguments":"{\"command\":[\"ls\",\"-l\"],\"working_directory\":\"/tmp\"}"}},` +
				`{"id":"call_s2","type":"function","function":{"name":"local_shell","arguments":"{\"command\":\"ls -la\"}"}}` +
				`]}}],"usage":{"prompt_tokens":100,"completion_tokens":40,"total_tokens":140,"prompt_tokens_details":{"cached_tokens":30},"completion_tokens_details":{"reasoning_tokens":12}}}`,
			wantStatus: "completed", wantReasoning: "step one",
			wantTypes: []string{"reasoning", "message", "function_call", "custom_tool_call", "local_shell_call", "local_shell_call"},
		},
		{
			name:           "reasoning field and length incomplete",
			chatResp:       `{"choices":[{"finish_reason":"length","message":{"reasoning":"thought","content":"cut off"}}]}`,
			wantStatus:     "incomplete",
			wantIncomplete: "max_output_tokens",
			wantReasoning:  "thought",
			wantTypes:      []string{"reasoning", "message"},
		},
		{
			name:           "thinking field and content_filter incomplete",
			chatResp:       `{"choices":[{"finish_reason":"content_filter","message":{"thinking":"hmm","content":"filtered"}}]}`,
			wantStatus:     "incomplete",
			wantIncomplete: "content_filter",
			wantReasoning:  "hmm",
			wantTypes:      []string{"reasoning", "message"},
		},
	}

	requiredKeys := []string{
		"id", "object", "created_at", "completed_at", "status", "model", "output", "usage",
		"tools", "tool_choice", "parallel_tool_calls", "instructions", "text", "reasoning",
		"metadata", "temperature", "top_p", "max_output_tokens", "store", "error",
		"incomplete_details", "previous_response_id", "truncation", "background",
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			resp := mustTranslateResp(t, tc.chatResp, "visible/model", state)
			for _, key := range requiredKeys {
				if _, ok := resp[key]; !ok {
					t.Fatalf("missing required field %q", key)
				}
			}
			if resp["object"] != "response" || resp["model"] != "visible/model" || resp["status"] != tc.wantStatus ||
				resp["instructions"] != "Be brief." || resp["parallel_tool_calls"] != false || resp["store"] != false {
				t.Fatalf("response header/echoed mismatch: %#v", resp)
			}
			if tc.wantIncomplete != "" {
				if resp["incomplete_details"].(map[string]any)["reason"] != tc.wantIncomplete || resp["completed_at"] != nil {
					t.Fatalf("incomplete mismatch: %#v", resp)
				}
			} else if resp["completed_at"] == nil {
				t.Fatalf("completed_at should be set on completed")
			}

			items := resp["output"].([]any)
			var gotTypes []string
			for _, rawItem := range items {
				gotTypes = append(gotTypes, rawItem.(map[string]any)["type"].(string))
			}
			if !reflect.DeepEqual(gotTypes, tc.wantTypes) {
				t.Fatalf("output types = %v, want %v", gotTypes, tc.wantTypes)
			}
			part := items[0].(map[string]any)["summary"].([]any)[0].(map[string]any)
			if part["type"] != "summary_text" || part["text"] != tc.wantReasoning {
				t.Fatalf("reasoning summary = %#v", part)
			}
			if tc.wantIncomplete == "" {
				usage := resp["usage"].(map[string]any)
				if usage["input_tokens"] != json.Number("100") || usage["input_tokens_details"].(map[string]any)["cached_tokens"] != json.Number("30") ||
					usage["output_tokens"] != json.Number("40") || usage["output_tokens_details"].(map[string]any)["reasoning_tokens"] != json.Number("12") ||
					usage["total_tokens"] != json.Number("140") {
					t.Fatalf("usage = %#v", usage)
				}
				fc := items[2].(map[string]any)
				if stringVal(fc["call_id"]) == "" || fc["arguments"] != `{"x":1}` {
					t.Fatalf("fc = %#v", fc)
				}
				ctc := items[3].(map[string]any)
				if ctc["input"] != "plain\ntext" || ctc["name"] != "c1" {
					t.Fatalf("ctc = %#v", ctc)
				}
				act1 := items[4].(map[string]any)["action"].(map[string]any)
				if act1["type"] != "exec" || !reflect.DeepEqual(act1["command"], []any{"ls", "-l"}) || act1["working_directory"] != "/tmp" {
					t.Fatalf("lsh1 action = %#v", act1)
				}
				act2 := items[5].(map[string]any)["action"].(map[string]any)
				if !reflect.DeepEqual(act2["command"], []any{"bash", "-lc", "ls -la"}) {
					t.Fatalf("lsh2 string command = %#v, want [bash -lc ls -la]", act2["command"])
				}
			}
		})
	}
}

func TestTranslateStreamIncrementalAndNothingBeforeServerSends(t *testing.T) {
	inR, inW := io.Pipe()
	outR, outW := io.Pipe()

	done := make(chan error, 1)
	go func() {
		err := TranslateStream(inR, outW, "m", nil)
		_ = outW.Close()
		done <- err
	}()

	outBytes := make(chan []byte, 16)
	go func() {
		buf := make([]byte, 8192)
		for {
			n, err := outR.Read(buf)
			if n > 0 {
				cp := append([]byte(nil), buf[:n]...)
				outBytes <- cp
			}
			if err != nil {
				close(outBytes)
				return
			}
		}
	}()

	// Keepalive and malformed line must not commit output yet.
	_, _ = io.WriteString(inW, ": keepalive\n\ndata: {broken\n\n")
	_, _ = io.WriteString(inW, "data: {\"id\":\"1\",\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n")
	var got strings.Builder
	for !strings.Contains(got.String(), `"delta":"Hello"`) {
		chunk, ok := <-outBytes
		if !ok {
			t.Fatalf("output closed before first delta; got: %s", got.String())
		}
		got.Write(chunk)
	}
	if strings.Contains(got.String(), "response.completed") {
		t.Fatalf("completed arrived prematurely")
	}

	_, _ = io.WriteString(inW, "data: {\"id\":\"1\",\"choices\":[{\"delta\":{\"content\":\" world\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
	_ = inW.Close()
	for chunk := range outBytes {
		got.Write(chunk)
	}
	if err := <-done; err != nil {
		t.Fatalf("TranslateStream error: %v", err)
	}

	events := parseResponsesSSE(t, got.String())
	assertSequenceNumbers(t, events)
	wantOrder := []string{
		"response.created", "response.in_progress", "response.output_item.added",
		"response.content_part.added", "response.output_text.delta", "response.output_text.delta",
		"response.output_text.done", "response.content_part.done", "response.output_item.done",
		"response.completed",
	}
	var gotOrder []string
	for _, ev := range events {
		gotOrder = append(gotOrder, ev.Event)
	}
	if !reflect.DeepEqual(gotOrder, wantOrder) {
		t.Fatalf("event order = %v, want %v", gotOrder, wantOrder)
	}
}

func TestTranslateStreamInterleavedParallelToolCallsAndQuirks(t *testing.T) {
	_, state := mustTranslateReq(t, `{
		"model": "m", "stream": true, "input": "go",
		"tools": [
			{"type": "namespace", "name": "goals", "tools": [{"type": "function", "name": "create_goal"}]},
			{"type": "function", "name": "exec"},
			{"type": "local_shell"}
		]
	}`)

	events := runStream(t, []string{
		`data: {"id":"c1","choices":[{"delta":{"role":"assistant","content":""}}]}`,
		`data: {not json at all`,
		`data: `,
		`data: {"id":"c1","choices":[{"delta":{"thinking":"plan "}}]}`,
		`data: {"id":"c1","choices":[{"delta":{"thinking":"now"}}]}`,
		`data: {"id":"c1","choices":[{"delta":{"content":"Working..."}}]}`,
		`data: {"id":"c1","choices":[{"delta":{"tool_calls":[{"index":0,"id":"","function":{"name":"create_goal","arguments":"{\"obj"}}]}}]}`,
		`data: {"id":"c1","choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_exec","function":{"name":"exec","arguments":{"cmd":"ls"}}}]}}]}`,
		`data: {"id":"c1","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\":\"ship\"}"}}]}}]}`,
		`data: {"id":"c1","choices":[{"delta":{"tool_calls":[{"id":"call_sh","function":{"name":"local_shell","arguments":"{\"command\":\"pwd && ls\"}"}}]}}]}`,
		`data: {"id":"c1","choices":[{"delta":{},"finish_reason":"tool_calls"}]}`,
		`data: {"id":"c1","choices":[],"usage":{"prompt_tokens":20,"completion_tokens":15,"total_tokens":35,"prompt_tokens_details":{"cached_tokens":5},"completion_tokens_details":{"reasoning_tokens":4}}}`,
		`data: [DONE]`,
	}, "vis-model", state)

	var streamedDone []any
	addedIDs := map[int]string{}
	for _, ev := range events {
		switch ev.Event {
		case "response.output_item.added":
			addedIDs[mustJSONInt(ev.Data["output_index"])] = ev.Data["item"].(map[string]any)["id"].(string)
		case "response.output_item.done":
			idx := mustJSONInt(ev.Data["output_index"])
			item := ev.Data["item"].(map[string]any)
			if addedIDs[idx] != item["id"].(string) {
				t.Fatalf("output_index %d id mismatch: added=%q done=%q", idx, addedIDs[idx], item["id"])
			}
			streamedDone = append(streamedDone, item)
		}
	}
	if events[len(events)-1].Event != "response.completed" {
		t.Fatalf("last event = %q", events[len(events)-1].Event)
	}
	finalOut := finalStreamOutput(t, events)
	if !reflect.DeepEqual(finalOut, streamedDone) || len(finalOut) != 5 {
		t.Fatalf("final output mismatch: len=%d\nfinal:    %#v\nstreamed: %#v", len(finalOut), finalOut, streamedDone)
	}
	if finalOut[0].(map[string]any)["summary"].([]any)[0].(map[string]any)["text"] != "plan now" ||
		finalOut[1].(map[string]any)["content"].([]any)[0].(map[string]any)["text"] != "Working..." {
		t.Fatalf("leading items = %#v", finalOut[:2])
	}
	it2, it3, it4 := finalOut[2].(map[string]any), finalOut[3].(map[string]any), finalOut[4].(map[string]any)
	if it2["namespace"] != "goals" || it2["name"] != "create_goal" || stringVal(it2["call_id"]) == "" || it2["arguments"] != `{"obj":"ship"}` {
		t.Fatalf("item[2] = %#v", it2)
	}
	if it3["call_id"] != "call_exec" || it3["arguments"] != `{"cmd":"ls"}` {
		t.Fatalf("item[3] = %#v", it3)
	}
	if it4["type"] != "local_shell_call" || !reflect.DeepEqual(it4["action"].(map[string]any)["command"], []any{"bash", "-lc", "pwd && ls"}) {
		t.Fatalf("item[4] = %#v", it4)
	}
}

func TestTranslateStreamToolSlotQuirks(t *testing.T) {
	t.Run("parallel calls reusing index 0 with distinct ids", func(t *testing.T) {
		events := runStream(t, []string{
			`data: {"id":"1","choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"first","arguments":"{\"a\":1}"}}]}}]}`,
			`data: {"id":"1","choices":[{"delta":{"tool_calls":[{"index":0,"id":"c2","function":{"name":"second","arguments":"{\"b\":"}}]}}]}`,
			`data: {"id":"1","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"2}"}}]}}]}`,
			`data: {"id":"1","choices":[{"delta":{},"finish_reason":"tool_calls"}]}`,
			`data: [DONE]`,
		}, "m", nil)
		out := finalStreamOutput(t, events)
		if len(out) != 2 {
			t.Fatalf("len(output) = %d, want 2: %#v", len(out), out)
		}
		if c0 := out[0].(map[string]any); c0["call_id"] != "c1" || c0["name"] != "first" || c0["arguments"] != `{"a":1}` {
			t.Fatalf("call 0 = %#v", c0)
		}
		if c1 := out[1].(map[string]any); c1["call_id"] != "c2" || c1["name"] != "second" || c1["arguments"] != `{"b":2}` {
			t.Fatalf("call 1 = %#v", c1)
		}
	})

	t.Run("parallel calls reusing index 0 without ids after complete json", func(t *testing.T) {
		events := runStream(t, []string{
			`data: {"id":"1","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"first","arguments":"{\"a\":1}"}}]}}]}`,
			`data: {"id":"1","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"second","arguments":"{\"b\":"}}]}}]}`,
			`data: {"id":"1","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"2}"}}]}}]}`,
			`data: {"id":"1","choices":[{"delta":{},"finish_reason":"tool_calls"}]}`,
			`data: [DONE]`,
		}, "m", nil)
		out := finalStreamOutput(t, events)
		if len(out) != 2 || out[0].(map[string]any)["name"] != "first" || out[0].(map[string]any)["arguments"] != `{"a":1}` ||
			out[1].(map[string]any)["name"] != "second" || out[1].(map[string]any)["arguments"] != `{"b":2}` {
			t.Fatalf("output = %#v", out)
		}
	})

	t.Run("repeated same id and name in every chunk stays one call", func(t *testing.T) {
		events := runStream(t, []string{
			`data: {"id":"1","choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"lookup","arguments":"{\"q\":"}}]}}]}`,
			`data: {"id":"1","choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"lookup","arguments":"\"go\"}"}}]}}]}`,
			`data: {"id":"1","choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"lookup","arguments":""}}]}}]}`,
			`data: {"id":"1","choices":[{"delta":{},"finish_reason":"tool_calls"}]}`,
			`data: [DONE]`,
		}, "m", nil)
		out := finalStreamOutput(t, events)
		if len(out) != 1 || out[0].(map[string]any)["call_id"] != "c1" || out[0].(map[string]any)["name"] != "lookup" || out[0].(map[string]any)["arguments"] != `{"q":"go"}` {
			t.Fatalf("output = %#v", out)
		}
	})

	t.Run("missing index and id with continuation and second call, no DONE", func(t *testing.T) {
		events := runStream(t, []string{
			`data: {"id":"1","choices":[{"delta":{"tool_calls":[{"function":{"name":"first","arguments":"{\"a\":"}}]}}]}`,
			`data: {"id":"1","choices":[{"delta":{"tool_calls":[{"function":{"arguments":"1}"}}]}}]}`,
			`data: {"id":"1","choices":[{"delta":{"tool_calls":[{"function":{"name":"second","arguments":{"b":2}}}]}}]}`,
			`data: {"id":"1","choices":[{"delta":{},"finish_reason":"tool_calls"}]}`,
		}, "m", nil)
		out := finalStreamOutput(t, events)
		if len(out) != 2 || out[0].(map[string]any)["name"] != "first" || out[0].(map[string]any)["arguments"] != `{"a":1}` ||
			out[1].(map[string]any)["name"] != "second" || out[1].(map[string]any)["arguments"] != `{"b":2}` {
			t.Fatalf("output = %#v", out)
		}
	})

	t.Run("tool id before name and DONE only", func(t *testing.T) {
		events := runStream(t, []string{
			`data: {"id":"1","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_late","function":{"name":"","arguments":""}}]}}]}`,
			`data: {"id":"1","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"delayed","arguments":"{\"ok\":true}"}}]}}]}`,
			`data: [DONE]`,
		}, "m", nil)
		out := finalStreamOutput(t, events)
		if len(out) != 1 || out[0].(map[string]any)["call_id"] != "call_late" || out[0].(map[string]any)["name"] != "delayed" {
			t.Fatalf("output = %#v", out)
		}
	})

	t.Run("invalid non-streaming response returns 502", func(t *testing.T) {
		_, err := TranslateResponse([]byte(`not json`), "m", nil)
		var re *Error
		if !errors.As(err, &re) || re.HTTPStatus() != 502 {
			t.Fatalf("expected 502 *Error, got %T: %v", err, err)
		}
	})
}

func TestTranslateStreamCustomToolSplitEveryByte(t *testing.T) {
	_, state := mustTranslateReq(t, `{"model":"m","stream":true,"input":"edit","tools":[{"type":"custom","name":"apply_patch"}]}`)

	// Includes escaped quotes, \\\\, trailing \\" before closing quote, control escapes,
	// BMP \u0041, UTF-16 surrogate pair (\uD83D\uDE00 = 😀), and raw multi-byte UTF-8 (🚀).
	rawArgs := `{ "input" : "line1\nline2\t\"quoted\"\\\\slash\/\b\f\r\u0041\uD83D\uDE00🚀\\"}`
	wantPlain := "line1\nline2\t\"quoted\"\\\\slash/\b\f\rA😀🚀\\"

	t.Run("full stream every byte", func(t *testing.T) {
		asciiArgs := `{ "input" : "line1\nline2\t\"quoted\"\\\\slash\/\b\f\r\u0041\uD83D\uDE00\uD83D\uDE80\\"}`
		lines := []string{`data: {"id":"c1","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_p","function":{"name":"apply_patch","arguments":""}}]}}]}`}
		for i := 0; i < len(asciiArgs); i++ {
			enc, _ := marshalJSON(asciiArgs[i : i+1])
			lines = append(lines, `data: {"id":"c1","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":`+string(enc)+`}}]}}]}`)
		}
		lines = append(lines, `data: {"id":"c1","choices":[{"delta":{},"finish_reason":"tool_calls"}]}`, `data: [DONE]`)
		events := runStream(t, lines, "m", state)

		var deltas strings.Builder
		deltaCount := 0
		var doneInput, itemInput string
		for _, ev := range events {
			switch ev.Event {
			case "response.custom_tool_call_input.delta":
				deltas.WriteString(ev.Data["delta"].(string))
				deltaCount++
			case "response.custom_tool_call_input.done":
				doneInput = ev.Data["input"].(string)
			case "response.output_item.done":
				itemInput = ev.Data["item"].(map[string]any)["input"].(string)
			}
		}
		if deltaCount < 5 || deltas.String() != wantPlain || doneInput != wantPlain || itemInput != wantPlain {
			t.Fatalf("deltas(%d)=%q done=%q item=%q want=%q", deltaCount, deltas.String(), doneInput, itemInput, wantPlain)
		}
	})

	t.Run("decoder every byte and 2-part split with multibyte utf8", func(t *testing.T) {
		var dec customInputDecoder
		var got strings.Builder
		for i := 0; i < len(rawArgs); i++ {
			got.WriteString(dec.Write(rawArgs[i : i+1]))
		}
		tail, final := dec.Finish(rawArgs)
		if tail != "" || got.String() != wantPlain || final != wantPlain {
			t.Fatalf("byte-by-byte: streamed=%q tail=%q final=%q want=%q", got.String(), tail, final, wantPlain)
		}
		for split := 1; split < len(rawArgs); split++ {
			var d customInputDecoder
			out := d.Write(rawArgs[:split]) + d.Write(rawArgs[split:])
			tl, fn := d.Finish(rawArgs)
			if out+tl != wantPlain || fn != wantPlain {
				t.Fatalf("split=%d: out=%q final=%q want=%q", split, out+tl, fn, wantPlain)
			}
		}
	})

	t.Run("fallback and unpaired surrogates", func(t *testing.T) {
		// Non-leading "input" and non-JSON stream nothing and decode at Finish.
		for _, tc := range []struct{ raw, want string }{
			{`{"meta":"a\"b\\}","nested":{"input":"wrong"},"input":"ok\n"}`, "ok\n"},
			{"not json at all", "not json at all"},
		} {
			var d customInputDecoder
			var streamed strings.Builder
			for i := 0; i < len(tc.raw); i++ {
				streamed.WriteString(d.Write(tc.raw[i : i+1]))
			}
			tl, fn := d.Finish(tc.raw)
			if streamed.Len() != 0 || tl != tc.want || fn != tc.want {
				t.Fatalf("fallback %q: streamed=%q tl=%q fn=%q want=%q", tc.raw, streamed.String(), tl, fn, tc.want)
			}
		}
		for _, tc := range []struct{ raw, want string }{
			{`{"input":"\uD83D\n"}`, "\uFFFD\n"},
			{`{"input":"\uD83D\uD83D\uDE00"}`, "\uFFFD😀"},
		} {
			var d customInputDecoder
			var got strings.Builder
			for i := 0; i < len(tc.raw); i++ {
				got.WriteString(d.Write(tc.raw[i : i+1]))
			}
			tl, fn := d.Finish(tc.raw)
			got.WriteString(tl)
			if got.String() != tc.want || fn != tc.want {
				t.Fatalf("surrogate %q: got=%q fn=%q want=%q", tc.raw, got.String(), fn, tc.want)
			}
		}
	})
}

type failAfterReader struct {
	first string
	sent  bool
	err   error
}

func (f *failAfterReader) Read(p []byte) (int, error) {
	if !f.sent {
		f.sent = true
		return copy(p, f.first), nil
	}
	return 0, f.err
}

func TestTranslateStreamFailureCasesAndBounds(t *testing.T) {
	tests := []struct {
		name   string
		reader io.Reader
	}{
		{"early EOF after delta", strings.NewReader("data: {\"id\":\"1\",\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n")},
		{"empty stream EOF", strings.NewReader("")},
		{"read error mid-stream", &failAfterReader{first: "data: {\"id\":\"1\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n", err: errors.New("connection reset")}},
		{"line exceeds 1 MiB", strings.NewReader("data: {\"id\":\"1\",\"choices\":[{\"delta\":{\"content\":\"" + strings.Repeat("a", maxSSELineBytes+10) + "\"}}]}\n\n")},
		{"in-stream error chunk", strings.NewReader("data: {\"error\":{\"message\":\"upstream crashed\"}}\n\n")},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var buf bytes.Buffer
			if err := TranslateStream(tc.reader, &buf, "m", nil); err == nil {
				t.Fatalf("expected error, got nil")
			}
			events := parseResponsesSSE(t, buf.String())
			if len(events) == 0 {
				t.Fatalf("expected response.failed event")
			}
			assertSequenceNumbers(t, events)
			for _, ev := range events {
				if ev.Event == "response.completed" || ev.Event == "response.incomplete" {
					t.Fatalf("failed stream must never look complete: saw %q", ev.Event)
				}
			}
			last := events[len(events)-1]
			resp := last.Data["response"].(map[string]any)
			if last.Event != "response.failed" || resp["status"] != "failed" || resp["error"] == nil {
				t.Fatalf("last event = %q resp = %#v", last.Event, resp)
			}
		})
	}

	t.Run("tool args bounded under 8 MiB", func(t *testing.T) {
		chunk := strings.Repeat("x", 256*1024)
		var sse strings.Builder
		sse.WriteString(`data: {"id":"1","choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"f","arguments":""}}]}}]}` + "\n\n")
		for range 33 {
			sse.WriteString(`data: {"id":"1","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"` + chunk + `"}}]}}]} ` + "\n\n")
		}
		sse.WriteString("data: [DONE]\n\n")
		var buf bytes.Buffer
		if err := TranslateStream(strings.NewReader(sse.String()), &buf, "m", nil); err == nil {
			t.Fatalf("expected error when tool arguments exceed 8 MiB")
		}
		events := parseResponsesSSE(t, buf.String())
		if len(events) == 0 || events[len(events)-1].Event != "response.failed" {
			t.Fatalf("expected trailing response.failed")
		}
	})

	for _, tc := range []struct{ finish, reason string }{
		{"length", "max_output_tokens"},
		{"content_filter", "content_filter"},
	} {
		t.Run("incomplete_"+tc.finish, func(t *testing.T) {
			events := runStream(t, []string{
				`data: {"id":"1","choices":[{"delta":{"content":"cut"},"finish_reason":"` + tc.finish + `"}]}`,
				`data: [DONE]`,
			}, "m", nil)
			last := events[len(events)-1]
			resp := last.Data["response"].(map[string]any)
			if last.Event != "response.incomplete" || resp["status"] != "incomplete" || resp["incomplete_details"].(map[string]any)["reason"] != tc.reason {
				t.Fatalf("last = %q resp = %#v", last.Event, resp)
			}
		})
	}
}

func TestCodexRoundTrip(t *testing.T) {
	codexRaw, err := os.ReadFile(filepath.Join("testdata", "codex.json"))
	if err != nil {
		t.Fatalf("read testdata/codex.json: %v", err)
	}
	chat, state := mustTranslateReq(t, string(codexRaw))
	if chat["model"] != "openai/gpt-oss-120b" || chat["stream"] != true || chat["stream_options"].(map[string]any)["include_usage"] != true {
		t.Fatalf("codex chat header mismatch: %#v", chat)
	}
	msgs := chat["messages"].([]any)
	if len(msgs) != 3 || msgs[0].(map[string]any)["role"] != "system" || msgs[1].(map[string]any)["role"] != "user" || msgs[2].(map[string]any)["role"] != "user" {
		t.Fatalf("unexpected codex messages: %d", len(msgs))
	}
	tools := chat["tools"].([]any)
	if len(tools) != 13 {
		t.Fatalf("len(tools) = %d, want 13", len(tools))
	}
	names := map[string]bool{}
	for _, rawTool := range tools {
		fn := rawTool.(map[string]any)["function"].(map[string]any)
		name := fn["name"].(string)
		if !isValidToolName(name) {
			t.Fatalf("invalid tool name %q", name)
		}
		if _, hasStrict := fn["strict"]; hasStrict {
			t.Fatalf("strict:false kept on %q", name)
		}
		names[name] = true
	}
	for _, expected := range []string{
		"exec_command", "write_stdin", "view_image", "list_agent_models",
		"message_user__request_user_input", "multi_agent_v1__spawn_agent",
		"multi_agent_v1__wait_agent", "goals__create_goal", "goals__get_goal", "goals__update_goal",
	} {
		if !names[expected] {
			t.Fatalf("missing expected chat tool %q", expected)
		}
	}

	events := runStream(t, []string{
		`data: {"id":"chatcmpl-codex","created":1700000100,"choices":[{"delta":{"reasoning_content":"Checking repo."}}]}`,
		`data: {"id":"chatcmpl-codex","created":1700000100,"choices":[{"delta":{"content":"Running command."}}]}`,
		`data: {"id":"chatcmpl-codex","created":1700000100,"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"exec_command","arguments":"{\"cmd\":\"git status\"}"}}]}}]}`,
		`data: {"id":"chatcmpl-codex","created":1700000100,"choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_2","function":{"name":"multi_agent_v1__spawn_agent","arguments":"{\"message\":\"hi\"}"}}]}}]}`,
		`data: {"id":"chatcmpl-codex","created":1700000100,"choices":[{"delta":{"tool_calls":[{"index":2,"id":"call_3","function":{"name":"create_goal","arguments":"{\"objective\":\"ship\"}"}}]}}]}`,
		`data: {"id":"chatcmpl-codex","created":1700000100,"choices":[{"delta":{},"finish_reason":"tool_calls"}]}`,
		`data: {"id":"chatcmpl-codex","created":1700000100,"choices":[],"usage":{"prompt_tokens":500,"completion_tokens":80,"total_tokens":580}}`,
		`data: [DONE]`,
	}, "openai/gpt-oss-120b", state)

	finalResp := events[len(events)-1].Data["response"].(map[string]any)
	if finalResp["model"] != "openai/gpt-oss-120b" || finalResp["status"] != "completed" || finalResp["store"] != false ||
		finalResp["reasoning"].(map[string]any)["summary"] != "auto" || len(finalResp["tools"].([]any)) != 8 {
		t.Fatalf("codex finalResp mismatch: %#v", finalResp)
	}
	output := finalResp["output"].([]any)
	c0, c1, c2 := output[2].(map[string]any), output[3].(map[string]any), output[4].(map[string]any)
	if len(output) != 5 || c0["name"] != "exec_command" || stringVal(c0["namespace"]) != "" ||
		c1["name"] != "spawn_agent" || c1["namespace"] != "multi_agent_v1" ||
		c2["name"] != "create_goal" || c2["namespace"] != "goals" {
		t.Fatalf("codex output = %#v", output)
	}

	nsResp := mustTranslateResp(t, `{"id":"chatcmpl-ns","choices":[{"message":{"reasoning_content":"think","content":"done","tool_calls":[{"id":"call_x","type":"function","function":{"name":"goals__update_goal","arguments":"{\"status\":\"complete\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":10,"completion_tokens":5}}`, "openai/gpt-oss-120b", state)
	nsOut := nsResp["output"].([]any)
	if len(nsOut) != 3 || nsOut[2].(map[string]any)["namespace"] != "goals" || nsOut[2].(map[string]any)["name"] != "update_goal" {
		t.Fatalf("non-streaming codex output = %#v", nsOut)
	}
}

func TestReplayNamespacedAndCustomToolsInInput(t *testing.T) {
	chat, state := mustTranslateReq(t, `{
		"model": "m",
		"input": [
			{"type": "function_call", "call_id": "c1", "namespace": "goals", "name": "create_goal", "arguments": "{\"objective\":\"x\"}"},
			{"type": "function_call", "call_id": "c2", "namespace": "old_ns", "name": "legacy_op", "arguments": "{}"},
			{"type": "function_call_output", "call_id": "c1", "output": "ok1"},
			{"type": "function_call_output", "call_id": "c2", "output": "ok2"}
		],
		"tools": [
			{"type": "namespace", "name": "goals", "tools": [{"type": "function", "name": "create_goal"}]},
			{"type": "custom", "name": "my.patch/v1"}
		]
	}`)
	tcs := chat["messages"].([]any)[0].(map[string]any)["tool_calls"].([]any)
	if tcs[0].(map[string]any)["function"].(map[string]any)["name"] != "goals__create_goal" ||
		tcs[1].(map[string]any)["function"].(map[string]any)["name"] != "old_ns__legacy_op" {
		t.Fatalf("replayed tool_calls = %#v", tcs)
	}

	sentCustom := chat["tools"].([]any)[1].(map[string]any)["function"].(map[string]any)["name"].(string)
	if !isValidToolName(sentCustom) {
		t.Fatalf("invalid sanitized custom name: %q", sentCustom)
	}
	chatResp := `{"choices":[{"finish_reason":"tool_calls","message":{"tool_calls":[` +
		`{"id":"k1","type":"function","function":{"name":"` + sentCustom + `","arguments":"{\"input\":\"a\"}"}},` +
		`{"id":"k2","type":"function","function":{"name":"my.patch/v1","arguments":"{\"input\":\"b\"}"}},` +
		`{"id":"k3","type":"function","function":{"name":"old_ns__legacy_op","arguments":"{}"}}` +
		`]}}]}`
	out := mustTranslateResp(t, chatResp, "m", state)["output"].([]any)
	if out[0].(map[string]any)["type"] != "custom_tool_call" || out[0].(map[string]any)["name"] != "my.patch/v1" || out[0].(map[string]any)["input"] != "a" ||
		out[1].(map[string]any)["type"] != "custom_tool_call" || out[1].(map[string]any)["name"] != "my.patch/v1" || out[1].(map[string]any)["input"] != "b" ||
		out[2].(map[string]any)["type"] != "function_call" || out[2].(map[string]any)["namespace"] != "old_ns" || out[2].(map[string]any)["name"] != "legacy_op" {
		t.Fatalf("output = %#v", out)
	}
}

func TestNeedsChat(t *testing.T) {
	tests := []struct {
		name string
		body string
		want bool
	}{
		{"custom tool", `{"model":"q","input":"hi","tools":[{"type":"custom","name":"apply_patch"}]}`, true},
		{"local_shell tool", `{"model":"q","input":"hi","tools":[{"type":"local_shell"}]}`, true},
		{"mixed with custom", `{"model":"q","input":"hi","tools":[{"type":"function","name":"f"},{"type":"custom","name":"apply_patch"}]}`, true},
		{"function and namespace only", `{"model":"q","input":"hi","tools":[{"type":"function","name":"f"},{"type":"namespace","name":"ns","tools":[{"type":"function","name":"g"}]}]}`, false},
		{"no tools", `{"model":"q","input":"hi"}`, false},
		{"invalid json", `{broken`, false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := NeedsChat([]byte(tc.body)); got != tc.want {
				t.Fatalf("NeedsChat() = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestToolSearchRoundTrip(t *testing.T) {
	reqJSON := `{
		"model": "q",
		"stream": true,
		"tools": [
			{"type": "function", "name": "exec_command", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}},
			{"type": "tool_search", "execution": "client", "description": "Search deferred tools", "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "number"}}, "required": ["query"], "additionalProperties": false}},
			{"type": "tool_search", "execution": "server"}
		],
		"input": [
			{"type": "message", "role": "user", "content": "open an issue"},
			{"type": "tool_search_call", "call_id": "call_t", "status": "completed", "execution": "client", "arguments": {"query": "create github issue", "limit": 8}},
			{"type": "tool_search_output", "call_id": "call_t", "status": "completed", "execution": "client", "tools": [
				{"type": "namespace", "name": "mcp__gh", "description": "GitHub tools", "tools": [
					{"type": "function", "name": "create_issue", "description": "Create a GitHub issue", "strict": false, "defer_loading": true, "parameters": {"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"]}}
				]},
				{"type": "function", "name": "ping_status", "description": "Check status", "defer_loading": true, "parameters": {"type": "object", "properties": {}}}
			]},
			{"type": "tool_search_call", "call_id": "call_u", "status": "completed", "execution": "client", "arguments": {"query": "goals"}},
			{"type": "tool_search_output", "call_id": "call_u", "status": "completed", "execution": "client", "tools": [
				{"type": "namespace", "name": "mcp__gh", "description": "GitHub tools", "tools": [
					{"type": "function", "name": "create_issue", "description": "Create a GitHub issue", "defer_loading": true, "parameters": {"type": "object"}}
				]},
				{"type": "namespace", "name": "goals", "description": "Goal tools", "tools": [
					{"type": "function", "name": "create_goal", "description": "Create a goal", "defer_loading": true, "parameters": {"type": "object", "properties": {"objective": {"type": "string"}}}}
				]}
			]}
		]
	}`

	chat, state := mustTranslateReq(t, reqJSON)

	// Verify offered tools include client tool_search (with its description and
	// parameters) plus discovered tools deduplicated across search outputs.
	tools := chat["tools"].([]any)
	byName := map[string]map[string]any{}
	for _, raw := range tools {
		fn := raw.(map[string]any)["function"].(map[string]any)
		name := fn["name"].(string)
		if _, dup := byName[name]; dup {
			t.Fatalf("duplicate chat tool %q in %#v", name, tools)
		}
		byName[name] = fn
	}
	if len(byName) != 5 {
		t.Fatalf("got %d chat tools (%v), want 5", len(byName), byName)
	}
	tsFn, ok := byName["tool_search"]
	if !ok || tsFn["description"] != "Search deferred tools" {
		t.Fatalf("tool_search def = %#v", tsFn)
	}
	tsProps := tsFn["parameters"].(map[string]any)["properties"].(map[string]any)
	if tsProps["query"] == nil || tsProps["limit"] == nil {
		t.Fatalf("tool_search parameters = %#v", tsFn["parameters"])
	}
	for _, want := range []string{"exec_command", "mcp__gh__create_issue", "ping_status", "goals__create_goal"} {
		if _, ok := byName[want]; !ok {
			t.Fatalf("missing chat tool %q in %v", want, byName)
		}
	}

	// Verify replayed tool_search_call and tool_search_output messages.
	msgs := chat["messages"].([]any)
	if len(msgs) != 5 {
		t.Fatalf("len(messages) = %d, want 5: %#v", len(msgs), msgs)
	}
	tc0 := msgs[1].(map[string]any)["tool_calls"].([]any)[0].(map[string]any)
	if tc0["id"] != "call_t" || tc0["function"].(map[string]any)["name"] != "tool_search" {
		t.Fatalf("replayed tool_search_call = %#v", tc0)
	}
	var tc0Args map[string]any
	if err := json.Unmarshal([]byte(tc0["function"].(map[string]any)["arguments"].(string)), &tc0Args); err != nil || tc0Args["query"] != "create github issue" {
		t.Fatalf("replayed tool_search_call arguments = %#v", tc0)
	}
	toolOut0 := msgs[2].(map[string]any)
	if toolOut0["role"] != "tool" || toolOut0["tool_call_id"] != "call_t" || !strings.Contains(stringVal(toolOut0["content"]), "mcp__gh__create_issue") {
		t.Fatalf("replayed tool_search_output = %#v", toolOut0)
	}

	// Non-streaming: model calls tool_search and a discovered namespaced tool.
	resp := mustTranslateResp(t, `{"id":"c","choices":[{"finish_reason":"tool_calls","message":{"tool_calls":[`+
		`{"id":"call_2","type":"function","function":{"name":"tool_search","arguments":"{\"query\":\"x\",\"limit\":4}"}},`+
		`{"id":"call_3","type":"function","function":{"name":"mcp__gh__create_issue","arguments":"{\"title\":\"bug\"}"}}`+
		`]}}]}`, "m", state)
	output := resp["output"].([]any)
	if len(output) != 2 {
		t.Fatalf("len(output) = %d, want 2: %#v", len(output), output)
	}
	tsc := output[0].(map[string]any)
	tscArgs, ok := tsc["arguments"].(map[string]any)
	if tsc["type"] != "tool_search_call" || tsc["execution"] != "client" || tsc["call_id"] != "call_2" ||
		!ok || tscArgs["query"] != "x" || tscArgs["limit"] != json.Number("4") {
		t.Fatalf("non-streaming tool_search_call = %#v", tsc)
	}
	if _, hasName := tsc["name"]; hasName {
		t.Fatalf("tool_search_call should not include name: %#v", tsc)
	}
	fc := output[1].(map[string]any)
	if fc["type"] != "function_call" || fc["namespace"] != "mcp__gh" || fc["name"] != "create_issue" {
		t.Fatalf("discovered tool call = %#v", fc)
	}

	// Streaming: model streams a tool_search call across chunks.
	events := runStream(t, []string{
		`data: {"id":"c1","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_s","function":{"name":"tool_search","arguments":"{\"query\":"}}]}}]}`,
		`data: {"id":"c1","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"find agent\"}"}}]}}]}`,
		`data: {"id":"c1","choices":[{"delta":{},"finish_reason":"tool_calls"}]}`,
		`data: [DONE]`,
	}, "m", state)
	var sawAdded, sawDone bool
	for _, ev := range events {
		if strings.HasPrefix(ev.Event, "response.function_call_arguments") {
			t.Fatalf("tool_search_call must not emit function_call_arguments events: %#v", ev)
		}
		if ev.Event == "response.output_item.added" {
			item := ev.Data["item"].(map[string]any)
			if item["type"] != "tool_search_call" || item["execution"] != "client" || item["status"] != "in_progress" {
				t.Fatalf("added item = %#v", item)
			}
			if _, ok := item["arguments"].(map[string]any); !ok {
				t.Fatalf("added arguments not object: %#v", item["arguments"])
			}
			sawAdded = true
		}
		if ev.Event == "response.output_item.done" {
			item := ev.Data["item"].(map[string]any)
			args, ok := item["arguments"].(map[string]any)
			if item["type"] != "tool_search_call" || item["execution"] != "client" || item["call_id"] != "call_s" || !ok || args["query"] != "find agent" {
				t.Fatalf("done item = %#v", item)
			}
			sawDone = true
		}
	}
	if !sawAdded || !sawDone {
		t.Fatalf("missing added=%v or done=%v in events", sawAdded, sawDone)
	}
	finalOut := finalStreamOutput(t, events)
	if len(finalOut) != 1 || finalOut[0].(map[string]any)["type"] != "tool_search_call" {
		t.Fatalf("final output = %#v", finalOut)
	}

	// tool_choice can target client tool_search, while server tool_search alone is dropped.
	forcedChat, _ := mustTranslateReq(t, `{"model":"m","input":"hi","tools":[{"type":"tool_search","execution":"client","parameters":{"type":"object"}}],"tool_choice":{"type":"tool_search"}}`)
	wantChoice := map[string]any{"type": "function", "function": map[string]any{"name": "tool_search"}}
	if !reflect.DeepEqual(forcedChat["tool_choice"], wantChoice) {
		t.Fatalf("tool_choice = %#v, want %#v", forcedChat["tool_choice"], wantChoice)
	}
	hostedOnly, _ := mustTranslateReq(t, `{"model":"m","input":"hi","tools":[{"type":"tool_search","execution":"server"}]}`)
	if _, hasTools := hostedOnly["tools"]; hasTools {
		t.Fatalf("server tool_search should not be sent to local chat server: %#v", hostedOnly["tools"])
	}
}

func TestReplayedReasoningSentInBothFields(t *testing.T) {
	chat, _ := mustTranslateReq(t, `{"model":"q","input":[
		{"role":"user","content":"go"},
		{"type":"reasoning","summary":[{"type":"summary_text","text":"PLAN"}]},
		{"type":"function_call","call_id":"c1","name":"f","arguments":"{}"},
		{"type":"function_call_output","call_id":"c1","output":"ok"},
		{"type":"reasoning","summary":[],"encrypted_content":"opaque"},
		{"type":"message","role":"assistant","content":"done"}
	]}`)
	msgs := chat["messages"].([]any)
	a0 := msgs[1].(map[string]any)
	if a0["reasoning"] != "PLAN" || a0["reasoning_content"] != "PLAN" {
		t.Fatalf("assistant with reasoning = %#v, want both reasoning and reasoning_content", a0)
	}
	a1 := msgs[3].(map[string]any)
	if _, hasR := a1["reasoning"]; hasR {
		t.Fatalf("encrypted-only reasoning leaked into reasoning field: %#v", a1)
	}
	if _, hasRC := a1["reasoning_content"]; hasRC {
		t.Fatalf("encrypted-only reasoning leaked into reasoning_content field: %#v", a1)
	}
}

func TestStreamFailedContextOverflowCode(t *testing.T) {
	cases := []struct {
		name     string
		errChunk string
		wantCode string
	}{
		{
			name:     "context length message",
			errChunk: `data: {"error":{"message":"The number of tokens to keep from the initial prompt is greater than the context length."}}`,
			wantCode: "context_length_exceeded",
		},
		{
			name:     "explicit code in error object",
			errChunk: `data: {"error":{"code":"context_length_exceeded","message":"request too large"}}`,
			wantCode: "context_length_exceeded",
		},
		{
			name:     "generic server error",
			errChunk: `data: {"error":{"message":"backend out of memory"}}`,
			wantCode: "server_error",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var buf bytes.Buffer
			if err := TranslateStream(strings.NewReader(tc.errChunk+"\n\n"), &buf, "m", nil); err == nil {
				t.Fatal("expected stream error, got nil")
			}
			events := parseResponsesSSE(t, buf.String())
			last := events[len(events)-1]
			if last.Event != "response.failed" {
				t.Fatalf("last event = %q, want response.failed", last.Event)
			}
			errObj := last.Data["response"].(map[string]any)["error"].(map[string]any)
			if errObj["code"] != tc.wantCode {
				t.Fatalf("error.code = %q, want %q (error=%#v)", errObj["code"], tc.wantCode, errObj)
			}
		})
	}
}

func TestNativeStateCheck(t *testing.T) {
	if check := NativeStateCheck([]byte(`{"model":"q","input":"hi"}`)); check != nil {
		t.Fatal("stateless request should not require a native state check")
	}

	prevCheck := NativeStateCheck([]byte(`{"model":"q","previous_response_id":"resp_1","input":"hi"}`))
	if prevCheck == nil {
		t.Fatal("expected check for previous_response_id")
	}
	if err := prevCheck([]byte(`{"id":"resp_2","previous_response_id":"resp_1"}`)); err != nil {
		t.Fatalf("matching JSON failed: %v", err)
	}
	if err := prevCheck([]byte(`{"type":"response.created","response":{"id":"resp_2","previous_response_id":"resp_1"}}`)); err != nil {
		t.Fatalf("matching response.created failed: %v", err)
	}
	for _, bad := range []string{
		`{"id":"resp_2","previous_response_id":null}`,
		`{"id":"resp_2"}`,
		`{"type":"response.created","response":{"id":"resp_2","previous_response_id":null}}`,
		``,
	} {
		err := prevCheck([]byte(bad))
		var re *Error
		if !errors.As(err, &re) || re.HTTPStatus() != 400 || !strings.Contains(re.Error(), "previous_response_id") {
			t.Fatalf("input %q: got %T %v, want 400 mentioning previous_response_id", bad, err, err)
		}
	}

	convCheck := NativeStateCheck([]byte(`{"model":"q","conversation":"conv_1","input":"hi"}`))
	if convCheck == nil {
		t.Fatal("expected check for conversation")
	}
	if err := convCheck([]byte(`{"id":"resp_2","conversation":{"id":"conv_1"}}`)); err != nil {
		t.Fatalf("matching object conversation failed: %v", err)
	}
	if err := convCheck([]byte(`{"type":"response.created","response":{"id":"resp_2","conversation":"conv_1"}}`)); err != nil {
		t.Fatalf("matching string conversation failed: %v", err)
	}
	err := convCheck([]byte(`{"id":"resp_2","conversation":null}`))
	var re *Error
	if !errors.As(err, &re) || re.HTTPStatus() != 400 || !strings.Contains(re.Error(), "conversation") {
		t.Fatalf("missing conversation: got %T %v, want 400 mentioning conversation", err, err)
	}
}

func TestTranslateStreamMultilineSSEAndNoBlankLineFallback(t *testing.T) {
	// Multi-line JSON event across several data: lines with CRLF, followed by
	// two complete JSON events with no blank line between them.
	stream := "" +
		": keepalive\r\n" +
		"data: {\r\n" +
		"data:   \"id\": \"c1\",\r\n" +
		"data:   \"choices\": [{\"delta\": {\"content\": \"hello \"}}]\r\n" +
		"data: }\r\n" +
		"\r\n" +
		"data:{\"id\":\"c1\",\"choices\":[{\"delta\":{\"content\":\"world\"},\"finish_reason\":\"stop\"}]}\n" +
		"data: {\"id\":\"c1\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":4}}\n" +
		"data: [DONE]"

	var buf bytes.Buffer
	if err := TranslateStream(strings.NewReader(stream), &buf, "m", nil); err != nil {
		t.Fatalf("TranslateStream: %v", err)
	}
	events := parseResponsesSSE(t, buf.String())
	assertSequenceNumbers(t, events)
	out := finalStreamOutput(t, events)
	if len(out) != 1 {
		t.Fatalf("len(output) = %d, want 1: %#v", len(out), out)
	}
	text := out[0].(map[string]any)["content"].([]any)[0].(map[string]any)["text"]
	if text != "hello world" {
		t.Fatalf("text = %q, want %q", text, "hello world")
	}
	usage := events[len(events)-1].Data["response"].(map[string]any)["usage"].(map[string]any)
	if usage["input_tokens"] != json.Number("10") || usage["output_tokens"] != json.Number("4") {
		t.Fatalf("usage = %#v", usage)
	}
}

func TestTranslateResponseRejectsErrorBodyAndEmptyChoices(t *testing.T) {
	for _, tc := range []struct {
		name    string
		body    string
		wantSub string
	}{
		{"object error", `{"error":{"message":"backend OOM"}}`, "backend OOM"},
		{"string error", `{"error":"model unloaded"}`, "model unloaded"},
		{"error without message", `{"error":{"code":500}}`, "error"},
		{"empty choices", `{"id":"c1","choices":[]}`, "choices"},
		{"missing choices", `{"id":"c1"}`, "choices"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := TranslateResponse([]byte(tc.body), "m", nil)
			var re *Error
			if !errors.As(err, &re) || re.HTTPStatus() != 502 || !strings.Contains(re.Error(), tc.wantSub) {
				t.Fatalf("err = %T %v, want 502 mentioning %q", err, err, tc.wantSub)
			}
		})
	}
	// Explicit null or false error with choices still succeeds.
	for _, okBody := range []string{
		`{"error":null,"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}`,
		`{"error":false,"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}`,
	} {
		if _, err := TranslateResponse([]byte(okBody), "m", nil); err != nil {
			t.Fatalf("TranslateResponse(%s) error = %v", okBody, err)
		}
	}
}

func TestTranslateStreamCompletedOutputOrderedByOutputIndex(t *testing.T) {
	// Tool call (output_index 0) opens first, then text (output_index 1) opens
	// and finishes before tool 0 when tool 1 (output_index 2) opens.
	events := runStream(t, []string{
		`data: {"id":"c1","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_0","function":{"name":"first","arguments":"{\"a\":"}}]}}]}`,
		`data: {"id":"c1","choices":[{"delta":{"content":"middle text"}}]}`,
		`data: {"id":"c1","choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_1","function":{"name":"second","arguments":"{\"b\":2}"}}]}}]}`,
		`data: {"id":"c1","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"1}"}}]},"finish_reason":"tool_calls"}]}`,
		`data: [DONE]`,
	}, "m", nil)

	// Confirm output_index 1 really finished before output_index 0.
	var doneIndexes []int
	for _, ev := range events {
		if ev.Event == "response.output_item.done" {
			doneIndexes = append(doneIndexes, mustJSONInt(ev.Data["output_index"]))
		}
	}
	if !reflect.DeepEqual(doneIndexes, []int{1, 0, 2}) {
		t.Fatalf("output_item.done order = %v, want [1 0 2]", doneIndexes)
	}

	out := finalStreamOutput(t, events)
	if len(out) != 3 {
		t.Fatalf("len(output) = %d, want 3: %#v", len(out), out)
	}
	gotTypes := []string{
		out[0].(map[string]any)["type"].(string),
		out[1].(map[string]any)["type"].(string),
		out[2].(map[string]any)["type"].(string),
	}
	if !reflect.DeepEqual(gotTypes, []string{"function_call", "message", "function_call"}) {
		t.Fatalf("response.completed output types = %v, want [function_call message function_call]", gotTypes)
	}
	if out[0].(map[string]any)["name"] != "first" || out[2].(map[string]any)["name"] != "second" {
		t.Fatalf("output items = %#v", out)
	}

	// Failing while an earlier item is still open must not emit null holes.
	var failBuf bytes.Buffer
	failStream := strings.Join([]string{
		`data: {"id":"c1","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_0","function":{"name":"first","arguments":"{\"a\":"}}]}}]}`,
		`data: {"id":"c1","choices":[{"delta":{"content":"done text"}}]}`,
		`data: {"id":"c1","choices":[{"delta":{"reasoning_content":"closes text"}}]}`,
		`data: {"error":{"message":"boom"}}`,
	}, "\n\n") + "\n\n"
	if err := TranslateStream(strings.NewReader(failStream), &failBuf, "m", nil); err == nil {
		t.Fatal("expected stream error")
	}
	failEvents := parseResponsesSSE(t, failBuf.String())
	failOut := failEvents[len(failEvents)-1].Data["response"].(map[string]any)["output"].([]any)
	if len(failOut) != 1 || failOut[0] == nil || failOut[0].(map[string]any)["type"] != "message" {
		t.Fatalf("response.failed output = %#v, want [message] with no nil holes", failOut)
	}
}

func TestPromptRefRejectedLikeStateRefs(t *testing.T) {
	for _, body := range []string{
		`{"model":"m","input":"hi","prompt":{"id":"pmpt_123"}}`,
		`{"model":"m","prompt":{"id":"pmpt_123","version":"2"}}`,
	} {
		_, _, err := TranslateRequest([]byte(body))
		var re *Error
		if !errors.As(err, &re) || re.HTTPStatus() != 400 || !strings.Contains(re.Error(), "prompt") {
			t.Fatalf("TranslateRequest(%s): err = %T %v, want 400 mentioning prompt", body, err, err)
		}
	}

	// Null or empty prompt object is not treated as a saved prompt reference.
	if _, _, err := TranslateRequest([]byte(`{"model":"m","input":"hi","prompt":null}`)); err != nil {
		t.Fatalf("prompt:null error = %v", err)
	}

	check := NativeStateCheck([]byte(`{"model":"q","prompt":{"id":"pmpt_1"},"input":"hi"}`))
	if check == nil {
		t.Fatal("expected NativeStateCheck for prompt")
	}
	if err := check([]byte(`{"id":"resp_2","prompt":{"id":"pmpt_1"}}`)); err != nil {
		t.Fatalf("echoed prompt failed: %v", err)
	}
	err := check([]byte(`{"id":"resp_2","output":[]}`))
	var re *Error
	if !errors.As(err, &re) || re.HTTPStatus() != 400 || !strings.Contains(re.Error(), "prompt") {
		t.Fatalf("missing echoed prompt: err = %T %v, want 400 mentioning prompt", err, err)
	}
}

func TestRefusalForwardedAsOrdinaryText(t *testing.T) {
	t.Run("non-streaming message refusal", func(t *testing.T) {
		resp := mustTranslateResp(t, `{"choices":[{"message":{"role":"assistant","content":null,"refusal":"I cannot assist with that."},"finish_reason":"stop"}]}`, "m", nil)
		out := resp["output"].([]any)
		if len(out) != 1 {
			t.Fatalf("output = %#v", out)
		}
		part := out[0].(map[string]any)["content"].([]any)[0].(map[string]any)
		if part["type"] != "output_text" || part["text"] != "I cannot assist with that." {
			t.Fatalf("part = %#v", part)
		}
	})

	t.Run("streaming delta refusal emits ordinary text events", func(t *testing.T) {
		events := runStream(t, []string{
			`data: {"id":"1","choices":[{"delta":{"role":"assistant","content":null,"refusal":"I cannot "}}]}`,
			`data: {"id":"1","choices":[{"delta":{"refusal":"help with that."},"finish_reason":"stop"}]}`,
			`data: [DONE]`,
		}, "m", nil)
		for _, ev := range events {
			if strings.Contains(ev.Event, "refusal") {
				t.Fatalf("unexpected refusal event: %q", ev.Event)
			}
		}
		out := finalStreamOutput(t, events)
		if len(out) != 1 {
			t.Fatalf("output = %#v", out)
		}
		part := out[0].(map[string]any)["content"].([]any)[0].(map[string]any)
		if part["type"] != "output_text" || part["text"] != "I cannot help with that." {
			t.Fatalf("part = %#v", part)
		}
	})
}

func TestTranslateStreamOversizedEventFailsInsteadOfSkipping(t *testing.T) {
	stream := "" +
		`data: {"id":"1","choices":[{"delta":{"content":"before"}}]}` + "\n\n" +
		`data: {"id":"1","choices":[{"delta":{"content":"` + strings.Repeat("x", maxSSELineBytes+16) + `"}}]}` + "\n\n" +
		`data: {"id":"1","choices":[{"delta":{"content":"after"},"finish_reason":"stop"}]}` + "\n\n" +
		"data: [DONE]\n\n"

	var buf bytes.Buffer
	err := TranslateStream(strings.NewReader(stream), &buf, "m", nil)
	if !errors.Is(err, sse.ErrEventTooLarge) {
		t.Fatalf("TranslateStream err = %v, want sse.ErrEventTooLarge", err)
	}
	events := parseResponsesSSE(t, buf.String())
	assertSequenceNumbers(t, events)
	for _, ev := range events {
		if ev.Event == "response.completed" || ev.Event == "response.incomplete" {
			t.Fatalf("oversized event stream must not complete: saw %q", ev.Event)
		}
	}
	if strings.Contains(buf.String(), `"after"`) {
		t.Fatalf("events after oversized frame leaked into output:\n%s", buf.String())
	}
	last := events[len(events)-1]
	resp := last.Data["response"].(map[string]any)
	errObj, _ := resp["error"].(map[string]any)
	if last.Event != "response.failed" || resp["status"] != "failed" ||
		!strings.Contains(stringVal(errObj["message"]), "the local server sent an event larger than") {
		t.Fatalf("last = %q resp = %#v", last.Event, resp)
	}
}

// Without an index, the name and the ID may both come after the arguments.
func TestTranslateStreamLateIDWithoutIndex(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct{ deltas, want []string }{
		{[]string{
			`data: {"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"{\"x\":1}"}}]}}]}`,
			`data: {"choices":[{"delta":{"tool_calls":[{"id":"c1","type":"function"}]}}]}`,
			`data: {"choices":[{"delta":{"tool_calls":[{"id":"c1","function":{"name":"read","arguments":""}}]}}]}`,
			`data: {"choices":[{"delta":{"tool_calls":[{"id":"c2","function":{"name":"write","arguments":"{}"}}]}}]}`,
			`data: {"choices":[{"delta":{"tool_calls":[{"id":"c3","function":{"arguments":"{\"y\":2}"}}]}}]}`,
			`data: {"choices":[{"delta":{"tool_calls":[{"id":"c4","function":{"name":"list","arguments":"{}"}}]}}]}`,
			`data: {"choices":[{"delta":{"tool_calls":[{"id":"c3","function":{"name":"edit","arguments":""}}]}}]}`,
		}, []string{`read{"x":1}`, "write{}", "list{}", `edit{"y":2}`}},
		{[]string{ // the first call never gets a name, which leaves the second one whole
			`data: {"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"{\"x\":1}"}}]}}]}`,
			`data: {"choices":[{"delta":{"tool_calls":[{"id":"c2","function":{"name":"write","arguments":"{}"}}]}}]}`,
		}, []string{"write{}", `{"x":1}`}},
	} {
		var got []string
		for _, item := range finalStreamOutput(t, runStream(t, append(tc.deltas, `data: [DONE]`), "m", nil)) {
			call := item.(map[string]any)
			got = append(got, fmt.Sprint(call["name"], call["arguments"]))
		}
		if !slices.Equal(got, tc.want) {
			t.Errorf("calls = %q, want %q", got, tc.want)
		}
	}
}

func TestTranslateStreamLateToolIDKeepsOneCall(t *testing.T) {
	t.Parallel()

	events := runStream(t, []string{
		`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"type":"function","function":{"name":"first","arguments":""}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c0","function":{"arguments":"{\"x\":1}"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"second","arguments":"{}"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"name":"third","arguments":"{}"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"index":1,"id":"c3","function":{"name":"fourth","arguments":"{}"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"index":2,"function":{"name":"fifth","arguments":""}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"index":2,"id":"c5","function":{"name":"sixth","arguments":"{}"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"index":3,"function":{"name":"seventh","arguments":""}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"index":3,"id":"c7","function":{"name":"","arguments":""}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"index":3,"id":"c7","function":{"name":"eighth","arguments":"{}"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"index":4,"function":{"name":"ninth","arguments":""}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"index":4,"id":"c9","function":{"name":"","arguments":""}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"id":"c9","function":{"name":"tenth","arguments":"{\"x\":"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"id":"c9","function":{"arguments":"1}"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"index":5,"id":"c9","function":{"name":"eleventh","arguments":"{}"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"index":7,"id":" ","function":{"name":"twelfth","arguments":"{}"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"function":{"name":"13th","arguments":""}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"function":{"name":"13th","arguments":""}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"id":"c14","function":{"name":"14th","arguments":"{\"x\":"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"id":"c15","function":{"name":"15th","arguments":"{"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"id":"c14","function":{"arguments":"1}"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"id":"c15","function":{"name":"15th","arguments":"}"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"function":{"name":"16th","arguments":"{\"x\":"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"id":"c16","function":{"name":"16th","arguments":"1}"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"function":{"name":"17th","arguments":"{}"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"id":"c17","type":"function"}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"id":"c17","function":{"name":"17th","arguments":"{}"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"id":"c18","function":{"name":"18th","arguments":"{\"x\":"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"function":{"name":"19th","arguments":"{"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"id":"c18","function":{"arguments":"1}"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"}"}}]}}]}`,
		`data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}`,
		`data: [DONE]`,
	}, "m", nil)
	ids := map[any]bool{}
	var got []string
	for _, item := range finalStreamOutput(t, events) {
		call := item.(map[string]any)
		got = append(got, fmt.Sprint(call["name"], call["arguments"]))
		if id := call["call_id"]; ids[id] || strings.TrimSpace(fmt.Sprint(id)) == "" {
			t.Errorf("the ID %q is empty or used twice", id)
		}
		ids[call["call_id"]] = true
	}
	if want := []string{`first{"x":1}`, "second{}", "third{}", "fourth{}", "fifth{}", "sixth{}", "seventh{}", "eighth{}", "ninth{}", `tenth{"x":1}`, "eleventh{}", "twelfth{}", "13th{}", "13th{}", `14th{"x":1}`, "15th{}", `16th{"x":1}`, "17th{}", "17th{}", `18th{"x":1}`, "19th{}"}; !slices.Equal(got, want) {
		t.Fatalf("calls = %q, want %q", got, want)
	}
}
