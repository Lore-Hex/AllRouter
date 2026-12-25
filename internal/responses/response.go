package responses

import (
	"bytes"
	"encoding/json"
	"fmt"
	"maps"
	"strings"
	"time"
)

type chatPayload struct {
	ID      string          `json:"id"`
	Created int64           `json:"created"`
	Choices []chatChoiceRaw `json:"choices"`
	Usage   *chatUsage      `json:"usage"`
	Error   json.RawMessage `json:"error"`
}

type chatChoiceRaw struct {
	Message      chatMessageRaw `json:"message"`
	Delta        chatMessageRaw `json:"delta"`
	FinishReason string         `json:"finish_reason"`
}

type chatMessageRaw struct {
	Content          json.RawMessage   `json:"content"`
	ReasoningContent json.RawMessage   `json:"reasoning_content"`
	Reasoning        json.RawMessage   `json:"reasoning"`
	Thinking         json.RawMessage   `json:"thinking"`
	ToolCalls        []chatToolCallRaw `json:"tool_calls"`
}

func (m chatMessageRaw) reasoningText() string {
	for _, raw := range []json.RawMessage{m.ReasoningContent, m.Reasoning, m.Thinking} {
		if s, ok := rawJSONString(raw); ok && s != "" {
			return s
		}
	}
	return ""
}

type chatToolCallRaw struct {
	Index    *int   `json:"index"`
	ID       string `json:"id"`
	Function struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	} `json:"function"`
}

type chatUsage struct {
	PromptTokens         int64 `json:"prompt_tokens"`
	CompletionTokens     int64 `json:"completion_tokens"`
	TotalTokens          int64 `json:"total_tokens"`
	CachedTokens         int64 `json:"cached_tokens"`
	PromptCacheHitTokens int64 `json:"prompt_cache_hit_tokens"`
	ReasoningTokens      int64 `json:"reasoning_tokens"`
	PromptTokensDetails  struct {
		CachedTokens int64 `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
	CompletionTokensDetails struct {
		ReasoningTokens int64 `json:"reasoning_tokens"`
	} `json:"completion_tokens_details"`
}

func (u *chatUsage) hasCounts() bool {
	return u != nil && (u.PromptTokens > 0 || u.CompletionTokens > 0 || u.TotalTokens > 0)
}

func firstPositive(vals ...int64) int64 {
	for _, v := range vals {
		if v > 0 {
			return v
		}
	}
	return 0
}

func (u *chatUsage) toResponseUsage() map[string]any {
	if u == nil {
		u = &chatUsage{}
	}
	return map[string]any{
		"input_tokens":          u.PromptTokens,
		"input_tokens_details":  map[string]int64{"cached_tokens": firstPositive(u.PromptTokensDetails.CachedTokens, u.CachedTokens, u.PromptCacheHitTokens)},
		"output_tokens":         u.CompletionTokens,
		"output_tokens_details": map[string]int64{"reasoning_tokens": firstPositive(u.CompletionTokensDetails.ReasoningTokens, u.ReasoningTokens)},
		"total_tokens":          firstPositive(u.TotalTokens, u.PromptTokens+u.CompletionTokens),
	}
}

type responseParams struct {
	id, model, status                 string
	createdAt                         int64
	output                            []any
	usage                             *chatUsage
	incompleteReason, errCode, errMsg string
}

func buildResponseObject(state *State, p responseParams) map[string]any {
	obj := maps.Clone(state.base)
	obj["id"] = p.id
	obj["created_at"] = p.createdAt
	obj["model"] = p.model
	obj["status"] = p.status
	obj["output"] = p.output
	if p.output == nil {
		obj["output"] = []any{}
	}
	if p.errMsg != "" {
		code := p.errCode
		if code == "" {
			if isContextOverflow(p.errMsg) {
				code = "context_length_exceeded"
			} else {
				code = "server_error"
			}
		}
		obj["error"] = map[string]any{"code": code, "message": p.errMsg}
	}
	if p.incompleteReason != "" {
		obj["incomplete_details"] = map[string]any{"reason": p.incompleteReason}
	}
	if p.status == "completed" {
		obj["completed_at"] = p.createdAt
	}
	if p.status == "completed" || p.status == "incomplete" {
		obj["usage"] = p.usage.toResponseUsage()
	}
	return obj
}

// TranslateResponse converts a non-streaming chat completion JSON body into a
// Responses API JSON object.
func TranslateResponse(chat []byte, visibleModel string, state *State) ([]byte, error) {
	if state == nil {
		state = buildState(nil, nil, nil)
	}
	var in chatPayload
	if err := decodeUseNumber(chat, &in); err != nil {
		return nil, badGateway(fmt.Sprintf("decode local chat response: %v", err))
	}

	responseID := newID("resp_")
	suffix := strings.TrimPrefix(responseID, "resp_")
	createdAt := firstPositive(in.Created, time.Now().Unix())

	var choice chatChoiceRaw
	if len(in.Choices) > 0 {
		choice = in.Choices[0]
	}
	var output []any
	reasoning := choice.Message.reasoningText()
	if reasoning != "" {
		output = append(output, reasoningOutputItem("rs_"+suffix, "completed", reasoning))
	}
	text := extractContentText(choice.Message.Content)
	if text != "" || (reasoning == "" && len(choice.Message.ToolCalls) == 0) {
		output = append(output, messageOutputItem("msg_"+suffix, "completed", text))
	}
	for idx, tc := range choice.Message.ToolCalls {
		meta := state.tools.resolve(tc.Function.Name)
		callID := firstNonEmpty(tc.ID, fmt.Sprintf("call_%s_%d", suffix, idx))
		payload := decodeArgumentsRaw(tc.Function.Arguments)
		if meta.kind == toolCustom {
			payload = extractCustomInput(payload)
		}
		output = append(output, toolCallOutputItem(meta, toolItemID(meta.kind, suffix, idx), callID, "completed", payload))
	}

	status, incompleteReason := finishStatus(choice.FinishReason)
	if status == "incomplete" && len(output) > 0 {
		output[len(output)-1].(map[string]any)["status"] = "incomplete"
	}
	return marshalJSON(buildResponseObject(state, responseParams{
		id: responseID, createdAt: createdAt, model: visibleModel,
		status: status, output: output, usage: in.Usage, incompleteReason: incompleteReason,
	}))
}

func finishStatus(finishReason string) (status, incompleteReason string) {
	switch finishReason {
	case "length":
		return "incomplete", "max_output_tokens"
	case "content_filter":
		return "incomplete", "content_filter"
	default:
		return "completed", ""
	}
}

func summaryTextPart(text string) map[string]any {
	return map[string]any{"type": "summary_text", "text": text}
}

func outputTextPart(text string) map[string]any {
	return map[string]any{"type": "output_text", "text": text, "annotations": []any{}}
}

func itemParts(status string, part map[string]any) []map[string]any {
	if status == "in_progress" {
		return []map[string]any{}
	}
	return []map[string]any{part}
}

func reasoningOutputItem(id, status, text string) map[string]any {
	return map[string]any{"id": id, "type": "reasoning", "status": status, "summary": itemParts(status, summaryTextPart(text))}
}

func messageOutputItem(id, status, text string) map[string]any {
	return map[string]any{"id": id, "type": "message", "status": status, "role": "assistant", "content": itemParts(status, outputTextPart(text))}
}

var toolItemPrefixes = [...]string{toolFunction: "fc", toolCustom: "ctc", toolLocalShell: "lsh", toolToolSearch: "tsc"}

func toolItemID(kind toolKind, suffix string, idx int) string {
	return fmt.Sprintf("%s_%s_%d", toolItemPrefixes[kind], suffix, idx)
}

func toolCallOutputItem(meta toolMeta, id, callID, status, payload string) map[string]any {
	item := map[string]any{"id": id, "status": status, "call_id": callID}
	switch meta.kind {
	case toolCustom:
		item["type"] = "custom_tool_call"
		item["name"] = meta.name
		item["input"] = payload
	case toolLocalShell:
		item["type"] = "local_shell_call"
		item["action"] = parseLocalShellAction(payload)
	case toolToolSearch:
		item["type"] = "tool_search_call"
		item["execution"] = "client"
		item["arguments"] = parseToolSearchArguments(payload)
	default:
		if status != "in_progress" && payload == "" {
			payload = "{}"
		}
		item["type"] = "function_call"
		item["name"] = meta.name
		item["arguments"] = payload
		if meta.namespace != "" {
			item["namespace"] = meta.namespace
		}
	}
	return item
}

func parseToolSearchArguments(rawArgs string) map[string]any {
	var m map[string]any
	if err := decodeUseNumber([]byte(rawArgs), &m); err == nil && m != nil {
		return m
	}
	return map[string]any{}
}

var contextOverflowPhrases = []string{
	"exceed_context_size_error",
	"context_length_exceeded",
	"available context size",
	"maximum context length",
	"greater than the context length",
	"exceeds the context window",
	"exceeds the model's context",
	"longer than the model's context",
	"prompt is too long",
	"input is too long",
}

func isContextOverflow(text string) bool {
	lower := strings.ToLower(text)
	for _, phrase := range contextOverflowPhrases {
		if strings.Contains(lower, phrase) {
			return true
		}
	}
	return false
}

func rawJSONString(raw json.RawMessage) (string, bool) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '"' {
		return "", false
	}
	var s string
	return s, json.Unmarshal(trimmed, &s) == nil
}

func extractContentText(raw json.RawMessage) string {
	if s, ok := rawJSONString(raw); ok {
		return s
	}
	var parts []struct{ Text string }
	if json.Unmarshal(bytes.TrimSpace(raw), &parts) != nil {
		return ""
	}
	var b strings.Builder
	for _, p := range parts {
		b.WriteString(p.Text)
	}
	return b.String()
}

// decodeArgumentsRaw turns a chat tool call's arguments field into a raw string
// whether the server sent a JSON-encoded string or an inline JSON object.
func decodeArgumentsRaw(raw json.RawMessage) string {
	if s, ok := rawJSONString(raw); ok {
		return s
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return ""
	}
	return string(trimmed)
}

func extractCustomInput(rawArgs string) string {
	var v any
	if rawArgs == "" || decodeUseNumber([]byte(rawArgs), &v) != nil {
		return rawArgs
	}
	switch x := v.(type) {
	case string:
		return x
	case map[string]any:
		val, exists := x["input"]
		if !exists && len(x) > 0 {
			return rawArgs
		}
		switch iv := val.(type) {
		case nil:
			return ""
		case string:
			return iv
		default:
			if s, err := marshalJSONString(iv); err == nil {
				return s
			}
		}
	}
	return rawArgs
}

func parseLocalShellAction(rawArgs string) map[string]any {
	action := map[string]any{"type": "exec", "command": []string{}, "env": map[string]string{}}
	var m map[string]any
	if err := decodeUseNumber([]byte(rawArgs), &m); err != nil || m == nil {
		return action
	}
	switch cmd := m["command"].(type) {
	case []any:
		out := make([]string, 0, len(cmd))
		for _, part := range cmd {
			if part != nil {
				out = append(out, fmt.Sprint(part))
			}
		}
		action["command"] = out
	case string:
		// A single command string is a shell line, not an argv[0] program name.
		if cmd != "" {
			action["command"] = []string{"bash", "-lc", cmd}
		}
	}
	if wd := stringVal(m["working_directory"]); wd != "" {
		action["working_directory"] = wd
	}
	if timeout := m["timeout_ms"]; timeout != nil {
		action["timeout_ms"] = timeout
	}
	return action
}
