package responses

import (
	"bytes"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"maps"
	"net/http"
	"strings"
)

// Error is a translation error that carries the HTTP status the client should see.
type Error struct {
	Status  int
	Message string
}

func (e *Error) Error() string   { return e.Message }
func (e *Error) HTTPStatus() int { return e.Status }

func badRequest(msg string) *Error { return &Error{Status: http.StatusBadRequest, Message: msg} }
func badGateway(msg string) *Error { return &Error{Status: http.StatusBadGateway, Message: msg} }

func unsupportedStateRefError(field string) *Error {
	return badRequest(field + " cannot be resolved on the local chat path; send the full conversation history in input or route this request to the cloud")
}

// State carries per-request tool mappings and the pre-populated response
// template from TranslateRequest to TranslateResponse or TranslateStream.
type State struct {
	tools *toolRegistry
	base  map[string]any
}

type chatMessage struct {
	Role             string         `json:"role"`
	Content          any            `json:"content"`
	ReasoningContent string         `json:"reasoning_content,omitempty"`
	Reasoning        string         `json:"reasoning,omitempty"`
	ToolCalls        []chatToolCall `json:"tool_calls,omitempty"`
	ToolCallID       string         `json:"tool_call_id,omitempty"`
}

type chatToolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

// TranslateRequest converts an OpenAI /v1/responses request into a
// /v1/chat/completions request and returns the per-request State needed to
// translate the server's reply back.
func TranslateRequest(raw []byte) ([]byte, *State, error) {
	var body map[string]any
	if err := decodeUseNumber(raw, &body); err != nil || body == nil {
		return nil, nil, badRequest(fmt.Sprintf("decode request body: %v", err))
	}

	model := trimStr(body["model"])
	if model == "" {
		return nil, nil, badRequest("model is required")
	}
	if bg, _ := body["background"].(bool); bg {
		return nil, nil, badRequest("background mode is not supported on the local chat path; set background to false or route this request to the cloud")
	}
	for _, field := range []string{"previous_response_id", "conversation", "prompt"} {
		if nonEmptyRef(body[field]) {
			return nil, nil, unsupportedStateRefError(field)
		}
	}

	rawTools, ok := body["tools"].([]any)
	if body["tools"] != nil && !ok {
		return nil, nil, badRequest("tools must be an array")
	}

	reg, chatTools, err := buildTools(rawTools, body["input"])
	if err != nil {
		return nil, nil, err
	}
	chatTools, chatToolChoice, err := reg.translateToolChoice(body["tool_choice"], chatTools)
	if err != nil {
		return nil, nil, err
	}
	responseFormat, err := translateTextFormat(body["text"])
	if err != nil {
		return nil, nil, err
	}
	messages, err := translateInput(body["instructions"], body["input"], reg)
	if err != nil {
		return nil, nil, err
	}

	req := map[string]any{"model": model, "messages": messages}
	setOpt := func(k string, v any) {
		if v != nil && v != "" {
			req[k] = v
		}
	}
	for _, k := range []string{"temperature", "top_p", "seed", "stop", "top_logprobs"} {
		setOpt(k, body[k])
	}
	if responseFormat != nil {
		req["response_format"] = responseFormat
	}
	setOpt("max_tokens", orDefault(body["max_output_tokens"], body["max_tokens"]))
	setOpt("user", stringVal(body["user"]))
	rm, _ := body["reasoning"].(map[string]any)
	setOpt("reasoning_effort", trimStr(rm["effort"]))
	if n, ok := body["top_logprobs"].(json.Number); ok {
		if f, err := n.Float64(); err == nil && f > 0 {
			req["logprobs"] = true
		}
	}
	if stream, _ := body["stream"].(bool); stream {
		req["stream"] = true
		req["stream_options"] = map[string]bool{"include_usage": true}
	}

	// Only send tools, tool_choice, and parallel_tool_calls when at least one
	// callable tool remains; chat servers reject tool options with no tools.
	if len(chatTools) > 0 {
		req["tools"] = chatTools
		setOpt("tool_choice", chatToolChoice)
		if ptc, ok := body["parallel_tool_calls"].(bool); ok {
			req["parallel_tool_calls"] = ptc
		}
	}

	out, err := marshalJSON(req)
	if err != nil {
		return nil, nil, err
	}
	return out, buildState(body, reg, rawTools), nil
}

// buildState populates the echoed Responses fields with their defaults once so
// buildResponseObject clones State.base without repeating default logic.
func buildState(body map[string]any, reg *toolRegistry, rawTools []any) *State {
	if reg == nil {
		reg = newToolRegistry()
	}
	if rawTools == nil {
		rawTools = []any{}
	}
	parallel := true
	if ptc, ok := body["parallel_tool_calls"].(bool); ok {
		parallel = ptc
	}
	metadata := map[string]any{}
	if m, ok := body["metadata"].(map[string]any); ok {
		metadata = m
	}
	text := map[string]any{}
	tm, _ := body["text"].(map[string]any)
	maps.Copy(text, tm)
	if text["format"] == nil {
		text["format"] = map[string]any{"type": "text"}
	}
	rm, _ := body["reasoning"].(map[string]any)
	base := map[string]any{
		"object":               "response",
		"background":           false,
		"store":                false,
		"error":                nil,
		"incomplete_details":   nil,
		"completed_at":         nil,
		"usage":                nil,
		"previous_response_id": nil,
		"instructions":         body["instructions"],
		"max_output_tokens":    body["max_output_tokens"],
		"parallel_tool_calls":  parallel,
		"reasoning":            map[string]any{"effort": rm["effort"], "summary": rm["summary"]},
		"temperature":          orDefault(body["temperature"], 1),
		"text":                 text,
		"tool_choice":          orDefault(body["tool_choice"], "auto"),
		"tools":                rawTools,
		"top_p":                orDefault(body["top_p"], 1),
		"metadata":             metadata,
		"truncation":           firstNonEmpty(trimStr(body["truncation"]), "disabled"),
	}
	if user := stringVal(body["user"]); user != "" {
		base["user"] = user
	}
	if topLP := body["top_logprobs"]; topLP != nil {
		base["top_logprobs"] = topLP
	}
	return &State{tools: reg, base: base}
}

func translateTextFormat(raw any) (map[string]any, error) {
	tm, _ := raw.(map[string]any)
	fm, _ := tm["format"].(map[string]any)
	switch trimStr(fm["type"]) {
	case "json_object":
		return map[string]any{"type": "json_object"}, nil
	case "json_schema":
		if nested, ok := fm["json_schema"].(map[string]any); ok && len(nested) > 0 {
			return map[string]any{"type": "json_schema", "json_schema": nested}, nil
		}
		schema, ok := fm["schema"].(map[string]any)
		if !ok || len(schema) == 0 {
			return nil, badRequest("text.format of type json_schema requires schema")
		}
		js := map[string]any{"name": firstNonEmpty(stringVal(fm["name"]), "response"), "schema": schema}
		if desc := stringVal(fm["description"]); desc != "" {
			js["description"] = desc
		}
		if strict, ok := fm["strict"].(bool); ok {
			js["strict"] = strict
		}
		return map[string]any{"type": "json_schema", "json_schema": js}, nil
	default:
		return nil, nil
	}
}

type entryKind int

const (
	entrySystem entryKind = iota
	entryUser
	entryAssistant
	entryToolOutput
)

var roleKinds = map[string]entryKind{
	"": entryUser, "user": entryUser, "system": entrySystem, "developer": entrySystem, "assistant": entryAssistant,
}

type parsedEntry struct {
	kind                  entryKind
	text, reasoning, call string
	parts                 []any // multimodal message parts, or images extracted from tool output
	toolCalls             []chatToolCall
}

func translateInput(instructions, rawInput any, reg *toolRegistry) ([]chatMessage, error) {
	var entries []parsedEntry
	if inst, ok := instructions.(string); ok && inst != "" {
		entries = append(entries, parsedEntry{kind: entrySystem, text: inst})
	}
	if rawInput != nil {
		items, ok := inputItemsSlice(rawInput)
		if !ok {
			return nil, badRequest("input must be a string or an array of items")
		}
		for i, item := range items {
			parsed, drop, err := parseInputItem(item, i, reg)
			if err != nil {
				return nil, err
			}
			if !drop {
				entries = append(entries, parsed)
			}
		}
	}
	messages := assembleMessages(entries)
	if len(messages) == 0 {
		return nil, badRequest("input is required")
	}
	return messages, nil
}

func inputItemsSlice(rawInput any) ([]any, bool) {
	switch v := rawInput.(type) {
	case []any:
		return v, true
	case string, map[string]any:
		return []any{v}, true
	}
	return nil, false
}

func parseInputItem(item any, index int, reg *toolRegistry) (parsedEntry, bool, error) {
	if s, ok := item.(string); ok {
		return parsedEntry{kind: entryUser, text: s}, false, nil
	}
	m, ok := item.(map[string]any)
	if !ok {
		return parsedEntry{}, false, badRequest(fmt.Sprintf("input[%d] must be a string or object", index))
	}

	switch typ := stringVal(m["type"]); typ {
	case "item_reference":
		return parsedEntry{}, false, badRequest("item_reference cannot be resolved on the local chat path; inline the full item in input or route this request to the cloud")

	case "reasoning":
		text := extractReasoningInputText(m)
		return parsedEntry{kind: entryAssistant, reasoning: text}, text == "", nil

	case "function_call", "custom_tool_call", "local_shell_call", "tool_search_call",
		"function_call_output", "custom_tool_call_output", "local_shell_call_output", "tool_search_output":
		callID := firstNonEmpty(stringVal(m["call_id"]), stringVal(m["id"]))
		if callID == "" {
			return parsedEntry{}, false, badRequest(fmt.Sprintf("input[%d]: %s requires call_id", index, typ))
		}
		if typ == "tool_search_output" {
			text, err := formatToolSearchOutput(m, reg)
			return parsedEntry{kind: entryToolOutput, call: callID, text: text}, false, err
		}
		if strings.HasSuffix(typ, "_output") {
			text, images, err := parseToolOutputContent(m["output"])
			return parsedEntry{kind: entryToolOutput, call: callID, text: text, parts: images}, false, err
		}
		name := trimStr(m["name"])
		if typ != "local_shell_call" && typ != "tool_search_call" && name == "" {
			return parsedEntry{}, false, badRequest(fmt.Sprintf("input[%d]: %s requires name", index, typ))
		}
		var sent, args string
		var err error
		switch typ {
		case "local_shell_call":
			sent = reg.replayTool(toolLocalShell, "", "local_shell")
			args, err = marshalJSONString(localShellArgsFromItem(m))
		case "tool_search_call":
			sent = reg.replayTool(toolToolSearch, "", "tool_search")
			args, err = callArgumentsString(m["arguments"])
		case "custom_tool_call":
			sent = reg.replayTool(toolCustom, "", name)
			args, err = marshalJSONString(map[string]any{"input": m["input"]})
		default:
			sent = reg.replayTool(toolFunction, trimStr(m["namespace"]), name)
			args, err = callArgumentsString(m["arguments"])
		}
		if err != nil {
			return parsedEntry{}, false, badRequest(fmt.Sprintf("input[%d]: %v", index, err))
		}
		tc := chatToolCall{ID: callID, Type: "function"}
		tc.Function.Name = sent
		tc.Function.Arguments = args
		return parsedEntry{kind: entryAssistant, toolCalls: []chatToolCall{tc}}, false, nil

	case "", "message":
		return parseMessageItem(m, index)

	default:
		// Drop hosted/replay-only items (web_search_call, mcp_call, etc.) and unknown types.
		return parsedEntry{}, true, nil
	}
}

func parseMessageItem(m map[string]any, index int) (parsedEntry, bool, error) {
	role := trimStr(m["role"])
	kind, ok := roleKinds[role]
	if !ok {
		return parsedEntry{}, false, badRequest(fmt.Sprintf("input[%d]: unsupported role %q", index, role))
	}
	switch v := m["content"].(type) {
	case nil, string:
		return parsedEntry{kind: kind, text: stringVal(orDefault(v, m["text"]))}, false, nil
	case []any:
		text, parts, images, err := parseContentParts(v)
		if len(images) > 0 {
			return parsedEntry{kind: kind, parts: parts}, false, err
		}
		return parsedEntry{kind: kind, text: text}, false, err
	default:
		return parsedEntry{}, false, badRequest("message content must be a string or array of content parts")
	}
}

func parseToolOutputContent(raw any) (string, []any, error) {
	switch v := raw.(type) {
	case nil, string:
		return stringVal(v), nil, nil
	case []any:
		text, _, images, err := parseContentParts(v)
		return text, images, err
	default:
		s, err := marshalJSONString(v)
		return s, nil, err
	}
}

// formatToolSearchOutput turns a tool_search_output item into a compact tool
// message listing the chat tool names added to the request's tools array.
func formatToolSearchOutput(m map[string]any, reg *toolRegistry) (string, error) {
	rawTools, ok := m["tools"].([]any)
	if !ok && m["output"] != nil {
		text, _, err := parseToolOutputContent(m["output"])
		return text, err
	}
	names := make([]string, 0, len(rawTools))
	for _, entry := range rawTools {
		tm, ok := entry.(map[string]any)
		if !ok {
			continue
		}
		switch stringVal(tm["type"]) {
		case "namespace":
			ns := trimStr(tm["name"])
			inner, _ := tm["tools"].([]any)
			for _, sub := range inner {
				sm, ok := sub.(map[string]any)
				if !ok {
					continue
				}
				if subType := stringVal(sm["type"]); subType != "" && subType != "function" {
					continue
				}
				if name := trimStr(functionSource(sm)["name"]); name != "" {
					names = append(names, reg.replayTool(toolFunction, ns, name))
				}
			}
		case "", "function":
			if name := trimStr(functionSource(tm)["name"]); name != "" {
				names = append(names, reg.replayTool(toolFunction, "", name))
			}
		case "custom":
			if name := trimStr(tm["name"]); name != "" {
				names = append(names, reg.replayTool(toolCustom, "", name))
			}
		case "local_shell":
			names = append(names, reg.replayTool(toolLocalShell, "", "local_shell"))
		}
	}
	return marshalJSONString(map[string]any{"tools": names})
}

func textPart(s string) map[string]any { return map[string]any{"type": "text", "text": s} }

func parseContentParts(items []any) (text string, parts, images []any, err error) {
	var texts []string
	for _, item := range items {
		pm, ok := item.(map[string]any)
		if !ok {
			continue
		}
		switch typ := stringVal(pm["type"]); typ {
		case "", "text", "input_text", "output_text", "refusal":
			t := stringVal(pm["text"])
			if typ == "refusal" {
				t = stringVal(pm["refusal"])
			}
			texts = append(texts, t)
			if t != "" {
				parts = append(parts, textPart(t))
			}
		case "input_image", "image_url":
			img, err := parseImagePart(pm)
			if err != nil {
				return "", nil, nil, err
			}
			parts = append(parts, img)
			images = append(images, img)
		case "input_file", "file":
			return "", nil, nil, badRequest("input_file is not supported on the local chat path; extract the file text into input_text or route this request to the cloud")
		}
	}
	return strings.Join(texts, "\n"), parts, images, nil
}

func parseImagePart(pm map[string]any) (map[string]any, error) {
	detail := trimStr(pm["detail"])
	url := stringVal(pm["image_url"])
	if im, ok := pm["image_url"].(map[string]any); ok {
		url = stringVal(im["url"])
		detail = firstNonEmpty(detail, trimStr(im["detail"]))
	}
	if strings.TrimSpace(url) == "" {
		if trimStr(pm["file_id"]) != "" {
			return nil, badRequest("input_image with file_id cannot be resolved on the local chat path; pass a URL or data URL in image_url or route this request to the cloud")
		}
		return nil, badRequest("input_image requires image_url")
	}
	imgURL := map[string]any{"url": url}
	if detail != "" {
		imgURL["detail"] = detail
	}
	return map[string]any{"type": "image_url", "image_url": imgURL}, nil
}

func extractReasoningInputText(m map[string]any) string {
	// Prefer full content over summary when both are present.
	for _, key := range []string{"content", "summary"} {
		arr, _ := m[key].([]any)
		var parts []string
		for _, item := range arr {
			if pm, _ := item.(map[string]any); stringVal(pm["text"]) != "" {
				parts = append(parts, stringVal(pm["text"]))
			}
		}
		if len(parts) > 0 {
			return strings.Join(parts, "\n")
		}
	}
	return stringVal(m["text"])
}

func callArgumentsString(raw any) (string, error) {
	if s, ok := raw.(string); ok && s != "" {
		return s, nil
	}
	if raw == nil || raw == "" {
		return "{}", nil
	}
	return marshalJSONString(raw)
}

func localShellArgsFromItem(m map[string]any) map[string]any {
	if action, ok := m["action"].(map[string]any); ok {
		m = action
	}
	out := map[string]any{"command": orDefault(m["command"], []string{})}
	for _, k := range []string{"working_directory", "timeout_ms", "env", "user"} {
		if v := m[k]; v != nil {
			out[k] = v
		}
	}
	return out
}

// assembleMessages merges leading system messages into one, turns later system
// messages into user system notes, collapses consecutive assistant pieces into
// one message, orders tool outputs to match tool_calls, inserts placeholders
// for missing outputs, turns orphan outputs into user messages, and moves tool
// output images into a following user message.
func assembleMessages(entries []parsedEntry) []chatMessage {
	var out []chatMessage

	// Join leading system/developer entries into one opening system message
	// because many open-model chat templates reject multiple or mid-thread ones.
	i := 0
	var leadingSys []string
	for ; i < len(entries) && entries[i].kind == entrySystem && len(entries[i].parts) == 0; i++ {
		if entries[i].text != "" {
			leadingSys = append(leadingSys, entries[i].text)
		}
	}
	if len(leadingSys) > 0 {
		out = append(out, chatMessage{Role: "system", Content: strings.Join(leadingSys, "\n\n")})
	}

	for i < len(entries) {
		switch e := entries[i]; e.kind {
		case entrySystem:
			out = append(out, prefixedUserMessage("[System note]", e.text, e.parts))
		case entryUser:
			out = append(out, chatMessage{Role: "user", Content: textOrParts(e.text, e.parts)})
		case entryAssistant:
			msg, next := mergeAssistantRun(entries, i)
			out = append(out, msg)
			i = next
			if len(msg.ToolCalls) > 0 {
				var toolMsgs []chatMessage
				toolMsgs, i = pairToolOutputs(msg.ToolCalls, entries, i)
				out = append(out, toolMsgs...)
			}
			continue
		case entryToolOutput:
			out = append(out, prefixedUserMessage(fmt.Sprintf("[Tool output for %s]", e.call), e.text, e.parts))
		}
		i++
	}
	return out
}

func textOrParts(text string, parts []any) any {
	if len(parts) > 0 {
		return parts
	}
	return text
}

func prefixedUserMessage(header, text string, parts []any) chatMessage {
	if text != "" {
		header += "\n" + text
	}
	if len(parts) > 0 {
		return chatMessage{Role: "user", Content: append([]any{textPart(header)}, parts...)}
	}
	return chatMessage{Role: "user", Content: header}
}

func mergeAssistantRun(entries []parsedEntry, start int) (chatMessage, int) {
	var texts, reasonings []string
	var parts []any
	var calls []chatToolCall

	i := start
	for ; i < len(entries) && entries[i].kind == entryAssistant; i++ {
		e := entries[i]
		if e.reasoning != "" {
			reasonings = append(reasonings, e.reasoning)
		}
		calls = append(calls, e.toolCalls...)
		if len(e.parts) > 0 {
			for _, t := range texts {
				parts = append(parts, textPart(t))
			}
			texts = nil
			parts = append(parts, e.parts...)
		} else if e.text != "" && len(parts) > 0 {
			parts = append(parts, textPart(e.text))
		} else if e.text != "" {
			texts = append(texts, e.text)
		}
	}
	reasoning := strings.Join(reasonings, "\n\n")
	return chatMessage{
		Role:             "assistant",
		Content:          textOrParts(strings.Join(texts, "\n"), parts),
		ReasoningContent: reasoning,
		Reasoning:        reasoning,
		ToolCalls:        calls,
	}, i
}

// pairToolOutputs consumes the contiguous run of tool outputs after an
// assistant message, ordering them to match tool_calls with placeholders for
// missing ones, followed by extracted images and orphan outputs as user messages.
func pairToolOutputs(calls []chatToolCall, entries []parsedEntry, start int) ([]chatMessage, int) {
	end := start
	for end < len(entries) && entries[end].kind == entryToolOutput {
		end++
	}
	run := entries[start:end]
	used := make([]bool, len(run))
	msgs := make([]chatMessage, 0, len(calls)+1)
	var followImages []any

	for _, call := range calls {
		content := "[no tool output provided]"
		for j, out := range run {
			if !used[j] && out.call == call.ID {
				used[j] = true
				content = out.text
				if content == "" && len(out.parts) > 0 {
					content = "[image attached]"
				}
				followImages = append(followImages, out.parts...)
				break
			}
		}
		msgs = append(msgs, chatMessage{Role: "tool", ToolCallID: call.ID, Content: content})
	}
	if len(followImages) > 0 {
		msgs = append(msgs, chatMessage{Role: "user", Content: followImages})
	}
	for j, out := range run {
		if !used[j] {
			msgs = append(msgs, prefixedUserMessage(fmt.Sprintf("[Tool output for %s]", out.call), out.text, out.parts))
		}
	}
	return msgs, end
}

func nonEmptyRef(v any) bool {
	if s, ok := v.(string); ok {
		return strings.TrimSpace(s) != ""
	}
	if m, ok := v.(map[string]any); ok {
		return len(m) > 0
	}
	return v != nil
}

func decodeUseNumber(data []byte, dst any) error {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	return dec.Decode(dst)
}

// marshalJSON encodes JSON without HTML-escaping <, >, and & so code and tool
// arguments stay clean and byte-for-byte faithful.
func marshalJSON(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return bytes.TrimSuffix(buf.Bytes(), []byte("\n")), nil
}

func marshalJSONString(v any) (string, error) { b, err := marshalJSON(v); return string(b), err }
func stringVal(v any) string                  { s, _ := v.(string); return s }
func trimStr(v any) string                    { return strings.TrimSpace(stringVal(v)) }

func orDefault(v, def any) any {
	if v == nil {
		return def
	}
	return v
}

func firstNonEmpty(a, b string) string {
	if strings.TrimSpace(a) != "" {
		return a
	}
	return b
}

func newID(prefix string) string {
	var buf [12]byte
	_, _ = rand.Read(buf[:])
	return prefix + hex.EncodeToString(buf[:])
}
