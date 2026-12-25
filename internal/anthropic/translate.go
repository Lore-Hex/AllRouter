package anthropic

import (
	"bytes"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"log"
	"maps"
	"net/http"
	"slices"
	"strings"
	"sync"

	"github.com/Lore-Hex/AllRouter/internal/brand"
)

const missingToolResultText = "No tool result provided."

// Error is an Anthropic-shaped translation error suitable for the /v1/messages
// endpoint.
type Error struct {
	Status  int    `json:"-"`
	Type    string `json:"type"`
	Message string `json:"message"`
}

func (e *Error) Error() string { return e.Message }

// HTTPStatus is the status the client should see.
func (e *Error) HTTPStatus() int { return e.Status }

// Usage is the token accounting extracted while translating an OpenAI-shaped
// local response back to Anthropic shape.
type Usage struct {
	PromptTokens     int64
	CompletionTokens int64
	CachedTokens     int64
	HasUsage         bool
}

type anthropicRequest struct {
	Model    string             `json:"model"`
	System   json.RawMessage    `json:"system"`
	Messages []anthropicMessage `json:"messages"`
	Tools    []struct {
		Name        string          `json:"name"`
		Description string          `json:"description,omitempty"`
		InputSchema json.RawMessage `json:"input_schema"`
	} `json:"tools"`
	ToolChoice    *anthropicToolChoice   `json:"tool_choice"`
	MaxTokens     *int                   `json:"max_tokens"`
	Temperature   *float64               `json:"temperature"`
	TopP          *float64               `json:"top_p"`
	TopK          *int                   `json:"top_k"`
	StopSequences []string               `json:"stop_sequences"`
	Thinking      json.RawMessage        `json:"thinking"`
	OutputConfig  *anthropicOutputConfig `json:"output_config"`
	Stream        bool                   `json:"stream"`
}

type anthropicOutputConfig struct {
	Effort string                 `json:"effort"`
	Format *anthropicOutputFormat `json:"format"`
}

type anthropicOutputFormat struct {
	Type   string          `json:"type"`
	Name   string          `json:"name"`
	Schema json.RawMessage `json:"schema"`
}

type anthropicToolChoice struct {
	Type                   string `json:"type"`
	Name                   string `json:"name"`
	DisableParallelToolUse bool   `json:"disable_parallel_tool_use"`
}

type anthropicMessage struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

type contentBlock struct {
	Type       string          `json:"type"`
	Text       string          `json:"text"`
	Thinking   string          `json:"thinking"`
	ID         string          `json:"id"`
	Name       string          `json:"name"`
	ToolName   string          `json:"tool_name"`
	Title      string          `json:"title"`
	RawInput   json.RawMessage `json:"input"`
	ToolUseID  string          `json:"tool_use_id"`
	RawContent json.RawMessage `json:"content"`
	Source     *blockSource    `json:"source"`
	IsError    bool            `json:"is_error"`
}

type blockSource struct {
	Type      string          `json:"type"`
	MediaType string          `json:"media_type"`
	Data      string          `json:"data"`
	URL       string          `json:"url"`
	Content   json.RawMessage `json:"content"`
}

type openAIChatRequest struct {
	Model             string                `json:"model"`
	Messages          []openAIMessage       `json:"messages"`
	Tools             []openAITool          `json:"tools,omitempty"`
	ToolChoice        any                   `json:"tool_choice,omitempty"`
	ParallelToolCalls *bool                 `json:"parallel_tool_calls,omitempty"`
	MaxTokens         int                   `json:"max_tokens"`
	Temperature       *float64              `json:"temperature,omitempty"`
	TopP              *float64              `json:"top_p,omitempty"`
	TopK              *int                  `json:"top_k,omitempty"`
	Stop              []string              `json:"stop,omitempty"`
	ReasoningEffort   string                `json:"reasoning_effort,omitempty"`
	ResponseFormat    *openAIResponseFormat `json:"response_format,omitempty"`
	Stream            bool                  `json:"stream"`
	StreamOptions     *streamOptions        `json:"stream_options,omitempty"`
}

type openAIResponseFormat struct {
	Type       string            `json:"type"`
	JSONSchema *openAIJSONSchema `json:"json_schema,omitempty"`
}

type openAIJSONSchema struct {
	Name   string          `json:"name"`
	Schema json.RawMessage `json:"schema"`
	Strict bool            `json:"strict"`
}

type streamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

type openAIMessage struct {
	Role             string           `json:"role"`
	Content          any              `json:"content"`
	ReasoningContent string           `json:"reasoning_content,omitempty"`
	Reasoning        string           `json:"reasoning,omitempty"`
	ToolCalls        []openAIToolCall `json:"tool_calls,omitempty"`
	ToolCallID       string           `json:"tool_call_id,omitempty"`
}

type openAIContentPart struct {
	Type     string          `json:"type"`
	Text     string          `json:"text,omitempty"`
	ImageURL *openAIImageURL `json:"image_url,omitempty"`
}

type openAIImageURL struct {
	URL string `json:"url"`
}

type openAIToolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type openAITool struct {
	Type     string `json:"type"`
	Function struct {
		Name        string          `json:"name"`
		Description string          `json:"description,omitempty"`
		Parameters  json.RawMessage `json:"parameters,omitempty"`
	} `json:"function"`
}

// logOnce dedup state.
//
// Keys come from caller-supplied JSON fields on an unauthenticated local
// endpoint; bound the map so a fuzzing caller cannot grow memory or logs
// without limit.
const maxLogOnceKeys = 256

var (
	anthropicLogOnceMu        sync.Mutex
	anthropicLogOnceKeys      = make(map[string]struct{}, maxLogOnceKeys)
	anthropicLogOnceSaturated bool
)

var (
	makeMessageID  = func() string { return newRandomID("msg_") }
	makeToolCallID = func() string { return newRandomID("toolu_") }
)

// TranslateRequest converts a prepared Anthropic /v1/messages request into an
// OpenAI-compatible /v1/chat/completions request for the local leg. Callers
// run Prepare first so system messages live only at top level and hosted tools,
// placeholders, and cache_control hints have already been stripped.
func TranslateRequest(raw []byte) ([]byte, error) {
	var req anthropicRequest
	if err := decodeUseNumber(raw, &req); err != nil {
		return nil, invalidRequest(fmt.Sprintf("decode request body: %v", err))
	}
	logDroppedTopLevelFields(raw)
	if strings.TrimSpace(req.Model) == "" {
		return nil, invalidRequest("model is required")
	}
	if req.MaxTokens == nil {
		return nil, invalidRequest("max_tokens is required")
	}

	messages, err := translateConversation(req.System, req.Messages)
	if err != nil {
		return nil, err
	}

	var outputEffort string
	if req.OutputConfig != nil {
		outputEffort = req.OutputConfig.Effort
	}
	out := openAIChatRequest{
		Model:           req.Model,
		Messages:        messages,
		MaxTokens:       *req.MaxTokens,
		Temperature:     req.Temperature,
		TopP:            req.TopP,
		TopK:            req.TopK,
		Stop:            req.StopSequences,
		ReasoningEffort: reasoningEffort(outputEffort, req.Thinking),
		ResponseFormat:  translateResponseFormat(req.OutputConfig),
		Stream:          req.Stream,
	}
	if req.Stream {
		out.StreamOptions = &streamOptions{IncludeUsage: true}
	}
	if len(req.Tools) > 0 {
		out.Tools = make([]openAITool, 0, len(req.Tools))
		for _, tool := range req.Tools {
			t := openAITool{Type: "function"}
			t.Function.Name = tool.Name
			t.Function.Description = tool.Description
			t.Function.Parameters = trimJSON(tool.InputSchema)
			out.Tools = append(out.Tools, t)
		}
	}
	if req.ToolChoice != nil {
		choice, err := translateToolChoice(req.ToolChoice)
		if err != nil {
			return nil, err
		}
		out.ToolChoice = choice
		if req.ToolChoice.DisableParallelToolUse {
			f := false
			out.ParallelToolCalls = &f
		}
	}
	return marshalJSON(out)
}

// translateConversation turns top-level system and Anthropic user/assistant
// messages into OpenAI messages, repairing orphan tool_use / tool_result
// entries so strict servers never reject the history.
func translateConversation(topSystem json.RawMessage, messages []anthropicMessage) ([]openAIMessage, error) {
	out := make([]openAIMessage, 0, len(messages)+1)
	if sys, err := systemText(topSystem); err != nil {
		return nil, err
	} else if sys != "" {
		out = append(out, openAIMessage{Role: "system", Content: sys})
	}

	var pendingToolIDs []string
	pendingToolSet := map[string]bool{}
	toolCallSeq := 0
	takePendingTools := func() []openAIMessage {
		var placeholders []openAIMessage
		for _, id := range pendingToolIDs {
			if pendingToolSet[id] {
				placeholders = append(placeholders, openAIMessage{
					Role:       "tool",
					ToolCallID: id,
					Content:    missingToolResultText,
				})
				delete(pendingToolSet, id)
			}
		}
		pendingToolIDs = pendingToolIDs[:0]
		return placeholders
	}

	for _, message := range messages {
		switch role := strings.TrimSpace(message.Role); role {
		case "assistant":
			out = append(out, takePendingTools()...)
			msg, err := translateAssistantMessage(message.Content, &toolCallSeq)
			if err != nil {
				return nil, err
			}
			out = append(out, msg)
			for _, tc := range msg.ToolCalls {
				pendingToolIDs = append(pendingToolIDs, tc.ID)
				pendingToolSet[tc.ID] = true
			}
		case "user":
			msgs, err := translateUserMessage(message.Content, pendingToolSet, takePendingTools)
			if err != nil {
				return nil, err
			}
			out = append(out, msgs...)
		default:
			return nil, invalidRequest(fmt.Sprintf("unsupported message role %q", role))
		}
	}
	return append(out, takePendingTools()...), nil
}

func translateAssistantMessage(rawContent json.RawMessage, toolCallSeq *int) (openAIMessage, error) {
	text, blocks, err := decodeContent(rawContent)
	if err != nil {
		return openAIMessage{}, err
	}
	if blocks == nil {
		return openAIMessage{Role: "assistant", Content: text}, nil
	}

	var (
		textParts     []string
		thinkingParts []string
		toolCalls     []openAIToolCall
	)
	for _, block := range blocks {
		switch block.Type {
		case "text":
			if block.Text != "" {
				textParts = append(textParts, block.Text)
			}
		case "thinking":
			if block.Thinking != "" {
				thinkingParts = append(thinkingParts, block.Thinking)
			}
		case "tool_use":
			id := strings.TrimSpace(block.ID)
			if id == "" {
				*toolCallSeq++
				id = fmt.Sprintf("call_%d", *toolCallSeq)
			}
			tc := openAIToolCall{ID: id, Type: "function"}
			tc.Function.Name = block.Name
			if args, ok := rawToolArgs(block.RawInput, false); ok {
				tc.Function.Arguments = args
			} else {
				tc.Function.Arguments = "{}"
			}
			toolCalls = append(toolCalls, tc)
		}
	}
	thinking := strings.Join(thinkingParts, "\n")
	return openAIMessage{
		Role:             "assistant",
		Content:          strings.Join(textParts, "\n"),
		ReasoningContent: thinking,
		Reasoning:        thinking,
		ToolCalls:        toolCalls,
	}, nil
}

func translateUserMessage(rawContent json.RawMessage, pendingToolSet map[string]bool, takePendingTools func() []openAIMessage) ([]openAIMessage, error) {
	text, blocks, err := decodeContent(rawContent)
	if err != nil {
		return nil, err
	}
	if blocks == nil {
		return append(takePendingTools(), openAIMessage{Role: "user", Content: text}), nil
	}

	var (
		toolMessages     []openAIMessage
		toolResultImages []openAIContentPart
		userParts        []openAIContentPart
	)
	for _, block := range blocks {
		var (
			blockText string
			images    []openAIContentPart
			err       error
		)
		if block.Type == "tool_result" {
			blockText, images, err = translateToolResultContent(block.RawContent)
			if err != nil {
				return nil, err
			}
			if block.IsError && !strings.HasPrefix(blockText, "Error: ") {
				blockText = "Error: " + blockText
			}
			if block.ToolUseID != "" && pendingToolSet[block.ToolUseID] {
				delete(pendingToolSet, block.ToolUseID)
				toolMessages = append(toolMessages, openAIMessage{
					Role:       "tool",
					ToolCallID: block.ToolUseID,
					Content:    blockText,
				})
				toolResultImages = append(toolResultImages, images...)
				continue
			}
			// Orphan tool_result has no matching tool_use; fall through to
			// fold it into user content so strict servers accept the history.
		} else {
			blockText, images, err = translateRichBlock(block)
			if err != nil {
				return nil, err
			}
		}
		userParts = appendTextPart(userParts, blockText)
		userParts = append(userParts, images...)
	}

	// Flush any unanswered tool_use from the previous assistant turn before
	// appending user text or images.
	out := append(toolMessages, takePendingTools()...)

	allParts := slices.Concat(toolResultImages, userParts)
	if len(allParts) == 0 {
		if len(toolMessages) == 0 {
			out = append(out, openAIMessage{Role: "user", Content: ""})
		}
		return out, nil
	}
	if len(allParts) == 1 && allParts[0].Type == "text" {
		if len(toolMessages) == 0 || strings.TrimSpace(allParts[0].Text) != "" {
			out = append(out, openAIMessage{Role: "user", Content: allParts[0].Text})
		}
		return out, nil
	}
	return append(out, openAIMessage{Role: "user", Content: allParts}), nil
}

// appendTextPart joins adjacent text parts with a newline while preserving
// exact relative order around image parts.
func appendTextPart(parts []openAIContentPart, text string) []openAIContentPart {
	if text == "" {
		return parts
	}
	if n := len(parts); n > 0 && parts[n-1].Type == "text" {
		parts[n-1].Text += "\n" + text
		return parts
	}
	return append(parts, openAIContentPart{Type: "text", Text: text})
}

func translateRichBlock(block contentBlock) (string, []openAIContentPart, error) {
	switch block.Type {
	case "text":
		return block.Text, nil, nil
	case "image":
		part, err := translateImageBlock(block.Source)
		if err != nil {
			return "", nil, err
		}
		return "", []openAIContentPart{part}, nil
	case "document":
		return translateDocumentBlock(block.Title, block.Source)
	case "tool_reference":
		name := strings.TrimSpace(block.ToolName)
		if name == "" {
			name = strings.TrimSpace(block.Name)
		}
		if name == "" {
			return "", nil, nil
		}
		return fmt.Sprintf("Tool %s is now loaded and can be called.", name), nil, nil
	default:
		return "", nil, nil
	}
}

func systemText(raw json.RawMessage) (string, error) {
	text, blocks, err := decodeContent(raw)
	if err != nil || blocks == nil {
		return text, err
	}
	var parts []string
	for _, block := range blocks {
		if block.Type == "text" && block.Text != "" {
			parts = append(parts, block.Text)
		}
	}
	return strings.Join(parts, "\n"), nil
}

func decodeContent(raw json.RawMessage) (string, []contentBlock, error) {
	trimmed := trimJSON(raw)
	if len(trimmed) == 0 {
		return "", nil, nil
	}
	if trimmed[0] == '"' {
		var text string
		if err := json.Unmarshal(trimmed, &text); err != nil {
			return "", nil, invalidRequest(fmt.Sprintf("invalid content text: %v", err))
		}
		return text, nil, nil
	}
	var blocks []contentBlock
	if err := decodeUseNumber(trimmed, &blocks); err != nil {
		return "", nil, invalidRequest(fmt.Sprintf("content must be a string or content block array: %v", err))
	}
	for _, block := range blocks {
		switch block.Type {
		case "text", "thinking", "redacted_thinking", "image", "document", "tool_use", "tool_result", "tool_reference":
		default:
			logOnce("content_block:"+block.Type, fmt.Sprintf("anthropic: dropping unsupported content block type %q on local /v1/messages path", block.Type))
		}
	}
	return "", blocks, nil
}

func translateImageBlock(src *blockSource) (openAIContentPart, error) {
	if src == nil {
		return openAIContentPart{}, invalidRequest("image block requires source")
	}
	var url string
	switch src.Type {
	case "base64":
		if src.Data == "" {
			return openAIContentPart{}, invalidRequest("image base64 source requires data")
		}
		mediaType := strings.TrimSpace(src.MediaType)
		if mediaType == "" {
			mediaType = "image/png"
		}
		url = "data:" + mediaType + ";base64," + src.Data
	case "url":
		if strings.TrimSpace(src.URL) == "" {
			return openAIContentPart{}, invalidRequest("image url source requires url")
		}
		url = src.URL
	default:
		return openAIContentPart{}, invalidRequest(fmt.Sprintf("unsupported image source type %q; use base64 or url, or route to cloud", src.Type))
	}
	return openAIContentPart{Type: "image_url", ImageURL: &openAIImageURL{URL: url}}, nil
}

func translateDocumentBlock(title string, src *blockSource) (string, []openAIContentPart, error) {
	if src == nil {
		return documentNotice("", ""), nil, nil
	}
	srcType := strings.ToLower(strings.TrimSpace(src.Type))
	mediaType := documentMediaType(src.MediaType)
	switch srcType {
	case "text":
		return joinTitleText(title, src.Data), nil, nil
	case "content":
		text, images, err := translateToolResultContent(src.Content)
		if err != nil {
			return "", nil, err
		}
		return joinTitleText(title, text), images, nil
	case "base64":
		if strings.HasPrefix(mediaType, "text/") {
			if decoded, ok := decodeBase64Text(src.Data); ok {
				return joinTitleText(title, decoded), nil, nil
			}
		}
		return documentNotice(srcType, mediaType), nil, nil
	default:
		return documentNotice(srcType, mediaType), nil, nil
	}
}

func translateResponseFormat(oc *anthropicOutputConfig) *openAIResponseFormat {
	if oc == nil || oc.Format == nil || oc.Format.Type != "json_schema" {
		return nil
	}
	schema := trimJSON(oc.Format.Schema)
	if len(schema) == 0 {
		return nil
	}
	name := strings.TrimSpace(oc.Format.Name)
	if name == "" {
		name = "response"
	}
	return &openAIResponseFormat{
		Type: "json_schema",
		JSONSchema: &openAIJSONSchema{
			Name:   name,
			Schema: schema,
			Strict: true,
		},
	}
}

// rawToolArgs extracts tool arguments whether encoded as a JSON string or an
// inline JSON value. When objectsOnly is true, non-object non-string values
// (such as stray numbers in stream deltas) are ignored.
func rawToolArgs(raw json.RawMessage, objectsOnly bool) (string, bool) {
	trimmed := trimJSON(raw)
	if len(trimmed) == 0 {
		return "", false
	}
	if trimmed[0] == '"' {
		var s string
		if json.Unmarshal(trimmed, &s) == nil {
			return s, true
		}
		return "", false
	}
	if objectsOnly && trimmed[0] != '{' {
		return "", false
	}
	s := compactJSON(trimmed)
	return s, s != ""
}

func translateToolResultContent(raw json.RawMessage) (string, []openAIContentPart, error) {
	trimmed := trimJSON(raw)
	if len(trimmed) == 0 {
		return "", nil, nil
	}
	if trimmed[0] != '"' && trimmed[0] != '[' {
		return compactJSON(trimmed), nil, nil
	}
	text, blocks, err := decodeContent(trimmed)
	if err != nil || blocks == nil {
		return text, nil, err
	}
	var (
		texts  []string
		images []openAIContentPart
	)
	for _, block := range blocks {
		t, imgs, err := translateRichBlock(block)
		if err != nil {
			return "", nil, err
		}
		if t != "" {
			texts = append(texts, t)
		}
		images = append(images, imgs...)
	}
	return strings.Join(texts, "\n"), images, nil
}

func reasoningEffort(outputEffort string, thinking json.RawMessage) string {
	thinkingEffort, disabled := parseThinkingEffort(thinking)
	if disabled {
		return ""
	}
	if level, _, ok := lookupEffort(outputEffort); ok {
		return level
	}
	return thinkingEffort
}

func reasoningEffortFromThinking(raw json.RawMessage) string {
	effort, _ := parseThinkingEffort(raw)
	return effort
}

// parseThinkingEffort maps an Anthropic extended-thinking directive to an
// OpenAI reasoning_effort string using effortTiers' budget thresholds
// (low<=1024, medium<=4096, high above), and reports when thinking is disabled.
func parseThinkingEffort(raw json.RawMessage) (string, bool) {
	var cfg struct {
		Type         string          `json:"type"`
		BudgetTokens json.RawMessage `json:"budget_tokens"`
	}
	if decodeUseNumber(raw, &cfg) != nil {
		return "", false
	}
	switch strings.ToLower(cfg.Type) {
	case "disabled":
		return "", true
	case "adaptive":
		return "medium", false
	case "", "enabled":
	default:
		return "", false
	}
	// Parse as float so an overflowing budget still buckets as "high".
	var budget float64
	if json.Unmarshal(cfg.BudgetTokens, &budget) == nil && budget > 0 {
		switch {
		case budget <= float64(effortTiers["low"].budget):
			return "low", false
		case budget <= float64(effortTiers["medium"].budget):
			return "medium", false
		default:
			return "high", false
		}
	}
	if strings.EqualFold(cfg.Type, "enabled") {
		return "medium", false
	}
	return "", false
}

func translateToolChoice(choice *anthropicToolChoice) (any, error) {
	switch choice.Type {
	case "", "auto":
		return "auto", nil
	case "any":
		return "required", nil
	case "none":
		return "none", nil
	case "tool":
		if choice.Name == "" {
			return nil, invalidRequest("tool_choice tool name is required")
		}
		return map[string]any{
			"type":     "function",
			"function": map[string]any{"name": choice.Name},
		}, nil
	default:
		return nil, invalidRequest(fmt.Sprintf("unsupported tool_choice type %q; use auto, any, tool, or none", choice.Type))
	}
}

func logDroppedTopLevelFields(raw []byte) {
	var fields map[string]json.RawMessage
	if json.Unmarshal(raw, &fields) != nil {
		return
	}
	for _, key := range slices.Sorted(maps.Keys(fields)) {
		switch key {
		case "model", "system", "messages", "tools", "tool_choice",
			"max_tokens", "temperature", "top_p", "top_k", "stop_sequences",
			"stream", "stream_options", "provider", "thinking", "output_config",
			"cache_control":
		case "anthropic_version", "metadata", "context_management":
			logOnce("top:"+key, fmt.Sprintf("anthropic: dropping %s on local /v1/messages path", key))
		default:
			logOnce("top:"+key, fmt.Sprintf("anthropic: dropping unknown top-level field %q on local /v1/messages path", key))
		}
	}
}

func trimJSON(raw json.RawMessage) []byte {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil
	}
	return trimmed
}

func rawString(raw json.RawMessage) string {
	var out string
	_ = json.Unmarshal(raw, &out)
	return out
}

func compactJSON(raw []byte) string {
	var buf bytes.Buffer
	if err := json.Compact(&buf, raw); err == nil {
		return buf.String()
	}
	return ""
}

func decodeUseNumber(data []byte, v any) error {
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.UseNumber()
	return decoder.Decode(v)
}

// marshalJSON encodes v without escaping <, >, and & so copied text and tool
// arguments keep their exact characters.
func marshalJSON(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return bytes.TrimSuffix(buf.Bytes(), []byte("\n")), nil
}

func invalidRequest(message string) *Error {
	return &Error{Status: http.StatusBadRequest, Type: "invalid_request_error", Message: message}
}

func apiError(status int, message string) *Error {
	return &Error{Status: status, Type: "api_error", Message: message}
}

func logOnce(key, message string) {
	anthropicLogOnceMu.Lock()
	if _, seen := anthropicLogOnceKeys[key]; seen {
		anthropicLogOnceMu.Unlock()
		return
	}
	if len(anthropicLogOnceKeys) >= maxLogOnceKeys {
		first := !anthropicLogOnceSaturated
		anthropicLogOnceSaturated = true
		anthropicLogOnceMu.Unlock()
		if first {
			log.Printf(brand.Active().Slug+" anthropic: %d distinct compatibility warnings reached; suppressing further ones", maxLogOnceKeys)
		}
		return
	}
	anthropicLogOnceKeys[key] = struct{}{}
	anthropicLogOnceMu.Unlock()
	log.Print(brand.Active().Slug + " " + message)
}

func newRandomID(prefix string) string {
	var buf [12]byte
	if _, err := rand.Read(buf[:]); err == nil {
		return prefix + hex.EncodeToString(buf[:])
	}
	return prefix + "fallback"
}
