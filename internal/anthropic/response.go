package anthropic

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
)

const maxToolArgsBytes = 8 << 20

type openAIChatResponse struct {
	Choices      []openAIChoice   `json:"choices"`
	StoppingWord json.RawMessage  `json:"stopping_word"`
	Usage        *openAIUsageBody `json:"usage"`
	Error        json.RawMessage  `json:"error"`
}

type openAIStopFields struct {
	StopReason   json.RawMessage `json:"stop_reason"`
	StopSequence json.RawMessage `json:"stop_sequence"`
	StopWord     json.RawMessage `json:"stop_word"`
	StoppingWord json.RawMessage `json:"stopping_word"`
}

type openAIMessageContent struct {
	Content          json.RawMessage `json:"content"`
	Refusal          json.RawMessage `json:"refusal"`
	ReasoningContent json.RawMessage `json:"reasoning_content"`
	Reasoning        json.RawMessage `json:"reasoning"`
}

func (m openAIMessageContent) text() string {
	return responseContentText(m.Content) + responseContentText(m.Refusal)
}

// reasoningText prefers DeepSeek/Kimi's reasoning_content spelling over plain
// reasoning and ignores non-string shapes.
func (m openAIMessageContent) reasoningText() string {
	if s := rawString(m.ReasoningContent); s != "" {
		return s
	}
	return rawString(m.Reasoning)
}

type openAIChoice struct {
	Message struct {
		openAIMessageContent
		ToolCalls []openAIResponseToolCall `json:"tool_calls"`
	} `json:"message"`
	FinishReason string `json:"finish_reason"`
	openAIStopFields
}

type openAIResponseToolCall struct {
	ID       string `json:"id"`
	Function struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	} `json:"function"`
}

type openAIUsageBody struct {
	PromptTokens        int64 `json:"prompt_tokens"`
	CompletionTokens    int64 `json:"completion_tokens"`
	PromptTokensDetails *struct {
		CachedTokens int64 `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
	CachedTokensTop      int64 `json:"cached_tokens"`
	PromptCacheHitTokens int64 `json:"prompt_cache_hit_tokens"`
	CacheReadInputTokens int64 `json:"cache_read_input_tokens"`
}

func (u *openAIUsageBody) cachedTokens() int64 {
	if u == nil {
		return 0
	}
	if u.PromptTokensDetails != nil && u.PromptTokensDetails.CachedTokens > 0 {
		return u.PromptTokensDetails.CachedTokens
	}
	for _, n := range []int64{u.CachedTokensTop, u.PromptCacheHitTokens, u.CacheReadInputTokens} {
		if n > 0 {
			return n
		}
	}
	return 0
}

// toResponseUsage converts internal accounting to Anthropic's usage shape,
// subtracting cached prompt tokens from input_tokens because OpenAI's
// prompt_tokens includes them while Anthropic reports them separately.
func (u Usage) toResponseUsage() responseUsage {
	input := u.PromptTokens
	if u.CachedTokens > 0 {
		input = max(u.PromptTokens-u.CachedTokens, 0)
	}
	return responseUsage{
		InputTokens:          input,
		OutputTokens:         u.CompletionTokens,
		CacheReadInputTokens: u.CachedTokens,
	}
}

type messageResponse struct {
	ID           string        `json:"id"`
	Type         string        `json:"type"`
	Role         string        `json:"role"`
	Model        string        `json:"model"`
	Content      any           `json:"content"`
	StopReason   any           `json:"stop_reason"`
	StopSequence *string       `json:"stop_sequence"`
	Usage        responseUsage `json:"usage"`
}

type responseUsage struct {
	InputTokens          int64 `json:"input_tokens"`
	OutputTokens         int64 `json:"output_tokens"`
	CacheReadInputTokens int64 `json:"cache_read_input_tokens,omitempty"`
}

type responseBlock struct {
	Type     string `json:"type"`
	Text     string `json:"text,omitempty"`
	Thinking string `json:"thinking,omitempty"`
	ID       string `json:"id,omitempty"`
	Name     string `json:"name,omitempty"`
	Input    any    `json:"input,omitempty"`
}

// TranslateResponse converts a non-streaming OpenAI chat completion response
// from the local leg into an Anthropic MessageResponse.
func TranslateResponse(raw []byte, visibleModel string) ([]byte, Usage, error) {
	var in openAIChatResponse
	if err := decodeUseNumber(raw, &in); err != nil {
		return nil, Usage{}, apiError(502, fmt.Sprintf("decode local response: %v", err))
	}
	if msg := upstreamErrorMessage(in.Error, "local response contained an error"); msg != "" {
		return nil, Usage{}, apiError(502, msg)
	}
	if len(in.Choices) == 0 {
		return nil, Usage{}, apiError(502, "local response contained no choices")
	}
	choice := in.Choices[0]

	blocks := make([]responseBlock, 0, 2+len(choice.Message.ToolCalls))
	if reasoning := choice.Message.reasoningText(); reasoning != "" {
		blocks = append(blocks, responseBlock{Type: "thinking", Thinking: reasoning})
	}
	if text := choice.Message.text(); text != "" {
		blocks = append(blocks, responseBlock{Type: "text", Text: text})
	}
	for _, call := range choice.Message.ToolCalls {
		if len(call.Function.Arguments) > maxToolArgsBytes {
			return nil, Usage{}, apiError(502, "local tool call arguments exceeded 8 MiB limit")
		}
		id := strings.TrimSpace(call.ID)
		if id == "" {
			id = makeToolCallID()
		}
		blocks = append(blocks, responseBlock{
			Type:  "tool_use",
			ID:    id,
			Name:  call.Function.Name,
			Input: parseToolInput(call.Function.Arguments),
		})
	}

	var usage Usage
	if in.Usage != nil {
		usage = Usage{
			PromptTokens:     in.Usage.PromptTokens,
			CompletionTokens: in.Usage.CompletionTokens,
			CachedTokens:     in.Usage.cachedTokens(),
			HasUsage:         true,
		}
	}
	stopReason := mapOpenAIFinishReason(choice.FinishReason)
	var stopSeq *string
	if stopReason != "max_tokens" {
		stopSeq = matchedStopSequence(choice.FinishReason, choice.openAIStopFields, in.StoppingWord)
		if stopSeq != nil {
			stopReason = "stop_sequence"
		}
		if len(choice.Message.ToolCalls) > 0 {
			stopReason = "tool_use"
			stopSeq = nil
		}
	}
	out := messageResponse{
		ID:           makeMessageID(),
		Type:         "message",
		Role:         "assistant",
		Model:        visibleModel,
		Content:      blocks,
		StopReason:   stopReason,
		StopSequence: stopSeq,
		Usage:        usage.toResponseUsage(),
	}
	body, err := marshalJSON(out)
	if err != nil {
		return nil, Usage{}, err
	}
	return body, usage, nil
}

// matchedStopSequence extracts the matched stop sequence reported by servers
// such as vLLM (choice.stop_reason as a string) or llama.cpp (stopping_word /
// stop_word / stop_sequence).
func matchedStopSequence(finishReason string, stop openAIStopFields, topStoppingWord json.RawMessage) *string {
	for _, candidate := range []json.RawMessage{stop.StopSequence, stop.StopWord, stop.StoppingWord, topStoppingWord} {
		if s := rawString(candidate); s != "" {
			return &s
		}
	}
	if finishReason == "stop" || finishReason == "stop_sequence" {
		if s := rawString(stop.StopReason); s != "" {
			return &s
		}
	}
	return nil
}

func responseContentText(raw json.RawMessage) string {
	trimmed := trimJSON(raw)
	if len(trimmed) == 0 {
		return ""
	}
	if trimmed[0] == '"' {
		return rawString(trimmed)
	}
	var parts []struct {
		Text    string `json:"text"`
		Refusal string `json:"refusal"`
	}
	if err := json.Unmarshal(trimmed, &parts); err == nil {
		var out strings.Builder
		for _, part := range parts {
			out.WriteString(part.Text)
			out.WriteString(part.Refusal)
		}
		return out.String()
	}
	return ""
}

// parseToolInput accepts arguments either as a JSON-encoded string (OpenAI
// standard) or as an inline JSON object (some Ollama/local builds), decoding
// numbers with UseNumber so large integers survive round-trips.
func parseToolInput(raw json.RawMessage) any {
	trimmed := trimJSON(raw)
	if len(trimmed) == 0 {
		return map[string]any{}
	}
	if trimmed[0] == '"' {
		trimmed = bytes.TrimSpace([]byte(rawString(trimmed)))
	}
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return map[string]any{}
	}
	var input map[string]any
	if err := decodeUseNumber(trimmed, &input); err != nil || input == nil {
		return map[string]any{}
	}
	return input
}

func mapOpenAIFinishReason(reason string) string {
	switch reason {
	case "stop":
		return "end_turn"
	case "stop_sequence":
		return "stop_sequence"
	case "length":
		return "max_tokens"
	case "tool_calls", "function_call":
		return "tool_use"
	case "content_filter":
		// "refusal" is the Anthropic-valid stop_reason for a filtered/blocked
		// turn; mapping to end_turn would hide the stop.
		return "refusal"
	default:
		return "end_turn"
	}
}
