package proxy

import (
	"bytes"
	"encoding/json"
	"io"
	"math"
	"net/http"
	"slices"
	"strings"

	"github.com/Lore-Hex/AllRouter/internal/policy"
	"github.com/Lore-Hex/AllRouter/internal/sse"
)

const (
	// Responses streams repeat the entire answer in response.completed, so one
	// SSE line can exceed 1 MiB. Cap at 16 MiB and release oversized buffers
	// after scanning so one large event does not stay pinned.
	maxSSELineBytes         = 16 << 20
	maxRetainedSSELineBytes = 64 << 10
	maxFilterEventBytes     = 64 << 10
	maxCostMicro            = int64(maxTokenPriceUSD * 1e6)
)

type usageCapture struct {
	Usage         tokenUsage
	Model         string
	HasUsage      bool
	HasFinalUsage bool
}

type tokenDetails struct {
	CachedTokens int64 `json:"cached_tokens"`
}

// usageBody reads token counts and reported charges across all supported APIs.
type usageBody struct {
	PromptTokens        int64         `json:"prompt_tokens"`
	CompletionTokens    int64         `json:"completion_tokens"`
	InputTokens         int64         `json:"input_tokens"`
	OutputTokens        int64         `json:"output_tokens"`
	CacheReadTokens     int64         `json:"cache_read_input_tokens"`
	CacheCreationTokens int64         `json:"cache_creation_input_tokens"`
	PromptTokensDetails *tokenDetails `json:"prompt_tokens_details"`
	InputTokensDetails  *tokenDetails `json:"input_tokens_details"`
	TotalCostMicro      *int64        `json:"total_cost_microdollars"`
	CostMicro           *int64        `json:"cost_microdollars"`
	Cost                *float64      `json:"cost"`
	CostStatus          string        `json:"cost_status"`
}

func (u usageBody) tokens() tokenUsage {
	// Anthropic's input_tokens excludes cached tokens, while OpenAI's
	// prompt_tokens and Responses' input_tokens already include them.
	cacheRead := max(0, u.CacheReadTokens)
	prompt := max(max(0, u.PromptTokens), max(0, u.InputTokens)+cacheRead+max(0, u.CacheCreationTokens))
	cached := cacheRead
	if u.PromptTokensDetails != nil {
		cached = max(cached, u.PromptTokensDetails.CachedTokens)
	}
	if u.InputTokensDetails != nil {
		cached = max(cached, u.InputTokensDetails.CachedTokens)
	}
	usage := tokenUsage{
		PromptTokens:     prompt,
		CacheReadTokens:  min(cached, prompt),
		CompletionTokens: max(max(0, u.CompletionTokens), max(0, u.OutputTokens)),
	}
	usage.ChargedMicro, usage.Charged = u.chargedMicro()
	return usage
}

// chargedMicro reads total_cost_microdollars (includes sub-requests of a
// combined model), then cost_microdollars, then cost in dollars. Missing
// fields or pending/unknown status mean unknown; an explicit 0 is a known $0.
func (u usageBody) chargedMicro() (int64, bool) {
	switch strings.ToLower(strings.TrimSpace(u.CostStatus)) {
	case "pending", "unknown":
		return 0, false
	}
	for _, p := range []*int64{u.TotalCostMicro, u.CostMicro} {
		if p != nil {
			if *p >= 0 && *p <= maxCostMicro {
				return *p, true
			}
			return 0, false
		}
	}
	if u.Cost != nil {
		if cost, ok := usableTokenPrice(*u.Cost); ok {
			return int64(math.Round(cost * 1e6)), true
		}
	}
	return 0, false
}

// extractUsageAndModel reads a response body or stream event. Usage sits at
// top level except in Messages' message_start ("message") and Responses'
// response.completed ("response").
func extractUsageAndModel(body []byte) usageCapture {
	type carrier struct {
		Model string     `json:"model"`
		Usage *usageBody `json:"usage"`
	}
	var payload struct {
		Type string `json:"type"`
		carrier
		Message  carrier `json:"message"`
		Response carrier `json:"response"`
	}
	if json.Unmarshal(body, &payload) != nil {
		// "message" and "response" can be plain strings in other shapes.
		payload.Message, payload.Response = carrier{}, carrier{}
		if json.Unmarshal(body, &payload.carrier) != nil {
			return usageCapture{}
		}
	}
	var capture usageCapture
	var fallbackModel string
	for i, part := range [3]carrier{payload.carrier, payload.Message, payload.Response} {
		if strings.TrimSpace(part.Model) != "" {
			fallbackModel = part.Model
		}
		if part.Usage == nil {
			continue
		}
		if usage := part.Usage.tokens(); usage != (tokenUsage{}) {
			capture.Usage.merge(usage)
			capture.HasUsage = true
			if (i == 0 && payload.Type != "message_start") || (i == 2 && payload.Type != "response.created" && payload.Type != "response.in_progress") {
				capture.HasFinalUsage = true
			}
			if strings.TrimSpace(part.Model) != "" {
				capture.Model = part.Model
			}
		}
	}
	if capture.Model == "" {
		capture.Model = fallbackModel
	}
	return capture
}

func requestModel(body []byte, fallback string) string {
	var payload struct{ Model string }
	if len(body) > 0 && json.Unmarshal(body, &payload) == nil && strings.TrimSpace(payload.Model) != "" {
		return payload.Model
	}
	return fallback
}

func responseModel(capture usageCapture, fallback string) string {
	if strings.TrimSpace(capture.Model) != "" {
		return capture.Model
	}
	return fallback
}

func shouldCaptureUsage(route policy.Route, resp *http.Response) bool {
	return route == policy.RouteTrustedRouter || (resp.StatusCode >= 200 && resp.StatusCode < 300)
}

type streamUsageScanner struct {
	dec         sse.Decoder
	seen        usageCapture
	trackOutput bool
	outputEst   tokenEstimator
	onCharged   func(tokenUsage)
}

func (s *streamUsageScanner) Feed(p []byte) {
	if s.dec.MaxBytes == 0 {
		s.dec.MaxBytes = maxSSELineBytes
	}
	s.dec.Feed(p, s.processEvent)
}

func (s *streamUsageScanner) Finish() usageCapture {
	s.dec.Finish(s.processEvent)
	return s.seen
}

func (s *streamUsageScanner) StreamedTokens() int64 { return s.outputEst.total() }

func (s *streamUsageScanner) processEvent(data []byte) bool {
	data = bytes.TrimSpace(data)
	if len(data) == 0 || bytes.Equal(data, []byte("[DONE]")) {
		return true
	}
	if s.trackOutput {
		s.addStreamedDelta(data)
	}
	if !bytes.Contains(data, []byte(`"usage"`)) && !(s.trackOutput && !s.seen.HasUsage && bytes.Contains(data, []byte(`"model"`))) {
		return true
	}
	capture := extractUsageAndModel(data)
	// Counts only grow across a stream and Messages splits them over two events;
	// prefer the model named with the final real usage over an earlier alias.
	if capture.HasUsage {
		s.seen.Usage.merge(capture.Usage)
		s.seen.HasUsage = true
		if capture.HasFinalUsage {
			s.seen.HasFinalUsage = true
		}
		if strings.TrimSpace(capture.Model) != "" {
			s.seen.Model = capture.Model
		}
		if capture.Usage.Charged && s.onCharged != nil {
			s.onCharged(s.seen.Usage)
		}
	} else if !s.seen.HasUsage && strings.TrimSpace(capture.Model) != "" {
		s.seen.Model = capture.Model
	}
	return true
}

func (s *streamUsageScanner) addStreamedDelta(data []byte) {
	if !bytes.Contains(data, []byte(`"delta"`)) && !bytes.Contains(data, []byte(`"content_block"`)) {
		return
	}
	var ev struct {
		Delta   json.RawMessage `json:"delta"`
		Choices []struct {
			Delta struct {
				Content          string         `json:"content"`
				ReasoningContent string         `json:"reasoning_content"`
				Reasoning        string         `json:"reasoning"`
				Refusal          string         `json:"refusal"`
				ToolCalls        []chatToolCall `json:"tool_calls"`
			} `json:"delta"`
		} `json:"choices"`
		ContentBlock struct{ Type, Name string } `json:"content_block"`
	}
	if json.Unmarshal(data, &ev) != nil {
		return
	}
	for _, ch := range ev.Choices {
		s.outputEst.addTexts(ch.Delta.Content, ch.Delta.ReasoningContent, ch.Delta.Reasoning, ch.Delta.Refusal)
		s.outputEst.addToolCalls(ch.Delta.ToolCalls)
	}
	if ev.ContentBlock.Type == "tool_use" {
		s.outputEst.addText(ev.ContentBlock.Name)
	}
	var text string
	if json.Unmarshal(ev.Delta, &text) == nil {
		s.outputEst.addText(text)
		return
	}
	var d struct {
		Text        string `json:"text"`
		Thinking    string `json:"thinking"`
		PartialJSON string `json:"partial_json"`
	}
	if json.Unmarshal(ev.Delta, &d) == nil {
		s.outputEst.addTexts(d.Text, d.Thinking, d.PartialJSON)
	}
}

// sseUsageFilter scans SSE events before forwarding them and, unless passAll
// is set, drops empty-choices usage events requested on the client's behalf.
type sseUsageFilter struct {
	dst         io.Writer
	scanner     *streamUsageScanner
	passAll     bool
	buf         []byte
	passthrough bool
	sawNL       bool
}

func (f *sseUsageFilter) Write(p []byte) (int, error) {
	if f.passAll {
		return len(p), f.flush(p, false)
	}
	total := len(p)
	for len(p) > 0 {
		if f.passthrough {
			end := f.findBoundary(p)
			if end < 0 {
				return total, f.flush(p, false)
			}
			if err := f.flush(p[:end], false); err != nil {
				return 0, err
			}
			f.passthrough, p = false, p[end:]
			continue
		}
		n := min(len(p), maxFilterEventBytes-len(f.buf))
		f.buf, p = append(f.buf, p[:n]...), p[n:]
		for event, rest, ok := nextSSEEvent(f.buf); ok; event, rest, ok = nextSSEEvent(f.buf) {
			if err := f.flush(event, true); err != nil {
				return 0, err
			}
			f.buf = f.buf[:copy(f.buf, rest)]
		}
		if len(f.buf) >= maxFilterEventBytes {
			if err := f.flush(f.buf, false); err != nil {
				return 0, err
			}
			f.sawNL = false
			f.findBoundary(f.buf[max(0, len(f.buf)-3):])
			f.buf, f.passthrough = f.buf[:0], true
		}
	}
	return total, nil
}

func (f *sseUsageFilter) Close() error {
	if len(f.buf) == 0 {
		return nil
	}
	rest := f.buf
	f.buf = nil
	return f.flush(rest, true)
}

func (f *sseUsageFilter) flush(p []byte, filter bool) error {
	if f.scanner != nil {
		f.scanner.Feed(p)
	}
	if filter && isEmptyChoicesUsageEvent(p) {
		return nil
	}
	_, err := f.dst.Write(p)
	return err
}

func (f *sseUsageFilter) findBoundary(p []byte) int {
	for i, b := range p {
		if b == '\r' {
			continue
		}
		if b == '\n' {
			if f.sawNL {
				f.sawNL = false
				return i + 1
			}
			f.sawNL = true
		} else {
			f.sawNL = false
		}
	}
	return -1
}

func isEmptyChoicesUsageEvent(event []byte) bool {
	if !bytes.Contains(event, []byte(`"usage"`)) || !bytes.Contains(event, []byte(`"choices"`)) {
		return false
	}
	var data []byte
	for _, line := range bytes.Split(event, []byte("\n")) {
		if part, ok := bytes.CutPrefix(bytes.TrimSuffix(line, []byte("\r")), []byte("data:")); ok {
			if len(data) > 0 {
				data = append(data, '\n')
			}
			data = append(data, bytes.TrimPrefix(part, []byte(" "))...)
		}
	}
	var chunk struct {
		Choices *[]json.RawMessage `json:"choices"`
		Usage   json.RawMessage    `json:"usage"`
		Error   json.RawMessage    `json:"error"`
	}
	if json.Unmarshal(bytes.TrimSpace(data), &chunk) != nil {
		return false
	}
	return chunk.Choices != nil && len(*chunk.Choices) == 0 && hasJSONValue(chunk.Usage) && !hasJSONValue(chunk.Error)
}

func hasJSONValue(raw json.RawMessage) bool {
	t := bytes.TrimSpace(raw)
	return len(t) > 0 && !bytes.Equal(t, []byte("null"))
}

type chatToolCall struct {
	Function struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	} `json:"function"`
}

func (e *tokenEstimator) addTexts(texts ...string) {
	for _, s := range texts {
		e.addText(s)
	}
}

func (e *tokenEstimator) addRawText(raw json.RawMessage) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return
	}
	if trimmed[0] == '"' {
		var s string
		if json.Unmarshal(trimmed, &s) == nil {
			e.addText(s)
			return
		}
	}
	e.addText(string(trimmed))
}

func (e *tokenEstimator) addToolCalls(calls []chatToolCall) {
	for _, tc := range calls {
		e.addText(tc.Function.Name)
		e.addRawText(tc.Function.Arguments)
	}
}

func estimateRequestTokens(endpoint endpointFamily, raw []byte) int64 {
	if len(raw) == 0 {
		return 0
	}
	switch endpoint {
	case endpointMessages:
		return estimateAnthropicInputTokens(raw)
	case endpointEmbeddings:
		return estimateEmbeddingTokens(raw)
	case endpointChatCompletions, endpointResponses:
	default:
		return 0
	}
	var req struct {
		Instructions string          `json:"instructions"`
		Input        json.RawMessage `json:"input"`
		Messages     json.RawMessage `json:"messages"`
		Tools        []struct {
			Name, Description  string
			Parameters, Format any
			Function           struct {
				Name, Description string
				Parameters        any
			}
		} `json:"tools"`
	}
	if json.Unmarshal(raw, &req) != nil {
		return 0
	}
	var est tokenEstimator
	est.addText(req.Instructions)
	est.addOpenAIItems(req.Input, true, false)
	est.addOpenAIItems(req.Messages, false, true)
	for _, tool := range req.Tools {
		est.addTexts(tool.Name, tool.Description, tool.Function.Name, tool.Function.Description)
		est.addJSON(tool.Parameters)
		est.addJSON(tool.Format)
		est.addJSON(tool.Function.Parameters)
	}
	return est.total()
}

// addOpenAIItems walks a string or array of chat messages, content parts, or
// Responses input items, charging images a fixed token budget instead of text.
func (e *tokenEstimator) addOpenAIItems(raw json.RawMessage, countTopString, countEachElement bool) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return
	}
	if trimmed[0] == '"' {
		var s string
		if json.Unmarshal(trimmed, &s) == nil {
			if countTopString {
				e.messages++
			}
			e.addText(s)
		}
		return
	}
	if trimmed[0] != '[' {
		return
	}
	var rawItems []json.RawMessage
	if json.Unmarshal(trimmed, &rawItems) != nil {
		return
	}
	for _, rawItem := range rawItems {
		rawItem = bytes.TrimSpace(rawItem)
		if len(rawItem) == 0 {
			continue
		}
		if rawItem[0] == '"' {
			if countEachElement {
				e.messages++
			}
			e.addRawText(rawItem)
			continue
		}
		var item struct {
			Type, Role, Name                                 string
			Text, Arguments, Input, Content, Output, Summary json.RawMessage
			Reasoning, Refusal                               json.RawMessage
			ReasoningContent                                 json.RawMessage `json:"reasoning_content"`
			ToolCalls                                        json.RawMessage `json:"tool_calls"`
		}
		if json.Unmarshal(rawItem, &item) != nil {
			continue
		}
		if item.Type == "image_url" || item.Type == "input_image" {
			e.images++
			continue
		}
		if countEachElement || item.Role != "" || item.Type == "message" {
			e.messages++
		}
		e.addText(item.Name)
		for _, f := range [6]json.RawMessage{item.Text, item.Arguments, item.Input, item.Reasoning, item.ReasoningContent, item.Refusal} {
			e.addRawText(f)
		}
		var calls []chatToolCall
		if len(item.ToolCalls) > 0 && json.Unmarshal(item.ToolCalls, &calls) == nil {
			e.addToolCalls(calls)
		}
		e.addOpenAIItems(item.Content, false, false)
		e.addOpenAIItems(item.Output, false, false)
		var summary []struct{ Text json.RawMessage }
		if len(item.Summary) > 0 && json.Unmarshal(item.Summary, &summary) == nil {
			for _, s := range summary {
				e.addRawText(s.Text)
			}
		}
	}
}

// estimateResponseTokens estimates the output tokens of a JSON answer, in the
// shape of any of the three APIs, that says nothing about its usage.
func estimateResponseTokens(body []byte) int64 {
	var resp struct {
		Choices []struct{ Message json.RawMessage } // chat completions
		Content any                                 // Messages
		Output  json.RawMessage                     // Responses
	}
	if json.Unmarshal(body, &resp) != nil {
		return 0
	}
	var est tokenEstimator
	for _, choice := range resp.Choices {
		est.addOpenAIItems(slices.Concat([]byte("["), choice.Message, []byte("]")), false, false)
	}
	est.addContent(resp.Content)
	est.addOpenAIItems(resp.Output, false, false)
	return est.total()
}

// estimateEmbeddingTokens estimates input tokens for /v1/embeddings requests,
// where input may be a string, a list of strings, a list of token IDs, or a
// list of token-ID lists.
func estimateEmbeddingTokens(raw []byte) int64 {
	var req struct {
		Input json.RawMessage `json:"input"`
	}
	if json.Unmarshal(raw, &req) != nil {
		return 0
	}
	trimmed := bytes.TrimSpace(req.Input)
	if len(trimmed) == 0 {
		return 0
	}
	var est tokenEstimator
	if trimmed[0] == '"' {
		var s string
		if json.Unmarshal(trimmed, &s) == nil {
			est.addText(s)
		}
		return est.total()
	}
	if trimmed[0] != '[' {
		return 0
	}
	var items []json.RawMessage
	if json.Unmarshal(trimmed, &items) != nil {
		return 0
	}
	var tokenIDs int64
	for _, item := range items {
		item = bytes.TrimSpace(item)
		if len(item) == 0 {
			continue
		}
		switch item[0] {
		case '"':
			var s string
			if json.Unmarshal(item, &s) == nil {
				est.addText(s)
			}
		case '[':
			var nums []float64
			if json.Unmarshal(item, &nums) == nil {
				tokenIDs += int64(len(nums))
			}
		default:
			if item[0] == '-' || (item[0] >= '0' && item[0] <= '9') {
				var n float64
				if json.Unmarshal(item, &n) == nil {
					tokenIDs++
				}
			}
		}
	}
	return est.total() + tokenIDs
}
