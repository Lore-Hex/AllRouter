package anthropic

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"slices"
	"strings"

	"github.com/Lore-Hex/AllRouter/internal/sse"
)

const (
	maxStreamLineBytes = 1 << 20
	maxHeldToolCalls   = 256
)

var (
	errToolArgsLimit    = errors.New("local tool call arguments exceeded 8 MiB limit")
	errHeldContentLimit = errors.New("buffered stream content exceeded 8 MiB limit")
)

type openAIStreamChunk struct {
	Choices []struct {
		Delta struct {
			openAIMessageContent
			ToolCalls []openAIStreamToolCallDelta `json:"tool_calls"`
		} `json:"delta"`
		FinishReason string `json:"finish_reason"`
		openAIStopFields
	} `json:"choices"`
	StoppingWord json.RawMessage  `json:"stopping_word"`
	Usage        *openAIUsageBody `json:"usage"`
	Error        json.RawMessage  `json:"error"`
}

type openAIStreamToolCallDelta struct {
	Index int `json:"index"`
	openAIResponseToolCall
}

// jsonTracker tracks whether streamed tool arguments have formed one complete
// top-level JSON object or array, in O(1) memory across arbitrary chunk splits.
type jsonTracker struct {
	started, done, invalid bool
	depth                  int
	inString, escaped      bool
}

func (t *jsonTracker) complete() bool { return t.done && !t.invalid }

func (t *jsonTracker) feed(s string) {
	for i := 0; i < len(s) && !t.invalid; i++ {
		c := s[i]
		if t.inString {
			if t.escaped {
				t.escaped = false
			} else if c == '\\' {
				t.escaped = true
			} else if c == '"' {
				t.inString = false
			}
			continue
		}
		if c == ' ' || c == '\t' || c == '\n' || c == '\r' {
			continue
		}
		if t.done || (!t.started && c != '{' && c != '[') {
			t.invalid = true
			return
		}
		switch c {
		case '{', '[':
			t.started = true
			t.depth++
		case '}', ']':
			if t.depth--; t.depth < 0 {
				t.invalid = true
			} else if t.depth == 0 {
				t.done = true
			}
		case '"':
			t.inString = true
		}
	}
}

type streamToolCall struct {
	id        string // what the server calls it; it may come late or never
	name      string
	args      strings.Builder // populated only while held
	argsBytes int
	json      jsonTracker
	started   bool
	closed    bool
}

// isNewCall reports whether a delta reusing an upstream index begins a fresh
// tool call (as older Ollama builds do when sending every parallel call at
// index 0) rather than continuing c.
func (c *streamToolCall) isNewCall(deltaID, deltaName string) bool {
	if deltaName != "" && c.name != "" && deltaName != c.name {
		return true
	}
	if deltaID != "" && c.id != "" {
		return deltaID != c.id
	}
	return deltaName != "" && c.json.complete()
}

type heldContent struct {
	kind string
	text strings.Builder
}

type streamTranslator struct {
	w                    io.Writer
	visibleModel         string
	started              bool
	nextBlockIndex       int
	openKind             string
	openBlockIndex       int
	activeTool           *streamToolCall
	toolsByIndex         map[int]*streamToolCall
	heldTools            []*streamToolCall
	usedToolIDs          map[string]bool
	bufferedToolBytes    int
	heldContent          []heldContent
	bufferedContentBytes int
	sawAnyTool           bool
	usage                Usage
}

// TranslateStream converts OpenAI chat-completions SSE from the local leg into
// Anthropic /v1/messages SSE. Nothing is written until the server has sent a
// chunk, and content blocks open and close strictly one at a time with rising
// indexes as Anthropic clients require.
func TranslateStream(r io.Reader, w io.Writer, visibleModel string) (Usage, error) {
	state := &streamTranslator{
		w:            w,
		visibleModel: visibleModel,
		toolsByIndex: map[int]*streamToolCall{},
		usedToolIDs:  map[string]bool{},
	}
	stopReason := "end_turn"
	var stopSequence *string
	sawFinish := false
	sawDone := false

	fail := func(msg string, err error) (Usage, error) {
		if state.openKind != "tool_use" || state.activeTool.started {
			_ = state.closeBlock()
		}
		_ = writeEvent(w, streamEvent{Type: "error", Error: &Error{Type: "api_error", Message: msg}})
		return state.usage, err
	}

	var streamErr error
	dec := sse.Decoder{MaxBytes: maxStreamLineBytes, FailOnOversized: true}
	if err := dec.Read(r, func(data []byte) bool {
		payload := bytes.TrimSpace(data)
		if len(payload) == 0 {
			return true
		}
		if bytes.Equal(payload, []byte("[DONE]")) {
			sawDone = true
			return false
		}
		var chunk openAIStreamChunk
		if err := decodeUseNumber(payload, &chunk); err != nil {
			// Skip malformed chunks rather than aborting a live stream.
			return true
		}
		if msg := upstreamErrorMessage(chunk.Error, "upstream stream error"); msg != "" {
			_, streamErr = fail(msg, errors.New(msg))
			return false
		}
		state.latchUsage(chunk.Usage)
		if len(chunk.Choices) == 0 {
			return true
		}
		choice := chunk.Choices[0]
		for _, part := range [2][2]string{
			{"thinking", choice.Delta.reasoningText()},
			{"text", choice.Delta.text()},
		} {
			if part[1] == "" {
				continue
			}
			if err := state.writeContentDelta(part[0], part[1]); err != nil {
				if errors.Is(err, errHeldContentLimit) {
					_, streamErr = fail(err.Error(), err)
				} else {
					streamErr = err
				}
				return false
			}
		}
		for _, delta := range choice.Delta.ToolCalls {
			if err := state.writeToolDelta(delta); err != nil {
				if errors.Is(err, errToolArgsLimit) {
					_, streamErr = fail(err.Error(), err)
				} else {
					streamErr = err
				}
				return false
			}
		}
		if choice.FinishReason != "" {
			sawFinish = true
			stopReason = mapOpenAIFinishReason(choice.FinishReason)
			stopSequence = nil
			if stopReason != "max_tokens" {
				if seq := matchedStopSequence(choice.FinishReason, choice.openAIStopFields, chunk.StoppingWord); seq != nil {
					stopSequence = seq
					stopReason = "stop_sequence"
				}
			}
		}
		return true
	}); err != nil {
		if errors.Is(err, sse.ErrEventTooLarge) {
			msg := "the local server sent an event larger than 1 MiB"
			return fail(msg, fmt.Errorf("%s: %w", msg, err))
		}
		return fail(fmt.Sprintf("read OpenAI stream: %v", err), err)
	}
	if streamErr != nil {
		return state.usage, streamErr
	}
	if !sawFinish && !sawDone {
		err := errors.New("upstream stream ended before completion")
		return fail(err.Error(), err)
	}
	if err := state.ensureStarted(); err != nil {
		return state.usage, err
	}
	if err := state.closeBlock(); err != nil {
		return state.usage, err
	}
	if err := state.flushHeldTools(); err != nil {
		return state.usage, err
	}
	if err := state.flushHeldContent(); err != nil {
		return state.usage, err
	}
	if err := state.closeBlock(); err != nil {
		return state.usage, err
	}
	if state.sawAnyTool && stopReason != "max_tokens" {
		stopReason = "tool_use"
		stopSequence = nil
	}
	u := state.usage.toResponseUsage()
	if err := writeEvent(w, streamEvent{
		Type:  "message_delta",
		Delta: messageDelta{StopReason: stopReason, StopSequence: stopSequence},
		Usage: &u,
	}); err != nil {
		return state.usage, err
	}
	if err := writeEvent(w, streamEvent{Type: "message_stop"}); err != nil {
		return state.usage, err
	}
	return state.usage, nil
}

// latchUsage keeps the largest non-zero counts seen so far. Some servers send a
// trailing chunk with usage:{0,0}, which must not overwrite earlier totals.
func (s *streamTranslator) latchUsage(u *openAIUsageBody) {
	if u == nil {
		return
	}
	cached := u.cachedTokens()
	if u.PromptTokens <= 0 && u.CompletionTokens <= 0 && cached <= 0 {
		return
	}
	s.usage.PromptTokens = max(s.usage.PromptTokens, u.PromptTokens)
	s.usage.CompletionTokens = max(s.usage.CompletionTokens, u.CompletionTokens)
	s.usage.CachedTokens = max(s.usage.CachedTokens, cached)
	s.usage.HasUsage = true
}

func (s *streamTranslator) ensureStarted() error {
	if s.started {
		return nil
	}
	s.started = true
	return writeEvent(s.w, streamEvent{
		Type: "message_start",
		Message: &messageResponse{
			ID:      makeMessageID(),
			Type:    "message",
			Role:    "assistant",
			Model:   s.visibleModel,
			Content: []any{},
			Usage:   s.usage.toResponseUsage(),
		},
	})
}

func (s *streamTranslator) openBlock(kind string, block any) error {
	if err := s.ensureStarted(); err != nil {
		return err
	}
	idx := s.nextBlockIndex
	s.nextBlockIndex++
	s.openKind = kind
	s.openBlockIndex = idx
	return writeEvent(s.w, streamEvent{Type: "content_block_start", Index: &idx, ContentBlock: block})
}

func (s *streamTranslator) writeDelta(delta any) error {
	idx := s.openBlockIndex
	return writeEvent(s.w, streamEvent{Type: "content_block_delta", Index: &idx, Delta: delta})
}

func (s *streamTranslator) closeBlock() error {
	if s.openKind == "" {
		return nil
	}
	if s.openKind == "tool_use" {
		if !s.activeTool.started {
			if err := s.startTool(s.activeTool); err != nil {
				return err
			}
		}
		s.activeTool.closed = true
		s.activeTool = nil
	}
	s.openKind = ""
	idx := s.openBlockIndex
	return writeEvent(s.w, streamEvent{Type: "content_block_stop", Index: &idx})
}

// awaitsToolArgs reports whether a tool call may still receive arguments.
func (s *streamTranslator) awaitsToolArgs() bool {
	awaits := func(c *streamToolCall) bool { return !c.closed && !c.json.complete() }
	return s.activeTool != nil && awaits(s.activeTool) || slices.ContainsFunc(s.heldTools, awaits)
}

func (s *streamTranslator) writeContentDelta(kind, text string) error {
	// Keep text and thinking back while a tool call is still receiving arguments
	// so the tool block is not closed early and the rest of its arguments dropped.
	if s.awaitsToolArgs() {
		if s.bufferedContentBytes+len(text) > maxToolArgsBytes {
			return errHeldContentLimit
		}
		s.bufferedContentBytes += len(text)
		if n := len(s.heldContent); n > 0 && s.heldContent[n-1].kind == kind {
			s.heldContent[n-1].text.WriteString(text)
		} else {
			s.heldContent = append(s.heldContent, heldContent{kind: kind})
			s.heldContent[len(s.heldContent)-1].text.WriteString(text)
		}
		return nil
	}
	if err := s.flushHeldContent(); err != nil {
		return err
	}
	return s.emitContentDelta(kind, text)
}

func (s *streamTranslator) flushHeldContent() error {
	if len(s.heldContent) == 0 {
		return nil
	}
	held := s.heldContent
	s.heldContent = nil
	s.bufferedContentBytes = 0
	for i := range held {
		if err := s.emitContentDelta(held[i].kind, held[i].text.String()); err != nil {
			return err
		}
	}
	return nil
}

func (s *streamTranslator) emitContentDelta(kind, text string) error {
	var block, delta any = textEvent{Type: "text"}, textEvent{Type: "text_delta", Text: text}
	if kind == "thinking" {
		block, delta = thinkingEvent{Type: "thinking"}, thinkingEvent{Type: "thinking_delta", Thinking: text}
	}
	if s.openKind != kind {
		if err := s.closeBlock(); err != nil {
			return err
		}
		if err := s.flushHeldTools(); err != nil {
			return err
		}
		if err := s.openBlock(kind, block); err != nil {
			return err
		}
	}
	return s.writeDelta(delta)
}

func (s *streamTranslator) writeToolDelta(delta openAIStreamToolCallDelta) error {
	deltaID := strings.TrimSpace(delta.ID)
	deltaName := delta.Function.Name
	args, _ := rawToolArgs(delta.Function.Arguments, true)

	call := s.toolsByIndex[delta.Index]
	if call != nil && call.isNewCall(deltaID, deltaName) {
		if call == s.activeTool {
			if err := s.closeBlock(); err != nil {
				return err
			}
		}
		call.closed = true
		call = nil
	}
	if call == nil && !s.awaitsToolArgs() {
		// Text that came before this call also goes out before it.
		if err := s.flushHeldContent(); err != nil {
			return err
		}
	}
	if call != nil && call.closed {
		return nil
	}
	s.sawAnyTool = true

	if call == nil {
		call = &streamToolCall{id: deltaID, name: deltaName}
		s.toolsByIndex[delta.Index] = call
		if s.openKind == "tool_use" || len(s.heldTools) > 0 {
			// Hold concurrent tool calls so blocks emit strictly one at a time.
			if len(s.heldTools) >= maxHeldToolCalls {
				return errToolArgsLimit
			}
			s.heldTools = append(s.heldTools, call)
		} else {
			if err := s.closeBlock(); err != nil {
				return err
			}
			s.openKind = "tool_use"
			s.activeTool = call
		}
	} else {
		if call.id == "" {
			call.id = deltaID
		}
		if call.name == "" {
			call.name = deltaName // servers send a name in one piece
		}
	}

	if call != s.activeTool {
		if args != "" {
			if s.bufferedToolBytes+len(args) > maxToolArgsBytes {
				return errToolArgsLimit
			}
			call.args.WriteString(args)
			call.json.feed(args)
			s.bufferedToolBytes += len(args)
		}
		return nil
	}
	return s.emitActiveTool(call, args)
}

func (s *streamTranslator) startTool(call *streamToolCall) error {
	id := call.id
	if id == "" || s.usedToolIDs[id] {
		id = makeToolCallID()
	}
	s.usedToolIDs[id] = true
	call.started = true
	return s.openBlock("tool_use", toolUseBlock{
		Type:  "tool_use",
		ID:    id,
		Name:  call.name,
		Input: map[string]any{},
	})
}

func (s *streamTranslator) emitActiveTool(call *streamToolCall, args string) error {
	if !call.started {
		if call.name == "" && args == "" {
			return nil
		}
		if err := s.startTool(call); err != nil {
			return err
		}
	}
	if args == "" {
		return nil
	}
	if call.argsBytes+len(args) > maxToolArgsBytes {
		return errToolArgsLimit
	}
	call.argsBytes += len(args)
	call.json.feed(args)
	return s.writeDelta(inputJSONDelta{Type: "input_json_delta", PartialJSON: args})
}

func (s *streamTranslator) flushHeldTools() error {
	for _, call := range s.heldTools {
		args := call.args.String()
		s.bufferedToolBytes -= len(args)
		call.args.Reset()
		call.argsBytes = 0
		call.json = jsonTracker{}

		s.openKind = "tool_use"
		s.activeTool = call
		if err := s.emitActiveTool(call, args); err != nil {
			return err
		}
		if err := s.closeBlock(); err != nil {
			return err
		}
	}
	s.heldTools = nil
	return nil
}

func upstreamErrorMessage(raw json.RawMessage, fallback string) string {
	trimmed := trimJSON(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("false")) {
		return ""
	}
	if trimmed[0] == '"' {
		return strings.TrimSpace(rawString(trimmed))
	}
	var obj struct {
		Message string `json:"message"`
	}
	if json.Unmarshal(trimmed, &obj) == nil && strings.TrimSpace(obj.Message) != "" {
		return strings.TrimSpace(obj.Message)
	}
	return fallback
}

func writeEvent(w io.Writer, ev streamEvent) error {
	body, err := marshalJSON(ev)
	if err != nil {
		return err
	}
	_, err = fmt.Fprintf(w, "event: %s\ndata: %s\n\n", ev.Type, body)
	return err
}

type streamEvent struct {
	Type         string           `json:"type"`
	Index        *int             `json:"index,omitempty"`
	Message      *messageResponse `json:"message,omitempty"`
	ContentBlock any              `json:"content_block,omitempty"`
	Delta        any              `json:"delta,omitempty"`
	Usage        *responseUsage   `json:"usage,omitempty"`
	Error        *Error           `json:"error,omitempty"`
}

type textEvent struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

type thinkingEvent struct {
	Type     string `json:"type"`
	Thinking string `json:"thinking"`
}

type toolUseBlock struct {
	Type  string `json:"type"`
	ID    string `json:"id"`
	Name  string `json:"name"`
	Input any    `json:"input"`
}

type inputJSONDelta struct {
	Type        string `json:"type"`
	PartialJSON string `json:"partial_json"`
}

type messageDelta struct {
	StopReason   string  `json:"stop_reason"`
	StopSequence *string `json:"stop_sequence"`
}
