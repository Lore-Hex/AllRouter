package responses

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"slices"
	"strings"
	"time"

	"github.com/Lore-Hex/AllRouter/internal/policy"
	"github.com/Lore-Hex/AllRouter/internal/sse"
)

const (
	maxSSELineBytes  = 1 << 20  // 1 MiB, matches existing proxy stream limit
	maxToolArgBytes  = 8 << 20  // keep buffered tool arguments under 8 MiB
	maxOutputTextBuf = 16 << 20 // bound buffered text and reasoning
	maxStreamTools   = 512

	kindReasoning = 0
	kindMessage   = 1
)

type streamToolCall struct {
	upstreamID, callID, itemID, rawName string
	outputIndex                         int
	added                               bool
	meta                                toolMeta
	rawArgs                             strings.Builder
	customDec                           customInputDecoder
}

type streamTextItem struct {
	open         bool
	index, count int
	id           string
	buf          strings.Builder
}

type textStreamSpec struct {
	idPrefix, indexField, partEvent, textEvent string
	buildPart                                  func(string) map[string]any
	buildItem                                  func(id, status, text string) map[string]any
}

var textSpecs = [2]textStreamSpec{
	kindReasoning: {
		idPrefix: "rs", indexField: "summary_index",
		partEvent: "response.reasoning_summary_part", textEvent: "response.reasoning_summary_text",
		buildPart: summaryTextPart, buildItem: reasoningOutputItem,
	},
	kindMessage: {
		idPrefix: "msg", indexField: "content_index",
		partEvent: "response.content_part", textEvent: "response.output_text",
		buildPart: outputTextPart, buildItem: messageOutputItem,
	},
}

type streamWriter struct {
	w                                       io.Writer
	err                                     error // sticky write error
	state                                   *State
	responseID, suffix, model, finishReason string
	createdAt                               int64
	seq, nextOutputIndex                    int
	totalToolArgBytes, totalTextBytes       int
	started, sawEnd                         bool

	output      []any
	text        [2]streamTextItem
	toolByIndex map[int]*streamToolCall
	usedCallIDs map[string]bool
	toolOrder   []*streamToolCall
	addedTools  []*streamToolCall
	usage       *chatUsage
}

// TranslateStream incrementally converts an OpenAI chat-completions SSE stream
// into a Responses API SSE stream. Nothing is written until the upstream sends
// a valid chunk (or fails), and every chunk is written before the next is read.
func TranslateStream(r io.Reader, w io.Writer, visibleModel string, state *State) error {
	if state == nil {
		state = buildState(nil, nil, nil)
	}
	respID := newID("resp_")
	sw := &streamWriter{
		w:           w,
		state:       state,
		responseID:  respID,
		suffix:      strings.TrimPrefix(respID, "resp_"),
		createdAt:   time.Now().Unix(),
		model:       visibleModel,
		toolByIndex: map[int]*streamToolCall{},
		usedCallIDs: map[string]bool{},
	}

	var streamErr error
	if err := (&sse.Decoder{MaxBytes: maxSSELineBytes, FailOnOversized: true}).Read(r, func(data []byte) bool {
		payload := bytes.TrimSpace(data)
		if len(payload) == 0 {
			return true
		}
		if bytes.Equal(payload, []byte("[DONE]")) {
			sw.sawEnd = true
			return false
		}
		var chunk chatPayload
		if decodeUseNumber(payload, &chunk) != nil {
			return true // Skip malformed chunks rather than aborting the stream.
		}
		if code, msg, hasErr := upstreamErrorMessage(chunk.Error, "upstream stream error"); hasErr {
			streamErr = sw.failWithCode(code, msg)
			return false
		}
		if len(chunk.Choices) == 0 && chunk.Usage == nil && chunk.ID == "" {
			return true
		}
		if chunk.Created > 0 && !sw.started {
			sw.createdAt = chunk.Created
		}
		sw.ensureStarted()
		if err := sw.processChunk(chunk); err != nil {
			streamErr = sw.fail(err.Error())
		} else {
			streamErr = sw.err
		}
		return streamErr == nil
	}); err != nil {
		if errors.Is(err, sse.ErrEventTooLarge) {
			msg := "the local server sent an event larger than 1 MiB"
			_ = sw.fail(msg)
			return fmt.Errorf("%s: %w", msg, err)
		}
		_ = sw.fail(fmt.Sprintf("upstream stream read failed: %v", err))
		return err
	}
	if streamErr != nil {
		return streamErr
	}
	if !sw.sawEnd {
		return sw.fail("upstream stream ended before completion")
	}
	return sw.finish()
}

func (s *streamWriter) fail(msg string) error {
	return s.failWithCode("", msg)
}

func (s *streamWriter) failWithCode(code, msg string) error {
	s.emitResponse("response.failed", responseParams{status: "failed", output: s.finishedOutput(), errCode: code, errMsg: msg})
	return errors.New(msg)
}

func (s *streamWriter) processChunk(chunk chatPayload) error {
	if chunk.Usage.hasCounts() {
		s.usage = chunk.Usage
	}
	if len(chunk.Choices) == 0 {
		return nil
	}
	choice := chunk.Choices[0]
	if err := s.writeText(kindReasoning, choice.Delta.reasoningText()); err != nil {
		return err
	}
	if err := s.writeText(kindMessage, choice.Delta.text()); err != nil {
		return err
	}
	for _, td := range choice.Delta.ToolCalls {
		if err := s.writeToolDelta(td); err != nil {
			return err
		}
	}
	if choice.FinishReason != "" {
		s.finishReason = choice.FinishReason
		s.sawEnd = true
	}
	return nil
}

func (s *streamWriter) emit(event string, payload map[string]any) {
	if s.err != nil {
		return
	}
	payload["type"] = event
	payload["sequence_number"] = s.seq
	s.seq++
	body, err := marshalJSON(payload)
	if err != nil {
		s.err = err
		return
	}
	_, s.err = fmt.Fprintf(s.w, "event: %s\ndata: %s\n\n", event, body)
}

func (s *streamWriter) emitItemEvent(event, itemID string, outputIndex int, fields map[string]any) {
	fields["item_id"] = itemID
	fields["output_index"] = outputIndex
	s.emit(event, fields)
}

func (s *streamWriter) finishOutputItem(index int, item map[string]any) {
	if index >= len(s.output) {
		s.output = append(s.output, make([]any, index+1-len(s.output))...)
	}
	s.output[index] = item
	s.emit("response.output_item.done", map[string]any{"output_index": index, "item": item})
}

func (s *streamWriter) finishedOutput() []any {
	out := make([]any, 0, len(s.output))
	for _, item := range s.output {
		if item != nil {
			out = append(out, item)
		}
	}
	return out
}

func (s *streamWriter) emitResponse(event string, p responseParams) {
	p.id = s.responseID
	p.createdAt = s.createdAt
	p.model = s.model
	s.emit(event, map[string]any{"response": buildResponseObject(s.state, p)})
}

func (s *streamWriter) ensureStarted() {
	if !s.started {
		s.started = true
		s.emitResponse("response.created", responseParams{status: "in_progress"})
		s.emitResponse("response.in_progress", responseParams{status: "in_progress"})
	}
}

func (s *streamWriter) emitTextEvent(kind int, event, key string, val any) {
	st, spec := &s.text[kind], textSpecs[kind]
	fields := map[string]any{spec.indexField: 0, key: val}
	if kind == kindMessage && key != "part" {
		fields["logprobs"] = []any{}
	}
	s.emitItemEvent(event, st.id, st.index, fields)
}

func (s *streamWriter) openText(kind int) {
	st, spec := &s.text[kind], textSpecs[kind]
	if st.open {
		return
	}
	st.open = true
	st.index = s.nextOutputIndex
	s.nextOutputIndex++
	st.buf.Reset()
	st.id = spec.idPrefix + "_" + s.suffix
	if st.count > 0 {
		st.id = fmt.Sprintf("%s_%d", st.id, st.count)
	}
	st.count++
	s.emit("response.output_item.added", map[string]any{"output_index": st.index, "item": spec.buildItem(st.id, "in_progress", "")})
	s.emitTextEvent(kind, spec.partEvent+".added", "part", spec.buildPart(""))
}

func (s *streamWriter) writeText(kind int, delta string) error {
	if delta == "" {
		return nil
	}
	if s.totalTextBytes+len(delta) > maxOutputTextBuf {
		return errors.New("upstream output exceeded buffer limit")
	}
	s.totalTextBytes += len(delta)
	s.closeText(1-kind, "completed")
	s.openText(kind)
	s.text[kind].buf.WriteString(delta)
	s.emitTextEvent(kind, textSpecs[kind].textEvent+".delta", "delta", delta)
	return nil
}

func (s *streamWriter) closeText(kind int, status string) {
	st, spec := &s.text[kind], textSpecs[kind]
	if !st.open {
		return
	}
	st.open = false
	text := st.buf.String()
	s.emitTextEvent(kind, spec.textEvent+".done", "text", text)
	s.emitTextEvent(kind, spec.partEvent+".done", "part", spec.buildPart(text))
	s.finishOutputItem(st.index, spec.buildItem(st.id, status, text))
}

// isNewCall reports whether td begins another call although it reuses the
// index or ID of tc. Some servers (older Ollama among them) send every parallel
// call with index 0.
func (tc *streamToolCall) isNewCall(td chatToolCallRaw) bool {
	if td.ID != "" && tc.upstreamID != "" && td.ID != tc.upstreamID {
		return true
	}
	if td.Function.Name == "" || tc.rawName == "" {
		return false
	}
	return td.Function.Name != tc.rawName || (td.ID == "" || tc.upstreamID == "") && json.Valid([]byte(tc.rawArgs.String()))
}

func (s *streamWriter) resolveToolSlot(td chatToolCallRaw) (*streamToolCall, error) {
	var known *streamToolCall
	if td.Index != nil {
		known = s.toolByIndex[*td.Index]
	} else if n := len(s.toolOrder); n > 0 {
		for _, tc := range slices.Backward(s.toolOrder) {
			if td.ID != "" && td.ID == tc.upstreamID {
				known = tc
				break
			}
		}
		newest := s.toolOrder[n-1]
		if td.ID == "" && td.Function.Name == "" {
			known = newest
		} else if td.ID != "" && known == nil {
			// The ID may come late, for a call that still lacks arguments or only a name.
			if newest.rawName == "" && decodeArgumentsRaw(td.Function.Arguments) == "" || !json.Valid([]byte(newest.rawArgs.String())) {
				known = newest
			}
		}
	}
	if known != nil && !known.isNewCall(td) {
		return known, nil
	}
	if len(s.toolOrder) >= maxStreamTools {
		return nil, errors.New("upstream stream exceeded maximum tool calls")
	}
	tc := &streamToolCall{}
	if td.Index != nil {
		s.toolByIndex[*td.Index] = tc
	}
	s.toolOrder = append(s.toolOrder, tc)
	return tc, nil
}

func (s *streamWriter) writeToolDelta(td chatToolCallRaw) error {
	argChunk := decodeArgumentsRaw(td.Function.Arguments)
	if td.ID == "" && td.Function.Name == "" && argChunk == "" && td.Index == nil {
		return nil
	}
	tc, err := s.resolveToolSlot(td)
	if err != nil {
		return err
	}
	if argChunk != "" {
		if s.totalToolArgBytes+len(argChunk) >= maxToolArgBytes {
			return errors.New("tool call arguments exceed 8 MiB limit")
		}
		s.totalToolArgBytes += len(argChunk)
		tc.rawArgs.WriteString(argChunk)
	}
	tc.upstreamID = firstNonEmpty(tc.upstreamID, td.ID)
	if !tc.added {
		tc.rawName = td.Function.Name // servers send a name in one piece
		if tc.rawName != "" {
			s.openToolCall(tc)
		}
	} else if argChunk != "" {
		s.streamToolArgs(tc, argChunk)
	}
	return nil
}

func (s *streamWriter) openToolCall(tc *streamToolCall) {
	s.closeText(kindReasoning, "completed")
	s.closeText(kindMessage, "completed")
	tc.outputIndex = s.nextOutputIndex
	s.nextOutputIndex++
	tc.meta = s.state.tools.resolve(tc.rawName)
	tc.callID = strings.TrimSpace(tc.upstreamID)
	if tc.callID == "" || s.usedCallIDs[tc.callID] {
		tc.callID = fmt.Sprintf("call_%s_%d", s.suffix, tc.outputIndex)
	}
	s.usedCallIDs[tc.callID] = true
	tc.itemID = toolItemID(tc.meta.kind, s.suffix, tc.outputIndex)
	tc.added = true
	s.addedTools = append(s.addedTools, tc)
	s.emit("response.output_item.added", map[string]any{"output_index": tc.outputIndex, "item": toolCallOutputItem(tc.meta, tc.itemID, tc.callID, "in_progress", "")})
	if buffered := tc.rawArgs.String(); buffered != "" {
		s.streamToolArgs(tc, buffered)
	}
}

func (s *streamWriter) streamToolArgs(tc *streamToolCall, chunk string) {
	switch tc.meta.kind {
	case toolCustom:
		if decoded := tc.customDec.Write(chunk); decoded != "" {
			s.emitItemEvent("response.custom_tool_call_input.delta", tc.itemID, tc.outputIndex, map[string]any{"delta": decoded})
		}
	case toolFunction:
		s.emitItemEvent("response.function_call_arguments.delta", tc.itemID, tc.outputIndex, map[string]any{"delta": chunk})
	}
}

func (s *streamWriter) closeToolCall(tc *streamToolCall, status string) {
	payload := tc.rawArgs.String()
	switch tc.meta.kind {
	case toolCustom:
		tail, finalInput := tc.customDec.Finish(payload)
		if tail != "" {
			s.emitItemEvent("response.custom_tool_call_input.delta", tc.itemID, tc.outputIndex, map[string]any{"delta": tail})
		}
		s.emitItemEvent("response.custom_tool_call_input.done", tc.itemID, tc.outputIndex, map[string]any{"input": finalInput})
		payload = finalInput
	case toolFunction:
		if payload == "" {
			payload = "{}"
		}
		s.emitItemEvent("response.function_call_arguments.done", tc.itemID, tc.outputIndex, map[string]any{"name": tc.meta.name, "arguments": payload})
	}
	s.finishOutputItem(tc.outputIndex, toolCallOutputItem(tc.meta, tc.itemID, tc.callID, status, payload))
}

func (s *streamWriter) finish() error {
	s.ensureStarted()
	status, incompleteReason := finishStatus(s.finishReason)

	// Flush any tool call that received arguments without ever sending a name.
	for _, tc := range s.toolOrder {
		if !tc.added && tc.rawArgs.Len() > 0 {
			s.openToolCall(tc)
		}
	}
	s.closeText(kindReasoning, status)
	s.closeText(kindMessage, status)
	for _, tc := range s.addedTools {
		s.closeToolCall(tc, status)
	}
	if s.nextOutputIndex == 0 {
		s.openText(kindMessage)
		s.closeText(kindMessage, status)
	}
	s.emitResponse("response."+status, responseParams{status: status, output: s.finishedOutput(), usage: s.usage, incompleteReason: incompleteReason})
	return s.err
}

func upstreamErrorMessage(raw json.RawMessage, fallback string) (code, msg string, hasErr bool) {
	if s := decodeArgumentsRaw(raw); s == "" || s == "false" {
		return "", "", false
	}
	if policy.MentionsContextOverflow(string(raw)) {
		code = "context_length_exceeded"
	}
	if s, ok := rawJSONString(raw); ok {
		s = strings.TrimSpace(s)
		return code, s, s != ""
	}
	var obj struct{ Message string }
	if json.Unmarshal(raw, &obj) == nil && strings.TrimSpace(obj.Message) != "" {
		return code, strings.TrimSpace(obj.Message), true
	}
	return code, fallback, true
}
