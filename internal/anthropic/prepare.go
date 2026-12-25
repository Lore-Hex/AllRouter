package anthropic

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"slices"
	"strconv"
	"strings"
)

const (
	deferredToolPlaceholder = "DeferredToolPlaceholder"
	maxBlockDepth           = 16
	pdfDocumentNotice       = "[A PDF was attached here, but this local model cannot read PDFs. Extract its text with a tool.]"
)

// effortTiers maps Anthropic output_config.effort values to both the OpenAI
// reasoning_effort level and the thinking token budget for older local servers.
var effortTiers = map[string]struct {
	level  string
	budget int
}{
	"low":    {"low", 1024},
	"medium": {"medium", 4096},
	"high":   {"high", 16000},
	"xhigh":  {"high", 16000},
	"max":    {"high", 16000},
}

func lookupEffort(s string) (level string, budget int, ok bool) {
	t, ok := effortTiers[strings.ToLower(strings.TrimSpace(s))]
	return t.level, t.budget, ok
}

// Prepare normalizes an Anthropic /v1/messages request body once for the local
// route, returning bodies for the native local endpoint and TranslateRequest.
// It lifts leading system messages to top-level system, folds later ones into
// user content in place (keeping tool_result first), strips fields and tools
// local servers reject, and rewrites adaptive thinking for native while keeping
// output_config/thinking intact for translate. Unchanged bodies return raw.
func Prepare(raw []byte) (native, translate []byte, err error) {
	var payload map[string]any
	if err := decodeUseNumber(raw, &payload); err != nil || payload == nil {
		return raw, raw, nil
	}

	changed := deleteKeys(payload, "context_management", "metadata", "cache_control", "stream_options")
	if sanitizeSystemField(payload) {
		changed = true
	}
	if didChange, err := prepareMessages(payload); err != nil {
		return nil, nil, err
	} else if didChange {
		changed = true
	}
	if didChange, err := sanitizeTools(payload); err != nil {
		return nil, nil, err
	} else if didChange {
		changed = true
	}

	outputConfig, hasOutputConfig := payload["output_config"]
	nativeThinking, thinkingChanged := normalizeNativeThinking(payload["thinking"], outputConfig, payload["max_tokens"])

	translate = raw
	if changed {
		if translate, err = marshalJSON(payload); err != nil {
			return nil, nil, fmt.Errorf("encode request: %w", err)
		}
	}
	if !hasOutputConfig && !thinkingChanged {
		return translate, translate, nil
	}

	delete(payload, "output_config")
	if thinkingChanged {
		if nativeThinking == nil {
			delete(payload, "thinking")
		} else {
			payload["thinking"] = nativeThinking
		}
	}
	native, err = marshalJSON(payload)
	if err != nil {
		return nil, nil, fmt.Errorf("encode request: %w", err)
	}
	return native, translate, nil
}

func deleteKeys(m map[string]any, keys ...string) bool {
	changed := false
	for _, k := range keys {
		if _, ok := m[k]; ok {
			delete(m, k)
			changed = true
		}
	}
	return changed
}

func sanitizeSystemField(payload map[string]any) bool {
	blocks, ok := payload["system"].([]any)
	if !ok {
		return false
	}
	cleaned, changed := sanitizeBlocks(blocks, false)
	if !changed {
		return false
	}
	if len(cleaned) == 0 {
		delete(payload, "system")
	} else {
		payload["system"] = cleaned
	}
	return true
}

func prepareMessages(payload map[string]any) (bool, error) {
	if payload["messages"] == nil {
		return false, nil
	}
	rawMsgs, ok := payload["messages"].([]any)
	if !ok {
		return false, invalidRequest("messages must be an array")
	}

	sys := payload["system"]
	if s, isStr := sys.(string); isStr && strings.TrimSpace(s) == "" {
		sys = nil
	}

	// Single pass: lift leading system messages to top-level system (keeping
	// the prompt cache prefix stable), fold later system reminders into user
	// content in place (after existing blocks so tool_result stays first), and
	// sanitize every message's content blocks.
	out := make([]map[string]any, 0, len(rawMsgs))
	var deferredSys []any
	flushDeferred := func(nextRole string, next map[string]any) {
		if len(deferredSys) == 0 {
			return
		}
		if nextRole == "user" {
			next["content"], _ = appendBlocks(next["content"], deferredSys)
		} else {
			out = append(out, map[string]any{"role": "user", "content": deferredSys})
		}
		deferredSys = nil
	}

	leading, sysChanged, changed := true, false, false
	for _, item := range rawMsgs {
		m, ok := item.(map[string]any)
		if !ok {
			return false, invalidRequest("invalid message")
		}
		role := strings.TrimSpace(strVal(m["role"]))
		if role == "system" {
			changed = true
			blocks, err := extractSystemTextBlocks(m["content"])
			if err != nil {
				return false, err
			}
			if len(blocks) == 0 {
				continue
			}
			if leading {
				sysChanged = true
				if s, isStr := m["content"].(string); sys == nil && isStr {
					sys = s
				} else if merged, ok := appendBlocks(sys, blocks); ok {
					sys = merged
				} else {
					return false, invalidRequest("unsupported system content")
				}
				continue
			}
			if n := len(out); n > 0 && strings.TrimSpace(strVal(out[n-1]["role"])) == "user" {
				out[n-1]["content"], _ = appendBlocks(out[n-1]["content"], blocks)
			} else {
				deferredSys = append(deferredSys, blocks...)
			}
			continue
		}

		leading = false
		flushDeferred(role, m)
		if blocks, ok := m["content"].([]any); ok {
			if cleaned, didChange := sanitizeBlocks(blocks, true); didChange {
				m["content"] = cleaned
				changed = true
			}
		}
		out = append(out, m)
	}
	flushDeferred("", nil)
	if !changed {
		return false, nil
	}

	payload["messages"] = out
	if sysChanged && sys != nil {
		payload["system"] = sys
	}
	return true, nil
}

func strVal(v any) string {
	s, _ := v.(string)
	return s
}

func toBlocks(v any) ([]any, bool) {
	switch val := v.(type) {
	case nil:
		return nil, true
	case string:
		if strings.TrimSpace(val) == "" {
			return nil, true
		}
		return []any{map[string]any{"type": "text", "text": val}}, true
	case []any:
		return val, true
	case map[string]any:
		return []any{val}, true
	default:
		return nil, false
	}
}

func extractSystemTextBlocks(v any) ([]any, error) {
	rawBlocks, ok := toBlocks(v)
	if !ok {
		return nil, invalidRequest("unsupported system message content")
	}
	out := make([]any, 0, len(rawBlocks))
	for _, b := range rawBlocks {
		m, ok := b.(map[string]any)
		if !ok {
			return nil, invalidRequest("unsupported system message content")
		}
		if m["type"] != "text" {
			continue
		}
		text, ok := m["text"].(string)
		if !ok {
			return nil, invalidRequest("unsupported system message content")
		}
		if strings.TrimSpace(text) != "" {
			delete(m, "cache_control")
			out = append(out, m)
		}
	}
	return out, nil
}

func appendBlocks(existing any, extra []any) ([]any, bool) {
	blocks, ok := toBlocks(existing)
	if !ok {
		return append([]any{existing}, extra...), false
	}
	return slices.Concat(blocks, extra), true
}

// sanitizeBlocks strips cache_control (including inside tool_result content),
// turns document blocks into plain text blocks so local servers do not drop
// them or fail on PDFs, and drops empty/whitespace-only text blocks. When
// keepNonEmpty is set, a message whose blocks were all empty keeps a single
// space text block rather than ending up with "content": [].
func sanitizeBlocks(blocks []any, keepNonEmpty bool) ([]any, bool) {
	return sanitizeBlocksDepth(blocks, keepNonEmpty, 0)
}

func sanitizeBlocksDepth(blocks []any, keepNonEmpty bool, depth int) ([]any, bool) {
	if keepNonEmpty && len(blocks) == 1 && isSingleSpaceTextBlock(blocks[0]) {
		return blocks, false
	}
	changed := false
	kept := make([]any, 0, len(blocks))
	for _, b := range blocks {
		m, ok := b.(map[string]any)
		if !ok {
			kept = append(kept, b)
			continue
		}
		if deleteKeys(m, "cache_control") {
			changed = true
		}
		switch typ, _ := m["type"].(string); typ {
		case "text":
			if text, ok := m["text"].(string); ok && strings.TrimSpace(text) == "" {
				changed = true
				continue
			}
		case "document":
			kept = append(kept, prepareDocumentBlocks(m, depth)...)
			changed = true
			continue
		case "tool_result":
			if nested, ok := m["content"].([]any); ok && depth < maxBlockDepth {
				if cleaned, didChange := sanitizeBlocksDepth(nested, false, depth+1); didChange {
					m["content"] = cleaned
					changed = true
				}
			}
		}
		kept = append(kept, m)
	}
	if keepNonEmpty && len(kept) == 0 && len(blocks) > 0 {
		return []any{textBlock(" ")}, true
	}
	if !changed {
		return blocks, false
	}
	return kept, true
}

func textBlock(text string) map[string]any {
	return map[string]any{"type": "text", "text": text}
}

func prepareDocumentBlocks(block map[string]any, depth int) []any {
	title := strings.TrimSpace(strVal(block["title"]))
	src, _ := block["source"].(map[string]any)
	if src == nil {
		return []any{textBlock(documentNotice("", ""))}
	}
	srcType := strings.ToLower(strings.TrimSpace(strVal(src["type"])))
	mediaType := documentMediaType(strVal(src["media_type"]))
	switch srcType {
	case "text":
		return titledTextBlocks(title, strVal(src["data"]))
	case "base64":
		if strings.HasPrefix(mediaType, "text/") {
			if decoded, ok := decodeBase64Text(strVal(src["data"])); ok {
				return titledTextBlocks(title, decoded)
			}
		}
		return []any{textBlock(documentNotice(srcType, mediaType))}
	case "content":
		switch content := src["content"].(type) {
		case string:
			return titledTextBlocks(title, content)
		case []any:
			var cleaned []any
			if depth < maxBlockDepth {
				cleaned, _ = sanitizeBlocksDepth(content, false, depth+1)
			}
			if title != "" {
				out := make([]any, 0, 1+len(cleaned))
				out = append(out, textBlock(title))
				return append(out, cleaned...)
			}
			return cleaned
		default:
			return []any{textBlock(documentNotice(srcType, mediaType))}
		}
	default:
		return []any{textBlock(documentNotice(srcType, mediaType))}
	}
}

func titledTextBlocks(title, text string) []any {
	combined := joinTitleText(title, text)
	if strings.TrimSpace(combined) == "" {
		return nil
	}
	return []any{textBlock(combined)}
}

func joinTitleText(title, text string) string {
	title = strings.TrimSpace(title)
	switch {
	case title == "":
		return text
	case strings.TrimSpace(text) == "":
		return title
	default:
		return title + "\n" + text
	}
}

func documentMediaType(raw string) string {
	mt, _, _ := strings.Cut(raw, ";")
	return strings.ToLower(strings.TrimSpace(mt))
}

func decodeBase64Text(data string) (string, bool) {
	if b, err := base64.StdEncoding.DecodeString(data); err == nil {
		return string(b), true
	}
	if b, err := base64.RawStdEncoding.DecodeString(data); err == nil {
		return string(b), true
	}
	return "", false
}

func documentNotice(srcType, mediaType string) string {
	if mediaType == "application/pdf" || (mediaType == "" && srcType == "url") {
		return pdfDocumentNotice
	}
	if mediaType != "" {
		return fmt.Sprintf("[A document (%s) was attached here, but this local model cannot read it. Extract its text with a tool.]", mediaType)
	}
	return "[A document was attached here, but this local model cannot read it. Extract its text with a tool.]"
}

func isSingleSpaceTextBlock(v any) bool {
	m, ok := v.(map[string]any)
	return ok && len(m) == 2 && m["type"] == "text" && m["text"] == " "
}

// sanitizeTools drops hosted server tools and DeferredToolPlaceholder, strips
// defer_loading and cache_control, and keeps real tools marked defer_loading so
// local servers without tool search can still invoke them. Requests that offer
// only hosted tools or force a hosted tool via tool_choice are rejected rather
// than letting a local model invent results.
func sanitizeTools(payload map[string]any) (bool, error) {
	rawTools, ok := payload["tools"].([]any)
	if !ok {
		return false, nil
	}
	changed := false
	kept := make([]any, 0, len(rawTools))
	keptNames := make(map[string]struct{}, len(rawTools))
	hostedNames := make(map[string]struct{})
	var firstHosted string
	for _, item := range rawTools {
		m, ok := item.(map[string]any)
		if !ok {
			kept = append(kept, item)
			continue
		}
		typ, name := strVal(m["type"]), strVal(m["name"])
		if typ != "" && typ != "custom" {
			label := name
			if label == "" {
				label = typ
			}
			hostedNames[label] = struct{}{}
			if firstHosted == "" {
				firstHosted = label
			}
			changed = true
			continue
		}
		if name == "" || name == deferredToolPlaceholder {
			changed = true
			continue
		}
		if deleteKeys(m, "defer_loading", "cache_control") {
			changed = true
		}
		if typ == "custom" {
			delete(m, "type")
			changed = true
		}
		keptNames[name] = struct{}{}
		kept = append(kept, m)
	}
	if choice, ok := payload["tool_choice"].(map[string]any); ok && choice["type"] == "tool" {
		if name := strVal(choice["name"]); name != "" {
			if _, isHosted := hostedNames[name]; isHosted {
				return false, hostedToolUnavailable(name)
			}
		}
	}
	if len(kept) == 0 && firstHosted != "" {
		return false, hostedToolUnavailable(firstHosted)
	}
	if !changed {
		return false, nil
	}
	if len(kept) == 0 {
		deleteKeys(payload, "tools", "tool_choice")
		return true, nil
	}
	payload["tools"] = kept
	if choice, ok := payload["tool_choice"].(map[string]any); ok && choice["type"] == "tool" {
		if name := strVal(choice["name"]); name != "" {
			if _, ok := keptNames[name]; !ok {
				delete(payload, "tool_choice")
			}
		}
	}
	return true, nil
}

func hostedToolUnavailable(name string) *Error {
	return invalidRequest(fmt.Sprintf("%s runs on Anthropic's servers and is not available with a local model", name))
}

// StripUnsignedThinking removes thinking blocks whose signature is missing or
// empty from a cloud-bound /v1/messages request body, dropping any message left
// with no content blocks. Untouched blocks, untouched messages, and bodies
// without unsigned thinking keep their exact bytes.
func StripUnsignedThinking(raw []byte) []byte {
	var top struct {
		Messages []json.RawMessage `json:"messages"`
	}
	if json.Unmarshal(raw, &top) != nil || len(top.Messages) == 0 {
		return raw
	}

	changed := false
	keptMsgs := make([]json.RawMessage, 0, len(top.Messages))
	for _, msgRaw := range top.Messages {
		var msg struct {
			Content json.RawMessage `json:"content"`
		}
		if json.Unmarshal(msgRaw, &msg) != nil {
			keptMsgs = append(keptMsgs, msgRaw)
			continue
		}
		trimmed := trimJSON(msg.Content)
		if len(trimmed) == 0 || trimmed[0] != '[' {
			keptMsgs = append(keptMsgs, msgRaw)
			continue
		}
		var blocks []json.RawMessage
		if json.Unmarshal(trimmed, &blocks) != nil {
			keptMsgs = append(keptMsgs, msgRaw)
			continue
		}

		msgChanged := false
		keptBlocks := make([]json.RawMessage, 0, len(blocks))
		for _, blockRaw := range blocks {
			if isUnsignedThinkingBlock(blockRaw) {
				msgChanged = true
				continue
			}
			keptBlocks = append(keptBlocks, blockRaw)
		}
		if !msgChanged {
			keptMsgs = append(keptMsgs, msgRaw)
			continue
		}
		changed = true
		if len(keptBlocks) == 0 {
			continue
		}
		var fields map[string]json.RawMessage
		if json.Unmarshal(msgRaw, &fields) != nil {
			keptMsgs = append(keptMsgs, msgRaw)
			continue
		}
		encodedContent, err := marshalJSON(keptBlocks)
		if err != nil {
			keptMsgs = append(keptMsgs, msgRaw)
			continue
		}
		fields["content"] = encodedContent
		encodedMsg, err := marshalJSON(fields)
		if err != nil {
			keptMsgs = append(keptMsgs, msgRaw)
			continue
		}
		keptMsgs = append(keptMsgs, encodedMsg)
	}
	if !changed {
		return raw
	}

	var topFields map[string]json.RawMessage
	if json.Unmarshal(raw, &topFields) != nil {
		return raw
	}
	encodedMsgs, err := marshalJSON(keptMsgs)
	if err != nil {
		return raw
	}
	topFields["messages"] = encodedMsgs
	out, err := marshalJSON(topFields)
	if err != nil {
		return raw
	}
	return out
}

func isUnsignedThinkingBlock(raw json.RawMessage) bool {
	var blk struct {
		Type      string          `json:"type"`
		Signature json.RawMessage `json:"signature"`
	}
	if json.Unmarshal(raw, &blk) != nil || blk.Type != "thinking" {
		return false
	}
	return strings.TrimSpace(rawString(blk.Signature)) == ""
}

// normalizeNativeThinking converts newer thinking shapes (such as adaptive)
// into {type: "enabled", budget_tokens: N} for older local /v1/messages
// servers, or drops thinking when max_tokens cannot fit a valid budget.
func normalizeNativeThinking(thinking, outputConfig, maxTokens any) (any, bool) {
	if thinking == nil {
		return nil, false
	}
	m, ok := thinking.(map[string]any)
	if !ok {
		return nil, true
	}
	typ := strings.ToLower(strings.TrimSpace(strVal(m["type"])))
	switch typ {
	case "disabled", "enabled":
		cleaned := map[string]any{"type": typ}
		if typ == "enabled" {
			if bt, ok := m["budget_tokens"]; ok {
				cleaned["budget_tokens"] = bt
			}
		}
		if len(cleaned) == len(m) && m["type"] == typ {
			return thinking, false
		}
		return cleaned, true
	case "adaptive":
		budget := effortTiers["medium"].budget
		if oc, ok := outputConfig.(map[string]any); ok {
			if _, b, ok := lookupEffort(strVal(oc["effort"])); ok {
				budget = b
			}
		}
		if n, ok := maxTokens.(json.Number); ok {
			if limit, err := strconv.Atoi(string(n)); err == nil && limit > 0 {
				if limit <= 1024 {
					return nil, true
				}
				budget = min(budget, limit-1)
			}
		}
		return map[string]any{"type": "enabled", "budget_tokens": budget}, true
	default:
		return nil, true
	}
}
