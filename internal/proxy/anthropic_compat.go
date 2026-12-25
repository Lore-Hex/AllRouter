package proxy

import (
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"net/http"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/Lore-Hex/AllRouter/internal/policy"
)

const (
	maxLocalErrorBodyBytes = 1 << 20
	maxPlainErrorTextBytes = 4096
)

// respondLocalMessages writes a local /v1/messages response while guaranteeing
// every error uses Anthropic's error shape and that a local context overflow
// which could not burst to cloud reaches Claude Code as a 400 starting with
// "prompt is too long" so it triggers compaction.
func (s *Server) respondLocalMessages(w http.ResponseWriter, r *http.Request, resp *http.Response, decision policy.Decision, serverUsage func() usageCapture) {
	if resp.StatusCode >= 400 {
		normalizeLocalAnthropicErrorResponse(resp)
	}
	s.serveUpstreamResponse(w, r, resp, policy.RouteLocal, decision.Reason, decision.View.Stream, endpointMessages, decision, serverUsage)
}

func normalizeLocalAnthropicErrorResponse(resp *http.Response) {
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, maxLocalErrorBodyBytes))
	_ = resp.Body.Close()

	if mentionsContextOverflow(raw) {
		msg := ensurePromptTooLongPrefix(extractUpstreamErrorMessage(raw, resp.StatusCode))
		resp.StatusCode = http.StatusBadRequest
		setBody(resp, marshalAnthropicError("invalid_request_error", msg))
		return
	}
	if isValidAnthropicError(raw) {
		setBody(resp, raw)
		return
	}
	msg := extractUpstreamErrorMessage(raw, resp.StatusCode)
	setBody(resp, marshalAnthropicError(anthropicErrorType(resp.StatusCode), msg))
}

func isValidAnthropicError(body []byte) bool {
	var p struct {
		Type  string `json:"type"`
		Error struct {
			Type    string `json:"type"`
			Message string `json:"message"`
		} `json:"error"`
	}
	return json.Unmarshal(body, &p) == nil && p.Type == "error" && p.Error.Type != "" && p.Error.Message != ""
}

func extractUpstreamErrorMessage(body []byte, status int) string {
	if msg, ok := jsonErrorMessage(body); ok && strings.TrimSpace(msg) != "" {
		return strings.TrimSpace(msg)
	}
	var payload struct {
		Error   any    `json:"error"`
		Message string `json:"message"`
		Detail  string `json:"detail"`
	}
	if json.Unmarshal(body, &payload) == nil {
		errStr, _ := payload.Error.(string)
		for _, candidate := range []string{errStr, payload.Message, payload.Detail} {
			if s := strings.TrimSpace(candidate); s != "" {
				return s
			}
		}
	}
	if text := strings.TrimSpace(string(body)); text != "" && !strings.HasPrefix(text, "{") {
		return text[:min(len(text), maxPlainErrorTextBytes)]
	}
	if status == 529 {
		return "overloaded"
	}
	if text := http.StatusText(status); text != "" {
		return text
	}
	return fmt.Sprintf("upstream returned status %d", status)
}

var (
	// Ordered patterns for extracting (promptTokens, maxTokens) from local
	// context-overflow messages so Claude Code can compute compaction targets.
	reOverflowArrow         = regexp.MustCompile(`(?i)\b(\d[\d,]*)\s*(?:tokens?\s*)?>\s*(\d[\d,]*)`)
	reOverflowParenPair     = regexp.MustCompile(`(?i)(?:request|input(?:\s+token\s+count)?|prompt|n_keep)\s*\(\s*(\d[\d,]*)(?:\s*tokens?)?\s*\)[^.\n]{0,80}?(?:context\s+(?:size|length|window)|max(?:imum)?(?:\s+context)?\s+(?:size|length|window)|n_ctx)\s*\(\s*(\d[\d,]*)(?:\s*tokens?)?\s*\)`)
	reOverflowMaxThenPrompt = regexp.MustCompile(`(?i)(?:max(?:imum)?\s+context\s+(?:length|size|window)|context\s+(?:length|size|window))[^0-9\n]{0,30}(\d[\d,]*)\s*tokens?.*?(?:requested|resulted\s+in|passed|sent|has|received)\D{0,20}(\d[\d,]*)\s*tokens?`)
	reOverflowMaxThenParen  = regexp.MustCompile(`(?i)(?:max(?:imum)?\s+context\s+(?:length|size|window)|context\s+(?:length|size|window))[^0-9\n]{0,30}(\d[\d,]*)\s*tokens?.*?\(\s*(\d[\d,]*)\s*tokens?\s*(?:requested|sent|in\s+(?:prompt|input))`)
	reOverflowPromptThenMax = regexp.MustCompile(`(?i)(?:keep(?:ing)?\s+(?:the\s+first\s+)?|requested\s+|input\s+(?:of\s+|has\s+|is\s+)?|prompt\s+(?:of\s+|has\s+|is\s+)?|sent\s+|\(\s*)(\d[\d,]*)\s*tokens?\)?.*?(?:max(?:imum)?\s+context\s+(?:length|size|window)|context\s+(?:length|size|window)|maximum)[^0-9\n]{0,30}(\d[\d,]*)`)
)

func ensurePromptTooLongPrefix(msg string) string {
	const prefix = "prompt is too long"
	msg = strings.TrimSpace(msg)
	if prompt, limit, ok := extractContextOverflowCounts(msg); ok {
		return fmt.Sprintf("prompt is too long: %d tokens > %d maximum", prompt, limit)
	}
	if msg == "" {
		return prefix
	}
	if len(msg) >= len(prefix) && strings.EqualFold(msg[:len(prefix)], prefix) {
		return prefix + msg[len(prefix):]
	}
	return prefix + ": " + msg
}

func extractContextOverflowCounts(msg string) (prompt, limit int64, ok bool) {
	patterns := []struct {
		re       *regexp.Regexp
		maxFirst bool
	}{
		{re: reOverflowArrow},
		{re: reOverflowParenPair},
		{re: reOverflowMaxThenPrompt, maxFirst: true},
		{re: reOverflowMaxThenParen, maxFirst: true},
		{re: reOverflowPromptThenMax},
	}
	for _, p := range patterns {
		m := p.re.FindStringSubmatch(msg)
		if len(m) != 3 {
			continue
		}
		a, okA := parseOverflowTokenCount(m[1])
		b, okB := parseOverflowTokenCount(m[2])
		if !okA || !okB {
			continue
		}
		if p.maxFirst {
			a, b = b, a
		}
		if a >= b {
			return a, b, true
		}
	}
	return 0, 0, false
}

func parseOverflowTokenCount(s string) (int64, bool) {
	n, err := strconv.ParseInt(strings.ReplaceAll(s, ",", ""), 10, 64)
	if err != nil || n <= 0 {
		return 0, false
	}
	return n, true
}

func marshalAnthropicError(errType, message string) []byte {
	body, _ := json.Marshal(map[string]any{
		"type":  "error",
		"error": map[string]any{"type": errType, "message": message},
	})
	return body
}

func unsupportedAnthropicMessageRoles(raw []byte) []string {
	var payload struct {
		Messages []struct {
			Role string `json:"role"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(raw, &payload); err != nil {
		return nil
	}

	seen := make(map[string]struct{})
	for _, message := range payload.Messages {
		role := strings.TrimSpace(message.Role)
		if role == "user" || role == "assistant" {
			continue
		}
		if role == "" {
			role = "<empty>"
		}
		seen[role] = struct{}{}
	}

	return slices.Sorted(maps.Keys(seen))
}
