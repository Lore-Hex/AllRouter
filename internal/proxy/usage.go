package proxy

import (
	"bytes"
	"encoding/json"
	"io"
	"math"
	"net/http"
	"strings"
)

const maxSSELineBytes = 1 << 20

type usageCapture struct {
	Usage    tokenUsage
	Model    string
	HasUsage bool
}

// usageBody reads token counts in every shape the supported APIs use.
type usageBody struct {
	// Chat completions.
	PromptTokens     int64 `json:"prompt_tokens"`
	CompletionTokens int64 `json:"completion_tokens"`
	// Responses and Messages.
	InputTokens  int64 `json:"input_tokens"`
	OutputTokens int64 `json:"output_tokens"`
	// Messages counts cached input separately from input_tokens.
	CacheReadTokens     int64 `json:"cache_read_input_tokens"`
	CacheCreationTokens int64 `json:"cache_creation_input_tokens"`
	// Cost is what TrustedRouter charged, in dollars.
	Cost *float64 `json:"cost"`
}

func (u usageBody) tokens() tokenUsage {
	usage := tokenUsage{
		PromptTokens:     max(u.PromptTokens, u.InputTokens+u.CacheReadTokens+u.CacheCreationTokens),
		CompletionTokens: max(u.CompletionTokens, u.OutputTokens),
	}
	if u.Cost != nil && *u.Cost >= 0 {
		usage.ChargedMicro = int64(math.Round(*u.Cost * 1e6))
		usage.Charged = true
	}
	return usage
}

// extractUsageAndModel reads a response body or one stream event. Usage is at
// the top level, except in the Messages event that opens a stream
// ("message") and the Responses event that ends one ("response").
func extractUsageAndModel(body []byte) usageCapture {
	type carrier struct {
		Model string     `json:"model"`
		Usage *usageBody `json:"usage"`
	}
	var payload struct {
		carrier
		Message  carrier `json:"message"`
		Response carrier `json:"response"`
	}
	if err := json.Unmarshal(body, &payload); err != nil {
		// "message" and "response" can be plain text in other shapes.
		payload.Message, payload.Response = carrier{}, carrier{}
		if err := json.Unmarshal(body, &payload.carrier); err != nil {
			return usageCapture{}
		}
	}
	var capture usageCapture
	for _, part := range []carrier{payload.carrier, payload.Message, payload.Response} {
		if capture.Model == "" {
			capture.Model = part.Model
		}
		if part.Usage != nil {
			capture.Usage.merge(part.Usage.tokens())
		}
	}
	// All zeros is how a server says it did not count.
	capture.HasUsage = capture.Usage != (tokenUsage{})
	return capture
}

type streamUsageScanner struct {
	line    []byte
	seen    usageCapture
	discard bool
}

func (s *streamUsageScanner) Feed(p []byte) {
	for len(p) > 0 {
		i := bytes.IndexByte(p, '\n')
		if i < 0 {
			s.appendLine(p)
			return
		}
		s.appendLine(p[:i+1])
		s.processLine(s.line)
		s.line = s.line[:0]
		s.discard = false
		p = p[i+1:]
	}
}

func (s *streamUsageScanner) Finish() usageCapture {
	if len(s.line) > 0 && !s.discard {
		s.processLine(s.line)
	}
	return s.seen
}

func (s *streamUsageScanner) appendLine(p []byte) {
	if s.discard {
		return
	}
	if len(s.line)+len(p) > maxSSELineBytes {
		s.line = s.line[:0]
		s.discard = true
		return
	}
	s.line = append(s.line, p...)
}

func (s *streamUsageScanner) processLine(line []byte) {
	line = bytes.TrimRight(line, "\r\n")
	if !bytes.HasPrefix(line, []byte("data:")) || !bytes.Contains(line, []byte(`"usage"`)) {
		return
	}
	data := bytes.TrimSpace(line[len("data:"):])
	if bytes.Equal(data, []byte("[DONE]")) {
		return
	}
	capture := extractUsageAndModel(data)
	if s.seen.Model == "" {
		s.seen.Model = capture.Model
	}
	// Counts only grow over a stream, and Messages splits them over two events,
	// so keep the largest of each. A trailing usage:{0,0} changes nothing.
	if capture.HasUsage {
		s.seen.Usage.merge(capture.Usage)
		s.seen.HasUsage = true
	}
}

type usageScanningWriter struct {
	dst     io.Writer
	scanner *streamUsageScanner
}

func (w usageScanningWriter) Write(p []byte) (int, error) {
	if w.scanner != nil {
		w.scanner.Feed(p)
	}
	return w.dst.Write(p)
}

func responseModel(capture usageCapture, fallback string) string {
	if strings.TrimSpace(capture.Model) != "" {
		return capture.Model
	}
	return fallback
}

func shouldCaptureUsage(resp *http.Response) bool {
	return resp.StatusCode >= 200 && resp.StatusCode < 300
}
