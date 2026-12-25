package proxy

import (
	"bytes"
	"strings"
	"testing"
)

func TestStreamUsageScannerIgnoresTrailingZeroUsage(t *testing.T) {
	t.Parallel()

	// A provider attaches real usage to its last content chunk, then sends a
	// spec-compliant trailing choices:[] chunk with usage:{0,0}. The true totals
	// must survive.
	frames := []string{
		`data: {"model":"m","choices":[{"delta":{"content":"hi"}}],"usage":{"prompt_tokens":8,"completion_tokens":3}}` + "\n",
		`data: {"choices":[],"usage":{"prompt_tokens":0,"completion_tokens":0}}` + "\n",
		"data: [DONE]\n",
	}
	var scanner streamUsageScanner
	for _, frame := range frames {
		scanner.Feed([]byte(frame))
	}
	got := scanner.Finish()
	if !got.HasUsage {
		t.Fatalf("HasUsage = false, want true")
	}
	if got.Usage.PromptTokens != 8 || got.Usage.CompletionTokens != 3 {
		t.Fatalf("usage = %+v, want prompt 8 completion 3", got.Usage)
	}
	if got.Model != "m" {
		t.Fatalf("model = %q, want m", got.Model)
	}
}

func TestExtractUsageAndModelInputOutputFallback(t *testing.T) {
	t.Parallel()

	got := extractUsageAndModel([]byte(`{"model":"m","usage":{"input_tokens":11,"output_tokens":4}}`))
	if !got.HasUsage {
		t.Fatalf("HasUsage = false, want true")
	}
	if got.Usage.PromptTokens != 11 || got.Usage.CompletionTokens != 4 {
		t.Fatalf("usage = %+v, want prompt 11 completion 4", got.Usage)
	}
}

func TestStreamUsageScannerHandlesLargeLineWithoutRetainingBuffer(t *testing.T) {
	t.Parallel()

	var scanner streamUsageScanner
	big := `data: {"type":"response.completed","response":{"model":"openai/gpt-5","text":"` + strings.Repeat("x", 2<<20) + `","usage":{"input_tokens":10,"output_tokens":20,"cost":0.0099}}}` + "\n"
	scanner.Feed([]byte(big))
	if cap(scanner.line) > maxRetainedSSELineBytes {
		t.Fatalf("scanner retained %d-byte line buffer after large event, want <= %d", cap(scanner.line), maxRetainedSSELineBytes)
	}
	got := scanner.Finish()
	if !got.HasUsage || !got.Usage.Charged || got.Usage.ChargedMicro != 9900 || got.Model != "openai/gpt-5" {
		t.Fatalf("got = %+v, want charged 9900 model openai/gpt-5", got)
	}

	// Lines over 16 MiB are bounded/discarded without retaining the buffer, and
	// subsequent lines still parse.
	var bounded streamUsageScanner
	huge := append([]byte("data: "), bytes.Repeat([]byte("y"), maxSSELineBytes+128)...)
	huge = append(huge, '\n')
	bounded.Feed(huge)
	if cap(bounded.line) > maxRetainedSSELineBytes {
		t.Fatalf("scanner retained %d-byte buffer after oversized line", cap(bounded.line))
	}
	bounded.Feed([]byte(`data: {"model":"m2","usage":{"prompt_tokens":4,"completion_tokens":6}}` + "\n"))
	got = bounded.Finish()
	if !got.HasUsage || got.Usage.PromptTokens != 4 || got.Usage.CompletionTokens != 6 || got.Model != "m2" {
		t.Fatalf("after oversized line got = %+v", got)
	}
}

func TestSSEUsageFilterHandlesOversizedEventAndSplitCRLF(t *testing.T) {
	t.Parallel()

	var out bytes.Buffer
	scanner := &streamUsageScanner{}
	filter := &sseUsageFilter{dst: &out, scanner: scanner}

	// Oversized content event (>64 KiB) followed by a split \r\n\r\n boundary
	// and an injected empty-choices usage chunk.
	bigContent := `data: {"choices":[{"delta":{"content":"` + strings.Repeat("z", maxFilterEventBytes+100) + `"}}]}`
	usageChunk := "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":9,\"cost\":0.0011}}\r\n\r\n"
	doneChunk := "data: [DONE]\r\n\r\n"

	for _, part := range []string{bigContent + "\r\n\r", "\n" + usageChunk, doneChunk} {
		if _, err := filter.Write([]byte(part)); err != nil {
			t.Fatalf("Write() error = %v", err)
		}
	}
	if err := filter.Close(); err != nil {
		t.Fatalf("Close() error = %v", err)
	}
	got := scanner.Finish()
	if !got.Usage.Charged || got.Usage.ChargedMicro != 1100 {
		t.Fatalf("usage = %+v, want charged 1100", got)
	}
	if bytes.Contains(out.Bytes(), []byte(`"usage"`)) {
		t.Fatalf("empty-choices usage chunk leaked after oversized event")
	}
	if !bytes.Contains(out.Bytes(), []byte(bigContent)) || !bytes.Contains(out.Bytes(), []byte(doneChunk)) {
		t.Fatalf("oversized content or [DONE] missing from output")
	}
}

func TestEstimateRequestTokensEmbeddings(t *testing.T) {
	t.Parallel()

	var textEst tokenEstimator
	textEst.addText("hello world")
	wantText := textEst.total()

	cases := []struct {
		name string
		body string
		want int64
	}{
		{name: "single string", body: `{"model":"m","input":"hello world"}`, want: wantText},
		{name: "list of strings", body: `{"model":"m","input":["hello ","world"]}`, want: wantText},
		{name: "list of token ids", body: `{"model":"m","input":[101,202,303,404]}`, want: 4},
		{name: "list of token id lists", body: `{"model":"m","input":[[1,2],[3,4,5]]}`, want: 5},
		{name: "empty string", body: `{"model":"m","input":""}`, want: 0},
		{name: "empty list", body: `{"model":"m","input":[]}`, want: 0},
		{name: "invalid json", body: `{`, want: 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if got := estimateRequestTokens(endpointEmbeddings, []byte(tc.body)); got != tc.want {
				t.Fatalf("estimateRequestTokens(embeddings, %s) = %d, want %d", tc.body, got, tc.want)
			}
		})
	}
}
