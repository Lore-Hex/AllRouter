package policy

import "strings"

// contextOverflowMarks are how llama.cpp, Ollama, vLLM, SGLang, LM Studio and
// OpenAI-compatible servers say that a prompt does not fit the model.
var contextOverflowMarks = []string{
	"exceed_context_size_error",
	"context_length_exceeded",
	"available context size",
	"maximum context length",
	"greater than the context length",
	"exceeds the context window",
	"exceeds the model's context",
	"longer than the model's context",
	"prompt is too long",
	"input is too long",
}

// MentionsContextOverflow reports whether an error says that the prompt is too
// long for the model.
func MentionsContextOverflow(text string) bool {
	lower := strings.ToLower(text)
	for _, mark := range contextOverflowMarks {
		if strings.Contains(lower, mark) {
			return true
		}
	}
	return false
}
