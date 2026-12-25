package policy

import "testing"

func TestWildcardAliases(t *testing.T) {
	aliases := map[string]string{
		"claude-*": "coder", "claude-haiku-*": "small", "claude-opus-5.6": "exact", "openai/*": "gpt",
	}
	for model, want := range map[string]string{
		"claude-sonnet-9-20300101": "coder", "Claude-Haiku-5.5": "small", "claude-opus-5.6": "exact",
		"openai/gpt-7": "gpt", "gemini-4": "", "local/claude-x": "", "": "",
	} {
		got, ok := aliasFor(RequestView{Model: model}, aliases)
		if got != want || ok != (want != "") {
			t.Errorf("aliasFor(%q) = %q, %v, want %q", model, got, ok, want)
		}
	}
	if got, ok := aliasFor(RequestView{Model: "anything"}, map[string]string{"*": "all"}); !ok || got != "all" {
		t.Errorf("a bare * should match everything, got %q %v", got, ok)
	}
}
