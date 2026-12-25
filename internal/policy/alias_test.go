package policy

import (
	"encoding/json"
	"testing"
)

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

func TestResolveModelMatchesDecide(t *testing.T) {
	aliases := map[string]string{"claude-*": "qwen3:32b", "gpt-4o": "qwen3:8b"}
	tests := []struct {
		model     string
		opts      Options
		wantAlias string
		wantCloud bool
	}{
		{model: "claude-sonnet-4", opts: Options{Aliases: aliases}, wantAlias: "qwen3:32b", wantCloud: true},
		{model: "openai/gpt-4o", opts: Options{}, wantAlias: "", wantCloud: true},
		{model: "qwen3:32b", opts: Options{}, wantAlias: "", wantCloud: false},
		{model: "qwen3:32b", opts: Options{BurstFallbackModel: "openai/gpt-4o-mini"}, wantAlias: "", wantCloud: true},
		{model: "local/qwen3:32b", opts: Options{Aliases: aliases, BurstFallbackModel: "openai/gpt-4o-mini"}, wantAlias: "", wantCloud: false},
		{model: "local/openai/gpt-4o", opts: Options{}, wantAlias: "", wantCloud: false},
	}
	for _, tt := range tests {
		target, aliased, canCloud := ResolveModel(tt.model, tt.opts)
		if target != tt.wantAlias || aliased != (tt.wantAlias != "") || canCloud != tt.wantCloud {
			t.Errorf("ResolveModel(%q) = (%q, %v, %v), want (%q, %v, %v)",
				tt.model, target, aliased, canCloud, tt.wantAlias, tt.wantAlias != "", tt.wantCloud)
		}
		raw, _ := json.Marshal(map[string]any{"model": tt.model})
		dec, err := Decide(raw, true, true, tt.opts)
		if err != nil {
			t.Fatalf("Decide(%q) err = %v", tt.model, err)
		}
		if dec.BurstAllowed != canCloud {
			t.Errorf("Decide(%q).BurstAllowed = %v, ResolveModel.cloudMappable = %v", tt.model, dec.BurstAllowed, canCloud)
		}
	}
}
