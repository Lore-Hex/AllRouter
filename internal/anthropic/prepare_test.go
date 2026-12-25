package anthropic

import (
	"bytes"
	"encoding/json"
	"testing"
)

func TestPrepareNoOpPreservesExactBytes(t *testing.T) {
	t.Parallel()

	// Key order inside input_schema must survive when nothing needs changing.
	raw := []byte(`{"model":"qwen3","max_tokens":64,"tools":[{"name":"Read","input_schema":{"z":1,"a":2}}],"messages":[{"role":"user","content":[{"type":"text","text":" "}]}]}`)
	native, translate, err := Prepare(raw)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(native, raw) || !bytes.Equal(translate, raw) {
		t.Fatalf("unchanged body was modified:\nnative=%s\ntranslate=%s", native, translate)
	}

	// If only output_config/thinking changes for native, translate stays raw.
	withEffort := []byte(`{"model":"qwen3","max_tokens":2048,"thinking":{"type":"adaptive"},"output_config":{"effort":"low"},"tools":[{"name":"Read","input_schema":{"z":1,"a":2}}],"messages":[{"role":"user","content":"hi"}]}`)
	native, translate, err = Prepare(withEffort)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(translate, withEffort) {
		t.Fatalf("translate body changed unnecessarily: %s", translate)
	}
	if bytes.Contains(native, []byte("output_config")) || !bytes.Contains(native, []byte(`"budget_tokens":1024`)) {
		t.Fatalf("native = %s", native)
	}
}

func TestPrepareSystemMessages(t *testing.T) {
	t.Parallel()

	t.Run("single leading string system stays string", func(t *testing.T) {
		raw := []byte(`{"model":"m","messages":[{"role":"system","content":"be precise"},{"role":"user","content":"hi"}]}`)
		native, translate, err := Prepare(raw)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(native, translate) {
			t.Fatalf("native != translate")
		}
		var payload struct {
			System   string `json:"system"`
			Messages []struct {
				Role string `json:"role"`
			} `json:"messages"`
		}
		if err := json.Unmarshal(native, &payload); err != nil {
			t.Fatal(err)
		}
		if payload.System != "be precise" || len(payload.Messages) != 1 || payload.Messages[0].Role != "user" {
			t.Fatalf("got %+v", payload)
		}
	})

	t.Run("leading merges with existing system and mid-turn reminders keep tool_result first", func(t *testing.T) {
		raw := []byte(`{
			"system":"stable prefix",
			"messages":[
				{"role":"system","content":[{"type":"text","text":"leading extra","cache_control":{"type":"ephemeral"}}]},
				{"role":"user","content":"turn 1"},
				{"role":"system","content":"reminder after user"},
				{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"Read","input":{}}]},
				{"role":"system","content":"reminder before tool_result 1"},
				{"role":"system","content":"reminder before tool_result 2"},
				{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"file"}]},
				{"role":"assistant","content":"done"},
				{"role":"system","content":"trailing reminder"}
			]
		}`)
		native, _, err := Prepare(raw)
		if err != nil {
			t.Fatal(err)
		}
		if bytes.Contains(native, []byte("cache_control")) {
			t.Fatalf("cache_control not stripped: %s", native)
		}
		var payload struct {
			System   []map[string]any `json:"system"`
			Messages []struct {
				Role    string          `json:"role"`
				Content json.RawMessage `json:"content"`
			} `json:"messages"`
		}
		if err := json.Unmarshal(native, &payload); err != nil {
			t.Fatal(err)
		}
		if len(payload.System) != 2 || payload.System[0]["text"] != "stable prefix" || payload.System[1]["text"] != "leading extra" {
			t.Fatalf("system = %#v", payload.System)
		}
		wantRoles := []string{"user", "assistant", "user", "assistant", "user"}
		if len(payload.Messages) != len(wantRoles) {
			t.Fatalf("len(messages) = %d, want %d: %s", len(payload.Messages), len(wantRoles), native)
		}
		for i, want := range wantRoles {
			if payload.Messages[i].Role != want {
				t.Fatalf("messages[%d].role = %q, want %q", i, payload.Messages[i].Role, want)
			}
		}
		var m0, m2, m4 []map[string]any
		_ = json.Unmarshal(payload.Messages[0].Content, &m0)
		_ = json.Unmarshal(payload.Messages[2].Content, &m2)
		_ = json.Unmarshal(payload.Messages[4].Content, &m4)
		if len(m0) != 2 || m0[0]["text"] != "turn 1" || m0[1]["text"] != "reminder after user" {
			t.Fatalf("messages[0] = %#v", m0)
		}
		if len(m2) != 3 || m2[0]["type"] != "tool_result" || m2[1]["text"] != "reminder before tool_result 1" || m2[2]["text"] != "reminder before tool_result 2" {
			t.Fatalf("messages[2] = %#v", m2)
		}
		if len(m4) != 1 || m4[0]["text"] != "trailing reminder" {
			t.Fatalf("messages[4] = %#v", m4)
		}
	})
}

func TestPrepareSanitizationEmptyTextAndThinking(t *testing.T) {
	t.Parallel()

	t.Run("strips unsupported fields, cache_control, server tools, placeholder, and rewrites adaptive thinking", func(t *testing.T) {
		raw := []byte(`{
			"model":"qwen3",
			"max_tokens":32000,
			"stream":true,
			"stream_options":{"include_usage":true},
			"metadata":{"user_id":"u1"},
			"context_management":{"edits":[{"type":"clear_thinking_20251015"}]},
			"output_config":{"effort":"high"},
			"cache_control":{"type":"ephemeral"},
			"thinking":{"type":"adaptive","display":"omitted"},
			"system":[{"type":"text","text":"sys","cache_control":{"type":"ephemeral"}},{"type":"text","text":"   "}],
			"tools":[
				{"type":"web_search_20250305","name":"web_search"},
				{"name":"DeferredToolPlaceholder","description":"stub","input_schema":{"type":"object","properties":{}},"defer_loading":true},
				{"name":"Grep","description":"search","input_schema":{"type":"object","properties":{"n":{"maximum":9007199254740991}}},"defer_loading":true,"cache_control":{"type":"ephemeral"}},
				{"type":"custom","name":"Read","description":"read","input_schema":{"type":"object","properties":{}}}
			],
			"tool_choice":{"type":"tool","name":"web_search"},
			"messages":[
				{"role":"assistant","content":[{"type":"text","text":"  "},{"type":"tool_use","id":"c1","name":"Read","input":{},"cache_control":{"type":"ephemeral"}}]},
				{"role":"user","content":[{"type":"tool_result","tool_use_id":"c1","content":[{"type":"text","text":"ok","cache_control":{"type":"ephemeral"}}],"cache_control":{"type":"ephemeral"}}]}
			]
		}`)
		native, translate, err := Prepare(raw)
		if err != nil {
			t.Fatal(err)
		}
		for _, forbidden := range []string{"context_management", "output_config", "metadata", "cache_control", "defer_loading", "stream_options", "web_search_20250305", "DeferredToolPlaceholder", "tool_choice", `"display"`, `"adaptive"`} {
			if bytes.Contains(native, []byte(forbidden)) {
				t.Fatalf("native still contains %s:\n%s", forbidden, native)
			}
		}
		if !bytes.Contains(native, []byte("9007199254740991")) {
			t.Fatalf("large integer lost precision: %s", native)
		}
		var doc map[string]any
		if err := json.Unmarshal(native, &doc); err != nil {
			t.Fatal(err)
		}
		thinking := doc["thinking"].(map[string]any)
		if thinking["type"] != "enabled" || thinking["budget_tokens"] != float64(16000) {
			t.Fatalf("native thinking = %#v", thinking)
		}
		if tools := doc["tools"].([]any); len(tools) != 2 {
			t.Fatalf("native tools = %#v, want 2", tools)
		}
		asstContent := doc["messages"].([]any)[0].(map[string]any)["content"].([]any)
		if len(asstContent) != 1 || asstContent[0].(map[string]any)["type"] != "tool_use" {
			t.Fatalf("assistant content = %#v", asstContent)
		}
		if !bytes.Contains(translate, []byte(`"output_config"`)) {
			t.Fatalf("translate lost output_config: %s", translate)
		}

		// Dropping all tools because they are server-only also drops tool_choice.
		serverOnly := []byte(`{"model":"qwen3","max_tokens":64,"tools":[{"type":"web_search_20250305","name":"web_search"}],"tool_choice":{"type":"any"},"messages":[{"role":"user","content":"hi"}]}`)
		native, _, err = Prepare(serverOnly)
		if err != nil {
			t.Fatal(err)
		}
		if bytes.Contains(native, []byte(`"tools"`)) || bytes.Contains(native, []byte(`"tool_choice"`)) {
			t.Fatalf("server-only tools or tool_choice remained: %s", native)
		}
	})

	t.Run("message with only empty text block keeps single space instead of empty content array", func(t *testing.T) {
		raw := []byte(`{
			"model":"qwen3","max_tokens":64,
			"system":[{"type":"text","text":"   "}],
			"messages":[
				{"role":"user","content":[{"type":"text","text":""}]},
				{"role":"assistant","content":[{"type":"text","text":"   ","cache_control":{"type":"ephemeral"}}]},
				{"role":"user","content":"next"}
			]
		}`)
		native, translate, err := Prepare(raw)
		if err != nil {
			t.Fatal(err)
		}
		if bytes.Contains(native, []byte(`"content":[]`)) || bytes.Contains(native, []byte(`"system"`)) || bytes.Contains(native, []byte("cache_control")) {
			t.Fatalf("unexpected native body: %s", native)
		}
		var doc struct {
			Messages []struct {
				Role    string          `json:"role"`
				Content json.RawMessage `json:"content"`
			} `json:"messages"`
		}
		if err := json.Unmarshal(native, &doc); err != nil {
			t.Fatal(err)
		}
		for _, idx := range []int{0, 1} {
			var blocks []map[string]any
			if err := json.Unmarshal(doc.Messages[idx].Content, &blocks); err != nil {
				t.Fatalf("messages[%d] content = %s: %v", idx, doc.Messages[idx].Content, err)
			}
			if len(blocks) != 1 || blocks[0]["type"] != "text" || blocks[0]["text"] != " " {
				t.Fatalf("messages[%d] blocks = %#v, want single space text block", idx, blocks)
			}
		}
		chat, err := TranslateRequest(translate)
		if err != nil {
			t.Fatalf("TranslateRequest() error = %v", err)
		}
		var out openAIChatRequest
		if err := json.Unmarshal(chat, &out); err != nil {
			t.Fatal(err)
		}
		if len(out.Messages) != 3 || out.Messages[0].Content != " " || out.Messages[1].Content != " " {
			t.Fatalf("translated messages = %+v", out.Messages)
		}
	})

	t.Run("adaptive thinking clamps to max_tokens-1 and drops when max_tokens <= 1024", func(t *testing.T) {
		small := []byte(`{"model":"qwen3","max_tokens":512,"thinking":{"type":"adaptive"},"output_config":{"effort":"high"},"messages":[{"role":"user","content":"hi"}]}`)
		native, _, err := Prepare(small)
		if err != nil {
			t.Fatal(err)
		}
		if bytes.Contains(native, []byte(`"thinking"`)) {
			t.Fatalf("expected thinking dropped for small max_tokens: %s", native)
		}

		clamped := []byte(`{"model":"qwen3","max_tokens":2000,"thinking":{"type":"adaptive"},"output_config":{"effort":"high"},"messages":[{"role":"user","content":"hi"}]}`)
		native, _, err = Prepare(clamped)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Contains(native, []byte(`"budget_tokens":1999`)) {
			t.Fatalf("expected budget clamped to 1999: %s", native)
		}
	})
}
