package anthropic

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"slices"
	"strings"
	"testing"

	"github.com/Lore-Hex/AllRouter/internal/sse"
)

func TestTranslateRequestGolden(t *testing.T) {
	raw := []byte(`{
		"model":"llama3",
		"anthropic_version":"2023-06-01",
		"metadata":{"user_id":"u"},
		"context_management":{"edits":[{"type":"clear_thinking_20251015"}]},
		"extra":"dropped",
		"system":[
			{"type":"text","text":"You are"},
			{"type":"text","text":"local","cache_control":{"type":"ephemeral"}}
		],
		"max_tokens":64,
		"temperature":0.2,
		"top_p":0.9,
		"stop_sequences":["END"],
		"stream":true,
		"tools":[{"name":"lookup","description":"Lookup","input_schema":{"type":"object","properties":{"q":{"type":"string"}}}}],
		"tool_choice":{"type":"tool","name":"lookup"},
		"messages":[
			{"role":"user","content":[{"type":"text","text":"hi"},{"type":"text","text":"there"}]},
			{"role":"assistant","content":[
				{"type":"text","text":""},
				{"type":"tool_use","id":"toolu_1","name":"lookup","input":{"q":"a < b & c"}}
			]},
			{"role":"user","content":[
				{"type":"tool_result","tool_use_id":"toolu_1","content":[{"type":"text","text":"result"}],"is_error":true},
				{"type":"text","text":" thanks"}
			]}
		]
	}`)

	_, prepared, err := Prepare(raw)
	if err != nil {
		t.Fatalf("Prepare() error = %v", err)
	}
	got, err := TranslateRequest(prepared)
	if err != nil {
		t.Fatalf("TranslateRequest() error = %v", err)
	}
	want := []byte(`{
		"model":"llama3",
		"messages":[
			{"role":"system","content":"You are\nlocal"},
			{"role":"user","content":"hi\nthere"},
			{"role":"assistant","content":"","tool_calls":[{"id":"toolu_1","type":"function","function":{"name":"lookup","arguments":"{\"q\":\"a < b & c\"}"}}]},
			{"role":"tool","content":"Error: result","tool_call_id":"toolu_1"},
			{"role":"user","content":" thanks"}
		],
		"tools":[{"type":"function","function":{"name":"lookup","description":"Lookup","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}],
		"tool_choice":{"type":"function","function":{"name":"lookup"}},
		"max_tokens":64,
		"temperature":0.2,
		"top_p":0.9,
		"stop":["END"],
		"stream":true,
		"stream_options":{"include_usage":true}
	}`)
	assertJSONEqual(t, got, want)
	if bytes.Contains(got, []byte(`\u003c`)) || bytes.Contains(got, []byte(`\u0026`)) {
		t.Fatalf("escaped HTML characters in JSON: %s", got)
	}
}

func TestTranslateRequestForwardsTopKThinkingAndOutputConfigEffort(t *testing.T) {
	tests := []struct {
		name       string
		raw        string
		wantEffort string
		wantTopK   int
	}{
		{
			name:       "thinking budget medium",
			raw:        `{"model":"qwen3","max_tokens":100,"top_k":40,"thinking":{"type":"enabled","budget_tokens":2048},"messages":[{"role":"user","content":"hi"}]}`,
			wantEffort: "medium",
			wantTopK:   40,
		},
		{
			name:       "thinking adaptive with output_config effort high",
			raw:        `{"model":"qwen3","max_tokens":100,"thinking":{"type":"adaptive","display":"omitted"},"output_config":{"effort":"high"},"messages":[{"role":"user","content":"hi"}]}`,
			wantEffort: "high",
		},
		{
			name:       "output_config effort xhigh maps to high",
			raw:        `{"model":"qwen3","max_tokens":100,"output_config":{"effort":"xhigh"},"messages":[{"role":"user","content":"hi"}]}`,
			wantEffort: "high",
		},
		{
			name:       "output_config effort max maps to high",
			raw:        `{"model":"qwen3","max_tokens":100,"output_config":{"effort":"max"},"messages":[{"role":"user","content":"hi"}]}`,
			wantEffort: "high",
		},
		{
			name:       "output_config effort low without thinking",
			raw:        `{"model":"qwen3","max_tokens":100,"output_config":{"effort":"low"},"messages":[{"role":"user","content":"hi"}]}`,
			wantEffort: "low",
		},
		{
			name:       "thinking adaptive without output_config defaults to medium",
			raw:        `{"model":"qwen3","max_tokens":100,"thinking":{"type":"adaptive"},"messages":[{"role":"user","content":"hi"}]}`,
			wantEffort: "medium",
		},
		{
			name:       "thinking disabled overrides output_config effort",
			raw:        `{"model":"qwen3","max_tokens":100,"thinking":{"type":"disabled"},"output_config":{"effort":"high"},"messages":[{"role":"user","content":"hi"}]}`,
			wantEffort: "",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := TranslateRequest([]byte(tt.raw))
			if err != nil {
				t.Fatalf("TranslateRequest() error = %v", err)
			}
			var payload struct {
				TopK            int    `json:"top_k"`
				ReasoningEffort string `json:"reasoning_effort"`
			}
			if err := json.Unmarshal(got, &payload); err != nil {
				t.Fatal(err)
			}
			if payload.ReasoningEffort != tt.wantEffort || payload.TopK != tt.wantTopK {
				t.Fatalf("got effort=%q top_k=%d, want effort=%q top_k=%d (%s)", payload.ReasoningEffort, payload.TopK, tt.wantEffort, tt.wantTopK, got)
			}
		})
	}
}

func TestReasoningEffortFromThinking(t *testing.T) {
	cases := []struct {
		in   string
		want string
	}{
		{``, ""},
		{`null`, ""},
		{`{"type":"disabled"}`, ""},
		{`{"type":"adaptive"}`, "medium"},
		{`{"type":"enabled","budget_tokens":512}`, "low"},
		{`{"type":"enabled","budget_tokens":1024}`, "low"},
		{`{"type":"enabled","budget_tokens":2048}`, "medium"},
		{`{"type":"enabled","budget_tokens":4096}`, "medium"},
		{`{"type":"enabled","budget_tokens":16000}`, "high"},
		{`{"type":"enabled","budget_tokens":99999999999999999999}`, "high"},
		{`{"type":"enabled","budget_tokens":2048.5}`, "medium"},
		{`{"type":"enabled","budget_tokens":"oops"}`, "medium"},
		{`{"budget_tokens":"oops"}`, ""},
		{`{"type":"enabled"}`, "medium"},
		{`{"budget_tokens":900}`, "low"},
	}
	for _, c := range cases {
		if got := reasoningEffortFromThinking([]byte(c.in)); got != c.want {
			t.Fatalf("reasoningEffortFromThinking(%q) = %q, want %q", c.in, got, c.want)
		}
	}
}

func TestTranslateRequestToolChoiceAndArguments(t *testing.T) {
	tests := []struct {
		name         string
		raw          string
		wantChoice   string
		wantParallel *bool
		wantArgs     []string
	}{
		{
			name: "tool_choice auto with disable_parallel_tool_use and null/string tool_use inputs",
			raw: `{
				"model":"qwen3","max_tokens":64,
				"tools":[{"name":"Read","input_schema":{"type":"object"}}],
				"tool_choice":{"type":"auto","disable_parallel_tool_use":true},
				"messages":[{"role":"assistant","content":[
					{"type":"tool_use","id":"a","name":"first","input":null},
					{"type":"tool_use","id":"b","name":"second","input":"raw-json"}
				]}]
			}`,
			wantChoice:   `"auto"`,
			wantParallel: boolPtr(false),
			wantArgs:     []string{`{}`, `raw-json`},
		},
		{
			name: "tool_choice none",
			raw: `{
				"model":"qwen3","max_tokens":64,
				"tools":[{"name":"Read","input_schema":{"type":"object"}}],
				"tool_choice":{"type":"none"},
				"messages":[{"role":"user","content":"hi"}]
			}`,
			wantChoice: `"none"`,
		},
		{
			name: "tool_choice any with disable_parallel_tool_use and large integer tool_use input",
			raw: `{
				"model":"qwen3","max_tokens":64,
				"tools":[{"name":"Read","input_schema":{"type":"object"}}],
				"tool_choice":{"type":"any","disable_parallel_tool_use":true},
				"messages":[{"role":"assistant","content":[
					{"type":"tool_use","id":"a","name":"first","input":{"n":9007199254740993}},
					{"type":"tool_use","id":"b","name":"second","input":{"ok":true}}
				]}]
			}`,
			wantChoice:   `"required"`,
			wantParallel: boolPtr(false),
			wantArgs:     []string{`{"n":9007199254740993}`, `{"ok":true}`},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := TranslateRequest([]byte(tt.raw))
			if err != nil {
				t.Fatalf("TranslateRequest() error = %v", err)
			}
			var payload struct {
				ToolChoice        json.RawMessage `json:"tool_choice"`
				ParallelToolCalls *bool           `json:"parallel_tool_calls"`
				Messages          []struct {
					ToolCalls []struct {
						Function struct {
							Arguments string `json:"arguments"`
						} `json:"function"`
					} `json:"tool_calls"`
				} `json:"messages"`
			}
			if err := json.Unmarshal(got, &payload); err != nil {
				t.Fatal(err)
			}
			assertJSONEqual(t, payload.ToolChoice, []byte(tt.wantChoice))
			if (tt.wantParallel == nil) != (payload.ParallelToolCalls == nil) ||
				(tt.wantParallel != nil && *tt.wantParallel != *payload.ParallelToolCalls) {
				t.Fatalf("parallel_tool_calls = %v, want %v", payload.ParallelToolCalls, tt.wantParallel)
			}
			for i, wantArg := range tt.wantArgs {
				if gotArg := payload.Messages[0].ToolCalls[i].Function.Arguments; gotArg != wantArg {
					t.Fatalf("arg[%d] = %q, want %q in %s", i, gotArg, wantArg, got)
				}
			}
		})
	}
}

func TestTranslateRequestImagesAndDocuments(t *testing.T) {
	t.Run("base64 and url images in user message", func(t *testing.T) {
		raw := []byte(`{
			"model":"qwen2.5-vl","max_tokens":64,
			"messages":[{"role":"user","content":[
				{"type":"text","text":"line 1"},
				{"type":"text","text":"line 2"},
				{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AA=="}},
				{"type":"image","source":{"type":"url","url":"https://example.com/a.jpg"}},
				{"type":"text","text":"compare"}
			]}]
		}`)
		got, err := TranslateRequest(raw)
		if err != nil {
			t.Fatalf("TranslateRequest() error = %v", err)
		}
		want := []byte(`{
			"model":"qwen2.5-vl","max_tokens":64,"stream":false,
			"messages":[{"role":"user","content":[
				{"type":"text","text":"line 1\nline 2"},
				{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}},
				{"type":"image_url","image_url":{"url":"https://example.com/a.jpg"}},
				{"type":"text","text":"compare"}
			]}]
		}`)
		assertJSONEqual(t, got, want)
	})

	t.Run("images in tool_result go in a user message right after tool messages", func(t *testing.T) {
		raw := []byte(`{
			"model":"qwen2.5-vl","max_tokens":64,
			"messages":[
				{"role":"assistant","content":[
					{"type":"tool_use","id":"c1","name":"screenshot","input":{}},
					{"type":"tool_use","id":"c2","name":"read","input":{}}
				]},
				{"role":"user","content":[
					{"type":"tool_result","tool_use_id":"c1","content":[
						{"type":"text","text":"captured"},
						{"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":"BB=="}}
					]},
					{"type":"tool_result","tool_use_id":"c2","content":[
						{"type":"image","source":{"type":"url","url":"https://example.com/b.png"}}
					]},
					{"type":"text","text":"what do you see?"}
				]}
			]
		}`)
		got, err := TranslateRequest(raw)
		if err != nil {
			t.Fatalf("TranslateRequest() error = %v", err)
		}
		want := []byte(`{
			"model":"qwen2.5-vl","max_tokens":64,"stream":false,
			"messages":[
				{"role":"assistant","content":"","tool_calls":[
					{"id":"c1","type":"function","function":{"name":"screenshot","arguments":"{}"}},
					{"id":"c2","type":"function","function":{"name":"read","arguments":"{}"}}
				]},
				{"role":"tool","tool_call_id":"c1","content":"captured"},
				{"role":"tool","tool_call_id":"c2","content":""},
				{"role":"user","content":[
					{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,BB=="}},
					{"type":"image_url","image_url":{"url":"https://example.com/b.png"}},
					{"type":"text","text":"what do you see?"}
				]}
			]
		}`)
		assertJSONEqual(t, got, want)
	})

	t.Run("text and base64-text documents become text", func(t *testing.T) {
		b64Text := base64.StdEncoding.EncodeToString([]byte("from base64"))
		raw := []byte(`{
			"model":"llama3","max_tokens":64,
			"messages":[{"role":"user","content":[
				{"type":"document","source":{"type":"text","media_type":"text/plain","data":"plain doc"}},
				{"type":"document","source":{"type":"base64","media_type":"text/plain","data":"` + b64Text + `"}},
				{"type":"text","text":"summarize"}
			]}]
		}`)
		got, err := prepareAndTranslate(raw)
		if err != nil {
			t.Fatalf("prepareAndTranslate() error = %v", err)
		}
		want := []byte(`{
			"model":"llama3","max_tokens":64,"stream":false,
			"messages":[{"role":"user","content":"plain doc\nfrom base64\nsummarize"}]
		}`)
		assertJSONEqual(t, got, want)
	})

	t.Run("PDF and binary documents become notice text instead of failing", func(t *testing.T) {
		for _, source := range []string{
			`{"type":"base64","media_type":"application/pdf","data":"JVBERi0x"}`,
			`{"type":"url","url":"https://example.com/file.pdf"}`,
		} {
			got, err := prepareAndTranslate([]byte(`{
				"model":"llama3","max_tokens":64,
				"messages":[{"role":"user","content":[{"type":"document","source":` + source + `}]}]
			}`))
			if err != nil {
				t.Fatalf("prepareAndTranslate() error = %v", err)
			}
			var payload openAIChatRequest
			if err := json.Unmarshal(got, &payload); err != nil {
				t.Fatal(err)
			}
			if payload.Messages[0].Content != pdfDocumentNotice {
				t.Fatalf("content = %q, want %q", payload.Messages[0].Content, pdfDocumentNotice)
			}
		}
		// Non-PDF binary document names its media type.
		got, err := prepareAndTranslate([]byte(`{
			"model":"llama3","max_tokens":64,
			"messages":[{"role":"user","content":[{"type":"document","source":{"type":"base64","media_type":"application/msword","data":"AA=="}}]}]
		}`))
		if err != nil {
			t.Fatalf("prepareAndTranslate() error = %v", err)
		}
		if !strings.Contains(string(got), "application/msword") {
			t.Fatalf("missing media type in %s", got)
		}
		// PDF inside tool_result becomes notice text too.
		got, err = prepareAndTranslate([]byte(`{
			"model":"llama3","max_tokens":64,
			"messages":[
				{"role":"assistant","content":[{"type":"tool_use","id":"c1","name":"read","input":{}}]},
				{"role":"user","content":[{"type":"tool_result","tool_use_id":"c1","content":[
					{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"JVBERi0x"}}
				]}]}
			]
		}`))
		if err != nil {
			t.Fatalf("tool_result PDF error = %v", err)
		}
		if !strings.Contains(string(got), pdfDocumentNotice) {
			t.Fatalf("tool_result missing PDF notice: %s", got)
		}
	})

	t.Run("is_error already prefixed with Error: is not doubled", func(t *testing.T) {
		got, err := TranslateRequest([]byte(`{
			"model":"llama3","max_tokens":64,
			"messages":[
				{"role":"assistant","content":[{"type":"tool_use","id":"c1","name":"run","input":{}}]},
				{"role":"user","content":[{"type":"tool_result","tool_use_id":"c1","content":"Error: exit 1","is_error":true}]}
			]
		}`))
		if err != nil {
			t.Fatal(err)
		}
		var payload openAIChatRequest
		if err := json.Unmarshal(got, &payload); err != nil {
			t.Fatal(err)
		}
		if payload.Messages[1].Content != "Error: exit 1" {
			t.Fatalf("tool content = %q, want %q", payload.Messages[1].Content, "Error: exit 1")
		}
	})
}

func TestTranslateRequestOrphanToolCallsAndResults(t *testing.T) {
	t.Run("missing tool_result adds placeholder before next user turn and at end", func(t *testing.T) {
		raw := []byte(`{
			"model":"llama3","max_tokens":64,
			"messages":[
				{"role":"assistant","content":[
					{"type":"tool_use","id":"c1","name":"a","input":{}},
					{"type":"tool_use","id":"c2","name":"b","input":{}}
				]},
				{"role":"user","content":[
					{"type":"tool_result","tool_use_id":"c1","content":"ok"},
					{"type":"text","text":"continue"}
				]},
				{"role":"assistant","content":[
					{"type":"tool_use","id":"c3","name":"c","input":{}}
				]}
			]
		}`)
		got, err := TranslateRequest(raw)
		if err != nil {
			t.Fatalf("TranslateRequest() error = %v", err)
		}
		var payload openAIChatRequest
		if err := json.Unmarshal(got, &payload); err != nil {
			t.Fatal(err)
		}
		// Expect: assistant(c1,c2), tool(c1), tool(c2 placeholder), user(continue), assistant(c3), tool(c3 placeholder).
		if len(payload.Messages) != 6 {
			t.Fatalf("len(messages) = %d, want 6: %s", len(payload.Messages), got)
		}
		if payload.Messages[1].Role != "tool" || payload.Messages[1].ToolCallID != "c1" || payload.Messages[1].Content != "ok" {
			t.Fatalf("msg[1] = %+v", payload.Messages[1])
		}
		if payload.Messages[2].Role != "tool" || payload.Messages[2].ToolCallID != "c2" || payload.Messages[2].Content == "" {
			t.Fatalf("msg[2] = %+v, want placeholder tool result for c2", payload.Messages[2])
		}
		if payload.Messages[3].Role != "user" || payload.Messages[3].Content != "continue" {
			t.Fatalf("msg[3] = %+v", payload.Messages[3])
		}
		if payload.Messages[5].Role != "tool" || payload.Messages[5].ToolCallID != "c3" || payload.Messages[5].Content == "" {
			t.Fatalf("msg[5] = %+v, want placeholder tool result for c3", payload.Messages[5])
		}
	})

	t.Run("orphan tool_result becomes user text", func(t *testing.T) {
		raw := []byte(`{
			"model":"llama3","max_tokens":64,
			"messages":[
				{"role":"user","content":[
					{"type":"tool_result","tool_use_id":"stray","content":"old output","is_error":true},
					{"type":"text","text":"now answer"}
				]}
			]
		}`)
		got, err := TranslateRequest(raw)
		if err != nil {
			t.Fatalf("TranslateRequest() error = %v", err)
		}
		want := []byte(`{
			"model":"llama3","max_tokens":64,"stream":false,
			"messages":[{"role":"user","content":"Error: old output\nnow answer"}]
		}`)
		assertJSONEqual(t, got, want)
	})
}

func TestTranslateRequestThinkingHistoryAndRedactedThinking(t *testing.T) {
	raw := []byte(`{
		"model":"qwen3","max_tokens":64,
		"messages":[
			{"role":"user","content":"solve"},
			{"role":"assistant","content":[
				{"type":"thinking","thinking":"step 1","signature":"sig1"},
				{"type":"redacted_thinking","data":"opaque"},
				{"type":"thinking","thinking":"step 2","signature":"sig2"},
				{"type":"text","text":"answer"}
			]}
		]
	}`)
	_, prepared, err := Prepare(raw)
	if err != nil {
		t.Fatalf("Prepare() error = %v", err)
	}
	got, err := TranslateRequest(prepared)
	if err != nil {
		t.Fatalf("TranslateRequest() error = %v", err)
	}
	want := []byte(`{
		"model":"qwen3","max_tokens":64,"stream":false,
		"messages":[
			{"role":"user","content":"solve"},
			{"role":"assistant","content":"answer","reasoning_content":"step 1\nstep 2","reasoning":"step 1\nstep 2"}
		]
	}`)
	assertJSONEqual(t, got, want)
}

func TestNeedsChatAndResponseFormat(t *testing.T) {
	withSchema := []byte(`{
		"model":"qwen3","max_tokens":64,
		"output_config":{"effort":"high","format":{"type":"json_schema","schema":{"type":"object","properties":{"ok":{"type":"boolean"},"n":{"maximum":9007199254740991}},"required":["ok"],"additionalProperties":false}}},
		"messages":[{"role":"user","content":"Is the sky blue?"}]
	}`)
	if !NeedsChat(withSchema) {
		t.Fatal("NeedsChat() = false, want true for output_config.format json_schema")
	}
	effortOnly := []byte(`{"model":"qwen3","max_tokens":64,"output_config":{"effort":"high"},"messages":[{"role":"user","content":"hi"}]}`)
	if NeedsChat(effortOnly) {
		t.Fatal("NeedsChat() = true, want false when output_config has no json_schema format")
	}
	if NeedsChat([]byte(`{"model":"qwen3","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`)) {
		t.Fatal("NeedsChat() = true, want false for plain request")
	}

	got, err := TranslateRequest(withSchema)
	if err != nil {
		t.Fatalf("TranslateRequest() error = %v", err)
	}
	want := []byte(`{
		"model":"qwen3","max_tokens":64,"stream":false,
		"reasoning_effort":"high",
		"response_format":{"type":"json_schema","json_schema":{"name":"response","schema":{"type":"object","properties":{"ok":{"type":"boolean"},"n":{"maximum":9007199254740991}},"required":["ok"],"additionalProperties":false},"strict":true}},
		"messages":[{"role":"user","content":"Is the sky blue?"}]
	}`)
	assertJSONEqual(t, got, want)
	if !bytes.Contains(got, []byte("9007199254740991")) {
		t.Fatalf("large integer lost precision in schema: %s", got)
	}

	named := []byte(`{"model":"qwen3","max_tokens":64,"output_config":{"format":{"type":"json_schema","name":"verdict","schema":{"type":"object"}}},"messages":[{"role":"user","content":"hi"}]}`)
	got, err = TranslateRequest(named)
	if err != nil {
		t.Fatalf("TranslateRequest() error = %v", err)
	}
	if !strings.Contains(string(got), `"name":"verdict"`) {
		t.Fatalf("expected custom schema name in %s", got)
	}
}

func TestTranslateRequestToolReferenceBlocks(t *testing.T) {
	raw := []byte(`{
		"model":"qwen3","max_tokens":64,
		"messages":[
			{"role":"user","content":"x"},
			{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"ToolSearch","input":{"query":"jira"}}]},
			{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":[
				{"type":"tool_reference","tool_name":"mcp__jira__get_issue"},
				{"type":"tool_reference","tool_name":"mcp__jira__create_issue"}
			]}]}
		]
	}`)
	got, err := prepareAndTranslate(raw)
	if err != nil {
		t.Fatalf("TranslateRequest() error = %v", err)
	}
	var payload openAIChatRequest
	if err := json.Unmarshal(got, &payload); err != nil {
		t.Fatal(err)
	}
	want := "Tool mcp__jira__get_issue is now loaded and can be called.\nTool mcp__jira__create_issue is now loaded and can be called."
	if payload.Messages[2].Role != "tool" || payload.Messages[2].Content != want {
		t.Fatalf("tool message = %+v, want %q", payload.Messages[2], want)
	}
}

func TestTranslateResponseStopReasonsAndUsage(t *testing.T) {
	tests := []struct {
		name        string
		raw         string
		wantStop    string
		wantStopSeq *string
		wantInput   int64
		wantCached  int64
		wantOutput  int64
	}{
		{
			name:        "matched vLLM stop_reason string",
			raw:         `{"model":"m","choices":[{"message":{"content":"hello"},"finish_reason":"stop","stop_reason":"END"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":4}}}`,
			wantStop:    "stop_sequence",
			wantStopSeq: strPtr("END"),
			wantInput:   6,
			wantCached:  4,
			wantOutput:  5,
		},
		{
			name:        "matched llama.cpp stopping_word",
			raw:         `{"model":"m","choices":[{"message":{"content":"hello"},"finish_reason":"stop"}],"stopping_word":"</done>"}`,
			wantStop:    "stop_sequence",
			wantStopSeq: strPtr("</done>"),
		},
		{
			name:     "vLLM integer stop_reason is EOS not stop_sequence",
			raw:      `{"model":"m","choices":[{"message":{"content":"hello"},"finish_reason":"stop","stop_reason":151645}]}`,
			wantStop: "end_turn",
		},
		{
			name:     "length maps to max_tokens",
			raw:      `{"model":"m","choices":[{"message":{"content":"cut"},"finish_reason":"length"}]}`,
			wantStop: "max_tokens",
		},
		{
			name:     "length with truncated tool call stays max_tokens",
			raw:      `{"model":"m","choices":[{"message":{"content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"Write","arguments":"{\"file_path\":\"a.go\",\"content\":\"package a"}}]},"finish_reason":"length"}]}`,
			wantStop: "max_tokens",
		},
		{
			name:     "content_filter maps to refusal",
			raw:      `{"model":"m","choices":[{"message":{"content":"blocked"},"finish_reason":"content_filter"}]}`,
			wantStop: "refusal",
		},
		{
			name:       "cached exceeding prompt clamps input_tokens to zero",
			raw:        `{"model":"m","choices":[{"message":{"content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":2,"prompt_cache_hit_tokens":8}}`,
			wantStop:   "end_turn",
			wantInput:  0,
			wantCached: 8,
			wantOutput: 2,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, _, err := TranslateResponse([]byte(tt.raw), "visible")
			if err != nil {
				t.Fatalf("TranslateResponse() error = %v", err)
			}
			var out struct {
				StopReason   string  `json:"stop_reason"`
				StopSequence *string `json:"stop_sequence"`
				Usage        struct {
					InputTokens          int64 `json:"input_tokens"`
					OutputTokens         int64 `json:"output_tokens"`
					CacheReadInputTokens int64 `json:"cache_read_input_tokens"`
				} `json:"usage"`
			}
			if err := json.Unmarshal(got, &out); err != nil {
				t.Fatalf("invalid JSON: %v\n%s", err, got)
			}
			if out.StopReason != tt.wantStop {
				t.Fatalf("stop_reason = %q, want %q", out.StopReason, tt.wantStop)
			}
			if (out.StopSequence == nil) != (tt.wantStopSeq == nil) ||
				(out.StopSequence != nil && *out.StopSequence != *tt.wantStopSeq) {
				t.Fatalf("stop_sequence = %v, want %v", out.StopSequence, tt.wantStopSeq)
			}
			if out.Usage.InputTokens != tt.wantInput || out.Usage.CacheReadInputTokens != tt.wantCached || out.Usage.OutputTokens != tt.wantOutput {
				t.Fatalf("usage = %+v, want input=%d cached=%d output=%d", out.Usage, tt.wantInput, tt.wantCached, tt.wantOutput)
			}
		})
	}
}

func TestTranslateResponseMissingIDAndObjectArguments(t *testing.T) {
	withFixedMessageID(t, "msg_test")
	seq := 0
	prev := makeToolCallID
	makeToolCallID = func() string { seq++; return fmt.Sprintf("toolu_gen_%d", seq) }
	t.Cleanup(func() { makeToolCallID = prev })

	raw := []byte(`{
		"model":"m",
		"choices":[{
			"message":{
				"content":null,
				"tool_calls":[
					{"id":"","type":"function","function":{"name":"read","arguments":{"path":"a.go","id":9007199254740993}}},
					{"type":"function","function":{"name":"write","arguments":"{\"text\":\"a < b\"}"}}
				]
			},
			"finish_reason":"stop"
		}]
	}`)
	got, _, err := TranslateResponse(raw, "claude")
	if err != nil {
		t.Fatalf("TranslateResponse() error = %v", err)
	}
	want := []byte(`{
		"id":"msg_test",
		"type":"message",
		"role":"assistant",
		"model":"claude",
		"content":[
			{"type":"tool_use","id":"toolu_gen_1","name":"read","input":{"path":"a.go","id":9007199254740993}},
			{"type":"tool_use","id":"toolu_gen_2","name":"write","input":{"text":"a < b"}}
		],
		"stop_reason":"tool_use",
		"stop_sequence":null,
		"usage":{"input_tokens":0,"output_tokens":0}
	}`)
	assertJSONEqual(t, got, want)
	if !bytes.Contains(got, []byte("9007199254740993")) {
		t.Fatalf("large integer lost precision in %s", got)
	}
}

func TestTranslateResponseToleratesNonStringReasoning(t *testing.T) {
	raw := []byte(`{"model":"m","choices":[{"message":{"content":"ok","reasoning":{"effort":"high"}},"finish_reason":"stop"}]}`)
	got, _, err := TranslateResponse(raw, "visible")
	if err != nil {
		t.Fatalf("TranslateResponse() error = %v", err)
	}
	var out struct {
		Content []struct {
			Type string `json:"type"`
			Text string `json:"text"`
		} `json:"content"`
	}
	if err := json.Unmarshal(got, &out); err != nil {
		t.Fatalf("invalid JSON: %v\n%s", err, got)
	}
	if len(out.Content) != 1 || out.Content[0].Type != "text" || out.Content[0].Text != "ok" {
		t.Fatalf("content = %+v", out.Content)
	}
}

func TestTranslateResponseGolden(t *testing.T) {
	withFixedMessageID(t, "msg_test")

	raw := []byte(`{
		"model":"llama3",
		"choices":[{
			"message":{
				"reasoning_content":"let me think",
				"content":"hello",
				"tool_calls":[{"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{\"q\":\"a\"}"}}]
			},
			"finish_reason":"tool_calls"
		}],
		"usage":{"prompt_tokens":11,"completion_tokens":3,"prompt_tokens_details":{"cached_tokens":4}}
	}`)
	got, usage, err := TranslateResponse(raw, "anthropic/claude-haiku-4.5")
	if err != nil {
		t.Fatalf("TranslateResponse() error = %v", err)
	}
	want := []byte(`{
		"id":"msg_test",
		"type":"message",
		"role":"assistant",
		"model":"anthropic/claude-haiku-4.5",
		"content":[
			{"type":"thinking","thinking":"let me think"},
			{"type":"text","text":"hello"},
			{"type":"tool_use","id":"call_1","name":"lookup","input":{"q":"a"}}
		],
		"stop_reason":"tool_use",
		"stop_sequence":null,
		"usage":{"input_tokens":7,"output_tokens":3,"cache_read_input_tokens":4}
	}`)
	assertJSONEqual(t, got, want)
	if !usage.HasUsage || usage.PromptTokens != 11 || usage.CompletionTokens != 3 || usage.CachedTokens != 4 {
		t.Fatalf("usage = %#v", usage)
	}
}

func TestTranslateStreamGoldenStrictSequentialBlocks(t *testing.T) {
	withFixedMessageID(t, "msg_test")

	input := strings.Join([]string{
		`data: {"choices":[{"delta":{"content":"hello "}}]}`,
		`data: {"choices":[{"delta":{"content":"world"}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"q\":\"a\"}"}}]},"finish_reason":"tool_calls"}]}`,
		`data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":4,"prompt_tokens_details":{"cached_tokens":6}}}`,
		`data: [DONE]`,
		``,
	}, "\n\n")
	var out bytes.Buffer
	usage, err := TranslateStream(strings.NewReader(input), &out, "anthropic/claude-haiku-4.5")
	if err != nil {
		t.Fatalf("TranslateStream() error = %v\n%s", err, out.String())
	}
	want := "" +
		"event: message_start\n" +
		`data: {"type":"message_start","message":{"id":"msg_test","type":"message","role":"assistant","model":"anthropic/claude-haiku-4.5","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":0,"output_tokens":0}}}` + "\n\n" +
		"event: content_block_start\n" +
		`data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}` + "\n\n" +
		"event: content_block_delta\n" +
		`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hello "}}` + "\n\n" +
		"event: content_block_delta\n" +
		`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"world"}}` + "\n\n" +
		"event: content_block_stop\n" +
		`data: {"type":"content_block_stop","index":0}` + "\n\n" +
		"event: content_block_start\n" +
		`data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"call_1","name":"lookup","input":{}}}` + "\n\n" +
		"event: content_block_delta\n" +
		`data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{"}}` + "\n\n" +
		"event: content_block_delta\n" +
		`data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"\"q\":\"a\"}"}}` + "\n\n" +
		"event: content_block_stop\n" +
		`data: {"type":"content_block_stop","index":1}` + "\n\n" +
		"event: message_delta\n" +
		`data: {"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"input_tokens":4,"output_tokens":4,"cache_read_input_tokens":6}}` + "\n\n" +
		"event: message_stop\n" +
		`data: {"type":"message_stop"}` + "\n\n"
	if got := out.String(); got != want {
		t.Fatalf("stream =\n%s\nwant\n%s", got, want)
	}
	assertStrictSequentialBlocks(t, parseSSEEvents(t, out.String()))
	if !usage.HasUsage || usage.PromptTokens != 10 || usage.CompletionTokens != 4 || usage.CachedTokens != 6 {
		t.Fatalf("usage = %#v", usage)
	}
}

func TestTranslateStreamReusedToolIndex(t *testing.T) {
	type wantCall struct {
		id   string
		name string
		args string
	}
	tests := []struct {
		name      string
		chunks    []string
		wantCalls []wantCall
	}{
		{
			name: "parallel calls on index 0 with distinct ids and trailing delta for newest call",
			chunks: []string{
				`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read","arguments":"{\"p\":\"a\"}"}}]}}]}`,
				`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_2","type":"function","function":{"name":"edit","arguments":"{\"p\":"}}]}}]}`,
				`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"b\"}"}}]},"finish_reason":"tool_calls"}]}`,
			},
			wantCalls: []wantCall{
				{id: "call_1", name: "read", args: `{"p":"a"}`},
				{id: "call_2", name: "edit", args: `{"p":"b"}`},
			},
		},
		{
			name: "closed index 0 reused with a different non-empty id starts a new call",
			chunks: []string{
				`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read","arguments":"{\"a\":1}"}}]}}]}`,
				`data: {"choices":[{"delta":{"content":"between"}}]}`,
				`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_2","type":"function","function":{"name":"write","arguments":"{\"b\":2}"}}]},"finish_reason":"tool_calls"}]}`,
			},
			wantCalls: []wantCall{
				{id: "call_1", name: "read", args: `{"a":1}`},
				{id: "call_2", name: "write", args: `{"b":2}`},
			},
		},
		{
			name: "held index 1 reused with a different id keeps both calls and routes trailing delta to newest",
			chunks: []string{
				`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c0","type":"function","function":{"name":"first","arguments":"{\"k\":"}}]}}]}`,
				`data: {"choices":[{"delta":{"tool_calls":[{"index":1,"id":"c1","type":"function","function":{"name":"second","arguments":"{\"x\":1}"}}]}}]}`,
				`data: {"choices":[{"delta":{"tool_calls":[{"index":1,"id":"c2","type":"function","function":{"name":"third","arguments":"{\"y\":"}}]}}]}`,
				`data: {"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"arguments":"2}"}}]}}]}`,
				`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"0}"}}]},"finish_reason":"tool_calls"}]}`,
			},
			wantCalls: []wantCall{
				{id: "c0", name: "first", args: `{"k":0}`},
				{id: "c1", name: "second", args: `{"x":1}`},
				{id: "c2", name: "third", args: `{"y":2}`},
			},
		},
		{
			name: "no id with function name starts new call only after complete JSON arguments",
			chunks: []string{
				// Braces inside a string must not mark JSON complete prematurely.
				`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"read","arguments":"{\"s\":\"}\","}}]}}]}`,
				`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"read","arguments":"\"n\":1}"}}]}}]}`,
				`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"write","arguments":"{\"p\":"}}]}}]}`,
				`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"b\"}"}}]},"finish_reason":"tool_calls"}]}`,
			},
			wantCalls: []wantCall{
				{name: "read", args: `{"s":"}","n":1}`},
				{name: "write", args: `{"p":"b"}`},
			},
		},
		{
			name: "repeating the same id and name in every chunk stays one call",
			chunks: []string{
				`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_same","type":"function","function":{"name":"read","arguments":"{\"a\":"}}]}}]}`,
				`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_same","type":"function","function":{"name":"read","arguments":"1}"}}]}}]}`,
				`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_same","type":"function","function":{"name":"read","arguments":""}}]},"finish_reason":"tool_calls"}]}`,
			},
			wantCalls: []wantCall{
				{id: "call_same", name: "read", args: `{"a":1}`},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			input := strings.Join(append(tt.chunks, "data: [DONE]", ""), "\n\n")
			var out bytes.Buffer
			if _, err := TranslateStream(strings.NewReader(input), &out, "claude"); err != nil {
				t.Fatalf("TranslateStream() error = %v\n%s", err, out.String())
			}
			events := parseSSEEvents(t, out.String())
			assertStrictSequentialBlocks(t, events)
			partials := partialJSONByIndex(t, events)

			var gotCalls []wantCall
			for _, ev := range events {
				if ev.name != "content_block_start" {
					continue
				}
				block := ev.data["content_block"].(map[string]any)
				if block["type"] != "tool_use" {
					continue
				}
				idx := eventIndex(t, ev)
				gotCalls = append(gotCalls, wantCall{
					id:   block["id"].(string),
					name: block["name"].(string),
					args: partials[idx],
				})
			}
			if len(gotCalls) != len(tt.wantCalls) {
				t.Fatalf("got %d tool calls %+v, want %d %+v", len(gotCalls), gotCalls, len(tt.wantCalls), tt.wantCalls)
			}
			for i, want := range tt.wantCalls {
				got := gotCalls[i]
				if want.id != "" && got.id != want.id {
					t.Fatalf("call[%d].id = %q, want %q", i, got.id, want.id)
				}
				if got.id == "" {
					t.Fatalf("call[%d].id is empty", i)
				}
				if got.name != want.name || got.args != want.args {
					t.Fatalf("call[%d] = %+v, want %+v", i, got, want)
				}
			}
		})
	}
}

func TestTranslateStreamInterleavedToolCallsEmitConsecutively(t *testing.T) {
	input := strings.Join([]string{
		`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"first","arguments":"{\"a\":"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_b","type":"function","function":{"name":"second","arguments":"{\"b\":"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"1}"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"arguments":"2}"}}]},"finish_reason":"tool_calls"}]}`,
		`data: [DONE]`,
		``,
	}, "\n\n")
	var out bytes.Buffer
	if _, err := TranslateStream(strings.NewReader(input), &out, "claude"); err != nil {
		t.Fatalf("TranslateStream() error = %v\n%s", err, out.String())
	}
	events := parseSSEEvents(t, out.String())
	assertStrictSequentialBlocks(t, events)
	assertEventIndexes(t, events, "content_block_start", []int{0, 1})
	assertEventIndexes(t, events, "content_block_stop", []int{0, 1})
	if got := partialJSONByIndex(t, events); got[0] != `{"a":1}` || got[1] != `{"b":2}` {
		t.Fatalf("partial JSON by index = %#v", got)
	}
	if got := stopReason(t, events); got != "tool_use" {
		t.Fatalf("stop_reason = %q, want tool_use", got)
	}
}

func TestTranslateStreamContentAfterToolCallOpensNewBlock(t *testing.T) {
	input := strings.Join([]string{
		`data: {"choices":[{"delta":{"reasoning_content":"think"}}]}`,
		`data: {"choices":[{"delta":{"content":"hello "}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]}}]}`,
		`data: {"choices":[{"delta":{"content":"done"},"finish_reason":"stop"}]}`,
		`data: [DONE]`,
		``,
	}, "\n\n")
	var out bytes.Buffer
	if _, err := TranslateStream(strings.NewReader(input), &out, "claude"); err != nil {
		t.Fatalf("TranslateStream() error = %v\n%s", err, out.String())
	}
	events := parseSSEEvents(t, out.String())
	assertStrictSequentialBlocks(t, events)
	assertEventIndexes(t, events, "content_block_start", []int{0, 1, 2, 3})
	assertEventIndexes(t, events, "content_block_stop", []int{0, 1, 2, 3})
	if got := textByIndex(t, events); got[1] != "hello " || got[3] != "done" {
		t.Fatalf("text by index = %#v", got)
	}
	if got := partialJSONByIndex(t, events)[2]; got != `{}` {
		t.Fatalf("tool JSON index 2 = %q, want {}", got)
	}
	if got := stopReason(t, events); got != "tool_use" {
		t.Fatalf("stop_reason = %q, want tool_use", got)
	}
}

func TestTranslateStreamIncrementalAndWritesNothingBeforeServerSends(t *testing.T) {
	chunks := []string{
		"data: {\"choices\":[{\"delta\":{\"content\":\"first\"}}]}\n\n",
		"data: {\"choices\":[{\"delta\":{\"content\":\"second\"},\"finish_reason\":\"stop\"}]}\n\n",
		"data: [DONE]\n\n",
	}
	var out bytes.Buffer
	step := 0
	reader := funcReader(func(p []byte) (int, error) {
		switch step {
		case 0:
			if out.Len() != 0 {
				t.Errorf("wrote %d bytes before server sent anything: %s", out.Len(), out.String())
			}
		case 1:
			if !strings.Contains(out.String(), `"text":"first"`) {
				t.Errorf("first chunk was not flushed before reading second chunk:\n%s", out.String())
			}
		case 2:
			if !strings.Contains(out.String(), `"text":"second"`) {
				t.Errorf("second chunk was not flushed before reading third chunk:\n%s", out.String())
			}
		default:
			return 0, io.EOF
		}
		n := copy(p, chunks[step])
		step++
		return n, nil
	})

	if _, err := TranslateStream(reader, &out, "claude"); err != nil {
		t.Fatalf("TranslateStream() error = %v", err)
	}
	assertStrictSequentialBlocks(t, parseSSEEvents(t, out.String()))
}

func TestTranslateStreamMessageStartUsageAndFinalUsage(t *testing.T) {
	input := strings.Join([]string{
		`data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":0,"prompt_tokens_details":{"cached_tokens":40}}}`,
		`data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":7,"prompt_tokens_details":{"cached_tokens":40}}}`,
		`data: {"choices":[],"usage":{"prompt_tokens":0,"completion_tokens":0}}`,
		`data: [DONE]`,
		``,
	}, "\n\n")
	var out bytes.Buffer
	usage, err := TranslateStream(strings.NewReader(input), &out, "claude")
	if err != nil {
		t.Fatalf("TranslateStream() error = %v", err)
	}
	if usage.PromptTokens != 100 || usage.CompletionTokens != 7 || usage.CachedTokens != 40 {
		t.Fatalf("usage = %+v", usage)
	}
	events := parseSSEEvents(t, out.String())
	startMsg := events[0].data["message"].(map[string]any)
	startUsage := startMsg["usage"].(map[string]any)
	if startUsage["input_tokens"] != float64(60) || startUsage["cache_read_input_tokens"] != float64(40) {
		t.Fatalf("message_start usage = %#v, want input=60 cached=40", startUsage)
	}
	delta := findEvent(t, events, "message_delta")
	deltaUsage := delta.data["usage"].(map[string]any)
	if deltaUsage["input_tokens"] != float64(60) || deltaUsage["output_tokens"] != float64(7) || deltaUsage["cache_read_input_tokens"] != float64(40) {
		t.Fatalf("message_delta usage = %#v, want input=60 output=7 cached=40", deltaUsage)
	}
}

func TestTranslateStreamStopReasonsMissingIDsAndObjectArgs(t *testing.T) {
	t.Run("stop sequence, length, content_filter", func(t *testing.T) {
		tests := []struct {
			name    string
			chunk   string
			want    string
			wantSeq any
		}{
			{"stop sequence", `data: {"choices":[{"delta":{"content":"x"},"finish_reason":"stop","stop_reason":"STOP"}]}`, "stop_sequence", "STOP"},
			{"length", `data: {"choices":[{"delta":{"content":"x"},"finish_reason":"length"}]}`, "max_tokens", nil},
			{"length with cut-off tool call", `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"Write","arguments":"{\"file_path\":\"a.go"}}]}}]}
data: {"choices":[{"delta":{},"finish_reason":"length"}]}`, "max_tokens", nil},
			{"content_filter", `data: {"choices":[{"delta":{"content":"x"},"finish_reason":"content_filter"}]}`, "refusal", nil},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				var out bytes.Buffer
				if _, err := TranslateStream(strings.NewReader(tt.chunk+"\n\ndata: [DONE]\n\n"), &out, "claude"); err != nil {
					t.Fatalf("TranslateStream() error = %v", err)
				}
				events := parseSSEEvents(t, out.String())
				delta := findEvent(t, events, "message_delta").data["delta"].(map[string]any)
				if delta["stop_reason"] != tt.want || delta["stop_sequence"] != tt.wantSeq {
					t.Fatalf("delta = %#v, want stop_reason=%q stop_sequence=%v", delta, tt.want, tt.wantSeq)
				}
			})
		}
	})

	t.Run("missing tool call ids and object arguments", func(t *testing.T) {
		seq := 0
		prev := makeToolCallID
		makeToolCallID = func() string { seq++; return fmt.Sprintf("toolu_auto_%d", seq) }
		t.Cleanup(func() { makeToolCallID = prev })

		input := strings.Join([]string{
			`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"","function":{"name":"read","arguments":{"file":"a.go"}}}]}}]}`,
			`data: {"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"name":"edit","arguments":{"n":9007199254740993}}}]},"finish_reason":"tool_calls"}]}`,
			`data: [DONE]`,
			``,
		}, "\n\n")
		var out bytes.Buffer
		if _, err := TranslateStream(strings.NewReader(input), &out, "claude"); err != nil {
			t.Fatalf("TranslateStream() error = %v", err)
		}
		events := parseSSEEvents(t, out.String())
		assertStrictSequentialBlocks(t, events)
		var ids []string
		for _, ev := range events {
			if ev.name == "content_block_start" {
				block := ev.data["content_block"].(map[string]any)
				ids = append(ids, block["id"].(string))
			}
		}
		if len(ids) != 2 || ids[0] != "toolu_auto_1" || ids[1] != "toolu_auto_2" {
			t.Fatalf("generated ids = %v", ids)
		}
		partials := partialJSONByIndex(t, events)
		if partials[0] != `{"file":"a.go"}` || partials[1] != `{"n":9007199254740993}` {
			t.Fatalf("partials = %#v", partials)
		}
	})
}

func TestTranslateStreamSkipsMalformedAndEmptyChunks(t *testing.T) {
	input := strings.Join([]string{
		`: keep-alive`,
		`data: `,
		`data: {"choices":`,
		`data: []`,
		`data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}`,
		`data: [DONE]`,
		``,
	}, "\n\n")
	var out bytes.Buffer
	if _, err := TranslateStream(strings.NewReader(input), &out, "claude"); err != nil {
		t.Fatalf("TranslateStream() error = %v\n%s", err, out.String())
	}
	events := parseSSEEvents(t, out.String())
	assertStrictSequentialBlocks(t, events)
	if got := textByIndex(t, events)[0]; got != "ok" {
		t.Fatalf("text = %q, want ok", got)
	}
	findEvent(t, events, "message_stop")
}

func TestTranslateStreamBrokenStreamsEmitErrorAndNoMessageStop(t *testing.T) {
	failCases := []struct {
		name       string
		reader     func() io.Reader
		wantErr    error
		wantSubstr string
	}{
		{
			name: "early EOF without finish_reason or DONE",
			reader: func() io.Reader {
				return strings.NewReader("data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n")
			},
		},
		{
			name:   "empty EOF",
			reader: func() io.Reader { return strings.NewReader("") },
		},
		{
			name: "read error mid-stream",
			reader: func() io.Reader {
				sent := false
				return funcReader(func(p []byte) (int, error) {
					if !sent {
						sent = true
						return copy(p, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n"), nil
					}
					return 0, errors.New("connection reset")
				})
			},
		},
		{
			name: "held tool arguments exceeding 8 MiB",
			reader: func() io.Reader {
				var b strings.Builder
				b.WriteString(`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c0","function":{"name":"a","arguments":"{"}}]}}]}` + "\n\n")
				pad := strings.Repeat("x", 512*1024)
				for range 18 {
					fmt.Fprintf(&b, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"c1\",\"function\":{\"name\":\"b\",\"arguments\":%q}}]}}]}\n\n", pad)
				}
				b.WriteString("data: [DONE]\n\n")
				return strings.NewReader(b.String())
			},
			wantErr: errToolArgsLimit,
		},
		{
			name: "upstream error JSON frame",
			reader: func() io.Reader {
				return strings.NewReader("data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: {\"error\":{\"message\":\"backend crashed\"}}\n\n")
			},
			wantSubstr: "backend crashed",
		},
	}
	for _, tc := range failCases {
		t.Run(tc.name, func(t *testing.T) {
			var out bytes.Buffer
			_, err := TranslateStream(tc.reader(), &out, "claude")
			if err == nil {
				t.Fatal("expected error")
			}
			if tc.wantErr != nil && !errors.Is(err, tc.wantErr) {
				t.Fatalf("err = %v, want %v", err, tc.wantErr)
			}
			events := parseSSEEvents(t, out.String())
			if hasEvent(events, "message_stop") || !hasEvent(events, "error") {
				t.Fatalf("broken stream must emit error and no message_stop:\n%s", out.String())
			}
			if tc.wantSubstr != "" && !strings.Contains(out.String(), tc.wantSubstr) {
				t.Fatalf("missing %q in:\n%s", tc.wantSubstr, out.String())
			}
		})
	}

	t.Run("finish_reason without DONE completes cleanly", func(t *testing.T) {
		var out bytes.Buffer
		_, err := TranslateStream(strings.NewReader("data: {\"choices\":[{\"delta\":{\"reasoning\":\"ponder\",\"content\":\"done\"},\"finish_reason\":\"stop\"}]}\n\n"), &out, "claude")
		if err != nil {
			t.Fatalf("TranslateStream() error = %v", err)
		}
		events := parseSSEEvents(t, out.String())
		assertStrictSequentialBlocks(t, events)
		if !strings.Contains(out.String(), `"thinking":"ponder"`) {
			t.Fatalf("missing reasoning delta:\n%s", out.String())
		}
		findEvent(t, events, "message_stop")
	})
}

type funcReader func([]byte) (int, error)

func (f funcReader) Read(p []byte) (int, error) { return f(p) }

func boolPtr(v bool) *bool    { return &v }
func strPtr(v string) *string { return &v }

func withFixedMessageID(t *testing.T, id string) {
	t.Helper()
	previous := makeMessageID
	makeMessageID = func() string { return id }
	t.Cleanup(func() { makeMessageID = previous })
}

func assertJSONEqual(t *testing.T, got, want []byte) {
	t.Helper()
	var gotAny any
	if err := decodeUseNumber(got, &gotAny); err != nil {
		t.Fatalf("got invalid JSON: %v\n%s", err, got)
	}
	var wantAny any
	if err := decodeUseNumber(want, &wantAny); err != nil {
		t.Fatalf("want invalid JSON: %v\n%s", err, want)
	}
	gotCanonical, _ := marshalJSON(gotAny)
	wantCanonical, _ := marshalJSON(wantAny)
	if !bytes.Equal(gotCanonical, wantCanonical) {
		t.Fatalf("JSON = %s, want %s", gotCanonical, wantCanonical)
	}
}

type sseEvent struct {
	name string
	data map[string]any
}

func parseSSEEvents(t *testing.T, stream string) []sseEvent {
	t.Helper()
	records := strings.Split(strings.TrimSpace(stream), "\n\n")
	events := make([]sseEvent, 0, len(records))
	for _, record := range records {
		if strings.TrimSpace(record) == "" {
			continue
		}
		var event sseEvent
		for _, line := range strings.Split(record, "\n") {
			switch {
			case strings.HasPrefix(line, "event: "):
				event.name = strings.TrimPrefix(line, "event: ")
			case strings.HasPrefix(line, "data: "):
				if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &event.data); err != nil {
					t.Fatalf("SSE data JSON: %v\nrecord:\n%s", err, record)
				}
			}
		}
		if event.name == "" || event.data == nil {
			t.Fatalf("malformed SSE record:\n%s", record)
		}
		events = append(events, event)
	}
	return events
}

// assertStrictSequentialBlocks enforces Anthropic's streaming invariant: at most
// one content block open at a time, with rising indexes 0, 1, 2, ...
func assertStrictSequentialBlocks(t *testing.T, events []sseEvent) {
	t.Helper()
	open := -1
	next := 0
	for _, event := range events {
		switch event.name {
		case "content_block_start":
			index := eventIndex(t, event)
			if open != -1 {
				t.Fatalf("content block %d started while block %d was still open", index, open)
			}
			if index != next {
				t.Fatalf("content block %d started, want rising index %d", index, next)
			}
			open = index
			next++
		case "content_block_delta":
			index := eventIndex(t, event)
			if open != index {
				t.Fatalf("delta for block %d while open block is %d", index, open)
			}
		case "content_block_stop":
			index := eventIndex(t, event)
			if open != index {
				t.Fatalf("stop for block %d while open block is %d", index, open)
			}
			open = -1
		case "message_delta", "message_stop":
			if open != -1 {
				t.Fatalf("%s arrived with block %d still open", event.name, open)
			}
		}
	}
	if open != -1 {
		t.Fatalf("stream ended with block %d still open", open)
	}
}

func assertEventIndexes(t *testing.T, events []sseEvent, name string, want []int) {
	t.Helper()
	got := []int{}
	for _, event := range events {
		if event.name == name {
			got = append(got, eventIndex(t, event))
		}
	}
	if !slices.Equal(got, want) {
		t.Fatalf("%s indexes = %#v, want %#v", name, got, want)
	}
}

func partialJSONByIndex(t *testing.T, events []sseEvent) map[int]string {
	return deltaByIndex(t, events, "input_json_delta", "partial_json")
}

func textByIndex(t *testing.T, events []sseEvent) map[int]string {
	return deltaByIndex(t, events, "text_delta", "text")
}

func deltaByIndex(t *testing.T, events []sseEvent, deltaType, field string) map[int]string {
	t.Helper()
	out := map[int]string{}
	for _, event := range events {
		if event.name != "content_block_delta" {
			continue
		}
		delta, ok := event.data["delta"].(map[string]any)
		if !ok || delta["type"] != deltaType {
			continue
		}
		val, _ := delta[field].(string)
		out[eventIndex(t, event)] += val
	}
	return out
}

func stopReason(t *testing.T, events []sseEvent) string {
	t.Helper()
	delta := findEvent(t, events, "message_delta").data["delta"].(map[string]any)
	reason, _ := delta["stop_reason"].(string)
	return reason
}

func findEvent(t *testing.T, events []sseEvent, name string) sseEvent {
	t.Helper()
	for _, ev := range events {
		if ev.name == name {
			return ev
		}
	}
	t.Fatalf("event %q not found", name)
	return sseEvent{}
}

func hasEvent(events []sseEvent, name string) bool {
	return slices.ContainsFunc(events, func(ev sseEvent) bool { return ev.name == name })
}

func eventIndex(t *testing.T, event sseEvent) int {
	t.Helper()
	value, ok := event.data["index"]
	if !ok {
		t.Fatalf("%s missing index: %#v", event.name, event.data)
	}
	switch n := value.(type) {
	case float64:
		return int(n)
	case json.Number:
		i, err := n.Int64()
		if err != nil {
			t.Fatalf("index is not an integer: %v", err)
		}
		return int(i)
	default:
		t.Fatalf("index has type %T: %#v", value, value)
		return 0
	}
}

// prepareAndTranslate does what the proxy does for a server without /v1/messages.
func prepareAndTranslate(raw []byte) ([]byte, error) {
	_, body, err := Prepare(raw)
	if err != nil {
		return nil, err
	}
	return TranslateRequest(body)
}

func TestTranslateStreamMultilineSSEAndNoBlankLineFallback(t *testing.T) {
	stream := "" +
		": keepalive\r\n" +
		"data: {\r\n" +
		"data:   \"choices\": [{\"delta\": {\"content\": \"hello \"}}]\r\n" +
		"data: }\r\n" +
		"\r\n" +
		"data:{\"choices\":[{\"delta\":{\"content\":\"world\"},\"finish_reason\":\"stop\"}]}\n" +
		"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":5}}\n" +
		"data: [DONE]"

	var out bytes.Buffer
	usage, err := TranslateStream(strings.NewReader(stream), &out, "claude")
	if err != nil {
		t.Fatalf("TranslateStream() error = %v\n%s", err, out.String())
	}
	events := parseSSEEvents(t, out.String())
	assertStrictSequentialBlocks(t, events)
	if got := textByIndex(t, events)[0]; got != "hello world" {
		t.Fatalf("text = %q, want %q", got, "hello world")
	}
	if !usage.HasUsage || usage.PromptTokens != 12 || usage.CompletionTokens != 5 {
		t.Fatalf("usage = %+v", usage)
	}
}

func TestTranslateResponseRejectsErrorBodyAndEmptyChoices(t *testing.T) {
	for _, tc := range []struct {
		name    string
		body    string
		wantSub string
	}{
		{"object error", `{"error":{"message":"backend OOM"}}`, "backend OOM"},
		{"string error", `{"error":"model unloaded"}`, "model unloaded"},
		{"error without message", `{"error":{"code":500}}`, "error"},
		{"empty choices", `{"id":"c1","choices":[]}`, "choices"},
		{"missing choices", `{"id":"c1"}`, "choices"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, _, err := TranslateResponse([]byte(tc.body), "claude")
			var ae *Error
			if !errors.As(err, &ae) || ae.HTTPStatus() != 502 || ae.Type != "api_error" || !strings.Contains(ae.Error(), tc.wantSub) {
				t.Fatalf("err = %T %v, want 502 api_error mentioning %q", err, err, tc.wantSub)
			}
		})
	}
	for _, okBody := range []string{
		`{"error":null,"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}`,
		`{"error":false,"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}`,
	} {
		if _, _, err := TranslateResponse([]byte(okBody), "claude"); err != nil {
			t.Fatalf("TranslateResponse(%s) error = %v", okBody, err)
		}
	}
}

func TestTranslateStreamHoldsTextAndThinkingDuringOpenToolCall(t *testing.T) {
	t.Run("text and thinking between tool argument chunks stay intact after tool completes", func(t *testing.T) {
		input := strings.Join([]string{
			`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"write","arguments":"{\"path\":"}}]}}]}`,
			`data: {"choices":[{"delta":{"content":"saving "}}]}`,
			`data: {"choices":[{"delta":{"content":"file"}}]}`,
			`data: {"choices":[{"delta":{"reasoning_content":"double check path"}}]}`,
			`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"a.go\"}"}}]},"finish_reason":"tool_calls"}]}`,
			`data: [DONE]`,
			``,
		}, "\n\n")
		var out bytes.Buffer
		if _, err := TranslateStream(strings.NewReader(input), &out, "claude"); err != nil {
			t.Fatalf("TranslateStream() error = %v\n%s", err, out.String())
		}
		events := parseSSEEvents(t, out.String())
		assertStrictSequentialBlocks(t, events)
		assertEventIndexes(t, events, "content_block_start", []int{0, 1, 2})
		assertEventIndexes(t, events, "content_block_stop", []int{0, 1, 2})
		if got := partialJSONByIndex(t, events)[0]; got != `{"path":"a.go"}` {
			t.Fatalf("tool arguments = %q, want %q", got, `{"path":"a.go"}`)
		}
		if got := textByIndex(t, events)[1]; got != "saving file" {
			t.Fatalf("held text = %q, want %q", got, "saving file")
		}
		var thinking string
		for _, ev := range events {
			if ev.name == "content_block_delta" && eventIndex(t, ev) == 2 {
				thinking += ev.data["delta"].(map[string]any)["thinking"].(string)
			}
		}
		if thinking != "double check path" {
			t.Fatalf("held thinking = %q, want %q", thinking, "double check path")
		}
	})

	t.Run("interleaved text during parallel held tool calls", func(t *testing.T) {
		input := strings.Join([]string{
			`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c0","type":"function","function":{"name":"first","arguments":"{\"a\":"}}]}}]}`,
			`data: {"choices":[{"delta":{"tool_calls":[{"index":1,"id":"c1","type":"function","function":{"name":"second","arguments":"{\"b\":"}}]}}]}`,
			`data: {"choices":[{"delta":{"content":"between calls"}}]}`,
			`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"1}"}}]}}]}`,
			`data: {"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"arguments":"2}"}}]},"finish_reason":"tool_calls"}]}`,
			`data: [DONE]`,
			``,
		}, "\n\n")
		var out bytes.Buffer
		if _, err := TranslateStream(strings.NewReader(input), &out, "claude"); err != nil {
			t.Fatalf("TranslateStream() error = %v\n%s", err, out.String())
		}
		events := parseSSEEvents(t, out.String())
		assertStrictSequentialBlocks(t, events)
		partials := partialJSONByIndex(t, events)
		if partials[0] != `{"a":1}` || partials[1] != `{"b":2}` {
			t.Fatalf("partials = %#v, want complete args for both calls", partials)
		}
		if got := textByIndex(t, events)[2]; got != "between calls" {
			t.Fatalf("text[2] = %q, want %q", got, "between calls")
		}
	})

	t.Run("held content buffer is bounded", func(t *testing.T) {
		var b strings.Builder
		b.WriteString(`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c0","function":{"name":"f","arguments":"{"}}]}}]}` + "\n\n")
		pad := strings.Repeat("x", 512*1024)
		for range 18 {
			fmt.Fprintf(&b, "data: {\"choices\":[{\"delta\":{\"content\":%q}}]}\n\n", pad)
		}
		b.WriteString("data: [DONE]\n\n")
		var out bytes.Buffer
		_, err := TranslateStream(strings.NewReader(b.String()), &out, "claude")
		if !errors.Is(err, errHeldContentLimit) {
			t.Fatalf("err = %v, want errHeldContentLimit", err)
		}
		events := parseSSEEvents(t, out.String())
		if hasEvent(events, "message_stop") || !hasEvent(events, "error") {
			t.Fatalf("expected error event and no message_stop:\n%s", out.String())
		}
	})
}

func TestRefusalForwardedAsOrdinaryText(t *testing.T) {
	t.Run("non-streaming message refusal", func(t *testing.T) {
		raw := []byte(`{"model":"m","choices":[{"message":{"role":"assistant","content":null,"refusal":"I cannot assist with that."},"finish_reason":"stop"}]}`)
		got, _, err := TranslateResponse(raw, "claude")
		if err != nil {
			t.Fatalf("TranslateResponse() error = %v", err)
		}
		var out struct {
			Content []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
		}
		if err := json.Unmarshal(got, &out); err != nil {
			t.Fatalf("unmarshal: %v", err)
		}
		if len(out.Content) != 1 || out.Content[0].Type != "text" || out.Content[0].Text != "I cannot assist with that." {
			t.Fatalf("content = %+v", out.Content)
		}
	})

	t.Run("streaming delta refusal emits ordinary text deltas", func(t *testing.T) {
		input := strings.Join([]string{
			`data: {"choices":[{"delta":{"role":"assistant","content":null,"refusal":"I cannot "}}]}`,
			`data: {"choices":[{"delta":{"refusal":"help with that."},"finish_reason":"stop"}]}`,
			`data: [DONE]`,
			``,
		}, "\n\n")
		var out bytes.Buffer
		if _, err := TranslateStream(strings.NewReader(input), &out, "claude"); err != nil {
			t.Fatalf("TranslateStream() error = %v\n%s", err, out.String())
		}
		events := parseSSEEvents(t, out.String())
		assertStrictSequentialBlocks(t, events)
		for _, ev := range events {
			if strings.Contains(ev.name, "refusal") {
				t.Fatalf("unexpected refusal event: %q", ev.name)
			}
		}
		if got := textByIndex(t, events)[0]; got != "I cannot help with that." {
			t.Fatalf("text = %q, want %q", got, "I cannot help with that.")
		}
	})
}

func TestTranslateStreamOversizedEventFailsInsteadOfSkipping(t *testing.T) {
	stream := "" +
		`data: {"choices":[{"delta":{"content":"before"}}]}` + "\n\n" +
		`data: {"choices":[{"delta":{"content":"` + strings.Repeat("x", maxStreamLineBytes+16) + `"}}]}` + "\n\n" +
		`data: {"choices":[{"delta":{"content":"after"},"finish_reason":"stop"}]}` + "\n\n" +
		"data: [DONE]\n\n"

	var out bytes.Buffer
	_, err := TranslateStream(strings.NewReader(stream), &out, "claude")
	if !errors.Is(err, sse.ErrEventTooLarge) {
		t.Fatalf("TranslateStream err = %v, want sse.ErrEventTooLarge", err)
	}
	events := parseSSEEvents(t, out.String())
	assertStrictSequentialBlocks(t, events)
	if hasEvent(events, "message_stop") {
		t.Fatalf("oversized event stream must not emit message_stop:\n%s", out.String())
	}
	if strings.Contains(out.String(), `"after"`) {
		t.Fatalf("events after oversized frame leaked into output:\n%s", out.String())
	}
	last := events[len(events)-1]
	errObj, _ := last.data["error"].(map[string]any)
	msg, _ := errObj["message"].(string)
	if last.name != "error" || !strings.Contains(msg, "the local server sent an event larger than") {
		t.Fatalf("last event = %+v", last)
	}
}

func TestTranslateRequestToolStrict(t *testing.T) {
	raw := []byte(`{
		"model":"qwen3","max_tokens":64,
		"tools":[
			{"name":"strict_on","input_schema":{"type":"object"},"strict":true},
			{"name":"strict_off","input_schema":{"type":"object"},"strict":false},
			{"name":"strict_absent","input_schema":{"type":"object"}}
		],
		"messages":[{"role":"user","content":"hi"}]
	}`)
	got, err := prepareAndTranslate(raw)
	if err != nil {
		t.Fatalf("prepareAndTranslate() error = %v", err)
	}
	var payload struct {
		Tools []struct {
			Function map[string]any `json:"function"`
		} `json:"tools"`
	}
	if err := json.Unmarshal(got, &payload); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if len(payload.Tools) != 3 {
		t.Fatalf("tools = %#v", payload.Tools)
	}
	if payload.Tools[0].Function["strict"] != true {
		t.Fatalf("strict_on = %#v, want strict:true", payload.Tools[0].Function)
	}
	for _, i := range []int{1, 2} {
		if _, ok := payload.Tools[i].Function["strict"]; ok {
			t.Fatalf("tools[%d] = %#v, want strict omitted", i, payload.Tools[i].Function)
		}
	}
}

func TestTranslateStreamLateToolIDKeepsOneCall(t *testing.T) {
	t.Parallel()

	in := `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"type":"function","function":{"name":"first","arguments":""}}]}}]}

data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c0","function":{"arguments":"{\"x\":1}"}}]}}]}

data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"second","arguments":"{}"}}]}}]}

data: {"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"name":"third","arguments":""}}]}}]}

data: {"choices":[{"delta":{"tool_calls":[{"index":1,"id":"c3","function":{"name":"fourth","arguments":"{}"}}]}}]}

data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}

data: [DONE]

`
	var out bytes.Buffer
	if _, err := TranslateStream(strings.NewReader(in), &out, "m"); err != nil {
		t.Fatal(err)
	}
	if got := strings.Count(out.String(), `"type":"tool_use"`); got != 4 || !strings.Contains(out.String(), `"name":"second"`) || !strings.Contains(out.String(), `"name":"fourth"`) || strings.Contains(out.String(), `"name":""`) {
		t.Fatalf("tool calls = %d, want four:\n%s", got, out.String())
	}
}

func TestTranslateStreamNamedCallsStayApartAndInOrder(t *testing.T) {
	t.Parallel()

	for name, tc := range map[string]struct {
		deltas []string
		want   []string
	}{
		"id alone between two names": {[]string{
			`{"index":0,"function":{"name":"first","arguments":""}}`,
			`{"index":0,"id":"c1","function":{"name":"","arguments":""}}`,
			`{"index":0,"id":"c1","function":{"name":"second","arguments":"{\"x\":1}"}}`,
		}, []string{"first", `second{"x":1}`}},
		"replaced call with another one waiting": {[]string{
			`{"index":0,"function":{"name":"first","arguments":""}}`,
			`{"index":1,"id":"cx","function":{"name":"middle","arguments":"{}"}}`,
			`{"index":0,"id":"c1","function":{"name":"second","arguments":"{\"x\":"}}`,
			`text`,
			`{"index":0,"function":{"arguments":"1}"}}`,
		}, []string{"first", "middle{}", `second{"x":1}`, "text"}},
		"ID used twice while another call is open": {[]string{
			`{"index":0,"id":"c0","function":{"name":"lead","arguments":"{}"}}`,
			`{"index":1,"function":{"name":"first","arguments":""}}`,
			`{"index":1,"id":"c1","function":{"name":"","arguments":""}}`,
			`{"index":1,"id":"c1","function":{"name":"second","arguments":"{}"}}`,
			`text`,
		}, []string{"lead{}", "first", "second{}", "text"}},
		"text between complete calls": {[]string{
			`{"index":0,"id":"c0","function":{"name":"first","arguments":"{}"}}`,
			`{"index":1,"id":"cx","function":{"name":"middle","arguments":"{}"}}`,
			`text`,
			`{"index":0,"id":"c1","function":{"name":"second","arguments":"{}"}}`,
		}, []string{"first{}", "middle{}", "text", "second{}"}},
		"text before the arguments end": {[]string{
			`{"index":0,"id":"c0","function":{"name":"first","arguments":"{\"x\":"}}`,
			`text`,
			`{"index":0,"function":{"arguments":"1}"}}`,
			`{"index":1,"id":"c1","function":{"name":"second","arguments":"{}"}}`,
		}, []string{`first{"x":1}`, "text", "second{}"}},
		"text before and after a call that waits": {[]string{
			`{"index":0,"id":"c0","function":{"name":"first","arguments":"{"}}`,
			`text`,
			`{"index":1,"id":"c1","function":{"name":"second","arguments":"{}"}}`,
			`text`,
			`{"index":0,"function":{"arguments":"}"}}`,
		}, []string{"first{}", "text", "second{}", "text"}},
		"name after the arguments of a call that waits": {[]string{
			`{"index":0,"id":"c0","function":{"name":"lead","arguments":"{"}}`,
			`{"index":1,"id":"c1","function":{"arguments":"{}"}}`,
			`{"index":0,"function":{"arguments":"}"}}`,
			`text`,
			`{"index":1,"id":"c1","function":{"name":"second","arguments":""}}`,
		}, []string{"lead{}", "second{}", "text"}},
		"name after the arguments": {[]string{
			`{"index":0,"id":"c0","function":{"name":"lead","arguments":"{}"}}`,
			`{"index":1,"id":"c1","function":{"arguments":"{}"}}`,
			`text`,
			`{"index":1,"id":"c1","function":{"name":"second","arguments":""}}`,
		}, []string{"lead{}", "second{}", "text"}},
		"same call again after it waited": {[]string{
			`{"index":0,"function":{"name":"lead","arguments":"{"}}`,
			`{"index":1,"function":{"name":"read","arguments":"{\"x\":1}"}}`,
			`{"index":0,"function":{"arguments":"}"}}`,
			`text`,
			`{"index":1,"function":{"name":"read","arguments":"{\"x\":2}"}}`,
		}, []string{"lead{}", `read{"x":1}`, "text", `read{"x":2}`}},
		"text after a replaced call without arguments": {[]string{
			`{"index":0,"id":"c0","function":{"name":"lead","arguments":"{}"}}`,
			`{"index":1,"function":{"name":"first","arguments":""}}`,
			`{"index":1,"function":{"name":"second","arguments":"{}"}}`,
			`text`,
			`{"index":2,"id":"c3","function":{"name":"third","arguments":"{}"}}`,
		}, []string{"lead{}", "first", "second{}", "text", "third{}"}},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			var in, out strings.Builder
			for _, delta := range tc.deltas {
				if delta == "text" {
					in.WriteString(`data: {"choices":[{"delta":{"content":"text"}}]}` + "\n\n")
				} else {
					in.WriteString(`data: {"choices":[{"delta":{"tool_calls":[` + delta + `]}}]}` + "\n\n")
				}
			}
			in.WriteString(`data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}` + "\n\ndata: [DONE]\n\n")
			if _, err := TranslateStream(strings.NewReader(in.String()), &out, "m"); err != nil {
				t.Fatal(err)
			}
			var got []string
			ids := map[string]bool{}
			for line := range strings.Lines(out.String()) {
				var event struct {
					Type  string `json:"type"`
					Block struct {
						ID   string `json:"id"`
						Name string `json:"name"`
					} `json:"content_block"`
					Delta struct {
						Args string `json:"partial_json"`
						Text string `json:"text"`
					} `json:"delta"`
				}
				data, ok := strings.CutPrefix(line, "data: ")
				if !ok || json.Unmarshal([]byte(data), &event) != nil {
					continue
				}
				switch event.Type {
				case "content_block_start":
					got = append(got, event.Block.Name)
					if id := event.Block.ID; id != "" && ids[id] {
						t.Errorf("two calls have the ID %s", id)
					}
					ids[event.Block.ID] = true
				case "content_block_delta":
					got[len(got)-1] += event.Delta.Args + event.Delta.Text
				}
			}
			if !slices.Equal(got, tc.want) {
				t.Fatalf("blocks = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestTranslateStreamSendsTextOnceTheCallsAreComplete(t *testing.T) {
	t.Parallel()

	for name, calls := range map[string][]string{
		"two calls": {
			`{"index":0,"id":"c0","function":{"name":"first","arguments":"{}"}}`,
			`{"index":1,"id":"c1","function":{"name":"second","arguments":"{}"}}`,
		},
		"a call that waits is replaced": {
			`{"index":0,"id":"c0","function":{"name":"lead","arguments":"{"}}`,
			`{"index":1,"function":{"name":"first","arguments":""}}`,
			`{"index":1,"function":{"name":"second","arguments":"{}"}}`,
			`{"index":0,"function":{"arguments":"}"}}`,
		},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			var first, out strings.Builder
			for _, call := range calls {
				first.WriteString(`data: {"choices":[{"delta":{"tool_calls":[` + call + `]}}]}` + "\n\n")
			}
			first.WriteString(`data: {"choices":[{"delta":{"content":"hello"}}]}` + "\n\n")
			var beforeTheEnd string
			reads := 0
			in := funcReader(func(p []byte) (int, error) {
				switch reads++; reads {
				case 1:
					return copy(p, first.String()), nil
				case 2:
					beforeTheEnd = out.String()
					return copy(p, "data: [DONE]\n\n"), nil
				}
				return 0, io.EOF
			})
			if _, err := TranslateStream(in, &out, "m"); err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(beforeTheEnd, "hello") {
				t.Fatalf("the text waited for the end of the stream:\n%s", beforeTheEnd)
			}
		})
	}
}

func TestTranslateStreamLimitsTheCallsThatWait(t *testing.T) {
	t.Parallel()

	var in, out strings.Builder
	in.WriteString(`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c0","function":{"name":"lead","arguments":"{"}}]}}]}` + "\n\n")
	for i := range maxHeldToolCalls + 1 {
		fmt.Fprintf(&in, `data: {"choices":[{"delta":{"tool_calls":[{"index":%d,"id":"d%d","function":{"name":"next","arguments":"{}"}}]}}]}`+"\n\n", i+1, i)
	}
	in.WriteString("data: [DONE]\n\n")
	if _, err := TranslateStream(strings.NewReader(in.String()), &out, "m"); !errors.Is(err, errToolArgsLimit) {
		t.Fatalf("err = %v, want %v", err, errToolArgsLimit)
	}
}

func TestTranslateStreamLimitsArguments(t *testing.T) {
	t.Parallel()

	const chunk = maxToolArgsBytes / 16
	for name, tc := range map[string]struct {
		lead, leadEnd string // the first call; the others wait until it is complete
		chunks        []int  // the size of each other call
		wantErr       error
	}{
		"one call after another":                 {"{}", "", []int{16, 16}, nil},
		"one call that is too large":             {"{}", "", []int{17}, errToolArgsLimit},
		"calls that wait and fit":                {"{", "}", []int{8, 8}, nil},
		"calls that wait are too large together": {"{", "}", []int{8, 9}, errToolArgsLimit},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			var in strings.Builder
			send := func(index int, name, args string) {
				raw, _ := json.Marshal(map[string]any{"index": index, "function": map[string]string{"name": name, "arguments": args}})
				fmt.Fprintf(&in, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[%s]}}]}\n\n", raw)
			}
			send(0, "lead", tc.lead)
			for i, chunks := range tc.chunks {
				send(i+1, "write", "")
				args := `["` + strings.Repeat("x", chunks*chunk-4) + `"]`
				for part := range slices.Chunk([]byte(args), chunk) {
					send(i+1, "", string(part))
				}
			}
			send(0, "", tc.leadEnd)
			in.WriteString("data: [DONE]\n\n")
			if _, err := TranslateStream(strings.NewReader(in.String()), io.Discard, "m"); !errors.Is(err, tc.wantErr) {
				t.Fatalf("err = %v, want %v", err, tc.wantErr)
			}
		})
	}
}
