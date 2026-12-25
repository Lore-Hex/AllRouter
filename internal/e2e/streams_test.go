package e2e

import (
	"cmp"
	"encoding/json"
	"fmt"
	"io"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/Lore-Hex/AllRouter/internal/anthropic"
	"github.com/Lore-Hex/AllRouter/internal/responses"
)

// TestStreamsKeepEverythingInOrder sends made-up chat streams through both
// translators: text and tool calls whose arguments arrive mixed, with late or
// missing IDs, late names and reused indexes. No text, name or argument may get
// lost, change its call or its place.
func TestStreamsKeepEverythingInOrder(t *testing.T) {
	t.Parallel()

	for seed := range uint64(1000) {
		stream, began, named := randomStream(rand.New(rand.NewPCG(seed, 1)))
		// Anthropic blocks are in the order in which the server began them.
		// Responses items start when a call has its name, and no arguments are {}.
		for api, tc := range map[string]struct {
			translate func(io.Reader, io.Writer) error
			read      func(*testing.T, string) (items, ids []string)
			want      []string
		}{
			"messages": {func(r io.Reader, w io.Writer) error {
				_, err := anthropic.TranslateStream(r, w, "m")
				return err
			}, readMessagesStream, began},
			"responses": {func(r io.Reader, w io.Writer) error {
				return responses.TranslateStream(r, w, "m", nil)
			}, readResponsesStream, named},
		} {
			var out strings.Builder
			if err := tc.translate(strings.NewReader(stream), &out); err != nil {
				t.Fatalf("%s, seed %d: %v", api, seed, err)
			}
			got, ids := tc.read(t, out.String())
			if !slices.Equal(got, tc.want) {
				t.Fatalf("%s, seed %d:\n got %q\nwant %q\n%s", api, seed, got, tc.want, stream)
			}
			slices.Sort(ids)
			if slices.Contains(ids, "") || len(slices.Compact(slices.Clone(ids))) != len(ids) {
				t.Fatalf("%s, seed %d: an ID is empty or used twice: %q", api, seed, ids)
			}
		}
	}
}

type madeUpCall struct {
	index          int
	id, name, args string
	parts          []map[string]any // deltas that are still to send
	named          bool
}

func randomStream(r *rand.Rand) (stream string, began, named []string) {
	var b strings.Builder
	send := func(delta map[string]any) {
		raw, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"delta": delta}}})
		fmt.Fprintf(&b, "data: %s\n\n", raw)
	}
	addText := func(items []string, text string) []string {
		if n := len(items); n > 0 && strings.HasPrefix(items[n-1], "text ") {
			items[n-1] += text
			return items
		}
		return append(items, "text "+text)
	}
	ids, lateIDs, lateNames, reuse := r.IntN(3) > 0, r.IntN(3) == 0, r.IntN(3) == 0, r.IntN(2) == 0
	noIndex := r.IntN(5) == 0 // then the calls come one after another
	if noIndex {
		lateNames, reuse = false, true
	}
	last := map[int]*madeUpCall{} // by index
	var live []*madeUpCall
	for left := r.IntN(6); left > 0 || len(live) > 0; {
		if r.IntN(4) == 0 {
			text := fmt.Sprintf("t%d.", b.Len())
			send(map[string]any{"content": text})
			began, named = addText(began, text), addText(named, text)
		}
		var call *madeUpCall
		if left > 0 && (len(live) == 0 || !noIndex && r.IntN(3) == 0) {
			call = &madeUpCall{index: len(last), name: []string{"read", "write"}[r.IntN(2)]}
			call.args = []string{``, `{}`, `{"a":"}{\""}`, `[{"x":"\\"}]`, `{"n":[1,{"b":"c d"}]}`}[r.IntN(5)]
			if ids {
				call.id = fmt.Sprintf("c%d", left)
			}
			if done := last[r.IntN(len(last)+1)]; reuse && done != nil && len(done.parts) == 0 &&
				(done.args != "" || done.name != call.name) {
				call.index = done.index
			}
			if noIndex && call.index > 0 {
				continue // it would look like more of the last call
			}
			call.split(r, lateIDs, lateNames && last[call.index] == nil)
			last[call.index] = call
			live = append(live, call)
			left--
			began = append(began, "call "+call.name+call.args)
		} else if len(live) > 0 {
			call = live[r.IntN(len(live))]
		} else {
			continue
		}
		part := call.parts[0]
		call.parts = call.parts[1:]
		if noIndex {
			delete(part, "index")
		}
		send(map[string]any{"tool_calls": []any{part}})
		if _, ok := part["function"].(map[string]any)["name"]; ok && !call.named {
			call.named = true
			named = append(named, "call "+call.name+cmp.Or(call.args, "{}"))
		}
		live = slices.DeleteFunc(live, func(c *madeUpCall) bool { return len(c.parts) == 0 })
	}
	b.WriteString("data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n")
	return b.String(), began, named
}

// split cuts a call into deltas.
func (c *madeUpCall) split(r *rand.Rand, lateID, lateName bool) {
	for rest := c.args; len(c.parts) == 0 || rest != ""; {
		n := r.IntN(len(rest) + 1)
		c.parts = append(c.parts, map[string]any{"index": c.index, "function": map[string]any{"arguments": rest[:n]}})
		rest = rest[n:]
	}
	if lateID || lateName {
		c.parts = append(c.parts, map[string]any{"index": c.index, "function": map[string]any{"arguments": ""}})
	}
	nameAt := 0
	if lateName {
		nameAt = r.IntN(len(c.parts))
	}
	c.parts[nameAt]["function"].(map[string]any)["name"] = c.name
	if c.id != "" {
		first := 0
		if lateID {
			first = r.IntN(len(c.parts))
		}
		sent := ""
		for i, part := range c.parts {
			function := part["function"].(map[string]any)
			if i == first || i > first && r.IntN(2) == 0 {
				part["id"] = c.id
				// Some servers repeat the name. After complete arguments and
				// without a known ID that would begin another call.
				if i > nameAt && r.IntN(3) == 0 && (i > first || sent != c.args || sent == "") {
					function["name"] = c.name
				}
			}
			sent += function["arguments"].(string)
		}
	}
}

func eachEvent(t *testing.T, stream string, event any, do func()) {
	t.Helper()
	for line := range strings.Lines(stream) {
		if data, ok := strings.CutPrefix(line, "data: "); ok && data != "[DONE]\n" {
			if err := json.Unmarshal([]byte(data), event); err != nil {
				t.Fatalf("%v: %s", err, data)
			}
			do()
		}
	}
}

func readMessagesStream(t *testing.T, stream string) (items, ids []string) {
	type messagesEvent struct {
		Type  string `json:"type"`
		Index int    `json:"index"`
		Block struct {
			Type string `json:"type"`
			ID   string `json:"id"`
			Name string `json:"name"`
		} `json:"content_block"`
		Delta struct {
			Args string `json:"partial_json"`
			Text string `json:"text"`
		} `json:"delta"`
	}
	var raw json.RawMessage
	open := -1
	eachEvent(t, stream, &raw, func() {
		var event messagesEvent
		if err := json.Unmarshal(raw, &event); err != nil {
			t.Fatal(err)
		}
		switch event.Type {
		case "content_block_start":
			if open != -1 || event.Index != len(items) {
				t.Fatalf("a block starts inside another one or has a wrong index: %s", stream)
			}
			open = event.Index
			if event.Block.Type == "tool_use" {
				items = append(items, "call "+event.Block.Name)
				ids = append(ids, event.Block.ID)
			} else {
				items = append(items, "text ")
			}
		case "content_block_delta", "content_block_stop":
			if open != event.Index {
				t.Fatalf("an event belongs to a block that is not open: %s", stream)
			}
			items[open] += event.Delta.Args + event.Delta.Text
			if event.Type == "content_block_stop" {
				open = -1
			}
		}
	})
	return items, ids
}

func readResponsesStream(t *testing.T, stream string) (items, ids []string) {
	var event struct {
		Type     string `json:"type"`
		Response struct {
			Output []struct {
				Type    string `json:"type"`
				CallID  string `json:"call_id"`
				Name    string `json:"name"`
				Args    string `json:"arguments"`
				Content []struct {
					Text string `json:"text"`
				} `json:"content"`
			} `json:"output"`
		} `json:"response"`
	}
	eachEvent(t, stream, &event, func() {
		if event.Type != "response.completed" {
			return
		}
		for _, item := range event.Response.Output {
			if item.Type == "function_call" {
				items = append(items, "call "+item.Name+item.Args)
				ids = append(ids, item.CallID)
			} else if len(item.Content) > 0 && item.Content[0].Text != "" {
				items = append(items, "text "+item.Content[0].Text)
			}
		}
	})
	return items, ids
}
