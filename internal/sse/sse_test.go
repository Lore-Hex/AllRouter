package sse

import (
	"bytes"
	"errors"
	"io"
	"reflect"
	"strings"
	"testing"
)

func decodeAll(t *testing.T, input string, chunkSize, maxBytes int) []string {
	t.Helper()
	d := Decoder{MaxBytes: maxBytes}
	var events []string
	onEvent := func(data []byte) bool {
		events = append(events, string(data))
		return true
	}
	raw := []byte(input)
	if chunkSize <= 0 {
		d.Feed(raw, onEvent)
	} else {
		for len(raw) > 0 {
			n := min(chunkSize, len(raw))
			d.Feed(raw[:n], onEvent)
			raw = raw[n:]
		}
	}
	d.Finish(onEvent)
	return events
}

func TestDecoderFormatsAndChunkSplits(t *testing.T) {
	t.Parallel()

	stream := "" +
		": keepalive comment\n" +
		"event: custom\r\n" +
		"id: 42\r\n" +
		"retry: 1000\n" +
		"data: {\n" +
		"data:   \"text\": \"multi-line\",\r\n" +
		"data:\"n\": 1\r\n" +
		"data: }\r\n" +
		"\r\n" +
		"data:{\"nospace\":true}\n\n" +
		"data: {\"a\":1}\n" +
		"data: {\"b\":2}\n" +
		"data: [DONE]\n\n" +
		"data: {\"last\":true}"

	want := []string{
		"{\n  \"text\": \"multi-line\",\n\"n\": 1\n}",
		`{"nospace":true}`,
		`{"a":1}`,
		`{"b":2}`,
		`[DONE]`,
		`{"last":true}`,
	}

	for _, chunkSize := range []int{0, 1, 2, 3, 5, 7, 13, 64} {
		got := decodeAll(t, stream, chunkSize, 0)
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("chunkSize=%d:\ngot:  %q\nwant: %q", chunkSize, got, want)
		}
	}
}

func TestDecoderDropsOversizedEventsWithoutRetainingMemory(t *testing.T) {
	t.Parallel()

	t.Run("exact limit accepted, limit+1 dropped", func(t *testing.T) {
		t.Parallel()
		exact := `"` + strings.Repeat("a", 30) + `"` // 32 bytes
		over := `"` + strings.Repeat("b", 31) + `"`  // 33 bytes
		stream := "data: " + exact + "\n\ndata: " + over + "\n\ndata: {\"ok\":1}\n\n"
		for _, chunk := range []int{0, 1, 5} {
			got := decodeAll(t, stream, chunk, 32)
			want := []string{exact, `{"ok":1}`}
			if !reflect.DeepEqual(got, want) {
				t.Fatalf("chunk=%d got=%q want=%q", chunk, got, want)
			}
		}
	})

	t.Run("oversized multi-line event dropped without retaining buffer", func(t *testing.T) {
		t.Parallel()
		big := strings.Repeat("x", 200)
		stream := "data: " + big + "\r\ndata: " + big + "\r\n\r\ndata: {\"after\":true}\r\n\r\n"
		for _, chunk := range []int{0, 1, 7, 64} {
			d := Decoder{MaxBytes: 128}
			var got []string
			raw := []byte(stream)
			if chunk == 0 {
				d.Feed(raw, func(b []byte) bool { got = append(got, string(b)); return true })
			} else {
				for len(raw) > 0 {
					n := min(chunk, len(raw))
					d.Feed(raw[:n], func(b []byte) bool { got = append(got, string(b)); return true })
					raw = raw[n:]
				}
			}
			d.Finish(func(b []byte) bool { got = append(got, string(b)); return true })
			if !reflect.DeepEqual(got, []string{`{"after":true}`}) {
				t.Fatalf("chunk=%d got=%q", chunk, got)
			}
			if d.BufferCap() > maxRetainedBufBytes {
				t.Fatalf("chunk=%d BufferCap=%d", chunk, d.BufferCap())
			}
		}
	})

	t.Run("large valid event releases buffer after completion", func(t *testing.T) {
		t.Parallel()
		payload := `{"text":"` + strings.Repeat("z", 128<<10) + `"}`
		stream := "data: " + payload + "\n\n"
		d := Decoder{MaxBytes: 1 << 20}
		var got string
		// Feed in 16 KiB chunks so the decoder must buffer across chunks.
		for raw := []byte(stream); len(raw) > 0; {
			n := min(16<<10, len(raw))
			d.Feed(raw[:n], func(b []byte) bool { got = string(b); return true })
			raw = raw[n:]
		}
		if got != payload {
			t.Fatalf("len(got)=%d want %d", len(got), len(payload))
		}
		if d.BufferCap() > maxRetainedBufBytes {
			t.Fatalf("BufferCap=%d after large event, want <= %d", d.BufferCap(), maxRetainedBufBytes)
		}
	})

	t.Run("huge comment or non-data field does not drop event", func(t *testing.T) {
		t.Parallel()
		stream := ": " + strings.Repeat("c", 500) + "\nevent: " + strings.Repeat("e", 500) + "\ndata: {\"ok\":true}\n\n"
		for _, chunk := range []int{0, 1, 11} {
			got := decodeAll(t, stream, chunk, 64)
			if !reflect.DeepEqual(got, []string{`{"ok":true}`}) {
				t.Fatalf("chunk=%d got=%q", chunk, got)
			}
		}
	})
}

func TestDecoderStopAndRead(t *testing.T) {
	t.Parallel()

	t.Run("stops early on false callback including no-blank-line batch", func(t *testing.T) {
		t.Parallel()
		stream := "data: {\"a\":1}\ndata: [DONE]\ndata: {\"b\":2}\n\n"
		var got []string
		d := Decoder{}
		if d.Feed([]byte(stream), func(b []byte) bool {
			got = append(got, string(b))
			return string(b) != "[DONE]"
		}) {
			t.Fatal("Feed returned true after callback stopped")
		}
		if !reflect.DeepEqual(got, []string{`{"a":1}`, `[DONE]`}) {
			t.Fatalf("got = %q", got)
		}
	})

	t.Run("Read returns reader error after delivering earlier events", func(t *testing.T) {
		t.Parallel()
		wantErr := errors.New("reset by peer")
		sent := false
		r := readerFunc(func(p []byte) (int, error) {
			if !sent {
				sent = true
				return copy(p, "data: {\"first\":1}\n\n"), nil
			}
			return 0, wantErr
		})
		var got []string
		var d Decoder
		err := d.Read(r, func(b []byte) bool {
			got = append(got, string(b))
			return true
		})
		if !errors.Is(err, wantErr) {
			t.Fatalf("err = %v, want %v", err, wantErr)
		}
		if !reflect.DeepEqual(got, []string{`{"first":1}`}) {
			t.Fatalf("got = %q", got)
		}
	})
}

func TestDecoderFastPathZeroAllocs(t *testing.T) {
	chunk := bytes.Repeat([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n"), 100)
	var d Decoder
	allocs := testing.AllocsPerRun(50, func() {
		count := 0
		d.Feed(chunk, func(b []byte) bool {
			count += len(b)
			return true
		})
		if count == 0 {
			t.Fatal("expected events")
		}
	})
	if allocs != 0 {
		t.Fatalf("allocs = %.1f, want 0", allocs)
	}
}

type readerFunc func([]byte) (int, error)

func (f readerFunc) Read(p []byte) (int, error) { return f(p) }
func (f readerFunc) Close() error               { return nil }

var _ io.Reader = readerFunc(nil)

func TestDecoderFailOnOversized(t *testing.T) {
	t.Parallel()

	t.Run("stops at oversized single-line and multi-line events across chunk splits", func(t *testing.T) {
		t.Parallel()
		exact := `"` + strings.Repeat("a", 30) + `"` // 32 bytes
		over := `"` + strings.Repeat("b", 31) + `"`  // 33 bytes
		cases := []struct {
			name   string
			stream string
			want   []string
		}{
			{
				name:   "single line limit+1 followed by valid event",
				stream: "data: " + exact + "\n\ndata: " + over + "\n\ndata: {\"after\":1}\n\n",
				want:   []string{exact},
			},
			{
				name:   "single line far over limit",
				stream: "data: " + exact + "\n\ndata: " + strings.Repeat("x", 200) + "\n\ndata: {\"after\":1}\n\n",
				want:   []string{exact},
			},
			{
				name:   "multi-line event exceeding limit",
				stream: "data: " + exact + "\n\ndata: " + strings.Repeat("x", 20) + "\ndata: " + strings.Repeat("y", 20) + "\n\ndata: {\"after\":1}\n\n",
				want:   []string{exact},
			},
			{
				name:   "trailing oversized event without newline",
				stream: "data: " + exact + "\n\ndata: " + over,
				want:   []string{exact},
			},
		}
		for _, tc := range cases {
			for _, chunk := range []int{0, 1, 5, 17, 64} {
				d := Decoder{MaxBytes: 32, FailOnOversized: true}
				var got []string
				onEvent := func(b []byte) bool {
					got = append(got, string(b))
					return true
				}
				raw := []byte(tc.stream)
				ok := true
				if chunk == 0 {
					ok = d.Feed(raw, onEvent)
				} else {
					for len(raw) > 0 && ok {
						n := min(chunk, len(raw))
						ok = d.Feed(raw[:n], onEvent)
						raw = raw[n:]
					}
				}
				if ok {
					ok = d.Finish(onEvent)
				}
				if ok || !errors.Is(d.Err(), ErrEventTooLarge) {
					t.Fatalf("%s chunk=%d: ok=%v err=%v, want false / ErrEventTooLarge", tc.name, chunk, ok, d.Err())
				}
				if !reflect.DeepEqual(got, tc.want) {
					t.Fatalf("%s chunk=%d: got=%q want=%q", tc.name, chunk, got, tc.want)
				}
				if d.BufferCap() != 0 {
					t.Fatalf("%s chunk=%d: BufferCap=%d, want 0", tc.name, chunk, d.BufferCap())
				}
			}
		}
	})

	t.Run("Read returns ErrEventTooLarge and allows large comments", func(t *testing.T) {
		t.Parallel()
		okStream := ": " + strings.Repeat("c", 200) + "\nevent: " + strings.Repeat("e", 200) + "\ndata: {\"ok\":1}\n\n"
		var got []string
		d := Decoder{MaxBytes: 32, FailOnOversized: true}
		if err := d.Read(strings.NewReader(okStream), func(b []byte) bool {
			got = append(got, string(b))
			return true
		}); err != nil {
			t.Fatalf("Read(comment) err = %v", err)
		}
		if !reflect.DeepEqual(got, []string{`{"ok":1}`}) {
			t.Fatalf("got = %q", got)
		}

		badStream := "data: {\"before\":1}\n\ndata: " + strings.Repeat("z", 40) + "\n\ndata: {\"after\":2}\n\n"
		got = nil
		d = Decoder{MaxBytes: 32, FailOnOversized: true}
		err := d.Read(strings.NewReader(badStream), func(b []byte) bool {
			got = append(got, string(b))
			return true
		})
		if !errors.Is(err, ErrEventTooLarge) {
			t.Fatalf("Read(oversized) err = %v, want ErrEventTooLarge", err)
		}
		if !reflect.DeepEqual(got, []string{`{"before":1}`}) {
			t.Fatalf("got = %q, want only before", got)
		}
	})
}
