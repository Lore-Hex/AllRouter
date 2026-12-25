package responses

import (
	"encoding/json"
	"strconv"
	"strings"
	"unicode/utf8"
)

// customInputDecoder incrementally decodes the top-level "input" JSON string
// from streamed chat tool arguments. If arguments do not begin with
// {"input":", it streams nothing and Finish extracts from the finished text.
type customInputDecoder struct {
	started bool
	done    bool
	pending string
	decoded strings.Builder
}

// Write consumes raw argument bytes and returns newly decoded plain text.
func (d *customInputDecoder) Write(chunk string) string {
	if chunk == "" || d.done {
		return ""
	}
	d.pending += chunk
	if !d.started {
		end := matchInputPrefix(d.pending)
		if end <= 0 {
			d.done = end < 0
			return ""
		}
		d.pending = d.pending[end:]
		d.started = true
	}

	safe, closed := safeJSONStringPrefix(d.pending)
	if safe == 0 {
		d.done = closed
		return ""
	}
	var out string
	if err := json.Unmarshal([]byte(`"`+d.pending[:safe]+`"`), &out); err != nil {
		d.started = d.decoded.Len() > 0
		d.done = true
		return ""
	}
	d.decoded.WriteString(out)
	d.pending = d.pending[safe:]
	d.done = closed
	return out
}

// Finish flushes any buffered trailing value bytes, or falls back to parsing
// the finished arguments when streaming did not match the leading prefix.
func (d *customInputDecoder) Finish(fullRawArgs string) (tail, finalInput string) {
	if !d.started {
		final := extractCustomInput(fullRawArgs)
		return final, final
	}
	if !d.done && d.pending != "" {
		if err := json.Unmarshal([]byte(`"`+d.pending+`"`), &tail); err == nil {
			d.decoded.WriteString(tail)
		}
	}
	return tail, d.decoded.String()
}

// matchInputPrefix returns the offset past leading `{"input":"` (with optional
// JSON whitespace), 0 if more bytes are needed, or -1 on mismatch.
func matchInputPrefix(s string) int {
	rest := s
	for _, tok := range []string{"{", `"input"`, ":", `"`} {
		rest = strings.TrimLeft(rest, " \t\r\n")
		if !strings.HasPrefix(rest, tok) {
			if strings.HasPrefix(tok, rest) {
				return 0
			}
			return -1
		}
		rest = rest[len(tok):]
	}
	return len(s) - len(rest)
}

// safeJSONStringPrefix returns the last safe byte offset inside an open JSON
// string, stopping before incomplete escapes, high surrogates whose partner
// has not arrived, split UTF-8 sequences, or the closing quote.
func safeJSONStringPrefix(s string) (int, bool) {
	for i := 0; i < len(s); {
		switch s[i] {
		case '"':
			return i, true
		case '\\':
			if i+1 >= len(s) || (s[i+1] == 'u' && i+6 > len(s)) {
				return i, false
			}
			if s[i+1] != 'u' {
				i += 2
				continue
			}
			if v, err := strconv.ParseUint(s[i+2:i+6], 16, 16); err == nil && v >= 0xD800 && v <= 0xDBFF {
				if rest := s[i+6:]; len(rest) < 6 && (strings.HasPrefix(rest, `\u`) || strings.HasPrefix(`\u`, rest)) {
					return i, false
				}
			}
			i += 6
		default:
			if s[i] >= 0x80 && !utf8.FullRuneInString(s[i:]) {
				return i, false
			}
			_, sz := utf8.DecodeRuneInString(s[i:])
			i += sz
		}
	}
	return len(s), false
}
