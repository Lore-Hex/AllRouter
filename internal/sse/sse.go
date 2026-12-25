// Package sse decodes server-sent event streams incrementally with bounded
// memory.
package sse

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
)

// ErrEventTooLarge is reported when FailOnOversized is set and an event's data
// exceeds MaxBytes.
var ErrEventTooLarge = errors.New("sse event exceeds maximum size")

const (
	// DefaultMaxEventBytes is the per-event data limit when MaxBytes is unset.
	DefaultMaxEventBytes = 1 << 20
	// maxRetainedBufBytes caps internal buffers kept across events so one large
	// event does not pin megabytes for the rest of a stream.
	maxRetainedBufBytes = 64 << 10
)

// Decoder parses SSE bytes fed in arbitrary chunks and passes each event's
// joined data payload to a callback.
type Decoder struct {
	MaxBytes        int  // maximum data bytes per event; <= 0 uses DefaultMaxEventBytes
	FailOnOversized bool // stop with ErrEventTooLarge instead of skipping oversized events

	line     []byte // incomplete line carried across Feed calls
	data     []byte // joined data: lines of the current event
	dataCnt  int    // number of data: lines accumulated in data
	skipLine bool   // discarding the rest of the current line until '\n'
	drop     bool   // discarding an oversized event until a blank line
	stopped  bool   // callback returned false or FailOnOversized tripped
	err      error  // fatal decode error, if any
}

// Err reports the decode error that stopped the decoder, if any.
func (d *Decoder) Err() error { return d.err }

// Feed consumes p and invokes onEvent for each completed event. Returning false
// from onEvent stops decoding immediately.
func (d *Decoder) Feed(p []byte, onEvent func([]byte) bool) bool {
	if d.stopped {
		return false
	}
	limit := d.limit()
	for len(p) > 0 {
		if d.skipLine {
			i := bytes.IndexByte(p, '\n')
			if i < 0 {
				return true
			}
			d.skipLine = false
			p = p[i+1:]
			continue
		}
		i := bytes.IndexByte(p, '\n')
		if i < 0 {
			d.bufferPartial(p, limit)
			return !d.stopped
		}
		var line []byte
		if len(d.line) == 0 {
			line = p[:i]
		} else {
			d.bufferPartial(p[:i], limit)
			if d.stopped {
				return false
			}
			if d.skipLine {
				d.skipLine = false
				p = p[i+1:]
				continue
			}
			line = d.line
		}
		p = p[i+1:]
		if len(line) > 0 && line[len(line)-1] == '\r' {
			line = line[:len(line)-1]
		}
		// Fast path for the common case: a single data: line immediately
		// followed by a blank line in p avoids copying into d.data.
		if !d.drop && d.dataCnt == 0 && len(p) > 0 {
			if rest, ok := trimBlankLine(p); ok {
				if val, isData := cutDataField(line); isData {
					cont := true
					if len(val) <= limit {
						cont = onEvent(val)
					} else if d.FailOnOversized {
						cont = d.dropEvent()
					}
					d.line = resetBuf(d.line)
					if !cont {
						d.stopped = true
						return false
					}
					p = rest
					continue
				}
			}
		}
		cont := d.handleLine(line, limit, onEvent)
		d.line = resetBuf(d.line)
		if !cont {
			d.stopped = true
			return false
		}
	}
	return true
}

// Finish flushes any trailing event at the end of the stream.
func (d *Decoder) Finish(onEvent func([]byte) bool) bool {
	if d.stopped {
		return false
	}
	if !d.skipLine && len(d.line) > 0 {
		line := d.line
		if line[len(line)-1] == '\r' {
			line = line[:len(line)-1]
		}
		if !d.handleLine(line, d.limit(), onEvent) {
			d.line = resetBuf(d.line)
			d.stopped = true
			return false
		}
	}
	d.skipLine = false
	d.line = resetBuf(d.line)
	if !d.dispatch(onEvent) {
		d.stopped = true
		return false
	}
	return true
}

// Read streams bytes from r through Feed and Finish until EOF, an error, or
// onEvent returns false.
func (d *Decoder) Read(r io.Reader, onEvent func([]byte) bool) error {
	buf := make([]byte, 32*1024)
	for {
		n, err := r.Read(buf)
		if n > 0 && !d.Feed(buf[:n], onEvent) {
			return d.err
		}
		if err != nil {
			if err == io.EOF {
				d.Finish(onEvent)
				return d.err
			}
			return err
		}
	}
}

// BufferCap reports the largest internal buffer capacity currently held.
func (d *Decoder) BufferCap() int {
	return max(cap(d.line), cap(d.data))
}

func (d *Decoder) limit() int {
	if d.MaxBytes > 0 {
		return d.MaxBytes
	}
	return DefaultMaxEventBytes
}

func (d *Decoder) bufferPartial(p []byte, limit int) {
	if len(p) == 0 {
		return
	}
	if d.drop {
		// While dropping an event, only a blank line ("\n" or "\r\n") matters.
		if len(d.line) == 0 && len(p) == 1 && p[0] == '\r' {
			d.line = append(d.line, '\r')
			return
		}
		d.line = resetBuf(d.line)
		d.skipLine = true
		return
	}
	if len(d.line) == 0 && p[0] == ':' {
		d.skipLine = true
		return
	}
	// Allow up to 7 framing bytes ("data: " + '\r') on top of the data limit.
	maxLine := limit - len(d.data) + 7
	if d.dataCnt > 0 {
		maxLine-- // joining '\n'
	}
	if len(d.line)+len(p) > maxLine {
		if hasDataPrefix(d.line, p) {
			d.dropEvent()
		} else {
			d.line = resetBuf(d.line)
		}
		d.skipLine = true
		return
	}
	d.line = append(d.line, p...)
	// Skip non-data fields (event:, id:, comments) without buffering them.
	if len(d.line) >= 5 && !bytes.HasPrefix(d.line, []byte("data:")) && !bytes.Equal(d.line, []byte("data\r")) {
		d.line = resetBuf(d.line)
		d.skipLine = true
	}
}

func (d *Decoder) handleLine(line []byte, limit int, onEvent func([]byte) bool) bool {
	if len(line) == 0 {
		return d.dispatch(onEvent)
	}
	if d.drop || line[0] == ':' {
		return true
	}
	val, ok := cutDataField(line)
	if !ok {
		return true
	}
	need := len(d.data) + len(val)
	if d.dataCnt > 0 {
		need++
	}
	if need > limit {
		return d.dropEvent()
	}
	if d.dataCnt > 0 {
		d.data = append(d.data, '\n')
	}
	d.data = append(d.data, val...)
	d.dataCnt++
	return true
}

func (d *Decoder) dispatch(onEvent func([]byte) bool) bool {
	if d.drop || d.dataCnt == 0 {
		d.resetEvent()
		return true
	}
	data := d.data
	cont := true
	if d.dataCnt == 1 || json.Valid(data) {
		cont = onEvent(data)
	} else {
		// Some servers omit blank lines between complete JSON events; fall back
		// to delivering each data: line separately when joined lines aren't JSON.
		for len(data) > 0 {
			var part []byte
			if i := bytes.IndexByte(data, '\n'); i >= 0 {
				part, data = data[:i], data[i+1:]
			} else {
				part, data = data, nil
			}
			if !onEvent(part) {
				cont = false
				break
			}
		}
	}
	d.resetEvent()
	return cont
}

func (d *Decoder) dropEvent() bool {
	d.data = nil
	d.dataCnt = 0
	d.line = nil
	if d.FailOnOversized {
		d.err = ErrEventTooLarge
		d.stopped = true
		return false
	}
	d.drop = true
	return true
}

func (d *Decoder) resetEvent() {
	d.data = resetBuf(d.data)
	d.dataCnt = 0
	d.drop = false
}

func resetBuf(b []byte) []byte {
	if cap(b) > maxRetainedBufBytes {
		return nil
	}
	return b[:0]
}

func trimBlankLine(p []byte) ([]byte, bool) {
	if p[0] == '\n' {
		return p[1:], true
	}
	if len(p) >= 2 && p[0] == '\r' && p[1] == '\n' {
		return p[2:], true
	}
	return nil, false
}

func cutDataField(line []byte) ([]byte, bool) {
	if val, ok := bytes.CutPrefix(line, []byte("data:")); ok {
		if len(val) > 0 && val[0] == ' ' {
			val = val[1:]
		}
		return val, true
	}
	return nil, bytes.Equal(line, []byte("data"))
}

func hasDataPrefix(a, b []byte) bool {
	if len(a) >= 5 {
		return bytes.HasPrefix(a, []byte("data:"))
	}
	var buf [5]byte
	n := copy(buf[:], a)
	n += copy(buf[n:], b)
	return n == 5 && string(buf[:]) == "data:"
}
