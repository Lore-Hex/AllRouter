package proxy

import (
	"bytes"
	"context"
	"errors"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/Lore-Hex/AllRouter/internal/policy"
)

// nativeRecheck is how long a server is remembered as lacking an API, so one
// that is upgraded while the proxy runs is noticed.
const nativeRecheck = 10 * time.Minute

// reply converts one chat-completions answer back to the client's API,
// closing over any per-request state captured when translating the request.
type reply struct {
	// response converts a successful JSON response.
	response func(body []byte, visibleModel string) ([]byte, error)
	// stream converts a successful event stream. It must write nothing until
	// the server has sent something, and must report a broken stream to the
	// client in the client's own format.
	stream func(r io.Reader, w io.Writer, visibleModel string) error
}

// translation lets a server that only has chat completions answer another API.
type translation struct {
	// request converts a request body to chat completions and returns the
	// reply translators for that request.
	request func(body []byte) ([]byte, reply, error)
}

// nativeFirst asks a local server in the API the client speaks, because the
// server knows its own features best. It translates to chat completions when
// the server does not have that API or refuses this request.
func nativeFirst(family endpointFamily, path string, t translation, decision policy.Decision) localPost {
	return func(ctx context.Context, backend *localBackend, body []byte, header http.Header) (*http.Response, error) {
		var refused *http.Response
		if backend.speaks(family) {
			resp, err := backend.upstream.Post(ctx, path, body, header)
			if err != nil {
				return nil, err
			}
			verdict, err := judgeNative(resp, decision.View.Model)
			if err != nil {
				_ = resp.Body.Close()
				return nil, err
			}
			switch verdict {
			case nativeServed:
				return resp, nil
			case nativeMissing:
				_ = resp.Body.Close()
				backend.markMissing(family)
			case nativeRefused:
				refused = resp
			}
		}
		resp, err := translated(ctx, backend, t, body, header, decision)
		if refused == nil {
			return resp, err
		}
		if err == nil && resp.StatusCode < 300 {
			_ = refused.Body.Close()
			return resp, nil
		}
		// Neither way worked. The native answer describes the request the
		// client actually sent, so it is the more useful one.
		if resp != nil {
			_ = resp.Body.Close()
		}
		return refused, nil
	}
}

func translated(ctx context.Context, backend *localBackend, t translation, body []byte, header http.Header, decision policy.Decision) (*http.Response, error) {
	chat, rep, err := t.request(body)
	if err != nil {
		return errorResponse(err), nil
	}
	resp, err := backend.upstream.Chat(ctx, chat, header)
	if err != nil || resp.StatusCode >= 300 {
		return resp, err
	}
	if isEventStream(resp.Header) {
		return translateStream(resp, func(r io.Reader, w io.Writer) error {
			return rep.stream(r, w, decision.View.Model)
		}), nil
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	converted, err := rep.response(raw, decision.View.Model)
	if err != nil {
		return errorResponse(err), nil
	}
	setBody(resp, converted)
	return resp, nil
}

type nativeVerdict int

const (
	nativeServed  nativeVerdict = iota // the client should see this answer
	nativeMissing                      // the server does not have this API
	nativeRefused                      // the server has it but not for this request
)

// judgeNative leaves the body readable.
func judgeNative(resp *http.Response, model string) (nativeVerdict, error) {
	switch resp.StatusCode {
	case http.StatusOK:
		// LM Studio answers 200 for a path it does not know.
		if resp.ContentLength < 0 || resp.ContentLength > 512 || !isJSONResponse(resp.Header) {
			return nativeServed, nil
		}
	case http.StatusBadRequest, http.StatusUnprocessableEntity:
	case http.StatusNotFound, http.StatusMethodNotAllowed, http.StatusNotImplemented:
	default:
		return nativeServed, nil
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, max404SniffBytes))
	if err != nil {
		return nativeServed, err
	}
	resp.Body = readCloser{Reader: io.MultiReader(bytes.NewReader(body), resp.Body), Closer: resp.Body}
	switch resp.StatusCode {
	case http.StatusOK:
		if bytes.Contains(body, []byte("Unexpected endpoint")) {
			return nativeMissing, nil
		}
	case http.StatusBadRequest, http.StatusUnprocessableEntity:
		if !mentionsContextOverflow(body) && !bodyMentionsModelNotFound(body, model) {
			return nativeRefused, nil
		}
	default:
		if !bodyMentionsModelNotFound(body, model) {
			return nativeMissing, nil
		}
	}
	return nativeServed, nil
}

func (b *localBackend) speaks(family endpointFamily) bool {
	at, missing := b.missing.Load(family)
	return !missing || time.Since(at.(time.Time)) >= nativeRecheck
}

func (b *localBackend) markMissing(family endpointFamily) { b.missing.Store(family, time.Now()) }

// statusError is implemented by translation errors that know their HTTP status.
type statusError interface{ HTTPStatus() int }

// errorResponse is the answer to a request that could not be translated. The
// client's error shape is applied when it is written.
func errorResponse(err error) *http.Response {
	status := http.StatusBadGateway
	var withStatus statusError
	if errors.As(err, &withStatus) && withStatus.HTTPStatus() != 0 {
		status = withStatus.HTTPStatus()
	}
	resp := &http.Response{StatusCode: status, Header: http.Header{}, Body: http.NoBody}
	setBody(resp, openAIErrorBody(status, err.Error()))
	return resp
}

func setBody(resp *http.Response, body []byte) {
	resp.Header.Del("Content-Encoding")
	resp.Header.Set("Content-Type", "application/json")
	resp.Header.Set("Content-Length", strconv.Itoa(len(body)))
	resp.ContentLength = int64(len(body))
	resp.Body = io.NopCloser(bytes.NewReader(body))
}

func isEventStream(header http.Header) bool {
	return strings.Contains(strings.ToLower(header.Get("Content-Type")), "text/event-stream")
}

// translateStream rewrites resp's body as it arrives. Closing the new body
// stops the translation and closes the server's.
func translateStream(resp *http.Response, translate func(io.Reader, io.Writer) error) *http.Response {
	source := resp.Body
	reader, writer := io.Pipe()
	go func() {
		err := translate(source, writer)
		if err != nil {
			logf("translating a local stream: %v", err)
		}
		_ = source.Close()
		// The translator has already told the client about a broken stream.
		_ = writer.Close()
	}()
	resp.Header.Del("Content-Length")
	resp.Header.Del("Content-Encoding")
	resp.ContentLength = -1
	resp.Body = translatedBody{PipeReader: reader, source: source}
	return resp
}

type translatedBody struct {
	*io.PipeReader
	source io.Closer
}

func (b translatedBody) Close() error {
	_ = b.PipeReader.Close()
	return b.source.Close()
}
