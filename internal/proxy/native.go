package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/Lore-Hex/AllRouter/internal/policy"
)

// nativeRecheck is how long a server is remembered as lacking an API, so one
// that is upgraded while the proxy runs is noticed.
const nativeRecheck = 10 * time.Minute

// reply converts one chat-completions answer back to the client's API,
// closing over any per-request state captured when translating the request.
type reply struct {
	// response converts a successful JSON response and returns the local
	// server's own usage counts.
	response func(body []byte, visibleModel string) ([]byte, usageCapture, error)
	// stream converts a successful event stream and returns the local server's
	// own usage counts. It must write nothing until the server has sent
	// something, and must report a broken stream to the client in the client's
	// own format.
	stream func(r io.Reader, w io.Writer, visibleModel string) (usageCapture, error)
}

// translation lets a server that only has chat completions answer another API.
type translation struct {
	// needed reports whether a request uses something that local servers
	// accept in their own version of the API and then silently ignore.
	needed func(body []byte) bool
	// checkNative, when set, checks a 2xx native answer (a JSON body or the
	// data payload of an opening response.created event) for fields the request
	// required the server to honor.
	checkNative func(body []byte) func([]byte) error
	// request converts a request body to chat completions and returns the
	// reply translators for that request.
	request func(body []byte) ([]byte, reply, error)
}

// nativeFirst asks a local server in the API the client speaks, because the
// server knows its own features best. It translates to chat completions when
// the server does not have that API, refuses this request, or would ignore a
// part of it.
func (s *Server) nativeFirst(family endpointFamily, path string, t translation, decision policy.Decision) localPost {
	model := localModelName(decision)
	return func(ctx context.Context, backend *localBackend, body []byte, header http.Header) (*http.Response, func() usageCapture, error) {
		var refused *http.Response
		if backend.speaks(family) && !t.needed(body) {
			resp, err := s.postLocal(ctx, func(ctx context.Context) (*http.Response, error) {
				return backend.upstream.Post(ctx, path, body, header)
			})
			if err != nil {
				return nil, nil, err
			}
			verdict, err := judgeNative(resp, model)
			if err != nil {
				_ = resp.Body.Close()
				return nil, nil, &afterResponseError{err: err}
			}
			switch verdict {
			case nativeServed:
				if t.checkNative != nil && resp.StatusCode >= 200 && resp.StatusCode < 300 {
					if check := t.checkNative(body); check != nil {
						checked, err := checkNativeState(ctx, resp, check)
						return checked, nil, err
					}
				}
				return resp, nil, nil
			case nativeMissing:
				_ = resp.Body.Close()
				backend.markMissing(family)
			case nativeRefused:
				refused = resp
			}
		}
		resp, serverUsage, err := s.translated(ctx, backend, t, body, header, decision)
		if refused == nil {
			return resp, serverUsage, err
		}
		if err != nil {
			_ = refused.Body.Close()
			return nil, nil, err
		}
		if resp.StatusCode < 300 {
			_ = refused.Body.Close()
			return resp, serverUsage, nil
		}
		// A failure another server or the cloud could handle must reach the
		// shared failover path instead of being hidden behind the old 400.
		if reason, classErr := classifyLocalResponse(resp, model); classErr != nil {
			_ = refused.Body.Close()
			_ = resp.Body.Close()
			return nil, nil, &afterResponseError{err: classErr}
		} else if reason != "" {
			_ = refused.Body.Close()
			return resp, nil, nil
		}
		// Neither way worked. The native answer describes the request the
		// client actually sent, so it is the more useful one.
		_ = resp.Body.Close()
		return refused, nil, nil
	}
}

func (s *Server) translated(ctx context.Context, backend *localBackend, t translation, body []byte, header http.Header, decision policy.Decision) (*http.Response, func() usageCapture, error) {
	chat, rep, err := t.request(body)
	if err != nil {
		return errorResponse(err), nil, nil
	}
	resp, err := s.postLocal(ctx, func(ctx context.Context) (*http.Response, error) {
		return backend.upstream.Chat(ctx, chat, header)
	})
	if err != nil || resp.StatusCode >= 300 {
		return resp, nil, err
	}
	if isEventStream(resp.Header) {
		if err := inspectEventStream(ctx, resp, nil); err != nil {
			_ = resp.Body.Close()
			return nil, nil, &afterResponseError{err: err}
		}
		if resp.StatusCode >= 300 {
			return resp, nil, nil
		}
		resp, usage := translateStream(resp, func(r io.Reader, w io.Writer) (usageCapture, error) {
			return rep.stream(r, w, decision.View.Model)
		})
		return resp, usage, nil
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, maxInboundBodyBytes+1))
	if err != nil {
		return nil, nil, err
	}
	if len(raw) > maxInboundBodyBytes {
		return errorResponse(errors.New("local response exceeded size limit")), nil, nil
	}
	converted, usage, err := rep.response(raw, decision.View.Model)
	if err != nil {
		return errorResponse(err), nil, nil
	}
	setBody(resp, converted)
	return resp, func() usageCapture { return usage }, nil
}

// checkNativeState ensures a 2xx native Responses answer honors stateful
// request references (previous_response_id, conversation) before serving it.
func checkNativeState(ctx context.Context, resp *http.Response, check func([]byte) error) (*http.Response, error) {
	if isEventStream(resp.Header) {
		var (
			stateChecked bool
			stateErr     error
		)
		err := inspectEventStream(ctx, resp, func(eventType string, data []byte, verdict sseVerdict) bool {
			if stateChecked {
				return true
			}
			if eventType == "response.created" {
				stateChecked = true
				if cerr := check(data); cerr != nil {
					stateErr = cerr
					return false
				}
				return true
			}
			if verdict == sseContent {
				stateChecked = true
				stateErr = check(nil)
				return false
			}
			return true
		})
		if stateErr != nil {
			_ = resp.Body.Close()
			return errorResponse(stateErr), nil
		}
		if err != nil {
			_ = resp.Body.Close()
			return nil, &afterResponseError{err: err}
		}
		if resp.StatusCode >= 300 {
			return resp, nil
		}
		if !stateChecked {
			if cerr := check(nil); cerr != nil {
				_ = resp.Body.Close()
				return errorResponse(cerr), nil
			}
		}
		return resp, nil
	}
	raw, err := readBoundedBody(resp.Body, maxUpstreamJSONBytes)
	_ = resp.Body.Close()
	if err != nil {
		return nil, &afterResponseError{err: err}
	}
	if err := check(raw); err != nil {
		return errorResponse(err), nil
	}
	resp.Body = io.NopCloser(bytes.NewReader(raw))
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
		if isUnexpectedEndpointError(body) {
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

// isUnexpectedEndpointError reports whether a 200 JSON body is LM Studio's
// unknown-endpoint error rather than a model answer that mentions that phrase.
func isUnexpectedEndpointError(body []byte) bool {
	var payload struct {
		Error json.RawMessage `json:"error"`
	}
	if err := json.Unmarshal(body, &payload); err != nil || len(payload.Error) == 0 {
		return false
	}
	var msg string
	if err := json.Unmarshal(payload.Error, &msg); err == nil {
		return strings.Contains(msg, "Unexpected endpoint")
	}
	var obj struct {
		Message string `json:"message"`
	}
	if err := json.Unmarshal(payload.Error, &obj); err == nil {
		return strings.Contains(obj.Message, "Unexpected endpoint")
	}
	return false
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

// translateStream rewrites resp's body as it arrives and returns a getter for
// the local server's own usage counts. Closing the new body stops translation
// and closes the server's body.
func translateStream(resp *http.Response, translate func(io.Reader, io.Writer) (usageCapture, error)) (*http.Response, func() usageCapture) {
	source := resp.Body
	reader, writer := io.Pipe()
	body := &translatedBody{PipeReader: reader, source: source}
	done := make(chan struct{})
	var captured usageCapture
	go func() {
		usage, err := translate(source, writer)
		if err != nil {
			logf("translating a local stream: %v", err)
		}
		captured = usage
		close(done)
		_ = source.Close()
		// The translator has already told the client about a broken stream.
		_ = writer.Close()
	}()
	resp.Header.Del("Content-Length")
	resp.Header.Del("Content-Encoding")
	resp.ContentLength = -1
	resp.Body = body
	return resp, func() usageCapture {
		// Closing before waiting guarantees a mid-stream disconnect cannot
		// block on an unread pipe write in the translator goroutine.
		_ = body.Close()
		<-done
		return captured
	}
}

type translatedBody struct {
	*io.PipeReader
	source    io.Closer
	closeOnce sync.Once
}

func (b *translatedBody) Close() error {
	var err error
	b.closeOnce.Do(func() {
		_ = b.PipeReader.Close()
		err = b.source.Close()
	})
	return err
}
