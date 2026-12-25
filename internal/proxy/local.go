package proxy

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/Lore-Hex/AllRouter/internal/config"
	"github.com/Lore-Hex/AllRouter/internal/policy"
)

// localPost sends a request body to one local server and returns an answer in
// the client's API.
type localPost func(ctx context.Context, backend *localBackend, body []byte, header http.Header) (*http.Response, error)

// localEndpoint describes how one API family is served by a local server.
// Every family shares serveLocal, so routing, hedging, failover and error
// handling behave the same whichever API a tool speaks.
type localEndpoint struct {
	family endpointFamily
	trPath string
	// post sends the request to one local server.
	post localPost
	// respond writes a local response to the client.
	respond func(w http.ResponseWriter, r *http.Request, resp *http.Response, decision policy.Decision)
}

// localFailure is an attempt that did not produce a servable response. resp is
// kept open so the original error can still reach the client if nothing else
// can take the request.
type localFailure struct {
	reason  policy.Reason
	resp    *http.Response
	message string
	release func()
}

func (f *localFailure) discard() {
	if f == nil {
		return
	}
	if f.resp != nil {
		closeBurstResponseBody(f.resp)
	}
	f.release()
}

// serveLocal runs a request on a local server, trying other local servers on
// failure and then the cloud. Nothing is written to the client until a route
// has produced a response, so a request is never answered by two models.
func (s *Server) serveLocal(w http.ResponseWriter, r *http.Request, decision policy.Decision, body []byte, ep localEndpoint) {
	writeErr := errorsFor(ep.family)
	forced := decision.Reason == policy.ReasonForced
	if s.pool == nil {
		if s.tr != nil && (forced || s.cloudMode() == config.CloudAuto) {
			s.serveTrustedRouterRaw(w, r, ep.trPath, decision.TRBody, decision.View.Stream, decision.Reason, ep.family, decision)
			return
		}
		writeErr(w, policy.RouteLocal, policy.ReasonPolicy, http.StatusBadGateway, "no_local_upstream", "local upstream is not configured", "api_error")
		return
	}

	s.pool.refreshModels(fetchLocalModelIDs)
	var (
		failure *localFailure
		tried   = make(map[*localBackend]bool, len(s.pool.backends))
		wait    = s.cfg.LocalQueueWait
		mayskip = s.cfg.BurstOnError && s.canBurst(decision)
	)
	for {
		backend, slot := s.pool.acquire(r.Context(), decision.LocalModel, wait, tried, !mayskip)
		if slot == localSlotCanceled {
			failure.discard()
			return
		}
		if slot != localSlotAcquired {
			s.finishLocal(w, r, decision, ep, failure, slot)
			return
		}
		failure.discard()
		failure = s.tryLocal(w, r, decision, body, ep, backend)
		if failure == nil {
			return
		}
		tried[backend] = true
		wait = 0
	}
}

// finishLocal handles a request that no local server could take.
func (s *Server) finishLocal(w http.ResponseWriter, r *http.Request, decision policy.Decision, ep localEndpoint, failure *localFailure, slot localSlotResult) {
	writeErr := errorsFor(ep.family)
	if failure == nil {
		if slot == localSlotFull {
			if s.burst(w, r, decision, ep, policy.ReasonBurstFull, nil) {
				return
			}
			w.Header().Set("Retry-After", "1")
			writeErr(w, policy.RouteLocal, policy.ReasonBurstFull, http.StatusTooManyRequests, "local_overloaded", "local upstream is full", "rate_limit_error")
			return
		}
		failure = &localFailure{reason: policy.ReasonBurstError, message: "local server is not reachable", release: func() {}}
	}
	if s.cfg.BurstOnError && s.burst(w, r, decision, ep, failure.reason, failure.discard) {
		return
	}
	defer failure.release()
	if failure.resp == nil {
		writeErr(w, policy.RouteLocal, decision.Reason, http.StatusBadGateway, "local_upstream_error", failure.message, "api_error")
		return
	}
	if decision.Reason == policy.ReasonForced && failure.reason == policy.ReasonBurstError {
		closeBurstResponseBody(failure.resp)
		writeErr(w, policy.RouteLocal, decision.Reason, http.StatusBadGateway, "local_upstream_error", failure.message, "api_error")
		return
	}
	defer func() { _ = failure.resp.Body.Close() }()
	ep.respond(w, r, failure.resp, decision)
}

// tryLocal sends the request to one server. It returns nil once the client has
// been answered (or has gone away), or the failure for the caller to handle.
func (s *Server) tryLocal(w http.ResponseWriter, r *http.Request, decision policy.Decision, body []byte, ep localEndpoint, backend *localBackend) *localFailure {
	s.stats.inFlightLocal.Add(1)
	var once sync.Once
	release := func() {
		once.Do(func() {
			s.stats.inFlightLocal.Add(-1)
			s.pool.release(backend)
		})
	}
	ctx, cancel := context.WithCancel(r.Context())
	served := false
	defer func() {
		if served {
			cancel()
			release()
		}
	}()
	// A failure outlives this call because its response may still be sent on.
	fail := func(reason policy.Reason, resp *http.Response, message string) *localFailure {
		return &localFailure{reason: reason, resp: resp, message: message, release: func() { cancel(); release() }}
	}

	post := func(ctx context.Context) (*http.Response, error) {
		return ep.post(ctx, backend, body, r.Header)
	}
	forced := decision.Reason == policy.ReasonForced
	var (
		result  localFirstByteResult
		attempt *localFirstByteAttempt
	)
	if after := s.hedgeAfter(decision); after > 0 {
		attempt = startLocalFirstByteAttempt(ctx, post)
		result = attempt.waitWithin(after)
	} else {
		// Without a deadline, headers go to the client as soon as they arrive
		// instead of waiting for the first token.
		result.resp, result.err = post(ctx)
	}
	if result.slow {
		abandon := func() {
			cancel()
			attempt.closeActiveBody()
			attempt.closeWhenDone()
			release()
		}
		if s.burst(w, r, decision, ep, policy.ReasonBurstSlow, abandon) {
			served = true
			return nil
		}
		result = attempt.wait()
	}
	if r.Context().Err() != nil {
		if result.resp != nil {
			_ = result.resp.Body.Close()
		}
		served = true
		return nil
	}
	if result.err != nil {
		if !result.errAfterResponse {
			s.pool.connectFailed(backend)
			return fail(policy.ReasonBurstError, nil, result.err.Error())
		}
		_ = result.resp.Body.Close()
		served = true
		errorsFor(ep.family)(w, policy.RouteLocal, decision.Reason, http.StatusBadGateway, "local_upstream_error", result.err.Error(), "api_error")
		return nil
	}
	s.pool.connected(backend)

	resp := result.resp
	reason, err := classifyLocalResponse(resp, decision.View.Model)
	if err != nil {
		_ = resp.Body.Close()
		return fail(policy.ReasonBurstError, nil, err.Error())
	}
	if reason != "" {
		return fail(reason, resp, fmt.Sprintf("local upstream returned status %d", resp.StatusCode))
	}
	served = true
	if forced && s.cfg.LocalSlowAfter > 0 {
		resp.Body = logSlowFirstByteReadCloser(resp.Body, s.cfg.LocalSlowAfter, decision.View.Model)
	}
	defer func() { _ = resp.Body.Close() }()
	ep.respond(w, r, resp, decision)
	return nil
}

// canBurst reports whether this request may move to the cloud at all.
func (s *Server) canBurst(decision policy.Decision) bool {
	return decision.Reason != policy.ReasonForced && s.tr != nil && decision.BurstAllowed &&
		s.cloudMode() == config.CloudAuto && !s.cloudBudgetExhausted()
}

// burst moves a request to the cloud if policy allows it. It returns true when
// the client has been answered, which includes a budget refusal. before runs
// just ahead of the cloud call, to give the local slot back first.
func (s *Server) burst(w http.ResponseWriter, r *http.Request, decision policy.Decision, ep localEndpoint, reason policy.Reason, before func()) bool {
	if decision.Reason == policy.ReasonForced || s.tr == nil {
		return false
	}
	if !decision.BurstAllowed {
		s.countSkippedUnmapped(decision)
		return false
	}
	if s.cloudMode() != config.CloudAuto {
		s.stats.cloudBlockedMode.Add(1)
		return false
	}
	if before != nil {
		before()
	}
	if s.writeCloudBudgetBlockIfNeeded(w, reason, errorsFor(ep.family)) {
		return true
	}
	s.stats.countBurst(reason)
	s.serveTrustedRouterRaw(w, r, ep.trPath, decision.TRBody, decision.View.Stream, reason, ep.family, decision)
	return true
}

// hedgeAfter is how long to wait for the first local byte before moving on.
// Zero waits for as long as the local server needs.
func (s *Server) hedgeAfter(decision policy.Decision) time.Duration {
	if s.cfg.LocalSlowAfter <= 0 || !s.canBurst(decision) {
		return 0
	}
	return s.cfg.LocalSlowAfter
}

func (s *Server) cloudMode() config.CloudMode {
	if s.cloud == nil {
		return config.CloudAuto
	}
	return s.cloud.EffectiveMode()
}

// classifyLocalResponse returns why a local response should be answered by
// another route, or "" when it should go to the client. The body stays
// readable either way.
func classifyLocalResponse(resp *http.Response, model string) (policy.Reason, error) {
	switch {
	case resp.StatusCode == http.StatusTooManyRequests || resp.StatusCode >= 500:
		return policy.ReasonBurstError, nil
	case resp.StatusCode == http.StatusNotFound, resp.StatusCode == http.StatusBadRequest, resp.StatusCode == http.StatusRequestEntityTooLarge:
	default:
		return "", nil
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, max404SniffBytes))
	if err != nil {
		return "", err
	}
	resp.Body = readCloser{Reader: io.MultiReader(bytes.NewReader(body), resp.Body), Closer: resp.Body}
	if resp.StatusCode == http.StatusNotFound {
		if bodyMentionsModelNotFound(body, model) {
			return policy.ReasonBurstError, nil
		}
		return "", nil
	}
	if mentionsContextOverflow(body) {
		return policy.ReasonBurstContext, nil
	}
	return "", nil
}

// contextOverflowMarks are how llama.cpp, Ollama, vLLM, SGLang, LM Studio and
// OpenAI-compatible servers say that a prompt does not fit the model.
var contextOverflowMarks = []string{
	"exceed_context_size_error",
	"context_length_exceeded",
	"available context size",
	"maximum context length",
	"greater than the context length",
	"exceeds the context window",
	"exceeds the model's context",
	"longer than the model's context",
	"prompt is too long",
	"input is too long",
}

func mentionsContextOverflow(body []byte) bool {
	lower := strings.ToLower(string(body))
	for _, mark := range contextOverflowMarks {
		if strings.Contains(lower, mark) {
			return true
		}
	}
	return false
}
