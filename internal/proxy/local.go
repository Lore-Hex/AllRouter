package proxy

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"

	"github.com/Lore-Hex/AllRouter/internal/autodetect"
	"github.com/Lore-Hex/AllRouter/internal/config"
	"github.com/Lore-Hex/AllRouter/internal/policy"
	"github.com/Lore-Hex/AllRouter/internal/upstream"
)

const localRedetectInterval = 30 * time.Second

// localPost sends a request body to one local server and returns an answer in
// the client's API, plus an optional usage getter for translated responses.
type localPost func(ctx context.Context, backend *localBackend, body []byte, header http.Header) (*http.Response, func() usageCapture, error)

// localEndpoint describes how one API family is served by a local server.
// Every family shares serveLocal, so routing, hedging, failover and error
// handling behave the same whichever API a tool speaks.
type localEndpoint struct {
	family endpointFamily
	trPath string
	// post sends the request to one local server.
	post localPost
	// respond writes a local response to the client.
	respond func(w http.ResponseWriter, r *http.Request, resp *http.Response, decision policy.Decision, serverUsage func() usageCapture)
}

// maxFailureDiscardBytes bounds how much of a failed upstream error body is
// drained when discarding an attempt.
const maxFailureDiscardBytes = 4 << 10

// localFailure is an attempt that did not produce a servable response. resp is
// kept open so the original error can still reach the client if nothing else
// can take the request.
type localFailure struct {
	reason  policy.Reason
	resp    *http.Response
	message string
	cancel  func()
}

func (f *localFailure) discard() {
	if f == nil {
		return
	}
	if f.cancel != nil {
		f.cancel()
	}
	if f.resp != nil {
		_, _ = io.Copy(io.Discard, io.LimitReader(f.resp.Body, maxFailureDiscardBytes))
		_ = f.resp.Body.Close()
	}
}

// serveLocal runs a request on a local server, trying other local servers on
// failure and then the cloud. Nothing is written to the client until a route
// has produced a response, so a request is never answered by two models.
func (s *Server) serveLocal(w http.ResponseWriter, r *http.Request, decision policy.Decision, body []byte, ep localEndpoint) {
	writeErr := errorsFor(ep.family)
	forced := decision.Reason == policy.ReasonForced
	pool := s.localPool()
	if pool == nil {
		if !forced && s.tr != nil && s.cloudMode() == config.CloudAuto {
			s.serveTrustedRouterRaw(w, r, ep.trPath, decision.TRBody, decision.View.Stream, decision.Reason, ep.family, decision)
			return
		}
		writeErr(w, policy.RouteLocal, policy.ReasonPolicy, http.StatusBadGateway, "no_local_upstream", "local upstream is not configured", "api_error")
		return
	}
	if ep.family == endpointChatCompletions {
		var err error
		body, err = policy.PrepareChatBody(body, decision.View.Stream)
		if err != nil {
			writeErr(w, policy.RouteLocal, decision.Reason, http.StatusBadRequest, "invalid_request_body", err.Error(), "invalid_request_error")
			return
		}
	}

	pool.refreshModels(localModelsTTL, fetchLocalModelIDs)
	var (
		failure  *localFailure
		relisted bool
		tried    = make(map[*localBackend]bool, len(pool.backends))
		wait     = s.cfg.LocalQueueWait
		mayskip  = s.cfg.BurstOnError && s.canBurst(decision)
	)
	for {
		backend, slot := pool.acquire(r.Context(), decision.LocalModel, wait, tried, !mayskip)
		if slot == localSlotCanceled {
			failure.discard()
			return
		}
		if slot == localSlotNoModel && !relisted {
			// The model may have been added since the lists were read.
			relisted = true
			pool.refreshModels(localModelsMinAge, fetchLocalModelIDs)(r.Context())
			continue
		}
		if slot != localSlotAcquired {
			s.finishLocal(w, r, decision, ep, failure, slot)
			return
		}
		failure.discard()
		failure = s.tryLocal(w, r, pool, decision, body, ep, backend)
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
		if slot == localSlotNoModel {
			if s.cfg.BurstOnError && s.burst(w, r, decision, ep, policy.ReasonBurstError, nil) {
				return
			}
			writeErr(w, policy.RouteLocal, decision.Reason, http.StatusNotFound, "model_not_found", fmt.Sprintf("no local server has the model %s", localModelName(decision)), "invalid_request_error")
			return
		}
		failure = &localFailure{reason: policy.ReasonBurstError, message: "local server is not reachable"}
	}
	if s.cfg.BurstOnError && s.burst(w, r, decision, ep, failure.reason, failure.discard) {
		return
	}
	if failure.cancel != nil {
		defer failure.cancel()
	}
	if failure.resp == nil {
		writeErr(w, policy.RouteLocal, decision.Reason, http.StatusBadGateway, "local_upstream_error", failure.message, "api_error")
		return
	}
	if decision.Reason == policy.ReasonForced && failure.reason == policy.ReasonBurstError && failure.resp.StatusCode >= 500 {
		// Say what the server said, such as that it ran out of memory.
		said, _ := io.ReadAll(io.LimitReader(failure.resp.Body, maxFailureDiscardBytes))
		message := fmt.Sprintf("%s: %s", failure.message, extractUpstreamErrorMessage(said, failure.resp.StatusCode))
		failure.discard()
		writeErr(w, policy.RouteLocal, decision.Reason, http.StatusBadGateway, "local_upstream_error", message, "api_error")
		return
	}
	defer func() { _ = failure.resp.Body.Close() }()
	ep.respond(w, r, failure.resp, decision, nil)
}

// tryLocal sends the request to one server. It returns nil once the client has
// been answered (or has gone away), or the failure for the caller to handle.
func (s *Server) tryLocal(w http.ResponseWriter, r *http.Request, pool *localPool, decision policy.Decision, body []byte, ep localEndpoint, backend *localBackend) *localFailure {
	s.stats.inFlightLocal.Add(1)
	var once sync.Once
	release := func() {
		once.Do(func() {
			s.stats.inFlightLocal.Add(-1)
			pool.release(backend)
		})
	}
	ctx, cancel := context.WithCancel(r.Context())
	keepCtx := false
	defer func() {
		if !keepCtx {
			cancel()
		}
		// Always return this server's slot before asking for another server.
		release()
	}()
	// A failure with a response outlives this call because its response may
	// still be sent on.
	fail := func(reason policy.Reason, resp *http.Response, message string) *localFailure {
		if resp == nil {
			return &localFailure{reason: reason, message: message}
		}
		keepCtx = true
		return &localFailure{reason: reason, resp: resp, message: message, cancel: cancel}
	}

	post := func(ctx context.Context) (*http.Response, func() usageCapture, error) {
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
		result.resp, result.serverUsage, result.err = post(ctx)
	}
	if result.slow {
		abandon := func() {
			cancel()
			attempt.closeActiveBody()
			attempt.closeWhenDone()
			release()
		}
		if s.burst(w, r, decision, ep, policy.ReasonBurstSlow, abandon) {
			return nil
		}
		result = attempt.wait()
	}
	if r.Context().Err() != nil {
		if result.resp != nil {
			_ = result.resp.Body.Close()
		}
		return nil
	}
	if result.err != nil {
		if result.resp != nil {
			_ = result.resp.Body.Close()
		}
		if !result.errAfterResponse {
			pool.connectFailed(backend)
		}
		return fail(policy.ReasonBurstError, nil, localErrorMessage(result.err))
	}
	pool.connected(backend)

	resp := result.resp
	reason, err := classifyLocalResponse(resp, localModelName(decision))
	if err != nil {
		_ = resp.Body.Close()
		return fail(policy.ReasonBurstError, nil, localErrorMessage(err))
	}
	if reason != "" {
		return fail(reason, resp, fmt.Sprintf("local upstream returned status %d", resp.StatusCode))
	}
	if forced && decision.View.Stream && s.cfg.LocalSlowAfter > 0 {
		resp.Body = logSlowFirstByteReadCloser(resp.Body, s.cfg.LocalSlowAfter, decision.View.Model)
	}
	defer func() { _ = resp.Body.Close() }()
	ep.respond(w, r, resp, decision, result.serverUsage)
	return nil
}

func localModelName(decision policy.Decision) string {
	if decision.LocalModel != "" {
		return decision.LocalModel
	}
	return decision.View.Model
}

func localErrorMessage(err error) string {
	var urlErr *url.Error
	if errors.As(err, &urlErr) {
		return fmt.Sprintf("%s %q: %s", urlErr.Op, config.DisplayURL(urlErr.URL), localErrorMessage(urlErr.Err))
	}
	return err.Error()
}

// burstAllowed reports whether policy and the in-memory cloud model list allow
// this request to move to the cloud.
func (s *Server) burstAllowed(decision policy.Decision) bool {
	if !decision.BurstAllowed {
		return false
	}
	if decision.AliasKey == "" && decision.TRModel == decision.View.Model && !s.cloudKnowsModel(decision.TRModel) {
		return false
	}
	return true
}

// cloudKnowsModel reports whether the cached cloud model list holds model (or
// its base name without a routing suffix like ":nitro"). When no list is in
// memory it returns true without fetching.
func (s *Server) cloudKnowsModel(model string) bool {
	s.models.mu.Lock()
	defer s.models.mu.Unlock()
	if !s.models.hasData {
		return true
	}
	trimmed := strings.TrimSpace(model)
	base := stripCloudModelSuffix(trimmed)
	for _, entry := range s.models.data {
		id, _ := entry["id"].(string)
		if id == trimmed || (base != trimmed && id == base) {
			return true
		}
	}
	return false
}

func stripCloudModelSuffix(model string) string {
	slash := strings.LastIndexByte(model, '/')
	if colon := strings.LastIndexByte(model, ':'); colon > slash {
		return model[:colon]
	}
	return model
}

// canBurst reports whether this request may move to the cloud at all.
func (s *Server) canBurst(decision policy.Decision) bool {
	return decision.Reason != policy.ReasonForced && s.tr != nil && s.burstAllowed(decision) &&
		s.cloudMode() == config.CloudAuto && !s.cloudBudgetExhausted()
}

// burst moves a request to the cloud if policy allows it. It returns true when
// the client has been answered, which includes a budget refusal. before runs
// just ahead of the cloud call, to give the local slot back first.
func (s *Server) burst(w http.ResponseWriter, r *http.Request, decision policy.Decision, ep localEndpoint, reason policy.Reason, before func()) bool {
	if decision.Reason == policy.ReasonForced || s.tr == nil {
		return false
	}
	if !s.burstAllowed(decision) {
		if decision.BurstSkippedUnmapped || decision.BurstAllowed {
			s.stats.burstsSkippedUnmapped.Add(1)
		}
		return false
	}
	if s.cloudMode() != config.CloudAuto {
		s.stats.cloudBlockedMode.Add(1)
		return false
	}
	// Waiting for tomorrow's cloud budget cannot make an oversized prompt fit
	// locally; let the caller return the local context-overflow error instead.
	if reason == policy.ReasonBurstContext && s.cloudBudgetExhausted() {
		s.stats.cloudBlockedBudget.Add(1)
		if s.cloud != nil {
			s.cloud.LogBudgetBlockOnce(time.Now().UTC(), s.cfg.MaxCloudSpendMicro)
		}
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

// hedgeAfter is how long to wait for the first local byte of a stream before
// moving on. Zero waits for as long as the local server needs.
func (s *Server) hedgeAfter(decision policy.Decision) time.Duration {
	if s.cfg.LocalSlowAfter <= 0 || !decision.View.Stream || !s.canBurst(decision) {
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

// WatchLocalServers probes for local servers every 30 seconds while none are
// known and automatic search is on. It stops once a server is found or ctx ends.
func (s *Server) WatchLocalServers(ctx context.Context, probe func(context.Context) []autodetect.Result) {
	if s.localPool() != nil || s.cfg.NoAutodetect || probe == nil {
		return
	}
	ticker := time.NewTicker(localRedetectInterval)
	defer ticker.Stop()
	s.watchLocalServers(ctx, ticker.C, probe, upstream.NewLocal)
}

func (s *Server) watchLocalServers(
	ctx context.Context,
	ticks <-chan time.Time,
	probe func(context.Context) []autodetect.Result,
	newLocal func(string) (*upstream.Local, error),
) {
	if s.localPool() != nil || s.cfg.NoAutodetect || probe == nil {
		return
	}
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticks:
			if s.localPool() != nil {
				return
			}
			found := probe(ctx)
			if len(found) == 0 {
				continue
			}
			if s.attachLocalServers(found, newLocal) {
				return
			}
		}
	}
}

func (s *Server) attachLocalServers(found []autodetect.Result, newLocal func(string) (*upstream.Local, error)) bool {
	locals := make([]*upstream.Local, 0, len(found))
	modelsByURL := make(map[string][]string, len(found))
	parts := make([]string, 0, len(found))
	for _, res := range found {
		local, err := newLocal(res.URL)
		if err != nil {
			continue
		}
		locals = append(locals, local)
		modelsByURL[local.BaseURL()] = res.Models
		parts = append(parts, fmt.Sprintf("%s at %s (%d models)", res.Name, config.DisplayURL(local.BaseURL()), res.ModelCount))
	}
	if len(locals) == 0 {
		return false
	}
	pool := newLocalPool(s.cfg.LocalMaxConcurrency, locals...)
	pool.seedModels(modelsByURL)
	s.poolMu.Lock()
	if s.pool != nil {
		s.poolMu.Unlock()
		return true
	}
	s.pool = pool
	s.poolMu.Unlock()
	logf("local: detected %s", strings.Join(parts, ", "))
	return true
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
