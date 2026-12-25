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

// localFailure is an attempt that did not produce a servable response. Any
// error body is read and closed inside tryLocal so a failure is plain data
// that can outlive the attempt without holding a connection or context.
type localFailure struct {
	reason  policy.Reason
	status  int
	header  http.Header
	body    []byte
	message string
}

func (f *localFailure) response() *http.Response {
	hdr := f.header.Clone()
	if hdr == nil {
		hdr = make(http.Header)
	}
	hdr.Del("Content-Length")
	return &http.Response{
		StatusCode:    f.status,
		Header:        hdr,
		Body:          io.NopCloser(bytes.NewReader(f.body)),
		ContentLength: int64(len(f.body)),
	}
}

// failurePriority orders kept failures so the client sees the most useful
// reason when no server or cloud route answers: context overflow first, then
// any HTTP error from a server, then a connection error.
func failurePriority(f *localFailure) int {
	switch {
	case f == nil:
		return 0
	case f.reason == policy.ReasonBurstContext:
		return 3
	case f.status != 0:
		return 2
	default:
		return 1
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
		var (
			err        error
			addedUsage bool
		)
		body, addedUsage, err = policy.PrepareChatBody(body, decision.View.Stream)
		if err != nil {
			writeErr(w, policy.RouteLocal, decision.Reason, http.StatusBadRequest, "invalid_request_body", err.Error(), "invalid_request_error")
			return
		}
		ep.respond = s.respondLocal(ep.family, addedUsage)
	}

	pool.refreshModels(localModelsTTL, fetchLocalModelIDs)
	var (
		failure  *localFailure
		relisted bool
		tried    = make(map[*localBackend]bool, len(pool.backends))
		deadline time.Time
		mayskip  = s.cfg.BurstOnError && s.canBurst(decision)
	)
	if s.cfg.LocalQueueWait > 0 {
		deadline = time.Now().Add(s.cfg.LocalQueueWait)
	}
	for {
		var wait time.Duration
		if !deadline.IsZero() {
			wait = time.Until(deadline)
		}
		backend, slot := pool.acquire(r.Context(), decision.LocalModel, wait, tried, !mayskip)
		if slot == localSlotCanceled {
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
		next := s.tryLocal(w, r, pool, decision, body, ep, backend)
		if next == nil {
			return
		}
		if failurePriority(next) > failurePriority(failure) {
			failure = next
		}
		tried[backend] = true
	}
}

// finishLocal handles a request that no local server could take.
func (s *Server) finishLocal(w http.ResponseWriter, r *http.Request, decision policy.Decision, ep localEndpoint, failure *localFailure, slot localSlotResult) {
	writeErr := errorsFor(ep.family)
	if slot == localSlotFull && failure != nil && failure.status == 0 {
		failure = nil
	}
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
	if s.cfg.BurstOnError && s.burst(w, r, decision, ep, failure.reason, nil) {
		return
	}
	if failure.status == 0 {
		writeErr(w, policy.RouteLocal, decision.Reason, http.StatusBadGateway, "local_upstream_error", failure.message, "api_error")
		return
	}
	if decision.Reason == policy.ReasonForced && failure.reason == policy.ReasonBurstError && failure.status >= 500 {
		// Say what the server said, such as that it ran out of memory.
		message := fmt.Sprintf("%s: %s", failure.message, extractUpstreamErrorMessage(failure.body, failure.status))
		writeErr(w, policy.RouteLocal, decision.Reason, http.StatusBadGateway, "local_upstream_error", message, "api_error")
		return
	}
	ep.respond(w, r, failure.response(), decision, nil)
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
	defer func() {
		cancel()
		// Always return this server's slot before asking for another server.
		release()
	}()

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
		var slowLog *time.Timer
		if forced && decision.View.Stream && s.cfg.LocalSlowAfter > 0 {
			slowLog = time.AfterFunc(s.cfg.LocalSlowAfter, func() {
				logf("local: forced local first byte exceeded %s for model=%s; waiting for local", s.cfg.LocalSlowAfter, decision.View.Model)
			})
		}
		result = runLocalAttempt(ctx, post)
		if slowLog != nil {
			slowLog.Stop()
		}
	}
	if result.slow {
		abandon := func() {
			cancel()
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
		return &localFailure{reason: policy.ReasonBurstError, message: localErrorMessage(result.err)}
	}
	pool.connected(backend)

	resp := result.resp
	defer func() { _ = resp.Body.Close() }()
	var stop *time.Timer
	if resp.StatusCode >= 400 {
		stop = time.AfterFunc(s.errorBodyTimeout, cancel)
	}
	reason, err := classifyLocalResponse(resp, localModelName(decision))
	if err != nil {
		if stop != nil {
			stop.Stop()
		}
		if r.Context().Err() != nil {
			return nil
		}
		return &localFailure{reason: policy.ReasonBurstError, message: localErrorMessage(err)}
	}
	if reason != "" {
		errBody, _ := io.ReadAll(io.LimitReader(resp.Body, max404SniffBytes))
		if stop != nil {
			stop.Stop()
		}
		if r.Context().Err() != nil {
			return nil
		}
		return &localFailure{
			reason:  reason,
			status:  resp.StatusCode,
			header:  resp.Header.Clone(),
			body:    errBody,
			message: fmt.Sprintf("local upstream returned status %d", resp.StatusCode),
		}
	}
	if stop != nil {
		stop.Stop()
	}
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
	return decision.Reason != policy.ReasonForced && s.tr != nil && decision.BurstAllowed &&
		s.cloudMode() == config.CloudAuto && !s.cloudBudgetExhausted()
}

// burst moves a request to the cloud if policy allows it. It returns true when
// the cloud took over (or the client went away), and false when the caller
// should keep what the local side has to say. abandon, if non-nil, gives up an
// in-flight slow local attempt once the cloud has answered.
func (s *Server) burst(w http.ResponseWriter, r *http.Request, decision policy.Decision, ep localEndpoint, reason policy.Reason, abandon func()) bool {
	if decision.Reason == policy.ReasonForced || s.tr == nil {
		return false
	}
	if !decision.BurstAllowed {
		if decision.BurstSkippedUnmapped {
			s.stats.burstsSkippedUnmapped.Add(1)
		}
		return false
	}
	if s.cloudMode() != config.CloudAuto {
		s.stats.cloudBlockedMode.Add(1)
		return false
	}
	// With the day's budget spent, what the local server said is more useful
	// than "come back tomorrow": it may be free again in a second.
	if s.blockedByBudget() {
		return false
	}
	return s.tryTrustedRouter(w, r, ep.trPath, decision.TRBody, decision.View.Stream, reason, ep.family, decision, true, abandon)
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
	if hasModelNotFoundCode(body) {
		return policy.ReasonBurstError, nil
	}
	return "", nil
}

func mentionsContextOverflow(body []byte) bool {
	if input, _, limit, ok := parseTooLargeMaxTokens(body); ok {
		return limit-input < minMaxTokensHeadroom
	}
	return policy.MentionsContextOverflow(string(body))
}
