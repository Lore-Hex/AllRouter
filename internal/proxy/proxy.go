package proxy

import (
	"bytes"
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"expvar"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/Lore-Hex/AllRouter/internal/anthropic"
	"github.com/Lore-Hex/AllRouter/internal/brand"
	"github.com/Lore-Hex/AllRouter/internal/config"
	"github.com/Lore-Hex/AllRouter/internal/policy"
	"github.com/Lore-Hex/AllRouter/internal/upstream"
	trustedrouter "github.com/Lore-Hex/trusted-router-go"
)

const (
	chatCompletionsPath   = "/v1/chat/completions"
	embeddingsPath        = "/v1/embeddings"
	messagesPath          = "/v1/messages"
	responsesPath         = "/v1/responses"
	modelsPath            = "/v1/models"
	catalogModelsPath     = "/models"
	trChatPath            = "/chat/completions"
	trEmbeddingsPath      = "/embeddings"
	trMessagesPath        = "/messages"
	trResponsesPath       = "/responses"
	maxInboundBodyBytes   = 32 << 20
	maxUpstreamJSONBytes  = 64 << 20
	max404SniffBytes      = 64 << 10
	catalogTimeout        = 5 * time.Second
	localModelsTimeout    = 5 * time.Second
	closeDrainTimeout     = 2 * time.Second
	localErrorBodyTimeout = 2 * time.Second
)

type endpointFamily string

const (
	endpointChatCompletions endpointFamily = "chat_completions"
	endpointEmbeddings      endpointFamily = "embeddings"
	endpointMessages        endpointFamily = "messages"
	endpointCountTokens     endpointFamily = "count_tokens"
	endpointResponses       endpointFamily = "responses"
)

// SavingsTotals summarizes loaded savings state for startup display.
type SavingsTotals struct {
	SavedUSDMicro      int64
	CloudSpendUSDMicro int64
	TopReference       string
	HasHistory         bool
}

// Server is the AllRouter HTTP proxy.
type Server struct {
	cfg            config.Config
	poolMu         sync.RWMutex
	pool           *localPool
	tr             *upstream.TrustedRouter
	stats          *stats
	models         modelsCache
	priceCatalog   modelsCache
	catalog        *http.Client
	catalogTimeout time.Duration
	// errorBodyTimeout bounds the wait for the rest of a failed local answer.
	errorBodyTimeout time.Duration
	savings          *savingsMeter
	pricer           asyncPricer
	cloud            *cloudControl
	runtime          runtimeSettings
	warmRetryDelay   time.Duration
	logStop          chan struct{}
	logDone          chan struct{}
	inFlightMu       sync.Mutex
	closing          bool
	inFlight         sync.WaitGroup
	newDrainContext  func() (context.Context, context.CancelFunc)
	closeOnce        sync.Once
}

// New builds a configured proxy server.
func New(cfg config.Config) (*Server, error) {
	if cfg.LocalMaxConcurrency < 1 {
		return nil, errors.New("local max concurrency must be at least 1")
	}
	if cfg.Cloud == "" {
		cfg.Cloud = config.CloudAuto
	}

	var pool *localPool
	if cfg.HasLocal() {
		newLocal := upstream.NewLocal
		if cfg.LocalURLAutodetected {
			newLocal = upstream.NewDetectedLocal
		}
		var locals []*upstream.Local
		for _, url := range cfg.LocalURLs() {
			local, err := newLocal(url)
			if err != nil {
				return nil, fmt.Errorf("local upstream %q: %w", config.DisplayURL(url), err)
			}
			locals = append(locals, local)
		}
		pool = newLocalPool(cfg.LocalMaxConcurrency, locals...)
	}

	if err := cfg.CleanCloudURLs(); err != nil {
		return nil, err
	}
	var tr *upstream.TrustedRouter
	if cfg.HasTrustedRouter() {
		var err error
		tr, err = upstream.NewTrustedRouterWithOptions(upstream.TrustedRouterOptions{
			APIKey:      cfg.TRAPIKey,
			BaseURL:     cfg.TRBaseURL,
			CatalogURL:  cfg.TRCatalogURL,
			VerifyCloud: cfg.VerifyCloud,
			CloudImages: cfg.CloudImages,
		})
		if err != nil {
			return nil, fmt.Errorf("trustedrouter upstream: %w", err)
		}
	}

	server := &Server{
		cfg:              cfg,
		pool:             pool,
		tr:               tr,
		stats:            newStats(),
		catalog:          &http.Client{Timeout: catalogTimeout},
		errorBodyTimeout: localErrorBodyTimeout,
		savings:          newSavingsMeter(cfg.StateFile),
		cloud:            newCloudControl(cfg.Cloud),
		warmRetryDelay:   2 * time.Second,
		logStop:          make(chan struct{}),
		logDone:          make(chan struct{}),
	}
	server.logSavingsSummary()
	go server.savingsLogLoop()
	return server, nil
}

// WarmPricingCatalog fetches the TrustedRouter catalog once (with one retry)
// so the savings meter can price the very first request after startup instead
// of recording it unpriced while the cache is cold. It is a no-op unless
// pricing is actually configured (a savings reference or model aliases).
// Callers run it in a goroutine; it is not started inside New so tests can
// swap the catalog client without racing a background fetch.
func (s *Server) WarmPricingCatalog() {
	if s.cloudMode() == config.CloudOff {
		return
	}
	if s.cfg.SavingsReference == "" && len(s.cfg.Aliases) == 0 {
		return
	}
	for attempt := 0; attempt < 2; attempt++ {
		if s.cloudMode() == config.CloudOff {
			return
		}
		ctx, cancel := context.WithTimeout(context.Background(), s.catalogRequestTimeout())
		models, fromPublic, err := s.cachedTrustedRouterModelsWithSource(ctx)
		cancel()
		if err == nil {
			if !fromPublic && s.tr != nil && !modelsHavePrices(models) && s.cloudMode() != config.CloudOff {
				pctx, pcancel := context.WithTimeout(context.Background(), s.catalogRequestTimeout())
				_, _, _ = s.cachedPublicPriceCatalog(pctx)
				pcancel()
			}
			return
		}
		if attempt == 0 {
			time.Sleep(s.warmRetryDelay)
			s.models.clearFailure()
			continue
		}
		logf("savings: pricing catalog warm failed: %s", localErrorMessage(err))
	}
}

// ServeHTTP implements http.Handler.
func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	s.inFlightMu.Lock()
	tracked := !s.closing
	if tracked {
		s.inFlight.Add(1)
	}
	s.inFlightMu.Unlock()
	if tracked {
		defer s.inFlight.Done()
	}

	writeErr := errorsForPath(r.URL.Path)
	if reason := s.refusedWithoutToken(r); reason != "" {
		writeErr(w, s.defaultRoute(), policy.ReasonPolicy, http.StatusForbidden, "token_required", reason, "authentication_error")
		return
	}
	if s.savings != nil {
		w = &savingsHeaderWriter{ResponseWriter: w, savings: s.savings}
	}
	if r.URL.Path == "/healthz" {
		s.handleHealth(w, r)
		return
	}
	if r.URL.Path == "/stats" {
		if !s.authorized(w, r) {
			return
		}
		s.handleStats(w, r)
		return
	}
	if r.URL.Path == "/metrics" {
		if !s.authorized(w, r) {
			return
		}
		s.handleMetrics(w, r)
		return
	}
	if r.URL.Path == "/ui" {
		s.handleUI(w, r)
		return
	}
	if r.URL.Path == backupConfigPath {
		if !s.authorized(w, r) {
			return
		}
		s.handleBackupConfig(w, r)
		return
	}
	if strings.HasPrefix(r.URL.Path, "/v1/") {
		if s.applyCORS(w, r) {
			return
		}
		if !s.authorized(w, r) {
			return
		}
		w = &recentDecisionWriter{ResponseWriter: w, stats: s.stats, path: r.URL.Path}
	}

	switch r.URL.Path {
	case chatCompletionsPath:
		s.handleChat(w, r)
	case embeddingsPath:
		s.handleEmbeddings(w, r)
	case messagesPath:
		s.handleMessages(w, r)
	case countTokensPath:
		s.handleCountTokens(w, r)
	case responsesPath:
		s.handleResponses(w, r)
	case modelsPath:
		s.handleModels(w, r)
	default:
		if strings.HasPrefix(r.URL.Path, "/v1/") {
			writeErr(w, s.defaultRoute(), policy.ReasonPolicy, http.StatusNotFound, "not_found", "endpoint not found", "invalid_request_error")
			return
		}
		writeError(w, http.StatusNotFound, "not_found", "endpoint not found", "invalid_request_error")
	}
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeError(w, http.StatusMethodNotAllowed, "method_not_allowed", "method not allowed", "invalid_request_error")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"ok":            true,
		"local":         s.localPool() != nil,
		"trustedrouter": s.tr != nil,
		"preset":        s.cfg.Preset,
		"backup_models": s.currentBackupModels(),
	})
}

func (s *Server) handleStats(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeError(w, http.StatusMethodNotAllowed, "method_not_allowed", "method not allowed", "invalid_request_error")
		return
	}
	payload := s.stats.snapshot()
	statsCfg := s.cfg
	statsCfg.BackupModels = s.currentBackupModels()
	payload["settings_hash"] = statsCfg.SettingsHash()
	payload["cloud_key"] = statsCfg.CloudKeyFingerprint()
	if s.savings != nil {
		payload["savings"] = s.savings.Snapshot(s.stats.localShare())
	}
	if s.cloud != nil {
		payload["cloud_mode"] = string(s.cloud.EffectiveMode())
	}
	if pool := s.localPool(); pool != nil {
		payload["local_capacity"] = pool.capacity()
		payload["local_servers"] = pool.snapshot()
	} else {
		payload["local_capacity"] = 0
	}
	if s.cfg.MaxCloudSpendMicro > 0 {
		remaining := s.cfg.MaxCloudSpendMicro
		if s.savings != nil {
			remaining -= s.savings.TodayCloudSpendMicro(s.now().UTC())
		}
		if remaining < 0 {
			remaining = 0
		}
		payload["cloud_budget_usd"] = microToUSD(s.cfg.MaxCloudSpendMicro)
		payload["cloud_budget_remaining_usd"] = microToUSD(remaining)
	}
	writeJSON(w, http.StatusOK, payload)
}

func (s *Server) handleChat(w http.ResponseWriter, r *http.Request) {
	s.handleLocalCapable(w, r, localEndpoint{
		family: endpointChatCompletions,
		trPath: trChatPath,
		post: func(ctx context.Context, backend *localBackend, body []byte, header http.Header) (*http.Response, func() usageCapture, error) {
			resp, err := s.postLocal(ctx, func(ctx context.Context) (*http.Response, error) {
				return backend.upstream.Chat(ctx, body, header)
			})
			return resp, nil, err
		},
		respond: s.respondLocal(endpointChatCompletions, false),
	})
}

func (s *Server) handleResponses(w http.ResponseWriter, r *http.Request) {
	s.handleLocalCapable(w, r, localEndpoint{
		family:  endpointResponses,
		trPath:  trResponsesPath,
		respond: s.respondLocal(endpointResponses, false),
	})
}

func (s *Server) handleEmbeddings(w http.ResponseWriter, r *http.Request) {
	s.handleLocalCapable(w, r, localEndpoint{
		family: endpointEmbeddings,
		trPath: trEmbeddingsPath,
		post: func(ctx context.Context, backend *localBackend, body []byte, header http.Header) (*http.Response, func() usageCapture, error) {
			resp, err := s.postLocal(ctx, func(ctx context.Context) (*http.Response, error) {
				return backend.upstream.Embeddings(ctx, body, header)
			})
			return resp, nil, err
		},
		respond: s.respondLocal(endpointEmbeddings, false),
	})
}

func (s *Server) handleMessages(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeAnthropicRoutedError(w, s.defaultRoute(), policy.ReasonPolicy, http.StatusMethodNotAllowed, "method not allowed", "invalid_request_error")
		return
	}
	s.stats.requestsTotal.Add(1)

	raw, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxInboundBodyBytes))
	if err != nil {
		writeAnthropicRoutedError(w, s.defaultRoute(), policy.ReasonPolicy, http.StatusBadRequest, err.Error(), "invalid_request_error")
		return
	}
	decision, err := policy.Decide(raw, s.localPool() != nil, s.tr != nil, policy.Options{
		Aliases:            s.cfg.Aliases,
		BurstFallbackModel: s.cfg.BurstFallbackModel,
		CloudHasModel:      s.cloudKnowsModel,
	})
	if err != nil {
		var configErr *policy.ConfigError
		if errors.As(err, &configErr) {
			if configErr.Route == policy.RouteTrustedRouter && s.writeCloudModeBlockIfNeeded(w, policy.ReasonForced, errorsFor(endpointMessages)) {
				return
			}
			writeAnthropicRoutedError(w, configErr.Route, policy.ReasonPolicy, http.StatusBadGateway, configErr.Message, configErr.Type)
			return
		}
		writeAnthropicRoutedError(w, s.defaultRoute(), policy.ReasonPolicy, http.StatusBadRequest, err.Error(), "invalid_request_error")
		return
	}
	if messagesShouldUseCloudPassthrough(decision) {
		decision.Route = policy.RouteTrustedRouter
		decision.Reason = policy.ReasonPolicy
		// Restore the original request so -burst-fallback-model never replaces
		// a bare Claude model sent straight to the cloud.
		decision.TRBody = raw
		decision.TRModel = decision.View.Model
	}
	if decision.Route == policy.RouteTrustedRouter && s.tr == nil {
		if s.writeCloudModeBlockIfNeeded(w, decision.Reason, errorsFor(endpointMessages)) {
			return
		}
		writeAnthropicRoutedError(w, policy.RouteTrustedRouter, decision.Reason, http.StatusNotImplemented, "/v1/messages requires TrustedRouter for unmapped Claude model ids; use -alias or local/<model> for the local path", "invalid_request_error")
		return
	}
	if len(decision.TRBody) > 0 {
		decision.TRBody = anthropic.StripUnsignedThinking(decision.TRBody)
	}

	if decision.Reason == policy.ReasonForced {
		if decision.Route == policy.RouteLocal {
			s.stats.forcedLocal.Add(1)
		} else {
			s.stats.forcedTR.Add(1)
		}
	}

	switch decision.Route {
	case policy.RouteLocal:
		nativeBody, translateBody, err := anthropic.Prepare(decision.LocalBody)
		if err != nil {
			writeAnthropicRoutedError(w, policy.RouteLocal, decision.Reason, http.StatusBadRequest, err.Error(), "invalid_request_error")
			return
		}
		if roles := unsupportedAnthropicMessageRoles(nativeBody); len(roles) > 0 {
			logf("anthropic: unsupported message roles=%q", roles)
		}
		t := messagesTranslation
		needChat := messagesTranslation.needed(translateBody)
		t.needed = func([]byte) bool { return needChat }
		t.request = func([]byte) ([]byte, reply, error) {
			return messagesTranslation.request(translateBody)
		}
		s.serveLocal(w, r, decision, nativeBody, localEndpoint{
			family:  endpointMessages,
			trPath:  trMessagesPath,
			post:    bufferNonStreamedLocal(s.nativeFirst(endpointMessages, "/messages", t, decision), decision.View.Stream),
			respond: s.respondLocalMessages,
		})
	case policy.RouteTrustedRouter:
		s.serveTrustedRouterRaw(w, r, trMessagesPath, decision.TRBody, decision.View.Stream, decision.Reason, endpointMessages, decision)
	default:
		writeAnthropicRoutedError(w, s.defaultRoute(), policy.ReasonPolicy, http.StatusInternalServerError, "unknown route", "api_error")
	}
}

func (s *Server) handleLocalCapable(w http.ResponseWriter, r *http.Request, endpoint localEndpoint) {
	if r.Method != http.MethodPost {
		writeRoutedError(w, s.defaultRoute(), policy.ReasonPolicy, http.StatusMethodNotAllowed, "method_not_allowed", "method not allowed", "invalid_request_error")
		return
	}
	s.stats.requestsTotal.Add(1)

	raw, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxInboundBodyBytes))
	if err != nil {
		writeRoutedError(w, s.defaultRoute(), policy.ReasonPolicy, http.StatusBadRequest, "invalid_request_body", err.Error(), "invalid_request_error")
		return
	}
	var fallback string
	if endpointSupportsModelFallback(endpoint.family) {
		fallback = s.cfg.BurstFallbackModel
	}
	decision, err := policy.Decide(raw, s.localPool() != nil, s.tr != nil, policy.Options{
		Aliases:            s.cfg.Aliases,
		BurstFallbackModel: fallback,
		CloudHasModel:      s.cloudKnowsModel,
	})
	if err != nil {
		var configErr *policy.ConfigError
		if errors.As(err, &configErr) {
			if configErr.Route == policy.RouteTrustedRouter && s.writeCloudModeBlockIfNeeded(w, policy.ReasonForced, errorsFor(endpoint.family)) {
				return
			}
			writeRoutedError(w, configErr.Route, policy.ReasonPolicy, http.StatusBadGateway, configErr.Code, configErr.Message, configErr.Type)
			return
		}
		writeRoutedError(w, s.defaultRoute(), policy.ReasonPolicy, http.StatusBadRequest, "invalid_request_body", err.Error(), "invalid_request_error")
		return
	}

	if decision.Reason == policy.ReasonForced {
		if decision.Route == policy.RouteLocal {
			s.stats.forcedLocal.Add(1)
		} else {
			s.stats.forcedTR.Add(1)
		}
	}

	switch decision.Route {
	case policy.RouteLocal:
		if endpoint.family == endpointResponses {
			endpoint.post = s.nativeFirst(endpointResponses, "/responses", responsesTranslation, decision)
		}
		endpoint.post = bufferNonStreamedLocal(endpoint.post, decision.View.Stream)
		s.serveLocal(w, r, decision, decision.LocalBody, endpoint)
	case policy.RouteTrustedRouter:
		s.serveTrustedRouterRaw(w, r, endpoint.trPath, decision.TRBody, decision.View.Stream, decision.Reason, endpoint.family, decision)
	default:
		writeRoutedError(w, s.defaultRoute(), policy.ReasonPolicy, http.StatusInternalServerError, "internal_error", "unknown route", "api_error")
	}
}

func (s *Server) respondLocal(family endpointFamily, stripUsageEvent bool) func(http.ResponseWriter, *http.Request, *http.Response, policy.Decision, func() usageCapture) {
	return func(w http.ResponseWriter, r *http.Request, resp *http.Response, decision policy.Decision, serverUsage func() usageCapture) {
		s.serveResponse(w, r, resp, policy.RouteLocal, decision.Reason, family, decision, answerMeta{serverUsage: serverUsage, stripUsageEvent: stripUsageEvent})
	}
}

// answerMeta is what the request side knows that the answer side needs.
type answerMeta struct {
	cloudBody       []byte // the request as sent to the cloud
	cloudModel      string
	stripUsageEvent bool // the client did not ask for the usage event
	// serverUsage reads a translated answer's own token counts.
	serverUsage func() usageCapture
}

func (s *Server) serveTrustedRouterRaw(w http.ResponseWriter, r *http.Request, path string, body []byte, requestStream bool, reason policy.Reason, endpoint endpointFamily, decision policy.Decision) {
	s.tryTrustedRouter(w, r, path, body, requestStream, reason, endpoint, decision, false)
}

func (s *Server) prepareCloudBody(body []byte, requestStream bool, endpoint endpointFamily, decision policy.Decision) (cloudBody []byte, cloudModel string, stripUsageEvent bool, err error) {
	cloudBody, err = policy.NormalizeCloudProvider(body)
	if err != nil {
		return nil, "", false, err
	}
	if endpointSupportsModelFallback(endpoint) {
		cloudBody, err = policy.AddFallbackModels(cloudBody, s.currentBackupModels())
		if err != nil {
			return nil, "", false, err
		}
	}
	if endpoint == endpointChatCompletions && requestStream {
		cloudBody, stripUsageEvent, err = policy.AskForStreamUsage(cloudBody)
		if err != nil {
			return nil, "", false, err
		}
	}
	return cloudBody, requestModel(cloudBody, decision.View.Model), stripUsageEvent, nil
}

func (s *Server) serveCloudResponse(w http.ResponseWriter, r *http.Request, resp *http.Response, reason policy.Reason, endpoint endpointFamily, decision policy.Decision, cloudBody []byte, cloudModel string, stripUsageEvent bool) {
	defer resp.Body.Close()
	writeErr := errorsFor(endpoint)
	if endpointMayBeMissing(endpoint) && resp.StatusCode == http.StatusNotFound {
		// A 404 about the model is the caller's to fix; any other 404 means the
		// upstream has no such endpoint. Read with the normal JSON limit so a
		// large 404 still yields any reported cloud cost before replacing it.
		sniffed, err := readBoundedBody(resp.Body, maxUpstreamJSONBytes)
		if err != nil || !bodyMentionsModelNotFound(sniffed, cloudModel) {
			s.countUnusedCloudAnswer(sniffed, reason, endpoint, decision, cloudModel)
			writePassthroughUnsupported(w, r.URL.Path, reason, writeErr)
			return
		}
		resp.Body = io.NopCloser(bytes.NewReader(sniffed))
	}
	s.serveResponse(w, r, resp, policy.RouteTrustedRouter, reason, endpoint, decision, answerMeta{
		cloudBody:       cloudBody,
		cloudModel:      cloudModel,
		stripUsageEvent: stripUsageEvent,
	})
}

// countUnusedCloudAnswer counts what a cloud answer cost that the client does
// not get to see.
func (s *Server) countUnusedCloudAnswer(body []byte, reason policy.Reason, endpoint endpointFamily, decision policy.Decision, cloudModel string) {
	if capture := extractUsageAndModel(body); capture.HasUsage {
		s.finishUsage(usageOutcome{
			route:         policy.RouteTrustedRouter,
			reason:        reason,
			decision:      decision,
			endpoint:      endpoint,
			fallbackModel: cloudModel,
			capture:       capture,
		}, nil)
	}
}

// tryTrustedRouter sends a request to the cloud. When bursting is true and the
// cloud ends without an HTTP answer, it logs once, writes nothing, and returns
// false so the caller keeps the local side's answer.
func (s *Server) tryTrustedRouter(w http.ResponseWriter, r *http.Request, path string, body []byte, requestStream bool, reason policy.Reason, endpoint endpointFamily, decision policy.Decision, bursting bool) bool {
	writeErr := errorsFor(endpoint)
	if !bursting {
		if s.writeCloudModeBlockIfNeeded(w, reason, writeErr) {
			return true
		}
		if s.writeCloudBudgetBlockIfNeeded(w, reason, writeErr) {
			return true
		}
		// Re-check in case cloud was toggled off while waiting for pending prices.
		if s.writeCloudModeBlockIfNeeded(w, reason, writeErr) {
			return true
		}
		if s.tr == nil {
			w.Header().Set("Retry-After", "1")
			writeErr(w, policy.RouteLocal, reason, http.StatusTooManyRequests, "local_overloaded", "TrustedRouter is not configured", "rate_limit_error")
			return true
		}
	}
	cloudBody, cloudModel, stripUsageEvent, err := s.prepareCloudBody(body, requestStream, endpoint, decision)
	if err != nil {
		writeErr(w, policy.RouteTrustedRouter, reason, http.StatusBadRequest, "invalid_request_body", err.Error(), "invalid_request_error")
		return true
	}
	resp, err := s.tr.RawPost(r.Context(), path, cloudBody, r.Header)
	if err != nil {
		if r.Context().Err() != nil && !requestStream {
			// The cloud finishes and charges for a request the client gave up.
			s.finishEstimatedCloud(reason, endpoint, decision, cloudModel, cloudBody)
		}
		if bursting {
			if r.Context().Err() != nil {
				return true
			}
			logf("cloud: unreachable during %s: %s", reason, localErrorMessage(err))
			return false
		}
		if passthroughEndpointNotFound(endpoint, err) {
			writePassthroughUnsupported(w, r.URL.Path, reason, writeErr)
			return true
		}
		status, message := trustedRouterError(err)
		writeErr(w, policy.RouteTrustedRouter, reason, status, "trustedrouter_upstream_error", message, "api_error")
		return true
	}
	if bursting {
		s.stats.countBurst(reason)
	}
	s.serveCloudResponse(w, r, resp, reason, endpoint, decision, cloudBody, cloudModel, stripUsageEvent)
	return true
}

func (s *Server) writeCloudModeBlockIfNeeded(w http.ResponseWriter, reason policy.Reason, writeErr errorWriter) bool {
	if s.cloud == nil {
		return false
	}
	mode := s.cloud.EffectiveMode()
	if mode == config.CloudAuto || mode == config.CloudExplicit && reason == policy.ReasonForced {
		return false
	}
	s.stats.cloudBlockedMode.Add(1)
	message := fmt.Sprintf("cloud disabled by -cloud=%s", mode)
	if s.localPool() == nil {
		message += ", and no local server was found"
	}
	// Not a 429 or 503: clients would try again for minutes before they show it.
	writeErr(w, policy.RouteTrustedRouter, reason, http.StatusForbidden, "cloud_disabled", message, "permission_error")
	return true
}

func (s *Server) writeCloudBudgetBlockIfNeeded(w http.ResponseWriter, reason policy.Reason, writeErr errorWriter) bool {
	if !s.blockedByBudget() {
		return false
	}
	message := "the daily cloud limit of $" + formatUSDLog(s.cfg.MaxCloudSpendMicro) + " is reached; it starts again at midnight UTC, or raise it with -max-cloud-spend"
	w.Header().Set("Retry-After", strconv.FormatInt(retryAfterUTCMidnight(s.now().UTC()), 10))
	writeErr(w, policy.RouteTrustedRouter, reason, http.StatusTooManyRequests, "cloud_budget_exhausted", message, "cloud_budget_exhausted")
	return true
}

func (s *Server) handleModels(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeRoutedError(w, s.defaultRoute(), policy.ReasonPolicy, http.StatusMethodNotAllowed, "method_not_allowed", "method not allowed", "invalid_request_error")
		return
	}
	s.stats.requestsTotal.Add(1)

	cloudEnabled := s.tr != nil && s.cloudMode() != config.CloudOff
	merged := make([]map[string]any, 0)
	if cloudEnabled {
		if models, err := s.cachedTrustedRouterModels(r.Context()); err == nil {
			merged = append(merged, models...)
		}
	}
	if pool := s.localPool(); pool != nil {
		merged = append(merged, s.localModels(r.Context(), pool)...)
	}
	merged = append(merged, aliasModels(s.cfg.Aliases)...)

	route := policy.RouteLocal
	if cloudEnabled {
		route = policy.RouteTrustedRouter
	}
	setRouteHeaders(w, route, policy.ReasonPolicy)
	writeJSON(w, http.StatusOK, map[string]any{
		"object": "list",
		"data":   merged,
	})
}

func (s *Server) localPool() *localPool {
	s.poolMu.RLock()
	pool := s.pool
	s.poolMu.RUnlock()
	return pool
}

func (s *Server) defaultRoute() policy.Route {
	if s.localPool() != nil {
		return policy.RouteLocal
	}
	return policy.RouteTrustedRouter
}

// Close flushes persistent savings state and stops background proxy goroutines.
func (s *Server) Close() {
	s.closeOnce.Do(func() {
		s.waitInFlight()
		s.pricer.wait()
		if s.logStop != nil {
			close(s.logStop)
			<-s.logDone
		}
		s.logSavingsSummary()
		if s.savings != nil {
			s.savings.Close()
		}
		if s.tr != nil {
			s.tr.Close()
		}
	})
}

// waitInFlight lets running requests finish for a moment, so that the last save
// has their cost.
func (s *Server) waitInFlight() {
	s.inFlightMu.Lock()
	s.closing = true
	s.inFlightMu.Unlock()

	done := make(chan struct{})
	go func() {
		s.inFlight.Wait()
		close(done)
	}()

	ctx, cancel := s.drainContext()
	defer cancel()
	select {
	case <-done:
	case <-ctx.Done():
	}
}

func (s *Server) drainContext() (context.Context, context.CancelFunc) {
	if s.newDrainContext != nil {
		return s.newDrainContext()
	}
	return context.WithTimeout(context.Background(), closeDrainTimeout)
}

// ToggleCloud switches cloud egress between the configured mode and off.
func (s *Server) ToggleCloud() {
	if s.cloud != nil {
		s.cloud.ToggleCloud()
	}
}

// SavingsTotals returns loaded savings totals for startup display.
func (s *Server) SavingsTotals() SavingsTotals {
	if s.savings == nil {
		return SavingsTotals{}
	}
	saved, cloudSpend, ref := s.savings.Totals()
	return SavingsTotals{
		SavedUSDMicro:      saved,
		CloudSpendUSDMicro: cloudSpend,
		TopReference:       ref,
		HasHistory:         s.savings.HasHistory(),
	}
}

func (s *Server) savingsLogLoop() {
	ticker := time.NewTicker(30 * time.Minute)
	defer ticker.Stop()
	defer close(s.logDone)
	for {
		select {
		case <-ticker.C:
			s.logSavingsSummary()
		case <-s.logStop:
			return
		}
	}
}

func (s *Server) logSavingsSummary() {
	if s.savings == nil || s.stats == nil {
		return
	}
	saved, cloudSpend, ref := s.savings.Totals()
	logf("savings: served %.0f%% locally, saved $%s (ref: %s), cloud spend $%s", s.stats.localShare()*100, formatUSDLog(saved), ref, formatUSDLog(cloudSpend))
}

// blockedByBudget is the check right before a cloud request: it takes in every
// cost known so far, and counts the refusal if there is one.
func (s *Server) blockedByBudget() bool {
	if s.savings == nil || s.cfg.MaxCloudSpendMicro <= 0 {
		return false
	}
	// The cost of an earlier answer may still be waiting for a price. Lookups
	// are time-limited, and TrustedRouter's answers name their cost anyway.
	s.pricer.wait()
	// Other copies running on this computer share the limit through the file.
	if err := s.savings.FlushIfDirty(); err != nil {
		logf("savings: %v", err)
	}
	if !s.cloudBudgetExhausted() {
		return false
	}
	s.stats.cloudBlockedBudget.Add(1)
	if s.cloud != nil {
		s.cloud.LogBudgetBlockOnce(s.now().UTC(), s.cfg.MaxCloudSpendMicro)
	}
	return true
}

func (s *Server) cloudBudgetExhausted() bool {
	if s.savings == nil || s.cfg.MaxCloudSpendMicro <= 0 {
		return false
	}
	return s.savings.BudgetExhausted(s.cfg.MaxCloudSpendMicro, s.now().UTC())
}

func (s *Server) now() time.Time {
	if s.savings != nil && s.savings.now != nil {
		return s.savings.now()
	}
	return time.Now()
}

// missingAfter matches what follows a model's name (or the word "model") when an
// error says that the model is missing, as in: model "x" not found; the model x
// does not exist. "The Responses API is not available for model x" says no such thing.
var missingAfter = regexp.MustCompile(`^(?::[\w.-]+)?\W*(?:(?:is|was|does|do|has|have|could|can|currently)\W+)*(?:not|cannot)\s+(?:been\s+|be\s+|currently\s+)?(?:found|exist|loaded|available)\b`)

// apiFor matches what comes before a model's name when an API is what is
// missing, as in: the Messages API for model x is not available. The name may be
// the end of a longer one, such as org/x. An error that only begins with "API
// error:" is about the model.
var apiFor = regexp.MustCompile("\\b(?:api|endpoint)\\s+(?:for|of|with|on)\\W+(?:(?:the|this|requested|model)\\W+)*[^\\s\"'`]*$")

// insideName matches what comes before the end of a name, as in my-model.
var insideName = regexp.MustCompile("[^\\s\"'`(\\[{<]$")

// anyMention reports whether found holds for the text around a mention of name.
func anyMention(text, name string, found func(before, after string) bool) bool {
	for end := 0; name != ""; {
		i := strings.Index(text[end:], name)
		if i < 0 {
			break
		}
		start := end + i
		end = start + len(name)
		if found(text[:start], text[end:]) {
			return true
		}
	}
	return false
}

func bodyMentionsModelNotFound(body []byte, model string) bool {
	var payload struct {
		Error struct {
			Code any `json:"code"`
			Type any `json:"type"`
		} `json:"error"`
	}
	_ = json.Unmarshal(body, &payload)
	if code, _ := payload.Error.Code.(string); strings.EqualFold(strings.TrimSpace(code), "model_not_found") {
		return true
	}
	text, minLen := string(body), 3
	if message, ok := jsonErrorMessage(body); ok {
		text, minLen = message, 0
	}
	if !containsModelCandidate(text, model, minLen) {
		return false
	}
	text = strings.ToLower(text)
	if strings.Contains(text, "no such model") || strings.Contains(text, "unknown model") {
		return true
	}
	// Anthropic's form is only {"type":"not_found_error","message":"model: x"}.
	if payload.Error.Type == "not_found_error" {
		if label, name, ok := strings.Cut(text, ":"); ok && (label == "model" || label == "not found") &&
			slices.Contains(modelCandidates(strings.ToLower(model)), strings.Trim(name, " .\"'`")) {
			return true
		}
	}
	missing := func(before, after string) bool {
		return missingAfter.MatchString(after) && !apiFor.MatchString(before)
	}
	for _, name := range modelCandidates(strings.ToLower(model)) {
		if anyMention(text, name, missing) {
			return true
		}
	}
	return anyMention(text, "model", func(before, after string) bool {
		return missing(before, after) && !insideName.MatchString(before)
	})
}

func jsonErrorMessage(body []byte) (string, bool) {
	var payload struct {
		Error   json.RawMessage `json:"error"`
		Message string          `json:"message"`
	}
	if json.Unmarshal(body, &payload) != nil {
		return "", false
	}
	if len(payload.Error) > 0 {
		var obj struct {
			Message string `json:"message"`
		}
		if json.Unmarshal(payload.Error, &obj) == nil && strings.TrimSpace(obj.Message) != "" {
			return obj.Message, true
		}
		var s string
		if json.Unmarshal(payload.Error, &s) == nil && strings.TrimSpace(s) != "" {
			return s, true
		}
	}
	if strings.TrimSpace(payload.Message) != "" {
		return payload.Message, true
	}
	return "", false
}

func containsModelCandidate(haystack, model string, minLen int) bool {
	lower := strings.ToLower(haystack)
	for _, candidate := range modelCandidates(model) {
		if candidate != "" && len(candidate) >= minLen && strings.Contains(lower, strings.ToLower(candidate)) {
			return true
		}
	}
	return false
}

func modelCandidates(model string) []string {
	if strings.HasPrefix(model, "local/") {
		return []string{model, strings.TrimPrefix(model, "local/")}
	}
	return []string{model}
}

// bufferNonStreamedLocal reads a successful non-streamed local answer before
// anything is written to the client, so a body that breaks off mid-read fails
// the attempt and lets serveLocal try the next server or burst to the cloud.
func bufferNonStreamedLocal(post localPost, requestStream bool) localPost {
	return func(ctx context.Context, backend *localBackend, body []byte, header http.Header) (*http.Response, func() usageCapture, error) {
		resp, serverUsage, err := post(ctx, backend, body, header)
		if err != nil {
			return nil, nil, err
		}
		isStream := isEventStream(resp.Header) || requestStream && !isJSONResponse(resp.Header)
		if isStream || resp.StatusCode >= 300 {
			return resp, serverUsage, nil
		}
		raw, err := readBoundedBody(resp.Body, maxUpstreamJSONBytes)
		_ = resp.Body.Close()
		if err != nil {
			return nil, nil, err
		}
		resp.Body = io.NopCloser(bytes.NewReader(raw))
		return resp, serverUsage, nil
	}
}

func (s *Server) serveResponse(w http.ResponseWriter, r *http.Request, resp *http.Response, route policy.Route, reason policy.Reason, endpoint endpointFamily, decision policy.Decision, meta answerMeta) {
	s.stats.countEndpointRoute(endpoint, route)
	if route == policy.RouteTrustedRouter && resp.Header.Get(brand.Header("Cloud-Verified")) == "true" {
		s.stats.cloudVerified.Add(1)
	}
	copyResponseHeaders(w.Header(), resp.Header)
	setRouteHeaders(w, route, reason)

	fallbackModel := meta.cloudModel
	if fallbackModel == "" {
		fallbackModel = decision.View.Model
	}
	eventStream := isEventStream(resp.Header)
	isMessagesErr := endpoint == endpointMessages && resp.StatusCode >= 400 && !eventStream

	// Go by the response's content type: a JSON answer to a stream:true request
	// is still JSON and must be read as JSON so its usage and cost are counted.
	if isMessagesErr || isJSONResponse(resp.Header) {
		body, err := readBoundedBody(resp.Body, maxUpstreamJSONBytes)
		if err != nil {
			if route == policy.RouteTrustedRouter && resp.StatusCode >= 200 && resp.StatusCode < 300 {
				s.finishEstimatedCloud(reason, endpoint, decision, fallbackModel, meta.cloudBody)
			}
			w.Header().Del("Content-Length")
			w.Header().Del("Content-Encoding")
			errorsFor(endpoint)(w, route, reason, http.StatusBadGateway, "upstream_read_error", err.Error(), "api_error")
			return
		}
		if shouldCaptureUsage(route, resp) {
			// Counted before the answer goes out, so the next request already
			// sees it. A price that must be looked up is, in the background.
			capture := extractUsageAndModel(body)
			if meta.serverUsage != nil {
				capture = meta.serverUsage()
			}
			out := usageOutcome{
				route:         route,
				reason:        reason,
				decision:      decision,
				endpoint:      endpoint,
				fallbackModel: fallbackModel,
				capture:       capture,
			}
			if route == policy.RouteTrustedRouter && resp.StatusCode >= 200 && resp.StatusCode < 300 && !capture.HasUsage {
				estPrompt := estimateRequestTokens(endpoint, meta.cloudBody)
				estCompletion := estimateResponseTokens(body)
				if estPrompt > 0 || estCompletion > 0 {
					out.cutOffEstimate = true
					out.estPrompt = estPrompt
					out.estCompletion = estCompletion
				}
			}
			s.finishUsage(out, nil)
		}
		if isMessagesErr {
			body = anthropicErrorBody(resp.StatusCode, body)
			w.Header().Set("Content-Type", "application/json")
			w.Header().Del("Content-Encoding")
		}
		if len(bytes.TrimSpace(body)) > 0 {
			if injected, err := injectRouteBlock(body, route, reason); err == nil {
				body = injected
				w.Header().Del("Content-Encoding")
				w.Header().Set("Content-Length", fmt.Sprint(len(body)))
			} else {
				w.Header().Del("Content-Length")
				w.Header().Del("Content-Encoding")
			}
		}
		w.WriteHeader(resp.StatusCode)
		_, _ = w.Write(body)
		return
	}

	w.Header().Del("Content-Length")
	capturing := shouldCaptureUsage(route, resp) && (eventStream || meta.serverUsage != nil)
	var (
		scanner      *streamUsageScanner
		liveRecorder *cloudStreamRecorder
	)
	if capturing && meta.serverUsage == nil {
		scanner = &streamUsageScanner{
			trackOutput: route == policy.RouteTrustedRouter && resp.StatusCode >= 200 && resp.StatusCode < 300,
		}
		if route == policy.RouteTrustedRouter && s.savings != nil {
			liveRecorder = &cloudStreamRecorder{record: s.recordCloudUsage}
			scanner.onCharged = liveRecorder.recordExact
		}
	}
	// Coalescing applies only to OpenAI chat.completions SSE; the shape check in
	// the coalescer also fails open on anything else, but gating here avoids the
	// buffering path entirely for other families.
	batchWindow := time.Duration(0)
	if endpoint == endpointChatCompletions && eventStream {
		batchWindow = s.cfg.SSEBatchWindow
	}
	stripUsage := meta.stripUsageEvent && eventStream && resp.StatusCode >= 200 && resp.StatusCode < 300
	readErr, writeErr := streamBody(w, resp, scanner, stripUsage, batchWindow, s.cfg.SSEBatchMaxBytes)
	aborted := readErr != nil && r.Context().Err() == nil
	if capturing {
		out := usageOutcome{
			route:         route,
			reason:        reason,
			decision:      decision,
			endpoint:      endpoint,
			fallbackModel: fallbackModel,
			streaming:     true,
		}
		if scanner != nil {
			out.capture = scanner.Finish()
		} else {
			out.capture = meta.serverUsage()
		}
		cutOff := readErr != nil || writeErr != nil || r.Context().Err() != nil
		if (cutOff || !out.capture.HasFinalUsage) && scanner != nil && scanner.trackOutput && (liveRecorder == nil || !liveRecorder.recordedExact) {
			var estPrompt int64
			if out.capture.Usage.PromptTokens == 0 {
				estPrompt = estimateRequestTokens(endpoint, meta.cloudBody)
			}
			estCompletion := scanner.StreamedTokens()
			if out.capture.HasUsage || estPrompt > 0 || estCompletion > 0 {
				out.cutOffEstimate = true
				out.estPrompt = estPrompt
				out.estCompletion = estCompletion
			}
		}
		s.finishUsage(out, liveRecorder)
	} else if route == policy.RouteTrustedRouter {
		s.logCloudCompletion(reason, fallbackModel, usageCapture{}, savingsRecord{})
	}
	if aborted {
		// Upstream broke after headers/bytes went out; abort so the client
		// sees a broken stream instead of a normal EOF.
		panic(http.ErrAbortHandler)
	}
}

func readBoundedBody(r io.Reader, limit int64) ([]byte, error) {
	body, err := io.ReadAll(io.LimitReader(r, limit+1))
	if err != nil {
		return nil, err
	}
	if int64(len(body)) > limit {
		return nil, fmt.Errorf("upstream response exceeded %d bytes", limit)
	}
	return body, nil
}

func streamBody(w http.ResponseWriter, resp *http.Response, scanner *streamUsageScanner, stripUsage bool, batchWindow time.Duration, batchMaxBytes int) (readErr, writeErr error) {
	flusher, _ := w.(http.Flusher)
	w.WriteHeader(resp.StatusCode)
	if flusher != nil {
		flusher.Flush()
	}
	writer := io.Writer(flushWriter{w: w, flusher: flusher})
	var filter *sseUsageFilter
	if stripUsage || scanner != nil {
		filter = &sseUsageFilter{dst: writer, scanner: scanner, passAll: !stripUsage}
		writer = filter
	}
	// The coalescer sits closest to the source so the usage scanner still sees
	// the (non-mergeable) usage chunk intact. A zero window makes it a
	// transparent pass-through.
	coalescer := newSSEBatchWriter(writer, batchWindow, batchMaxBytes)
	buf := make([]byte, 32*1024)
	for {
		n, rerr := resp.Body.Read(buf)
		if n > 0 {
			if _, werr := coalescer.Write(buf[:n]); werr != nil {
				writeErr = werr
				break
			}
		}
		if rerr != nil {
			if rerr != io.EOF {
				readErr = rerr
			}
			break
		}
	}
	if err := coalescer.Close(); err != nil && writeErr == nil {
		writeErr = err
	}
	if filter != nil {
		if err := filter.Close(); err != nil && writeErr == nil {
			writeErr = err
		}
	}
	return readErr, writeErr
}

type flushWriter struct {
	w       http.ResponseWriter
	flusher http.Flusher
}

func (w flushWriter) Write(p []byte) (int, error) {
	n, err := w.w.Write(p)
	if w.flusher != nil {
		w.flusher.Flush()
	}
	return n, err
}

type savingsHeaderWriter struct {
	http.ResponseWriter
	savings *savingsMeter
	wrote   bool
}

func (w *savingsHeaderWriter) WriteHeader(status int) {
	if !w.wrote {
		w.wrote = true
		if w.savings != nil && w.Header().Get(brand.Header("Route")) != "" {
			w.Header().Set(brand.Header("Saved-USD"), w.savings.SavedUSDHeader())
		}
	}
	w.ResponseWriter.WriteHeader(status)
}

func (w *savingsHeaderWriter) Write(p []byte) (int, error) {
	if !w.wrote {
		w.WriteHeader(http.StatusOK)
	}
	return w.ResponseWriter.Write(p)
}

func (w *savingsHeaderWriter) Flush() {
	if !w.wrote {
		w.WriteHeader(http.StatusOK)
	}
	if flusher, ok := w.ResponseWriter.(http.Flusher); ok {
		flusher.Flush()
	}
}

func injectRouteBlock(body []byte, route policy.Route, reason policy.Reason) ([]byte, error) {
	payload, err := json.Marshal(map[string]string{
		"route":  string(route),
		"reason": string(reason),
	})
	if err != nil {
		return nil, err
	}
	return policy.InjectTopLevelObject(body, brand.Active().BodyKey, payload)
}

// cloudStreamRecorder adds exact cloud charges as soon as a stream reports
// them, before the event that ends the stream reaches the client.
type cloudStreamRecorder struct {
	record           func(tokenUsage, priceQuote) savingsRecord
	recordedExact    bool
	recordedCost     int64
	recordedPrompt   int64
	recordedComplete int64
}

func (r *cloudStreamRecorder) recordExact(usage tokenUsage) {
	if r == nil || r.record == nil || !usage.Charged {
		return
	}
	delta := tokenUsage{
		PromptTokens:     max(0, usage.PromptTokens-r.recordedPrompt),
		CompletionTokens: max(0, usage.CompletionTokens-r.recordedComplete),
		ChargedMicro:     max(0, usage.ChargedMicro-r.recordedCost),
		Charged:          true,
	}
	if !r.recordedExact || delta.PromptTokens > 0 || delta.CompletionTokens > 0 || delta.ChargedMicro > 0 {
		r.record(delta, priceQuote{})
	}
	r.recordedExact = true
	r.recordedCost = max(r.recordedCost, usage.ChargedMicro)
	r.recordedPrompt = max(r.recordedPrompt, usage.PromptTokens)
	r.recordedComplete = max(r.recordedComplete, usage.CompletionTokens)
}

func (r *cloudStreamRecorder) finishExact(usage tokenUsage) savingsRecord {
	r.recordExact(tokenUsage{
		PromptTokens:     usage.PromptTokens,
		CompletionTokens: usage.CompletionTokens,
		ChargedMicro:     r.recordedCost,
		Charged:          true,
	})
	return savingsRecord{CostMicro: r.recordedCost, Exact: true, Priced: true}
}

type usageOutcome struct {
	route          policy.Route
	reason         policy.Reason
	decision       policy.Decision
	endpoint       endpointFamily
	fallbackModel  string
	capture        usageCapture
	streaming      bool
	cutOffEstimate bool
	estPrompt      int64
	estCompletion  int64
}

func (s *Server) finishEstimatedCloud(reason policy.Reason, endpoint endpointFamily, decision policy.Decision, cloudModel string, cloudBody []byte) {
	estPrompt := estimateRequestTokens(endpoint, cloudBody)
	if estPrompt == 0 {
		return
	}
	s.finishUsage(usageOutcome{
		route:          policy.RouteTrustedRouter,
		reason:         reason,
		decision:       decision,
		endpoint:       endpoint,
		fallbackModel:  cloudModel,
		cutOffEstimate: true,
		estPrompt:      estPrompt,
	}, nil)
}

// recordCloudUsage records cloud spend and, when a daily limit is set, writes
// it to the shared state file immediately so other copies see it right away.
func (s *Server) recordCloudUsage(usage tokenUsage, quote priceQuote) savingsRecord {
	record := s.savings.RecordCloudUsage(usage, quote)
	if s.cfg.MaxCloudSpendMicro > 0 && record.CostMicro > 0 {
		if err := s.savings.FlushIfDirty(); err != nil {
			logf("savings: write state file %s failed: %v", s.savings.file, err)
		}
	}
	return record
}

// finishUsage is the single path that counts usage and logs cloud completions.
// It never waits: when a price must be fetched, that happens in the background.
func (s *Server) finishUsage(out usageOutcome, liveRecorder *cloudStreamRecorder) {
	if s.savings == nil {
		if out.route == policy.RouteTrustedRouter {
			s.logCloudCompletion(out.reason, out.fallbackModel, out.capture, savingsRecord{})
		}
		return
	}
	if liveRecorder != nil && liveRecorder.recordedExact {
		s.logCloudCompletion(out.reason, out.fallbackModel, out.capture, liveRecorder.finishExact(out.capture.Usage))
		return
	}
	if out.route == policy.RouteTrustedRouter && out.capture.HasUsage && out.capture.Usage.Charged {
		record := s.recordCloudUsage(out.capture.Usage, priceQuote{})
		s.logCloudCompletion(out.reason, out.fallbackModel, out.capture, record)
		return
	}
	if !out.capture.HasUsage && !out.cutOffEstimate {
		if out.streaming {
			s.savings.RecordUnknownUsage()
		}
		if out.route == policy.RouteTrustedRouter {
			s.logCloudCompletion(out.reason, out.fallbackModel, out.capture, savingsRecord{})
		}
		return
	}

	apply := func(quote priceQuote) {
		switch out.route {
		case policy.RouteLocal:
			s.savings.RecordLocalUsage(out.capture.Usage, quote)
		case policy.RouteTrustedRouter:
			capture := out.capture
			if out.cutOffEstimate && quote.Priced {
				est := capture.Usage
				if est.PromptTokens == 0 {
					est.PromptTokens = out.estPrompt
				}
				est.CompletionTokens = max(est.CompletionTokens, out.estCompletion)
				if est != (tokenUsage{}) {
					capture.Usage, capture.HasUsage = est, true
				}
			}
			var record savingsRecord
			if capture.HasUsage {
				record = s.recordCloudUsage(capture.Usage, quote)
			} else if out.streaming {
				s.savings.RecordUnknownUsage()
			}
			s.logCloudCompletion(out.reason, out.fallbackModel, capture, record)
		}
	}

	models := s.pricingCandidates(out)
	if quote, ready := s.resolveQuote(context.Background(), models, false); ready {
		apply(quote)
		return
	}
	lookup := func() {
		quote, _ := s.resolveQuote(context.Background(), models, true)
		apply(quote)
	}
	if !s.pricer.enqueue(lookup) {
		lookup()
	}
}

func (s *Server) logCloudCompletion(reason policy.Reason, fallbackModel string, capture usageCapture, record savingsRecord) {
	model := responseModel(capture, fallbackModel)
	if model == "" {
		model = "unknown"
	}
	promptTokens := capture.Usage.PromptTokens
	completionTokens := capture.Usage.CompletionTokens
	if record.Priced {
		label := "est_cost"
		if record.Exact {
			label = "cost"
		}
		logf("cloud: reason=%s model=%s prompt_toks=%d completion_toks=%d %s=$%s", reason, model, promptTokens, completionTokens, label, formatUSDBurst(record.CostMicro))
		return
	}
	unknown := ""
	if s.cfg.MaxCloudSpendMicro > 0 {
		unknown = " cost unknown, so it does not count toward -max-cloud-spend"
	}
	logf("cloud: reason=%s model=%s prompt_toks=%d completion_toks=%d%s", reason, model, promptTokens, completionTokens, unknown)
}

// refusedWithoutToken explains why a request must not be served when no token
// is set, or returns "". Listening only on this computer is not enough by
// itself: web pages and tunnels reach the port from here too, and could spend
// the user's credit or use their hardware.
func (s *Server) refusedWithoutToken(r *http.Request) string {
	if s.cfg.Token != "" {
		return ""
	}
	token := brand.Env("ALLROUTER_TOKEN")
	switch r.Header.Get("Sec-Fetch-Site") {
	case "cross-site", "same-site":
		return "another website may not use this proxy; set " + token + " and send it as the API key"
	}
	if origin := r.Header.Get("Origin"); origin != "" {
		parsed, err := url.Parse(origin)
		if err != nil || !strings.EqualFold(parsed.Host, r.Host) {
			return "another website may not use this proxy; set " + token + " and send it as the API key"
		}
	}
	// A site can point its own name at this computer, which makes its requests
	// look same-origin. The name in Host still gives it away, and gives away a
	// tunnel that was opened without a token.
	if config.IsLoopback(s.cfg.Listen) && !localHostName(r.Host) {
		return "this proxy was reached as " + strconv.Quote(r.Host) + "; set " + token + " to use it from outside this computer"
	}
	return ""
}

// localHostName reports whether a Host header names this computer, or names
// it from inside a container.
func localHostName(hostport string) bool {
	host := hostport
	if h, _, err := net.SplitHostPort(hostport); err == nil {
		host = h
	}
	host = strings.ToLower(strings.TrimSuffix(strings.Trim(host, "[]"), "."))
	switch host {
	case "", "localhost", "host.docker.internal", "host.containers.internal":
		return true
	}
	ip := net.ParseIP(host)
	return strings.HasSuffix(host, ".localhost") || ip != nil && ip.IsLoopback()
}

// applyCORS adds CORS headers for cross-origin browser requests on /v1/ when a
// token is configured, and answers preflight OPTIONS requests with 204.
func (s *Server) applyCORS(w http.ResponseWriter, r *http.Request) bool {
	if s.cfg.Token == "" {
		return false
	}
	origin, ok := validCORSOrigin(r.Header.Get("Origin"))
	if !ok {
		return false
	}
	w.Header().Set("Access-Control-Allow-Origin", origin)
	addHeaderToken(w.Header(), "Vary", "Origin")
	w.Header().Set("Access-Control-Expose-Headers", corsExposeHeaders())
	if r.Method != http.MethodOptions {
		return false
	}
	addHeaderToken(w.Header(), "Vary", "Access-Control-Request-Headers")
	w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
	// Every SDK adds headers of its own, and the request itself still needs the
	// token, so allow what the browser asks for.
	w.Header().Set("Access-Control-Allow-Headers", strings.Join(r.Header.Values("Access-Control-Request-Headers"), ", "))
	w.Header().Set("Access-Control-Max-Age", "600")
	w.WriteHeader(http.StatusNoContent)
	return true
}

func validCORSOrigin(raw string) (string, bool) {
	origin := strings.TrimSpace(raw)
	if origin == "" || strings.EqualFold(origin, "null") {
		return "", false
	}
	parsed, err := url.Parse(origin)
	if err != nil || parsed.Scheme == "" || parsed.Host == "" || parsed.User != nil ||
		parsed.Path != "" || parsed.RawQuery != "" || parsed.Fragment != "" {
		return "", false
	}
	return origin, true
}

func corsExposeHeaders() string {
	return strings.Join([]string{
		brand.Header("Route"),
		brand.Header("Reason"),
		brand.Header("Saved-USD"),
	}, ", ")
}

func addHeaderToken(h http.Header, key, token string) {
	for _, existing := range h.Values(key) {
		for _, part := range strings.Split(existing, ",") {
			if strings.EqualFold(strings.TrimSpace(part), token) {
				return
			}
		}
	}
	h.Add(key, token)
}

func (s *Server) authorized(w http.ResponseWriter, r *http.Request) bool {
	if s.cfg.Token == "" {
		return true
	}
	bearerOK := subtle.ConstantTimeCompare([]byte(r.Header.Get("Authorization")), []byte("Bearer "+s.cfg.Token))
	apiKeyOK := subtle.ConstantTimeCompare([]byte(r.Header.Get("X-Api-Key")), []byte(s.cfg.Token))
	if bearerOK|apiKeyOK == 1 {
		return true
	}
	errorsForPath(r.URL.Path)(w, s.defaultRoute(), policy.ReasonPolicy, http.StatusUnauthorized, "unauthorized", "missing or invalid bearer token or x-api-key", "authentication_error")
	return false
}

func trustedRouterError(err error) (int, string) {
	var trErr *trustedrouter.Error
	if errors.As(err, &trErr) {
		status := trErr.StatusCode
		if status == 0 {
			status = http.StatusBadGateway
		}
		return status, trErr.Message
	}
	return http.StatusBadGateway, localErrorMessage(err)
}

func passthroughEndpointNotFound(endpoint endpointFamily, err error) bool {
	if !endpointMayBeMissing(endpoint) {
		return false
	}
	var notFound *trustedrouter.NotFoundError
	if errors.As(err, &notFound) {
		return true
	}
	var trErr *trustedrouter.Error
	return errors.As(err, &trErr) && trErr.StatusCode == http.StatusNotFound
}

func endpointMayBeMissing(endpoint endpointFamily) bool {
	return endpoint == endpointMessages || endpoint == endpointResponses
}

func writePassthroughUnsupported(w http.ResponseWriter, path string, reason policy.Reason, writeErr errorWriter) {
	writeErr(w, policy.RouteTrustedRouter, reason, http.StatusNotImplemented, "endpoint_not_supported", fmt.Sprintf("%s is not supported by the configured burst upstream", path), "invalid_request_error")
}

func copyResponseHeaders(dst, src http.Header) {
	dynamicHopByHop := connectionHeaderTokens(src)
	for key, values := range src {
		if shouldDropResponseHeader(key, dynamicHopByHop) {
			continue
		}
		if strings.EqualFold(key, "vary") {
			for _, value := range values {
				for _, part := range strings.Split(value, ",") {
					if token := strings.TrimSpace(part); token != "" {
						addHeaderToken(dst, key, token)
					}
				}
			}
			continue
		}
		dst.Del(key)
		for _, value := range values {
			dst.Add(key, value)
		}
	}
}

func shouldDropResponseHeader(key string, dynamicHopByHop map[string]struct{}) bool {
	lower := strings.ToLower(key)
	if _, ok := dynamicHopByHop[lower]; ok {
		return true
	}
	if strings.HasPrefix(lower, "access-control-") {
		return true
	}
	switch lower {
	case "connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te",
		"trailer", "transfer-encoding", "upgrade":
		return true
	default:
		return false
	}
}

func connectionHeaderTokens(header http.Header) map[string]struct{} {
	out := map[string]struct{}{}
	for _, value := range header.Values("Connection") {
		for _, part := range strings.Split(value, ",") {
			token := strings.ToLower(strings.TrimSpace(part))
			if token != "" {
				out[token] = struct{}{}
			}
		}
	}
	return out
}

// maxStreamSniffBytes leaves room for a response.created event that repeats a
// coding agent's long list of tools.
const maxStreamSniffBytes = 1 << 20

type localFirstByteAttempt struct {
	done chan localFirstByteResult
}

type localFirstByteResult struct {
	resp             *http.Response
	serverUsage      func() usageCapture
	slow             bool
	err              error
	errAfterResponse bool
}

// afterResponseError is a failure after the server had answered, so the server
// itself can be reached and must not be left to rest.
type afterResponseError struct{ err error }

func (e *afterResponseError) Error() string { return e.err.Error() }
func (e *afterResponseError) Unwrap() error { return e.err }

func startLocalFirstByteAttempt(ctx context.Context, post func(context.Context) (*http.Response, func() usageCapture, error)) *localFirstByteAttempt {
	attempt := &localFirstByteAttempt{
		done: make(chan localFirstByteResult, 1),
	}
	go func() {
		attempt.done <- runLocalAttempt(ctx, post)
	}()
	return attempt
}

func runLocalAttempt(ctx context.Context, post func(context.Context) (*http.Response, func() usageCapture, error)) localFirstByteResult {
	resp, serverUsage, err := post(ctx)
	if err != nil {
		var bodyErr *afterResponseError
		if errors.As(err, &bodyErr) {
			return localFirstByteResult{err: bodyErr.err, errAfterResponse: true}
		}
		return localFirstByteResult{err: err}
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 || !isEventStream(resp.Header) {
		return localFirstByteResult{resp: resp, serverUsage: serverUsage}
	}
	if serverUsage != nil {
		// Translated streams were already inspected before translation.
		return localFirstByteResult{resp: resp, serverUsage: serverUsage}
	}
	if err := inspectEventStream(ctx, resp, nil); err != nil {
		return localFirstByteResult{resp: resp, err: err, errAfterResponse: true}
	}
	return localFirstByteResult{resp: resp, serverUsage: serverUsage}
}

func (a *localFirstByteAttempt) waitWithin(timeout time.Duration) localFirstByteResult {
	if timeout <= 0 {
		return a.wait()
	}
	timer := time.NewTimer(timeout)
	defer timer.Stop()
	select {
	case result := <-a.done:
		return result
	case <-timer.C:
		return localFirstByteResult{slow: true}
	}
}

func (a *localFirstByteAttempt) wait() localFirstByteResult {
	return <-a.done
}

func (a *localFirstByteAttempt) closeWhenDone() {
	go func() {
		result := <-a.done
		if result.resp != nil {
			_ = result.resp.Body.Close()
		}
	}()
}

type sseVerdict int

const (
	sseIgnore sseVerdict = iota
	sseContent
	sseError
	sseDone
)

var emptyStreamErrorData = []byte(`{"message":"the stream ended without an answer"}`)

// inspectEventStream holds back leading no-op SSE events (comments, ping,
// message_start, empty text content_block_start, response.created,
// response.in_progress, empty message response.output_item.added, empty text
// response.content_part.added, and role-only or empty-choices chat chunks) up
// to maxStreamSniffBytes until an event says something or fails. If an error
// arrives first, or the stream ends before anything is said, resp is rewritten
// in place to an HTTP 400 (context overflow) or 502 JSON error response so
// existing failover and error formatting run.
func inspectEventStream(ctx context.Context, resp *http.Response, onEvent func(eventType string, data []byte, verdict sseVerdict) bool) error {
	orig := resp.Body
	stop := context.AfterFunc(ctx, func() {
		_ = orig.Close()
	})
	defer stop()

	restore := func(held []byte) {
		if len(held) > 0 {
			resp.Body = readCloser{Reader: io.MultiReader(bytes.NewReader(held), orig), Closer: orig}
		}
	}
	cancelErr := func() error {
		if err := ctx.Err(); err != nil {
			return err
		}
		return context.Canceled
	}
	fail := func(data []byte) error {
		if !stop() {
			return cancelErr()
		}
		_ = orig.Close()
		rewriteStreamError(resp, data)
		return nil
	}

	var held []byte
	buf := make([]byte, 32<<10)
	offset := 0
	for len(held) < maxStreamSniffBytes {
		chunk := buf
		if rem := maxStreamSniffBytes - len(held); len(chunk) > rem {
			chunk = chunk[:rem]
		}
		n, readErr := orig.Read(chunk)
		if n > 0 {
			held = append(held, chunk[:n]...)
		}
		for {
			block, rest, ok := nextSSEBlock(held[offset:])
			if !ok {
				break
			}
			offset = len(held) - len(rest)
			verdict, eventType, data := classifySSEEvent(block)
			if verdict == sseError {
				return fail(data)
			}
			if verdict == sseDone {
				return fail(emptyStreamErrorData)
			}
			if onEvent != nil && !onEvent(eventType, data, verdict) {
				stop()
				restore(held)
				return nil
			}
			if verdict == sseContent {
				if readErr != nil && !errors.Is(readErr, io.EOF) {
					return readErr
				}
				if !stop() {
					return cancelErr()
				}
				restore(held)
				return nil
			}
		}
		if readErr != nil {
			if errors.Is(readErr, io.EOF) {
				if offset < len(held) {
					verdict, eventType, data := classifySSEEvent(held[offset:])
					if verdict == sseError {
						return fail(data)
					}
					if verdict == sseContent {
						if onEvent != nil {
							onEvent(eventType, data, verdict)
						}
						if !stop() {
							return cancelErr()
						}
						restore(held)
						return nil
					}
					if verdict != sseDone && onEvent != nil && !onEvent(eventType, data, verdict) {
						stop()
						restore(held)
						return nil
					}
				}
				return fail(emptyStreamErrorData)
			}
			return readErr
		}
	}
	if !stop() {
		return cancelErr()
	}
	restore(held)
	return nil
}

// nextSSEBlock splits off one SSE event terminated by an empty line.
func nextSSEBlock(buf []byte) (block, rest []byte, ok bool) {
	lineStart := 0
	for i := 0; i < len(buf); i++ {
		if buf[i] != '\n' {
			continue
		}
		line := buf[lineStart:i]
		if len(line) > 0 && line[len(line)-1] == '\r' {
			line = line[:len(line)-1]
		}
		if len(line) == 0 {
			return buf[:i+1], buf[i+1:], true
		}
		lineStart = i + 1
	}
	return nil, buf, false
}

func classifySSEEvent(block []byte) (sseVerdict, string, []byte) {
	var (
		eventType string
		dataLines [][]byte
		hasField  bool
	)
	for _, rawLine := range bytes.Split(block, []byte("\n")) {
		line := bytes.TrimSuffix(rawLine, []byte("\r"))
		if len(line) == 0 || line[0] == ':' {
			continue
		}
		hasField = true
		field, val, hasColon := bytes.Cut(line, []byte(":"))
		if !hasColon {
			val = nil
		} else if len(val) > 0 && val[0] == ' ' {
			val = val[1:]
		}
		switch string(field) {
		case "event":
			eventType = strings.TrimSpace(string(val))
		case "data":
			dataLines = append(dataLines, val)
		}
	}
	if !hasField {
		return sseIgnore, "", nil
	}
	data := bytes.TrimSpace(bytes.Join(dataLines, []byte("\n")))
	if eventType == "message" {
		eventType = "" // what an event without a name is called
	}
	if eventType == "error" || eventType == "response.failed" {
		return sseError, eventType, data
	}
	if len(data) == 0 {
		return sseIgnore, eventType, nil
	}
	if bytes.Equal(data, []byte("[DONE]")) {
		return sseDone, eventType, data
	}
	if data[0] != '{' {
		return sseContent, eventType, data
	}
	var payload struct {
		Type         string             `json:"type"`
		Error        json.RawMessage    `json:"error"`
		Choices      *[]json.RawMessage `json:"choices"`
		Usage        json.RawMessage    `json:"usage"`
		Content      json.RawMessage    `json:"content"`
		StopReason   string             `json:"stop_reason"`
		ContentBlock *sseContentBlock   `json:"content_block"`
		Item         *struct {
			Type    string        `json:"type"`
			Content []ssePartText `json:"content"`
			Summary []ssePartText `json:"summary"`
		} `json:"item"`
		Part *ssePartText `json:"part"`
	}
	if json.Unmarshal(data, &payload) != nil {
		return sseContent, eventType, data
	}
	if eventType == "" {
		eventType = payload.Type
	}
	if payload.Type == "error" || payload.Type == "response.failed" || hasStreamErrorValue(payload.Error) {
		return sseError, eventType, data
	}
	switch eventType {
	case "ping", "message_start", "response.created", "response.in_progress":
		return sseIgnore, eventType, data
	case "content_block_start":
		if payload.ContentBlock != nil && payload.ContentBlock.isEmpty() {
			return sseIgnore, eventType, data
		}
	case "response.output_item.added":
		if item := payload.Item; item != nil && (item.Type == "message" || item.Type == "reasoning") && !hasText(item.Content...) && !hasText(item.Summary...) {
			return sseIgnore, eventType, data
		}
	case "response.content_part.added", "response.reasoning_summary_part.added":
		if payload.Part != nil && !hasText(*payload.Part) {
			return sseIgnore, eventType, data
		}
	case "", "message", "usage":
		if payload.Choices == nil && len(payload.Usage) > 0 && isEmptyContent(payload.Content) && payload.StopReason == "" {
			return sseIgnore, eventType, data // a chat chunk that only counts tokens
		}
	}
	if payload.Choices != nil && isRoleOnlyChatChunk(*payload.Choices) {
		return sseIgnore, eventType, data
	}
	return sseContent, eventType, data
}

type ssePartText struct {
	Text    string `json:"text"`
	Refusal string `json:"refusal"`
}

func hasText(parts ...ssePartText) bool {
	return slices.ContainsFunc(parts, func(p ssePartText) bool { return p.Text != "" || p.Refusal != "" })
}

type sseContentBlock struct {
	Type     string `json:"type"`
	Text     string `json:"text"`
	Thinking string `json:"thinking"`
}

func (b sseContentBlock) isEmpty() bool {
	return (b.Type == "text" || b.Type == "thinking") && b.Text == "" && b.Thinking == ""
}

// isEmptyContent reports whether the content of a message, a string or a list
// of blocks, says nothing yet.
func isEmptyContent(raw json.RawMessage) bool {
	var text string
	if len(raw) == 0 || json.Unmarshal(raw, &text) == nil {
		return text == ""
	}
	var blocks []sseContentBlock
	return json.Unmarshal(raw, &blocks) == nil && !slices.ContainsFunc(blocks, func(b sseContentBlock) bool { return !b.isEmpty() })
}

func hasStreamErrorValue(raw json.RawMessage) bool {
	t := bytes.TrimSpace(raw)
	return len(t) > 0 && !bytes.Equal(t, []byte("null")) && !bytes.Equal(t, []byte("false")) && !bytes.Equal(t, []byte(`""`))
}

func isRoleOnlyChatChunk(choices []json.RawMessage) bool {
	for _, raw := range choices {
		var choice struct {
			Delta        map[string]any `json:"delta"`
			FinishReason *string        `json:"finish_reason"`
		}
		if json.Unmarshal(raw, &choice) != nil || choice.Delta == nil {
			return false
		}
		if choice.FinishReason != nil && *choice.FinishReason != "" {
			return false
		}
		for k, v := range choice.Delta {
			if k == "role" {
				continue
			}
			if !isEmptyDeltaValue(v) {
				return false
			}
		}
	}
	return true
}

func isEmptyDeltaValue(v any) bool {
	switch x := v.(type) {
	case nil:
		return true
	case string:
		return x == ""
	case []any:
		return len(x) == 0
	default:
		return false
	}
}

func rewriteStreamError(resp *http.Response, data []byte) {
	status := http.StatusBadGateway
	errType := "api_error"
	var errCode any
	msg, upstreamCode := extractStreamError(data)
	if mentionsContextOverflow(data) {
		status = http.StatusBadRequest
		errType = "invalid_request_error"
		errCode = "context_length_exceeded"
	} else if upstreamCode != "" {
		errCode = upstreamCode
	}
	if msg == "" {
		msg = extractUpstreamErrorMessage(data, status)
	}
	resp.StatusCode = status
	resp.Status = fmt.Sprintf("%d %s", status, http.StatusText(status))
	body, _ := json.Marshal(map[string]any{
		"error": map[string]any{
			"message": msg,
			"type":    errType,
			"code":    errCode,
		},
	})
	setBody(resp, body)
}

func extractStreamError(data []byte) (msg, code string) {
	var p struct {
		Message  string          `json:"message"`
		Code     string          `json:"code"`
		Error    json.RawMessage `json:"error"`
		Response struct {
			Error struct {
				Message string `json:"message"`
				Code    string `json:"code"`
			} `json:"error"`
		} `json:"response"`
	}
	if json.Unmarshal(data, &p) != nil {
		return "", ""
	}
	if len(p.Error) > 0 {
		var nested struct {
			Message string `json:"message"`
			Code    string `json:"code"`
		}
		if json.Unmarshal(p.Error, &nested) == nil && (nested.Message != "" || nested.Code != "") {
			return strings.TrimSpace(nested.Message), strings.TrimSpace(nested.Code)
		}
		var s string
		if json.Unmarshal(p.Error, &s) == nil && strings.TrimSpace(s) != "" {
			return strings.TrimSpace(s), strings.TrimSpace(p.Code)
		}
	}
	if p.Response.Error.Message != "" || p.Response.Error.Code != "" {
		return strings.TrimSpace(p.Response.Error.Message), strings.TrimSpace(p.Response.Error.Code)
	}
	return strings.TrimSpace(p.Message), strings.TrimSpace(p.Code)
}

type readCloser struct {
	io.Reader
	io.Closer
}

func isJSONResponse(header http.Header) bool {
	contentType := strings.ToLower(header.Get("content-type"))
	return strings.Contains(contentType, "application/json") || strings.Contains(contentType, "+json")
}

func setRouteHeaders(w http.ResponseWriter, route policy.Route, reason policy.Reason) {
	w.Header().Set(brand.Header("Route"), string(route))
	w.Header().Set(brand.Header("Reason"), string(reason))
}

func writeRoutedError(w http.ResponseWriter, route policy.Route, reason policy.Reason, status int, code, message, typ string) {
	setRouteHeaders(w, route, reason)
	writeError(w, status, code, message, typ)
}

func writeAnthropicRoutedError(w http.ResponseWriter, route policy.Route, reason policy.Reason, status int, message, typ string) {
	setRouteHeaders(w, route, reason)
	writeAnthropicError(w, status, message, typ)
}

func writeAnthropicError(w http.ResponseWriter, status int, message, typ string) {
	writeJSON(w, status, map[string]any{
		"type": "error",
		"error": map[string]any{
			"type":    typ,
			"message": message,
		},
	})
}

func writeError(w http.ResponseWriter, status int, code, message, typ string) {
	writeJSON(w, status, map[string]any{
		"error": map[string]any{
			"code":    code,
			"message": message,
			"type":    typ,
			"source":  brand.Active().BodyKey,
		},
	})
}

func messagesShouldUseCloudPassthrough(decision policy.Decision) bool {
	if decision.Route != policy.RouteLocal {
		return false
	}
	if decision.Reason == policy.ReasonForced || decision.AliasKey != "" {
		return false
	}
	return IsCloudClaudeModel(decision.View.Model)
}

// IsCloudClaudeModel reports whether /v1/messages sends model to the cloud
// unless an alias or the "local/" prefix says otherwise.
func IsCloudClaudeModel(model string) bool {
	model = strings.ToLower(strings.TrimSpace(model))
	if model == "" || strings.HasPrefix(model, "local/") {
		return false
	}
	return strings.HasPrefix(model, "claude-") ||
		(strings.HasPrefix(model, "anthropic/") && strings.Contains(model, "claude"))
}

func endpointSupportsModelFallback(endpoint endpointFamily) bool {
	switch endpoint {
	case endpointChatCompletions, endpointMessages, endpointResponses:
		return true
	default:
		return false
	}
}

func writeJSON(w http.ResponseWriter, status int, value any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(value)
}

type stats struct {
	inFlightLocal         expvar.Int
	burstsFull            expvar.Int
	burstsError           expvar.Int
	burstsSlow            expvar.Int
	burstsContext         expvar.Int
	burstsSkippedUnmapped expvar.Int
	forcedLocal           expvar.Int
	forcedTR              expvar.Int
	requestsTotal         expvar.Int
	catalogErrors         expvar.Int
	cloudBlockedBudget    expvar.Int
	cloudBlockedMode      expvar.Int
	cloudVerified         expvar.Int
	routes                routeStats
	chatRoutes            routeStats
	embeddingRoutes       routeStats
	messageRoutes         routeStats
	responseRoutes        routeStats
	recent                recentDecisions
}

func (s *stats) countBurst(reason policy.Reason) {
	switch reason {
	case policy.ReasonBurstFull:
		s.burstsFull.Add(1)
	case policy.ReasonBurstError:
		s.burstsError.Add(1)
	case policy.ReasonBurstSlow:
		s.burstsSlow.Add(1)
	case policy.ReasonBurstContext:
		s.burstsContext.Add(1)
	}
}

func newStats() *stats {
	return &stats{}
}

func (s *stats) countEndpointRoute(endpoint endpointFamily, route policy.Route) {
	s.routes.count(route)
	switch endpoint {
	case endpointChatCompletions:
		s.chatRoutes.count(route)
	case endpointEmbeddings:
		s.embeddingRoutes.count(route)
	case endpointMessages:
		s.messageRoutes.count(route)
	case endpointResponses:
		s.responseRoutes.count(route)
	}
}

type routeStats struct {
	local expvar.Int
	tr    expvar.Int
}

func (s *routeStats) count(route policy.Route) {
	if route == policy.RouteLocal {
		s.local.Add(1)
		return
	}
	if route == policy.RouteTrustedRouter {
		s.tr.Add(1)
	}
}

func (s *routeStats) snapshot() map[string]any {
	return map[string]any{
		"local":         s.local.Value(),
		"trustedrouter": s.tr.Value(),
	}
}

func (s *stats) snapshot() map[string]any {
	return map[string]any{
		"in_flight_local":         s.inFlightLocal.Value(),
		"bursts_full":             s.burstsFull.Value(),
		"bursts_error":            s.burstsError.Value(),
		"bursts_slow":             s.burstsSlow.Value(),
		"bursts_context":          s.burstsContext.Value(),
		"bursts_skipped_unmapped": s.burstsSkippedUnmapped.Value(),
		"forced_local":            s.forcedLocal.Value(),
		"forced_tr":               s.forcedTR.Value(),
		"requests_total":          s.requestsTotal.Value(),
		"catalog_errors":          s.catalogErrors.Value(),
		"cloud_blocked_budget":    s.cloudBlockedBudget.Value(),
		"cloud_blocked_mode":      s.cloudBlockedMode.Value(),
		"cloud_verified":          s.cloudVerified.Value(),
		"routes":                  s.routes.snapshot(),
		"endpoint_routes": map[string]any{
			string(endpointChatCompletions): s.chatRoutes.snapshot(),
			string(endpointEmbeddings):      s.embeddingRoutes.snapshot(),
			string(endpointMessages):        s.messageRoutes.snapshot(),
			string(endpointResponses):       s.responseRoutes.snapshot(),
		},
		"recent": s.recent.snapshot(recentDecisionCap),
	}
}

func (s *stats) localShare() float64 {
	local := s.routes.local.Value()
	tr := s.routes.tr.Value()
	total := local + tr
	if total == 0 {
		return 0
	}
	return float64(local) / float64(total)
}

var errCloudDisabled = errors.New("cloud disabled by -cloud=off")

type cacheState int

const (
	cacheMiss cacheState = iota
	cacheHit
	cacheFailed
)

type modelsCache struct {
	mu                sync.Mutex
	expires           time.Time
	failedUntil       time.Time
	lastErr           error
	data              []map[string]any
	hasData           bool
	fromPublicCatalog bool
	fetching          chan struct{}
}

func (c *modelsCache) peek(now time.Time, cloudOff bool) ([]map[string]any, bool, cacheState) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.hasData && now.Before(c.expires) {
		return cloneModels(c.data), c.fromPublicCatalog, cacheHit
	}
	if cloudOff || now.Before(c.failedUntil) {
		if c.hasData {
			return cloneModels(c.data), c.fromPublicCatalog, cacheFailed
		}
		return nil, false, cacheFailed
	}
	return nil, false, cacheMiss
}

func (c *modelsCache) clearFailure() {
	c.mu.Lock()
	c.failedUntil = time.Time{}
	c.lastErr = nil
	c.mu.Unlock()
}

func (s *Server) catalogRequestTimeout() time.Duration {
	if s.catalogTimeout > 0 {
		return s.catalogTimeout
	}
	return catalogTimeout
}

func (s *Server) cachedTrustedRouterModels(ctx context.Context) ([]map[string]any, error) {
	models, _, err := s.cachedTrustedRouterModelsWithSource(ctx)
	return models, err
}

func (s *Server) cachedTrustedRouterModelsWithSource(ctx context.Context) ([]map[string]any, bool, error) {
	return s.cachedModelList(ctx, &s.models, s.fetchTrustedRouterModelMaps)
}

func (s *Server) cachedPublicPriceCatalog(ctx context.Context) ([]map[string]any, bool, error) {
	return s.cachedModelList(ctx, &s.priceCatalog, func(ctx context.Context) ([]map[string]any, bool, error) {
		models, err := s.fetchControlPlaneCatalog(ctx)
		if err != nil {
			return nil, false, err
		}
		return models, true, nil
	})
}

func (s *Server) cachedModelList(ctx context.Context, cache *modelsCache, fetch func(context.Context) ([]map[string]any, bool, error)) ([]map[string]any, bool, error) {
	for {
		now := s.now()
		cache.mu.Lock()
		if cache.hasData && now.Before(cache.expires) {
			data, fromPublic := cloneModels(cache.data), cache.fromPublicCatalog
			cache.mu.Unlock()
			return data, fromPublic, nil
		}
		if s.cloudMode() == config.CloudOff {
			data, hasData, fromPublic := cloneModels(cache.data), cache.hasData, cache.fromPublicCatalog
			cache.mu.Unlock()
			if hasData {
				return data, fromPublic, nil
			}
			return nil, false, errCloudDisabled
		}
		if now.Before(cache.failedUntil) {
			data, hasData, fromPublic, lastErr := cloneModels(cache.data), cache.hasData, cache.fromPublicCatalog, cache.lastErr
			cache.mu.Unlock()
			if hasData {
				return data, fromPublic, nil
			}
			return nil, false, lastErr
		}
		if wait := cache.fetching; wait != nil {
			cache.mu.Unlock()
			select {
			case <-wait:
				continue
			case <-ctx.Done():
				return nil, false, ctx.Err()
			}
		}
		wait := make(chan struct{})
		cache.fetching = wait
		stale, hasStale, staleFromPublic := cloneModels(cache.data), cache.hasData, cache.fromPublicCatalog
		cache.mu.Unlock()

		fetchCtx, cancel := context.WithTimeout(ctx, s.catalogRequestTimeout())
		data, fromPublic, err := fetch(fetchCtx)
		cancel()

		cache.mu.Lock()
		cache.fetching = nil
		close(wait)
		if err != nil {
			if ctx.Err() == nil {
				cache.failedUntil = s.now().Add(time.Minute)
				cache.lastErr = err
			}
			cache.mu.Unlock()
			if s.stats != nil && !errors.Is(ctx.Err(), context.Canceled) { // cancelled: no longer needed
				s.stats.catalogErrors.Add(1)
			}
			if hasStale {
				return stale, staleFromPublic, nil
			}
			return nil, false, err
		}
		cache.data = cloneModels(data)
		cache.expires = s.now().Add(time.Minute)
		cache.failedUntil = time.Time{}
		cache.lastErr = nil
		cache.hasData = true
		cache.fromPublicCatalog = fromPublic
		cache.mu.Unlock()
		return data, fromPublic, nil
	}
}

func (s *Server) fetchTrustedRouterModelMaps(ctx context.Context) ([]map[string]any, bool, error) {
	if s.tr != nil {
		models, err := s.tr.Models(ctx)
		if err == nil {
			return models, false, nil
		}
		if !errors.Is(err, upstream.ErrNoModelList) {
			return nil, false, err
		}
	}
	// An upstream without a model list still gets prices from the public
	// catalog, which needs no credentials and is sent none.
	models, err := s.fetchControlPlaneCatalog(ctx)
	if err != nil {
		return nil, false, err
	}
	return models, true, nil
}

func (s *Server) fetchControlPlaneCatalog(ctx context.Context) ([]map[string]any, error) {
	ctx, cancel := context.WithTimeout(ctx, s.catalogRequestTimeout())
	defer cancel()

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, s.catalogModelsURL(), nil)
	if err != nil {
		return nil, err
	}
	resp, err := s.catalogClient().Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 64<<10))
		return nil, fmt.Errorf("trustedrouter catalog status %d", resp.StatusCode)
	}
	return upstream.DecodeModels(resp.Body)
}

func (s *Server) catalogClient() *http.Client {
	if s.catalog != nil {
		return s.catalog
	}
	return &http.Client{Timeout: catalogTimeout}
}

func (s *Server) catalogModelsURL() string {
	baseURL := strings.TrimRight(strings.TrimSpace(s.cfg.TRCatalogURL), "/")
	if baseURL == "" {
		baseURL = config.DefaultTRCatalogURL
	}
	return baseURL + catalogModelsPath
}

// localModels lists every local server's models, each both bare and with the
// "local/" prefix that pins a request to local. An unreachable server is
// skipped rather than failing the whole list.
func (s *Server) localModels(ctx context.Context, pool *localPool) []map[string]any {
	perServer := make([][]map[string]any, len(pool.backends))
	var wg sync.WaitGroup
	for i, backend := range pool.backends {
		wg.Add(1)
		go func() {
			defer wg.Done()
			models, err := fetchLocalModels(ctx, backend.upstream)
			if err == nil {
				perServer[i] = models
			}
		}()
	}
	wg.Wait()
	seen := make(map[string]struct{})
	var out []map[string]any
	for _, models := range perServer {
		for _, model := range models {
			id, _ := model["id"].(string)
			if _, dup := seen[id]; dup || id == "" {
				continue
			}
			seen[id] = struct{}{}
			bare := cloneModel(model)
			bare["owned_by"] = "local"
			if _, ok := bare["object"]; !ok {
				bare["object"] = "model"
			}
			prefixed := cloneModel(bare)
			prefixed["id"] = "local/" + id
			out = append(out, bare, prefixed)
		}
	}
	return out
}

func fetchLocalModels(ctx context.Context, local *upstream.Local) ([]map[string]any, error) {
	ctx, cancel := context.WithTimeout(ctx, localModelsTimeout)
	defer cancel()
	resp, err := local.Models(ctx)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 400 {
		return nil, fmt.Errorf("local models status %d", resp.StatusCode)
	}
	return upstream.DecodeModels(resp.Body)
}

func fetchLocalModelIDs(ctx context.Context, local *upstream.Local) ([]string, error) {
	models, err := fetchLocalModels(ctx, local)
	if err != nil {
		return nil, err
	}
	ids := make([]string, 0, len(models))
	for _, model := range models {
		if id, _ := model["id"].(string); id != "" {
			ids = append(ids, id)
		}
	}
	return ids, nil
}

func aliasModels(aliases map[string]string) []map[string]any {
	if len(aliases) == 0 {
		return nil
	}
	keys := make([]string, 0, len(aliases))
	for key := range aliases {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	out := make([]map[string]any, 0, len(keys))
	for _, key := range keys {
		out = append(out, map[string]any{
			"id":       key,
			"object":   "model",
			"owned_by": brand.Active().BodyKey + "-alias",
			"metadata": map[string]any{
				"local_target": aliases[key],
			},
		})
	}
	return out
}

func cloneModels(in []map[string]any) []map[string]any {
	if len(in) == 0 {
		return nil
	}
	out := make([]map[string]any, len(in))
	for i := range in {
		out[i] = cloneModel(in[i])
	}
	return out
}

func cloneModel(in map[string]any) map[string]any {
	out := make(map[string]any, len(in))
	for key, value := range in {
		out[key] = value
	}
	return out
}
