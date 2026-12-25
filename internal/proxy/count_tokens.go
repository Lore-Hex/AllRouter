package proxy

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"strings"

	"github.com/Lore-Hex/AllRouter/internal/anthropic"
	"github.com/Lore-Hex/AllRouter/internal/policy"
)

const (
	countTokensPath         = "/v1/messages/count_tokens"
	countTokensLocalPath    = "/messages/count_tokens"
	imageTokenEstimate      = 1600
	perMessageTokenOverhead = 4
)

// handleCountTokens answers POST /v1/messages/count_tokens. Claude Code uses
// this to decide when to compact, so it falls back to a local estimate rather
// than failing, never takes a local model slot, never counts in savings, and
// never calls the cloud.
func (s *Server) handleCountTokens(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeAnthropicRoutedError(w, s.defaultRoute(), policy.ReasonPolicy, http.StatusMethodNotAllowed, "method not allowed", "invalid_request_error")
		return
	}

	raw, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxInboundBodyBytes))
	if err != nil {
		writeAnthropicRoutedError(w, s.defaultRoute(), policy.ReasonPolicy, http.StatusBadRequest, err.Error(), "invalid_request_error")
		return
	}

	reply := func(route policy.Route, reason policy.Reason, tokens int64) {
		setRouteHeaders(w, route, reason)
		writeJSON(w, http.StatusOK, map[string]int64{"input_tokens": tokens})
	}

	pool := s.localPool()
	decision, err := policy.Decide(raw, pool != nil, s.tr != nil, policy.Options{
		Aliases:            s.cfg.Aliases,
		BurstFallbackModel: s.cfg.BurstFallbackModel,
		CloudHasModel:      s.cloudKnowsModel,
	})
	if err != nil {
		var configErr *policy.ConfigError
		if errors.As(err, &configErr) {
			// A missing upstream should not break compaction checks.
			reply(configErr.Route, policy.ReasonPolicy, estimateAnthropicInputTokens(raw))
			return
		}
		writeAnthropicRoutedError(w, s.defaultRoute(), policy.ReasonPolicy, http.StatusBadRequest, err.Error(), "invalid_request_error")
		return
	}
	if messagesShouldUseCloudPassthrough(decision) {
		decision.Route = policy.RouteTrustedRouter
		decision.Reason = policy.ReasonPolicy
	}

	if decision.Route == policy.RouteLocal && pool != nil {
		if tokens, ok := s.tryLocalCountTokens(r.Context(), r.Header, decision, pool); ok {
			reply(policy.RouteLocal, decision.Reason, tokens)
			return
		}
	}
	reply(decision.Route, decision.Reason, estimateAnthropicInputTokens(raw))
}

// tryLocalCountTokens asks a local server's own /messages/count_tokens without
// acquiring a concurrency slot. Backends that lack the endpoint are remembered
// via markMissing so later calls estimate immediately.
func (s *Server) tryLocalCountTokens(ctx context.Context, header http.Header, decision policy.Decision, pool *localPool) (int64, bool) {
	nativeBody, _, err := anthropic.Prepare(decision.LocalBody)
	if err != nil {
		return 0, false
	}

	for _, backend := range countTokensCandidates(pool, decision.LocalModel) {
		reqCtx, cancel := context.WithTimeout(ctx, localModelsTimeout)
		resp, err := backend.upstream.Post(reqCtx, countTokensLocalPath, nativeBody, header)
		if err != nil {
			if reqCtx.Err() == nil {
				pool.connectFailed(backend)
			}
			cancel()
			if ctx.Err() != nil {
				return 0, false
			}
			continue
		}
		pool.connected(backend)
		body, readErr := io.ReadAll(io.LimitReader(resp.Body, max404SniffBytes))
		_ = resp.Body.Close()
		cancel()
		if readErr != nil {
			continue
		}

		switch resp.StatusCode {
		case http.StatusOK:
			if bytes.Contains(body, []byte("Unexpected endpoint")) {
				backend.markMissing(endpointCountTokens)
				continue
			}
			var result struct {
				InputTokens *int64 `json:"input_tokens"`
			}
			if json.Unmarshal(body, &result) == nil && result.InputTokens != nil && *result.InputTokens >= 0 {
				return *result.InputTokens, true
			}
		case http.StatusNotFound, http.StatusMethodNotAllowed, http.StatusNotImplemented:
			if !bodyMentionsModelNotFound(body, localModelName(decision)) {
				backend.markMissing(endpointCountTokens)
			}
		}
	}
	return 0, false
}

func countTokensCandidates(pool *localPool, model string) []*localBackend {
	pool.mu.Lock()
	defer pool.mu.Unlock()
	now := pool.now()
	var preferred, fallback []*localBackend
	for _, backend := range pool.backends {
		if !backend.speaks(endpointCountTokens) {
			continue
		}
		switch pool.rankLocked(backend, model, now) {
		case rankHealthyHasModel:
			preferred = append(preferred, backend)
		case rankHealthyUnknown:
			fallback = append(fallback, backend)
		}
	}
	return append(preferred, fallback...)
}

type tokenEstimator struct {
	asciiBytes    int64
	nonASCIIChars int64
	messages      int64
	images        int64
}

func (e *tokenEstimator) addText(s string) {
	for _, r := range s {
		if r < 128 {
			e.asciiBytes++
		} else {
			e.nonASCIIChars++
		}
	}
}

func (e *tokenEstimator) addJSON(v any) {
	if v == nil {
		return
	}
	if b, err := json.Marshal(v); err == nil {
		e.addText(string(b))
	}
}

// total is a conservative estimate: 1 token per 3.5 ASCII bytes, 1 per 1.5
// non-ASCII runes, 4 per message, and a fixed 1600 per image.
func (e *tokenEstimator) total() int64 {
	textTokens := float64(e.asciiBytes)/3.5 + float64(e.nonASCIIChars)/1.5
	return int64(math.Ceil(textTokens)) + e.messages*perMessageTokenOverhead + e.images*imageTokenEstimate
}

// estimateAnthropicInputTokens estimates the input tokens of a Messages
// request, for compaction checks and cut-off cloud answers.
func estimateAnthropicInputTokens(raw []byte) int64 {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var req map[string]any
	if err := dec.Decode(&req); err != nil || req == nil {
		return 0
	}

	var est tokenEstimator
	est.addContent(req["system"])
	if msgs, ok := req["messages"].([]any); ok {
		for _, item := range msgs {
			est.messages++
			if m, ok := item.(map[string]any); ok {
				est.addContent(m["content"])
			}
		}
	}
	if tools, ok := req["tools"].([]any); ok {
		for _, item := range tools {
			if m, ok := item.(map[string]any); ok {
				est.addText(stringField(m, "name"))
				est.addText(stringField(m, "description"))
				est.addJSON(m["input_schema"])
			}
		}
	}
	return est.total()
}

func (e *tokenEstimator) addContent(v any) {
	switch val := v.(type) {
	case string:
		e.addText(val)
	case []any:
		for _, item := range val {
			e.addContent(item)
		}
	case map[string]any:
		e.addBlock(val)
	}
}

func (e *tokenEstimator) addBlock(m map[string]any) {
	switch stringField(m, "type") {
	case "text":
		e.addText(stringField(m, "text"))
	case "thinking":
		e.addText(stringField(m, "thinking"))
	case "image":
		// Images cost a fixed token budget; never count base64 bytes as text.
		e.images++
	case "document":
		src, _ := m["source"].(map[string]any)
		switch stringField(src, "type") {
		case "text":
			e.addText(stringField(src, "data"))
		case "content":
			e.addContent(src["content"])
		case "base64":
			if strings.HasPrefix(strings.ToLower(strings.TrimSpace(stringField(src, "media_type"))), "text/") {
				if decoded, err := base64.StdEncoding.DecodeString(stringField(src, "data")); err == nil {
					e.addText(string(decoded))
				}
			} else {
				// Never count binary base64 payloads as text.
				e.images++
			}
		}
	case "tool_use":
		e.addText(stringField(m, "name"))
		e.addJSON(m["input"])
	case "tool_result":
		e.addContent(m["content"])
	case "redacted_thinking":
		// Opaque ciphertext; do not count base64 payload.
	default:
		e.addText(stringField(m, "text"))
	}
}

func stringField(m map[string]any, key string) string {
	s, _ := m[key].(string)
	return s
}
