package proxy

import (
	"context"
	"encoding/json"
	"math"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/Lore-Hex/AllRouter/internal/config"
	"github.com/Lore-Hex/AllRouter/internal/policy"
)

const (
	// Reject catalog prices above $1M/token (or negative/NaN/Inf) so broken
	// catalog data cannot saturate or drive the spend accumulator negative.
	maxTokenPriceUSD  = 1e6
	maxPendingPricing = 256
)

// asyncPricer runs background price lookups serially so answers and local slots
// never wait on catalog fetches, while bounding queued work.
type asyncPricer struct {
	mu      sync.Mutex
	queue   []func()
	running bool
	done    chan struct{}
}

func (p *asyncPricer) enqueue(fn func()) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	if len(p.queue) >= maxPendingPricing {
		return false
	}
	p.queue = append(p.queue, fn)
	if !p.running {
		p.running, p.done = true, make(chan struct{})
		go p.run()
	}
	return true
}

func (p *asyncPricer) run() {
	for {
		p.mu.Lock()
		if len(p.queue) == 0 {
			p.running, p.queue = false, nil
			close(p.done)
			p.mu.Unlock()
			return
		}
		fn := p.queue[0]
		p.queue[0], p.queue = nil, p.queue[1:]
		p.mu.Unlock()
		fn()
	}
}

func (p *asyncPricer) wait() {
	p.mu.Lock()
	done := p.done
	p.mu.Unlock()
	if done != nil {
		<-done
	}
}

func (s *Server) localSavingsPrice(ctx context.Context, decision policy.Decision) priceQuote {
	quote, _ := s.resolveQuote(ctx, s.pricingCandidates(usageOutcome{route: policy.RouteLocal, decision: decision}), true)
	return quote
}

func (s *Server) pricingCandidates(out usageOutcome) []string {
	if out.route == policy.RouteTrustedRouter {
		var models []string
		for _, model := range []string{out.capture.Model, out.fallbackModel} {
			model = strings.TrimSpace(model)
			if model != "" && !slices.Contains(models, model) {
				models = append(models, model)
			}
		}
		return models
	}
	candidates := []string{out.decision.AliasKey, out.decision.View.Model}
	if out.endpoint != endpointEmbeddings {
		candidates = append(candidates, s.cfg.SavingsReference)
	}
	var models []string
	for _, model := range candidates {
		model = strings.TrimSpace(model)
		if model != "" && !strings.HasPrefix(model, "local/") && !slices.Contains(models, model) {
			models = append(models, model)
		}
	}
	return models
}

// resolveQuote returns the first priced model in models. When fetch is false it
// checks only in-memory caches and returns ready=false if a lookup is needed.
func (s *Server) resolveQuote(ctx context.Context, models []string, fetch bool) (priceQuote, bool) {
	if len(models) == 0 {
		return priceQuote{}, true
	}
	now, cloudOff := s.now(), s.cloudMode() == config.CloudOff
	get := func(c *modelsCache, load func(context.Context) ([]map[string]any, bool, error)) ([]map[string]any, bool, bool) {
		if !fetch {
			list, fromPublic, state := c.peek(now, cloudOff)
			return list, fromPublic, state != cacheMiss
		}
		list, fromPublic, _ := load(context.WithoutCancel(ctx))
		return list, fromPublic, true
	}
	list, fromPublic, ready := get(&s.models, s.cachedTrustedRouterModelsWithSource)
	if !ready {
		return priceQuote{}, false
	}
	for _, model := range models {
		if quote, ok := findModelPrice(list, model); ok {
			return quote, true
		}
	}
	if fromPublic || s.tr == nil {
		return priceQuote{}, true
	}
	publicList, _, ready := get(&s.priceCatalog, s.cachedPublicPriceCatalog)
	if !ready {
		return priceQuote{}, false
	}
	for _, model := range models {
		if quote, ok := findModelPrice(publicList, model); ok {
			return quote, true
		}
	}
	return priceQuote{}, true
}

func findModelPrice(models []map[string]any, model string) (priceQuote, bool) {
	exact := func(target string) (priceQuote, bool) {
		for _, entry := range models {
			if id, _ := entry["id"].(string); id == target {
				if quote, ok := priceFromModel(entry); ok {
					quote.Reference = id
					return quote, true
				}
			}
		}
		return priceQuote{}, false
	}
	if quote, ok := exact(model); ok {
		return quote, true
	}
	base := stripCloudModelSuffix(model)
	if base != model {
		if quote, ok := exact(base); ok {
			return quote, true
		}
	}
	want, ok := plainClaudeName(base)
	if !ok {
		return priceQuote{}, false
	}
	for _, entry := range models {
		id, _ := entry["id"].(string)
		if got, ok := plainClaudeName(id); ok && got == want {
			if quote, ok := priceFromModel(entry); ok {
				quote.Reference = id
				return quote, true
			}
		}
	}
	return priceQuote{}, false
}

// plainClaudeName turns Anthropic's dotted, prefixed, or dated Claude names
// into one comparable form (for example anthropic/claude-sonnet-5.6 and
// claude-sonnet-5-6-20260930 both become claude-sonnet-5-6).
func plainClaudeName(model string) (string, bool) {
	s := strings.ToLower(strings.TrimSpace(model))
	s = strings.TrimPrefix(s, "anthropic/")
	if !strings.HasPrefix(s, "claude-") {
		return "", false
	}
	s = strings.ReplaceAll(s, ".", "-")
	if len(s) > len("claude-")+9 && s[len(s)-9] == '-' && isEightDigits(s[len(s)-8:]) {
		s = s[:len(s)-9]
	}
	return s, true
}

func isEightDigits(s string) bool {
	if len(s) != 8 {
		return false
	}
	for i := range 8 {
		if s[i] < '0' || s[i] > '9' {
			return false
		}
	}
	return true
}

func modelsHavePrices(models []map[string]any) bool {
	return slices.ContainsFunc(models, func(entry map[string]any) bool {
		_, ok := priceFromModel(entry)
		return ok
	})
}

func priceFromModel(entry map[string]any) (priceQuote, bool) {
	pricing, _ := entry["pricing"].(map[string]any)
	prompt, pOK := priceMicroPerToken(pricing, entry, "prompt", "prompt_max", "prompt_usd_per_mtok", "input_usd_per_mtok", "input_price_per_mtok")
	completion, cOK := priceMicroPerToken(pricing, entry, "completion", "completion_max", "completion_usd_per_mtok", "output_usd_per_mtok", "output_price_per_mtok")
	if !pOK || !cOK {
		return priceQuote{}, false
	}
	cacheRead, hasCacheRead := numericField(pricing, "input_cache_read")
	return priceQuote{
		PromptMicroPerToken:     prompt,
		CacheReadMicroPerToken:  cacheRead * 1_000_000,
		HasCacheReadPrice:       hasCacheRead,
		CompletionMicroPerToken: completion,
		Priced:                  true,
	}, true
}

func priceMicroPerToken(pricing, entry map[string]any, tokenKey, maxTokenKey string, perMTokKeys ...string) (float64, bool) {
	for _, key := range perMTokKeys {
		if v, ok := numericField(pricing, key); ok {
			return v, true
		}
		if v, ok := numericField(entry, key); ok {
			return v, true
		}
	}
	for _, key := range []string{tokenKey, maxTokenKey} {
		if v, ok := numericField(pricing, key); ok {
			return v * 1_000_000, true
		}
	}
	return 0, false
}

func usableTokenPrice(value float64) (float64, bool) {
	if math.IsNaN(value) || math.IsInf(value, 0) || value < 0 || value > maxTokenPriceUSD {
		return 0, false
	}
	return value, true
}

func numericField(fields map[string]any, key string) (float64, bool) {
	if fields == nil {
		return 0, false
	}
	var raw string
	switch v := fields[key].(type) {
	case float64:
		return usableTokenPrice(v)
	case int:
		return usableTokenPrice(float64(v))
	case int64:
		return usableTokenPrice(float64(v))
	case json.Number:
		raw = string(v)
	case string:
		raw = v
	default:
		return 0, false
	}
	parsed, err := strconv.ParseFloat(strings.TrimSpace(raw), 64)
	if err != nil {
		return 0, false
	}
	return usableTokenPrice(parsed)
}
