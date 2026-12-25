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
	quote, _ := s.resolveQuote(ctx, s.pricingCandidates(policy.RouteLocal, decision, ""), true)
	return quote
}

func (s *Server) pricingCandidates(route policy.Route, decision policy.Decision, cloudModel string) []string {
	if route == policy.RouteTrustedRouter {
		if model := strings.TrimSpace(cloudModel); model != "" {
			return []string{model}
		}
		return nil
	}
	var out []string
	for _, model := range []string{decision.AliasKey, decision.View.Model, s.cfg.SavingsReference} {
		model = strings.TrimSpace(model)
		if model != "" && !strings.HasPrefix(model, "local/") && !slices.Contains(out, model) {
			out = append(out, model)
		}
	}
	return out
}

// resolveQuote returns the first priced model in models. When fetch is false it
// checks only in-memory caches and returns ready=false if a lookup is needed.
func (s *Server) resolveQuote(ctx context.Context, models []string, fetch bool) (priceQuote, bool) {
	for _, model := range models {
		quote, ready := s.modelQuote(ctx, model, fetch)
		if !ready {
			return priceQuote{}, false
		}
		if quote.Priced {
			return quote, true
		}
	}
	return priceQuote{}, true
}

func (s *Server) modelQuote(ctx context.Context, model string, fetch bool) (priceQuote, bool) {
	model = strings.TrimSpace(model)
	if model == "" {
		return priceQuote{}, true
	}
	now, cloudOff := s.now(), s.cloudMode() == config.CloudOff
	get := func(c *modelsCache, load func(context.Context) ([]map[string]any, bool, error)) ([]map[string]any, bool, bool) {
		if !fetch {
			models, fromPublic, state := c.peek(now, cloudOff)
			return models, fromPublic, state != cacheMiss
		}
		models, fromPublic, _ := load(context.WithoutCancel(ctx))
		return models, fromPublic, true
	}
	models, fromPublic, ready := get(&s.models, s.cachedTrustedRouterModelsWithSource)
	if !ready {
		return priceQuote{}, false
	}
	if quote, ok := findModelPrice(models, model); ok {
		return quote, true
	}
	if fromPublic || s.tr == nil {
		return priceQuote{}, true
	}
	publicModels, _, ready := get(&s.priceCatalog, s.cachedPublicPriceCatalog)
	if !ready {
		return priceQuote{}, false
	}
	quote, _ := findModelPrice(publicModels, model)
	return quote, true
}

func findModelPrice(models []map[string]any, model string) (priceQuote, bool) {
	for _, entry := range models {
		if id, _ := entry["id"].(string); id == model {
			if quote, ok := priceFromModel(entry); ok {
				quote.Reference = id
				return quote, true
			}
			return priceQuote{}, false
		}
	}
	return priceQuote{}, false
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
	return priceQuote{PromptMicroPerToken: prompt, CompletionMicroPerToken: completion, Priced: true}, true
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
