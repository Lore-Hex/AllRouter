package proxy

import (
	"context"
	"sync"
	"time"

	"github.com/Lore-Hex/AllRouter/internal/config"
	"github.com/Lore-Hex/AllRouter/internal/localinfo"
	"github.com/Lore-Hex/AllRouter/internal/upstream"
)

const (
	// breakerBaseDelay is how long a local server is skipped after one failed
	// connection. It doubles per consecutive failure up to breakerMaxDelay.
	breakerBaseDelay = 2 * time.Second
	breakerMaxDelay  = 30 * time.Second
	localModelsTTL   = 30 * time.Second
	// localModelsMinAge keeps repeated requests for an unknown model, or while
	// the servers are full, from asking every server for its list each time.
	localModelsMinAge = 2 * time.Second
)

type localSlotResult int

const (
	localSlotAcquired localSlotResult = iota
	localSlotFull
	localSlotCanceled
	// localSlotDown means every usable local server recently refused
	// connections, so waiting for one is pointless.
	localSlotDown
	// localSlotNoModel means every local server is known not to have the model.
	localSlotNoModel
)

// localBackend is one local OpenAI-compatible server with its own capacity.
type localBackend struct {
	upstream *upstream.Local
	capacity int
	missing  sync.Map // endpointFamily -> time.Time it was found missing

	// Guarded by localPool.mu.
	inFlight    int
	failures    int
	openUntil   time.Time
	models      map[string]struct{} // by canonical name
	modelsAt    time.Time
	refreshed   chan struct{} // not nil while a refresh runs; closed when it ends
	modelsKnown bool
}

// hasModel reports whether b lists model, with or without ":latest".
func (b *localBackend) hasModel(model string) bool {
	_, ok := b.models[localinfo.CanonicalName(model)]
	return ok
}

func (b *localBackend) setModelsLocked(ids []string, at time.Time) {
	b.models = make(map[string]struct{}, len(ids))
	for _, id := range ids {
		b.models[localinfo.CanonicalName(id)] = struct{}{}
	}
	b.modelsAt = at
	b.modelsKnown = true
}

// localPool spreads requests over local servers. It prefers a server that is
// known to have the model, then the one with the most free capacity.
type localPool struct {
	mu       sync.Mutex
	backends []*localBackend
	// next is the round-robin cursor used to break ties among equal servers.
	next int
	// changed is closed and replaced whenever a slot frees up or a server
	// answers again, waking waiters.
	changed chan struct{}
	now     func() time.Time
}

func newLocalPool(capacity int, upstreams ...*upstream.Local) *localPool {
	pool := &localPool{changed: make(chan struct{}), now: time.Now}
	seen := make(map[string]bool, len(upstreams))
	for _, up := range upstreams {
		if up == nil || seen[up.BaseURL()] {
			continue
		}
		seen[up.BaseURL()] = true
		pool.backends = append(pool.backends, &localBackend{upstream: up, capacity: capacity})
	}
	return pool
}

func (p *localPool) capacity() int {
	total := 0
	for _, backend := range p.backends {
		total += backend.capacity
	}
	return total
}

// acquire reserves a slot on the best server for model, waiting up to wait for
// one to free up. Servers in skip were already tried for this request. With
// ignoreBreaker, servers that recently refused connections are tried anyway;
// callers set it when there is no cloud route to use instead.
func (p *localPool) acquire(ctx context.Context, model string, wait time.Duration, skip map[*localBackend]bool, ignoreBreaker bool) (*localBackend, localSlotResult) {
	var timeout <-chan time.Time
	if wait > 0 {
		timer := time.NewTimer(wait)
		defer timer.Stop()
		timeout = timer.C
	}
	for {
		if ctx.Err() != nil {
			return nil, localSlotCanceled
		}
		p.mu.Lock()
		now := p.now()
		backend, result := p.pickLocked(now, model, skip, ignoreBreaker)
		if backend != nil {
			backend.inFlight++
		}
		changed := p.changed
		reopened := p.reopenedLocked(now, skip)
		p.mu.Unlock()
		if backend != nil || result == localSlotDown || result == localSlotNoModel || wait <= 0 {
			return backend, result
		}
		select {
		case <-changed:
		case <-reopened:
		case <-timeout:
			return nil, localSlotFull
		case <-ctx.Done():
			return nil, localSlotCanceled
		}
	}
}

// reopenedLocked fires when the next resting server may be tried again.
func (p *localPool) reopenedLocked(now time.Time, skip map[*localBackend]bool) <-chan time.Time {
	var soonest time.Duration
	for _, backend := range p.backends {
		if wait := backend.openUntil.Sub(now); wait > 0 && !skip[backend] && (soonest == 0 || wait < soonest) {
			soonest = wait
		}
	}
	if soonest == 0 {
		return nil
	}
	return time.After(soonest)
}

type backendRank int

// Ranks are ordered so every healthy server beats every resting one.
const (
	rankHealthyHasModel backendRank = iota
	rankHealthyUnknown
	rankRestingHasModel
	rankRestingUnknown
	rankExcluded
)

func (p *localPool) rankLocked(backend *localBackend, model string, now time.Time) backendRank {
	var rank backendRank
	switch {
	case len(p.backends) == 1 || model == "" || (backend.modelsKnown && backend.hasModel(model)):
		rank = rankHealthyHasModel
	case !backend.modelsKnown:
		rank = rankHealthyUnknown
	default:
		return rankExcluded
	}
	if now.Before(backend.openUntil) {
		return rank + rankRestingHasModel
	}
	return rank
}

func (p *localPool) pickLocked(now time.Time, model string, skip map[*localBackend]bool, ignoreBreaker bool) (*localBackend, localSlotResult) {
	n := len(p.backends)
	if n == 0 {
		return nil, localSlotDown
	}
	start := p.next % n
	bestSeen, bestRank := rankExcluded, rankExcluded
	var best *localBackend
	bestIdx := -1
	sawEligible := false

	for off := 0; off < n; off++ {
		i := (start + off) % n
		b := p.backends[i]
		if skip[b] {
			continue
		}
		rank := p.rankLocked(b, model, now)
		if rank == rankExcluded {
			continue
		}
		sawEligible = true
		if rank >= rankRestingHasModel && !ignoreBreaker {
			continue
		}
		if rank < bestSeen {
			bestSeen = rank
		}
		if b.inFlight < b.capacity && (best == nil || rank < bestRank ||
			(rank == bestRank && b.inFlight*best.capacity < best.inFlight*b.capacity)) {
			best, bestRank, bestIdx = b, rank, i
		}
	}
	// A resting server is taken only when no healthy one was seen.
	if best != nil && (bestRank < rankRestingHasModel || bestSeen >= rankRestingHasModel) {
		p.next = (bestIdx + 1) % n
		return best, localSlotAcquired
	}
	if bestSeen < rankExcluded {
		return nil, localSlotFull
	}
	if !sawEligible && len(skip) == 0 {
		return nil, localSlotNoModel
	}
	return nil, localSlotDown
}

// SeedLocalModels records model lists already fetched at startup so the first
// request can pick the right server without waiting for a background refresh.
func (s *Server) SeedLocalModels(modelsByURL map[string][]string) {
	if pool := s.localPool(); pool != nil && len(modelsByURL) > 0 {
		pool.seedModels(modelsByURL)
	}
}

func (p *localPool) seedModels(modelsByURL map[string][]string) {
	normalized := make(map[string][]string, len(modelsByURL))
	for rawURL, ids := range modelsByURL {
		if norm, err := upstream.NormalizeOpenAIBase(rawURL); err == nil {
			rawURL = norm
		}
		normalized[rawURL] = ids
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	now := p.now()
	for _, backend := range p.backends {
		if ids, ok := normalized[backend.upstream.BaseURL()]; ok {
			backend.setModelsLocked(ids, now)
		}
	}
}

func (p *localPool) release(backend *localBackend) {
	p.mu.Lock()
	backend.inFlight--
	p.wakeLocked()
	p.mu.Unlock()
}

// wakeLocked lets every waiting request look at the servers again.
func (p *localPool) wakeLocked() {
	close(p.changed)
	p.changed = make(chan struct{})
}

// connected closes the breaker after any response, even an error status: the
// server is reachable.
func (p *localPool) connected(backend *localBackend) {
	p.mu.Lock()
	recovered := backend.failures > 0
	backend.failures = 0
	backend.openUntil = time.Time{}
	if recovered {
		p.wakeLocked()
	}
	p.mu.Unlock()
	if recovered {
		logf("local: %s is reachable again", config.DisplayURL(backend.upstream.BaseURL()))
	}
}

func (p *localPool) connectFailed(backend *localBackend) {
	p.mu.Lock()
	now := p.now()
	// Concurrent failures during one outage share a single pause step.
	if now.Before(backend.openUntil) {
		p.mu.Unlock()
		return
	}
	delay := breakerMaxDelay
	if backend.failures < 4 {
		delay = min(breakerBaseDelay<<backend.failures, breakerMaxDelay)
	}
	first := backend.failures == 0
	backend.failures++
	backend.openUntil = now.Add(delay)
	p.mu.Unlock()
	if first {
		logf("local: %s refused a connection; preferring other routes until it answers", config.DisplayURL(backend.upstream.BaseURL()))
	}
}

// refreshModels updates, in the background, the model lists older than maxAge
// that steer requests between several servers; a single server needs none. The
// returned function waits for the updates that are running.
func (p *localPool) refreshModels(maxAge time.Duration, fetch func(context.Context, *upstream.Local) ([]string, error)) (wait func(context.Context)) {
	if len(p.backends) < 2 {
		return func(context.Context) {}
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	now := p.now()
	var running []<-chan struct{}
	for _, backend := range p.backends {
		if backend.refreshed != nil {
			running = append(running, backend.refreshed)
			continue
		}
		if !backend.modelsAt.IsZero() && now.Sub(backend.modelsAt) < maxAge {
			continue
		}
		refreshed := make(chan struct{})
		backend.refreshed = refreshed
		running = append(running, refreshed)
		go func() {
			defer close(refreshed)
			ctx, cancel := context.WithTimeout(context.Background(), localModelsTimeout)
			defer cancel()
			ids, err := fetch(ctx, backend.upstream)
			p.mu.Lock()
			defer p.mu.Unlock()
			backend.refreshed = nil
			if err != nil {
				backend.modelsAt = p.now()
				backend.modelsKnown = false
				return
			}
			backend.setModelsLocked(ids, p.now())
		}()
	}
	return func(ctx context.Context) {
		for _, refreshed := range running {
			select {
			case <-refreshed:
			case <-ctx.Done():
				return
			}
		}
	}
}

type localServerStatus struct {
	URL       string `json:"url"`
	InFlight  int    `json:"in_flight"`
	Capacity  int    `json:"capacity"`
	Reachable bool   `json:"reachable"`
}

func (p *localPool) snapshot() []localServerStatus {
	p.mu.Lock()
	defer p.mu.Unlock()
	out := make([]localServerStatus, 0, len(p.backends))
	for _, backend := range p.backends {
		out = append(out, localServerStatus{
			URL:       config.DisplayURL(backend.upstream.BaseURL()),
			InFlight:  backend.inFlight,
			Capacity:  backend.capacity,
			Reachable: backend.failures == 0,
		})
	}
	return out
}
