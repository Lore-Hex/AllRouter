package proxy

import (
	"context"
	"sync"
	"time"

	"github.com/Lore-Hex/AllRouter/internal/upstream"
)

const (
	// breakerBaseDelay is how long a local server is skipped after one failed
	// connection. It doubles per consecutive failure up to breakerMaxDelay.
	breakerBaseDelay = 2 * time.Second
	breakerMaxDelay  = 30 * time.Second
	localModelsTTL   = 30 * time.Second
)

type localSlotResult int

const (
	localSlotAcquired localSlotResult = iota
	localSlotFull
	localSlotCanceled
	// localSlotDown means every usable local server recently refused
	// connections, so waiting for one is pointless.
	localSlotDown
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
	models      map[string]struct{}
	modelsAt    time.Time
	refreshing  bool
	modelsKnown bool
}

// localPool spreads requests over local servers. It prefers a server that is
// known to have the model, then the one with the most free capacity.
type localPool struct {
	mu       sync.Mutex
	backends []*localBackend
	// changed is closed and replaced whenever a slot frees up, waking waiters.
	changed chan struct{}
	now     func() time.Time
}

func newLocalPool(capacity int, upstreams ...*upstream.Local) *localPool {
	pool := &localPool{changed: make(chan struct{}), now: time.Now}
	for _, up := range upstreams {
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
		backend, result := p.pickLocked(model, skip, ignoreBreaker)
		if backend != nil {
			backend.inFlight++
		}
		changed := p.changed
		p.mu.Unlock()
		if backend != nil || result == localSlotDown || wait <= 0 {
			return backend, result
		}
		select {
		case <-changed:
		case <-timeout:
			return nil, localSlotFull
		case <-ctx.Done():
			return nil, localSlotCanceled
		}
	}
}

func (p *localPool) pickLocked(model string, skip map[*localBackend]bool, ignoreBreaker bool) (*localBackend, localSlotResult) {
	now := p.now()
	var (
		best   *localBackend
		usable bool
	)
	for _, backend := range p.candidatesLocked(model, skip) {
		if !ignoreBreaker && now.Before(backend.openUntil) {
			continue
		}
		usable = true
		if backend.inFlight >= backend.capacity {
			continue
		}
		if best == nil || backend.inFlight*best.capacity < best.inFlight*backend.capacity {
			best = backend
		}
	}
	switch {
	case best != nil:
		return best, localSlotAcquired
	case usable:
		return nil, localSlotFull
	default:
		return nil, localSlotDown
	}
}

// candidatesLocked narrows the pool to servers that list the model. When none
// is known to have it, servers whose list is unknown are used, and failing
// that all of them, so a stale list never hides a model that is really there.
func (p *localPool) candidatesLocked(model string, skip map[*localBackend]bool) []*localBackend {
	var listed, unknown, all []*localBackend
	for _, backend := range p.backends {
		if skip[backend] {
			continue
		}
		all = append(all, backend)
		if !backend.modelsKnown {
			unknown = append(unknown, backend)
		} else if _, ok := backend.models[model]; ok {
			listed = append(listed, backend)
		}
	}
	switch {
	case len(p.backends) == 1 || model == "":
		return all
	case len(listed) > 0:
		return listed
	case len(unknown) > 0:
		return unknown
	default:
		return all
	}
}

func (p *localPool) release(backend *localBackend) {
	p.mu.Lock()
	backend.inFlight--
	close(p.changed)
	p.changed = make(chan struct{})
	p.mu.Unlock()
}

// connected closes the breaker after any response, even an error status: the
// server is reachable.
func (p *localPool) connected(backend *localBackend) {
	p.mu.Lock()
	recovered := backend.failures > 0
	backend.failures = 0
	backend.openUntil = time.Time{}
	p.mu.Unlock()
	if recovered {
		logf("local: %s is reachable again", backend.upstream.BaseURL())
	}
}

func (p *localPool) connectFailed(backend *localBackend) {
	p.mu.Lock()
	delay := breakerMaxDelay
	if backend.failures < 4 {
		delay = min(breakerBaseDelay<<backend.failures, breakerMaxDelay)
	}
	first := backend.failures == 0
	backend.failures++
	backend.openUntil = p.now().Add(delay)
	p.mu.Unlock()
	if first {
		logf("local: %s refused a connection; preferring other routes until it answers", backend.upstream.BaseURL())
	}
}

// refreshModels updates the model lists that steer requests between several
// servers. Stale lists refresh in the background; a single server needs none.
func (p *localPool) refreshModels(fetch func(context.Context, *upstream.Local) ([]string, error)) {
	if len(p.backends) < 2 {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	now := p.now()
	for _, backend := range p.backends {
		if backend.refreshing || (!backend.modelsAt.IsZero() && now.Sub(backend.modelsAt) < localModelsTTL) {
			continue
		}
		backend.refreshing = true
		go func() {
			ctx, cancel := context.WithTimeout(context.Background(), localModelsTimeout)
			defer cancel()
			ids, err := fetch(ctx, backend.upstream)
			p.mu.Lock()
			defer p.mu.Unlock()
			backend.refreshing = false
			backend.modelsAt = p.now()
			if err != nil {
				backend.modelsKnown = false
				return
			}
			backend.models = make(map[string]struct{}, len(ids))
			for _, id := range ids {
				backend.models[id] = struct{}{}
			}
			backend.modelsKnown = true
		}()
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
			URL:       backend.upstream.BaseURL(),
			InFlight:  backend.inFlight,
			Capacity:  backend.capacity,
			Reachable: backend.failures == 0,
		})
	}
	return out
}
