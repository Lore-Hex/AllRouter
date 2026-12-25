package proxy

import (
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"sync"
	"sync/atomic"
	"time"
)

const (
	savingsFlushInterval = 30 * time.Second
	savingsDayRetention  = 7
	stateLockTimeout     = time.Second
	stateLockMaxAttempts = 120
)

type tokenUsage struct {
	PromptTokens     int64
	CacheReadTokens  int64
	CompletionTokens int64
	// ChargedMicro is the exact charge reported by the cloud, if Charged.
	ChargedMicro int64
	Charged      bool
}

func (u *tokenUsage) merge(other tokenUsage) {
	u.PromptTokens = max(u.PromptTokens, other.PromptTokens)
	u.CacheReadTokens = min(max(u.CacheReadTokens, other.CacheReadTokens), u.PromptTokens)
	u.CompletionTokens = max(u.CompletionTokens, other.CompletionTokens)
	if other.Charged {
		u.ChargedMicro, u.Charged = max(u.ChargedMicro, other.ChargedMicro), true
	}
}

type priceQuote struct {
	Reference               string
	PromptMicroPerToken     float64
	CacheReadMicroPerToken  float64
	HasCacheReadPrice       bool
	CompletionMicroPerToken float64
	Priced                  bool
}

func (q priceQuote) costMicro(u tokenUsage) int64 {
	if !q.Priced {
		return 0
	}
	prompt := max(0, u.PromptTokens)
	cached := min(max(0, u.CacheReadTokens), prompt)
	cacheRate := q.PromptMicroPerToken
	if q.HasCacheReadPrice {
		cacheRate = q.CacheReadMicroPerToken
	}
	return int64(math.Round(
		float64(prompt-cached)*q.PromptMicroPerToken +
			float64(cached)*cacheRate +
			float64(max(0, u.CompletionTokens))*q.CompletionMicroPerToken,
	))
}

type savingsRecord struct {
	CostMicro int64
	Exact     bool
	Priced    bool
	Reference string
}

type persistedSavingsState struct {
	Since                      time.Time        `json:"since"`
	SavedUSDMicro              int64            `json:"saved_usd_micro"`
	LocalPromptTokens          int64            `json:"local_prompt_tokens"`
	LocalCompletionTokens      int64            `json:"local_completion_tokens"`
	CloudSpendUSDMicro         int64            `json:"cloud_spend_usd_micro"`
	CloudPromptTokens          int64            `json:"cloud_prompt_tokens"`
	CloudCompletionTokens      int64            `json:"cloud_completion_tokens"`
	CloudSpendUSDMicroByUTCDay map[string]int64 `json:"cloud_spend_usd_micro_by_utc_day"`
	SavedUSDMicroByUTCDay      map[string]int64 `json:"saved_usd_micro_by_utc_day,omitempty"`
}

func (s persistedSavingsState) isZero() bool {
	return s.SavedUSDMicro == 0 && s.LocalPromptTokens == 0 && s.LocalCompletionTokens == 0 &&
		s.CloudSpendUSDMicro == 0 && s.CloudPromptTokens == 0 && s.CloudCompletionTokens == 0 &&
		len(s.CloudSpendUSDMicroByUTCDay) == 0 && len(s.SavedUSDMicroByUTCDay) == 0
}

func (s persistedSavingsState) clone() persistedSavingsState {
	s.CloudSpendUSDMicroByUTCDay = maps.Clone(s.CloudSpendUSDMicroByUTCDay)
	s.SavedUSDMicroByUTCDay = maps.Clone(s.SavedUSDMicroByUTCDay)
	return s
}

func (s *persistedSavingsState) apply(d persistedSavingsState, sign int64) {
	if sign > 0 && (s.Since.IsZero() || (!d.Since.IsZero() && d.Since.Before(s.Since))) {
		s.Since = d.Since
	}
	s.SavedUSDMicro += sign * d.SavedUSDMicro
	s.LocalPromptTokens += sign * d.LocalPromptTokens
	s.LocalCompletionTokens += sign * d.LocalCompletionTokens
	s.CloudSpendUSDMicro += sign * d.CloudSpendUSDMicro
	s.CloudPromptTokens += sign * d.CloudPromptTokens
	s.CloudCompletionTokens += sign * d.CloudCompletionTokens
	applyDays(&s.CloudSpendUSDMicroByUTCDay, d.CloudSpendUSDMicroByUTCDay, sign)
	applyDays(&s.SavedUSDMicroByUTCDay, d.SavedUSDMicroByUTCDay, sign)
}

func (s *persistedSavingsState) prune(now time.Time) {
	pruneDays(s.CloudSpendUSDMicroByUTCDay, now)
	pruneDays(s.SavedUSDMicroByUTCDay, now)
}

type savingsMeter struct {
	mu                 sync.Mutex
	flushMu            sync.Mutex
	file               string
	now                func() time.Time
	lockWait           func(time.Duration)
	state              persistedSavingsState
	pending            persistedSavingsState
	usageUnknownTotal  int64
	references         map[string]int64
	cloudUnpricedUsage tokenUsage
	currentSavedMicro  atomic.Int64
	stopOnce           sync.Once
	stop, done         chan struct{}
}

func newSavingsMeter(file string) *savingsMeter {
	m := newSavingsMeterForTest(file, time.Now)
	if file != "" {
		m.stop, m.done = make(chan struct{}), make(chan struct{})
		go m.flushLoop()
	}
	return m
}

func newSavingsMeterForTest(file string, now func() time.Time) *savingsMeter {
	nowUTC := now().UTC()
	m := &savingsMeter{
		file:       file,
		now:        now,
		state:      persistedSavingsState{Since: nowUTC},
		references: map[string]int64{},
	}
	if file != "" {
		if loaded, err := readSavingsState(file, nowUTC); err == nil {
			m.state = loaded
		} else if errors.Is(err, os.ErrNotExist) {
			logf("savings: state file %s missing; starting fresh", file)
		} else {
			logf("savings: read state file %s failed: %v; starting fresh", file, err)
		}
	}
	m.currentSavedMicro.Store(m.state.SavedUSDMicro)
	return m
}

func readSavingsState(file string, now time.Time) (persistedSavingsState, error) {
	data, err := os.ReadFile(file)
	if err != nil {
		return persistedSavingsState{}, err
	}
	var loaded persistedSavingsState
	if err := json.Unmarshal(data, &loaded); err != nil {
		return persistedSavingsState{}, err
	}
	if loaded.Since.IsZero() {
		loaded.Since = now.UTC()
	}
	loaded.prune(now)
	return loaded, nil
}

func (m *savingsMeter) flushLoop() {
	ticker := time.NewTicker(savingsFlushInterval)
	defer ticker.Stop()
	defer close(m.done)
	flush := func() {
		if err := m.FlushIfDirty(); err != nil {
			logf("savings: write state file %s failed: %v", m.file, err)
		}
	}
	for {
		select {
		case <-ticker.C:
			flush()
		case <-m.stop:
			flush()
			return
		}
	}
}

func (m *savingsMeter) Close() {
	m.stopOnce.Do(func() {
		if m.stop != nil {
			close(m.stop)
			<-m.done
			return
		}
		_ = m.FlushIfDirty()
	})
}

func (m *savingsMeter) RecordUnknownUsage() {
	m.mu.Lock()
	m.usageUnknownTotal++
	m.mu.Unlock()
}

func (m *savingsMeter) RecordLocalUsage(usage tokenUsage, quote priceQuote) savingsRecord {
	m.mu.Lock()
	defer m.mu.Unlock()
	now := m.now().UTC()
	delta := persistedSavingsState{LocalPromptTokens: usage.PromptTokens, LocalCompletionTokens: usage.CompletionTokens}
	record := savingsRecord{Priced: quote.Priced, Reference: quote.Reference}
	if quote.Priced {
		record.CostMicro = quote.costMicro(usage)
		delta.SavedUSDMicro = record.CostMicro
		delta.SavedUSDMicroByUTCDay = singleDay(now, record.CostMicro)
		m.references[quote.Reference]++
	}
	m.recordDeltaLocked(delta, now)
	return record
}

func (m *savingsMeter) RecordCloudUsage(usage tokenUsage, quote priceQuote) savingsRecord {
	m.mu.Lock()
	defer m.mu.Unlock()
	now := m.now().UTC()
	delta := persistedSavingsState{CloudPromptTokens: usage.PromptTokens, CloudCompletionTokens: usage.CompletionTokens}
	record := savingsRecord{Priced: quote.Priced || usage.Charged, Reference: quote.Reference, Exact: usage.Charged}
	if record.Priced {
		record.CostMicro = usage.ChargedMicro
		if !usage.Charged {
			record.CostMicro = quote.costMicro(usage)
		}
		delta.CloudSpendUSDMicro = record.CostMicro
		delta.CloudSpendUSDMicroByUTCDay = singleDay(now, record.CostMicro)
	} else {
		m.cloudUnpricedUsage.PromptTokens += usage.PromptTokens
		m.cloudUnpricedUsage.CompletionTokens += usage.CompletionTokens
	}
	m.recordDeltaLocked(delta, now)
	return record
}

func (m *savingsMeter) recordDeltaLocked(delta persistedSavingsState, now time.Time) {
	m.state.apply(delta, 1)
	m.pending.apply(delta, 1)
	m.state.prune(now)
	m.currentSavedMicro.Store(m.state.SavedUSDMicro)
}

func (m *savingsMeter) SavedUSDHeader() string { return formatUSDMicro(m.currentSavedMicro.Load()) }

func (m *savingsMeter) TodayCloudSpendMicro(now time.Time) int64 {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.state.CloudSpendUSDMicroByUTCDay[utcDay(now.UTC())]
}

func (m *savingsMeter) BudgetExhausted(capMicro int64, now time.Time) bool {
	return capMicro > 0 && m.TodayCloudSpendMicro(now) >= capMicro
}

func (m *savingsMeter) Snapshot(localShare float64) map[string]any {
	m.mu.Lock()
	defer m.mu.Unlock()
	day := utcDay(m.now().UTC())
	return map[string]any{
		"saved_usd":               microToUSD(m.state.SavedUSDMicro),
		"today_saved_usd":         microToUSD(m.state.SavedUSDMicroByUTCDay[day]),
		"local_tokens_prompt":     m.state.LocalPromptTokens,
		"local_tokens_completion": m.state.LocalCompletionTokens,
		"cloud_spend_usd":         microToUSD(m.state.CloudSpendUSDMicro),
		"today_cloud_spend_usd":   microToUSD(m.state.CloudSpendUSDMicroByUTCDay[day]),
		"cloud_prompt_tokens":     m.state.CloudPromptTokens,
		"cloud_completion_tokens": m.state.CloudCompletionTokens,
		"usage_unknown_total":     m.usageUnknownTotal,
		"references":              maps.Clone(m.references),
		"since":                   m.state.Since.UTC().Format(time.RFC3339),
		"local_share":             localShare,
		"cloud_usage_unpriced": map[string]int64{
			"prompt_tokens":     m.cloudUnpricedUsage.PromptTokens,
			"completion_tokens": m.cloudUnpricedUsage.CompletionTokens,
		},
	}
}

func (m *savingsMeter) Totals() (savedMicro, cloudSpendMicro int64, topReference string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.state.SavedUSDMicro, m.state.CloudSpendUSDMicro, topReferenceLocked(m.references)
}

func (m *savingsMeter) HasHistory() bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return !m.state.isZero()
}

// FlushIfDirty re-reads the shared state file, adds only what this copy counted
// since its last save, writes the sum atomically, and adopts the sum. Holding a
// lock on the state directory (with no extra file) keeps simultaneous saves
// from overwriting each other.
func (m *savingsMeter) FlushIfDirty() error {
	if m.file == "" {
		return nil
	}
	m.flushMu.Lock()
	defer m.flushMu.Unlock()

	now := m.now().UTC()
	m.mu.Lock()
	delta, known := m.pending.clone(), m.state.clone()
	m.mu.Unlock()

	if delta.isZero() {
		if disk, err := readSavingsState(m.file, now); err == nil {
			m.adopt(disk, persistedSavingsState{}, now)
		}
		return nil
	}

	dir := filepath.Dir(m.file)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	unlock, err := lockStateDir(m.file, m.now, m.lockWait)
	if err != nil {
		return err
	}
	defer unlock()

	disk, err := readSavingsState(m.file, now)
	if err == nil {
		disk.apply(delta, 1)
	} else {
		// The file was deleted or damaged. Today's limit still holds.
		disk = known
	}
	disk.prune(now)
	if err := writeSavingsStateAtomic(m.file, disk); err != nil {
		return err
	}
	m.adopt(disk, delta, now)
	return nil
}

func (m *savingsMeter) adopt(disk, flushed persistedSavingsState, now time.Time) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if !flushed.isZero() {
		m.pending.apply(flushed, -1)
	}
	merged := disk.clone()
	merged.apply(m.pending, 1)
	merged.prune(now)
	m.state = merged
	m.currentSavedMicro.Store(m.state.SavedUSDMicro)
}

func retryStateLock(now func() time.Time, wait func(time.Duration), try func() (bool, error)) error {
	if now == nil {
		now = time.Now
	}
	if wait == nil {
		wait = time.Sleep
	}
	start := now()
	for attempt := range stateLockMaxAttempts {
		retry, err := try()
		if err == nil || !retry {
			return err
		}
		if now().Sub(start) >= stateLockTimeout || attempt == stateLockMaxAttempts-1 {
			return err
		}
		wait(min(time.Duration(attempt+1)*time.Millisecond, 10*time.Millisecond))
	}
	return nil
}

func writeSavingsStateAtomic(file string, state persistedSavingsState) (err error) {
	dir := filepath.Dir(file)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, ".state-*.tmp")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	defer func() {
		if err != nil {
			_ = os.Remove(tmpName)
		}
	}()
	enc := json.NewEncoder(tmp)
	enc.SetIndent("", "  ")
	if err = errors.Join(enc.Encode(state), tmp.Close()); err != nil {
		return err
	}
	return os.Rename(tmpName, file)
}

func singleDay(now time.Time, micro int64) map[string]int64 {
	if micro == 0 {
		return nil
	}
	return map[string]int64{utcDay(now): micro}
}

func applyDays(dst *map[string]int64, delta map[string]int64, sign int64) {
	if len(delta) == 0 {
		return
	}
	if *dst == nil {
		*dst = map[string]int64{}
	}
	for day, v := range delta {
		(*dst)[day] += sign * v
		if (*dst)[day] == 0 {
			delete(*dst, day)
		}
	}
}

func pruneDays(days map[string]int64, now time.Time) {
	cutoff := now.UTC().AddDate(0, 0, -(savingsDayRetention - 1))
	floor := time.Date(cutoff.Year(), cutoff.Month(), cutoff.Day(), 0, 0, 0, 0, time.UTC)
	for day := range days {
		if parsed, err := time.Parse("2006-01-02", day); err != nil || parsed.Before(floor) {
			delete(days, day)
		}
	}
}

func utcDay(t time.Time) string { return t.UTC().Format("2006-01-02") }

func retryAfterUTCMidnight(now time.Time) int64 {
	now = now.UTC()
	next := time.Date(now.Year(), now.Month(), now.Day()+1, 0, 0, 0, 0, time.UTC)
	return max(1, int64((next.Sub(now)+time.Second-1)/time.Second))
}

func topReferenceLocked(refs map[string]int64) string {
	best := ""
	for k, v := range refs {
		if best == "" || v > refs[best] || (v == refs[best] && k < best) {
			best = k
		}
	}
	if best == "" {
		return "none"
	}
	return best
}

func microToUSD(v int64) float64    { return float64(v) / 1_000_000 }
func formatUSDMicro(v int64) string { return strconv.FormatFloat(float64(v)/1_000_000, 'f', 6, 64) }
func formatUSDLog(v int64) string   { return fmt.Sprintf("%.2f", float64(v)/1_000_000) }
func formatUSDBurst(v int64) string { return fmt.Sprintf("%.4f", float64(v)/1_000_000) }
