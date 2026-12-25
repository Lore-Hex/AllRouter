package proxy

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestStateLockSkipsSaveWhileBusyAndKeepsPendingCosts(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()
	file := filepath.Join(dir, "state.json")
	start := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)

	// Another copy writes 2000 micro to disk first.
	other := newSavingsMeterForTest(file, func() time.Time { return start })
	other.RecordCloudUsage(tokenUsage{ChargedMicro: 2000, Charged: true}, priceQuote{})
	if err := other.FlushIfDirty(); err != nil {
		t.Fatalf("other FlushIfDirty() error = %v", err)
	}

	// Hold the state lock via lockStateDir so this test works identically on Unix and Windows.
	unlock, err := lockStateDir(file, func() time.Time { return start }, func(time.Duration) {})
	if err != nil {
		t.Fatalf("lockStateDir() error = %v", err)
	}
	locked := true
	defer func() {
		if locked {
			unlock()
		}
	}()

	now := start
	waits := 0
	meter := newSavingsMeterForTest(file, func() time.Time { return now })
	meter.lockWait = func(d time.Duration) {
		waits++
		now = now.Add(d)
	}
	meter.RecordCloudUsage(tokenUsage{ChargedMicro: 1500, Charged: true}, priceQuote{})
	if err := meter.FlushIfDirty(); err == nil {
		t.Fatal("FlushIfDirty() succeeded while lock was held, want error")
	}
	if waits == 0 || now.Sub(start) < stateLockTimeout {
		t.Fatalf("waits=%d elapsed=%v, want retry up to %v", waits, now.Sub(start), stateLockTimeout)
	}
	// Disk still has only the other copy's 2000, not overwritten.
	if got := newSavingsMeterForTest(file, func() time.Time { return start }).TodayCloudSpendMicro(start); got != 2000 {
		t.Fatalf("on-disk spend while locked = %d, want 2000 untouched", got)
	}

	// Once unlocked, the next save flushes the still-pending 1500 and merges it.
	unlock()
	locked = false
	if err := meter.FlushIfDirty(); err != nil {
		t.Fatalf("FlushIfDirty() after unlock error = %v", err)
	}
	if got := newSavingsMeterForTest(file, func() time.Time { return start }).TodayCloudSpendMicro(start); got != 3500 {
		t.Fatalf("on-disk spend after unlock = %d, want 3500", got)
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("ReadDir: %v", err)
	}
	if len(entries) != 1 || entries[0].Name() != "state.json" {
		t.Fatalf("unexpected files in state dir: %v", entries)
	}
}
