//go:build darwin || dragonfly || freebsd || linux || netbsd || openbsd

package proxy

import (
	"os"
	"path/filepath"
	"syscall"
	"testing"
	"time"
)

func TestStateDirLockGivesUpAfterTimeoutAndSavesAnyway(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()
	holder, err := os.Open(dir)
	if err != nil {
		t.Fatalf("open state dir: %v", err)
	}
	defer holder.Close()
	if err := syscall.Flock(int(holder.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		t.Fatalf("flock state dir: %v", err)
	}
	defer func() { _ = syscall.Flock(int(holder.Fd()), syscall.LOCK_UN) }()

	start := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
	now := start
	waits := 0
	file := filepath.Join(dir, "state.json")
	meter := newSavingsMeterForTest(file, func() time.Time { return now })
	meter.lockWait = func(d time.Duration) {
		waits++
		now = now.Add(d)
	}
	meter.RecordCloudUsage(tokenUsage{ChargedMicro: 1500, Charged: true}, priceQuote{})
	if err := meter.FlushIfDirty(); err != nil {
		t.Fatalf("FlushIfDirty() error = %v", err)
	}
	if waits == 0 || now.Sub(start) < stateLockTimeout {
		t.Fatalf("waits=%d elapsed=%v, want retry up to %v", waits, now.Sub(start), stateLockTimeout)
	}
	if got := newSavingsMeterForTest(file, func() time.Time { return start }).TodayCloudSpendMicro(start); got != 1500 {
		t.Fatalf("on-disk spend = %d, want 1500 saved after lock timeout", got)
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("ReadDir: %v", err)
	}
	if len(entries) != 1 || entries[0].Name() != "state.json" {
		t.Fatalf("unexpected files in state dir: %v", entries)
	}
}
