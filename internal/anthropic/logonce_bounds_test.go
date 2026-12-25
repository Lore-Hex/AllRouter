package anthropic

import (
	"fmt"
	"testing"
)

// logOnce dedups compatibility warnings, but its keys are caller-supplied:
// "content_block:<type>" and "top:<field>" come straight from the JSON a client
// sends to /v1/messages, which is unauthenticated and network-reachable on a
// default install.
//
// The law: the number of distinct retained keys is bounded, no matter what a
// caller sends. Without it, one request body could add an entry — and a log
// line — per invented field name, forever.

func resetLogOnce() {
	anthropicLogOnceMu.Lock()
	anthropicLogOnceKeys = make(map[string]struct{}, maxLogOnceKeys)
	anthropicLogOnceSaturated = false
	anthropicLogOnceMu.Unlock()
}

func logOnceSize() int {
	anthropicLogOnceMu.Lock()
	defer anthropicLogOnceMu.Unlock()
	return len(anthropicLogOnceKeys)
}

func TestLogOnceKeysAreBounded(t *testing.T) {
	resetLogOnce()
	defer resetLogOnce()

	// Far more distinct keys than the ceiling, as a fuzzing client would send.
	for i := 0; i < maxLogOnceKeys*20; i++ {
		logOnce(fmt.Sprintf("top:field-%d", i), "dropping unknown field")
	}

	if got := logOnceSize(); got > maxLogOnceKeys {
		t.Fatalf("retained %d keys, ceiling is %d", got, maxLogOnceKeys)
	}
}

func TestLogOnceStillDedupsWithinTheBound(t *testing.T) {
	resetLogOnce()
	defer resetLogOnce()

	for i := 0; i < 50; i++ {
		logOnce("top:temperature", "dropping temperature")
	}
	if got := logOnceSize(); got != 1 {
		t.Fatalf("a repeated key should be stored once, got %d entries", got)
	}
}

func TestLogOnceKeepsWorkingForRealWarningsBelowTheBound(t *testing.T) {
	// The bound must not disturb the handful of genuine compatibility gaps this
	// mechanism exists to surface.
	resetLogOnce()
	defer resetLogOnce()

	for _, key := range []string{"cache_control", "content_block:video", "top:seed"} {
		logOnce(key, "dropping "+key)
	}
	if got := logOnceSize(); got != 3 {
		t.Fatalf("expected 3 distinct warnings retained, got %d", got)
	}
}

func TestLogOnceIsSafeUnderConcurrentCallers(t *testing.T) {
	resetLogOnce()
	defer resetLogOnce()

	done := make(chan struct{})
	for w := 0; w < 8; w++ {
		go func(w int) {
			defer func() { done <- struct{}{} }()
			for i := 0; i < 500; i++ {
				logOnce(fmt.Sprintf("top:w%d-f%d", w, i), "dropping")
			}
		}(w)
	}
	for w := 0; w < 8; w++ {
		<-done
	}
	if got := logOnceSize(); got > maxLogOnceKeys {
		t.Fatalf("retained %d keys under concurrency, ceiling is %d", got, maxLogOnceKeys)
	}
}
