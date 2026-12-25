//go:build darwin || dragonfly || freebsd || linux || netbsd || openbsd

package proxy

import (
	"errors"
	"os"
	"syscall"
	"time"
)

const (
	stateLockTimeout     = time.Second
	stateLockMaxAttempts = 120
)

// lockStateDir holds an advisory lock on the state directory itself so no extra
// lock file is left behind. It gives up after a bounded wait so a stuck lock
// holder cannot block saving indefinitely.
func lockStateDir(dir string, now func() time.Time, wait func(time.Duration)) func() {
	f, err := os.Open(dir)
	if err != nil {
		return func() {}
	}
	if now == nil {
		now = time.Now
	}
	if wait == nil {
		wait = time.Sleep
	}
	start := now()
	for attempt := range stateLockMaxAttempts {
		err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
		if err == nil {
			return func() {
				_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
				_ = f.Close()
			}
		}
		if !errors.Is(err, syscall.EWOULDBLOCK) && !errors.Is(err, syscall.EAGAIN) && !errors.Is(err, syscall.EINTR) {
			break
		}
		if now().Sub(start) >= stateLockTimeout || attempt == stateLockMaxAttempts-1 {
			break
		}
		wait(min(time.Duration(attempt+1)*time.Millisecond, 10*time.Millisecond))
	}
	_ = f.Close()
	return func() {}
}
