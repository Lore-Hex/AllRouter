//go:build darwin || dragonfly || freebsd || linux || netbsd || openbsd

package proxy

import (
	"os"
	"syscall"
	"testing"
	"time"
)

func TestUnixStateLockSavesWhenFilesystemHasNoLocks(t *testing.T) {
	t.Parallel()

	for _, errno := range []syscall.Errno{syscall.ENOTSUP, syscall.ENOSYS, syscall.ENOLCK} {
		t.Run(errno.Error(), func(t *testing.T) {
			t.Parallel()
			f, err := os.Open(t.TempDir())
			if err != nil {
				t.Fatal(err)
			}
			unlock, err := lockFileWith(f, func(int, int) error { return errno }, nil, nil)
			if err != nil {
				t.Fatalf("lockFileWith(%v) error = %v, want nil (fall back to saving)", errno, err)
			}
			unlock()
		})
	}

	t.Run("other flock error fails without saving", func(t *testing.T) {
		t.Parallel()
		f, err := os.Open(t.TempDir())
		if err != nil {
			t.Fatal(err)
		}
		waits := 0
		_, err = lockFileWith(f, func(int, int) error { return syscall.EBADF }, nil, func(time.Duration) { waits++ })
		if err == nil {
			t.Fatal("lockFileWith(EBADF) error = nil, want error")
		}
		if waits != 0 {
			t.Fatalf("waits = %d, want 0 for non-retryable error", waits)
		}
	})
}
