//go:build darwin || dragonfly || freebsd || linux || netbsd || openbsd

package proxy

import (
	"errors"
	"os"
	"path/filepath"
	"syscall"
	"time"
)

// lockStateDir holds an advisory lock on the state directory itself so no extra
// lock file is left behind. It fails if the lock cannot be had in time, except
// when the file system does not support locks at all.
func lockStateDir(file string, now func() time.Time, wait func(time.Duration)) (func(), error) {
	f, err := os.Open(filepath.Dir(file))
	if err != nil {
		return nil, err
	}
	return lockFileWith(f, syscall.Flock, now, wait)
}

func lockFileWith(f *os.File, flock func(int, int) error, now func() time.Time, wait func(time.Duration)) (func(), error) {
	unsupported := false
	err := retryStateLock(now, wait, func() (bool, error) {
		err := flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
		if err == nil {
			return false, nil
		}
		if errors.Is(err, syscall.ENOTSUP) || errors.Is(err, syscall.EOPNOTSUPP) ||
			errors.Is(err, syscall.ENOSYS) || errors.Is(err, syscall.ENOLCK) {
			unsupported = true
			return false, nil
		}
		retry := errors.Is(err, syscall.EWOULDBLOCK) || errors.Is(err, syscall.EAGAIN) || errors.Is(err, syscall.EINTR)
		return retry, err
	})
	if err != nil {
		_ = f.Close()
		return nil, err
	}
	if unsupported {
		_ = f.Close()
		return func() {}, nil
	}
	return func() {
		_ = flock(int(f.Fd()), syscall.LOCK_UN)
		_ = f.Close()
	}, nil
}
