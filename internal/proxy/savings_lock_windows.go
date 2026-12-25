//go:build windows

package proxy

import (
	"errors"
	"os"
	"syscall"
	"time"
)

const (
	errorSharingViolation syscall.Errno = 32
	errorLockViolation    syscall.Errno = 33
)

// lockStateDir holds an exclusive handle on <state file>.lock using share mode
// 0, which blocks other processes while open and is released when the process
// ends.
func lockStateDir(file string, now func() time.Time, wait func(time.Duration)) (func(), error) {
	lockPath := file + ".lock"
	pathPtr, err := syscall.UTF16PtrFromString(lockPath)
	if err != nil {
		return nil, err
	}
	var handle syscall.Handle
	err = retryStateLock(now, wait, func() (bool, error) {
		h, err := syscall.CreateFile(
			pathPtr,
			syscall.GENERIC_READ|syscall.GENERIC_WRITE,
			0,
			nil,
			syscall.OPEN_ALWAYS,
			syscall.FILE_ATTRIBUTE_NORMAL,
			0,
		)
		if err == nil {
			handle = h
			return false, nil
		}
		retry := errors.Is(err, errorSharingViolation) || errors.Is(err, errorLockViolation) || errors.Is(err, syscall.ERROR_ACCESS_DENIED)
		return retry, err
	})
	if err != nil {
		return nil, err
	}
	return func() {
		_ = syscall.CloseHandle(handle)
		_ = os.Remove(lockPath)
	}, nil
}
