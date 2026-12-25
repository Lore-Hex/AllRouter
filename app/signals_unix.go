//go:build !windows

package app

import (
	"os"
	"os/signal"
	"syscall"
)

// stopSignals returns the signals that shut the server down cleanly. SIGHUP is
// left alone when already ignored at start (for example under nohup).
func stopSignals() []os.Signal {
	sigs := []os.Signal{os.Interrupt, syscall.SIGTERM}
	if !signal.Ignored(syscall.SIGHUP) {
		sigs = append(sigs, syscall.SIGHUP)
	}
	return sigs
}

func cloudToggleSignals() []os.Signal {
	return []os.Signal{syscall.SIGUSR1}
}
