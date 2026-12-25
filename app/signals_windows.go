//go:build windows

package app

import (
	"os"
	"syscall"
)

func stopSignals() []os.Signal {
	return []os.Signal{os.Interrupt, syscall.SIGTERM}
}

func cloudToggleSignals() []os.Signal {
	return nil
}
