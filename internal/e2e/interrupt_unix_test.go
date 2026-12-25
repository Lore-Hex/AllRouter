//go:build !windows

package e2e

import (
	"os"
	"syscall"
)

var canInterrupt *syscall.SysProcAttr

func interrupt(p *os.Process) error { return p.Signal(os.Interrupt) }
