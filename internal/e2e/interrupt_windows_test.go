//go:build windows

package e2e

import (
	"os"
	"syscall"
)

// Windows sends Ctrl-Break to a process group, so each program gets its own.
var canInterrupt = &syscall.SysProcAttr{CreationFlags: syscall.CREATE_NEW_PROCESS_GROUP}

func interrupt(p *os.Process) error {
	ok, _, err := syscall.NewLazyDLL("kernel32.dll").NewProc("GenerateConsoleCtrlEvent").Call(syscall.CTRL_BREAK_EVENT, uintptr(p.Pid))
	if ok == 0 {
		return err
	}
	return nil
}
