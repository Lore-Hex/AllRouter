//go:build !(darwin || dragonfly || freebsd || linux || netbsd || openbsd)

package proxy

import "time"

func lockStateDir(string, func() time.Time, func(time.Duration)) func() {
	return func() {}
}
