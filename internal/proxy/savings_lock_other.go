//go:build !(darwin || dragonfly || freebsd || linux || netbsd || openbsd || windows)

package proxy

import "time"

func lockStateDir(string, func() time.Time, func(time.Duration)) (func(), error) {
	return func() {}, nil
}
