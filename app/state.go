package app

import (
	"encoding/json"
	"io"
	"log"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/Lore-Hex/AllRouter/internal/config"
)

const (
	maxLastModelsBytes = 64 << 10
	maxProxyLogBytes   = 10 << 20
)

// stateSibling is the path of a launcher file next to stateFile.
func stateSibling(stateFile, file string) string {
	if stateFile = strings.TrimSpace(stateFile); stateFile == "" {
		return ""
	}
	return filepath.Join(filepath.Dir(stateFile), config.LauncherFileName(file))
}

func loadLastModel(stateFile, tool string) string {
	return strings.TrimSpace(loadLastModels(stateSibling(stateFile, config.LastModelsFile))[tool])
}

func saveLastModel(stateFile, tool, model string) error {
	file := stateSibling(stateFile, config.LastModelsFile)
	if file == "" || strings.TrimSpace(model) == "" {
		return nil
	}
	choices := loadLastModels(file)
	choices[tool] = strings.TrimSpace(model)
	return config.WritePrivateJSON(file, choices)
}

func loadLastModels(file string) map[string]string {
	choices := map[string]string{}
	f, err := os.Open(file)
	if err != nil {
		return choices
	}
	defer f.Close()
	if json.NewDecoder(io.LimitReader(f, maxLastModelsBytes)).Decode(&choices) != nil || choices == nil {
		return map[string]string{}
	}
	return choices
}

// openProxyLog redirects the standard logger to logFile next to stateFile
// (mode 0600, truncated at each start, capped at 10 MB). Without a state folder
// it discards logs. The returned restore function is safe to call more than once.
func openProxyLog(stateFile, logFile string) (path string, restore func()) {
	prev, w := log.Writer(), io.Discard
	var f *os.File
	if p := stateSibling(stateFile, logFile); p != "" && os.MkdirAll(filepath.Dir(p), 0o700) == nil {
		if opened, err := os.OpenFile(p, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600); err == nil {
			_ = opened.Chmod(0o600)
			path, f, w = p, opened, &cappedWriter{w: opened, limit: maxProxyLogBytes}
		}
	}
	log.SetOutput(w)
	var once sync.Once
	return path, func() {
		once.Do(func() {
			log.SetOutput(prev)
			if f != nil {
				_ = f.Close()
			}
		})
	}
}

// cappedWriter stops forwarding to w once limit bytes have been written.
type cappedWriter struct {
	mu      sync.Mutex
	w       io.Writer
	written int64
	limit   int64
}

func (c *cappedWriter) Write(p []byte) (int, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if rem := c.limit - c.written; rem > 0 {
		n, err := c.w.Write(p[:min(int64(len(p)), rem)])
		c.written += int64(n)
		if err != nil {
			return n, err
		}
	}
	return len(p), nil
}
