package proxy

import (
	_ "embed"
	"io"
	"net/http"
	"sync"

	"github.com/Lore-Hex/AllRouter/internal/brand"
)

//go:embed ui.html
var uiHTML string

var brandedUI = sync.OnceValue(func() string { return brand.Text(uiHTML) })

func (s *Server) handleUI(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeError(w, http.StatusMethodNotAllowed, "method_not_allowed", "method not allowed", "invalid_request_error")
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("Content-Security-Policy", "default-src 'self'; connect-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
	w.WriteHeader(http.StatusOK)
	_, _ = io.WriteString(w, brandedUI())
}
