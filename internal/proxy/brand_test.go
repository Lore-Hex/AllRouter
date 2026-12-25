package proxy

import (
	"net/http"
	"strings"
	"testing"

	"github.com/Lore-Hex/AllRouter/internal/brand"
	"github.com/Lore-Hex/AllRouter/internal/config"
)

// BurstyRouter users have dashboards, scripts and parsers built on its own
// names, so nothing it sends may mention AllRouter.
func TestBurstyRouterNeverSaysAllRouter(t *testing.T) {
	brand.Use(brand.BurstyRouter)
	original := brandedUI
	brandedUI = func() string { return brand.Text(uiHTML) }
	t.Cleanup(func() {
		brand.Use(brand.AllRouter)
		brandedUI = original
	})
	proxy := newProxyWithHandlers(t, config.Config{
		BurstOnError: true,
		Aliases:      map[string]string{"gpt-4o": "llama3"},
	}, jsonHandler(200, okChat, nil), jsonHandler(200, okChat, nil))

	check := func(what string, resp *http.Response, body []byte) {
		t.Helper()
		for name, values := range resp.Header {
			if strings.Contains(strings.ToLower(name+strings.Join(values, " ")), "allrouter") {
				t.Errorf("%s: header %s: %v", what, name, values)
			}
		}
		if at := strings.Index(strings.ToLower(string(body)), "allrouter"); at >= 0 {
			t.Errorf("%s: body says %q", what, string(body)[max(0, at-60):min(len(body), at+60)])
		}
	}
	for _, model := range []string{"local/m", "openai/gpt-4o", "tr/openai/gpt-4o"} {
		resp, body := postChat(t, proxy, `{"model":"`+model+`","messages":[]}`, "")
		if resp.Header.Get("X-Bursty-Route") == "" || !strings.Contains(string(body), `"bursty":{`) {
			t.Errorf("%s: missing BurstyRouter names: %v %s", model, resp.Header, body)
		}
		check(model, resp, body)
	}
	for _, path := range []string{"/", "/metrics", "/stats", "/recent", "/healthz", "/config/backups", "/v1/models", "/nope"} {
		resp, body := get(t, proxy, path, "")
		check(path, resp, body)
		if path == "/metrics" && !strings.Contains(string(body), "bursty_requests_total") {
			t.Errorf("/metrics lost the bursty_ names:\n%.300s", body)
		}
		if path == "/nope" && !strings.Contains(string(body), `"source":"bursty"`) {
			t.Errorf("/nope error.source must be bursty, got %s", body)
		}
		if path == "/v1/models" && !strings.Contains(string(body), `"owned_by":"bursty-alias"`) {
			t.Errorf("/v1/models alias owned_by must be bursty-alias, got %s", body)
		}
	}
}
