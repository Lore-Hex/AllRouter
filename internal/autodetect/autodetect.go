package autodetect

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"

	"github.com/Lore-Hex/AllRouter/internal/brand"
	"github.com/Lore-Hex/AllRouter/internal/config"
	"github.com/Lore-Hex/AllRouter/internal/upstream"
)

// DefaultProbeTimeout is the per-candidate local server probe budget.
const DefaultProbeTimeout = 750 * time.Millisecond

// Probe is one local server candidate to test.
type Probe struct {
	Name string
	URL  string
}

// Result describes a responsive local OpenAI-compatible server.
type Result struct {
	Name       string
	URL        string
	ModelCount int
	Models     []string
}

// DefaultProbes returns local server candidates in startup preference order.
func DefaultProbes(lookupEnv func(string) (string, bool)) []Probe {
	var probes []Probe
	if value, ok := lookupEnv("OLLAMA_HOST"); ok && strings.TrimSpace(value) != "" {
		probes = append(probes, Probe{Name: "Ollama", URL: normalizeOllamaHost(value)})
	}
	probes = append(probes,
		Probe{Name: "Ollama", URL: "127.0.0.1:11434"},
		Probe{Name: "LM Studio", URL: "127.0.0.1:1234"},
		Probe{Name: "llama.cpp", URL: "127.0.0.1:8080"},
		Probe{Name: "vLLM", URL: "127.0.0.1:8000"},
	)
	return probes
}

// normalizeOllamaHost applies Ollama's default port 11434 when OLLAMA_HOST
// gives a host without a scheme or port, while preserving explicit http:// (80)
// and https:// (443) addresses.
func normalizeOllamaHost(raw string) string {
	raw = strings.TrimSpace(raw)
	if raw == "" || strings.Contains(raw, "://") {
		return raw
	}
	if ip := net.ParseIP(raw); ip != nil {
		return net.JoinHostPort(raw, "11434")
	}
	if strings.HasPrefix(raw, ":") {
		return "127.0.0.1" + raw
	}
	parsed, err := url.Parse("http://" + raw)
	if err != nil || parsed.Hostname() == "" || parsed.Port() != "" {
		return raw
	}
	parsed.Host = net.JoinHostPort(parsed.Hostname(), "11434")
	return strings.TrimPrefix(parsed.String(), "http://")
}

// Detect probes candidates in order and returns the first responsive server.
func Detect(ctx context.Context, probes []Probe, timeout time.Duration, client *http.Client) (Result, bool) {
	if timeout <= 0 {
		timeout = DefaultProbeTimeout
	}
	if client == nil {
		client = http.DefaultClient
	}
	for _, probe := range probes {
		result, err := probeServer(ctx, probe, timeout, client, true)
		if err == nil {
			return result, true
		}
	}
	return Result{}, false
}

// DetectAll probes every candidate at once and returns each server that
// answered, in preference order and without repeats.
func DetectAll(ctx context.Context, probes []Probe, timeout time.Duration, client *http.Client) []Result {
	results := make([]*Result, len(probes))
	var wg sync.WaitGroup
	for i, probe := range probes {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if result, err := probeServer(ctx, probe, timeout, client, true); err == nil {
				results[i] = &result
			}
		}()
	}
	wg.Wait()
	seen := make(map[string]bool, len(results))
	var found []Result
	for _, result := range results {
		if result == nil || seen[CanonicalLoopback(result.URL)] {
			continue
		}
		seen[CanonicalLoopback(result.URL)] = true
		found = append(found, *result)
	}
	return found
}

// CanonicalLoopback treats localhost and 127.0.0.1 as one address, so
// OLLAMA_HOST=localhost:11434 is not counted as a second server.
func CanonicalLoopback(baseURL string) string {
	parsed, err := url.Parse(baseURL)
	if err != nil {
		return baseURL
	}
	switch parsed.Hostname() {
	case "localhost", "0.0.0.0", "::1", "::":
		return parsed.Scheme + "://127.0.0.1:" + parsed.Port() + parsed.Path
	}
	return baseURL
}

// modelEntry is what is used of one entry in a server's model list.
type modelEntry struct {
	ID      string `json:"id"`
	OwnedBy string `json:"owned_by"`
}

// ProbeServer performs one GET /v1/models probe.
func ProbeServer(ctx context.Context, probe Probe, timeout time.Duration, client *http.Client) (Result, error) {
	return probeServer(ctx, probe, timeout, client, false)
}

func probeServer(ctx context.Context, probe Probe, timeout time.Duration, client *http.Client, skipSelf bool) (Result, error) {
	if timeout <= 0 {
		timeout = DefaultProbeTimeout
	}
	if client == nil {
		client = http.DefaultClient
	}
	baseURL, err := NormalizeBase(probe.URL)
	if err != nil {
		return Result{}, err
	}
	probeCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	req, err := http.NewRequestWithContext(probeCtx, http.MethodGet, baseURL+"/models", nil)
	if err != nil {
		return Result{}, err
	}
	resp, err := client.Do(req)
	if err != nil {
		return Result{}, err
	}
	defer resp.Body.Close()
	if skipSelf {
		for _, name := range []string{"Proxy", "Route"} {
			for _, hdr := range brand.Headers(name) {
				if resp.Header.Get(hdr) != "" {
					_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
					return Result{}, fmt.Errorf("%s is this program", config.DisplayURL(baseURL))
				}
			}
		}
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
		return Result{}, fmt.Errorf("%s returned %s", config.DisplayURL(baseURL), resp.Status)
	}
	var payload struct {
		Data []modelEntry `json:"data"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&payload); err != nil {
		return Result{}, err
	}
	models := make([]string, 0, len(payload.Data))
	for _, entry := range payload.Data {
		if entry.ID != "" {
			models = append(models, entry.ID)
		}
	}
	flavor := detectFlavorFromResponse(resp.Header, payload.Data)
	if flavor == "" && isOllamaVersion(probeCtx, baseURL, client) {
		flavor = "Ollama"
	}
	if flavor == "" {
		flavor = fallbackFlavor(probe.Name, baseURL)
	}
	return Result{
		Name:       flavor,
		URL:        baseURL,
		ModelCount: len(payload.Data),
		Models:     models,
	}, nil
}

// detectFlavorFromResponse lets what the server says in headers or owned_by
// win over port-based guesses.
func detectFlavorFromResponse(header http.Header, models []modelEntry) string {
	server := strings.ToLower(header.Get("Server"))
	switch {
	case strings.Contains(server, "llama.cpp"):
		return "llama.cpp"
	case strings.Contains(server, "ollama"):
		return "Ollama"
	case strings.Contains(server, "vllm"):
		return "vLLM"
	}
	for _, model := range models {
		switch strings.ToLower(strings.TrimSpace(model.OwnedBy)) {
		case "library":
			return "Ollama"
		case "llamacpp":
			return "llama.cpp"
		case "vllm":
			return "vLLM"
		}
	}
	return ""
}

// isOllamaVersion sends one quick GET /api/version to identify Ollama on a
// custom port when /v1/models does not carry owned_by "library".
func isOllamaVersion(ctx context.Context, baseURL string, client *http.Client) bool {
	rootURL := strings.TrimSuffix(strings.TrimRight(baseURL, "/"), "/v1")
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rootURL+"/api/version", nil)
	if err != nil {
		return false
	}
	resp, err := client.Do(req)
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
		return false
	}
	var payload struct {
		Version string `json:"version"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 4096)).Decode(&payload); err != nil {
		return false
	}
	return strings.TrimSpace(payload.Version) != ""
}

func fallbackFlavor(name, baseURL string) string {
	if trimmed := strings.TrimSpace(name); trimmed != "" && trimmed != "OpenAI-compatible" {
		return trimmed
	}
	return flavorName("", baseURL)
}

// NormalizeBase returns an OpenAI-compatible base URL ending in /v1.
func NormalizeBase(raw string) (string, error) {
	if strings.TrimSpace(raw) == "" {
		return "", fmt.Errorf("probe URL is empty")
	}
	return upstream.NormalizeOpenAIBase(raw)
}

// GuessFlavor returns a best-effort local server flavor for display.
func GuessFlavor(raw string) string {
	baseURL, err := NormalizeBase(raw)
	if err != nil {
		return "OpenAI-compatible"
	}
	return flavorName("", baseURL)
}

func flavorName(name, baseURL string) string {
	if strings.TrimSpace(name) != "" {
		return strings.TrimSpace(name)
	}
	parsed, err := url.Parse(baseURL)
	if err != nil {
		return "OpenAI-compatible"
	}
	switch parsed.Port() {
	case "11434":
		return "Ollama"
	case "1234":
		return "LM Studio"
	case "8080":
		return "llama.cpp"
	case "8000":
		return "vLLM"
	default:
		return "OpenAI-compatible"
	}
}
