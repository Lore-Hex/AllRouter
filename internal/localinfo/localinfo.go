// Package localinfo inspects local model servers for per-model context windows
// and capabilities without guessing values a server does not report.
package localinfo

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	// maxResponseBytes caps metadata responses from local servers.
	maxResponseBytes = 2 << 20
	// requestTimeout caps each metadata request so doctor stays responsive.
	requestTimeout = 3 * time.Second
	// loadTimeout caps Ollama's empty /api/generate warm-load request.
	loadTimeout = 60 * time.Second
	// maxConcurrentShows limits parallel /api/show calls against Ollama.
	maxConcurrentShows = 4
)

// Support is a tri-state answer so unknown values stay unknown rather than guessed.
type Support uint8

const (
	Unknown Support = iota
	Supported
	Unsupported
)

// String returns "yes", "no", or "unknown".
func (s Support) String() string {
	switch s {
	case Supported:
		return "yes"
	case Unsupported:
		return "no"
	default:
		return "unknown"
	}
}

// MarshalJSON encodes Support as "yes", "no", or "unknown".
func (s Support) MarshalJSON() ([]byte, error) {
	return json.Marshal(s.String())
}

// Model describes what a local server reports about one model.
// Zero values mean the server did not report that property.
type Model struct {
	Name             string  `json:"name"`
	ContextWindow    int     `json:"context_window,omitempty"`
	MaxContextWindow int     `json:"max_context_window,omitempty"`
	Tools            Support `json:"tools"`
	Embedding        Support `json:"embedding"`
}

// Inspect returns the models reported by a local server at baseURL.
// kind identifies the server flavor (e.g. "Ollama", "LM Studio", "llama.cpp", "vLLM").
func Inspect(ctx context.Context, baseURL, kind string, client *http.Client) ([]Model, error) {
	rootURL, v1URL, err := splitServerURL(baseURL)
	if err != nil {
		return nil, err
	}
	if client == nil {
		client = http.DefaultClient
	}
	switch normalizeKind(kind) {
	case "ollama":
		return inspectOllama(ctx, rootURL, v1URL, client)
	case "llama.cpp":
		return inspectLlamaCpp(ctx, rootURL, v1URL, client)
	case "lm studio":
		return inspectLMStudio(ctx, rootURL, v1URL, client)
	case "vllm":
		return inspectOpenAI(ctx, rootURL, v1URL, client, false)
	default:
		return inspectOpenAI(ctx, rootURL, v1URL, client, true)
	}
}

// LoadOllamaContext loads model on an Ollama server with an empty /api/generate
// request and then reads its active context_length from /api/ps.
// Call this only when launching a tool for a chosen model whose context window
// is unknown; never call it from doctor.
func LoadOllamaContext(ctx context.Context, baseURL, model string, client *http.Client) (int, error) {
	rootURL, _, err := splitServerURL(baseURL)
	if err != nil {
		return 0, err
	}
	if strings.TrimSpace(model) == "" {
		return 0, fmt.Errorf("model name is empty")
	}
	if client == nil {
		client = http.DefaultClient
	}
	payload, err := json.Marshal(map[string]string{"model": model})
	if err != nil {
		return 0, err
	}
	reqCtx, cancel := context.WithTimeout(ctx, loadTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, rootURL+"/api/generate", bytes.NewReader(payload))
	if err != nil {
		return 0, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := client.Do(req)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, maxResponseBytes))
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return 0, fmt.Errorf("ollama /api/generate returned %s", resp.Status)
	}

	loaded, err := fetchOllamaPS(ctx, rootURL, client)
	if err != nil {
		return 0, err
	}
	return lookupOllamaLoaded(loaded, model), nil
}

// OllamaModelMatch reports whether two Ollama model names refer to the same
// model, treating an omitted tag as ":latest".
func OllamaModelMatch(a, b string) bool {
	a = strings.TrimSpace(a)
	b = strings.TrimSpace(b)
	if a == "" || b == "" {
		return false
	}
	if a == b {
		return true
	}
	return withDefaultLatest(a) == withDefaultLatest(b)
}

func withDefaultLatest(name string) string {
	if !strings.Contains(name, ":") {
		return name + ":latest"
	}
	return name
}

func normalizeKind(kind string) string {
	switch strings.ToLower(strings.TrimSpace(kind)) {
	case "ollama":
		return "ollama"
	case "llama.cpp", "llamacpp", "llama-cpp":
		return "llama.cpp"
	case "lm studio", "lmstudio", "lm-studio":
		return "lm studio"
	case "vllm":
		return "vllm"
	default:
		return ""
	}
}

func splitServerURL(raw string) (rootURL, v1URL string, err error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return "", "", fmt.Errorf("server URL is empty")
	}
	if !strings.Contains(raw, "://") {
		raw = "http://" + raw
	}
	parsed, err := url.Parse(raw)
	if err != nil {
		return "", "", err
	}
	if parsed.Scheme == "" || parsed.Host == "" {
		return "", "", fmt.Errorf("server URL must include scheme and host")
	}
	parsed.RawQuery = ""
	parsed.Fragment = ""
	parsed.Path = strings.TrimRight(parsed.Path, "/")
	parsed.Path = strings.TrimSuffix(parsed.Path, "/v1")
	rootURL = strings.TrimRight(parsed.String(), "/")
	return rootURL, rootURL + "/v1", nil
}

func inspectOllama(ctx context.Context, rootURL, v1URL string, client *http.Client) ([]Model, error) {
	var tags struct {
		Models []struct {
			Name  string `json:"name"`
			Model string `json:"model"`
		} `json:"models"`
	}
	if status, err := getJSON(ctx, client, rootURL+"/api/tags", &tags); err != nil {
		if status == http.StatusNotFound {
			return inspectOpenAI(ctx, rootURL, v1URL, client, false)
		}
		return nil, err
	}
	loaded, _ := fetchOllamaPS(ctx, rootURL, client)

	models := make([]Model, 0, len(tags.Models))
	for _, entry := range tags.Models {
		name := strings.TrimSpace(entry.Name)
		if name == "" {
			name = strings.TrimSpace(entry.Model)
		}
		if name == "" {
			continue
		}
		models = append(models, Model{Name: name})
	}

	sem := make(chan struct{}, maxConcurrentShows)
	var wg sync.WaitGroup
	for i := range models {
		wg.Add(1)
		go func() {
			defer wg.Done()
			select {
			case sem <- struct{}{}:
				defer func() { <-sem }()
			case <-ctx.Done():
				return
			}
			applyOllamaShow(ctx, rootURL, client, &models[i])
			// /api/ps reports the active context length of a loaded model, which
			// overrides any Modelfile default.
			if ctxLen := lookupOllamaLoaded(loaded, models[i].Name); ctxLen > 0 {
				models[i].ContextWindow = ctxLen
			}
		}()
	}
	wg.Wait()
	return models, nil
}

func fetchOllamaPS(ctx context.Context, rootURL string, client *http.Client) (map[string]int, error) {
	var ps struct {
		Models []struct {
			Name          string      `json:"name"`
			Model         string      `json:"model"`
			ContextLength json.Number `json:"context_length"`
		} `json:"models"`
	}
	if _, err := getJSON(ctx, client, rootURL+"/api/ps", &ps); err != nil {
		return nil, err
	}
	loaded := make(map[string]int, len(ps.Models))
	for _, entry := range ps.Models {
		ctxLen := numberToPositiveInt(entry.ContextLength)
		if ctxLen <= 0 {
			continue
		}
		if name := strings.TrimSpace(entry.Name); name != "" {
			loaded[name] = ctxLen
		}
		if name := strings.TrimSpace(entry.Model); name != "" {
			loaded[name] = ctxLen
		}
	}
	return loaded, nil
}

func lookupOllamaLoaded(loaded map[string]int, model string) int {
	if len(loaded) == 0 {
		return 0
	}
	if n := loaded[model]; n > 0 {
		return n
	}
	for name, n := range loaded {
		if n > 0 && OllamaModelMatch(name, model) {
			return n
		}
	}
	return 0
}

func applyOllamaShow(ctx context.Context, rootURL string, client *http.Client, model *Model) {
	payload, err := json.Marshal(map[string]string{"model": model.Name})
	if err != nil {
		return
	}
	var show struct {
		Parameters   string         `json:"parameters"`
		Capabilities []string       `json:"capabilities"`
		ModelInfo    map[string]any `json:"model_info"`
		Details      struct {
			Family string `json:"family"`
		} `json:"details"`
	}
	if _, err := postJSON(ctx, client, rootURL+"/api/show", payload, &show); err != nil {
		return
	}
	if maxCtx := ollamaMaxContext(show.ModelInfo, show.Details.Family); maxCtx > 0 {
		model.MaxContextWindow = maxCtx
	}
	if numCtx := parseOllamaNumCtx(show.Parameters); numCtx > 0 {
		model.ContextWindow = numCtx
	}
	if len(show.Capabilities) > 0 {
		var hasTools, hasEmbedding, hasCompletion bool
		for _, cap := range show.Capabilities {
			switch strings.ToLower(strings.TrimSpace(cap)) {
			case "tools":
				hasTools = true
			case "embedding":
				hasEmbedding = true
			case "completion":
				hasCompletion = true
			}
		}
		if hasTools {
			model.Tools = Supported
		} else {
			model.Tools = Unsupported
		}
		if hasEmbedding && !hasCompletion {
			model.Embedding = Supported
		} else if hasCompletion {
			model.Embedding = Unsupported
		}
	}
}

func ollamaMaxContext(modelInfo map[string]any, family string) int {
	if len(modelInfo) == 0 {
		return 0
	}
	if arch, ok := modelInfo["general.architecture"].(string); ok && strings.TrimSpace(arch) != "" {
		if n := numberToPositiveInt(modelInfo[strings.TrimSpace(arch)+".context_length"]); n > 0 {
			return n
		}
	}
	if family = strings.TrimSpace(family); family != "" {
		if n := numberToPositiveInt(modelInfo[family+".context_length"]); n > 0 {
			return n
		}
	}
	keys := make([]string, 0, len(modelInfo))
	for k := range modelInfo {
		if strings.HasSuffix(k, ".context_length") {
			keys = append(keys, k)
		}
	}
	sort.Strings(keys)
	// Prefer a non-vision key when multimodal models report both text and vision lengths.
	for _, k := range keys {
		if strings.Contains(k, ".vision.") {
			continue
		}
		if n := numberToPositiveInt(modelInfo[k]); n > 0 {
			return n
		}
	}
	for _, k := range keys {
		if n := numberToPositiveInt(modelInfo[k]); n > 0 {
			return n
		}
	}
	return 0
}

func parseOllamaNumCtx(parameters string) int {
	var numCtx int
	for _, line := range strings.Split(parameters, "\n") {
		fields := strings.Fields(line)
		if len(fields) >= 2 && fields[0] == "num_ctx" {
			if n, err := strconv.Atoi(fields[1]); err == nil && n > 0 {
				numCtx = n
			}
		}
	}
	return numCtx
}

func inspectLlamaCpp(ctx context.Context, rootURL, v1URL string, client *http.Client) ([]Model, error) {
	var props struct {
		ModelAlias                string `json:"model_alias"`
		DefaultGenerationSettings struct {
			NCtx  json.Number `json:"n_ctx"`
			Model string      `json:"model"`
		} `json:"default_generation_settings"`
	}
	_, propsErr := getJSON(ctx, client, rootURL+"/props", &props)
	propsNCtx := numberToPositiveInt(props.DefaultGenerationSettings.NCtx)

	var list openAIModelList
	_, modelsErr := getJSON(ctx, client, v1URL+"/models", &list)
	if modelsErr != nil && propsErr != nil {
		return nil, modelsErr
	}
	if modelsErr == nil && len(list.Data) > 0 {
		out := make([]Model, 0, len(list.Data))
		for _, item := range list.Data {
			m := modelFromOpenAIItem(item)
			if m.Name == "" {
				continue
			}
			if m.ContextWindow == 0 {
				m.ContextWindow = propsNCtx
			}
			out = append(out, m)
		}
		return out, nil
	}
	if propsErr == nil {
		name := strings.TrimSpace(props.ModelAlias)
		if name == "" {
			name = strings.TrimSpace(props.DefaultGenerationSettings.Model)
		}
		if name != "" {
			return []Model{{Name: name, ContextWindow: propsNCtx}}, nil
		}
	}
	if modelsErr != nil {
		return nil, modelsErr
	}
	return nil, nil
}

func inspectLMStudio(ctx context.Context, rootURL, v1URL string, client *http.Client) ([]Model, error) {
	models, status, err := inspectLMStudioModels(ctx, rootURL, client)
	if err != nil {
		if status == http.StatusNotFound {
			return inspectOpenAI(ctx, rootURL, v1URL, client, false)
		}
		return nil, err
	}
	return models, nil
}

func inspectOpenAI(ctx context.Context, rootURL, v1URL string, client *http.Client, probeFallbackEndpoints bool) ([]Model, error) {
	var list openAIModelList
	if _, err := getJSON(ctx, client, v1URL+"/models", &list); err != nil {
		return nil, err
	}
	out := make([]Model, 0, len(list.Data))
	missingWindow := false
	for _, item := range list.Data {
		m := modelFromOpenAIItem(item)
		if m.Name == "" {
			continue
		}
		if m.ContextWindow == 0 {
			missingWindow = true
		}
		out = append(out, m)
	}
	if !probeFallbackEndpoints || !missingWindow {
		return out, nil
	}
	// When the server kind is unknown and /v1/models omitted a window, check
	// LM Studio's /api/v0/models and llama.cpp's /props so custom ports work.
	if lms, _, err := inspectLMStudioModels(ctx, rootURL, client); err == nil && len(lms) > 0 {
		return lms, nil
	}
	var props struct {
		DefaultGenerationSettings struct {
			NCtx json.Number `json:"n_ctx"`
		} `json:"default_generation_settings"`
	}
	if _, err := getJSON(ctx, client, rootURL+"/props", &props); err == nil {
		if nCtx := numberToPositiveInt(props.DefaultGenerationSettings.NCtx); nCtx > 0 {
			for i := range out {
				if out[i].ContextWindow == 0 {
					out[i].ContextWindow = nCtx
				}
			}
		}
	}
	return out, nil
}

func inspectLMStudioModels(ctx context.Context, rootURL string, client *http.Client) ([]Model, int, error) {
	var payload struct {
		Data []struct {
			ID                  string      `json:"id"`
			Type                string      `json:"type"`
			LoadedContextLength json.Number `json:"loaded_context_length"`
			MaxContextLength    json.Number `json:"max_context_length"`
			Capabilities        *[]string   `json:"capabilities"`
		} `json:"data"`
	}
	status, err := getJSON(ctx, client, rootURL+"/api/v0/models", &payload)
	if err != nil {
		return nil, status, err
	}
	out := make([]Model, 0, len(payload.Data))
	for _, item := range payload.Data {
		id := strings.TrimSpace(item.ID)
		if id == "" {
			continue
		}
		m := Model{
			Name:             id,
			ContextWindow:    numberToPositiveInt(item.LoadedContextLength),
			MaxContextWindow: numberToPositiveInt(item.MaxContextLength),
		}
		switch strings.ToLower(strings.TrimSpace(item.Type)) {
		case "embeddings", "embedding":
			m.Embedding = Supported
		case "llm", "vlm":
			m.Embedding = Unsupported
		}
		if item.Capabilities != nil {
			m.Tools = Unsupported
			for _, cap := range *item.Capabilities {
				switch strings.ToLower(strings.TrimSpace(cap)) {
				case "tool_use", "tools":
					m.Tools = Supported
				}
			}
		} else if m.Embedding == Supported {
			m.Tools = Unsupported
		}
		out = append(out, m)
	}
	return out, status, nil
}

type openAIModelList struct {
	Data []openAIModelItem `json:"data"`
}

type openAIModelItem struct {
	ID                  string      `json:"id"`
	MaxModelLen         json.Number `json:"max_model_len"`
	ContextLength       json.Number `json:"context_length"`
	LoadedContextLength json.Number `json:"loaded_context_length"`
	MaxContextLength    json.Number `json:"max_context_length"`
	NCtx                json.Number `json:"n_ctx"`
	Meta                struct {
		NCtxTrain json.Number `json:"n_ctx_train"`
		NCtx      json.Number `json:"n_ctx"`
	} `json:"meta"`
}

func modelFromOpenAIItem(item openAIModelItem) Model {
	return Model{
		Name: strings.TrimSpace(item.ID),
		ContextWindow: firstPositiveNumber(
			item.LoadedContextLength,
			item.ContextLength,
			item.MaxModelLen,
			item.NCtx,
			item.Meta.NCtx,
		),
		MaxContextWindow: firstPositiveNumber(
			item.MaxContextLength,
			item.Meta.NCtxTrain,
		),
	}
}

func firstPositiveNumber(nums ...json.Number) int {
	for _, n := range nums {
		if v := numberToPositiveInt(n); v > 0 {
			return v
		}
	}
	return 0
}

func getJSON(ctx context.Context, client *http.Client, targetURL string, dst any) (int, error) {
	reqCtx, cancel := context.WithTimeout(ctx, requestTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, targetURL, nil)
	if err != nil {
		return 0, err
	}
	return doJSON(client, req, dst)
}

func postJSON(ctx context.Context, client *http.Client, targetURL string, body []byte, dst any) (int, error) {
	reqCtx, cancel := context.WithTimeout(ctx, requestTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, targetURL, bytes.NewReader(body))
	if err != nil {
		return 0, err
	}
	req.Header.Set("Content-Type", "application/json")
	return doJSON(client, req, dst)
}

func doJSON(client *http.Client, req *http.Request, dst any) (int, error) {
	resp, err := client.Do(req)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
		return resp.StatusCode, fmt.Errorf("%s returned %s", req.URL.Path, resp.Status)
	}
	dec := json.NewDecoder(io.LimitReader(resp.Body, maxResponseBytes))
	dec.UseNumber()
	if err := dec.Decode(dst); err != nil {
		return resp.StatusCode, err
	}
	return resp.StatusCode, nil
}

func numberToPositiveInt(v any) int {
	switch n := v.(type) {
	case json.Number:
		s := strings.TrimSpace(string(n))
		if s == "" {
			return 0
		}
		if i, err := n.Int64(); err == nil {
			if i > 0 && i <= math.MaxInt {
				return int(i)
			}
			return 0
		}
		if f, err := n.Float64(); err == nil && f > 0 && f <= float64(math.MaxInt) && math.Trunc(f) == f {
			return int(f)
		}
	case int:
		if n > 0 {
			return n
		}
	case int64:
		if n > 0 && n <= math.MaxInt {
			return int(n)
		}
	}
	return 0
}
