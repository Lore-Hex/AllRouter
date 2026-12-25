package localinfo

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
)

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func jsonResponse(req *http.Request, status int, body string) *http.Response {
	rec := httptest.NewRecorder()
	rec.Header().Set("Content-Type", "application/json")
	rec.WriteHeader(status)
	_, _ = io.WriteString(rec, body)
	resp := rec.Result()
	resp.Request = req
	return resp
}

func TestInspectOllama(t *testing.T) {
	t.Parallel()

	client := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		switch r.URL.Path {
		case "/api/tags":
			return jsonResponse(r, http.StatusOK, `{"models":[
				{"name":"qwen3:32b"},
				{"name":"llama3.2:latest"},
				{"name":"nomic-embed-text:latest"},
				{"name":"legacy:7b"}
			]}`), nil
		case "/api/ps":
			return jsonResponse(r, http.StatusOK, `{"models":[
				{"name":"qwen3:32b","context_length":65536}
			]}`), nil
		case "/api/show":
			var body struct {
				Model string `json:"model"`
			}
			_ = json.NewDecoder(r.Body).Decode(&body)
			switch body.Model {
			case "qwen3:32b":
				return jsonResponse(r, http.StatusOK, `{
					"parameters": "num_ctx 32768\ntemperature 0.7",
					"capabilities": ["completion", "tools"],
					"details": {"family": "qwen3"},
					"model_info": {"general.architecture": "qwen3", "qwen3.context_length": 131072}
				}`), nil
			case "llama3.2:latest":
				// Not loaded in /api/ps and no num_ctx: ContextWindow must stay unknown (0).
				return jsonResponse(r, http.StatusOK, `{
					"capabilities": ["completion"],
					"details": {"family": "llama"},
					"model_info": {"llama.context_length": 131072}
				}`), nil
			case "nomic-embed-text:latest":
				return jsonResponse(r, http.StatusOK, `{
					"parameters": "num_ctx 8192",
					"capabilities": ["embedding"],
					"model_info": {"general.architecture": "nomic-bert", "nomic-bert.context_length": 8192}
				}`), nil
			case "legacy:7b":
				// Older Ollama without capabilities field: Tools and Embedding must stay Unknown.
				return jsonResponse(r, http.StatusOK, `{
					"parameters": "num_ctx 16384",
					"model_info": {"mistral.context_length": 32768}
				}`), nil
			}
			return jsonResponse(r, http.StatusNotFound, `{"error":"not found"}`), nil
		default:
			return jsonResponse(r, http.StatusNotFound, `{"error":"unexpected path"}`), nil
		}
	})}

	got, err := Inspect(context.Background(), "http://127.0.0.1:11434/v1", "Ollama", client)
	if err != nil {
		t.Fatalf("Inspect() error = %v", err)
	}
	want := []Model{
		{
			Name:             "qwen3:32b",
			ContextWindow:    65536, // /api/ps wins over parameters num_ctx
			MaxContextWindow: 131072,
			Tools:            Supported,
			Embedding:        Unsupported,
		},
		{
			Name:             "llama3.2:latest",
			ContextWindow:    0, // unloaded and no num_ctx -> stays unknown
			MaxContextWindow: 131072,
			Tools:            Unsupported,
			Embedding:        Unsupported,
		},
		{
			Name:             "nomic-embed-text:latest",
			ContextWindow:    8192,
			MaxContextWindow: 8192,
			Tools:            Unsupported,
			Embedding:        Supported,
		},
		{
			Name:             "legacy:7b",
			ContextWindow:    16384,
			MaxContextWindow: 32768,
			Tools:            Unknown,
			Embedding:        Unknown,
		},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("Inspect() =\n%#v\nwant:\n%#v", got, want)
	}
}

func TestInspectOllamaBoundsConcurrentShows(t *testing.T) {
	t.Parallel()

	var (
		inFlight int32
		maxSeen  int32
		gate     = make(chan struct{})
		entered  = make(chan struct{}, 20)
	)
	client := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		switch r.URL.Path {
		case "/api/tags":
			return jsonResponse(r, http.StatusOK, `{"models":[
				{"name":"m1"},{"name":"m2"},{"name":"m3"},{"name":"m4"},
				{"name":"m5"},{"name":"m6"},{"name":"m7"},{"name":"m8"}
			]}`), nil
		case "/api/ps":
			return jsonResponse(r, http.StatusOK, `{"models":[]}`), nil
		case "/api/show":
			cur := atomic.AddInt32(&inFlight, 1)
			for {
				prev := atomic.LoadInt32(&maxSeen)
				if cur <= prev || atomic.CompareAndSwapInt32(&maxSeen, prev, cur) {
					break
				}
			}
			entered <- struct{}{}
			<-gate
			atomic.AddInt32(&inFlight, -1)
			return jsonResponse(r, http.StatusOK, `{"capabilities":["completion","tools"]}`), nil
		default:
			return jsonResponse(r, http.StatusNotFound, `{}`), nil
		}
	})}

	done := make(chan []Model, 1)
	go func() {
		models, err := Inspect(context.Background(), "http://127.0.0.1:11434", "Ollama", client)
		if err != nil {
			t.Errorf("Inspect() error = %v", err)
		}
		done <- models
	}()

	// Wait until maxConcurrentShows requests are in flight, then release all.
	for range maxConcurrentShows {
		<-entered
	}
	if got := atomic.LoadInt32(&inFlight); got > maxConcurrentShows {
		t.Fatalf("concurrent /api/show = %d, want <= %d", got, maxConcurrentShows)
	}
	close(gate)
	models := <-done
	if len(models) != 8 {
		t.Fatalf("len(models) = %d, want 8", len(models))
	}
	if got := atomic.LoadInt32(&maxSeen); got > maxConcurrentShows {
		t.Fatalf("max concurrent /api/show = %d, want <= %d", got, maxConcurrentShows)
	}
}

func TestLoadOllamaContext(t *testing.T) {
	t.Parallel()

	var generatedModel string
	var loaded atomic.Bool
	client := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		switch r.URL.Path {
		case "/api/generate":
			var req map[string]any
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				t.Errorf("decode /api/generate: %v", err)
			}
			generatedModel, _ = req["model"].(string)
			if _, hasPrompt := req["prompt"]; hasPrompt {
				t.Errorf("/api/generate should be an empty load request, got %#v", req)
			}
			loaded.Store(true)
			return jsonResponse(r, http.StatusOK, `{"model":"llama3.2:latest","done":true,"done_reason":"load"}`), nil
		case "/api/ps":
			if !loaded.Load() {
				return jsonResponse(r, http.StatusOK, `{"models":[]}`), nil
			}
			return jsonResponse(r, http.StatusOK, `{"models":[{"name":"llama3.2:latest","context_length":4096}]}`), nil
		default:
			return jsonResponse(r, http.StatusNotFound, `{}`), nil
		}
	})}

	got, err := LoadOllamaContext(context.Background(), "http://127.0.0.1:11434/v1", "llama3.2", client)
	if err != nil {
		t.Fatalf("LoadOllamaContext() error = %v", err)
	}
	if generatedModel != "llama3.2" {
		t.Fatalf("generated model = %q, want llama3.2", generatedModel)
	}
	if got != 4096 {
		t.Fatalf("context = %d, want 4096", got)
	}
}

func TestInspectServersTable(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name      string
		kind      string
		baseURL   string
		responses map[string]string
		want      []Model
	}{
		{
			name:    "llama.cpp props and models meta",
			kind:    "llama.cpp",
			baseURL: "http://127.0.0.1:8080/v1",
			responses: map[string]string{
				"/props":     `{"default_generation_settings":{"n_ctx":32768},"model_alias":"qwen-coder"}`,
				"/v1/models": `{"data":[{"id":"qwen-coder.gguf","meta":{"n_ctx_train":131072}}]}`,
			},
			want: []Model{{
				Name:             "qwen-coder.gguf",
				ContextWindow:    32768,
				MaxContextWindow: 131072,
				Tools:            Unknown,
				Embedding:        Unknown,
			}},
		},
		{
			name:    "LM Studio /api/v0/models",
			kind:    "LM Studio",
			baseURL: "http://127.0.0.1:1234/v1",
			responses: map[string]string{
				"/api/v0/models": `{"data":[
					{"id":"qwen2.5-coder-32b","type":"llm","loaded_context_length":32768,"max_context_length":131072,"capabilities":["tool_use"]},
					{"id":"unloaded-llm","type":"llm","max_context_length":65536,"capabilities":[]},
					{"id":"nomic-embed","type":"embeddings","max_context_length":2048}
				]}`,
			},
			want: []Model{
				{
					Name:             "qwen2.5-coder-32b",
					ContextWindow:    32768,
					MaxContextWindow: 131072,
					Tools:            Supported,
					Embedding:        Unsupported,
				},
				{
					Name:             "unloaded-llm",
					ContextWindow:    0,
					MaxContextWindow: 65536,
					Tools:            Unsupported,
					Embedding:        Unsupported,
				},
				{
					Name:             "nomic-embed",
					ContextWindow:    0,
					MaxContextWindow: 2048,
					Tools:            Unsupported,
					Embedding:        Supported,
				},
			},
		},
		{
			name:    "vLLM /v1/models max_model_len",
			kind:    "vLLM",
			baseURL: "http://127.0.0.1:8000",
			responses: map[string]string{
				"/v1/models": `{"data":[{"id":"Qwen/Qwen2.5-Coder-32B-Instruct","owned_by":"vllm","max_model_len":40960}]}`,
			},
			want: []Model{{
				Name:             "Qwen/Qwen2.5-Coder-32B-Instruct",
				ContextWindow:    40960,
				MaxContextWindow: 0,
				Tools:            Unknown,
				Embedding:        Unknown,
			}},
		},
		{
			name:    "generic OpenAI-compatible leaves unknown fields unknown",
			kind:    "OpenAI-compatible",
			baseURL: "http://127.0.0.1:9999/v1",
			responses: map[string]string{
				"/v1/models": `{"data":[{"id":"custom-model"}]}`,
			},
			want: []Model{{
				Name:             "custom-model",
				ContextWindow:    0,
				MaxContextWindow: 0,
				Tools:            Unknown,
				Embedding:        Unknown,
			}},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			client := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				body, ok := tt.responses[r.URL.Path]
				if !ok {
					return jsonResponse(r, http.StatusNotFound, `{"error":"not found"}`), nil
				}
				return jsonResponse(r, http.StatusOK, body), nil
			})}
			got, err := Inspect(context.Background(), tt.baseURL, tt.kind, client)
			if err != nil {
				t.Fatalf("Inspect() error = %v", err)
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Fatalf("Inspect() =\n%#v\nwant:\n%#v", got, tt.want)
			}
		})
	}
}

func TestInspectGracefulFallbacksAndMultimodalKeys(t *testing.T) {
	t.Parallel()

	// Multimodal Ollama model with both text and vision context_length keys,
	// tabs in parameters, and /api/ps returning 500 (must degrade gracefully).
	ollamaClient := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		switch r.URL.Path {
		case "/api/tags":
			return jsonResponse(r, http.StatusOK, `{"models":[{"name":"gemma3:27b"},{"name":"broken:1b"}]}`), nil
		case "/api/ps":
			return jsonResponse(r, http.StatusInternalServerError, `{"error":"ps unavailable"}`), nil
		case "/api/show":
			var req struct {
				Model string `json:"model"`
			}
			_ = json.NewDecoder(r.Body).Decode(&req)
			if req.Model == "broken:1b" {
				return jsonResponse(r, http.StatusInternalServerError, `{"error":"boom"}`), nil
			}
			return jsonResponse(r, http.StatusOK, `{
				"parameters": "num_ctx\t16384\nnum_ctx\t32768",
				"capabilities": ["completion", "vision", "tools"],
				"model_info": {
					"gemma3.vision.context_length": 4096,
					"gemma3.context_length": 131072
				}
			}`), nil
		default:
			return jsonResponse(r, http.StatusNotFound, `{}`), nil
		}
	})}
	got, err := Inspect(context.Background(), "http://127.0.0.1:11434", "Ollama", ollamaClient)
	if err != nil {
		t.Fatalf("Inspect(Ollama fallback) error = %v", err)
	}
	want := []Model{
		{Name: "gemma3:27b", ContextWindow: 32768, MaxContextWindow: 131072, Tools: Supported, Embedding: Unsupported},
		{Name: "broken:1b", ContextWindow: 0, MaxContextWindow: 0, Tools: Unknown, Embedding: Unknown},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %#v, want %#v", got, want)
	}

	// LM Studio older version without /api/v0/models falls back to /v1/models.
	lmsClient := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.URL.Path == "/v1/models" {
			return jsonResponse(r, http.StatusOK, `{"data":[{"id":"old-lms-model"}]}`), nil
		}
		return jsonResponse(r, http.StatusNotFound, `{"error":"missing"}`), nil
	})}
	got, err = Inspect(context.Background(), "http://127.0.0.1:1234/v1", "LM Studio", lmsClient)
	if err != nil {
		t.Fatalf("Inspect(LM Studio fallback) error = %v", err)
	}
	if !reflect.DeepEqual(got, []Model{{Name: "old-lms-model"}}) {
		t.Fatalf("LM Studio fallback = %#v", got)
	}

	// llama.cpp when /props is disabled (404) still reports models and n_ctx_train.
	llamaClient := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.URL.Path == "/v1/models" {
			return jsonResponse(r, http.StatusOK, `{"data":[{"id":"m.gguf","meta":{"n_ctx_train":65536}}]}`), nil
		}
		return jsonResponse(r, http.StatusNotFound, `{"error":"props disabled"}`), nil
	})}
	got, err = Inspect(context.Background(), "http://127.0.0.1:8080/v1", "llama.cpp", llamaClient)
	if err != nil {
		t.Fatalf("Inspect(llama.cpp no props) error = %v", err)
	}
	if !reflect.DeepEqual(got, []Model{{Name: "m.gguf", MaxContextWindow: 65536}}) {
		t.Fatalf("llama.cpp fallback = %#v", got)
	}
}

func TestInspectBoundsOversizedBody(t *testing.T) {
	t.Parallel()

	oversized := `{"data":[{"id":"` + strings.Repeat("a", maxResponseBytes+1024) + `"}]}`
	client := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		return jsonResponse(r, http.StatusOK, oversized), nil
	})}
	if _, err := Inspect(context.Background(), "http://127.0.0.1:8000", "vLLM", client); err == nil {
		t.Fatal("Inspect(oversized) error = nil, want truncated JSON error")
	}
}

func TestInspectReadsKnownWindowFieldsForAnyKind(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name      string
		kind      string
		responses map[string]string
		wantCtx   int
	}{
		{
			name: "max_model_len under llama.cpp kind",
			kind: "llama.cpp",
			responses: map[string]string{
				"/v1/models": `{"data":[{"id":"Qwen/Qwen3","max_model_len":8192}]}`,
			},
			wantCtx: 8192,
		},
		{
			name: "context_length under vLLM kind",
			kind: "vLLM",
			responses: map[string]string{
				"/v1/models": `{"data":[{"id":"mlx-qwen","context_length":16384}]}`,
			},
			wantCtx: 16384,
		},
		{
			name: "LM Studio on custom port under OpenAI-compatible kind",
			kind: "OpenAI-compatible",
			responses: map[string]string{
				"/v1/models":     `{"data":[{"id":"lms-model"}]}`,
				"/api/v0/models": `{"data":[{"id":"lms-model","type":"llm","loaded_context_length":12288,"capabilities":["tool_use"]}]}`,
			},
			wantCtx: 12288,
		},
		{
			name: "llama.cpp on custom port under OpenAI-compatible kind",
			kind: "OpenAI-compatible",
			responses: map[string]string{
				"/v1/models": `{"data":[{"id":"m.gguf"}]}`,
				"/props":     `{"default_generation_settings":{"n_ctx":4096}}`,
			},
			wantCtx: 4096,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			client := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				if body, ok := tt.responses[r.URL.Path]; ok {
					return jsonResponse(r, http.StatusOK, body), nil
				}
				return jsonResponse(r, http.StatusNotFound, `{}`), nil
			})}
			got, err := Inspect(context.Background(), "http://127.0.0.1:9999/v1", tt.kind, client)
			if err != nil {
				t.Fatalf("Inspect() error = %v", err)
			}
			if len(got) != 1 || got[0].ContextWindow != tt.wantCtx {
				t.Fatalf("Inspect() = %#v, want ContextWindow=%d", got, tt.wantCtx)
			}
		})
	}
}
