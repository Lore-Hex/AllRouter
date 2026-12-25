package autodetect

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/Lore-Hex/AllRouter/internal/brand"
)

func TestDetectFound(t *testing.T) {
	t.Parallel()

	client := probeClient(map[string]probeResponse{
		"local.test": {status: http.StatusOK, body: `{"object":"list","data":[{"id":"a"},{"id":"b"}]}`},
	})
	result, ok := Detect(context.Background(), []Probe{{Name: "test", URL: "http://local.test"}}, 20*time.Millisecond, client)
	if !ok {
		t.Fatal("Detect() ok = false, want true")
	}
	if result.URL != "http://local.test/v1" || result.Name != "test" || result.ModelCount != 2 {
		t.Fatalf("Detect() = %#v", result)
	}
}

func TestDetectNotFound(t *testing.T) {
	t.Parallel()

	client := probeClient(map[string]probeResponse{
		"local.test": {status: http.StatusNotFound, body: `{"error":"missing"}`},
	})
	if result, ok := Detect(context.Background(), []Probe{{Name: "test", URL: "http://local.test"}}, 20*time.Millisecond, client); ok {
		t.Fatalf("Detect() = %#v, true; want no result", result)
	}
}

func TestDetectOrdering(t *testing.T) {
	t.Parallel()

	client := probeClient(map[string]probeResponse{
		"first.test":  {status: http.StatusBadGateway, body: `{"error":"down"}`},
		"second.test": {status: http.StatusOK, body: `{"data":[{"id":"second"}]}`},
		"third.test":  {status: http.StatusOK, body: `{"data":[{"id":"third"}]}`},
	})

	result, ok := Detect(context.Background(), []Probe{
		{Name: "first", URL: "http://first.test"},
		{Name: "second", URL: "http://second.test"},
		{Name: "third", URL: "http://third.test"},
	}, 20*time.Millisecond, client)
	if !ok {
		t.Fatal("Detect() ok = false, want true")
	}
	if result.Name != "second" || result.ModelCount != 1 {
		t.Fatalf("Detect() = %#v, want second", result)
	}
}

func TestDetectTimeout(t *testing.T) {
	t.Parallel()

	client := probeClient(map[string]probeResponse{
		"slow.test": {delay: 50 * time.Millisecond, status: http.StatusOK, body: `{"data":[{"id":"slow"}]}`},
		"fast.test": {status: http.StatusOK, body: `{"data":[{"id":"fast"},{"id":"other"}]}`},
	})

	start := time.Now()
	result, ok := Detect(context.Background(), []Probe{
		{Name: "slow", URL: "http://slow.test"},
		{Name: "fast", URL: "http://fast.test"},
	}, 10*time.Millisecond, client)
	if !ok {
		t.Fatal("Detect() ok = false, want true")
	}
	if result.Name != "fast" || result.ModelCount != 2 {
		t.Fatalf("Detect() = %#v, want fast", result)
	}
	if elapsed := time.Since(start); elapsed > 200*time.Millisecond {
		t.Fatalf("Detect() took %s, want timeout to advance to next probe", elapsed)
	}
}

func TestDefaultProbesIncludesOllamaHostFirst(t *testing.T) {
	t.Parallel()

	probes := DefaultProbes(func(key string) (string, bool) {
		if key == "OLLAMA_HOST" {
			return "example.test:11434", true
		}
		return "", false
	})
	if len(probes) == 0 || probes[0].URL != "example.test:11434" || probes[0].Name != "Ollama" {
		t.Fatalf("DefaultProbes()[0] = %#v", probes[0])
	}
}

func TestNormalizeBase(t *testing.T) {
	t.Parallel()

	got, err := NormalizeBase("127.0.0.1:11434")
	if err != nil {
		t.Fatalf("NormalizeBase() error = %v", err)
	}
	if got != "http://127.0.0.1:11434/v1" {
		t.Fatalf("NormalizeBase() = %q", got)
	}
}

func TestProbeServerDetectsFlavorOnCustomPort(t *testing.T) {
	t.Parallel()

	client := probeClient(map[string]probeResponse{
		"llama.test:9001": {status: http.StatusOK, body: `{"data":[{"id":"m","owned_by":"llamacpp"}]}`},
		"vllm.test:9002":  {status: http.StatusOK, body: `{"data":[{"id":"m","owned_by":"vllm"}]}`},
	})
	res, err := ProbeServer(context.Background(), Probe{Name: "OpenAI-compatible", URL: "http://llama.test:9001"}, 20*time.Millisecond, client)
	if err != nil || res.Name != "llama.cpp" {
		t.Fatalf("ProbeServer(llama.cpp) = %#v, %v", res, err)
	}
	res, err = ProbeServer(context.Background(), Probe{URL: "http://vllm.test:9002"}, 20*time.Millisecond, client)
	if err != nil || res.Name != "vLLM" {
		t.Fatalf("ProbeServer(vLLM) = %#v, %v", res, err)
	}
}

func TestDetectSkipsOwnProxyHeaderButProbeServerAllowsIt(t *testing.T) {
	bigList := func(models, padding int) string {
		var b strings.Builder
		b.WriteString(`{"data":[`)
		for i := range models {
			if i > 0 {
				b.WriteString(",")
			}
			fmt.Fprintf(&b, `{"id":"vendor/model-%d","description":%q}`, i, strings.Repeat("x", padding))
		}
		b.WriteString(`]}`)
		return b.String()
	}

	for _, tc := range []struct {
		name   string
		status int
		body   string
	}{
		{"empty list (-cloud=off)", http.StatusOK, `{"data":[]}`},
		{"short list", http.StatusOK, bigList(50, 100)},
		{"large catalog list (2.3 MB)", http.StatusOK, bigList(1019, 2250)},
		{"error status", http.StatusUnauthorized, `{"error":{"message":"no"}}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			client := probeClient(map[string]probeResponse{
				"127.0.0.1:8080": {
					status: tc.status,
					body:   tc.body,
					header: http.Header{brand.Header("Proxy"): {brand.Active().Slug}},
				},
			})
			probes := []Probe{{Name: "llama.cpp", URL: "127.0.0.1:8080"}}
			if found := DetectAll(context.Background(), probes, 50*time.Millisecond, client); len(found) != 0 {
				t.Fatalf("DetectAll() = %#v, want proxy skipped", found)
			}
			if res, ok := Detect(context.Background(), probes, 50*time.Millisecond, client); ok {
				t.Fatalf("Detect() = %#v, true; want proxy skipped", res)
			}
		})
	}

	t.Run("explicit ProbeServer still works for an address carrying our header", func(t *testing.T) {
		client := probeClient(map[string]probeResponse{
			"gpu-box:8383": {
				status: http.StatusOK,
				body:   `{"data":[{"id":"qwen3"}]}`,
				header: http.Header{brand.Header("Proxy"): {brand.Active().Slug}},
			},
		})
		res, err := ProbeServer(context.Background(), Probe{URL: "gpu-box:8383"}, 50*time.Millisecond, client)
		if err != nil || res.ModelCount != 1 {
			t.Fatalf("ProbeServer() = %#v, %v; want explicit address accepted", res, err)
		}
	})

	t.Run("BurstyRouter skips its own brand header", func(t *testing.T) {
		brand.Use(brand.BurstyRouter)
		t.Cleanup(func() { brand.Use(brand.AllRouter) })
		client := probeClient(map[string]probeResponse{
			"127.0.0.1:8080": {
				status: http.StatusOK,
				body:   `{"data":[{"id":"m"}]}`,
				header: http.Header{"X-Bursty-Proxy": {"burstyrouter"}},
			},
		})
		if found := DetectAll(context.Background(), []Probe{{Name: "llama.cpp", URL: "127.0.0.1:8080"}}, 50*time.Millisecond, client); len(found) != 0 {
			t.Fatalf("BurstyRouter DetectAll() = %#v, want skipped", found)
		}
	})

	t.Run("both products skip each other on autodetect but allow explicit ProbeServer", func(t *testing.T) {
		for _, tc := range []struct {
			name        string
			activeBrand brand.Brand
			otherHeader string
			otherSlug   string
		}{
			{"AllRouter skips BurstyRouter", brand.AllRouter, "X-Bursty-Proxy", "burstyrouter"},
			{"BurstyRouter skips AllRouter", brand.BurstyRouter, "X-AllRouter-Proxy", "allrouter"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				brand.Use(tc.activeBrand)
				t.Cleanup(func() { brand.Use(brand.AllRouter) })
				client := probeClient(map[string]probeResponse{
					"127.0.0.1:8080": {
						status: http.StatusOK,
						body:   `{"data":[{"id":"qwen3"}]}`,
						header: http.Header{tc.otherHeader: {tc.otherSlug}},
					},
				})
				probes := []Probe{{Name: "llama.cpp", URL: "127.0.0.1:8080"}}
				if found := DetectAll(context.Background(), probes, 50*time.Millisecond, client); len(found) != 0 {
					t.Fatalf("DetectAll() = %#v, want other product skipped", found)
				}
				if res, ok := Detect(context.Background(), probes, 50*time.Millisecond, client); ok {
					t.Fatalf("Detect() = %#v, true; want other product skipped", res)
				}
				res, err := ProbeServer(context.Background(), Probe{URL: "127.0.0.1:8080"}, 50*time.Millisecond, client)
				if err != nil || res.ModelCount != 1 {
					t.Fatalf("ProbeServer() = %#v, %v; want explicit address accepted", res, err)
				}
			})
		}
	})

	t.Run("older proxy sending only Route header is skipped across both brands", func(t *testing.T) {
		for _, activeBrand := range []brand.Brand{brand.AllRouter, brand.BurstyRouter} {
			for _, routeHeader := range []string{"X-AllRouter-Route", "X-Bursty-Route"} {
				t.Run(activeBrand.Name+"_sees_"+routeHeader, func(t *testing.T) {
					brand.Use(activeBrand)
					t.Cleanup(func() { brand.Use(brand.AllRouter) })
					client := probeClient(map[string]probeResponse{
						"127.0.0.1:8080": {
							status: http.StatusOK,
							body:   `{"data":[{"id":"qwen3"}]}`,
							header: http.Header{routeHeader: {"trustedrouter"}},
						},
					})
					probes := []Probe{{Name: "llama.cpp", URL: "127.0.0.1:8080"}}
					if found := DetectAll(context.Background(), probes, 50*time.Millisecond, client); len(found) != 0 {
						t.Fatalf("DetectAll() = %#v, want older proxy skipped", found)
					}
					if res, ok := Detect(context.Background(), probes, 50*time.Millisecond, client); ok {
						t.Fatalf("Detect() = %#v, true; want older proxy skipped", res)
					}
					res, err := ProbeServer(context.Background(), Probe{URL: "127.0.0.1:8080"}, 50*time.Millisecond, client)
					if err != nil || res.ModelCount != 1 {
						t.Fatalf("ProbeServer() = %#v, %v; want explicit address accepted", res, err)
					}
				})
			}
		}
	})
}

func TestDefaultProbesOllamaHostDefaultPort(t *testing.T) {
	t.Parallel()

	for in, want := range map[string]string{
		"192.168.1.5":        "http://192.168.1.5:11434/v1",
		"mac-studio":         "http://mac-studio:11434/v1",
		"mac-studio:11500":   "http://mac-studio:11500/v1",
		"http://mac-studio":  "http://mac-studio/v1",
		"https://mac-studio": "https://mac-studio/v1",
		"::1":                "http://[::1]:11434/v1",
		"[::1]":              "http://[::1]:11434/v1",
		":11500":             "http://127.0.0.1:11500/v1",
	} {
		probe := DefaultProbes(func(k string) (string, bool) { return in, k == "OLLAMA_HOST" })[0]
		if got, err := NormalizeBase(probe.URL); err != nil || got != want {
			t.Errorf("OLLAMA_HOST=%s normalized to %s, want %s (%v)", in, got, want, err)
		}
	}
}

func TestProbeServerResponseWinsOverPort(t *testing.T) {
	t.Parallel()

	type serverDef struct {
		probe  Probe
		models string
		server string
		ver    string
		want   string
	}
	cases := []serverDef{
		{
			probe:  Probe{Name: "OpenAI-compatible", URL: "http://127.0.0.1:11500"},
			models: `{"data":[{"id":"qwen3:8b","owned_by":"library"}]}`,
			want:   "Ollama",
		},
		{
			probe:  Probe{Name: "llama.cpp", URL: "http://127.0.0.1:8080"},
			models: `{"data":[{"id":"myorg/custom","owned_by":"myorg"}]}`,
			ver:    `{"version":"0.40.21"}`,
			want:   "Ollama",
		},
		{
			probe:  Probe{Name: "vLLM", URL: "http://127.0.0.1:8000"},
			models: `{"data":[{"id":"q.gguf","owned_by":"llamacpp"}]}`,
			want:   "llama.cpp",
		},
		{
			probe:  Probe{Name: "vLLM", URL: "http://127.0.0.1:8000"},
			models: `{"data":[{"id":"q.gguf"}]}`,
			server: "llama.cpp",
			want:   "llama.cpp",
		},
		{
			probe:  Probe{Name: "llama.cpp", URL: "http://127.0.0.1:8080"},
			models: `{"data":[{"id":"Qwen/Qwen3","owned_by":"vllm"}]}`,
			want:   "vLLM",
		},
	}

	for _, tc := range cases {
		client := &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
			rec := httptest.NewRecorder()
			rec.Header().Set("Content-Type", "application/json")
			if tc.server != "" {
				rec.Header().Set("Server", tc.server)
			}
			switch req.URL.Path {
			case "/v1/models":
				rec.WriteHeader(http.StatusOK)
				_, _ = io.WriteString(rec, tc.models)
			case "/api/version":
				if tc.ver != "" {
					rec.WriteHeader(http.StatusOK)
					_, _ = io.WriteString(rec, tc.ver)
				} else {
					rec.WriteHeader(http.StatusNotFound)
					_, _ = io.WriteString(rec, `{}`)
				}
			default:
				rec.WriteHeader(http.StatusNotFound)
			}
			resp := rec.Result()
			resp.Request = req
			return resp, nil
		})}
		res, err := ProbeServer(context.Background(), tc.probe, 50*time.Millisecond, client)
		if err != nil {
			t.Fatalf("ProbeServer(%s) error = %v", tc.probe.URL, err)
		}
		if res.Name != tc.want {
			t.Errorf("ProbeServer(%s) flavor = %q, want %q", tc.probe.URL, res.Name, tc.want)
		}
	}
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(req *http.Request) (*http.Response, error) { return f(req) }

type probeResponse struct {
	delay  time.Duration
	status int
	body   string
	header http.Header
}

func probeClient(responses map[string]probeResponse) *http.Client {
	return &http.Client{Transport: probeTransport(responses)}
}

type probeTransport map[string]probeResponse

func (t probeTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	response, ok := t[req.URL.Host]
	if !ok || req.URL.Path != "/v1/models" {
		return responseFromRecorder(req, http.StatusNotFound, `{"error":"missing"}`, nil), nil
	}
	if response.delay > 0 {
		select {
		case <-time.After(response.delay):
		case <-req.Context().Done():
			return nil, req.Context().Err()
		}
	}
	if err := req.Context().Err(); err != nil {
		return nil, err
	}
	return responseFromRecorder(req, response.status, response.body, response.header), nil
}

func responseFromRecorder(req *http.Request, status int, body string, header http.Header) *http.Response {
	recorder := httptest.NewRecorder()
	for k, vals := range header {
		for _, v := range vals {
			recorder.Header().Add(k, v)
		}
	}
	recorder.Header().Set("Content-Type", "application/json")
	recorder.WriteHeader(status)
	_, _ = io.Copy(recorder, strings.NewReader(body))
	resp := recorder.Result()
	resp.Request = req
	return resp
}
