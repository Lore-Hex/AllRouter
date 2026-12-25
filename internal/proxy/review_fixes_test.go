package proxy

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Lore-Hex/AllRouter/internal/config"
)

func postExpectPanic(proxy *Server, path, body string) (recovered any) {
	req := httptest.NewRequest(http.MethodPost, "http://allrouter.test"+path, strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	defer func() { recovered = recover() }()
	proxy.ServeHTTP(rec, req)
	return nil
}

// Point 1: TrustedRouter sends total_cost_microdollars, cost_microdollars, and
// cost_status rather than usage.cost. Test both real shapes across all three
// APIs (streamed and non-streamed), precedence order, reported 0 vs missing,
// and cost_status handling.
func TestTrustedRouterMicrodollarUsageAllAPIs(t *testing.T) {
	t.Parallel()

	const (
		shapeChat  = `{"prompt_tokens":12,"completion_tokens":3,"total_tokens":15,"cost_microdollars":41,"total_cost_microdollars":41,"cost_status":"final"}`
		shapeInput = `{"input_tokens":12,"output_tokens":3,"total_tokens":15,"cost_microdollars":41,"total_cost_microdollars":41}`
	)

	type apiCase struct {
		name     string
		path     string
		reqBody  string
		stream   bool
		respBody func(usageJSON string) string
	}
	apis := []apiCase{
		{
			name:    "chat/non-stream",
			path:    chatCompletionsPath,
			reqBody: `{"model":"openai/gpt-4o","messages":[{"role":"user","content":"hi"}]}`,
			respBody: func(u string) string {
				return `{"id":"c1","model":"openai/gpt-4o","choices":[{"message":{"role":"assistant","content":"ok"}}],"usage":` + u + `}`
			},
		},
		{
			name:    "chat/stream",
			path:    chatCompletionsPath,
			reqBody: `{"model":"openai/gpt-4o","stream":true,"messages":[{"role":"user","content":"hi"}]}`,
			stream:  true,
			respBody: func(u string) string {
				return "data: {\"id\":\"c1\",\"model\":\"openai/gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"}}]}\n\n" +
					"data: {\"id\":\"c1\",\"model\":\"openai/gpt-4o\",\"choices\":[],\"usage\":" + u + "}\n\n" +
					"data: [DONE]\n\n"
			},
		},
		{
			name:    "messages/non-stream",
			path:    messagesPath,
			reqBody: `{"model":"claude-sonnet-5","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}`,
			respBody: func(u string) string {
				return `{"id":"m1","type":"message","role":"assistant","model":"claude-sonnet-5","content":[{"type":"text","text":"ok"}],"usage":` + u + `}`
			},
		},
		{
			name:    "messages/stream",
			path:    messagesPath,
			reqBody: `{"model":"claude-sonnet-5","stream":true,"max_tokens":16,"messages":[{"role":"user","content":"hi"}]}`,
			stream:  true,
			respBody: func(u string) string {
				return "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"model\":\"claude-sonnet-5\",\"usage\":{\"input_tokens\":12,\"output_tokens\":1}}}\n\n" +
					"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":" + u + "}\n\n" +
					"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
			},
		},
		{
			name:    "responses/non-stream",
			path:    responsesPath,
			reqBody: `{"model":"openai/gpt-5","input":"hi"}`,
			respBody: func(u string) string {
				return `{"id":"r1","object":"response","model":"openai/gpt-5","usage":` + u + `}`
			},
		},
		{
			name:    "responses/stream",
			path:    responsesPath,
			reqBody: `{"model":"openai/gpt-5","stream":true,"input":"hi"}`,
			stream:  true,
			respBody: func(u string) string {
				return "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"model\":\"openai/gpt-5\",\"usage\":null}}\n\n" +
					"event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"model\":\"openai/gpt-5\",\"usage\":" + u + "}}\n\n"
			},
		},
	}

	shapes := map[string]string{
		"chat_shape":  shapeChat,
		"input_shape": shapeInput,
	}

	for _, api := range apis {
		for shapeName, usageJSON := range shapes {
			t.Run(api.name+"/"+shapeName, func(t *testing.T) {
				t.Parallel()
				tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					if r.URL.Path == "/v1/models" {
						t.Errorf("exact microdollar charge triggered /v1/models lookup")
						http.NotFound(w, r)
						return
					}
					if api.stream {
						w.Header().Set("Content-Type", "text/event-stream")
					} else {
						w.Header().Set("Content-Type", "application/json")
					}
					_, _ = io.WriteString(w, api.respBody(usageJSON))
				})
				failCatalog := roundTripFunc(func(r *http.Request) (*http.Response, error) {
					t.Errorf("exact microdollar charge triggered catalog lookup: %s", r.URL)
					return nil, errors.New("unexpected catalog lookup")
				})
				now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
				proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", TRCatalogURL: "http://catalog.test/v1"}, nil, tr)
				proxy.catalog = &http.Client{Transport: failCatalog}
				proxy.savings = newSavingsMeterForTest("", func() time.Time { return now })

				resp, body := postJSON(t, proxy, api.path, api.reqBody, "")
				if resp.StatusCode != http.StatusOK {
					t.Fatalf("status = %d body=%s", resp.StatusCode, body)
				}
				if got := proxy.savings.TodayCloudSpendMicro(now); got != 41 {
					t.Fatalf("spend = %d microdollars, want 41", got)
				}
				snap := proxy.savings.Snapshot(0)
				if snap["cloud_prompt_tokens"].(int64) != 12 || snap["cloud_completion_tokens"].(int64) != 3 {
					t.Fatalf("tokens = %v/%v, want 12/3", snap["cloud_prompt_tokens"], snap["cloud_completion_tokens"])
				}
			})
		}
	}

	t.Run("precedence, reported zero, missing, and cost_status", func(t *testing.T) {
		t.Parallel()
		// Catalog price for openai/gpt-4o: 2 micro/prompt + 10 micro/completion.
		// For 12 prompt + 3 completion, catalog fallback estimate = 24 + 30 = 54.
		cases := []struct {
			name      string
			usageJSON string
			wantMicro int64
		}{
			{
				name:      "total_cost_microdollars wins over cost_microdollars and cost",
				usageJSON: `{"prompt_tokens":12,"completion_tokens":3,"total_cost_microdollars":95,"cost_microdollars":41,"cost":0.001}`,
				wantMicro: 95,
			},
			{
				name:      "cost_microdollars wins over cost when total missing",
				usageJSON: `{"prompt_tokens":12,"completion_tokens":3,"cost_microdollars":41,"cost":0.001}`,
				wantMicro: 41,
			},
			{
				name:      "cost in dollars used when microdollar fields missing",
				usageJSON: `{"prompt_tokens":12,"completion_tokens":3,"cost":0.005}`,
				wantMicro: 5000,
			},
			{
				name:      "reported zero total_cost_microdollars is known $0 not estimate",
				usageJSON: `{"prompt_tokens":12,"completion_tokens":3,"total_cost_microdollars":0,"cost_microdollars":41,"cost_status":"final"}`,
				wantMicro: 0,
			},
			{
				name:      "reported zero cost_microdollars is known $0 not estimate",
				usageJSON: `{"prompt_tokens":12,"completion_tokens":3,"cost_microdollars":0}`,
				wantMicro: 0,
			},
			{
				name:      "missing cost fields fall back to estimate",
				usageJSON: `{"prompt_tokens":12,"completion_tokens":3}`,
				wantMicro: 54,
			},
			{
				name:      "cost_status pending falls back to estimate",
				usageJSON: `{"prompt_tokens":12,"completion_tokens":3,"cost_status":"pending"}`,
				wantMicro: 54,
			},
			{
				name:      "cost_status unknown falls back to estimate",
				usageJSON: `{"prompt_tokens":12,"completion_tokens":3,"cost_status":"unknown"}`,
				wantMicro: 54,
			},
			{
				name:      "cost_status estimated uses reported microdollars",
				usageJSON: `{"prompt_tokens":12,"completion_tokens":3,"total_cost_microdollars":41,"cost_status":"estimated"}`,
				wantMicro: 41,
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					w.Header().Set("Content-Type", "application/json")
					_, _ = io.WriteString(w, `{"id":"c1","model":"openai/gpt-4o","usage":`+tc.usageJSON+`}`)
				})
				now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
				proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, nil, tr)
				proxy.savings = newSavingsMeterForTest("", func() time.Time { return now })
				setCatalogModels(proxy, pricedModel("openai/gpt-4o", "0.000002", "0.00001"))

				resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, "")
				if resp.StatusCode != http.StatusOK {
					t.Fatalf("status = %d body=%s", resp.StatusCode, body)
				}
				if got := proxy.savings.TodayCloudSpendMicro(now); got != tc.wantMicro {
					t.Fatalf("spend = %d microdollars, want %d", got, tc.wantMicro)
				}
				unpriced := proxy.savings.Snapshot(0)["cloud_usage_unpriced"].(map[string]int64)
				if unpriced["prompt_tokens"] != 0 || unpriced["completion_tokens"] != 0 {
					t.Fatalf("unexpected unpriced usage = %v", unpriced)
				}
			})
		}
	})
}

// Point 2: Answers never wait for a price; the answer is written and any local
// slot is released before looking up prices. Failed price lookups are
// remembered for one minute. Exact charges are added without any lookup before
// the end of the stream reaches the client.
func TestAnswerNeverWaitsForPriceAndNegativeCachesFailure(t *testing.T) {
	t.Parallel()

	t.Run("local answer and slot release do not wait for slow catalog", func(t *testing.T) {
		t.Parallel()
		catalogStarted := make(chan struct{})
		releaseCatalog := make(chan struct{})
		var startOnce sync.Once
		var releaseOnce sync.Once
		release := func() { releaseOnce.Do(func() { close(releaseCatalog) }) }
		defer release()

		var localInFlightDuringCatalog atomic.Int64
		localInFlightDuringCatalog.Store(-1)

		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var req struct {
				Stream bool `json:"stream"`
			}
			_ = json.NewDecoder(r.Body).Decode(&req)
			if req.Stream {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.WriteString(w, "data: {\"model\":\"llama3\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5}}\n\n")
				_, _ = io.WriteString(w, "data: [DONE]\n\n")
				return
			}
			writeTestJSON(w, http.StatusOK, map[string]any{
				"id": "c1", "model": "llama3",
				"usage": map[string]any{"prompt_tokens": 10, "completion_tokens": 5},
			})
		})

		now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
		var proxy *Server
		catalog := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			localInFlightDuringCatalog.Store(proxy.stats.inFlightLocal.Value())
			startOnce.Do(func() { close(catalogStarted) })
			<-releaseCatalog
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": {"application/json"}},
				Body:       io.NopCloser(strings.NewReader(`{"data":[{"id":"openai/gpt-4o","pricing":{"prompt":"0.000002","completion":"0.00001"}}]}`)),
				Request:    r,
			}, nil
		})

		proxy = newProxyWithHandlers(t, config.Config{
			LocalMaxConcurrency: 1,
			TRCatalogURL:        "http://catalog.test/v1",
			Aliases:             map[string]string{"openai/gpt-4o": "llama3"},
		}, local, nil)
		proxy.catalog = &http.Client{Transport: catalog}
		proxy.savings = newSavingsMeterForTest("", func() time.Time { return now })

		// Request 1 (JSON): must complete while catalog is still blocked.
		resp1, body1 := postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, "")
		if resp1.StatusCode != http.StatusOK {
			t.Fatalf("req1 status = %d body=%s", resp1.StatusCode, body1)
		}
		if got := proxy.stats.inFlightLocal.Value(); got != 0 {
			t.Fatalf("in_flight_local after req1 = %d, want 0", got)
		}

		// Wait until the background catalog lookup has actually started, and
		// verify the single local slot was already free when it started.
		<-catalogStarted
		if got := localInFlightDuringCatalog.Load(); got != 0 {
			t.Fatalf("in_flight_local when catalog lookup started = %d, want 0", got)
		}

		// Request 2 (streaming) on the same 1-slot local server must ALSO
		// succeed immediately while the catalog lookup is still blocked.
		resp2, body2 := postChat(t, proxy, `{"model":"openai/gpt-4o","stream":true,"messages":[]}`, "")
		if resp2.StatusCode != http.StatusOK {
			t.Fatalf("req2 status = %d body=%s", resp2.StatusCode, body2)
		}

		release()
		proxy.pricer.wait()
		saved, _, _ := proxy.savings.Totals()
		wantSaved := int64(2 * (10*2 + 5*10))
		if saved != wantSaved {
			t.Fatalf("saved = %d microdollars, want %d", saved, wantSaved)
		}
	})

	t.Run("cloud non-exact answers do not wait for slow catalog", func(t *testing.T) {
		t.Parallel()
		releaseCatalog := make(chan struct{})
		var releaseOnce sync.Once
		release := func() { releaseOnce.Do(func() { close(releaseCatalog) }) }
		defer release()

		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/v1/models" {
				http.NotFound(w, r)
				return
			}
			var req struct {
				Stream bool `json:"stream"`
			}
			_ = json.NewDecoder(r.Body).Decode(&req)
			if req.Stream {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.WriteString(w, "data: {\"id\":\"c1\",\"model\":\"openai/gpt-4o\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5}}\n\n")
				_, _ = io.WriteString(w, "data: [DONE]\n\n")
				return
			}
			writeTestJSON(w, http.StatusOK, map[string]any{
				"id": "c1", "model": "openai/gpt-4o",
				"usage": map[string]any{"prompt_tokens": 10, "completion_tokens": 5},
			})
		})
		catalog := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			<-releaseCatalog
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": {"application/json"}},
				Body:       io.NopCloser(strings.NewReader(`{"data":[{"id":"openai/gpt-4o","pricing":{"prompt":"0.000002","completion":"0.00001"}}]}`)),
				Request:    r,
			}, nil
		})

		now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", TRCatalogURL: "http://catalog.test/v1"}, nil, tr)
		proxy.catalog = &http.Client{Transport: catalog}
		proxy.savings = newSavingsMeterForTest("", func() time.Time { return now })

		if resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, ""); resp.StatusCode != http.StatusOK {
			t.Fatalf("json status = %d body=%s", resp.StatusCode, body)
		}
		if resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","stream":true,"messages":[]}`, ""); resp.StatusCode != http.StatusOK {
			t.Fatalf("stream status = %d body=%s", resp.StatusCode, body)
		}

		release()
		proxy.pricer.wait()
		wantSpend := int64(2 * (10*2 + 5*10))
		if got := proxy.savings.TodayCloudSpendMicro(now); got != wantSpend {
			t.Fatalf("cloud spend = %d, want %d", got, wantSpend)
		}
	})

	t.Run("failed price lookup is remembered for one minute", func(t *testing.T) {
		t.Parallel()
		var clockMu sync.Mutex
		now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
		getNow := func() time.Time {
			clockMu.Lock()
			defer clockMu.Unlock()
			return now
		}
		advance := func(d time.Duration) {
			clockMu.Lock()
			now = now.Add(d)
			clockMu.Unlock()
		}

		var catalogHits atomic.Int64
		var catalogOK atomic.Bool
		catalog := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			catalogHits.Add(1)
			if !catalogOK.Load() {
				return &http.Response{
					StatusCode: http.StatusInternalServerError,
					Header:     http.Header{"Content-Type": {"application/json"}},
					Body:       io.NopCloser(strings.NewReader(`{"error":"down"}`)),
					Request:    r,
				}, nil
			}
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": {"application/json"}},
				Body:       io.NopCloser(strings.NewReader(`{"data":[{"id":"openai/gpt-4o","pricing":{"prompt":"0.000002","completion":"0.00001"}}]}`)),
				Request:    r,
			}, nil
		})
		local := jsonHandler(http.StatusOK, `{"id":"c1","model":"llama3","usage":{"prompt_tokens":10,"completion_tokens":5}}`, nil)

		proxy := newProxyWithHandlers(t, config.Config{
			TRCatalogURL: "http://catalog.test/v1",
			Aliases:      map[string]string{"openai/gpt-4o": "llama3"},
		}, local, nil)
		proxy.catalog = &http.Client{Transport: catalog}
		proxy.savings = newSavingsMeterForTest("", getNow)

		// Request 1: catalog fails once.
		_, _ = postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, "")
		proxy.pricer.wait()
		if got := catalogHits.Load(); got != 1 {
			t.Fatalf("hits after req1 = %d, want 1", got)
		}

		// Request 2 (30s later): failure is remembered, no second lookup.
		advance(30 * time.Second)
		_, _ = postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, "")
		proxy.pricer.wait()
		if got := catalogHits.Load(); got != 1 {
			t.Fatalf("hits after req2 within 1m = %d, want 1", got)
		}

		// Request 3 (61s after failure): retries and succeeds.
		catalogOK.Store(true)
		advance(31 * time.Second)
		_, _ = postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, "")
		proxy.pricer.wait()
		if got := catalogHits.Load(); got != 2 {
			t.Fatalf("hits after 1m backoff expired = %d, want 2", got)
		}
		saved, _, _ := proxy.savings.Totals()
		if want := int64(10*2 + 5*10); saved != want {
			t.Fatalf("saved = %d, want %d", saved, want)
		}
	})

	t.Run("exact microdollar charge added before stream end without catalog lookup", func(t *testing.T) {
		t.Parallel()
		releaseStream := make(chan struct{})
		var releaseOnce sync.Once
		release := func() { releaseOnce.Do(func() { close(releaseStream) }) }
		defer release()

		var cloudCalls atomic.Int64
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/v1/models" {
				t.Errorf("exact charge triggered /v1/models lookup")
				http.NotFound(w, r)
				return
			}
			call := cloudCalls.Add(1)
			w.Header().Set("Content-Type", "text/event-stream")
			flusher := w.(http.Flusher)
			_, _ = io.WriteString(w, "data: {\"id\":\"c1\",\"model\":\"openai/gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n")
			_, _ = io.WriteString(w, "data: {\"id\":\"c1\",\"model\":\"openai/gpt-4o\",\"choices\":[],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":3,\"total_tokens\":15,\"cost_microdollars\":41,\"total_cost_microdollars\":41,\"cost_status\":\"final\"}}\n\n")
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
			flusher.Flush()
			if call == 1 {
				<-releaseStream
			}
		})
		failCatalog := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			t.Errorf("exact charge triggered catalog lookup")
			return nil, errors.New("unexpected lookup")
		})

		now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
		proxy := newProxyWithHandlers(t, config.Config{
			TRAPIKey:           "tr-key",
			TRCatalogURL:       "http://catalog.test/v1",
			MaxCloudSpendMicro: 41,
		}, nil, tr)
		proxy.catalog = &http.Client{Transport: failCatalog}
		proxy.savings = newSavingsMeterForTest("", func() time.Time { return now })

		resp, done := openChat(t, proxy, `{"model":"openai/gpt-4o","stream":true,"messages":[]}`, "")
		defer func() { release(); done() }()
		reader := bufio.NewReader(resp.Body)
		for {
			if strings.Contains(readSSEEvent(t, reader), "data: [DONE]") {
				break
			}
		}

		// Before stream closes, exact charge is already counted and blocks the next send.
		resp2, body2 := postChat(t, proxy, `{"model":"openai/gpt-4o","stream":true,"messages":[]}`, "")
		if resp2.StatusCode != http.StatusTooManyRequests {
			t.Fatalf("second request status = %d, want 429; body=%s", resp2.StatusCode, body2)
		}
		if cloudCalls.Load() != 1 {
			t.Fatalf("cloud calls = %d, want 1", cloudCalls.Load())
		}
	})
}

// Point 3: When an upstream stream breaks after bytes were sent, record usage
// and abort with panic(http.ErrAbortHandler) so the client sees a broken stream
// — never when the client itself went away, and keeping the translator's error
// event for translated Messages streams.
func TestBrokenStreamAbortsConnectionAfterRecordingUsage(t *testing.T) {
	t.Parallel()

	t.Run("broken cloud stream records usage and aborts client stream", func(t *testing.T) {
		t.Parallel()
		chunk := "data: {\"id\":\"c1\",\"model\":\"openai/gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"partial reply\"}}]}\n\n"
		trTransport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			return &http.Response{
				StatusCode: http.StatusOK,
				Status:     "200 OK",
				Header:     http.Header{"Content-Type": {"text/event-stream"}},
				Body:       &errAfterReader{data: []byte(chunk)},
				Request:    r,
			}, nil
		})
		now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
		proxy := newProxyWithTransports(t, config.Config{TRAPIKey: "tr-key"}, nil, trTransport)
		proxy.savings = newSavingsMeterForTest("", func() time.Time { return now })
		setCatalogModels(proxy, pricedModel("openai/gpt-4o", "0.000002", "0.00001"))

		// Direct ServeHTTP must panic with http.ErrAbortHandler after recording usage.
		reqBody := `{"model":"openai/gpt-4o","stream":true,"messages":[{"role":"user","content":"write a poem"}]}`
		if v := postExpectPanic(proxy, chatCompletionsPath, reqBody); v != http.ErrAbortHandler {
			t.Fatalf("panic = %v, want http.ErrAbortHandler", v)
		}
		var est tokenEstimator
		est.addText("partial reply")
		wantMicro := estimateRequestTokens(endpointChatCompletions, []byte(reqBody))*2 + est.total()*10
		if got := proxy.savings.TodayCloudSpendMicro(now); got != wantMicro {
			t.Fatalf("spend = %d, want %d", got, wantMicro)
		}

		// Through an HTTP-like pipe, the client sees the partial chunk then an
		// unexpected EOF (broken stream) instead of a clean EOF.
		resp, done := openChat(t, proxy, reqBody, "")
		defer done()
		got, err := io.ReadAll(resp.Body)
		if !errors.Is(err, io.ErrUnexpectedEOF) {
			t.Fatalf("client read error = %v, want ErrUnexpectedEOF (body=%q)", err, got)
		}
		if !bytes.Contains(got, []byte("partial reply")) {
			t.Fatalf("client missed partial bytes before abort: %q", got)
		}
	})

	t.Run("broken local native stream aborts and releases local slot", func(t *testing.T) {
		t.Parallel()
		var calls atomic.Int64
		localTransport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if calls.Add(1) == 1 {
				return &http.Response{
					StatusCode: http.StatusOK,
					Status:     "200 OK",
					Header:     http.Header{"Content-Type": {"text/event-stream"}},
					Body:       &errAfterReader{data: []byte("data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n")},
					Request:    r,
				}, nil
			}
			return &http.Response{
				StatusCode: http.StatusOK,
				Status:     "200 OK",
				Header:     http.Header{"Content-Type": {"application/json"}},
				Body:       io.NopCloser(strings.NewReader(okChat)),
				Request:    r,
			}, nil
		})
		proxy := newProxyWithTransports(t, config.Config{
			LocalURL:            "http://local.test",
			LocalMaxConcurrency: 1,
		}, localTransport, nil)

		if v := postExpectPanic(proxy, chatCompletionsPath, `{"model":"local/m","stream":true,"messages":[]}`); v != http.ErrAbortHandler {
			t.Fatalf("panic = %v, want http.ErrAbortHandler", v)
		}
		if got := proxy.stats.inFlightLocal.Value(); got != 0 {
			t.Fatalf("in_flight_local after abort = %d, want 0", got)
		}
		// Next request acquires the freed local slot cleanly.
		if resp, body := postChat(t, proxy, `{"model":"local/m","messages":[]}`, ""); resp.StatusCode != http.StatusOK {
			t.Fatalf("follow-up status = %d body=%s", resp.StatusCode, body)
		}
	})

	t.Run("client disconnect does not panic ErrAbortHandler", func(t *testing.T) {
		t.Parallel()
		started := make(chan struct{})
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: {\"id\":\"c1\",\"model\":\"openai/gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n")
			w.(http.Flusher).Flush()
			close(started)
			<-r.Context().Done()
		})
		now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, nil, tr)
		proxy.savings = newSavingsMeterForTest("", func() time.Time { return now })
		setCatalogModels(proxy, pricedModel("openai/gpt-4o", "0.000002", "0.00001"))

		ctx, cancel := context.WithCancel(context.Background())
		req := httptest.NewRequest(http.MethodPost, "http://allrouter.test"+chatCompletionsPath, strings.NewReader(`{"model":"openai/gpt-4o","stream":true,"messages":[{"role":"user","content":"hi"}]}`))
		req = req.WithContext(ctx)
		req.Header.Set("Content-Type", "application/json")

		var panicked any
		done := make(chan struct{})
		go func() {
			defer close(done)
			defer func() { panicked = recover() }()
			proxy.ServeHTTP(httptest.NewRecorder(), req)
		}()
		<-started
		cancel()
		<-done

		if panicked != nil {
			t.Fatalf("client disconnect panicked with %v, want no panic", panicked)
		}
		if got := proxy.savings.TodayCloudSpendMicro(now); got == 0 {
			t.Fatal("cutoff spend was not recorded on client disconnect")
		}
	})

	t.Run("translated Messages stream keeps error event instead of abort panic", func(t *testing.T) {
		t.Parallel()
		localTransport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if r.URL.Path == messagesPath {
				return &http.Response{
					StatusCode: http.StatusNotFound,
					Header:     http.Header{"Content-Type": {"text/plain"}},
					Body:       io.NopCloser(strings.NewReader("not found")),
					Request:    r,
				}, nil
			}
			chunk := "data: {\"id\":\"c1\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"half\"}}]}\n\n"
			return &http.Response{
				StatusCode: http.StatusOK,
				Status:     "200 OK",
				Header:     http.Header{"Content-Type": {"text/event-stream"}},
				Body:       &errAfterReader{data: []byte(chunk)},
				Request:    r,
			}, nil
		})
		proxy := newProxyWithTransports(t, config.Config{LocalURL: "http://local.test"}, localTransport, nil)

		resp, body := postJSON(t, proxy, messagesPath, `{"model":"local/m","stream":true,"max_tokens":16,"messages":[{"role":"user","content":"hi"}]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		if !bytes.Contains(body, []byte("event: error\n")) {
			t.Fatalf("translated Messages stream missing error event: %s", body)
		}
	})
}

// Point 4: A non-streamed answer whose body breaks off before anything was
// written to the client fails the attempt and tries the next local server or
// the cloud.
func TestNonStreamedBodyFailureRetriesNextLocalOrCloud(t *testing.T) {
	t.Parallel()

	brokenJSON := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		_, _ = io.Copy(io.Discard, r.Body)
		_ = r.Body.Close()
		return &http.Response{
			StatusCode:    http.StatusOK,
			Status:        "200 OK",
			Header:        http.Header{"Content-Type": {"application/json"}},
			ContentLength: -1,
			Body:          &errAfterReader{data: []byte(`{"partial":`)},
			Request:       r,
		}, nil
	})

	cases := []struct {
		name      string
		path      string
		reqBody   string
		okBody    string
		wantText  string
		allowSlow bool
	}{
		{
			name:      "chat",
			path:      chatCompletionsPath,
			reqBody:   `{"model":"openai/m","messages":[]}`,
			okBody:    okChat,
			wantText:  `"content":"hi"`,
			allowSlow: true,
		},
		{
			name:     "embeddings",
			path:     embeddingsPath,
			reqBody:  `{"model":"openai/m","input":"hi"}`,
			okBody:   `{"object":"list","data":[{"embedding":[0.1]}]}`,
			wantText: `"embedding"`,
		},
		{
			name:     "messages",
			path:     messagesPath,
			reqBody:  `{"model":"openai/m","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`,
			okBody:   okMessage,
			wantText: `"native"`,
		},
		{
			name:     "responses",
			path:     responsesPath,
			reqBody:  `{"model":"openai/m","input":"hi"}`,
			okBody:   `{"id":"r1","object":"response","model":"m","output":[]}`,
			wantText: `"object":"response"`,
		},
	}

	for _, tc := range cases {
		t.Run("tries second local server/"+tc.name, func(t *testing.T) {
			t.Parallel()
			var second, cloud atomic.Int64
			proxy := newProxyWithHandlers(t, config.Config{
				BurstOnError: true,
				LocalURL:     "http://a,http://b",
			}, jsonHandler(200, tc.okBody, nil), jsonHandler(200, tc.okBody, &cloud))
			pool := withPool(t, proxy, 1, brokenJSON, handlerTransport{handler: allEndpoints{jsonHandler(200, tc.okBody, &second)}})
			pool.setModels(0, "openai/m")
			pool.setModels(1, "openai/m")

			resp, body := postJSON(t, proxy, tc.path, tc.reqBody, "")
			if resp.StatusCode != http.StatusOK || route(resp) != "local/policy" || second.Load() != 1 || cloud.Load() != 0 {
				t.Fatalf("status=%d route=%s second=%d cloud=%d body=%s", resp.StatusCode, route(resp), second.Load(), cloud.Load(), body)
			}
			if !strings.Contains(string(body), tc.wantText) {
				t.Fatalf("body = %s, want %s", body, tc.wantText)
			}
			for _, srv := range pool.snapshot() {
				if srv.InFlight != 0 {
					t.Fatalf("slot leaked: %+v", srv)
				}
			}
		})

		t.Run("bursts to cloud/"+tc.name, func(t *testing.T) {
			t.Parallel()
			var cloud atomic.Int64
			cfg := config.Config{
				LocalURL:     "http://local.test",
				TRAPIKey:     "tr-key",
				BurstOnError: true,
			}
			if tc.allowSlow {
				cfg.LocalSlowAfter = time.Second
			}
			proxy := newProxyWithTransports(t, cfg, brokenJSON, handlerTransport{handler: jsonHandler(200, tc.okBody, &cloud)})

			resp, body := postJSON(t, proxy, tc.path, tc.reqBody, "")
			if resp.StatusCode != http.StatusOK || route(resp) != "trustedrouter/burst-error" || cloud.Load() != 1 {
				t.Fatalf("status=%d route=%s cloud=%d body=%s", resp.StatusCode, route(resp), cloud.Load(), body)
			}
			if !strings.Contains(string(body), tc.wantText) {
				t.Fatalf("body = %s, want %s", body, tc.wantText)
			}
		})
	}
}

// Point 5: Two running copies share one state file without overwriting each
// other's spending or using a lock file; after a save both copies see the
// combined spending and enforce the shared daily limit. A file from another
// day counts as a new day.
func TestTwoSavingsMetersShareStateFile(t *testing.T) {
	t.Parallel()

	t.Run("two trackers merge deltas and enforce shared limit without lock file", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		file := filepath.Join(dir, "state.json")
		now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
		clock := func() time.Time { return now }

		a := newSavingsMeterForTest(file, clock)
		b := newSavingsMeterForTest(file, clock)

		a.RecordCloudUsage(tokenUsage{PromptTokens: 10, ChargedMicro: 3000, Charged: true}, priceQuote{})
		a.RecordLocalUsage(tokenUsage{PromptTokens: 5}, priceQuote{Reference: "m", PromptMicroPerToken: 20, Priced: true})
		b.RecordCloudUsage(tokenUsage{PromptTokens: 20, ChargedMicro: 2000, Charged: true}, priceQuote{})
		b.RecordLocalUsage(tokenUsage{PromptTokens: 10}, priceQuote{Reference: "m", PromptMicroPerToken: 20, Priced: true})

		if err := a.FlushIfDirty(); err != nil {
			t.Fatalf("a.FlushIfDirty: %v", err)
		}
		if err := b.FlushIfDirty(); err != nil {
			t.Fatalf("b.FlushIfDirty: %v", err)
		}

		// After B saves, B sees the combined 5000 cloud spend and 300 saved.
		if got := b.TodayCloudSpendMicro(now); got != 5000 {
			t.Fatalf("b today cloud spend = %d, want 5000", got)
		}
		if !b.BudgetExhausted(5000, now) {
			t.Fatal("b should see shared 5000 budget exhausted")
		}
		if saved, cloud, _ := b.Totals(); saved != 300 || cloud != 5000 {
			t.Fatalf("b totals = saved %d cloud %d, want 300 / 5000", saved, cloud)
		}

		// When A saves again (even with no new local spend, then with 500 more),
		// A picks up B's spend without double-counting A's own prior 3000.
		if err := a.FlushIfDirty(); err != nil {
			t.Fatalf("a second FlushIfDirty: %v", err)
		}
		if got := a.TodayCloudSpendMicro(now); got != 5000 {
			t.Fatalf("a today cloud spend after sync = %d, want 5000", got)
		}
		if !a.BudgetExhausted(5000, now) {
			t.Fatal("a should see shared 5000 budget exhausted")
		}

		a.RecordCloudUsage(tokenUsage{PromptTokens: 5, ChargedMicro: 500, Charged: true}, priceQuote{})
		if err := a.FlushIfDirty(); err != nil {
			t.Fatalf("a third FlushIfDirty: %v", err)
		}
		if got := a.TodayCloudSpendMicro(now); got != 5500 {
			t.Fatalf("a today cloud spend = %d, want 5500", got)
		}
		if err := b.FlushIfDirty(); err != nil {
			t.Fatalf("b second FlushIfDirty: %v", err)
		}
		if got := b.TodayCloudSpendMicro(now); got != 5500 {
			t.Fatalf("b today cloud spend = %d, want 5500", got)
		}

		// Verify no lock files or temp files were left behind.
		entries, err := os.ReadDir(dir)
		if err != nil {
			t.Fatalf("ReadDir: %v", err)
		}
		if len(entries) != 1 || entries[0].Name() != "state.json" {
			t.Fatalf("unexpected files in state dir: %v", entries)
		}
	})

	t.Run("two handlers sharing one state file enforce combined daily cap", func(t *testing.T) {
		t.Parallel()
		file := filepath.Join(t.TempDir(), "state.json")
		now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
		clock := func() time.Time { return now }

		trA := jsonHandler(200, `{"id":"a","model":"openai/gpt-4o","usage":{"prompt_tokens":10,"completion_tokens":2,"total_cost_microdollars":3000}}`, nil)
		trB := jsonHandler(200, `{"id":"b","model":"openai/gpt-4o","usage":{"prompt_tokens":10,"completion_tokens":2,"total_cost_microdollars":2000}}`, nil)

		srvA := newProxyWithHandlers(t, config.Config{TRAPIKey: "k", MaxCloudSpendMicro: 5000}, nil, trA)
		srvA.savings = newSavingsMeterForTest(file, clock)
		srvB := newProxyWithHandlers(t, config.Config{TRAPIKey: "k", MaxCloudSpendMicro: 5000}, nil, trB)
		srvB.savings = newSavingsMeterForTest(file, clock)

		if resp, body := postChat(t, srvA, `{"model":"openai/gpt-4o","messages":[]}`, ""); resp.StatusCode != http.StatusOK {
			t.Fatalf("srvA req1 status=%d body=%s", resp.StatusCode, body)
		}
		if err := srvA.savings.FlushIfDirty(); err != nil {
			t.Fatal(err)
		}
		if resp, body := postChat(t, srvB, `{"model":"openai/gpt-4o","messages":[]}`, ""); resp.StatusCode != http.StatusOK {
			t.Fatalf("srvB req1 status=%d body=%s", resp.StatusCode, body)
		}
		if err := srvB.savings.FlushIfDirty(); err != nil {
			t.Fatal(err)
		}

		// Both servers must now reject further cloud calls once they have saved.
		if resp, body := postChat(t, srvB, `{"model":"openai/gpt-4o","messages":[]}`, ""); resp.StatusCode != http.StatusTooManyRequests {
			t.Fatalf("srvB req2 status=%d, want 429; body=%s", resp.StatusCode, body)
		}
		if err := srvA.savings.FlushIfDirty(); err != nil {
			t.Fatal(err)
		}
		if resp, body := postChat(t, srvA, `{"model":"openai/gpt-4o","messages":[]}`, ""); resp.StatusCode != http.StatusTooManyRequests {
			t.Fatalf("srvA req2 status=%d, want 429; body=%s", resp.StatusCode, body)
		}
	})

	t.Run("file from another day counts as a new day", func(t *testing.T) {
		t.Parallel()
		file := filepath.Join(t.TempDir(), "state.json")
		day1 := time.Date(2026, 7, 4, 22, 0, 0, 0, time.UTC)
		day2 := time.Date(2026, 7, 5, 8, 0, 0, 0, time.UTC)

		yesterday := newSavingsMeterForTest(file, func() time.Time { return day1 })
		yesterday.RecordCloudUsage(tokenUsage{PromptTokens: 10, ChargedMicro: 5000, Charged: true}, priceQuote{})
		yesterday.RecordLocalUsage(tokenUsage{PromptTokens: 10}, priceQuote{Reference: "m", PromptMicroPerToken: 100, Priced: true})
		if err := yesterday.FlushIfDirty(); err != nil {
			t.Fatal(err)
		}

		today := newSavingsMeterForTest(file, func() time.Time { return day2 })
		if got := today.TodayCloudSpendMicro(day2); got != 0 {
			t.Fatalf("today cloud spend from yesterday's file = %d, want 0", got)
		}
		if today.BudgetExhausted(5000, day2) {
			t.Fatal("yesterday's spending must not exhaust today's budget")
		}
		today.RecordCloudUsage(tokenUsage{PromptTokens: 10, ChargedMicro: 400, Charged: true}, priceQuote{})
		if err := today.FlushIfDirty(); err != nil {
			t.Fatal(err)
		}
		if got := today.TodayCloudSpendMicro(day2); got != 400 {
			t.Fatalf("today cloud spend after save = %d, want 400", got)
		}
		if today.BudgetExhausted(5000, day2) {
			t.Fatal("today's 400 spend must not exhaust 5000 cap")
		}
		if saved, cloud, _ := today.Totals(); saved != 1000 || cloud != 5400 {
			t.Fatalf("all-time totals = saved %d cloud %d, want 1000 / 5400", saved, cloud)
		}
	})
}

// Point 6: /stats exposes today's numbers alongside all-time totals, ui.html
// renders today's numbers under "Today" and totals under "All time", and builds
// copy-and-paste addresses from location.origin rather than 127.0.0.1:8383.
func TestDashboardTodayVsAllTimeAndDynamicOrigin(t *testing.T) {
	t.Parallel()

	file := filepath.Join(t.TempDir(), "state.json")
	day1 := time.Date(2026, 7, 4, 22, 0, 0, 0, time.UTC)
	day2 := time.Date(2026, 7, 5, 9, 0, 0, 0, time.UTC)

	seed := newSavingsMeterForTest(file, func() time.Time { return day1 })
	seed.RecordLocalUsage(tokenUsage{PromptTokens: 500}, priceQuote{Reference: "openai/gpt-4o", PromptMicroPerToken: 2, Priced: true})
	seed.RecordCloudUsage(tokenUsage{PromptTokens: 100, ChargedMicro: 5000, Charged: true}, priceQuote{})
	if err := seed.FlushIfDirty(); err != nil {
		t.Fatal(err)
	}

	local := jsonHandler(200, `{"id":"l1","model":"llama3","usage":{"prompt_tokens":100,"completion_tokens":0}}`, nil)
	tr := jsonHandler(200, `{"id":"c1","model":"openai/gpt-4o","usage":{"prompt_tokens":12,"completion_tokens":3,"total_cost_microdollars":41,"cost_status":"final"}}`, nil)
	proxy := newProxyWithHandlers(t, config.Config{
		TRAPIKey: "tr-key",
		Aliases:  map[string]string{"openai/gpt-4o": "llama3"},
	}, local, tr)
	proxy.savings = newSavingsMeterForTest(file, func() time.Time { return day2 })
	setCatalogModels(proxy, pricedModel("openai/gpt-4o", "0.000002", "0.00001"))

	if resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, ""); resp.StatusCode != http.StatusOK {
		t.Fatalf("local status=%d body=%s", resp.StatusCode, body)
	}
	if resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","provider":{"order":["openai"]},"messages":[]}`, ""); resp.StatusCode != http.StatusOK {
		t.Fatalf("cloud status=%d body=%s", resp.StatusCode, body)
	}

	resp, statsBody := get(t, proxy, "/stats", "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("/stats status=%d body=%s", resp.StatusCode, statsBody)
	}
	var payload struct {
		Savings struct {
			SavedUSD           float64 `json:"saved_usd"`
			TodaySavedUSD      float64 `json:"today_saved_usd"`
			CloudSpendUSD      float64 `json:"cloud_spend_usd"`
			TodayCloudSpendUSD float64 `json:"today_cloud_spend_usd"`
		} `json:"savings"`
	}
	if err := json.Unmarshal(statsBody, &payload); err != nil {
		t.Fatalf("unmarshal /stats: %v\n%s", err, statsBody)
	}
	if payload.Savings.TodaySavedUSD != 0.0002 || payload.Savings.SavedUSD != 0.0012 {
		t.Fatalf("saved today=%v all-time=%v, want 0.0002 / 0.0012", payload.Savings.TodaySavedUSD, payload.Savings.SavedUSD)
	}
	if payload.Savings.TodayCloudSpendUSD != 0.000041 || payload.Savings.CloudSpendUSD != 0.005041 {
		t.Fatalf("cloud spend today=%v all-time=%v, want 0.000041 / 0.005041", payload.Savings.TodayCloudSpendUSD, payload.Savings.CloudSpendUSD)
	}

	uiResp, uiBody := get(t, proxy, "/ui", "")
	if uiResp.StatusCode != http.StatusOK {
		t.Fatalf("/ui status=%d", uiResp.StatusCode)
	}
	ui := string(uiBody)
	for _, want := range []string{
		`<span class="eyebrow">Today</span>`,
		`id="today-saved"`,
		`id="today-cloud-spend"`,
		`>All time</span>`,
		`id="savings-odometer"`,
		`id="cloud-spend"`,
		`setText("today-saved",money(savings.today_saved_usd))`,
		`setText("today-cloud-spend",money(savings.today_cloud_spend_usd))`,
		`setText("savings-odometer",money(savings.saved_usd))`,
		`setText("cloud-spend",money(savings.cloud_spend_usd))`,
		`tomlQuote(location.origin+"/v1")`,
		`shellQuote(location.origin)`,
	} {
		if !strings.Contains(ui, want) {
			t.Fatalf("/ui missing %q", want)
		}
	}
	if strings.Contains(ui, "127.0.0.1:8383") {
		t.Fatal("/ui still hardcodes 127.0.0.1:8383")
	}
}

func TestDailyLimitSurvivesALostOrDamagedStateFile(t *testing.T) {
	t.Parallel()
	now := func() time.Time { return time.Date(2026, 12, 25, 12, 0, 0, 0, time.UTC) }
	for name, damage := range map[string]func(string) error{
		"deleted": os.Remove,
		"damaged": func(file string) error { return os.WriteFile(file, []byte(`{"since":`), 0o600) },
	} {
		file := filepath.Join(t.TempDir(), "state.json")
		meter := newSavingsMeterForTest(file, now)
		spend := func(micro int64) {
			meter.RecordCloudUsage(tokenUsage{ChargedMicro: micro, Charged: true}, priceQuote{})
			if err := meter.FlushIfDirty(); err != nil {
				t.Fatal(err)
			}
		}
		spend(900)
		if err := damage(file); err != nil {
			t.Fatal(err)
		}
		spend(100)
		reopened := newSavingsMeterForTest(file, now)
		if !meter.BudgetExhausted(1000, now()) || !reopened.BudgetExhausted(1000, now()) {
			t.Fatalf("%s: today = %d in memory, %d on disk, want 1000", name, meter.TodayCloudSpendMicro(now()), reopened.TodayCloudSpendMicro(now()))
		}
	}
}
