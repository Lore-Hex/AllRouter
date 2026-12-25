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
	"testing/synctest"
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

		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var req struct {
				Stream bool `json:"stream"`
			}
			_ = json.NewDecoder(r.Body).Decode(&req)
			if req.Stream {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.WriteString(w, "data: {\"model\":\"llama3\",\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n")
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

		<-catalogStarted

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

func TestNonStreamedAndMissingUsageCloudRequestsEstimateSpend(t *testing.T) {
	t.Parallel()

	now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
	prompt := strings.Repeat("hello ", 2000)
	newMeteredProxy := func(t *testing.T, limit int64, rt roundTripFunc) *Server {
		t.Helper()
		p := newProxyWithTransports(t, config.Config{TRAPIKey: "k", MaxCloudSpendMicro: limit}, nil, rt)
		p.savings = newSavingsMeterForTest("", func() time.Time { return now })
		setCatalogModels(p,
			pricedModel("openai/gpt-4o", "0.000002", "0.00001"),
			pricedModel("openai/text-embedding-3-small", "0.00000002", "0"),
		)
		return p
	}
	httpResp := func(r *http.Request, status int, contentType string, body io.ReadCloser) *http.Response {
		return &http.Response{
			StatusCode: status,
			Status:     http.StatusText(status),
			Header:     http.Header{"Content-Type": {contentType}},
			Body:       body,
			Request:    r,
		}
	}

	t.Run("non-streamed 200 body breaks off", func(t *testing.T) {
		t.Parallel()
		for path, body := range map[string]string{
			chatCompletionsPath: `{"model":"openai/gpt-4o","messages":[{"role":"user","content":"` + prompt + `"}]}`,
			messagesPath:        `{"model":"openai/gpt-4o","max_tokens":9000,"messages":[{"role":"user","content":"` + prompt + `"}]}`,
			responsesPath:       `{"model":"openai/gpt-4o","input":"` + prompt + `"}`,
			embeddingsPath:      `{"model":"openai/text-embedding-3-small","input":["` + strings.Repeat(prompt, 10) + `"]}`,
		} {
			t.Run(path, func(t *testing.T) {
				t.Parallel()
				calls := 0
				p := newMeteredProxy(t, 100, func(r *http.Request) (*http.Response, error) {
					calls++
					partial := `{"id":"c1","model":"openai/gpt-4o","choices":[{"message":{"content":"` + strings.Repeat("word ", 2000)
					return httpResp(r, http.StatusOK, "application/json", &errAfterReader{data: []byte(partial)}), nil
				})
				for range 5 {
					postJSON(t, p, path, body, "")
				}
				if got := p.savings.TodayCloudSpendMicro(now); got == 0 || calls != 1 {
					t.Fatalf("spend=%d micro after %d cloud calls, want >0 spend and 1 call before limit", got, calls)
				}
			})
		}
	})

	t.Run("non-streamed 500 body breaking off is not counted", func(t *testing.T) {
		t.Parallel()
		p := newMeteredProxy(t, 0, func(r *http.Request) (*http.Response, error) {
			return httpResp(r, http.StatusInternalServerError, "application/json", &errAfterReader{data: []byte(`{"error":`)}), nil
		})
		postChat(t, p, `{"model":"openai/gpt-4o","messages":[{"role":"user","content":"`+prompt+`"}]}`, "")
		if got := p.savings.TodayCloudSpendMicro(now); got != 0 {
			t.Fatalf("broken 500 spend = %d, want 0", got)
		}
	})

	t.Run("client gives up after its request moved from a failing local server", func(t *testing.T) {
		t.Parallel()
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		local := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			return httpResp(r, http.StatusInternalServerError, "application/json", io.NopCloser(strings.NewReader(`{"error":"out of memory"}`))), nil
		})
		cloud := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			cancel()
			return nil, r.Context().Err()
		})
		p := newProxyWithTransports(t, config.Config{
			TRAPIKey: "k", BurstOnError: true, LocalURL: "http://a", Aliases: map[string]string{"openai/gpt-4o": "qwen"},
		}, local, cloud)
		p.savings = newSavingsMeterForTest("", func() time.Time { return now })
		setCatalogModels(p, pricedModel("openai/gpt-4o", "0.000002", "0.00001"))
		req := httptest.NewRequest(http.MethodPost, "http://allrouter.test"+chatCompletionsPath,
			strings.NewReader(`{"model":"openai/gpt-4o","messages":[{"role":"user","content":"`+prompt+`"}]}`)).WithContext(ctx)
		p.ServeHTTP(httptest.NewRecorder(), req)
		if got := p.savings.TodayCloudSpendMicro(now); got == 0 {
			t.Fatal("the cloud finishes and charges for this request, but nothing was counted")
		}
	})

	t.Run("client gives up while cloud handles non-streamed request", func(t *testing.T) {
		t.Parallel()
		calls := 0
		started := make(chan struct{}, 1)
		p := newMeteredProxy(t, 1000, func(r *http.Request) (*http.Response, error) {
			calls++
			started <- struct{}{}
			<-r.Context().Done()
			return nil, r.Context().Err()
		})
		for range 5 {
			ctx, cancel := context.WithCancel(context.Background())
			req := httptest.NewRequest(http.MethodPost, "http://allrouter.test"+chatCompletionsPath, strings.NewReader(`{"model":"openai/gpt-4o","messages":[{"role":"user","content":"`+prompt+`"}]}`)).WithContext(ctx)
			done := make(chan struct{})
			go func() { defer close(done); p.ServeHTTP(httptest.NewRecorder(), req) }()
			select {
			case <-started:
			case <-done:
			}
			cancel()
			<-done
		}
		if got := p.savings.TodayCloudSpendMicro(now); got == 0 || calls != 1 {
			t.Fatalf("spend=%d micro after %d cloud calls, want >0 spend and 1 call before limit", got, calls)
		}
	})

	t.Run("streamed request canceled before headers is not counted", func(t *testing.T) {
		t.Parallel()
		started := make(chan struct{}, 1)
		p := newMeteredProxy(t, 0, func(r *http.Request) (*http.Response, error) {
			started <- struct{}{}
			<-r.Context().Done()
			return nil, r.Context().Err()
		})
		ctx, cancel := context.WithCancel(context.Background())
		req := httptest.NewRequest(http.MethodPost, "http://allrouter.test"+chatCompletionsPath, strings.NewReader(`{"model":"openai/gpt-4o","stream":true,"messages":[{"role":"user","content":"`+prompt+`"}]}`)).WithContext(ctx)
		done := make(chan struct{})
		go func() { defer close(done); p.ServeHTTP(httptest.NewRecorder(), req) }()
		<-started
		cancel()
		<-done
		if got := p.savings.TodayCloudSpendMicro(now); got != 0 {
			t.Fatalf("streamed request that never began spend = %d, want 0", got)
		}
	})

	t.Run("non-streamed connection failure is not counted", func(t *testing.T) {
		t.Parallel()
		p := newMeteredProxy(t, 0, func(r *http.Request) (*http.Response, error) {
			return nil, errors.New("connection refused")
		})
		postChat(t, p, `{"model":"openai/gpt-4o","messages":[{"role":"user","content":"`+prompt+`"}]}`, "")
		if got := p.savings.TodayCloudSpendMicro(now); got != 0 {
			t.Fatalf("connection failure spend = %d, want 0", got)
		}
	})

	t.Run("finished cloud stream without usage estimates spend", func(t *testing.T) {
		t.Parallel()
		p := newMeteredProxy(t, 0, func(r *http.Request) (*http.Response, error) {
			sse := "data: {\"id\":\"c1\",\"model\":\"openai/gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + strings.Repeat("word ", 5000) + "\"}}]}\n\ndata: [DONE]\n\n"
			return httpResp(r, http.StatusOK, "text/event-stream", io.NopCloser(strings.NewReader(sse))), nil
		})
		postChat(t, p, `{"model":"openai/gpt-4o","stream":true,"messages":[{"role":"user","content":"`+prompt+`"}]}`, "")
		if got := p.savings.TodayCloudSpendMicro(now); got == 0 {
			t.Fatal("finished cloud stream without usage was counted as $0")
		}
	})
}

func TestClaudeModelNamesAndCloudFallbackPricing(t *testing.T) {
	t.Parallel()

	now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)

	t.Run("cloud Claude names match catalog prices", func(t *testing.T) {
		t.Parallel()
		streamStart := func(model string) string {
			return "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"model\":\"" + model + "\",\"usage\":{\"input_tokens\":150000,\"output_tokens\":1}}}\n\n" +
				"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"some text\"}}\n\n"
		}
		streamEnd := "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"

		for name, tc := range map[string]struct {
			request string
			body    func() io.ReadCloser
		}{
			"requested full name, response short name, cut off": {"anthropic/claude-sonnet-5.6", func() io.ReadCloser { return &errAfterReader{data: []byte(streamStart("claude-sonnet-5-6"))} }},
			"requested short name, cut off":                     {"claude-sonnet-5-6", func() io.ReadCloser { return &errAfterReader{data: []byte(streamStart("claude-sonnet-5-6"))} }},
			"requested dated name, cut off":                     {"claude-sonnet-5-6-20260930", func() io.ReadCloser { return &errAfterReader{data: []byte(streamStart("claude-sonnet-5-6-20260930"))} }},
			"requested short name, finished without cost": {"claude-sonnet-5-6", func() io.ReadCloser {
				return io.NopCloser(strings.NewReader(streamStart("claude-sonnet-5-6") + streamEnd))
			}},
		} {
			t.Run(name, func(t *testing.T) {
				t.Parallel()
				calls := 0
				p := newProxyWithTransports(t, config.Config{TRAPIKey: "k", MaxCloudSpendMicro: 1_000_000}, nil, roundTripFunc(func(r *http.Request) (*http.Response, error) {
					calls++
					return &http.Response{
						StatusCode: http.StatusOK,
						Status:     "200 OK",
						Header:     http.Header{"Content-Type": {"text/event-stream"}},
						Body:       tc.body(),
						Request:    r,
					}, nil
				}))
				p.savings = newSavingsMeterForTest("", func() time.Time { return now })
				setCatalogModels(p, pricedModel("anthropic/claude-sonnet-5.6", "0.000003", "0.000015"))
				for range 10 {
					postExpectPanic(p, messagesPath, `{"model":"`+tc.request+`","stream":true,"max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`)
				}
				if got := p.savings.TodayCloudSpendMicro(now); got < 1_000_000 || calls > 3 {
					t.Fatalf("spend=%d micro after %d cloud calls with $1 limit; unpriced=%+v", got, calls, p.savings.cloudUnpricedUsage)
				}
			})
		}
	})

	t.Run("cloud falls back to requested model when response model is unpriced", func(t *testing.T) {
		t.Parallel()
		tr := jsonHandler(http.StatusOK, `{"id":"c1","model":"gpt-4o-vendor-alias","usage":{"prompt_tokens":100,"completion_tokens":50}}`, nil)
		p := newProxyWithHandlers(t, config.Config{TRAPIKey: "k"}, nil, tr)
		p.savings = newSavingsMeterForTest("", func() time.Time { return now })
		setCatalogModels(p, pricedModel("openai/gpt-4o", "0.000002", "0.00001"))

		resp, body := postChat(t, p, `{"model":"openai/gpt-4o","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status=%d body=%s", resp.StatusCode, body)
		}
		if got, want := p.savings.TodayCloudSpendMicro(now), int64(100*2+50*10); got != want {
			t.Fatalf("spend = %d, want %d from requested model fallback", got, want)
		}
	})

	t.Run("local Claude aliases show savings", func(t *testing.T) {
		t.Parallel()
		local := jsonHandler(http.StatusOK, `{"id":"m1","type":"message","role":"assistant","model":"qwen3-coder","content":[{"type":"text","text":"ok"}],"usage":{"input_tokens":1000000,"output_tokens":0}}`, nil)
		for _, model := range []string{"anthropic/claude-sonnet-5.6", "claude-sonnet-5-6", "claude-sonnet-5-6-20260930"} {
			p := newProxyWithHandlers(t, config.Config{Aliases: map[string]string{model: "qwen3-coder"}}, allEndpoints{local}, nil)
			setCatalogModels(p, pricedModel("anthropic/claude-sonnet-5.6", "0.000003", "0.000015"))
			if resp, body := postJSON(t, p, messagesPath, `{"model":"`+model+`","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`, ""); resp.StatusCode != http.StatusOK {
				t.Fatalf("status=%d %s", resp.StatusCode, body)
			}
			if saved, _, _ := p.savings.Totals(); saved != 3_000_000 {
				t.Fatalf("%s served locally: saved %d micro, want 3000000", model, saved)
			}
		}
	})

	t.Run("non-Claude models do not fuzzy-match dots or dates", func(t *testing.T) {
		t.Parallel()
		tr := jsonHandler(http.StatusOK, `{"id":"c1","model":"openai/gpt-4-1-20260930","usage":{"prompt_tokens":1000,"completion_tokens":10}}`, nil)
		p := newProxyWithHandlers(t, config.Config{TRAPIKey: "k", TRCatalogURL: "http://catalog.test/v1"}, nil, tr)
		p.catalog = &http.Client{Transport: handlerTransport{handler: jsonHandler(http.StatusOK, `{"data":[{"id":"openai/gpt-4.1","pricing":{"prompt":"0.000002","completion":"0.00001"}}]}`, nil)}}
		p.savings = newSavingsMeterForTest("", func() time.Time { return now })
		setCatalogModels(p, pricedModel("openai/gpt-4.1", "0.000002", "0.00001"))

		resp, body := postChat(t, p, `{"model":"openai/gpt-4-1-20260930","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status=%d body=%s", resp.StatusCode, body)
		}
		p.pricer.wait()
		if got := p.savings.TodayCloudSpendMicro(now); got != 0 {
			t.Fatalf("non-Claude fuzzy match spend = %d, want 0", got)
		}
	})
}

func TestCachedPromptTokensUseCacheReadPrice(t *testing.T) {
	t.Parallel()

	now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
	const name = "anthropic/claude-sonnet-5.6"
	cachedModel := func(cachePrice any) map[string]any {
		m := pricedModel(name, "0.000003", "0.000015")
		if cachePrice != nil {
			m["pricing"].(map[string]any)["input_cache_read"] = cachePrice
		}
		return m
	}
	const (
		messagesUsage  = `{"input_tokens":100,"cache_read_input_tokens":149900,"cache_creation_input_tokens":0,"output_tokens":1}`
		chatUsage      = `{"prompt_tokens":150000,"completion_tokens":1,"prompt_tokens_details":{"cached_tokens":149900}}`
		responsesUsage = `{"input_tokens":150000,"output_tokens":1,"input_tokens_details":{"cached_tokens":149900}}`
		wantCached     = int64(100*3 + 149900*3/10 + 15) // 45,285 micro-dollars
		wantNormal     = int64(150000*3 + 15)            // 450,015 micro-dollars
	)

	t.Run("cloud stream cut off preserves cache read tokens", func(t *testing.T) {
		t.Parallel()
		p := newProxyWithTransports(t, config.Config{TRAPIKey: "k"}, nil, roundTripFunc(func(r *http.Request) (*http.Response, error) {
			return &http.Response{
				StatusCode: http.StatusOK,
				Status:     "200 OK",
				Header:     http.Header{"Content-Type": {"text/event-stream"}},
				Request:    r,
				Body:       &errAfterReader{data: []byte("event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"model\":\"" + name + "\",\"usage\":" + messagesUsage + "}}\n\n")},
			}, nil
		}))
		p.savings = newSavingsMeterForTest("", func() time.Time { return now })
		setCatalogModels(p, cachedModel("0.0000003"))
		postExpectPanic(p, messagesPath, `{"model":"`+name+`","stream":true,"max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`)
		if got := p.savings.TodayCloudSpendMicro(now); got != wantCached {
			t.Fatalf("cutoff spend = %d, want %d", got, wantCached)
		}
	})

	for path, tc := range map[string]struct{ body, answer string }{
		messagesPath:        {`{"model":"qwen3-coder","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`, `{"id":"m1","type":"message","role":"assistant","model":"qwen3-coder","content":[{"type":"text","text":"ok"}],"usage":` + messagesUsage + `}`},
		chatCompletionsPath: {`{"model":"qwen3-coder","messages":[{"role":"user","content":"hi"}]}`, `{"id":"c1","model":"qwen3-coder","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":` + chatUsage + `}`},
		responsesPath:       {`{"model":"qwen3-coder","input":"hi"}`, `{"id":"r1","object":"response","model":"qwen3-coder","output":[],"usage":` + responsesUsage + `}`},
	} {
		t.Run("local savings "+path, func(t *testing.T) {
			t.Parallel()
			p := newProxyWithHandlers(t, config.Config{SavingsReference: name}, allEndpoints{jsonHandler(http.StatusOK, tc.answer, nil)}, nil)
			p.savings = newSavingsMeterForTest("", func() time.Time { return now })
			setCatalogModels(p, cachedModel("0.0000003"))
			if resp, body := postJSON(t, p, path, tc.body, ""); resp.StatusCode != http.StatusOK {
				t.Fatalf("status=%d %s", resp.StatusCode, body)
			}
			if saved, _, _ := p.savings.Totals(); saved != wantCached {
				t.Fatalf("saved = %d, want %d", saved, wantCached)
			}
			snap := p.savings.Snapshot(1)
			if snap["local_tokens_prompt"].(int64) != 150000 {
				t.Fatalf("local_tokens_prompt = %v, want 150000", snap["local_tokens_prompt"])
			}
		})
	}

	t.Run("translated local messages preserves cached tokens", func(t *testing.T) {
		t.Parallel()
		local := jsonHandler(http.StatusOK, `{"id":"c1","model":"qwen3-coder","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":`+chatUsage+`}`, nil)
		p := newProxyWithHandlers(t, config.Config{SavingsReference: name}, local, nil)
		p.savings = newSavingsMeterForTest("", func() time.Time { return now })
		setCatalogModels(p, cachedModel("0.0000003"))
		if resp, body := postJSON(t, p, messagesPath, `{"model":"qwen3-coder","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`, ""); resp.StatusCode != http.StatusOK {
			t.Fatalf("status=%d %s", resp.StatusCode, body)
		}
		if saved, _, _ := p.savings.Totals(); saved != wantCached {
			t.Fatalf("translated local messages saved = %d, want %d", saved, wantCached)
		}
	})

	t.Run("without or invalid cache price uses normal prompt price; zero cache price charges zero", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name       string
			cachePrice any
			want       int64
		}{
			{name: "missing", cachePrice: nil, want: wantNormal},
			{name: "negative rejected", cachePrice: "-0.000001", want: wantNormal},
			{name: "explicit zero", cachePrice: "0", want: 100*3 + 15},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				local := jsonHandler(http.StatusOK, `{"id":"c1","model":"qwen3-coder","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":`+chatUsage+`}`, nil)
				p := newProxyWithHandlers(t, config.Config{SavingsReference: name}, local, nil)
				p.savings = newSavingsMeterForTest("", func() time.Time { return now })
				setCatalogModels(p, cachedModel(tc.cachePrice))
				if resp, body := postChat(t, p, `{"model":"qwen3-coder","messages":[{"role":"user","content":"hi"}]}`, ""); resp.StatusCode != http.StatusOK {
					t.Fatalf("status=%d %s", resp.StatusCode, body)
				}
				if saved, _, _ := p.savings.Totals(); saved != tc.want {
					t.Fatalf("saved = %d, want %d", saved, tc.want)
				}
			})
		}
	})
}

func TestLocalEmbeddingsIgnoreChatSavingsReference(t *testing.T) {
	t.Parallel()

	now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
	local := jsonHandler(http.StatusOK, `{"object":"list","model":"nomic-embed-text","data":[{"object":"embedding","index":0,"embedding":[0.1]}],"usage":{"prompt_tokens":1000000,"total_tokens":1000000}}`, nil)
	run := func(model string) (saved, promptTokens int64) {
		p := newProxyWithHandlers(t, config.Config{
			SavingsReference: "anthropic/claude-sonnet-5.6",
			Aliases:          map[string]string{"openai/text-embedding-3-small": "nomic-embed-text"},
		}, local, nil)
		p.savings = newSavingsMeterForTest("", func() time.Time { return now })
		setCatalogModels(p,
			pricedModel("anthropic/claude-sonnet-5.6", "0.000003", "0.000015"),
			pricedModel("openai/text-embedding-3-small", "0.00000002", "0"),
		)
		if resp, body := postJSON(t, p, embeddingsPath, `{"model":"`+model+`","input":"x"}`, ""); resp.StatusCode != http.StatusOK {
			t.Fatalf("status=%d %s", resp.StatusCode, body)
		}
		saved, _, _ = p.savings.Totals()
		promptTokens = p.savings.Snapshot(1)["local_tokens_prompt"].(int64)
		return saved, promptTokens
	}

	if saved, tokens := run("openai/text-embedding-3-small"); saved != 20000 || tokens != 1_000_000 {
		t.Fatalf("aliased embedding: saved=%d tokens=%d, want 20000 / 1000000", saved, tokens)
	}
	if saved, tokens := run("nomic-embed-text"); saved != 0 || tokens != 1_000_000 {
		t.Fatalf("unpriced local embedding: saved=%d tokens=%d, want 0 / 1000000", saved, tokens)
	}
}

func TestCloseWaitsForRunningPaidStreamBeforeFinalSave(t *testing.T) {
	t.Parallel()

	now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
	clock := func() time.Time { return now }

	t.Run("saves cost of stream interrupted at shutdown", func(t *testing.T) {
		t.Parallel()
		chunk := []byte("data: {\"id\":\"c1\",\"model\":\"openai/gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + strings.Repeat("word ", 500) + "\"}}]}\n\n")
		lost := 0
		const rounds = 30
		for range rounds {
			file := filepath.Join(t.TempDir(), "state.json")
			p := newProxyWithTransports(t, config.Config{TRAPIKey: "k", StateFile: file}, nil, roundTripFunc(func(r *http.Request) (*http.Response, error) {
				pr, pw := io.Pipe()
				go func() {
					_, _ = pw.Write(chunk)
					<-r.Context().Done()
					_ = pw.CloseWithError(r.Context().Err())
				}()
				return &http.Response{
					StatusCode: http.StatusOK,
					Status:     "200 OK",
					Header:     http.Header{"Content-Type": {"text/event-stream"}},
					Body:       pr,
					Request:    r,
				}, nil
			}))
			p.savings = newSavingsMeterForTest(file, clock)
			setCatalogModels(p, pricedModel("openai/gpt-4o", "0.000002", "0.00001"))

			ctx, cancel := context.WithCancel(context.Background())
			req := httptest.NewRequest(http.MethodPost, "http://allrouter.test"+chatCompletionsPath, strings.NewReader(`{"model":"openai/gpt-4o","stream":true,"messages":[{"role":"user","content":"hello"}]}`)).WithContext(ctx)
			req.Header.Set("Content-Type", "application/json")
			resp, done, err := openHandlerResponseWithDone(req, p)
			if err != nil {
				cancel()
				t.Fatal(err)
			}
			_, _ = bufio.NewReader(resp.Body).ReadString('\n')
			cancel()
			p.Close()
			onDisk, _ := readSavingsState(file, now)
			_ = resp.Body.Close()
			done()
			if onDisk.CloudSpendUSDMicro == 0 {
				lost++
			}
		}
		if lost > 0 {
			t.Fatalf("running stream cost missing from state file in %d of %d stops", lost, rounds)
		}
	})

	t.Run("gives up waiting after drain deadline when a handler is stuck", func(t *testing.T) {
		t.Parallel()
		entered := make(chan struct{})
		release := make(chan struct{})
		drainEntered := make(chan struct{})
		drainCtx, cancelDrain := context.WithCancel(context.Background())
		defer cancelDrain()

		p := newProxyWithTransports(t, config.Config{TRAPIKey: "k"}, nil, roundTripFunc(func(r *http.Request) (*http.Response, error) {
			close(entered)
			<-release
			return nil, errors.New("released")
		}))
		p.newDrainContext = func() (context.Context, context.CancelFunc) {
			close(drainEntered)
			return drainCtx, cancelDrain
		}

		reqDone := make(chan struct{})
		go func() {
			defer close(reqDone)
			req := httptest.NewRequest(http.MethodPost, "http://allrouter.test"+chatCompletionsPath, strings.NewReader(`{"model":"openai/gpt-4o","messages":[]}`))
			p.ServeHTTP(httptest.NewRecorder(), req)
		}()
		<-entered

		closeDone := make(chan struct{})
		go func() {
			defer close(closeDone)
			p.Close()
		}()
		<-drainEntered
		cancelDrain()
		<-closeDone
		close(release)
		<-reqDone
	})
}

func TestSimultaneousSavesKeepBothCopiesSpending(t *testing.T) {
	t.Parallel()

	now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
	clock := func() time.Time { return now }
	lost := 0
	const rounds = 200
	for range rounds {
		dir := t.TempDir()
		file := filepath.Join(dir, "state.json")
		copies := []*savingsMeter{newSavingsMeterForTest(file, clock), newSavingsMeterForTest(file, clock)}
		start := make(chan struct{})
		var wg sync.WaitGroup
		for _, m := range copies {
			m.RecordCloudUsage(tokenUsage{ChargedMicro: 1000, Charged: true}, priceQuote{})
			wg.Go(func() { <-start; m.Close() })
		}
		close(start)
		wg.Wait()
		if got := newSavingsMeterForTest(file, clock).TodayCloudSpendMicro(now); got != 2000 {
			lost++
		}
		entries, err := os.ReadDir(dir)
		if err != nil {
			t.Fatalf("ReadDir: %v", err)
		}
		if len(entries) != 1 || entries[0].Name() != "state.json" {
			t.Fatalf("unexpected files in state dir: %v", entries)
		}
	}
	if lost > 0 {
		t.Fatalf("one copy's spending was lost in %d of %d simultaneous saves", lost, rounds)
	}
}

func TestDailyLimitSavesCloudCostImmediately(t *testing.T) {
	t.Parallel()

	now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
	clock := func() time.Time { return now }

	t.Run("non-streamed cost reaches shared file immediately when limit is set", func(t *testing.T) {
		t.Parallel()
		file := filepath.Join(t.TempDir(), "state.json")
		var calls atomic.Int64
		tr := jsonHandler(200, `{"id":"c1","model":"openai/gpt-4o","usage":{"prompt_tokens":10,"completion_tokens":2,"total_cost_microdollars":5000}}`, &calls)

		srvA := newProxyWithHandlers(t, config.Config{TRAPIKey: "k", MaxCloudSpendMicro: 5000}, nil, tr)
		srvA.savings = newSavingsMeterForTest(file, clock)
		srvB := newProxyWithHandlers(t, config.Config{TRAPIKey: "k", MaxCloudSpendMicro: 5000}, nil, tr)
		srvB.savings = newSavingsMeterForTest(file, clock)

		if resp, body := postChat(t, srvA, `{"model":"openai/gpt-4o","messages":[]}`, ""); resp.StatusCode != http.StatusOK {
			t.Fatalf("srvA status=%d body=%s", resp.StatusCode, body)
		}
		// Without another request on srvA or a manual flush, srvB must see the spent limit.
		if resp, body := postChat(t, srvB, `{"model":"openai/gpt-4o","messages":[]}`, ""); resp.StatusCode != http.StatusTooManyRequests {
			t.Fatalf("srvB status=%d, want 429; body=%s", resp.StatusCode, body)
		}
		if calls.Load() != 1 {
			t.Fatalf("cloud calls = %d, want 1", calls.Load())
		}
	})

	t.Run("mid-stream onCharged saves immediately while stream is still open", func(t *testing.T) {
		t.Parallel()
		file := filepath.Join(t.TempDir(), "state.json")
		var calls atomic.Int64
		release := make(chan struct{})
		trA := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			calls.Add(1)
			pr, pw := io.Pipe()
			go func() {
				_, _ = io.WriteString(pw, "data: {\"id\":\"c1\",\"model\":\"openai/gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n")
				_, _ = io.WriteString(pw, "data: {\"id\":\"c1\",\"model\":\"openai/gpt-4o\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2,\"total_cost_microdollars\":5000}}\n\n")
				<-release
				_, _ = io.WriteString(pw, "data: [DONE]\n\n")
				_ = pw.Close()
			}()
			return &http.Response{
				StatusCode: http.StatusOK,
				Status:     "200 OK",
				Header:     http.Header{"Content-Type": {"text/event-stream"}},
				Body:       pr,
				Request:    r,
			}, nil
		})
		srvA := newProxyWithTransports(t, config.Config{TRAPIKey: "k", MaxCloudSpendMicro: 5000}, nil, trA)
		srvA.savings = newSavingsMeterForTest(file, clock)
		srvB := newProxyWithHandlers(t, config.Config{TRAPIKey: "k", MaxCloudSpendMicro: 5000}, nil, jsonHandler(200, okChat, &calls))
		srvB.savings = newSavingsMeterForTest(file, clock)

		req := httptest.NewRequest(http.MethodPost, "http://allrouter.test"+chatCompletionsPath,
			strings.NewReader(`{"model":"openai/gpt-4o","stream":true,"stream_options":{"include_usage":true},"messages":[]}`))
		req.Header.Set("Content-Type", "application/json")
		resp, done, err := openHandlerResponseWithDone(req, srvA)
		if err != nil {
			t.Fatal(err)
		}
		// Read through the usage chunk so onCharged has run while the stream stays open.
		reader := bufio.NewReader(resp.Body)
		for {
			line, err := reader.ReadString('\n')
			if err != nil {
				close(release)
				t.Fatalf("read SSE: %v", err)
			}
			if strings.Contains(line, `"total_cost_microdollars":5000`) {
				break
			}
		}

		if respB, bodyB := postChat(t, srvB, `{"model":"openai/gpt-4o","messages":[]}`, ""); respB.StatusCode != http.StatusTooManyRequests {
			close(release)
			t.Fatalf("srvB while stream open: status=%d, want 429; body=%s", respB.StatusCode, bodyB)
		}
		close(release)
		_, _ = io.Copy(io.Discard, reader)
		_ = resp.Body.Close()
		done()
		if calls.Load() != 1 {
			t.Fatalf("cloud calls = %d, want 1", calls.Load())
		}
	})

	t.Run("without a limit cloud cost stays buffered until periodic save", func(t *testing.T) {
		t.Parallel()
		file := filepath.Join(t.TempDir(), "state.json")
		tr := jsonHandler(200, `{"id":"c1","model":"openai/gpt-4o","usage":{"prompt_tokens":10,"completion_tokens":2,"total_cost_microdollars":5000}}`, nil)
		srv := newProxyWithHandlers(t, config.Config{TRAPIKey: "k"}, nil, tr)
		srv.savings = newSavingsMeterForTest(file, clock)

		if resp, body := postChat(t, srv, `{"model":"openai/gpt-4o","messages":[]}`, ""); resp.StatusCode != http.StatusOK {
			t.Fatalf("status=%d body=%s", resp.StatusCode, body)
		}
		if _, err := os.Stat(file); !os.IsNotExist(err) {
			t.Fatalf("state file written without a limit: stat err = %v", err)
		}
	})
}

func TestToggleCloudOffStopsRequestWaitingForPrice(t *testing.T) {
	t.Parallel()

	t.Run("direct cloud request stops when cloud is turned off while waiting for price", func(t *testing.T) {
		t.Parallel()
		synctest.Test(t, func(t *testing.T) {
			var cloudCalls atomic.Int64
			p := newProxyWithHandlers(t, config.Config{
				TRAPIKey:           "k",
				MaxCloudSpendMicro: 1_000_000,
			}, nil, jsonHandler(200, okChat, &cloudCalls))

			releasePrice := make(chan struct{})
			p.pricer.enqueue(func() { <-releasePrice })

			type res struct {
				status int
				body   string
			}
			done := make(chan res, 1)
			go func() {
				resp, body := postChat(t, p, `{"model":"openai/gpt-4o","messages":[]}`, "")
				done <- res{resp.StatusCode, string(body)}
			}()
			synctest.Wait()
			p.ToggleCloud()
			close(releasePrice)

			got := <-done
			if got.status != http.StatusForbidden || !strings.Contains(got.body, "-cloud=off, and no local server was found") {
				t.Fatalf("status=%d body=%s, want 403 cloud disabled", got.status, got.body)
			}
			if cloudCalls.Load() != 0 {
				t.Fatalf("cloudCalls = %d, want 0", cloudCalls.Load())
			}
		})
	})

	t.Run("burst request stops when cloud is turned off while waiting for price", func(t *testing.T) {
		t.Parallel()
		synctest.Test(t, func(t *testing.T) {
			var cloudCalls atomic.Int64
			local := jsonHandler(http.StatusServiceUnavailable, `{"error":{"message":"local busy"}}`, nil)
			p := newProxyWithHandlers(t, config.Config{
				TRAPIKey:           "k",
				BurstOnError:       true,
				MaxCloudSpendMicro: 1_000_000,
			}, local, jsonHandler(200, okChat, &cloudCalls))

			releasePrice := make(chan struct{})
			p.pricer.enqueue(func() { <-releasePrice })

			type res struct {
				status int
				body   string
			}
			done := make(chan res, 1)
			go func() {
				resp, body := postChat(t, p, `{"model":"openai/gpt-4o","messages":[]}`, "")
				done <- res{resp.StatusCode, string(body)}
			}()
			synctest.Wait()
			p.ToggleCloud()
			close(releasePrice)

			got := <-done
			if got.status != http.StatusServiceUnavailable || !strings.Contains(got.body, "local busy") {
				t.Fatalf("status=%d body=%s, want local 503 preserved", got.status, got.body)
			}
			if cloudCalls.Load() != 0 {
				t.Fatalf("cloudCalls = %d, want 0", cloudCalls.Load())
			}
		})
	})
}

func TestCloudJSON200WithoutUsageEstimatesSpendAndRespectsNamedZero(t *testing.T) {
	t.Parallel()

	now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
	promptText := strings.Repeat("prompt ", 200)
	outputText := strings.Repeat("answer ", 200)

	t.Run("200 JSON without usage estimates prompt and output tokens across APIs", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name         string
			path         string
			model        string
			reqBody      string
			respBody     string
			expectOutput bool
		}{
			{
				name:         "chat",
				path:         chatCompletionsPath,
				model:        "openai/gpt-4o",
				reqBody:      `{"model":"openai/gpt-4o","messages":[{"role":"user","content":"` + promptText + `"}]}`,
				respBody:     `{"id":"c1","model":"openai/gpt-4o","choices":[{"message":{"role":"assistant","content":"` + outputText + `"}}]}`,
				expectOutput: true,
			},
			{
				name:         "messages",
				path:         messagesPath,
				model:        "openai/gpt-4o",
				reqBody:      `{"model":"openai/gpt-4o","max_tokens":64,"messages":[{"role":"user","content":"` + promptText + `"}]}`,
				respBody:     `{"id":"m1","type":"message","role":"assistant","model":"openai/gpt-4o","content":[{"type":"text","text":"` + outputText + `"}]}`,
				expectOutput: true,
			},
			{
				name:         "responses",
				path:         responsesPath,
				model:        "openai/gpt-4o",
				reqBody:      `{"model":"openai/gpt-4o","input":"` + promptText + `"}`,
				respBody:     `{"id":"r1","object":"response","model":"openai/gpt-4o","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"` + outputText + `"}]}]}`,
				expectOutput: true,
			},
			{
				name:         "embeddings",
				path:         embeddingsPath,
				model:        "openai/text-embedding-3-small",
				reqBody:      `{"model":"openai/text-embedding-3-small","input":"` + strings.Repeat(promptText, 10) + `"}`,
				respBody:     `{"object":"list","model":"openai/text-embedding-3-small","data":[{"object":"embedding","index":0,"embedding":[0.1]}]}`,
				expectOutput: false,
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				p := newProxyWithHandlers(t, config.Config{TRAPIKey: "k", MaxCloudSpendMicro: 1}, nil, jsonHandler(200, tc.respBody, nil))
				p.savings = newSavingsMeterForTest("", func() time.Time { return now })
				setCatalogModels(p,
					pricedModel("openai/gpt-4o", "0.000002", "0.00001"),
					pricedModel("openai/text-embedding-3-small", "0.000001", "0"),
				)

				resp, body := postJSON(t, p, tc.path, tc.reqBody, "")
				if resp.StatusCode != http.StatusOK {
					t.Fatalf("status=%d body=%s", resp.StatusCode, body)
				}
				got := p.savings.TodayCloudSpendMicro(now)
				if got <= 0 {
					t.Fatalf("spend = %d, want > 0 estimated from request and response", got)
				}
				if tc.expectOutput {
					promptOnly := estimateRequestTokens(endpointChatCompletions, []byte(`{"messages":[{"role":"user","content":"`+promptText+`"}]}`)) * 2
					if got <= promptOnly {
						t.Fatalf("spend = %d, want > prompt-only %d (output text must be counted)", got, promptOnly)
					}
				}
				// Daily limit of 1 micro must now block the next request.
				if resp2, _ := postJSON(t, p, tc.path, tc.reqBody, ""); resp2.StatusCode != http.StatusTooManyRequests {
					t.Fatalf("second request status = %d, want 429", resp2.StatusCode)
				}
			})
		}
	})

	t.Run("cloud-named cost of zero stays zero", func(t *testing.T) {
		t.Parallel()
		for name, usageJSON := range map[string]string{
			"total_cost_microdollars zero with zero tokens": `{"prompt_tokens":0,"completion_tokens":0,"total_cost_microdollars":0,"cost_status":"final"}`,
			"cost_microdollars zero with tokens":            `{"prompt_tokens":100,"completion_tokens":50,"cost_microdollars":0}`,
			"cost zero dollars":                             `{"cost":0}`,
		} {
			t.Run(name, func(t *testing.T) {
				t.Parallel()
				ans := `{"id":"c1","model":"openai/gpt-4o","choices":[{"message":{"role":"assistant","content":"` + outputText + `"}}],"usage":` + usageJSON + `}`
				p := newProxyWithHandlers(t, config.Config{TRAPIKey: "k"}, nil, jsonHandler(200, ans, nil))
				p.savings = newSavingsMeterForTest("", func() time.Time { return now })
				setCatalogModels(p, pricedModel("openai/gpt-4o", "0.000002", "0.00001"))

				resp, body := postChat(t, p, `{"model":"openai/gpt-4o","messages":[{"role":"user","content":"`+promptText+`"}]}`, "")
				if resp.StatusCode != http.StatusOK {
					t.Fatalf("status=%d body=%s", resp.StatusCode, body)
				}
				if got := p.savings.TodayCloudSpendMicro(now); got != 0 {
					t.Fatalf("named zero cost became %d micro, want 0", got)
				}
			})
		}
	})
}

func TestFullPricingQueueRunsLookupInlineWithoutLosingCost(t *testing.T) {
	t.Parallel()

	now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
	for _, tc := range []struct {
		name      string
		reqBody   string
		ctype     string
		respBody  string
		wantMicro int64
	}{
		{
			name:      "streamed cloud answer",
			reqBody:   `{"model":"openai/gpt-4o","stream":true,"messages":[]}`,
			ctype:     "text/event-stream",
			respBody:  "data: {\"id\":\"c1\",\"model\":\"openai/gpt-4o\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: {\"id\":\"c1\",\"model\":\"openai/gpt-4o\",\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":50}}\n\ndata: [DONE]\n\n",
			wantMicro: 100*2 + 50*10,
		},
		{
			name:      "json cloud answer",
			reqBody:   `{"model":"openai/gpt-4o","messages":[]}`,
			ctype:     "application/json",
			respBody:  `{"id":"c1","model":"openai/gpt-4o","choices":[{"message":{"role":"assistant","content":"hi"}}],"usage":{"prompt_tokens":100,"completion_tokens":50}}`,
			wantMicro: 100*2 + 50*10,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == modelsPath {
					writeTestJSON(w, http.StatusOK, map[string]any{
						"data": []map[string]any{pricedModel("openai/gpt-4o", "0.000002", "0.00001")},
					})
					return
				}
				w.Header().Set("Content-Type", tc.ctype)
				_, _ = io.WriteString(w, tc.respBody)
			})
			p := newProxyWithHandlers(t, config.Config{TRAPIKey: "k"}, nil, tr)
			p.savings = newSavingsMeterForTest("", func() time.Time { return now })

			// Block the pricer worker and fill all 256 queue slots.
			workerStarted := make(chan struct{})
			unblockPricer := make(chan struct{})
			p.pricer.enqueue(func() {
				close(workerStarted)
				<-unblockPricer
			})
			<-workerStarted
			for range maxPendingPricing {
				if !p.pricer.enqueue(func() {}) {
					t.Fatal("failed to fill pricing queue")
				}
			}

			// Queue is full; request must price inline instead of dropping cost.
			resp, body := postChat(t, p, tc.reqBody, "")
			if resp.StatusCode != http.StatusOK {
				close(unblockPricer)
				t.Fatalf("status=%d body=%s", resp.StatusCode, body)
			}
			got := p.savings.TodayCloudSpendMicro(now)
			close(unblockPricer)
			p.pricer.wait()
			if got != tc.wantMicro {
				t.Fatalf("spend while pricing queue full = %d, want %d", got, tc.wantMicro)
			}
		})
	}
}
