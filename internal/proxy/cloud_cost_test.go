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
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Lore-Hex/AllRouter/internal/config"
)

// Defect 1: -cloud=explicit only permits requests that explicitly asked for the
// cloud (policy.ReasonForced), never unforced /v1/messages or /v1/responses.
func TestCloudExplicitBlocksUnforcedMessagesAndResponses(t *testing.T) {
	t.Parallel()

	t.Run("unforced messages passthrough blocked while forced allowed", func(t *testing.T) {
		t.Parallel()
		local, _ := fakeLocal(t)
		tr, trCalls := fakeTR(t)
		proxy := newProxyWithHandlers(t, config.Config{
			TRAPIKey: "tr-key",
			Cloud:    config.CloudExplicit,
		}, local, tr)

		resp, body := postJSON(t, proxy, messagesPath, `{"model":"claude-sonnet-5","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}`, "")
		if resp.StatusCode != http.StatusForbidden {
			t.Fatalf("unforced messages status = %d, want 403; body=%s", resp.StatusCode, body)
		}
		if !bytes.Contains(body, []byte(`"type":"error"`)) || !bytes.Contains(body, []byte("cloud disabled by -cloud=explicit")) {
			t.Fatalf("unforced messages body = %s", body)
		}
		if trCalls.Load() != 0 {
			t.Fatalf("tr calls = %d, want 0", trCalls.Load())
		}

		resp, body = postJSON(t, proxy, messagesPath, `{"model":"claude-sonnet-5","provider":{"order":["anthropic"]},"max_tokens":16,"messages":[{"role":"user","content":"hi"}]}`, "")
		if resp.StatusCode != http.StatusOK || trCalls.Load() != 1 {
			t.Fatalf("forced messages status = %d trCalls = %d body=%s", resp.StatusCode, trCalls.Load(), body)
		}
	})

	t.Run("unforced cloud-only responses and messages blocked while forced allowed", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			path     string
			unforced string
			forced   string
		}{
			{
				path:     responsesPath,
				unforced: `{"model":"openai/gpt-5","input":"hi"}`,
				forced:   `{"model":"openai/gpt-5","provider":{"order":["openai"]},"input":"hi"}`,
			},
			{
				path:     messagesPath,
				unforced: `{"model":"claude-sonnet-5","max_tokens":16,"messages":[]}`,
				forced:   `{"model":"claude-sonnet-5","provider":{"only":["anthropic"]},"max_tokens":16,"messages":[]}`,
			},
		} {
			tr, trCalls := fakeTR(t)
			proxy := newProxyWithHandlers(t, config.Config{
				TRAPIKey: "tr-key",
				Cloud:    config.CloudExplicit,
			}, nil, tr)

			resp, body := postJSON(t, proxy, tc.path, tc.unforced, "")
			if resp.StatusCode != http.StatusForbidden || trCalls.Load() != 0 {
				t.Fatalf("%s unforced: status=%d trCalls=%d body=%s", tc.path, resp.StatusCode, trCalls.Load(), body)
			}
			resp, body = postJSON(t, proxy, tc.path, tc.forced, "")
			if resp.StatusCode != http.StatusOK || trCalls.Load() != 1 {
				t.Fatalf("%s forced: status=%d trCalls=%d body=%s", tc.path, resp.StatusCode, trCalls.Load(), body)
			}
		}
	})
}

// Defect 2: Any cloud usage reported on an error status (including 404s
// replaced by 501 and /v1/messages errors rewritten to Anthropic format) is
// counted before the answer is replaced.
func TestCloudErrorStatusUsageIsCountedBeforeReplacement(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name       string
		path       string
		reqBody    string
		status     int
		ctype      string
		respBody   string
		wantStatus int
		wantMicro  int64
	}{
		{
			name:       "chat 500 JSON with cost",
			path:       chatCompletionsPath,
			reqBody:    `{"model":"openai/gpt-4o","messages":[]}`,
			status:     http.StatusInternalServerError,
			ctype:      "application/json",
			respBody:   `{"error":{"message":"failed"},"usage":{"prompt_tokens":100,"completion_tokens":20,"cost":0.005}}`,
			wantStatus: http.StatusInternalServerError,
			wantMicro:  5000,
		},
		{
			name:       "messages 400 OpenAI error rewritten after counting cost",
			path:       messagesPath,
			reqBody:    `{"model":"claude-sonnet-5","max_tokens":16,"messages":[]}`,
			status:     http.StatusBadRequest,
			ctype:      "application/json",
			respBody:   `{"error":{"message":"bad input"},"usage":{"input_tokens":50,"output_tokens":5,"cost":0.004}}`,
			wantStatus: http.StatusBadRequest,
			wantMicro:  4000,
		},
		{
			name:       "messages 404 replaced with 501 counts cost first",
			path:       messagesPath,
			reqBody:    `{"model":"claude-sonnet-5","max_tokens":16,"messages":[]}`,
			status:     http.StatusNotFound,
			ctype:      "application/json",
			respBody:   `{"error":{"message":"missing route"},"usage":{"input_tokens":50,"cost":0.003}}`,
			wantStatus: http.StatusNotImplemented,
			wantMicro:  3000,
		},
		{
			name:       "responses 404 replaced with 501 counts cost first",
			path:       responsesPath,
			reqBody:    `{"model":"openai/gpt-5","input":"hi"}`,
			status:     http.StatusNotFound,
			ctype:      "application/json",
			respBody:   `{"error":{"message":"missing route"},"usage":{"input_tokens":50,"cost":0.0025}}`,
			wantStatus: http.StatusNotImplemented,
			wantMicro:  2500,
		},
		{
			name:       "chat 500 SSE with cost",
			path:       chatCompletionsPath,
			reqBody:    `{"model":"openai/gpt-4o","stream":true,"messages":[]}`,
			status:     http.StatusInternalServerError,
			ctype:      "text/event-stream",
			respBody:   "data: {\"error\":{\"message\":\"boom\"},\"usage\":{\"prompt_tokens\":10,\"cost\":0.002}}\n\n",
			wantStatus: http.StatusInternalServerError,
			wantMicro:  2000,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
			tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", tc.ctype)
				w.WriteHeader(tc.status)
				_, _ = io.WriteString(w, tc.respBody)
			})
			proxy := newProxyWithHandlers(t, config.Config{
				TRAPIKey:           "tr-key",
				MaxCloudSpendMicro: tc.wantMicro,
			}, nil, tr)
			proxy.savings = newSavingsMeterForTest("", func() time.Time { return now })

			resp, body := postJSON(t, proxy, tc.path, tc.reqBody, "")
			if resp.StatusCode != tc.wantStatus {
				t.Fatalf("status = %d, want %d; body=%s", resp.StatusCode, tc.wantStatus, body)
			}
			if got := proxy.savings.TodayCloudSpendMicro(now); got != tc.wantMicro {
				t.Fatalf("today cloud spend = %d, want %d", got, tc.wantMicro)
			}
			// Budget cap must now stop the next cloud request.
			resp2, body2 := postJSON(t, proxy, tc.path, tc.reqBody, "")
			if resp2.StatusCode != http.StatusTooManyRequests {
				t.Fatalf("second request status = %d, want 429; body=%s", resp2.StatusCode, body2)
			}
		})
	}
}

func TestLargeCloud404CountsCostBefore501Replacement(t *testing.T) {
	t.Parallel()

	padding := strings.Repeat("x", max404SniffBytes+8192)
	for _, tc := range []struct {
		name    string
		path    string
		reqBody string
	}{
		{"messages 404 >64KB", messagesPath, `{"model":"claude-sonnet-5","max_tokens":16,"messages":[]}`},
		{"responses 404 >64KB", responsesPath, `{"model":"openai/gpt-5","input":"hi"}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
			largeBody := `{"error":{"message":"missing route ` + padding + `"},"usage":{"input_tokens":50,"total_cost_microdollars":4500}}`
			tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusNotFound)
				_, _ = io.WriteString(w, largeBody)
			})
			p := newProxyWithHandlers(t, config.Config{TRAPIKey: "k", MaxCloudSpendMicro: 4500}, nil, tr)
			p.savings = newSavingsMeterForTest("", func() time.Time { return now })

			resp, body := postJSON(t, p, tc.path, tc.reqBody, "")
			if resp.StatusCode != http.StatusNotImplemented {
				t.Fatalf("status=%d, want 501; body=%s", resp.StatusCode, body)
			}
			if got := p.savings.TodayCloudSpendMicro(now); got != 4500 {
				t.Fatalf("spend from >64KB 404 = %d, want 4500", got)
			}
			if resp2, _ := postJSON(t, p, tc.path, tc.reqBody, ""); resp2.StatusCode != http.StatusTooManyRequests {
				t.Fatalf("next request status=%d, want 429 after budget reached", resp2.StatusCode)
			}
		})
	}
}

// Defect 3: Streamed cloud chat asks for stream_options.include_usage:true,
// preserves other stream_options and keeps the rest of the body byte-for-byte,
// and hides the extra empty-choices usage event when the client did not ask for
// it.
func TestCloudStreamedChatRequestsUsageAndHidesInjectedEvent(t *testing.T) {
	t.Parallel()

	t.Run("injects include_usage and hides empty-choices usage event", func(t *testing.T) {
		t.Parallel()
		var seenBody []byte
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			seenBody, _ = io.ReadAll(r.Body)
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: {\"id\":\"c1\",\"model\":\"openai/gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n")
			_, _ = io.WriteString(w, "data: {\"id\":\"c1\",\"model\":\"openai/gpt-4o\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"cost\":0.0005}}\n\n")
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
		})
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, nil, tr)

		raw := `{"model":"openai/gpt-4o","stream":true,"temperature":1.00,"messages":[{"role":"user","content":"hi"}]}`
		resp, body := postChat(t, proxy, raw, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		assertTopLevelBool(t, seenBody, "stream_options", "include_usage", true)
		if !bytes.Contains(seenBody, []byte(`"temperature":1.00`)) {
			t.Fatalf("non-stream_options bytes were altered: %s", seenBody)
		}
		if bytes.Contains(body, []byte(`"usage"`)) {
			t.Fatalf("injected empty-choices usage event leaked to client: %s", body)
		}
		if !bytes.Contains(body, []byte(`"content":"hi"`)) || !bytes.Contains(body, []byte("data: [DONE]\n\n")) {
			t.Fatalf("missing content or [DONE] in client body: %s", body)
		}
		if got := proxy.savings.TodayCloudSpendMicro(time.Now()); got != 500 {
			t.Fatalf("cloud spend = %d, want 500", got)
		}
	})

	t.Run("preserves other stream_options fields when setting include_usage", func(t *testing.T) {
		t.Parallel()
		var seenBody []byte
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			seenBody, _ = io.ReadAll(r.Body)
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"}}]}\n\n")
			_, _ = io.WriteString(w, "data: {\"id\":\"c1\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2,\"cost\":0.0003}}\n\n")
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
		})
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, nil, tr)

		raw := `{"model":"openai/gpt-4o","stream":true,"stream_options":{"continuous_usage_stats":true,"include_usage":false},"top_p":0.90,"messages":[]}`
		resp, body := postChat(t, proxy, raw, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		assertTopLevelBool(t, seenBody, "stream_options", "include_usage", true)
		assertTopLevelBool(t, seenBody, "stream_options", "continuous_usage_stats", true)
		if !bytes.Contains(seenBody, []byte(`"top_p":0.90`)) {
			t.Fatalf("other fields altered: %s", seenBody)
		}
		if bytes.Contains(body, []byte(`"usage"`)) {
			t.Fatalf("injected empty-choices usage event leaked to client: %s", body)
		}
		if got := proxy.savings.TodayCloudSpendMicro(time.Now()); got != 300 {
			t.Fatalf("cloud spend = %d, want 300", got)
		}
	})

	t.Run("passes body verbatim and keeps usage event when client asked for include_usage", func(t *testing.T) {
		t.Parallel()
		var seenBody []byte
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			seenBody, _ = io.ReadAll(r.Body)
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"}}]}\n\n")
			_, _ = io.WriteString(w, "data: {\"id\":\"c1\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2,\"cost\":0.0004}}\n\n")
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
		})
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, nil, tr)

		raw := "{\"model\": \"openai/gpt-4o\", \"stream\": true, \"stream_options\": {\"include_usage\": true, \"other\": 1}, \"messages\": []}"
		resp, body := postChat(t, proxy, raw, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		if !bytes.Equal(seenBody, []byte(raw)) {
			t.Fatalf("cloud body = %q, want verbatim %q", seenBody, raw)
		}
		if !bytes.Contains(body, []byte(`"usage"`)) {
			t.Fatalf("client-requested usage event was stripped: %s", body)
		}
		if got := proxy.savings.TodayCloudSpendMicro(time.Now()); got != 400 {
			t.Fatalf("cloud spend = %d, want 400", got)
		}
	})

	t.Run("keeps non-empty choices chunk with usage and leaves non-chat streams verbatim", func(t *testing.T) {
		t.Parallel()
		var seenBody []byte
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			seenBody, _ = io.ReadAll(r.Body)
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"final\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2,\"cost\":0.0002}}\n\n")
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
		})
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, nil, tr)

		resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","stream":true,"messages":[]}`, "")
		if resp.StatusCode != http.StatusOK || !bytes.Contains(body, []byte(`"content":"final"`)) {
			t.Fatalf("non-empty choices usage chunk was dropped: status=%d body=%s", resp.StatusCode, body)
		}

		// Messages and Responses streaming bodies must remain byte-for-byte untouched.
		for _, tc := range []struct {
			path string
			body string
		}{
			{messagesPath, `{"model":"claude-sonnet-5","stream":true,"max_tokens":16,"messages":[]}`},
			{responsesPath, `{"model":"openai/gpt-5","stream":true,"input":"hi"}`},
		} {
			_, _ = postJSON(t, proxy, tc.path, tc.body, "")
			if !bytes.Equal(seenBody, []byte(tc.body)) {
				t.Fatalf("%s body modified: got %q, want %q", tc.path, seenBody, tc.body)
			}
		}
	})
}

// Defect 4: A cloud /v1/models list without pricing must not block looking up
// prices in the public price catalog.
func TestCloudModelListWithoutPricesFallsBackToPublicCatalog(t *testing.T) {
	t.Parallel()

	var trModelsHits, catalogHits atomic.Int64
	tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			trModelsHits.Add(1)
			writeTestJSON(w, http.StatusOK, map[string]any{
				"data": []map[string]any{
					{"id": "openai/gpt-4o", "object": "model"},
				},
			})
		case "/v1/chat/completions":
			writeTestJSON(w, http.StatusOK, map[string]any{
				"id":    "c1",
				"model": "openai/gpt-4o",
				"usage": map[string]any{"prompt_tokens": 100, "completion_tokens": 50},
			})
		default:
			t.Fatalf("unexpected tr path %s", r.URL.Path)
		}
	})
	catalog := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		catalogHits.Add(1)
		writeTestJSON(w, http.StatusOK, map[string]any{
			"data": []map[string]any{
				pricedModel("openai/gpt-4o", "0.000002", "0.00001"),
			},
		})
	})

	now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
	proxy := newProxyWithHandlers(t, config.Config{
		TRAPIKey:     "tr-key",
		TRCatalogURL: "http://catalog.test/v1",
	}, nil, tr)
	proxy.catalog = &http.Client{Transport: handlerTransport{handler: catalog}}
	proxy.savings = newSavingsMeterForTest("", func() time.Time { return now })

	// Populate s.models via /v1/models with an unpriced cloud model list first.
	resp, body := get(t, proxy, "/v1/models", "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("/v1/models status = %d body=%s", resp.StatusCode, body)
	}
	if trModelsHits.Load() != 1 || catalogHits.Load() != 0 {
		t.Fatalf("after /v1/models hits tr=%d catalog=%d, want 1/0", trModelsHits.Load(), catalogHits.Load())
	}

	// Now a cloud completion with token counts (no cost) must look up the price
	// in the public catalog instead of pricing at $0.
	resp, body = postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("chat status = %d body=%s", resp.StatusCode, body)
	}
	proxy.pricer.wait()
	wantMicro := int64(100*2 + 50*10)
	if got := proxy.savings.TodayCloudSpendMicro(now); got != wantMicro {
		t.Fatalf("cloud spend = %d microdollars, want %d", got, wantMicro)
	}
	if catalogHits.Load() != 1 {
		t.Fatalf("catalog hits = %d, want 1", catalogHits.Load())
	}

	// Second request hits the cached public price catalog without another fetch.
	resp, _ = postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("second chat status = %d", resp.StatusCode)
	}
	if got := proxy.savings.TodayCloudSpendMicro(now); got != 2*wantMicro {
		t.Fatalf("cloud spend after second = %d, want %d", got, 2*wantMicro)
	}
	if catalogHits.Load() != 1 {
		t.Fatalf("catalog hits after cached second = %d, want 1", catalogHits.Load())
	}
}

// Defect 5: With -cloud=off (from the flag or toggled off at runtime), nothing
// may contact the cloud across any endpoint; prices already in memory are still
// used without contacting the cloud.
func TestCloudOffNeverContactsCloud(t *testing.T) {
	t.Parallel()

	t.Run("flag -cloud=off never contacts cloud on any endpoint", func(t *testing.T) {
		t.Parallel()
		failCloud := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			t.Errorf("unexpected cloud request under -cloud=off: %s %s", r.Method, r.URL)
			return nil, errors.New("cloud must not be contacted")
		})
		local := allEndpoints{http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch r.URL.Path {
			case "/v1/models":
				writeTestJSON(w, http.StatusOK, map[string]any{"data": []map[string]any{{"id": "llama3"}}})
			case "/v1/messages":
				writeTestJSON(w, http.StatusOK, map[string]any{
					"id": "m1", "type": "message", "role": "assistant", "model": "llama3",
					"content": []map[string]string{{"type": "text", "text": "ok"}},
					"usage":   map[string]int{"input_tokens": 10, "output_tokens": 5},
				})
			case "/v1/responses":
				writeTestJSON(w, http.StatusOK, map[string]any{
					"id": "r1", "object": "response", "model": "llama3",
					"usage": map[string]int{"input_tokens": 10, "output_tokens": 5},
				})
			case "/v1/embeddings":
				writeTestJSON(w, http.StatusOK, map[string]any{
					"object": "list", "data": []any{},
					"usage": map[string]int{"prompt_tokens": 10},
				})
			default:
				writeTestJSON(w, http.StatusOK, map[string]any{
					"id": "c1", "model": "llama3",
					"usage": map[string]int{"prompt_tokens": 10, "completion_tokens": 5},
				})
			}
		})}
		proxy := newProxyWithTransports(t, config.Config{
			LocalURL:         "http://local.test",
			TRAPIKey:         "tr-key",
			TRBaseURL:        "http://tr.test/v1",
			TRCatalogURL:     "http://catalog.test/v1",
			Cloud:            config.CloudOff,
			SavingsReference: "openai/gpt-4o",
			Aliases:          map[string]string{"openai/gpt-4o": "llama3"},
			BurstOnError:     true,
		}, handlerTransport{handler: local}, failCloud)
		proxy.catalog = &http.Client{Transport: failCloud}

		// Catalog warm-up must be a no-op.
		proxy.WarmPricingCatalog()

		// /v1/models must not contact cloud or list cloud models.
		resp, body := get(t, proxy, "/v1/models", "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("/v1/models status = %d body=%s", resp.StatusCode, body)
		}
		ids := modelIDs(t, body)
		if !ids["llama3"] || !ids["local/llama3"] || !ids["openai/gpt-4o"] {
			t.Fatalf("/v1/models missing local/alias models: %v", ids)
		}
		if resp.Header.Get("X-AllRouter-Route") != "local" {
			t.Fatalf("/v1/models route = %q, want local", resp.Header.Get("X-AllRouter-Route"))
		}

		// Every endpoint, both local-routed (which triggers pricing) and cloud-forced.
		for _, path := range []string{"/healthz", "/stats", "/metrics", "/ui", backupConfigPath} {
			resp, _ = get(t, proxy, path, "")
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("GET %s status = %d", path, resp.StatusCode)
			}
		}
		resp, _ = putJSON(t, proxy, backupConfigPath, `{"backup_models":["openai/gpt-4o"]}`, "")
		if resp.StatusCode != http.StatusServiceUnavailable {
			t.Fatalf("PUT %s status = %d, want 503", backupConfigPath, resp.StatusCode)
		}

		for _, tc := range []struct {
			path string
			body string
			want int
		}{
			{chatCompletionsPath, `{"model":"openai/gpt-4o","messages":[]}`, http.StatusOK},
			{chatCompletionsPath, `{"model":"openai/gpt-4o","provider":{"order":["openai"]},"messages":[]}`, http.StatusForbidden},
			{embeddingsPath, `{"model":"openai/gpt-4o","input":"hi"}`, http.StatusOK},
			{embeddingsPath, `{"model":"openai/gpt-4o","provider":{"order":["openai"]},"input":"hi"}`, http.StatusForbidden},
			{messagesPath, `{"model":"local/llama3","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`, http.StatusOK},
			{messagesPath, `{"model":"claude-sonnet-5","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`, http.StatusForbidden},
			{messagesPath, `{"model":"claude-sonnet-5","provider":{"only":["anthropic"]},"max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`, http.StatusForbidden},
			{countTokensPath, `{"model":"claude-sonnet-5","messages":[{"role":"user","content":"hi"}]}`, http.StatusOK},
			{responsesPath, `{"model":"openai/gpt-4o","input":"hi"}`, http.StatusOK},
			{responsesPath, `{"model":"openai/gpt-4o","provider":{"order":["openai"]},"input":"hi"}`, http.StatusForbidden},
		} {
			resp, body := postJSON(t, proxy, tc.path, tc.body, "")
			if resp.StatusCode != tc.want {
				t.Fatalf("POST %s (%s): status = %d, want %d; body=%s", tc.path, tc.body, resp.StatusCode, tc.want, body)
			}
		}
	})

	t.Run("runtime switch to cloud=off stops cloud calls and uses in-memory prices", func(t *testing.T) {
		t.Parallel()
		var blockCloud atomic.Bool
		trTransport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if blockCloud.Load() {
				t.Errorf("unexpected tr request after cloud switched off: %s %s", r.Method, r.URL)
				return nil, errors.New("cloud off")
			}
			// Return unpriced cloud model list so WarmPricingCatalog populates
			// both s.models (unpriced) and s.priceCatalog (priced).
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": {"application/json"}},
				Body:       io.NopCloser(strings.NewReader(`{"data":[{"id":"cloud/only"}]}`)),
				Request:    r,
			}, nil
		})
		catalogTransport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if blockCloud.Load() {
				t.Errorf("unexpected catalog request after cloud switched off: %s %s", r.Method, r.URL)
				return nil, errors.New("cloud off")
			}
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": {"application/json"}},
				Body:       io.NopCloser(strings.NewReader(`{"data":[{"id":"openai/gpt-4o","pricing":{"prompt":"0.000002","completion":"0.00001"}}]}`)),
				Request:    r,
			}, nil
		})
		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/v1/models" {
				writeTestJSON(w, http.StatusOK, map[string]any{"data": []map[string]any{{"id": "llama3"}}})
				return
			}
			writeTestJSON(w, http.StatusOK, map[string]any{
				"id": "c1", "model": "llama3",
				"usage": map[string]int{"prompt_tokens": 100, "completion_tokens": 50},
			})
		})

		now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
		proxy := newProxyWithTransports(t, config.Config{
			LocalURL:         "http://local.test",
			TRAPIKey:         "tr-key",
			TRBaseURL:        "http://tr.test/v1",
			TRCatalogURL:     "http://catalog.test/v1",
			Cloud:            config.CloudAuto,
			SavingsReference: "openai/gpt-4o",
		}, handlerTransport{handler: chatOnly(local)}, trTransport)
		proxy.catalog = &http.Client{Transport: catalogTransport}
		proxy.savings = newSavingsMeterForTest("", func() time.Time { return now })

		proxy.WarmPricingCatalog()

		// Switch cloud off at runtime and advance clock past cache TTL.
		proxy.ToggleCloud()
		blockCloud.Store(true)
		now = now.Add(2 * time.Hour)

		// WarmPricingCatalog must not contact cloud.
		proxy.WarmPricingCatalog()

		// /v1/models must omit the previously cached cloud model.
		resp, body := get(t, proxy, "/v1/models", "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("/v1/models status = %d body=%s", resp.StatusCode, body)
		}
		if ids := modelIDs(t, body); ids["cloud/only"] {
			t.Fatalf("/v1/models still listed cached cloud model under cloud=off: %v", ids)
		}

		// Local request must still price savings from the in-memory price catalog
		// even though TTL expired, with zero cloud contact.
		resp, body = postChat(t, proxy, `{"model":"llama3","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("local chat status = %d body=%s", resp.StatusCode, body)
		}
		saved, _, _ := proxy.savings.Totals()
		wantSaved := int64(100*2 + 50*10)
		if saved != wantSaved {
			t.Fatalf("saved = %d microdollars, want %d from in-memory catalog", saved, wantSaved)
		}
	})
}

// Defect 6: Exact cost needs no price lookup and is added before the event that
// ends the stream reaches the client, stopping a second request immediately.
func TestExactCloudCostRecordedBeforeStreamEndsWithoutCatalogLookup(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name      string
		path      string
		reqBody   string
		events    []string
		endMarker string
	}{
		{
			name:    "chat stream (injected usage hidden before DONE)",
			path:    chatCompletionsPath,
			reqBody: `{"model":"openai/gpt-4o","stream":true,"messages":[]}`,
			events: []string{
				"data: {\"id\":\"c1\",\"model\":\"openai/gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n",
				"data: {\"id\":\"c1\",\"model\":\"openai/gpt-4o\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"cost\":0.005}}\n\n",
				"data: [DONE]\n\n",
			},
			endMarker: "data: [DONE]",
		},
		{
			name:    "chat stream (client requested include_usage)",
			path:    chatCompletionsPath,
			reqBody: `{"model":"openai/gpt-4o","stream":true,"stream_options":{"include_usage":true},"messages":[]}`,
			events: []string{
				"data: {\"id\":\"c1\",\"model\":\"openai/gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n",
				"data: {\"id\":\"c1\",\"model\":\"openai/gpt-4o\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"cost\":0.005}}\n\n",
				"data: [DONE]\n\n",
			},
			endMarker: "data: [DONE]",
		},
		{
			name:    "responses stream",
			path:    responsesPath,
			reqBody: `{"model":"openai/gpt-5","stream":true,"input":"hi"}`,
			events: []string{
				"event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"model\":\"openai/gpt-5\",\"usage\":null}}\n\n",
				"event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"model\":\"openai/gpt-5\",\"usage\":{\"input_tokens\":10,\"output_tokens\":5,\"cost\":0.005}}}\n\n",
			},
			endMarker: "response.completed",
		},
		{
			name:    "messages stream",
			path:    messagesPath,
			reqBody: `{"model":"claude-sonnet-5","stream":true,"max_tokens":16,"messages":[]}`,
			events: []string{
				"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"model\":\"claude-sonnet-5\",\"usage\":{\"input_tokens\":10,\"output_tokens\":1}}}\n\n",
				"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":5,\"cost\":0.005}}\n\n",
				"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
			},
			endMarker: "message_stop",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			releaseStream := make(chan struct{})
			var releaseOnce sync.Once
			release := func() { releaseOnce.Do(func() { close(releaseStream) }) }
			defer release()

			var cloudCalls atomic.Int64
			tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/v1/models" {
					t.Errorf("exact cost triggered /v1/models lookup")
					writeTestJSON(w, http.StatusNotFound, map[string]any{"error": "nope"})
					return
				}
				call := cloudCalls.Add(1)
				w.Header().Set("Content-Type", "text/event-stream")
				flusher := w.(http.Flusher)
				for _, ev := range tc.events {
					_, _ = io.WriteString(w, ev)
					flusher.Flush()
				}
				// Keep the first upstream HTTP body open until after the second
				// request is tested; if a second request slips through, let it
				// finish immediately so the test fails fast.
				if call == 1 {
					<-releaseStream
				}
			})
			hangCatalog := roundTripFunc(func(r *http.Request) (*http.Response, error) {
				t.Errorf("exact cost triggered catalog lookup: %s", r.URL)
				return nil, errors.New("unexpected catalog lookup")
			})

			now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
			proxy := newProxyWithHandlers(t, config.Config{
				TRAPIKey:           "tr-key",
				TRCatalogURL:       "http://catalog.test/v1",
				MaxCloudSpendMicro: 5000,
			}, nil, tr)
			proxy.catalog = &http.Client{Transport: hangCatalog}
			proxy.savings = newSavingsMeterForTest("", func() time.Time { return now })

			resp, done := openJSON(t, proxy, tc.path, tc.reqBody, "")
			var doneOnce sync.Once
			finish := func() {
				doneOnce.Do(func() {
					release()
					done()
				})
			}
			defer finish()
			reader := bufio.NewReader(resp.Body)
			for {
				ev := readSSEEvent(t, reader)
				if strings.Contains(ev, tc.endMarker) {
					break
				}
			}

			// Request 1's stream is still open; Request 2 must already be blocked!
			resp2, body2 := postJSON(t, proxy, tc.path, tc.reqBody, "")
			if resp2.StatusCode != http.StatusTooManyRequests {
				t.Fatalf("second request slipped under budget: status=%d body=%s", resp2.StatusCode, body2)
			}
			if cloudCalls.Load() != 1 {
				t.Fatalf("cloud calls = %d, want 1", cloudCalls.Load())
			}

			finish()
			if got := proxy.savings.TodayCloudSpendMicro(now); got != 5000 {
				t.Fatalf("final cloud spend = %d, want 5000 (must not double-count)", got)
			}
		})
	}

	t.Run("non-streaming exact cost skips slow catalog lookup", func(t *testing.T) {
		t.Parallel()
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/v1/models" {
				t.Errorf("exact cost triggered /v1/models lookup")
			}
			writeTestJSON(w, http.StatusOK, map[string]any{
				"id":    "c1",
				"model": "openai/gpt-4o",
				"usage": map[string]any{"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.005},
			})
		})
		hangCatalog := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			t.Errorf("exact cost triggered catalog lookup")
			return nil, errors.New("unexpected catalog lookup")
		})
		now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
		proxy := newProxyWithHandlers(t, config.Config{
			TRAPIKey:           "tr-key",
			TRCatalogURL:       "http://catalog.test/v1",
			MaxCloudSpendMicro: 5000,
		}, nil, tr)
		proxy.catalog = &http.Client{Transport: hangCatalog}
		proxy.savings = newSavingsMeterForTest("", func() time.Time { return now })

		resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		if got := proxy.savings.TodayCloudSpendMicro(now); got != 5000 {
			t.Fatalf("spend = %d, want 5000", got)
		}
	})
}

// Defect 7: A cut-off cloud stream estimates cost from request size and
// streamed text when the model price is known, never double-counts if exact
// cost was seen, and still uses reported token counts for finished answers
// without cost.
func TestCutoffCloudStreamEstimatesCostWithoutDoubleCounting(t *testing.T) {
	t.Parallel()

	const model = "openai/gpt-4o"

	t.Run("client disconnects mid-stream estimates chat, messages, and responses", func(t *testing.T) {
		t.Parallel()
		cases := []struct {
			name         string
			path         string
			endpoint     endpointFamily
			reqBody      string
			firstEvent   string
			streamedText string
		}{
			{
				name:         "chat",
				path:         chatCompletionsPath,
				endpoint:     endpointChatCompletions,
				reqBody:      `{"model":"` + model + `","stream":true,"messages":[{"role":"user","content":"explain how budgets work in detail"}]}`,
				firstEvent:   "data: {\"id\":\"c1\",\"model\":\"" + model + "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Budgets cap daily cloud spend cleanly.\"}}]}\n\n",
				streamedText: "Budgets cap daily cloud spend cleanly.",
			},
			{
				name:         "messages",
				path:         messagesPath,
				endpoint:     endpointMessages,
				reqBody:      `{"model":"` + model + `","stream":true,"max_tokens":64,"messages":[{"role":"user","content":"explain how budgets work in detail"}]}`,
				firstEvent:   "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Budgets cap daily cloud spend cleanly.\"}}\n\n",
				streamedText: "Budgets cap daily cloud spend cleanly.",
			},
			{
				name:         "responses",
				path:         responsesPath,
				endpoint:     endpointResponses,
				reqBody:      `{"model":"` + model + `","stream":true,"input":"explain how budgets work in detail"}`,
				firstEvent:   "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"Budgets cap daily cloud spend cleanly.\"}\n\n",
				streamedText: "Budgets cap daily cloud spend cleanly.",
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					w.Header().Set("Content-Type", "text/event-stream")
					_, _ = io.WriteString(w, tc.firstEvent)
					w.(http.Flusher).Flush()
					<-r.Context().Done()
				})
				now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
				proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, nil, tr)
				proxy.savings = newSavingsMeterForTest("", func() time.Time { return now })
				setCatalogModels(proxy, pricedModel(model, "0.000002", "0.00001"))

				ctx, cancel := context.WithCancel(context.Background())
				req := httptest.NewRequest(http.MethodPost, "http://allrouter.test"+tc.path, strings.NewReader(tc.reqBody))
				req = req.WithContext(ctx)
				req.Header.Set("Content-Type", "application/json")
				resp, done := openHandlerResponse(t, proxy, req)
				reader := bufio.NewReader(resp.Body)
				_ = readSSEEvent(t, reader)
				cancel()
				done()

				var est tokenEstimator
				est.addText(tc.streamedText)
				wantPrompt := estimateRequestTokens(tc.endpoint, []byte(tc.reqBody))
				wantComp := est.total()
				wantMicro := wantPrompt*2 + wantComp*10
				if wantPrompt == 0 || wantComp == 0 {
					t.Fatalf("expected non-zero estimate, got prompt=%d comp=%d", wantPrompt, wantComp)
				}
				if got := proxy.savings.TodayCloudSpendMicro(now); got != wantMicro {
					t.Fatalf("cutoff cloud spend = %d microdollars, want %d (prompt=%d comp=%d)", got, wantMicro, wantPrompt, wantComp)
				}
			})
		}
	})

	t.Run("network error mid-stream estimates cost", func(t *testing.T) {
		t.Parallel()
		chunk := "data: {\"id\":\"c1\",\"model\":\"" + model + "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"half an answer\"}}]}\n\n"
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
		setCatalogModels(proxy, pricedModel(model, "0.000002", "0.00001"))

		reqBody := `{"model":"` + model + `","stream":true,"messages":[{"role":"user","content":"tell me a story"}]}`
		if v := postExpectPanic(proxy, chatCompletionsPath, reqBody); v != http.ErrAbortHandler {
			t.Fatalf("panic = %v, want http.ErrAbortHandler", v)
		}
		var est tokenEstimator
		est.addText("half an answer")
		wantMicro := estimateRequestTokens(endpointChatCompletions, []byte(reqBody))*2 + est.total()*10
		if got := proxy.savings.TodayCloudSpendMicro(now); got != wantMicro {
			t.Fatalf("network failure spend = %d, want %d", got, wantMicro)
		}
	})

	t.Run("cutoff after exact cost never counts a second time", func(t *testing.T) {
		t.Parallel()
		chunk := "data: {\"id\":\"c1\",\"model\":\"" + model + "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"done\"}}]}\n\n" +
			"data: {\"id\":\"c1\",\"model\":\"" + model + "\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"cost\":0.0012}}\n\n"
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
		setCatalogModels(proxy, pricedModel(model, "0.000002", "0.00001"))

		if v := postExpectPanic(proxy, chatCompletionsPath, `{"model":"`+model+`","stream":true,"messages":[{"role":"user","content":"hello world"}]}`); v != http.ErrAbortHandler {
			t.Fatalf("panic = %v, want http.ErrAbortHandler", v)
		}
		if got := proxy.savings.TodayCloudSpendMicro(now); got != 1200 {
			t.Fatalf("spend after exact cost + cutoff = %d, want 1200", got)
		}
	})

	t.Run("messages cutoff after message_start keeps prompt tokens and estimates streamed output", func(t *testing.T) {
		t.Parallel()
		streamed := "Here is a partial Claude reply before disconnect."
		chunk := "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"model\":\"" + model + "\",\"usage\":{\"input_tokens\":1000,\"output_tokens\":1}}}\n\n" +
			"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"" + streamed + "\"}}\n\n"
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
		setCatalogModels(proxy, pricedModel(model, "0.000002", "0.00001"))

		if v := postExpectPanic(proxy, messagesPath, `{"model":"`+model+`","stream":true,"max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`); v != http.ErrAbortHandler {
			t.Fatalf("panic = %v, want http.ErrAbortHandler", v)
		}
		var est tokenEstimator
		est.addText(streamed)
		wantMicro := int64(1000*2) + est.total()*10
		if got := proxy.savings.TodayCloudSpendMicro(now); got != wantMicro {
			t.Fatalf("messages partial cutoff spend = %d, want %d", got, wantMicro)
		}
	})

	t.Run("finished stream with token counts and no cost estimates from reported tokens", func(t *testing.T) {
		t.Parallel()
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: {\"id\":\"c1\",\"model\":\""+model+"\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n")
			_, _ = io.WriteString(w, "data: {\"id\":\"c1\",\"model\":\""+model+"\",\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":50}}\n\n")
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
		})
		now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, nil, tr)
		proxy.savings = newSavingsMeterForTest("", func() time.Time { return now })
		setCatalogModels(proxy, pricedModel(model, "0.000002", "0.00001"))

		resp, _ := postChat(t, proxy, `{"model":"`+model+`","stream":true,"messages":[{"role":"user","content":"hi"}]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d", resp.StatusCode)
		}
		wantMicro := int64(100*2 + 50*10)
		if got := proxy.savings.TodayCloudSpendMicro(now); got != wantMicro {
			t.Fatalf("finished token-count spend = %d, want %d", got, wantMicro)
		}
	})
}

// Defect 8: Responses completed event > 1 MiB is scanned (up to 16 MiB) and a
// JSON answer to a stream:true request is read as JSON by content type.
func TestLargeResponsesCompletedLineAndJSONAnswerToStreamRequest(t *testing.T) {
	t.Parallel()

	t.Run("responses.completed event over 1 MiB counts cost", func(t *testing.T) {
		t.Parallel()
		bigOutput := strings.Repeat("a", (2<<20)+123)
		completed := `event: response.completed` + "\n" +
			`data: {"type":"response.completed","response":{"id":"r1","model":"openai/gpt-5","output":[{"type":"message","content":[{"type":"output_text","text":"` + bigOutput + `"}]}],"usage":{"input_tokens":100,"output_tokens":50000,"cost":0.0123}}}` + "\n\n"
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, completed)
		})
		now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, nil, tr)
		proxy.savings = newSavingsMeterForTest("", func() time.Time { return now })

		resp, _ := postJSON(t, proxy, responsesPath, `{"model":"openai/gpt-5","stream":true,"input":"big"}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d", resp.StatusCode)
		}
		if got := proxy.savings.TodayCloudSpendMicro(now); got != 12300 {
			t.Fatalf("spend for >1 MiB response.completed = %d, want 12300", got)
		}
	})

	t.Run("JSON answer to stream:true request is read as JSON and counted", func(t *testing.T) {
		t.Parallel()
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			writeTestJSON(w, http.StatusOK, map[string]any{
				"id":    "c1",
				"model": "openai/gpt-4o",
				"usage": map[string]any{"prompt_tokens": 100, "completion_tokens": 50, "cost": 0.0042},
			})
		})
		now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, nil, tr)
		proxy.savings = newSavingsMeterForTest("", func() time.Time { return now })

		resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","stream":true,"messages":[]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		assertAllRouterBlock(t, body, "trustedrouter", "policy")
		if got := proxy.savings.TodayCloudSpendMicro(now); got != 4200 {
			t.Fatalf("spend for JSON answer to stream:true = %d, want 4200", got)
		}
	})
}

// Defect 9: Estimated cost uses the model named with the final usage (not the
// first model seen), and falls back to the model actually sent to the cloud
// (after -burst-fallback-model or an alias), not the local name.
func TestEstimatedCloudModelUsesFinalUsageModelOrCloudRequestModel(t *testing.T) {
	t.Parallel()

	t.Run("responses stream uses model from final usage event not first event", func(t *testing.T) {
		t.Parallel()
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"model\":\"trustedrouter/auto\",\"usage\":null}}\n\n")
			_, _ = io.WriteString(w, "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"model\":\"openai/gpt-5\",\"usage\":{\"input_tokens\":100,\"output_tokens\":50}}}\n\n")
		})
		now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, nil, tr)
		proxy.savings = newSavingsMeterForTest("", func() time.Time { return now })
		setCatalogModels(proxy,
			pricedModel("trustedrouter/auto", "0.000001", "0.000001"),
			pricedModel("openai/gpt-5", "0.000010", "0.000020"),
		)

		resp, _ := postJSON(t, proxy, responsesPath, `{"model":"trustedrouter/auto","stream":true,"input":"hi"}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d", resp.StatusCode)
		}
		wantMicro := int64(100*10 + 50*20)
		if got := proxy.savings.TodayCloudSpendMicro(now); got != wantMicro {
			t.Fatalf("spend = %d, want %d (openai/gpt-5 price, not trustedrouter/auto)", got, wantMicro)
		}
	})

	t.Run("chat stream uses model from final usage chunk not opening chunk", func(t *testing.T) {
		t.Parallel()
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: {\"id\":\"c1\",\"model\":\"trustedrouter/auto\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}],\"usage\":null}\n\n")
			_, _ = io.WriteString(w, "data: {\"id\":\"c1\",\"model\":\"openai/gpt-5\",\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":50}}\n\n")
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
		})
		now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, nil, tr)
		proxy.savings = newSavingsMeterForTest("", func() time.Time { return now })
		setCatalogModels(proxy,
			pricedModel("trustedrouter/auto", "0.000001", "0.000001"),
			pricedModel("openai/gpt-5", "0.000010", "0.000020"),
		)

		resp, _ := postChat(t, proxy, `{"model":"trustedrouter/auto","stream":true,"messages":[]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d", resp.StatusCode)
		}
		wantMicro := int64(100*10 + 50*20)
		if got := proxy.savings.TodayCloudSpendMicro(now); got != wantMicro {
			t.Fatalf("spend = %d, want %d", got, wantMicro)
		}
	})

	t.Run("answer without model falls back to burst fallback model not local name", func(t *testing.T) {
		t.Parallel()
		local := jsonHandler(http.StatusInternalServerError, `{"error":"down"}`, nil)
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			writeTestJSON(w, http.StatusOK, map[string]any{
				"id":    "c1",
				"usage": map[string]any{"prompt_tokens": 100, "completion_tokens": 50},
			})
		})
		now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
		proxy := newProxyWithHandlers(t, config.Config{
			TRAPIKey:           "tr-key",
			BurstOnError:       true,
			BurstFallbackModel: "openai/gpt-4o-mini",
		}, local, tr)
		proxy.savings = newSavingsMeterForTest("", func() time.Time { return now })
		setCatalogModels(proxy, pricedModel("openai/gpt-4o-mini", "0.000003", "0.000006"))

		resp, body := postChat(t, proxy, `{"model":"llama3.2","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		wantMicro := int64(100*3 + 50*6)
		if got := proxy.savings.TodayCloudSpendMicro(now); got != wantMicro {
			t.Fatalf("spend = %d, want %d (from burst fallback model openai/gpt-4o-mini)", got, wantMicro)
		}
	})

	t.Run("answer without model falls back to alias cloud model not local target", func(t *testing.T) {
		t.Parallel()
		local := jsonHandler(http.StatusInternalServerError, `{"error":"down"}`, nil)
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			writeTestJSON(w, http.StatusOK, map[string]any{
				"id":    "c1",
				"usage": map[string]any{"prompt_tokens": 100, "completion_tokens": 50},
			})
		})
		now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
		proxy := newProxyWithHandlers(t, config.Config{
			TRAPIKey:     "tr-key",
			BurstOnError: true,
			Aliases:      map[string]string{"openai/gpt-4o": "llama3.2"},
		}, local, tr)
		proxy.savings = newSavingsMeterForTest("", func() time.Time { return now })
		setCatalogModels(proxy, pricedModel("openai/gpt-4o", "0.000004", "0.000008"))

		resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		wantMicro := int64(100*4 + 50*8)
		if got := proxy.savings.TodayCloudSpendMicro(now); got != wantMicro {
			t.Fatalf("spend = %d, want %d", got, wantMicro)
		}
	})
}

// Defect 10: GET /v1/models and the dashboard's backup settings must bound
// every cloud catalog request with the catalog timeout instead of hanging.
func TestCatalogRequestsHaveTimeout(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name       string
		method     string
		path       string
		body       string
		wantStatus int
	}{
		{name: "GET /v1/models", method: http.MethodGet, path: modelsPath, wantStatus: http.StatusOK},
		{name: "GET /config/backups", method: http.MethodGet, path: backupConfigPath, wantStatus: http.StatusOK},
		{name: "PUT /config/backups", method: http.MethodPut, path: backupConfigPath, body: `{"backup_models":["openai/gpt-4o"]}`, wantStatus: http.StatusServiceUnavailable},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			var sawDeadline atomic.Bool
			var trHits atomic.Int64
			trTransport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
				trHits.Add(1)
				deadline, ok := r.Context().Deadline()
				if !ok {
					t.Errorf("%s: cloud catalog request has no deadline", tc.name)
					return nil, errors.New("missing deadline")
				}
				if rem := time.Until(deadline); rem <= 0 || rem > catalogTimeout+time.Second {
					t.Errorf("%s: unexpected deadline remaining %v (want <= %v)", tc.name, rem, catalogTimeout)
				}
				sawDeadline.Store(true)
				return nil, context.DeadlineExceeded
			})
			proxy := newProxyWithTransports(t, config.Config{
				TRAPIKey:  "tr-key",
				TRBaseURL: "http://tr.test/v1",
			}, nil, trTransport)

			var (
				resp *http.Response
				body []byte
			)
			if tc.method == http.MethodGet {
				resp, body = get(t, proxy, tc.path, "")
			} else {
				resp, body = putJSON(t, proxy, tc.path, tc.body, "")
			}
			if resp.StatusCode != tc.wantStatus {
				t.Fatalf("status = %d, want %d; body=%s", resp.StatusCode, tc.wantStatus, body)
			}
			if trHits.Load() != 1 || !sawDeadline.Load() {
				t.Fatalf("hits=%d sawDeadline=%v, want 1/true", trHits.Load(), sawDeadline.Load())
			}
			if tc.path == backupConfigPath && tc.method == http.MethodGet {
				var cfg backupConfigResponse
				if err := json.Unmarshal(body, &cfg); err != nil || cfg.CatalogError == "" {
					t.Fatalf("GET /config/backups missing catalog_error on timeout: %s", body)
				}
			}
		})
	}

	t.Run("public catalog fallback on 404 also receives catalog timeout", func(t *testing.T) {
		t.Parallel()
		var catalogSawDeadline atomic.Bool
		trTransport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			return &http.Response{
				StatusCode: http.StatusNotFound,
				Status:     "404 Not Found",
				Header:     http.Header{"Content-Type": {"application/json"}},
				Body:       io.NopCloser(strings.NewReader(`{"error":"not found"}`)),
				Request:    r,
			}, nil
		})
		catalogTransport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			deadline, ok := r.Context().Deadline()
			if !ok || time.Until(deadline) > catalogTimeout+time.Second {
				t.Errorf("catalog fallback request missing valid deadline: ok=%v", ok)
				return nil, errors.New("missing deadline")
			}
			catalogSawDeadline.Store(true)
			return nil, context.DeadlineExceeded
		})
		proxy := newProxyWithTransports(t, config.Config{
			TRAPIKey:     "tr-key",
			TRBaseURL:    "http://tr.test/v1",
			TRCatalogURL: "http://catalog.test/v1",
		}, nil, trTransport)
		proxy.catalog = &http.Client{Transport: catalogTransport}

		resp, _ := get(t, proxy, modelsPath, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d", resp.StatusCode)
		}
		if !catalogSawDeadline.Load() {
			t.Fatal("catalog fallback was not called with a deadline")
		}
	})
}

func TestMessagesErrorOver1MiBRecordsCostAndShortensPlainText(t *testing.T) {
	t.Parallel()

	pad := strings.Repeat("a", maxLocalErrorBodyBytes+4096)

	t.Run("large JSON error counts trailing cost", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name        string
			upstream    string
			wantShorten bool
		}{
			{
				name:        "OpenAI JSON error rewritten to short Anthropic shape",
				upstream:    `{"error":{"message":"bad request"},"pad":"` + pad + `","usage":{"cost_microdollars":420}}`,
				wantShorten: true,
			},
			{
				name:     "Anthropic JSON error kept intact",
				upstream: `{"type":"error","error":{"type":"invalid_request_error","message":"bad request"},"pad":"` + pad + `","usage":{"cost_microdollars":420}}`,
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					w.Header().Set("Content-Type", "application/json")
					w.WriteHeader(http.StatusBadRequest)
					_, _ = io.WriteString(w, tc.upstream)
				})
				now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
				p := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, nil, tr)
				p.savings = newSavingsMeterForTest("", func() time.Time { return now })

				resp, body := postJSON(t, p, messagesPath, `{"model":"claude-sonnet-5.6","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`, "")
				if resp.StatusCode != http.StatusBadRequest {
					t.Fatalf("status = %d, want 400", resp.StatusCode)
				}
				if got := p.savings.TodayCloudSpendMicro(now); got != 420 {
					t.Fatalf("cloud spend = %d, want 420", got)
				}
				errType, errMsg := decodeAnthropicError(t, body)
				if errType != "invalid_request_error" || errMsg != "bad request" {
					t.Fatalf("error = (%q, %q), want (invalid_request_error, bad request)", errType, errMsg)
				}
				if tc.wantShorten && len(body) >= maxLocalErrorBodyBytes {
					t.Fatalf("client body len = %d, want shortened Anthropic error", len(body))
				}
			})
		}
	})

	t.Run("large plain-text error is still shortened for the client", func(t *testing.T) {
		t.Parallel()
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/plain")
			w.WriteHeader(http.StatusInternalServerError)
			_, _ = io.WriteString(w, pad)
		})
		p := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, nil, tr)

		resp, body := postJSON(t, p, messagesPath, `{"model":"claude-sonnet-5.6","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`, "")
		if resp.StatusCode != http.StatusInternalServerError {
			t.Fatalf("status = %d, want 500", resp.StatusCode)
		}
		errType, errMsg := decodeAnthropicError(t, body)
		if errType != "api_error" || len(errMsg) != maxPlainErrorTextBytes {
			t.Fatalf("error = (%q, len=%d), want (api_error, len=%d)", errType, len(errMsg), maxPlainErrorTextBytes)
		}
	})
}

func TestPricingStripsRoutingSuffixWithExactMatchFirst(t *testing.T) {
	t.Parallel()

	tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		writeTestJSON(w, http.StatusOK, map[string]any{
			"id":    "c1",
			"model": "vendor/m:nitro",
			"choices": []any{
				map[string]any{"message": map[string]any{"role": "assistant", "content": "ok"}},
			},
			"usage": map[string]any{"prompt_tokens": 1000, "completion_tokens": 500},
		})
	})

	t.Run("falls back to base model price when suffix is absent from catalog", func(t *testing.T) {
		t.Parallel()
		now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
		p := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, nil, tr)
		p.savings = newSavingsMeterForTest("", func() time.Time { return now })
		setCatalogModels(p, pricedModel("vendor/m", "0.000001", "0.000002"))

		resp, body := postChat(t, p, `{"model":"vendor/m:nitro","messages":[{"role":"user","content":"hi"}]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status=%d body=%s", resp.StatusCode, body)
		}
		// 1000*1 + 500*2 = 2000 microdollars.
		if got := p.savings.TodayCloudSpendMicro(now); got != 2000 {
			t.Fatalf("cloud spend = %d, want 2000", got)
		}
	})

	t.Run("prefers exact suffixed model price over base model", func(t *testing.T) {
		t.Parallel()
		now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
		p := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, nil, tr)
		p.savings = newSavingsMeterForTest("", func() time.Time { return now })
		setCatalogModels(p,
			pricedModel("vendor/m", "0.000001", "0.000002"),
			pricedModel("vendor/m:nitro", "0.000003", "0.000004"),
		)

		resp, body := postChat(t, p, `{"model":"vendor/m:nitro","messages":[{"role":"user","content":"hi"}]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status=%d body=%s", resp.StatusCode, body)
		}
		// 1000*3 + 500*4 = 5000 microdollars.
		if got := p.savings.TodayCloudSpendMicro(now); got != 5000 {
			t.Fatalf("cloud spend = %d, want 5000", got)
		}
	})
}
