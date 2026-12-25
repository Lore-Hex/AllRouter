package proxy

import (
	"bytes"
	"encoding/json"
	"io"
	"log"
	"net/http"
	"path/filepath"
	"strings"
	"testing"

	"github.com/Lore-Hex/AllRouter/internal/config"
)

// With the day's budget spent, the client gets what the local server said, not
// "come back at midnight": the local server may be free again in a second.
func TestSpentLimitKeepsTheLocalAnswer(t *testing.T) {
	for _, tc := range []struct {
		name       string
		busy       bool
		status     int
		answer     string
		wantStatus int
		wantRetry  string
		wantText   string
	}{
		{"prompt too long", false, 400, `{"error":{"message":"the request exceeds the available context size"}}`, 400, "", "prompt is too long"},
		{"all slots taken", true, 200, `{}`, 429, "1", "full"},
		{"local error", false, 500, `{"error":{"message":"model requires more system memory"}}`, 500, "", "more system memory"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cloud := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method == http.MethodPost {
					t.Error("the cloud was asked although the limit is reached")
				}
			})
			p := newProxyWithHandlers(t, config.Config{
				BurstOnError: true, MaxCloudSpendMicro: 5_000_000, LocalMaxConcurrency: 1,
				Aliases: map[string]string{"anthropic/claude-*": "qwen3"},
			}, allEndpoints{jsonHandler(tc.status, tc.answer, nil)}, cloud)
			p.savings.RecordCloudUsage(tokenUsage{Charged: true, ChargedMicro: 5_000_000}, priceQuote{})
			if tc.busy {
				p.pool.backends[0].inFlight = 1
			}
			resp, body := postJSON(t, p, messagesPath, `{"model":"anthropic/claude-sonnet-5.6","max_tokens":100,"messages":[{"role":"user","content":"hi"}]}`, "")
			if resp.StatusCode != tc.wantStatus || resp.Header.Get("Retry-After") != tc.wantRetry || !strings.Contains(string(body), tc.wantText) {
				t.Errorf("status=%d retry-after=%q body=%s", resp.StatusCode, resp.Header.Get("Retry-After"), body)
			}
			if got := p.stats.cloudBlockedBudget.Value(); got != 1 {
				t.Errorf("refusals counted = %d, want 1", got)
			}
		})
	}
}

// Two copies started from different terminals keep one daily limit.
func TestCopiesShareTheDailyLimit(t *testing.T) {
	cfg := config.Config{MaxCloudSpendMicro: 1_000_000, StateFile: filepath.Join(t.TempDir(), "state.json")}
	calls := 0
	cloud := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			calls++
		}
		writeTestJSON(w, 200, map[string]any{"usage": map[string]any{"prompt_tokens": 1, "completion_tokens": 1, "total_cost_microdollars": 600_000}})
	})
	first, second := newProxyWithHandlers(t, cfg, nil, cloud), newProxyWithHandlers(t, cfg, nil, cloud)
	const ask = `{"model":"openai/gpt-5.5","messages":[]}`
	postChat(t, first, ask, "")
	postChat(t, first, ask, "")
	if resp, _ := postChat(t, first, ask, ""); resp.StatusCode != http.StatusTooManyRequests {
		t.Errorf("first copy: status %d after spending $1.20 of $1", resp.StatusCode)
	}
	if resp, _ := postChat(t, second, ask, ""); resp.StatusCode != http.StatusTooManyRequests {
		t.Errorf("second copy: status %d, it does not see what the first one spent", resp.StatusCode)
	}
	if calls != 2 {
		t.Errorf("cloud calls = %d, want 2", calls)
	}
}

// We ask every stream for its token counts. A client that did not ask must not
// see the extra event, whose empty choices list breaks some of them.
func TestLocalStreamHidesUsageNobodyAskedFor(t *testing.T) {
	const usage = `data: {"object":"chat.completion.chunk","model":"m","choices":[],"usage":{"prompt_tokens":100,"completion_tokens":10}}` + "\n\n"
	local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			StreamOptions struct {
				IncludeUsage bool `json:"include_usage"`
			} `json:"stream_options"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, `data: {"object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}]}`+"\n\n")
		if req.StreamOptions.IncludeUsage {
			_, _ = io.WriteString(w, usage)
		}
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	})
	for options, want := range map[string]bool{
		``: false,
		`,"stream_options":{"include_usage":false}`: false,
		`,"stream_options":{"include_usage":true}`:  true,
	} {
		p := newProxyWithHandlers(t, config.Config{}, local, nil)
		_, body := postChat(t, p, `{"model":"qwen3","stream":true,"messages":[]`+options+`}`, "")
		if got := strings.Contains(string(body), `"choices":[]`); got != want {
			t.Errorf("options %q: usage event passed on = %v, want %v:\n%s", options, got, want, body)
		}
		p.pricer.wait()
		if got := p.savings.Snapshot(0)["local_tokens_prompt"]; got != int64(100) {
			t.Errorf("options %q: counted %v prompt tokens, want 100", options, got)
		}
	}
}

// vLLM names models like the cloud does. One the cloud does not list is a local
// name, so the fallback model stands in for it.
func TestLocalNameWithASlashIsNotACloudName(t *testing.T) {
	const name = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
	for _, tc := range []struct {
		fallback   string
		wantStatus int
		wantModels []string
	}{
		{"", 503, nil},
		{"z-ai/glm-5.4", 200, []string{"z-ai/glm-5.4"}},
	} {
		var asked []string
		cloud := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var req struct{ Model string }
			_ = json.NewDecoder(r.Body).Decode(&req)
			asked = append(asked, req.Model)
			writeTestJSON(w, 200, map[string]any{"id": "cloud"})
		})
		p := newProxyWithHandlers(t, config.Config{BurstOnError: true, BurstFallbackModel: tc.fallback},
			jsonHandler(503, `{"error":{"message":"busy"}}`, nil), cloud)
		setCatalogModels(p, pricedModel("z-ai/glm-5.4", "0.000001", "0.000001"))
		resp, body := postChat(t, p, `{"model":"`+name+`","messages":[]}`, "")
		if resp.StatusCode != tc.wantStatus || strings.Join(asked, ",") != strings.Join(tc.wantModels, ",") {
			t.Errorf("fallback %q: status %d, cloud was asked for %v, body %s", tc.fallback, resp.StatusCode, asked, body)
		}
	}
}

// A wrong address for prices leaves costs at zero, which a limit cannot stop.
func TestLogSaysWhenACostIsUnknown(t *testing.T) {
	var logs bytes.Buffer
	before := log.Writer()
	log.SetOutput(&logs)
	t.Cleanup(func() { log.SetOutput(before) })
	for _, tc := range []struct {
		limit  int64
		record savingsRecord
		want   bool
	}{{1, savingsRecord{}, true}, {0, savingsRecord{}, false}, {1, savingsRecord{Priced: true}, false}} {
		logs.Reset()
		s := &Server{cfg: config.Config{MaxCloudSpendMicro: tc.limit}}
		s.logCloudCompletion("model", "vendor/m", usageCapture{}, tc.record)
		if got := strings.Contains(logs.String(), "cost unknown, so it does not count toward -max-cloud-spend"); got != tc.want {
			t.Errorf("limit %d, %+v: %q", tc.limit, tc.record, logs.String())
		}
	}
}
