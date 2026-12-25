package proxy

import (
	"bufio"
	"bytes"
	"compress/gzip"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/Lore-Hex/AllRouter/internal/config"
	"github.com/Lore-Hex/AllRouter/internal/policy"
	"github.com/Lore-Hex/AllRouter/internal/upstream"
)

func TestChatDirectiveMatrix(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name       string
		body       string
		wantRoute  string
		wantReason string
		wantLocal  bool
		wantTR     bool
		wantBody   string
		verbatim   bool
	}{
		{
			name:       "provider only local",
			body:       `{"model":"llama3","provider":{"only":["local"]},"messages":[]}`,
			wantRoute:  "local",
			wantReason: "forced",
			wantLocal:  true,
			wantBody:   `{"model":"llama3","messages":[]}`,
		},
		{
			name:       "provider only all local",
			body:       `{"model":"llama3","provider":{"only":["local","local"]},"messages":[]}`,
			wantRoute:  "local",
			wantReason: "forced",
			wantLocal:  true,
			wantBody:   `{"model":"llama3","messages":[]}`,
		},
		{
			name:       "provider order local is preference",
			body:       `{"model":"llama3","provider":{"order":["local"]},"messages":[]}`,
			wantRoute:  "local",
			wantReason: "policy",
			wantLocal:  true,
			wantBody:   `{"model":"llama3","messages":[]}`,
		},
		{
			name:       "provider order external",
			body:       `{"model":"trustedrouter/auto","provider":{"order":["anthropic"]},"messages":[]}`,
			wantRoute:  "trustedrouter",
			wantReason: "forced",
			wantTR:     true,
			verbatim:   true,
		},
		{
			name:       "local model prefix",
			body:       `{"model":"local/llama3","provider":{"order":["local"]},"messages":[]}`,
			wantRoute:  "local",
			wantReason: "forced",
			wantLocal:  true,
			wantBody:   `{"model":"llama3","messages":[]}`,
		},
		{
			name:       "default local first",
			body:       `{"model":"llama3","messages":[]}`,
			wantRoute:  "local",
			wantReason: "policy",
			wantLocal:  true,
			verbatim:   true,
		},
		{
			name:       "default local strips provider shaping args",
			body:       `{"model":"llama3","provider":{"sort":"price"},"messages":[]}`,
			wantRoute:  "local",
			wantReason: "policy",
			wantLocal:  true,
			wantBody:   `{"model":"llama3","messages":[]}`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			var localBody, trBody []byte
			var bodyMu sync.Mutex
			var localCalls, trCalls atomic.Int64

			local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != "/v1/chat/completions" {
					t.Errorf("local path = %s", r.URL.Path)
				}
				localCalls.Add(1)
				body, _ := io.ReadAll(r.Body)
				bodyMu.Lock()
				localBody = body
				bodyMu.Unlock()
				writeTestJSON(w, http.StatusOK, map[string]any{"id": "local"})
			})
			tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != "/v1/chat/completions" {
					t.Errorf("tr path = %s", r.URL.Path)
				}
				if got := r.Header.Get("Authorization"); got != "Bearer tr-key" {
					t.Errorf("tr auth = %q", got)
				}
				trCalls.Add(1)
				body, _ := io.ReadAll(r.Body)
				bodyMu.Lock()
				trBody = body
				bodyMu.Unlock()
				writeTestJSON(w, http.StatusOK, map[string]any{"id": "tr"})
			})
			proxy := newProxyWithHandlers(t, config.Config{
				TRAPIKey:     "tr-key",
				BurstOnError: true,
			}, local, tr)

			resp, body := postChat(t, proxy, tt.body, "")
			if resp.Header.Get("X-AllRouter-Route") != tt.wantRoute || resp.Header.Get("X-AllRouter-Reason") != tt.wantReason {
				t.Fatalf("route headers = %s/%s", resp.Header.Get("X-AllRouter-Route"), resp.Header.Get("X-AllRouter-Reason"))
			}
			assertAllRouterBlock(t, body, tt.wantRoute, tt.wantReason)

			if tt.wantLocal && localCalls.Load() != 1 {
				t.Fatalf("local calls = %d, want 1", localCalls.Load())
			}
			if !tt.wantLocal && localCalls.Load() != 0 {
				t.Fatalf("local calls = %d, want 0", localCalls.Load())
			}
			if tt.wantTR && trCalls.Load() != 1 {
				t.Fatalf("tr calls = %d, want 1", trCalls.Load())
			}
			if !tt.wantTR && trCalls.Load() != 0 {
				t.Fatalf("tr calls = %d, want 0", trCalls.Load())
			}

			bodyMu.Lock()
			gotBody := append([]byte(nil), localBody...)
			if tt.wantTR {
				gotBody = append([]byte(nil), trBody...)
			}
			bodyMu.Unlock()
			wantBody := []byte(tt.wantBody)
			if tt.verbatim {
				wantBody = []byte(tt.body)
				if !bytes.Equal(gotBody, wantBody) {
					t.Fatalf("forwarded body = %s, want verbatim %s", gotBody, wantBody)
				}
			} else {
				assertJSONEqual(t, gotBody, wantBody)
			}
		})
	}
}

func TestEmbeddingsDirectiveMatrix(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name       string
		body       string
		wantRoute  string
		wantReason string
		wantLocal  bool
		wantTR     bool
		wantBody   string
		verbatim   bool
	}{
		{
			name:       "provider only local",
			body:       `{"model":"nomic-embed","provider":{"only":["local"]},"input":"hello"}`,
			wantRoute:  "local",
			wantReason: "forced",
			wantLocal:  true,
			wantBody:   `{"model":"nomic-embed","input":"hello"}`,
		},
		{
			name:       "local model prefix",
			body:       `{"model":"local/nomic-embed","input":"hello"}`,
			wantRoute:  "local",
			wantReason: "forced",
			wantLocal:  true,
			wantBody:   `{"model":"nomic-embed","input":"hello"}`,
		},
		{
			name:       "provider order external",
			body:       `{"model":"trustedrouter/auto","provider":{"order":["openai"]},"input":"hello"}`,
			wantRoute:  "trustedrouter",
			wantReason: "forced",
			wantTR:     true,
			verbatim:   true,
		},
		{
			name:       "default local first",
			body:       `{"model":"nomic-embed","input":"hello"}`,
			wantRoute:  "local",
			wantReason: "policy",
			wantLocal:  true,
			verbatim:   true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			var localBody, trBody []byte
			var bodyMu sync.Mutex
			var localCalls, trCalls atomic.Int64

			local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != "/v1/embeddings" {
					t.Errorf("local path = %s", r.URL.Path)
				}
				localCalls.Add(1)
				body, _ := io.ReadAll(r.Body)
				bodyMu.Lock()
				localBody = body
				bodyMu.Unlock()
				writeTestJSON(w, http.StatusOK, map[string]any{"object": "list", "data": []any{}})
			})
			tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == modelsPath {
					http.Error(w, "", http.StatusServiceUnavailable)
					return
				}
				if r.URL.Path != "/v1/embeddings" {
					t.Errorf("tr path = %s", r.URL.Path)
				}
				if got := r.Header.Get("Authorization"); got != "Bearer tr-key" {
					t.Errorf("tr auth = %q", got)
				}
				trCalls.Add(1)
				body, _ := io.ReadAll(r.Body)
				bodyMu.Lock()
				trBody = body
				bodyMu.Unlock()
				writeTestJSON(w, http.StatusOK, map[string]any{"object": "list", "data": []any{}})
			})
			proxy := newProxyWithHandlers(t, config.Config{
				TRAPIKey:     "tr-key",
				BurstOnError: true,
			}, local, tr)

			resp, body := postJSON(t, proxy, embeddingsPath, tt.body, "")
			if resp.Header.Get("X-AllRouter-Route") != tt.wantRoute || resp.Header.Get("X-AllRouter-Reason") != tt.wantReason {
				t.Fatalf("route headers = %s/%s", resp.Header.Get("X-AllRouter-Route"), resp.Header.Get("X-AllRouter-Reason"))
			}
			assertAllRouterBlock(t, body, tt.wantRoute, tt.wantReason)

			if tt.wantLocal && localCalls.Load() != 1 {
				t.Fatalf("local calls = %d, want 1", localCalls.Load())
			}
			if !tt.wantLocal && localCalls.Load() != 0 {
				t.Fatalf("local calls = %d, want 0", localCalls.Load())
			}
			if tt.wantTR && trCalls.Load() != 1 {
				t.Fatalf("tr calls = %d, want 1", trCalls.Load())
			}
			if !tt.wantTR && trCalls.Load() != 0 {
				t.Fatalf("tr calls = %d, want 0", trCalls.Load())
			}

			bodyMu.Lock()
			gotBody := append([]byte(nil), localBody...)
			if tt.wantTR {
				gotBody = append([]byte(nil), trBody...)
			}
			bodyMu.Unlock()
			wantBody := []byte(tt.wantBody)
			if tt.verbatim {
				wantBody = []byte(tt.body)
				if !bytes.Equal(gotBody, wantBody) {
					t.Fatalf("forwarded body = %s, want verbatim %s", gotBody, wantBody)
				}
			} else {
				assertJSONEqual(t, gotBody, wantBody)
			}
		})
	}
}

func TestTrustedRouterOnlyDirectiveMatrix(t *testing.T) {
	t.Parallel()

	endpoints := map[string]string{
		responsesPath: `{"model":"openai/gpt-4.1-mini","input":"hello"}`,
	}
	for endpoint, defaultBody := range endpoints {
		t.Run(endpoint+" default trustedrouter", func(t *testing.T) {
			t.Parallel()
			seenBody := make(chan []byte, 1)
			var calls atomic.Int64
			tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == modelsPath {
					http.Error(w, "", http.StatusServiceUnavailable)
					return
				}
				if r.URL.Path != endpoint {
					t.Fatalf("tr path = %s, want %s", r.URL.Path, endpoint)
				}
				calls.Add(1)
				gotBody, _ := io.ReadAll(r.Body)
				seenBody <- gotBody
				writeTestJSON(w, http.StatusOK, map[string]any{"id": "tr"})
			})
			proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, nil, tr)

			resp, body := postJSON(t, proxy, endpoint, defaultBody, "")
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("status = %d body=%s", resp.StatusCode, body)
			}
			if resp.Header.Get("X-AllRouter-Route") != "trustedrouter" || resp.Header.Get("X-AllRouter-Reason") != "policy" {
				t.Fatalf("route headers = %s/%s", resp.Header.Get("X-AllRouter-Route"), resp.Header.Get("X-AllRouter-Reason"))
			}
			assertAllRouterBlock(t, body, "trustedrouter", "policy")
			if calls.Load() != 1 {
				t.Fatalf("tr calls = %d, want 1", calls.Load())
			}
			gotBody := <-seenBody
			if !bytes.Equal(gotBody, []byte(defaultBody)) {
				t.Fatalf("tr body = %s, want verbatim %s", gotBody, defaultBody)
			}
		})

		t.Run(endpoint+" provider external forced", func(t *testing.T) {
			t.Parallel()
			tr, trCalls := fakeTR(t)
			proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, nil, tr)

			resp, body := postJSON(t, proxy, endpoint, `{"model":"x","provider":{"order":["anthropic"]},"messages":[]}`, "")
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("status = %d body=%s", resp.StatusCode, body)
			}
			if resp.Header.Get("X-AllRouter-Route") != "trustedrouter" || resp.Header.Get("X-AllRouter-Reason") != "forced" {
				t.Fatalf("route headers = %s/%s", resp.Header.Get("X-AllRouter-Route"), resp.Header.Get("X-AllRouter-Reason"))
			}
			if trCalls.Load() != 1 {
				t.Fatalf("tr calls = %d, want 1", trCalls.Load())
			}
		})

		for _, body := range []string{
			`{"model":"x","provider":{"only":["local"]},"messages":[]}`,
			`{"model":"local/x","messages":[]}`,
		} {
			t.Run(endpoint+" pinned to local never reaches the cloud "+body, func(t *testing.T) {
				t.Parallel()
				tr, trCalls := fakeTR(t)
				proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, nil, tr)

				resp, got := postJSON(t, proxy, endpoint, body, "")
				if resp.StatusCode != http.StatusBadGateway || resp.Header.Get("X-AllRouter-Route") != "local" {
					t.Fatalf("status = %d route = %s body=%s", resp.StatusCode, route(resp), got)
				}
				if trCalls.Load() != 0 {
					t.Fatalf("tr calls = %d, want 0", trCalls.Load())
				}
			})
		}
	}
}

func TestMessagesLocalTranslationAndCloudPassthrough(t *testing.T) {
	t.Run("unaliased Claude id stays raw TrustedRouter passthrough", func(t *testing.T) {
		t.Parallel()
		raw := `{"model":"anthropic/claude-haiku-4.5","max_tokens":16,"messages":[{"role":"user","content":"ping"}]}`
		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			t.Fatal("local should not be called for an unmapped Claude cloud id")
		})
		seenBody := make(chan []byte, 1)
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/v1/models" {
				writeTestJSON(w, http.StatusNotFound, map[string]any{"error": map[string]any{"message": "not found"}})
				return
			}
			if r.URL.Path != "/v1/messages" {
				t.Fatalf("tr path = %s", r.URL.Path)
			}
			body, _ := io.ReadAll(r.Body)
			seenBody <- body
			writeTestJSON(w, http.StatusOK, map[string]any{
				"id":            "msg_tr",
				"type":          "message",
				"role":          "assistant",
				"model":         "anthropic/claude-haiku-4.5",
				"content":       []map[string]string{{"type": "text", "text": "cloud"}},
				"stop_reason":   "end_turn",
				"stop_sequence": nil,
				"usage":         map[string]int{"input_tokens": 1, "output_tokens": 1},
			})
		})
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", BurstOnError: true}, local, tr)

		resp, body := postJSON(t, proxy, messagesPath, raw, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		if resp.Header.Get("X-AllRouter-Route") != "trustedrouter" || resp.Header.Get("X-AllRouter-Reason") != "policy" {
			t.Fatalf("route headers = %s/%s", resp.Header.Get("X-AllRouter-Route"), resp.Header.Get("X-AllRouter-Reason"))
		}
		if got := <-seenBody; !bytes.Equal(got, []byte(raw)) {
			t.Fatalf("trustedrouter body = %s, want byte-identical %s", got, raw)
		}
	})

	t.Run("inline system message is sent unchanged to TrustedRouter", func(t *testing.T) {
		t.Parallel()
		seenBody := make(chan []byte, 1)
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/v1/models" {
				writeTestJSON(w, http.StatusNotFound, map[string]any{"error": map[string]any{"message": "not found"}})
				return
			}
			body, _ := io.ReadAll(r.Body)
			seenBody <- body
			writeTestJSON(w, http.StatusOK, map[string]any{
				"id":            "msg_tr",
				"type":          "message",
				"role":          "assistant",
				"model":         "anthropic/claude-sonnet-5",
				"content":       []map[string]string{{"type": "text", "text": "cloud"}},
				"stop_reason":   "end_turn",
				"stop_sequence": nil,
				"usage":         map[string]int{"input_tokens": 1, "output_tokens": 1},
			})
		})
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, nil, tr)

		raw := `{
			"model":"anthropic/claude-sonnet-5",
			"max_tokens":16,
			"messages":[
				{"role":"system","content":"desktop instructions"},
				{"role":"user","content":"ping"}
			]
		}`
		resp, body := postJSON(t, proxy, messagesPath, raw, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		if got := <-seenBody; !bytes.Equal(got, []byte(raw)) {
			t.Fatalf("trustedrouter body = %s, want byte-identical %s", got, raw)
		}
	})

	t.Run("alias translates request and response on local leg", func(t *testing.T) {
		t.Parallel()
		seenBody := make(chan []byte, 1)
		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/v1/chat/completions" {
				t.Fatalf("local path = %s", r.URL.Path)
			}
			body, _ := io.ReadAll(r.Body)
			seenBody <- body
			writeTestJSON(w, http.StatusOK, map[string]any{
				"model": "llama3",
				"choices": []map[string]any{{
					"message":       map[string]any{"content": "pong"},
					"finish_reason": "stop",
				}},
				"usage": map[string]int{"prompt_tokens": 7, "completion_tokens": 2},
			})
		})
		proxy := newProxyWithHandlers(t, config.Config{
			Aliases:      map[string]string{"anthropic/claude-haiku-4.5": "llama3"},
			BurstOnError: true,
		}, local, nil)

		resp, body := postJSON(t, proxy, messagesPath, `{"model":"anthropic/claude-haiku-4.5","max_tokens":16,"messages":[{"role":"user","content":"ping"}]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		if resp.Header.Get("X-AllRouter-Route") != "local" || resp.Header.Get("X-AllRouter-Reason") != "policy" {
			t.Fatalf("route headers = %s/%s", resp.Header.Get("X-AllRouter-Route"), resp.Header.Get("X-AllRouter-Reason"))
		}
		assertJSONEqual(t, <-seenBody, []byte(`{"model":"llama3","messages":[{"role":"user","content":"ping"}],"max_tokens":16,"stream":false}`))
		assertAnthropicMessageText(t, body, "anthropic/claude-haiku-4.5", "pong", 7, 2)
	})

	t.Run("local prefix translates to bare local model", func(t *testing.T) {
		t.Parallel()
		seenBody := make(chan []byte, 1)
		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			body, _ := io.ReadAll(r.Body)
			seenBody <- body
			writeTestJSON(w, http.StatusOK, map[string]any{
				"choices": []map[string]any{{
					"message":       map[string]any{"content": "local"},
					"finish_reason": "stop",
				}},
			})
		})
		proxy := newProxyWithHandlers(t, config.Config{BurstOnError: true}, local, nil)

		resp, body := postJSON(t, proxy, messagesPath, `{"model":"local/llama3","max_tokens":16,"messages":[{"role":"user","content":"ping"}]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		assertJSONEqual(t, <-seenBody, []byte(`{"model":"llama3","messages":[{"role":"user","content":"ping"}],"max_tokens":16,"stream":false}`))
		assertAnthropicMessageText(t, body, "local/llama3", "local", 0, 0)
	})
}

func TestMessagesLocalStreamingTranslation(t *testing.T) {
	t.Parallel()

	seenBody := make(chan []byte, 1)
	local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		seenBody <- body
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\n"))
		_, _ = w.Write([]byte("data: {\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":1}}\n\n"))
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
	})
	proxy := newProxyWithHandlers(t, config.Config{
		Aliases:      map[string]string{"anthropic/claude-haiku-4.5": "llama3"},
		BurstOnError: true,
	}, local, nil)

	resp, body := postJSON(t, proxy, messagesPath, `{"model":"anthropic/claude-haiku-4.5","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"ping"}]}`, "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d body=%s", resp.StatusCode, body)
	}
	if got := resp.Header.Get("Content-Type"); !strings.Contains(got, "text/event-stream") {
		t.Fatalf("Content-Type = %q", got)
	}
	assertTopLevelBool(t, <-seenBody, "stream_options", "include_usage", true)
	stream := string(body)
	for _, want := range []string{"event: message_start", `"type":"text_delta","text":"hi"`, `"stop_reason":"end_turn"`, `"output_tokens":1`, "event: message_stop"} {
		if !strings.Contains(stream, want) {
			t.Fatalf("stream missing %q:\n%s", want, stream)
		}
	}
}

func TestMessagesBurstOnFullSendsRawAnthropicBody(t *testing.T) {
	enteredLocal := make(chan struct{})
	releaseLocal := make(chan struct{})
	var enterOnce sync.Once
	var releaseOnce sync.Once
	release := func() {
		releaseOnce.Do(func() { close(releaseLocal) })
	}
	defer release()

	local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		enterOnce.Do(func() { close(enteredLocal) })
		<-releaseLocal
		writeTestJSON(w, http.StatusOK, map[string]any{
			"choices": []map[string]any{{
				"message":       map[string]any{"content": "local"},
				"finish_reason": "stop",
			}},
		})
	})
	seenTR := make(chan []byte, 1)
	tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		seenTR <- body
		writeTestJSON(w, http.StatusOK, map[string]any{"id": "tr"})
	})
	proxy := newProxyWithHandlers(t, config.Config{
		TRAPIKey:            "tr-key",
		LocalMaxConcurrency: 1,
		BurstOnError:        true,
		Aliases:             map[string]string{"anthropic/claude-haiku-4.5": "llama3"},
	}, local, tr)

	raw := `{"model":"anthropic/claude-haiku-4.5","max_tokens":16,"messages":[{"role":"user","content":"ping"}]}`
	firstDone := make(chan struct{})
	go func() {
		defer close(firstDone)
		_, _ = postJSON(t, proxy, messagesPath, raw, "")
	}()
	<-enteredLocal

	resp, body := postJSON(t, proxy, messagesPath, raw, "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("burst status = %d body=%s", resp.StatusCode, body)
	}
	if resp.Header.Get("X-AllRouter-Route") != "trustedrouter" || resp.Header.Get("X-AllRouter-Reason") != "burst-full" {
		t.Fatalf("route headers = %s/%s", resp.Header.Get("X-AllRouter-Route"), resp.Header.Get("X-AllRouter-Reason"))
	}
	if got := <-seenTR; !bytes.Equal(got, []byte(raw)) {
		t.Fatalf("trustedrouter burst body = %s, want %s", got, raw)
	}
	release()
	<-firstDone
}

func TestFailClosedMissingPinnedUpstreams(t *testing.T) {
	t.Run("local pin without local never reaches trustedrouter", func(t *testing.T) {
		tr, trCalls := fakeTR(t)
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, nil, tr)

		resp, body := postChat(t, proxy, `{"model":"local/llama3","messages":[]}`, "")
		if resp.StatusCode != http.StatusBadGateway {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		if resp.Header.Get("X-AllRouter-Route") != "local" || resp.Header.Get("X-AllRouter-Reason") != "policy" {
			t.Fatalf("route headers = %s/%s", resp.Header.Get("X-AllRouter-Route"), resp.Header.Get("X-AllRouter-Reason"))
		}
		if !bytes.Contains(body, []byte("local upstream is not configured; request is pinned to local")) {
			t.Fatalf("body = %s", body)
		}
		if trCalls.Load() != 0 {
			t.Fatalf("tr calls = %d, want 0", trCalls.Load())
		}
	})

	for _, directive := range []string{
		`{"only":["anthropic"]}`,
		`{"order":["openai"]}`,
	} {
		t.Run("non-local provider without trustedrouter "+directive, func(t *testing.T) {
			local, localCalls := fakeLocal(t)
			proxy := newProxyWithHandlers(t, config.Config{BurstOnError: true}, local, nil)

			resp, body := postChat(t, proxy, `{"model":"llama3","provider":`+directive+`,"messages":[]}`, "")
			if resp.StatusCode != http.StatusBadGateway {
				t.Fatalf("status = %d body=%s", resp.StatusCode, body)
			}
			if resp.Header.Get("X-AllRouter-Route") != "trustedrouter" || resp.Header.Get("X-AllRouter-Reason") != "policy" {
				t.Fatalf("route headers = %s/%s", resp.Header.Get("X-AllRouter-Route"), resp.Header.Get("X-AllRouter-Reason"))
			}
			if !bytes.Contains(body, []byte("TrustedRouter is not configured; request requires providers")) {
				t.Fatalf("body = %s", body)
			}
			if localCalls.Load() != 0 {
				t.Fatalf("local calls = %d, want 0", localCalls.Load())
			}
		})
	}
}

func TestForwardedHeadersSanitizedEndToEnd(t *testing.T) {
	headers := http.Header{
		"Authorization":             {"Bearer inbound"},
		"Cookie":                    {"session=secret"},
		"Origin":                    {"https://app.example"},
		"Referer":                   {"https://app.example/chat"},
		"Sec-Fetch-Dest":            {"empty"},
		"Sec-Fetch-Mode":            {"cors"},
		"Sec-Fetch-Site":            {"cross-site"},
		"X-Api-Key":                 {"secret"},
		"X-TrustedRouter-Workspace": {"smuggled"},
	}

	t.Run("local", func(t *testing.T) {
		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			for _, key := range []string{"Authorization", "Cookie", "Origin", "Referer", "Sec-Fetch-Dest", "Sec-Fetch-Mode", "Sec-Fetch-Site", "X-Api-Key", "X-TrustedRouter-Workspace"} {
				if got := r.Header.Get(key); got != "" {
					t.Errorf("%s reached local: %q", key, got)
				}
			}
			writeTestJSON(w, http.StatusOK, map[string]any{"id": "local"})
		})
		proxy := newProxyWithHandlers(t, config.Config{Token: "inbound", BurstOnError: true}, local, nil)
		resp, body := postChatWithHeaders(t, proxy, `{"model":"llama3","messages":[]}`, headers)
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
	})

	t.Run("trustedrouter", func(t *testing.T) {
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if got := r.Header.Get("Authorization"); got != "Bearer tr-key" {
				t.Errorf("Authorization = %q, want SDK bearer", got)
			}
			for _, key := range []string{"Cookie", "Origin", "Referer", "Sec-Fetch-Dest", "Sec-Fetch-Mode", "Sec-Fetch-Site", "X-Api-Key", "X-TrustedRouter-Workspace"} {
				if got := r.Header.Get(key); got != "" {
					t.Errorf("%s reached trustedrouter: %q", key, got)
				}
			}
			writeTestJSON(w, http.StatusOK, map[string]any{"id": "tr"})
		})
		proxy := newProxyWithHandlers(t, config.Config{Token: "inbound", TRAPIKey: "tr-key", BurstOnError: true}, nil, tr)
		resp, body := postChatWithHeaders(t, proxy, `{"model":"trustedrouter/auto","provider":{"order":["anthropic"]},"messages":[]}`, headers)
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
	})
}

func TestDynamicHopByHopResponseHeadersDropped(t *testing.T) {
	local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Connection", "X-Secret")
		w.Header().Set("X-Secret", "do-not-forward")
		writeTestJSON(w, http.StatusOK, map[string]any{"id": "local"})
	})
	proxy := newProxyWithHandlers(t, config.Config{BurstOnError: true}, local, nil)

	resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d body=%s", resp.StatusCode, body)
	}
	if got := resp.Header.Get("Connection"); got != "" {
		t.Fatalf("Connection = %q, want dropped", got)
	}
	if got := resp.Header.Get("X-Secret"); got != "" {
		t.Fatalf("X-Secret = %q, want dropped", got)
	}
}

func TestDefaultLocalStripsProviderAndBurstsUseOriginalBody(t *testing.T) {
	raw := `{"model":"openai/gpt-4o","provider":{"sort":"price"},"messages":[]}`
	localWant := []byte(`{"model":"openai/gpt-4o","messages":[]}`)

	t.Run("default local strips provider", func(t *testing.T) {
		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			body, _ := io.ReadAll(r.Body)
			assertJSONEqual(t, body, localWant)
			writeTestJSON(w, http.StatusOK, map[string]any{"id": "local"})
		})
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			t.Fatal("trustedrouter should not be called")
		})
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", BurstOnError: true}, local, tr)

		resp, body := postChat(t, proxy, raw, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		assertAllRouterBlock(t, body, "local", "policy")
	})

	t.Run("burst full sends original body to trustedrouter", func(t *testing.T) {
		enteredLocal := make(chan struct{})
		releaseLocal := make(chan struct{})
		var enterOnce sync.Once
		var releaseOnce sync.Once
		release := func() {
			releaseOnce.Do(func() { close(releaseLocal) })
		}
		defer release()

		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			body, _ := io.ReadAll(r.Body)
			assertJSONEqual(t, body, localWant)
			enterOnce.Do(func() { close(enteredLocal) })
			<-releaseLocal
			writeTestJSON(w, http.StatusOK, map[string]any{"id": "local"})
		})
		trBody := make(chan []byte, 1)
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == modelsPath {
				http.Error(w, "", http.StatusServiceUnavailable)
				return
			}
			body, _ := io.ReadAll(r.Body)
			trBody <- body
			writeTestJSON(w, http.StatusOK, map[string]any{"id": "tr"})
		})
		proxy := newProxyWithHandlers(t, config.Config{
			TRAPIKey:            "tr-key",
			LocalMaxConcurrency: 1,
			BurstOnError:        true,
		}, local, tr)

		firstDone := make(chan struct{})
		go func() {
			defer close(firstDone)
			resp, body := postChat(t, proxy, raw, "")
			if resp.StatusCode != http.StatusOK {
				t.Errorf("first status = %d body=%s", resp.StatusCode, body)
			}
		}()
		<-enteredLocal

		resp, body := postChat(t, proxy, raw, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("burst status = %d body=%s", resp.StatusCode, body)
		}
		assertAllRouterBlock(t, body, "trustedrouter", "burst-full")
		if got := <-trBody; !bytes.Equal(got, []byte(raw)) {
			t.Fatalf("trustedrouter body = %s, want verbatim %s", got, raw)
		}
		release()
		<-firstDone
	})

	t.Run("burst error sends original body to trustedrouter", func(t *testing.T) {
		var localBody, trBody []byte
		var bodyMu sync.Mutex
		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			body, _ := io.ReadAll(r.Body)
			bodyMu.Lock()
			localBody = body
			bodyMu.Unlock()
			writeTestJSON(w, http.StatusInternalServerError, map[string]any{"error": "local failed"})
		})
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			body, _ := io.ReadAll(r.Body)
			bodyMu.Lock()
			trBody = body
			bodyMu.Unlock()
			writeTestJSON(w, http.StatusOK, map[string]any{"id": "tr"})
		})
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", BurstOnError: true}, local, tr)

		resp, body := postChat(t, proxy, raw, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		assertAllRouterBlock(t, body, "trustedrouter", "burst-error")

		bodyMu.Lock()
		gotLocal := append([]byte(nil), localBody...)
		gotTR := append([]byte(nil), trBody...)
		bodyMu.Unlock()
		assertJSONEqual(t, gotLocal, localWant)
		if !bytes.Equal(gotTR, []byte(raw)) {
			t.Fatalf("trustedrouter body = %s, want verbatim %s", gotTR, raw)
		}
	})
}

func TestAliasRoutingAndBurstBodies(t *testing.T) {
	t.Run("aliased request is served locally with rewritten model", func(t *testing.T) {
		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			body, _ := io.ReadAll(r.Body)
			assertJSONEqual(t, body, []byte(`{"model":"qwen2.5-coder:32b","messages":[]}`))
			writeTestJSON(w, http.StatusOK, map[string]any{"id": "local"})
		})
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			t.Fatal("trustedrouter should not be called")
		})
		proxy := newProxyWithHandlers(t, config.Config{
			TRAPIKey:     "tr-key",
			BurstOnError: true,
			Aliases: map[string]string{
				"gpt-4o": "qwen2.5-coder:32b",
			},
		}, local, tr)

		resp, body := postChat(t, proxy, `{"model":"gpt-4o","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		assertAllRouterBlock(t, body, "local", "policy")
	})

	t.Run("aliased request bursts with original model", func(t *testing.T) {
		enteredLocal := make(chan struct{})
		releaseLocal := make(chan struct{})
		var enterOnce sync.Once
		var releaseOnce sync.Once
		release := func() {
			releaseOnce.Do(func() { close(releaseLocal) })
		}
		defer release()

		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			body, _ := io.ReadAll(r.Body)
			assertJSONEqual(t, body, []byte(`{"model":"llama3.2","messages":[]}`))
			enterOnce.Do(func() { close(enteredLocal) })
			<-releaseLocal
			writeTestJSON(w, http.StatusOK, map[string]any{"id": "local"})
		})
		trBody := make(chan []byte, 1)
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == modelsPath {
				http.Error(w, "", http.StatusServiceUnavailable)
				return
			}
			body, _ := io.ReadAll(r.Body)
			trBody <- body
			writeTestJSON(w, http.StatusOK, map[string]any{"id": "tr"})
		})
		proxy := newProxyWithHandlers(t, config.Config{
			TRAPIKey:            "tr-key",
			LocalMaxConcurrency: 1,
			BurstOnError:        true,
			Aliases: map[string]string{
				"gpt-4o": "llama3.2",
			},
		}, local, tr)

		firstDone := make(chan struct{})
		go func() {
			defer close(firstDone)
			resp, body := postChat(t, proxy, `{"model":"gpt-4o","messages":[]}`, "")
			if resp.StatusCode != http.StatusOK {
				t.Errorf("first status = %d body=%s", resp.StatusCode, body)
			}
		}()
		<-enteredLocal

		resp, body := postChat(t, proxy, `{"model":"gpt-4o","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("burst status = %d body=%s", resp.StatusCode, body)
		}
		assertAllRouterBlock(t, body, "trustedrouter", "burst-full")
		if got := <-trBody; !bytes.Equal(got, []byte(`{"model":"gpt-4o","messages":[]}`)) {
			t.Fatalf("trustedrouter body = %s, want original alias key", got)
		}
		release()
		<-firstDone
	})
}

func TestUnmappedLocalModelBurstSuppressionAndFallback(t *testing.T) {
	t.Run("full returns 429 without trustedrouter call", func(t *testing.T) {
		enteredLocal := make(chan struct{})
		releaseLocal := make(chan struct{})
		var enterOnce sync.Once
		var releaseOnce sync.Once
		release := func() {
			releaseOnce.Do(func() { close(releaseLocal) })
		}
		defer release()

		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			enterOnce.Do(func() { close(enteredLocal) })
			<-releaseLocal
			writeTestJSON(w, http.StatusOK, map[string]any{"id": "local"})
		})
		tr, trCalls := fakeTR(t)
		proxy := newProxyWithHandlers(t, config.Config{
			TRAPIKey:            "tr-key",
			LocalMaxConcurrency: 1,
			BurstOnError:        true,
		}, local, tr)

		firstDone := make(chan struct{})
		go func() {
			defer close(firstDone)
			resp, body := postChat(t, proxy, `{"model":"llama3.2","messages":[]}`, "")
			if resp.StatusCode != http.StatusOK {
				t.Errorf("first status = %d body=%s", resp.StatusCode, body)
			}
		}()
		<-enteredLocal

		resp, body := postChat(t, proxy, `{"model":"llama3.2","messages":[]}`, "")
		if resp.StatusCode != http.StatusTooManyRequests {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		if resp.Header.Get("Retry-After") != "1" {
			t.Fatalf("Retry-After = %q", resp.Header.Get("Retry-After"))
		}
		if resp.Header.Get("X-AllRouter-Route") != "local" || resp.Header.Get("X-AllRouter-Reason") != "burst-full" {
			t.Fatalf("route headers = %s/%s", resp.Header.Get("X-AllRouter-Route"), resp.Header.Get("X-AllRouter-Reason"))
		}
		if trCalls.Load() != 0 {
			t.Fatalf("tr calls = %d, want 0", trCalls.Load())
		}
		if got := proxy.stats.burstsSkippedUnmapped.Value(); got != 1 {
			t.Fatalf("bursts_skipped_unmapped = %d, want 1", got)
		}

		release()
		<-firstDone
	})

	t.Run("local error surfaces without trustedrouter call", func(t *testing.T) {
		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			writeTestJSON(w, http.StatusInternalServerError, map[string]any{"error": "local failed"})
		})
		tr, trCalls := fakeTR(t)
		proxy := newProxyWithHandlers(t, config.Config{
			TRAPIKey:     "tr-key",
			BurstOnError: true,
		}, local, tr)

		resp, body := postChat(t, proxy, `{"model":"llama3.2","messages":[]}`, "")
		if resp.StatusCode != http.StatusInternalServerError {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		assertAllRouterBlock(t, body, "local", "policy")
		if trCalls.Load() != 0 {
			t.Fatalf("tr calls = %d, want 0", trCalls.Load())
		}
		if got := proxy.stats.burstsSkippedUnmapped.Value(); got != 1 {
			t.Fatalf("bursts_skipped_unmapped = %d, want 1", got)
		}
	})

	t.Run("fallback model substitutes trustedrouter burst body", func(t *testing.T) {
		enteredLocal := make(chan struct{})
		releaseLocal := make(chan struct{})
		var enterOnce sync.Once
		var releaseOnce sync.Once
		release := func() {
			releaseOnce.Do(func() { close(releaseLocal) })
		}
		defer release()

		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			enterOnce.Do(func() { close(enteredLocal) })
			<-releaseLocal
			writeTestJSON(w, http.StatusOK, map[string]any{"id": "local"})
		})
		trBody := make(chan []byte, 1)
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			body, _ := io.ReadAll(r.Body)
			trBody <- body
			writeTestJSON(w, http.StatusOK, map[string]any{"model": "openai/gpt-4o-mini"})
		})
		proxy := newProxyWithHandlers(t, config.Config{
			TRAPIKey:            "tr-key",
			LocalMaxConcurrency: 1,
			BurstOnError:        true,
			BurstFallbackModel:  "openai/gpt-4o-mini",
		}, local, tr)

		firstDone := make(chan struct{})
		go func() {
			defer close(firstDone)
			resp, body := postChat(t, proxy, `{"model":"llama3.2","messages":[]}`, "")
			if resp.StatusCode != http.StatusOK {
				t.Errorf("first status = %d body=%s", resp.StatusCode, body)
			}
		}()
		<-enteredLocal

		resp, body := postChat(t, proxy, `{"model":"llama3.2","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		assertAllRouterBlock(t, body, "trustedrouter", "burst-full")
		assertJSONEqual(t, <-trBody, []byte(`{"model":"openai/gpt-4o-mini","messages":[]}`))

		release()
		<-firstDone
	})
}

func TestBurstOnFullReleasesSemaphore(t *testing.T) {
	var trCalls atomic.Int64
	enteredLocal := make(chan struct{})
	releaseLocal := make(chan struct{})
	var localCalls atomic.Int64

	local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		call := localCalls.Add(1)
		if call == 1 {
			close(enteredLocal)
			<-releaseLocal
		}
		writeTestJSON(w, http.StatusOK, map[string]any{"id": "local"})
	})
	tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == modelsPath {
			http.Error(w, "", http.StatusServiceUnavailable)
			return
		}
		trCalls.Add(1)
		writeTestJSON(w, http.StatusOK, map[string]any{"id": "tr"})
	})
	proxy := newProxyWithHandlers(t, config.Config{
		TRAPIKey:            "tr-key",
		LocalMaxConcurrency: 1,
		BurstOnError:        true,
	}, local, tr)

	firstDone := make(chan struct{})
	go func() {
		resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Errorf("first status = %d", resp.StatusCode)
		}
		assertAllRouterBlock(t, body, "local", "policy")
		close(firstDone)
	}()
	<-enteredLocal

	secondResp, secondBody := postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, "")
	if secondResp.Header.Get("X-AllRouter-Reason") != "burst-full" {
		t.Fatalf("second reason = %s", secondResp.Header.Get("X-AllRouter-Reason"))
	}
	assertAllRouterBlock(t, secondBody, "trustedrouter", "burst-full")

	close(releaseLocal)
	<-firstDone

	thirdResp, thirdBody := postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, "")
	if thirdResp.Header.Get("X-AllRouter-Route") != "local" {
		t.Fatalf("third route = %s", thirdResp.Header.Get("X-AllRouter-Route"))
	}
	assertAllRouterBlock(t, thirdBody, "local", "policy")
	if trCalls.Load() != 1 {
		t.Fatalf("tr calls = %d, want 1", trCalls.Load())
	}
	if localCalls.Load() != 2 {
		t.Fatalf("local calls = %d, want 2", localCalls.Load())
	}
}

func TestAllLocalOnlyDoesNotBurstButOrderLocalCanBurstWhenFull(t *testing.T) {
	enteredLocal := make(chan struct{})
	releaseLocal := make(chan struct{})
	var enterOnce sync.Once
	var releaseOnce sync.Once
	release := func() {
		releaseOnce.Do(func() { close(releaseLocal) })
	}
	defer release()

	local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		enterOnce.Do(func() { close(enteredLocal) })
		<-releaseLocal
		writeTestJSON(w, http.StatusOK, map[string]any{"id": "local"})
	})
	var trCalls atomic.Int64
	tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == modelsPath {
			http.Error(w, "", http.StatusServiceUnavailable)
			return
		}
		trCalls.Add(1)
		writeTestJSON(w, http.StatusOK, map[string]any{"id": "tr"})
	})
	proxy := newProxyWithHandlers(t, config.Config{
		TRAPIKey:            "tr-key",
		LocalMaxConcurrency: 1,
		BurstOnError:        true,
	}, local, tr)

	firstDone := make(chan struct{})
	go func() {
		defer close(firstDone)
		resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Errorf("first status = %d body=%s", resp.StatusCode, body)
		}
	}()
	<-enteredLocal

	onlyResp, onlyBody := postChat(t, proxy, `{"model":"llama3","provider":{"only":["local","local"]},"messages":[]}`, "")
	if onlyResp.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("only-local status = %d body=%s", onlyResp.StatusCode, onlyBody)
	}
	if onlyResp.Header.Get("X-AllRouter-Route") != "local" {
		t.Fatalf("only-local route = %s", onlyResp.Header.Get("X-AllRouter-Route"))
	}
	if trCalls.Load() != 0 {
		t.Fatalf("tr calls after only-local = %d, want 0", trCalls.Load())
	}

	orderResp, orderBody := postChat(t, proxy, `{"model":"openai/gpt-4o","provider":{"order":["local"]},"messages":[]}`, "")
	if orderResp.StatusCode != http.StatusOK {
		t.Fatalf("order-local status = %d body=%s", orderResp.StatusCode, orderBody)
	}
	assertAllRouterBlock(t, orderBody, "trustedrouter", "burst-full")
	if trCalls.Load() != 1 {
		t.Fatalf("tr calls after order-local = %d, want 1", trCalls.Load())
	}

	release()
	<-firstDone
}

func TestBurstOnError(t *testing.T) {
	t.Run("connect refused", func(t *testing.T) {
		tr, trCalls := fakeTR(t)
		proxy := newProxyWithTransports(t, config.Config{
			LocalURL:            "http://local.test",
			TRAPIKey:            "tr-key",
			TRBaseURL:           "http://tr.test/v1",
			LocalMaxConcurrency: 4,
			BurstOnError:        true,
		}, roundTripFunc(func(*http.Request) (*http.Response, error) {
			return nil, errors.New("connect: refused")
		}), handlerTransport{handler: tr})

		resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, "")
		if resp.Header.Get("X-AllRouter-Reason") != "burst-error" {
			t.Fatalf("reason = %s", resp.Header.Get("X-AllRouter-Reason"))
		}
		assertAllRouterBlock(t, body, "trustedrouter", "burst-error")
		if trCalls.Load() != 1 {
			t.Fatalf("tr calls = %d, want 1", trCalls.Load())
		}
	})

	t.Run("status 500", func(t *testing.T) {
		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			writeTestJSON(w, http.StatusInternalServerError, map[string]any{"error": "local failed"})
		})
		tr, trCalls := fakeTR(t)
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", BurstOnError: true}, local, tr)

		resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		assertAllRouterBlock(t, body, "trustedrouter", "burst-error")
		if trCalls.Load() != 1 {
			t.Fatalf("tr calls = %d, want 1", trCalls.Load())
		}
	})

	t.Run("forced local status 500 does not burst", func(t *testing.T) {
		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			writeTestJSON(w, http.StatusInternalServerError, map[string]any{"error": "local failed"})
		})
		tr, trCalls := fakeTR(t)
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", BurstOnError: true}, local, tr)

		resp, body := postChat(t, proxy, `{"model":"local/llama3","messages":[]}`, "")
		if resp.StatusCode != http.StatusBadGateway {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		if resp.Header.Get("X-AllRouter-Route") != "local" || resp.Header.Get("X-AllRouter-Reason") != "forced" {
			t.Fatalf("route headers = %s/%s", resp.Header.Get("X-AllRouter-Route"), resp.Header.Get("X-AllRouter-Reason"))
		}
		assertErrorEnvelope(t, body)
		if trCalls.Load() != 0 {
			t.Fatalf("tr calls = %d, want 0", trCalls.Load())
		}
	})

	t.Run("404 model not found", func(t *testing.T) {
		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusNotFound)
			_, _ = w.Write([]byte(`model openai/gpt-4o not found`))
		})
		tr, trCalls := fakeTR(t)
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", BurstOnError: true}, local, tr)

		resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		assertAllRouterBlock(t, body, "trustedrouter", "burst-error")
		if trCalls.Load() != 1 {
			t.Fatalf("tr calls = %d, want 1", trCalls.Load())
		}
	})

	t.Run("404 json error message is the only model sniff source", func(t *testing.T) {
		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			writeTestJSON(w, http.StatusNotFound, map[string]any{
				"error": map[string]any{"message": "model mistral not found"},
				"debug": "openai/gpt-4o appears outside the error message",
			})
		})
		tr, trCalls := fakeTR(t)
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", BurstOnError: true}, local, tr)

		resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, "")
		if resp.StatusCode != http.StatusNotFound {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		assertAllRouterBlock(t, body, "local", "policy")
		if trCalls.Load() != 0 {
			t.Fatalf("tr calls = %d, want 0", trCalls.Load())
		}
	})

	t.Run("404 fallback ignores short model substrings", func(t *testing.T) {
		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusNotFound)
			_, _ = w.Write([]byte(`v1 is unavailable`))
		})
		tr, trCalls := fakeTR(t)
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", BurstOnError: true}, local, tr)

		resp, body := postChat(t, proxy, `{"model":"v1","messages":[]}`, "")
		if resp.StatusCode != http.StatusNotFound {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		if trCalls.Load() != 0 {
			t.Fatalf("tr calls = %d, want 0", trCalls.Load())
		}
	})

	t.Run("disabled surfaces local response", func(t *testing.T) {
		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			writeTestJSON(w, http.StatusInternalServerError, map[string]any{"error": "local failed"})
		})
		tr, trCalls := fakeTR(t)
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", BurstOnError: false}, local, tr)

		resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, "")
		if resp.StatusCode != http.StatusInternalServerError {
			t.Fatalf("status = %d, want 500", resp.StatusCode)
		}
		assertAllRouterBlock(t, body, "local", "policy")
		if trCalls.Load() != 0 {
			t.Fatalf("tr calls = %d, want 0", trCalls.Load())
		}
	})
}

func TestLocalFirstByteAttempt(t *testing.T) {
	t.Run("slow first meaningful event signals slow", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			reader, writer := io.Pipe()
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			attempt := startLocalFirstByteAttempt(ctx, func(context.Context) (*http.Response, func() usageCapture, error) {
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": {"text/event-stream"}},
					Body:       reader,
				}, nil, nil
			})
			result := attempt.waitWithin(10 * time.Millisecond)
			if result.err != nil {
				t.Fatalf("waitWithin() error = %v", result.err)
			}
			if !result.slow {
				t.Fatal("waitWithin() slow = false, want true")
			}
			cancel()
			_ = writer.Close()
			attempt.wait()
		})
	})

	t.Run("fast event stream is preserved", func(t *testing.T) {
		attempt := startLocalFirstByteAttempt(context.Background(), func(context.Context) (*http.Response, func() usageCapture, error) {
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": {"text/event-stream"}},
				Body:       io.NopCloser(strings.NewReader("data: abc\n\n")),
			}, nil, nil
		})
		result := attempt.waitWithin(time.Second)
		if result.err != nil {
			t.Fatalf("waitWithin() error = %v", result.err)
		}
		if result.slow {
			t.Fatal("waitWithin() slow = true, want false")
		}
		defer result.resp.Body.Close()
		data, err := io.ReadAll(result.resp.Body)
		if err != nil {
			t.Fatalf("ReadAll() error = %v", err)
		}
		if string(data) != "data: abc\n\n" {
			t.Fatalf("body = %q, want data: abc\\n\\n", data)
		}
	})
}

func TestSlowLocalFirstByte(t *testing.T) {
	t.Run("slow headers eligible local bursts", func(t *testing.T) {
		localDone := make(chan struct{})
		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			<-r.Context().Done() // answers nothing until it is given up on
			close(localDone)
		})
		var trCalls atomic.Int64
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == modelsPath {
				http.Error(w, "", http.StatusServiceUnavailable)
				return
			}
			trCalls.Add(1)
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: tr\n\n"))
		})
		proxy := newProxyWithHandlers(t, config.Config{
			TRAPIKey:       "tr-key",
			LocalSlowAfter: 10 * time.Millisecond,
		}, local, tr)

		resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","stream":true,"messages":[]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		if resp.Header.Get("X-AllRouter-Route") != "trustedrouter" || resp.Header.Get("X-AllRouter-Reason") != "burst-slow" {
			t.Fatalf("route headers = %s/%s", resp.Header.Get("X-AllRouter-Route"), resp.Header.Get("X-AllRouter-Reason"))
		}
		if !bytes.Equal(body, []byte("data: tr\n\n")) {
			t.Fatalf("body = %q, want TrustedRouter stream only", body)
		}
		if trCalls.Load() != 1 {
			t.Fatalf("tr calls = %d, want 1", trCalls.Load())
		}
		if got := proxy.stats.burstsSlow.Value(); got != 1 {
			t.Fatalf("bursts_slow = %d, want 1", got)
		}
		<-localDone // the local request was canceled
	})

	t.Run("slow eligible local bursts", func(t *testing.T) {
		localDone := make(chan struct{})
		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			w.(http.Flusher).Flush()
			<-r.Context().Done() // sends no byte until it is given up on
			close(localDone)
		})
		var trCalls atomic.Int64
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == modelsPath {
				http.Error(w, "", http.StatusServiceUnavailable)
				return
			}
			trCalls.Add(1)
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: tr\n\n"))
		})
		proxy := newProxyWithHandlers(t, config.Config{
			TRAPIKey:       "tr-key",
			LocalSlowAfter: 10 * time.Millisecond,
		}, local, tr)

		resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","stream":true,"messages":[]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		if resp.Header.Get("X-AllRouter-Route") != "trustedrouter" || resp.Header.Get("X-AllRouter-Reason") != "burst-slow" {
			t.Fatalf("route headers = %s/%s", resp.Header.Get("X-AllRouter-Route"), resp.Header.Get("X-AllRouter-Reason"))
		}
		if !bytes.Equal(body, []byte("data: tr\n\n")) {
			t.Fatalf("body = %q, want TrustedRouter stream only", body)
		}
		if trCalls.Load() != 1 {
			t.Fatalf("tr calls = %d, want 1", trCalls.Load())
		}
		if got := proxy.stats.burstsSlow.Value(); got != 1 {
			t.Fatalf("bursts_slow = %d, want 1", got)
		}
		<-localDone // the local request was canceled
	})

	t.Run("headers and first byte within deadline stay local", func(t *testing.T) {
		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			time.Sleep(20 * time.Millisecond)
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: local\n\ndata: done\n\n"))
		})
		tr, trCalls := fakeTR(t)
		proxy := newProxyWithHandlers(t, config.Config{
			TRAPIKey:       "tr-key",
			LocalSlowAfter: time.Second,
		}, local, tr)

		resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","stream":true,"messages":[]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		if resp.Header.Get("X-AllRouter-Route") != "local" || resp.Header.Get("X-AllRouter-Reason") != "policy" {
			t.Fatalf("route headers = %s/%s", resp.Header.Get("X-AllRouter-Route"), resp.Header.Get("X-AllRouter-Reason"))
		}
		if !bytes.Equal(body, []byte("data: local\n\ndata: done\n\n")) {
			t.Fatalf("body = %q, want full local stream", body)
		}
		if trCalls.Load() != 0 {
			t.Fatalf("tr calls = %d, want 0", trCalls.Load())
		}
		if got := proxy.stats.burstsSlow.Value(); got != 0 {
			t.Fatalf("bursts_slow = %d, want 0", got)
		}
	})

	t.Run("fast first byte stays local", func(t *testing.T) {
		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: local\n\n"))
		})
		tr, trCalls := fakeTR(t)
		proxy := newProxyWithHandlers(t, config.Config{
			TRAPIKey:       "tr-key",
			LocalSlowAfter: time.Second,
		}, local, tr)

		resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","stream":true,"messages":[]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		if resp.Header.Get("X-AllRouter-Route") != "local" || resp.Header.Get("X-AllRouter-Reason") != "policy" {
			t.Fatalf("route headers = %s/%s", resp.Header.Get("X-AllRouter-Route"), resp.Header.Get("X-AllRouter-Reason"))
		}
		if !bytes.Equal(body, []byte("data: local\n\n")) {
			t.Fatalf("body = %q, want local stream", body)
		}
		if trCalls.Load() != 0 {
			t.Fatalf("tr calls = %d, want 0", trCalls.Load())
		}
	})

	t.Run("forced local waits and does not hedge", func(t *testing.T) {
		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			w.(http.Flusher).Flush()
			time.Sleep(50 * time.Millisecond)
			_, _ = w.Write([]byte(`{"id":"local"}`))
		})
		tr, trCalls := fakeTR(t)
		proxy := newProxyWithHandlers(t, config.Config{
			TRAPIKey:       "tr-key",
			LocalSlowAfter: 10 * time.Millisecond,
		}, local, tr)

		resp, body := postChat(t, proxy, `{"model":"local/llama3","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		if resp.Header.Get("X-AllRouter-Route") != "local" || resp.Header.Get("X-AllRouter-Reason") != "forced" {
			t.Fatalf("route headers = %s/%s", resp.Header.Get("X-AllRouter-Route"), resp.Header.Get("X-AllRouter-Reason"))
		}
		assertAllRouterBlock(t, body, "local", "forced")
		if trCalls.Load() != 0 {
			t.Fatalf("tr calls = %d, want 0", trCalls.Load())
		}
	})
}

func TestBurstOnErrorReleasesLocalSlotBeforeTrustedRouterCompletes(t *testing.T) {
	enteredTR := make(chan struct{})
	releaseTR := make(chan struct{})
	secondLocal := make(chan struct{})
	var releaseTROnce sync.Once
	releaseTrustedRouter := func() {
		releaseTROnce.Do(func() { close(releaseTR) })
	}
	defer releaseTrustedRouter()

	var localCalls atomic.Int64
	local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch localCalls.Add(1) {
		case 1:
			writeTestJSON(w, http.StatusInternalServerError, map[string]any{"error": "local failed"})
		case 2:
			close(secondLocal)
			writeTestJSON(w, http.StatusOK, map[string]any{"id": "local"})
		default:
			t.Errorf("unexpected local call")
			writeTestJSON(w, http.StatusOK, map[string]any{"id": "local"})
		}
	})

	var enterTROnce sync.Once
	tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		enterTROnce.Do(func() { close(enteredTR) })
		<-releaseTR
		_, _ = w.Write([]byte(`{"id":"tr"}`))
	})
	proxy := newProxyWithHandlers(t, config.Config{
		TRAPIKey:            "tr-key",
		LocalMaxConcurrency: 1,
		BurstOnError:        true,
	}, local, tr)

	firstErr := make(chan error, 1)
	go func() {
		resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK {
			firstErr <- fmt.Errorf("first status = %d body=%s", resp.StatusCode, body)
			return
		}
		if resp.Header.Get("X-AllRouter-Reason") != "burst-error" {
			firstErr <- fmt.Errorf("first reason = %s", resp.Header.Get("X-AllRouter-Reason"))
			return
		}
		firstErr <- nil
	}()

	select {
	case <-enteredTR:
	case <-time.After(2 * time.Second):
		t.Fatal("first request did not enter TrustedRouter fallback")
	}

	resp, body := postChat(t, proxy, `{"model":"llama3","provider":{"only":["local"]},"messages":[]}`, "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("second status = %d body=%s", resp.StatusCode, body)
	}
	assertAllRouterBlock(t, body, "local", "forced")
	select {
	case <-secondLocal:
	default:
		t.Fatal("second request was not served by local")
	}

	releaseTrustedRouter()
	select {
	case err := <-firstErr:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("first request did not finish after releasing TrustedRouter")
	}
}

func TestBurstOnErrorDrainsLocalBodyBeforeTrustedRouter(t *testing.T) {
	closed := make(chan struct{})
	var closeOnce sync.Once
	localBody := closeNotifyReadCloser{
		Reader: strings.NewReader(`local failed`),
		close: func() {
			closeOnce.Do(func() { close(closed) })
		},
	}
	tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-closed:
		default:
			t.Fatal("local response body was not closed before TrustedRouter fallback")
		}
		writeTestJSON(w, http.StatusOK, map[string]any{"id": "tr"})
	})
	proxy := newProxyWithTransports(t, config.Config{
		LocalURL:     "http://local.test",
		TRAPIKey:     "tr-key",
		TRBaseURL:    "http://tr.test/v1",
		BurstOnError: true,
	}, roundTripFunc(func(*http.Request) (*http.Response, error) {
		return &http.Response{
			StatusCode: http.StatusInternalServerError,
			Status:     "500 Internal Server Error",
			Header:     http.Header{"Content-Type": {"application/json"}},
			Body:       localBody,
		}, nil
	}), handlerTransport{handler: tr})

	resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d body=%s", resp.StatusCode, body)
	}
	assertAllRouterBlock(t, body, "trustedrouter", "burst-error")
}

func TestUpstreamReadErrorClearsStaleHeaders(t *testing.T) {
	proxy := newProxyWithTransports(t, config.Config{
		LocalURL:     "http://local.test",
		BurstOnError: false,
	}, roundTripFunc(func(*http.Request) (*http.Response, error) {
		return &http.Response{
			StatusCode: http.StatusOK,
			Status:     "200 OK",
			Header: http.Header{
				"Content-Type":     {"application/json"},
				"Content-Length":   {"5000"},
				"Content-Encoding": {"gzip"},
			},
			Body: &errAfterReader{data: []byte(`{"partial":`)},
		}, nil
	}), nil)

	resp, body := postChat(t, proxy, `{"model":"llama3","messages":[]}`, "")
	if resp.StatusCode != http.StatusBadGateway {
		t.Fatalf("status = %d body=%s", resp.StatusCode, body)
	}
	if got := resp.Header.Get("Content-Length"); got != "" {
		t.Fatalf("Content-Length = %q, want cleared", got)
	}
	if got := resp.Header.Get("Content-Encoding"); got != "" {
		t.Fatalf("Content-Encoding = %q, want cleared", got)
	}
	assertErrorEnvelope(t, body)
}

func TestInjectedJSONResponseRecomputesContentLengthAndClearsEncoding(t *testing.T) {
	proxy := newProxyWithTransports(t, config.Config{
		LocalURL:     "http://local.test",
		BurstOnError: false,
	}, roundTripFunc(func(*http.Request) (*http.Response, error) {
		return &http.Response{
			StatusCode: http.StatusOK,
			Status:     "200 OK",
			Header: http.Header{
				"Content-Type":     {"application/json"},
				"Content-Length":   {"5000"},
				"Content-Encoding": {"gzip"},
			},
			Body: io.NopCloser(strings.NewReader(`{"id":"local"}`)),
		}, nil
	}), nil)

	resp, body := postChat(t, proxy, `{"model":"llama3","messages":[]}`, "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d body=%s", resp.StatusCode, body)
	}
	if got, want := resp.Header.Get("Content-Length"), fmt.Sprint(len(body)); got != want {
		t.Fatalf("Content-Length = %q, want %q", got, want)
	}
	if got := resp.Header.Get("Content-Encoding"); got != "" {
		t.Fatalf("Content-Encoding = %q, want cleared", got)
	}
	assertAllRouterBlock(t, body, "local", "policy")
}

func TestZeroBytesSentGuardDoesNotRetryAfterStreamingStarts(t *testing.T) {
	var trCalls atomic.Int64
	local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: half\n\n"))
		w.(http.Flusher).Flush()
	})
	tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		trCalls.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: tr\n\n"))
	})
	proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", BurstOnError: true}, local, tr)

	resp, body := postChat(t, proxy, `{"model":"llama3","stream":true,"messages":[]}`, "")
	if resp.Header.Get("X-AllRouter-Route") != "local" {
		t.Fatalf("route = %s", resp.Header.Get("X-AllRouter-Route"))
	}
	if string(body) != "data: half\n\n" {
		t.Fatalf("stream body = %q", body)
	}
	if trCalls.Load() != 0 {
		t.Fatalf("tr calls = %d, want 0", trCalls.Load())
	}
}

func TestStreamingHeadersFlushBeforeFirstBodyRead(t *testing.T) {
	t.Run("cloud stream flushes headers before first body chunk", func(t *testing.T) {
		releaseBody := make(chan struct{})
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			w.(http.Flusher).Flush()
			<-releaseBody
			_, _ = w.Write([]byte("data: ready\n\n"))
			w.(http.Flusher).Flush()
		})
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, nil, tr)

		type opened struct {
			resp *http.Response
			done func()
		}
		openedCh := make(chan opened, 1)
		go func() {
			resp, done := openChat(t, proxy, `{"model":"openai/gpt-4o","stream":true,"messages":[]}`, "")
			openedCh <- opened{resp: resp, done: done}
		}()

		got := <-openedCh
		defer got.done()
		close(releaseBody)
		reader := bufio.NewReader(got.resp.Body)
		if event := readSSEEvent(t, reader); event != "data: ready\n\n" {
			t.Fatalf("event = %q", event)
		}
	})

	t.Run("local stream holds headers until first meaningful event", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			releaseBody := make(chan struct{})
			local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				w.WriteHeader(http.StatusOK)
				w.(http.Flusher).Flush()
				<-releaseBody
				_, _ = w.Write([]byte("data: ready\n\n"))
				w.(http.Flusher).Flush()
			})
			proxy := newProxyWithHandlers(t, config.Config{BurstOnError: true}, local, nil)

			type opened struct {
				resp *http.Response
				done func()
			}
			openedCh := make(chan opened, 1)
			go func() {
				resp, done := openChat(t, proxy, `{"model":"llama3","stream":true,"messages":[]}`, "")
				openedCh <- opened{resp: resp, done: done}
			}()

			synctest.Wait()
			select {
			case <-openedCh:
				t.Fatal("local stream headers were sent before the first meaningful event")
			default:
			}
			close(releaseBody)
			got := <-openedCh
			defer got.done()
			reader := bufio.NewReader(got.resp.Body)
			if event := readSSEEvent(t, reader); event != "data: ready\n\n" {
				t.Fatalf("event = %q", event)
			}
		})
	})
}

func TestStreamingPassthrough(t *testing.T) {
	t.Run("local", func(t *testing.T) {
		firstFlushed := make(chan struct{})
		allowSecond := make(chan struct{})
		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: one\n\n"))
			w.(http.Flusher).Flush()
			close(firstFlushed)
			<-allowSecond
			_, _ = w.Write([]byte("data: two\n\n"))
			w.(http.Flusher).Flush()
		})
		tr, _ := fakeTR(t)
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", BurstOnError: true}, local, tr)

		resp, done := openChat(t, proxy, `{"model":"llama3","stream":true,"messages":[]}`, "")
		defer done()
		reader := bufio.NewReader(resp.Body)
		gotFirst := readSSEEvent(t, reader)
		if gotFirst != "data: one\n\n" {
			t.Fatalf("first event = %q", gotFirst)
		}
		<-firstFlushed
		close(allowSecond)
		gotSecond := readSSEEvent(t, reader)
		if gotSecond != "data: two\n\n" {
			t.Fatalf("second event = %q", gotSecond)
		}
	})

	t.Run("trustedrouter", func(t *testing.T) {
		firstFlushed := make(chan struct{})
		allowSecond := make(chan struct{})
		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			t.Fatal("local should not be called")
		})
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: one\n\n"))
			w.(http.Flusher).Flush()
			close(firstFlushed)
			<-allowSecond
			_, _ = w.Write([]byte("data: two\n\n"))
			w.(http.Flusher).Flush()
		})
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", BurstOnError: true}, local, tr)

		resp, done := openChat(t, proxy, `{"model":"trustedrouter/auto","stream":true,"provider":{"order":["anthropic"]},"messages":[]}`, "")
		defer done()
		reader := bufio.NewReader(resp.Body)
		gotFirst := readSSEEvent(t, reader)
		if gotFirst != "data: one\n\n" {
			t.Fatalf("first event = %q", gotFirst)
		}
		<-firstFlushed
		close(allowSecond)
		gotSecond := readSSEEvent(t, reader)
		if gotSecond != "data: two\n\n" {
			t.Fatalf("second event = %q", gotSecond)
		}
	})
}

func TestTrustedRouterOnlyStreamingPassthrough(t *testing.T) {
	for _, endpoint := range []string{messagesPath, responsesPath} {
		t.Run(endpoint, func(t *testing.T) {
			firstFlushed := make(chan struct{})
			allowSecond := make(chan struct{})
			tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == modelsPath {
					http.Error(w, "", http.StatusServiceUnavailable)
					return
				}
				if r.URL.Path != endpoint {
					t.Fatalf("tr path = %s, want %s", r.URL.Path, endpoint)
				}
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = w.Write([]byte("data: one\n\n"))
				w.(http.Flusher).Flush()
				close(firstFlushed)
				<-allowSecond
				_, _ = w.Write([]byte("data: two\n\n"))
				w.(http.Flusher).Flush()
			})
			proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, nil, tr)

			resp, done := openJSON(t, proxy, endpoint, `{"model":"x","stream":true,"messages":[]}`, "")
			defer done()
			if resp.Header.Get("X-AllRouter-Route") != "trustedrouter" {
				t.Fatalf("route = %s", resp.Header.Get("X-AllRouter-Route"))
			}
			reader := bufio.NewReader(resp.Body)
			gotFirst := readSSEEvent(t, reader)
			if gotFirst != "data: one\n\n" {
				t.Fatalf("first event = %q", gotFirst)
			}
			<-firstFlushed
			close(allowSecond)
			gotSecond := readSSEEvent(t, reader)
			if gotSecond != "data: two\n\n" {
				t.Fatalf("second event = %q", gotSecond)
			}
		})
	}
}

func TestBackupModelsReachTrustedRouterOnlyForGenerationEndpoints(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		path string
		body string
	}{
		{
			name: "chat completions",
			path: chatCompletionsPath,
			body: `{"model":"anthropic/claude-sonnet-5","messages":[]}`,
		},
		{
			name: "anthropic messages",
			path: messagesPath,
			body: `{"model":"anthropic/claude-sonnet-5","max_tokens":32,"messages":[]}`,
		},
		{
			name: "responses",
			path: responsesPath,
			body: `{"model":"anthropic/claude-sonnet-5","input":"hello"}`,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			var forwarded map[string]any
			tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == modelsPath {
					http.Error(w, "", http.StatusServiceUnavailable)
					return
				}
				if err := json.NewDecoder(r.Body).Decode(&forwarded); err != nil {
					t.Fatalf("decode TrustedRouter body: %v", err)
				}
				writeTestJSON(w, http.StatusOK, map[string]any{"id": "tr"})
			})
			proxy := newProxyWithHandlers(t, config.Config{
				TRAPIKey:     "tr-key",
				BackupModels: []string{"moonshotai/kimi-k3", "z-ai/glm-5.2"},
			}, nil, tr)

			resp, body := postJSON(t, proxy, tt.path, tt.body, "")
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("status = %d body=%s", resp.StatusCode, body)
			}
			if forwarded["model"] != "anthropic/claude-sonnet-5" {
				t.Fatalf("primary model = %#v", forwarded["model"])
			}
			models, ok := forwarded["models"].([]any)
			if !ok || len(models) != 2 ||
				models[0] != "moonshotai/kimi-k3" ||
				models[1] != "z-ai/glm-5.2" {
				t.Fatalf("fallback models = %#v", forwarded["models"])
			}
		})
	}
}

func TestBackupModelsRespectExplicitModelsAndSkipEmbeddings(t *testing.T) {
	t.Parallel()

	var forwarded []map[string]any
	var mu sync.Mutex
	tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == modelsPath {
			http.Error(w, "", http.StatusServiceUnavailable)
			return
		}
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Fatalf("decode TrustedRouter body: %v", err)
		}
		mu.Lock()
		forwarded = append(forwarded, body)
		mu.Unlock()
		writeTestJSON(w, http.StatusOK, map[string]any{"id": "tr"})
	})
	proxy := newProxyWithHandlers(t, config.Config{
		TRAPIKey:     "tr-key",
		BackupModels: []string{"moonshotai/kimi-k3", "z-ai/glm-5.2"},
	}, nil, tr)

	resp, body := postChat(t, proxy, `{
		"model":"anthropic/claude-sonnet-5",
		"models":["google/gemini-3.5-pro"],
		"messages":[]
	}`, "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("chat status = %d body=%s", resp.StatusCode, body)
	}
	resp, body = postJSON(t, proxy, embeddingsPath, `{
		"model":"openai/text-embedding-3-small",
		"input":"hello"
	}`, "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("embeddings status = %d body=%s", resp.StatusCode, body)
	}

	if got := forwarded[0]["models"]; !reflect.DeepEqual(got, []any{"google/gemini-3.5-pro"}) {
		t.Fatalf("explicit models = %#v", got)
	}
	if _, exists := forwarded[1]["models"]; exists {
		t.Fatalf("embedding request received backup models: %#v", forwarded[1])
	}
}

func TestBareClaudeModelUsesCloudPassthroughWhenLocalExists(t *testing.T) {
	t.Parallel()

	local, localCalls := fakeLocal(t)
	tr, trCalls := fakeTR(t)
	proxy := newProxyWithHandlers(t, config.Config{
		TRAPIKey:     "tr-key",
		BackupModels: []string{"moonshotai/kimi-k3"},
	}, local, tr)

	resp, body := postJSON(t, proxy, messagesPath, `{
		"model":"claude-sonnet-5",
		"max_tokens":32,
		"messages":[]
	}`, "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d body=%s", resp.StatusCode, body)
	}
	if localCalls.Load() != 0 || trCalls.Load() != 1 {
		t.Fatalf("calls local=%d trustedrouter=%d", localCalls.Load(), trCalls.Load())
	}
}

func TestResponsesStaysLocalWithoutACloud(t *testing.T) {
	var asked atomic.Value
	local := allEndpoints{http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		asked.Store(r.URL.Path)
		writeTestJSON(w, http.StatusOK, map[string]any{"id": "resp_1", "object": "response"})
	})}
	proxy := newProxyWithHandlers(t, config.Config{BurstOnError: true}, local, nil)
	resp, body := postJSON(t, proxy, responsesPath, `{"model":"x","input":"hi"}`, "")
	if resp.StatusCode != http.StatusOK || route(resp) != "local/policy" || asked.Load() != responsesPath {
		t.Fatalf("status=%d route=%s asked=%v body=%s", resp.StatusCode, route(resp), asked.Load(), body)
	}
}

func TestTrustedRouterOnlyUpstream404MapsTo501(t *testing.T) {
	for _, endpoint := range []string{messagesPath, responsesPath} {
		t.Run(endpoint, func(t *testing.T) {
			tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == modelsPath {
					http.Error(w, "", http.StatusServiceUnavailable)
					return
				}
				if r.URL.Path != endpoint {
					t.Fatalf("tr path = %s, want %s", r.URL.Path, endpoint)
				}
				writeTestJSON(w, http.StatusNotFound, map[string]any{"error": "missing endpoint"})
			})
			proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, nil, tr)

			resp, body := postJSON(t, proxy, endpoint, `{"model":"anthropic/claude-haiku-4.5","messages":[]}`, "")
			if resp.StatusCode != http.StatusNotImplemented {
				t.Fatalf("status = %d body=%s", resp.StatusCode, body)
			}
			if resp.Header.Get("X-AllRouter-Route") != "trustedrouter" || resp.Header.Get("X-AllRouter-Reason") != "policy" {
				t.Fatalf("route headers = %s/%s", resp.Header.Get("X-AllRouter-Route"), resp.Header.Get("X-AllRouter-Reason"))
			}
			wantShape := `"code":"endpoint_not_supported"`
			if endpoint == messagesPath {
				wantShape = `"type":"error"`
			}
			if !bytes.Contains(body, []byte(wantShape)) || !bytes.Contains(body, []byte("configured burst upstream")) {
				t.Fatalf("body = %s", body)
			}
		})
	}
}

func TestUnknownCloudModelIsReportedAsSuch(t *testing.T) {
	tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		writeTestJSON(w, http.StatusNotFound, map[string]any{"error": map[string]any{"message": "model anthropic/claude-nope does not exist"}})
	})
	for _, endpoint := range []string{messagesPath, responsesPath} {
		proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key"}, nil, tr)
		resp, body := postJSON(t, proxy, endpoint, `{"model":"anthropic/claude-nope","messages":[]}`, "")
		if resp.StatusCode != http.StatusNotFound || !bytes.Contains(body, []byte("claude-nope does not exist")) {
			t.Fatalf("%s status = %d body = %s", endpoint, resp.StatusCode, body)
		}
	}
}

func TestEmbeddingsBurstOnFull(t *testing.T) {
	enteredLocal := make(chan struct{})
	releaseLocal := make(chan struct{})
	var enterOnce sync.Once
	var releaseOnce sync.Once
	release := func() {
		releaseOnce.Do(func() { close(releaseLocal) })
	}
	defer release()

	local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/embeddings" {
			t.Fatalf("local path = %s", r.URL.Path)
		}
		enterOnce.Do(func() { close(enteredLocal) })
		<-releaseLocal
		writeTestJSON(w, http.StatusOK, map[string]any{"object": "list", "data": []any{}})
	})
	var trCalls atomic.Int64
	tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == modelsPath {
			http.Error(w, "", http.StatusServiceUnavailable)
			return
		}
		if r.URL.Path != "/v1/embeddings" {
			t.Fatalf("tr path = %s", r.URL.Path)
		}
		trCalls.Add(1)
		writeTestJSON(w, http.StatusOK, map[string]any{"object": "list", "data": []any{}})
	})
	proxy := newProxyWithHandlers(t, config.Config{
		TRAPIKey:            "tr-key",
		LocalMaxConcurrency: 1,
		BurstOnError:        true,
	}, local, tr)

	firstDone := make(chan struct{})
	go func() {
		defer close(firstDone)
		resp, body := postJSON(t, proxy, embeddingsPath, `{"model":"openai/text-embedding-3-small","input":"hello"}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Errorf("first status = %d body=%s", resp.StatusCode, body)
		}
	}()
	<-enteredLocal

	resp, body := postJSON(t, proxy, embeddingsPath, `{"model":"openai/text-embedding-3-small","input":"hello"}`, "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("burst status = %d body=%s", resp.StatusCode, body)
	}
	assertAllRouterBlock(t, body, "trustedrouter", "burst-full")
	if trCalls.Load() != 1 {
		t.Fatalf("tr calls = %d, want 1", trCalls.Load())
	}

	release()
	<-firstDone
}

func TestEmbeddingsBurstOn404ModelNotFound(t *testing.T) {
	local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		writeTestJSON(w, http.StatusNotFound, map[string]any{
			"error": map[string]any{"message": "model openai/text-embedding-3-small not found"},
		})
	})
	tr, trCalls := fakeTR(t)
	proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", BurstOnError: true}, local, tr)

	resp, body := postJSON(t, proxy, embeddingsPath, `{"model":"openai/text-embedding-3-small","input":"hello"}`, "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d body=%s", resp.StatusCode, body)
	}
	assertAllRouterBlock(t, body, "trustedrouter", "burst-error")
	if trCalls.Load() != 1 {
		t.Fatalf("tr calls = %d, want 1", trCalls.Load())
	}
}

func TestLocalOnlyModeFullReturns429(t *testing.T) {
	enteredLocal := make(chan struct{})
	releaseLocal := make(chan struct{})
	local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		close(enteredLocal)
		<-releaseLocal
		writeTestJSON(w, http.StatusOK, map[string]any{"id": "local"})
	})
	proxy := newProxyWithHandlers(t, config.Config{LocalMaxConcurrency: 1, BurstOnError: true}, local, nil)

	firstDone := make(chan struct{})
	go func() {
		resp, _ := postChat(t, proxy, `{"model":"llama3","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Errorf("first status = %d", resp.StatusCode)
		}
		close(firstDone)
	}()
	<-enteredLocal

	resp, body := postChat(t, proxy, `{"model":"llama3","messages":[]}`, "")
	if resp.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("status = %d, want 429", resp.StatusCode)
	}
	if resp.Header.Get("Retry-After") != "1" {
		t.Fatalf("Retry-After = %q", resp.Header.Get("Retry-After"))
	}
	if resp.Header.Get("X-AllRouter-Reason") != "burst-full" {
		t.Fatalf("reason = %s", resp.Header.Get("X-AllRouter-Reason"))
	}
	assertErrorEnvelope(t, body)
	close(releaseLocal)
	<-firstDone
}

func TestLocalQueueWait(t *testing.T) {
	t.Run("wait then acquire succeeds", func(t *testing.T) {
		enteredLocal := make(chan struct{})
		releaseLocal := make(chan struct{})
		var enterOnce sync.Once
		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			enterOnce.Do(func() { close(enteredLocal) })
			<-releaseLocal
			writeTestJSON(w, http.StatusOK, map[string]any{"id": "local"})
		})
		tr, trCalls := fakeTR(t)
		proxy := newProxyWithHandlers(t, config.Config{
			TRAPIKey:            "tr-key",
			LocalMaxConcurrency: 1,
			LocalQueueWait:      500 * time.Millisecond,
			BurstOnError:        true,
		}, local, tr)

		firstDone := make(chan struct{})
		go func() {
			defer close(firstDone)
			resp, body := postChat(t, proxy, `{"model":"llama3","messages":[]}`, "")
			if resp.StatusCode != http.StatusOK {
				t.Errorf("first status = %d body=%s", resp.StatusCode, body)
			}
		}()
		<-enteredLocal

		secondDone := make(chan struct{})
		var secondResp *http.Response
		var secondBody []byte
		go func() {
			defer close(secondDone)
			secondResp, secondBody = postChat(t, proxy, `{"model":"llama3","messages":[]}`, "")
		}()
		time.Sleep(50 * time.Millisecond)
		close(releaseLocal)
		<-firstDone
		<-secondDone

		if secondResp.StatusCode != http.StatusOK {
			t.Fatalf("second status = %d body=%s", secondResp.StatusCode, secondBody)
		}
		assertAllRouterBlock(t, secondBody, "local", "policy")
		if trCalls.Load() != 0 {
			t.Fatalf("tr calls = %d, want 0", trCalls.Load())
		}
	})

	t.Run("wait expires bursts full", func(t *testing.T) {
		enteredLocal := make(chan struct{})
		releaseLocal := make(chan struct{})
		var enterOnce sync.Once
		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			enterOnce.Do(func() { close(enteredLocal) })
			<-releaseLocal
			writeTestJSON(w, http.StatusOK, map[string]any{"id": "local"})
		})
		tr, trCalls := fakeTR(t)
		proxy := newProxyWithHandlers(t, config.Config{
			TRAPIKey:            "tr-key",
			LocalMaxConcurrency: 1,
			LocalQueueWait:      20 * time.Millisecond,
			BurstOnError:        true,
		}, local, tr)

		firstDone := make(chan struct{})
		go func() {
			defer close(firstDone)
			_, _ = postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, "")
		}()
		<-enteredLocal

		resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		assertAllRouterBlock(t, body, "trustedrouter", "burst-full")
		if trCalls.Load() != 1 {
			t.Fatalf("tr calls = %d, want 1", trCalls.Load())
		}
		close(releaseLocal)
		<-firstDone
	})

	t.Run("cancel while queued does not burst", func(t *testing.T) {
		enteredLocal := make(chan struct{})
		releaseLocal := make(chan struct{})
		var enterOnce sync.Once
		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			enterOnce.Do(func() { close(enteredLocal) })
			<-releaseLocal
			writeTestJSON(w, http.StatusOK, map[string]any{"id": "local"})
		})
		tr, trCalls := fakeTR(t)
		proxy := newProxyWithHandlers(t, config.Config{
			TRAPIKey:            "tr-key",
			LocalMaxConcurrency: 1,
			LocalQueueWait:      500 * time.Millisecond,
			BurstOnError:        true,
		}, local, tr)

		firstDone := make(chan struct{})
		go func() {
			defer close(firstDone)
			_, _ = postChat(t, proxy, `{"model":"llama3","messages":[]}`, "")
		}()
		<-enteredLocal

		ctx, cancel := context.WithCancel(context.Background())
		req := httptest.NewRequest(http.MethodPost, "http://allrouter.test/v1/chat/completions", strings.NewReader(`{"model":"llama3","messages":[]}`)).WithContext(ctx)
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		done := make(chan struct{})
		go func() {
			defer close(done)
			proxy.ServeHTTP(rec, req)
		}()
		time.Sleep(50 * time.Millisecond)
		cancel()
		select {
		case <-done:
		case <-time.After(2 * time.Second):
			t.Fatal("canceled queued request did not return")
		}
		if trCalls.Load() != 0 {
			t.Fatalf("tr calls = %d, want 0", trCalls.Load())
		}
		if got := proxy.stats.burstsFull.Value(); got != 0 {
			t.Fatalf("bursts_full = %d, want 0", got)
		}
		close(releaseLocal)
		<-firstDone
	})
}

func TestLocalConcurrencyCapParallel(t *testing.T) {
	const requests = 16
	var current, maxSeen, served atomic.Int64
	local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		now := current.Add(1)
		updateMax(&maxSeen, now)
		time.Sleep(10 * time.Millisecond)
		current.Add(-1)
		served.Add(1)
		writeTestJSON(w, http.StatusOK, map[string]any{"id": "local"})
	})
	proxy := newProxyWithHandlers(t, config.Config{
		LocalMaxConcurrency: 2,
		LocalQueueWait:      2 * time.Second,
		BurstOnError:        true,
	}, local, nil)

	start := make(chan struct{})
	var wg sync.WaitGroup
	for i := 0; i < requests; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			resp, body := postChat(t, proxy, `{"model":"llama3","messages":[]}`, "")
			if resp.StatusCode != http.StatusOK {
				t.Errorf("status = %d body=%s", resp.StatusCode, body)
			}
		}()
	}
	close(start)
	wg.Wait()
	if got := maxSeen.Load(); got > 2 {
		t.Fatalf("max concurrent local = %d, want <= 2", got)
	}
	if got := served.Load(); got != requests {
		t.Fatalf("served = %d, want %d", got, requests)
	}
}

func TestModelsMergeAndTrustedRouterCache(t *testing.T) {
	var trHits, localHits atomic.Int64
	local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" {
			t.Fatalf("local path = %s", r.URL.Path)
		}
		localHits.Add(1)
		writeTestJSON(w, http.StatusOK, map[string]any{
			"data": []map[string]any{
				{"id": "llama3", "object": "model"},
				{"id": "mistral"},
			},
		})
	})
	tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" {
			t.Fatalf("tr path = %s", r.URL.Path)
		}
		trHits.Add(1)
		writeTestJSON(w, http.StatusOK, map[string]any{
			"data": []map[string]any{
				{"id": "tr/model", "object": "model", "owned_by": "trustedrouter"},
			},
		})
	})
	proxy := newProxyWithHandlers(t, config.Config{
		TRAPIKey:     "tr-key",
		BurstOnError: true,
		Aliases: map[string]string{
			"gpt-4o": "llama3",
		},
	}, local, tr)

	for i := 0; i < 2; i++ {
		resp, body := get(t, proxy, "/v1/models", "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		ids := modelIDs(t, body)
		for _, id := range []string{"tr/model", "llama3", "local/llama3", "mistral", "local/mistral", "gpt-4o"} {
			if !ids[id] {
				t.Fatalf("missing model id %q in %#v", id, ids)
			}
		}
		assertAliasModel(t, body, "gpt-4o", "llama3")
	}
	if trHits.Load() != 1 {
		t.Fatalf("tr hits = %d, want 1", trHits.Load())
	}
	if localHits.Load() != 2 {
		t.Fatalf("local hits = %d, want 2", localHits.Load())
	}
}

func TestModelsTrustedRouterCatalogFallbackAndStale(t *testing.T) {
	var trHits, catalogHits, catalogFail atomic.Int64
	catalog := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" {
			t.Fatalf("catalog path = %s", r.URL.Path)
		}
		if got := r.Header.Get("Authorization"); got != "" {
			t.Fatalf("catalog Authorization = %q, want empty", got)
		}
		catalogHits.Add(1)
		if catalogFail.Load() != 0 {
			writeTestJSON(w, http.StatusInternalServerError, map[string]any{"error": "catalog down"})
			return
		}
		writeTestJSON(w, http.StatusOK, map[string]any{
			"data": []map[string]any{
				{"id": "tr/catalog-model", "object": "model", "owned_by": "trustedrouter"},
			},
		})
	})

	tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" {
			t.Fatalf("tr path = %s", r.URL.Path)
		}
		trHits.Add(1)
		writeTestJSON(w, http.StatusNotFound, map[string]any{
			"error": map[string]any{"message": "not found"},
		})
	})
	proxy := newProxyWithHandlers(t, config.Config{
		TRAPIKey:     "tr-key",
		TRCatalogURL: "http://catalog.test/v1",
		BurstOnError: true,
	}, nil, tr)
	proxy.catalog = &http.Client{Transport: handlerTransport{handler: catalog}}

	for i := 0; i < 2; i++ {
		resp, body := get(t, proxy, "/v1/models", "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		if ids := modelIDs(t, body); !ids["tr/catalog-model"] {
			t.Fatalf("missing catalog model in %#v", ids)
		}
	}
	if trHits.Load() != 1 || catalogHits.Load() != 1 {
		t.Fatalf("cached hits tr=%d catalog=%d, want 1/1", trHits.Load(), catalogHits.Load())
	}

	catalogFail.Store(1)
	proxy.models.mu.Lock()
	proxy.models.expires = time.Now().Add(-time.Second)
	proxy.models.mu.Unlock()

	resp, body := get(t, proxy, "/v1/models", "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("stale status = %d body=%s", resp.StatusCode, body)
	}
	if ids := modelIDs(t, body); !ids["tr/catalog-model"] {
		t.Fatalf("missing stale catalog model in %#v", ids)
	}
	if trHits.Load() != 2 || catalogHits.Load() != 2 {
		t.Fatalf("stale hits tr=%d catalog=%d, want 2/2", trHits.Load(), catalogHits.Load())
	}

	resp, body = get(t, proxy, "/stats", "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("stats status = %d body=%s", resp.StatusCode, body)
	}
	var statsPayload struct {
		CatalogErrors int64 `json:"catalog_errors"`
	}
	if err := json.Unmarshal(body, &statsPayload); err != nil {
		t.Fatalf("stats JSON: %v\n%s", err, body)
	}
	if statsPayload.CatalogErrors != 1 {
		t.Fatalf("catalog_errors = %d, want 1; stats=%s", statsPayload.CatalogErrors, body)
	}
}

func TestModelsEmptyMergeMarshalsEmptyDataArray(t *testing.T) {
	local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" {
			t.Fatalf("local path = %s", r.URL.Path)
		}
		writeTestJSON(w, http.StatusOK, map[string]any{"data": []map[string]any{}})
	})
	proxy := newProxyWithHandlers(t, config.Config{BurstOnError: true}, local, nil)

	resp, body := get(t, proxy, "/v1/models", "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d body=%s", resp.StatusCode, body)
	}
	if bytes.Contains(body, []byte(`"data":null`)) || !bytes.Contains(body, []byte(`"data":[]`)) {
		t.Fatalf("models data should marshal as [] not null: %s", body)
	}
}

func TestStatsEndpointRouteCounters(t *testing.T) {
	local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/chat/completions":
			writeTestJSON(w, http.StatusOK, map[string]any{"id": "chat-local", "choices": []map[string]any{{"message": map[string]any{"content": "ok"}, "finish_reason": "stop"}}})
		case "/v1/embeddings":
			writeTestJSON(w, http.StatusOK, map[string]any{"object": "list", "data": []any{}})
		default:
			t.Fatalf("local path = %s", r.URL.Path)
		}
	})
	tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/messages", "/v1/responses":
			writeTestJSON(w, http.StatusOK, map[string]any{"id": "tr"})
		default:
			t.Fatalf("tr path = %s", r.URL.Path)
		}
	})
	proxy := newProxyWithHandlers(t, config.Config{TRAPIKey: "tr-key", BurstOnError: true}, local, tr)

	if resp, body := postChat(t, proxy, `{"model":"llama3","messages":[]}`, ""); resp.StatusCode != http.StatusOK {
		t.Fatalf("chat status = %d body=%s", resp.StatusCode, body)
	}
	if resp, body := postJSON(t, proxy, embeddingsPath, `{"model":"nomic-embed","input":"hello"}`, ""); resp.StatusCode != http.StatusOK {
		t.Fatalf("embeddings status = %d body=%s", resp.StatusCode, body)
	}
	if resp, body := postJSON(t, proxy, messagesPath, `{"model":"anthropic/claude-haiku-4.5","messages":[]}`, ""); resp.StatusCode != http.StatusOK {
		t.Fatalf("messages status = %d body=%s", resp.StatusCode, body)
	}
	if resp, body := postJSON(t, proxy, responsesPath, `{"model":"openai/gpt-4.1-mini","input":"hello"}`, ""); resp.StatusCode != http.StatusOK {
		t.Fatalf("responses status = %d body=%s", resp.StatusCode, body)
	}

	resp, body := get(t, proxy, "/stats", "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("stats status = %d body=%s", resp.StatusCode, body)
	}
	var payload struct {
		Routes         map[string]int64            `json:"routes"`
		EndpointRoutes map[string]map[string]int64 `json:"endpoint_routes"`
	}
	if err := json.Unmarshal(body, &payload); err != nil {
		t.Fatalf("stats JSON: %v\n%s", err, body)
	}
	if payload.Routes["local"] != 3 || payload.Routes["trustedrouter"] != 1 {
		t.Fatalf("routes = %#v, want local=3 trustedrouter=1", payload.Routes)
	}
	want := map[string]map[string]int64{
		"chat_completions": {"local": 1, "trustedrouter": 0},
		"embeddings":       {"local": 1, "trustedrouter": 0},
		"messages":         {"local": 0, "trustedrouter": 1},
		"responses":        {"local": 1, "trustedrouter": 0},
	}
	for endpoint, routes := range want {
		for route, count := range routes {
			if got := payload.EndpointRoutes[endpoint][route]; got != count {
				t.Fatalf("endpoint_routes[%s][%s] = %d, want %d; payload=%#v", endpoint, route, got, count, payload.EndpointRoutes)
			}
		}
	}
}

func TestMetricsFormatAndValues(t *testing.T) {
	proxy := &Server{
		cfg:     config.Config{Cloud: config.CloudAuto},
		stats:   newStats(),
		savings: newSavingsMeter(""),
		cloud:   newCloudControl(config.CloudAuto),
	}
	proxy.stats.requestsTotal.Add(7)
	proxy.stats.inFlightLocal.Add(2)
	proxy.stats.routes.local.Add(3)
	proxy.stats.routes.tr.Add(4)
	proxy.stats.burstsFull.Add(1)
	proxy.stats.burstsError.Add(2)
	proxy.stats.burstsSkippedUnmapped.Add(3)
	proxy.stats.cloudBlockedBudget.Add(5)
	proxy.stats.cloudBlockedMode.Add(6)
	proxy.savings.RecordLocalUsage(tokenUsage{PromptTokens: 10, CompletionTokens: 20}, priceQuote{
		Reference:               "openai/gpt-4o",
		PromptMicroPerToken:     1,
		CompletionMicroPerToken: 1,
		Priced:                  true,
	})
	proxy.savings.RecordCloudUsage(tokenUsage{PromptTokens: 5, CompletionTokens: 6}, priceQuote{
		Reference:               "openai/gpt-4o",
		PromptMicroPerToken:     2,
		CompletionMicroPerToken: 3,
		Priced:                  true,
	})
	proxy.savings.RecordUnknownUsage()

	resp, body := get(t, proxy, "/metrics", "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("metrics status = %d body=%s", resp.StatusCode, body)
	}
	if got := resp.Header.Get("Content-Type"); !strings.HasPrefix(got, "text/plain; version=0.0.4") {
		t.Fatalf("Content-Type = %q", got)
	}
	if !bytes.Contains(body, []byte("# TYPE allrouter_in_flight_local gauge")) {
		t.Fatalf("metrics missing in-flight gauge TYPE:\n%s", body)
	}
	metrics := parsePromMetrics(t, body)
	assertPromMetric(t, metrics, "allrouter_requests_total", "7")
	assertPromMetric(t, metrics, `allrouter_in_flight_local`, "2")
	assertPromMetric(t, metrics, `allrouter_route_total{route="local"}`, "3")
	assertPromMetric(t, metrics, `allrouter_route_total{route="trustedrouter"}`, "4")
	assertPromMetric(t, metrics, `allrouter_bursts_total{reason="full"}`, "1")
	assertPromMetric(t, metrics, `allrouter_bursts_total{reason="error"}`, "2")
	assertPromMetric(t, metrics, `allrouter_bursts_total{reason="skipped_unmapped"}`, "3")
	assertPromMetric(t, metrics, `allrouter_saved_usd_total`, "0.000030")
	assertPromMetric(t, metrics, `allrouter_cloud_spend_usd_total`, "0.000028")
	assertPromMetric(t, metrics, `allrouter_local_tokens_total{kind="prompt"}`, "10")
	assertPromMetric(t, metrics, `allrouter_local_tokens_total{kind="completion"}`, "20")
	assertPromMetric(t, metrics, `allrouter_usage_unknown_total`, "1")
	assertPromMetric(t, metrics, `allrouter_cloud_blocked_total{reason="budget"}`, "5")
	assertPromMetric(t, metrics, `allrouter_cloud_blocked_total{reason="mode"}`, "6")
}

func TestMetricsTokenGate(t *testing.T) {
	local, _ := fakeLocal(t)
	proxy := newProxyWithHandlers(t, config.Config{
		BurstOnError: true,
		Token:        "secret",
	}, local, nil)

	resp, body := get(t, proxy, "/metrics", "")
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("metrics no auth status = %d body=%s", resp.StatusCode, body)
	}
	resp, body = get(t, proxy, "/metrics", "secret")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("metrics with token status = %d body=%s", resp.StatusCode, body)
	}
	if !bytes.Contains(body, []byte("allrouter_requests_total")) {
		t.Fatalf("metrics body = %s", body)
	}
}

func TestUIServedGateAndOdometer(t *testing.T) {
	local, _ := fakeLocal(t)
	proxy := newProxyWithHandlers(t, config.Config{
		BurstOnError: true,
		Token:        "secret",
	}, local, nil)

	resp, body := get(t, proxy, "/ui", "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("ui shell status = %d body=%s", resp.StatusCode, body)
	}
	if got := resp.Header.Get("Content-Type"); !strings.HasPrefix(got, "text/html") {
		t.Fatalf("Content-Type = %q", got)
	}
	if !bytes.Contains(body, []byte(`id="savings-odometer"`)) {
		t.Fatalf("ui missing savings odometer id")
	}
	for _, want := range []string{
		`id="profiles"`,
		`id="primary-choice"`,
		`id="small-choice"`,
		`id="backup-list"`,
		`id="model-dialog"`,
		`id="model-search"`,
		`id="save-route"`,
		`id="copy-command"`,
		`data-client="codex"`,
		`data-client="chatgpt"`,
	} {
		if !bytes.Contains(body, []byte(want)) {
			t.Fatalf("ui missing AllRouter control %s", want)
		}
	}
	for _, want := range []string{"Small task model", "Zero retention+", "1M context", "Under $1 / M", "wire_api = \\\"responses\\\"", "Ordinary ChatGPT conversations cannot replace"} {
		if !bytes.Contains(body, []byte(want)) {
			t.Fatalf("ui missing model guidance %q", want)
		}
	}
	if len(body) >= 48*1024 {
		t.Fatalf("ui.html is %d bytes, want < 48KB", len(body))
	}
}

func TestCatalogModelOptionExtractsMetadataAndRejectsNonChatModels(t *testing.T) {
	valid := map[string]any{
		"id":             "openai/gpt-oss-120b",
		"name":           "OpenAI: gpt-oss-120b",
		"context_length": float64(131072),
		"pricing": map[string]any{
			"prompt":     "0.00000003885",
			"completion": "0.0000001785",
		},
		"architecture": map[string]any{"modality": "text->text"},
		"trustedrouter": map[string]any{
			"provider":           "openai",
			"supports_chat":      true,
			"privacy_tier":       float64(3),
			"privacy_tier_label": "Confidential + E2EE",
			"route_kind":         "model",
			"open_weights":       true,
			"prompt_price_microdollars_per_million_tokens":     float64(38850),
			"completion_price_microdollars_per_million_tokens": float64(178500),
			"endpoints": []any{
				map[string]any{"provider": "cerebras"},
				map[string]any{"provider": "tinfoil"},
				map[string]any{"provider": "cerebras"},
			},
		},
	}
	option, ok := catalogModelOption(valid)
	if !ok {
		t.Fatal("chat model was rejected")
	}
	if option.ID != "openai/gpt-oss-120b" ||
		option.Name != "OpenAI: gpt-oss-120b" ||
		option.ContextLength != 131072 ||
		option.InputPriceMicrodollarsPerMillion != 38850 ||
		option.OutputPriceMicrodollarsPerMillion != 178500 ||
		option.PrivacyTier != 3 ||
		option.PrivacyLabel != "Confidential + E2EE" ||
		!option.OpenWeights ||
		option.ProviderCount != 2 ||
		option.Managed {
		t.Fatalf("catalog option = %#v", option)
	}

	tests := []struct {
		name  string
		model map[string]any
	}{
		{
			name: "explicit non-chat",
			model: map[string]any{
				"id":            "cohere/embed-v4",
				"trustedrouter": map[string]any{"supports_chat": false},
			},
		},
		{
			name: "embedding modality",
			model: map[string]any{
				"id":           "legacy/embedding",
				"architecture": map[string]any{"modality": "text->embedding"},
			},
		},
		{
			name: "hidden",
			model: map[string]any{
				"id":            "trustedrouter/hidden",
				"trustedrouter": map[string]any{"supports_chat": true, "configuration_hidden": true},
			},
		},
		{
			name: "internal",
			model: map[string]any{
				"id":            "trustedrouter/internal",
				"trustedrouter": map[string]any{"supports_chat": true, "internal_only": true},
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got, ok := catalogModelOption(tt.model); ok {
				t.Fatalf("catalogModelOption() = %#v, true; want rejected", got)
			}
		})
	}
}

func TestRecommendedRouteProfilesUseOnlyAvailableChatModels(t *testing.T) {
	available := []string{
		"trustedrouter/auto",
		"trustedrouter/fast",
		"trustedrouter/cheap",
		"trustedrouter/zdr",
		"trustedrouter/e2e",
		"trustedrouter/trusted",
		"moonshotai/kimi-k3.1-pro",
		"z-ai/glm-5.4",
		"z-ai/glm-5.3-flash",
		"deepseek/deepseek-v4.1-flash-1214",
	}
	profiles := recommendedRouteProfiles(available)
	if len(profiles) != 5 {
		t.Fatalf("profiles = %#v, want five complete profiles", profiles)
	}
	known := make(map[string]bool, len(available))
	for _, id := range available {
		known[id] = true
	}
	for _, profile := range profiles {
		if !known[profile.PrimaryModel] || !known[profile.SmallModel] {
			t.Fatalf("profile references unavailable role model: %#v", profile)
		}
		if len(profile.BackupModels) == 0 {
			t.Fatalf("profile has no backup: %#v", profile)
		}
		for _, backup := range profile.BackupModels {
			if !known[backup] {
				t.Fatalf("profile references unavailable backup %q: %#v", backup, profile)
			}
		}
	}
	// The backup must be a different pool that is at least as private.
	// "trustedrouter/confidential" is another name for "trustedrouter/e2e", and
	// "trustedrouter/trusted" is the stricter confidential-compute pool.
	e2e := profiles[len(profiles)-1]
	if e2e.ID != "e2e" || !reflect.DeepEqual(e2e.BackupModels, []string{"trustedrouter/trusted"}) {
		t.Fatalf("e2e profile = %#v", e2e)
	}

	limited := recommendedRouteProfiles([]string{"trustedrouter/cheap"})
	if len(limited) != 1 || limited[0].ID != "economy" || limited[0].SmallModel != "trustedrouter/cheap" || len(limited[0].BackupModels) != 0 {
		t.Fatalf("limited profiles = %#v", limited)
	}
}

func TestBackupConfigPersistsAndAppliesImmediately(t *testing.T) {
	var (
		forwardedMu sync.Mutex
		forwarded   [][]byte
	)
	tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		forwardedMu.Lock()
		forwarded = append(forwarded, body)
		forwardedMu.Unlock()
		writeTestJSON(w, http.StatusOK, map[string]any{"id": "tr"})
	})
	configFile := filepath.Join(t.TempDir(), "runtime", "config.json")
	proxy := newProxyWithHandlers(t, config.Config{
		TRAPIKey:     "tr-key",
		BurstOnError: true,
		Token:        "secret",
		Preset:       config.PresetBackupRouter,
		BackupModels: []string{"moonshotai/kimi-k3", "z-ai/glm-5.2"},
		ConfigFile:   configFile,
	}, nil, tr)
	setCatalogModels(proxy,
		map[string]any{"id": "moonshotai/kimi-k3"},
		map[string]any{"id": "z-ai/glm-5.2"},
		map[string]any{"id": "deepseek/deepseek-v4"},
	)

	resp, body := get(t, proxy, backupConfigPath, "")
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("unauthorized config status = %d body=%s", resp.StatusCode, body)
	}
	resp, body = get(t, proxy, backupConfigPath, "secret")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("config GET status = %d body=%s", resp.StatusCode, body)
	}
	var initial backupConfigResponse
	if err := json.Unmarshal(body, &initial); err != nil {
		t.Fatalf("decode config GET: %v", err)
	}
	if initial.PrimaryModelSource != "Claude Code request" || len(initial.AvailableModels) != 3 || !initial.PersistenceEnabled {
		t.Fatalf("config GET = %#v", initial)
	}

	wantModels := []string{"deepseek/deepseek-v4", "z-ai/glm-5.2"}
	resp, body = putJSON(t, proxy, backupConfigPath, `{"backup_models":["deepseek/deepseek-v4","z-ai/glm-5.2"]}`, "secret")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("config PUT status = %d body=%s", resp.StatusCode, body)
	}
	stored, found, err := config.LoadRuntimeConfig(configFile)
	if err != nil || !found || !reflect.DeepEqual(stored, wantModels) {
		t.Fatalf("persisted config = %q, %t, %v; want %q, true, nil", stored, found, err, wantModels)
	}

	resp, body = postChat(t, proxy, `{"model":"anthropic/claude-sonnet-5","messages":[]}`, "secret")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("chat status = %d body=%s", resp.StatusCode, body)
	}
	forwardedMu.Lock()
	gotForwarded := append([]byte(nil), forwarded[len(forwarded)-1]...)
	forwardedMu.Unlock()
	var request struct {
		Model  string   `json:"model"`
		Models []string `json:"models"`
	}
	if err := json.Unmarshal(gotForwarded, &request); err != nil {
		t.Fatalf("decode forwarded request: %v\n%s", err, gotForwarded)
	}
	if request.Model != "anthropic/claude-sonnet-5" || !reflect.DeepEqual(request.Models, wantModels) {
		t.Fatalf("forwarded route = model %q models %q", request.Model, request.Models)
	}

	resp, body = get(t, proxy, "/healthz", "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("health status = %d body=%s", resp.StatusCode, body)
	}
	var health struct {
		BackupModels []string `json:"backup_models"`
	}
	if err := json.Unmarshal(body, &health); err != nil || !reflect.DeepEqual(health.BackupModels, wantModels) {
		t.Fatalf("health backup models = %q, decode error = %v", health.BackupModels, err)
	}
}

func TestBackupConfigRejectsInvalidUpdatesWithoutChangingLiveRoute(t *testing.T) {
	tr, _ := fakeTR(t)
	proxy := newProxyWithHandlers(t, config.Config{
		TRAPIKey:     "tr-key",
		BurstOnError: true,
		Token:        "secret",
		Preset:       config.PresetBackupRouter,
		BackupModels: []string{"moonshotai/kimi-k3"},
		ConfigFile:   filepath.Join(t.TempDir(), "config.json"),
	}, nil, tr)
	setCatalogModels(proxy,
		map[string]any{"id": "moonshotai/kimi-k3"},
		map[string]any{"id": "z-ai/glm-5.2"},
		map[string]any{
			"id":            "cohere/embed-v4",
			"trustedrouter": map[string]any{"supports_chat": false},
		},
		map[string]any{
			"id":            "trustedrouter/internal",
			"trustedrouter": map[string]any{"supports_chat": true, "internal_only": true},
		},
	)

	tests := []struct {
		name string
		body string
		code string
	}{
		{name: "empty", body: `{"backup_models":[]}`, code: "backup_models_required"},
		{name: "unknown", body: `{"backup_models":["unknown/model"]}`, code: "unknown_model"},
		{name: "embedding", body: `{"backup_models":["cohere/embed-v4"]}`, code: "unknown_model"},
		{name: "internal", body: `{"backup_models":["trustedrouter/internal"]}`, code: "unknown_model"},
		{name: "local", body: `{"backup_models":["local/qwen"]}`, code: "invalid_backup_models"},
		{name: "duplicate", body: `{"backup_models":["z-ai/glm-5.2","z-ai/glm-5.2"]}`, code: "invalid_backup_models"},
		{name: "unknown field", body: `{"backup_models":["z-ai/glm-5.2"],"token":"leak"}`, code: "invalid_config"},
		{name: "multiple values", body: `{"backup_models":["z-ai/glm-5.2"]} {}`, code: "invalid_config"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			resp, body := putJSON(t, proxy, backupConfigPath, tt.body, "secret")
			if resp.StatusCode != http.StatusBadRequest {
				t.Fatalf("status = %d body=%s", resp.StatusCode, body)
			}
			var payload struct {
				Error struct {
					Code string `json:"code"`
				} `json:"error"`
			}
			if err := json.Unmarshal(body, &payload); err != nil || payload.Error.Code != tt.code {
				t.Fatalf("error payload = %#v, decode error = %v", payload, err)
			}
			if got := proxy.currentBackupModels(); !reflect.DeepEqual(got, []string{"moonshotai/kimi-k3"}) {
				t.Fatalf("live models changed after rejected update: %q", got)
			}
		})
	}
}

func TestBackupConfigPersistenceFailureDoesNotChangeLiveRoute(t *testing.T) {
	tr, _ := fakeTR(t)
	parent := filepath.Join(t.TempDir(), "not-a-directory")
	if err := os.WriteFile(parent, []byte("block"), 0o600); err != nil {
		t.Fatalf("write blocking file: %v", err)
	}
	proxy := newProxyWithHandlers(t, config.Config{
		TRAPIKey:     "tr-key",
		BurstOnError: true,
		Preset:       config.PresetBackupRouter,
		BackupModels: []string{"moonshotai/kimi-k3"},
		ConfigFile:   filepath.Join(parent, "config.json"),
	}, nil, tr)
	setCatalogModels(proxy,
		map[string]any{"id": "moonshotai/kimi-k3"},
		map[string]any{"id": "z-ai/glm-5.2"},
	)

	resp, body := putJSON(t, proxy, backupConfigPath, `{"backup_models":["z-ai/glm-5.2"]}`, "")
	if resp.StatusCode != http.StatusInternalServerError {
		t.Fatalf("status = %d body=%s", resp.StatusCode, body)
	}
	if got := proxy.currentBackupModels(); !reflect.DeepEqual(got, []string{"moonshotai/kimi-k3"}) {
		t.Fatalf("live models changed after persistence failure: %q", got)
	}
}

func TestBackupConfigConcurrentUpdatesAndRequests(t *testing.T) {
	tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		writeTestJSON(w, http.StatusOK, map[string]any{"id": "tr"})
	})
	proxy := newProxyWithHandlers(t, config.Config{
		TRAPIKey:     "tr-key",
		BurstOnError: true,
		Preset:       config.PresetBackupRouter,
		BackupModels: []string{"moonshotai/kimi-k3"},
		ConfigFile:   filepath.Join(t.TempDir(), "config.json"),
	}, nil, tr)
	setCatalogModels(proxy,
		map[string]any{"id": "moonshotai/kimi-k3"},
		map[string]any{"id": "z-ai/glm-5.2"},
	)

	var wait sync.WaitGroup
	errs := make(chan string, 50)
	for index := 0; index < 25; index++ {
		model := "moonshotai/kimi-k3"
		if index%2 == 1 {
			model = "z-ai/glm-5.2"
		}
		wait.Add(2)
		go func() {
			defer wait.Done()
			req := httptest.NewRequest(http.MethodPut, "http://allrouter.test"+backupConfigPath, strings.NewReader(`{"backup_models":["`+model+`"]}`))
			req.Header.Set("Content-Type", "application/json")
			rec := httptest.NewRecorder()
			proxy.ServeHTTP(rec, req)
			if rec.Code != http.StatusOK {
				errs <- fmt.Sprintf("PUT status %d: %s", rec.Code, rec.Body.String())
			}
		}()
		go func() {
			defer wait.Done()
			req := httptest.NewRequest(http.MethodPost, "http://allrouter.test"+chatCompletionsPath, strings.NewReader(`{"model":"anthropic/claude-sonnet-5","messages":[]}`))
			req.Header.Set("Content-Type", "application/json")
			rec := httptest.NewRecorder()
			proxy.ServeHTTP(rec, req)
			if rec.Code != http.StatusOK {
				errs <- fmt.Sprintf("chat status %d: %s", rec.Code, rec.Body.String())
			}
		}()
	}
	wait.Wait()
	close(errs)
	for message := range errs {
		t.Error(message)
	}
	got := proxy.currentBackupModels()
	if len(got) != 1 || (got[0] != "moonshotai/kimi-k3" && got[0] != "z-ai/glm-5.2") {
		t.Fatalf("final backup models = %q", got)
	}
}

func TestRecentRingBoundedAndPopulated(t *testing.T) {
	local, _ := fakeLocal(t)
	proxy := newProxyWithHandlers(t, config.Config{BurstOnError: true}, local, nil)

	for i := 0; i < recentDecisionCap+5; i++ {
		resp, body := postChat(t, proxy, `{"model":"llama3","messages":[]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("chat %d status = %d body=%s", i, resp.StatusCode, body)
		}
	}

	resp, body := get(t, proxy, "/stats", "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("stats status = %d body=%s", resp.StatusCode, body)
	}
	var payload struct {
		Recent []recentDecision `json:"recent"`
	}
	if err := json.Unmarshal(body, &payload); err != nil {
		t.Fatalf("stats JSON: %v\n%s", err, body)
	}
	if len(payload.Recent) != recentDecisionCap {
		t.Fatalf("recent length = %d, want %d", len(payload.Recent), recentDecisionCap)
	}
	first := payload.Recent[0]
	if first.Path != chatCompletionsPath || first.Route != "local" || first.Reason != "policy" || first.Status != http.StatusOK {
		t.Fatalf("recent[0] = %#v", first)
	}
	if first.At == "" {
		t.Fatalf("recent[0] missing timestamp: %#v", first)
	}
}

func TestSavingsPricingPrecedence(t *testing.T) {
	t.Parallel()

	proxy := &Server{
		cfg: config.Config{
			SavingsReference: "openai/reference",
			Cloud:            config.CloudAuto,
		},
		stats:   newStats(),
		savings: newSavingsMeter(""),
		cloud:   newCloudControl(config.CloudAuto),
	}
	setCatalogModels(proxy,
		pricedModel("openai/alias", "0.000010", "0.000020"),
		pricedModel("openai/request", "0.000030", "0.000040"),
		pricedModel("openai/reference", "0.000050", "0.000060"),
	)

	tests := []struct {
		name     string
		decision policy.Decision
		wantRef  string
		wantCost int64
	}{
		{
			name: "alias key wins",
			decision: policy.Decision{
				AliasKey: "openai/alias",
				View:     policy.RequestView{Model: "openai/request"},
			},
			wantRef:  "openai/alias",
			wantCost: 10*10 + 5*20,
		},
		{
			name: "requested known model wins over reference",
			decision: policy.Decision{
				View: policy.RequestView{Model: "openai/request"},
			},
			wantRef:  "openai/request",
			wantCost: 10*30 + 5*40,
		},
		{
			name: "reference used when requested model lacks price",
			decision: policy.Decision{
				View: policy.RequestView{Model: "local-native"},
			},
			wantRef:  "openai/reference",
			wantCost: 10*50 + 5*60,
		},
		{
			name: "tokens only without price anchor",
			decision: policy.Decision{
				View: policy.RequestView{Model: "local-native"},
			},
			wantRef:  "",
			wantCost: 0,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if tt.wantRef == "" {
				proxy.cfg.SavingsReference = ""
			} else {
				proxy.cfg.SavingsReference = "openai/reference"
			}
			quote := proxy.localSavingsPrice(context.Background(), tt.decision)
			if quote.Reference != tt.wantRef {
				t.Fatalf("reference = %q, want %q", quote.Reference, tt.wantRef)
			}
			if got := quote.costMicro(tokenUsage{PromptTokens: 10, CompletionTokens: 5}); got != tt.wantCost {
				t.Fatalf("cost = %d, want %d", got, tt.wantCost)
			}
		})
	}
}

func TestSavingsStateRoundTripCorruptRecoveryAndAtomicWrite(t *testing.T) {
	t.Parallel()

	now := time.Date(2026, 7, 5, 12, 0, 0, 0, time.UTC)
	file := filepath.Join(t.TempDir(), "state", "state.json")
	meter := newSavingsMeterForTest(file, func() time.Time { return now })
	meter.RecordLocalUsage(tokenUsage{PromptTokens: 10, CompletionTokens: 5}, priceQuote{
		Reference:               "openai/gpt-4o",
		PromptMicroPerToken:     2,
		CompletionMicroPerToken: 4,
		Priced:                  true,
	})
	meter.RecordCloudUsage(tokenUsage{PromptTokens: 3, CompletionTokens: 2}, priceQuote{
		Reference:               "openai/gpt-4o",
		PromptMicroPerToken:     10,
		CompletionMicroPerToken: 20,
		Priced:                  true,
	})
	if err := meter.FlushIfDirty(); err != nil {
		t.Fatalf("FlushIfDirty() error = %v", err)
	}
	if matches, err := filepath.Glob(filepath.Join(filepath.Dir(file), ".state-*.tmp")); err != nil || len(matches) != 0 {
		t.Fatalf("temp files = %#v err=%v", matches, err)
	}

	loaded := newSavingsMeterForTest(file, func() time.Time { return now })
	if loaded.state.SavedUSDMicro != 40 || loaded.state.CloudSpendUSDMicro != 70 {
		t.Fatalf("loaded state = %#v", loaded.state)
	}
	if loaded.TodayCloudSpendMicro(now) != 70 {
		t.Fatalf("today cloud spend = %d, want 70", loaded.TodayCloudSpendMicro(now))
	}

	if err := os.WriteFile(file, []byte(`{`), 0o600); err != nil {
		t.Fatalf("write corrupt state: %v", err)
	}
	corrupt := newSavingsMeterForTest(file, func() time.Time { return now.Add(time.Hour) })
	if corrupt.state.SavedUSDMicro != 0 || corrupt.state.Since.IsZero() {
		t.Fatalf("corrupt recovery state = %#v", corrupt.state)
	}
}

func TestBudgetArithmeticRetryAfterAndModeToggle(t *testing.T) {
	t.Parallel()

	now := time.Date(2026, 7, 5, 23, 59, 59, 500_000_000, time.UTC)
	meter := newSavingsMeterForTest("", func() time.Time { return now })
	meter.RecordCloudUsage(tokenUsage{PromptTokens: 10}, priceQuote{
		Reference:           "openai/gpt-4o",
		PromptMicroPerToken: 1,
		Priced:              true,
	})
	if !meter.BudgetExhausted(10, now) {
		t.Fatal("budget should be exhausted at the cap")
	}
	if got := retryAfterUTCMidnight(now); got != 1 {
		t.Fatalf("Retry-After = %d, want 1", got)
	}

	control := newCloudControl(config.CloudExplicit)
	if got := control.EffectiveMode(); got != config.CloudExplicit {
		t.Fatalf("initial mode = %s", got)
	}
	if got := control.ToggleCloud(); got != config.CloudOff {
		t.Fatalf("after disable mode = %s", got)
	}
	if got := control.ToggleCloud(); got != config.CloudExplicit {
		t.Fatalf("after restore mode = %s", got)
	}
}

func TestStreamingLocalUsageSavingsAndStreamOptions(t *testing.T) {
	var localBody []byte
	local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		localBody, _ = io.ReadAll(r.Body)
		var payload struct {
			StreamOptions struct {
				IncludeUsage bool `json:"include_usage"`
			} `json:"stream_options"`
		}
		if err := json.Unmarshal(localBody, &payload); err != nil {
			t.Fatalf("local body JSON: %v\n%s", err, localBody)
		}
		if !payload.StreamOptions.IncludeUsage {
			t.Fatalf("stream_options.include_usage missing in %s", localBody)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"model\":\"llama3\",\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"))
		_, _ = w.Write([]byte("data: {\"model\":\"llama3\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5}}\n\n"))
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
	})
	proxy := newProxyWithHandlers(t, config.Config{
		TRAPIKey:     "tr-key",
		BurstOnError: true,
		Aliases:      map[string]string{"openai/gpt-4o": "llama3"},
	}, local, nil)
	setCatalogModels(proxy, pricedModel("openai/gpt-4o", "0.000001", "0.000002"))

	resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","stream":true,"messages":[]}`, "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d body=%s", resp.StatusCode, body)
	}
	if got := resp.Header.Get("X-AllRouter-Saved-USD"); got == "" {
		t.Fatal("missing X-AllRouter-Saved-USD")
	}
	statsResp, statsBody := get(t, proxy, "/stats", "")
	if statsResp.StatusCode != http.StatusOK {
		t.Fatalf("stats status = %d body=%s", statsResp.StatusCode, statsBody)
	}
	var statsPayload struct {
		Savings struct {
			SavedUSD              float64          `json:"saved_usd"`
			LocalTokensPrompt     int64            `json:"local_tokens_prompt"`
			LocalTokensCompletion int64            `json:"local_tokens_completion"`
			References            map[string]int64 `json:"references"`
		} `json:"savings"`
	}
	if err := json.Unmarshal(statsBody, &statsPayload); err != nil {
		t.Fatalf("stats JSON: %v\n%s", err, statsBody)
	}
	if statsPayload.Savings.SavedUSD != 0.00002 || statsPayload.Savings.LocalTokensPrompt != 10 || statsPayload.Savings.LocalTokensCompletion != 5 {
		t.Fatalf("savings stats = %#v body=%s", statsPayload.Savings, statsBody)
	}
	if statsPayload.Savings.References["openai/gpt-4o"] != 1 {
		t.Fatalf("references = %#v", statsPayload.Savings.References)
	}
}

func TestCatalogPriceSurvivesCanceledRequestContext(t *testing.T) {
	t.Parallel()

	// Pricing happens after the response is served, when the request context is
	// often already canceled. With a COLD cache the catalog fetch must still
	// succeed (detached context), or the first request records unpriced.
	catalog := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		writeTestJSON(w, http.StatusOK, map[string]any{
			"data": []map[string]any{
				{"id": "openai/gpt-4o", "pricing": map[string]any{"prompt": "0.000001", "completion": "0.000002"}},
			},
		})
	})
	proxy := newProxyWithHandlers(t, config.Config{
		TRCatalogURL: "http://catalog.test/v1",
		BurstOnError: true,
	}, nil, nil)
	proxy.catalog = &http.Client{Transport: handlerTransport{handler: catalog}}

	ctx, cancel := context.WithCancel(context.Background())
	cancel() // the client is gone before pricing runs

	quote := proxy.localSavingsPrice(ctx, policy.Decision{
		AliasKey: "openai/gpt-4o",
		View:     policy.RequestView{Model: "openai/gpt-4o"},
	})
	if !quote.Priced || quote.Reference != "openai/gpt-4o" {
		t.Fatalf("quote = %+v, want priced via openai/gpt-4o despite canceled context", quote)
	}
}

func TestWarmPricingCatalog(t *testing.T) {
	t.Parallel()

	t.Run("no-op without pricing config", func(t *testing.T) {
		t.Parallel()
		var hits atomic.Int64
		catalog := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			hits.Add(1)
			writeTestJSON(w, http.StatusOK, map[string]any{"data": []map[string]any{}})
		})
		proxy := newProxyWithHandlers(t, config.Config{
			TRCatalogURL: "http://catalog.test/v1",
			BurstOnError: true,
		}, nil, nil)
		proxy.catalog = &http.Client{Transport: handlerTransport{handler: catalog}}
		proxy.WarmPricingCatalog()
		if hits.Load() != 0 {
			t.Fatalf("catalog hits = %d, want 0 (no savings reference or aliases)", hits.Load())
		}
	})

	t.Run("retries once then caches", func(t *testing.T) {
		t.Parallel()
		var hits atomic.Int64
		catalog := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if hits.Add(1) == 1 {
				writeTestJSON(w, http.StatusInternalServerError, map[string]any{"error": "catalog down"})
				return
			}
			writeTestJSON(w, http.StatusOK, map[string]any{
				"data": []map[string]any{
					{"id": "openai/ref", "pricing": map[string]any{"prompt": "0.000001", "completion": "0.000002"}},
				},
			})
		})
		proxy := newProxyWithHandlers(t, config.Config{
			TRCatalogURL:     "http://catalog.test/v1",
			BurstOnError:     true,
			SavingsReference: "openai/ref",
		}, nil, nil)
		proxy.catalog = &http.Client{Transport: handlerTransport{handler: catalog}}
		proxy.warmRetryDelay = 10 * time.Millisecond

		proxy.WarmPricingCatalog()
		if hits.Load() != 2 {
			t.Fatalf("catalog hits = %d, want 2 (fail then retry)", hits.Load())
		}

		// The warm result must serve pricing from cache: no further fetches.
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		quote := proxy.localSavingsPrice(ctx, policy.Decision{View: policy.RequestView{Model: "local-native"}})
		if !quote.Priced || quote.Reference != "openai/ref" {
			t.Fatalf("quote = %+v, want priced via openai/ref from warm cache", quote)
		}
		if hits.Load() != 2 {
			t.Fatalf("catalog hits after pricing = %d, want 2 (cache hit)", hits.Load())
		}
	})
}

func TestFirstRequestAfterStartupIsPriced(t *testing.T) {
	// Regression: the very first chat request after startup, with a COLD
	// catalog cache (no /v1/models warm-up call), must still be priced.
	local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"model\":\"llama3\",\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"))
		_, _ = w.Write([]byte("data: {\"model\":\"llama3\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5}}\n\n"))
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
	})
	catalog := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		writeTestJSON(w, http.StatusOK, map[string]any{
			"data": []map[string]any{
				{"id": "openai/gpt-4o", "pricing": map[string]any{"prompt": "0.000001", "completion": "0.000002"}},
			},
		})
	})
	proxy := newProxyWithHandlers(t, config.Config{
		TRCatalogURL: "http://catalog.test/v1",
		BurstOnError: true,
		Aliases:      map[string]string{"openai/gpt-4o": "llama3"},
	}, local, nil)
	proxy.catalog = &http.Client{Transport: handlerTransport{handler: catalog}}

	resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","stream":true,"messages":[]}`, "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d body=%s", resp.StatusCode, body)
	}
	proxy.pricer.wait()
	statsResp, statsBody := get(t, proxy, "/stats", "")
	if statsResp.StatusCode != http.StatusOK {
		t.Fatalf("stats status = %d body=%s", statsResp.StatusCode, statsBody)
	}
	var statsPayload struct {
		Savings struct {
			SavedUSD   float64          `json:"saved_usd"`
			References map[string]int64 `json:"references"`
		} `json:"savings"`
	}
	if err := json.Unmarshal(statsBody, &statsPayload); err != nil {
		t.Fatalf("stats JSON: %v\n%s", err, statsBody)
	}
	if statsPayload.Savings.SavedUSD <= 0 || statsPayload.Savings.References["openai/gpt-4o"] != 1 {
		t.Fatalf("first request was not priced: %#v body=%s", statsPayload.Savings, statsBody)
	}
}

func TestStreamUsageUnknownAndTokensOnly(t *testing.T) {
	local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n"))
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
	})
	proxy := newProxyWithHandlers(t, config.Config{BurstOnError: true}, local, nil)

	resp, body := postChat(t, proxy, `{"model":"llama3","stream":true,"messages":[]}`, "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d body=%s", resp.StatusCode, body)
	}
	statsResp, statsBody := get(t, proxy, "/stats", "")
	if statsResp.StatusCode != http.StatusOK {
		t.Fatalf("stats status = %d body=%s", statsResp.StatusCode, statsBody)
	}
	var statsPayload struct {
		Savings struct {
			SavedUSD          float64 `json:"saved_usd"`
			UsageUnknownTotal int64   `json:"usage_unknown_total"`
		} `json:"savings"`
	}
	if err := json.Unmarshal(statsBody, &statsPayload); err != nil {
		t.Fatalf("stats JSON: %v\n%s", err, statsBody)
	}
	if statsPayload.Savings.UsageUnknownTotal != 1 || statsPayload.Savings.SavedUSD != 0 {
		t.Fatalf("savings = %#v body=%s", statsPayload.Savings, statsBody)
	}
}

func TestCloudModesExplicitAndOff(t *testing.T) {
	t.Run("explicit blocks automatic burst but allows provider cloud", func(t *testing.T) {
		enteredLocal := make(chan struct{})
		releaseLocal := make(chan struct{})
		var enterOnce sync.Once
		local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			enterOnce.Do(func() { close(enteredLocal) })
			<-releaseLocal
			writeTestJSON(w, http.StatusOK, map[string]any{"id": "local"})
		})
		var trCalls atomic.Int64
		tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			trCalls.Add(1)
			writeTestJSON(w, http.StatusOK, map[string]any{"id": "tr"})
		})
		proxy := newProxyWithHandlers(t, config.Config{
			TRAPIKey:            "tr-key",
			LocalMaxConcurrency: 1,
			BurstOnError:        true,
			Cloud:               config.CloudExplicit,
		}, local, tr)

		firstDone := make(chan struct{})
		go func() {
			defer close(firstDone)
			_, _ = postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, "")
		}()
		<-enteredLocal
		resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","messages":[]}`, "")
		if resp.StatusCode != http.StatusTooManyRequests {
			t.Fatalf("automatic burst status = %d body=%s", resp.StatusCode, body)
		}
		if trCalls.Load() != 0 {
			t.Fatalf("tr calls after blocked burst = %d, want 0", trCalls.Load())
		}
		close(releaseLocal)
		<-firstDone

		resp, body = postChat(t, proxy, `{"model":"openai/gpt-4o","provider":{"order":["openai"]},"messages":[]}`, "")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("explicit cloud status = %d body=%s", resp.StatusCode, body)
		}
		if trCalls.Load() != 1 {
			t.Fatalf("tr calls = %d, want 1", trCalls.Load())
		}
		if got := proxy.stats.cloudBlockedMode.Value(); got != 1 {
			t.Fatalf("cloud_blocked_mode = %d, want 1", got)
		}
	})

	t.Run("off blocks explicit cloud", func(t *testing.T) {
		local, _ := fakeLocal(t)
		tr, trCalls := fakeTR(t)
		proxy := newProxyWithHandlers(t, config.Config{
			TRAPIKey:     "tr-key",
			BurstOnError: true,
			Cloud:        config.CloudOff,
		}, local, tr)
		resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","provider":{"order":["openai"]},"messages":[]}`, "")
		if resp.StatusCode != http.StatusForbidden {
			t.Fatalf("status = %d body=%s", resp.StatusCode, body)
		}
		if !bytes.Contains(body, []byte("cloud disabled by -cloud=off")) {
			t.Fatalf("body = %s", body)
		}
		if trCalls.Load() != 0 {
			t.Fatalf("tr calls = %d, want 0", trCalls.Load())
		}
	})
}

func TestCloudBudgetBlocksSecondSend(t *testing.T) {
	tr := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		writeTestJSON(w, http.StatusOK, map[string]any{
			"id":    "tr",
			"model": "openai/gpt-4o",
			"usage": map[string]any{"prompt_tokens": 10, "completion_tokens": 0},
		})
	})
	proxy := newProxyWithHandlers(t, config.Config{
		TRAPIKey:           "tr-key",
		BurstOnError:       true,
		MaxCloudSpendMicro: 1,
	}, nil, tr)
	setCatalogModels(proxy, pricedModel("openai/gpt-4o", "0.000001", "0.000001"))

	resp, body := postChat(t, proxy, `{"model":"openai/gpt-4o","provider":{"order":["openai"]},"messages":[]}`, "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("first status = %d body=%s", resp.StatusCode, body)
	}
	resp, body = postChat(t, proxy, `{"model":"openai/gpt-4o","provider":{"order":["openai"]},"messages":[]}`, "")
	if resp.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("second status = %d body=%s", resp.StatusCode, body)
	}
	if resp.Header.Get("Retry-After") == "" {
		t.Fatal("missing Retry-After")
	}
	if !bytes.Contains(body, []byte("cloud_budget_exhausted")) || !bytes.Contains(body, []byte("raise it with -max-cloud-spend")) {
		t.Fatalf("body = %s", body)
	}
	if got := proxy.stats.cloudBlockedBudget.Value(); got != 1 {
		t.Fatalf("cloud_blocked_budget = %d, want 1", got)
	}
}

func TestAllRouterJSONInjectionAbsentForStreaming(t *testing.T) {
	local := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var view struct {
			Stream bool `json:"stream"`
		}
		_ = json.NewDecoder(r.Body).Decode(&view)
		if view.Stream {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: {\"id\":\"local\"}\n\n"))
			return
		}
		writeTestJSON(w, http.StatusOK, map[string]any{"id": "local"})
	})
	proxy := newProxyWithHandlers(t, config.Config{BurstOnError: true}, local, nil)

	_, body := postChat(t, proxy, `{"model":"llama3","messages":[]}`, "")
	assertAllRouterBlock(t, body, "local", "policy")

	_, streamBody := postChat(t, proxy, `{"model":"llama3","stream":true,"messages":[]}`, "")
	if bytes.Contains(streamBody, []byte("allrouter")) {
		t.Fatalf("stream response contains allrouter block: %s", streamBody)
	}
}

func TestAcceptEncodingDroppedAndInjectedJSONIsPlaintext(t *testing.T) {
	proxy := newProxyWithTransports(t, config.Config{
		LocalURL:     "http://local.test",
		BurstOnError: true,
	}, roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if got := r.Header.Get("Accept-Encoding"); got != "" {
			t.Fatalf("Accept-Encoding reached local transport: %q", got)
		}
		var compressed bytes.Buffer
		gz := gzip.NewWriter(&compressed)
		_, _ = gz.Write([]byte(`{"id":"local"}`))
		_ = gz.Close()
		decoded, err := gzip.NewReader(bytes.NewReader(compressed.Bytes()))
		if err != nil {
			t.Fatalf("gzip.NewReader() error = %v", err)
		}
		return &http.Response{
			StatusCode: http.StatusOK,
			Status:     "200 OK",
			Header:     http.Header{"Content-Type": {"application/json"}},
			Body: readCloser{
				Reader: decoded,
				Closer: decoded,
			},
			Request: r,
		}, nil
	}), nil)
	resp, body := postChatWithHeaders(t, proxy, `{"model":"llama3","messages":[]}`, http.Header{
		"Accept-Encoding": {"gzip"},
	})
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d body=%s", resp.StatusCode, body)
	}
	if got := resp.Header.Get("Content-Encoding"); got != "" {
		t.Fatalf("Content-Encoding = %q, want identity", got)
	}
	assertAllRouterBlock(t, body, "local", "policy")
}

func TestTokenAuth(t *testing.T) {
	local, _ := fakeLocal(t)
	proxy := newProxyWithHandlers(t, config.Config{
		BurstOnError: true,
		Token:        "secret",
	}, local, nil)

	resp, body := postChat(t, proxy, `{"model":"llama3","messages":[]}`, "")
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("no auth status = %d body=%s", resp.StatusCode, body)
	}
	resp, body = postChat(t, proxy, `{"model":"llama3","messages":[]}`, "wrong")
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("wrong auth status = %d body=%s", resp.StatusCode, body)
	}
	resp, body = get(t, proxy, "/healthz", "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("healthz status = %d body=%s", resp.StatusCode, body)
	}
	resp, body = get(t, proxy, "/stats", "")
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("stats no auth status = %d body=%s", resp.StatusCode, body)
	}
	resp, body = get(t, proxy, "/stats", "secret")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("stats authorized status = %d body=%s", resp.StatusCode, body)
	}
	resp, body = postChat(t, proxy, `{"model":"llama3","messages":[]}`, "secret")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("authorized status = %d body=%s", resp.StatusCode, body)
	}
}

func TestXAPIKeyAuth(t *testing.T) {
	local, _ := fakeLocal(t)
	tr, _ := fakeTR(t)
	proxy := newProxyWithHandlers(t, config.Config{
		TRAPIKey:     "tr-key",
		BurstOnError: true,
		Token:        "secret",
	}, local, tr)

	resp, body := get(t, proxy, "/healthz", "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("healthz status = %d body=%s", resp.StatusCode, body)
	}

	for _, tt := range []struct {
		name   string
		header http.Header
	}{
		{name: "bearer", header: http.Header{"Authorization": {"Bearer secret"}}},
		{name: "x-api-key", header: http.Header{"X-Api-Key": {"secret"}}},
	} {
		t.Run(tt.name+" chat", func(t *testing.T) {
			resp, body := postChatWithHeaders(t, proxy, `{"model":"llama3","messages":[]}`, tt.header)
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("chat status = %d body=%s", resp.StatusCode, body)
			}
		})

		t.Run(tt.name+" messages", func(t *testing.T) {
			resp, body := postJSONWithHeaders(t, proxy, messagesPath, `{"model":"anthropic/claude-haiku-4.5","messages":[]}`, tt.header)
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("messages status = %d body=%s", resp.StatusCode, body)
			}
		})
	}

	resp, body = postJSONWithHeaders(t, proxy, messagesPath, `{"model":"anthropic/claude-haiku-4.5","messages":[]}`, http.Header{"X-Api-Key": {"wrong"}})
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("wrong x-api-key status = %d body=%s", resp.StatusCode, body)
	}
}

func setCatalogModels(proxy *Server, models ...map[string]any) {
	proxy.models.mu.Lock()
	defer proxy.models.mu.Unlock()
	proxy.models.data = models
	proxy.models.expires = time.Now().Add(time.Hour)
	proxy.models.hasData = true
}

func pricedModel(id, prompt, completion string) map[string]any {
	return map[string]any{
		"id": id,
		"pricing": map[string]any{
			"prompt":     prompt,
			"completion": completion,
		},
	}
}

func fakeLocal(t *testing.T) (http.Handler, *atomic.Int64) {
	t.Helper()
	var calls atomic.Int64
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		writeTestJSON(w, http.StatusOK, map[string]any{"id": "local"})
	}), &calls
}

func fakeTR(t *testing.T) (http.Handler, *atomic.Int64) {
	t.Helper()
	var calls atomic.Int64
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == modelsPath {
			http.Error(w, "", http.StatusServiceUnavailable)
			return
		}
		calls.Add(1)
		writeTestJSON(w, http.StatusOK, map[string]any{"id": "tr"})
	}), &calls
}

// allEndpoints marks a fake local server that has the Responses and Messages
// APIs. Every other fake answers 404 there, like a chat-only server.
type allEndpoints struct{ http.Handler }

func chatOnly(handler http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == messagesPath || r.URL.Path == responsesPath {
			http.NotFound(w, r)
			return
		}
		handler.ServeHTTP(w, r)
	})
}

func newProxyWithHandlers(t *testing.T, cfg config.Config, localHandler, trHandler http.Handler) *Server {
	t.Helper()
	var localTransport http.RoundTripper
	if localHandler != nil {
		if _, ok := localHandler.(allEndpoints); !ok {
			localHandler = chatOnly(localHandler)
		}
		localTransport = handlerTransport{handler: localHandler}
	}
	var trTransport http.RoundTripper
	if trHandler != nil {
		trTransport = handlerTransport{handler: trHandler}
	}
	if localHandler != nil && cfg.LocalURL == "" {
		cfg.LocalURL = "http://local.test"
	}
	if trHandler != nil && cfg.TRAPIKey == "" {
		cfg.TRAPIKey = "tr-key"
	}
	if trHandler != nil && cfg.TRBaseURL == "" {
		cfg.TRBaseURL = "http://tr.test/v1"
	}
	return newProxyWithTransports(t, cfg, localTransport, trTransport)
}

func newProxyWithTransports(t *testing.T, cfg config.Config, localTransport, trTransport http.RoundTripper) *Server {
	t.Helper()
	if cfg.Listen == "" {
		cfg.Listen = ":0"
	}
	if cfg.LocalMaxConcurrency == 0 {
		cfg.LocalMaxConcurrency = 4
	}
	if cfg.TRBaseURL == "" {
		cfg.TRBaseURL = "http://tr.test/v1"
	}
	if cfg.Cloud == "" {
		cfg.Cloud = config.CloudAuto
	}

	server := &Server{
		cfg:     cfg,
		stats:   newStats(),
		savings: newSavingsMeter(cfg.StateFile),
		cloud:   newCloudControl(cfg.Cloud),
		catalog: &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
			return nil, errors.New("test catalog disabled")
		})},
	}
	t.Cleanup(server.pricer.wait)
	if cfg.LocalURL != "" {
		local, err := upstream.NewLocalWithHTTPClient(cfg.LocalURL, &http.Client{Transport: localTransport})
		if err != nil {
			t.Fatalf("NewLocalWithHTTPClient() error = %v", err)
		}
		server.pool = newLocalPool(cfg.LocalMaxConcurrency, local)
	}
	if cfg.TRAPIKey != "" {
		tr, err := upstream.NewTrustedRouterWithHTTPClient(cfg.TRAPIKey, cfg.TRBaseURL, cfg.TRBaseURL, &http.Client{Transport: trTransport})
		if err != nil {
			t.Fatalf("NewTrustedRouterWithHTTPClient() error = %v", err)
		}
		server.tr = tr
	}
	return server
}

func postChat(t *testing.T, proxy *Server, body, token string) (*http.Response, []byte) {
	t.Helper()
	headers := http.Header{}
	if token != "" {
		headers.Set("Authorization", "Bearer "+token)
	}
	return postChatWithHeaders(t, proxy, body, headers)
}

func postChatWithHeaders(t *testing.T, proxy *Server, body string, headers http.Header) (*http.Response, []byte) {
	t.Helper()
	return postJSONWithHeaders(t, proxy, chatCompletionsPath, body, headers)
}

func postJSON(t *testing.T, proxy *Server, path, body, token string) (*http.Response, []byte) {
	t.Helper()
	headers := http.Header{}
	if token != "" {
		headers.Set("Authorization", "Bearer "+token)
	}
	return postJSONWithHeaders(t, proxy, path, body, headers)
}

func postJSONWithHeaders(t *testing.T, proxy *Server, path, body string, headers http.Header) (*http.Response, []byte) {
	t.Helper()
	req := httptest.NewRequest(http.MethodPost, "http://allrouter.test"+path, strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	for key, values := range headers {
		req.Header.Del(key)
		for _, value := range values {
			req.Header.Add(key, value)
		}
	}
	rec := httptest.NewRecorder()
	proxy.ServeHTTP(rec, req)
	resp := rec.Result()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read response body: %v", err)
	}
	_ = resp.Body.Close()
	resp.Body = io.NopCloser(bytes.NewReader(data))
	return resp, data
}

func putJSON(t *testing.T, proxy *Server, path, body, token string) (*http.Response, []byte) {
	t.Helper()
	req := httptest.NewRequest(http.MethodPut, "http://allrouter.test"+path, strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	rec := httptest.NewRecorder()
	proxy.ServeHTTP(rec, req)
	resp := rec.Result()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read response body: %v", err)
	}
	_ = resp.Body.Close()
	resp.Body = io.NopCloser(bytes.NewReader(data))
	return resp, data
}

func openChat(t *testing.T, proxy *Server, body, token string) (*http.Response, func()) {
	t.Helper()
	return openJSON(t, proxy, chatCompletionsPath, body, token)
}

func openJSON(t *testing.T, proxy *Server, path, body, token string) (*http.Response, func()) {
	t.Helper()
	req := httptest.NewRequest(http.MethodPost, "http://allrouter.test"+path, strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	return openHandlerResponse(t, proxy, req)
}

func get(t *testing.T, proxy *Server, path, token string) (*http.Response, []byte) {
	t.Helper()
	req := httptest.NewRequest(http.MethodGet, "http://allrouter.test"+path, nil)
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	rec := httptest.NewRecorder()
	proxy.ServeHTTP(rec, req)
	resp := rec.Result()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read body: %v", err)
	}
	_ = resp.Body.Close()
	resp.Body = io.NopCloser(bytes.NewReader(data))
	return resp, data
}

func writeTestJSON(w http.ResponseWriter, status int, value any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(value)
}

func parsePromMetrics(t *testing.T, body []byte) map[string]string {
	t.Helper()
	metrics := map[string]string{}
	helpSeen := map[string]bool{}
	typeSeen := map[string]bool{}
	scanner := bufio.NewScanner(bytes.NewReader(body))
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		if strings.HasPrefix(line, "# HELP ") {
			fields := strings.Fields(line)
			if len(fields) < 4 {
				t.Fatalf("bad HELP line %q", line)
			}
			helpSeen[fields[2]] = true
			continue
		}
		if strings.HasPrefix(line, "# TYPE ") {
			fields := strings.Fields(line)
			if len(fields) != 4 {
				t.Fatalf("bad TYPE line %q", line)
			}
			typeSeen[fields[2]] = true
			continue
		}
		if strings.HasPrefix(line, "#") {
			t.Fatalf("bad comment line %q", line)
		}
		fields := strings.Fields(line)
		if len(fields) != 2 {
			t.Fatalf("bad metric line %q", line)
		}
		if _, err := strconv.ParseFloat(fields[1], 64); err != nil {
			t.Fatalf("bad metric value in %q: %v", line, err)
		}
		metrics[fields[0]] = fields[1]
	}
	if err := scanner.Err(); err != nil {
		t.Fatalf("scan metrics: %v", err)
	}
	for name := range metrics {
		base := strings.Split(name, "{")[0]
		if !helpSeen[base] {
			t.Fatalf("metric %q missing HELP", name)
		}
		if !typeSeen[base] {
			t.Fatalf("metric %q missing TYPE", name)
		}
	}
	return metrics
}

func assertPromMetric(t *testing.T, metrics map[string]string, name, want string) {
	t.Helper()
	if got, ok := metrics[name]; !ok || got != want {
		t.Fatalf("metric %s = %q present=%v, want %q; metrics=%#v", name, got, ok, want, metrics)
	}
}

func readSSEEvent(t *testing.T, reader *bufio.Reader) string {
	t.Helper()
	var b strings.Builder
	for {
		line, err := reader.ReadString('\n')
		if err != nil {
			t.Fatalf("ReadString: %v", err)
		}
		b.WriteString(line)
		if line == "\n" {
			return b.String()
		}
	}
}

func assertAllRouterBlock(t *testing.T, body []byte, route, reason string) {
	t.Helper()
	var payload struct {
		AllRouter struct {
			Route  string `json:"route"`
			Reason string `json:"reason"`
		} `json:"allrouter"`
	}
	if err := json.Unmarshal(body, &payload); err != nil {
		t.Fatalf("response is not JSON: %v\n%s", err, body)
	}
	if payload.AllRouter.Route != route || payload.AllRouter.Reason != reason {
		t.Fatalf("allrouter block = %#v, want %s/%s body=%s", payload.AllRouter, route, reason, body)
	}
}

func assertAnthropicMessageText(t *testing.T, body []byte, model, text string, inputTokens, outputTokens int64) {
	t.Helper()
	var payload struct {
		Type    string `json:"type"`
		Role    string `json:"role"`
		Model   string `json:"model"`
		Content []struct {
			Type string `json:"type"`
			Text string `json:"text"`
		} `json:"content"`
		Usage struct {
			InputTokens  int64 `json:"input_tokens"`
			OutputTokens int64 `json:"output_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(body, &payload); err != nil {
		t.Fatalf("Anthropic message JSON: %v\n%s", err, body)
	}
	if payload.Type != "message" || payload.Role != "assistant" || payload.Model != model {
		t.Fatalf("message envelope = %#v, want assistant message model %q; body=%s", payload, model, body)
	}
	if len(payload.Content) != 1 || payload.Content[0].Type != "text" || payload.Content[0].Text != text {
		t.Fatalf("content = %#v, want text %q; body=%s", payload.Content, text, body)
	}
	if payload.Usage.InputTokens != inputTokens || payload.Usage.OutputTokens != outputTokens {
		t.Fatalf("usage = %#v, want input=%d output=%d; body=%s", payload.Usage, inputTokens, outputTokens, body)
	}
}

func assertTopLevelBool(t *testing.T, body []byte, objectKey, boolKey string, want bool) {
	t.Helper()
	var payload map[string]json.RawMessage
	if err := json.Unmarshal(body, &payload); err != nil {
		t.Fatalf("JSON body: %v\n%s", err, body)
	}
	rawObject, ok := payload[objectKey]
	if !ok {
		t.Fatalf("missing top-level object %q in %s", objectKey, body)
	}
	var object map[string]bool
	if err := json.Unmarshal(rawObject, &object); err != nil {
		t.Fatalf("%s object JSON: %v\n%s", objectKey, err, body)
	}
	if got := object[boolKey]; got != want {
		t.Fatalf("%s.%s = %v, want %v in %s", objectKey, boolKey, got, want, body)
	}
}

func assertErrorEnvelope(t *testing.T, body []byte) {
	t.Helper()
	var payload struct {
		Error struct {
			Code   string `json:"code"`
			Source string `json:"source"`
		} `json:"error"`
	}
	if err := json.Unmarshal(body, &payload); err != nil {
		t.Fatalf("error body is not JSON: %v\n%s", err, body)
	}
	if payload.Error.Code == "" || payload.Error.Source != "allrouter" {
		t.Fatalf("bad error envelope: %s", body)
	}
}

func assertJSONEqual(t *testing.T, got, want []byte) {
	t.Helper()
	var gotAny any
	if err := json.Unmarshal(got, &gotAny); err != nil {
		t.Fatalf("got invalid JSON: %v\n%s", err, got)
	}
	var wantAny any
	if err := json.Unmarshal(want, &wantAny); err != nil {
		t.Fatalf("want invalid JSON: %v\n%s", err, want)
	}
	gotCanonical, _ := json.Marshal(gotAny)
	wantCanonical, _ := json.Marshal(wantAny)
	if !bytes.Equal(gotCanonical, wantCanonical) {
		t.Fatalf("JSON = %s, want %s", gotCanonical, wantCanonical)
	}
}

func modelIDs(t *testing.T, body []byte) map[string]bool {
	t.Helper()
	var payload struct {
		Data []struct {
			ID      string `json:"id"`
			OwnedBy string `json:"owned_by"`
		} `json:"data"`
	}
	if err := json.Unmarshal(body, &payload); err != nil {
		t.Fatalf("models response is not JSON: %v\n%s", err, body)
	}
	out := make(map[string]bool, len(payload.Data))
	for _, model := range payload.Data {
		if strings.HasPrefix(model.ID, "local/") && model.OwnedBy != "local" {
			t.Fatalf("local model %s owned_by = %q", model.ID, model.OwnedBy)
		}
		out[model.ID] = true
	}
	return out
}

func assertAliasModel(t *testing.T, body []byte, id, target string) {
	t.Helper()
	var payload struct {
		Data []struct {
			ID       string         `json:"id"`
			OwnedBy  string         `json:"owned_by"`
			Metadata map[string]any `json:"metadata"`
		} `json:"data"`
	}
	if err := json.Unmarshal(body, &payload); err != nil {
		t.Fatalf("models response is not JSON: %v\n%s", err, body)
	}
	for _, model := range payload.Data {
		if model.ID != id {
			continue
		}
		if model.OwnedBy != "allrouter-alias" {
			t.Fatalf("alias %q owned_by = %q, want allrouter-alias", id, model.OwnedBy)
		}
		if got, _ := model.Metadata["local_target"].(string); got != target {
			t.Fatalf("alias %q local_target = %q, want %q; metadata=%#v", id, got, target, model.Metadata)
		}
		return
	}
	t.Fatalf("alias model %q not found in %s", id, body)
}

func updateMax(max *atomic.Int64, value int64) {
	for {
		current := max.Load()
		if value <= current || max.CompareAndSwap(current, value) {
			return
		}
	}
}

type closeNotifyReadCloser struct {
	io.Reader
	close func()
}

func (r closeNotifyReadCloser) Close() error {
	if r.close != nil {
		r.close()
	}
	return nil
}

type errAfterReader struct {
	data []byte
	done bool
}

func (r *errAfterReader) Read(p []byte) (int, error) {
	if !r.done {
		r.done = true
		return copy(p, r.data), nil
	}
	return 0, errors.New("upstream read failed")
}

func (r *errAfterReader) Close() error {
	return nil
}

type handlerTransport struct {
	handler http.Handler
}

func (t handlerTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if t.handler == nil {
		return nil, errors.New("no handler")
	}
	return openHandlerResponseForRequest(req, t.handler)
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(req *http.Request) (*http.Response, error) {
	return f(req)
}

func openHandlerResponse(t *testing.T, handler http.Handler, req *http.Request) (*http.Response, func()) {
	t.Helper()
	resp, done, err := openHandlerResponseWithDone(req, handler)
	if err != nil {
		t.Fatalf("open handler response: %v", err)
	}
	return resp, func() {
		_ = resp.Body.Close()
		done()
	}
}

func openHandlerResponseForRequest(req *http.Request, handler http.Handler) (*http.Response, error) {
	resp, _, err := openHandlerResponseWithDone(req, handler)
	return resp, err
}

func openHandlerResponseWithDone(req *http.Request, handler http.Handler) (*http.Response, func(), error) {
	if req.Body == nil {
		req.Body = http.NoBody // as net/http's server does
	}
	reader, writer := io.Pipe()
	rw := newPipeResponseWriter(writer)
	done := make(chan struct{})
	go func() {
		defer close(done)
		defer func() {
			if v := recover(); v != nil {
				if v == http.ErrAbortHandler {
					rw.finish(io.ErrUnexpectedEOF)
					return
				}
				panic(v)
			}
		}()
		handler.ServeHTTP(rw, req)
		rw.finish(nil)
	}()

	select {
	case <-rw.headerReady:
		return rw.response(req, reader), func() { <-done }, nil
	case <-req.Context().Done():
		rw.finish(req.Context().Err())
		return nil, func() { <-done }, req.Context().Err()
	}
}

type pipeResponseWriter struct {
	header      http.Header
	pipe        *io.PipeWriter
	headerReady chan struct{}
	readyOnce   sync.Once
	mu          sync.Mutex
	status      int
}

func newPipeResponseWriter(pipe *io.PipeWriter) *pipeResponseWriter {
	return &pipeResponseWriter{
		header:      make(http.Header),
		pipe:        pipe,
		headerReady: make(chan struct{}),
		status:      http.StatusOK,
	}
}

func (w *pipeResponseWriter) Header() http.Header {
	return w.header
}

func (w *pipeResponseWriter) WriteHeader(status int) {
	w.mu.Lock()
	if w.status == 0 {
		w.status = status
	} else if !w.headerWritten() {
		w.status = status
	}
	w.mu.Unlock()
	w.readyOnce.Do(func() {
		close(w.headerReady)
	})
}

func (w *pipeResponseWriter) Write(p []byte) (int, error) {
	w.WriteHeader(http.StatusOK)
	return w.pipe.Write(p)
}

func (w *pipeResponseWriter) Flush() {
	w.WriteHeader(http.StatusOK)
}

func (w *pipeResponseWriter) finish(err error) {
	w.WriteHeader(http.StatusOK)
	if err != nil {
		_ = w.pipe.CloseWithError(err)
		return
	}
	_ = w.pipe.Close()
}

func (w *pipeResponseWriter) response(req *http.Request, body io.ReadCloser) *http.Response {
	w.mu.Lock()
	status := w.status
	header := w.header.Clone()
	w.mu.Unlock()
	return &http.Response{
		StatusCode: status,
		Status:     fmt.Sprintf("%d %s", status, http.StatusText(status)),
		Header:     header,
		Body:       body,
		Request:    req,
	}
}

func (w *pipeResponseWriter) headerWritten() bool {
	select {
	case <-w.headerReady:
		return true
	default:
		return false
	}
}
