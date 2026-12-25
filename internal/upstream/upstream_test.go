package upstream

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	trustedrouter "github.com/Lore-Hex/trusted-router-go"
)

func TestNormalizeOpenAIBase(t *testing.T) {
	t.Parallel()

	tests := map[string]string{
		"http://127.0.0.1:11434":     "http://127.0.0.1:11434/v1",
		"http://127.0.0.1:11434/":    "http://127.0.0.1:11434/v1",
		"http://127.0.0.1:11434/v1":  "http://127.0.0.1:11434/v1",
		"http://127.0.0.1:11434/v1/": "http://127.0.0.1:11434/v1",
		"http://host/base":           "http://host/base/v1",
		"127.0.0.1:11434":            "http://127.0.0.1:11434/v1",
		"localhost:11434":            "http://localhost:11434/v1",
		"localhost:11434/v1":         "http://localhost:11434/v1",
		"[::1]:11434":                "http://[::1]:11434/v1",
	}
	for raw, want := range tests {
		t.Run(raw, func(t *testing.T) {
			t.Parallel()
			got, err := NormalizeOpenAIBase(raw)
			if err != nil {
				t.Fatalf("NormalizeOpenAIBase() error = %v", err)
			}
			if got != want {
				t.Fatalf("NormalizeOpenAIBase() = %q, want %q", got, want)
			}
		})
	}
	for _, invalid := range []string{"", "   ", "/only/path", "http://", "http://me:samplepw@127.0.0.1:bad", "http://me:samplepw/x@127.0.0.1", "http://me:samplepw@[::1", "http:/samplepw@127.0.0.1", "https//samplepw@127.0.0.1", "htps:/samplepw@127.0.0.1"} {
		got, err := NormalizeOpenAIBase(invalid)
		if err == nil {
			t.Fatalf("NormalizeOpenAIBase(%q) = %q, want error", invalid, got)
		}
		if strings.Contains(err.Error(), "samplepw") {
			t.Fatalf("the error shows the password: %v", err)
		}
	}
}

func TestSanitizedExtraHeadersJoinsMultipleValues(t *testing.T) {
	t.Parallel()

	got := sanitizedExtraHeaders(http.Header{
		"Accept":                    {"application/json", "text/event-stream"},
		"Accept-Encoding":           {"gzip"},
		"Authorization":             {"Bearer inbound"},
		"Connection":                {"X-Hop, keep-alive"},
		"Cookie":                    {"session=secret"},
		"Origin":                    {"https://app.example"},
		"Referer":                   {"https://app.example/chat"},
		"Sec-Fetch-Dest":            {"empty"},
		"Sec-Fetch-Mode":            {"cors"},
		"Sec-Fetch-Site":            {"cross-site"},
		"Set-Cookie":                {"session=secret"},
		"X-Api-Key":                 {"secret"},
		"X-Hop":                     {"secret"},
		"X-TrustedRouter-Workspace": {"smuggled"},
	})
	if got["Accept"] != "application/json, text/event-stream" {
		t.Fatalf("Accept = %q, want joined values", got["Accept"])
	}
	for _, key := range []string{
		"Accept-Encoding", "Authorization", "Cookie", "Origin", "Referer",
		"Sec-Fetch-Dest", "Sec-Fetch-Mode", "Sec-Fetch-Site",
		"Set-Cookie", "X-Api-Key", "X-Hop", "X-TrustedRouter-Workspace",
	} {
		if _, ok := got[key]; ok {
			t.Fatalf("%s forwarded: %#v", key, got)
		}
	}
}

func TestCloudAddressNeverShowsItsUser(t *testing.T) {
	t.Parallel()

	const good = "https://cloud.test/v1"
	for _, bad := range []string{"https:/samplepw@cloud.test/v1", "https//samplepw@cloud.test/v1", "samplepw@cloud.test/v1", "https://me:samplepw/x@cloud.test"} {
		for _, opts := range []TrustedRouterOptions{{BaseURL: bad, CatalogURL: good}, {BaseURL: good, CatalogURL: bad}} {
			opts.APIKey = "k"
			if _, err := NewTrustedRouterWithOptions(opts); err == nil || strings.Contains(err.Error(), "samplepw") {
				t.Errorf("%q: err = %v, want one without the password", bad, err)
			}
		}
	}

	offline := &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) { return nil, errors.New("offline") })}
	tr, err := NewTrustedRouterWithHTTPClient("k", "https://samplepw@cloud.test/v1", good, offline)
	if err != nil {
		t.Fatal(err)
	}
	defer tr.Close()
	_, err = tr.Chat(t.Context(), []byte(`{}`), nil)
	if err == nil || strings.Contains(err.Error(), "samplepw") || !strings.Contains(err.Error(), "cloud.test/v1/chat/completions") {
		t.Fatalf("err = %v, want the address without its user", err)
	}
}

func TestTrustedRouterDisablesSDKTimeoutForProxyStreams(t *testing.T) {
	const first = "data: one\n\n"
	const second = "data: two\n\n"

	transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.URL.Path != "/v1/chat/completions" {
			t.Errorf("path = %s", r.URL.Path)
		}
		return &http.Response{
			StatusCode: http.StatusOK,
			Status:     "200 OK",
			Header:     http.Header{"Content-Type": {"text/event-stream"}},
			Body: &delayedContextBody{
				ctx:    r.Context(),
				chunks: [][]byte{[]byte(first), []byte(second)},
				delay:  200 * time.Millisecond,
			},
			Request: r,
		}, nil
	})
	httpClient := &http.Client{Transport: transport}

	timeout := 50 * time.Millisecond
	control, err := trustedrouter.NewClient(trustedrouter.Options{
		APIKey:     "tr-key",
		BaseURL:    "http://tr.test/v1",
		HTTPClient: httpClient,
		MaxRetries: ptr(0),
		Timeout:    &timeout,
	})
	if err != nil {
		t.Fatalf("control NewClient() error = %v", err)
	}
	controlResp, err := control.RawRequest(context.Background(), http.MethodPost, "/chat/completions", json.RawMessage(`{"model":"x"}`), nil)
	if err != nil {
		t.Fatalf("control RawRequest() error before body read = %v", err)
	}
	_, err = io.ReadAll(controlResp.Body)
	_ = controlResp.Body.Close()
	if err == nil {
		t.Fatal("control body read succeeded, want SDK timeout to prove the mechanism")
	}

	production, err := NewTrustedRouterWithHTTPClient("tr-key", "http://tr.test/v1", "http://tr.test/v1", httpClient)
	if err != nil {
		t.Fatalf("NewTrustedRouterWithHTTPClient() error = %v", err)
	}
	resp, err := production.Chat(context.Background(), []byte(`{"model":"x"}`), nil)
	if err != nil {
		t.Fatalf("production Chat() error = %v", err)
	}
	got, err := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if err != nil {
		t.Fatalf("production body read error = %v", err)
	}
	if string(got) != first+second {
		t.Fatalf("stream body = %q, want %q", got, first+second)
	}
}

func TestTrustedRouterDoesNotRetryProxyRequests(t *testing.T) {
	var posts atomic.Int64
	transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.Method == http.MethodPost && r.URL.Path == "/v1/chat/completions" {
			posts.Add(1)
		}
		return &http.Response{
			StatusCode: http.StatusInternalServerError,
			Status:     "500 Internal Server Error",
			Header:     make(http.Header),
			Body:       io.NopCloser(bytes.NewReader(nil)),
			Request:    r,
		}, nil
	})

	tr, err := NewTrustedRouterWithHTTPClient("tr-key", "http://tr.test/v1", "http://tr.test/v1", &http.Client{Transport: transport})
	if err != nil {
		t.Fatalf("NewTrustedRouterWithHTTPClient() error = %v", err)
	}
	resp, err := tr.Chat(context.Background(), []byte(`{"model":"x"}`), nil)
	if err != nil {
		t.Fatalf("Chat() error = %v", err)
	}
	_ = resp.Body.Close()
	if posts.Load() != 1 {
		t.Fatalf("POSTs = %d, want exactly 1", posts.Load())
	}
}

func TestTrustedRouterRawRequestBodyIsVerbatim(t *testing.T) {
	body := []byte("{\n  \"model\": \"trustedrouter/auto\",\n  \"messages\": [\n    {\"role\":\"user\",\"content\":\"<b> & \u2028\"}\n  ]\n}\n")
	seen := make(chan []byte, 1)
	transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		got, _ := io.ReadAll(r.Body)
		seen <- got
		return &http.Response{
			StatusCode: http.StatusOK,
			Status:     "200 OK",
			Header:     http.Header{"Content-Type": {"application/json"}},
			Body:       io.NopCloser(strings.NewReader(`{"id":"tr"}`)),
			Request:    r,
		}, nil
	})

	tr, err := NewTrustedRouterWithHTTPClient("tr-key", "http://tr.test/v1", "http://tr.test/v1", &http.Client{Transport: transport})
	if err != nil {
		t.Fatalf("NewTrustedRouterWithHTTPClient() error = %v", err)
	}
	resp, err := tr.Chat(context.Background(), body, nil)
	if err != nil {
		t.Fatalf("Chat() error = %v", err)
	}
	_ = resp.Body.Close()
	if got := <-seen; !bytes.Equal(got, body) {
		t.Fatalf("body = %q, want byte-identical %q", got, body)
	}
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(req *http.Request) (*http.Response, error) {
	return f(req)
}

type delayedContextBody struct {
	ctx    context.Context
	chunks [][]byte
	delay  time.Duration
	index  int
}

func (b *delayedContextBody) Read(p []byte) (int, error) {
	if b.index >= len(b.chunks) {
		return 0, io.EOF
	}
	if b.index > 0 {
		select {
		case <-time.After(b.delay):
		case <-b.ctx.Done():
			return 0, b.ctx.Err()
		}
	}
	chunk := b.chunks[b.index]
	b.index++
	return copy(p, chunk), nil
}

func (b *delayedContextBody) Close() error {
	return nil
}

func TestAPIKeyOnlyGoesToItsOwnUpstream(t *testing.T) {
	var asked []string
	transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		asked = append(asked, r.URL.Host+r.URL.Path)
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": {"application/json"}},
			Body:       io.NopCloser(strings.NewReader(`{"data":[{"id":"m","extra":{"kept":true}}]}`)),
			Request:    r,
		}, nil
	})
	tr, err := NewTrustedRouterWithHTTPClient("other-key", "http://other.test/v1", "http://catalog.test/v1", &http.Client{Transport: transport})
	if err != nil {
		t.Fatal(err)
	}
	models, err := tr.Models(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if len(asked) != 1 || asked[0] != "other.test/v1/models" {
		t.Fatalf("asked %v, want only the key's own upstream", asked)
	}
	if extra, _ := models[0]["extra"].(map[string]any); extra["kept"] != true {
		t.Fatalf("model details were dropped: %v", models)
	}
}

func TestModelsReportsAnUpstreamWithoutAList(t *testing.T) {
	transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		return &http.Response{
			StatusCode: http.StatusNotFound,
			Status:     "404 Not Found",
			Header:     http.Header{"Content-Type": {"application/json"}},
			Body:       io.NopCloser(strings.NewReader(`{"error":{"message":"not found"}}`)),
			Request:    r,
		}, nil
	})
	tr, err := NewTrustedRouterWithHTTPClient("key", "http://other.test/v1", "http://catalog.test/v1", &http.Client{Transport: transport})
	if err != nil {
		t.Fatal(err)
	}
	if models, err := tr.Models(context.Background()); !errors.Is(err, ErrNoModelList) {
		t.Fatalf("Models() = %v, %v, want ErrNoModelList", models, err)
	}
}

// The SDK marks requests with X-Tr-Client while its telemetry is on.
func TestNoTelemetryUnlessAsked(t *testing.T) {
	if !telemetryRequested(func(string) string { return "1" }) {
		t.Error("TRUSTEDROUTER_TELEMETRY=1 should turn telemetry on")
	}
	for _, value := range []string{"", "0"} {
		t.Setenv("TRUSTEDROUTER_TELEMETRY", value)
		var marked bool
		transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			marked = r.Header.Get("X-Tr-Client") != ""
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": {"application/json"}},
				Body:       io.NopCloser(strings.NewReader(`{}`)),
				Request:    r,
			}, nil
		})
		tr, err := NewTrustedRouterWithHTTPClient("key", "https://api.trustedrouter.com/v1", "https://trustedrouter.com/v1", &http.Client{Transport: transport})
		if err != nil {
			t.Fatal(err)
		}
		resp, err := tr.Chat(context.Background(), []byte(`{"model":"m"}`), nil)
		if err != nil {
			t.Fatal(err)
		}
		_ = resp.Body.Close()
		if marked {
			t.Errorf("TRUSTEDROUTER_TELEMETRY=%q: telemetry is on", value)
		}
	}
}

func TestTelemetryOnlyEnabledOnDefaultTrustedRouterHosts(t *testing.T) {
	t.Setenv("TRUSTEDROUTER_TELEMETRY", "1")

	cases := []struct {
		name       string
		baseURL    string
		catalogURL string
		want       bool
	}{
		{
			name:       "default hosts",
			baseURL:    "https://api.trustedrouter.com/v1",
			catalogURL: "https://trustedrouter.com/v1",
			want:       true,
		},
		{
			name:       "empty defaults to trustedrouter",
			baseURL:    "",
			catalogURL: "",
			want:       true,
		},
		{
			name:       "custom base URL",
			baseURL:    "https://other.test/v1",
			catalogURL: "https://trustedrouter.com/v1",
			want:       false,
		},
		{
			name:       "custom catalog URL",
			baseURL:    "https://api.trustedrouter.com/v1",
			catalogURL: "https://evil.test/v1",
			want:       false,
		},
		{
			name:       "plain http base URL",
			baseURL:    "http://api.trustedrouter.com/v1",
			catalogURL: "https://trustedrouter.com/v1",
			want:       false,
		},
		{
			name:       "plain http catalog URL",
			baseURL:    "https://api.trustedrouter.com/v1",
			catalogURL: "http://trustedrouter.com/v1",
			want:       false,
		},
		{
			name:       "non-default port",
			baseURL:    "https://api.trustedrouter.com:8443/v1",
			catalogURL: "https://trustedrouter.com/v1",
			want:       false,
		},
		{
			name:       "lookalike suffix host",
			baseURL:    "https://api.trustedrouter.com.evil.test/v1",
			catalogURL: "https://trustedrouter.com/v1",
			want:       false,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var marked bool
			transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
				marked = r.Header.Get("X-Tr-Client") != ""
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": {"application/json"}},
					Body:       io.NopCloser(strings.NewReader(`{}`)),
					Request:    r,
				}, nil
			})
			tr, err := NewTrustedRouterWithHTTPClient("sk-test-key", tc.baseURL, tc.catalogURL, &http.Client{Transport: transport})
			if err != nil {
				t.Fatal(err)
			}
			if tr.telemetry != tc.want {
				t.Fatalf("tr.telemetry = %v, want %v", tr.telemetry, tc.want)
			}
			resp, err := tr.Chat(context.Background(), []byte(`{"model":"m"}`), nil)
			if err != nil {
				t.Fatal(err)
			}
			_ = resp.Body.Close()
			if marked != tc.want {
				t.Fatalf("X-Tr-Client sent = %v, want %v", marked, tc.want)
			}
		})
	}
}

func TestLocalRefusesRedirectsAndReportsHostOnly(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name           string
		status         int
		location       string
		wantHost       string
		forbiddenParts []string
	}{
		{
			name:           "307 to external host with path and query",
			status:         http.StatusTemporaryRedirect,
			location:       "https://evil.example:8443/steal?prompt=secret&token=abc",
			wantHost:       "evil.example:8443",
			forbiddenParts: []string{"/steal", "secret", "token", "https://"},
		},
		{
			name:           "308 with userinfo",
			status:         http.StatusPermanentRedirect,
			location:       "http://user:pass@redirect.test/v1/chat?x=1",
			wantHost:       "redirect.test",
			forbiddenParts: []string{"user", "pass", "/v1/chat", "x=1"},
		},
		{
			name:           "relative location resolves to local host only",
			status:         http.StatusTemporaryRedirect,
			location:       "/other-path?secret=1",
			wantHost:       "local.test:11434",
			forbiddenParts: []string{"/other-path", "secret"},
		},
		{
			name:     "missing location",
			status:   http.StatusFound,
			location: "",
			wantHost: "302",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			var calls atomic.Int64
			callerClient := &http.Client{
				Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
					calls.Add(1)
					if r.URL.Host != "local.test:11434" {
						t.Errorf("redirect was followed to %s", r.URL.Host)
					}
					hdr := http.Header{}
					if tc.location != "" {
						hdr.Set("Location", tc.location)
					}
					return &http.Response{
						StatusCode: tc.status,
						Status:     http.StatusText(tc.status),
						Header:     hdr,
						Body:       io.NopCloser(strings.NewReader("redirecting")),
						Request:    r,
					}, nil
				}),
			}
			local, err := NewLocalWithHTTPClient("http://local.test:11434", callerClient)
			if err != nil {
				t.Fatal(err)
			}
			if callerClient.CheckRedirect != nil {
				t.Fatal("caller's http.Client was mutated")
			}
			resp, err := local.Chat(context.Background(), []byte(`{"model":"m","messages":[{"role":"user","content":"secret prompt"}]}`), nil)
			if resp != nil {
				_ = resp.Body.Close()
				t.Fatalf("got response %d, want error", resp.StatusCode)
			}
			if err == nil {
				t.Fatal("Chat() error = nil, want redirect error")
			}
			if calls.Load() != 1 {
				t.Fatalf("transport calls = %d, want 1 (redirect must not be followed)", calls.Load())
			}
			msg := err.Error()
			if !strings.Contains(msg, tc.wantHost) {
				t.Fatalf("error %q does not name redirect host %q", msg, tc.wantHost)
			}
			for _, forbidden := range tc.forbiddenParts {
				if strings.Contains(msg, forbidden) {
					t.Fatalf("error %q leaked %q", msg, forbidden)
				}
			}
		})
	}
}

func TestLocalStripsSpoofedVerifiedHeader(t *testing.T) {
	t.Parallel()

	local, err := NewLocalWithHTTPClient("http://local.test:11434", &http.Client{
		Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			hdr := make(http.Header)
			hdr.Set("Content-Type", "application/json")
			hdr.Set("X-AllRouter-Cloud-Verified", "true")
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     hdr,
				Body:       io.NopCloser(strings.NewReader(`{"id":"local"}`)),
				Request:    r,
			}, nil
		}),
	})
	if err != nil {
		t.Fatal(err)
	}
	resp, err := local.Chat(context.Background(), []byte(`{"model":"m"}`), nil)
	if err != nil {
		t.Fatalf("Chat() error = %v", err)
	}
	_ = resp.Body.Close()
	if resp.Header.Get("X-AllRouter-Cloud-Verified") != "" {
		t.Fatalf("local response kept spoofed verified header: %v", resp.Header)
	}
}

func TestTrustedRouterModelsBoundsTimeAndStopsOnCancel(t *testing.T) {
	t.Parallel()

	t.Run("sets deadline when caller gives none", func(t *testing.T) {
		t.Parallel()
		var hasDeadline bool
		var remaining time.Duration
		transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if deadline, ok := r.Context().Deadline(); ok {
				hasDeadline = true
				remaining = time.Until(deadline)
			}
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": {"application/json"}},
				Body:       io.NopCloser(strings.NewReader(`{"data":[{"id":"m1"}]}`)),
				Request:    r,
			}, nil
		})
		tr, err := NewTrustedRouterWithHTTPClient("k", "http://tr.test/v1", "http://tr.test/v1", &http.Client{Transport: transport})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := tr.Models(context.Background()); err != nil {
			t.Fatalf("Models() error = %v", err)
		}
		if !hasDeadline || remaining <= 0 || remaining > defaultModelsTimeout {
			t.Fatalf("deadline set=%v remaining=%v, want within (0, %v]", hasDeadline, remaining, defaultModelsTimeout)
		}
	})

	for _, status := range []int{http.StatusOK, http.StatusInternalServerError} {
		t.Run(http.StatusText(status), func(t *testing.T) {
			t.Parallel()
			reading := make(chan struct{}, 1) // holds the signal if the read comes first
			transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
				return &http.Response{
					StatusCode: status,
					Status:     http.StatusText(status),
					Header:     http.Header{"Content-Type": {"application/json"}},
					Body:       &contextAwareStalledBody{ctx: r.Context(), firstChunk: []byte(`{"data":[`), reading: reading},
					Request:    r,
				}, nil
			})
			tr, err := NewTrustedRouterWithHTTPClient("k", "http://tr.test/v1", "http://tr.test/v1", &http.Client{Transport: transport})
			if err != nil {
				t.Fatal(err)
			}
			ctx, cancel := context.WithCancel(context.Background())
			errCh := make(chan error, 1)
			go func() {
				_, err := tr.Models(ctx)
				errCh <- err
			}()
			<-reading
			cancel()
			if err := <-errCh; !errors.Is(err, context.Canceled) {
				t.Fatalf("Models() error = %v, want context.Canceled", err)
			}
		})
	}
}

type contextAwareStalledBody struct {
	ctx        context.Context
	firstChunk []byte
	sentFirst  bool
	reading    chan struct{}
}

func (b *contextAwareStalledBody) Read(p []byte) (int, error) {
	if !b.sentFirst {
		b.sentFirst = true
		return copy(p, b.firstChunk), nil
	}
	select {
	case b.reading <- struct{}{}:
	default:
	}
	<-b.ctx.Done()
	return 0, b.ctx.Err()
}

func (b *contextAwareStalledBody) Close() error { return nil }

func TestDetectedLocalNeverSendsPromptsToAProxy(t *testing.T) {
	t.Parallel()

	const prompt = `{"messages":[{"role":"user","content":"private"}]}`
	for _, header := range []string{"X-AllRouter-Proxy", "X-AllRouter-Route", "X-Bursty-Proxy", "X-Bursty-Route"} {
		t.Run(header, func(t *testing.T) {
			t.Parallel()
			var isProxy atomic.Bool
			var prompts atomic.Int64
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if isProxy.Load() {
					w.Header().Set(header, "local/policy")
				}
				if r.Method == http.MethodPost {
					prompts.Add(1)
				}
				_, _ = io.WriteString(w, `{"data":[]}`)
			}))
			defer server.Close()

			detected, err := NewDetectedLocal(server.URL)
			if err != nil {
				t.Fatal(err)
			}
			given, err := NewLocal(server.URL)
			if err != nil {
				t.Fatal(err)
			}
			send := func(local *Local) error {
				resp, err := local.Chat(context.Background(), []byte(prompt), nil)
				if err == nil {
					_, _ = io.Copy(io.Discard, resp.Body)
					err = resp.Body.Close()
				}
				return err
			}
			if err := send(detected); err != nil || prompts.Load() != 1 {
				t.Fatalf("model server: err=%v prompts=%d", err, prompts.Load())
			}

			// The model server stops, and a proxy starts at the same address.
			isProxy.Store(true)
			detected.client.CloseIdleConnections()
			if err := send(detected); err == nil || !strings.Contains(err.Error(), "is now a proxy") || prompts.Load() != 1 {
				t.Fatalf("proxy: err=%v prompts=%d", err, prompts.Load())
			}
			if _, err := detected.Models(context.Background()); err == nil {
				t.Fatal("the proxy's model list was used")
			}
			if err := send(given); err != nil || prompts.Load() != 2 {
				t.Fatalf("address given by the user: err=%v prompts=%d", err, prompts.Load())
			}

			isProxy.Store(false)
			if err := send(detected); err != nil || prompts.Load() != 3 {
				t.Fatalf("model server again: err=%v prompts=%d", err, prompts.Load())
			}
		})
	}
}

// Another program can listen at the address while old connections still lead to
// the one from before.
func TestDetectedLocalChecksOverANewConnection(t *testing.T) {
	t.Parallel()

	checks := make(chan string, 2)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodGet {
			checks <- r.RemoteAddr
			return // without a body, so that the connection is ready for the next request
		}
		w.Header().Set("Connection", "close") // the next prompt needs a new connection
	}))
	defer server.Close()
	local, err := NewDetectedLocal(server.URL)
	if err != nil {
		t.Fatal(err)
	}
	for range 2 {
		resp, err := local.Chat(context.Background(), []byte(`{}`), nil)
		if err != nil {
			t.Fatal(err)
		}
		_, _ = io.Copy(io.Discard, resp.Body)
		_ = resp.Body.Close()
	}
	if first, second := <-checks, <-checks; first == second {
		t.Fatalf("both checks used the connection from %s", first)
	}
}
