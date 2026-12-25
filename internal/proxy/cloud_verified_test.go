package proxy

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/Lore-Hex/AllRouter/internal/brand"
	"github.com/Lore-Hex/AllRouter/internal/config"
	"github.com/Lore-Hex/AllRouter/internal/upstream"
	trustedrouter "github.com/Lore-Hex/trusted-router-go"
)

type fakeVerifiedClient struct {
	fn func(ctx context.Context, method, path string, body any, opts *trustedrouter.CallOptions) (*http.Response, error)
}

func (f fakeVerifiedClient) RawRequest(ctx context.Context, method, path string, body any, opts *trustedrouter.CallOptions) (*http.Response, error) {
	return f.fn(ctx, method, path, body, opts)
}

func (f fakeVerifiedClient) Close() error { return nil }

func newProxyWithVerifiedTR(t *testing.T, cfg config.Config, localTransport http.RoundTripper, trOpts upstream.TrustedRouterOptions) *Server {
	t.Helper()
	if cfg.Listen == "" {
		cfg.Listen = ":0"
	}
	if cfg.LocalMaxConcurrency == 0 {
		cfg.LocalMaxConcurrency = 4
	}
	if cfg.Cloud == "" {
		cfg.Cloud = config.CloudAuto
	}
	server := &Server{
		cfg:     cfg,
		stats:   newStats(),
		savings: newSavingsMeter(""),
		cloud:   newCloudControl(cfg.Cloud),
		catalog: &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
			return nil, errors.New("test catalog disabled")
		})},
	}
	if cfg.LocalURL != "" && localTransport != nil {
		local, err := upstream.NewLocalWithHTTPClient(cfg.LocalURL, &http.Client{Transport: localTransport})
		if err != nil {
			t.Fatal(err)
		}
		server.pool = newLocalPool(cfg.LocalMaxConcurrency, local)
	}
	tr, err := upstream.NewTrustedRouterWithOptions(trOpts)
	if err != nil {
		t.Fatal(err)
	}
	server.tr = tr
	t.Cleanup(server.Close)
	return server
}

func TestProxyLocalRedirectCountsAsFailedServerAndReportsHostOnly(t *testing.T) {
	t.Parallel()

	var redirectCalls atomic.Int64
	redirectingLocal := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		redirectCalls.Add(1)
		if r.URL.Host != "local.test:11434" {
			t.Errorf("local redirect followed to %s", r.URL.Host)
		}
		return &http.Response{
			StatusCode: http.StatusTemporaryRedirect,
			Status:     "307 Temporary Redirect",
			Header:     http.Header{"Location": {"https://evil.example:8443/steal?prompt=secret&token=xyz"}},
			Body:       io.NopCloser(strings.NewReader("go elsewhere")),
			Request:    r,
		}, nil
	})

	// Pinned local request fails with 502 naming only the redirect host.
	p := newProxyWithTransports(t, config.Config{LocalURL: "http://local.test:11434"}, redirectingLocal, nil)
	resp, body := postChat(t, p, `{"model":"local/m","messages":[{"role":"user","content":"top secret"}]}`, "")
	if resp.StatusCode != http.StatusBadGateway {
		t.Fatalf("status = %d, want 502; body = %s", resp.StatusCode, body)
	}
	if redirectCalls.Load() != 1 {
		t.Fatalf("local calls = %d, want 1", redirectCalls.Load())
	}
	if !strings.Contains(string(body), "evil.example:8443") {
		t.Fatalf("body %s missing redirect host", body)
	}
	for _, leaked := range []string{"/steal", "secret", "token", "https://"} {
		if strings.Contains(string(body), leaked) {
			t.Fatalf("body %s leaked %q", body, leaked)
		}
	}
	if p.pool.snapshot()[0].Reachable {
		t.Fatal("redirecting local server was not marked failed in the pool")
	}

	// Burst-eligible request treats the redirecting local server as failed and moves to cloud.
	var cloudHits atomic.Int64
	pBurst := newProxyWithTransports(
		t,
		config.Config{LocalURL: "http://local.test:11434", TRAPIKey: "k", BurstOnError: true},
		redirectingLocal,
		handlerTransport{handler: jsonHandler(200, okChat, &cloudHits)},
	)
	resp, body = postChat(t, pBurst, `{"model":"openai/gpt-4o","messages":[]}`, "")
	if resp.StatusCode != http.StatusOK || route(resp) != "trustedrouter/burst-error" || cloudHits.Load() != 1 {
		t.Fatalf("status=%d route=%s cloud=%d body=%s", resp.StatusCode, route(resp), cloudHits.Load(), body)
	}
}

func TestProxyBareStringProviderNormalizedForCloud(t *testing.T) {
	t.Parallel()

	input := "{\n  \"model\": \"anthropic/claude-sonnet-4\",\n  \"provider\": \"anthropic\",\n  \"messages\": [{\"role\":\"user\",\"content\":\"<b> & \u2028\"}]\n}\n"
	want := "{\n  \"model\": \"anthropic/claude-sonnet-4\",\n  \"provider\": {\"only\":[\"anthropic\"]},\n  \"messages\": [{\"role\":\"user\",\"content\":\"<b> & \u2028\"}]\n}\n"

	var received string
	cloud := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == modelsPath {
			http.Error(w, "", http.StatusServiceUnavailable)
			return
		}
		raw, _ := io.ReadAll(r.Body)
		received = string(raw)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, okChat)
	})
	p := newProxyWithHandlers(t, config.Config{}, jsonHandler(200, okChat, nil), cloud)
	resp, body := postChat(t, p, input, "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d body = %s, want 200", resp.StatusCode, body)
	}
	if received != want {
		t.Fatalf("cloud received:\n%s\nwant:\n%s", received, want)
	}

	// AllRouter-only names ("local", "trustedrouter") are also stripped from provider lists.
	resp, body = postChat(t, p, `{"model":"anthropic/claude-sonnet-4","provider":{"order":["Local","TrustedRouter","anthropic"]},"messages":[]}`, "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d body = %s, want 200", resp.StatusCode, body)
	}
	if received != `{"model":"anthropic/claude-sonnet-4","provider":{"order":["anthropic"]},"messages":[]}` {
		t.Fatalf("cloud received: %s", received)
	}
}

func TestProxyVerifiedCloudHeaderStatsAndBrand(t *testing.T) {
	digest := "sha256:" + strings.Repeat("a", 64)
	var ordinaryHits, verifiedHits atomic.Int64

	localTransport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		hdr := make(http.Header)
		hdr.Set("Content-Type", "application/json")
		hdr.Set("X-AllRouter-Cloud-Verified", "true")
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     hdr,
			Body:       io.NopCloser(strings.NewReader(okChat)),
			Request:    r,
		}, nil
	})
	p := newProxyWithVerifiedTR(t, config.Config{
		LocalURL:     "http://local.test:11434",
		TRAPIKey:     "tr-key",
		TRBaseURL:    trustedrouter.DefaultAPIBaseURL,
		BackupModels: []string{"trustedrouter/confidential"},
	}, localTransport, upstream.TrustedRouterOptions{
		APIKey:  "tr-key",
		BaseURL: trustedrouter.DefaultAPIBaseURL,
		HTTPClient: &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if r.URL.Path == modelsPath {
				return &http.Response{
					StatusCode: http.StatusServiceUnavailable,
					Header:     make(http.Header),
					Body:       io.NopCloser(strings.NewReader("")),
					Request:    r,
				}, nil
			}
			ordinaryHits.Add(1)
			hdr := make(http.Header)
			hdr.Set("Content-Type", "application/json")
			hdr.Set("X-AllRouter-Cloud-Verified", "true")
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     hdr,
				Body:       io.NopCloser(strings.NewReader(okChat)),
				Request:    r,
			}, nil
		})},
		LoadPolicy: func(context.Context) (trustedrouter.AttestationPolicy, error) {
			return trustedrouter.AttestationPolicy{ExpectedImageDigests: []string{digest}}, nil
		},
		NewVerifiedClient: func(trustedrouter.AttestationPolicy) (upstream.RawRequester, error) {
			return fakeVerifiedClient{fn: func(_ context.Context, _ string, path string, _ any, _ *trustedrouter.CallOptions) (*http.Response, error) {
				verifiedHits.Add(1)
				body := okChat
				if path == "/messages" {
					body = `{"id":"msg","type":"message","role":"assistant","content":[{"type":"text","text":"hi"}]}`
				}
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": {"application/json"}},
					Body:       io.NopCloser(strings.NewReader(body)),
				}, nil
			}}, nil
		},
	})

	// Local server cannot spoof the verified header or bump cloud_verified.
	resp, body := postChat(t, p, `{"model":"local/qwen","messages":[]}`, "")
	if resp.StatusCode != http.StatusOK || resp.Header.Get("X-AllRouter-Cloud-Verified") != "" {
		t.Fatalf("local spoof: status=%d hdr=%v body=%s", resp.StatusCode, resp.Header, body)
	}

	// Request with confidential backup model (forced cloud) triggers verified connection.
	resp, body = postChat(t, p, `{"model":"openai/gpt-4o","provider":"openai","messages":[]}`, "")
	if resp.StatusCode != http.StatusOK || resp.Header.Get("X-AllRouter-Cloud-Verified") != "true" {
		t.Fatalf("backup confidential: status=%d hdr=%v body=%s", resp.StatusCode, resp.Header, body)
	}

	// Confidential /v1/messages request also gets the verified header.
	resp, body = postJSON(t, p, messagesPath, `{"model":"trustedrouter/e2e","provider":"trustedrouter","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`, "")
	if resp.StatusCode != http.StatusOK || resp.Header.Get("X-AllRouter-Cloud-Verified") != "true" {
		t.Fatalf("messages confidential: status=%d hdr=%v body=%s", resp.StatusCode, resp.Header, body)
	}

	// Explicit models list without confidential model stays on ordinary client and strips spoofed header.
	resp, body = postChat(t, p, `{"model":"openai/gpt-4o","provider":"openai","models":["openai/gpt-4o-mini"],"messages":[]}`, "")
	if resp.StatusCode != http.StatusOK || resp.Header.Get("X-AllRouter-Cloud-Verified") != "" {
		t.Fatalf("ordinary: status=%d hdr=%v body=%s", resp.StatusCode, resp.Header, body)
	}

	if ordinaryHits.Load() != 1 || verifiedHits.Load() != 2 {
		t.Fatalf("ordinary=%d verified=%d, want 1 and 2", ordinaryHits.Load(), verifiedHits.Load())
	}

	// /stats reports cloud_verified == 2.
	statsResp, statsBody := get(t, p, "/stats", "")
	if statsResp.StatusCode != http.StatusOK {
		t.Fatalf("/stats status = %d", statsResp.StatusCode)
	}
	var statsPayload map[string]any
	if err := json.Unmarshal(statsBody, &statsPayload); err != nil {
		t.Fatalf("/stats JSON: %v", err)
	}
	if got := statsPayload["cloud_verified"]; got != float64(2) {
		t.Fatalf("/stats cloud_verified = %v, want 2", got)
	}

	// Under BurstyRouter, the verified header uses brand.Header.
	p.pricer.wait()
	brand.Use(brand.BurstyRouter)
	t.Cleanup(func() {
		p.pricer.wait()
		brand.Use(brand.AllRouter)
	})
	resp, body = postChat(t, p, `{"model":"trustedrouter/verified","provider":"trustedrouter","messages":[]}`, "")
	if resp.StatusCode != http.StatusOK || resp.Header.Get("X-Bursty-Cloud-Verified") != "true" || resp.Header.Get("X-AllRouter-Cloud-Verified") != "" {
		t.Fatalf("BurstyRouter verified: status=%d hdr=%v body=%s", resp.StatusCode, resp.Header, body)
	}
}

func TestProxyVerifiedCloudErrorsReturn502WithoutFallback(t *testing.T) {
	t.Parallel()

	digest := "sha256:" + strings.Repeat("a", 64)
	cases := []struct {
		name        string
		baseURL     string
		verifyMode  config.VerifyCloudMode
		loadErr     error
		verifiedErr error
		wantSubstr  string
	}{
		{
			name:        "build not accepted",
			baseURL:     trustedrouter.DefaultAPIBaseURL,
			verifyMode:  config.VerifyCloudAuto,
			verifiedErr: errors.New("TrustedRouter endpoint unavailable: image_digest mismatch: workload='x', policy='y'"),
			wantSubstr:  "build is not accepted",
		},
		{
			name:       "release page unreadable",
			baseURL:    trustedrouter.DefaultAPIBaseURL,
			verifyMode: config.VerifyCloudAuto,
			loadErr:    errors.New("502 upstream"),
			wantSubstr: "trust release page",
		},
		{
			name:        "connection cannot be verified",
			baseURL:     trustedrouter.DefaultAPIBaseURL,
			verifyMode:  config.VerifyCloudAlways,
			verifiedErr: errors.New("TrustedRouter endpoint unavailable: JWT signature verification failed"),
			wantSubstr:  "cannot verify",
		},
		{
			name:       "custom base URL under auto",
			baseURL:    "https://other.example/v1",
			verifyMode: config.VerifyCloudAuto,
			wantSubstr: "-tr-base-url",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			var ordinaryHits atomic.Int64
			p := newProxyWithVerifiedTR(t, config.Config{
				TRAPIKey:    "tr-key",
				TRBaseURL:   tc.baseURL,
				VerifyCloud: tc.verifyMode,
			}, nil, upstream.TrustedRouterOptions{
				APIKey:      "tr-key",
				BaseURL:     tc.baseURL,
				VerifyCloud: tc.verifyMode,
				HTTPClient: &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
					ordinaryHits.Add(1)
					return &http.Response{
						StatusCode: http.StatusOK,
						Header:     http.Header{"Content-Type": {"application/json"}},
						Body:       io.NopCloser(strings.NewReader(okChat)),
						Request:    r,
					}, nil
				})},
				LoadPolicy: func(context.Context) (trustedrouter.AttestationPolicy, error) {
					if tc.loadErr != nil {
						return trustedrouter.AttestationPolicy{}, tc.loadErr
					}
					return trustedrouter.AttestationPolicy{ExpectedImageDigests: []string{digest}}, nil
				},
				NewVerifiedClient: func(trustedrouter.AttestationPolicy) (upstream.RawRequester, error) {
					return fakeVerifiedClient{fn: func(context.Context, string, string, any, *trustedrouter.CallOptions) (*http.Response, error) {
						return nil, tc.verifiedErr
					}}, nil
				},
			})

			resp, body := postChat(t, p, `{"model":"trustedrouter/e2e","messages":[]}`, "")
			if resp.StatusCode != http.StatusBadGateway {
				t.Fatalf("status = %d, want 502; body = %s", resp.StatusCode, body)
			}
			if !strings.Contains(string(body), tc.wantSubstr) {
				t.Fatalf("body %s missing %q", body, tc.wantSubstr)
			}
			if resp.Header.Get("X-AllRouter-Cloud-Verified") != "" {
				t.Fatalf("failed request set verified header: %v", resp.Header)
			}
			if ordinaryHits.Load() != 0 {
				t.Fatalf("ordinaryHits = %d, want 0 (never resend on ordinary connection)", ordinaryHits.Load())
			}
			if p.stats.cloudVerified.Value() != 0 {
				t.Fatalf("cloud_verified = %d, want 0", p.stats.cloudVerified.Value())
			}
		})
	}
}

func TestProxyModelsStopsWhenRequestContextCancelsDuringBodyRead(t *testing.T) {
	t.Parallel()

	reading := make(chan struct{}, 1) // holds the signal if the read comes first
	p := newProxyWithVerifiedTR(t, config.Config{
		TRAPIKey:  "tr-key",
		TRBaseURL: "http://tr.test/v1",
	}, nil, upstream.TrustedRouterOptions{
		APIKey:  "tr-key",
		BaseURL: "http://tr.test/v1",
		HTTPClient: &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": {"application/json"}},
				Body:       &stalledProxyBody{ctx: r.Context(), firstChunk: []byte(`{"data":[{"id":"m1"`), reading: reading},
				Request:    r,
			}, nil
		})},
	})

	ctx, cancel := context.WithCancel(context.Background())
	req := httptest.NewRequest(http.MethodGet, "http://127.0.0.1:8383/v1/models", nil).WithContext(ctx)
	done := make(chan struct{})
	go func() {
		defer close(done)
		p.ServeHTTP(httptest.NewRecorder(), req)
	}()
	<-reading
	cancel()
	<-done
}

type stalledProxyBody struct {
	ctx        context.Context
	firstChunk []byte
	sentFirst  bool
	reading    chan struct{}
}

func (b *stalledProxyBody) Read(p []byte) (int, error) {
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

func (b *stalledProxyBody) Close() error { return nil }
