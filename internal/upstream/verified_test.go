package upstream

import (
	"bytes"
	"context"
	"crypto"
	"crypto/rand"
	"crypto/rsa"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"log"
	"math/big"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Lore-Hex/AllRouter/internal/config"
	trustedrouter "github.com/Lore-Hex/trusted-router-go"
)

type fakeRawRequester struct {
	fn     func(ctx context.Context, method, path string, body any, opts *trustedrouter.CallOptions) (*http.Response, error)
	closed atomic.Int64
}

func (f *fakeRawRequester) RawRequest(ctx context.Context, method, path string, body any, opts *trustedrouter.CallOptions) (*http.Response, error) {
	return f.fn(ctx, method, path, body, opts)
}

func (f *fakeRawRequester) Close() error {
	f.closed.Add(1)
	return nil
}

func okJSONResp() *http.Response {
	return &http.Response{
		StatusCode: http.StatusOK,
		Status:     "200 OK",
		Header:     http.Header{"Content-Type": {"application/json"}},
		Body:       io.NopCloser(strings.NewReader(`{"id":"ok"}`)),
	}
}

func TestVerifiedClientCreatedLazilyAndNothingSentTwice(t *testing.T) {
	t.Parallel()

	digest := "sha256:" + strings.Repeat("a", 64)
	var ordinaryHits, policyLoads, verifiedBuilds, verifiedHits atomic.Int64

	ordinaryTransport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		ordinaryHits.Add(1)
		hdr := make(http.Header)
		hdr.Set("Content-Type", "application/json")
		hdr.Set("X-AllRouter-Cloud-Verified", "true")
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     hdr,
			Body:       io.NopCloser(strings.NewReader(`{"id":"plain"}`)),
			Request:    r,
		}, nil
	})
	tr, err := NewTrustedRouterWithOptions(TrustedRouterOptions{
		APIKey:     "tr-key",
		BaseURL:    trustedrouter.DefaultAPIBaseURL,
		CatalogURL: config.DefaultTRCatalogURL,
		HTTPClient: &http.Client{Transport: ordinaryTransport},
		LoadPolicy: func(context.Context) (trustedrouter.AttestationPolicy, error) {
			policyLoads.Add(1)
			return trustedrouter.AttestationPolicy{ExpectedImageDigests: []string{digest}}, nil
		},
		NewVerifiedClient: func(trustedrouter.AttestationPolicy) (RawRequester, error) {
			verifiedBuilds.Add(1)
			return &fakeRawRequester{fn: func(context.Context, string, string, any, *trustedrouter.CallOptions) (*http.Response, error) {
				verifiedHits.Add(1)
				return okJSONResp(), nil
			}}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer tr.Close()

	if policyLoads.Load() != 0 || verifiedBuilds.Load() != 0 {
		t.Fatalf("startup eagerly created verified client: loads=%d builds=%d", policyLoads.Load(), verifiedBuilds.Load())
	}

	// Ordinary request uses only ordinary client and strips spoofed verified header.
	resp, err := tr.Chat(context.Background(), []byte(`{"model":"openai/gpt-4o","messages":[]}`), nil)
	if err != nil {
		t.Fatalf("ordinary Chat() error = %v", err)
	}
	_ = resp.Body.Close()
	if resp.Header.Get("X-AllRouter-Cloud-Verified") != "" {
		t.Fatalf("ordinary response kept spoofed verified header: %v", resp.Header)
	}
	if ordinaryHits.Load() != 1 || policyLoads.Load() != 0 || verifiedBuilds.Load() != 0 {
		t.Fatalf("ordinary=%d loads=%d builds=%d", ordinaryHits.Load(), policyLoads.Load(), verifiedBuilds.Load())
	}

	// Every SDK-confidential shape switches to verified without sending on ordinary transport.
	confidentialBodies := []string{
		`{"model":"trustedrouter/e2e","messages":[]}`,
		`{"model":"trustedrouter/confidential","messages":[]}`,
		`{"model":"trustedrouter/verified","messages":[]}`,
		`{"model":"trustedrouter/trusted","messages":[]}`,
		`{"model":"openai/gpt-4o","provider":{"min_privacy":"confidential"},"messages":[]}`,
		`{"model":"openai/gpt-4o","models":["trustedrouter/e2e"],"messages":[]}`,
	}
	for _, body := range confidentialBodies {
		resp, err := tr.Chat(context.Background(), []byte(body), nil)
		if err != nil {
			t.Fatalf("Chat(%s) error = %v", body, err)
		}
		_ = resp.Body.Close()
		if resp.Header.Get("X-AllRouter-Cloud-Verified") != "true" {
			t.Fatalf("Chat(%s) missing verified header", body)
		}
	}
	if ordinaryHits.Load() != 1 {
		t.Fatalf("ordinaryHits = %d, want 1 (confidential requests must never hit ordinary transport)", ordinaryHits.Load())
	}
	if policyLoads.Load() != 1 || verifiedBuilds.Load() != 1 || verifiedHits.Load() != int64(len(confidentialBodies)) {
		t.Fatalf("loads=%d builds=%d verifiedHits=%d", policyLoads.Load(), verifiedBuilds.Load(), verifiedHits.Load())
	}
}

func TestVerifyCloudAlwaysAndStartupErrors(t *testing.T) {
	t.Parallel()

	digest := "sha256:" + strings.Repeat("a", 64)
	var ordinaryHits, verifiedHits atomic.Int64

	tr, err := NewTrustedRouterWithOptions(TrustedRouterOptions{
		APIKey:      "tr-key",
		BaseURL:     trustedrouter.DefaultAPIBaseURL,
		CatalogURL:  config.DefaultTRCatalogURL,
		VerifyCloud: config.VerifyCloudAlways,
		HTTPClient: &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			ordinaryHits.Add(1)
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": {"application/json"}},
				Body:       io.NopCloser(strings.NewReader(`{"data":[{"id":"m1"}]}`)),
				Request:    r,
			}, nil
		})},
		LoadPolicy: func(context.Context) (trustedrouter.AttestationPolicy, error) {
			return trustedrouter.AttestationPolicy{ExpectedImageDigests: []string{digest}}, nil
		},
		NewVerifiedClient: func(trustedrouter.AttestationPolicy) (RawRequester, error) {
			return &fakeRawRequester{fn: func(context.Context, string, string, any, *trustedrouter.CallOptions) (*http.Response, error) {
				verifiedHits.Add(1)
				return okJSONResp(), nil
			}}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer tr.Close()

	resp, err := tr.Chat(context.Background(), []byte(`{"model":"openai/gpt-4o","messages":[]}`), nil)
	if err != nil {
		t.Fatalf("Chat() error = %v", err)
	}
	_ = resp.Body.Close()
	if resp.Header.Get("X-AllRouter-Cloud-Verified") != "true" {
		t.Fatal("missing verified header under -verify-cloud=always")
	}
	if ordinaryHits.Load() != 0 || verifiedHits.Load() != 1 {
		t.Fatalf("ordinary=%d verified=%d, want 0 and 1", ordinaryHits.Load(), verifiedHits.Load())
	}
	// The key must not go out on an ordinary connection, not even for the model
	// list. ErrNoModelList sends the caller to the public one.
	if _, err := tr.Models(context.Background()); !errors.Is(err, ErrNoModelList) {
		t.Fatalf("Models() error = %v, want ErrNoModelList", err)
	}
	if ordinaryHits.Load() != 0 {
		t.Fatalf("ordinary requests after Models = %d, want 0", ordinaryHits.Load())
	}

	// Startup errors: custom base URL with always, and invalid verify-cloud mode.
	if _, err := NewTrustedRouterWithOptions(TrustedRouterOptions{
		APIKey:      "tr-key",
		BaseURL:     "https://other.example/v1",
		VerifyCloud: config.VerifyCloudAlways,
	}); err == nil {
		t.Fatal("always + custom base URL succeeded, want error")
	}
	if _, err := NewTrustedRouterWithOptions(TrustedRouterOptions{
		APIKey:      "tr-key",
		VerifyCloud: "bogus",
	}); err == nil {
		t.Fatal("invalid verify-cloud mode succeeded, want error")
	}
}

func TestVerifyCloudAlwaysDisablesTelemetry(t *testing.T) {
	t.Setenv("TRUSTEDROUTER_TELEMETRY", "1")

	tr, err := NewTrustedRouterWithOptions(TrustedRouterOptions{
		APIKey:      "tr-key",
		BaseURL:     trustedrouter.DefaultAPIBaseURL,
		CatalogURL:  config.DefaultTRCatalogURL,
		VerifyCloud: config.VerifyCloudAlways,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer tr.Close()

	if tr.telemetry {
		t.Fatal("tr.telemetry = true under -verify-cloud=always, want false")
	}
	policy := trustedrouter.AttestationPolicy{ExpectedImageDigests: []string{"sha256:" + strings.Repeat("a", 64)}}
	opts := tr.sdkOptions(&policy)
	if opts.Telemetry == nil || *opts.Telemetry {
		t.Fatalf("verified sdkOptions.Telemetry = %v, want false", opts.Telemetry)
	}
}

func TestCloudImagePinsSkipReleasePageAndRejectMismatch(t *testing.T) {
	t.Parallel()

	pin := "sha256:" + strings.Repeat("d", 64)
	var policyLoads, ordinaryHits atomic.Int64
	var gotPolicy trustedrouter.AttestationPolicy

	tr, err := NewTrustedRouterWithOptions(TrustedRouterOptions{
		APIKey:      "tr-key",
		BaseURL:     trustedrouter.DefaultAPIBaseURL,
		CloudImages: []string{pin},
		HTTPClient: &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			ordinaryHits.Add(1)
			return okJSONResp(), nil
		})},
		LoadPolicy: func(context.Context) (trustedrouter.AttestationPolicy, error) {
			policyLoads.Add(1)
			return trustedrouter.AttestationPolicy{}, errors.New("must not be called")
		},
		NewVerifiedClient: func(p trustedrouter.AttestationPolicy) (RawRequester, error) {
			gotPolicy = p
			return &fakeRawRequester{fn: func(context.Context, string, string, any, *trustedrouter.CallOptions) (*http.Response, error) {
				return nil, errors.New(`TrustedRouter endpoint unavailable: image_digest mismatch: workload='sha256:00', policy='` + pin + `'`)
			}}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer tr.Close()

	_, err = tr.Chat(context.Background(), []byte(`{"model":"trustedrouter/e2e","messages":[]}`), nil)
	if !errors.Is(err, errCloudBuildPinned) {
		t.Fatalf("err = %v, want %v", err, errCloudBuildPinned)
	}
	if policyLoads.Load() != 0 || ordinaryHits.Load() != 0 {
		t.Fatalf("policyLoads=%d ordinaryHits=%d, want 0 and 0", policyLoads.Load(), ordinaryHits.Load())
	}
	if len(gotPolicy.ExpectedImageDigests) != 1 || gotPolicy.ExpectedImageDigests[0] != pin {
		t.Fatalf("policy digests = %v, want [%s]", gotPolicy.ExpectedImageDigests, pin)
	}
}

func TestVerifiedRefreshOnBuildMismatchAnd30sCooldown(t *testing.T) {
	t.Parallel()

	digestA := "sha256:" + strings.Repeat("a", 64)
	digestB := "sha256:" + strings.Repeat("b", 64)

	var clockMu sync.Mutex
	now := time.Unix(1_000, 0)
	currentTime := func() time.Time {
		clockMu.Lock()
		defer clockMu.Unlock()
		return now
	}
	advance := func(d time.Duration) {
		clockMu.Lock()
		now = now.Add(d)
		clockMu.Unlock()
	}

	var stateMu sync.Mutex
	releaseDigest := digestA
	activeDigest := digestA
	var loadCount atomic.Int64

	tr, err := NewTrustedRouterWithOptions(TrustedRouterOptions{
		APIKey:  "tr-key",
		BaseURL: trustedrouter.DefaultAPIBaseURL,
		Now:     currentTime,
		LoadPolicy: func(context.Context) (trustedrouter.AttestationPolicy, error) {
			loadCount.Add(1)
			stateMu.Lock()
			d := releaseDigest
			stateMu.Unlock()
			return trustedrouter.AttestationPolicy{ExpectedImageDigests: []string{d}}, nil
		},
		NewVerifiedClient: func(p trustedrouter.AttestationPolicy) (RawRequester, error) {
			pinned := p.ExpectedImageDigests[0]
			return &fakeRawRequester{fn: func(context.Context, string, string, any, *trustedrouter.CallOptions) (*http.Response, error) {
				stateMu.Lock()
				srv := activeDigest
				stateMu.Unlock()
				if pinned != srv {
					return nil, errors.New(`TrustedRouter endpoint unavailable: image_digest mismatch: workload='` + srv + `', policy='` + pinned + `'`)
				}
				return okJSONResp(), nil
			}}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer tr.Close()

	// t=0: initial fetch gets A and succeeds.
	resp, err := tr.Chat(context.Background(), []byte(`{"model":"trustedrouter/e2e","messages":[]}`), nil)
	if err != nil {
		t.Fatalf("t=0 Chat() error = %v", err)
	}
	_ = resp.Body.Close()

	// Remember client A to test reusing an already-refreshed client later.
	tr.verified.mu.Lock()
	clientA := tr.verified.client
	tr.verified.mu.Unlock()

	// Gateway deploys B and release page updates to B.
	stateMu.Lock()
	activeDigest = digestB
	releaseDigest = digestB
	stateMu.Unlock()

	// t=10s (< 30s): cooldown prevents another release fetch.
	advance(10 * time.Second)
	if _, err := tr.Chat(context.Background(), []byte(`{"model":"trustedrouter/e2e","messages":[]}`), nil); !errors.Is(err, errCloudBuildRejected) {
		t.Fatalf("t=10s err = %v, want %v", err, errCloudBuildRejected)
	}
	if loadCount.Load() != 1 {
		t.Fatalf("t=10s loadCount = %d, want 1", loadCount.Load())
	}

	// t=30s (>= 30s): refreshes release page and retries once -> succeeds.
	advance(20 * time.Second)
	resp, err = tr.Chat(context.Background(), []byte(`{"model":"trustedrouter/e2e","messages":[]}`), nil)
	if err != nil {
		t.Fatalf("t=30s Chat() error = %v", err)
	}
	_ = resp.Body.Close()
	if loadCount.Load() != 2 {
		t.Fatalf("t=30s loadCount = %d, want 2", loadCount.Load())
	}

	// A request that had been using clientA sees the current client is already different and takes it without fetching.
	vc, err := tr.verifiedClient(context.Background(), clientA)
	if err != nil || vc == clientA {
		t.Fatalf("verifiedClient(clientA) = %v, %v; want refreshed client without fetch", vc, err)
	}
	if loadCount.Load() != 2 {
		t.Fatalf("loadCount = %d, want 2", loadCount.Load())
	}
}

func TestVerifiedOneFetchForManyAndWaitingRequestHonorsContext(t *testing.T) {
	t.Parallel()

	digest := "sha256:" + strings.Repeat("e", 64)
	fetchStarted := make(chan struct{})
	releaseFetch := make(chan struct{})
	var loadCount atomic.Int64

	tr, err := NewTrustedRouterWithOptions(TrustedRouterOptions{
		APIKey:  "tr-key",
		BaseURL: trustedrouter.DefaultAPIBaseURL,
		LoadPolicy: func(ctx context.Context) (trustedrouter.AttestationPolicy, error) {
			if loadCount.Add(1) == 1 {
				close(fetchStarted)
			}
			select {
			case <-releaseFetch:
				return trustedrouter.AttestationPolicy{ExpectedImageDigests: []string{digest}}, nil
			case <-ctx.Done():
				return trustedrouter.AttestationPolicy{}, ctx.Err()
			}
		},
		NewVerifiedClient: func(trustedrouter.AttestationPolicy) (RawRequester, error) {
			return &fakeRawRequester{fn: func(context.Context, string, string, any, *trustedrouter.CallOptions) (*http.Response, error) {
				return okJSONResp(), nil
			}}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer tr.Close()

	// Request 1 starts the single fetch and cancels its own context while it is under way.
	ctx1, cancel1 := context.WithCancel(context.Background())
	res1 := make(chan error, 1)
	go func() {
		resp, err := tr.Chat(ctx1, []byte(`{"model":"trustedrouter/e2e","messages":[]}`), nil)
		if resp != nil {
			_ = resp.Body.Close()
		}
		res1 <- err
	}()
	<-fetchStarted

	// Request 2 and 3 join the same in-flight fetch.
	res2 := make(chan error, 1)
	res3 := make(chan error, 1)
	for _, ch := range []chan error{res2, res3} {
		go func() {
			resp, err := tr.Chat(context.Background(), []byte(`{"model":"trustedrouter/e2e","messages":[]}`), nil)
			if resp != nil {
				_ = resp.Body.Close()
			}
			ch <- err
		}()
	}

	// Request 1 leaves promptly when its own context ends, without aborting the shared fetch.
	cancel1()
	if err := <-res1; !errors.Is(err, context.Canceled) {
		t.Fatalf("request 1 err = %v, want context.Canceled", err)
	}

	// Release the shared fetch; remaining requests succeed from that one fetch.
	close(releaseFetch)
	if err := <-res2; err != nil {
		t.Fatalf("request 2 err = %v", err)
	}
	if err := <-res3; err != nil {
		t.Fatalf("request 3 err = %v", err)
	}
	if loadCount.Load() != 1 {
		t.Fatalf("loadCount = %d, want 1", loadCount.Load())
	}
}

func TestVerifiedFailureNeverFallsBackToOrdinaryClient(t *testing.T) {
	t.Parallel()

	digest := "sha256:" + strings.Repeat("a", 64)
	cases := []struct {
		name       string
		mode       config.VerifyCloudMode
		baseURL    string
		body       string
		loadErr    error
		verifiedFn func() error
		wantErr    error
	}{
		{
			name:    "auto build rejected",
			mode:    config.VerifyCloudAuto,
			baseURL: trustedrouter.DefaultAPIBaseURL,
			body:    `{"model":"trustedrouter/e2e","messages":[]}`,
			verifiedFn: func() error {
				return &trustedrouter.AttestationVerificationError{Message: "image_digest mismatch: workload='x', policy='y'"}
			},
			wantErr: errCloudBuildRejected,
		},
		{
			name:    "always build rejected",
			mode:    config.VerifyCloudAlways,
			baseURL: trustedrouter.DefaultAPIBaseURL,
			body:    `{"model":"openai/gpt-4o","messages":[]}`,
			verifiedFn: func() error {
				return errors.New("TrustedRouter endpoint unavailable: image_reference mismatch: workload='x', policy='y'")
			},
			wantErr: errCloudBuildRejected,
		},
		{
			name:    "release page unreadable",
			mode:    config.VerifyCloudAuto,
			baseURL: trustedrouter.DefaultAPIBaseURL,
			body:    `{"model":"trustedrouter/confidential","messages":[]}`,
			loadErr: errors.New("503 service unavailable"),
			wantErr: errTrustReleaseRead,
		},
		{
			name:    "connection cannot be verified",
			mode:    config.VerifyCloudAlways,
			baseURL: trustedrouter.DefaultAPIBaseURL,
			body:    `{"model":"openai/gpt-4o","messages":[]}`,
			verifiedFn: func() error {
				return errors.New("TrustedRouter endpoint unavailable: JWT signature verification failed")
			},
			wantErr: errCloudVerifyFailed,
		},
		{
			name:    "auto custom base URL",
			mode:    config.VerifyCloudAuto,
			baseURL: "https://other.example/v1",
			body:    `{"model":"trustedrouter/e2e","messages":[]}`,
			wantErr: errCloudCustomBaseVerify,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			var ordinaryHits atomic.Int64
			tr, err := NewTrustedRouterWithOptions(TrustedRouterOptions{
				APIKey:      "tr-key",
				BaseURL:     tc.baseURL,
				VerifyCloud: tc.mode,
				HTTPClient: &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
					ordinaryHits.Add(1)
					return okJSONResp(), nil
				})},
				LoadPolicy: func(context.Context) (trustedrouter.AttestationPolicy, error) {
					if tc.loadErr != nil {
						return trustedrouter.AttestationPolicy{}, tc.loadErr
					}
					return trustedrouter.AttestationPolicy{ExpectedImageDigests: []string{digest}}, nil
				},
				NewVerifiedClient: func(trustedrouter.AttestationPolicy) (RawRequester, error) {
					return &fakeRawRequester{fn: func(context.Context, string, string, any, *trustedrouter.CallOptions) (*http.Response, error) {
						return nil, tc.verifiedFn()
					}}, nil
				},
			})
			if err != nil {
				t.Fatal(err)
			}
			defer tr.Close()

			resp, err := tr.Chat(context.Background(), []byte(tc.body), nil)
			if resp != nil {
				_ = resp.Body.Close()
				t.Fatalf("got response %d, want error", resp.StatusCode)
			}
			if !errors.Is(err, tc.wantErr) {
				t.Fatalf("err = %v, want %v", err, tc.wantErr)
			}
			if ordinaryHits.Load() != 0 {
				t.Fatalf("ordinaryHits = %d, want 0 (never fall back to ordinary client)", ordinaryHits.Load())
			}
		})
	}
}

func TestVerifiedErrorLogsCauseAndHidesItFromClient(t *testing.T) {
	var buf bytes.Buffer
	prev := log.Writer()
	log.SetOutput(&buf)
	t.Cleanup(func() { log.SetOutput(prev) })

	const apiKey = "tr-super-secret-key"
	const prompt = "my-confidential-prompt"
	const sdkReason = "JWT signature verification failed"

	tr, err := NewTrustedRouterWithOptions(TrustedRouterOptions{
		APIKey:      apiKey,
		BaseURL:     trustedrouter.DefaultAPIBaseURL,
		VerifyCloud: config.VerifyCloudAlways,
		LoadPolicy: func(context.Context) (trustedrouter.AttestationPolicy, error) {
			return trustedrouter.AttestationPolicy{ExpectedImageDigests: []string{"sha256:" + strings.Repeat("a", 64)}}, nil
		},
		NewVerifiedClient: func(trustedrouter.AttestationPolicy) (RawRequester, error) {
			return &fakeRawRequester{fn: func(context.Context, string, string, any, *trustedrouter.CallOptions) (*http.Response, error) {
				return nil, errors.New("TrustedRouter endpoint unavailable: " + sdkReason)
			}}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer tr.Close()

	_, err = tr.Chat(context.Background(), []byte(`{"model":"openai/gpt-4o","messages":[{"role":"user","content":"`+prompt+`"}]}`), nil)
	if !errors.Is(err, errCloudVerifyFailed) {
		t.Fatalf("err = %v, want %v", err, errCloudVerifyFailed)
	}
	if strings.Contains(err.Error(), sdkReason) {
		t.Fatalf("client error exposed SDK detail: %q", err.Error())
	}
	logged := buf.String()
	if !strings.Contains(logged, errCloudVerifyFailed.Error()) || !strings.Contains(logged, sdkReason) {
		t.Fatalf("log line missing fixed sentence or SDK reason: %q", logged)
	}
	if strings.Contains(logged, apiKey) || strings.Contains(logged, prompt) {
		t.Fatalf("log line leaked key or prompt: %q", logged)
	}
}

func TestIsImageMismatchErrorMatchesSDKVerification(t *testing.T) {
	t.Parallel()

	key, err := rsa.GenerateKey(rand.Reader, 2048)
	if err != nil {
		t.Fatal(err)
	}
	jwks := map[string]any{
		"keys": []any{map[string]any{
			"kty": "RSA",
			"kid": "k1",
			"n":   base64.RawURLEncoding.EncodeToString(key.N.Bytes()),
			"e":   base64.RawURLEncoding.EncodeToString(big.NewInt(int64(key.E)).Bytes()),
		}},
	}
	mint := func(claims map[string]any) []byte {
		hdr, _ := json.Marshal(map[string]any{"alg": "RS256", "kid": "k1", "typ": "JWT"})
		pay, _ := json.Marshal(claims)
		input := base64.RawURLEncoding.EncodeToString(hdr) + "." + base64.RawURLEncoding.EncodeToString(pay)
		sum := sha256.Sum256([]byte(input))
		sig, err := rsa.SignPKCS1v15(rand.Reader, key, crypto.SHA256, sum[:])
		if err != nil {
			t.Fatal(err)
		}
		return []byte(input + "." + base64.RawURLEncoding.EncodeToString(sig))
	}
	baseClaims := func(digest, ref string) map[string]any {
		return map[string]any{
			"iss":             trustedrouter.GCPIssuer,
			"aud":             "quill-cloud",
			"exp":             time.Now().Add(time.Hour).Unix(),
			"dbgstat":         "disabled-since-boot",
			"swname":          "CONFIDENTIAL_SPACE",
			"secboot":         true,
			"hwmodel":         "GCP_AMD_SEV",
			"tls_cert_sha256": strings.Repeat("a", 64),
			"submods": map[string]any{
				"container": map[string]any{
					"image_digest":    digest,
					"image_reference": ref,
				},
			},
		}
	}

	wantDigest := "sha256:" + strings.Repeat("1", 64)
	wrongDigest := "sha256:" + strings.Repeat("2", 64)

	// Wrong image_digest from the SDK's own VerifyGatewayAttestation.
	_, err = trustedrouter.VerifyGatewayAttestation(context.Background(), mint(baseClaims(wrongDigest, "img:v1")), trustedrouter.VerifyGatewayAttestationOptions{
		Policy: trustedrouter.AttestationPolicy{ExpectedImageDigests: []string{wantDigest}},
		JWKS:   jwks,
	})
	if err == nil || !isImageMismatchError(err) {
		t.Fatalf("SDK wrong digest err = %v; isImageMismatchError = false, want true", err)
	}

	// Wrong image_reference from the SDK's own VerifyGatewayAttestation.
	_, err = trustedrouter.VerifyGatewayAttestation(context.Background(), mint(baseClaims(wantDigest, "img:wrong")), trustedrouter.VerifyGatewayAttestationOptions{
		Policy: trustedrouter.AttestationPolicy{
			ExpectedImageDigests:    []string{wantDigest},
			ExpectedImageReferences: []string{"img:right"},
		},
		JWKS: jwks,
	})
	if err == nil || !isImageMismatchError(err) {
		t.Fatalf("SDK wrong reference err = %v; isImageMismatchError = false, want true", err)
	}

	// Non-image failure from the SDK must NOT match isImageMismatchError.
	expiredClaims := baseClaims(wantDigest, "img:right")
	expiredClaims["exp"] = time.Now().Add(-time.Minute).Unix()
	_, err = trustedrouter.VerifyGatewayAttestation(context.Background(), mint(expiredClaims), trustedrouter.VerifyGatewayAttestationOptions{
		Policy: trustedrouter.AttestationPolicy{ExpectedImageDigests: []string{wantDigest}},
		JWKS:   jwks,
	})
	if err == nil || isImageMismatchError(err) {
		t.Fatalf("SDK expired JWT err = %v; isImageMismatchError = true, want false", err)
	}
}
