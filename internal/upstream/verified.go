package upstream

import (
	"context"
	"encoding/json"
	"errors"
	"log"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/Lore-Hex/AllRouter/internal/brand"
	"github.com/Lore-Hex/AllRouter/internal/config"
	trustedrouter "github.com/Lore-Hex/trusted-router-go"
)

// trustReleaseRefreshInterval bounds how often a rejected build re-reads the trust release.
const trustReleaseRefreshInterval = 30 * time.Second

var (
	errCloudCustomBaseVerify = errors.New("verified cloud connections require TrustedRouter's own -tr-base-url; remove the custom -tr-base-url or use a non-confidential model")
	errCloudBuildPinned      = errors.New("cloud gateway build is not in the configured -cloud-image list; update -cloud-image or remove it to follow TrustedRouter's trust release")
	errCloudBuildRejected    = errors.New("cloud gateway build is not accepted by TrustedRouter's trust release; retry shortly or pin the expected build with -cloud-image")
	errTrustReleaseRead      = errors.New("cannot read TrustedRouter's trust release page to verify the cloud gateway; retry shortly or pin an image digest with -cloud-image")
	errCloudVerifyFailed     = errors.New("cannot verify the cloud gateway connection; retry shortly or check network access to TrustedRouter")
)

// RawRequester is the subset of *trustedrouter.Client used for verified calls.
type RawRequester interface {
	RawRequest(ctx context.Context, method, path string, body any, opts *trustedrouter.CallOptions) (*http.Response, error)
	Close() error
}

// verifiedClient wraps RawRequester in a pointer so client identity checks never panic.
type verifiedClient struct{ RawRequester }

type verifiedState struct {
	mu        sync.Mutex
	client    *verifiedClient
	fetchedAt time.Time
	fetching  chan struct{}
	fetchErr  error
}

func (t *TrustedRouter) rawPostVerified(ctx context.Context, path string, body []byte, opts *trustedrouter.CallOptions, cause error) (*http.Response, error) {
	if !config.IsTrustedRouterBaseURL(t.opts.BaseURL) {
		return nil, logVerifyError(errCloudCustomBaseVerify, cause)
	}
	var rejected *verifiedClient
	var lastErr error
	for range 2 {
		vc, err := t.verifiedClient(ctx, rejected)
		if err != nil {
			if ctx.Err() != nil {
				return nil, ctx.Err()
			}
			if errors.Is(err, errCloudBuildRejected) {
				return nil, logVerifyError(errCloudBuildRejected, lastErr)
			}
			if len(t.opts.CloudImages) > 0 {
				return nil, logVerifyError(errCloudVerifyFailed, err)
			}
			return nil, logVerifyError(errTrustReleaseRead, err)
		}
		resp, err := vc.RawRequest(ctx, http.MethodPost, path, json.RawMessage(body), opts)
		if err == nil {
			if resp.Header == nil {
				resp.Header = make(http.Header)
			}
			resp.Header.Set(brand.Header("Cloud-Verified"), "true")
			return resp, nil
		}
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		if !isImageMismatchError(err) {
			return nil, logVerifyError(errCloudVerifyFailed, err)
		}
		if len(t.opts.CloudImages) > 0 {
			return nil, logVerifyError(errCloudBuildPinned, err)
		}
		rejected, lastErr = vc, err
	}
	return nil, logVerifyError(errCloudBuildRejected, lastErr)
}

func (t *TrustedRouter) verifiedClient(ctx context.Context, rejected *verifiedClient) (*verifiedClient, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	t.verified.mu.Lock()
	ch := t.verified.fetching
	if ch == nil {
		if t.verified.client != nil && t.verified.client != rejected {
			c := t.verified.client
			t.verified.mu.Unlock()
			return c, nil
		}
		if rejected != nil && !t.verified.fetchedAt.IsZero() && t.opts.Now().Sub(t.verified.fetchedAt) < trustReleaseRefreshInterval {
			t.verified.mu.Unlock()
			return nil, errCloudBuildRejected
		}
		ch = make(chan struct{})
		t.verified.fetching = ch
		go t.fetchVerifiedClient(ch)
	}
	t.verified.mu.Unlock()

	select {
	case <-ch:
		t.verified.mu.Lock()
		c, err := t.verified.client, t.verified.fetchErr
		t.verified.mu.Unlock()
		if err != nil {
			return nil, err
		}
		return c, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

func (t *TrustedRouter) fetchVerifiedClient(ch chan struct{}) {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	var policy trustedrouter.AttestationPolicy
	var client RawRequester
	var err error
	if len(t.opts.CloudImages) > 0 {
		policy.ExpectedImageDigests = append([]string(nil), t.opts.CloudImages...)
	} else if t.opts.LoadPolicy != nil {
		policy, err = t.opts.LoadPolicy(ctx)
	} else {
		policy, err = trustedrouter.PolicyFromTrustRelease(ctx, trustedrouter.PolicyFromTrustReleaseOptions{HTTPClient: t.opts.HTTPClient})
	}
	if err == nil {
		if t.opts.NewVerifiedClient != nil {
			client, err = t.opts.NewVerifiedClient(policy)
		} else {
			client, err = trustedrouter.NewClient(t.sdkOptions(&policy))
		}
	}

	var old *verifiedClient
	t.verified.mu.Lock()
	if len(t.opts.CloudImages) == 0 {
		t.verified.fetchedAt = t.opts.Now()
	}
	if err == nil {
		old, t.verified.client = t.verified.client, &verifiedClient{client}
	}
	t.verified.fetchErr, t.verified.fetching = err, nil
	t.verified.mu.Unlock()
	close(ch)
	if old != nil {
		// SDK Close only flushes and stops telemetry; running streams stay open.
		_ = old.Close()
	}
}

func logVerifyError(clientErr, cause error) error {
	if cause != nil {
		log.Printf("%s cloud: %s: %v", brand.Active().Slug, clientErr, cause)
	} else {
		log.Printf("%s cloud: %s", brand.Active().Slug, clientErr)
	}
	return clientErr
}

// isImageMismatchError matches the SDK's image-mismatch phrases, which survive
// transportRetryError flattening.
func isImageMismatchError(err error) bool {
	return err != nil && (strings.Contains(err.Error(), "image_digest mismatch") ||
		strings.Contains(err.Error(), "image_reference mismatch"))
}
