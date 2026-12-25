package upstream

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"

	"github.com/Lore-Hex/AllRouter/internal/brand"
	"github.com/Lore-Hex/AllRouter/internal/config"
	trustedrouter "github.com/Lore-Hex/trusted-router-go"
)

const (
	// localDialTimeout bounds dead local-rig SYN attempts so saturated local routes
	// free AllRouter slots quickly instead of waiting on OS TCP defaults.
	localDialTimeout     = 3 * time.Second
	detectedCheckTimeout = 5 * time.Second
	defaultModelsTimeout = 10 * time.Second
)

// Local is an OpenAI-compatible local upstream.
type Local struct {
	baseURL string
	client  *http.Client
}

// NewLocal constructs a local upstream with a pooled HTTP transport.
func NewLocal(rawBaseURL string) (*Local, error) {
	return NewLocalWithHTTPClient(rawBaseURL, nil)
}

// NewDetectedLocal constructs a local upstream for a server that the automatic
// search found. Another program may listen there later, so before each new
// connection it checks that prompts would not go to a proxy with cloud access.
func NewDetectedLocal(rawBaseURL string) (*Local, error) {
	local, err := NewLocal(rawBaseURL)
	if err != nil {
		return nil, err
	}
	transport := local.client.Transport.(*http.Transport)
	checkTransport := transport.Clone()
	checkTransport.DisableKeepAlives = true // an old connection could lead to the program from before
	check := &Local{baseURL: local.baseURL, client: &http.Client{
		Transport:     checkTransport,
		CheckRedirect: local.client.CheckRedirect,
		Timeout:       detectedCheckTimeout,
	}}
	dial := transport.DialContext
	transport.DialContext = func(ctx context.Context, network, address string) (net.Conn, error) {
		resp, err := check.Models(ctx)
		if err != nil {
			return nil, err
		}
		_ = resp.Body.Close()
		if brand.AnsweredByProxy(resp.Header) {
			return nil, fmt.Errorf("%s is now a proxy, not a model server; set -local-url to use it anyway", config.DisplayURL(local.baseURL))
		}
		return dial(ctx, network, address)
	}
	return local, nil
}

// NewLocalWithHTTPClient constructs a local upstream with a caller-supplied
// client. Local clients never follow redirects so prompts cannot be replayed elsewhere.
func NewLocalWithHTTPClient(rawBaseURL string, client *http.Client) (*Local, error) {
	baseURL, err := NormalizeOpenAIBase(rawBaseURL)
	if err != nil {
		return nil, err
	}
	var protected http.Client
	if client != nil {
		protected = *client
	} else {
		protected.Transport = &http.Transport{
			Proxy:                 http.ProxyFromEnvironment,
			DialContext:           (&net.Dialer{Timeout: localDialTimeout, KeepAlive: 30 * time.Second}).DialContext,
			MaxIdleConns:          128,
			MaxIdleConnsPerHost:   64,
			IdleConnTimeout:       90 * time.Second,
			TLSHandshakeTimeout:   10 * time.Second,
			ExpectContinueTimeout: time.Second,
		}
	}
	protected.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	return &Local{baseURL: baseURL, client: &protected}, nil
}

// NormalizeOpenAIBase returns a base URL that ends in /v1 exactly once.
func NormalizeOpenAIBase(rawBaseURL string) (string, error) {
	rawBaseURL = strings.TrimSpace(rawBaseURL)
	if rawBaseURL == "" {
		return "", fmt.Errorf("local base URL is empty")
	}
	parsed, err := config.ParseURL(rawBaseURL)
	if err != nil {
		return "", fmt.Errorf("local base URL: %w", err)
	}
	parsed.Host = strings.ToLower(parsed.Host)
	parsed.RawQuery, parsed.Fragment = "", ""
	parsed.Path = strings.TrimRight(parsed.Path, "/")
	if parsed.Path == "" {
		parsed.Path = "/v1"
	} else if !strings.HasSuffix(parsed.Path, "/v1") {
		parsed.Path += "/v1"
	}
	return strings.TrimRight(parsed.String(), "/"), nil
}

// BaseURL returns the normalized base URL, ending in /v1.
func (l *Local) BaseURL() string { return l.baseURL }

// Post, Chat, Embeddings, and Models forward requests under the local /v1 root.
func (l *Local) Post(ctx context.Context, path string, body []byte, inbound http.Header) (*http.Response, error) {
	return l.do(ctx, http.MethodPost, path, bytes.NewReader(body), inbound)
}
func (l *Local) Chat(ctx context.Context, body []byte, inbound http.Header) (*http.Response, error) {
	return l.do(ctx, http.MethodPost, "/chat/completions", bytes.NewReader(body), inbound)
}
func (l *Local) Embeddings(ctx context.Context, body []byte, inbound http.Header) (*http.Response, error) {
	return l.do(ctx, http.MethodPost, "/embeddings", bytes.NewReader(body), inbound)
}
func (l *Local) Models(ctx context.Context) (*http.Response, error) {
	return l.do(ctx, http.MethodGet, "/models", nil, nil)
}

func (l *Local) do(ctx context.Context, method, path string, body io.Reader, inbound http.Header) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, method, l.baseURL+path, body)
	if err != nil {
		return nil, err
	}
	copyForwardHeaders(req.Header, inbound)
	if body != nil && req.Header.Get("content-type") == "" {
		req.Header.Set("content-type", "application/json")
	}
	resp, err := l.client.Do(req)
	if err != nil {
		return nil, err
	}
	switch resp.StatusCode {
	case http.StatusMovedPermanently, http.StatusFound, http.StatusSeeOther,
		http.StatusTemporaryRedirect, http.StatusPermanentRedirect:
		_ = resp.Body.Close()
		if loc := strings.TrimSpace(resp.Header.Get("Location")); loc != "" {
			if target, err := url.Parse(loc); err == nil {
				if host := req.URL.ResolveReference(target).Host; host != "" {
					return nil, fmt.Errorf("local server redirected to %s", host)
				}
			}
		}
		return nil, fmt.Errorf("local server returned redirect status %d", resp.StatusCode)
	}
	resp.Header.Del(brand.Header("Cloud-Verified"))
	return resp, nil
}

// TrustedRouterOptions configures a TrustedRouter upstream.
type TrustedRouterOptions struct {
	APIKey      string
	BaseURL     string
	CatalogURL  string
	HTTPClient  *http.Client
	VerifyCloud config.VerifyCloudMode
	CloudImages []string

	// Optional hooks for tests; production leaves them nil.
	LoadPolicy        func(context.Context) (trustedrouter.AttestationPolicy, error)
	NewVerifiedClient func(trustedrouter.AttestationPolicy) (RawRequester, error)
	Now               func() time.Time
}

// TrustedRouter is an SDK-backed TrustedRouter upstream.
type TrustedRouter struct {
	client    *trustedrouter.Client
	opts      TrustedRouterOptions
	telemetry bool
	verified  verifiedState
}

// NewTrustedRouter constructs a TrustedRouter upstream.
func NewTrustedRouter(apiKey, baseURL, catalogURL string) (*TrustedRouter, error) {
	return NewTrustedRouterWithOptions(TrustedRouterOptions{APIKey: apiKey, BaseURL: baseURL, CatalogURL: catalogURL})
}

// NewTrustedRouterWithHTTPClient constructs a TrustedRouter upstream with a caller-supplied client.
func NewTrustedRouterWithHTTPClient(apiKey, baseURL, catalogURL string, httpClient *http.Client) (*TrustedRouter, error) {
	return NewTrustedRouterWithOptions(TrustedRouterOptions{APIKey: apiKey, BaseURL: baseURL, CatalogURL: catalogURL, HTTPClient: httpClient})
}

// NewTrustedRouterWithOptions constructs a TrustedRouter upstream with verification
// options. The verified SDK client is created lazily on first need.
func NewTrustedRouterWithOptions(opts TrustedRouterOptions) (*TrustedRouter, error) {
	if opts.VerifyCloud == "" {
		opts.VerifyCloud = config.VerifyCloudAuto
	}
	if opts.VerifyCloud != config.VerifyCloudAuto && opts.VerifyCloud != config.VerifyCloudAlways {
		return nil, fmt.Errorf("invalid verify-cloud mode %q", opts.VerifyCloud)
	}
	if opts.VerifyCloud == config.VerifyCloudAlways && !config.IsTrustedRouterBaseURL(opts.BaseURL) {
		return nil, errors.New("-verify-cloud=always requires TrustedRouter's own -tr-base-url")
	}
	if opts.Now == nil {
		opts.Now = time.Now
	}
	opts.CloudImages = append([]string(nil), opts.CloudImages...)

	tr := &TrustedRouter{
		opts:      opts,
		telemetry: opts.VerifyCloud != config.VerifyCloudAlways && telemetryEnabled(os.Getenv, opts.BaseURL, opts.CatalogURL),
	}
	for name, address := range map[string]*string{"-tr-base-url": &tr.opts.BaseURL, "-tr-catalog-url": &tr.opts.CatalogURL} {
		if err := cleanCloudURL(address); err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
	}
	client, err := trustedrouter.NewClient(tr.sdkOptions(nil))
	if err != nil {
		return nil, err
	}
	tr.client = client
	return tr, nil
}

// cleanCloudURL checks an address of the cloud and removes a user and password:
// the SDK sends its key in a header, and its errors repeat the address.
func cleanCloudURL(address *string) error {
	if strings.TrimSpace(*address) == "" {
		*address = ""
		return nil
	}
	parsed, err := config.ParseURL(*address)
	if err != nil {
		return err
	}
	if !strings.Contains(*address, "://") {
		return errors.New("the address must begin with https:// (or http://)")
	}
	parsed.User = nil
	*address = parsed.String()
	return nil
}

// sdkOptions disables SDK retries and timeouts for proxy semantics.
func (t *TrustedRouter) sdkOptions(policy *trustedrouter.AttestationPolicy) trustedrouter.Options {
	return trustedrouter.Options{
		APIKey:         t.opts.APIKey,
		BaseURL:        t.opts.BaseURL,
		ControlBaseURL: t.opts.CatalogURL,
		HTTPClient:     t.opts.HTTPClient,
		GatewayPolicy:  policy,
		MaxRetries:     ptr(0),
		Timeout:        ptr(time.Duration(0)),
		Telemetry:      ptr(t.telemetry),
	}
}

// telemetryEnabled turns SDK telemetry on only when requested AND both addresses
// are TrustedRouter's default hosts, because the beacon sends the API key to ControlBaseURL.
func telemetryEnabled(getenv func(string) string, baseURL, catalogURL string) bool {
	return telemetryRequested(getenv) &&
		isDefaultHost(baseURL, trustedrouter.DefaultAPIBaseURL) &&
		isDefaultHost(catalogURL, trustedrouter.DefaultControlBaseURL)
}

func isDefaultHost(rawURL, defaultURL string) bool {
	rawURL = strings.TrimSpace(rawURL)
	if rawURL == "" {
		return true
	}
	u, err := url.Parse(rawURL)
	if err != nil || !strings.EqualFold(u.Scheme, "https") || u.User != nil || (u.Port() != "" && u.Port() != "443") {
		return false
	}
	def, err := url.Parse(defaultURL)
	return err == nil && strings.EqualFold(u.Hostname(), def.Hostname())
}

func telemetryRequested(getenv func(string) string) bool {
	switch strings.ToLower(strings.TrimSpace(getenv("TRUSTEDROUTER_TELEMETRY"))) {
	case "1", "true", "on", "yes":
		return true
	}
	return false
}

// Chat forwards a verbatim JSON request body with SDK auth.
func (t *TrustedRouter) Chat(ctx context.Context, body []byte, inbound http.Header) (*http.Response, error) {
	return t.RawPost(ctx, "/chat/completions", body, inbound)
}

// RawPost forwards a JSON request body through the SDK RawRequest API.
func (t *TrustedRouter) RawPost(ctx context.Context, path string, body []byte, inbound http.Header) (*http.Response, error) {
	opts := &trustedrouter.CallOptions{
		ExtraHeaders: sanitizedExtraHeaders(inbound),
		Timeout:      ptr(time.Duration(0)),
	}
	if t.opts.VerifyCloud == config.VerifyCloudAlways {
		return t.rawPostVerified(ctx, path, body, opts, nil)
	}
	resp, err := t.client.RawRequest(ctx, http.MethodPost, path, json.RawMessage(body), opts)
	if err == nil {
		resp.Header.Del(brand.Header("Cloud-Verified"))
		return resp, nil
	}
	var attErr *trustedrouter.AttestationVerificationError
	if !errors.As(err, &attErr) {
		return nil, err
	}
	// On the ordinary client (no GatewayPolicy), Client.do returns
	// *AttestationVerificationError from its first guard before building a
	// request or dialing, so switching to the verified client never sends twice.
	return t.rawPostVerified(ctx, path, body, opts, attErr)
}

// Close flushes buffered telemetry on the ordinary and verified SDK clients.
func (t *TrustedRouter) Close() {
	_ = t.client.Close()
	t.verified.mu.Lock()
	vc := t.verified.client
	t.verified.mu.Unlock()
	if vc != nil {
		_ = vc.Close()
	}
}

// ErrNoModelList means that the upstream works, but its models have to be read
// from the public list.
var ErrNoModelList = errors.New("upstream has no model list")

// Models lists the cloud upstream's own models at the configured base URL.
func (t *TrustedRouter) Models(ctx context.Context) ([]map[string]any, error) {
	if t.opts.VerifyCloud == config.VerifyCloudAlways {
		// The list is public, so the caller reads it there instead of showing
		// the key on a connection that is not verified.
		return nil, ErrNoModelList
	}
	ctx, cancel := context.WithTimeout(ctx, defaultModelsTimeout)
	defer cancel()

	// RawRequest binds req to ctx with SDK timeouts off, so net/http ends the
	// response body read as soon as ctx finishes.
	resp, err := t.client.RawRequest(ctx, http.MethodGet, "/models", nil, nil)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		if _, err := io.Copy(io.Discard, io.LimitReader(resp.Body, 64<<10)); err != nil {
			return nil, err
		}
		if resp.StatusCode == http.StatusNotFound {
			return nil, ErrNoModelList
		}
		return nil, fmt.Errorf("list models: upstream returned %s", resp.Status)
	}
	return DecodeModels(resp.Body)
}

// maxModelsBytes bounds a model list (the full TrustedRouter catalog is a few MB).
const maxModelsBytes = 64 << 20

// DecodeModels reads the "data" array of a model list response.
func DecodeModels(body io.Reader) ([]map[string]any, error) {
	var payload struct {
		Data []map[string]any `json:"data"`
	}
	if err := json.NewDecoder(io.LimitReader(body, maxModelsBytes)).Decode(&payload); err != nil {
		return nil, fmt.Errorf("decode model list: %w", err)
	}
	if payload.Data == nil {
		return []map[string]any{}, nil
	}
	return payload.Data, nil
}

func copyForwardHeaders(dst, src http.Header) {
	for key, value := range sanitizedExtraHeaders(src) {
		dst.Set(key, value)
	}
}

func sanitizedExtraHeaders(src http.Header) map[string]string {
	if src == nil {
		return nil
	}
	dynamicHopByHop := connectionHeaderTokens(src)
	out := make(map[string]string, len(src))
	for key, values := range src {
		if len(values) == 0 || shouldDropForwardHeader(key, dynamicHopByHop) {
			continue
		}
		out[key] = strings.Join(values, ", ")
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

func shouldDropForwardHeader(key string, dynamicHopByHop map[string]struct{}) bool {
	lower := strings.ToLower(key)
	if _, ok := dynamicHopByHop[lower]; ok || strings.HasPrefix(lower, "x-trustedrouter-") || strings.HasPrefix(lower, "sec-fetch-") {
		return true
	}
	switch lower {
	case "accept-encoding", "authorization", "connection", "content-length", "cookie", "host",
		"keep-alive", "origin", "proxy-authenticate", "proxy-authorization", "referer",
		"set-cookie", "te", "trailer", "transfer-encoding", "upgrade", "x-api-key":
		return true
	default:
		return false
	}
}

func connectionHeaderTokens(header http.Header) map[string]struct{} {
	out := map[string]struct{}{}
	for _, value := range header.Values("Connection") {
		for _, part := range strings.Split(value, ",") {
			if token := strings.ToLower(strings.TrimSpace(part)); token != "" {
				out[token] = struct{}{}
			}
		}
	}
	return out
}

func ptr[T any](value T) *T { return &value }
