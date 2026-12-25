// Package app is the program behind the allrouter and burstyrouter commands.
//
// Both commands are this package under different names, so a fix or feature
// lands in both at once.
package app

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"maps"
	"math"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"os/signal"
	"runtime/debug"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/Lore-Hex/AllRouter/internal/autodetect"
	"github.com/Lore-Hex/AllRouter/internal/brand"
	"github.com/Lore-Hex/AllRouter/internal/config"
	"github.com/Lore-Hex/AllRouter/internal/localinfo"
	"github.com/Lore-Hex/AllRouter/internal/proxy"
)

// Brand is a product identity: its name, environment prefix, headers and paths.
type Brand = brand.Brand

// The two published products.
var (
	AllRouter    = brand.AllRouter
	BurstyRouter = brand.BurstyRouter
)

const (
	proxyProbeTimeout  = 1500 * time.Millisecond
	maxProxyProbeBytes = 256 << 10
)

// exitError carries a process exit status. When msg is empty the command has
// already written its output (for example a child tool's exit code or doctor).
type exitError struct {
	code int
	msg  string
}

func (e *exitError) Error() string { return e.msg }

// runtimeDeps isolates OS, terminal, network, and process execution so
// commands can be tested without real tools or open sockets.
type runtimeDeps struct {
	stdin         io.Reader
	stdout        io.Writer
	stderr        io.Writer
	isTerminal    func() bool
	lookupEnv     func(string) (string, bool)
	environ       func() []string
	lookPath      func(string) (string, error)
	runTool       func(toolInvocation) (int, error)
	commandOutput func(ctx context.Context, path string, env []string, args ...string) ([]byte, error)
	httpClient    *http.Client
	listen        func(network, address string) (net.Listener, error)
	randReader    io.Reader
	warmPricing   bool
}

func defaultDeps() runtimeDeps {
	return runtimeDeps{
		stdin:         os.Stdin,
		stdout:        os.Stdout,
		stderr:        os.Stderr,
		isTerminal:    func() bool { return isTerminalFile(os.Stdin) && isTerminalFile(os.Stderr) },
		lookupEnv:     os.LookupEnv,
		environ:       os.Environ,
		lookPath:      exec.LookPath,
		runTool:       defaultRunTool,
		commandOutput: defaultCommandOutput,
		httpClient:    &http.Client{},
		listen:        net.Listen,
		randReader:    rand.Reader,
		warmPricing:   true,
	}
}

func isTerminalFile(f *os.File) bool {
	if f == nil {
		return false
	}
	info, err := f.Stat()
	return err == nil && info.Mode()&os.ModeCharDevice != 0
}

// Main runs the program for one product and exits on failure. An empty version
// is replaced with the one Go recorded when it built the binary.
func Main(product Brand, version string) {
	brand.Use(product)
	log.SetFlags(log.LstdFlags)
	if err := runWithDeps(os.Args[1:], resolveVersion(version), defaultDeps()); err != nil {
		code, msg := 1, err.Error()
		if ee, ok := errors.AsType[*exitError](err); ok {
			code, msg = ee.code, ee.msg
		}
		if msg != "" {
			fmt.Fprintf(os.Stderr, "%s: %s\n", product.Slug, msg)
		}
		os.Exit(code)
	}
}

// resolveVersion makes "go install ...@latest" report its real version.
func resolveVersion(version string) string {
	if version != "" {
		return version
	}
	if info, ok := debug.ReadBuildInfo(); ok && info.Main.Version != "" && info.Main.Version != "(devel)" {
		return info.Main.Version
	}
	return "dev"
}

type localBannerInfo struct {
	URL             string
	Flavor          string
	ModelCount      int
	ModelCountKnown bool
	Models          []string
	Autodetected    bool
	rawURL          string
	probeErr        error
}

func parseCommandConfig(args []string, version string, deps runtimeDeps, opts config.ParseOptions) (config.Config, []string, bool, error) {
	cfg, rest, err := config.ParseWithOptions(args, deps.lookupEnv, deps.stderr, opts)
	if errors.Is(err, flag.ErrHelp) {
		return config.Config{}, nil, true, nil
	}
	if err == nil && cfg.PrintVersion {
		fmt.Fprintln(deps.stdout, version)
		return config.Config{}, nil, true, nil
	}
	return cfg, rest, false, err
}

func runWithDeps(args []string, version string, deps runtimeDeps) error {
	if len(args) > 0 {
		switch args[0] {
		case "claude":
			return runLaunch(toolClaude, args[1:], version, deps)
		case "codex":
			return runLaunch(toolCodex, args[1:], version, deps)
		case "doctor":
			return runDoctor(args[1:], version, deps)
		case "help":
			args = []string{"-help"}
		case "version", "-version", "--version":
			fmt.Fprintln(deps.stdout, version) // needs no valid settings
			return nil
		}
	}

	cfg, rest, done, err := parseCommandConfig(args, version, deps, config.ParseOptions{})
	if done || err != nil {
		return err
	}
	if len(rest) > 0 {
		return fmt.Errorf("unknown command %q: use claude, codex, doctor, or only flags to run the proxy (see %s help)", rest[0], brand.Active().Slug)
	}

	locals, _ := discoverLocalServers(context.Background(), &cfg, autodetect.DefaultProbeTimeout, false, deps)
	if err := config.ValidateRuntime(cfg); err != nil {
		return err
	}
	// Bind before printing the banner, so a busy port is reported instead of a
	// URL that some other program is answering.
	srv, err := startProxyServer(cfg, deps, nil)
	if err != nil {
		return err
	}
	defer srv.stop()
	srv.handler.SeedLocalModels(startupModels(locals))
	if !cfg.HasLocal() && !cfg.NoAutodetect {
		watchCtx, stopWatching := context.WithCancel(context.Background())
		defer stopWatching()
		go srv.handler.WatchLocalServers(watchCtx, func(ctx context.Context) []autodetect.Result {
			return autodetect.DetectAll(ctx, autodetect.DefaultProbes(deps.lookupEnv), 0, deps.httpClient)
		})
	}

	stopCh := make(chan os.Signal, 1)
	signal.Notify(stopCh, stopSignals()...)
	defer signal.Stop(stopCh)

	var toggleCh chan os.Signal
	if sigs := cloudToggleSignals(); len(sigs) > 0 {
		toggleCh = make(chan os.Signal, 1)
		signal.Notify(toggleCh, sigs...)
		defer signal.Stop(toggleCh)
	}

	// Last, because who reads it may send a signal at once.
	if _, port, err := net.SplitHostPort(cfg.Listen); err == nil && strings.Trim(port, "0") == "" {
		cfg.Listen = srv.addr // the system chose the port
	}
	printBootBanner(deps.stderr, version, cfg, locals, srv.handler.SavingsTotals())
	for {
		select {
		case <-srv.done:
			return srv.stop()
		case <-toggleCh:
			srv.handler.ToggleCloud()
		case <-stopCh:
			signal.Stop(stopCh) // a second interrupt ends the process at once
			return srv.stop()
		}
	}
}

type startedProxy struct {
	handler *proxy.Server
	addr    string
	done    <-chan struct{}
	stop    func() error
}

// startProxyServer constructs the proxy, binds cfg.Listen, and serves until stop
// is called. stop shuts down gracefully, closes the proxy, and is idempotent.
func startProxyServer(cfg config.Config, deps runtimeDeps, failed *atomic.Int64) (*startedProxy, error) {
	handler, err := proxy.New(cfg)
	if err != nil {
		return nil, err
	}
	listener, err := deps.listen("tcp", cfg.Listen)
	if err != nil {
		handler.Close()
		return nil, fmt.Errorf("listen on %s: %w (is another copy running? choose a port with -listen)", cfg.Listen, err)
	}
	if deps.warmPricing {
		go handler.WarmPricingCatalog()
	}
	server := &http.Server{
		Handler:           proxyHandler(handler, failed),
		ReadHeaderTimeout: 5 * time.Second,
		IdleTimeout:       2 * time.Minute,
	}
	done := make(chan struct{})
	var serveErr error
	go func() {
		serveErr = server.Serve(listener)
		close(done)
	}()

	var once sync.Once
	var stopErr error
	stop := func() error {
		once.Do(func() {
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			if err := server.Shutdown(ctx); err != nil {
				log.Printf("%s: closing connections that did not finish: %v", brand.Active().Slug, err)
				_ = server.Close()
			}
			<-done
			if serveErr != nil && !errors.Is(serveErr, http.ErrServerClosed) {
				stopErr = serveErr
			}
			handler.Close()
		})
		return stopErr
	}
	return &startedProxy{handler: handler, addr: listener.Addr().String(), done: done, stop: stop}, nil
}

// proxyHandler tags every response with the active product slug so another copy
// of this program can confirm identity before sending a token, and optionally
// counts failed responses (HTTP status >= 400).
func proxyHandler(next http.Handler, failed *atomic.Int64) http.Handler {
	header, value := brand.Header("Proxy"), brand.Active().Slug
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set(header, value)
		if failed != nil {
			w = &statusCounterWriter{ResponseWriter: w, failed: failed}
		}
		next.ServeHTTP(w, r)
	})
}

type statusCounterWriter struct {
	http.ResponseWriter
	failed *atomic.Int64
	wrote  bool
}

func (w *statusCounterWriter) WriteHeader(status int) {
	if !w.wrote {
		w.wrote = true
		if status >= http.StatusBadRequest {
			w.failed.Add(1)
		}
	}
	w.ResponseWriter.WriteHeader(status)
}

func (w *statusCounterWriter) Flush() {
	if f, ok := w.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

func (w *statusCounterWriter) Unwrap() http.ResponseWriter { return w.ResponseWriter }

type proxyProbeStatus int

const (
	proxyNotRunning proxyProbeStatus = iota
	proxyRunning
	proxyNeedsToken
	proxyPortTaken
)

type runningProxyInfo struct {
	Status        proxyProbeStatus
	RootURL       string
	Local         bool
	TrustedRouter bool
	CloudMode     string
	SettingsHash  string
	CloudKey      string
	LocalServers  []string
	Savings       proxy.SavingsTotals
}

// probeProxy inspects listen to see if this program is already running there,
// whether it needs a token, whether another program owns the port, or whether
// the port is free. Only a server sending the matching brand header is treated
// as this program; anything else never receives the token.
func probeProxy(ctx context.Context, listen, token string, deps runtimeDeps, checkPort bool) runningProxyInfo {
	info := runningProxyInfo{RootURL: clientRootURL(listen)}
	status, hdr, body, err := httpGET(ctx, deps.httpClient, info.RootURL+"/healthz", "", proxyProbeTimeout, maxProxyProbeBytes)
	if err != nil {
		if checkPort && portInUse(listen, deps, err) {
			info.Status = proxyPortTaken
		}
		return info
	}
	var health struct{ OK, Local, TrustedRouter bool }
	if status != http.StatusOK ||
		strings.TrimSpace(hdr.Get(brand.Header("Proxy"))) != brand.Active().Slug ||
		json.Unmarshal(body, &health) != nil || !health.OK {
		info.Status = proxyPortTaken
		return info
	}
	info.Local, info.TrustedRouter = health.Local, health.TrustedRouter
	info.Status = probeProxyStats(ctx, info.RootURL, token, deps.httpClient, &info)
	return info
}

func probeProxyStats(ctx context.Context, rootURL, token string, client *http.Client, dst *runningProxyInfo) proxyProbeStatus {
	status, _, body, err := httpGET(ctx, client, rootURL+"/stats", token, proxyProbeTimeout, maxProxyProbeBytes)
	if err != nil {
		return proxyPortTaken
	}
	if status == http.StatusUnauthorized {
		return proxyNeedsToken
	}
	var payload struct {
		CloudMode    string                 `json:"cloud_mode"`
		SettingsHash string                 `json:"settings_hash"`
		CloudKey     string                 `json:"cloud_key"`
		LocalServers []struct{ URL string } `json:"local_servers"`
		Savings      *struct {
			SavedUSD      float64          `json:"saved_usd"`
			CloudSpendUSD float64          `json:"cloud_spend_usd"`
			References    map[string]int64 `json:"references"`
		} `json:"savings"`
	}
	if status != http.StatusOK || json.Unmarshal(body, &payload) != nil {
		return proxyPortTaken
	}
	dst.CloudMode = payload.CloudMode
	dst.SettingsHash = strings.TrimSpace(payload.SettingsHash)
	dst.CloudKey = strings.TrimSpace(payload.CloudKey)
	for _, srv := range payload.LocalServers {
		if u := strings.TrimSpace(srv.URL); u != "" {
			dst.LocalServers = append(dst.LocalServers, u)
		}
	}
	if s := payload.Savings; s != nil {
		var topRef string
		for _, k := range slices.Sorted(maps.Keys(s.References)) {
			if topRef == "" || s.References[k] > s.References[topRef] {
				topRef = k
			}
		}
		dst.Savings = proxy.SavingsTotals{
			SavedUSDMicro:      int64(math.Round(max(s.SavedUSD, 0) * 1_000_000)),
			CloudSpendUSDMicro: int64(math.Round(max(s.CloudSpendUSD, 0) * 1_000_000)),
			TopReference:       topRef,
		}
	}
	return proxyRunning
}

func httpGET(ctx context.Context, client *http.Client, targetURL, bearer string, timeout time.Duration, maxBytes int64) (int, http.Header, []byte, error) {
	reqCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, targetURL, nil)
	if err != nil {
		return 0, nil, nil, err
	}
	if bearer != "" {
		req.Header.Set("Authorization", "Bearer "+bearer)
	}
	// Never follow redirects so keys and tokens cannot be forwarded to another port or host.
	var noRedirect http.Client
	if client != nil {
		noRedirect = *client
	}
	noRedirect.CheckRedirect = func(*http.Request, []*http.Request) error {
		return http.ErrUseLastResponse
	}
	resp, err := noRedirect.Do(req)
	if err != nil {
		return 0, nil, nil, err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, maxBytes))
	return resp.StatusCode, resp.Header, body, err
}

func portInUse(listen string, deps runtimeDeps, httpErr error) bool {
	if deps.listen != nil {
		if ln, err := deps.listen("tcp", listen); err == nil {
			_ = ln.Close()
			return false
		} else if errors.Is(err, syscall.EADDRINUSE) {
			return true
		}
	}
	// If the HTTP client connected and then failed to speak HTTP (for example a
	// non-HTTP TCP service closed the socket), treat the port as occupied.
	return errors.Is(httpErr, io.EOF) || errors.Is(httpErr, io.ErrUnexpectedEOF)
}

// discoverLocalServers finds local servers (configured or autodetected), probes
// and inspects all of them concurrently, and merges their models once. When
// cfg.LocalURL is empty and servers are autodetected, cfg.LocalURL is filled in.
func discoverLocalServers(ctx context.Context, cfg *config.Config, probeTimeout time.Duration, inspectModels bool, deps runtimeDeps) ([]localBannerInfo, []discoveredModel) {
	var servers []localBannerInfo
	if rawURLs := cfg.LocalURLs(); len(rawURLs) > 0 {
		for _, rawURL := range rawURLs {
			servers = append(servers, configuredLocalInfo(rawURL))
		}
		if !inspectModels && cfg.NoAutodetect {
			return servers, nil
		}
	} else if !cfg.NoAutodetect {
		var urls []string
		for _, res := range autodetect.DetectAll(ctx, autodetect.DefaultProbes(deps.lookupEnv), autodetect.DefaultProbeTimeout, deps.httpClient) {
			urls = append(urls, res.URL)
			servers = append(servers, localBannerInfo{
				URL: res.URL, Flavor: res.Name, ModelCount: res.ModelCount,
				ModelCountKnown: true, Models: res.Models, Autodetected: true,
			})
		}
		cfg.LocalURL = strings.Join(urls, ",")
		cfg.LocalURLAutodetected = true
		if !inspectModels {
			return servers, nil
		}
	}
	if len(servers) == 0 {
		return nil, nil
	}

	perServer := make([][]discoveredModel, len(servers))
	var wg sync.WaitGroup
	for i := range servers {
		wg.Go(func() {
			srv := &servers[i]
			if !srv.ModelCountKnown {
				res, err := autodetect.ProbeServer(ctx, autodetect.Probe{Name: srv.Flavor, URL: srv.rawURL}, probeTimeout, deps.httpClient)
				if err != nil {
					srv.probeErr = err
					return
				}
				srv.URL, srv.Flavor = res.URL, res.Name
				srv.ModelCount, srv.ModelCountKnown = res.ModelCount, true
				srv.Models = res.Models
			}
			if !inspectModels {
				return
			}
			if models, err := localinfo.Inspect(ctx, srv.URL, srv.Flavor, deps.httpClient); err == nil {
				srv.ModelCount = len(models)
				for _, m := range models {
					perServer[i] = append(perServer[i], discoveredModel{
						Model: m, ServerURL: srv.URL, ServerKind: srv.Flavor,
					})
				}
			}
		})
	}
	wg.Wait()
	if !inspectModels {
		return servers, nil
	}

	seen := make(map[string]int)
	var merged []discoveredModel
	for _, list := range perServer {
		for _, item := range list {
			name := localinfo.CanonicalName(item.Model.Name)
			idx, dup := seen[name]
			if !dup {
				seen[name] = len(merged)
				merged = append(merged, item)
				continue
			}
			// Any of these servers can get the request, so the smallest one sets
			// how much context a tool may use.
			window := smallestKnownContext(merged[idx].Model.ContextWindow, item.Model.ContextWindow)
			largest := smallestKnownContext(merged[idx].Model.MaxContextWindow, item.Model.MaxContextWindow)
			if window > 0 {
				window = smallestKnownContext(window, largest)
			}
			if modelInfoRichness(item.Model) > modelInfoRichness(merged[idx].Model) {
				merged[idx] = item
			}
			merged[idx].Model.ContextWindow, merged[idx].Model.MaxContextWindow = window, largest
		}
	}
	return servers, merged
}

func smallestKnownContext(a, b int) int {
	if a <= 0 {
		return b
	}
	if b <= 0 {
		return a
	}
	return min(a, b)
}

func modelInfoRichness(m localinfo.Model) int {
	score := 0
	if m.ContextWindow > 0 {
		score++
	}
	if m.MaxContextWindow > 0 {
		score += 2
	}
	if m.Tools != localinfo.Unknown {
		score++
	}
	if m.Embedding != localinfo.Unknown {
		score++
	}
	return score
}

func startupModels(locals []localBannerInfo) map[string][]string {
	modelsByURL := make(map[string][]string, len(locals))
	for _, local := range locals {
		if local.ModelCountKnown {
			modelsByURL[local.URL] = local.Models
		}
	}
	return modelsByURL
}

func configuredLocalInfo(rawURL string) localBannerInfo {
	u := strings.TrimSpace(rawURL)
	if normalized, err := autodetect.NormalizeBase(rawURL); err == nil {
		u = normalized
	}
	return localBannerInfo{URL: u, Flavor: autodetect.GuessFlavor(rawURL), rawURL: rawURL}
}

func printBootBanner(w io.Writer, version string, cfg config.Config, locals []localBannerInfo, savings proxy.SavingsTotals) {
	fmt.Fprintf(w, "%s %s\n", brand.Active().Name, version)
	if len(locals) == 0 {
		fmt.Fprintln(w, "local: disabled (pure cloud passthrough)")
	}
	for _, local := range locals {
		source, models := "configured", "not answering yet"
		if local.Autodetected {
			source = "detected"
		}
		if local.ModelCountKnown {
			models = fmt.Sprintf("%d models", local.ModelCount)
		} else if cfg.NoAutodetect {
			models = "not checked"
		}
		fmt.Fprintf(w, "local: %s %s at %s (%s)\n", source, local.Flavor, config.DisplayURL(local.URL), models)
	}
	fmt.Fprintf(w, "cloud: %s\n", cloudDisplay(cfg))
	if mode := modeDisplay(cfg); mode != "" {
		fmt.Fprintf(w, "mode: %s\n", mode)
	}
	if savings.HasHistory {
		fmt.Fprintf(w, "savings: saved $%s (ref: %s), cloud spend $%s\n", formatUSDMicro(savings.SavedUSDMicro), savings.TopReference, formatUSDMicro(savings.CloudSpendUSDMicro))
	}
	if cfg.Token == "" && cfg.InsecureNoAuth {
		fmt.Fprintln(w, "warning: anyone who can reach this port can use it (-insecure-no-auth)")
	}
	fmt.Fprintf(w, "Point your tools at %s\n", clientBaseURL(cfg.Listen))
}

func clientBaseURL(listen string) string { return clientRootURL(listen) + "/v1" }

func clientRootURL(listen string) string {
	if listen = strings.TrimSpace(listen); listen == "" {
		listen = config.DefaultListen
	}
	host, port, err := net.SplitHostPort(listen)
	if err != nil {
		return "http://localhost:8383"
	}
	if host == "" || host == "0.0.0.0" || host == "::" {
		host = "localhost"
	}
	return "http://" + net.JoinHostPort(host, port)
}

func cloudDisplay(cfg config.Config) string {
	if !cfg.HasTrustedRouter() || cfg.Cloud == config.CloudOff {
		return "disabled"
	}
	if parsed, err := url.Parse(cfg.TRBaseURL); err == nil && parsed.Host != "" {
		return parsed.Host
	}
	return config.DisplayURL(cfg.TRBaseURL)
}

func modeDisplay(cfg config.Config) string {
	var parts []string
	if cfg.Preset != config.PresetNone {
		parts = append(parts, "preset="+string(cfg.Preset))
	}
	if len(cfg.BackupModels) > 0 {
		parts = append(parts, "backups="+strings.Join(cfg.BackupModels, ","))
	}
	if cfg.Cloud != config.CloudAuto {
		parts = append(parts, "cloud="+string(cfg.Cloud))
	}
	if cfg.MaxCloudSpendMicro > 0 {
		parts = append(parts, "max-cloud-spend=$"+formatUSDMicro(cfg.MaxCloudSpendMicro)+"/day")
	}
	return strings.Join(parts, ", ")
}

func formatUSDMicro(value int64) string { return fmt.Sprintf("%.6f", float64(value)/1_000_000) }
