// Package app is the program behind the allrouter and burstyrouter commands.
//
// Both commands are this package under different names, so a fix or feature
// lands in both at once.
package app

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"runtime/debug"
	"strings"
	"syscall"
	"time"

	"github.com/Lore-Hex/AllRouter/internal/autodetect"
	"github.com/Lore-Hex/AllRouter/internal/brand"
	"github.com/Lore-Hex/AllRouter/internal/config"
	"github.com/Lore-Hex/AllRouter/internal/proxy"
)

// Brand is a product identity: its name, environment prefix, headers and paths.
type Brand = brand.Brand

// The two published products.
var (
	AllRouter    = brand.AllRouter
	BurstyRouter = brand.BurstyRouter
)

// Main runs the program for one product and exits on failure. An empty version
// is replaced with the one Go recorded when it built the binary.
func Main(product Brand, version string) {
	brand.Use(product)
	log.SetFlags(log.LstdFlags)
	if err := run(os.Args[1:], resolveVersion(version)); err != nil {
		fmt.Fprintf(os.Stderr, "%s: %v\n", product.Slug, err)
		os.Exit(1)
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
	Autodetected    bool
}

func run(args []string, version string) error {
	cfg, err := config.Parse(args, os.LookupEnv, os.Stderr)
	if errors.Is(err, flag.ErrHelp) {
		return nil
	}
	if err != nil {
		return err
	}
	if cfg.PrintVersion {
		fmt.Fprintln(os.Stdout, version)
		return nil
	}

	locals := findLocalServers(context.Background(), &cfg)
	if err := config.ValidateRuntime(cfg); err != nil {
		return err
	}
	handler, err := proxy.New(cfg)
	if err != nil {
		return err
	}
	defer handler.Close()
	// Bind before the banner, so a busy port is reported instead of a URL
	// that some other program is answering.
	listener, err := net.Listen("tcp", cfg.Listen)
	if err != nil {
		return fmt.Errorf("listen on %s: %w (is another copy running? choose a port with -listen)", cfg.Listen, err)
	}
	go handler.WarmPricingCatalog()
	printBootBanner(os.Stderr, version, cfg, locals, handler.SavingsTotals())
	return serve(listener, handler)
}

// serve runs until interrupted, then lets requests in progress finish.
func serve(listener net.Listener, handler *proxy.Server) error {
	server := &http.Server{
		Handler:           handler,
		ReadHeaderTimeout: 5 * time.Second,
		IdleTimeout:       2 * time.Minute,
	}

	hup := make(chan os.Signal, 1)
	signal.Notify(hup, syscall.SIGHUP)
	defer signal.Stop(hup)
	go func() {
		for range hup {
			handler.HandleSIGHUP()
		}
	}()

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	errCh := make(chan error, 1)
	go func() { errCh <- server.Serve(listener) }()
	select {
	case err := <-errCh:
		return err
	case <-ctx.Done():
	}
	stop() // a second interrupt ends the process at once
	shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := server.Shutdown(shutdownCtx); err != nil {
		log.Printf("%s: closing connections that did not finish: %v", brand.Active().Slug, err)
		_ = server.Close()
	}
	if err := <-errCh; err != nil && !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	return nil
}

// findLocalServers fills in cfg.LocalURL from the servers running on this
// computer when none is configured, and describes them for the banner.
func findLocalServers(ctx context.Context, cfg *config.Config) []localBannerInfo {
	var infos []localBannerInfo
	if cfg.HasLocal() {
		for _, url := range cfg.LocalURLs() {
			if cfg.NoAutodetect {
				infos = append(infos, configuredLocalInfo(url))
			} else {
				infos = append(infos, inspectConfiguredLocal(ctx, url))
			}
		}
		return infos
	}
	if cfg.NoAutodetect {
		return nil
	}
	var urls []string
	for _, result := range autodetect.DetectAll(ctx, autodetect.DefaultProbes(os.LookupEnv), 0, nil) {
		urls = append(urls, result.URL)
		infos = append(infos, localBannerInfo{
			URL:             result.URL,
			Flavor:          result.Name,
			ModelCount:      result.ModelCount,
			ModelCountKnown: true,
			Autodetected:    true,
		})
	}
	cfg.LocalURL = strings.Join(urls, ",")
	return infos
}

func inspectConfiguredLocal(ctx context.Context, rawURL string) localBannerInfo {
	info := configuredLocalInfo(rawURL)
	result, err := autodetect.ProbeServer(ctx, autodetect.Probe{Name: info.Flavor, URL: rawURL}, autodetect.DefaultProbeTimeout, nil)
	if err != nil {
		return info
	}
	info.URL = result.URL
	info.Flavor = result.Name
	info.ModelCount = result.ModelCount
	info.ModelCountKnown = true
	return info
}

func configuredLocalInfo(rawURL string) localBannerInfo {
	info := localBannerInfo{
		URL:             strings.TrimSpace(rawURL),
		Flavor:          autodetect.GuessFlavor(rawURL),
		ModelCountKnown: false,
	}
	if normalized, err := autodetect.NormalizeBase(rawURL); err == nil {
		info.URL = normalized
	}
	return info
}

func printBootBanner(w io.Writer, version string, cfg config.Config, locals []localBannerInfo, savings proxy.SavingsTotals) {
	fmt.Fprintf(w, "%s %s\n", brand.Active().Name, version)
	if len(locals) == 0 {
		fmt.Fprintln(w, "local: disabled (pure cloud passthrough)")
	}
	for _, local := range locals {
		source := "configured"
		if local.Autodetected {
			source = "detected"
		}
		models := "not answering yet"
		if local.ModelCountKnown {
			models = fmt.Sprintf("%d models", local.ModelCount)
		} else if cfg.NoAutodetect {
			models = "not checked"
		}
		fmt.Fprintf(w, "local: %s %s at %s (%s)\n", source, local.Flavor, local.URL, models)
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

func clientBaseURL(listen string) string {
	listen = strings.TrimSpace(listen)
	if listen == "" {
		listen = config.DefaultListen
	}
	host, port, err := net.SplitHostPort(listen)
	if err != nil {
		return "http://localhost:8383/v1"
	}
	if host == "" || host == "0.0.0.0" || host == "::" {
		host = "localhost"
	}
	return "http://" + net.JoinHostPort(host, port) + "/v1"
}

func cloudDisplay(cfg config.Config) string {
	if !cfg.HasTrustedRouter() || cfg.Cloud == config.CloudOff {
		return "disabled"
	}
	parsed, err := url.Parse(cfg.TRBaseURL)
	if err != nil || parsed.Host == "" {
		return strings.TrimSpace(cfg.TRBaseURL)
	}
	return parsed.Host
}

func modeDisplay(cfg config.Config) string {
	parts := []string{}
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

func formatUSDMicro(value int64) string {
	return fmt.Sprintf("%.6f", float64(value)/1_000_000)
}
