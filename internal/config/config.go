package config

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/Lore-Hex/AllRouter/internal/brand"
	trustedrouter "github.com/Lore-Hex/trusted-router-go"
)

const (
	envListen              = "ALLROUTER_LISTEN"
	envLocalURL            = "ALLROUTER_LOCAL_URL"
	envTRAPIKey            = "TRUSTEDROUTER_API_KEY"
	envTRBaseURL           = "ALLROUTER_TR_BASE_URL"
	envTRCatalogURL        = "ALLROUTER_TR_CATALOG_URL"
	envLocalMaxConcurrency = "ALLROUTER_LOCAL_MAX_CONCURRENCY"
	envLocalQueueWait      = "ALLROUTER_LOCAL_QUEUE_WAIT"
	envLocalSlowAfter      = "ALLROUTER_LOCAL_SLOW_AFTER"
	envBurstOnError        = "ALLROUTER_BURST_ON_ERROR"
	envBurstFallbackModel  = "ALLROUTER_BURST_FALLBACK_MODEL"
	envPreset              = "ALLROUTER_PRESET"
	envBackupModels        = "ALLROUTER_BACKUP_MODELS"
	envToken               = "ALLROUTER_TOKEN"
	envAliases             = "ALLROUTER_ALIASES"
	envSavingsReference    = "ALLROUTER_SAVINGS_REFERENCE"
	envStateFile           = "ALLROUTER_STATE_FILE"
	envConfigFile          = "ALLROUTER_CONFIG_FILE"
	envCloud               = "ALLROUTER_CLOUD"
	envVerifyCloud         = "ALLROUTER_VERIFY_CLOUD"
	envCloudImage          = "ALLROUTER_CLOUD_IMAGE"
	envMaxCloudSpend       = "ALLROUTER_MAX_CLOUD_SPEND"
	envSSEBatchWindow      = "ALLROUTER_SSE_BATCH_WINDOW"
	envSSEBatchMaxBytes    = "ALLROUTER_SSE_BATCH_MAX_BYTES"
)

// DefaultListen only accepts connections from this computer.
const DefaultListen = "127.0.0.1:8383"

// DefaultTRCatalogURL is the public TrustedRouter control-plane catalog base URL.
const DefaultTRCatalogURL = "https://trustedrouter.com/v1"

// Files that the launcher keeps in the folder of the state file.
const (
	ClaudeLogFile  = "claude.log"
	CodexLogFile   = "codex.log"
	LastModelsFile = "last-models.json"
)

// LauncherFileName puts the program's name in front of one of these, because
// the user may have chosen a folder that holds other files, too.
func LauncherFileName(file string) string { return brand.Active().Slug + "-" + file }

// Preset enables a coherent routing policy without hiding its controls.
type Preset string

const (
	PresetNone         Preset = ""
	PresetBackupRouter Preset = "backuprouter"
)

// defaultBackupModels follow the Claude model requested by Claude Code when
// BackupRouter mode is enabled.
var defaultBackupModels = []string{
	"moonshotai/kimi-k3.1-pro",
	"z-ai/glm-5.4",
	"trustedrouter/auto",
}

// MaxBackupModels bounds the configured failover chain and its request size.
const MaxBackupModels = 16

// CloudMode controls when the proxy may send traffic to the cloud upstream.
type CloudMode string

const (
	CloudAuto     CloudMode = "auto"
	CloudExplicit CloudMode = "explicit"
	CloudOff      CloudMode = "off"
)

// VerifyCloudMode controls when cloud inference requires an attested connection.
type VerifyCloudMode string

const (
	VerifyCloudAuto   VerifyCloudMode = "auto"
	VerifyCloudAlways VerifyCloudMode = "always"
)

// Config is the complete runtime configuration for one proxy process.
type Config struct {
	Listen string
	// LocalURL is one local server, or several separated by commas.
	LocalURL             string
	TRAPIKey             string
	TRBaseURL            string
	TRCatalogURL         string
	LocalMaxConcurrency  int
	LocalQueueWait       time.Duration
	LocalSlowAfter       time.Duration
	BurstOnError         bool
	BurstFallbackModel   string
	Preset               Preset
	BackupModels         []string
	Token                string
	Aliases              map[string]string
	SavingsReference     string
	StateFile            string
	ConfigFile           string
	Cloud                CloudMode
	VerifyCloud          VerifyCloudMode
	CloudImages          []string
	MaxCloudSpendMicro   int64
	SSEBatchWindow       time.Duration
	SSEBatchMaxBytes     int
	NoAutodetect         bool
	PrintVersion         bool
	InsecureNoAuth       bool
	LocalURLAutodetected bool // LocalURL was found by the search, not given
	hasRoutingSettings   bool
	backupModelsExplicit bool
	configFileExplicit   bool
}

// HasRoutingSettings reports whether the user set any routing or cost setting
// via flag or environment variable when parsing this Config.
func (c Config) HasRoutingSettings() bool {
	return c.hasRoutingSettings
}

// SettingsHash returns a short hash of the settings that decide where requests
// go, what they cost, and where counts are kept, so that two copies can tell
// whether they would treat a request the same way. Keys, tokens and passwords
// in addresses are left out.
func (c Config) SettingsHash() string {
	var localURLs []string
	if !c.LocalURLAutodetected {
		for _, address := range c.LocalURLs() {
			localURLs = append(localURLs, DisplayURL(address))
		}
	}
	stateFile := strings.TrimSpace(c.StateFile)
	if stateFile != "" {
		if abs, err := filepath.Abs(stateFile); err == nil {
			stateFile = abs
		} else {
			stateFile = filepath.Clean(stateFile)
		}
	}
	images := slices.Sorted(slices.Values(c.CloudImages))
	raw, _ := json.Marshal([]any{
		c.Cloud, c.MaxCloudSpendMicro, c.VerifyCloud, images, DisplayURL(c.TRBaseURL), DisplayURL(c.TRCatalogURL),
		c.Preset, c.Aliases, c.BurstOnError, c.BurstFallbackModel, append([]string{}, c.BackupModels...),
		localURLs, c.NoAutodetect, c.LocalSlowAfter, c.LocalQueueWait, c.LocalMaxConcurrency,
		stateFile,
	})
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:8])
}

// CloudKeyFingerprint returns the first 8 hex characters of SHA-256 of
// "allrouter:" + key so two copies can tell whether they pay with the same key
// without exposing it. It is empty when no key is set.
func (c Config) CloudKeyFingerprint() string {
	key := strings.TrimSpace(c.TRAPIKey)
	if key == "" {
		return ""
	}
	sum := sha256.Sum256([]byte("allrouter:" + key))
	return hex.EncodeToString(sum[:4])
}

func isRoutingFlag(name string) bool {
	switch name {
	case "local-url", "tr-base-url", "tr-catalog-url", "local-max-concurrency", "local-queue-wait",
		"local-slow-after", "burst-on-error", "burst-fallback-model", "preset",
		"backup-model", "alias", "cloud", "verify-cloud", "cloud-image",
		"max-cloud-spend", "no-autodetect", "state-file":
		return true
	}
	return false
}

// HasLocal reports whether local upstream routing is configured.
func (c Config) HasLocal() bool {
	return len(c.LocalURLs()) > 0
}

// LocalURLs lists the configured local servers without repeats.
func (c Config) LocalURLs() []string {
	var urls []string
	for _, url := range strings.Split(c.LocalURL, ",") {
		url = strings.TrimSpace(url)
		if url != "" && !slices.Contains(urls, url) {
			urls = append(urls, url)
		}
	}
	return urls
}

// HasTrustedRouter reports whether TrustedRouter routing is configured.
func (c Config) HasTrustedRouter() bool {
	return strings.TrimSpace(c.TRAPIKey) != ""
}

// ParseOptions customizes flag parsing for subcommands.
type ParseOptions struct {
	// Command is the subcommand name shown in flag errors, e.g. "claude".
	Command string
	// Extra registers subcommand-specific flags before parsing.
	Extra func(fs *flag.FlagSet)
	// UsageLine replaces the default usage header when non-empty.
	UsageLine string
	// AllowInsecureListen defers the non-loopback no-token check so
	// diagnostic commands can report it instead of failing to parse.
	AllowInsecureListen bool
}

// Parse parses flags with environment-variable fallbacks. Flag values win over
// environment values because env/default values are installed as flag defaults.
func Parse(args []string, lookupEnv func(string) (string, bool), output io.Writer) (Config, error) {
	cfg, _, err := ParseWithOptions(args, lookupEnv, output, ParseOptions{})
	return cfg, err
}

// ParseWithOptions parses the server flags plus any subcommand flags, returning
// the Config and the remaining arguments after flags (or after "--").
func ParseWithOptions(args []string, lookupEnv func(string) (string, bool), output io.Writer, opts ParseOptions) (Config, []string, error) {
	rawLookup := lookupEnv
	lookupEnv = func(name string) (string, bool) { return rawLookup(brand.Env(name)) }
	cfg, err := defaultsFromEnv(lookupEnv)
	if err != nil {
		return Config{}, nil, err
	}

	name := brand.Active().Slug
	if opts.Command != "" {
		name += " " + opts.Command
	}
	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	fs.SetOutput(output)
	if opts.Extra != nil {
		opts.Extra(fs)
	}
	fs.StringVar(&cfg.Listen, "listen", cfg.Listen, "bind address")
	fs.Var(&urlListValue{value: &cfg.LocalURL}, "local-url", "local OpenAI-compatible server; repeat or separate with commas to use several")
	fs.StringVar(&cfg.TRAPIKey, "tr-api-key", cfg.TRAPIKey, "TrustedRouter API key")
	fs.StringVar(&cfg.TRBaseURL, "tr-base-url", cfg.TRBaseURL, "TrustedRouter OpenAI-compatible base URL")
	fs.StringVar(&cfg.TRCatalogURL, "tr-catalog-url", cfg.TRCatalogURL, "TrustedRouter public catalog base URL")
	fs.IntVar(&cfg.LocalMaxConcurrency, "local-max-concurrency", cfg.LocalMaxConcurrency, "requests each local server handles at once")
	fs.DurationVar(&cfg.LocalQueueWait, "local-queue-wait", cfg.LocalQueueWait, "how long to wait for a local slot before bursting")
	fs.DurationVar(&cfg.LocalSlowAfter, "local-slow-after", cfg.LocalSlowAfter, "move a streamed request to the cloud when its answer has not started after this duration; 0 disables")
	fs.BoolVar(&cfg.BurstOnError, "burst-on-error", cfg.BurstOnError, "burst to TrustedRouter on local connect error/timeout/429/5xx/404-model")
	fs.StringVar(&cfg.BurstFallbackModel, "burst-fallback-model", cfg.BurstFallbackModel, "TrustedRouter model to use when bursting an unmapped local-native model")
	fs.Var(presetValue{value: &cfg.Preset}, "preset", "routing preset: backuprouter")
	fs.Var(&modelListValue{values: &cfg.BackupModels, explicit: &cfg.backupModelsExplicit}, "backup-model", "TrustedRouter fallback model after the requested model; repeatable")
	fs.StringVar(&cfg.Token, "token", cfg.Token, "bearer token clients must send; required to listen beyond this computer")
	fs.Var(&aliasMapValue{values: cfg.Aliases}, "alias", "serve a cloud model id with a local model, CLOUD-ID=LOCAL-MODEL; a trailing * matches any ending; repeatable")
	fs.StringVar(&cfg.SavingsReference, "savings-reference", cfg.SavingsReference, "TrustedRouter model id used as the counterfactual savings price when no alias/request price applies")
	fs.StringVar(&cfg.StateFile, "state-file", cfg.StateFile, "state file path; empty disables persistence")
	fs.StringVar(&cfg.ConfigFile, "config-file", cfg.ConfigFile, "runtime config file path; empty disables UI persistence")
	fs.Var(enumFlag(&cfg.Cloud, "-cloud must be one of auto, explicit, off", CloudAuto, CloudExplicit, CloudOff), "cloud", "cloud egress mode: auto, explicit, or off")
	fs.Var(enumFlag(&cfg.VerifyCloud, "-verify-cloud must be one of auto, always", VerifyCloudAuto, VerifyCloudAlways), "verify-cloud", "verified cloud connection mode: auto or always")
	fs.Var(&cloudImageListValue{values: &cfg.CloudImages}, "cloud-image", "accepted cloud gateway image digest (sha256:...); repeat or separate with commas")
	fs.Var(usdMicroValue{value: &cfg.MaxCloudSpendMicro}, "max-cloud-spend", "maximum cloud spend in USD per UTC day; 0 disables the cap")
	fs.DurationVar(&cfg.SSEBatchWindow, "sse-batch-window", cfg.SSEBatchWindow, "coalesce streamed chat SSE content chunks within this window to cut egress bytes (useful when exposed over ngrok/WAN); 0 disables")
	fs.IntVar(&cfg.SSEBatchMaxBytes, "sse-batch-max-bytes", cfg.SSEBatchMaxBytes, "max buffered content bytes before a coalesced SSE chunk is flushed")
	fs.BoolVar(&cfg.NoAutodetect, "no-autodetect", cfg.NoAutodetect, "disable local server autodetection when -local-url is unset")
	fs.BoolVar(&cfg.InsecureNoAuth, "insecure-no-auth", cfg.InsecureNoAuth, "allow listening beyond this computer without a token")
	fs.BoolVar(&cfg.PrintVersion, "version", cfg.PrintVersion, "print version and exit")
	fs.Usage = func() { printUsage(output, fs, opts) }
	if err := fs.Parse(args); err != nil {
		return Config{}, nil, err
	}
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "config-file" {
			cfg.configFileExplicit = true
		}
		if isRoutingFlag(f.Name) {
			cfg.hasRoutingSettings = true
		}
	})
	if cfg.PrintVersion {
		return cfg, fs.Args(), nil // nothing else is needed to print it
	}
	if !cfg.backupModelsExplicit {
		models, found, err := LoadRuntimeConfig(cfg.ConfigFile)
		if err != nil && (cfg.configFileExplicit || !errors.Is(err, os.ErrPermission)) {
			return Config{}, nil, fmt.Errorf("-config-file: %w", err)
		}
		if found {
			cfg.BackupModels = models
		}
	}
	applyPreset(&cfg)
	if err := validate(cfg, opts.AllowInsecureListen); err != nil {
		return Config{}, nil, err
	}
	return cfg, fs.Args(), nil
}

func defaultsFromEnv(lookupEnv func(string) (string, bool)) (Config, error) {
	cfg := Config{
		Listen:              DefaultListen,
		TRBaseURL:           trustedrouter.DefaultAPIBaseURL,
		TRCatalogURL:        DefaultTRCatalogURL,
		LocalMaxConcurrency: 4,
		LocalQueueWait:      0,
		BurstOnError:        true,
		Aliases:             map[string]string{},
		StateFile:           defaultStateFile(lookupEnv),
		ConfigFile:          defaultConfigFile(lookupEnv),
		Cloud:               CloudAuto,
		VerifyCloud:         VerifyCloudAuto,
		SSEBatchMaxBytes:    4096,
	}

	if value, ok := lookupEnv(envListen); ok {
		cfg.Listen = value
	}
	if value, ok := lookupEnv(envLocalURL); ok {
		cfg.LocalURL = value
		if strings.TrimSpace(value) != "" {
			cfg.hasRoutingSettings = true
		}
	}
	if value, ok := lookupEnv(envTRAPIKey); ok {
		cfg.TRAPIKey = value
	}
	if value, ok := lookupEnv(envTRBaseURL); ok {
		cfg.TRBaseURL = value
		if strings.TrimSpace(value) != "" {
			cfg.hasRoutingSettings = true
		}
	}
	if value, ok := lookupEnv(envTRCatalogURL); ok {
		cfg.TRCatalogURL = value
		if strings.TrimSpace(value) != "" {
			cfg.hasRoutingSettings = true
		}
	}
	if value, ok := lookupEnv(envLocalMaxConcurrency); ok {
		parsed, err := strconv.Atoi(strings.TrimSpace(value))
		if err != nil {
			return Config{}, fmt.Errorf("%s: %w", brand.Env(envLocalMaxConcurrency), err)
		}
		cfg.LocalMaxConcurrency = parsed
		cfg.hasRoutingSettings = true
	}
	if value, ok := lookupEnv(envLocalQueueWait); ok {
		parsed, err := time.ParseDuration(strings.TrimSpace(value))
		if err != nil {
			return Config{}, fmt.Errorf("%s: %w", brand.Env(envLocalQueueWait), err)
		}
		cfg.LocalQueueWait = parsed
		cfg.hasRoutingSettings = true
	}
	if value, ok := lookupEnv(envLocalSlowAfter); ok {
		parsed, err := time.ParseDuration(strings.TrimSpace(value))
		if err != nil {
			return Config{}, fmt.Errorf("%s: %w", brand.Env(envLocalSlowAfter), err)
		}
		cfg.LocalSlowAfter = parsed
		cfg.hasRoutingSettings = true
	}
	if value, ok := lookupEnv(envSSEBatchWindow); ok {
		parsed, err := time.ParseDuration(strings.TrimSpace(value))
		if err != nil {
			return Config{}, fmt.Errorf("%s: %w", brand.Env(envSSEBatchWindow), err)
		}
		cfg.SSEBatchWindow = parsed
	}
	if value, ok := lookupEnv(envSSEBatchMaxBytes); ok {
		parsed, err := strconv.Atoi(strings.TrimSpace(value))
		if err != nil {
			return Config{}, fmt.Errorf("%s: %w", brand.Env(envSSEBatchMaxBytes), err)
		}
		cfg.SSEBatchMaxBytes = parsed
	}
	if value, ok := lookupEnv(envBurstOnError); ok {
		parsed, err := strconv.ParseBool(strings.TrimSpace(value))
		if err != nil {
			return Config{}, fmt.Errorf("%s: %w", brand.Env(envBurstOnError), err)
		}
		cfg.BurstOnError = parsed
		cfg.hasRoutingSettings = true
	}
	if value, ok := lookupEnv(envBurstFallbackModel); ok {
		cfg.BurstFallbackModel = value
		if strings.TrimSpace(value) != "" {
			cfg.hasRoutingSettings = true
		}
	}
	if value, ok := lookupEnv(envPreset); ok {
		if err := parsePreset(value, &cfg.Preset); err != nil {
			return Config{}, fmt.Errorf("%s: %w", brand.Env(envPreset), err)
		}
		if strings.TrimSpace(value) != "" {
			cfg.hasRoutingSettings = true
		}
	}
	if value, ok := lookupEnv(envBackupModels); ok {
		if strings.TrimSpace(value) != "" {
			models, err := parseModelList(value)
			if err != nil {
				return Config{}, fmt.Errorf("%s: %w", brand.Env(envBackupModels), err)
			}
			cfg.BackupModels = models
			cfg.backupModelsExplicit = true
			cfg.hasRoutingSettings = true
		}
	}
	if value, ok := lookupEnv(envToken); ok {
		cfg.Token = value
	}
	if value, ok := lookupEnv(envAliases); ok {
		if err := parseAliasList(value, cfg.Aliases); err != nil {
			return Config{}, fmt.Errorf("%s: %w", brand.Env(envAliases), err)
		}
		if strings.TrimSpace(value) != "" {
			cfg.hasRoutingSettings = true
		}
	}
	if value, ok := lookupEnv(envSavingsReference); ok {
		cfg.SavingsReference = value
	}
	if value, ok := lookupEnv(envStateFile); ok {
		cfg.StateFile = value
		cfg.hasRoutingSettings = true
	}
	if value, ok := lookupEnv(envConfigFile); ok {
		cfg.ConfigFile = value
		cfg.configFileExplicit = true
	}
	if value, ok := lookupEnv(envCloud); ok {
		if err := enumFlag(&cfg.Cloud, "-cloud must be one of auto, explicit, off", CloudAuto, CloudExplicit, CloudOff).Set(value); err != nil {
			return Config{}, fmt.Errorf("%s: %w", brand.Env(envCloud), err)
		}
		cfg.hasRoutingSettings = true
	}
	if value, ok := lookupEnv(envVerifyCloud); ok {
		if err := enumFlag(&cfg.VerifyCloud, "-verify-cloud must be one of auto, always", VerifyCloudAuto, VerifyCloudAlways).Set(value); err != nil {
			return Config{}, fmt.Errorf("%s: %w", brand.Env(envVerifyCloud), err)
		}
		cfg.hasRoutingSettings = true
	}
	if value, ok := lookupEnv(envCloudImage); ok && strings.TrimSpace(value) != "" {
		if err := (&cloudImageListValue{values: &cfg.CloudImages}).Set(value); err != nil {
			return Config{}, fmt.Errorf("%s: %w", brand.Env(envCloudImage), err)
		}
		cfg.hasRoutingSettings = true
	}
	if value, ok := lookupEnv(envMaxCloudSpend); ok {
		parsed, err := parseUSDMicro(value)
		if err != nil {
			return Config{}, fmt.Errorf("%s: %w", brand.Env(envMaxCloudSpend), err)
		}
		cfg.MaxCloudSpendMicro = parsed
		cfg.hasRoutingSettings = true
	}

	return cfg, nil
}

func validate(cfg Config, allowInsecureListen bool) error {
	if strings.TrimSpace(cfg.Listen) == "" {
		return errors.New("-listen must not be empty")
	}
	if !allowInsecureListen && cfg.Token == "" && !cfg.InsecureNoAuth && !IsLoopback(cfg.Listen) {
		return fmt.Errorf("-listen %s accepts connections from other computers, which could then spend your credit: set %s (or -token), listen on %s, or pass -insecure-no-auth", cfg.Listen, brand.Env(envToken), DefaultListen)
	}
	if cfg.LocalMaxConcurrency < 1 {
		return errors.New("-local-max-concurrency must be at least 1")
	}
	if cfg.LocalQueueWait < 0 {
		return errors.New("-local-queue-wait must not be negative")
	}
	if cfg.LocalSlowAfter < 0 {
		return errors.New("-local-slow-after must not be negative")
	}
	if cfg.VerifyCloud == VerifyCloudAlways && !IsTrustedRouterBaseURL(cfg.TRBaseURL) {
		return errors.New("-verify-cloud=always requires TrustedRouter's own -tr-base-url")
	}
	if cfg.MaxCloudSpendMicro < 0 {
		return errors.New("-max-cloud-spend must not be negative")
	}
	if cfg.SSEBatchWindow < 0 {
		return errors.New("-sse-batch-window must not be negative")
	}
	if err := validatePreset(cfg.Preset); err != nil {
		return err
	}
	if err := validateBackupModels(cfg.BackupModels); err != nil {
		return err
	}
	if cfg.Preset == PresetBackupRouter && cfg.Cloud != CloudAuto {
		return errors.New("-preset=backuprouter requires -cloud=auto")
	}
	for _, file := range []string{ClaudeLogFile, CodexLogFile, LastModelsFile} {
		reserved := LauncherFileName(file)
		for name, path := range map[string]string{"-state-file": cfg.StateFile, "-config-file": cfg.ConfigFile} {
			if strings.EqualFold(filepath.Base(strings.TrimSpace(path)), reserved) {
				return fmt.Errorf("%s cannot be named %s because the launcher uses that name", name, reserved)
			}
		}
	}
	return nil
}

// ValidateRuntime verifies the final startup configuration after local
// autodetection has had a chance to populate LocalURL.
func ValidateRuntime(cfg Config) error {
	if cfg.Preset == PresetBackupRouter && !cfg.HasTrustedRouter() {
		return errors.New("-preset=backuprouter requires TRUSTEDROUTER_API_KEY or -tr-api-key")
	}
	if strings.TrimSpace(cfg.LocalURL) != "" || strings.TrimSpace(cfg.TRAPIKey) != "" {
		return nil
	}
	if cfg.NoAutodetect {
		return errors.New("no upstream configured: pass -local-url http://127.0.0.1:11434, set TRUSTEDROUTER_API_KEY, or remove -no-autodetect to probe local servers")
	}
	return errors.New("no local OpenAI-compatible server found and TRUSTEDROUTER_API_KEY is unset: start Ollama, LM Studio, llama.cpp, or vLLM; pass -local-url; or set TRUSTEDROUTER_API_KEY for cloud passthrough")
}

// IsLoopback reports whether a listen address accepts connections only from
// this computer.
func IsLoopback(listen string) bool {
	host, _, err := net.SplitHostPort(strings.TrimSpace(listen))
	if err != nil {
		return false
	}
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

func defaultStateFile(lookupEnv func(string) (string, bool)) string {
	if stateHome, ok := lookupEnv("XDG_STATE_HOME"); ok && strings.TrimSpace(stateHome) != "" {
		return filepath.Join(stateHome, brand.Active().DataDir, "state.json")
	}
	if home, ok := lookupEnv("HOME"); ok && strings.TrimSpace(home) != "" {
		return filepath.Join(home, "."+brand.Active().DataDir, "state.json")
	}
	if home, err := os.UserHomeDir(); err == nil && strings.TrimSpace(home) != "" {
		return filepath.Join(home, "."+brand.Active().DataDir, "state.json")
	}
	return ""
}

func defaultConfigFile(lookupEnv func(string) (string, bool)) string {
	if configHome, ok := lookupEnv("XDG_CONFIG_HOME"); ok && strings.TrimSpace(configHome) != "" {
		return filepath.Join(configHome, brand.Active().DataDir, "config.json")
	}
	for _, name := range []string{"HOME", "USERPROFILE"} { // Windows sets only the second
		if home, ok := lookupEnv(name); ok && strings.TrimSpace(home) != "" {
			return filepath.Join(home, ".config", brand.Active().DataDir, "config.json")
		}
	}
	return ""
}

// ParseURL reads the address of a server; http:// may be left out.
func ParseURL(raw string) (*url.URL, error) {
	raw = strings.TrimSpace(raw)
	noScheme := !strings.Contains(raw, "://")
	if noScheme {
		raw = "http://" + raw
	}
	parsed, err := url.Parse(raw)
	if err != nil {
		// The parser's own message can repeat a password from the address.
		return nil, errors.New("not a valid address like http://127.0.0.1:11434")
	}
	name := strings.ToLower(parsed.Hostname())
	mistyped := name == "http" || name == "https" || noScheme && strings.HasSuffix(parsed.Host, ":") // as in http:/host
	if parsed.Scheme == "" || parsed.Host == "" || mistyped {
		return nil, errors.New("the address must include scheme and host, like http://127.0.0.1:11434")
	}
	return parsed, nil
}

// CleanCloudURLs checks the addresses of the cloud and leaves out a user and
// password: the key goes in a header, and errors repeat the address.
func (c *Config) CleanCloudURLs() error {
	base, err := cloudURL(c.TRBaseURL)
	if err != nil {
		return fmt.Errorf("-tr-base-url: %w", err)
	}
	catalog, err := cloudURL(c.TRCatalogURL)
	if err != nil {
		return fmt.Errorf("-tr-catalog-url: %w", err)
	}
	c.TRBaseURL, c.TRCatalogURL = base, catalog
	return nil
}

// cloudURL accepts only an empty address as the default, so that a mistake
// never sends a key or prompt there.
func cloudURL(raw string) (string, error) {
	if raw == "" {
		return "", nil
	}
	parsed, err := ParseURL(raw)
	if err != nil {
		return "", err
	}
	port, _ := strconv.Atoi(parsed.Port()) // the largest number if it is too large
	badPort := parsed.Port() != "" && (port < 1 || port > 65535)
	badScheme := !strings.Contains(raw, "://") || parsed.Scheme != "http" && parsed.Scheme != "https"
	// Paths are added at the end, so nothing may follow the address's own path.
	if badScheme || badPort || parsed.Hostname() == "" || strings.ContainsAny(raw, "?#") {
		return "", errors.New("the address must look like https://host/v1 or http://host:8000/v1")
	}
	parsed.User = nil
	return parsed.String(), nil
}

// DisplayURL returns raw without any user or password so addresses shown in
// logs, the start banner, /stats, and -help never expose credentials.
func DisplayURL(raw string) string {
	raw = strings.TrimSpace(raw)
	scheme, _, hasScheme := strings.Cut(raw, "://")
	if parsed, err := ParseURL(raw); err == nil {
		parsed.User = nil
		if hasScheme {
			return parsed.String()
		}
		return strings.TrimPrefix(parsed.String(), "http://")
	}
	// Not a usable address, so a password may hold any character: keep only
	// what follows the last @.
	at := strings.LastIndexByte(raw, '@')
	if at >= 0 && (scheme == "http" || scheme == "https") {
		return scheme + "://" + raw[at+1:]
	}
	return raw[at+1:]
}

func applyPreset(cfg *Config) {
	if cfg.Preset == PresetBackupRouter {
		if len(cfg.BackupModels) == 0 {
			cfg.BackupModels = append([]string(nil), defaultBackupModels...)
		}
		if !cfg.HasLocal() {
			cfg.NoAutodetect = true
		}
	}
}

// urlListValue collects -local-url flags. The first flag replaces any value
// from the environment and later ones add to it.
type urlListValue struct {
	value *string
	seen  bool
}

func (v *urlListValue) String() string {
	if v == nil || v.value == nil {
		return ""
	}
	return *v.value
}

func (v *urlListValue) Set(value string) error {
	if v.seen && *v.value != "" {
		value = *v.value + "," + value
	}
	*v.value = value
	v.seen = true
	return nil
}

type presetValue struct {
	value *Preset
}

func (v presetValue) String() string {
	if v.value == nil {
		return ""
	}
	return string(*v.value)
}

func (v presetValue) Set(value string) error {
	return parsePreset(value, v.value)
}

func parsePreset(value string, dst *Preset) error {
	normalized := strings.ToLower(strings.TrimSpace(value))
	switch normalized {
	case "", "none":
		*dst = PresetNone
	case "backuprouter", "backup-router", "backup":
		*dst = PresetBackupRouter
	default:
		return errors.New("-preset must be backuprouter")
	}
	return nil
}

func validatePreset(preset Preset) error {
	switch preset {
	case PresetNone, PresetBackupRouter:
		return nil
	default:
		return errors.New("-preset must be backuprouter")
	}
}

type modelListValue struct {
	values   *[]string
	explicit *bool
	seen     bool
}

func (v *modelListValue) String() string {
	if v == nil || v.values == nil {
		return ""
	}
	return strings.Join(*v.values, ",")
}

func (v *modelListValue) Set(value string) error {
	models, err := parseModelList(value)
	if err != nil {
		return err
	}
	if !v.seen {
		*v.values = nil
		v.seen = true
	}
	if v.explicit != nil {
		*v.explicit = true
	}
	*v.values = append(*v.values, models...)
	return validateBackupModels(*v.values)
}

func parseModelList(value string) ([]string, error) {
	parts := strings.Split(value, ",")
	models := make([]string, 0, len(parts))
	for _, part := range parts {
		model := strings.TrimSpace(part)
		if model == "" {
			return nil, errors.New("backup model must not be empty")
		}
		models = append(models, model)
	}
	if err := validateBackupModels(models); err != nil {
		return nil, err
	}
	return models, nil
}

func validateBackupModels(models []string) error {
	if len(models) > MaxBackupModels {
		return fmt.Errorf("at most %d backup models are allowed", MaxBackupModels)
	}
	seen := make(map[string]struct{}, len(models))
	for _, model := range models {
		model = strings.TrimSpace(model)
		if model == "" {
			return errors.New("backup model must not be empty")
		}
		if strings.HasPrefix(strings.ToLower(model), "local/") {
			return fmt.Errorf("backup model %q must be a cloud model", model)
		}
		if _, exists := seen[model]; exists {
			return fmt.Errorf("duplicate backup model %q", model)
		}
		seen[model] = struct{}{}
	}
	return nil
}

// NormalizeBackupModels trims and validates an ordered runtime fallback list.
func NormalizeBackupModels(models []string) ([]string, error) {
	normalized := make([]string, len(models))
	for index, model := range models {
		normalized[index] = strings.TrimSpace(model)
	}
	if err := validateBackupModels(normalized); err != nil {
		return nil, err
	}
	return normalized, nil
}

type aliasMapValue struct {
	values map[string]string
	seen   map[string]bool
}

func (v *aliasMapValue) String() string {
	if v == nil || len(v.values) == 0 {
		return ""
	}
	keys := make([]string, 0, len(v.values))
	for key := range v.values {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	parts := make([]string, 0, len(keys))
	for _, key := range keys {
		parts = append(parts, key+"="+v.values[key])
	}
	return strings.Join(parts, ",")
}

func (v *aliasMapValue) Set(value string) error {
	from, to, err := parseAliasPair(value)
	if err != nil {
		return err
	}
	if v.seen == nil {
		v.seen = map[string]bool{}
	}
	if v.seen[from] {
		return fmt.Errorf("duplicate alias %q", from)
	}
	v.seen[from] = true
	v.values[from] = to
	return nil
}

func parseAliasList(value string, aliases map[string]string) error {
	if strings.TrimSpace(value) == "" {
		return nil
	}
	parser := &aliasMapValue{values: aliases}
	for _, part := range strings.Split(value, ",") {
		if err := parser.Set(part); err != nil {
			return err
		}
	}
	return nil
}

func parseAliasPair(value string) (string, string, error) {
	value = strings.TrimSpace(value)
	if strings.Count(value, "=") != 1 {
		return "", "", fmt.Errorf("alias %q must have from=to shape", value)
	}
	from, to, _ := strings.Cut(value, "=")
	from = strings.ToLower(strings.TrimSpace(from))
	to = strings.TrimSpace(to)
	if len(to) >= len("local/") && strings.EqualFold(to[:len("local/")], "local/") {
		to = strings.TrimSpace(to[len("local/"):])
	}
	if from == "" || to == "" {
		return "", "", fmt.Errorf("alias %q must have non-empty from and to", value)
	}
	return from, to, nil
}

type enumValue[T ~string] struct {
	value   *T
	allowed []T
	errMsg  string
}

func enumFlag[T ~string](dst *T, errMsg string, allowed ...T) enumValue[T] {
	return enumValue[T]{value: dst, allowed: allowed, errMsg: errMsg}
}

func (v enumValue[T]) String() string {
	if v.value == nil {
		return ""
	}
	return string(*v.value)
}

func (v enumValue[T]) Set(value string) error {
	mode := T(strings.ToLower(strings.TrimSpace(value)))
	if !slices.Contains(v.allowed, mode) {
		return errors.New(v.errMsg)
	}
	*v.value = mode
	return nil
}

// cloudImageListValue collects -cloud-image flags. The first flag replaces any
// value from the environment and later ones add to it.
type cloudImageListValue struct {
	values *[]string
	seen   bool
}

func (v *cloudImageListValue) String() string {
	if v == nil || v.values == nil {
		return ""
	}
	return strings.Join(*v.values, ",")
}

func (v *cloudImageListValue) Set(value string) error {
	next := *v.values
	if !v.seen {
		next = nil
	}
	for _, part := range strings.Split(value, ",") {
		pin := strings.ToLower(strings.TrimSpace(part))
		digest, ok := strings.CutPrefix(pin, "sha256:")
		if _, err := hex.DecodeString(digest); !ok || len(digest) != 64 || err != nil {
			return fmt.Errorf("-cloud-image %q must be sha256:<64 hex characters>", strings.TrimSpace(part))
		}
		if !slices.Contains(next, pin) {
			next = append(next, pin)
		}
	}
	*v.values = next
	v.seen = true
	return nil
}

// IsTrustedRouterBaseURL reports whether rawURL addresses TrustedRouter's own
// HTTPS inference gateway. Empty uses the SDK's default TrustedRouter URL.
func IsTrustedRouterBaseURL(rawURL string) bool {
	rawURL = strings.TrimSpace(rawURL)
	if rawURL == "" {
		return true
	}
	u, err := url.Parse(rawURL)
	if err != nil || !strings.EqualFold(u.Scheme, "https") || u.User != nil || (u.Port() != "" && u.Port() != "443") {
		return false
	}
	host := strings.ToLower(u.Hostname())
	return host == "api.trustedrouter.com" || host == "api.allyrouter.com" || host == "api.uptimerouter.com" || strings.HasSuffix(host, ".trustedrouter.com")
}

type usdMicroValue struct {
	value *int64
}

func (v usdMicroValue) String() string {
	if v.value == nil {
		return ""
	}
	return formatUSDMicro(*v.value)
}

func (v usdMicroValue) Set(value string) error {
	parsed, err := parseUSDMicro(value)
	if err != nil {
		return err
	}
	*v.value = parsed
	return nil
}

func parseUSDMicro(value string) (int64, error) {
	value = strings.TrimSpace(value)
	if value == "" {
		return 0, errors.New("empty USD value")
	}
	parsed, err := strconv.ParseFloat(value, 64)
	if err != nil {
		return 0, err
	}
	if parsed < 0 {
		return 0, errors.New("USD value must not be negative")
	}
	micro := parsed * 1_000_000
	if micro > float64(math.MaxInt64) {
		return 0, errors.New("USD value is too large")
	}
	return int64(math.Round(micro)), nil
}

func formatUSDMicro(value int64) string {
	return strconv.FormatFloat(float64(value)/1_000_000, 'f', 6, 64)
}
