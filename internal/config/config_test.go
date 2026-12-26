package config

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"flag"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/Lore-Hex/AllRouter/internal/brand"
)

func TestParseFlagEnvPrecedence(t *testing.T) {
	t.Parallel()

	env := map[string]string{
		envListen:              ":9000",
		envLocalURL:            "http://env-local",
		envTRAPIKey:            "env-key",
		envTRBaseURL:           "http://env-tr/v1",
		envTRCatalogURL:        "http://env-catalog/v1",
		envLocalMaxConcurrency: "9",
		envLocalQueueWait:      "250ms",
		envLocalSlowAfter:      "750ms",
		envBurstOnError:        "false",
		envBurstFallbackModel:  "openai/gpt-4o-mini",
		envToken:               "env-token",
		envAliases:             "gpt-4o=llama3.2, anthropic/claude-haiku-4.5=llama3.1",
		envSavingsReference:    "openai/gpt-4o-mini",
		envStateFile:           "/tmp/env-state.json",
		envConfigFile:          "/tmp/env-config.json",
		envCloud:               "explicit",
		envMaxCloudSpend:       "1.25",
	}
	cfg, err := Parse([]string{
		"-listen", ":9999",
		"-local-url", "http://flag-local",
		"-tr-catalog-url", "http://flag-catalog/v1",
		"-local-max-concurrency", "2",
		"-local-queue-wait", "1s",
		"-local-slow-after", "2s",
		"-burst-fallback-model", "openai/gpt-4o",
		"-burst-on-error=true",
		"-alias", "openai/gpt-4.1=qwen2.5-coder:32b",
		"-savings-reference", "openai/gpt-4.1",
		"-state-file", "/tmp/flag-state.json",
		"-config-file", "/tmp/flag-config.json",
		"-cloud", "off",
		"-max-cloud-spend", "2.50",
		"-no-autodetect",
	}, envLookup(env), &bytes.Buffer{})
	if err != nil {
		t.Fatalf("Parse() error = %v", err)
	}
	if cfg.Listen != ":9999" || cfg.LocalURL != "http://flag-local" || cfg.LocalMaxConcurrency != 2 {
		t.Fatalf("flag precedence failed: %#v", cfg)
	}
	if cfg.TRAPIKey != "env-key" || cfg.TRBaseURL != "http://env-tr/v1" || cfg.Token != "env-token" {
		t.Fatalf("env fallback failed: %#v", cfg)
	}
	if cfg.TRCatalogURL != "http://flag-catalog/v1" {
		t.Fatalf("tr catalog URL = %q, want flag value", cfg.TRCatalogURL)
	}
	if cfg.LocalQueueWait != time.Second || cfg.LocalSlowAfter != 2*time.Second || !cfg.BurstOnError {
		t.Fatalf("duration/bool parse failed: %#v", cfg)
	}
	if cfg.BurstFallbackModel != "openai/gpt-4o" {
		t.Fatalf("burst fallback = %q, want flag value", cfg.BurstFallbackModel)
	}
	if cfg.SavingsReference != "openai/gpt-4.1" || cfg.StateFile != "/tmp/flag-state.json" || cfg.ConfigFile != "/tmp/flag-config.json" || cfg.Cloud != CloudOff {
		t.Fatalf("new flag precedence failed: %#v", cfg)
	}
	if cfg.MaxCloudSpendMicro != 2_500_000 {
		t.Fatalf("max cloud spend micro = %d, want 2500000", cfg.MaxCloudSpendMicro)
	}
	if !cfg.NoAutodetect {
		t.Fatalf("no autodetect = false, want true")
	}
	wantAliases := map[string]string{
		"gpt-4o":                     "llama3.2",
		"anthropic/claude-haiku-4.5": "llama3.1",
		"openai/gpt-4.1":             "qwen2.5-coder:32b",
	}
	for from, to := range wantAliases {
		if cfg.Aliases[from] != to {
			t.Fatalf("alias %q = %q, want %q; aliases=%#v", from, cfg.Aliases[from], to, cfg.Aliases)
		}
	}
}

func TestParseValidationAndUsage(t *testing.T) {
	t.Parallel()

	if _, err := Parse(nil, envLookup(nil), &bytes.Buffer{}); err != nil {
		t.Fatalf("Parse() without upstream error = %v, want deferred runtime validation", err)
	}
	var usage bytes.Buffer
	if _, err := Parse([]string{"-h"}, envLookup(nil), &usage); err == nil {
		t.Fatal("Parse(-h) error = nil, want flag.ErrHelp")
	}
	for _, want := range []string{"-listen", "ALLROUTER_LOCAL_URL", "TRUSTEDROUTER_API_KEY", "ALLROUTER_TR_CATALOG_URL", "ALLROUTER_LOCAL_SLOW_AFTER", "ALLROUTER_BURST_ON_ERROR", "ALLROUTER_BURST_FALLBACK_MODEL", "ALLROUTER_PRESET", "ALLROUTER_BACKUP_MODELS", "ALLROUTER_ALIASES", "ALLROUTER_SAVINGS_REFERENCE", "ALLROUTER_STATE_FILE", "ALLROUTER_CONFIG_FILE", "ALLROUTER_CLOUD", "ALLROUTER_VERIFY_CLOUD", "ALLROUTER_CLOUD_IMAGE", "ALLROUTER_MAX_CLOUD_SPEND", "ALLROUTER_SSE_BATCH_WINDOW", "ALLROUTER_SSE_BATCH_MAX_BYTES", "-no-autodetect", "-version"} {
		if !strings.Contains(usage.String(), want) {
			t.Fatalf("usage missing %q:\n%s", want, usage.String())
		}
	}
	// The container listens on all addresses and gets its token only when it runs.
	cfg, err := Parse([]string{"-version"}, envLookup(map[string]string{"ALLROUTER_LISTEN": ":8383"}), &bytes.Buffer{})
	if err != nil {
		t.Fatalf("Parse(-version) error = %v", err)
	}
	if !cfg.PrintVersion {
		t.Fatalf("PrintVersion = false, want true")
	}

	if _, err := Parse([]string{"-local-url", "http://local", "-cloud", "maybe"}, envLookup(nil), &bytes.Buffer{}); err == nil || !strings.Contains(err.Error(), "auto, explicit, off") {
		t.Fatalf("invalid cloud mode error = %v", err)
	}
	if _, err := Parse([]string{"-local-url", "http://local", "-max-cloud-spend", "-1"}, envLookup(nil), &bytes.Buffer{}); err == nil || !strings.Contains(err.Error(), "negative") {
		t.Fatalf("invalid max cloud spend error = %v", err)
	}
	if _, err := Parse([]string{"-local-url", "http://local", "-local-slow-after", "-1s"}, envLookup(nil), &bytes.Buffer{}); err == nil || !strings.Contains(err.Error(), "negative") {
		t.Fatalf("invalid local slow after error = %v", err)
	}
	if _, err := Parse([]string{"-local-url", "http://local", "-sse-batch-window", "-1s"}, envLookup(nil), &bytes.Buffer{}); err == nil || !strings.Contains(err.Error(), "negative") {
		t.Fatalf("invalid sse batch window error = %v", err)
	}
}

func TestValidateRuntime(t *testing.T) {
	t.Parallel()

	for _, cfg := range []Config{
		{LocalURL: "http://local"},
		{TRAPIKey: "tr-key"},
	} {
		if err := ValidateRuntime(cfg); err != nil {
			t.Fatalf("ValidateRuntime(%#v) error = %v", cfg, err)
		}
	}

	if err := ValidateRuntime(Config{}); err == nil || !strings.Contains(err.Error(), "no local OpenAI-compatible server found") {
		t.Fatalf("ValidateRuntime(no upstream) error = %v", err)
	}
	if err := ValidateRuntime(Config{NoAutodetect: true}); err == nil || !strings.Contains(err.Error(), "remove -no-autodetect") {
		t.Fatalf("ValidateRuntime(no autodetect) error = %v", err)
	}
	if err := ValidateRuntime(Config{
		LocalURL: "http://local",
		Preset:   PresetBackupRouter,
	}); err == nil || !strings.Contains(err.Error(), "TRUSTEDROUTER_API_KEY") {
		t.Fatalf("ValidateRuntime(backup without key) error = %v", err)
	}
}

func TestBackupRouterPreset(t *testing.T) {
	t.Parallel()

	cfg, err := Parse(
		[]string{"-preset", "backup-router"},
		envLookup(map[string]string{envTRAPIKey: "tr-key"}),
		&bytes.Buffer{},
	)
	if err != nil {
		t.Fatalf("Parse() error = %v", err)
	}
	if cfg.Preset != PresetBackupRouter {
		t.Fatalf("preset = %q", cfg.Preset)
	}
	if got, want := strings.Join(cfg.BackupModels, ","), "moonshotai/kimi-k3.1-pro,z-ai/glm-5.4,trustedrouter/auto"; got != want {
		t.Fatalf("backup models = %q, want %q", got, want)
	}
	if !cfg.NoAutodetect {
		t.Fatal("backuprouter preset without -local-url should disable autodetect")
	}

	withLocalFlag, err := Parse(
		[]string{"-preset", "backuprouter", "-local-url", "http://127.0.0.1:11434"},
		envLookup(map[string]string{envTRAPIKey: "tr-key"}),
		&bytes.Buffer{},
	)
	if err != nil {
		t.Fatalf("Parse(with local flag) error = %v", err)
	}
	if withLocalFlag.NoAutodetect {
		t.Fatal("backuprouter preset with -local-url should keep autodetect enabled")
	}

	withLocalEnv, err := Parse(
		[]string{"-preset", "backuprouter"},
		envLookup(map[string]string{envTRAPIKey: "tr-key", envLocalURL: "http://127.0.0.1:11434"}),
		&bytes.Buffer{},
	)
	if err != nil {
		t.Fatalf("Parse(with local env) error = %v", err)
	}
	if withLocalEnv.NoAutodetect {
		t.Fatal("backuprouter preset with ALLROUTER_LOCAL_URL should keep autodetect enabled")
	}

	custom, err := Parse(
		[]string{
			"-preset", "backuprouter",
			"-backup-model", "deepseek/deepseek-v4",
			"-backup-model", "moonshotai/kimi-k3,z-ai/glm-5.2",
		},
		envLookup(map[string]string{
			envTRAPIKey:     "tr-key",
			envBackupModels: "ignored/env-model",
		}),
		&bytes.Buffer{},
	)
	if err != nil {
		t.Fatalf("Parse(custom) error = %v", err)
	}
	if got, want := strings.Join(custom.BackupModels, ","), "deepseek/deepseek-v4,moonshotai/kimi-k3,z-ai/glm-5.2"; got != want {
		t.Fatalf("custom backup models = %q, want %q", got, want)
	}
}

func TestBackupRouterPresetValidation(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		args []string
		env  map[string]string
		want string
	}{
		{
			name: "unknown preset",
			args: []string{"-preset", "mystery"},
			want: "backuprouter",
		},
		{
			name: "cloud off",
			args: []string{"-preset", "backuprouter", "-cloud", "off"},
			env:  map[string]string{envTRAPIKey: "tr-key"},
			want: "requires -cloud=auto",
		},
		{
			name: "local backup",
			args: []string{"-backup-model", "local/qwen"},
			want: "must be a cloud model",
		},
		{
			name: "duplicate backup",
			args: []string{"-backup-model", "z-ai/glm-5.2,z-ai/glm-5.2"},
			want: "duplicate backup model",
		},
		{
			name: "empty backup",
			args: []string{"-backup-model", ""},
			want: "must not be empty",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			_, err := Parse(tt.args, envLookup(tt.env), &bytes.Buffer{})
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("Parse() error = %v, want containing %q", err, tt.want)
			}
		})
	}
}

func TestParseAliases(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name    string
		env     map[string]string
		args    []string
		want    map[string]string
		wantErr string
	}{
		{
			name: "env comma list",
			env: map[string]string{
				envLocalURL: "http://local",
				envAliases:  " gpt-4o = llama3.2 , anthropic/claude-haiku-4.5=qwen2.5 ",
			},
			want: map[string]string{
				"gpt-4o":                     "llama3.2",
				"anthropic/claude-haiku-4.5": "qwen2.5",
			},
		},
		{
			name: "repeat flags",
			env:  map[string]string{envLocalURL: "http://local"},
			args: []string{"-alias", "gpt-4o=llama3.2", "-alias", "openai/gpt-4.1=qwen"},
			want: map[string]string{
				"gpt-4o":         "llama3.2",
				"openai/gpt-4.1": "qwen",
			},
		},
		{
			name: "mixed-case key lowercased, target case preserved",
			env:  map[string]string{envLocalURL: "http://local"},
			args: []string{"-alias", "Claude-Haiku-4.5=Qwen2.5-Coder:7b"},
			want: map[string]string{"claude-haiku-4.5": "Qwen2.5-Coder:7b"},
		},
		{
			name:    "duplicate key differing only in case",
			env:     map[string]string{envLocalURL: "http://local"},
			args:    []string{"-alias", "GPT-4o=llama3", "-alias", "gpt-4o=qwen"},
			wantErr: "duplicate alias",
		},
		{
			name:    "invalid shape",
			env:     map[string]string{envLocalURL: "http://local"},
			args:    []string{"-alias", "gpt-4o"},
			wantErr: "from=to",
		},
		{
			name:    "empty target",
			env:     map[string]string{envLocalURL: "http://local"},
			args:    []string{"-alias", "gpt-4o="},
			wantErr: "non-empty",
		},
		{
			name:    "duplicate env key",
			env:     map[string]string{envLocalURL: "http://local", envAliases: "gpt-4o=llama3,gpt-4o=qwen"},
			wantErr: "duplicate alias",
		},
		{
			name:    "duplicate flag key",
			env:     map[string]string{envLocalURL: "http://local"},
			args:    []string{"-alias", "gpt-4o=llama3", "-alias", "gpt-4o=qwen"},
			wantErr: "duplicate alias",
		},
		{
			name: "flag overrides env alias while keeping other env aliases",
			env:  map[string]string{envLocalURL: "http://local", envAliases: "gpt-4o=llama3,other=mistral"},
			args: []string{"-alias", "gpt-4o=qwen"},
			want: map[string]string{"gpt-4o": "qwen", "other": "mistral"},
		},
		{
			name:    "duplicate flag key still errors when overriding env",
			env:     map[string]string{envLocalURL: "http://local", envAliases: "gpt-4o=llama3"},
			args:    []string{"-alias", "gpt-4o=qwen", "-alias", "GPT-4o=other"},
			wantErr: "duplicate alias",
		},
		{
			name: "local prefix stripped from target in flag and env preserving case",
			env:  map[string]string{envLocalURL: "http://local", envAliases: "gpt-4o=Local/Llama3"},
			args: []string{"-alias", "claude-*=local/Qwen3-Coder"},
			want: map[string]string{"gpt-4o": "Llama3", "claude-*": "Qwen3-Coder"},
		},
		{
			name:    "target with only local prefix is rejected",
			env:     map[string]string{envLocalURL: "http://local"},
			args:    []string{"-alias", "claude-*=local/  "},
			wantErr: "non-empty",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			cfg, err := Parse(tt.args, envLookup(tt.env), &bytes.Buffer{})
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("Parse() error = %v, want containing %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("Parse() error = %v", err)
			}
			for from, to := range tt.want {
				if cfg.Aliases[from] != to {
					t.Fatalf("alias %q = %q, want %q; aliases=%#v", from, cfg.Aliases[from], to, cfg.Aliases)
				}
			}
			if len(cfg.Aliases) != len(tt.want) {
				t.Fatalf("aliases=%#v, want %#v", cfg.Aliases, tt.want)
			}
		})
	}
}

func TestParseWithOptions(t *testing.T) {
	t.Parallel()

	var model string
	cfg, rest, err := ParseWithOptions(
		[]string{"-model", "qwen3:32b", "-local-url", "http://local", "--", "--resume", "-p", "hi"},
		envLookup(nil),
		&bytes.Buffer{},
		ParseOptions{
			Command: "claude",
			Extra:   func(fs *flag.FlagSet) { fs.StringVar(&model, "model", "", "model name") },
		},
	)
	if err != nil {
		t.Fatalf("ParseWithOptions() error = %v", err)
	}
	if model != "qwen3:32b" || cfg.LocalURL != "http://local" {
		t.Fatalf("model=%q local=%q", model, cfg.LocalURL)
	}
	wantRest := []string{"--resume", "-p", "hi"}
	if !reflect.DeepEqual(rest, wantRest) {
		t.Fatalf("rest = %q, want %q", rest, wantRest)
	}

	// Non-flag argument also stops flag parsing and passes everything onward.
	model = ""
	_, rest, err = ParseWithOptions(
		[]string{"-model", "qwen3:32b", "fix", "--verbose"},
		envLookup(nil),
		&bytes.Buffer{},
		ParseOptions{
			Command: "claude",
			Extra:   func(fs *flag.FlagSet) { fs.StringVar(&model, "model", "", "model name") },
		},
	)
	if err != nil {
		t.Fatalf("ParseWithOptions(non-flag) error = %v", err)
	}
	if !reflect.DeepEqual(rest, []string{"fix", "--verbose"}) {
		t.Fatalf("rest = %q", rest)
	}

	// AllowInsecureListen lets doctor inspect exposed listeners without failing parse.
	cfg, _, err = ParseWithOptions(
		[]string{"-listen", "0.0.0.0:8383"},
		envLookup(nil),
		&bytes.Buffer{},
		ParseOptions{Command: "doctor", AllowInsecureListen: true},
	)
	if err != nil {
		t.Fatalf("ParseWithOptions(AllowInsecureListen) error = %v", err)
	}
	if cfg.Listen != "0.0.0.0:8383" || IsLoopback(cfg.Listen) {
		t.Fatalf("listen = %q, IsLoopback = %v", cfg.Listen, IsLoopback(cfg.Listen))
	}
}

func envLookup(values map[string]string) func(string) (string, bool) {
	return func(key string) (string, bool) {
		value, ok := values[key]
		return value, ok
	}
}

func TestParseVerifyCloudAndCloudImages(t *testing.T) {
	t.Parallel()

	digestA := "sha256:" + strings.Repeat("a", 64)
	digestB := "sha256:" + strings.Repeat("b", 64)
	digestUpper := "SHA256:" + strings.Repeat("C", 64)
	digestC := "sha256:" + strings.Repeat("c", 64)

	cfg, err := Parse(nil, envLookup(nil), &bytes.Buffer{})
	if err != nil {
		t.Fatalf("Parse(defaults) error = %v", err)
	}
	if cfg.VerifyCloud != VerifyCloudAuto || len(cfg.CloudImages) != 0 {
		t.Fatalf("defaults = %q %v, want auto nil", cfg.VerifyCloud, cfg.CloudImages)
	}

	cfg, err = Parse(nil, envLookup(map[string]string{
		envVerifyCloud: "always",
		envCloudImage:  digestA + ", " + digestUpper,
	}), &bytes.Buffer{})
	if err != nil {
		t.Fatalf("Parse(env) error = %v", err)
	}
	if cfg.VerifyCloud != VerifyCloudAlways || strings.Join(cfg.CloudImages, ",") != digestA+","+digestC {
		t.Fatalf("env parse = %q %v", cfg.VerifyCloud, cfg.CloudImages)
	}

	// Repeating -cloud-image replaces env and appends comma-separated entries.
	cfg, err = Parse([]string{
		"-verify-cloud", "always",
		"-cloud-image", digestB + "," + digestA,
		"-cloud-image", digestUpper,
		"-cloud-image", digestB,
	}, envLookup(map[string]string{
		envCloudImage: "sha256:" + strings.Repeat("9", 64),
	}), &bytes.Buffer{})
	if err != nil {
		t.Fatalf("Parse(flags) error = %v", err)
	}
	if got, want := strings.Join(cfg.CloudImages, ","), digestB+","+digestA+","+digestC; got != want {
		t.Fatalf("CloudImages = %q, want %q", got, want)
	}

	// -verify-cloud=always requires TrustedRouter's own HTTPS base URL.
	for _, allowed := range []string{
		"https://api.trustedrouter.com/v1",
		"https://api.trustedrouter.com:443/v1",
		"https://api.allyrouter.com/v1",
		"https://api.uptimerouter.com/v1",
		"https://verified.trustedrouter.com/v1",
	} {
		if _, err := Parse([]string{"-verify-cloud=always", "-tr-base-url", allowed}, envLookup(nil), &bytes.Buffer{}); err != nil {
			t.Errorf("-verify-cloud=always with %q: unexpected error = %v", allowed, err)
		}
	}
	for _, rejected := range []string{
		"https://example.com/v1",
		"http://api.trustedrouter.com/v1",
		"https://api.trustedrouter.com:8443/v1",
		"https://user@api.trustedrouter.com/v1",
		"https://api.trustedrouter.com.evil.test/v1",
		"https://eviltrustedrouter.com/v1",
	} {
		if _, err := Parse([]string{"-verify-cloud=always", "-tr-base-url", rejected}, envLookup(nil), &bytes.Buffer{}); err == nil {
			t.Errorf("-verify-cloud=always with %q succeeded, want error", rejected)
		}
		if _, err := Parse([]string{"-verify-cloud=auto", "-tr-base-url", rejected}, envLookup(nil), &bytes.Buffer{}); err != nil {
			t.Errorf("-verify-cloud=auto with %q failed at startup: %v", rejected, err)
		}
	}

	for _, badArgs := range [][]string{
		{"-verify-cloud", "never"},
		{"-verify-cloud", ""},
		{"-cloud-image", ""},
		{"-cloud-image", "not-a-digest"},
		{"-cloud-image", "sha256:abcd"},
		{"-cloud-image", "sha256:" + strings.Repeat("z", 64)},
	} {
		if _, err := Parse(badArgs, envLookup(nil), &bytes.Buffer{}); err == nil {
			t.Errorf("Parse(%v) succeeded, want validation error", badArgs)
		}
	}
}

func TestSettingsHashAndHasRoutingSettings(t *testing.T) {
	t.Parallel()

	base, err := Parse(nil, envLookup(nil), &bytes.Buffer{})
	if err != nil {
		t.Fatalf("Parse(base) error = %v", err)
	}
	baseHash := base.SettingsHash()
	if len(baseHash) != 16 {
		t.Fatalf("SettingsHash() = %q, want 16-char hex hash", baseHash)
	}
	if base.HasRoutingSettings() {
		t.Fatal("HasRoutingSettings() = true with no flags or env")
	}

	// Keys, tokens, listen, and non-routing settings must not change the hash
	// or count as routing settings.
	same, err := Parse(
		[]string{"-listen", "127.0.0.1:9999", "-token", "secret-token", "-tr-api-key", "tr-secret", "-savings-reference", "openai/gpt-4o"},
		envLookup(nil),
		&bytes.Buffer{},
	)
	if err != nil {
		t.Fatalf("Parse(same) error = %v", err)
	}
	if same.HasRoutingSettings() {
		t.Fatal("HasRoutingSettings() = true for non-routing flags")
	}
	if got := same.SettingsHash(); got != baseHash {
		t.Fatalf("non-routing/secret settings changed hash: %q != %q", got, baseHash)
	}

	// Relative and absolute paths to the same state file must hash identically.
	relState, err := Parse([]string{"-state-file", "state.json"}, envLookup(nil), &bytes.Buffer{})
	if err != nil {
		t.Fatal(err)
	}
	absPath, err := filepath.Abs("state.json")
	if err != nil {
		t.Fatal(err)
	}
	absState, err := Parse([]string{"-state-file", absPath}, envLookup(nil), &bytes.Buffer{})
	if err != nil {
		t.Fatal(err)
	}
	if relState.SettingsHash() != absState.SettingsHash() {
		t.Fatalf("relative vs absolute state file hashes differ: %q != %q", relState.SettingsHash(), absState.SettingsHash())
	}

	// Autodetected local URLs must hash like empty user local URLs.
	auto := base
	auto.LocalURL = "http://127.0.0.1:11434/v1"
	auto.LocalURLAutodetected = true
	if got := auto.SettingsHash(); got != baseHash {
		t.Fatalf("autodetected LocalURL changed hash: %q != %q", got, baseHash)
	}

	// Credentials embedded in URLs must not change the hash.
	credA, err := Parse([]string{"-local-url", "http://user:pass@127.0.0.1:11434"}, envLookup(nil), &bytes.Buffer{})
	if err != nil {
		t.Fatal(err)
	}
	credB, err := Parse([]string{"-local-url", "http://127.0.0.1:11434"}, envLookup(nil), &bytes.Buffer{})
	if err != nil {
		t.Fatal(err)
	}
	if credA.SettingsHash() != credB.SettingsHash() {
		t.Fatalf("URL credentials changed hash: %q != %q", credA.SettingsHash(), credB.SettingsHash())
	}

	// Image digest order and alias order must not change the hash.
	digA := "sha256:" + strings.Repeat("a", 64)
	digB := "sha256:" + strings.Repeat("b", 64)
	orderA, err := Parse([]string{"-cloud-image", digA + "," + digB, "-alias", "a=1", "-alias", "b=2"}, envLookup(nil), &bytes.Buffer{})
	if err != nil {
		t.Fatal(err)
	}
	orderB, err := Parse([]string{"-cloud-image", digB + "," + digA, "-alias", "b=2", "-alias", "a=1"}, envLookup(nil), &bytes.Buffer{})
	if err != nil {
		t.Fatal(err)
	}
	if orderA.SettingsHash() != orderB.SettingsHash() {
		t.Fatalf("order of images/aliases changed hash: %q != %q", orderA.SettingsHash(), orderB.SettingsHash())
	}

	// Every routing or cost setting must change the hash and set HasRoutingSettings.
	cases := []struct {
		name string
		args []string
		env  map[string]string
	}{
		{"cloud flag", []string{"-cloud=off"}, nil},
		{"cloud env", nil, map[string]string{envCloud: "explicit"}},
		{"max cloud spend flag", []string{"-max-cloud-spend", "1"}, nil},
		{"max cloud spend env", nil, map[string]string{envMaxCloudSpend: "2.5"}},
		{"verify cloud", []string{"-verify-cloud=always"}, nil},
		{"cloud image", []string{"-cloud-image", digA}, nil},
		{"alias", []string{"-alias", "claude-*=qwen3"}, nil},
		{"local url", []string{"-local-url", "http://127.0.0.1:11434"}, nil},
		{"tr base url", []string{"-tr-base-url", "https://alt.example/v1"}, nil},
		{"tr catalog url", []string{"-tr-catalog-url", "https://alt.example/v1"}, nil},
		{"tr catalog url env", nil, map[string]string{envTRCatalogURL: "https://alt.example/v1"}},
		{"burst on error", []string{"-burst-on-error=false"}, nil},
		{"burst fallback", []string{"-burst-fallback-model", "z-ai/glm-5.4"}, nil},
		{"backup model", []string{"-backup-model", "z-ai/glm-5.4"}, nil},
		{"preset", []string{"-preset", "backuprouter"}, nil},
		{"local slow after", []string{"-local-slow-after", "5s"}, nil},
		{"local queue wait", []string{"-local-queue-wait", "2s"}, nil},
		{"local max concurrency", []string{"-local-max-concurrency", "2"}, nil},
		{"no autodetect", []string{"-no-autodetect"}, nil},
		{"state file flag", []string{"-state-file", "/tmp/other-state.json"}, nil},
		{"state file empty flag", []string{"-state-file", ""}, nil},
		{"state file env", nil, map[string]string{envStateFile: "/tmp/env-other-state.json"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg, err := Parse(tc.args, envLookup(tc.env), &bytes.Buffer{})
			if err != nil {
				t.Fatalf("Parse() error = %v", err)
			}
			if !cfg.HasRoutingSettings() {
				t.Fatal("HasRoutingSettings() = false, want true")
			}
			if got := cfg.SettingsHash(); got == baseHash {
				t.Fatalf("SettingsHash() = %q, unchanged from base", got)
			}
		})
	}
}

func TestCloudKeyFingerprint(t *testing.T) {
	t.Parallel()

	if got := (Config{}).CloudKeyFingerprint(); got != "" {
		t.Fatalf("empty key fingerprint = %q, want empty", got)
	}
	if got := (Config{TRAPIKey: "   "}).CloudKeyFingerprint(); got != "" {
		t.Fatalf("whitespace key fingerprint = %q, want empty", got)
	}
	const key = "tr_secret_test_key"
	sum := sha256.Sum256([]byte("allrouter:" + key))
	want := hex.EncodeToString(sum[:4])
	if got := (Config{TRAPIKey: key}).CloudKeyFingerprint(); got != want || len(got) != 8 {
		t.Fatalf("CloudKeyFingerprint() = %q, want %q", got, want)
	}
	if got := (Config{TRAPIKey: "  " + key + "\n"}).CloudKeyFingerprint(); got != want {
		t.Fatalf("trimmed CloudKeyFingerprint() = %q, want %q", got, want)
	}
	if other := (Config{TRAPIKey: "tr_other_key"}).CloudKeyFingerprint(); other == want {
		t.Fatalf("different keys produced identical fingerprint %q", other)
	}
}

func TestStateFileRefusesReservedLauncherNames(t *testing.T) {
	dir := t.TempDir()
	t.Chdir(dir)
	for _, bad := range []struct {
		name, path, want string
	}{
		{"claude.log bare", "allrouter-claude.log", "allrouter-claude.log"},
		{"claude.log nested", filepath.Join(dir, "allrouter", "allrouter-claude.log"), "allrouter-claude.log"},
		{"codex.log relative", "./allrouter-codex.log", "allrouter-codex.log"},
		{"last-models.json", filepath.Join(dir, "allrouter-last-models.json"), "allrouter-last-models.json"},
		{"uppercase case-insensitive", filepath.Join(dir, "ALLROUTER-CLAUDE.LOG"), "allrouter-claude.log"},
		{"mixed case last-models", filepath.Join(dir, "AllRouter-Last-Models.JSON"), "allrouter-last-models.json"},
	} {
		t.Run("flag/"+bad.name, func(t *testing.T) {
			_, err := Parse([]string{"-state-file", bad.path}, envLookup(nil), &bytes.Buffer{})
			if err == nil || !strings.Contains(err.Error(), bad.want) {
				t.Fatalf("Parse(-state-file %q) err = %v, want error naming %q", bad.path, err, bad.want)
			}
		})
		t.Run("config file/"+bad.name, func(t *testing.T) {
			_, err := Parse([]string{"-config-file", bad.path}, envLookup(nil), &bytes.Buffer{})
			if err == nil || !strings.Contains(err.Error(), "-config-file cannot be named "+bad.want) {
				t.Fatalf("Parse(-config-file %q) err = %v, want error naming %q", bad.path, err, bad.want)
			}
		})
		t.Run("env/"+bad.name, func(t *testing.T) {
			_, err := Parse(nil, envLookup(map[string]string{envStateFile: bad.path}), &bytes.Buffer{})
			if err == nil || !strings.Contains(err.Error(), bad.want) {
				t.Fatalf("Parse(env %q) err = %v, want error naming %q", bad.path, err, bad.want)
			}
		})
	}

	checkAllowed := func(names ...string) {
		t.Helper()
		for _, name := range append(names, "state.json", "claude.log", "codex.log", "last-models.json") {
			if _, err := Parse([]string{"-state-file", filepath.Join(dir, name)}, envLookup(nil), &bytes.Buffer{}); err != nil {
				t.Errorf("Parse(-state-file %q) unexpected error = %v", name, err)
			}
		}
		if _, err := Parse([]string{"-state-file", ""}, envLookup(nil), &bytes.Buffer{}); err != nil {
			t.Errorf("Parse(-state-file \"\") unexpected error = %v", err)
		}
	}
	checkAllowed("allrouter-claude.log/state.json", "burstyrouter-claude.log")
	brand.Use(brand.BurstyRouter)
	t.Cleanup(func() { brand.Use(brand.AllRouter) })
	checkAllowed("burstyrouter-claude.log/state.json", "allrouter-claude.log")
	if _, err := Parse(nil, envLookup(map[string]string{"BURSTY_STATE_FILE": "/tmp/burstyrouter-codex.log"}), &bytes.Buffer{}); err == nil || !strings.Contains(err.Error(), "burstyrouter-codex.log") {
		t.Fatalf("BURSTY_STATE_FILE=/tmp/burstyrouter-codex.log err = %v, want refusal", err)
	}
}

func TestDashboardSettingsFileOnWindows(t *testing.T) {
	t.Parallel()

	home := t.TempDir()
	for _, env := range []map[string]string{
		{"USERPROFILE": home},
		{"USERPROFILE": "/elsewhere", "HOME": home},
	} {
		got := defaultConfigFile(func(name string) (string, bool) { v, ok := env[name]; return v, ok })
		if want := filepath.Join(home, ".config", "allrouter", "config.json"); got != want {
			t.Errorf("with %v: %q, want %q", env, got, want)
		}
	}
}
