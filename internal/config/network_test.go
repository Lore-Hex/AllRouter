package config

import (
	"bytes"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/Lore-Hex/AllRouter/internal/brand"
)

func TestListeningBeyondThisComputerNeedsAToken(t *testing.T) {
	for listen, private := range map[string]bool{
		"127.0.0.1:8383": true, "localhost:1": true, "[::1]:1": true,
		":8383": false, "0.0.0.0:1": false, "[::]:1": false, "192.168.1.4:1": false, "example.com:1": false,
	} {
		_, err := Parse([]string{"-listen", listen}, envLookup(nil), &bytes.Buffer{})
		if private != (err == nil) {
			t.Errorf("-listen %s without a token: err = %v", listen, err)
		}
		for _, extra := range []string{"-token=secret", "-insecure-no-auth"} {
			if _, err := Parse([]string{"-listen", listen, extra}, envLookup(nil), &bytes.Buffer{}); err != nil {
				t.Errorf("-listen %s %s: %v", listen, extra, err)
			}
		}
	}
	cfg, err := Parse(nil, envLookup(nil), &bytes.Buffer{})
	if err != nil || cfg.Listen != DefaultListen {
		t.Fatalf("default listen = %q, %v", cfg.Listen, err)
	}
}

func TestSeveralLocalServers(t *testing.T) {
	env := envLookup(map[string]string{envLocalURL: "http://env"})
	cfg, err := Parse([]string{"-local-url", "http://a, http://b", "-local-url", "http://c", "-local-url", "http://a"}, env, &bytes.Buffer{})
	if err != nil {
		t.Fatal(err)
	}
	if got, want := cfg.LocalURLs(), []string{"http://a", "http://b", "http://c"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("LocalURLs() = %v, want %v", got, want)
	}
	if cfg, _ = Parse(nil, env, &bytes.Buffer{}); !reflect.DeepEqual(cfg.LocalURLs(), []string{"http://env"}) {
		t.Fatalf("env LocalURLs() = %v", cfg.LocalURLs())
	}
}

func TestBurstyRouterKeepsItsOwnNames(t *testing.T) {
	brand.Use(brand.BurstyRouter)
	t.Cleanup(func() { brand.Use(brand.AllRouter) })
	var usage bytes.Buffer
	cfg, err := Parse(nil, func(name string) (string, bool) {
		value, ok := map[string]string{
			"BURSTY_LOCAL_URL": "http://bursty", "ALLROUTER_LOCAL_URL": "http://other",
			"TRUSTEDROUTER_API_KEY": "key", "HOME": "/home/me",
		}[name]
		return value, ok
	}, &usage)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.LocalURL != "http://bursty" || cfg.TRAPIKey != "key" || filepath.ToSlash(cfg.StateFile) != "/home/me/.bursty/state.json" {
		t.Fatalf("cfg = %q %q %q", cfg.LocalURL, cfg.TRAPIKey, cfg.StateFile)
	}
	_, _ = Parse([]string{"-h"}, envLookup(nil), &usage)
	if out := usage.String(); !strings.Contains(out, "BURSTY_TOKEN") || strings.Contains(out, "ALLROUTER") {
		t.Fatalf("usage:\n%s", out)
	}
}

func TestUsageNeverPrintsSecrets(t *testing.T) {
	var usage bytes.Buffer
	_, _ = Parse([]string{"-h"}, envLookup(map[string]string{
		envTRAPIKey: "sk-secret-1",
		envToken:    "sk-secret-2",
		envLocalURL: "http://me:secret@host/v1,http://u2:pw2@host2:11434/v1",
	}), &usage)
	out := usage.String()
	for _, secret := range []string{"sk-secret", "me:secret", "secret", "u2:pw2", "pw2"} {
		if strings.Contains(out, secret) {
			t.Fatalf("usage prints %q:\n%s", secret, out)
		}
	}
	if !strings.Contains(out, "http://host/v1,http://host2:11434/v1") {
		t.Fatalf("usage missing redacted local URLs:\n%s", out)
	}
}

func TestDisplayURLStripsUserAndPassword(t *testing.T) {
	t.Parallel()
	cases := map[string]string{
		"http://me:secret@host/v1":     "http://host/v1",
		"http://me:secret/x@host":      "http://host",
		"http://me:secret?x@host:bad":  "http://host:bad",
		"me:secret#x@host":             "host",
		"http:///secret@host:11434":    "http://host:11434",
		"http://secret@host/@team/v1":  "http://host/@team/v1",
		"https:/secret@host/v1":        "host/v1",
		"https//secret@host/v1":        "host/v1",
		"htps:/secret@host/v1":         "host/v1",
		"http://http:/secret@host/v1":  "http://host/v1",
		"host:8000/@team/v1":           "host:8000/@team/v1",
		"http://host:8000/@team/v1":    "http://host:8000/@team/v1",
		"http:///me:secret@host:11434": "http://host:11434",
		"//me:secret@host":             "host",
		"me:secret://x@host":           "host",
		"http://me@host:11434/v1":      "http://host:11434/v1",
		"https://:secret@host/v1":      "https://host/v1",
		"http://host:11434/v1":         "http://host:11434/v1",
		"me:secret@127.0.0.1:11434":    "127.0.0.1:11434",
		"http://me:sec%zz@host/v1":     "http://host/v1",
		"http://me:p@ss@host:11434/v1": "http://host:11434/v1",
		"http://host/v1/user@example":  "http://host/v1/user@example",
		"":                             "",
	}
	for in, want := range cases {
		if got := DisplayURL(in); got != want {
			t.Errorf("DisplayURL(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestCleanCloudURLsLeavesOutUserAndPassword(t *testing.T) {
	t.Parallel()

	for in, want := range map[string]string{
		"":                               "", // the default
		"https://host/v1":                "https://host/v1",
		" https://me:samplepw@host/v1 ":  "https://host/v1",
		"http://samplepw@host:8000/@a/b": "http://host:8000/@a/b",
		"HTTPS://host:65535/v1":          "https://host:65535/v1",
	} {
		cfg := Config{TRBaseURL: in, TRCatalogURL: in}
		if err := cfg.CleanCloudURLs(); err != nil || cfg.TRBaseURL != want || cfg.TRCatalogURL != want {
			t.Errorf("%q: %q and %q, %v, want %q", in, cfg.TRBaseURL, cfg.TRCatalogURL, err, want)
		}
	}
	for _, bad := range []string{" ", "https:/samplepw@host/v1", "https//samplepw@host", "samplepw@host/v1", "host/v1", "https://me:samplepw/x@host", "https://me:samplepw%zz@host", "htps://samplepw@host/v1", "https://samplepw@:8000/v1", "https://samplepw@host:0/v1", "https://samplepw@host/v1?key=samplepw", "https://samplepw@host/v1?", "https://samplepw@host/v1#x", "https://samplepw@host:65536/v1", "https://samplepw@host:99999999999999999999/v1"} {
		for flag, cfg := range map[string]Config{"-tr-base-url: ": {TRBaseURL: bad}, "-tr-catalog-url: ": {TRCatalogURL: bad}} {
			if err := cfg.CleanCloudURLs(); err == nil || !strings.HasPrefix(err.Error(), flag) || strings.Contains(err.Error(), "samplepw") {
				t.Errorf("%s%q: err = %v, want one that names the setting and not the password", flag, bad, err)
			}
		}
	}
}

func TestBurstyRouterSettingErrorsUseBrandEnvNames(t *testing.T) {
	brand.Use(brand.BurstyRouter)
	t.Cleanup(func() { brand.Use(brand.AllRouter) })

	badEnv := []struct {
		key   string
		value string
	}{
		{"BURSTY_LOCAL_MAX_CONCURRENCY", "not-an-int"},
		{"BURSTY_LOCAL_QUEUE_WAIT", "not-a-dur"},
		{"BURSTY_LOCAL_SLOW_AFTER", "not-a-dur"},
		{"BURSTY_SSE_BATCH_WINDOW", "not-a-dur"},
		{"BURSTY_SSE_BATCH_MAX_BYTES", "not-an-int"},
		{"BURSTY_BURST_ON_ERROR", "not-a-bool"},
		{"BURSTY_PRESET", "mystery"},
		{"BURSTY_BACKUP_MODELS", "local/bad"},
		{"BURSTY_ALIASES", "missing-equals"},
		{"BURSTY_CLOUD", "maybe"},
		{"BURSTY_MAX_CLOUD_SPEND", "-1"},
	}
	for _, tc := range badEnv {
		_, err := Parse(nil, envLookup(map[string]string{tc.key: tc.value}), &bytes.Buffer{})
		if err == nil {
			t.Fatalf("%s=%q: expected error", tc.key, tc.value)
		}
		if !strings.Contains(err.Error(), tc.key) || strings.Contains(err.Error(), "ALLROUTER_") {
			t.Fatalf("%s=%q: err = %q, want %q and no ALLROUTER_", tc.key, tc.value, err.Error(), tc.key)
		}
	}
}
