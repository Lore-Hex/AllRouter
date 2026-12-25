package config

import (
	"bytes"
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
	if cfg.LocalURL != "http://bursty" || cfg.TRAPIKey != "key" || cfg.StateFile != "/home/me/.bursty/state.json" {
		t.Fatalf("cfg = %q %q %q", cfg.LocalURL, cfg.TRAPIKey, cfg.StateFile)
	}
	_, _ = Parse([]string{"-h"}, envLookup(nil), &usage)
	if out := usage.String(); !strings.Contains(out, "BURSTY_TOKEN") || strings.Contains(out, "ALLROUTER") {
		t.Fatalf("usage:\n%s", out)
	}
}

func TestUsageNeverPrintsSecrets(t *testing.T) {
	var usage bytes.Buffer
	_, _ = Parse([]string{"-h"}, envLookup(map[string]string{envTRAPIKey: "sk-secret-1", envToken: "sk-secret-2"}), &usage)
	if strings.Contains(usage.String(), "sk-secret") {
		t.Fatalf("usage prints a secret:\n%s", usage.String())
	}
}
