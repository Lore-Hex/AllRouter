package config

import (
	"flag"
	"fmt"
	"io"
	"strings"

	"github.com/Lore-Hex/AllRouter/internal/brand"
)

// flagGroups orders -help by what people look for first.
var flagGroups = []struct {
	title string
	flags []struct{ name, env string }
}{
	{"Local models", []struct{ name, env string }{
		{"local-url", envLocalURL},
		{"alias", envAliases},
		{"local-max-concurrency", envLocalMaxConcurrency},
		{"local-queue-wait", envLocalQueueWait},
		{"local-slow-after", envLocalSlowAfter},
		{"no-autodetect", ""},
	}},
	{"Cloud", []struct{ name, env string }{
		{"tr-api-key", envTRAPIKey},
		{"cloud", envCloud},
		{"verify-cloud", envVerifyCloud},
		{"cloud-image", envCloudImage},
		{"max-cloud-spend", envMaxCloudSpend},
		{"burst-on-error", envBurstOnError},
		{"burst-fallback-model", envBurstFallbackModel},
		{"preset", envPreset},
		{"backup-model", envBackupModels},
		{"tr-base-url", envTRBaseURL},
		{"tr-catalog-url", envTRCatalogURL},
	}},
	{"Server", []struct{ name, env string }{
		{"listen", envListen},
		{"token", envToken},
		{"insecure-no-auth", ""},
		{"savings-reference", envSavingsReference},
		{"state-file", envStateFile},
		{"config-file", envConfigFile},
		{"sse-batch-window", envSSEBatchWindow},
		{"sse-batch-max-bytes", envSSEBatchMaxBytes},
		{"version", ""},
	}},
}

func printUsage(w io.Writer, fs *flag.FlagSet, opts ParseOptions) {
	slug := brand.Active().Slug
	if opts.UsageLine != "" {
		fmt.Fprintf(w, "Usage: %s\n", opts.UsageLine)
	} else {
		fmt.Fprintf(w, "Usage: %s [flags]\n", slug)
		fmt.Fprintf(w, "       %s claude [flags] [-- args...]\n", slug)
		fmt.Fprintf(w, "       %s codex  [flags] [-- args...]\n", slug)
		fmt.Fprintf(w, "       %s doctor [flags]\n", slug)
	}
	known := map[string]bool{}
	for _, group := range flagGroups {
		for _, item := range group.flags {
			known[item.name] = true
		}
	}
	var extras []*flag.Flag
	fs.VisitAll(func(f *flag.Flag) {
		if !known[f.Name] {
			extras = append(extras, f)
		}
	})
	if len(extras) > 0 {
		fmt.Fprintf(w, "\nCommand:\n")
		for _, f := range extras {
			fmt.Fprintf(w, "  -%s\n      %s\n", f.Name, f.Usage)
		}
	}
	for _, group := range flagGroups {
		fmt.Fprintf(w, "\n%s:\n", group.title)
		for _, item := range group.flags {
			f := fs.Lookup(item.name)
			if f == nil {
				continue
			}
			fmt.Fprintf(w, "  -%s\n      %s\n", f.Name, f.Usage)
			var notes string
			if item.env != "" {
				notes = "env " + brand.Env(item.env)
			}
			// A key taken from the environment is this flag's default; never print it.
			if f.DefValue != "" && item.name != "tr-api-key" && item.name != "token" {
				if notes != "" {
					notes += ", "
				}
				notes += "default " + displayDefault(item.name, f.DefValue)
			}
			if notes != "" {
				fmt.Fprintf(w, "      (%s)\n", notes)
			}
		}
	}
}

func displayDefault(name, value string) string {
	switch name {
	case "local-url":
		parts := strings.Split(value, ",")
		for i, part := range parts {
			if trimmed := strings.TrimSpace(part); trimmed != "" {
				parts[i] = DisplayURL(trimmed)
			}
		}
		return strings.Join(parts, ",")
	case "tr-base-url", "tr-catalog-url":
		return DisplayURL(value)
	default:
		return value
	}
}
