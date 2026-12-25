package config

import (
	"flag"
	"fmt"
	"io"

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

func printUsage(w io.Writer, fs *flag.FlagSet) {
	fmt.Fprintf(w, "Usage: %s [flags]\n", brand.Active().Slug)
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
				notes += "default " + f.DefValue
			}
			if notes != "" {
				fmt.Fprintf(w, "      (%s)\n", notes)
			}
		}
	}
}
