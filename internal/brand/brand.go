// Package brand holds the product identity of the running binary.
//
// AllRouter and BurstyRouter are the same program under two names. Everything
// a user can see or script against (environment variables, response headers,
// metrics, state files) is derived from the active Brand, so an existing
// BurstyRouter setup keeps working while both products share one codebase.
package brand

import (
	"net/http"
	"strings"
)

// Brand is one product identity.
type Brand struct {
	// Name is the display name, for example "AllRouter".
	Name string
	// Slug is the command name and log prefix, for example "allrouter".
	Slug string
	// EnvPrefix starts every product environment variable.
	EnvPrefix string
	// HeaderPrefix starts every response header the proxy adds.
	HeaderPrefix string
	// MetricPrefix starts every Prometheus metric name.
	MetricPrefix string
	// BodyKey names the routing block added to JSON responses.
	BodyKey string
	// DataDir is the directory name below the XDG state and config homes.
	DataDir string
	// Repo is the public source repository.
	Repo string
}

// AllRouter is the default identity.
var AllRouter = Brand{
	Name:         "AllRouter",
	Slug:         "allrouter",
	EnvPrefix:    "ALLROUTER_",
	HeaderPrefix: "X-AllRouter-",
	MetricPrefix: "allrouter_",
	BodyKey:      "allrouter",
	DataDir:      "allrouter",
	Repo:         "https://github.com/Lore-Hex/AllRouter",
}

// BurstyRouter keeps the names that existing BurstyRouter installs rely on.
var BurstyRouter = Brand{
	Name:         "BurstyRouter",
	Slug:         "burstyrouter",
	EnvPrefix:    "BURSTY_",
	HeaderPrefix: "X-Bursty-",
	MetricPrefix: "bursty_",
	BodyKey:      "bursty",
	DataDir:      "bursty",
	Repo:         "https://github.com/Lore-Hex/BurstyRouter",
}

var active = AllRouter

// Use selects the identity for this process. Call it once, before parsing
// configuration or starting a server.
func Use(b Brand) { active = b }

// Active returns the identity in use.
func Active() Brand { return active }

// Env translates an "ALLROUTER_" variable name to the active product's name.
// Names every product shares, such as TRUSTEDROUTER_API_KEY, are unchanged.
func Env(name string) string {
	if suffix, ok := strings.CutPrefix(name, AllRouter.EnvPrefix); ok {
		return active.EnvPrefix + suffix
	}
	return name
}

// Header returns a response header name such as "X-AllRouter-Route".
func Header(name string) string { return active.HeaderPrefix + name }

// AnsweredByProxy reports whether a response came from AllRouter or
// BurstyRouter, which may send what they get to the cloud, not from a model server.
func AnsweredByProxy(header http.Header) bool {
	for _, product := range []Brand{AllRouter, BurstyRouter} {
		if header.Get(product.HeaderPrefix+"Proxy") != "" || header.Get(product.HeaderPrefix+"Route") != "" {
			return true
		}
	}
	return false
}

// Metric returns a metric name such as "allrouter_requests_total".
func Metric(name string) string { return active.MetricPrefix + name }

// Text rewrites a page written for AllRouter in the active product's names.
func Text(page string) string {
	return strings.NewReplacer(
		AllRouter.HeaderPrefix, active.HeaderPrefix,
		AllRouter.EnvPrefix, active.EnvPrefix,
		AllRouter.Name, active.Name,
		AllRouter.Slug, active.Slug,
	).Replace(page)
}
