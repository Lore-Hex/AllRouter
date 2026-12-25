// Command allrouter serves local and cloud models from one endpoint.
package main

import "github.com/Lore-Hex/AllRouter/app"

// version is set at release time with -ldflags "-X main.version=...".
var version string

func main() { app.Main(app.AllRouter, version) }
