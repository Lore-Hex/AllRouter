package proxy

import (
	"log"

	"github.com/Lore-Hex/AllRouter/internal/brand"
)

// logf writes one operational line, prefixed with the product name.
func logf(format string, args ...any) {
	log.Printf(brand.Active().Slug+" "+format, args...)
}
