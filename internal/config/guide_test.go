package config

import (
	"bytes"
	"flag"
	"os"
	"strings"
	"testing"
)

// The guide's settings table must match the program.
func TestGuideListsEverySetting(t *testing.T) {
	guide, err := os.ReadFile("../../docs/GUIDE.md")
	if err != nil {
		t.Fatal(err)
	}
	var usage bytes.Buffer
	if _, err := Parse([]string{"-h"}, envLookup(nil), &usage); err != flag.ErrHelp {
		t.Fatalf("Parse(-h) error = %v", err)
	}
	documented := map[string]bool{}
	for _, group := range flagGroups {
		for _, item := range group.flags {
			documented["-"+item.name] = true
			env := "none"
			if item.env != "" {
				env = "`" + item.env + "`"
			}
			row := "| `-" + item.name + "` | " + env + " |"
			if !strings.Contains(string(guide), row) {
				t.Errorf("docs/GUIDE.md has no row starting %s", row)
			}
			if !strings.Contains(usage.String(), "  -"+item.name+"\n") {
				t.Errorf("-help does not show -%s", item.name)
			}
		}
	}
	for _, line := range strings.Split(string(guide), "\n") {
		if name, _, ok := strings.Cut(strings.TrimPrefix(line, "| `"), "`"); ok && strings.HasPrefix(line, "| `-") && strings.Contains(line, "| `ALLROUTER_") && !documented[name] {
			t.Errorf("docs/GUIDE.md documents %s, which does not exist", name)
		}
	}
}
