package policy

import (
	"bytes"
	"encoding/json"
	"strings"
)

// NormalizeCloudProvider edits the top-level "provider" field of a cloud
// request body in place so TrustedRouter accepts it, leaving all other bytes
// untouched. A body that needs no change is returned as raw itself.
func NormalizeCloudProvider(raw []byte) ([]byte, error) {
	scan, err := scanTopLevelObject(raw)
	if err != nil {
		return nil, err
	}
	var provider *objectMember
	for i := range scan.members {
		if scan.members[i].key == "provider" {
			provider = &scan.members[i]
			break
		}
	}
	if provider == nil {
		return raw, nil
	}

	val := raw[provider.valueStart:provider.valueEnd]
	switch val[0] {
	case '"':
		var name string
		if err := json.Unmarshal(val, &name); err != nil {
			return nil, err
		}
		name = strings.TrimSpace(name)
		if name == "" || isAllRouterProvider(name) {
			return removeObjectMember(raw, *provider), nil
		}
		encoded, err := marshalNoEscape(struct {
			Only []string `json:"only"`
		}{Only: []string{name}})
		if err != nil {
			return nil, err
		}
		return replaceSpan(raw, provider.valueStart, provider.valueEnd, encoded), nil

	case '{':
		updated, changed, empty, err := stripOwnProviders(val)
		if err != nil {
			return nil, err
		}
		if !changed {
			return raw, nil
		}
		if empty {
			return removeObjectMember(raw, *provider), nil
		}
		return replaceSpan(raw, provider.valueStart, provider.valueEnd, updated), nil

	default:
		return raw, nil
	}
}

func stripOwnProviders(raw []byte) ([]byte, bool, bool, error) {
	cur := raw
	changed := false
	for {
		scan, err := scanObject(cur, false)
		if err != nil {
			return nil, false, false, err
		}
		edited := false
		for _, m := range scan.members {
			if !strings.EqualFold(m.key, "only") && !strings.EqualFold(m.key, "order") {
				continue
			}
			val := cur[m.valueStart:m.valueEnd]
			if val[0] != '[' && val[0] != '"' {
				continue
			}
			var list stringList
			if err := json.Unmarshal(val, &list); err != nil {
				return nil, false, false, err
			}
			kept := make([]string, 0, len(list))
			removed := false
			for _, entry := range list {
				if isAllRouterProvider(entry) {
					removed = true
					continue
				}
				kept = append(kept, entry)
			}
			if !removed {
				continue
			}
			if len(kept) == 0 {
				cur = removeObjectMember(cur, m)
			} else {
				encoded, err := marshalNoEscape(kept)
				if err != nil {
					return nil, false, false, err
				}
				cur = replaceSpan(cur, m.valueStart, m.valueEnd, encoded)
			}
			changed = true
			edited = true
			break
		}
		if !edited {
			return cur, changed, len(scan.members) == 0, nil
		}
	}
}

func isAllRouterProvider(name string) bool {
	s := strings.TrimSpace(name)
	return strings.EqualFold(s, "trustedrouter") || strings.EqualFold(s, "local")
}

func marshalNoEscape(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return bytes.TrimSuffix(buf.Bytes(), []byte("\n")), nil
}
