package anthropic

import "encoding/json"

// NeedsChat reports whether a request must be translated to chat completions
// even for a local server that has the Messages API, because such servers accept
// a part of it and then ignore it.
func NeedsChat(raw []byte) bool {
	var req struct {
		OutputConfig *anthropicOutputConfig `json:"output_config"`
	}
	if json.Unmarshal(raw, &req) != nil {
		return false
	}
	return translateResponseFormat(req.OutputConfig) != nil
}
