package responses

import (
	"encoding/json"
	"strings"
)

// NeedsChat reports whether a request must be translated to chat completions
// even for a local server that has the Responses API, because such servers accept
// a part of it and then ignore it.
func NeedsChat(body []byte) bool {
	var req struct {
		Tools []struct {
			Type string `json:"type"`
		} `json:"tools"`
	}
	if json.Unmarshal(body, &req) != nil {
		return false
	}
	for _, tool := range req.Tools {
		switch tool.Type {
		case "custom", "local_shell":
			return true
		}
	}
	return false
}

// NativeStateCheck reports whether a request names previous_response_id,
// conversation, or prompt and, if so, returns a check that a native answer
// (either a JSON response body or a response.created event payload) echoes it
// back. Servers like Ollama accept these fields with 200 and silently ignore
// the server-side state.
func NativeStateCheck(reqBody []byte) func([]byte) error {
	var req struct {
		PreviousResponseID any `json:"previous_response_id"`
		Conversation       any `json:"conversation"`
		Prompt             any `json:"prompt"`
	}
	if decodeUseNumber(reqBody, &req) != nil {
		return nil
	}
	type stateRef struct {
		field string
		val   any
	}
	var want []stateRef
	for _, r := range [3]stateRef{{"previous_response_id", req.PreviousResponseID}, {"conversation", req.Conversation}, {"prompt", req.Prompt}} {
		if nonEmptyRef(r.val) {
			want = append(want, r)
		}
	}
	if len(want) == 0 {
		return nil
	}
	return func(respJSON []byte) error {
		var obj map[string]any
		if len(respJSON) == 0 || decodeUseNumber(respJSON, &obj) != nil || obj == nil {
			return unsupportedStateRefError(want[0].field)
		}
		if inner, ok := obj["response"].(map[string]any); ok {
			obj = inner
		}
		for _, r := range want {
			if !stateRefMatches(r.val, obj[r.field]) {
				return unsupportedStateRefError(r.field)
			}
		}
		return nil
	}
}

func stateRefMatches(reqVal, respVal any) bool {
	if !nonEmptyRef(respVal) {
		return false
	}
	reqID, respID := stateRefID(reqVal), stateRefID(respVal)
	return reqID == "" || respID == "" || reqID == respID
}

func stateRefID(v any) string {
	if s, ok := v.(string); ok {
		return strings.TrimSpace(s)
	}
	if m, ok := v.(map[string]any); ok {
		return strings.TrimSpace(stringVal(m["id"]))
	}
	return ""
}
