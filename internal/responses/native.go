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

// NativeStateCheck reports whether a request names previous_response_id or
// conversation and, if so, returns a check that a native answer (either a JSON
// response body or a response.created event payload) echoes it back. Servers
// like Ollama accept these fields with 200 and silently ignore the history.
func NativeStateCheck(reqBody []byte) func([]byte) error {
	var req struct {
		PreviousResponseID any `json:"previous_response_id"`
		Conversation       any `json:"conversation"`
	}
	if decodeUseNumber(reqBody, &req) != nil {
		return nil
	}
	hasPrev := nonEmptyRef(req.PreviousResponseID)
	hasConv := nonEmptyRef(req.Conversation)
	if !hasPrev && !hasConv {
		return nil
	}
	firstField := "previous_response_id"
	if !hasPrev {
		firstField = "conversation"
	}
	return func(respJSON []byte) error {
		if len(respJSON) == 0 {
			return unsupportedStateRefError(firstField)
		}
		var obj map[string]any
		if decodeUseNumber(respJSON, &obj) != nil || obj == nil {
			return unsupportedStateRefError(firstField)
		}
		if inner, ok := obj["response"].(map[string]any); ok {
			obj = inner
		}
		if hasPrev && !stateRefMatches(req.PreviousResponseID, obj["previous_response_id"]) {
			return unsupportedStateRefError("previous_response_id")
		}
		if hasConv && !stateRefMatches(req.Conversation, obj["conversation"]) {
			return unsupportedStateRefError("conversation")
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
