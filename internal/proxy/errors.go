package proxy

import (
	"encoding/json"
	"net/http"

	"github.com/Lore-Hex/AllRouter/internal/policy"
)

// errorWriter renders one proxy error in the shape the caller's API expects.
type errorWriter func(w http.ResponseWriter, route policy.Route, reason policy.Reason, status int, code, message, typ string)

// errorsFor picks the error shape for an endpoint. Anthropic clients cannot
// read OpenAI errors, so /v1/messages must never answer with one.
func errorsFor(endpoint endpointFamily) errorWriter {
	if endpoint == endpointMessages {
		return writeAnthropicProxyError
	}
	return writeRoutedError
}

func writeAnthropicProxyError(w http.ResponseWriter, route policy.Route, reason policy.Reason, status int, _, message, _ string) {
	writeAnthropicRoutedError(w, route, reason, status, message, anthropicErrorType(status))
}

// anthropicErrorType maps an HTTP status to Anthropic's documented error types.
func anthropicErrorType(status int) string {
	switch {
	case status == http.StatusBadRequest, status == http.StatusNotImplemented:
		return "invalid_request_error"
	case status == http.StatusUnauthorized:
		return "authentication_error"
	case status == http.StatusPaymentRequired:
		return "billing_error"
	case status == http.StatusForbidden:
		return "permission_error"
	case status == http.StatusNotFound:
		return "not_found_error"
	case status == http.StatusRequestEntityTooLarge:
		return "request_too_large"
	case status == http.StatusTooManyRequests:
		return "rate_limit_error"
	case status == http.StatusGatewayTimeout:
		return "timeout_error"
	case status == http.StatusServiceUnavailable, status == 529:
		return "overloaded_error"
	case status >= 400 && status < 500:
		return "invalid_request_error"
	default:
		return "api_error"
	}
}

// anthropicErrorBody rewrites an OpenAI-shaped upstream error so Anthropic
// clients can read it. Bodies already in Anthropic's shape are left alone.
func anthropicErrorBody(status int, body []byte) []byte {
	var payload struct {
		Type  string          `json:"type"`
		Error json.RawMessage `json:"error"`
	}
	if err := json.Unmarshal(body, &payload); err != nil || payload.Type == "error" {
		return body
	}
	message, ok := jsonErrorMessage(body)
	if !ok && json.Unmarshal(payload.Error, &message) != nil {
		message = http.StatusText(status)
	}
	rewritten, err := json.Marshal(map[string]any{
		"type":  "error",
		"error": map[string]any{"type": anthropicErrorType(status), "message": message},
	})
	if err != nil {
		return body
	}
	return rewritten
}

func openAIErrorBody(status int, message string) []byte {
	body, _ := json.Marshal(map[string]any{
		"error": map[string]any{"message": message, "type": anthropicErrorType(status), "code": nil},
	})
	return body
}
