package proxy

import (
	"encoding/json"
	"net/http"
	"strings"

	"github.com/Lore-Hex/AllRouter/internal/policy"
)

// errorWriter renders one proxy error in the shape the caller's API expects.
type errorWriter func(w http.ResponseWriter, route policy.Route, reason policy.Reason, status int, code, message, typ string)

// errorsFor picks the error shape for an endpoint. Anthropic clients cannot
// read OpenAI errors, so /v1/messages must never answer with one.
func errorsFor(endpoint endpointFamily) errorWriter {
	if endpoint == endpointMessages || endpoint == endpointCountTokens {
		return writeAnthropicProxyError
	}
	return writeRoutedError
}

// errorsForPath picks the error shape by URL path before auth checks run, so a
// refused token on /v1/messages still answers in Anthropic's error shape.
func errorsForPath(path string) errorWriter {
	if path == messagesPath || strings.HasPrefix(path, messagesPath+"/") {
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

// anthropicErrorBody rewrites an OpenAI-shaped or plain-text upstream error so
// Anthropic clients can read it. Bodies already in Anthropic's shape are left
// alone.
func anthropicErrorBody(status int, body []byte) []byte {
	if isValidAnthropicError(body) {
		return body
	}
	rewritten, err := json.Marshal(map[string]any{
		"type":  "error",
		"error": map[string]any{"type": anthropicErrorType(status), "message": extractUpstreamErrorMessage(body, status)},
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
