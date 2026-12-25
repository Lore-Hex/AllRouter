package policy

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
)

// Route is the selected upstream route.
type Route string

const (
	RouteLocal         Route = "local"
	RouteTrustedRouter Route = "trustedrouter"
)

// Reason explains why a route was selected.
type Reason string

const (
	ReasonForced     Reason = "forced"
	ReasonPolicy     Reason = "policy"
	ReasonBurstFull  Reason = "burst-full"
	ReasonBurstError Reason = "burst-error"
	ReasonBurstSlow  Reason = "burst-slow"
	// ReasonBurstContext: the prompt does not fit the local model.
	ReasonBurstContext Reason = "burst-context"
)

// ProviderDirective is the minimal provider routing shape AllRouter needs.
type ProviderDirective struct {
	Only  stringList `json:"only"`
	Order stringList `json:"order"`
}

// UnmarshalJSON tolerates a bare-string provider (e.g. "provider":"local") by
// treating it as a single-entry restriction, so those requests route instead
// of failing to decode. Objects decode normally.
func (p *ProviderDirective) UnmarshalJSON(data []byte) error {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil
	}
	if trimmed[0] == '"' {
		var single string
		if err := json.Unmarshal(trimmed, &single); err != nil {
			return err
		}
		if value := strings.TrimSpace(single); value != "" {
			p.Only = stringList{value}
		}
		return nil
	}
	type alias ProviderDirective
	var tmp alias
	if err := json.Unmarshal(trimmed, &tmp); err != nil {
		return err
	}
	*p = ProviderDirective(tmp)
	return nil
}

// stringList decodes from either a JSON array of strings or a single
// comma-separated string (OpenRouter's comma form), mirroring the enclave's
// lenient provider-list handling so both shapes route the same way.
type stringList []string

func (s *stringList) UnmarshalJSON(data []byte) error {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		*s = nil
		return nil
	}
	if trimmed[0] == '[' {
		var arr []string
		if err := json.Unmarshal(trimmed, &arr); err != nil {
			return err
		}
		*s = arr
		return nil
	}
	var single string
	if err := json.Unmarshal(trimmed, &single); err != nil {
		return err
	}
	parts := strings.Split(single, ",")
	out := make([]string, 0, len(parts))
	for _, part := range parts {
		if value := strings.TrimSpace(part); value != "" {
			out = append(out, value)
		}
	}
	*s = out
	return nil
}

// localEntry reports whether a provider entry names the local upstream,
// tolerant of case and surrounding whitespace.
func localEntry(value string) bool {
	return strings.EqualFold(strings.TrimSpace(value), "local")
}

// localModelTarget reports whether a model id is pinned to local via the
// "local/" prefix (case-insensitive, whitespace-tolerant) and returns the
// downstream model name with the prefix stripped. The suffix case is preserved
// because local model ids are case-sensitive.
func localModelTarget(model string) (string, bool) {
	trimmed := strings.TrimSpace(model)
	const prefix = "local/"
	if len(trimmed) < len(prefix) || !strings.EqualFold(trimmed[:len(prefix)], prefix) {
		return "", false
	}
	return trimmed[len(prefix):], true
}

// RequestView is a minimal decoded view of a chat request. Raw forwarding
// paths keep the original request bytes and do not re-encode this structure.
type RequestView struct {
	Model    string             `json:"model"`
	Stream   bool               `json:"stream"`
	Provider *ProviderDirective `json:"provider"`
}

// Options controls policy-only request rewriting and burst eligibility.
type Options struct {
	Aliases            map[string]string
	BurstFallbackModel string
	// CloudHasModel reports whether the cloud lists a model. A name with a
	// slash may as well be local, such as vLLM's "Qwen/Qwen3-8B". Nil means the
	// list is not known.
	CloudHasModel func(model string) bool
}

// Decision is a policy decision plus the body bytes to forward.
type Decision struct {
	Route     Route
	Reason    Reason
	LocalBody []byte
	TRBody    []byte
	View      RequestView
	// LocalModel is the model id the local server receives.
	LocalModel string
	// TRModel is the model id the cloud server receives.
	TRModel              string
	AliasKey             string
	BurstAllowed         bool
	BurstSkippedUnmapped bool
}

// ConfigError is returned when the request explicitly requires an upstream
// that is not configured. Callers should surface it as an AllRouter-origin routing
// error, not as a JSON decode failure.
type ConfigError struct {
	Route   Route
	Code    string
	Message string
	Type    string
}

func (e *ConfigError) Error() string {
	return e.Message
}

// Decide selects an upstream and applies the raw local-only body rewrites.
func Decide(raw []byte, hasLocal, hasTrustedRouter bool, options ...Options) (Decision, error) {
	view, err := DecodeRequestView(raw)
	if err != nil {
		return Decision{}, err
	}
	opts := firstOptions(options)
	aliasTarget, aliased := aliasFor(view, opts.Aliases)

	decision := Decision{TRBody: raw, TRModel: view.Model, View: view}
	if aliased {
		decision.AliasKey = view.Model
	}
	localBody := func() error {
		if decision.LocalBody != nil {
			return nil
		}
		body, err := localForwardBody(raw, view, aliasTarget)
		if err != nil {
			return err
		}
		decision.LocalBody = body
		decision.LocalModel = localModelName(view, aliasTarget)
		return nil
	}
	local := func(reason Reason) (Decision, error) {
		if err := localBody(); err != nil {
			return Decision{}, err
		}
		decision.Route = RouteLocal
		decision.Reason = reason
		if reason == ReasonPolicy && hasTrustedRouter {
			if err := applyBurstPolicy(&decision, raw, view, aliased, opts); err != nil {
				return Decision{}, err
			}
		}
		return decision, nil
	}
	trustedRouter := func(reason Reason) (Decision, error) {
		decision.Route = RouteTrustedRouter
		decision.Reason = reason
		return decision, nil
	}

	// Explicit local marks win over every other directive, so a local-only
	// request never reaches the cloud even if provider.order names one.
	if localPinned(view) {
		if !hasLocal {
			return Decision{}, &ConfigError{
				Route:   RouteLocal,
				Code:    "no_local_upstream",
				Message: "local upstream is not configured; request is pinned to local",
				Type:    "api_error",
			}
		}
		return local(ReasonForced)
	}
	if required := requiredNonLocalProviders(view.Provider); len(required) > 0 {
		if !hasTrustedRouter {
			return Decision{}, &ConfigError{
				Route:   RouteTrustedRouter,
				Code:    "no_trustedrouter_upstream",
				Message: fmt.Sprintf("TrustedRouter is not configured; request requires providers %v", required),
				Type:    "api_error",
			}
		}
		return trustedRouter(ReasonForced)
	}
	if !hasLocal {
		return trustedRouter(ReasonPolicy)
	}
	return local(ReasonPolicy)
}

// DecodeRequestView validates the top-level routing object and decodes the
// fields needed by AllRouter policy.
func DecodeRequestView(raw []byte) (RequestView, error) {
	if _, err := scanTopLevelObject(raw); err != nil {
		return RequestView{}, err
	}
	var view RequestView
	if err := json.Unmarshal(raw, &view); err != nil {
		return RequestView{}, fmt.Errorf("decode request body: %w", err)
	}
	return view, nil
}

func localModelName(view RequestView, aliasTarget string) string {
	if target, ok := localModelTarget(view.Model); ok {
		return target
	}
	if aliasTarget != "" {
		return aliasTarget
	}
	return view.Model
}

func localForwardBody(raw []byte, view RequestView, aliasTarget string) ([]byte, error) {
	body, err := RemoveTopLevelKey(raw, "provider")
	if err != nil {
		return nil, err
	}
	if target, ok := localModelTarget(view.Model); ok {
		if strings.TrimSpace(target) == "" {
			return nil, &ConfigError{
				Route:   RouteLocal,
				Code:    "invalid_local_model",
				Message: `model "local/" requires a model name after the prefix`,
				Type:    "invalid_request_error",
			}
		}
		body, err = ReplaceTopLevelString(body, "model", target)
		if err != nil {
			return nil, err
		}
	} else if aliasTarget != "" {
		body, err = ReplaceTopLevelString(body, "model", aliasTarget)
		if err != nil {
			return nil, err
		}
	}
	return body, nil
}

// PrepareChatBody applies chat-completions-only rewrites to a local request
// body: folding max_tokens aliases and asking streamed responses for usage.
// Other APIs (Messages, Responses, Embeddings) must not receive these fields.
func PrepareChatBody(raw []byte, stream bool) (body []byte, addedUsage bool, err error) {
	body, err = normalizeMaxTokens(raw)
	if err != nil || !stream {
		return body, false, err
	}
	return AskForStreamUsage(body)
}

// normalizeMaxTokens folds OpenAI's max_completion_tokens / max_output_tokens
// spellings into a top-level max_tokens for local servers that only read
// max_tokens, mirroring the enclave. An explicit non-null max_tokens always
// wins; the fold only fires when max_tokens is absent or null, and only for a
// positive-integer alias value (rejecting floats, exponents, zero, and
// overflow so a strict local server never sees a malformed max_tokens).
// normalizeMaxTokens relies on scanTopLevelObject having already rejected
// duplicate token keys, so each key appears at most once here. An explicit
// non-null max_tokens wins verbatim; otherwise the first valid positive-integer
// alias is folded in as max_tokens (its canonical form).
func normalizeMaxTokens(raw []byte) ([]byte, error) {
	value, ok, err := topLevelRawValue(raw, "max_tokens")
	if err != nil {
		return nil, err
	}
	if ok && !isJSONNull(value) {
		return raw, nil
	}
	for _, key := range []string{"max_completion_tokens", "max_output_tokens"} {
		aliasValue, present, err := topLevelRawValue(raw, key)
		if err != nil {
			return nil, err
		}
		if !present {
			continue
		}
		n, valid := positiveIntToken(aliasValue)
		if !valid {
			continue
		}
		return InjectTopLevelObject(raw, "max_tokens", []byte(strconv.FormatInt(n, 10)))
	}
	return raw, nil
}

func isJSONNull(value []byte) bool {
	return bytes.Equal(bytes.TrimSpace(value), []byte("null"))
}

// positiveIntToken parses a raw JSON scalar and reports the value only when it
// is an integer >= 1 that fits int64 (no sign, decimal point, or exponent).
func positiveIntToken(value []byte) (int64, bool) {
	s := strings.TrimSpace(string(value))
	if s == "" {
		return 0, false
	}
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return 0, false
		}
	}
	n, err := strconv.ParseInt(s, 10, 64)
	if err != nil || n < 1 {
		return 0, false
	}
	return n, true
}

// AskForStreamUsage makes a streamed chat request ask for its token counts,
// keeping any other stream_options. added is true when the client did not ask
// itself, so the extra event must not reach it.
func AskForStreamUsage(raw []byte) (body []byte, added bool, err error) {
	existing, present, err := topLevelRawValue(raw, "stream_options")
	if err != nil {
		return nil, false, err
	}
	payload := []byte(`{"include_usage":true}`)
	if present && !isJSONNull(existing) {
		var opts map[string]json.RawMessage
		if err := json.Unmarshal(existing, &opts); err != nil {
			// Leave malformed non-object stream_options for the server to refuse.
			return raw, false, nil
		}
		if string(opts["include_usage"]) == "true" {
			return raw, false, nil
		}
		payload, err = InjectTopLevelObject(existing, "include_usage", []byte("true"))
		if err != nil {
			return raw, false, nil
		}
	}
	body, err = InjectTopLevelObject(raw, "stream_options", payload)
	return body, true, err
}

func firstOptions(options []Options) Options {
	if len(options) == 0 {
		return Options{}
	}
	return options[0]
}

func aliasFor(view RequestView, aliases map[string]string) (string, bool) {
	if _, isLocal := localModelTarget(view.Model); isLocal || len(aliases) == 0 {
		return "", false
	}
	model := strings.ToLower(strings.TrimSpace(view.Model))
	if target, ok := aliases[model]; ok {
		return target, true
	}
	// A trailing * matches any ending, so "claude-*" keeps working when a tool
	// moves to a newer model id. The longest matching pattern wins.
	var (
		best  string
		found bool
	)
	for pattern := range aliases {
		prefix, ok := strings.CutSuffix(pattern, "*")
		if ok && strings.HasPrefix(model, prefix) && (!found || len(pattern) > len(best)) {
			best, found = pattern, true
		}
	}
	return aliases[best], found
}

// ResolveModel reports how model maps under opts using the same rules as Decide:
// the matched local alias target (if any) and whether the model can burst to cloud.
func ResolveModel(model string, opts Options) (aliasTarget string, aliased bool, cloudMappable bool) {
	if _, isLocal := localModelTarget(model); isLocal {
		return "", false, false
	}
	aliasTarget, aliased = aliasFor(RequestView{Model: model}, opts.Aliases)
	cloudMappable = canBurstModel(model, aliased, opts.BurstFallbackModel)
	return aliasTarget, aliased, cloudMappable
}

func canBurstModel(model string, aliased bool, fallbackModel string) bool {
	return aliased || cloudRoutableModel(model) || strings.TrimSpace(fallbackModel) != ""
}

func applyBurstPolicy(decision *Decision, raw []byte, view RequestView, aliased bool, opts Options) error {
	inCloud := cloudRoutableModel(view.Model) && (opts.CloudHasModel == nil || opts.CloudHasModel(view.Model))
	if aliased || inCloud {
		decision.BurstAllowed = true
		return nil
	}
	fallbackModel := strings.TrimSpace(opts.BurstFallbackModel)
	if fallbackModel == "" {
		decision.BurstSkippedUnmapped = true
		return nil
	}
	encoded, err := json.Marshal(fallbackModel)
	if err != nil {
		return err
	}
	body, err := InjectTopLevelObject(raw, "model", encoded)
	if err != nil {
		return err
	}
	decision.TRBody = body
	decision.TRModel = fallbackModel
	decision.BurstAllowed = true
	return nil
}

func cloudRoutableModel(model string) bool {
	if _, ok := localModelTarget(model); ok {
		return false
	}
	trimmed := strings.TrimSpace(model)
	return strings.Contains(trimmed, "/") || strings.HasPrefix(strings.ToLower(trimmed), "trustedrouter/")
}

func isLocalOnly(provider *ProviderDirective) bool {
	if provider == nil || len(provider.Only) == 0 {
		return false
	}
	sawLocal := false
	for _, value := range provider.Only {
		if strings.TrimSpace(value) == "" {
			continue // ignore junk entries (e.g. a serializer trailing comma)
		}
		if !localEntry(value) {
			return false
		}
		sawLocal = true
	}
	return sawLocal
}

func localPinned(view RequestView) bool {
	if isLocalOnly(view.Provider) {
		return true
	}
	_, ok := localModelTarget(view.Model)
	return ok
}

func requiredNonLocalProviders(provider *ProviderDirective) []string {
	if provider == nil {
		return nil
	}
	var out []string
	seen := map[string]struct{}{}
	add := func(value string) {
		if localEntry(value) {
			return
		}
		value = strings.TrimSpace(value)
		if value == "" {
			return
		}
		if _, ok := seen[value]; ok {
			return
		}
		seen[value] = struct{}{}
		out = append(out, value)
	}
	for _, value := range provider.Only {
		add(value)
	}
	// Order is a preference, not a restriction: ["local"] does not force local.
	for _, value := range provider.Order {
		add(value)
	}
	return out
}
