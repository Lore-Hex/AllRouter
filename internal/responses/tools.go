package responses

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"strings"
)

type toolKind int

const (
	toolFunction toolKind = iota
	toolCustom
	toolLocalShell
	toolToolSearch
)

type toolMeta struct {
	kind                  toolKind
	sent, name, namespace string
}

// toolRegistry maps between Responses tool declarations and the chat
// completions function names sent to a local server.
type toolRegistry struct {
	bySent   map[string]toolMeta
	reserved map[string]bool // bare names avoided by generated names
}

func newToolRegistry() *toolRegistry {
	return &toolRegistry{bySent: map[string]toolMeta{}, reserved: map[string]bool{}}
}

func (r *toolRegistry) find(kind toolKind, ns, name string) (string, bool) {
	for _, m := range r.bySent {
		if m.kind == kind && m.namespace == ns && m.name == name {
			return m.sent, true
		}
	}
	return "", false
}

// registerTool allocates a unique chat function name for (kind, ns, name) and
// stores its reverse mapping. Used for both declared tools and replayed history.
func (r *toolRegistry) registerTool(kind toolKind, ns, name string) toolMeta {
	sent := name
	switch kind {
	case toolFunction:
		if ns != "" {
			sent = r.allocateName(ns+"__"+name, ns+"\x00"+name, true)
		}
	case toolCustom:
		sent = r.allocateName(name, "custom\x00"+name, false)
	case toolLocalShell:
		sent = r.allocateName("local_shell", "local_shell", true)
	case toolToolSearch:
		sent = r.allocateName("tool_search", "tool_search", true)
	}
	meta := toolMeta{kind: kind, sent: sent, name: name, namespace: ns}
	r.bySent[sent] = meta
	return meta
}

// allocateName produces a unique chat function name of at most 64 bytes from
// [a-zA-Z0-9_-]. Valid unused names stay as-is; otherwise a sanitized prefix
// plus an 8-hex digest guarantees uniqueness without losing readability.
func (r *toolRegistry) allocateName(preferred, identity string, avoidReserved bool) string {
	inUse := func(cand string) bool {
		_, used := r.bySent[cand]
		return used || (avoidReserved && r.reserved[cand])
	}
	if isValidToolName(preferred) && !inUse(preferred) {
		return preferred
	}
	prefix := firstNonEmpty(sanitizeToolName(preferred), "tool")
	if len(prefix) > 55 {
		prefix = prefix[:55]
	}
	for attempt := 0; ; attempt++ {
		sum := sha256.Sum256([]byte(fmt.Sprintf("%d\x00%s", attempt, identity)))
		if cand := prefix + "_" + hex.EncodeToString(sum[:4]); !inUse(cand) {
			return cand
		}
	}
}

func isValidToolName(s string) bool {
	return len(s) > 0 && len(s) <= 64 && sanitizeToolName(s) == s
}

func sanitizeToolName(s string) string {
	return strings.Map(func(r rune) rune {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '_' || r == '-' {
			return r
		}
		return '_'
	}, s)
}

func chatToolDef(name, desc string, params map[string]any, strict bool) map[string]any {
	fn := map[string]any{"name": name, "parameters": params}
	if desc != "" {
		fn["description"] = desc
	}
	// Many local servers reject or mishandle strict:false, so only keep strict when true.
	if strict {
		fn["strict"] = true
	}
	return map[string]any{"type": "function", "function": fn}
}

func functionSource(m map[string]any) map[string]any {
	if fn, ok := m["function"].(map[string]any); ok {
		return fn
	}
	return m
}

var (
	customToolParams = map[string]any{
		"type":                 "object",
		"properties":           map[string]any{"input": map[string]any{"type": "string", "description": "The raw text input for the tool."}},
		"required":             []string{"input"},
		"additionalProperties": false,
	}
	localShellToolParams = map[string]any{
		"type": "object",
		"properties": map[string]any{
			"command":           map[string]any{"type": "array", "items": map[string]any{"type": "string"}, "description": "The command and arguments to execute."},
			"working_directory": map[string]any{"type": "string", "description": "Optional working directory for the command."},
			"timeout_ms":        map[string]any{"type": "integer", "description": "Optional timeout in milliseconds."},
		},
		"required": []string{"command"},
	}
)

// buildTools converts Responses tools (including tools revealed by
// tool_search_output items in input) to chat completions tools and populates
// the registry. Hosted and unknown tool types are left out because a local
// server cannot execute them.
func buildTools(rawTools []any, rawInput any) (*toolRegistry, []map[string]any, error) {
	reg := newToolRegistry()

	// Reserve bare names from top-level tools, tool_search_output tools, and
	// replayed history first so generated namespaced names never collide with them.
	items, _ := inputItemsSlice(rawInput)
	reg.reserveBareNames(rawTools)
	reg.reserveBareNames(items)
	for _, item := range items {
		m, _ := item.(map[string]any)
		if stringVal(m["type"]) == "tool_search_output" {
			if found, ok := m["tools"].([]any); ok {
				reg.reserveBareNames(found)
			}
		}
	}

	var chatTools []map[string]any
	for i, item := range rawTools {
		m, ok := item.(map[string]any)
		if !ok {
			return nil, nil, badRequest(fmt.Sprintf("tools[%d] must be an object", i))
		}
		if err := reg.addTool(m, fmt.Sprintf("tools[%d]", i), &chatTools, false); err != nil {
			return nil, nil, err
		}
	}
	for i, item := range items {
		m, _ := item.(map[string]any)
		if stringVal(m["type"]) != "tool_search_output" {
			continue
		}
		found, _ := m["tools"].([]any)
		for j, sub := range found {
			sm, ok := sub.(map[string]any)
			if !ok {
				continue
			}
			if err := reg.addTool(sm, fmt.Sprintf("input[%d].tools[%d]", i, j), &chatTools, true); err != nil {
				return nil, nil, err
			}
		}
	}
	return reg, chatTools, nil
}

func (r *toolRegistry) reserveBareNames(list []any) {
	for _, item := range list {
		m, _ := item.(map[string]any)
		typ := stringVal(m["type"])
		if typ == "function" || typ == "custom" || typ == "custom_tool_call" || (typ == "function_call" && trimStr(m["namespace"]) == "") {
			if name := trimStr(functionSource(m)["name"]); isValidToolName(name) {
				r.reserved[name] = true
			}
		}
	}
}

func (r *toolRegistry) addTool(m map[string]any, label string, chatTools *[]map[string]any, skipDupes bool) error {
	switch stringVal(m["type"]) {
	case "function":
		if skipDupes {
			if name := trimStr(functionSource(m)["name"]); name != "" {
				if _, exists := r.find(toolFunction, "", name); exists {
					return nil
				}
			}
		}
		tool, err := r.addFunctionTool(m, "", "")
		if err != nil {
			return err
		}
		*chatTools = append(*chatTools, tool)

	case "namespace":
		ns := trimStr(m["name"])
		inner, ok := m["tools"].([]any)
		if ns == "" || !ok {
			return badRequest(label + " namespace requires name and tools array")
		}
		prefix := ""
		if nsDesc := trimStr(m["description"]); nsDesc != "" {
			prefix = "Part of the " + ns + " tools: " + nsDesc
		}
		for j, sub := range inner {
			subMap, ok := sub.(map[string]any)
			if !ok {
				return badRequest(fmt.Sprintf("%s.tools[%d] must be an object", label, j))
			}
			if subType := stringVal(subMap["type"]); subType != "" && subType != "function" {
				continue
			}
			if skipDupes {
				if name := trimStr(functionSource(subMap)["name"]); name != "" {
					if _, exists := r.find(toolFunction, ns, name); exists {
						continue
					}
				}
			}
			tool, err := r.addFunctionTool(subMap, ns, prefix)
			if err != nil {
				return err
			}
			*chatTools = append(*chatTools, tool)
		}

	case "custom":
		origName := trimStr(m["name"])
		if origName == "" {
			return badRequest(label + ".name is required for custom tool")
		}
		if skipDupes {
			if _, exists := r.find(toolCustom, "", origName); exists {
				return nil
			}
		}
		meta := r.registerTool(toolCustom, "", origName)
		desc := joinNonEmpty("\n\n", stringVal(m["description"]), formatDescription(m["format"]))
		*chatTools = append(*chatTools, chatToolDef(meta.sent, desc, customToolParams, false))

	case "local_shell":
		if skipDupes {
			if _, exists := r.find(toolLocalShell, "", "local_shell"); exists {
				return nil
			}
		}
		meta := r.registerTool(toolLocalShell, "", "local_shell")
		*chatTools = append(*chatTools, chatToolDef(meta.sent, "Execute a shell command locally.", localShellToolParams, false))

	case "tool_search":
		if trimStr(m["execution"]) != "client" {
			return nil
		}
		if skipDupes {
			if _, exists := r.find(toolToolSearch, "", "tool_search"); exists {
				return nil
			}
		}
		params, ok := m["parameters"].(map[string]any)
		if !ok || len(params) == 0 {
			params = map[string]any{"type": "object", "properties": map[string]any{}}
		}
		strict, _ := m["strict"].(bool)
		meta := r.registerTool(toolToolSearch, "", "tool_search")
		*chatTools = append(*chatTools, chatToolDef(meta.sent, stringVal(m["description"]), params, strict))
	}
	return nil
}

func (r *toolRegistry) addFunctionTool(m map[string]any, ns, descPrefix string) (map[string]any, error) {
	src := functionSource(m)
	name := trimStr(src["name"])
	if name == "" {
		return nil, badRequest("function tool name is required")
	}
	params, ok := src["parameters"].(map[string]any)
	if !ok || len(params) == 0 {
		params = map[string]any{"type": "object", "properties": map[string]any{}}
	}
	strict, _ := src["strict"].(bool)
	meta := r.registerTool(toolFunction, ns, name)
	return chatToolDef(meta.sent, joinNonEmpty("\n\n", descPrefix, stringVal(src["description"])), params, strict), nil
}

func formatDescription(raw any) string {
	fm, _ := raw.(map[string]any)
	typ := trimStr(fm["type"])
	if def := stringVal(fm["definition"]); def != "" {
		if qual := joinNonEmpty(" ", trimStr(fm["syntax"]), typ); qual != "" {
			return fmt.Sprintf("Input format (%s):\n%s", qual, def)
		}
		return "Input format:\n" + def
	}
	if typ != "" && typ != "text" {
		if encoded, err := marshalJSONString(fm); err == nil {
			return "Input format:\n" + encoded
		}
	}
	return ""
}

// replayTool returns the chat function name for a replayed tool call item,
// registering historical tools if the tool list changed between turns.
func (r *toolRegistry) replayTool(kind toolKind, ns, name string) string {
	if kind == toolFunction && ns == "" {
		return name
	}
	if sent, ok := r.find(kind, ns, name); ok {
		return sent
	}
	return r.registerTool(kind, ns, name).sent
}

// translateToolChoice translates Responses tool_choice and, for allowed_tools,
// narrows chatTools to the allowed subset so every chat server understands it.
func (r *toolRegistry) translateToolChoice(choice any, chatTools []map[string]any) ([]map[string]any, any, error) {
	if choice == nil || choice == "" {
		return chatTools, nil, nil
	}
	switch v := choice.(type) {
	case string:
		if v != "auto" && v != "none" && v != "required" {
			return nil, nil, badRequest(fmt.Sprintf("unsupported tool_choice %q", v))
		}
		if len(chatTools) == 0 {
			if v == "required" {
				return nil, nil, badRequest("tool_choice is required, but no allowed callable tools can run on a local chat server; adjust tool_choice or route this request to the cloud")
			}
			return nil, nil, nil
		}
		return chatTools, v, nil

	case map[string]any:
		switch typ := trimStr(v["type"]); typ {
		case "function", "custom", "local_shell", "tool_search":
			sent, err := r.resolveNamedChoice(typ, v)
			if err != nil {
				return nil, nil, err
			}
			if len(chatTools) == 0 {
				return nil, nil, badRequest(fmt.Sprintf("tool_choice forces %s tool, but no callable tools were declared", typ))
			}
			return chatTools, map[string]any{"type": "function", "function": map[string]any{"name": sent}}, nil
		case "allowed_tools":
			return r.translateAllowedTools(v, chatTools)
		case "":
			return nil, nil, badRequest("tool_choice object requires type")
		default:
			return nil, nil, badRequest(fmt.Sprintf("tool_choice forces hosted tool %q, which cannot run on a local chat server; remove tool_choice or route this request to the cloud", typ))
		}

	default:
		return nil, nil, badRequest("tool_choice must be a string or object")
	}
}

func (r *toolRegistry) resolveNamedChoice(typ string, v map[string]any) (string, error) {
	kind, ns, name := toolFunction, "", trimStr(v["name"])
	switch typ {
	case "function":
		ns = trimStr(v["namespace"])
		name = firstNonEmpty(name, trimStr(functionSource(v)["name"]))
	case "custom":
		kind = toolCustom
	case "local_shell":
		kind, name = toolLocalShell, "local_shell"
	case "tool_search":
		kind, name = toolToolSearch, "tool_search"
	default:
		return "", badRequest(fmt.Sprintf("unsupported tool_choice type %q", typ))
	}
	if name == "" {
		return "", badRequest(fmt.Sprintf("%s tool_choice requires name", typ))
	}
	if sent, ok := r.find(kind, ns, name); ok {
		return sent, nil
	}
	if kind == toolFunction && ns == "" {
		if meta, ok := r.bySent[name]; ok && meta.kind == toolFunction {
			return meta.sent, nil
		} else if !ok {
			if meta, ok := r.uniqueMatch(func(m toolMeta) bool { return m.kind == toolFunction && m.name == name }); ok {
				return meta.sent, nil
			}
			return name, nil
		}
	}
	return "", badRequest(fmt.Sprintf("tool_choice names undeclared %s tool %q", typ, joinNonEmpty(".", ns, name)))
}

func (r *toolRegistry) translateAllowedTools(v map[string]any, chatTools []map[string]any) ([]map[string]any, any, error) {
	rawAllowed, ok := v["tools"].([]any)
	if !ok {
		return nil, nil, badRequest("allowed_tools requires a tools array")
	}
	allowed := map[string]bool{}
	for _, entry := range rawAllowed {
		if m, ok := entry.(map[string]any); ok {
			if sent, err := r.resolveNamedChoice(trimStr(m["type"]), m); err == nil {
				allowed[sent] = true
			}
		}
	}
	var filtered []map[string]any
	for _, ct := range chatTools {
		if allowed[stringVal(functionSource(ct)["name"])] {
			filtered = append(filtered, ct)
		}
	}
	return r.translateToolChoice(firstNonEmpty(trimStr(v["mode"]), "auto"), filtered)
}

var toolSepReplacer = strings.NewReplacer(".", "__", "/", "__", ":", "__", "-", "__")

func normalizeToolName(s string) string { return toolSepReplacer.Replace(strings.ToLower(s)) }

// resolve maps a model-emitted tool name back to its Responses metadata.
// Small local models occasionally drop a namespace prefix, change case, or swap
// separators, so unambiguous matches recover cleanly while ambiguous ones stay as-is.
func (r *toolRegistry) resolve(called string) toolMeta {
	if meta, ok := r.bySent[called]; ok {
		return meta
	}
	if meta, ok := r.uniqueMatch(func(m toolMeta) bool { return m.name == called }); ok {
		return meta
	}
	want := normalizeToolName(called)
	if meta, ok := r.uniqueMatch(func(m toolMeta) bool {
		return normalizeToolName(m.sent) == want ||
			normalizeToolName(m.name) == want ||
			(m.namespace != "" && normalizeToolName(m.namespace+"__"+m.name) == want)
	}); ok {
		return meta
	}
	return toolMeta{kind: toolFunction, sent: called, name: called}
}

func (r *toolRegistry) uniqueMatch(pred func(toolMeta) bool) (toolMeta, bool) {
	var found toolMeta
	matches := 0
	for _, m := range r.bySent {
		if pred(m) {
			found = m
			if matches++; matches > 1 {
				return toolMeta{}, false
			}
		}
	}
	return found, matches == 1
}

func joinNonEmpty(sep, a, b string) string {
	if a == "" {
		return b
	}
	if b == "" {
		return a
	}
	return a + sep + b
}
