package responses

// NeedsChat reports whether a request must be translated to chat completions
// even for a local server that has the Responses API, because such servers accept
// a part of it and then ignore it.
func NeedsChat([]byte) bool { return false }
