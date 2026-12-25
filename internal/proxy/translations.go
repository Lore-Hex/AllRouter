package proxy

import (
	"io"

	"github.com/Lore-Hex/AllRouter/internal/anthropic"
	"github.com/Lore-Hex/AllRouter/internal/responses"
)

var messagesTranslation = translation{
	needed: anthropic.NeedsChat,
	request: func(body []byte) ([]byte, reply, error) {
		chat, err := anthropic.TranslateRequest(body)
		if err != nil {
			return nil, reply{}, err
		}
		return chat, reply{
			response: func(body []byte, visibleModel string) ([]byte, usageCapture, error) {
				converted, u, err := anthropic.TranslateResponse(body, visibleModel)
				return converted, anthropicUsageCapture(u), err
			},
			stream: func(r io.Reader, w io.Writer, visibleModel string) (usageCapture, error) {
				u, err := anthropic.TranslateStream(r, w, visibleModel)
				return anthropicUsageCapture(u), err
			},
		}, nil
	},
}

func anthropicUsageCapture(u anthropic.Usage) usageCapture {
	prompt := max(0, u.PromptTokens)
	usage := tokenUsage{
		PromptTokens:     prompt,
		CacheReadTokens:  min(max(0, u.CachedTokens), prompt),
		CompletionTokens: max(0, u.CompletionTokens),
	}
	return usageCapture{
		Usage:    usage,
		HasUsage: u.HasUsage && usage != (tokenUsage{}),
	}
}

var responsesTranslation = translation{
	needed:      responses.NeedsChat,
	checkNative: responses.NativeStateCheck,
	request: func(body []byte) ([]byte, reply, error) {
		chat, state, err := responses.TranslateRequest(body)
		if err != nil {
			return nil, reply{}, err
		}
		return chat, reply{
			response: func(body []byte, visibleModel string) ([]byte, usageCapture, error) {
				converted, err := responses.TranslateResponse(body, visibleModel, state)
				return converted, extractUsageAndModel(body), err
			},
			stream: func(r io.Reader, w io.Writer, visibleModel string) (usageCapture, error) {
				var scanner streamUsageScanner
				err := responses.TranslateStream(io.TeeReader(r, &sseUsageFilter{dst: io.Discard, scanner: &scanner, passAll: true}), w, visibleModel, state)
				return scanner.Finish(), err
			},
		}, nil
	},
}
