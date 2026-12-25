package proxy

import (
	"io"

	"github.com/Lore-Hex/AllRouter/internal/anthropic"
	"github.com/Lore-Hex/AllRouter/internal/responses"
)

var messagesTranslation = translation{
	request: func(body []byte) ([]byte, reply, error) {
		chat, err := anthropic.TranslateRequest(body)
		if err != nil {
			return nil, reply{}, err
		}
		return chat, reply{
			response: func(body []byte, visibleModel string) ([]byte, error) {
				converted, _, err := anthropic.TranslateResponse(body, visibleModel)
				return converted, err
			},
			stream: func(r io.Reader, w io.Writer, visibleModel string) error {
				_, err := anthropic.TranslateStream(r, w, visibleModel)
				return err
			},
		}, nil
	},
}

var responsesTranslation = translation{
	request: func(body []byte) ([]byte, reply, error) {
		chat, state, err := responses.TranslateRequest(body)
		if err != nil {
			return nil, reply{}, err
		}
		return chat, reply{
			response: func(body []byte, visibleModel string) ([]byte, error) {
				return responses.TranslateResponse(body, visibleModel, state)
			},
			stream: func(r io.Reader, w io.Writer, visibleModel string) error {
				return responses.TranslateStream(r, w, visibleModel, state)
			},
		}, nil
	},
}
