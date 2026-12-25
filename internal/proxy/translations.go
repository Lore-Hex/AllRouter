package proxy

import (
	"errors"
	"io"

	"github.com/Lore-Hex/AllRouter/internal/anthropic"
)

var messagesTranslation = translation{
	request: anthropic.TranslateRequest,
	response: func(body []byte, visibleModel string) ([]byte, error) {
		converted, _, err := anthropic.TranslateResponse(body, visibleModel)
		return converted, err
	},
	stream: func(r io.Reader, w io.Writer, visibleModel string) error {
		_, err := anthropic.TranslateStream(r, w, visibleModel)
		return err
	},
}

var responsesTranslation = translation{
	request:  func([]byte) ([]byte, error) { return nil, errors.New("not implemented") },
	response: func([]byte, string) ([]byte, error) { return nil, errors.New("not implemented") },
	stream:   func(io.Reader, io.Writer, string) error { return errors.New("not implemented") },
}
