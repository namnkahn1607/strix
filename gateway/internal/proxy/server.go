package proxy

import "net/http"

func NewHTTPHandler(chatHandler *Handler) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/chat/completions", chatHandler.HandleChatCompletions)
	return mux
}
