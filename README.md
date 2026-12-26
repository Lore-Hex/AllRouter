# AllRouter

[![CI](https://github.com/Lore-Hex/AllRouter/actions/workflows/ci.yml/badge.svg)](https://github.com/Lore-Hex/AllRouter/actions/workflows/ci.yml)
[![License: Elastic-2.0](https://img.shields.io/badge/License-Elastic--2.0-blue.svg)](LICENSE)

Run your coding agent on your own hardware, and only pay for the cloud when your hardware can't keep up.

AllRouter is one address for all your models. Your tools talk to it; it sends each request to Ollama, LM Studio, llama.cpp or vLLM on your machine, and moves a request to the cloud when the local model is busy, down, too small for the prompt, or slower than you allow for a streamed answer.

```bash
brew install lore-hex/tap/allrouter

allrouter claude               # Claude Code, your local model first
allrouter codex                # Codex, your local model first
allrouter claude -cloud=off    # your local model only
```

That is the whole setup if Ollama is running. It sets the model and its real context window for the session and leaves your own Claude Code and Codex settings as they are. `allrouter doctor` checks everything and tells you how to fix what is wrong, including the most common problem: a context window too small for a coding agent.

Without Homebrew: `go install github.com/Lore-Hex/AllRouter/cmd/allrouter@latest`, or [download it](https://github.com/Lore-Hex/AllRouter/releases/latest) for Linux or Windows.

To let requests overflow to the cloud, add a [TrustedRouter](https://trustedrouter.com) key, say which cloud model stands in for your local one, and set a daily limit if you like:

```bash
export TRUSTEDROUTER_API_KEY="..."
allrouter claude -burst-fallback-model z-ai/glm-5.4 -max-cloud-spend 5
```

## What it does

- **Speaks every API your tools use.** OpenAI chat completions, Responses, embeddings, and Anthropic Messages, with streaming, tools, images and reasoning. It asks your local server in the tool's own API, and translates when the server doesn't have it.
- **Uses all your servers.** Point it at several (`-local-url http://mac-studio:11434 -local-url http://localhost:1234`) and it sends each request to the least busy one that has the model. A server that goes down is skipped until it comes back.
- **Overflows only when needed.** You set how many requests a server takes at once, how long to wait for the first token, and what to spend per day. Nothing leaves your machine unless you allow it.
- **Shows what you saved.** Open `http://127.0.0.1:8383/ui` for savings against cloud prices, live routing, and spend. There is a Prometheus endpoint too.
- **Private by default.** It listens only on your own computer. To share it on your network you must set a token, and other websites can't reach it through your browser.

## As a server

`allrouter` alone starts the server on `http://127.0.0.1:8383/v1` and finds your local servers by itself. Point any OpenAI-compatible tool there; the API key can be anything unless you set `ALLROUTER_TOKEN`.

```bash
allrouter
curl http://127.0.0.1:8383/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-coder","messages":[{"role":"user","content":"Say hi"}]}'
```

Choose where one request goes with the model name:

| Model in the request | Where it runs |
| --- | --- |
| `qwen3-coder` | Your machine, when it has a local server. The cloud has no model of that name to overflow to. |
| `anthropic/claude-sonnet-5.6` with `-alias "anthropic/claude-*=qwen3-coder"` | Your machine as `qwen3-coder`; the real model if yours can't take it. |
| `local/qwen3-coder` | Your machine, never the cloud, whatever else is set. |
| any model with `"provider": {"only": ["trustedrouter"]}` | The cloud. |

Every answer says where it ran, in the `X-AllRouter-Route` and `X-AllRouter-Reason` headers.

## Cloud backups for Claude Code and Codex

You can also use AllRouter with no local model at all. With `-preset backuprouter`, your tool keeps asking for its usual model, and when every provider of that model is down the request continues on the next one in your list:

```bash
export TRUSTEDROUTER_API_KEY="..."
allrouter -preset backuprouter \
  -backup-model moonshotai/kimi-k3.1-pro \
  -backup-model z-ai/glm-5.4
```

You can pick and reorder backups in the dashboard while it runs.

## What the cloud sees

Requests that stay local never leave your network. Requests that overflow go to TrustedRouter, whose gateway runs in attested confidential hardware and doesn't log prompts or answers; its [running code can be checked](https://trust.trustedrouter.com). The model provider behind it still processes your request under its own policy. You can narrow that per request: `trustedrouter/zdr` uses only providers that keep nothing, and `trustedrouter/e2e` only providers that run the model in confidential hardware too.

`-cloud=off` turns the cloud off entirely. `-tr-base-url` sends overflow to any other OpenAI-compatible service instead.

AllRouter itself has no analytics and doesn't phone home. It fetches public model prices from trustedrouter.com to work out savings, without your key.

## More

- [Guide](docs/GUIDE.md): every flag, routing rules, Docker, Cursor and other tools, sharing on a network, metrics.
- [Setup skill](skills/allrouter-setup/SKILL.md): lets your coding agent do the setup for you.
- [BurstyRouter](https://github.com/Lore-Hex/BurstyRouter) is the same program under its original name.

Elastic License 2.0: use, change and share it freely, but don't offer a substantial set of its features to others as a hosted or managed service.
