---
name: allrouter-setup
description: Set up AllRouter, a local proxy that runs coding agents and other AI tools on local models and overflows to the cloud. Use when the user wants Claude Code, Codex, Cursor, aider or an OpenAI or Anthropic SDK to use Ollama, LM Studio, llama.cpp or vLLM, wants cloud overflow or a daily spending limit, wants backup models, or has trouble with an AllRouter setup.
---

# Set up AllRouter

Do the setup for the user. Run the checks yourself instead of asking what you can find out. Explain in plain words, and show a command before you run it if it installs something or opens the machine to a network.

## 1. Look at what is there

```bash
command -v allrouter && allrouter doctor
```

If it is missing, install it (needs Go 1.24 or newer, https://go.dev/dl/):

```bash
go install github.com/Lore-Hex/AllRouter/cmd/allrouter@latest
"$(go env GOPATH)/bin/allrouter" doctor
```

`doctor` names each problem with its fix. Work through them from the top. Exit code 0 means ready. `doctor -json` is easier to parse.

Common ones:

- **No local server.** Offer Ollama (https://ollama.com). Pick a model that can call tools and fits in memory; ask before a large download.
- **Context window too small.** Coding agents need 32k tokens at least. For Ollama, set `OLLAMA_CONTEXT_LENGTH=65536` where the server starts and restart it. A larger window needs more memory.
- **No cloud key.** That is fine: everything stays local. Only mention the cloud if the user wants overflow.

## 2. Ask at most two things

1. Which tool will use it, if that isn't clear.
2. Whether requests may go to the cloud when the local model can't take them. If yes, suggest a daily limit.

For the cloud, the user sets `TRUSTEDROUTER_API_KEY` in their own shell. Never ask them to paste a key into the chat, and never write one into a file in a project.

## 3. Connect the tool

| Tool | Do this |
| --- | --- |
| Claude Code | `allrouter claude` |
| Codex | `allrouter codex` |
| aider, SDKs, OpenCode, anything with an OpenAI base URL | start `allrouter`, use `http://127.0.0.1:8383/v1` and any key |
| Anthropic SDKs | start `allrouter`, use `http://127.0.0.1:8383` |
| Cursor | needs a public address; see below |

Useful flags for all of them:

```bash
allrouter -alias "anthropic/claude-*=<local model>"   # cloud names served locally, cloud as overflow
allrouter -max-cloud-spend 5                          # dollars per day
allrouter -local-slow-after 20s                       # move to the cloud when the answer is late to start
allrouter -cloud=off                                  # never leave this machine
```

The [guide](https://github.com/Lore-Hex/AllRouter/blob/main/docs/GUIDE.md) has the rest, including settings files for Codex and Claude Desktop.

## Cursor and other remote tools

Cursor's servers call the model, so they need a public address. This opens the user's machine to the internet: say so, get a clear yes, and always set the token first.

```bash
export ALLROUTER_TOKEN="$(openssl rand -hex 24)"
allrouter
ngrok http 8383        # in a second terminal
```

In Cursor, under Settings > Models: base URL `https://<ngrok name>/v1`, API key = the token, and model names such as `local/<model>`.

## 4. Prove it works

```bash
curl -si http://127.0.0.1:8383/v1/chat/completions \
  -H "Authorization: Bearer ${ALLROUTER_TOKEN:-local}" -H "Content-Type: application/json" \
  -d '{"model":"local/<model>","messages":[{"role":"user","content":"Say hi"}]}'
```

`X-AllRouter-Route: local` in the answer shows that it ran on this machine. Then tell the user what is set up, how to start it again, and that `http://127.0.0.1:8383/ui` shows savings.
