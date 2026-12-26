---
name: allrouter-setup
description: Set up AllRouter, a local proxy that runs coding agents and other AI tools on local models and overflows to the cloud. Use when the user wants Claude Code, Codex, Cursor, aider or an OpenAI or Anthropic SDK to use Ollama, LM Studio, llama.cpp or vLLM, wants cloud overflow or a daily spending limit, wants backup models, or has trouble with an AllRouter setup.
---

# Set up AllRouter

Do the setup for the user. Run the checks yourself instead of asking what you can find out. Explain in plain words, and show a command before you run it if it installs something or opens the machine to a network.

## 1. Install and check

Install the newest version even if there is one already; older ones differ. With Homebrew (macOS, Linux), by its full name:

```bash
brew update && brew install lore-hex/tap/allrouter     # also upgrades an older one
```

Without Homebrew, with Go 1.26 (https://go.dev/dl/), which Go 1.21 or newer usually fetches by itself:

```bash
go install github.com/Lore-Hex/AllRouter/cmd/allrouter@latest
go env GOBIN GOPATH      # it is in the first, or else in bin/ of the second
```

With neither, unpack the file for this computer from https://github.com/Lore-Hex/AllRouter/releases/latest into a folder on `PATH` (Linux and Windows; a Mac blocks programs from a browser that Apple hasn't checked). Then:

```bash
command -v allrouter     # must be the one just installed; if not, fix PATH
allrouter doctor
```

If an older copy is still running as a server, leave it until the questions in step 2 are answered; then restart it with the settings that follow from them. `doctor` names each problem with its fix. Work through them from the top. Exit code 0 means that nothing fails; read the warnings for the tool the user wants. `doctor -json` is easier to parse.

Common ones:

- **No local server.** Offer Ollama (https://ollama.com). Pick a model that can call tools and fits in memory; ask before a large download. Names that end in `cloud` (such as `gpt-oss:120b-cloud`) run at Ollama, not on the user's computer.
- **Context window too small.** Coding agents want 32k tokens or more. For Ollama, set `OLLAMA_CONTEXT_LENGTH=65536` where the server starts and restart it. A larger window needs more memory.
- **No cloud key.** That is fine: requests to the user's own models need none.

## 2. Ask at most two things

1. Which tool will use it, if that isn't clear.
2. Whether requests may go to the cloud when the local model can't take them. If yes, suggest a daily limit. If no, add `-cloud=off` to every command below; a missing key is not enough, because a copy that is already running may have one. Then also make sure that the local address is the model server itself, not another router that can use a cloud.

For the cloud, the user sets `TRUSTEDROUTER_API_KEY` in their own shell. Never ask them to paste a key into the chat, and never write one into a file in a project.

## 3. Connect the tool

| Tool | Do this |
| --- | --- |
| Claude Code | `allrouter claude` |
| Codex | `allrouter codex` |
| aider, SDKs, OpenCode, anything with an OpenAI base URL | start `allrouter`, use `http://127.0.0.1:8383/v1` and `ALLROUTER_TOKEN` as the key (any key if no token is set; apps in a browser need a token) |
| Anthropic SDKs and other apps with an Anthropic base URL | start `allrouter` with the `claude-*` aliases below, use `http://127.0.0.1:8383` and the same key. Without an alias, a Claude name goes straight to the cloud, not only when the local model can't take it. |
| Cursor | needs a public address; see below |

If `ALLROUTER_LISTEN` is set, use the host and port that `allrouter` prints when it starts instead of `127.0.0.1:8383`, here and below, also for a tunnel. Useful flags for all of them:

```bash
allrouter -burst-fallback-model z-ai/glm-5.4          # cloud model that stands in for local ones
allrouter -alias "claude-*=<local model>" -alias "anthropic/claude-*=<local model>"   # Claude names served locally first
allrouter -max-cloud-spend 5                          # dollars per day
allrouter -local-slow-after 20s                       # move to the cloud when a streamed answer is late
allrouter -cloud=off                                  # use only your own servers
```

An alias for one exact name wins over `claude-*`. So look at `ALLROUTER_ALIASES` first: if an alias there names a Claude model exactly, it must point to a model that the server has now, or `claude-*` won't help for that name.

The [guide](https://github.com/Lore-Hex/AllRouter/blob/main/docs/GUIDE.md) has the rest, including settings for Codex and Claude Desktop.

## Cursor and other remote tools

Cursor's servers call the model, so they need a public address. This opens the user's machine to the internet: say so, get a clear yes, and always set the token first.

```bash
ALLROUTER_TOKEN="$(openssl rand -hex 24)" && export ALLROUTER_TOKEN && allrouter
ngrok http 127.0.0.1:8383        # in a second terminal, once allrouter runs
```

In Cursor, under Settings > Models: base URL `https://<ngrok name>/v1`, API key = the token, and model names such as `local/<model>`.

## 4. Prove it works

For Claude Code or Codex, ask one short question in a Git project that the user trusts (Codex refuses other folders). `local/` keeps it on the user's own server, so an answer proves that this server works:

```bash
allrouter claude -model local/<model> -- -p "Say hi"
allrouter codex -model local/<model> -- exec "Say hi"
```

For everything else, ask the running server:

```bash
curl -si http://127.0.0.1:8383/v1/chat/completions \
  -H "Authorization: Bearer ${ALLROUTER_TOKEN:-local}" -H "Content-Type: application/json" \
  -d '{"model":"local/<model>","messages":[{"role":"user","content":"Say hi"}]}'
```

It works when the status is 200 and there is an answer. Then send one request from the app itself and look at `http://127.0.0.1:8383/ui`: it shows whether requests ran locally or in the cloud, and the savings.

At the end, tell the user what is set up and how to start it again.
