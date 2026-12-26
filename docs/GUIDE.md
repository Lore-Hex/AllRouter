# AllRouter guide

- [Install](#install)
- [Local servers](#local-servers)
- [Context window](#context-window)
- [Where a request runs](#where-a-request-runs)
- [Cloud and spending](#cloud-and-spending)
- [Claude Code](#claude-code)
- [Codex](#codex)
- [Cursor](#cursor)
- [Other tools](#other-tools)
- [Sharing on a network or the internet](#sharing-on-a-network-or-the-internet)
- [Docker](#docker)
- [Savings, stats and metrics](#savings-stats-and-metrics)
- [Endpoints](#endpoints)
- [All settings](#all-settings)
- [Problems](#problems)

## Install

With [Homebrew](https://brew.sh), on macOS and Linux:

```bash
brew install lore-hex/tap/allrouter
```

Use this full name. Homebrew doesn't load formulas from other sources by their short name until you trust them.

With [Go](https://go.dev/dl/) 1.24 or newer (it fetches the version it needs by itself):

```bash
go install github.com/Lore-Hex/AllRouter/cmd/allrouter@latest
```

This puts `allrouter` in `$(go env GOPATH)/bin`; add that folder to your `PATH` if the command is not found. From a checkout, `go install ./cmd/allrouter` does the same.

Without either, on Linux and Windows: take the file for your computer from the [latest release](https://github.com/Lore-Hex/AllRouter/releases/latest), unpack it, and put `allrouter` in a folder on your `PATH`. (There are files for macOS too, but a Mac blocks programs from a browser that Apple hasn't checked.) Before you unpack it, `gh attestation verify <file> --repo Lore-Hex/AllRouter` shows that GitHub built it from this repository.

There is also a [Docker image](#docker) you build yourself.

## Local servers

AllRouter looks for Ollama, LM Studio, llama.cpp and vLLM on their usual ports and uses every one it finds. If none is running at start and you have set a cloud key, it checks again every 30 seconds until one appears; without a key it says what is missing and exits. To choose yourself, or to use another computer:

```bash
allrouter -local-url http://127.0.0.1:11434 -local-url http://mac-studio.local:1234
```

A request goes to a server that has the model; if several do, to the one with the most room. A model you add while AllRouter runs is found without a restart. If another server has that model already, the first request after the model lists are 30 seconds old starts reading them again in the background. Until that is done, requests can go to the cloud when the other server is full. If a server refuses a connection it is left alone for two seconds, then longer each time up to thirty, and used again as soon as it answers. A request that fails on one server is tried on the next one before the cloud.

`-local-max-concurrency` is how many requests each server gets at once (default 4). Match it to your server's own setting, for example `OLLAMA_NUM_PARALLEL`. When all are busy a request moves to the cloud, or waits first if you set `-local-queue-wait 10s`.

## Context window

Coding agents send long prompts: 20,000 tokens before you type anything is normal. Many local servers start with a window of 4,096 and either refuse the request or silently cut off the beginning, which makes a good model look broken. Give coding agents 32k at least, and 64k or more if it fits in memory.

| Server | Setting |
| --- | --- |
| Ollama | `OLLAMA_CONTEXT_LENGTH=65536 ollama serve`, or Settings in the app |
| llama.cpp | `llama-server -c 65536` |
| LM Studio | Context Length when loading the model |
| vLLM | `--max-model-len 65536` |

`allrouter doctor` shows the window each model has now. When a server says a prompt is too long, AllRouter moves that request to the cloud if you allow it. If not, Claude Code is told in the form it understands, and compacts the conversation.

## Where a request runs

Local comes first whenever there is a local server. These change that for one request:

| Request | Runs |
| --- | --- |
| `"model": "local/<name>"` or `"provider": {"only": ["local"]}` | Local, never the cloud |
| `"provider": {"order": ["local"]}` | Local first, cloud if needed |
| any other provider in `provider.only` or `provider.order` | Cloud |
| `/v1/messages` with a Claude name that has no alias | Cloud, even if your server has a model with that name; ask for `local/<name>` or set an alias |

A request can only move to the cloud if the cloud knows its model. A plain local name such as `llama3.2` has no cloud counterpart, so give it one of these:

- `-alias "anthropic/claude-*=qwen3-coder"`: your tool asks for the cloud model, the local server gets `qwen3-coder`, and the cloud gets what the tool asked for. A `*` at the end matches any ending. An alias for the exact name wins; otherwise the longest match does.
- `-burst-fallback-model z-ai/glm-5.4`: any local-only name uses this model in the cloud.

The answer's headers say what happened:

| `X-AllRouter-Reason` | Meaning |
| --- | --- |
| `policy` | The normal choice |
| `forced` | The request asked for this place |
| `burst-full` | Local servers were busy |
| `burst-error` | The local server failed or doesn't have the model |
| `burst-slow` | The answer had not started within `-local-slow-after` |
| `burst-context` | The prompt doesn't fit the local model |

A request is never answered twice: it moves only before any part of an answer has reached your tool. JSON answers also carry `"allrouter": {"route": "…", "reason": "…"}`.

## Cloud and spending

Set `TRUSTEDROUTER_API_KEY` ([get one](https://trustedrouter.com)) to allow the cloud.

| Setting | Effect |
| --- | --- |
| `-cloud=auto` | Overflow moves to the cloud (default) |
| `-cloud=explicit` | Only requests that name a cloud provider (`provider.only` or `provider.order`) go there. A model name alone is not enough |
| `-cloud=off` | Nothing goes to the cloud. Here and with `explicit`, a request that only the cloud could answer gets status 403 |
| `-max-cloud-spend 5` | Stop using the cloud after $5 per day (UTC). Local servers go on as before; a request that only the cloud can answer gets status 429 until midnight UTC |
| `-local-slow-after 20s` | If a streamed answer has not started after 20 seconds, move the request to the cloud. If the cloud can't be reached, a local server gets it again. Off by default |
| `-burst-on-error=false` | Return local errors instead of using the cloud |

The daily limit counts the exact cost TrustedRouter reports, for every API and also for streams. Requests that are already running when the limit is reached finish. Copies of AllRouter running on the same computer share the limit. The cost is estimated from prices when it isn't reported: when a request breaks off early, or when you use another cloud service. The prices come from that service's model list, or else from TrustedRouter's (`-tr-catalog-url`). A model without a price counts as free, and the log then says `cost unknown`, so set a limit at that service as well.

On macOS and Linux, `kill -USR1` on the process turns the cloud off, and once more turns it on again. Closing the terminal window stops AllRouter; start it with `nohup allrouter &` to keep it.

To use another OpenAI-compatible service: `-tr-base-url https://example.com/v1 -tr-api-key …`. Your key is only ever sent to that address.

**Verified connections.** Confidential models (such as `trustedrouter/e2e`, `trustedrouter/confidential`, `trustedrouter/verified`, `trustedrouter/trusted`, or `provider.min_privacy`) are sent only over an attested connection; pass `-verify-cloud=always` to require one for every cloud request; your key is then never sent any other way. Without `-cloud-image sha256:…`, AllRouter reads the accepted gateway builds from TrustedRouter's public release page, so you trust TrustedRouter's page for which build is right, and the check then proves that this build runs in a confidential machine and that your connection ends inside it. The proof is repeated on every request, which adds about a second.

**Backups.** With `-preset backuprouter` (which turns off automatic local search unless `-local-url` is given), or with `-backup-model` given one or more times, cloud requests carry a list of models to try in order when every provider of the first one is down. A `models` list in the request itself wins over yours. You can change the list in the dashboard while AllRouter runs; it is saved in `~/.config/allrouter/config.json`.

## Claude Code

```bash
allrouter claude                          # asks which local model if there are several
allrouter claude -model qwen3-coder -- --continue
```

Everything after `--` goes to Claude Code. The command uses the AllRouter that is already running, or starts one for the session: when none runs, when you give settings that differ from the running one (`allrouter claude -cloud=off`), or when a local server has appeared since it started.

It sets the model, its real context window and AllRouter's address for this session only. Your Claude Code settings and sign-in are not changed, but a provider or gateway address in them is ignored for the session. If you pass your own `--settings` after `--`, yours is used. With `-model local/NAME` nothing goes to the cloud.

To set it up yourself against a running AllRouter:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8383
export ANTHROPIC_AUTH_TOKEN="${ALLROUTER_TOKEN:-local}"
export ANTHROPIC_MODEL=qwen3-coder ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen3-coder
export ANTHROPIC_DEFAULT_SONNET_MODEL=qwen3-coder ANTHROPIC_DEFAULT_OPUS_MODEL=qwen3-coder
export ANTHROPIC_DEFAULT_FABLE_MODEL=qwen3-coder
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=65536
claude
```

**Claude Desktop** has its own setting: turn on Developer Mode under Help > Troubleshooting, open Developer > Configure Third-Party Inference, choose `Gateway`, base URL `http://127.0.0.1:8383` (without `/v1`), credential kind `Static API key`, your `ALLROUTER_TOKEN`, scheme `bearer`, and a model ID that starts with `anthropic/`. Map that name to your local model with `-alias`, or leave it for the cloud. Never paste your TrustedRouter key there.

## Codex

```bash
allrouter codex
allrouter codex -model gpt-oss:120b -- exec "explain this repo"
```

It works like `allrouter claude`. A `-m NAME` after `--` wins over the model AllRouter chose.

Or in `~/.codex/config.toml`, which the Codex app uses as well:

```toml
model = "gpt-oss:120b"
model_provider = "allrouter"
model_context_window = 65536

[model_providers.allrouter]
name = "AllRouter"
base_url = "http://127.0.0.1:8383/v1"
env_key = "ALLROUTER_TOKEN"
wire_api = "responses"
```

`ALLROUTER_TOKEN` must be set to something even if AllRouter doesn't require one. On a Mac, apps started from the Dock see it after `launchctl setenv ALLROUTER_TOKEN …`.

## Cursor

Cursor calls models from its own servers, so it can't reach `localhost`. Give AllRouter a public address [with a token](#sharing-on-a-network-or-the-internet) first. Then in Settings > Models set the OpenAI base URL to `https://<your address>/v1`, the API key to your token, and add the model names you want, such as `local/qwen3-coder`. Cursor's servers see those requests, and features that depend on Cursor's own models still use them.

## Other tools

Anything that lets you set an OpenAI base URL works with `http://127.0.0.1:8383/v1`; tools for Anthropic's API use `http://127.0.0.1:8383`.

```bash
aider --openai-api-base http://127.0.0.1:8383/v1 --openai-api-key local --model openai/qwen3-coder
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8383/v1", api_key="local")
```

`GET /v1/models` lists what you can ask for.

## Sharing on a network or the internet

AllRouter only accepts connections from your own computer. To open it up, set a token; without one it refuses to start:

```bash
export ALLROUTER_TOKEN="$(openssl rand -hex 24)"
allrouter -listen :8383
```

Clients send it as `Authorization: Bearer …` or `x-api-key: …`. For a public HTTPS address, keep the default listen address and use a tunnel:

```bash
export ALLROUTER_TOKEN="$(openssl rand -hex 24)"
allrouter &
ngrok http 8383      # or: cloudflared tunnel --url http://127.0.0.1:8383
```

Always set the token before you start a tunnel: a tunnel connects from your own computer, so AllRouter can't tell its traffic from yours. Over a slow link, `-sse-batch-window 40ms` joins small pieces of a stream and cuts traffic a lot.

`-insecure-no-auth` skips the check, for a network where everyone may use your models and your cloud credit.

## Docker

```bash
docker build -t allrouter https://github.com/Lore-Hex/AllRouter.git
docker run -d -p 127.0.0.1:8383:8383 \
  -e ALLROUTER_TOKEN="$ALLROUTER_TOKEN" \
  -e ALLROUTER_LOCAL_URL=http://host.docker.internal:11434 \
  -e TRUSTEDROUTER_API_KEY \
  allrouter
```

A container needs the token because its port is reached from outside it. On Linux, add `--add-host host.docker.internal:host-gateway` and let Ollama listen beyond localhost (`OLLAMA_HOST=0.0.0.0`).

## Savings, stats and metrics

`http://127.0.0.1:8383/ui` shows savings, live routing and backups. Savings compare local tokens with the cloud price of the model your tool asked for, with the lower price for cached tokens where there is one. For a local-only chat model, pick the comparison with `-savings-reference anthropic/claude-sonnet-5.6`. Without a comparison, tokens are counted but no dollars are claimed.

Totals are kept in `~/.allrouter/state.json`. `GET /stats` returns everything as JSON and `GET /metrics` in Prometheus format; [grafana-dashboard.json](grafana-dashboard.json) is a dashboard to start from.

AllRouter has no analytics. You can choose to send TrustedRouter reliability data about your cloud requests (timings and error types, never content) by setting `TRUSTEDROUTER_TELEMETRY=1`. It is sent with your key, so it is not anonymous, and it is off otherwise.

## Endpoints

| Endpoint | |
| --- | --- |
| `POST /v1/chat/completions`, `/v1/embeddings` | OpenAI |
| `POST /v1/responses` | OpenAI, used by Codex |
| `POST /v1/messages`, `/v1/messages/count_tokens` | Anthropic, used by Claude Code |
| `GET /v1/models` | Local and cloud models |
| `GET /ui`, `/stats`, `/metrics`, `/healthz` | About AllRouter itself |

For `/v1/responses` and `/v1/messages`, AllRouter first asks your server in that same API. If the server doesn't have it, or refuses the request, AllRouter translates to chat completions and back; log probabilities are not translated. It also translates when it knows that the server would ignore a part of the request, such as a wanted JSON format.

A local model can't do everything the cloud does, and AllRouter says so instead of pretending:

- Tools that run on the maker's own servers, such as hosted web search, are left out of local requests. When a request is only about such a tool, as with Claude Code's web search, it gets a clear error, so the model can't invent results.
- Text documents are passed on as text. In place of a PDF the model reads a note that it has to extract the text with a tool.

## All settings

`allrouter -help` prints every flag with its environment variable and default. Flags win over variables, and variables over saved settings.

| Flag | Variable | Default | |
| --- | --- | --- | --- |
| `-local-url` | `ALLROUTER_LOCAL_URL` | found automatically | Local server to use; repeat for several |
| `-alias` | `ALLROUTER_ALIASES` |  | Serve a cloud model with a local one, `CLOUD=LOCAL`; repeat for several |
| `-local-max-concurrency` | `ALLROUTER_LOCAL_MAX_CONCURRENCY` | `4` | Requests each local server gets at once |
| `-local-queue-wait` | `ALLROUTER_LOCAL_QUEUE_WAIT` | `0s` | How long to wait for a free slot |
| `-local-slow-after` | `ALLROUTER_LOCAL_SLOW_AFTER` | `0s` | If a streamed answer has not started by then, move the request to the cloud; 0 waits |
| `-no-autodetect` | none | `false` | Don't look for local servers |
| `-tr-api-key` | `TRUSTEDROUTER_API_KEY` |  | Your TrustedRouter key |
| `-cloud` | `ALLROUTER_CLOUD` | `auto` | `auto`, `explicit` or `off` |
| `-verify-cloud` | `ALLROUTER_VERIFY_CLOUD` | `auto` | `auto` verifies confidential requests; `always` verifies all cloud inference |
| `-cloud-image` | `ALLROUTER_CLOUD_IMAGE` |  | Accepted gateway build (`sha256:…`); repeat or separate with commas |
| `-max-cloud-spend` | `ALLROUTER_MAX_CLOUD_SPEND` | `0` | Dollars per day (UTC); 0 is no limit |
| `-burst-on-error` | `ALLROUTER_BURST_ON_ERROR` | `true` | Use the cloud when a local server fails |
| `-burst-fallback-model` | `ALLROUTER_BURST_FALLBACK_MODEL` |  | Cloud model for local-only names |
| `-preset` | `ALLROUTER_PRESET` |  | `backuprouter` turns on backups and skips local autodetect unless `-local-url` is set |
| `-backup-model` | `ALLROUTER_BACKUP_MODELS` |  | Next model to try in the cloud; repeat for several |
| `-tr-base-url` | `ALLROUTER_TR_BASE_URL` | `https://api.trustedrouter.com/v1` | Cloud API address |
| `-tr-catalog-url` | `ALLROUTER_TR_CATALOG_URL` | `https://trustedrouter.com/v1` | Where public prices come from |
| `-listen` | `ALLROUTER_LISTEN` | `127.0.0.1:8383` | Address to serve on |
| `-token` | `ALLROUTER_TOKEN` |  | Key clients must send |
| `-insecure-no-auth` | none | `false` | Allow other computers without a token |
| `-savings-reference` | `ALLROUTER_SAVINGS_REFERENCE` |  | Cloud model to compare local-only names with |
| `-state-file` | `ALLROUTER_STATE_FILE` | `~/.allrouter/state.json` | Where totals are kept; empty turns it off |
| `-config-file` | `ALLROUTER_CONFIG_FILE` | `~/.config/allrouter/config.json` | Where the dashboard saves; empty turns it off |
| `-sse-batch-window` | `ALLROUTER_SSE_BATCH_WINDOW` | `0s` | Join stream pieces for this long |
| `-sse-batch-max-bytes` | `ALLROUTER_SSE_BATCH_MAX_BYTES` | `4096` | Largest joined piece |
| `-version` | none |  | Print the version |

## Problems

Run `allrouter doctor` first.

| You see | Do this |
| --- | --- |
| The model forgets instructions or ignores tools | [Raise the context window](#context-window), or try a model that is better at tools |
| `401 unauthorized` | The tool's key must equal `ALLROUTER_TOKEN` |
| `429 local_overloaded` | Local servers are busy and the cloud isn't allowed. Raise `-local-max-concurrency`, set `-local-queue-wait`, or add a key |
| `429 cloud_budget_exhausted` | The daily limit is reached |
| `403` in a browser app | Set a token and give it to the app as its API key; without one, other websites are refused |
| `address already in use` | AllRouter is already running, or choose another port with `-listen 127.0.0.1:8484` |
