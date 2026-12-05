# sanyallm

Telegram bot that forwards questions to a local
[llama-server](https://github.com/ggml-org/llama.cpp) instance through its
OpenAI-compatible `/v1/chat/completions` API. It keeps short per-chat and
per-persona histories, adds Telegram context (author, reply chain, recent
messages), can post stickers and emoji reactions, and optionally answers
schedule questions from the unofficial my.itmo.ru API.

## Requirements

- Python 3.13+ (or Nix)
- [uv](https://docs.astral.sh/uv/) for local development
- A running llama-server with an OpenAI-compatible endpoint
- A Telegram bot token from [@BotFather](https://t.me/BotFather)

## Setup

```sh
uv sync
cp .env.example .env   # edit it, then the bot loads it automatically
uv run sanyallm
```

The bot reads `.env` from the current directory at startup (override with
`DOTENV_FILE`). Real environment variables take precedence over `.env`, so
`set -a; . ./.env; set +a` is also supported but not required.

With Nix:

```sh
nix develop
uv sync
uv run sanyallm

# or build/run the packaged app directly
nix run
```

## Configuration

All configuration is read from environment variables. Nothing sensitive is
stored in the repository.

| Variable | Required | Description |
| --- | --- | --- |
| `TELEGRAM_BOT_TOKEN` | yes | Bot token from @BotFather. |
| `ALLOWED_USER_IDS` | yes | Comma-separated Telegram numeric user IDs allowed to use the bot. Use `*` to allow everyone. The bot refuses to start if unset. |
| `LLAMA_SERVER_URL` | no | Chat completions endpoint. Default: `http://127.0.0.1:8888/v1/chat/completions`. |
| `DEFAULT_SYSTEM_PROMPT` | no | Fallback system prompt when `prompts/default.txt` is missing. Default: `You are a helpful assistant.` |
| `PROMPTS_DIR` | no | Directory with one `<persona>.txt` per persona. Default: `./prompts`. |
| `PERSONAS` | no | JSON object mapping persona keys to display names, e.g. `{"friend": "друга"}`. Each key enables `/ask_<key>` and reads `prompts/<key>.txt`. |
| `USER_NAMES` | no | JSON object mapping Telegram IDs to display names, e.g. `{"123456789": "Alice"}`. |
| `STICKERS_FILE` | no | Path to a saved `getStickerSet` response. Default: `./stickers.json`. |
| `ITMO_ISU_USERNAME` / `ITMO_ISU_PASSWORD` | no | ITMO.ID credentials; enables the live schedule tool for the default persona. |
| `ITMO_ACCESS_TOKEN` | no | Alternative to username/password: a Bearer token from a my.itmo.ru session. |

Example:

```sh
export TELEGRAM_BOT_TOKEN="123456:replace-me"
export ALLOWED_USER_IDS="123456789,987654321"
export LLAMA_SERVER_URL="http://127.0.0.1:8888/v1/chat/completions"
export PERSONAS='{"friend": "друга"}'
export USER_NAMES='{"123456789": "Alice"}'
```

### Prompts

Create `prompts/default.txt` to customize the main persona. Additional
personas are enabled through `PERSONAS` and read `prompts/<key>.txt`:

```text
prompts/
├── default.txt   # /ask, /complete, plain messages
└── friend.txt    # /ask_friend
```

`prompts/` and `stickers.json` are gitignored: keep personal prompt text and
sticker IDs out of version control.

### Stickers

Save the JSON response of

```text
https://api.telegram.org/bot<YOUR_BOT_TOKEN>/getStickerSet?name=<short_name>
```

as `stickers.json`. About 35% of replies then get a sticker from that set.
Without the file, sticker replies are disabled.

## llama-server

The bot does not manage the model server. A reasonable local invocation:

```sh
llama-server -m model.gguf -c 32768 -np 2 --cache-reuse 256 \
    -fa on --cache-type-k q8_0 --cache-type-v q8_0
```

`-c` is the total context shared across the `-np` slots. The bot leaves
`id_slot` at auto (`-1`), so llama-server selects and evicts slots by prompt
similarity and LRU.

## Commands

| Command | Behavior |
| --- | --- |
| `/ask <text>` | Ask with the default persona. |
| `/alo_nahui <text>` | Alias for `/ask`. |
| `/complete <text>` | Continue a fragment instead of answering it as a question. |
| `/ask_<persona> <text>` | Ask with a configured persona; the answer is quoted. |
| `/start` | Show the command list. |
| `/reset` | Clear this chat's history for all personas. |
| `/system [persona] <text>` | Set a chat-local system prompt override. |

Plain text is treated like `/ask`. In groups, plain text is only answered when
the bot is mentioned or the message replies to the bot. Replying to any message
with a command includes that message in the prompt as a dialog.

## Development

```sh
uv run ruff check .
uv run ruff format --check .
nix build
```

## Notes

- Conversation history and overrides live in memory and are lost on restart.
- The my.itmo.ru client is unofficial and may break if the API changes. It is
  only enabled when ITMO credentials are configured, and it is never required
  for the core bot.
- Never commit `.env`, prompt files, sticker dumps, or Telegram/ITMO
  credentials.
