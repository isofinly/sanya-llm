# sanyallm

Telegram bot that forwards questions to a local
[llama-server](https://github.com/ggml-org/llama.cpp) instance through its
OpenAI-compatible `/v1/chat/completions` API. It keeps short per-chat and
per-persona histories, adds Telegram context (author, reply chain, recent
messages), passes photos and voice/audio messages as multimodal content, can
synthesize voice replies with OmniVoice, can post stickers and emoji
reactions, and optionally answers schedule questions from the unofficial
my.itmo.ru API.

## Requirements

- Python 3.13+ (or Nix)
- [uv](https://docs.astral.sh/uv/) for local development
- A running llama-server with an OpenAI-compatible endpoint
- A Telegram bot token from [@BotFather](https://t.me/BotFather)
- `ffmpeg` for voice/audio input and voice replies
- Optional: [OmniVoice](https://github.com/k2-fsa/OmniVoice) (`omnivoice-infer`)
  for synthesized voice replies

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
| `FFMPEG_BIN` | no | ffmpeg binary used to decode Telegram audio and encode OmniVoice WAV to OGG/Opus. Default: `ffmpeg`. |
| `VOICE_REPLIES` | no | Set to `1`/`true`/`on` to enable voice replies by default in every chat. Default: off; `/voice on` enables per chat. |
| `OMNIVOICE_CMD` | no | OmniVoice inference command. Default: `omnivoice-infer`. Point it at a wrapper or absolute path if OmniVoice lives in another environment. |
| `OMNIVOICE_MODEL` | no | OmniVoice model ID or local path. Default: `k2-fsa/OmniVoice`. |
| `OMNIVOICE_REF_AUDIO` | no | Reference clip for voice cloning, ideally 3-10s of clean speech as 24 kHz mono WAV. Empty disables cloning. |
| `OMNIVOICE_REF_TEXT` | no | Exact transcript of `OMNIVOICE_REF_AUDIO`. If empty, OmniVoice auto-transcribes with Whisper, which downloads and loads a separate ASR model. |
| `OMNIVOICE_INSTRUCT` | no | Default voice-design attributes. Default: `male, very low pitch, russian accent` (`russian accent` only affects English speech; Russian text is already synthesized in Russian). Set it empty for auto voice. When `OMNIVOICE_REF_AUDIO` is set, this default is dropped so the clone is not overridden; an explicit value is still passed alongside the reference. |
| `OMNIVOICE_DEVICE` | no | Device passed to OmniVoice (`mps`, `cuda:0`, `cpu`, ...). Empty means auto-detect. |
| `OMNIVOICE_ARGS` | no | Extra `omnivoice-infer` flags as one string, e.g. `--num_step=16 --speed=1.1`. |
| `OMNIVOICE_TIMEOUT` | no | Seconds to wait for one OmniVoice render. Default: `300`. |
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

### Images, audio, and voice replies

Send a photo, voice note, audio file, or an image/audio document (in private,
or as a reply to the bot / with an @mention in groups). Captions become the
prompt; media without a caption gets a small generic prompt. The bot builds
OpenAI-compatible content parts for llama-server:

- photos and image documents -> `image_url` with a base64 data URI;
- voice notes and audio files -> `input_audio` with 16 kHz mono WAV produced by
  `ffmpeg` (Telegram voice is OGG/Opus, which llama.cpp cannot decode).

Multimodal input requires llama-server to load a projector (`--mmproj`, see
below) and a model that actually supports the modality.

Voice replies use [OmniVoice](https://github.com/k2-fsa/OmniVoice) as an
external CLI, so the bot does not depend on torch:

```sh
# in any environment where you want OmniVoice to live
uv tool install omnivoice      # or: pip install omnivoice
```

Then enable them per chat:

```text
/voice on
/voice female, low pitch, british accent
/voice male, elderly, low pitch, whisper
/voice off
/voice reset
```

`<instruct>` is OmniVoice's Voice Design syntax: gender, age, pitch, style
(`whisper`), English accent, and Chinese dialect are freely combinable. The
text generated by the LLM is forwarded to OmniVoice verbatim, so Fine-grained
Control also works end-to-end: non-verbal tags like `[laughter]` / `[sigh]`,
pinyin tone corrections such as `ZHE2`, and CMU phonemes in brackets such as
`[B EY1 S]`. The bot sends the result with Telegram's `sendVoice` method
(OGG/Opus voice bubble), and the normal text answer is still sent. Voice
replies are enabled only when `omnivoice-infer` (or `OMNIVOICE_CMD`) resolves.

#### Voice cloning

Voice cloning needs a short reference clip and its exact transcript. Longer
references slow inference and can hurt similarity, so cut 3-10 seconds. The
working tree has `sample_ref.wav`, a normalized 10-second 24 kHz mono clip made
from `sample.ogg`; transcribe that clip and set both variables:

```sh
# Recreate the clip from any source (Telegram OGG/Opus works):
ffmpeg -ss 0 -t 10 -i sample.ogg \
  -af loudnorm=I=-16:TP=-1.5:LRA=11 \
  -ar 24000 -ac 1 -c:a pcm_s16le sample_ref.wav

export OMNIVOICE_REF_AUDIO=sample_ref.wav
export OMNIVOICE_REF_TEXT='Exact transcript of those 10 seconds.'
```

`OMNIVOICE_REF_TEXT` must describe the trimmed clip, not the full original.
Omitting it makes OmniVoice load Whisper to auto-transcribe the reference,
which adds a model download and latency. When cloning is configured, `/voice`
reports the reference and the default voice-design instruct is not passed;
`/voice <instruct>` still adds attributes, and OmniVoice lets the reference
win where the two conflict. `/voice off` disables voice replies but keeps the
reference configured.

Set `VOICE_REPLIES=on` to default new chats to voice, and `OMNIVOICE_INSTRUCT`
for the default voice design. `OMNIVOICE_DEVICE=mps` is typical on Apple
Silicon.

#### Apple Silicon latency

OmniVoice auto-selects `mps` (`get_best_device()` prefers CUDA > XPU > MPS >
CPU) and the CLI loads the model as `float16`, which is the project's
recommended Mac configuration. Still expect a slow first voice reply:

- Every reply runs a fresh `omnivoice-infer` process, so the model, audio
  tokenizer, and MPS kernels are loaded/warmed every time. There is no
  persistent OmniVoice server in the bot.
- On MPS, OmniVoice pins its Higgs audio tokenizer to the CPU. Moving it to
  MPS is much faster on torch 2.8 (reported ~6x tokenizer speedup in
  [#279](https://github.com/k2-fsa/OmniVoice/issues/279)), but is not merged
  upstream.
- `--num_step` defaults to 32 diffusion steps. `OMNIVOICE_ARGS=--num_step=16`
  roughly halves generation time at some quality cost. `--speed` changes
  pacing, not step count.
- If output is garbled rather than merely slow, the known MPS workaround is
  `dtype=torch.float32` plus eager attention
  ([#172](https://github.com/k2-fsa/OmniVoice/issues/172)); the CLI does not
  expose either flag.

Check the bot log for `OmniVoice: Loading model ... on mps` (the wrapper now
surfaces the first stderr lines) and the measured `OmniVoice: ... in N s`
line. If that line says `cpu`, the OmniVoice Python environment was built
without MPS:

```sh
python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"
```

## llama-server

The bot does not manage the model server. A reasonable local invocation:

```sh
llama-server -m model.gguf --mmproj mmproj.gguf \
    -c 32768 -np 1 --cache-reuse 256 \
    -fa on --cache-type-k q8_0 --cache-type-v q8_0
```

`--mmproj` is required for images/audio; omit it only for a text-only setup.
The bot runs a single shared slot: requests pin `id_slot: 0`, and `-np 1` gives
the whole `-c` context to that slot. There is no per-user/per-persona slot
separation; `cache_prompt` reuses the prefix of the chat that spoke last.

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
| `/voice [on\|off\|reset\|<instruct>]` | Enable/disable OmniVoice replies and set voice-design attributes for this chat. |

Plain text, photos, voice notes, and audio/image files are treated like
`/ask`. In groups, they are only answered when the bot is mentioned or the
message replies to the bot. Replying to any message with a command includes
that message in the prompt as a dialog; replying to media attaches it to the
request.

## Development

```sh
uv run ruff check .
uv run ruff format --check .
nix build
```

## Notes

- Conversation history and overrides live in memory and are lost on restart.
- Images/audio require llama-server's `--mmproj`; voice replies additionally
  require `omnivoice-infer` and `ffmpeg`. Missing optional pieces never break
  text replies: the bot logs the failure and answers with text only.
- The my.itmo.ru client is unofficial and may break if the API changes. It is
  only enabled when ITMO credentials are configured, and it is never required
  for the core bot.
- Never commit `.env`, prompt files, sticker dumps, or Telegram/ITMO
  credentials.
