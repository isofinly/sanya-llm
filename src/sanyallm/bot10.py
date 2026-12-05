#!/usr/bin/env python3
"""Telegram bot backed by a local llama-server (OpenAI-compatible API).

The bot keeps short per-chat/per-persona histories, enriches prompts with
Telegram context (author, reply chain, recent messages), optionally adds
stickers and emoji reactions, and can query the unofficial my.itmo.ru
schedule API when ITMO credentials are configured.

Run `uv run sanyallm` (see README.md for configuration and llama-server
setup). No credentials are stored in this file; everything sensitive comes
from environment variables.
"""

import asyncio
import functools
import hashlib
import html
import json
import logging
import os
import re
import time
import urllib.parse
import uuid
from base64 import urlsafe_b64encode
from collections import defaultdict, deque
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
from telegram import Update
from telegram.constants import ChatAction, ParseMode
from telegram.error import BadRequest
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)
from telegram.helpers import escape_markdown

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def _load_dotenv(path: Path) -> None:
    """Load KEY=VALUE pairs from a .env file without overriding real env vars.

    Supports `export KEY=value`, blank lines, comments, and single- or
    double-quoted values. Missing files are ignored.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return

    for lineno, line in enumerate(lines, 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, sep, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if not sep or not key:
            logger.warning("Ignoring malformed %s line %d", path, lineno)
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        os.environ.setdefault(key, value)


_load_dotenv(Path(os.environ.get("DOTENV_FILE", ".env")))

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
LLAMA_SERVER_URL = os.environ.get(
    "LLAMA_SERVER_URL", "http://127.0.0.1:8888/v1/chat/completions"
)

# Used when prompts/default.txt (or a persona file) does not exist.
DEFAULT_SYSTEM_PROMPT = os.environ.get(
    "DEFAULT_SYSTEM_PROMPT", "You are a helpful assistant."
)

PROMPTS_DIR = Path(os.environ.get("PROMPTS_DIR") or Path.cwd() / "prompts")
STICKERS_FILE = Path(os.environ.get("STICKERS_FILE") or Path.cwd() / "stickers.json")
STICKER_CHANCE = 0.35  # fraction of replies that get a sticker follow-up

# Emoji reactions the bot may randomly slap on *any* message in a chat it's
# in (not just messages directed at it). These must be from Telegram's fixed
# set of allowed reaction emoji (see https://core.telegram.org/bots/api#reactiontypeemoji).
REACTION_EMOJIS = [
    "🔥",  # fire
    "👍",  # like
    "👎",  # dislike
    "😂",  # giggle
    "😢",  # cry
    "🤡",  # clown
    "😡",  # angry
    "💯",  # 100
    "🗿",  # moai
    "🤷",  # shrug
]
REACTION_CHANCE = 0.0989  # ~10% of messages get a reaction (content-hash based)


# "Buddy" personas for the /ask_<name> commands, configured as JSON in the
# PERSONAS env var: {"tolya": "Толю", "roma": "Рому"}. Key -> display name
# used in "Спросил своего кореша $NAME, вот что он ответил:". Each key also
# maps to prompts/<key>.txt for its system prompt. Empty by default.
def _parse_personas(raw: str) -> dict[str, str]:
    raw = raw.strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        logger.error("PERSONAS is not valid JSON; buddy personas disabled")
        return {}
    if not isinstance(data, dict):
        logger.error("PERSONAS must be a JSON object; buddy personas disabled")
        return {}
    personas: dict[str, str] = {}
    for key, value in data.items():
        key = str(key)
        if not re.fullmatch(r"[a-z0-9_]+", key):
            logger.warning("Ignoring invalid persona key %r", key)
            continue
        personas[key] = str(value)
    return personas


PERSONA_DISPLAY_NAMES = _parse_personas(os.environ.get("PERSONAS", ""))

# "default" is the persona used by /ask, /complete, and plain-text messages.
ALL_PERSONA_KEYS = {"default", *PERSONA_DISPLAY_NAMES.keys()}

# Only ever ~1-2 people using the bot concurrently, and there's plenty of
# headroom (model weights are ~4.5GiB), so there's no need to pin personas to
# fixed slots. Just run llama-server with -np 2 and let its default automatic
# slot selection do the work: it matches an incoming prompt against existing
# slots by prefix similarity, and when a persona doesn't match anything
# already cached (e.g. a "3rd" distinct conversation shows up), it evicts the
# least-recently-used slot on its own. That's the LRU behavior we want, so
# id_slot is left as -1 (auto) below - no PERSONA_SLOT mapping needed.
#   llama-server -m model.gguf -c 32768 -np 2 --cache-reuse 256 \
#       -fa on --cache-type-k q8_0 --cache-type-v q8_0

# Prepended to the default system prompt when /complete is used, instructing the
# model to continue/fill in the given fragment instead of answering it as a question.
COMPLETE_INSTRUCTION_RU = (
    "Тебе дан обрывок текста или сообщение с пропусками. "
    "Не отвечай на него как на вопрос — продолжи текст с того места, где он "
    "обрывается, или заполни пропуски так, чтобы получился связный, логично "
    "продолженный текст в том же стиле и тоне."
)

MAX_HISTORY_MESSAGES = 4  # messages kept per chat/persona, trimmed beyond this
REQUEST_TIMEOUT = 120.0  # seconds, local generation can be slow

# Recent chat ring buffer: how many messages of the whole chat to keep and how
# many chars of each message to store in it.
RECENT_MESSAGES_MAXLEN = 30
RECENT_MESSAGE_MAX_CHARS = 300


def _parse_allowed_user_ids(raw: str) -> tuple[set[int], bool]:
    """Parse ALLOWED_USER_IDS: comma/space-separated IDs, or "*" for everyone.

    The legacy "user<id>" prefix is accepted. Returns (ids, allow_all)."""
    raw = raw.strip()
    if raw == "*":
        return set(), True
    ids: set[int] = set()
    for part in re.split(r"[\s,]+", raw):
        part = part.removeprefix("user")
        if part.isdigit():
            ids.add(int(part))
        elif part:
            logger.warning("Ignoring invalid ALLOWED_USER_IDS entry %r", part)
    return ids, False


# Whitelist of Telegram numeric user IDs allowed to use this bot. Set
# ALLOWED_USER_IDS="*" to let anyone use it. Empty means nobody (the bot
# refuses to start and tells you to configure it).
ALLOWED_USER_IDS, ALLOW_ALL_USERS = _parse_allowed_user_ids(
    os.environ.get("ALLOWED_USER_IDS", "")
)


def _parse_user_names(raw: str) -> dict[int, str]:
    """Parse USER_NAMES as a JSON object of Telegram ID -> display name."""
    raw = raw.strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        logger.error("USER_NAMES is not valid JSON; using Telegram profile names")
        return {}
    if not isinstance(data, dict):
        logger.error("USER_NAMES must be a JSON object; using Telegram profile names")
        return {}
    names: dict[int, str] = {}
    for key, value in data.items():
        try:
            names[int(key)] = str(value)
        except (TypeError, ValueError):
            logger.warning("Ignoring invalid USER_NAMES key %r", key)
    return names


# User ID -> display name mapping, used for the "=== Telegram context ==="
# block and for naming authors in the reply dialog / recent-chat buffer.
# Unknown IDs fall back to the Telegram profile name, then "User<id>".
USER_NAMES = _parse_user_names(os.environ.get("USER_NAMES", ""))


def resolve_display_name(user) -> str:
    """Best-effort display name for a Telegram User object: USER_NAMES first,
    then the Telegram profile name (first+last or username)."""
    if user is None:
        return "Unknown"
    if user.id in USER_NAMES:
        return USER_NAMES[user.id]
    full_name = " ".join(filter(None, [user.first_name, user.last_name])).strip()
    return full_name or user.username or f"User{user.id}"


def restricted(handler):
    """Only allow users in ALLOWED_USER_IDS (or anyone when it is "*").

    Unauthorized messages are silently ignored and logged."""

    @functools.wraps(handler)
    async def wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE):
        user = update.effective_user
        if user is None or (not ALLOW_ALL_USERS and user.id not in ALLOWED_USER_IDS):
            logger.info(
                "Ignoring message from unauthorized user %s",
                user.id if user else None,
            )
            return
        return await handler(update, context)

    return wrapper


# Frames cycled through on the placeholder "generating..." message while we wait
# for llama-server, similar to a CLI spinner. Edited in place, no streaming.
GENERATING_FRAMES = [
    "⏳ вот как могу переформулировать ваш ответ:",
    "⏳ ой стоп, багнуло  ...",
    "⏳ хз, тормозит чё-то  ...",
    "⏳ постараюсь быстро  ...",
    "⏳ всё, почти оттащил  ...",
    "⏳ дайте минут 5  ...",
    "⏳ я скоро, правда  ...",
    "⏳ кринж, но работает  ...",
    "⏳ пельмени закипают — я тут  ...",
    "⏳ пофиг, кидаю так  ...",
    "⏳ короч, отправляю щас...",
    "⏳ выхожу ща  ...",
    "⏳ короч, секунду  ...",
    "⏳ я у компа, не спеши  ...",
    "⏳ мб минутка и будет  ...",
    "⏳ щас допишу  ...",
    "⏳ жесть, почти готово  ...",
    "⏳ потом добью  ...",
    "⏳ не дёргай, ща соберу мысль  ...",
    "⏳ тиха тиха, грузится  ...",
    "⏳ ладно, ещё чутка...",
    "⏳ словил авоську эксепшенов...",
]
GENERATING_FRAME_INTERVAL = 3.2  # seconds between placeholder edits

# ---------------------------------------------------------------------------
# In-memory per-chat state:
# {chat_id: {
#     "system_overrides": {persona: str},
#     "history": {persona: [ {role, content}, ... ]},
#     "recent_messages": deque(maxlen=RECENT_MESSAGES_MAXLEN),
# }}
# ---------------------------------------------------------------------------

chat_state = defaultdict(
    lambda: {
        "system_overrides": {},
        "history": defaultdict(list),
        "recent_messages": deque(maxlen=RECENT_MESSAGES_MAXLEN),
    }
)


# ---------------------------------------------------------------------------
# File-based system prompts
# ---------------------------------------------------------------------------


def load_persona_prompt(persona: str) -> str:
    """Read prompts/<persona>.txt. Falls back to DEFAULT_SYSTEM_PROMPT if the
    file doesn't exist or can't be read."""
    path = PROMPTS_DIR / f"{persona}.txt"
    try:
        text = path.read_text(encoding="utf-8").strip()
        if text:
            return text
    except OSError:
        pass
    logger.debug(
        "No prompt file found for persona %r at %s, using fallback.", persona, path
    )
    return DEFAULT_SYSTEM_PROMPT


def get_effective_system(chat_id: int, persona: str) -> str:
    """Chat-specific /system override takes priority over the prompt file."""
    override = chat_state[chat_id]["system_overrides"].get(persona)
    if override is not None:
        return override
    return load_persona_prompt(persona)


# ---------------------------------------------------------------------------
# Stickers
# ---------------------------------------------------------------------------


def load_stickers() -> list[str]:
    """Load file_ids from a saved getStickerSet response."""
    try:
        with STICKERS_FILE.open("r", encoding="utf-8") as f:
            data = json.load(f)
        stickers = data.get("result", {}).get("stickers", [])
        file_ids = [s["file_id"] for s in stickers if "file_id" in s]
        if file_ids:
            logger.info("Loaded %d stickers from %s", len(file_ids), STICKERS_FILE)
        return file_ids
    except (OSError, json.JSONDecodeError, AttributeError):
        logger.debug(
            "Could not load stickers from %s, sticker replies disabled.",
            STICKERS_FILE,
        )
        return []


STICKER_FILE_IDS = load_stickers()


def pick_sticker_for_reply(reply_text: str) -> str | None:
    """Deterministically decide (based on a hash of the reply) whether this
    reply gets a sticker (~35% of the time), and if so which one."""
    if not STICKER_FILE_IDS:
        return None
    digest = hashlib.sha256(reply_text.encode("utf-8")).hexdigest()
    hash_int = int(digest, 16)
    if (hash_int % 100) >= int(STICKER_CHANCE * 100):
        return None
    return STICKER_FILE_IDS[hash_int % len(STICKER_FILE_IDS)]


def pick_reaction_for_message(message_text: str) -> str | None:
    """Deterministically decide (based on a hash of the message content)
    whether this message gets an emoji reaction (~10% of the time), and if so
    which one. Salted differently from pick_sticker_for_reply's hash so the
    two random-ish decisions don't move in lockstep for the same text."""
    if not message_text:
        return None
    digest = hashlib.sha256(("react:" + message_text).encode("utf-8")).hexdigest()
    hash_int = int(digest, 16)
    if (hash_int % 100) >= int(REACTION_CHANCE * 100):
        return None
    return REACTION_EMOJIS[hash_int % len(REACTION_EMOJIS)]


def format_as_quote(reply: str) -> str:
    """Format reply as a MarkdownV2 blockquote."""
    escaped = escape_markdown(reply, version=2)
    lines = escaped.split("\n")
    return "\n".join(f">{line}" for line in lines)


# ---------------------------------------------------------------------------
# Telegram context / reply dialog / recent chat buffer
# ---------------------------------------------------------------------------

REPLY_CONTEXT_MAX_CHARS = 2000  # truncate very long quoted messages


# --- Feature 1: structured info about the current message --------------------


def _previous_chat_message(chat_id: int) -> str | None:
    """Return the second-to-last ring-buffer entry (the message before the
    current one). The current ask is already recorded by record_message in
    handler group -1, so recent[-1] is 'now' and recent[-2] is 'previous'."""
    recent = chat_state[chat_id]["recent_messages"]
    if len(recent) < 2:
        return None
    return recent[-2]


def build_telegram_context(update: Update, chat_id: int | None = None) -> str:
    """Build the '=== Telegram context ===' block appended after the persona
    prompt (see query_llama_server). Facts the model must treat as ground
    truth for questions like 'как меня зовут?' / 'кто писал до этого?'.

    Uses resolve_display_name (USER_NAMES, then Telegram profile), not the
    bare get_user_name fallback to User<id>. Example:

        === Telegram context ===
        Это факты о чате. Если спрашивают имя собеседника или кто писал
        прошлым сообщением — отвечай по этим данным. Не притворяйся, что
        не знаешь.

        Текущее сообщение:
        - Автор: Иван
        - User ID: 299130536
        - Чат: "Флудилка"
        - Тип: group
        - Время: 18:24
        - Это ответ на сообщение от Рома
        - Прошлое сообщение в чате: Роман: ну чё там

        =========================
    """
    chat = update.effective_chat
    message = update.message
    user = update.effective_user
    user_id = user.id if user else None
    author_name = resolve_display_name(user)

    chat_title = None
    if chat is not None:
        if chat.type == "private":
            chat_title = author_name
        else:
            chat_title = chat.title or chat.username or f"Chat {chat.id}"
    chat_type = chat.type if chat else None
    time_str = message.date.strftime("%H:%M") if message and message.date else None

    lines = [
        "=== Telegram context ===",
        "Это факты о чате прямо сейчас. Если спрашивают «как меня зовут», "
        "«кто я», «от кого прошлое сообщение», «кто написал» — отвечай по "
        "этим строкам и блоку последних сообщений. Не отмазывайся что не "
        "помнишь и не выдумывай другое имя.",
        "",
        "Текущее сообщение:",
    ]
    lines.append(f"- Автор (тебя сейчас спрашивает): {author_name}")
    lines.append(f"- User ID: {user_id}")
    if chat_title:
        lines.append(f'- Чат: "{chat_title}"')
    if chat_type:
        lines.append(f"- Тип: {chat_type}")
    if time_str:
        lines.append(f"- Время: {time_str}")

    replied = message.reply_to_message if message else None
    if replied is not None:
        if replied.from_user and replied.from_user.is_bot:
            lines.append("- Это ответ на сообщение от бота")
        elif replied.from_user is not None:
            lines.append(
                f"- Это ответ на сообщение от {resolve_display_name(replied.from_user)}"
            )
        else:
            lines.append("- Это ответ на сообщение")

    if chat_id is not None:
        prev = _previous_chat_message(chat_id)
        if prev:
            lines.append(f"- Прошлое сообщение в чате: {prev}")
        else:
            lines.append("- Прошлого сообщения в буфере нет (чат только начался)")

    lines.append("")
    lines.append("=========================")
    return "\n".join(lines)


# --- Feature 2: dialog-style representation of replies -----------------------


def _plural_ru(n: int, one: str, few: str, many: str) -> str:
    """Russian pluralization: 1 -> one, 2-4 -> few, 5+ -> many."""
    n = abs(n) % 100
    n1 = n % 10
    if 10 < n < 20:
        return many
    if 1 < n1 < 5:
        return few
    if n1 == 1:
        return one
    return many


def _format_gap(seconds: int) -> str:
    """Human-readable Russian time gap, e.g. '14 секунд', '3 минуты', '2 часа'."""
    if seconds < 60:
        return f"{seconds} {_plural_ru(seconds, 'секунду', 'секунды', 'секунд')}"
    minutes = seconds // 60
    if minutes < 60:
        return f"{minutes} {_plural_ru(minutes, 'минуту', 'минуты', 'минут')}"
    hours = minutes // 60
    return f"{hours} {_plural_ru(hours, 'час', 'часа', 'часов')}"


def build_reply_dialog(update: Update, current_text: str) -> str | None:
    """If this message is a Telegram reply, build a dialog-style block with the
    original author, their text, the time gap, and the current reply. Example:

        Роман написал:

        "Ты опять сервер положил?"

        Через 14 секунд Толя ответил:

        "нет"

    Returns None when this isn't a reply (or the replied message has no text)."""
    message = update.message
    replied = message.reply_to_message if message else None
    if replied is None:
        return None

    quoted_text = replied.text or replied.caption
    if not quoted_text:
        return None
    quoted_text = quoted_text.strip()
    if not quoted_text:
        return None
    if len(quoted_text) > REPLY_CONTEXT_MAX_CHARS:
        quoted_text = quoted_text[:REPLY_CONTEXT_MAX_CHARS] + "…"

    author = resolve_display_name(replied.from_user)
    current_author = resolve_display_name(update.effective_user)

    gap_prefix = ""
    if replied.date and message.date:
        gap = int((message.date - replied.date).total_seconds())
        if gap > 0:
            gap_prefix = f"Через {_format_gap(gap)} "

    lines = [
        f"{author} написал:",
        "",
        f'"{quoted_text}"',
        "",
        f"{gap_prefix}{current_author} ответил:",
    ]

    current_text = (current_text or "").strip()
    if current_text:
        if len(current_text) > REPLY_CONTEXT_MAX_CHARS:
            current_text = current_text[:REPLY_CONTEXT_MAX_CHARS] + "…"
        lines.extend(["", f'"{current_text}"'])

    return "\n".join(lines)


# --- Feature 3: ring buffer of recent chat messages --------------------------


def record_chat_message(chat_id: int, name: str, text: str) -> None:
    """Append one entry ('Name: text') to the chat's recent-messages ring buffer.
    Long messages are truncated so the buffer doesn't blow up the context."""
    text = (text or "").strip()
    if not text or not name:
        return
    if len(text) > RECENT_MESSAGE_MAX_CHARS:
        text = text[:RECENT_MESSAGE_MAX_CHARS].rstrip() + "…"
    chat_state[chat_id]["recent_messages"].append(f"{name}: {text}")


def build_recent_messages_block(chat_id: int) -> str | None:
    """Format the chat's recent-message ring buffer as a block for the system
    prompt. Returns None if the buffer is empty."""
    recent = chat_state[chat_id]["recent_messages"]
    if not recent:
        return None
    lines = ["=== Последние сообщения чата ===", ""]
    lines.extend(list(recent))
    lines.append("")
    lines.append("===============================")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# ITMO schedule integration (unofficial my.itmo.ru client + tool loop)
#
# Auth is Keycloak (ITMO.ID) with PKCE, the same flow as
# https://github.com/iburakov/my-itmo-ru-to-ical — there is no public SDK.
# Credentials come from env and are never logged:
#
#     ITMO_ISU_USERNAME / ITMO_ISU_PASSWORD  — preferred, token is refreshed
#     ITMO_ACCESS_TOKEN                      — fallback Bearer (cookie / pasted)
#
# The default persona gets a `get_itmo_schedule` tool when credentials are
# configured. llama-server accepts a `tools` array on /v1/chat/completions.
# Some Qwen templates emit XML `<tool_call>` in content instead of structured
# `tool_calls`; both are handled. Bot history stays final user/assistant turns
# only — tool traces are not persisted.
# ---------------------------------------------------------------------------

MOSCOW = ZoneInfo("Europe/Moscow")

_CLIENT_ID = "student-personal-cabinet"
_REDIRECT_URI = "https://my.itmo.ru/login/callback"
_PROVIDER = "https://id.itmo.ru/auth/realms/itmo"
_API_BASE = "https://my.itmo.ru/api"

_FORM_ACTION_REGEX = re.compile(
    rf'"loginAction":\s*"(?P<action>{re.escape(_PROVIDER)}[^"]*)"',
    re.DOTALL,
)

_MAX_RANGE_DAYS = 14
_TOKEN_TTL_SEC = 50 * 60
_SCHEDULE_TTL_SEC = 15 * 60
_HTTP_TIMEOUT = 30.0

MAX_TOOL_ROUNDS = 3
TOOL_NAME = "get_itmo_schedule"

_TOOL_CALL_JSON_RE = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*</tool_call>",
    re.DOTALL,
)
_TOOL_CALL_XML_RE = re.compile(
    r"<tool_call>\s*<function=(?P<name>[\w.-]+)>\s*(?P<body>.*?)</function>\s*</tool_call>",
    re.DOTALL,
)
_PARAM_RE = re.compile(
    r"<parameter=(?P<key>[\w.-]+)>\s*(?P<value>.*?)\s*</parameter>",
    re.DOTALL,
)


class ItmoError(Exception):
    """Raised for auth / API failures that the harness turns into tool text."""


def moscow_today() -> str:
    return datetime.now(MOSCOW).date().isoformat()


def itmo_configured() -> bool:
    token = _env_token()
    user = os.environ.get("ITMO_ISU_USERNAME", "").strip()
    password = os.environ.get("ITMO_ISU_PASSWORD", "")
    return bool(token or (user and password))


def itmo_tools_enabled() -> bool:
    return itmo_configured()


def _env_token() -> str | None:
    raw = os.environ.get("ITMO_ACCESS_TOKEN", "").strip()
    if not raw:
        return None
    if raw.lower().startswith("bearer "):
        raw = raw[7:].strip()
    return raw or None


def _generate_code_verifier() -> str:
    raw = urlsafe_b64encode(os.urandom(40)).decode("utf-8")
    return re.sub("[^a-zA-Z0-9]+", "", raw)


def _code_challenge(code_verifier: str) -> str:
    digest = hashlib.sha256(code_verifier.encode("utf-8")).digest()
    return urlsafe_b64encode(digest).decode("utf-8").replace("=", "")


def _parse_iso_date(value: str) -> date | None:
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def normalize_date_range(date_start: str, date_end: str | None) -> tuple[str, str]:
    """Validate YYYY-MM-DD, swap if inverted, clamp to _MAX_RANGE_DAYS."""
    start = _parse_iso_date((date_start or "").strip())
    end_raw = (date_end or date_start or "").strip()
    end = _parse_iso_date(end_raw) if end_raw else start
    if start is None or end is None:
        raise ItmoError("даты должны быть YYYY-MM-DD")
    if end < start:
        start, end = end, start
    if (end - start).days > _MAX_RANGE_DAYS:
        end = start + timedelta(days=_MAX_RANGE_DAYS)
    return start.isoformat(), end.isoformat()


def _weekday_ru(iso: str) -> str:
    parsed = _parse_iso_date(iso)
    if parsed is None:
        return "?"
    return ["пн", "вт", "ср", "чт", "пт", "сб", "вс"][parsed.weekday()]


def _short_building(building: str) -> str:
    lower = building.lower()
    if "ломоносова" in lower:
        return "Ломо"
    if "кронверк" in lower:
        return "ГК"
    if "песочн" in lower:
        return "Песочная"
    if "чайковск" in lower:
        return "Чайковского"
    if "биржев" in lower:
        return "Биржа"
    return building.strip()


def _lesson_subject(lesson: dict) -> str:
    for key in ("subject", "subject_title", "title", "discipline", "name"):
        value = lesson.get(key)
        if value:
            return str(value)
    return "Пара"


def _lesson_kind(lesson: dict) -> str:
    for key in ("type", "work_type", "work_type_name", "format", "type_name"):
        value = lesson.get(key)
        if value:
            return str(value)
    return ""


def _lesson_teacher(lesson: dict) -> str:
    for key in ("teacher_name", "teacher_fullname", "teacher"):
        value = lesson.get(key)
        if isinstance(value, dict):
            name = value.get("name") or value.get("fio")
            if name:
                return str(name)
        elif value:
            return str(value)
    teachers = lesson.get("teachers")
    if isinstance(teachers, list) and teachers:
        first = teachers[0]
        if isinstance(first, dict):
            return str(first.get("name") or first.get("fio") or "")
        return str(first)
    return ""


def format_schedule(payload: dict, date_start: str, date_end: str) -> str:
    """Turn my.itmo JSON into compact Russian text for the model."""
    days = payload.get("data")
    if days is None and isinstance(payload.get("result"), list):
        days = payload["result"]
    if not isinstance(days, list) or not days:
        if date_start == date_end:
            return f"{date_start} ({_weekday_ru(date_start)}): пар нет"
        return f"{date_start}–{date_end}: пар нет (или пустой ответ my.itmo)"

    lines: list[str] = []
    for day in days:
        if not isinstance(day, dict):
            continue
        day_date = str(day.get("date") or "")
        lessons = day.get("lessons") or []
        wd = _weekday_ru(day_date) if day_date else "?"
        header = f"{day_date} ({wd})" if day_date else "день без даты"
        if not lessons:
            lines.append(f"{header}: пар нет")
            continue
        lines.append(header)
        for lesson in lessons:
            if not isinstance(lesson, dict):
                continue
            time_start = lesson.get("time_start") or "?"
            time_end = lesson.get("time_end") or "?"
            kind = _lesson_kind(lesson)
            subject = _lesson_subject(lesson)
            building = _short_building(str(lesson.get("building") or ""))
            room = str(lesson.get("room") or lesson.get("auditorium") or "").strip()
            place = " ".join(p for p in (building, room) if p)
            teacher = _lesson_teacher(lesson)
            bits = [f"{time_start}–{time_end}"]
            if kind:
                bits.append(kind)
            bits.append(subject)
            extras = [p for p in (place, teacher) if p]
            row = " ".join(bits)
            if extras:
                row += " | " + " | ".join(extras)
            lines.append(f"- {row}")

    if not lines:
        return f"{date_start}–{date_end}: пар нет"
    return "\n".join(lines)


class ItmoClient:
    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._token: str | None = None
        self._token_expires_at: float = 0.0
        self._schedule_cache: dict[tuple[str, str], tuple[float, str]] = {}

    async def get_schedule_text(self, date_start: str, date_end: str) -> str:
        """Fetch and format personal schedule. Never raises — returns error text."""
        try:
            start, end = normalize_date_range(date_start, date_end)
        except ItmoError as e:
            return str(e)

        cache_key = (start, end)
        cached = self._schedule_cache.get(cache_key)
        now = time.monotonic()
        if cached and now - cached[0] < _SCHEDULE_TTL_SEC:
            return cached[1]

        try:
            payload = await self._fetch_raw(start, end)
            text = format_schedule(payload, start, end)
        except Exception:
            logger.exception("my.itmo schedule request failed")
            return "my.itmo не отвечает"

        self._schedule_cache[cache_key] = (now, text)
        return text

    async def _fetch_raw(self, date_start: str, date_end: str) -> dict:
        token = await self._get_token()
        async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT) as client:
            resp = await client.get(
                f"{_API_BASE}/schedule/schedule/personal",
                params={"date_start": date_start, "date_end": date_end},
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/json",
                },
            )
            if resp.status_code == 401:
                token = await self._get_token(force_refresh=True)
                resp = await client.get(
                    f"{_API_BASE}/schedule/schedule/personal",
                    params={"date_start": date_start, "date_end": date_end},
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Accept": "application/json",
                    },
                )
            if resp.status_code >= 400:
                logger.warning("my.itmo schedule HTTP %s", resp.status_code)
                raise ItmoError(f"my.itmo HTTP {resp.status_code}")
            return resp.json()

    async def _get_token(self, force_refresh: bool = False) -> str:
        async with self._lock:
            now = time.monotonic()
            if not force_refresh and self._token and now < self._token_expires_at:
                return self._token

            user = os.environ.get("ITMO_ISU_USERNAME", "").strip()
            password = os.environ.get("ITMO_ISU_PASSWORD", "")
            if user and password:
                try:
                    token = await self._login(user, password)
                    self._token = token
                    self._token_expires_at = now + _TOKEN_TTL_SEC
                    return token
                except Exception:
                    logger.exception("ITMO.ID login failed")
                    fallback = _env_token()
                    if fallback:
                        logger.warning("Falling back to ITMO_ACCESS_TOKEN")
                        self._token = fallback
                        self._token_expires_at = now + _TOKEN_TTL_SEC
                        return fallback
                    raise ItmoError("не удалось войти в ITMO.ID") from None

            env = _env_token()
            if env:
                self._token = env
                # Pasted tokens we cannot refresh; keep using until 401.
                self._token_expires_at = now + _TOKEN_TTL_SEC
                return env
            raise ItmoError("ITMO credentials not configured")

    async def _login(self, username: str, password: str) -> str:
        code_verifier = _generate_code_verifier()
        code_challenge = _code_challenge(code_verifier)
        async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT) as client:
            auth_resp = await client.get(
                f"{_PROVIDER}/protocol/openid-connect/auth",
                params={
                    "protocol": "oauth2",
                    "response_type": "code",
                    "client_id": _CLIENT_ID,
                    "redirect_uri": _REDIRECT_URI,
                    "scope": "openid",
                    "state": "im_not_a_browser",
                    "code_challenge_method": "S256",
                    "code_challenge": code_challenge,
                },
                follow_redirects=True,
            )
            auth_resp.raise_for_status()

            match = _FORM_ACTION_REGEX.search(auth_resp.text)
            if not match:
                raise ItmoError("Keycloak login form not found")
            form_action = html.unescape(match.group("action"))

            form_resp = await client.post(
                form_action,
                data={"username": username, "password": password},
                follow_redirects=False,
            )
            if form_resp.status_code != 302:
                raise ItmoError(f"Keycloak login failed ({form_resp.status_code})")

            location = form_resp.headers.get("Location", "")
            query = urllib.parse.parse_qs(urllib.parse.urlparse(location).query)
            codes = query.get("code")
            if not codes:
                raise ItmoError("No auth code in Keycloak redirect")
            auth_code = codes[0]

            token_resp = await client.post(
                f"{_PROVIDER}/protocol/openid-connect/token",
                data={
                    "grant_type": "authorization_code",
                    "client_id": _CLIENT_ID,
                    "redirect_uri": _REDIRECT_URI,
                    "code": auth_code,
                    "code_verifier": code_verifier,
                },
                follow_redirects=False,
            )
            token_resp.raise_for_status()
            data = token_resp.json()
            token = data.get("access_token")
            if not token:
                raise ItmoError("Keycloak response had no access_token")
            logger.info("Got a new ITMO.ID access token")
            return token


_itmo_client: ItmoClient | None = None


def get_client() -> ItmoClient:
    global _itmo_client
    if _itmo_client is None:
        _itmo_client = ItmoClient()
    return _itmo_client


def itmo_tools_schema() -> list[dict[str, Any]]:
    today = moscow_today()
    return [
        {
            "type": "function",
            "function": {
                "name": TOOL_NAME,
                "description": (
                    f"Живое расписание пар из my.itmo.ru. Сегодня {today} "
                    "(Europe/Moscow). Вызови, если спрашивают про пары, "
                    "расписание, куда идти на учёбу, когда следующая пара. "
                    "Не выдумывай пары — только факты из этого инструмента. "
                    "date_start и date_end — YYYY-MM-DD, включительно, "
                    "не длиннее двух недель."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "date_start": {
                            "type": "string",
                            "description": "Начало периода YYYY-MM-DD",
                        },
                        "date_end": {
                            "type": "string",
                            "description": (
                                "Конец периода YYYY-MM-DD (можно = date_start)"
                            ),
                        },
                    },
                    "required": ["date_start", "date_end"],
                },
            },
        }
    ]


def _message_text(message: dict) -> str:
    content = message.get("content")
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for piece in content:
            if isinstance(piece, str):
                parts.append(piece)
            elif isinstance(piece, dict) and piece.get("type") == "text":
                parts.append(piece.get("text") or "")
        return "".join(parts)
    return str(content)


def _parse_arguments(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _xml_tool_calls(text: str) -> list[dict]:
    calls: list[dict] = []
    for match in _TOOL_CALL_JSON_RE.finditer(text):
        try:
            payload = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        name = payload.get("name") or payload.get("function")
        args = payload.get("arguments") or payload.get("parameters") or {}
        if name:
            calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {
                        "name": str(name),
                        "arguments": (
                            args
                            if isinstance(args, str)
                            else json.dumps(args, ensure_ascii=False)
                        ),
                    },
                    "_from_xml": True,
                }
            )
    for match in _TOOL_CALL_XML_RE.finditer(text):
        name = match.group("name")
        args = {
            m.group("key"): m.group("value")
            for m in _PARAM_RE.finditer(match.group("body"))
        }
        calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
                "_from_xml": True,
            }
        )
    return calls


def extract_tool_calls(message: dict) -> list[dict]:
    structured = message.get("tool_calls") or []
    if structured:
        normalized: list[dict] = []
        for i, call in enumerate(structured):
            if not isinstance(call, dict):
                continue
            fn = call.get("function") or {}
            normalized.append(
                {
                    "id": call.get("id") or f"call_{i}",
                    "type": "function",
                    "function": {
                        "name": (fn.get("name") if isinstance(fn, dict) else None)
                        or call.get("name")
                        or "",
                        "arguments": (
                            fn.get("arguments") if isinstance(fn, dict) else None
                        )
                        or "{}",
                    },
                }
            )
        if any(c["function"]["name"] for c in normalized):
            return normalized

    text = _message_text(message)
    if "<tool_call>" in text:
        return _xml_tool_calls(text)
    return []


async def _execute_tool(name: str, arguments: dict) -> str:
    if name != TOOL_NAME:
        return f"неизвестный инструмент: {name}"
    date_start = str(arguments.get("date_start") or "").strip()
    date_end = str(arguments.get("date_end") or date_start).strip()
    if not date_start:
        return "нужны date_start и date_end (YYYY-MM-DD)"
    return await get_client().get_schedule_text(date_start, date_end)


def _tool_result_messages(call: dict, result: str) -> list[dict]:
    call_id = call.get("id") or f"call_{uuid.uuid4().hex[:12]}"
    name = (call.get("function") or {}).get("name") or TOOL_NAME
    if call.get("_from_xml"):
        return [
            {
                "role": "user",
                "content": (
                    f"Результат {name}:\n{result}\n\n"
                    "Ответь по этим фактам в своём стиле. Не выдумывай пары."
                ),
            }
        ]
    return [
        {
            "role": "tool",
            "tool_call_id": call_id,
            "name": name,
            "content": result,
        }
    ]


def _assistant_followup_message(message: dict, tool_calls: list[dict]) -> dict:
    if tool_calls and not tool_calls[0].get("_from_xml"):
        return {
            "role": "assistant",
            "content": message.get("content"),
            "tool_calls": [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {
                        "name": c["function"]["name"],
                        "arguments": (
                            c["function"]["arguments"]
                            if isinstance(c["function"]["arguments"], str)
                            else json.dumps(
                                c["function"]["arguments"], ensure_ascii=False
                            )
                        ),
                    },
                }
                for c in tool_calls
            ],
        }
    return {"role": "assistant", "content": _message_text(message) or ""}


async def run_chat_with_tools(
    url: str,
    messages: list[dict],
    payload: dict,
    timeout: float,
) -> str:
    """POST to llama-server, execute schedule tools, return final assistant text."""
    working = list(messages)
    last_text = ""

    async with httpx.AsyncClient(timeout=timeout) as client:
        for round_i in range(MAX_TOOL_ROUNDS + 1):
            body = {**payload, "messages": working, "tools": itmo_tools_schema()}
            resp = await client.post(url, json=body)
            resp.raise_for_status()
            data = resp.json()
            message = data["choices"][0]["message"]
            last_text = _message_text(message)
            tool_calls = extract_tool_calls(message)

            if not tool_calls:
                return last_text

            if round_i >= MAX_TOOL_ROUNDS:
                logger.warning("ITMO harness hit max tool rounds")
                return last_text or "не смог достать расписание, my.itmo молчит"

            working.append(_assistant_followup_message(message, tool_calls))
            for call in tool_calls:
                fn = call.get("function") or {}
                name = fn.get("name") or ""
                args = _parse_arguments(fn.get("arguments"))
                logger.info("ITMO tool %s dates=%s", name, args)
                result = await _execute_tool(name, args)
                working.extend(_tool_result_messages(call, result))

    return last_text or "не смог достать расписание, my.itmo молчит"


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------


async def query_llama_server(
    chat_id: int,
    persona: str,
    user_message: str,
    system_prompt: str | None = None,
    telegram_context: str | None = None,
    recent_messages_block: str | None = None,
) -> str:
    """Send the conversation (system + history + new message) for the given
    persona to llama-server and return the assistant's reply text.

    If system_prompt is given, it overrides the persona's effective system
    prompt for this single request only (nothing stored is touched).
    telegram_context (=== Telegram context ===) and recent_messages_block
    (=== Последние сообщения чата ===) are APPENDED after the persona
    prompt. Putting facts last keeps them next to the user turn so the
    model does not bury them under a long style prompt and invent
    «хз кто ты» answers.

    For the default persona, if ITMO credentials are configured, a tool
    loop may call get_itmo_schedule. Only the final assistant text is
    stored in history."""
    state = chat_state[chat_id]
    effective_system = (
        system_prompt
        if system_prompt is not None
        else get_effective_system(chat_id, persona)
    )

    # Persona first, live chat facts last (closer to the user message).
    suffix_parts = []
    if recent_messages_block:
        suffix_parts.append(recent_messages_block)
    if telegram_context:
        suffix_parts.append(telegram_context)
    if suffix_parts:
        effective_system = "\n\n".join([effective_system, *suffix_parts])

    history = state["history"][persona]

    use_tools = persona == "default" and itmo_tools_enabled()
    if use_tools:
        effective_system = (
            f"{effective_system}\n\n"
            f"Сегодня {moscow_today()} (Europe/Moscow). "
            "Если спрашивают про пары или расписание — вызови get_itmo_schedule, "
            "не выдумывай."
        )

    messages = [{"role": "system", "content": effective_system}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_message})

    payload = {
        "temperature": 0.7,
        # Let llama-server auto-pick/evict slots by prompt similarity + LRU
        # rather than pinning a fixed slot per persona (see note near
        # PERSONA_DISPLAY_NAMES above for why).
        "cache_prompt": True,
        # Uncomment if you want to force-disable Qwen3 thinking mode per request:
        # "chat_template_kwargs": {"enable_thinking": False},
    }

    if use_tools:
        reply = await run_chat_with_tools(
            LLAMA_SERVER_URL, messages, payload, REQUEST_TIMEOUT
        )
    else:
        payload["messages"] = messages
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            resp = await client.post(LLAMA_SERVER_URL, json=payload)
            resp.raise_for_status()
            data = resp.json()
        reply = data["choices"][0]["message"]["content"]

    if reply is None:
        reply = ""

    # Update history and keep it bounded (final user/assistant turns only —
    # tool traces stay inside the harness and are not stored).
    history.append({"role": "user", "content": user_message})
    history.append({"role": "assistant", "content": reply})
    if len(history) > MAX_HISTORY_MESSAGES:
        state["history"][persona] = history[-MAX_HISTORY_MESSAGES:]

    return reply


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------


@restricted
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    persona_list = "\n".join(f"/ask_{k} <text>" for k in PERSONA_DISPLAY_NAMES)
    await update.message.reply_text(
        "Hi! Commands:\n"
        "/ask <text> - ask a question, default system prompt used as-is\n"
        "/alo_nahui <text> - ask a question, default system prompt used as-is\n"
        "/complete <text> - continue a fragment / fill in gaps (adds a RU instruction)\n"
        f"{persona_list}\n"
        "  - ask a friend, answer comes back as a quotation\n"
        "/reset - clear conversation history\n"
        "/system [name] <text> - set a custom system prompt (default, or a persona name)\n\n"
        "You can also just send plain text, it's treated like /ask.\n"
        "Reply to any message with a command (or tag me in a group) to include "
        "that message as context."
    )


@restricted
async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id
    chat_state[chat_id]["history"] = defaultdict(list)
    await update.message.reply_text("History cleared.")


@restricted
async def set_system(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id
    args = context.args

    if not args:
        names = ", ".join(sorted(ALL_PERSONA_KEYS))
        await update.message.reply_text(
            "Usage: /system <your system prompt>  (overrides 'default')\n"
            f"   or: /system <name> <your system prompt>  (one of: {names})"
        )
        return

    persona = args[0] if args[0] in ALL_PERSONA_KEYS else "default"
    text_args = args[1:] if args[0] in ALL_PERSONA_KEYS else args
    text = " ".join(text_args)

    if not text:
        await update.message.reply_text(
            f"Usage: /system {persona} <your system prompt>"
        )
        return

    chat_state[chat_id]["system_overrides"][persona] = text
    chat_state[chat_id]["history"][persona] = []  # fresh context for that persona only
    await update.message.reply_text(
        f"System prompt for '{persona}' updated, its history reset."
    )


async def _animate_placeholder(message, stop_event: asyncio.Event) -> None:
    """Cycle the placeholder message through GENERATING_FRAMES until stop_event
    is set. Edit failures (e.g. message deleted, rate limits) are ignored."""
    i = 0
    while not stop_event.is_set():
        frame = GENERATING_FRAMES[i % len(GENERATING_FRAMES)]
        try:
            await message.edit_text(frame)
        except BadRequest:
            # Message unchanged, deleted, or edited too fast - safe to ignore.
            pass
        i += 1
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=GENERATING_FRAME_INTERVAL)
        except asyncio.TimeoutError:
            pass


async def _respond(
    update: Update,
    chat_id: int,
    persona: str,
    text: str,
    system_prompt: str | None = None,
    quote: bool = False,
    display_name: str | None = None,
) -> None:
    """Reply instantly with a 'generating...' placeholder, animate it while the
    model runs, then edit that same message in place with the final answer.
    No streaming - the full answer is generated server-side, then swapped in.

    If quote=True, the final answer is wrapped in a blockquote and prefixed
    with "Спросил своего кореша $NAME, вот что он ответил:".

    Builds the "=== Telegram context ===" and "=== Последние сообщения чата ==="
    blocks for this request and records the bot's own answer into the chat's
    recent-messages ring buffer."""
    bot = update.message.get_bot()
    await bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)

    placeholder = await update.message.reply_text(GENERATING_FRAMES[0])

    stop_event = asyncio.Event()
    animation_task = asyncio.create_task(_animate_placeholder(placeholder, stop_event))

    telegram_context = build_telegram_context(update, chat_id=chat_id)
    recent_block = build_recent_messages_block(chat_id)

    try:
        answer = await query_llama_server(
            chat_id,
            persona,
            text,
            system_prompt=system_prompt,
            telegram_context=telegram_context,
            recent_messages_block=recent_block,
        )
        error_text = None
    except httpx.ConnectError:
        answer = None
        error_text = (
            "Couldn't reach the local model server. Is llama-server running "
            f"at {LLAMA_SERVER_URL}?"
        )
    except httpx.HTTPStatusError as e:
        logger.exception("HTTP error from llama-server")
        answer = None
        error_text = f"Model server returned an error: {e}"
    except Exception:
        logger.exception("Unexpected error querying llama-server")
        answer = None
        error_text = "Something went wrong generating a reply."
    finally:
        stop_event.set()
        await animation_task

    if error_text is not None:
        try:
            await placeholder.edit_text(error_text)
        except BadRequest:
            await update.message.reply_text(error_text)
        return

    # Record the bot's own answer into the recent-messages ring buffer so the
    # model sees the whole conversation flow, including what the bot said.
    bot_name = f"Bot ({bot.username})" if bot.username else "Bot"
    record_chat_message(chat_id, bot_name, answer)

    if quote:
        prefix = escape_markdown(
            f"Спросил своего кореша {display_name}, вот что он ответил:", version=2
        )
        body = format_as_quote(answer)
        final_text = f"{prefix}\n{body}"
        parse_mode = ParseMode.MARKDOWN_V2
    else:
        final_text = answer
        parse_mode = None

    # Telegram messages are capped at 4096 chars. If the answer fits, just edit
    # the placeholder in place. If it's longer, edit with the first chunk and
    # send the rest as follow-up messages.
    chunks = [final_text[i : i + 4000] for i in range(0, len(final_text), 4000)] or [""]
    try:
        await placeholder.edit_text(chunks[0], parse_mode=parse_mode)
    except BadRequest:
        # Formatting broke (e.g. an unbalanced entity split across chunks) -
        # fall back to plain text so the user still gets an answer.
        try:
            await placeholder.edit_text(chunks[0])
        except BadRequest:
            await update.message.reply_text(chunks[0])
    for chunk in chunks[1:]:
        try:
            await update.message.reply_text(chunk, parse_mode=parse_mode)
        except BadRequest:
            await update.message.reply_text(chunk)

    sticker_id = pick_sticker_for_reply(answer)
    if sticker_id:
        try:
            await bot.send_sticker(chat_id=chat_id, sticker=sticker_id)
        except BadRequest:
            logger.exception("Failed to send sticker %s", sticker_id)


@restricted
async def ask(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/ask <text> - send text as-is, using the 'default' persona's system prompt.
    If used as a reply to another message, that message is included as a dialog
    (author + text + time gap + your reply). If /ask is used bare (no text) as a
    reply, the replied-to message alone is treated as the question."""
    chat_id = update.effective_chat.id
    text = " ".join(context.args)
    user_message = build_reply_dialog(update, text) or text
    if not user_message:
        await update.message.reply_text(
            "Дурак, на что мне отвечать? или спроси нормально или сделай реплай с /ask"
        )
        return
    await _respond(update, chat_id, "default", user_message)


@restricted
async def complete(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/complete <text> - prepend a Russian instruction telling the model to
    continue the fragment / fill in the gaps, then send text."""
    chat_id = update.effective_chat.id
    text = " ".join(context.args)
    user_message = build_reply_dialog(update, text) or text
    if not user_message:
        await update.message.reply_text(
            "Usage: /complete <fragment to continue> (or reply to a message with /complete)"
        )
        return

    combined_system = (
        f"{COMPLETE_INSTRUCTION_RU}\n\n{get_effective_system(chat_id, 'default')}"
    )
    await _respond(
        update, chat_id, "default", user_message, system_prompt=combined_system
    )


def make_ask_persona_handler(persona: str, display_name: str):
    """Build an /ask_<persona> handler that behaves like /ask but uses that
    persona's own prompt/history and replies with a quotation."""

    @restricted
    async def handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        chat_id = update.effective_chat.id
        text = " ".join(context.args)
        user_message = build_reply_dialog(update, text) or text
        if not user_message:
            await update.message.reply_text(
                f"Usage: /ask_{persona} <your question> (or reply to a message with /ask_{persona})"
            )
            return
        await _respond(
            update,
            chat_id,
            persona,
            user_message,
            quote=True,
            display_name=display_name,
        )

    handler.__name__ = f"ask_{persona}"
    return handler


def _mentions_bot(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
    """True if the bot's @username is tagged anywhere in the message text."""
    bot_username = context.bot.username
    if not bot_username or not update.message or not update.message.text:
        return False
    return f"@{bot_username}".lower() in update.message.text.lower()


def _strip_mention(text: str, context: ContextTypes.DEFAULT_TYPE) -> str:
    bot_username = context.bot.username
    if not bot_username:
        return text
    return text.replace(f"@{bot_username}", "").strip()


@restricted
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Fallback for plain text messages (no command) - treated like /ask.

    In private chats, every plain message is answered as before. In group
    chats, only messages that either @mention the bot or are a reply to one
    of the bot's own messages are answered, so the bot doesn't respond to
    every group message - but a reply to the bot still carries that message's
    text in as context via build_reply_dialog()."""
    chat_id = update.effective_chat.id
    is_group = update.effective_chat.type in ("group", "supergroup")
    replied = update.message.reply_to_message
    is_reply_to_bot = bool(
        replied and replied.from_user and replied.from_user.id == context.bot.id
    )
    mentioned = _mentions_bot(update, context)

    if is_group and not (mentioned or is_reply_to_bot):
        return

    text = (
        _strip_mention(update.message.text, context)
        if mentioned
        else update.message.text
    )
    user_message = build_reply_dialog(update, text) or text
    if not user_message:
        return
    await _respond(update, chat_id, "default", user_message)


async def record_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Group -1: record every message (any author, any chat) into the per-chat
    ring buffer. Runs before all other handlers so the current message is
    already in the buffer when a reply is generated. Not restricted - the
    buffer should include all chat traffic, not just allowed users."""
    message = update.message
    if message is None:
        return
    chat_id = update.effective_chat.id if update.effective_chat else None
    if chat_id is None:
        return
    text = message.text or message.caption
    if not text:
        return
    record_chat_message(chat_id, resolve_display_name(message.from_user), text)


async def react_to_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Randomly (content-hash based, ~10%) react with an emoji to *any*
    message in a chat this bot is a member of - unlike the rest of the bot's
    handlers, this isn't gated by ALLOWED_USER_IDS or @mention/reply rules,
    since it's meant to fire on ordinary chat traffic, not just messages
    directed at the bot. Registered in its own handler group so it runs
    alongside (not instead of) the normal command/text handlers."""
    message = update.message
    if message is None:
        return

    text = message.text or message.caption
    if not text:
        return

    emoji = pick_reaction_for_message(text)
    if emoji is None:
        return

    try:
        await context.bot.set_message_reaction(
            chat_id=update.effective_chat.id,
            message_id=message.message_id,
            reaction=[emoji],
        )
    except Exception:
        # Broad catch is intentional: this handler runs in its own group
        # alongside handle_message/_respond (group 0), which sends the actual
        # text/LLM reply to the same update. A reaction failure (rate limit,
        # network blip, reactions disabled in this chat, etc.) must never
        # propagate and must never block or delay the real reply.
        logger.exception(
            "Failed to set reaction %s on message %s", emoji, message.message_id
        )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    if not BOT_TOKEN:
        raise SystemExit(
            "Set TELEGRAM_BOT_TOKEN env var (get one from @BotFather on Telegram)."
        )
    if not ALLOW_ALL_USERS and not ALLOWED_USER_IDS:
        raise SystemExit(
            "Set ALLOWED_USER_IDS to a comma-separated list of Telegram user IDs "
            '(or "*" to allow everyone).'
        )

    app = Application.builder().token(BOT_TOKEN).build()

    # Group -1: record every message into the per-chat ring buffer BEFORE any
    # other handler runs (groups are executed in ascending order), so when a
    # reply is generated the current message is already in the buffer.
    app.add_handler(
        MessageHandler(filters.TEXT | filters.CAPTION, record_message),
        group=-1,
    )

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("reset", reset))
    app.add_handler(CommandHandler("system", set_system))
    app.add_handler(CommandHandler("ask", ask))
    app.add_handler(CommandHandler("alo_nahui", ask))
    app.add_handler(CommandHandler("complete", complete))
    for persona, display_name in PERSONA_DISPLAY_NAMES.items():
        app.add_handler(
            CommandHandler(
                f"ask_{persona}", make_ask_persona_handler(persona, display_name)
            )
        )
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    # Separate handler group (1) so this runs *alongside* the group-0 handlers
    # above (e.g. handle_message), rather than one short-circuiting the other.
    # Matches TEXT or Caption on any message (not just commands/plain text),
    # from anyone, in any chat the bot is in - not restricted to ALLOWED_USER_IDS.
    app.add_handler(
        MessageHandler(filters.TEXT | filters.CAPTION, react_to_message),
        group=1,
    )

    logger.info("Bot starting, forwarding to %s", LLAMA_SERVER_URL)
    if ALLOW_ALL_USERS:
        logger.info("Access: anyone may use the bot (ALLOWED_USER_IDS=*)")
    else:
        logger.info("Access: %d allowed user(s)", len(ALLOWED_USER_IDS))
    if itmo_tools_enabled():
        logger.info("ITMO schedule harness enabled for default persona")
    else:
        logger.info(
            "ITMO schedule harness off (set ITMO_ISU_USERNAME/PASSWORD or "
            "ITMO_ACCESS_TOKEN)"
        )
    app.run_polling()


if __name__ == "__main__":
    main()
