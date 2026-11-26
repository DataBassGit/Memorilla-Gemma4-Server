"""Plain-text handling: reading OpenAI chat messages and cutting exchanges into memory chunks.

Nothing here touches a model, so it can be tested on its own.
"""

from __future__ import annotations

import re

MEMORY_TOKEN = "<|memory|>"
MEDIA_MARKER = "<__media__>"
QUESTION_EXCERPT_CHARS = 200


class BadRequest(ValueError):
    """The request cannot be served as sent (reported to the client as HTTP 400)."""


# ----------------------------------------------------------------------------- messages
def _extract_image_url(part: dict) -> str | None:
    kind = part.get("type")
    if kind == "image_url":
        raw = part.get("image_url")
        if isinstance(raw, str):
            return raw.strip() or None
        if isinstance(raw, dict):
            url = raw.get("url")
            return str(url).strip() or None if url is not None else None
    if kind == "input_image":
        raw = part.get("image_url")
        if isinstance(raw, str):
            return raw.strip() or None
        if isinstance(raw, dict) and raw.get("url") is not None:
            return str(raw["url"]).strip() or None
    return None


def _sanitize_text(text: str) -> str:
    # Reserve both placeholders so literal text cannot inject memory slots or desync image counts.
    return text.replace(MEMORY_TOKEN, "<memory>").replace(MEDIA_MARKER, "<media>")


def message_parts(content) -> tuple[str, str, list[str]]:
    """Return ``(marked_text, plain_text, image_urls)`` for one OpenAI message ``content``."""
    if content is None:
        return "", "", []
    if isinstance(content, str):
        clean = _sanitize_text(content)
        return clean, clean, []
    if isinstance(content, list):
        marked: list[str] = []
        plain: list[str] = []
        images: list[str] = []
        for part in content:
            if isinstance(part, str):
                clean = _sanitize_text(part)
                marked.append(clean)
                plain.append(clean)
            elif isinstance(part, dict):
                kind = part.get("type")
                if kind in ("text", "input_text", "output_text"):
                    clean = _sanitize_text(str(part.get("text", "")))
                    marked.append(clean)
                    plain.append(clean)
                elif kind in ("image_url", "input_image"):
                    url = _extract_image_url(part)
                    if not url:
                        raise BadRequest("An 'image_url' content part is missing a valid 'url'.")
                    marked.append(MEDIA_MARKER)
                    images.append(url)
        return "\n".join(marked), "\n".join(plain), images
    clean = _sanitize_text(str(content))
    return clean, clean, []


def message_text(content) -> str:
    """Plain text of one OpenAI message ``content`` (image parts omitted)."""
    return message_parts(content)[1]


def normalize_messages(messages, default_system: str) -> tuple[str, list[dict]]:
    """Turn an OpenAI ``messages`` list into a system prompt and alternating user/assistant turns."""
    if not isinstance(messages, list) or not messages:
        raise BadRequest("'messages' must be a non-empty list.")
    system_parts: list[str] = []
    turns: list[dict] = []
    for message in messages:
        if not isinstance(message, dict):
            raise BadRequest("Every message must be an object with 'role' and 'content'.")
        role = str(message.get("role", "")).lower()
        marked, plain, images = message_parts(message.get("content"))
        marked, plain = marked.strip(), plain.strip()
        if role in ("system", "developer"):
            if images:
                raise BadRequest("Images are only supported in user messages, not system messages.")
            if plain:
                system_parts.append(plain)
            continue
        if role not in ("user", "assistant"):
            continue
        if role == "assistant" and images:
            raise BadRequest("Images are only supported in user messages, not assistant messages.")
        if not marked and not images:
            continue
        if turns and turns[-1]["role"] == role:
            if marked:
                turns[-1]["content"] = (turns[-1]["content"] + "\n\n" + marked).strip()
            if plain:
                turns[-1]["plain_text"] = (turns[-1]["plain_text"] + "\n\n" + plain).strip()
            turns[-1]["images"].extend(images)
        else:
            turns.append({"role": role, "content": marked, "plain_text": plain, "images": images})
    while turns and turns[0]["role"] == "assistant":
        turns.pop(0)
    if not turns or turns[-1]["role"] != "user":
        raise BadRequest("The last message must be a user message with text or image content.")
    return ("\n\n".join(system_parts) if system_parts else default_system), turns


def exchange_pairs(turns: list[dict]) -> list[tuple[str, str]]:
    """Every (user message, assistant reply) plain-text pair in a list of alternating turns."""
    pairs = []
    for first, second in zip(turns, turns[1:]):
        if first["role"] == "user" and second["role"] == "assistant":
            user_text = first.get("plain_text", first["content"])
            assistant_text = second.get("plain_text", second["content"])
            if user_text and assistant_text:
                pairs.append((user_text, assistant_text))
    return pairs
    

def select_history(earlier: list[dict], history) -> list[dict]:
    """Which earlier turns go into the prompt as text: ``all``, ``none``, or the last N exchanges."""
    if history in (None, "all"):
        return list(earlier)
    if history in ("none", 0, "0", False):
        return []
    try:
        count = int(history)
    except (TypeError, ValueError) as error:
        raise SystemExit(f"prompt.history must be 'all', 'none' or a number of exchanges, not {history!r}.") from error
    kept = earlier[-2 * count :] if count > 0 else []
    while kept and kept[0]["role"] == "assistant":
        kept = kept[1:]
    return kept


def drop_oldest_exchange(history: list[dict]) -> list[dict]:
    """Remove the oldest user turn and the reply to it."""
    trimmed = history[1:]
    while trimmed and trimmed[0]["role"] == "assistant":
        trimmed = trimmed[1:]
    return trimmed


# ----------------------------------------------------------------------------- chunks
def _hard_wrap(text: str, limit: int) -> list[str]:
    pieces = []
    while len(text) > limit:
        cut = text.rfind(" ", 0, limit + 1)
        if cut < limit // 2:
            cut = limit
        pieces.append(text[:cut].rstrip())
        text = text[cut:].lstrip()
    if text:
        pieces.append(text)
    return pieces


def split_text(text: str, limit: int) -> list[str]:
    """Cut text into passages of at most ``limit`` characters, at paragraph and then sentence boundaries."""
    text = text.strip()
    limit = max(int(limit), 50)
    if not text:
        return []
    if len(text) <= limit:
        return [text]
    units: list[tuple[str, str]] = []  # (text, what joins it to the passage before it)
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= limit:
            units.append((paragraph, "\n\n"))
            continue
        joiner = "\n\n"
        for sentence in re.split(r"(?<=[.!?。！？])\s+", paragraph):
            for piece in _hard_wrap(sentence, limit):
                units.append((piece, joiner))
                joiner = " "
    passages: list[str] = []
    current = ""
    for unit, joiner in units:
        if current and len(current) + len(joiner) + len(unit) <= limit:
            current += joiner + unit
        else:
            if current:
                passages.append(current)
            current = unit
    if current:
        passages.append(current)
    return passages


def exchange_chunks(user: str, assistant: str, limit: int, user_label: str, assistant_label: str) -> list[dict]:
    """Memory chunks for one exchange.

    A short exchange is one chunk, ``User: ...`` then ``Assistant: ...`` on the next line, which is the shape of
    the chat documents the memory module was trained on. A long one is cut into passages; every passage of the
    reply keeps the question (or its opening) in front of it, so what the assistant said stays tied to what it
    was asked.
    """
    user, assistant = user.strip(), assistant.strip()
    user_head, assistant_head = f"{user_label}: ", f"{assistant_label}: "
    whole = f"{user_head}{user}\n{assistant_head}{assistant}"
    if len(whole) <= limit:
        return [{"kind": "exchange", "text": whole}]

    chunks: list[dict] = []
    if len(user_head) + len(user) <= limit // 3:
        question = user
    else:
        for passage in split_text(user, limit - len(user_head)):
            chunks.append({"kind": "user", "text": user_head + passage})
        question = user[:QUESTION_EXCERPT_CHARS].rstrip() + ("..." if len(user) > QUESTION_EXCERPT_CHARS else "")
    lead = f"{user_head}{question}\n{assistant_head}"
    for passage in split_text(assistant, limit - len(lead)):
        chunks.append({"kind": "exchange", "text": lead + passage})
    return chunks


def document_chunks(text: str, limit: int, title: str | None = None) -> list[dict]:
    """Memory chunks for a document added by hand.

    With a ``title``, every passage starts with it on a line of its own, so a passage from the middle of a
    long document still says what it is part of.
    """
    head = f"{title.strip()}\n" if title and title.strip() else ""
    return [{"kind": "document", "text": head + passage} for passage in split_text(text, limit - len(head))]
