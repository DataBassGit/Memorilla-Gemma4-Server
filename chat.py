"""Console chat client for testing the Memorilla server. Standard library only.

    python chat.py                        # talk to http://localhost:8000/v1
    python chat.py --port 8001            # another server
    python chat.py --solo                 # send only the latest message each turn (tests the memory alone)

Type a message and press Enter. Commands:

    /new            start a new conversation (the server's memory is kept)
    /undo           drop the last exchange from this conversation, so it is not sent again
    /history        show the conversation the client would send
    /solo           switch between sending the whole conversation and only the latest message
    /mem on|off|ro  memory for the next messages: on, off, or read-only (use it but store nothing)
    /memory [n]     show how much the server has stored and its n most recent chunks (default 5)
    /add <text>     write a document into the server's memory by hand
    /clear          empty the server's memory (asks first; the server archives the old files)
    /system <text>  set a system prompt (/system alone removes it)
    /help           this list
    /quit           leave

After each reply the client prints what the server did with memory for that turn.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

# Talk to the server directly even when the machine has a proxy configured.
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
MEMORY_MODES = {
    "on": None,
    "off": False,
    "ro": {"read": True, "write": False},
}


class Client:
    def __init__(self, base_url: str, api_key: str | None, timeout: float) -> None:
        self.base_url = base_url.rstrip("/")
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        self.timeout = timeout

    def _open(self, path: str, body=None, method: str | None = None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            self.base_url + path, data=data, method=method or ("POST" if data is not None else "GET"), headers=self.headers
        )
        return OPENER.open(request, timeout=self.timeout)

    def call(self, path: str, body=None, method: str | None = None) -> dict:
        with self._open(path, body, method) as response:
            return json.loads(response.read().decode("utf-8"))

    def stream_chat(self, body: dict):
        """Yield ("text", piece) for each piece of the reply, then ("end", final chunk)."""
        with self._open("/chat/completions", {**body, "stream": True, "stream_options": {"include_usage": True}}) as response:
            for raw in response:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[6:])
                if "error" in chunk:
                    raise RuntimeError(chunk["error"].get("message", "server error"))
                if chunk.get("usage"):
                    yield "usage", chunk["usage"]
                for choice in chunk.get("choices", []):
                    piece = choice.get("delta", {}).get("content")
                    if piece:
                        yield "text", piece
                    if choice.get("finish_reason"):
                        yield "end", chunk


def explain(error: Exception) -> str:
    if isinstance(error, urllib.error.HTTPError):
        try:
            detail = json.loads(error.read().decode("utf-8")).get("error", {}).get("message", "")
        except Exception:
            detail = ""
        return f"The server answered {error.code}. {detail}".strip()
    if isinstance(error, urllib.error.URLError):
        return f"Could not reach the server ({error.reason}). Is it running, and is the port right?"
    return f"{type(error).__name__}: {error}"


def show_memory(client: Client, count: int) -> None:
    status = client.call(f"/memory?limit={count}")
    print(f"  {status['chunks']} chunks from {status['exchanges']} exchanges in {status['folder']}")
    for record in status["recent"]:
        text = record["text"].replace("\n", " | ")
        print(f"  #{record['id']} [{record['kind']}] {text[:150]}{'...' if len(text) > 150 else ''}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Console chat client for the Memorilla server.")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--url", default=None, help="Full base URL (overrides --host and --port), e.g. http://localhost:8000/v1")
    parser.add_argument("--api_key", default=None)
    parser.add_argument("--solo", action="store_true", help="Send only the latest message each turn.")
    parser.add_argument("--system", default=None, help="System prompt to send with every message.")
    parser.add_argument("--temperature", type=float, default=None, help="Leave unset to use the server's default.")
    parser.add_argument("--max_tokens", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=1800.0, help="Seconds to wait for the server.")
    args = parser.parse_args()

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    client = Client(args.url or f"http://{args.host}:{args.port}/v1", args.api_key, args.timeout)
    try:
        model = client.call("/models")["data"][0]["id"]
        chunks = client.call("/memory?limit=0")["chunks"]
    except Exception as error:
        raise SystemExit(explain(error)) from None

    history: list[dict] = []
    solo, memory_mode, system = args.solo, "on", args.system
    print(f"Connected to {client.base_url} (model {model}). The server's memory holds {chunks} chunks.")
    print(f"Sending {'only the latest message' if solo else 'the whole conversation'} each turn. /help lists commands.\n")

    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue

        if line.startswith("/"):
            command, _, rest = line.partition(" ")
            command, rest = command.lower(), rest.strip()
            try:
                if command in ("/quit", "/exit", "/q"):
                    break
                elif command == "/help":
                    print(__doc__.split("Commands:")[1].split("After each reply")[0].rstrip())
                elif command == "/new":
                    history.clear()
                    print("  New conversation. The server still remembers the old ones.")
                elif command == "/undo":
                    if len(history) >= 2:
                        dropped = history[-2]["content"].replace("\n", " ")
                        del history[-2:]
                        print(f"  Dropped the last exchange from this conversation: {dropped[:70]!r}")
                        print("  (This only changes what the client sends. Anything the server stored stays stored.)")
                    else:
                        print("  Nothing to drop.")
                elif command == "/history":
                    if not history:
                        print("  This conversation is empty.")
                    for message in history:
                        text = message["content"].replace("\n", " ")
                        print(f"  {'you' if message['role'] == 'user' else 'bot'}: {text[:110]}{'...' if len(text) > 110 else ''}")
                elif command == "/solo":
                    solo = not solo
                    print(f"  Now sending {'only the latest message' if solo else 'the whole conversation'} each turn.")
                elif command == "/mem":
                    if rest not in MEMORY_MODES:
                        print("  Use /mem on, /mem off or /mem ro.")
                    else:
                        memory_mode = rest
                        print(f"  Memory for the next messages: {rest}.")
                elif command == "/memory":
                    show_memory(client, int(rest) if rest.isdigit() else 5)
                elif command == "/add":
                    if not rest:
                        print("  Use /add followed by the text to remember.")
                    else:
                        result = client.call("/memory", {"documents": [rest]})
                        print(f"  Added {result['chunks_added']} chunks. The memory now holds {result['chunks']}.")
                elif command == "/clear":
                    if input("  Empty this server's memory? Type yes to confirm: ").strip().lower() == "yes":
                        result = client.call("/memory", method="DELETE")
                        print(f"  Memory emptied. Old files: {result['archived_to'] or 'there were none'}.")
                    else:
                        print("  Left as it was.")
                elif command == "/system":
                    system = rest or None
                    print(f"  System prompt {'set' if system else 'removed'}.")
                else:
                    print("  Unknown command. /help lists them.")
            except Exception as error:
                print("  " + explain(error))
            continue

        messages = ([{"role": "system", "content": system}] if system else []) + (
            [] if solo else history
        ) + [{"role": "user", "content": line}]
        body: dict = {"model": model, "messages": messages}
        if MEMORY_MODES[memory_mode] is not None:
            body["memory"] = MEMORY_MODES[memory_mode]
        if args.temperature is not None:
            body["temperature"] = args.temperature
        if args.max_tokens is not None:
            body["max_tokens"] = args.max_tokens

        started, first, reply, final, usage = time.monotonic(), None, "", {}, {}
        print("bot> ", end="", flush=True)
        try:
            for kind, value in client.stream_chat(body):
                if kind == "text":
                    first = first or time.monotonic()
                    reply += value
                    print(value, end="", flush=True)
                elif kind == "usage":
                    usage = value
                else:
                    final = value
        except KeyboardInterrupt:
            print("\n  (stopped; the server drops an interrupted reply and does not store it)")
            continue
        except Exception as error:
            print("\n  " + explain(error))
            continue
        print()

        elapsed = time.monotonic() - started
        report = final.get("memory", {})
        tokens = usage.get("completion_tokens")
        speed = f", {tokens / max(elapsed - ((first or started) - started), 1e-6):.1f} tokens/s" if tokens and first else ""
        used = f"read {report.get('chunks_read', 0)} chunks" if report.get("used") else "not used"
        print(
            f"  [memory {used}; stored {report.get('chunks_stored', 0)}, now {report.get('chunks_total', '?')} | "
            f"{tokens or '?'} tokens in {elapsed:.1f}s{speed}"
            + (f", first after {first - started:.1f}s" if first else "")
            + "]\n"
        )
        history += [{"role": "user", "content": line}, {"role": "assistant", "content": reply.strip()}]


if __name__ == "__main__":
    main()
