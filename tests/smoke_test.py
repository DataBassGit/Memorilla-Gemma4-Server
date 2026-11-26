"""End-to-end check of the server on tiny random models (no GPU, no downloads, about a minute),
plus an optional read-only ``--live`` check against a running llama.cpp / mmproj server.

    python tests/smoke_test.py
    python tests/smoke_test.py --live http://127.0.0.1:8000
    python tests/smoke_test.py --live http://127.0.0.1:8000 --api-key secret
"""

import argparse
import base64
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT_A, PORT_B = 8911, 8912
failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    print(("PASS  " if condition else "FAIL  ") + label + (f"  [{detail}]" if detail else ""))
    if not condition:
        failures.append(label)


def _endpoint(target: int | str, path: str) -> str:
    base = f"http://127.0.0.1:{target}" if isinstance(target, int) else target.rstrip("/")
    return f"{base}{path}"


def call(target: int | str, path: str, body=None, method: str | None = None, headers: dict | None = None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        _endpoint(target, path),
        data=data,
        method=method or ("POST" if data else "GET"),
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        raw = error.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            payload = {"raw": raw}
        return error.code, payload


def stream(target: int | str, body: dict, headers: dict | None = None) -> tuple[list[dict], bool]:
    request = urllib.request.Request(
        _endpoint(target, "/v1/chat/completions"),
        data=json.dumps({**body, "stream": True}).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    chunks, finished = [], False
    with urllib.request.urlopen(request, timeout=180) as response:
        for raw in response:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            if line == "data: [DONE]":
                finished = True
                break
            chunks.append(json.loads(line[6:]))
    return chunks, finished


def make_png_data_uri(width: int = 32, height: int = 32, rgb: tuple[int, int, int] = (220, 30, 30)) -> str:
    """Build a valid solid-color RGB PNG data URI using only the Python standard library."""
    def png_chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = b"\x00" + bytes(rgb) * width
    raw = zlib.compress(row * height)
    png = b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", ihdr) + png_chunk(b"IDAT", raw) + png_chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def write_config(
    folder: Path, name: str, port: int, tiny: Path, extra: str = "", decoder_extra: str = ""
) -> Path:
    path = folder / name / "config.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"""server:
  port: {port}
  model_name: tiny-{name}
{extra}decoder:
  model: {(tiny / 'tiny-decoder').as_posix()}
  loader: transformers
{decoder_extra}adapter:
  repo: null
  dir: {(tiny / 'adapter').as_posix()}
encoder:
  model: {(tiny / 'tiny-embed').as_posix()}
  device: cpu
memory:
  dir: memory
generation:
  temperature: 0.0
  max_new_tokens: 24
""",
        encoding="utf-8",
    )
    return path


def start(config: Path, port: int) -> subprocess.Popen:
    with open(config.parent / "server.log", "a", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, str(ROOT / "server.py"), "--config", str(config)],
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
    deadline = time.time() + 180
    while time.time() < deadline:
        if process.poll() is not None:
            raise SystemExit(f"Server exited early; see {config.parent / 'server.log'}")
        try:
            if call(port, "/health")[0] == 200:
                return process
        except OSError:
            time.sleep(0.5)
    process.kill()
    raise SystemExit(f"Server on port {port} did not come up; see {config.parent / 'server.log'}")


def stop(process: subprocess.Popen) -> None:
    process.terminate()
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        process.kill()


def run_config_bounds_checks(work: Path, tiny: Path) -> None:
    bad_tokens = write_config(
        work,
        "bad-img-bounds",
        PORT_A,
        tiny,
        decoder_extra="  image_min_tokens: 500\n  image_max_tokens: 100\n",
    )
    res = subprocess.run(
        [sys.executable, str(ROOT / "server.py"), "--config", str(bad_tokens)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    output = (res.stdout + "\n" + res.stderr).lower()
    check(
        "startup rejects image_min_tokens > image_max_tokens with an error message",
        res.returncode != 0 and "image_min_tokens" in output,
        output.strip().splitlines()[-1] if output.strip() else f"rc={res.returncode}",
    )

    bad_ubatch = write_config(
        work,
        "bad-ubatch",
        PORT_A,
        tiny,
        decoder_extra="  n_batch: 512\n  n_ubatch: 1024\n",
    )
    res = subprocess.run(
        [sys.executable, str(ROOT / "server.py"), "--config", str(bad_ubatch)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    output = (res.stdout + "\n" + res.stderr).lower()
    check(
        "startup rejects n_ubatch > n_batch with an error message",
        res.returncode != 0 and "n_ubatch" in output,
        output.strip().splitlines()[-1] if output.strip() else f"rc={res.returncode}",
    )


def run_offline() -> None:
    red_png = make_png_data_uri(16, 16, (220, 30, 30))

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
        work = Path(temporary)
        tiny = work / "tiny"
        subprocess.run(
            [sys.executable, str(ROOT / "tests" / "make_tiny_models.py"), str(tiny)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        run_config_bounds_checks(work, tiny)

        config_a = write_config(work, "a", PORT_A, tiny)
        config_b = write_config(work, "b", PORT_B, tiny, extra="  api_key: secret\n")

        server = start(config_a, PORT_A)
        try:
            status, health = call(PORT_A, "/health")
            check("GET /health reports status and vision capability", status == 200 and health.get("vision") is False, str(health))

            status, models = call(PORT_A, "/v1/models")
            check("GET /v1/models lists the configured model", status == 200 and models["data"][0]["id"] == "tiny-a")

            first_message = {"role": "user", "content": "My dog is called Biscuit and she is afraid of thunder."}
            status, first = call(PORT_A, "/v1/chat/completions", {"model": "anything", "messages": [first_message]})
            shape = status == 200 and first.get("object") == "chat.completion" and first["choices"][0]["message"]["role"] == "assistant"
            check(
                "chat completion has the OpenAI shape",
                shape and isinstance(first["choices"][0]["message"]["content"], str),
                "" if shape else f"status={status} body={first}",
            )
            if not shape:
                tail = (config_a.parent / "server.log").read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
                print("\n--- server.log tail ---\n" + "\n".join(tail) + "\n-----------------------")
                return
            check("usage is reported", first["usage"]["total_tokens"] == first["usage"]["prompt_tokens"] + first["usage"]["completion_tokens"])
            check(
                "first request runs without memory and stores its exchange",
                first["memory"] == {"used": False, "chunks_read": 0, "chunks_stored": 1, "chunks_total": 1},
                str(first["memory"]),
            )
            reply = first["choices"][0]["message"]["content"]

            status, memory = call(PORT_A, "/v1/memory")
            text = memory["recent"][0]["text"]
            check(
                "the stored chunk holds what the user said AND what the model replied",
                text.startswith("User: My dog is called Biscuit") and "\nAssistant: " in text and text.endswith(reply),
                repr(text[:60]),
            )

            history = [first_message, {"role": "assistant", "content": reply}, {"role": "user", "content": "What is my dog's name?"}]
            chunks, finished = stream(PORT_A, {"messages": history, "stream_options": {"include_usage": True}})
            streamed = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
            final = next(c for c in chunks if c["choices"] and c["choices"][0]["finish_reason"])
            check(
                "streaming sends role, content and a finish reason, then [DONE]",
                finished and chunks[0]["choices"][0]["delta"].get("role") == "assistant" and final["choices"][0]["finish_reason"] in ("stop", "length"),
            )
            check("streaming includes usage when asked", any("usage" in c and not c["choices"] for c in chunks))
            check(
                "second request reads memory; the re-sent history is not stored again",
                final["memory"]["used"]
                and final["memory"]["chunks_read"] == 1
                and final["memory"]["chunks_stored"] == 1
                and final["memory"]["chunks_total"] == 2,
                str(final["memory"]),
            )
            status, memory = call(PORT_A, "/v1/memory")
            check("the streamed reply is what went into memory", memory["recent"][-1]["text"].endswith("Assistant: " + streamed.strip()))

            question = {"messages": [{"role": "user", "content": "Where did we go last spring?"}], "memory": {"write": False}}
            before = call(PORT_A, "/v1/chat/completions", question)[1]
            status, added = call(PORT_A, "/v1/memory", {"documents": ["We moved to Lisbon last spring."]})
            after = call(PORT_A, "/v1/chat/completions", question)[1]
            check("documents can be added by hand", status == 200 and added["chunks_added"] == 1 and added["chunks"] == 3)
            check("\"memory\": {\"write\": false} stores nothing", after["memory"]["chunks_stored"] == 0 and after["memory"]["chunks_total"] == 3)
            check(
                "the answer changes when the memory changes (memory tokens reach the decoder)",
                before["choices"][0]["message"]["content"] != after["choices"][0]["message"]["content"],
            )
            off = call(PORT_A, "/v1/chat/completions", {**question, "memory": False})[1]
            check("\"memory\": false answers without memory", off["memory"]["used"] is False)

            # memory.query override (body + X-Memory-Query header)
            base_msg = [{"role": "user", "content": "Tell me something."}]
            s1, q1 = call(PORT_A, "/v1/chat/completions", {"messages": base_msg, "memory": {"read": True, "write": False, "query": "Biscuit thunder"}})
            s2, q2 = call(PORT_A, "/v1/chat/completions", {"messages": base_msg, "memory": {"read": True, "write": False, "query": "Lisbon spring"}})
            s3, q3 = call(
                PORT_A,
                "/v1/chat/completions",
                {"messages": base_msg, "memory": {"read": True, "write": False}},
                headers={"X-Memory-Query": "Lisbon spring"},
            )
            check(
                "memory.query overrides the retrieval query without writing memory",
                s1 == 200
                and s2 == 200
                and q1["memory"]["chunks_stored"] == 0
                and q2["memory"]["chunks_stored"] == 0
                and q1["choices"][0]["message"]["content"] != q2["choices"][0]["message"]["content"],
            )
            check(
                "X-Memory-Query header matches memory.query body override",
                s3 == 200 and q3["choices"][0]["message"]["content"] == q2["choices"][0]["message"]["content"],
            )
            status, bad_q = call(PORT_A, "/v1/chat/completions", {"messages": base_msg, "memory": {"query": 123}})
            check("non-string memory.query returns 400", status == 400 and "error" in bad_q)

            # Vision errors when mmproj is not configured + server console logging
            img_req = {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "What color is this square?"},
                            {"type": "image_url", "image_url": {"url": red_png}},
                        ],
                    }
                ],
                "memory": {"write": False},
            }
            status, bad_img = call(PORT_A, "/v1/chat/completions", img_req)
            err_msg = str(bad_img.get("error", {}).get("message", ""))
            check(
                "sending an image without mmproj returns 400 explaining what went wrong",
                status == 400 and "mmproj" in err_msg.lower(),
                err_msg[:120],
            )
            server_log = (config_a.parent / "server.log").read_text(encoding="utf-8", errors="replace")
            check(
                "400 vision error is also printed to the server console log",
                "[Error] 400 Bad Request:" in server_log and "mmproj" in server_log.lower(),
            )

            status, bad_part = call(
                PORT_A,
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]},
            )
            check("malformed image_url part returns 400", status == 400 and "error" in bad_part)

            status, bad_sys_img = call(
                PORT_A,
                "/v1/chat/completions",
                {
                    "messages": [
                        {"role": "system", "content": [{"type": "image_url", "image_url": {"url": red_png}}]},
                        {"role": "user", "content": "hi"},
                    ]
                },
            )
            check("image inside system message returns 400", status == 400 and "error" in bad_sys_img)

            status, bad = call(PORT_A, "/v1/chat/completions", {"messages": [{"role": "assistant", "content": "hi"}]})
            check("a request without a user message is a 400 with an OpenAI error body", status == 400 and "error" in bad)
            status, bad = call(PORT_A, "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "stream": True, "temperature": "hot"})
            check("a bad parameter is a 400 even when streaming was requested", status == 400)
        finally:
            stop(server)

        server = start(config_a, PORT_A)
        other = start(config_b, PORT_B)
        try:
            check("memory survives a restart", call(PORT_A, "/v1/memory")[1]["chunks"] == 3)
            check("a server with an API key rejects requests without it", call(PORT_B, "/v1/models")[0] == 401)
            key = {"Authorization": "Bearer secret"}
            status, memory_b = call(PORT_B, "/v1/memory", headers=key)
            check(
                "a second server on another port has its own, empty memory",
                status == 200 and memory_b["chunks"] == 0 and memory_b["folder"] != call(PORT_A, "/v1/memory")[1]["folder"],
            )
            call(PORT_B, "/v1/chat/completions", {"messages": [{"role": "user", "content": "hello from B"}]}, headers=key)
            check(
                "writing on one server does not touch the other",
                call(PORT_B, "/v1/memory", headers=key)[1]["chunks"] == 1 and call(PORT_A, "/v1/memory")[1]["chunks"] == 3,
            )
            status, cleared = call(PORT_A, "/v1/memory", method="DELETE")
            check(
                "DELETE /v1/memory empties the memory and archives the old files",
                cleared["chunks"] == 0 and cleared["archived_to"] and Path(cleared["archived_to"], "chunks.jsonl").exists(),
            )
        finally:
            stop(server)
            stop(other)


def run_live(url: str, api_key: str | None) -> None:
    """Read-only smoke test against an already-running server (never writes to or clears memory)."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    red_png = make_png_data_uri(64, 64, (220, 20, 20))

    status, health = call(url, "/health", headers=headers)
    has_vision = bool(health.get("vision"))
    check("live GET /health is 200", status == 200 and health.get("status") == "ok", str(health))

    status, mem_before = call(url, "/v1/memory", headers=headers)
    chunks_before = mem_before.get("chunks") if status == 200 else None

    # 1. Text + memory.query (read-only)
    status, text_res = call(
        url,
        "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": "Reply with one word: ok."}],
            "max_tokens": 16,
            "temperature": 0.0,
            "memory": {"read": True, "write": False, "query": "smoke test query"},
        },
        headers=headers,
    )
    check(
        "live text request with memory.query (read-only) succeeds without writing",
        status == 200
        and bool(text_res["choices"][0]["message"]["content"].strip())
        and text_res["memory"]["chunks_stored"] == 0,
        repr(text_res.get("choices", [{}])[0].get("message", {}).get("content", "")[:60]) if status == 200 else str(text_res),
    )

    # 2. Vision request (with memory read-only)
    vision_body = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What single color is this image? Answer in one word."},
                    {"type": "image_url", "image_url": {"url": red_png}},
                ],
            }
        ],
        "max_tokens": 24,
        "temperature": 0.0,
        "memory": {"read": True, "write": False, "query": "red color test image"},
    }
    status, vis_res = call(url, "/v1/chat/completions", vision_body, headers=headers)
    if has_vision:
        reply = vis_res["choices"][0]["message"]["content"] if status == 200 else ""
        check(
            "live image + Memorilla (read-only) succeeds",
            status == 200 and bool(reply.strip()) and vis_res["memory"]["chunks_stored"] == 0,
            f"reply={reply.strip()!r}, prompt_tokens={vis_res.get('usage', {}).get('prompt_tokens')}",
        )

        # 3. Captionless image request (memory off)
        cap_body = {
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": red_png}}]}],
            "max_tokens": 24,
            "temperature": 0.0,
            "memory": False,
        }
        status, cap_res = call(url, "/v1/chat/completions", cap_body, headers=headers)
        check(
            "live captionless image (memory off) succeeds",
            status == 200 and bool(cap_res["choices"][0]["message"]["content"].strip()),
            repr(cap_res.get("choices", [{}])[0].get("message", {}).get("content", "")[:60]) if status == 200 else str(cap_res),
        )
    else:
        err_msg = str(vis_res.get("error", {}).get("message", ""))
        check(
            "live server without mmproj rejects images with 400 explaining why",
            status == 400 and "mmproj" in err_msg.lower(),
            err_msg[:120],
        )

    # 4. Malformed image_url still returns 400
    status, bad_img = call(
        url,
        "/v1/chat/completions",
        {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}], "memory": False},
        headers=headers,
    )
    check("live malformed image_url returns 400", status == 400 and "error" in bad_img)

    if chunks_before is not None:
        chunks_after = call(url, "/v1/memory", headers=headers)[1].get("chunks")
        check("live smoke test did not modify stored memory count", chunks_after == chunks_before, f"{chunks_before} -> {chunks_after}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test Memorilla-Gemma4-Server.")
    parser.add_argument("--live", metavar="URL", help="Run read-only checks against an already-running server (e.g. http://127.0.0.1:8000).")
    parser.add_argument("--api-key", default=None, help="Bearer token for --live mode, if configured.")
    args = parser.parse_args()

    if args.live:
        run_live(args.live, args.api_key)
    else:
        run_offline()

    print("\nFAILURES:", failures or "none")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()