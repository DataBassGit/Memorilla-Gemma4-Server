"""OpenAI-compatible chat server with a Memorilla memory.

    python server.py                       # uses config.yaml next to this file (created from config.example.yaml)
    python server.py --config other.yaml   # another server: its own port, memory module and memory
    python server.py --port 8001           # override the port from the command line

Endpoints:
    POST   /v1/chat/completions   OpenAI chat completions, streaming or not
    GET    /v1/models
    GET    /v1/memory             how much is stored, and the most recent chunks
    POST   /v1/memory             {"documents": [...]} and/or {"exchanges": [...]} adds to memory by hand
    DELETE /v1/memory             empties the memory (the old files are archived, not deleted)
    GET    /health

Every finished exchange (the user's message and the reply the model gave) is written to this server's memory
folder and is available to all later requests, in this conversation or a new one.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import json
import os
import queue
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from conversation import BadRequest
from settings import default_config, load_settings

QUEUE_POLL_SECONDS = 1.0


class ChatJob:
    """One chat request travelling from the web server's event loop to the worker thread and back."""

    def __init__(
        self,
        loop,
        messages,
        params,
        read_memory: bool,
        write_memory: bool,
        memory_query: str | None = None,
    ) -> None:
        self.loop = loop
        self.events: asyncio.Queue = asyncio.Queue()
        self.cancel = threading.Event()
        self.messages, self.params = messages, params
        self.read_memory, self.write_memory = read_memory, write_memory
        self.memory_query = memory_query

    def emit(self, event: dict) -> None:
        self.loop.call_soon_threadsafe(self.events.put_nowait, event)


class Worker(threading.Thread):
    """The only thread that touches the models and the memory store; requests are served one at a time."""

    def __init__(self, engine) -> None:
        super().__init__(daemon=True, name="memorilla-worker")
        self.engine = engine
        self.jobs: queue.Queue = queue.Queue()

    def submit(self, job: ChatJob) -> None:
        self.jobs.put(("chat", job))

    def call(self, function, *args) -> concurrent.futures.Future:
        future: concurrent.futures.Future = concurrent.futures.Future()
        self.jobs.put(("call", (function, args, future)))
        return future

    def run(self) -> None:
        while True:
            kind, payload = self.jobs.get()
            if kind == "call":
                function, args, future = payload
                try:
                    future.set_result(function(*args))
                except BaseException as error:  # handed to the request that asked
                    future.set_exception(error)
                continue
            job: ChatJob = payload
            if job.cancel.is_set():
                continue
            try:
                for event in self.engine.chat(
                    job.messages,
                    job.params,
                    job.read_memory,
                    job.write_memory,
                    job.cancel.is_set,
                    memory_query=job.memory_query,
                ):
                    job.emit(event)
            except BadRequest as error:
                print(f"[Error] 400 Bad Request: {error}", file=sys.stderr, flush=True)
                job.emit({"type": "error", "status": 400, "message": str(error)})
            except Exception as error:
                traceback.print_exc()
                job.emit({"type": "error", "status": 500, "message": f"{type(error).__name__}: {error}"})


def error_body(message: str, kind: str = "invalid_request_error") -> dict:
    return {"error": {"message": message, "type": kind, "param": None, "code": None}}


def create_app(engine, settings: dict):
    from engine import GenerationParams  # imported here so that torch loads only when a server is built

    server, defaults = settings["server"], settings["generation"]
    model_name = str(server["model_name"])
    api_key = server.get("api_key")
    worker = Worker(engine)
    worker.start()
    started = int(time.time())

    app = FastAPI(title="Memorilla chat server", docs_url=None, redoc_url=None)
    if server.get("cors", True):
        app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    def unauthorized(request: Request):
        if not api_key:
            return None
        if request.headers.get("authorization", "") == f"Bearer {api_key}":
            return None
        return JSONResponse(error_body("Invalid or missing API key.", "authentication_error"), status_code=401)

    async def on_worker(function, *args):
        return await asyncio.wrap_future(worker.call(function, *args))

    def read_params(body: dict) -> GenerationParams:
        def number(name: str, fallback):
            value = body.get(name)
            if value is None:
                return fallback
            try:
                return float(value)
            except (TypeError, ValueError):
                raise BadRequest(f"'{name}' must be a number.") from None

        wanted = body.get("max_completion_tokens", body.get("max_tokens"))
        try:
            max_new = int(wanted) if wanted is not None else int(defaults["max_new_tokens"])
        except (TypeError, ValueError):
            raise BadRequest("'max_tokens' must be a whole number.") from None
        stop = body.get("stop")
        stop = [stop] if isinstance(stop, str) else [str(item) for item in (stop or [])]
        seed = body.get("seed")
        return GenerationParams(
            max_new_tokens=max(1, min(max_new, int(defaults["max_new_tokens_limit"]))),
            temperature=number("temperature", float(defaults["temperature"])),
            top_p=number("top_p", float(defaults["top_p"])),
            top_k=int(number("top_k", int(defaults["top_k"]))),
            stop=stop,
            seed=int(seed) if isinstance(seed, (int, float)) else None,
        )

    def memory_switches(body: dict, request: Request) -> tuple[bool, bool, str | None]:
        """Per-request override: "memory": false, or {"read": bool, "write": bool, "query": str}."""
        read, write = bool(settings["memory"]["read"]), bool(settings["memory"]["write"])
        query: str | None = None
        option = body.get("memory")
        if isinstance(option, bool):
            read, write = read and option, write and option
        elif isinstance(option, dict):
            read = read and bool(option.get("read", True))
            write = write and bool(option.get("write", True))
            if option.get("query") is not None:
                if not isinstance(option["query"], str):
                    raise BadRequest("'memory.query' must be a string.")
                query = option["query"]
        if query is None:
            header_query = request.headers.get("x-memory-query")
            if header_query is not None:
                query = header_query
        return read, write, query

    def finish_reason(event: dict) -> str:
        return "length" if event["finish_reason"] == "length" else "stop"

    def usage(event: dict) -> dict:
        return {
            "prompt_tokens": event["prompt_tokens"],
            "completion_tokens": event["completion_tokens"],
            "total_tokens": event["prompt_tokens"] + event["completion_tokens"],
        }

    def memory_report(event: dict) -> dict:
        return {
            "used": event["memory_used"],
            "chunks_read": event["memory_chunks"],
            "chunks_stored": event["chunks_stored"],
            "chunks_total": event["chunks_total"],
        }

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "model": model_name,
            "memory_chunks": len(engine.store),
            "vision": bool(engine.has_vision),
        }

    @app.get("/v1/models")
    async def models(request: Request):
        denied = unauthorized(request)
        if denied:
            return denied
        return {"object": "list", "data": [{"id": model_name, "object": "model", "created": started, "owned_by": "local"}]}

    @app.get("/v1/memory")
    async def memory_status(request: Request, limit: int = 10):
        denied = unauthorized(request)
        if denied:
            return denied
        store = engine.store
        return {
            "chunks": len(store),
            "exchanges": sum(1 for key in store.keys if not key.startswith("doc:")),
            "documents": sum(1 for key in store.keys if key.startswith("doc:")),
            "folder": str(store.dir),
            "encoder": store.encoder_name,
            "recent": await on_worker(store.recent, max(0, min(int(limit), 200))),
        }

    @app.post("/v1/memory")
    async def memory_add(request: Request):
        denied = unauthorized(request)
        if denied:
            return denied
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(error_body("The request body must be JSON."), status_code=400)
        body = body if isinstance(body, dict) else {}
        documents, exchanges = body.get("documents", []), body.get("exchanges", [])
        if isinstance(documents, (str, dict)):
            documents = [documents]
        documents_ok = isinstance(documents, list) and all(
            isinstance(item, str) or (isinstance(item, dict) and isinstance(item.get("text"), str)) for item in documents
        )
        exchanges_ok = isinstance(exchanges, list) and all(
            isinstance(item, dict) and isinstance(item.get("user"), str) and isinstance(item.get("assistant"), str)
            for item in exchanges
        )
        if not documents_ok or not exchanges_ok or not (documents or exchanges):
            return JSONResponse(
                error_body(
                    "Send 'documents' (strings, or objects with 'text' and optional 'title') and/or 'exchanges' "
                    "(objects with 'user' and 'assistant', optionally 'user_label' and 'assistant_label')."
                ),
                status_code=400,
            )
        added = 0
        if exchanges:
            added += await on_worker(engine.add_exchanges, exchanges)
        if documents:
            added += await on_worker(engine.add_documents, documents)
        return {"chunks_added": added, "chunks": len(engine.store)}

    @app.delete("/v1/memory")
    async def memory_clear(request: Request):
        denied = unauthorized(request)
        if denied:
            return denied
        archived = await on_worker(engine.clear_memory)
        return {"chunks": len(engine.store), "archived_to": archived}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        denied = unauthorized(request)
        if denied:
            return denied
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError
        except Exception:
            return JSONResponse(error_body("The request body must be a JSON object."), status_code=400)
        try:
            params = read_params(body)
            read_memory, write_memory, memory_query = memory_switches(body, request)
        except BadRequest as error:
            print(f"[Error] 400 Bad Request: {error}", file=sys.stderr, flush=True)
            return JSONResponse(error_body(str(error)), status_code=400)
        job = ChatJob(
            asyncio.get_running_loop(),
            body.get("messages"),
            params,
            read_memory,
            write_memory,
            memory_query,
        )
        worker.submit(job)
        completion_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())

        checked = [time.monotonic()]

        async def next_event():
            """Wait for the worker, giving up if the client has gone away (checked about once a second)."""
            while True:
                if time.monotonic() - checked[0] >= QUEUE_POLL_SECONDS:
                    checked[0] = time.monotonic()
                    if await request.is_disconnected():
                        job.cancel.set()
                        return None
                try:
                    return await asyncio.wait_for(job.events.get(), timeout=QUEUE_POLL_SECONDS)
                except asyncio.TimeoutError:
                    continue

        first = await next_event()
        if first is None:
            return JSONResponse(error_body("Client disconnected."), status_code=499)
        if first["type"] == "error":
            kind = "invalid_request_error" if first["status"] == 400 else "server_error"
            return JSONResponse(error_body(first["message"], kind), status_code=first["status"])

        if not body.get("stream"):
            while True:
                event = await next_event()
                if event is None:
                    return JSONResponse(error_body("Client disconnected."), status_code=499)
                if event["type"] == "error":
                    return JSONResponse(error_body(event["message"], "server_error"), status_code=event["status"])
                if event["type"] == "done":
                    return {
                        "id": completion_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_name,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": event["text"]},
                                "finish_reason": finish_reason(event),
                            }
                        ],
                        "usage": usage(event),
                        "memory": memory_report(event),
                    }

        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))

        def chunk(delta: dict, reason=None, extra: dict | None = None) -> str:
            payload = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
            }
            payload.update(extra or {})
            return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

        async def stream():
            try:
                yield chunk({"role": "assistant", "content": ""})
                while True:
                    event = await job.events.get()
                    if event["type"] == "delta":
                        yield chunk({"content": event["text"]})
                    elif event["type"] == "error":
                        yield f"data: {json.dumps(error_body(event['message'], 'server_error'))}\n\n"
                        break
                    elif event["type"] == "done":
                        yield chunk({}, finish_reason(event), {"memory": memory_report(event)})
                        if include_usage:
                            payload = {
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [],
                                "usage": usage(event),
                            }
                            yield f"data: {json.dumps(payload)}\n\n"
                        break
                yield "data: [DONE]\n\n"
            finally:
                job.cancel.set()  # stops generation if the client left mid-stream; harmless otherwise

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        )

    return app


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="OpenAI-compatible chat server with a Memorilla memory.")
    parser.add_argument("--config", default=None, help="Settings file (default: config.yaml next to server.py).")
    parser.add_argument("--host", default=None, help="Override server.host.")
    parser.add_argument("--port", type=int, default=None, help="Override server.port.")
    args = parser.parse_args()

    config_path = Path(args.config) if args.config else default_config(here)
    settings = load_settings(config_path)
    if args.host:
        settings["server"]["host"] = args.host
    if args.port:
        settings["server"]["port"] = args.port
    host, port = settings["server"]["host"], settings["server"]["port"]
    print(f"[Setup] Settings: {config_path or 'built-in defaults'} | server folder {settings['base_dir']}")

    # Settings the training runs used on Windows ROCm; left alone if already set, harmless elsewhere.
    for name, value in (
        ("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1"),
        ("PYTORCH_HIP_ALLOC_CONF", "garbage_collection_threshold:0.6"),
        ("TOKENIZERS_PARALLELISM", "false"),
    ):
        os.environ.setdefault(name, value)

    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    from engine import Engine

    engine = Engine(settings)

    import uvicorn

    app = create_app(engine, settings)
    shown = "localhost" if host in ("0.0.0.0", "127.0.0.1") else host
    print(f"\n[Server] Ready. OpenAI base URL: http://{shown}:{port}/v1  (model name: {settings['server']['model_name']})")
    print("[Server] One request is served at a time; others wait in line. Ctrl+C to stop.\n")
    # ws="none": the server has no websocket endpoints, and uvicorn would otherwise import whatever
    # `websockets` package it finds, which fails when an old copy is on the path.
    uvicorn.run(app, host=host, port=port, log_level="info", ws="none")


if __name__ == "__main__":
    main()
