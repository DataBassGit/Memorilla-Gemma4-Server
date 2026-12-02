#!/usr/bin/env python3
"""The llama.cpp decoder in a process of its own. Started by the server; not meant to be run by hand.

PyTorch and llama.cpp each bring their own copy of the GPU runtime. Windows keeps one copy of a library per
file name in a process, so when both live in the server process llama.cpp ends up on PyTorch's copy. Here
llama.cpp is alone: this file must never import torch.

The server sends ("start", segments) and ("push", token). Each is answered with ("ok", positions used)
followed by the next-token scores as raw float32 bytes, or with ("error", message).
"""

from __future__ import annotations

import os
import sys
from multiprocessing.connection import Client
from conversation import BadRequest
from llama_backend import LlamaDecoder


def main() -> None:
    address = sys.argv[1]
    connection = Client(address, authkey=bytes.fromhex(os.environ.pop("MEMORILLA_WORKER_KEY")))
    settings = connection.recv()
    try:
        os.environ.setdefault("ROCBLAS_USE_HIPBLASLT", "1")
        decoder = LlamaDecoder(**settings)
    except SystemExit as stop:
        connection.send(("error", str(stop)))
        return
    except Exception as error:  # report anything else too, so the server can show it
        connection.send(("error", f"{type(error).__name__}: {error}"))
        raise
    connection.send(
        (
            "ready",
            {
                "n_ctx": decoder.n_ctx,
                "n_ubatch": decoder.n_ubatch,
                "n_vocab": decoder.n_vocab,
                "n_embd": decoder.n_embd,
                "n_embd_inp": decoder.n_embd_inp,
                "gpu": decoder.gpu,
                "has_vision": decoder.has_vision,
                "name": decoder.name,
                "torch_loaded": "torch" in sys.modules,
            },
        )
    )
    while True:
        try:
            message = connection.recv()
        except (EOFError, OSError):
            break  # the server went away
        try:
            kind = message[0]
            if kind == "count_mtmd":
                text, image_sizes = message[1]
                connection.send(("count", decoder.count_mtmd(text, image_sizes)))
                continue
            if kind == "start_no_logits":
                decoder.start(message[1])
                connection.send(("ok_no_logits", decoder.n_past))
                continue
            if kind == "step_sample":
                token, temperature, top_p, top_k, seed, reset_rng = message[1]
                sampled = decoder.step_sample(
                    token,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    seed=seed,
                    reset_rng=reset_rng,
                )
                connection.send(("token", (decoder.n_past, sampled)))
                continue
            if kind == "start":
                decoder.start(message[1])
            elif kind == "push":
                decoder.push(message[1])
            else:
                break
            scores = decoder.logits().tobytes() if decoder.n_past else b""
            connection.send(("ok", decoder.n_past))
            connection.send_bytes(scores)
        except BadRequest as error:
            connection.send(("bad_request", str(error)))
        except RuntimeError as error:
            connection.send(("error", str(error)))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:  # Ctrl+C in the server's console reaches this process too
        pass