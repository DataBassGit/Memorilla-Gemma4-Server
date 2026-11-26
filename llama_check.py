#!/usr/bin/env python3
"""Load the GGUF decoder in llama.cpp by itself, to tell a problem with the file from one with the library.

    python llama_check.py            # the GGUF and the llama.cpp library from config.yaml
    python llama_check.py --stock    # the same GGUF with the library inside llama-cpp-python, on the CPU
    python llama_check.py --gguf other.gguf --config other\\config.yaml

Nothing but llama.cpp is loaded: no PyTorch, no encoder, no memory module, so it starts in seconds. If the
file loads with --stock and not without it, the file is fine and the library in decoder.llama_lib_dir is the
problem. llama.cpp's own messages go to llama_check.log.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from llama_backend import LlamaDecoder
from settings import default_config, load_settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="Settings file (default: config.yaml next to this file).")
    parser.add_argument("--gguf", default=None, help="Load this file instead of the one in the config.")
    parser.add_argument("--stock", action="store_true", help="Use the library inside llama-cpp-python, on the CPU.")
    args = parser.parse_args()

    config = Path(args.config) if args.config else default_config(Path(__file__).resolve().parent)
    settings = load_settings(config)
    decoder = settings["decoder"]
    gguf = args.gguf or decoder.get("gguf")
    if not gguf:
        if not (decoder.get("gguf_repo") and decoder.get("gguf_file")):
            raise SystemExit("Nothing to load: set decoder.gguf (or gguf_repo and gguf_file) in the config, or pass --gguf.")
        from huggingface_hub import hf_hub_download

        gguf = hf_hub_download(decoder["gguf_repo"], decoder["gguf_file"], cache_dir=decoder.get("cache_dir"))
    options = dict(
        n_ctx=2048,
        n_gpu_layers=int(decoder.get("n_gpu_layers", -1)),
        n_batch=512,
        n_threads=decoder.get("n_threads"),
        load_mode=str(decoder.get("load_mode") or "auto"),
        library_dir=decoder.get("llama_lib_dir"),
        extra_library_dirs=decoder.get("llama_dll_dirs"),
        log_path=Path(settings["base_dir"]) / "llama_check.log",
    )
    if args.stock:
        os.environ.pop("LLAMA_CPP_LIB_PATH", None)
        options.update(library_dir=None, extra_library_dirs=None, n_gpu_layers=0)
    print(f"[Check] Settings: {config or 'built-in defaults'}")
    print(f"[Check] File: {gguf}")
    llama = LlamaDecoder(gguf, **options)
    print(
        f"[Check] Loaded. Vocabulary {llama.n_vocab}, width {llama.n_embd}, context {llama.n_ctx}, "
        f"GPU backend: {'yes' if llama.gpu else 'no'}, PyTorch in the process: {'torch' in sys.modules}"
    )


if __name__ == "__main__":
    main()
