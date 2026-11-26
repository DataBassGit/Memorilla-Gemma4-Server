"""Server settings: defaults, the YAML file that overrides them, and path resolution."""

from __future__ import annotations

import copy
from pathlib import Path

DEFAULTS: dict = {
    "server": {
        "host": "127.0.0.1",
        "port": 8000,
        "model_name": "memorilla-gemma4",
        "api_key": None,
        "cors": True,
    },
    "decoder": {
        "model": "google/gemma-4-26B-A4B-it",
        "backend": "transformers",
        "loader": "auto",
        "int4_experts": True,
        "vram_fraction": 0.65,
        "cache_dir": None,
        "gguf": None,
        "gguf_repo": None,
        "gguf_file": None,
        "mmproj": None,
        "mmproj_repo": None,
        "mmproj_file": None,
        "mmproj_use_gpu": True,
        "n_ubatch": None,
        "image_min_tokens": None,
        "image_max_tokens": None,
        "n_ctx": 16384,
        "n_gpu_layers": -1,
        "n_batch": 2048,
        "n_threads": None,
        "embd_scale": 1.0,
        "separate_process": True,
        "load_mode": "auto",
        "llama_lib_dir": None,
        "llama_dll_dirs": [],
    },
    "adapter": {
        "repo": "DataPhreak/Memorilla-Gemma4-26B-A4B",
        "revision": None,
        "subfolder": None,
        "dir": "adapter",
    },
    "encoder": {
        "model": "Qwen/Qwen3-Embedding-4B",
        "device": "auto",
        "max_length": 8192,
        "cache_dir": None,
    },
    "memory": {
        "dir": "memory",
        "read": True,
        "write": True,
        "ingest_history": True,
        "chunk_chars": 1500,
        "max_chunks": 0,
        "user_label": "User",
        "assistant_label": "Assistant",
    },
    "prompt": {
        "system_prompt": "You are a helpful assistant.",
        "history": "all",
        "max_prompt_tokens": 8192,
    },
    "generation": {
        "max_new_tokens": 512,
        "max_new_tokens_limit": 2048,
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 64,
    },
}


def _merge(base: dict, override: dict, where: str) -> dict:
    for key, value in override.items():
        if key not in base:
            known = ", ".join(sorted(base))
            raise SystemExit(f"Unknown setting '{where}{key}' in the config file. Known settings here: {known}.")
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise SystemExit(f"Setting '{where}{key}' must be a section with its own settings.")
            _merge(base[key], value, f"{where}{key}.")
        else:
            base[key] = value
    return base


def default_config(folder: Path) -> Path | None:
    """config.yaml in `folder`, created from config.example.yaml the first time. None if neither exists."""
    config, example = folder / "config.yaml", folder / "config.example.yaml"
    if not config.exists() and example.exists():
        import shutil

        shutil.copyfile(example, config)
        print(f"[Setup] Created {config} from config.example.yaml. Edit it to change settings.")
    return config if config.exists() else None


def load_settings(path: str | Path | None) -> dict:
    """Defaults overridden by the YAML file at ``path``; relative folders are resolved against that file."""
    settings = copy.deepcopy(DEFAULTS)
    base_dir = Path.cwd()
    if path is not None:
        import yaml

        path = Path(path).expanduser().resolve()
        if not path.exists():
            raise SystemExit(f"Config file not found: {path}")
        with path.open(encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        if not isinstance(loaded, dict):
            raise SystemExit(f"{path} must contain sections such as 'server:' and 'decoder:'.")
        _merge(settings, loaded, "")
        base_dir = path.parent
    for section, key in (("adapter", "dir"), ("memory", "dir")):
        folder = Path(str(settings[section][key])).expanduser()
        settings[section][key] = str(folder if folder.is_absolute() else (base_dir / folder))
    for key in ("gguf", "llama_lib_dir"):
        if settings["decoder"].get(key):
            location = Path(str(settings["decoder"][key])).expanduser()
            settings["decoder"][key] = str(location if location.is_absolute() else (base_dir / location))
    settings["server"]["port"] = int(settings["server"]["port"])
    for key in ("gguf", "mmproj", "llama_lib_dir"):
        if settings["decoder"].get(key):
            location = Path(str(settings["decoder"][key])).expanduser()
            settings["decoder"][key] = str(location if location.is_absolute() else (base_dir / location))

    dec = settings["decoder"]
    n_ctx = int(dec.get("n_ctx") or 16384)
    n_batch = int(dec.get("n_batch") or 2048)
    for key in ("n_ubatch", "image_min_tokens", "image_max_tokens"):
        if dec.get(key) is not None:
            try:
                value = int(dec[key])
            except (TypeError, ValueError):
                raise SystemExit(f"decoder.{key} must be a positive integer, got {dec[key]!r}.") from None
            if value < 1:
                raise SystemExit(f"decoder.{key} must be >= 1, got {value}.")
            dec[key] = value
    if dec["n_ubatch"] is not None and dec["n_ubatch"] > n_batch:
        raise SystemExit(f"decoder.n_ubatch ({dec['n_ubatch']}) cannot exceed decoder.n_batch ({n_batch}).")
    if dec["image_min_tokens"] is not None and dec["image_max_tokens"] is not None:
        if dec["image_min_tokens"] > dec["image_max_tokens"]:
            raise SystemExit(
                f"decoder.image_min_tokens ({dec['image_min_tokens']}) cannot exceed "
                f"decoder.image_max_tokens ({dec['image_max_tokens']})."
            )
    if dec["image_max_tokens"] is not None and dec["image_max_tokens"] >= n_ctx:
        raise SystemExit(
            f"decoder.image_max_tokens ({dec['image_max_tokens']}) must be smaller than decoder.n_ctx ({n_ctx})."
        )
    settings["base_dir"] = str(base_dir)
    return settings
