"""The models behind the server: frozen decoder, Memorilla memory module, embedding encoder, memory store.

One `Engine` owns everything. It is not thread-safe; the server runs every call on a single worker thread.

What a chat request does:

1. Earlier exchanges in the request that the store has not seen are written to memory.
2. The latest user message is embedded. The memory module reads every stored chunk embedding, conditioned on
   that question embedding, and produces 16 memory tokens.
3. The prompt is rendered exactly as in training: the system prompt ends with ``Memory<|memory|>x16Memory``,
   and the memory tokens replace the placeholder embeddings.
4. The decoder generates. When it finishes, the user message and the reply are written to memory together.
"""

from __future__ import annotations

import importlib.util
import os
import signal
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

# A broken torchaudio binary must not break `import transformers` (same guard as apply_gemma4_patch.py).
try:
    import torchaudio  # noqa: F401
except (ImportError, OSError):
    _orig_find_spec = importlib.util.find_spec

    def _safe_find_spec(name, *args, **kwargs):
        if name == "torchaudio" or name.startswith("torchaudio."):
            return None
        return _orig_find_spec(name, *args, **kwargs)

    importlib.util.find_spec = _safe_find_spec

import numpy as np
import torch

from conversation import (
    MEMORY_TOKEN,
    BadRequest,
    document_chunks,
    drop_oldest_exchange,
    exchange_chunks,
    exchange_pairs,
    normalize_messages,
    select_history,
)
from memory_store import MemoryStore, document_key, exchange_key

THOUGHT_STUB = "<|channel>thought\n<channel|>"
THOUGHT_OPEN, THOUGHT_CLOSE = "<|channel>", "<channel|>"
EXTRA_STOP_TOKENS = ("<turn|>", "<end_of_turn>", "<|im_end|>", "<|endoftext|>")
CHECKPOINT_FILES = ("memory.pt", "config.json")


def memory_placeholder(num_memories: int) -> str:
    """The text upstream appends to the system prompt to reserve the memory positions (memorilla.data)."""
    return f"\nMemory{MEMORY_TOKEN * num_memories}Memory"


@dataclass
class GenerationParams:
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 64
    stop: list[str] = field(default_factory=list)
    seed: int | None = None


# ----------------------------------------------------------------------------- setup helpers
def install_gemma4_patch(required: bool, vram_fraction: float | None):
    """Install the Gemma 4 runtime patch (4-bit expert loader, scale hooks) with its training features off."""
    for variable in ("MEMORILLA_STAGE_DIR", "MEMORILLA_OUTPUT_DIR"):
        os.environ.pop(variable, None)
    if vram_fraction:
        os.environ["MEMORILLA_VRAM_FRACTION"] = str(vram_fraction)
    try:
        import apply_gemma4_patch
    except ImportError as error:
        if required:
            raise SystemExit(
                "apply_gemma4_patch.py must sit next to server.py to load the 4-bit Gemma 4 decoder."
            ) from error
        print(f"[Setup] apply_gemma4_patch not found ({error}); running unpatched.")
        return None

    from transformers import AutoConfig

    genuine_config_loader = AutoConfig.from_pretrained
    apply_gemma4_patch.install_runtime_monkeypatch()

    # The patch's AutoConfig hook assumes a config comes back, but transformers also calls it expecting
    # (config, unused_kwargs). Same aliasing as the patch, tuple-safe, so other decoders load too.
    alias = getattr(apply_gemma4_patch, "_alias_gemma4_text_config_attrs", None)
    if alias is not None and getattr(genuine_config_loader, "__func__", None) is not None:

        @classmethod
        def _tuple_safe_from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
            result = genuine_config_loader.__func__(cls, pretrained_model_name_or_path, *args, **kwargs)
            alias(result[0] if isinstance(result, tuple) else result)
            return result

        AutoConfig.from_pretrained = _tuple_safe_from_pretrained

    # The patch also carries the training run's checkpoint manager. A server saves no training state.
    manager = apply_gemma4_patch.RESUME_MANAGER
    manager.output_dir = None
    manager.save_every_steps = 0
    manager.save_every_seconds = 0
    manager.pending_state = None
    manager.reset = lambda *a, **kw: None
    manager.save_checkpoint = lambda *a, **kw: None
    manager.register_model = lambda *a, **kw: None
    return apply_gemma4_patch


def ensure_adapter(settings: dict) -> Path:
    """Return the folder holding this server's memory module, downloading it there on first start.

    The module is copied into the server's own folder (not left in the shared Hugging Face cache) so that
    every server has its own copy.
    """
    adapter = settings["adapter"]
    folder = Path(adapter["dir"])
    target = folder / adapter["subfolder"] if adapter.get("subfolder") else folder
    if (target / "memory.pt").exists():
        return target
    if not adapter.get("repo"):
        raise SystemExit(f"No memory module at {target} and adapter.repo is not set, so there is nothing to download.")
    from huggingface_hub import snapshot_download

    prefix = f"{adapter['subfolder']}/" if adapter.get("subfolder") else ""
    print(f"[Setup] Downloading the memory module {adapter['repo']} into {folder} ...")
    folder.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=adapter["repo"],
        revision=adapter.get("revision"),
        local_dir=str(folder),
        allow_patterns=[prefix + name for name in CHECKPOINT_FILES],
    )
    if not (target / "memory.pt").exists():
        raise SystemExit(f"{adapter['repo']} has no {prefix}memory.pt; check adapter.repo and adapter.subfolder.")
    return target


def resolve_loader(decoder: dict) -> str:
    """Pick the decoder loader: the 4-bit Gemma 4 loader for Gemma 4 models, plain transformers otherwise."""
    loader = str(decoder.get("loader", "auto")).lower()
    if loader in ("gemma4-int4", "transformers"):
        return loader
    if loader != "auto":
        raise SystemExit(f"decoder.loader must be auto, gemma4-int4 or transformers, not {loader!r}.")
    name = str(decoder["model"]).lower()
    if "gemma-4" in name or "gemma4" in name:
        return "gemma4-int4"
    try:
        from transformers import AutoConfig

        model_type = str(AutoConfig.from_pretrained(decoder["model"], cache_dir=decoder.get("cache_dir")).model_type)
    except Exception as error:  # the real load reports the problem properly
        print(f"[Setup] Could not read the decoder's config to pick a loader ({type(error).__name__}).")
        model_type = ""
    return "gemma4-int4" if "gemma4" in model_type.lower().replace("-", "").replace("_", "") else "transformers"


class TextEncoder:
    """Qwen3-Embedding through transformers: last-token pooling, L2-normalised, no instruction prefix.

    This is how upstream embeds both documents and questions; the same code reproduced upstream's stored
    embeddings at cosine 0.9998 in the evaluation.
    """

    def __init__(self, settings: dict) -> None:
        from transformers import AutoModel, AutoTokenizer

        name, cache_dir = settings["model"], settings.get("cache_dir")
        wanted = str(settings.get("device", "auto")).lower()
        self.device = torch.device(("cuda:0" if torch.cuda.is_available() else "cpu") if wanted == "auto" else wanted)
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left", cache_dir=cache_dir)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        try:
            model = AutoModel.from_pretrained(name, dtype=dtype, cache_dir=cache_dir)
        except TypeError:  # older transformers name the argument torch_dtype
            model = AutoModel.from_pretrained(name, torch_dtype=dtype, cache_dir=cache_dir)
        self.model = model.to(self.device).eval()
        self.name = str(name)
        self.dim = int(self.model.config.hidden_size)
        self.max_length = int(settings.get("max_length", 8192))
        self.batch_size = 8
        print(f"[Setup] Encoder {name} on {self.device} ({dtype}), {self.dim}-dimensional.")

    @torch.inference_mode()
    def embed(self, texts: list[str]) -> np.ndarray:
        """Float16 array ``[len(texts), dim]``."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float16)
        rows = []
        for start in range(0, len(texts), self.batch_size):
            chunk = [text if text else " " for text in texts[start : start + self.batch_size]]
            encoded = self.tok(
                chunk, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
            ).to(self.device)
            hidden = self.model(**encoded).last_hidden_state
            mask = encoded["attention_mask"]
            if bool((mask[:, -1] == 1).all()):  # left padded: the last position is every row's last token
                pooled = hidden[:, -1]
            else:
                last = mask.sum(dim=1) - 1
                pooled = hidden[torch.arange(hidden.size(0), device=hidden.device), last]
            rows.append(torch.nn.functional.normalize(pooled.float(), p=2, dim=1).cpu().numpy().astype(np.float16))
        return np.concatenate(rows)


class _Decoding:
    """State of one generation: the prompt embeddings, the KV cache and the tokens fed back so far."""

    def __init__(self, engine: "Engine", embeds) -> None:
        self.engine = engine
        self.embeds = embeds
        self.mask = torch.ones((1, embeds.size(1)), dtype=torch.long, device=engine.device)
        self.past = None
        self.current = embeds
        self.fed: list = []

    @torch.inference_mode()
    def next_logits(self):
        engine = self.engine
        if engine.kv_cache:
            hidden, self.past = engine._backbone(self.current, self.mask, past=self.past, use_cache=True)
            if self.past is None:
                print("[Generate] The decoder returned no KV cache; falling back to full re-forward (slow).")
                engine.kv_cache = False
        else:
            hidden, _ = engine._backbone(torch.cat([self.embeds, *self.fed], dim=1), self.mask)
        return engine._logits(hidden[:, -1, :])[0].float().cpu()

    @torch.inference_mode()
    def next_token(self, params: GenerationParams, generator) -> int:
        return sample_token(self.next_logits(), params, generator)

    @torch.inference_mode()
    def push(self, token_id: int) -> None:
        engine = self.engine
        self.current = engine.embed(torch.tensor([[token_id]], device=engine.device))
        self.fed.append(self.current)
        self.mask = torch.cat([self.mask, torch.ones((1, 1), dtype=self.mask.dtype, device=engine.device)], dim=1)


class _LlamaDecoding:
    """The same two operations as `_Decoding`, carried out by llama.cpp."""

    def __init__(self, engine: "Engine", segments: list) -> None:
        self.llama = engine.llama
        self.llama.start(segments, return_logits=False)
        self._pending_token: int | None = None
        self._first_token = True

    def next_logits(self):
        if self._pending_token is not None:
            token = self._pending_token
            self._pending_token = None
            self.llama.push(token)
        return torch.from_numpy(self.llama.logits())

    def next_token(self, params: GenerationParams, generator) -> int:
        token = self._pending_token
        self._pending_token = None
        reset_rng = self._first_token
        self._first_token = False
        return self.llama.step_sample(
            token,
            temperature=params.temperature,
            top_p=params.top_p,
            top_k=params.top_k,
            seed=params.seed,
            reset_rng=reset_rng,
        )

    def push(self, token_id: int) -> None:
        self._pending_token = int(token_id)


def resolve_gguf(decoder: dict) -> str:
    """The GGUF file for the llama.cpp backend: a local path, or a file fetched into the Hugging Face cache."""
    if decoder.get("gguf"):
        return str(decoder["gguf"])
    if decoder.get("gguf_repo") and decoder.get("gguf_file"):
        from huggingface_hub import hf_hub_download

        print(f"[Setup] Fetching {decoder['gguf_file']} from {decoder['gguf_repo']} (Hugging Face cache) ...")
        return hf_hub_download(decoder["gguf_repo"], decoder["gguf_file"], cache_dir=decoder.get("cache_dir"))
    raise SystemExit(
        "decoder.backend is llama_cpp, so the config needs decoder.gguf (a path to a .gguf file) or "
        "decoder.gguf_repo with decoder.gguf_file."
    )

MAX_IMAGE_BYTES = 25 * 1024 * 1024  # 25 MB safety cap


def resolve_mmproj(decoder: dict) -> str | None:
    """Optional vision projector GGUF: local path, HF cache (reusing gguf_repo if mmproj_repo is null), or None."""
    if decoder.get("mmproj"):
        return str(decoder["mmproj"])
    filename = decoder.get("mmproj_file")
    repo = decoder.get("mmproj_repo") or (decoder.get("gguf_repo") if filename else None)
    if repo and filename:
        from huggingface_hub import hf_hub_download

        print(f"[Setup] Fetching {filename} from {repo} (Hugging Face cache) ...")
        return hf_hub_download(repo, filename, cache_dir=decoder.get("cache_dir"))
    if decoder.get("mmproj_repo") or filename:
        raise SystemExit(
            "To fetch mmproj from Hugging Face, set decoder.mmproj_file and decoder.mmproj_repo "
            "(or leave mmproj_repo null to reuse decoder.gguf_repo)."
        )
    return None


def load_rgb_image(source: str) -> tuple[int, int, bytes]:
    """Load a data URI, http(s) URL, or local file into ``(width, height, rgb24_bytes)``."""
    import base64
    import io
    import urllib.request

    try:
        from PIL import Image, ImageOps
    except ImportError:
        raise BadRequest(
            "This request includes an image, but Pillow is not installed on the server (pip install pillow)."
        ) from None

    try:
        if source.startswith("data:"):
            header, _, payload = source.partition(",")
            if not payload:
                raise BadRequest("Malformed data: image URI (missing comma separator).")
            raw = base64.b64decode(payload) if ";base64" in header.lower() else payload.encode("utf-8")
        elif source.startswith(("http://", "https://")):
            req = urllib.request.Request(source, headers={"User-Agent": "Memorilla-Server/1.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw = resp.read(MAX_IMAGE_BYTES + 1)
            if len(raw) > MAX_IMAGE_BYTES:
                raise BadRequest(f"Image at {source[:80]} exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MB limit.")
        else:
            path = Path(source).expanduser()
            if not path.is_file():
                raise BadRequest(f"Image file not found: {source}")
            if path.stat().st_size > MAX_IMAGE_BYTES:
                raise BadRequest(f"Image {path.name} exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MB limit.")
            raw = path.read_bytes()

        with Image.open(io.BytesIO(raw)) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.getchannel("A"))
                rgb = bg
            else:
                rgb = img.convert("RGB")
            return rgb.width, rgb.height, rgb.tobytes()
    except BadRequest:
        raise
    except Exception as error:
        raise BadRequest(f"Could not load image ({type(error).__name__}: {error}).") from None


def sample_token(logits, params: GenerationParams, generator) -> int:
    """Greedy at temperature 0, otherwise temperature, top-k and nucleus sampling."""
    if params.temperature is None or params.temperature <= 1e-5:
        return int(logits.argmax())
    if params.top_k and 0 < params.top_k < logits.numel():
        values, indices = torch.topk(logits, params.top_k, sorted=True)
        probs = torch.softmax(values / params.temperature, dim=-1)
        if params.top_p is not None and params.top_p < 1.0:
            keep = (probs.cumsum(0) - probs) < params.top_p  # always keeps the most likely token
            probs = probs * keep
            probs = probs / probs.sum()
        choice = torch.multinomial(probs, 1, generator=generator)
        return int(indices[choice])
    logits = logits / params.temperature
    probs = torch.softmax(logits, dim=-1)
    if params.top_p is not None and params.top_p < 1.0:
        ordered, order = probs.sort(descending=True)
        keep = (ordered.cumsum(0) - ordered) < params.top_p  # always keeps the most likely token
        ordered = ordered * keep
        choice = torch.multinomial(ordered / ordered.sum(), 1, generator=generator)
        return int(order[choice])
    return int(torch.multinomial(probs, 1, generator=generator))


# ----------------------------------------------------------------------------- engine
class Engine:
    def __init__(self, settings: dict) -> None:
        from transformers import AutoTokenizer

        self.settings = settings
        decoder = settings["decoder"]
        # The patch reads training options from the command line; a server has none to give it.
        sys.argv = sys.argv[:1]

        backend = str(decoder.get("backend", "transformers")).lower()
        if backend not in ("transformers", "llama_cpp"):
            raise SystemExit(f"decoder.backend must be transformers or llama_cpp, not {backend!r}.")
        loader = "llama_cpp" if backend == "llama_cpp" else resolve_loader(decoder)
        patch = install_gemma4_patch(required=loader == "gemma4-int4", vram_fraction=decoder.get("vram_fraction"))
        adapter_dir = ensure_adapter(settings)
        self.llama, self.dec = None, None

        from memorilla.llm import inject_memory
        from memorilla.memory import MemoryModule
        from memorilla.utils import prepare_tokenizer

        self.inject_memory = inject_memory
        name, cache_dir = decoder["model"], decoder.get("cache_dir")
        on_gpu = torch.cuda.is_available()
        if backend == "llama_cpp":
            from llama_backend import LlamaDecoder, LlamaProcess

            gguf = resolve_gguf(decoder)
            if on_gpu:
                try:
                    free, total = torch.cuda.mem_get_info()
                    print(f"[Setup] GPU memory before loading the decoder: {free / 2**30:.1f} GB free of {total / 2**30:.1f} GB")
                except Exception:
                    pass
            print(f"[Setup] Loading decoder {gguf} in llama.cpp; tokenizer and chat template from {name} ...")
            # By default llama.cpp runs in a process of its own, so that its GPU runtime and PyTorch's stay apart.
            decoder_class = LlamaProcess if decoder.get("separate_process", True) else LlamaDecoder
            mmproj = resolve_mmproj(decoder)
            self.llama = decoder_class(
                gguf,
                n_ctx=int(decoder.get("n_ctx") or 16384),
                n_gpu_layers=int(decoder.get("n_gpu_layers", -1)),
                n_batch=int(decoder.get("n_batch") or 2048),
                n_threads=decoder.get("n_threads"),
                load_mode=str(decoder.get("load_mode") or "auto"),
                library_dir=decoder.get("llama_lib_dir"),
                extra_library_dirs=decoder.get("llama_dll_dirs"),
                log_path=Path(settings["base_dir"]) / "llama.log",
                mmproj=mmproj,
                mmproj_use_gpu=bool(decoder.get("mmproj_use_gpu", True)),
                n_ubatch=decoder.get("n_ubatch"),
                image_min_tokens=decoder.get("image_min_tokens"),
                image_max_tokens=decoder.get("image_max_tokens"),
            )
            self.tok = AutoTokenizer.from_pretrained(name, cache_dir=cache_dir)
            if len(self.tok) > self.llama.n_vocab:
                raise SystemExit(
                    f"The tokenizer of {name} has {len(self.tok)} tokens but {self.llama.name} only has "
                    f"{self.llama.n_vocab}. decoder.model must be the model the GGUF file was converted from."
                )
            print(f"[Setup] Tokenizer {len(self.tok)} tokens | GGUF vocabulary {self.llama.n_vocab} | width {self.llama.n_embd_inp}")
            self.memory_token_id = prepare_tokenizer(self.tok)
            self.device = torch.device("cuda:0" if on_gpu else "cpu")
            self.autocast = self.device.type == "cuda"
            self.io_dtype = torch.bfloat16 if self.autocast else torch.float32
            try:
                from transformers import GenerationConfig

                generation_eos = GenerationConfig.from_pretrained(name, cache_dir=cache_dir).eos_token_id
            except Exception:
                generation_eos = None
            hidden_size = self.llama.n_embd_inp
        else:
            self._load_torch_decoder(name, cache_dir, loader, patch, decoder, on_gpu, prepare_tokenizer)
            generation_eos = getattr(getattr(self.dec, "generation_config", None), "eos_token_id", None)
            with torch.inference_mode():
                hidden_size = int(self.embed(torch.tensor([[0]], device=self.device)).shape[-1])
        self.has_vision = bool(self.llama and self.llama.has_vision)
        self._finish_setup(name, adapter_dir, loader, generation_eos, hidden_size, MemoryModule)

    def _load_torch_decoder(self, name, cache_dir, loader, patch, decoder, on_gpu, prepare_tokenizer) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"[Setup] Loading decoder {name} with the {loader} loader (downloads to the Hugging Face cache if absent) ...")
        if loader == "gemma4-int4":
            self.dec = patch.load_gemma4_text_decoder(
                name,
                attn_implementation="sdpa",
                torch_dtype=torch.bfloat16,
                int4_experts=bool(decoder.get("int4_experts", True)),
                cache_dir=cache_dir,
            )
        else:
            dtype = torch.bfloat16 if on_gpu else torch.float32
            try:
                self.dec = AutoModelForCausalLM.from_pretrained(
                    name, cache_dir=cache_dir, dtype=dtype, attn_implementation="sdpa"
                )
            except TypeError:
                self.dec = AutoModelForCausalLM.from_pretrained(
                    name, cache_dir=cache_dir, torch_dtype=dtype, attn_implementation="sdpa"
                )
        self.dec.eval()
        # The same three steps memorilla.llm.MemoryLLM takes: tokenizer, memory token, one more embedding row.
        self.tok = AutoTokenizer.from_pretrained(name, cache_dir=cache_dir)
        self.memory_token_id = prepare_tokenizer(self.tok)
        self.dec.resize_token_embeddings(len(self.tok))
        if next(self.dec.parameters()).device.type == "cpu" and on_gpu:
            self.dec.to("cuda:0")
        self.device = next(self.dec.parameters()).device
        self.autocast = self.device.type == "cuda"
        self.io_dtype = torch.bfloat16 if self.autocast else torch.float32

        self.backbone = getattr(self.dec, "model", None)
        if self.backbone is None:
            self.backbone = self.dec.base_model
        self.lm_head = self.dec.lm_head
        self.embed = self.dec.get_input_embeddings()
        text_config = getattr(self.dec.config, "text_config", self.dec.config)
        self.softcap = getattr(text_config, "final_logit_softcapping", None)
        self.kv_cache = True

    def _finish_setup(self, name, adapter_dir, loader, generation_eos, hidden_size, MemoryModule) -> None:
        settings = self.settings
        vocab = self.tok.get_vocab()
        self.has_thought_channel = THOUGHT_OPEN in vocab and THOUGHT_CLOSE in vocab
        self.thought_open_id = vocab.get(THOUGHT_OPEN) if self.has_thought_channel else None
        self.thought_close_id = vocab.get(THOUGHT_CLOSE) if self.has_thought_channel else None
        stop_ids: set[int] = set()
        if isinstance(generation_eos, int):
            stop_ids.add(generation_eos)
        elif isinstance(generation_eos, (list, tuple)):
            stop_ids.update(int(token_id) for token_id in generation_eos)
        if self.tok.eos_token_id is not None:
            stop_ids.add(int(self.tok.eos_token_id))
        stop_ids.update(int(vocab[token]) for token in EXTRA_STOP_TOKENS if token in vocab)
        self.stop_ids = stop_ids

        # Memory module: this server's own copy.
        self.memory = MemoryModule.from_pretrained(adapter_dir)
        if self.memory.config.output_dim != hidden_size:
            raise SystemExit(
                f"The memory module in {adapter_dir} produces {self.memory.config.output_dim}-dimensional tokens but "
                f"{name} has hidden size {hidden_size}. It only works with the decoder family it was trained for."
            )
        self.memory.to(device=self.device, dtype=self.io_dtype).eval()
        self.num_memories = int(self.memory.num_memories)

        self.encoder = TextEncoder(settings["encoder"])
        if self.encoder.dim != self.memory.config.embedding_dim:
            raise SystemExit(
                f"The memory module expects {self.memory.config.embedding_dim}-dimensional embeddings but "
                f"{self.encoder.name} produces {self.encoder.dim}. Use the encoder the module was trained with."
            )
        self.store = MemoryStore(settings["memory"]["dir"], self.encoder.name, self.encoder.dim)

        # The patch installs a Ctrl+C handler that announces a checkpoint save; a server saves none.
        try:
            signal.signal(signal.SIGINT, signal.default_int_handler)
        except ValueError:
            pass
        print(
            f"[Setup] decoder={self.llama.name if self.llama else name} | device={self.device} | memory module={adapter_dir} | memory tokens="
            f"{self.num_memories} | stop ids={sorted(self.stop_ids)} | thought channel={self.has_thought_channel}"
        )
        print(f"[Setup] Memory folder {self.store.dir}: {len(self.store)} chunks.")
        self.self_check(loader)

    def self_check(self, loader: str) -> None:
        """Print what the decoder will receive, so a wrong scale or a wrong prompt shows up at start-up."""
        probe = "What did we talk about last time?"
        vector = torch.from_numpy(self.encoder.embed([probe])).to(self.device, dtype=self.io_dtype)
        with torch.inference_mode():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.autocast):
                tokens = self.memory(vector[None], torch.zeros((1, 1), dtype=torch.bool, device=self.device), vector)
            memory_norm = float(tokens.float().norm(dim=-1).mean())
            if self.llama is None:
                ids = self.tok(probe, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)
                text_norm = float(self.embed(ids).float().norm(dim=-1).mean())
        if self.llama is not None:
            print(
                f"[SelfCheck] memory token norm {memory_norm:.0f} (the PyTorch backend measured about 6,400 for the "
                f"published module on Gemma 4) | llama.cpp context {self.llama.n_ctx} tokens | GPU offload "
                f"{'available' if self.llama.gpu else 'NOT available'}"
            )
        else:
            ratio = memory_norm / max(text_norm, 1e-9)
            print(
                f"[SelfCheck] memory token norm {memory_norm:.0f} | text embedding norm {text_norm:.0f} | ratio "
                f"{ratio:.0f}x (the evaluation runs measured roughly 90x for the published module on Gemma 4)"
            )
            if loader == "gemma4-int4" and not 20 <= ratio <= 400:
                print(
                    "[SelfCheck] WARNING: that ratio is far from the evaluated one. The sqrt(2816) scale may be "
                    "applied twice or not at all; answers will be unreliable until this is resolved."
                )
        prompt, input_ids = self.render(
            str(self.settings["prompt"]["system_prompt"]), [{"role": "user", "content": probe}], True
        )
        print(
            f"[SelfCheck] memory prompt: {input_ids.size(1)} tokens | first tokens "
            f"{self.tok.convert_ids_to_tokens(input_ids[0, :4].tolist())} | ends {prompt[-48:]!r}"
        )

    # -- model calls -----------------------------------------------------------------------
    def _backbone(self, embeds, mask, past=None, use_cache=False):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.autocast):
            out = self.backbone(
                inputs_embeds=embeds, attention_mask=mask, past_key_values=past, use_cache=use_cache, return_dict=True
            )
        return out[0], getattr(out, "past_key_values", None)

    def _logits(self, hidden):
        logits = self.lm_head(hidden).float()
        if self.softcap is not None:
            logits = torch.tanh(logits / self.softcap) * self.softcap
        return logits

    def _start_decoding(self, input_ids, question: str, use_memory: bool):
        """Process the prompt and return an object with next_logits() and push(token)."""
        if self.llama is None:
            return _Decoding(self, self._prompt_embeds(input_ids, question, use_memory))
        ids = input_ids[0].tolist()
        if not use_memory:
            return _LlamaDecoding(self, [("tokens", ids)])
        places = [index for index, token in enumerate(ids) if token == self.memory_token_id]
        if len(places) != self.num_memories or places[-1] - places[0] != self.num_memories - 1:
            raise RuntimeError(f"Expected {self.num_memories} consecutive memory placeholders, found {len(places)}.")
        vectors = self._memory_tokens(question)[0].float().cpu().numpy()
        vectors = vectors * float(self.settings["decoder"].get("embd_scale") or 1.0)
        return _LlamaDecoding(
            self, [("tokens", ids[: places[0]]), ("vectors", vectors), ("tokens", ids[places[-1] + 1 :])]
        )

    @torch.inference_mode()
    def _prompt_embeds(self, input_ids, question: str, use_memory: bool):
        input_ids = input_ids.to(self.device)
        embeds = self.embed(input_ids)
        if not use_memory:
            return embeds
        found = int((input_ids == self.memory_token_id).sum())
        if found != self.num_memories:
            raise RuntimeError(f"Expected {self.num_memories} memory placeholders in the prompt, found {found}.")
        return self.inject_memory(embeds, self._memory_tokens(question), input_ids, self.memory_token_id)

    @torch.inference_mode()
    def _memory_tokens(self, question: str):
        """The memory tokens for a question, read from everything in the store: ``[1, num_memories, hidden]``."""
        documents = self.store.matrix(int(self.settings["memory"].get("max_chunks") or 0))
        doc_embeds = torch.from_numpy(documents).to(self.device, dtype=self.io_dtype)[None]
        doc_padding_mask = torch.zeros((1, doc_embeds.size(1)), dtype=torch.bool, device=self.device)
        question_embeds = torch.from_numpy(self.encoder.embed([question])).to(self.device, dtype=self.io_dtype)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.autocast):
            return self.memory(doc_embeds, doc_padding_mask, question_embeds)

    # -- prompt ----------------------------------------------------------------------------
    def render_prompt(self, system_text: str, turns: list[dict], use_memory: bool) -> str:
        """Render the chat template string (without tokenizing)."""
        system = system_text + (memory_placeholder(self.num_memories) if use_memory else "")
        clean_turns = [{"role": t["role"], "content": t["content"]} for t in turns]
        messages = [{"role": "system", "content": system}, *clean_turns]
        prompt = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        if self.has_thought_channel:
            if use_memory and prompt.endswith(THOUGHT_STUB):
                prompt = prompt[: -len(THOUGHT_STUB)]
            elif not use_memory and not prompt.endswith(THOUGHT_STUB):
                prompt += THOUGHT_STUB
        return prompt

    def render(self, system_text: str, turns: list[dict], use_memory: bool):
        prompt = self.render_prompt(system_text, turns, use_memory)
        if use_memory:
            input_ids = self.tok(prompt, return_tensors="pt")["input_ids"]
        else:
            input_ids = self.tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"]
        return prompt, input_ids

    def _split_memory_prompt(self, prompt: str) -> tuple[list[int], str]:
        marker = MEMORY_TOKEN * self.num_memories
        parts = prompt.split(marker)
        if len(parts) != 2:
            raise RuntimeError(f"Expected 1 memory placeholder block in prompt, found {len(parts) - 1}.")
        pre_ids = self.tok(parts[0], add_special_tokens=True)["input_ids"]
        return pre_ids, parts[1]

    def _start_decoding_mtmd(
        self, prompt: str, rgb_images: list[tuple[int, int, bytes]], question: str, use_memory: bool
    ):
        if not use_memory:
            return _LlamaDecoding(self, [("mtmd", (prompt, rgb_images))])
        pre_ids, post_text = self._split_memory_prompt(prompt)
        vectors = self._memory_tokens(question)[0].float().cpu().numpy()
        vectors = vectors * float(self.settings["decoder"].get("embd_scale") or 1.0)
        return _LlamaDecoding(self, [("tokens", pre_ids), ("vectors", vectors), ("mtmd", (post_text, rgb_images))])

    # -- memory ----------------------------------------------------------------------------
    def _exchange_chunks(self, user: str, assistant: str, user_label=None, assistant_label=None) -> list[dict]:
        """Chunks for one exchange, or nothing if it is empty or already stored."""
        if not user.strip() or not assistant.strip():
            return []
        key = exchange_key(user, assistant)
        if self.store.has_exchange(key):
            return []
        memory = self.settings["memory"]
        chunks = exchange_chunks(
            user,
            assistant,
            int(memory["chunk_chars"]),
            str(user_label or memory["user_label"]),
            str(assistant_label or memory["assistant_label"]),
        )
        for chunk in chunks:
            chunk["exchange"] = key
        return chunks

    def _store(self, chunks: list[dict]) -> int:
        if not chunks:
            return 0
        return self.store.add(chunks, self.encoder.embed([chunk["text"] for chunk in chunks]))

    def remember_exchange(self, user: str, assistant: str) -> int:
        """Write one exchange to memory unless it is already there. Returns the number of chunks added."""
        return self._store(self._exchange_chunks(user, assistant))

    def add_exchanges(self, exchanges: list[dict]) -> int:
        """Write past exchanges to memory (an import). Each has ``user`` and ``assistant`` text and may name
        the two speakers with ``user_label`` and ``assistant_label``. Exchanges already stored are skipped."""
        chunks, seen = [], set()
        for exchange in exchanges:
            new = self._exchange_chunks(
                str(exchange.get("user", "")),
                str(exchange.get("assistant", "")),
                exchange.get("user_label"),
                exchange.get("assistant_label"),
            )
            if new and new[0]["exchange"] not in seen:
                seen.add(new[0]["exchange"])
                chunks.extend(new)
        return self._store(chunks)

    def add_documents(self, documents: list) -> int:
        """Write free-standing documents to memory. Each is a string, or ``{"text": ..., "title": ...}``; the
        title is repeated in front of every passage. Documents already stored are skipped."""
        chunks, seen = [], set()
        for document in documents:
            text, title = (document.get("text", ""), document.get("title")) if isinstance(document, dict) else (document, None)
            key = document_key(str(text), title)
            if key in seen or self.store.has_exchange(key):
                continue
            seen.add(key)
            for chunk in document_chunks(str(text), int(self.settings["memory"]["chunk_chars"]), title):
                chunk["exchange"] = key
                chunks.append(chunk)
        return self._store(chunks)

    def clear_memory(self) -> str | None:
        return self.store.clear()

    # -- chat ------------------------------------------------------------------------------
    def chat(
        self,
        messages,
        params: GenerationParams,
        read_memory: bool = True,
        write_memory: bool = True,
        cancelled: Callable[[], bool] = lambda: False,
        memory_query: str | None = None,
    ) -> Iterator[dict]:
        """Answer the last user message. Yields a ``start`` event, ``delta`` events with text, then ``done``."""
        memory_settings, prompt_settings = self.settings["memory"], self.settings["prompt"]
        system_text, turns = normalize_messages(messages, str(prompt_settings["system_prompt"]))
        plain_question = turns[-1].get("plain_text", turns[-1]["content"])
        earlier = turns[:-1]

        any_images = any(turn.get("images") for turn in turns)
        if any_images and not self.has_vision:
            raise BadRequest(
                "This request includes image(s), but vision (mmproj) is not configured on this server. "
                "Set decoder.backend='llama_cpp' and configure decoder.mmproj (or decoder.mmproj_repo and "
                "decoder.mmproj_file) in config.yaml."
            )

        stored = 0
        if write_memory and memory_settings.get("ingest_history", True):
            for user, assistant in exchange_pairs(earlier):
                stored += self.remember_exchange(user, assistant)

        query_text = (memory_query if memory_query is not None else plain_question).strip()
        if not query_text:
            # Captionless image with no memory.query: fall back to last non-empty user message, or space.
            query_text = next((t["plain_text"] for t in reversed(earlier) if t["role"] == "user" and t["plain_text"]), " ")

        chunks_available = len(self.store)
        limit = int(memory_settings.get("max_chunks") or 0)
        chunks_read = min(chunks_available, limit) if limit > 0 else chunks_available
        use_memory = bool(read_memory) and chunks_available > 0

        history = select_history(earlier, prompt_settings.get("history", "all"))
        budget = int(prompt_settings["max_prompt_tokens"])
        if self.llama is not None:  # the prompt and the reply share llama.cpp's context window
            budget = min(budget, self.llama.n_ctx - max(1, int(params.max_new_tokens)))
            if budget < 64:
                raise BadRequest(
                    f"max_tokens ({params.max_new_tokens}) leaves no room for a prompt in the {self.llama.n_ctx}-token "
                    "context (decoder.n_ctx)."
                )

        decoded_cache: dict[str, tuple[int, int, bytes]] = {}
        input_ids = None
        active_prompt = ""
        active_rgb: list[tuple[int, int, bytes]] = []

        while True:
            prompt_turns = [*history, turns[-1]]
            active_urls = [url for turn in prompt_turns for url in turn.get("images", ())]
            if not active_urls:
                active_rgb = []
                _, input_ids = self.render(system_text, prompt_turns, use_memory)
                total_tokens = int(input_ids.size(1))
                image_tokens = 0
            else:
                active_rgb = []
                for url in active_urls:
                    if url not in decoded_cache:
                        decoded_cache[url] = load_rgb_image(url)
                    active_rgb.append(decoded_cache[url])
                image_sizes = [(w, h) for w, h, _ in active_rgb]
                active_prompt = self.render_prompt(system_text, prompt_turns, use_memory)
                if use_memory:
                    pre_ids, post_text = self._split_memory_prompt(active_prompt)
                    post_total, image_tokens, _ = self.llama.count_mtmd(post_text, image_sizes)
                    total_tokens = len(pre_ids) + self.num_memories + post_total
                else:
                    total_tokens, image_tokens, _ = self.llama.count_mtmd(active_prompt, image_sizes)

            if total_tokens <= budget:
                break
            if not history:
                if active_urls:
                    raise BadRequest(
                        f"Prompt is {total_tokens} tokens ({total_tokens - image_tokens} text + {image_tokens} image "
                        f"across {len(active_urls)} image(s)), exceeding the {budget}-token limit "
                        f"(prompt.max_prompt_tokens={prompt_settings['max_prompt_tokens']}, "
                        f"decoder.n_ctx={self.llama.n_ctx}, max_tokens={params.max_new_tokens}). "
                        "Lower decoder.image_max_tokens, send fewer images, or increase n_ctx / max_prompt_tokens."
                    )
                raise BadRequest(
                    f"The message is {total_tokens} tokens long with the system prompt, over the "
                    f"{budget}-token limit (prompt.max_prompt_tokens)."
                )
            history = drop_oldest_exchange(history)

        prompt_tokens = total_tokens
        t_pre_start = time.perf_counter()
        if active_rgb:
            decoding = self._start_decoding_mtmd(active_prompt, active_rgb, query_text, use_memory)
        else:
            decoding = self._start_decoding(input_ids, query_text, use_memory)
        t_pre_end = time.perf_counter()
        yield {"type": "start", "memory_used": use_memory, "memory_chunks": chunks_read if use_memory else 0}

        generator = None
        if params.seed is not None:
            generator = torch.Generator().manual_seed(int(params.seed))
        stops = [stop for stop in params.stop if stop]
        holdback = max((len(stop) for stop in stops), default=1) - 1

        out_ids: list[int] = []
        text, sent = "", ""
        finish, in_thought, steps = "length", False, 0
        for _ in range(max(1, int(params.max_new_tokens))):
            if cancelled():
                finish = "cancelled"
                break
            token = decoding.next_token(params, generator)
            steps += 1
            if token in self.stop_ids:
                finish = "stop"
                break
            if self.has_thought_channel and token == self.thought_open_id:
                if out_ids:  # a thought block after the answer means the answer is over
                    finish = "stop"
                    break
                in_thought = True
            elif in_thought:
                in_thought = token != self.thought_close_id
            else:
                out_ids.append(token)
                text = self.tok.decode(out_ids, skip_special_tokens=True).lstrip()
                cut = min((index for index in (text.find(stop) for stop in stops) if index >= 0), default=-1)
                if cut >= 0:
                    text, finish = text[:cut], "stop"
                    break
                # Text is released once it can no longer change: not the tail a stop string could still
                # complete, and not a trailing half of a multi-byte character.
                safe = min(len(text) - holdback, len(text.rstrip("\ufffd")))
                if safe > len(sent) and text.startswith(sent):
                    yield {"type": "delta", "text": text[len(sent) : safe]}
                    sent = text[:safe]
            decoding.push(token)

        t_gen_end = time.perf_counter()

        # The reply is exactly what a streaming client received, so the copy written to memory and the copy
        # the client sends back next turn are the same text.
        if text.startswith(sent):
            rest = text[len(sent) :].rstrip()
            if rest:
                yield {"type": "delta", "text": rest}
            reply = (sent + rest).strip()
        else:
            reply = sent.strip()

        if write_memory and finish in ("stop", "length") and reply and plain_question:
            stored += self.remember_exchange(plain_question, reply)
        if not reply:
            print(
                f"[Warning] Empty reply (finish={finish}, steps={steps}, in_thought={in_thought}, "
                f"prompt_tokens={prompt_tokens})",
                file=sys.stderr,
                flush=True,
            )

        pre_s = max(t_pre_end - t_pre_start, 1e-6)
        gen_s = max(t_gen_end - t_pre_end, 1e-6)
        gen_tokens = steps
        timings = {
            "prefill_tokens": prompt_tokens,
            "prefill_s": pre_s,
            "prefill_tok_s": prompt_tokens / pre_s,
            "gen_tokens": gen_tokens,
            "gen_s": gen_s,
            "gen_tok_s": (gen_tokens / gen_s) if gen_tokens > 0 else 0.0,
        }
        print(
            f"[Perf] pre={timings['prefill_tokens']} tok in {timings['prefill_s']:.2f}s ({timings['prefill_tok_s']:.1f} tok/s) | "
            f"gen={timings['gen_tokens']} tok in {timings['gen_s']:.2f}s ({timings['gen_tok_s']:.1f} tok/s)",
            flush=True,
        )
        yield {
            "type": "done",
            "text": reply,
            "finish_reason": finish,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": steps,
            "memory_used": use_memory,
            "memory_chunks": chunks_read if use_memory else 0,
            "chunks_stored": stored,
            "chunks_total": len(self.store),
        }
