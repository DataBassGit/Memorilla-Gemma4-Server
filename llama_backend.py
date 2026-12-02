"""Run the frozen decoder in llama.cpp (a GGUF file) instead of PyTorch.

llama.cpp computes directly on quantized weights with compiled kernels, which is where its speed comes from.
The server still does everything else: it renders the prompt and tokenizes it with the decoder's own Hugging
Face tokenizer, runs the memory module, and samples. llama.cpp is handed

    token ids ... 16 memory vectors ... token ids

and returns next-token logits. The memory vectors go in as raw input embeddings. For Gemma, llama.cpp scales
token embeddings by sqrt(hidden size) but leaves raw embeddings alone (src/models/gemma4.cpp, "do not
normalize weights for raw embeddings input"), and the published memory module already has that factor folded
into its output, so the vectors are passed as they are.

Two classes offer the same start / push / logits interface:

    LlamaDecoder   llama.cpp loaded into the current process
    LlamaProcess   llama.cpp in a process of its own (llama_worker.py), which is what the server uses by default

Needs the `llama-cpp-python` package. Its own library is CPU-only unless you built it otherwise; point
decoder.llama_lib_dir at a GPU build of the same llama.cpp version to run on the GPU (see the README).
"""

from __future__ import annotations

import ctypes
import os
import platform
import struct
import sys
from pathlib import Path
from conversation import MEDIA_MARKER, BadRequest
import numpy as np

LOAD_MODES = {"auto": -1, "none": 0, "mmap": 1, "mlock": 2, "mmap_mlock": 3, "direct_io": 4}
LIBRARY_NAMES = ("llama.dll", "libllama.so", "libllama.dylib")
MTMD_LIBRARY_NAMES = ("mtmd.dll", "libmtmd.so", "libmtmd.dylib")
MTMD_CHUNK_TEXT = 0
MTMD_CHUNK_IMAGE = 1
MTMD_CHUNK_AUDIO = 2


class MtmdContextParams(ctypes.Structure):
    """Exact b12651 layout of `struct mtmd_context_params` (tools/mtmd/mtmd.h)."""

    _fields_ = [
        ("use_gpu", ctypes.c_bool),
        ("device", ctypes.c_void_p),
        ("print_timings", ctypes.c_bool),
        ("n_threads", ctypes.c_int),
        ("image_marker", ctypes.c_char_p),
        ("media_marker", ctypes.c_char_p),
        ("flash_attn_type", ctypes.c_int),
        ("warmup", ctypes.c_bool),
        ("image_min_tokens", ctypes.c_int),
        ("image_max_tokens", ctypes.c_int),
        ("cb_eval", ctypes.c_void_p),
        ("cb_eval_user_data", ctypes.c_void_p),
        ("batch_max_tokens", ctypes.c_int32),
        ("progress_callback", ctypes.c_void_p),
        ("progress_callback_user_data", ctypes.c_void_p),
    ]


class MtmdInputText(ctypes.Structure):
    """Exact b12651 layout of `struct mtmd_input_text` (tools/mtmd/mtmd.h)."""

    _fields_ = [
        ("text", ctypes.c_char_p),
        ("text_len", ctypes.c_size_t),
        ("add_special", ctypes.c_bool),
        ("parse_special", ctypes.c_bool),
    ]


def _bind_mtmd(lib) -> None:
    lib.mtmd_context_params_default.argtypes = []
    lib.mtmd_context_params_default.restype = MtmdContextParams
    lib.mtmd_init_from_file.argtypes = [ctypes.c_char_p, ctypes.c_void_p, MtmdContextParams]
    lib.mtmd_init_from_file.restype = ctypes.c_void_p
    lib.mtmd_free.argtypes = [ctypes.c_void_p]
    lib.mtmd_free.restype = None
    lib.mtmd_support_vision.argtypes = [ctypes.c_void_p]
    lib.mtmd_support_vision.restype = ctypes.c_bool
    lib.mtmd_decode_use_non_causal.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.mtmd_decode_use_non_causal.restype = ctypes.c_bool
    lib.mtmd_decode_use_mrope.argtypes = [ctypes.c_void_p]
    lib.mtmd_decode_use_mrope.restype = ctypes.c_bool
    lib.mtmd_bitmap_init.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
    lib.mtmd_bitmap_init.restype = ctypes.c_void_p
    lib.mtmd_bitmap_free.argtypes = [ctypes.c_void_p]
    lib.mtmd_bitmap_free.restype = None
    lib.mtmd_input_chunks_init.argtypes = []
    lib.mtmd_input_chunks_init.restype = ctypes.c_void_p
    lib.mtmd_input_chunks_free.argtypes = [ctypes.c_void_p]
    lib.mtmd_input_chunks_free.restype = None
    lib.mtmd_input_chunks_size.argtypes = [ctypes.c_void_p]
    lib.mtmd_input_chunks_size.restype = ctypes.c_size_t
    lib.mtmd_input_chunks_get.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.mtmd_input_chunks_get.restype = ctypes.c_void_p
    lib.mtmd_input_chunk_get_type.argtypes = [ctypes.c_void_p]
    lib.mtmd_input_chunk_get_type.restype = ctypes.c_int
    lib.mtmd_input_chunk_get_tokens_text.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.mtmd_input_chunk_get_tokens_text.restype = ctypes.POINTER(ctypes.c_int32)
    lib.mtmd_input_chunk_get_n_tokens.argtypes = [ctypes.c_void_p]
    lib.mtmd_input_chunk_get_n_tokens.restype = ctypes.c_size_t
    lib.mtmd_encode_chunk.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.mtmd_encode_chunk.restype = ctypes.c_int32
    lib.mtmd_get_output_embd.argtypes = [ctypes.c_void_p]
    lib.mtmd_get_output_embd.restype = ctypes.POINTER(ctypes.c_float)
    lib.mtmd_tokenize.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(MtmdInputText),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_size_t,
    ]
    lib.mtmd_tokenize.restype = ctypes.c_int32


def add_library_folders(folders: list[Path]) -> None:
    for folder in folders:
        os.environ["PATH"] = str(folder) + os.pathsep + os.environ.get("PATH", "")
        if sys.platform == "win32":
            os.add_dll_directory(str(folder))


def dll_imports(path: Path) -> list[str]:
    """Names of the libraries a Windows DLL needs at load time, read from its import table."""
    data = path.read_bytes()
    if data[:2] != b"MZ":
        return []
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe : pe + 4] != b"PE\0\0":
        return []
    sections_count, optional_size = struct.unpack_from("<H", data, pe + 6)[0], struct.unpack_from("<H", data, pe + 20)[0]
    optional = pe + 24
    magic = struct.unpack_from("<H", data, optional)[0]
    directory = optional + (112 if magic == 0x20B else 96)  # 64-bit or 32-bit image
    import_rva = struct.unpack_from("<I", data, directory + 8)[0]
    sections = []
    for index in range(sections_count):
        base = optional + optional_size + 40 * index
        virtual_size, virtual_address, raw_size, raw_pointer = struct.unpack_from("<IIII", data, base + 8)
        sections.append((virtual_address, max(virtual_size, raw_size), raw_pointer))

    def offset(rva: int) -> int | None:
        for virtual_address, size, raw_pointer in sections:
            if virtual_address <= rva < virtual_address + size:
                return rva - virtual_address + raw_pointer
        return None

    names, position = [], offset(import_rva) if import_rva else None
    while position is not None and position + 20 <= len(data):
        name_rva = struct.unpack_from("<I", data, position + 12)[0]
        if name_rva == 0:
            break
        start = offset(name_rva)
        if start is not None:
            names.append(data[start : data.index(b"\0", start)].decode("ascii", "replace"))
        position += 20
    return names


def missing_dependencies(libraries: list[Path], folders: list[Path]) -> dict[str, str]:
    """Libraries that `libraries` (or anything they load) need and that are in none of `folders`.

    Returns {missing library: the library that needs it}. Windows' own libraries are looked up in System32,
    and the folders on PATH are searched too.
    """
    system = [Path(os.environ[name]) / "System32" for name in ("SystemRoot",) if os.environ.get(name)]
    on_path = [Path(item) for item in os.environ.get("PATH", "").split(os.pathsep) if item] if sys.platform == "win32" else []
    index: dict[str, Path] = {}
    for folder in [*folders, *system, *on_path]:
        try:
            for item in folder.iterdir():
                if item.suffix.lower() == ".dll":
                    index.setdefault(item.name.lower(), item)
        except OSError:
            pass
    missing: dict[str, str] = {}
    seen, queue = {library.name.lower() for library in libraries}, list(libraries)
    while queue:
        current = queue.pop()
        try:
            imports = dll_imports(current)
        except (OSError, ValueError, struct.error):
            continue
        for name in imports:
            key = name.lower()
            if key in seen or key.startswith(("api-ms-win-", "ext-ms-")):
                continue
            seen.add(key)
            if key in index:
                if index[key].parent not in system:
                    queue.append(index[key])
            else:
                missing[name] = current.name
    return missing


def library_layout(library, name: str, size: int) -> tuple[int, str] | None:
    """How many bytes of settings the library itself writes, and those bytes in hex.

    llama.cpp hands its settings back and forth as plain structures, and their layout changes between
    versions. The library is asked for its defaults twice, into memory pre-filled with two different
    patterns. A byte that comes back the same both times was written by the library; a byte it left alone
    still differs. The count is the library's own idea of the structure's size.
    """
    if platform.machine().lower() not in ("amd64", "x86_64"):
        return None
    room = size + 512  # spare room, in case the library's structure is the larger one
    # A function that returns a large structure is really handed the address to write it to.
    function = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)((name, library))
    copies = []
    for pattern in (0xA5, 0x5A):
        buffer = (ctypes.c_uint8 * room)(*([pattern] * room))
        function(ctypes.addressof(buffer))
        copies.append(bytes(buffer))
    written = [first == second for first, second in zip(*copies)]
    extent = max((index + 1 for index, flag in enumerate(written) if flag), default=0)
    cells = [f"{copies[0][index]:02x}" if written[index] else "--" for index in range(extent)]
    groups = [" ".join(cells[start : start + 4]) for start in range(0, extent, 4)]
    return extent, " | ".join(groups)


def check_layout(library, name: str, wrapper_type, label: str, version: str) -> None:
    """Stop if the library and llama-cpp-python disagree about a settings structure.

    When they do, they are different llama.cpp versions: settings would be misread and the library would
    most likely crash, or fail in ways that look unrelated.
    """
    expected = ctypes.sizeof(wrapper_type)
    layout = library_layout(library, name, expected)
    if layout is None:
        return
    extent, dump = layout
    # Trailing padding is not always written, so the library may report up to 7 bytes fewer than the wrapper.
    if expected - 8 < extent <= expected:
        return
    raise SystemExit(
        f"This llama.cpp library and llama-cpp-python {version} are different llama.cpp versions: the library's "
        f"{label} settings are {extent} bytes and the Python package expects {expected}.\n"
        "  Use the llama.cpp release that your llama-cpp-python version was written for (README, \"Matching "
        "versions\").\n"
        f"  Library defaults, 4 bytes per group: {dump}"
    )


def log_excerpt(log_path, lines: int = 30) -> str:
    """The last lines of llama.cpp's log, without the routine per-tensor lines, to show with a failure."""
    try:
        content = Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    noise = ("create_tensor: loading tensor", "is not a weight scale", "assigned to device")
    content = [line for line in content if line.strip(". ") and not any(word in line for word in noise)]
    return "\n".join(["  --- last lines of the log ---", *(f"  {line}" for line in content[-lines:]), "  --- end of log ---"])


GPU_RUNTIME_WORDS = ("amdhip", "hiprt", "rocblas", "hipblas", "rocsolver", "hipsolver", "rocsparse", "hipsparse",
                     "amd_comgr", "amdocl", "miopen", "cudart", "cublas", "vulkan-1")
LIBRARY_WORDS = GPU_RUNTIME_WORDS + ("ggml", "llama")


def loaded_modules() -> list[Path]:
    """Every library loaded into this process (Windows only; empty elsewhere)."""
    if sys.platform != "win32":
        return []
    try:
        psapi, kernel32 = ctypes.WinDLL("psapi"), ctypes.WinDLL("kernel32")
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        process = kernel32.GetCurrentProcess()
        handles = (ctypes.c_void_p * 8192)()
        needed = ctypes.c_ulong(0)
        psapi.EnumProcessModules.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong)
        ]
        psapi.EnumProcessModules.restype = ctypes.c_int
        if not psapi.EnumProcessModules(process, handles, ctypes.sizeof(handles), ctypes.byref(needed)):
            return []
        psapi.GetModuleFileNameExW.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_ulong]
        psapi.GetModuleFileNameExW.restype = ctypes.c_ulong
        paths = []
        for handle in handles[: min(len(handles), needed.value // ctypes.sizeof(ctypes.c_void_p))]:
            name = ctypes.create_unicode_buffer(2048)
            if handle and psapi.GetModuleFileNameExW(process, handle, name, 2048):
                paths.append(Path(name.value))
        return paths
    except Exception:
        return []


def describe_gpu_libraries(paths: list[Path], own_folders: list[Path]) -> tuple[list[str], list[str]]:
    """Group the llama.cpp and GPU runtime libraries in this process by folder.

    Windows keeps one copy of a library per name. If PyTorch has already loaded its own GPU runtime, llama.cpp
    is handed that copy instead of the one it was built with, and the two may not be the same version.
    Returns the lines to print and the names of GPU runtime libraries that came from somewhere else.
    """
    own = [str(folder).lower() for folder in own_folders]
    by_folder: dict[str, list[str]] = {}
    foreign = []
    for path in paths:
        name = path.name.lower()
        if not any(word in name for word in LIBRARY_WORDS):
            continue
        by_folder.setdefault(str(path.parent), []).append(path.name)
        inside = any(str(path.parent).lower().startswith(folder) for folder in own)
        system = "\\windows\\" in str(path.parent).lower() + "\\"  # the GPU driver's own copies live there
        if own and not inside and not system and any(word in name for word in GPU_RUNTIME_WORDS):
            foreign.append(f"{path.name} (from {path.parent})")
    lines = [f"          {folder}: {', '.join(sorted(names))}" for folder, names in sorted(by_folder.items())]
    return lines, foreign


RUNTIME_PATTERNS = ("amd_comgr*.dll", "rocm_kpack*.dll", "hiprtc*.dll", "amdhip64*.dll")


def preload_gpu_runtime(folders: list[Path]) -> list[str]:
    """Load the GPU runtime libraries that ship next to a llama.cpp build, before Windows picks others.

    A ROCm build of llama.cpp asks for amdhip64_7.dll by name. Windows looks in System32 first, where the
    graphics driver keeps its own copy, so the copy the build was made with is never used unless it is
    already loaded. Loading it here by its full path makes it the one that is used.
    """
    if sys.platform != "win32":
        return []
    pending = []
    for folder in folders:
        for pattern in RUNTIME_PATTERNS:
            pending += [path for path in sorted(folder.glob(pattern)) if path.name.lower() not in {p.name.lower() for p in pending}]
    loaded: list[str] = []
    keep = preload_gpu_runtime.__dict__.setdefault("handles", [])
    for _ in range(3):  # a library may need another one from the list first
        remaining = []
        for path in pending:
            try:
                keep.append(ctypes.WinDLL(str(path)))
                loaded.append(str(path))
            except OSError:
                remaining.append(path)
        if not remaining or len(remaining) == len(pending):
            pending = remaining
            break
        pending = remaining
    for path in pending:
        print(f"[Setup] NOTE: could not load {path} ahead of time; Windows will pick its own copy.")
    return loaded


def register_backends(folder: Path) -> list[str]:
    """Make sure llama.cpp has its compute backends, and return the names of the devices it found.

    Release builds of llama.cpp keep each backend (CPU, Vulkan, ROCm, ...) in a library of its own and only
    look for them next to the program that is running, which here is python.exe. If none are registered,
    they are loaded from the folder that holds the llama.cpp library.
    """
    library = None
    for name in ("ggml.dll", "libggml.so", "libggml.dylib"):
        if (folder / name).exists():
            try:
                library = ctypes.CDLL(str(folder / name))
            except OSError:
                library = None
            break
    if library is None or not hasattr(library, "ggml_backend_dev_count"):
        return []
    library.ggml_backend_dev_count.restype = ctypes.c_size_t
    if library.ggml_backend_dev_count() == 0 and hasattr(library, "ggml_backend_load_all_from_path"):
        print(f"[Setup] Loading llama.cpp's backends from {folder}")
        library.ggml_backend_load_all_from_path.argtypes = [ctypes.c_char_p]
        library.ggml_backend_load_all_from_path.restype = None
        library.ggml_backend_load_all_from_path(str(folder).encode("utf-8"))
    devices = []
    try:
        library.ggml_backend_dev_get.argtypes = [ctypes.c_size_t]
        library.ggml_backend_dev_get.restype = ctypes.c_void_p
        for getter in (library.ggml_backend_dev_name, library.ggml_backend_dev_description):
            getter.argtypes, getter.restype = [ctypes.c_void_p], ctypes.c_char_p
        for index in range(library.ggml_backend_dev_count()):
            device = library.ggml_backend_dev_get(index)
            name = (library.ggml_backend_dev_name(device) or b"?").decode("utf-8", "replace")
            about = (library.ggml_backend_dev_description(device) or b"").decode("utf-8", "replace")
            devices.append(f"{name} ({about})" if about and about != name else name)
    except Exception:
        pass
    return devices

def sample_logits_array(
    logits: np.ndarray,
    temperature: float | None,
    top_p: float | None,
    top_k: int | None,
    rng: np.random.Generator,
) -> int:
    """Greedy at temperature 0, otherwise temperature, top-k and nucleus sampling on a 1D logits view."""
    if temperature is None or temperature <= 1e-5:
        return int(np.argmax(logits))
    temp = float(temperature)
    mx = float(np.max(logits))
    if not np.isfinite(mx):
        return int(np.nanargmax(logits))

    # Tokens more than 18 * temp below max have exp(-18) < 1.6e-8 relative probability;
    # filtering them first avoids sorting or partitioning all 262k entries on CPU.
    cand = np.flatnonzero(logits >= (mx - 18.0 * temp))
    if cand.size == 0:
        return int(np.argmax(logits))

    if top_k and 0 < int(top_k) < cand.size:
        k = int(top_k)
        sub = logits[cand]
        top_local = np.argpartition(sub, -k)[-k:]
        idx = cand[top_local]
        vals = sub[top_local]
    else:
        idx = cand
        vals = logits[cand]

    order = np.argsort(vals)[::-1]
    idx = idx[order]
    vals = vals[order]

    scaled = (vals.astype(np.float64) - float(vals[0])) / temp
    probs = np.exp(scaled)
    total = probs.sum()
    if not np.isfinite(total) or total <= 0.0:
        return int(idx[0])
    probs /= total

    if top_p is not None and top_p < 1.0:
        cdf = np.cumsum(probs)
        keep = (cdf - probs) < float(top_p)  # always keeps the most likely token
        probs = probs * keep
        probs /= probs.sum()

    cdf = np.cumsum(probs)
    pos = int(np.searchsorted(cdf, rng.random(), side="right"))
    if pos >= idx.size:
        pos = idx.size - 1
    return int(idx[pos])


class LlamaDecoder:
    def __init__(
     self,
     gguf: str | Path,
     n_ctx: int,
     n_gpu_layers: int,
     n_batch: int,
     n_threads: int | None,
     load_mode: str = "auto",
     library_dir: str | None = None,
     extra_library_dirs: list | None = None,
     log_path: str | Path | None = None,
     mmproj: str | Path | None = None,
     mmproj_use_gpu: bool = True,
     n_ubatch: int | None = None,
     image_min_tokens: int | None = None,
     image_max_tokens: int | None = None,
 ) -> None:
        if load_mode not in LOAD_MODES:
            raise SystemExit(f"decoder.load_mode must be one of {', '.join(LOAD_MODES)}; got {load_mode!r}.")
        folder = None
        if library_dir:
            folder = Path(library_dir).expanduser()
            if not folder.is_dir():
                raise SystemExit(f"decoder.llama_lib_dir is not a folder: {folder}")
            if not any((folder / name).exists() for name in LIBRARY_NAMES):
                # an unpacked release often has the libraries one folder down
                inner = [item for item in folder.iterdir() if item.is_dir() and any((item / name).exists() for name in LIBRARY_NAMES)]
                if len(inner) != 1:
                    raise SystemExit(f"decoder.llama_lib_dir has no llama.cpp library (llama.dll or libllama.so) in it: {folder}")
                folder = inner[0]
            # llama-cpp-python reads this once, when it is first imported, to decide which library to load.
            os.environ["LLAMA_CPP_LIB_PATH"] = str(folder)
            print(f"[Setup] Using the llama.cpp library in {folder}")
        extras = [Path(str(item)).expanduser() for item in (extra_library_dirs or [])]
        absent = [str(item) for item in extras if not item.is_dir()]
        if absent:
            raise SystemExit(f"decoder.llama_dll_dirs lists folders that do not exist: {', '.join(absent)}")
        if extras:
            add_library_folders(extras)
        if folder is not None and sys.platform == "win32":
            # A backend whose dependencies are missing is skipped without a word, and the decoder then runs on
            # the CPU. Say which libraries are missing before that happens.
            candidates = [folder / "llama.dll", *sorted(folder.glob("ggml-*.dll"))]
            if mmproj:
                candidates.append(folder / "mtmd.dll")
            libraries = [item for item in candidates if item.exists()]
            for name, needed_by in sorted(missing_dependencies(libraries, [folder, *extras]).items()):
                print(
                    f"[Setup] NOTE: {name} (needed by {needed_by}) was not found. If {needed_by} is a backend "
                    "you want, add the folder that holds the missing library to decoder.llama_dll_dirs."
                )
            preloaded = preload_gpu_runtime([folder, *extras])
            if preloaded:
                print("[Setup] GPU runtime libraries loaded from the llama.cpp folders: " + ", ".join(preloaded))
        try:
            import llama_cpp
        except ImportError:
            raise SystemExit(
                "decoder.backend is llama_cpp, but the llama-cpp-python package is not installed "
                "(pip install llama-cpp-python). See the README section on the llama.cpp backend."
            ) from None
        except (OSError, RuntimeError) as error:
            where = f"in {folder} (decoder.llama_lib_dir)" if folder is not None else "bundled with llama-cpp-python"
            raise SystemExit(
                f"The llama.cpp library {where} could not be loaded: {error}\n"
                "  If the library is there, one that it depends on was not found; add the folder that holds it "
                "to decoder.llama_dll_dirs."
            ) from None
        self.L = L = llama_cpp
        version = str(getattr(llama_cpp, "__version__", "(unknown version)"))
        print(f"[Setup] llama-cpp-python {version}")
        gguf = Path(gguf).expanduser()
        if not gguf.is_file():
            raise SystemExit(f"GGUF file not found: {gguf} (decoder.gguf in the config).")

        # llama.cpp prints hundreds of lines while loading. They go to a file; the console gets errors only,
        # so that the line that matters does not scroll away.
        self._log_file = None
        if log_path:
            self._log_file = open(log_path, "w", encoding="utf-8", errors="replace")
            print(f"[Setup] llama.cpp's own messages are written to {log_path}")
            state = {"error_line": False}

            def on_log(level, text, _user_data):
                try:
                    message = text.decode("utf-8", "replace") if text else ""
                    self._log_file.write(message)
                    self._log_file.flush()
                    if level == 4 or (level == 5 and state["error_line"]):  # an error, or the rest of its line
                        sys.stderr.write(message)
                        state["error_line"] = not message.endswith("\n")
                    elif level != 5:
                        state["error_line"] = False
                except Exception:
                    pass

            self._log_callback = L.llama_log_callback(on_log)
            L.llama_log_set(self._log_callback, ctypes.c_void_p(0))

        L.llama_backend_init()
        library_folder = folder if folder is not None else Path(llama_cpp.__file__).parent / "lib"
        devices = register_backends(library_folder)
        if devices:
            print(f"[Setup] llama.cpp devices: {', '.join(devices)}")
        lines, foreign = describe_gpu_libraries(loaded_modules(), [library_folder, *extras])
        if lines:
            print("[Setup] llama.cpp and GPU runtime libraries loaded in this process:")
            print("\n".join(lines))
        if foreign:
            print(
                "[Setup] NOTE: these GPU runtime libraries were already loaded from another folder (usually "
                "PyTorch's), so llama.cpp is using them instead of its own copies:\n          "
                + "\n          ".join(foreign)
            )
        self.gpu = bool(L.llama_supports_gpu_offload())
        if not self.gpu:
            print(
                "[Setup] WARNING: this llama.cpp library has no GPU backend, so the decoder will run on the CPU "
                "and be slow. Point decoder.llama_lib_dir at a GPU build (README, llama.cpp backend)."
            )
        library = llama_cpp.llama_cpp._lib
        check_layout(library, "llama_model_default_params", L.llama_model_params, "model", version)
        check_layout(library, "llama_context_default_params", L.llama_context_params, "context", version)

        model_params = L.llama_model_default_params()
        model_params.n_gpu_layers = 999 if n_gpu_layers < 0 else int(n_gpu_layers)
        if load_mode != "auto":
            if not hasattr(model_params, "load_mode"):
                raise SystemExit("decoder.load_mode needs a newer llama-cpp-python; leave it at auto.")
            model_params.load_mode = LOAD_MODES[load_mode]
        progress = {"last": 0.0, "printed": -1}

        def on_progress(fraction, _user_data):
            progress["last"] = float(fraction)
            step = int(fraction * 4)
            if step > progress["printed"]:
                progress["printed"] = step
                print(f"[Setup] llama.cpp loading weights: {min(100, step * 25)}%", flush=True)
            return True  # never cancel

        self._progress_callback = L.llama_progress_callback(on_progress)
        model_params.progress_callback = self._progress_callback
        problem = None
        try:
            self.model = L.llama_model_load_from_file(str(gguf).encode("utf-8"), model_params)
        except OSError as error:  # the library crashed; Windows reports that as an error instead of exiting
            self.model, problem = None, f"The library crashed while loading ({error})."
        if not self.model:
            problem = problem or f"Loading stopped at {progress['last']:.0%}."
            where = f"\n  Full llama.cpp output: {log_path}\n{log_excerpt(log_path)}" if log_path else ""
            raise SystemExit(f"llama.cpp could not load {gguf}.\n  {problem}{where}")

        context_params = L.llama_context_default_params()
        context_params.n_ctx = int(n_ctx)
        context_params.n_batch = int(n_batch)
        if n_ubatch is not None:
            context_params.n_ubatch = int(n_ubatch)
        elif mmproj:
            # Non-causal vision models (Gemma 4) require n_ubatch >= image chunk tokens.
            context_params.n_ubatch = int(n_batch)
        if hasattr(context_params, "swa_full"):
            context_params.swa_full = False
        if n_threads:
            context_params.n_threads = int(n_threads)
            context_params.n_threads_batch = int(n_threads)
        self.ctx = L.llama_init_from_model(self.model, context_params)
        if not self.ctx:
            raise SystemExit("llama.cpp could not create a context. Try a smaller decoder.n_ctx.")

        self.n_ctx = int(L.llama_n_ctx(self.ctx))
        self.n_batch = int(n_batch)
        self.n_embd = int(L.llama_model_n_embd(self.model))
        width = getattr(L, "llama_model_n_embd_inp", None)
        self.n_embd_inp = int(width(self.model)) if width else self.n_embd
        self.n_vocab = int(L.llama_vocab_n_tokens(L.llama_model_get_vocab(self.model)))
        self.n_past = 0
        self._rng = np.random.default_rng()
        self.name = gguf.name
        n_ubatch_fn = getattr(L, "llama_n_ubatch", None)
        self.n_ubatch = int(n_ubatch_fn(self.ctx)) if n_ubatch_fn else int(context_params.n_ubatch)
        self._set_causal_attn = None
        if hasattr(library, "llama_set_causal_attn"):
            self._set_causal_attn = library.llama_set_causal_attn
            self._set_causal_attn.argtypes = [ctypes.c_void_p, ctypes.c_bool]
            self._set_causal_attn.restype = None

        self.mtmd_lib = None
        self.mtmd = None
        self.has_vision = False
        self._media_marker_bytes = MEDIA_MARKER.encode("utf-8")
        if mmproj:
            self._init_mmproj(
                Path(mmproj).expanduser(),
                library_folder,
                use_gpu=bool(mmproj_use_gpu),
                n_threads=n_threads,
                image_min_tokens=image_min_tokens,
                image_max_tokens=image_max_tokens,
                version=version,
            )

    # -- feeding the model -----------------------------------------------------------------
    def _decode(self, batch, count: int) -> None:
        code = self.L.llama_decode(self.ctx, batch)
        if code != 0:
            reason = "the context window is full" if code == 1 else f"error code {code}"
            raise RuntimeError(f"llama.cpp could not process {count} positions: {reason}.")
        self.n_past += count

    def _feed_tokens(self, tokens: list[int], want_logits: bool) -> None:
        L = self.L
        for start in range(0, len(tokens), self.n_batch):
            chunk = tokens[start : start + self.n_batch]
            batch = L.llama_batch_init(len(chunk), 0, 1)
            try:
                batch.n_tokens = len(chunk)
                for index, token in enumerate(chunk):
                    batch.token[index] = int(token)
                    batch.pos[index] = self.n_past + index
                    batch.n_seq_id[index] = 1
                    batch.seq_id[index][0] = 0
                    batch.logits[index] = 0
                if want_logits and start + len(chunk) == len(tokens):
                    batch.logits[len(chunk) - 1] = 1
                self._decode(batch, len(chunk))
            finally:
                L.llama_batch_free(batch)

    def _feed_vectors(self, vectors: np.ndarray, want_logits: bool) -> None:
        L = self.L
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.n_embd_inp:
            raise RuntimeError(f"Memory vectors have shape {vectors.shape}; this decoder takes width {self.n_embd_inp}.")
        for start in range(0, len(vectors), self.n_batch):
            chunk = np.ascontiguousarray(vectors[start : start + self.n_batch])
            batch = L.llama_batch_init(len(chunk), self.n_embd_inp, 1)
            try:
                batch.n_tokens = len(chunk)
                ctypes.memmove(batch.embd, chunk.ctypes.data, chunk.nbytes)
                for index in range(len(chunk)):
                    batch.pos[index] = self.n_past + index
                    batch.n_seq_id[index] = 1
                    batch.seq_id[index][0] = 0
                    batch.logits[index] = 0
                if want_logits and start + len(chunk) == len(vectors):
                    batch.logits[len(chunk) - 1] = 1
                self._decode(batch, len(chunk))
            finally:
                L.llama_batch_free(batch)

    def _init_mmproj(
        self,
        mmproj_path: Path,
        library_folder: Path,
        use_gpu: bool,
        n_threads: int | None,
        image_min_tokens: int | None,
        image_max_tokens: int | None,
        version: str,
    ) -> None:
        if not mmproj_path.is_file():
            raise SystemExit(f"mmproj file not found: {mmproj_path} (decoder.mmproj in the config).")
        mtmd_path = next((library_folder / name for name in MTMD_LIBRARY_NAMES if (library_folder / name).exists()), None)
        if mtmd_path is None:
            raise SystemExit(
                f"decoder.mmproj is set, but no mtmd library ({', '.join(MTMD_LIBRARY_NAMES)}) was found in {library_folder}."
            )
        try:
            mtmd_lib = ctypes.CDLL(str(mtmd_path))
        except OSError as error:
            raise SystemExit(f"Could not load {mtmd_path}: {error}") from None

        check_layout(mtmd_lib, "mtmd_context_params_default", MtmdContextParams, "mtmd context", version)
        _bind_mtmd(mtmd_lib)
        if hasattr(self, "_log_callback") and hasattr(mtmd_lib, "mtmd_log_set"):
            mtmd_lib.mtmd_log_set.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            mtmd_lib.mtmd_log_set.restype = None
            mtmd_lib.mtmd_log_set(self._log_callback, ctypes.c_void_p(0))

        mparams = mtmd_lib.mtmd_context_params_default()
        mparams.use_gpu = bool(use_gpu)
        mparams.print_timings = False
        if n_threads:
            mparams.n_threads = int(n_threads)
        mparams.media_marker = self._media_marker_bytes
        if image_min_tokens is not None:
            mparams.image_min_tokens = int(image_min_tokens)
        if image_max_tokens is not None:
            mparams.image_max_tokens = int(image_max_tokens)

        print(f"[Setup] Loading vision projector {mmproj_path.name} via {mtmd_path.name} ...", flush=True)
        mtmd_ctx = mtmd_lib.mtmd_init_from_file(str(mmproj_path).encode("utf-8"), self.model, mparams)
        if not mtmd_ctx:
            raise SystemExit(
                f"mtmd could not load {mmproj_path}. Make sure it matches {self.name} and check llama.log for details."
            )
        if not mtmd_lib.mtmd_support_vision(mtmd_ctx):
            mtmd_lib.mtmd_free(mtmd_ctx)
            raise SystemExit(f"{mmproj_path.name} does not advertise vision support.")
        if mtmd_lib.mtmd_decode_use_mrope(mtmd_ctx):
            mtmd_lib.mtmd_free(mtmd_ctx)
            raise SystemExit(f"{mmproj_path.name} requires 2D M-RoPE positions, which this server does not support yet.")

        non_causal = bool(mtmd_lib.mtmd_decode_use_non_causal(mtmd_ctx, None))
        if non_causal and self._set_causal_attn is None:
            mtmd_lib.mtmd_free(mtmd_ctx)
            raise SystemExit("This mmproj requires non-causal image attention, but llama_set_causal_attn is missing.")
        if non_causal and image_max_tokens is not None and int(image_max_tokens) > self.n_ubatch:
            mtmd_lib.mtmd_free(mtmd_ctx)
            raise SystemExit(
                f"decoder.image_max_tokens ({image_max_tokens}) exceeds decoder.n_ubatch ({self.n_ubatch}) "
                "required for non-causal vision decoding. Raise decoder.n_ubatch/n_batch or lower image_max_tokens."
            )
        self.mtmd_lib = mtmd_lib
        self.mtmd = mtmd_ctx
        self.has_vision = True
        bounds = (
            f"min={image_min_tokens if image_min_tokens is not None else 'native'}, "
            f"max={image_max_tokens if image_max_tokens is not None else 'native'}"
        )
        print(
            f"[Setup] Vision ready: {mmproj_path.name} | non_causal={non_causal} | "
            f"n_ubatch={self.n_ubatch} | image_tokens({bounds})",
            flush=True,
        )

    def _tokenize_mtmd(self, text: str, bitmaps: list[int]):
        lib = self.mtmd_lib
        chunks = lib.mtmd_input_chunks_init()
        if not chunks:
            raise RuntimeError("mtmd_input_chunks_init failed.")
        text_bytes = text.encode("utf-8")
        inp = MtmdInputText(
            text=text_bytes,
            text_len=len(text_bytes),
            add_special=False,
            parse_special=True,
        )
        bitmap_array = (ctypes.c_void_p * len(bitmaps))(*bitmaps) if bitmaps else None
        rc = lib.mtmd_tokenize(self.mtmd, chunks, ctypes.byref(inp), bitmap_array, len(bitmaps))
        if rc != 0:
            lib.mtmd_input_chunks_free(chunks)
            if rc == 1:
                raise BadRequest("Image marker count did not match the number of images in the request.")
            raise BadRequest(f"Vision tokenization/preprocessing failed (mtmd_tokenize error code {rc}).")
        return chunks

    def count_mtmd(self, text: str, image_sizes: list[tuple[int, int]]) -> tuple[int, int, int]:
        """Dry-run tokenize with empty placeholder bitmaps: returns ``(total_tokens, image_tokens, max_non_causal)``."""
        if not self.has_vision:
            raise BadRequest("Vision (mmproj) is not configured on this server.")
        lib = self.mtmd_lib
        bitmaps: list[int] = []
        chunks = None
        try:
            for width, height in image_sizes:
                bm = lib.mtmd_bitmap_init(int(width), int(height), None)
                if not bm:
                    raise BadRequest(f"Could not create placeholder bitmap for {width}x{height} image.")
                bitmaps.append(bm)
            chunks = self._tokenize_mtmd(text, bitmaps)
            total_tokens, image_tokens, max_non_causal = 0, 0, 0
            for index in range(lib.mtmd_input_chunks_size(chunks)):
                chunk = lib.mtmd_input_chunks_get(chunks, index)
                n_tok = int(lib.mtmd_input_chunk_get_n_tokens(chunk))
                total_tokens += n_tok
                if lib.mtmd_input_chunk_get_type(chunk) == MTMD_CHUNK_IMAGE:
                    image_tokens += n_tok
                    if lib.mtmd_decode_use_non_causal(self.mtmd, chunk):
                        max_non_causal = max(max_non_causal, n_tok)
                        if n_tok > self.n_ubatch:
                            raise BadRequest(
                                f"An image tokenized to {n_tok} tokens, which exceeds decoder.n_ubatch ({self.n_ubatch}) "
                                "required for non-causal vision decoding. Increase decoder.n_ubatch (and decoder.n_batch) "
                                "or set a smaller decoder.image_max_tokens in config.yaml."
                            )
            return total_tokens, image_tokens, max_non_causal
        finally:
            if chunks:
                lib.mtmd_input_chunks_free(chunks)
            for bm in bitmaps:
                lib.mtmd_bitmap_free(bm)

    def _feed_mtmd(self, text: str, images: list[tuple[int, int, bytes]], want_logits: bool) -> None:
        if not self.has_vision:
            raise BadRequest("Vision (mmproj) is not configured on this server.")
        lib = self.mtmd_lib
        bitmaps: list[int] = []
        keep_buffers: list[bytes] = []
        chunks = None
        try:
            for width, height, rgb_bytes in images:
                keep_buffers.append(rgb_bytes)
                bm = lib.mtmd_bitmap_init(int(width), int(height), ctypes.c_char_p(rgb_bytes))
                if not bm:
                    raise BadRequest(f"Could not initialize {width}x{height} RGB image bitmap.")
                bitmaps.append(bm)
            chunks = self._tokenize_mtmd(text, bitmaps)
            count = int(lib.mtmd_input_chunks_size(chunks))
            for index in range(count):
                chunk = lib.mtmd_input_chunks_get(chunks, index)
                is_last = want_logits and index == count - 1
                chunk_type = int(lib.mtmd_input_chunk_get_type(chunk))
                if chunk_type == MTMD_CHUNK_TEXT:
                    n_out = ctypes.c_size_t(0)
                    tok_ptr = lib.mtmd_input_chunk_get_tokens_text(chunk, ctypes.byref(n_out))
                    toks = [int(tok_ptr[i]) for i in range(n_out.value)]
                    if toks:
                        self._feed_tokens(toks, is_last)
                elif chunk_type == MTMD_CHUNK_IMAGE:
                    n_tok = int(lib.mtmd_input_chunk_get_n_tokens(chunk))
                    non_causal = bool(lib.mtmd_decode_use_non_causal(self.mtmd, chunk))
                    if non_causal and n_tok > self.n_ubatch:
                        raise BadRequest(
                            f"An image tokenized to {n_tok} tokens, exceeding decoder.n_ubatch ({self.n_ubatch}) "
                            "for non-causal vision decoding. Increase decoder.n_ubatch or lower decoder.image_max_tokens."
                        )
                    if lib.mtmd_encode_chunk(self.mtmd, chunk) != 0:
                        raise RuntimeError("mtmd_encode_chunk failed to encode image.")
                    embd_ptr = lib.mtmd_get_output_embd(self.mtmd)
                    if not embd_ptr:
                        raise RuntimeError("mtmd_get_output_embd returned NULL.")
                    vectors = np.ctypeslib.as_array(embd_ptr, shape=(n_tok, self.n_embd_inp)).copy()
                    if non_causal:
                        self._set_causal_attn(self.ctx, False)
                        try:
                            self._feed_vectors(vectors, is_last)
                        finally:
                            self._set_causal_attn(self.ctx, True)
                    else:
                        self._feed_vectors(vectors, is_last)
                else:
                    raise BadRequest(f"Unsupported multimodal chunk type ({chunk_type}).")
        finally:
            if chunks:
                lib.mtmd_input_chunks_free(chunks)
            for bm in bitmaps:
                lib.mtmd_bitmap_free(bm)

    def start(self, segments: list[tuple[str, object]], return_logits: bool = True) -> None:
        """Forget the previous request and process ("tokens", ids), ("vectors", array), and ("mtmd", (text, images))."""
        L = self.L
        L.llama_memory_clear(L.llama_get_memory(self.ctx), True)
        self.n_past = 0
        active = [
            (kind, value)
            for kind, value in segments
            if ((bool(value[0]) or bool(value[1])) if kind == "mtmd" else len(value))
        ]
        for number, (kind, value) in enumerate(active):
            last = number == len(active) - 1
            if kind == "tokens":
                self._feed_tokens(list(value), last)
            elif kind == "vectors":
                self._feed_vectors(value, last)
            elif kind == "mtmd":
                text, images = value
                self._feed_mtmd(text, images, last)
            else:
                raise RuntimeError(f"Unknown decoder segment kind: {kind!r}")

    def push(self, token: int) -> None:
        self._feed_tokens([int(token)], True)

    def logits(self) -> np.ndarray:
        """Next-token logits after the last position processed (a copy)."""
        pointer = self.L.llama_get_logits_ith(self.ctx, -1)
        if not pointer:
            raise RuntimeError("llama.cpp returned no logits.")
        return np.ctypeslib.as_array(pointer, shape=(self.n_vocab,)).copy()

    def sample_next(
        self,
        temperature: float | None = 0.7,
        top_p: float | None = 0.95,
        top_k: int | None = 64,
        seed: int | None = None,
        reset_rng: bool = False,
    ) -> int:
        """Sample the next token directly from llama.cpp's logits buffer without copying."""
        if reset_rng:
            self._rng = np.random.default_rng(int(seed)) if seed is not None else np.random.default_rng()
        pointer = self.L.llama_get_logits_ith(self.ctx, -1)
        if not pointer:
            raise RuntimeError("llama.cpp returned no logits.")
        view = np.ctypeslib.as_array(pointer, shape=(self.n_vocab,))
        return sample_logits_array(view, temperature, top_p, top_k, self._rng)

    def step_sample(
        self,
        token: int | None,
        temperature: float | None = 0.7,
        top_p: float | None = 0.95,
        top_k: int | None = 64,
        seed: int | None = None,
        reset_rng: bool = False,
    ) -> int:
        """Optionally push one token and sample the next token in a single call."""
        if token is not None:
            self.push(int(token))
        return self.sample_next(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
            reset_rng=reset_rng,
        )


class LlamaProcess:
    """The same decoder, running in a separate process (llama_worker.py) with nothing but llama.cpp in it.

    It takes the same settings as LlamaDecoder and offers the same start / push / logits. Each step is one
    message to the worker and one reply carrying the next-token scores.
    """

    def __init__(self, gguf: str | Path, **settings) -> None:
        import atexit
        import secrets
        import subprocess
        import threading
        from multiprocessing.connection import Listener

        key = secrets.token_bytes(32)
        listener = Listener(authkey=key)  # a private pipe; only a process holding the key can connect
        environment = dict(os.environ, MEMORILLA_WORKER_KEY=key.hex(), PYTHONUNBUFFERED="1")
        worker = Path(__file__).with_name("llama_worker.py")
        print("[Setup] Starting llama.cpp in its own process, apart from PyTorch ...", flush=True)
        self.process = subprocess.Popen(
            [sys.executable, str(worker), str(listener.address)], env=environment, cwd=str(worker.parent)
        )
        atexit.register(self.close)
        accepted: dict = {}

        def accept() -> None:
            try:
                accepted["connection"] = listener.accept()
            except Exception as error:
                accepted["error"] = error

        waiting = threading.Thread(target=accept, daemon=True)
        waiting.start()
        while waiting.is_alive():
            waiting.join(0.2)
            if self.process.poll() is not None and waiting.is_alive():
                raise SystemExit(f"The llama.cpp process stopped before connecting (exit code {self.process.returncode}).")
        if "connection" not in accepted:
            raise SystemExit(f"Could not connect to the llama.cpp process: {accepted.get('error')}")
        self.connection = accepted["connection"]
        listener.close()
        settings = dict(settings, gguf=str(gguf))
        for name in ("log_path", "library_dir", "mmproj"):
         if settings.get(name) is not None:
             settings[name] = str(settings[name])
        self.connection.send(settings)
        kind, detail = self._receive("while loading the model")
        if kind != "ready":
            raise SystemExit(detail)
        self.n_ctx, self.n_vocab = int(detail["n_ctx"]), int(detail["n_vocab"])
        self.n_ubatch = int(detail.get("n_ubatch", 1120))
        self.n_embd, self.n_embd_inp = int(detail["n_embd"]), int(detail["n_embd_inp"])
        self.gpu, self.name = bool(detail["gpu"]), str(detail["name"])
        self.has_vision = bool(detail.get("has_vision", False))
        self.n_past = 0
        self._scores = np.zeros(0, dtype=np.float32)
        if detail.get("torch_loaded"):
            print("[Setup] WARNING: the llama.cpp process has PyTorch loaded, which defeats its purpose.")

    def _receive(self, when: str):
        try:
            return self.connection.recv()
        except (EOFError, OSError):
            code = self.process.poll()
            raise SystemExit(
                f"The llama.cpp process stopped {when}"
                + (f" (exit code {code})." if code is not None else ".")
                + " Its last messages are above and in llama.log."
            ) from None

    def _step(self, message: tuple) -> None:
        try:
            self.connection.send(message)
            kind, detail = self.connection.recv()
            if kind == "bad_request":
                raise BadRequest(detail)
            if kind != "ok":
                raise RuntimeError(detail)
            self.n_past = int(detail)
            self._scores = np.frombuffer(self.connection.recv_bytes(), dtype=np.float32)
        except (EOFError, OSError):
            raise RuntimeError(
                f"The llama.cpp process is no longer running (exit code {self.process.poll()}). Restart the server."
            ) from None

    def count_mtmd(self, text: str, image_sizes: list[tuple[int, int]]) -> tuple[int, int, int]:
        try:
            self.connection.send(("count_mtmd", (text, image_sizes)))
            kind, detail = self.connection.recv()
            if kind == "bad_request":
                raise BadRequest(detail)
            if kind != "count":
                raise RuntimeError(detail)
            return detail
        except (EOFError, OSError):
            raise RuntimeError(
                f"The llama.cpp process is no longer running (exit code {self.process.poll()}). Restart the server."
            ) from None

    def start(self, segments: list[tuple[str, object]], return_logits: bool = True) -> None:
        prepared = []
        for kind, value in segments:
            if kind == "tokens":
                prepared.append((kind, [int(token) for token in value]))
            elif kind == "vectors":
                prepared.append((kind, np.ascontiguousarray(value, dtype=np.float32)))
            elif kind == "mtmd":
                prepared.append((kind, value))
            else:
                raise RuntimeError(f"Unknown decoder segment kind: {kind!r}")
        if return_logits:
            self._step(("start", prepared))
            return
        try:
            self.connection.send(("start_no_logits", prepared))
            kind, detail = self.connection.recv()
            if kind == "bad_request":
                raise BadRequest(detail)
            if kind != "ok_no_logits":
                raise RuntimeError(detail)
            self.n_past = int(detail)
        except (EOFError, OSError):
            raise RuntimeError(
                f"The llama.cpp process is no longer running (exit code {self.process.poll()}). Restart the server."
            ) from None

    def push(self, token: int) -> None:
        self._step(("push", int(token)))

    def step_sample(
        self,
        token: int | None,
        temperature: float | None = 0.7,
        top_p: float | None = 0.95,
        top_k: int | None = 64,
        seed: int | None = None,
        reset_rng: bool = False,
    ) -> int:
        """Optionally push one token and sample the next token inside the worker process."""
        try:
            payload = (
                int(token) if token is not None else None,
                temperature,
                top_p,
                top_k,
                seed,
                bool(reset_rng),
            )
            self.connection.send(("step_sample", payload))
            kind, detail = self.connection.recv()
            if kind == "bad_request":
                raise BadRequest(detail)
            if kind != "token":
                raise RuntimeError(detail)
            n_past, sampled = detail
            self.n_past = int(n_past)
            return int(sampled)
        except (EOFError, OSError):
            raise RuntimeError(
                f"The llama.cpp process is no longer running (exit code {self.process.poll()}). Restart the server."
            ) from None

    def logits(self) -> np.ndarray:
        """Next-token logits after the last position processed (a copy)."""
        return self._scores.copy()

    def close(self) -> None:
        process = getattr(self, "process", None)
        if process is None or process.poll() is not None:
            return
        try:
            self.connection.send(("stop",))
        except Exception:
            pass
        try:
            process.wait(timeout=5)
        except Exception:
            process.kill()
