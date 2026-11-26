# Memorilla-Gemma4-Server

An OpenAI-compatible chat server for Gemma 4 26B-A4B with a [Memorilla](https://github.com/snap-stanford/memorilla) memory. It remembers both sides of every conversation: what the user said and what the model answered.

Memorilla is not retrieval. A small trained module reads everything in memory, conditioned on the current question, and compresses it into 16 soft tokens that are placed in the prompt. The language model itself stays frozen. This server wraps that in a normal chat API, so any OpenAI client can talk to it.

- **Memory of both speakers.** Each finished exchange is stored as one unit, the user's message with the reply.
- **Self-contained servers.** Each has its own port, its own copy of the memory module and its own memory folder, so several can run side by side.
- **Two ways to run the decoder.** PyTorch, exactly as in training, or llama.cpp from a GGUF file, which is much faster.
- **Optional vision on llama.cpp.** Attach an `mmproj` file to handle OpenAI `image_url` inputs alongside Memorilla's 16 memory tokens.
- **Any Gemma 4 26B-A4B fine-tune** can be set as the decoder.

> **Status: research code.** It has been run on one machine, an AMD Strix Halo under Windows. Read [What to expect](#what-to-expect) before building on it: the memory strongly shapes how the model answers, and recall of specific facts is weak.

## How the memory works

1. A request arrives at `/v1/chat/completions`. Any earlier exchange in it that this server has not seen is written to memory.
2. The latest user message (or an explicit `memory.query` override) is embedded with Qwen3-Embedding-4B. The memory module reads every stored chunk, conditioned on that question, and produces 16 memory tokens.
3. The prompt is built the way the module was trained: the system prompt ends with 16 memory positions, and the memory tokens are placed there.
4. The decoder answers. The user's plain-text message and the reply are then written to memory together, as one chunk:

   ```
   User: My dog is called Biscuit and she is afraid of thunder.
   Assistant: Poor Biscuit. A covered crate and steady background noise help many dogs through storms.
   ```

   That is the shape of the chat documents the module was trained on. Long exchanges are cut into passages, and every passage of a reply keeps the question in front of it.

Memory lives in the server's `memory/` folder (`chunks.jsonl` and `embeddings.f16`). It survives restarts and applies to every later request, in the same conversation or a new one. With an empty memory the server answers as the plain decoder.

## Requirements

| | |
| --- | --- |
| Decoder | [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) or a fine-tune of it. About 16 GB of GPU memory at 4 bits. |
| Memory module | [DataPhreak/Memorilla-Gemma4-26B-A4B](https://huggingface.co/DataPhreak/Memorilla-Gemma4-26B-A4B), downloaded on first start (763 MB). |
| Encoder | [Qwen/Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B). About 8 GB of GPU memory, or run it on the CPU. |
| Software | Python 3.12, PyTorch for your hardware, and the packages in `requirements.txt` (plus `pillow` if using vision). |

The memory module was trained for this decoder and this encoder. It cannot be used with other model families.

## Install

```powershell
git clone https://github.com/DataBassGit/Memorilla-Gemma4-Server
cd Memorilla-Gemma4-Server
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Linux and macOS: source .venv/bin/activate
```

Install PyTorch for your hardware first ([pytorch.org](https://pytorch.org/get-started/locally/)), then:

```powershell
pip install --no-deps git+https://github.com/snap-stanford/memorilla.git
pip install -r requirements.txt
```

If you trained with [Memorilla-Gemma4-StrixHalo](https://github.com/DataBassGit/Memorilla-Gemma4-StrixHalo), that environment already has everything except the web server: `pip install fastapi uvicorn`.

## Run

```powershell
python server.py
```

On first start the server:

- creates `config.yaml` from `config.example.yaml`;
- downloads the decoder and the encoder into the Hugging Face cache, unless they are already there;
- downloads the memory module into this server's own `adapter/` folder;
- loads the decoder with its routed experts in 4 bits, as in training.

Then point any OpenAI client at `http://localhost:8000/v1`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
reply = client.chat.completions.create(
    model="memorilla-gemma4",
    messages=[{"role": "user", "content": "My dog is called Biscuit and she is afraid of thunder."}],
)
print(reply.choices[0].message.content)
```

Streaming (stream=True), temperature, top_p, max_tokens, stop and seed are supported. One request is served at a time; others wait in line. User-message images (image_url / input_image) are supported on the llama_cpp backend when decoder.mmproj is configured; sending images without vision enabled logs an error to the server console and returns HTTP 400 explaining what is missing. Tool calls are not supported.

### Check the first start

Three lines in the console are worth reading before trusting the answers:

- `[Setup] ... with the gemma4-int4 loader` confirms the 4-bit loader was chosen (PyTorch backend).
- `[SelfCheck] memory token norm ...` should be about 6,400 for the published module. A value near 120 or in the hundreds of thousands means the √2816 embedding scale is missing or applied twice. On the PyTorch backend the line also gives the ratio to ordinary text embeddings (about 80x), and the server warns when it is far off.
- `[SelfCheck] memory prompt: ...` shows how the prompt starts and ends. It should start with `<bos>` and end on the model turn with no thought channel.

### Console client

```powershell
python chat.py            # add --port 8001 for another server
```

After every reply it prints what the server did with memory for that turn. This is for testing purposes and is not meant to be the usual chat client.

| Command | Effect |
| --- | --- |
| `/solo` | Switch between sending the whole conversation and only the latest message. With only the latest message sent, anything the model knows about earlier turns came from memory. |
| `/mem on`, `/mem off`, `/mem ro` | Memory for the next messages: on, off, or read-only (use it, store nothing). |
| `/memory [n]` | How much is stored, and the most recent chunks. |
| `/add <text>` | Write a document into memory by hand. |
| `/new`, `/undo`, `/history` | Start a new conversation, drop the last exchange, show what would be sent. |
| `/system <text>` | Set a system prompt. |
| `/clear` | Empty the server's memory (the old files are archived). |

## The llama.cpp backend

The default backend runs the decoder in PyTorch, which unpacks the 4-bit weights on every step. On the Strix Halo that gives 3 to 4.5 tokens per second. The `llama_cpp` backend runs the decoder from a GGUF file in llama.cpp instead.

The server still renders and tokenizes the prompt, runs the memory module and samples. llama.cpp receives the token ids with the 16 memory vectors in the middle, as raw input embeddings, and returns next-token scores. It runs in a process of its own, so that its GPU runtime and PyTorch's never share a process.

### Set it up

1. Install the Python package. The plain CPU package is enough, because the GPU comes from step 2:

   ```powershell
   pip install llama-cpp-python==0.3.38
   ```

2. Download the llama.cpp release that this version of the package was written for, built for your GPU, and unpack it. For 0.3.38 that is [release b12651](https://github.com/ggml-org/llama.cpp/releases/tag/b12651), for example `llama-b12651-bin-win-vulkan-x64.zip`:

   ```powershell
   Invoke-WebRequest https://github.com/ggml-org/llama.cpp/releases/download/b12651/llama-b12651-bin-win-vulkan-x64.zip -OutFile llama-b12651-vulkan.zip
   Expand-Archive llama-b12651-vulkan.zip C:\AI\llama-b12651-vulkan
   ```

3. Get a GGUF of the decoder at Q4_K_M or higher (and optionally a matching mmproj GGUF if you want image input).
4. In `config.yaml`:

   ```yaml
   decoder:
     backend: llama_cpp
     model: google/gemma-4-26B-A4B-it      # tokenizer and chat template only; no PyTorch weights are loaded
     gguf: C:\models\gemma-4-26B-A4B-it-Q4_K_M.gguf
     llama_lib_dir: C:\AI\llama-b12651-vulkan
     n_ctx: 16384
   ```

   In place of `gguf`, `gguf_repo` and `gguf_file` name a file on Hugging Face to fetch into the cache.

At start-up, look for `[Setup] llama.cpp devices:` naming your GPU, `loading weights: 100%`, and `GPU offload available` in the `[SelfCheck]` line.

Vision (`mmproj`)
To accept OpenAI `image_url` / `input_image` parts (data URIs, `http(s)://` URLs, or local file paths) on the `llama_cpp` backend:

1. Make sure `pillow` is installed (`pip install pillow`) and that `mtmd.dll` / `libmtmd.so` from the same llama.cpp release sits next to `llama.dll` in `decoder.llama_lib_dir`.
2. Point `config.yaml` at a local `mmproj` file or a Hugging Face repo and file (leaving `mmproj_repo: null` reuses `gguf_repo`):

```YAML
decoder:
  mmproj: null                                  # local path, or null to fetch from HF / disable
  mmproj_repo: unsloth/gemma-4-26B-A4B-it-GGUF  # or null to reuse gguf_repo
  mmproj_file: mmproj-BF16.gguf
  mmproj_use_gpu: true
```

Image token limits (`decoder.image_min_tokens`, `decoder.image_max_tokens`) default to null, which uses the projector's native metadata. Because Gemma 4 decodes image chunks with non-causal attention, `decoder.n_ubatch` automatically defaults to `decoder.n_batch` (2048) when `mmproj` is configured. If an image or prompt exceeds `n_ubatch`, `max_prompt_tokens`, or `n_ctx`—or if images arrive while `mmproj` is not configured—the server logs the reason to stderr and returns an HTTP `400` with an explanatory message.

At start-up, look for `[Setup] Vision ready: ...` and verify `"vision": true` on GET /health.

### Matching versions

llama.cpp passes its settings to Python as plain structures whose layout changes between versions, so the library (including `mtmd`) and `llama-cpp-python` must come from the same llama.cpp commit. The server compares the two at start-up and stops with an explanation if they differ.

| llama-cpp-python | llama.cpp commit | llama.cpp release |
| --- | --- | --- |
| 0.3.38 | `f5e6915c2` | [b12651](https://github.com/ggml-org/llama.cpp/releases/tag/b12651) |

For another version, its entry in the [llama-cpp-python changelog](https://llama-cpp-python.readthedocs.io/en/latest/changelog/) names the commit ("update llama.cpp to ggml-org/llama.cpp@..."), and the commit's page on GitHub shows the release tag that contains it.

### What has been tested

| Setup | Result |
| --- | --- |
| Official Vulkan build (b12651) on Windows, AMD Strix Halo, with a `Q4_K_M` GGUF of a Gemma 4 26B-A4B fine-tune | Works, fully on the GPU. Speed has not been measured properly yet. |
| The same scores from llama.cpp and PyTorch | Verified on a tiny test model: for the same tokens and memory vectors the two agree to within rounding, with and without memory. |
| Official ROCm, CUDA and Linux builds | Not tested. The Windows ROCm build expects the ROCm math libraries on the `PATH`; `decoder.llama_dll_dirs` adds folders to search. |
| The llama.cpp runtime that ships inside LM Studio (2.83.0, ROCm) | Does not work outside LM Studio. It copies the weights to the GPU and then stops or crashes. Use an official release. |

The memory module was trained against this project's own 4-bit quantization of the decoder, not a GGUF one, so answers can differ somewhat between the two backends. Compare a few prompts at `temperature: 0` on both before relying on it.

### If the model will not load

```powershell
python llama_check.py            # the GGUF and the library from config.yaml, with nothing else loaded
python llama_check.py --stock    # the same GGUF with the CPU library inside llama-cpp-python
```

This starts in seconds because it skips PyTorch, the encoder and the memory module. If the file loads with `--stock` and not without it, the file is fine and the library in `llama_lib_dir` is the problem. llama.cpp's own messages are in `llama.log` (server) and `llama_check.log`.

## Settings

Everything is in `config.yaml` (copied from `config.example.yaml` on first run), with a comment on each line. The ones you are most likely to change:

| Setting | Default | What it does |
| --- | --- | --- |
| `server.port` | `8000` | Port to listen on. Also `--port` on the command line. |
| `server.api_key` | none | Set a string to require `Authorization: Bearer <key>`. |
| `decoder.model` | `google/gemma-4-26B-A4B-it` | The frozen LLM, as a Hugging Face id or a local folder. |
| `decoder.backend` | `transformers` | `transformers` (PyTorch) or `llama_cpp`. |
| `decoder.mmproj`/`mmproj_file` | none | optional vision projector GGUF (local path or HF cache) for `llama_cpp` |
| `decoder.image_min_tokens`/`image_max_tokens` | none | Optional image token bounds (`null` uses the mmproj native defaults). |
| `decoder.vram_fraction` | `0.65` | Share of GPU memory the PyTorch decoder may use. |
| `adapter.repo` | `DataPhreak/Memorilla-Gemma4-26B-A4B` | Memory module to download into `adapter.dir` on first start. |
| `encoder.device` | `auto` | `cpu` moves the encoder off the GPU (about 8 GB saved, slower embedding). |
| `memory.dir` | `memory` | This server's memory folder. |
| `memory.max_chunks` | `0` | `0` reads all stored chunks; `N` reads only the most recent N. |
| `prompt.history` | `all` | How much of the conversation the client sends is also put in the prompt as text: `all`, `none`, or the last N exchanges. |
| `generation.temperature` | `0.7` | Used when the request does not set one. `0` is greedy, which is what the evaluation used. |

### More than one server

Folders in a config file are relative to that file, so every config file in its own folder is its own server:

```
servers\
  research\config.yaml     # port: 8001
  personal\config.yaml     # port: 8002
```

```powershell
python server.py --config servers\research\config.yaml
python server.py --config servers\personal\config.yaml
```

Each gets its own `adapter\` and `memory\` next to its config. Each also loads its own decoder and encoder, so check that the GPU has room for both.

## Memory & Health API

| Request | Effect |
| --- | --- |
| `GET /health` | Server status, configured model name, stored chunk count, and `vision` capability flag. |
| `GET /v1/memory?limit=10` | How many chunks are stored, and the most recent ones. |
| `POST /v1/memory` with `{"documents": [...]}` | Adds documents by hand. Each is a string, or `{"text": ..., "title": ...}`; the title is repeated in front of every passage. |
| `POST /v1/memory` with `{"exchanges": [...]}` | Adds past exchanges. Each is `{"user": ..., "assistant": ...}`, optionally with `user_label` and `assistant_label` to name the speakers. |
| `DELETE /v1/memory` | Empties the memory. The old files are moved to `memory/archive/`, not deleted. |

A single chat request can control memory behavior with an extra field (`extra_body` in the OpenAI client):

- `"memory": false` answers without memory and stores nothing;
- `"memory": {"read": true, "write": false}` uses memory without adding to it.
- `"memory": {"read": true, "write": false, "query": "clean question"}` overrides the text embedded by Qwen3-Embedding-4B to condition the memory module while still sending the full `messages` payload to the decoder (useful for agent frameworks with large templated prompts). Clients that cannot send extra JSON keys can pass the same string via the `X-Memory-Query` HTTP header.

Every chat response carries a `memory` field saying whether memory was used, how many chunks were read, and how many were stored.


## What to expect

**What was measured.** The memory module was evaluated on the eight benchmarks of the Memorilla paper, each with the right documents, with another collection's documents, and with no memory ([results and method](https://github.com/DataBassGit/Memorilla-Gemma4-StrixHalo)). The right documents beat the wrong ones clearly on fact checking, trivia, and headline and story questions. On both personalization benchmarks the right user history and a stranger's scored the same, and both beat no memory.

**What was seen in conversation.** In informal testing of this server, with only the latest message sent to the model:

- Memory changed the manner of the answers strongly: length, tone and register followed what was stored.
- Specific facts told to the model earlier, such as a name or a dietary restriction, were often not recalled.

These are observations, not measurements. Treat the server as a way to study how this kind of memory behaves in real conversations, not as a finished assistant with reliable recall.

**Practical points.**

- **To test the memory by itself, set `prompt.history: none`** or use `/solo` in the client. With the default `all`, the conversation the client sends is in the prompt as text, and you cannot tell what the memory contributed.
- **Multi-turn prompts go beyond the training format.** The module was trained on a system prompt and a single user turn. `history: none` matches that exactly.
- **The whole memory is read on every request.** There is no retrieval step; that is the Memorilla design. The wait before the first token grows with the number of stored chunks, and `memory.max_chunks` limits reading to the most recent ones.
- **Fine-tuned decoders are an open question.** The module was trained against the base `-it` model. A lightly modified fine-tune loaded and ran; how much of the memory effect carries over has not been measured.

## Tests

```powershell
python tests\smoke_test.py
```

Builds tiny random models, starts real server processes and checks them over HTTP in about a minute, with no GPU and no downloads. The models produce noise, so this verifies the plumbing rather than the answers.

## Files

| File | Purpose |
| --- | --- |
| [`server.py`](./server.py) | The web server and command line |
| [`engine.py`](./engine.py) | Loads the decoder, memory module and encoder; builds prompts; decodes images; generates |
| [`llama_backend.py`](./llama_backend.py) | Runs the decoder and optional `mtmd` vision projector in llama.cpp from a GGUF file |
| [`llama_worker.py`](./llama_worker.py) | The separate process llama.cpp runs in (started by the server) |
| [`llama_check.py`](./llama_check.py) | Loads a GGUF in llama.cpp by itself, to isolate loading problems |
| [`memory_store.py`](./memory_store.py) | The on-disk memory |
| [`conversation.py`](./conversation.py) | Reads chat messages and cuts exchanges into chunks |
| [`settings.py`](./settings.py) | Defaults and config loading |
| [`config.example.yaml`](./config.example.yaml) | Settings template; copied to `config.yaml` on first run |
| [`apply_gemma4_patch.py`](./apply_gemma4_patch.py) | Copy of the Gemma 4 loader from the training repo (4-bit experts, embedding scale) |
| [`chat.py`](./chat.py) | Console client for testing |
| [`tests/`](./tests) | Tiny-model builder and the end-to-end test |

## Credits

Memorilla is the work of Fallahpour, Idehpour, Kothapalli, Mounier, Wu, Pardis and Leskovec at Stanford SNAP ([paper](https://arxiv.org/abs/2610.21375), [code](https://github.com/snap-stanford/memorilla), Apache 2.0). The memory module used here was trained in [Memorilla-Gemma4-StrixHalo](https://github.com/DataBassGit/Memorilla-Gemma4-StrixHalo). Generation with the GGUF backend is done by [llama.cpp](https://github.com/ggml-org/llama.cpp).

This server is an independent project and is not affiliated with Stanford SNAP or Google.