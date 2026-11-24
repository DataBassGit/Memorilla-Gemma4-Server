# Memorilla-Gemma4-Server

An OpenAI-compatible chat server for a frozen Gemma 4 26B-A4B with a [Memorilla](https://github.com/snap-stanford/memorilla) memory. It remembers both sides of every conversation: what the user said and what the model answered.

Each server is self-contained. It has its own port, its own copy of the memory module, and its own memory folder, so several can run side by side without sharing anything.

> **Status.** The server has been tested end to end on tiny random models (API shapes, streaming, memory writes, restarts, two servers at once). It has **not yet been run with the real Gemma 4 decoder**. On first start, read the `[SelfCheck]` lines described under [First start](#first-start).

## How the memory works

1. A request arrives at `/v1/chat/completions`. Any earlier exchange in it that this server has not seen is written to memory.
2. The latest user message is embedded with Qwen3-Embedding-4B. The memory module reads every stored chunk, conditioned on that question, and produces 16 memory tokens.
3. The prompt is built the way the module was trained: the system prompt ends with the 16 memory positions, and the memory tokens are placed there. The decoder's own weights are untouched.
4. The decoder answers. The user's message and the reply are then written to memory together, as one chunk:

   ```
   User: My dog is called Biscuit and she is afraid of thunder.
   Assistant: Poor Biscuit. A covered crate and steady background noise help many dogs through storms.
   ```

   That is the shape of the chat documents the module was trained on. Long exchanges are cut into passages, and every passage of a reply keeps the question in front of it.

Memory lives in the server's `memory/` folder (`chunks.jsonl` and `embeddings.f16`). It survives restarts and applies to every later request, in the same conversation or a new one. With an empty memory the server answers as the plain decoder.

## Setup

The simplest route is the Python environment you trained in ([Memorilla-Gemma4-StrixHalo](https://github.com/DataBassGit/Memorilla-Gemma4-StrixHalo)), which already has PyTorch, transformers and `memorilla`. Add the web server:

```powershell
.\.venv\Scripts\Activate.ps1
uv pip install fastapi uvicorn
```

For a fresh environment, install PyTorch for your hardware first, then:

```powershell
uv pip install --no-deps git+https://github.com/snap-stanford/memorilla.git
uv pip install -r requirements.txt
```

## Run

```powershell
python server.py
```

On first start the server:

- downloads the decoder (`google/gemma-4-26B-A4B-it`) and the encoder (`Qwen/Qwen3-Embedding-4B`) into the Hugging Face cache, unless they are already there;
- downloads the memory module ([DataPhreak/Memorilla-Gemma4-26B-A4B](https://huggingface.co/DataPhreak/Memorilla-Gemma4-26B-A4B)) into this server's own `adapter/` folder;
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

Streaming (`stream=True`), `temperature`, `top_p`, `max_tokens`, `stop` and `seed` are supported. One request is served at a time; others wait in line.

### First start

Check these lines in the console before trusting the answers:

- `[Setup] ... with the gemma4-int4 loader` confirms the 4-bit loader was chosen.
- `[SelfCheck] memory token norm ... ratio ...x` should be roughly 90x, the value measured in the evaluation. A ratio near 2x or in the thousands means the √2816 scale is missing or applied twice, and the server prints a warning.
- `[SelfCheck] memory prompt: ...` shows how the prompt starts and ends. It should end with the model turn marker and no thought channel.

## Settings

Everything is in [`config.yaml`](./config.yaml), with a comment on each line. The ones you are most likely to change:

| Setting | Default | What it does |
| --- | --- | --- |
| `server.port` | `8000` | Port to listen on. Also `--port` on the command line. |
| `decoder.model` | `google/gemma-4-26B-A4B-it` | The frozen LLM. Any Gemma 4 26B-A4B fine-tune, as a Hugging Face id or a local folder. |
| `adapter.repo` | `DataPhreak/Memorilla-Gemma4-26B-A4B` | Memory module to download into `adapter.dir` on first start. |
| `adapter.dir` | `adapter` | This server's copy of the memory module. If it already holds `memory.pt`, nothing is downloaded. |
| `memory.dir` | `memory` | This server's memory. |
| `prompt.history` | `all` | How much of the conversation the client sends is also put in the prompt as text: `all`, `none`, or the last N exchanges. |
| `decoder.vram_fraction` | `0.65` | Share of GPU memory the server may use. |
| `encoder.device` | `auto` | `cpu` moves the encoder off the GPU (about 8 GB saved, slower embedding). |

A fine-tuned decoder must be the same architecture as the model the memory module was trained for. The module was trained against the base `-it` model only; how well it carries over to a fine-tune is untested.

### More than one server

Folders in the config are relative to the config file, so every config file in its own folder is its own server:

```
servers\
  research\config.yaml     # port: 8001
  personal\config.yaml     # port: 8002
```

```powershell
python server.py --config servers\research\config.yaml
python server.py --config servers\personal\config.yaml
```

Each gets its own `adapter\` and `memory\` next to its config. Each also loads its own copy of the decoder (about 16 GB on the GPU) and the encoder (about 8 GB), so lower `decoder.vram_fraction` on both, or put the encoder on `cpu`, before running two at once.

## Memory API

| Request | Effect |
| --- | --- |
| `GET /v1/memory?limit=10` | How many chunks are stored, and the most recent ones. |
| `POST /v1/memory` with `{"documents": ["...", "..."]}` | Adds documents to memory by hand. |
| `DELETE /v1/memory` | Empties the memory. The old files are moved to `memory/archive/`, not deleted. |

A single chat request can opt out with an extra field (`extra_body` in the OpenAI client):

- `"memory": false` answers without memory and stores nothing;
- `"memory": {"read": true, "write": false}` uses memory without adding to it.

Every chat response carries a `memory` field saying whether memory was used, how many chunks were read, and how many were stored.

## What to expect

- **Recall of conversation details is unproven.** In the evaluation of this memory module, the right user history and a stranger's scored the same on both personalization benchmarks. It showed a clear document effect on fact checking, trivia, and headline and story questions. Treat this server as the way to find out how it behaves in real conversations, not as a finished assistant.
- **To test the memory by itself, set `prompt.history: none`.** With the default `all`, the conversation the client sends is in the prompt as text, so the model can answer from that and you cannot tell what the memory contributed. With `none`, only the latest message is sent to the model and everything else has to come from the 16 tokens.
- **Multi-turn prompts go beyond the training format.** The module was trained on a system prompt and a single user turn. `history: none` matches that exactly.
- **The whole memory is read on every request.** There is no retrieval step; that is the Memorilla design. `memory.max_chunks` limits reading to the most recent chunks if you need it.
- **Only text is handled.** Images and tool calls in a request are ignored.

## Tests

```powershell
python tests\smoke_test.py
```

Builds tiny random models, starts real server processes and checks them over HTTP in about a minute, with no GPU and no downloads. The models produce noise, so this verifies the plumbing rather than the answers.

## Files

| File | Purpose |
| --- | --- |
| [`server.py`](./server.py) | The web server and command line |
| [`engine.py`](./engine.py) | Loads the decoder, memory module and encoder; builds prompts; generates |
| [`memory_store.py`](./memory_store.py) | The on-disk memory |
| [`conversation.py`](./conversation.py) | Reads chat messages and cuts exchanges into chunks |
| [`settings.py`](./settings.py) | Defaults and config loading |
| [`config.yaml`](./config.yaml) | Settings |
| [`apply_gemma4_patch.py`](./apply_gemma4_patch.py) | Copy of the Gemma 4 loader from the training repo (4-bit experts, embedding scale) |
| [`tests/`](./tests) | Tiny-model builder and the end-to-end test |

## Credits

Memorilla is the work of Fallahpour, Idehpour, Kothapalli, Mounier, Wu, Pardis and Leskovec at Stanford SNAP ([paper](https://arxiv.org/abs/2610.21375), [code](https://github.com/snap-stanford/memorilla), Apache 2.0). This server is an independent project and is not affiliated with Stanford SNAP or Google.
