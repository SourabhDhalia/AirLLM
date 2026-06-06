# Running AirLLM on a Mac (Apple Silicon) — with a Web Dashboard

This fork adds **bug fixes** that let AirLLM actually run modern Llama models on
Apple Silicon (MLX backend), plus a tiny **localhost web dashboard** to chat with
the model in your browser.

> **When does AirLLM make sense?** It loads a model **layer by layer** so a model
> bigger than your RAM can still run. For small models that already fit in memory,
> it's slower than llama.cpp / Ollama / LM Studio — use those instead. AirLLM is
> for running models that otherwise *won't fit*.

---

## What this fork fixes

The upstream MLX path crashed on current Llama models. Fixed here:

1. **Tied `lm_head` weights** (`air_llm/airllm/utils.py`) — Llama 3.2 (1B/3B) ties
   `lm_head` to `embed_tokens`, so it has no entry in the weight index. The splitter
   used to crash with `IndexError`; it now reconstructs `lm_head` from the embeddings.
2. **MLX input coercion** (`air_llm/airllm/airllm_llama_mlx.py`) — token IDs were
   passed to the MLX embedding as a raw torch tensor (`Cannot index mlx array...`).
   They're now converted to an `mlx` int array.
3. **Misc robustness** (`utils.py`, `airllm_base.py`) — fixed an unbound variable in
   the file-delete helper and a couple of broken `output_hidden_states` /
   `output_attentions` paths.

It also adds **`dashboard.py`** — a dependency-free web UI (Python stdlib only).

---

## Quick start (contained in one folder)

Everything below lives in this project folder so you can delete it cleanly later.

### 1. Create an isolated environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install airllm mlx torch transformers sentencepiece
```

> Tip: Python **3.11 / 3.12** has the smoothest wheels. 3.14 also works here.

### 2. Get a model (full-precision **safetensors**, Llama family)

AirLLM needs Hugging Face safetensors with a `model.safetensors.index.json`
(it can **not** use GGUF or pre-quantized MLX models from Ollama / LM Studio).
The most reliable download is a `git clone`:

```bash
git clone https://huggingface.co/unsloth/Llama-3.2-3B-Instruct
```

This creates a `Llama-3.2-3B-Instruct/` folder (~6 GB of weights).

### 3. Run the dashboard

```bash
python dashboard.py ./Llama-3.2-3B-Instruct
```

Wait for `Model ready -> http://localhost:8000`, then open
**http://localhost:8000** in your browser, type a prompt, and hit **Generate**.

---

## Performance / using your GPU fully

By default the dashboard runs in **FAST mode** (`AIRLLM_FAST=1`): it keeps all
layers resident in unified memory instead of reloading them from disk on every
token. This uses your GPU/RAM properly and is dramatically faster.

If you are running a model **too large to fit in memory**, disable fast mode so
AirLLM streams layers from disk (slower, but low memory):

```bash
AIRLLM_FAST=0 python dashboard.py /path/to/large-model
```

### Configuration (environment variables)

| Variable        | Default                     | Meaning                                   |
|-----------------|-----------------------------|-------------------------------------------|
| `AIRLLM_MODEL`  | `./Llama-3.2-3B-Instruct`   | Model folder (or pass it as the 1st arg)  |
| `AIRLLM_FAST`   | `1`                         | `1` = keep layers in RAM (fast); `0` = stream from disk |
| `AIRLLM_HOST`   | `127.0.0.1`                 | Bind address                              |
| `AIRLLM_PORT`   | `8000`                      | Port                                      |

Use a different / bigger model by pointing at another safetensors folder:

```bash
python dashboard.py /path/to/Meta-Llama-3.1-8B-Instruct
```

---

## Use from Python (no dashboard)

```python
from airllm import AutoModel

model = AutoModel.from_pretrained("./Llama-3.2-3B-Instruct", test_nonlayered=True)
ids = model.tokenizer(["What is the capital of France?"],
                      return_tensors="pt", return_attention_mask=False)["input_ids"]
print(model.generate(ids, max_new_tokens=20))   # MLX path returns a string
```

---

## Cleanup

```bash
deactivate
rm -rf .venv .hf_cache .pip_cache Llama-3.2-3B-Instruct
```

---

## Notes & limitations

- The Mac/MLX path is **Llama-architecture only**. Qwen, Gemma, Mixtral, etc. are
  not supported on macOS here.
- Models must be **full-precision safetensors**. GGUF and pre-quantized MLX files
  are not supported.
- AirLLM does not phone home — the only network traffic is downloading the model
  weights you request from Hugging Face. Only load models from trusted publishers
  (`trust_remote_code=True` runs repo-shipped code).
