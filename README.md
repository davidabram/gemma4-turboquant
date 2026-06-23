# Gemma 4 TurboQuant (local)

Run **Gemma 4 26B A4B** locally on NixOS with [llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant), CUDA, and TurboQuant KV-cache. Tested on an **RTX 4080 16 GB**.

The server speaks an **OpenAI-compatible API** at `http://127.0.0.1:8080/v1`.

## What gets committed vs downloaded

This repo tracks the Nix shell, launch scripts, and config. Large artifacts are gitignored:

| Path | In git? | Size |
|------|---------|------|
| `flake.nix`, `run-server.sh`, `opencode.json` | yes | small |
| `llama-cpp-turboquant/` | no (gitignored, cloned by you) | source + build + models (~20 GB) |

## Prerequisites

- NixOS with flakes enabled
- NVIDIA GPU + drivers (`nvidia-smi` should work)
- ~20 GB free disk space for build + model
- Enough VRAM for full GPU offload (16 GB recommended)

Check your GPU:

```bash
nvidia-smi
```

You want `nvcc` available inside the Nix shell (provided by `flake.nix`).

---

## Tutorial: full setup from scratch

### 1. Get this project

```bash
git clone <your-repo-url> ~/repos/gemma4-turboquant
cd ~/repos/gemma4-turboquant
```

### 2. Enter the CUDA dev shell

```bash
nix develop
```

You should see `CUDA shell ready` and `nvcc --version` output. This shell provides CMake, CUDA toolkit, and `hf` (Hugging Face CLI).

Verify:

```bash
nvcc --version
nvidia-smi
```

### 3. Clone TurboQuant

Still inside `nix develop`:

```bash
git clone https://github.com/TheTom/llama-cpp-turboquant
cd llama-cpp-turboquant
```

### 4. Build with CUDA

```bash
cmake -B build \
  -DGGML_CUDA=ON \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build --config Release -j"$(nproc)"
```

This takes a while (CUDA kernel compilation). When done:

```bash
./build/bin/llama-cli --help | grep -E "cache-type|gpu-layers"
```

You should see `--cache-type-k`, `--cache-type-v`, and `--gpu-layers`.

### 5. Download the model

From `llama-cpp-turboquant/`:

```bash
mkdir -p models

hf download unsloth/gemma-4-26B-A4B-it-qat-GGUF \
  --local-dir models/gemma-4-26B-A4B-it-qat-GGUF
```

> Use `hf download`, not `huggingface-cli` — the old CLI is deprecated.

Optional: set `HF_TOKEN` for faster downloads and higher rate limits:

```bash
export HF_TOKEN=hf_...
hf download unsloth/gemma-4-26B-A4B-it-qat-GGUF \
  --local-dir models/gemma-4-26B-A4B-it-qat-GGUF
```

Verify the download:

```bash
find models/gemma-4-26B-A4B-it-qat-GGUF -maxdepth 1 -name "*.gguf" -type f
```

You need this file for text chat:

```
models/gemma-4-26B-A4B-it-qat-GGUF/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf   (~14 GB)
```

The folder also contains `mmproj-*.gguf` and `mtp-*.gguf` for multimodal — not required for plain text inference.

Go back to the project root:

```bash
cd ..
```

### 6. Start the server

```bash
./run-server.sh
```

Wait until you see:

```
server is listening on http://127.0.0.1:8080
all slots are idle
```

Stop with `Ctrl+C`.

#### Environment overrides

| Variable | Default | Description |
|----------|---------|-------------|
| `CONTEXT` | `98304` | Context window (`-c`) |
| `HOST` | `127.0.0.1` | Bind address |
| `PORT` | `8080` | Listen port |

Smaller context if VRAM is tight:

```bash
CONTEXT=64000 ./run-server.sh
```

---

## Model location

After download, files live at:

```
~/repos/gemma4-turboquant/llama-cpp-turboquant/models/gemma-4-26B-A4B-it-qat-GGUF/
```

Main model used by `run-server.sh`:

```
llama-cpp-turboquant/models/gemma-4-26B-A4B-it-qat-GGUF/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf
```

---

## Connecting to the server

Base URL:

```
http://127.0.0.1:8080/v1
```

No real API key is needed locally. Use any placeholder if a client requires one (e.g. `sk-local`).

### Test with curl

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma-4",
    "messages": [
      {"role": "user", "content": "Explain KV cache quantization in one paragraph."}
    ],
    "temperature": 1.0,
    "top_p": 0.95
  }'
```

### Python (OpenAI SDK)

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key="sk-local",
)

response = client.chat.completions.create(
    model="gemma-4",
    messages=[{"role": "user", "content": "Hello"}],
)

print(response.choices[0].message.content)
```

### Any OpenAI-compatible client

| Setting | Value |
|---------|-------|
| Base URL | `http://127.0.0.1:8080/v1` |
| API key | `sk-local` |
| Model | `gemma-4` |

Works with **Continue**, **Open WebUI**, **LiteLLM**, **Aider**, and similar tools.

### OpenCode

`opencode.json` is included. Start the server, then run OpenCode from this directory:

```json
{
  "model": "GemmaLocal/gemma-4",
  "provider": {
    "GemmaLocal": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Gemma 4 Local",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1"
      },
      "models": {
        "gemma-4": {
          "name": "GemmaLocal: gemma-4-26b-a4b",
          "limit": {
            "context": 98304,
            "output": 16384
          }
        }
      }
    }
  }
}
```

Pick the model with `/models`. If you change `CONTEXT`, update `limit.context` to match.

### Health check

```bash
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/models
```

---

## Other ways to run

### Manual server (inside `nix develop`)

```bash
nix develop
cd llama-cpp-turboquant

./build/bin/llama-server \
  -m models/gemma-4-26B-A4B-it-qat-GGUF/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf \
  -c 98304 \
  -ngl 999 \
  --cache-type-k q8_0 \
  --cache-type-v turbo3 \
  --flash-attn on \
  --host 127.0.0.1 \
  --port 8080
```

### Interactive chat (no HTTP)

```bash
nix develop
cd llama-cpp-turboquant

./build/bin/llama-cli \
  -m models/gemma-4-26B-A4B-it-qat-GGUF/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf \
  -cnv \
  -c 64000 \
  -ngl 999 \
  --cache-type-k q8_0 \
  --cache-type-v turbo3
```

---

## Recommended settings (RTX 4080 16 GB)

`run-server.sh` defaults:

- `-ngl 999` — full GPU offload
- `--cache-type-k q8_0` — K-cache quantization
- `--cache-type-v turbo3` — TurboQuant V-cache
- `--flash-attn on` — flash attention
- `-c 98304` — ~96K context

At 98K context, VRAM is roughly **15.8 / 16.4 GB**. If you OOM, drop context:

```bash
CONTEXT=64000 ./run-server.sh
```

131K context (`-c 131072`) is unlikely to fit with full GPU offload on 16 GB.

---

## NixOS CUDA note

CUDA binaries must load the real driver from `/run/opengl-driver/lib`. Without it:

```
ggml_cuda_init: failed to initialize CUDA: CUDA driver is a stub library
```

`run-server.sh` and `flake.nix` both prepend that path to `LD_LIBRARY_PATH`. Prefer `./run-server.sh` over running binaries bare outside the Nix shell.

---

## Benchmarking TurboQuant

From `llama-cpp-turboquant/`:

```bash
python3 - <<'PY' > long_prompt.txt
print("Explain this architecture and identify possible bugs.\n" * 12000)
PY

# Baseline V-cache
./build/bin/llama-cli \
  -m models/gemma-4-26B-A4B-it-qat-GGUF/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf \
  -c 64000 -ngl 999 --cache-type-k q8_0 --cache-type-v q8_0 \
  -f long_prompt.txt -n 256

# TurboQuant V-cache
./build/bin/llama-cli \
  -m models/gemma-4-26B-A4B-it-qat-GGUF/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf \
  -c 64000 -ngl 999 --cache-type-k q8_0 --cache-type-v turbo3 \
  -f long_prompt.txt -n 256
```

Compare `prompt eval time` (prefill) and `eval time` (decode) at the end of each run.