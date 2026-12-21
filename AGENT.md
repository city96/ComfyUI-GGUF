# ComfyUI-GGUF Fork — Engineering Notes & Optimization Roadmap

This fork focuses on making **GGUF Text Encoders (TE)** fast, memory-efficient, and reliable in modern ComfyUI — without modifying ComfyUI core or adding external dependencies.

> **Why Text Encoders?** For multi-step DiTs, ComfyUI's native `int8` / `fp8` / `nvfp4` Tensor Core ops + `comfy_aimdo` dynamic VRAM already outperform pure-PyTorch GGUF dequantization. For **Text Encoders** (single forward pass per prompt, cached across runs), GGUF remains valuable for 4–6 bit disk/RAM/VRAM savings and day-1 ecosystem availability (Qwen3, UMT5-XXL, Gemma 2/3, Mistral 3) — once loading and memory bottlenecks are removed.

---

## Completed Optimizations

### 1. Fast GGUF Header Parsing (`loader.py`)
- **Cause:** `gguf.GGUFReader(path)` eagerly parses every metadata array in pure Python, allocating a numpy memmap slice per element. On modern LLM text encoders (e.g. Qwen3 with 151,936 tokens + 151,936 token types + 151,387 merges = **455k+ entries**; UMT5/Gemma with **256k–262k tokens**), opening the file took **6–12 seconds** even though ComfyUI discards those tokenizer arrays for most models.
- **Fix:** Added `FastGGUFReader(gguf.GGUFReader)` in `loader.py`:
  - Skips arrays with `> 64` items using O(1) byte jumps for scalar arrays and a tight `struct.unpack_from` loop over `memoryview` for string arrays.
  - Updated `get_list_field()` to lazily decode skipped arrays directly from `memoryview` only when a tokenizer loader (UMT5, Mistral, Gemma 2/3) actually requests them (~0.08s instead of ~6s).
- **Result:** `gguf_clip_loader()` dropped from **6.98s → 0.06–0.11s** (~60–100× faster).

### 2. Row-Indexed, CPU-Resident `Embedding` Dequantization (`loader.py`, `ops.py`, `nodes.py`)
- **Cause:**
  1. `gguf_clip_loader()` eagerly ran `dequantize_tensor(token_embd.weight, dtype=torch.float16)` on CPU at load time to avoid runtime OOMs — adding **~0.8s CPU stall** and bloating Q4 `token_embd.weight` from `319 MB` to `778 MB` (and up to `~2.1 GB` on UMT5-XXL).
  2. Under `full_load=True`, `ModelPatcher.load()` copied the entire 319–778 MB embedding table to VRAM even though `Embedding` only looks up ~20–100 token rows (~60–100 KB) per prompt.
  3. Keeping `token_embd.weight` quantized originally marked it as `is_largest_weight`, overestimating peak dequant temp VRAM by 778 MB+.
- **Fix:**
  - Removed eager CPU `dequantize_tensor()` on `token_embd.weight` in `gguf_clip_loader()`.
  - Updated `GGMLOps.Embedding.forward_ggml_cast_weights()` to slice **only the requested token rows** (`self.weight.data[input]`), transfer just those ~100 KB to GPU, and dequantize only those rows (`max_abs_diff = 0.0`). Falls back to the full path if LoRA `patches` or `max_norm` are present.
  - Added `keep_on_cpu()` + `_apply()` override on `GGMLOps.Embedding` and filtered unpatched large `Embedding` modules (`vocab >= 64k`) in `GGUFModelPatcher._load_list()` so `token_embd.weight` stays on CPU with **0 MB VRAM**.
  - Excluded `token_embd.weight` from `is_largest_weight` VRAM temp-buffer estimation.
- **Result:** **0 MB VRAM** for `token_embd.weight` (**−319 MB** on Qwen3 Q4, **−778 MB** on Qwen3 Q8, **−1–2 GB** on UMT5/Gemma), **0.53–1.20 ms** per 77-token lookup, **bit-identical output (`max_abs_diff = 0.0`)**.

### 3. `dequant.py` & `ops.py` Hot-Path Cleanup
- **Cause:**
  - `dequantize_blocks_BF16()` converted BF16 via `(blocks.view(int16).to(int32) << 16).view(float32)` instead of using native `torch.bfloat16`.
  - Every K-quant / legacy-quant dequant call allocated small constant shift tensors (`[0, 4]`, `[0, 2, 4, 6]`, `range(8)`, `range(32)`, `KVALUES`) from CPU→GPU on every layer forward (~400+ tiny H2D allocations per pass).
  - `GGMLLayer.cast_bias_weight()` called `s.weight.to(device)` synchronously without `non_blocking` and even when already on the target device (constructing new `GGMLTensor` wrappers every layer).
- **Fix:**
  - Replaced `dequantize_blocks_BF16()` with a zero-copy `blocks.view(torch.bfloat16)`.
  - Added per-device `_CONST_CACHE` in `dequant.py` for tiny shift tensors and `KVALUES`.
  - Guarded `.to(device, non_blocking=non_blocking)` in `GGMLLayer.cast_bias_weight()` to skip no-op transfers.

### 4. CPU-Only `mmap` Detach in `lowvram` (`nodes.py`)
- **Cause:** When a GGUF model exceeded VRAM (`lowvram_model_memory > 0`), `GGUFModelPatcher.pin_weight_to_device()` and `load()` detached `np.memmap` by bouncing every offloaded CPU module `m.to(load_device).to(offload_device)` through GPU VRAM — wasting seconds and risking VRAM OOM on large encoders.
- **Fix:** Added `_detach_mmap_module(m)` to clone `torch.Tensor(p.data).clone()` directly on CPU while preserving `GGMLTensor` metadata (`tensor_type`, `tensor_shape`, `patches`, `is_largest_weight`). Zero GPU bounce, zero OOM risk.

### 5. Working Pinned Memory DMA for Offloaded `lowvram` Layers (`nodes.py`)
- **Cause:** `comfy.model_management.pin_memory()` checks `type(tensor).__name__ in PINNING_ALLOWED_TYPES`, which rejected `GGMLTensor` and returned `False`. As a result, offloaded `lowvram` GGUF layers were **never actually pinned** (~10.8 GB/s pageable H2D instead of ~25 GB/s pinned DMA).
- **Fix:** Updated `GGUFModelPatcher.pin_weight_to_device()` and `unpin_weight()` to pass a zero-copy `torch.Tensor(weight.data)` view (same `data_ptr()`) to `comfy.model_management.pin_memory()` / `unpin_memory()`.
- **Result:** Offloaded `lowvram` GGUF layers now pin cleanly (`is_pinned() == True`, ~2.3× faster H2D), obey ComfyUI's `MAX_PINNED_MEMORY` budget, and unpin cleanly on unload.

### 6. Additional Text Encoder Architectures (`loader.py`)
- Added `gemma2` (with `GEMMA3_SD_MAP`, `-1.0` RMSNorm correction, and SentencePiece tokenizer), `qwen2`, and `mistral3` (with Tekken tokenizer support for 131072-vocab models) to `TXT_ARCH_LIST`.

### 7. Explicit Guard for `TextGenerate` / `TextGenerateV2` (`nodes.py`)
- **Cause:** Text generation runs 1 forward pass per token (hundreds of passes, capping pure-PyTorch `dequant.py` at ~2–5 tok/s) and hits two issues on tied-embedding LLMs like Qwen3: (1) `BaseQwen3.logits()` passes `embed_tokens` directly to ComfyUI's `cast_bias_weight`, and (2) `GGMLOps` does not wrap `RMSNorm`, so `GGMLTensor` propagates onto activations where upstream `GGMLTensor.clone()` returns `self`.
- **Fix:** Attached `_unsupported_gguf_generate` to `clip.cond_stage_model.generate` in `CLIPLoaderGGUF.load_patcher()` (on `cond_stage_model` so it survives `clip.clone()`) to fail immediately with a clear `NotImplementedError` instead of a cryptic PyTorch traceback.

---

## Verified Benchmarks (Qwen3-4B Text Encoder, RTX GPU)

| Metric | Before | After |
|---|---|---|
| `Qwen3-4B-UD-Q4_K_XL.gguf` `gguf_clip_loader` | `6.983 s` | **`0.112 s`** (~62× faster) |
| `Qwen3-4B-UD-Q8_K_XL.gguf` `gguf_clip_loader` | `~6.2 s` | **`0.060 s`** (~100× faster) |
| End-to-end ComfyUI run (`Q8_0` TE + Lumina2 + VAE) | `19.49 s` | **`12.63 s`** (faster than native INT8 TE at `14.74 s`) |
| `token_embd.weight` VRAM (`Q4_K` / `Q8_0`) | `778 MB` / `778 MB` | **`0 MB` on GPU** (CPU-resident; `0.53–1.20 ms` / 77 tokens) |
| Partial `lowvram` load (`Q8_0`, 2.1 GB usable VRAM) | GPU-bounce detach + unpinned H2D | **CPU detach + pinned DMA** (`1949 MB` loaded, `2173 MB` offloaded, `4122 MB` total vs `4864 MB` before) |
| Row-indexed `Embedding` numerical accuracy | — | **`max_abs_diff = 0.0`** |

---

## Planned / Future Optimizations

1. **Optional `device` (`default` / `cpu`) input on GGUF CLIP loaders (`nodes.py`)**
   - Match core ComfyUI's `CLIPLoader` / `DualCLIPLoader` optional `device` widget so users can force a GGUF TE onto CPU and keep their diffusion model permanently resident in VRAM.
2. **Native `ModelPatcherDynamic` / `comfy_aimdo` integration (`ops.py`, `nodes.py`)**
   - Pick up where upstream PR #427 left off: expose GGUF weights via ComfyUI's `comfy.quant_ops.QuantizedTensor` / `QuantizedLayout` (or a `ModelPatcherDynamic` subclass with a fallback for older ComfyUI builds) so GGUF gets `aimdo` VBAR paging, pinned `HostBuffer` streaming, and async prefetching without modifying ComfyUI core.
3. **Hybrid / Next-Gen TE Architectures (`loader.py`)**
   - Add `qwen35` (for `moss_image` 9B TE — hybrid Gated DeltaNet + full attention) and `gemma4` once verified against real GGUF files and `llama.cpp`'s `convert_hf_to_gguf.py`.
   - Consider a safe fallback warning for unknown standard `blk.*` LLM architectures that match `LLAMA_SD_MAP`.
4. **Mixed GGUF + Scaled FP8 in `DualCLIPLoaderGGUF` (`nodes.py`)**
   - Remove the `NotImplementedError` when pairing a GGUF encoder (e.g. `t5xxl` Q4_K) with a scaled FP8 encoder (e.g. `clip_l` FP8) by scoping `GGMLOps` per sub-model instead of globally.
5. **Optional `Text Generate` Support (low priority)**
   - Only worthwhile if paired with fused CUDA/Triton GEMV dequant kernels; would also require handling `RMSNorm` (or keeping `F32`/`F16` weights as plain `torch.Tensor` instead of `GGMLTensor`) and `GGMLTensor.to(float_dtype)` for tied `lm_head` logits.

---

## Engineering Guardrails for Future Changes

- **Zero ComfyUI core edits & zero new dependencies:** All changes must stay inside `ComfyUI-GGUF` and use only PyTorch, `gguf`, `numpy`, and existing ComfyUI APIs.
- **Preserve backward compatibility:** Keep fallbacks for LoRA-patched weights (`weight.patches`), `max_norm` embeddings, and older ComfyUI builds where applicable.
- **Verify before pushing:** Always run `py_compile`, verify `max_abs_diff = 0.0` against reference dequantization, and test **both** `full_load=True` and `lowvram` (`full_load=False`) paths.
