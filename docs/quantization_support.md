# Quantization Support Matrix

Overview of which GGML quantization types are supported by each execution path in `ComfyUI-GGUF`:

| Quant Type | PyTorch Dequant (`dequant.py`) | Triton Dequant (`triton_dequant.py`, `M > 8` / TE / Diffusion) | Triton GEMV (`triton_dequant.py`, `M = 1` fallback) | CUDA `__dp4a` GEMV (`cuda_gemv.py`, `M = 1..8` Text Gen / MTP) |
|---|:---:|:---:|:---:|:---:|
| **`Q8_0`** | Yes | **Yes** | **Yes** | **Yes** (`M = 1..8`, single-pass) |
| **`Q6_K`** | Yes | **Yes** | **Yes** | **Yes** (`M = 1..4` 1-pass; `M = 5..8` 2-pass) |
| **`Q5_K`** | Yes | **Yes** | **Yes** | **Yes** (`M = 1..4` 1-pass; `M = 5..8` 2-pass) |
| **`Q4_K`** | Yes | **Yes** | **Yes** | **Yes** (`M = 1..4` 1-pass; `M = 5..8` 2-pass) |
| **`IQ4_XS`** | Yes | **Yes** | **Yes** | **Yes** (`M = 1..4` 1-pass; `M = 5..8` 2-pass) |
| **`Q3_K`** | Yes | **Yes** | No | No *(falls back to Triton/PyTorch dequant)* |
| **`Q2_K`** | Yes | **Yes** | No | No *(falls back to Triton/PyTorch dequant)* |
| **`Q5_1` / `Q5_0`** | Yes | No *(PyTorch)* | No | No *(falls back to PyTorch dequant)* |
| **`Q4_1` / `Q4_0`** | Yes | No *(PyTorch)* | No | No *(falls back to PyTorch dequant)* |
| **`IQ4_NL`** | Yes | No *(PyTorch)* | No | No *(falls back to PyTorch dequant)* |
| **`BF16`** | Yes *(bit-shift view)* | *(native PyTorch)* | *(native cuBLAS)* | *(native cuBLAS)* |
| **`F32` / `F16`** | *(pass-through)* | *(native PyTorch)* | *(native cuBLAS)* | *(native cuBLAS)* |
| **`IQ1_*` / `IQ2_*` / `IQ3_*`** | CPU `gguf` fallback | No | No | No |

## Dispatch Rules
- **Text Generation & MTP (`M = 1..8`, `dequant_backend = auto` / `triton`, CUDA `sm_61+`):**
  1. `cuda_gemv.py` (NVRTC-compiled CUDA C++ `__dp4a` GEMV, CUDA Graph compatible).
  2. Falls back to `triton_dequant.py` fused `M = 1` Triton GEMV if NVRTC is unavailable.
  3. Falls back to dequantize + cuBLAS for unsupported qtypes.
- **Text Encoding, Prefill & Diffusion (`M > 8`):**
  - Uses `triton_dequant.py` on CUDA when `dequant_backend = auto` or `triton` (otherwise `dequant.py` PyTorch dequant), followed by cuBLAS matmul.
- **MTP on GGUF:**
  - Enabled native MTP modes (e.g. `"auto"`) are currently overridden to `"3"` (`M = 4`) in `nodes.py` so K-quant models stay on the single-pass `BM = 4` path. Setting `mtp = False` remains disabled.
