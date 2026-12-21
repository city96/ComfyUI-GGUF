## Converting initial model

To convert your initial safetensors/ckpt model to FP16/BF16 GGUF, run the following command:

```
python convert.py --src E:\models\unet\flux1-dev.safetensors
```
Make sure `gguf>=0.13.0` is installed for this step. Optionally, specify the output gguf file with the `--dst` arg.

> [!NOTE]  
> Do not use the diffusers UNET format for flux, it won't work, use the default/reference checkpoint key format. This is due to q/k/v being merged into one qkv key.
> You can convert it by loading it in ComfyUI and saving it using the built-in "ModelSave" node.

> [!WARNING] 
> For hunyuan video/wan 2.1, you will see a warning about 5D tensors. This means the script will save a **non functional** model to disk first, that you can quantize. I recommend saving these in a separate `raw` folder to avoid confusion.
> 
> After quantization, you will have to run `fix_5d_tensor.py` manually to add back the missing key that was saved by the conversion code.

## Quantizing using custom llama.cpp

Depending on your git settings, you may need to run the following script first in order to make sure the patch file is valid. It will convert Windows (CRLF) line endings to Unix (LF) ones.

```
python fix_lines_ending.py
```

Git clone llama.cpp into the current folder:

```
git clone https://github.com/ggerganov/llama.cpp
```

Check out the correct branch, then apply the custom patch needed to add image model support to the repo you just cloned.

```
cd llama.cpp
git checkout tags/b3962
git apply ..\lcpp.patch
```

Compile the llama-quantize binary. This example uses cmake, on linux you can just use make.

### Visual Studio 2019, Linux, etc...

```
mkdir build
cmake -B build
cmake --build build --config Debug -j10 --target llama-quantize
cd ..
```

### Visual Studio 2022

```
mkdir build
cmake -B build -DCMAKE_CXX_STANDARD=17 -DCMAKE_CXX_STANDARD_REQUIRED=ON -DCMAKE_CXX_FLAGS="-std=c++17"
```

Edit the `llama.cpp\common\log.cpp` file, inserts two lines after the existing first line:

```
#include "log.h"

#define _SILENCE_CXX23_CHRONO_DEPRECATION_WARNING
#include <chrono>
```

Then you can build the project:
```
cmake --build build --config Debug -j10 --target llama-quantize
cd ..
```

### Quantize your model


Now you can use the newly build binary to quantize your model to the desired format:
```
llama.cpp\build\bin\Debug\llama-quantize.exe E:\models\unet\flux1-dev-BF16.gguf E:\models\unet\flux1-dev-Q4_K_S.gguf Q4_K_S
```

You can extract the patch again with `git diff src\llama.cpp > lcpp.patch` if you wish to change something and contribute back.

> [!WARNING] 
> For hunyuan video/wan 2.1, you will have to run `fix_5d_tensor.py` after the quantization step is done.
>
> Example usage:  `fix_5d_tensors.py --src E:\models\video\raw\wan2.1-t2v-1.3b-Q8_0.gguf --dst E:\models\video\wan2.1-t2v-1.3b-Q8_0.gguf`
>
> By default, this also saves a `fix_5d_tensors_[arch].safetensors` file in the `ComfyUI-GGUF/tools` folder, it's recommended to delete this after all models have been converted.

> [!NOTE]
> Do not quantize SDXL / SD1 / other Conv2D heavy models. If you do, make sure to **extract the UNET model first**.
>This should be obvious, but also don't use the resulting llama-quantize binary with LLMs.

## Custom Connector / `p-h3-image` Text Encoder Tools

Some text encoders pair a stock LLM with extra custom connector weights (for example, Pruna's `p-h3-image` pairs frozen `Qwen3-VL-4B-Instruct` with `text_connector.*`, which stock `llama.cpp` ignores during conversion). Two scripts handle this:

### 1. Surgical injection (`inject_connector_gguf.py` — recommended when base LLM is stock)
Copies all quantized tensors verbatim from an existing `.gguf` and appends `text_connector.*` directly from a single `.safetensors` file (no BF16 download, no re-quantization, zero ComfyUI dependency):

```cmd
python tools/inject_connector_gguf.py --base Qwen3VL-4B-Instruct-Q4_K_M.gguf --source p-h3-image_text_encoder.safetensors --output p-h3-image-Qwen3VL-4B-Q4_K_M.gguf
```
*(Optional: `--proj-dtype f16|f32` defaults to `f16` for 2D+ weights; 1D vectors stay `f32`. `--prefix` defaults to `text_connector.`.)*

### 2. Full `llama.cpp` convert + quantize + inject (`convert_ph3_gguf.py`)
Works with stock `llama.cpp` (no patching needed) and supports **both** a single `.safetensors` file (paired with a `--config-dir` containing `config.json` & tokenizer JSONs from the base HF repo) **or** a full HF `--model-dir`.

First, download only the config & tokenizer JSONs (skips the multi-GB weights):
```cmd
hf download Qwen/Qwen3-VL-4B-Instruct --exclude "*.safetensors" --local-dir Qwen3-VL-4B-Instruct
```

**`Q8_0` (no `llama-quantize.exe` required — pure Python):**
```cmd
python tools/convert_ph3_gguf.py --model-file p-h3-image_text_encoder_bf16.safetensors --config-dir Qwen3-VL-4B-Instruct --llama-cpp path\to\llama.cpp --outtype q8_0 --output p-h3-image-Qwen3VL-4B-Q8_0.gguf
```

**`Q4_K_M` / `Q5_K_M` / `Q6_K` (requires `llama-quantize.exe`):**
Download a prebuilt `llama.cpp` Windows release (includes `llama-quantize.exe`) or compile `llama.cpp`, then pass `--quantize-bin`:
```cmd
python tools/convert_ph3_gguf.py --model-file p-h3-image_text_encoder_bf16.safetensors --config-dir Qwen3-VL-4B-Instruct --llama-cpp path\to\llama.cpp --quant Q4_K_M --quantize-bin path\to\llama-quantize.exe --output p-h3-image-Qwen3VL-4B-Q4_K_M.gguf
```

Or convert a full HuggingFace directory (replace `--model-file ... --config-dir ...` with `--model-dir path\to\hf_dir`):
```cmd
python tools/convert_ph3_gguf.py --model-dir path\to\hf_dir --llama-cpp path\to\llama.cpp --outtype q8_0 --output p-h3-image-Qwen3VL-4B-Q8_0.gguf
```
*(Pass `--mmproj-output mmproj-F16.gguf` to also export the vision `mmproj` GGUF in the same run.)*

## Stripping Unused Layers / `lm_head` (`strip_gguf_layers.py`)

Some text encoders only read an intermediate layer (for example, MiniMax H3 uses only the first 50 of 64 layers of `Qwen3-VL-32B`) and never use `output.weight` (`lm_head`). `strip_gguf_layers.py` losslessly removes trailing `blk.N.*` layers and `output.weight` from any existing quantized GGUF without re-quantizing (e.g. shrinking `Qwen3-VL-32B-Instruct-Q4_K_M.gguf` from ~19.8 GB to ~14.9 GB):

```cmd
python tools/strip_gguf_layers.py --input Qwen3-VL-32B-Instruct-Q4_K_M.gguf --output Qwen3-VL-32B-MiniMaxH3-50L-Q4_K_M.gguf --max-layers 50
```
*(Optional: omit `--max-layers` to strip only `output.weight`, or pass `--keep-lm-head` to keep `output.weight`.)*

## Benchmarking Text Encoders (`benchmark_te.py`)

Compares GGUF (`Legacy` + `Dynamic VRAM`) and/or native `.safetensors` text encoders in isolated subprocesses, reporting load time, cold/warm encode speed, and both **input embedding** and **final conditioning** accuracy (`MaxDiff / Cosine Sim`):

```cmd
python tools/benchmark_te.py --model Qwen3-4B-UD-Q4_K_XL.gguf qwen_3_4b_int8.safetensors --clip-type lumina2
```

With an explicit `mmproj` (pass `--only-dynamic` to skip legacy, `--compare-triton` to compare Triton vs PyTorch dequant, or `--no-triton` to disable Triton):
```cmd
python tools/benchmark_te.py --model Qwen3-VL-32B-instruct-pruned-Q4_K_M.gguf --clip-type minimax --mmproj mmproj\mmproj-qwen3vl-32b-instruct-BF16.gguf --only-dynamic --compare-triton
```
