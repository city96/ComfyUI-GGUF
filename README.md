# ComfyUI-GGUF
GGUF Quantization support for native ComfyUI models

This is currently very much WIP. These custom nodes provide support for model files stored in the GGUF format popularized by [llama.cpp](https://github.com/ggerganov/llama.cpp).

While quantization wasn't feasible for regular UNET models (conv2d), transformer/DiT models such as flux seem less affected by quantization. This allows running it in much lower bits per weight variable bitrate quants on low-end GPUs. For further VRAM savings, a node to load a quantized version of the T5 text encoder is also included.

![Comfy_Flux1_dev_Q4_0_GGUF_1024](https://github.com/user-attachments/assets/70d16d97-c522-4ef4-9435-633f128644c8)

Note: The "Force/Set CLIP Device" is **NOT** part of this node pack. Do not install it if you only have one GPU. Do not set it to cuda:0 then complain about OOM errors if you do not undestand what it is for. There is not need to copy the workflow above, just use your own workflow and replace the stock "Load Diffusion Model" with the "Unet Loader (GGUF)" node.

## Installation

> [!IMPORTANT]  
> Make sure your ComfyUI is on a recent-enough version to support custom ops when loading the UNET-only.

To install the custom node normally, git clone this repository into your custom nodes folder (`ComfyUI/custom_nodes`) and install the only dependency for inference (`pip install --upgrade gguf`)

```
git clone https://github.com/city96/ComfyUI-GGUF
```

To install the custom node on a standalone ComfyUI release, open a CMD inside the "ComfyUI_windows_portable" folder (where your `run_nvidia_gpu.bat` file is) and use the following commands:

```
git clone https://github.com/city96/ComfyUI-GGUF ComfyUI/custom_nodes/ComfyUI-GGUF
.\python_embeded\python.exe -s -m pip install -r .\ComfyUI\custom_nodes\ComfyUI-GGUF\requirements.txt
```

On MacOS sequoia, torch 2.4.1 seems to be required, as 2.6.X nightly versions cause a "M1 buffer is not large enough" error. See [this issue](https://github.com/city96/ComfyUI-GGUF/issues/107) for more information/workarounds.

## Usage

Simply use the GGUF Unet loader found under the `bootleg` category. Place the .gguf model files in your `ComfyUI/models/unet` folder.

LoRA loading is experimental but it should work with just the built-in LoRA loader node(s).

Pre-quantized models:

- [flux1-dev GGUF](https://huggingface.co/city96/FLUX.1-dev-gguf)
- [flux1-schnell GGUF](https://huggingface.co/city96/FLUX.1-schnell-gguf)
- [stable-diffusion-3.5-large GGUF](https://huggingface.co/city96/stable-diffusion-3.5-large-gguf)
- [stable-diffusion-3.5-large-turbo GGUF](https://huggingface.co/city96/stable-diffusion-3.5-large-turbo-gguf)

Initial support for quantizing T5 has also been added recently, these can be used using the various `*CLIPLoader (gguf)` nodes which can be used inplace of the regular ones. For the CLIP model, use whatever model you were using before for CLIP. The loader can handle both types of files - `gguf` and regular `safetensors`/`bin`.

- [t5_v1.1-xxl GGUF](https://huggingface.co/city96/t5-v1_1-xxl-encoder-gguf)

See the instructions in the [tools](https://github.com/city96/ComfyUI-GGUF/tree/main/tools) folder for how to create your own quants.

## Supported Text Encoders (GGUF)

`CLIPLoader (GGUF)` includes an optional `mmproj` selector (`auto` by default, `none` to skip vision weights for text-to-image, or an explicit `.gguf` file).

> [!NOTE]
> `Text Generate` / `TextGenerateV2` nodes are intentionally disabled on GGUF CLIP loaders (use native `.safetensors` models for multi-token text generation).

| Text Encoder | GGUF `arch` | ComfyUI Models | `mmproj` / Vision Status |
|---|---|---|---|
| **T5 / UMT5** (Base / XL / XXL) | `t5`, `t5encoder` | SD3, Flux 1, Wan 2.1/2.2, Mochi, CogVideoX, LTXV, PixArt, Cosmos, HiDream, Chroma, Stable Audio | Text-only (no `mmproj` needed) |
| **Llama 3 8B** | `llama` | HunyuanVideo, HiDream | Text-only |
| **Mistral 3** (Small 24B, Ministral 3 3B) | `llama`, `mistral3` | Flux 2 | Text-only |
| **Qwen 2.5** (3B, 7B) | `qwen2` | OmniGen 2 (t2i), Qwen-Image (t2i), HunyuanImage | Text-only |
| **Qwen 2.5-VL** (3B, 7B) | `qwen2vl` | Qwen-Image-Edit, OmniGen 2 (edit) | **Supported** — requires matching `mmproj` GGUF for image edit |
| **Qwen 3** (0.6B, 2B, 4B, 8B) | `qwen3` | Z-Image, ACE 1.5, Anima, Flux 2 | Text-only |
| **Qwen 3-VL** (2B, 4B, 8B, 32B) | `qwen3vl` | Krea 2, Flux 3, Fibo 2, JoyImage, Ideogram 4, Boogu-Image, MiniMax H3 (`p-h3-image`) | **Verified** — requires `mmproj` for ComfyUI detection & image edit (`p-h3-image` also needs `text_connector.*`, see [tools/README.md](tools/README.md)) |
| **Qwen 3.5** (0.8B, 2B, 4B, 9B, 27B) | `qwen35` | MOSS-Image, PAN 2 | **Text-to-image verified**; `mmproj` for image edit implemented (*untested on real file*) |
| **Gemma 2 2B** | `gemma2` | Lumina 2, PixelDiT | Text-only |
| **Gemma 3** (4B, 12B) | `gemma3` | Newbie, LTX-2 | Text-only (`Gemma3_4B_Vision` `mmproj` not yet wired) |

**Not yet supported as GGUF:** Gemma 4, GPT-OSS 20B, T5-Gemma, ByT5 Small Glyph, Jina CLIP v2, WeVisOne, Ming-Image. Classic CLIP-L / CLIP-H / CLIP-G should remain `.safetensors` (can be paired with GGUF in `DualCLIPLoader (GGUF)`).
