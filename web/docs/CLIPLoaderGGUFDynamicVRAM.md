# CLIPLoader (Dynamic VRAM)

Loads one text encoder through ComfyUI's DynamicVRAM path.

Use this node when DynamicVRAM is enabled and the text encoder benefits from demand loading. It accepts GGUF and regular text-encoder files.

## Vision projector (mmproj)

- **mmproj_name**: Optional. **Auto** (default) matches a `mmproj-*.gguf` sidecar
  next to the selected encoder by file name. Pick a listed file to load that
  exact projector, or **Off** to skip vision projectors entirely.

Only vision-language encoders (Qwen2-VL, Qwen3-VL, Qwen3.5) load a projector.
Other encoder families (llama, Qwen3, Gemma3, Gemma4, T5) ignore this setting.

## Outputs

- **CLIP**: The loaded text encoder.
- **model_name**: The selected file name, as a `STRING`.
- **mmproj_name**: The vision projector that was loaded, as a `STRING`.
  Empty when none was used.
