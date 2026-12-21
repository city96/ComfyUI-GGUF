# TripleCLIPLoader (Dynamic VRAM)

Loads three text encoders through ComfyUI's DynamicVRAM path.

Use this node when DynamicVRAM is enabled and your workflow requires three CLIP/text-encoder inputs.

## Vision projector (mmproj)

- **mmproj_name**: Optional. **Auto** (default) matches a `mmproj-*.gguf` sidecar
  next to each selected encoder by file name. Pick a listed file to load that
  exact projector, or **Off** to skip vision projectors entirely.

Only vision-language encoders (Qwen2-VL, Qwen3-VL, Qwen3.5) load a projector.
Other encoder families (llama, Qwen3, Gemma3, Gemma4, T5) ignore this setting.

## Outputs

- **CLIP**: The combined text encoders.
- **model_name**: All three selected file names, comma-separated, as a `STRING`.
- **mmproj_name**: The vision projector(s) that were loaded, as a `STRING`.
  When multiple encoders load projectors, their names are joined with `, `.
  Empty when none was used.
