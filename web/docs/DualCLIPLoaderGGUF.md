# Dual CLIP Loader (GGUF)

Loads two text encoder files and returns one combined ComfyUI `CLIP` object.

## Parameters

- **clip_name1**: First encoder file.
- **clip_name2**: Second encoder file.
- **type**: The model family required by the downstream diffusion model.

Files can be GGUF or compatible regular text-encoder checkpoints. Select the
same pair and model type normally used by the equivalent built-in Dual CLIP
loader.

## Vision projector (mmproj)

Multimodal GGUF text encoders such as Qwen3-VL and Qwen3.5 load their vision
tower from a separate `mmproj-*.gguf` file.

- **mmproj_name**: Optional. **Auto** (default) matches a sidecar next to each
  selected encoder by file name. Pick a listed file to load that exact
  projector for every encoder, or **Off** to skip vision projectors entirely.

Only vision-language encoders (Qwen2-VL, Qwen3-VL, Qwen3.5) load a projector.
Other encoder families (llama, Qwen3, Gemma3, Gemma4, T5) ignore this setting.

When **Auto** finds more than one match for an encoder, the loader logs the
ambiguity and uses the first one; choose a file explicitly to remove the
guesswork.

**Exception:** For hyphenated Qwen3-VL encoders (e.g. `Qwen3-VL-...`) with no
direct filename match, Auto falls back to matching unhyphenated `Qwen3VL-...`
projector names. If multiple alias matches exist, Auto raises an error instead
of picking one — select a projector explicitly in that case.

## Outputs

- **CLIP**: The combined text encoders.
- **model_name**: Both selected file names, comma-separated, as a `STRING`.
- **mmproj_name**: The vision projector(s) that were loaded, as a `STRING`.
  When both encoders load projectors, their names are joined with `, `.
  Empty when none was used.

## Usage

Connect the output to the workflow's text-encoding nodes. Both encoders must
match the selected model family.
