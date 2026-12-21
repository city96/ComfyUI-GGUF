# Quadruple CLIP Loader (GGUF)

Loads four text encoder files and returns one combined ComfyUI `CLIP` object.

## Parameters

- **clip_name1**
- **clip_name2**
- **clip_name3**
- **clip_name4**

Each input accepts a GGUF text encoder or a compatible regular checkpoint.
The default model type is `stable_diffusion`.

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
- **model_name**: All four selected file names, comma-separated, as a `STRING`.
- **mmproj_name**: The vision projector(s) that were loaded, as a `STRING`.
  When multiple encoders load projectors, their names are joined with `, `.
  Empty when none was used.

## Usage

Use this node only for workflows whose model family requires four text
encoders. Connect **CLIP** to the workflow's normal text-encoding node.
