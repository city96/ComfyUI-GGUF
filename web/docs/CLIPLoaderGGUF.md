# CLIP Loader (GGUF)

Loads one text encoder from a GGUF model file and returns a ComfyUI `CLIP`.

## Parameters

- **clip_name**: A GGUF text encoder from `models/clip` or
  `models/text_encoders`. Regular compatible checkpoint files are also listed.
- **type**: Select the model family expected by the workflow, such as
  `stable_diffusion`, `sd3`, or `krea2`.

## Vision projector (mmproj)

Multimodal GGUF text encoders such as Qwen3-VL and Qwen3.5 load their vision
tower from a separate `mmproj-*.gguf` file.

- **mmproj_name**: Optional. **Auto** (default) matches a sidecar next to the
  selected encoder by file name. Pick a listed file to load that exact
  projector, or **Off** to skip the vision projector entirely.

Only vision-language encoders (Qwen2-VL, Qwen3-VL, Qwen3.5) load a projector.
Other encoder families (llama, Qwen3, Gemma3, Gemma4, T5) ignore this setting.

When **Auto** finds more than one match, the loader logs the ambiguity and uses
the first one; choose a file explicitly to remove the guesswork. The log always
names the projector that was used.

**Exception:** For hyphenated Qwen3-VL encoders (e.g. `Qwen3-VL-...`) with no
direct filename match, Auto falls back to matching unhyphenated `Qwen3VL-...`
projector names. If multiple alias matches exist, Auto raises an error instead
of picking one — select a projector explicitly in that case.

## Outputs

- **CLIP**: The loaded text encoder.
- **model_name**: The selected file name, as a `STRING`.
- **mmproj_name**: The vision projector that was loaded, as a `STRING`. Empty when none was used.

## Usage

Connect **CLIP** to `CLIP Text Encode` nodes. The selected **type** must match
the diffusion model; for example, Krea 2 workflows require the `krea2` type.

GGUF text encoders are loaded with the package's GGML operations and may use
less VRAM than full-precision checkpoints.
