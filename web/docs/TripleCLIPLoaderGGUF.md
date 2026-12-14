# Triple CLIP Loader (GGUF)

Loads three text encoder files and returns one combined ComfyUI `CLIP` object.

## Parameters

- **clip_name1**
- **clip_name2**
- **clip_name3**

Each input accepts a GGUF text encoder or a compatible regular checkpoint.
This node uses the `sd3` model type by default.

## Vision projector (mmproj)

Multimodal GGUF text encoders such as Qwen3-VL and Qwen3.5 load their vision
tower from a separate `mmproj-*.gguf` file.

- **mmproj_name**: Optional. **Auto** (default) matches a sidecar next to each
  selected encoder by file name. Pick a listed file to load that exact
  projector for every encoder, or **Off** to skip vision projectors entirely.

When **Auto** finds more than one match for an encoder, the loader logs the
ambiguity and uses the first one; choose a file explicitly to remove the
guesswork.

## Outputs

- **CLIP**: The combined text encoders.
- **model_name**: All three selected file names, comma-separated, as a `STRING`.
- **mmproj_name**: The vision projector that was loaded, as a `STRING`. Empty when none was used.

## Usage

Use this node where an SD3-style workflow requires three text encoders. Connect
the resulting **CLIP** output to the normal text-encoding node.
