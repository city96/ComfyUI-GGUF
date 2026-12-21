"""Convert a checkpoint with custom connector weights (e.g. Pruna p-h3-image Qwen3-VL-4B
+ `text_connector.*`) to GGUF using llama.cpp, optionally quantize it with llama-quantize,
and automatically re-inject the connector tensors (which llama.cpp ignores during conversion).

Supports BOTH:
  - A full HuggingFace directory (`--model-dir`)
  - A single `.safetensors` file (`--model-file` + `--config-dir` containing `config.json` & tokenizer JSONs)

Works with any stock llama.cpp checkout without patching llama.cpp.

Example 1 (single BF16 .safetensors file -> Q4_K_M GGUF + text_connector):
    python tools/convert_ph3_gguf.py --model-file "F:\\models\\p-h3-image_text_encoder_bf16.safetensors" --config-dir "F:\\models\\Qwen3-VL-4B-Instruct-config" --llama-cpp "F:\\AI\\ComfyUI\\custom_nodes\\ComfyUI-GGUF\\llama.cpp" --quant Q4_K_M --output "F:\\AI\\comfy-models\\models\\text_encoders\\p-h3-image-Qwen3VL-4B-Q4_K_M.gguf"

Example 2 (HF directory -> Q4_K_M GGUF + text_connector):
    python tools/convert_ph3_gguf.py --model-dir "F:\\models\\p-h3-image-te-hf" --llama-cpp "F:\\AI\\ComfyUI\\custom_nodes\\ComfyUI-GGUF\\llama.cpp" --quant Q4_K_M --output "F:\\AI\\comfy-models\\models\\text_encoders\\p-h3-image-Qwen3VL-4B-Q4_K_M.gguf"
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile

from safetensors import safe_open
from safetensors.torch import save_file

_TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from inject_connector_gguf import inject_connector  # noqa: E402


def _extract_connector(shards: list[str], prefix: str, out_sft: str) -> str:
    """Extract all tensors matching `prefix` from safetensors file(s)."""
    if not shards:
        raise FileNotFoundError("No .safetensors files provided")
    extracted = {}
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith(prefix):
                    extracted[k] = f.get_tensor(k)
    if not extracted:
        raise ValueError(f"No tensors matching prefix {prefix!r} found in {shards}")
    save_file(extracted, out_sft)
    print(f"Extracted {len(extracted)} connector tensors -> {out_sft}")
    return out_sft


def _stage_single_file_hf_dir(model_file: str, config_dir: str, stage_dir: str) -> str:
    """Assemble a temporary HF directory from a single .safetensors + config/tokenizer JSONs."""
    os.makedirs(stage_dir, exist_ok=True)
    for fname in os.listdir(config_dir):
        if fname.endswith(".index.json"):
            continue
        if fname.endswith((".json", ".txt", ".model")):
            shutil.copy2(os.path.join(config_dir, fname), os.path.join(stage_dir, fname))
    dst_sft = os.path.join(stage_dir, "model.safetensors")
    try:
        os.link(model_file, dst_sft)
    except OSError:
        shutil.copy2(model_file, dst_sft)
    return stage_dir


def _run_llama_converter(llama_cpp_dir: str, converter_path: str, strip_prefix: str, extra_args: list[str]):
    """Run stock llama.cpp convert_hf_to_gguf.py while filtering out `strip_prefix` tensors in-memory."""
    wrapper = (
        "import sys; "
        "llama_dir, prefix, conv = sys.argv[1], sys.argv[2], sys.argv[3]; "
        "sys.path.insert(0, llama_dir); "
        "sys.argv = [conv] + sys.argv[4:]; "
        "from conversion.base import ModelBase; "
        "_orig = ModelBase.filter_tensors.__func__; "
        "ModelBase.filter_tensors = classmethod(lambda cls, item: None if item[0].startswith(prefix) else _orig(cls, item)); "
        "import convert_hf_to_gguf; convert_hf_to_gguf.main()"
    )
    cmd = [sys.executable, "-c", wrapper, llama_cpp_dir, strip_prefix, converter_path] + extra_args
    print("Running convert_hf_to_gguf.py:", " ".join(extra_args))
    subprocess.run(cmd, check=True)


def _find_llama_quantize(llama_cpp_dir: str, explicit_bin: str | None) -> str:
    if explicit_bin:
        return explicit_bin
    candidates = [
        os.path.join(llama_cpp_dir, "build", "bin", "Release", "llama-quantize.exe"),
        os.path.join(llama_cpp_dir, "build", "bin", "llama-quantize.exe"),
        os.path.join(llama_cpp_dir, "build", "bin", "llama-quantize"),
        os.path.join(llama_cpp_dir, "llama-quantize.exe"),
        os.path.join(llama_cpp_dir, "llama-quantize"),
        shutil.which("llama-quantize") or "",
    ]
    for c in candidates:
        if c and os.path.isfile(c):
            return c
    raise FileNotFoundError(
        "Could not find llama-quantize binary. Pass --quantize-bin <path> or build llama.cpp first."
    )


def main():
    parser = argparse.ArgumentParser(description="Convert HF model or single .safetensors + connector weights via llama.cpp to quantized GGUF.")
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--model-dir", help="HF model directory containing config.json & *.safetensors")
    src_group.add_argument("--model-file", help="Single .safetensors checkpoint file (requires --config-dir)")
    parser.add_argument("--config-dir", default=None,
                        help="Directory containing HF config.json & tokenizer files (required when using --model-file)")
    parser.add_argument("--llama-cpp", required=True, help="Path to llama.cpp repository")
    parser.add_argument("--output", required=True, help="Final output .gguf path")
    parser.add_argument("--outtype", default="bf16", choices=["f32", "f16", "bf16", "q8_0"],
                        help="Intermediate convert_hf_to_gguf outtype (default: bf16)")
    parser.add_argument("--quant", default=None,
                        help="Optional llama-quantize type (e.g. Q4_K_M, Q5_K_M, Q6_K, Q8_0)")
    parser.add_argument("--quantize-bin", default=None, help="Explicit path to llama-quantize executable")
    parser.add_argument("--connector-source", default=None,
                        help="Optional separate .safetensors containing connector tensors (defaults to scanning input model)")
    parser.add_argument("--prefix", default="text_connector.", help="Connector tensor prefix (default: text_connector.)")
    parser.add_argument("--proj-dtype", choices=["f16", "f32"], default="f16",
                        help="Dtype for 2D+ connector weights (default: f16)")
    parser.add_argument("--mmproj-output", default=None,
                        help="Optional path to also export mmproj GGUF")
    args = parser.parse_args()

    if args.model_file and not args.config_dir:
        parser.error("--config-dir is required when using --model-file")

    converter = os.path.join(args.llama_cpp, "convert_hf_to_gguf.py")
    if not os.path.isfile(converter):
        raise FileNotFoundError(f"convert_hf_to_gguf.py not found in {args.llama_cpp}")
    qbin = _find_llama_quantize(args.llama_cpp, args.quantize_bin) if args.quant else None

    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir, prefix=".gguf_ph3_") as tmp:
        if args.model_file:
            hf_dir = _stage_single_file_hf_dir(args.model_file, args.config_dir, os.path.join(tmp, "hf_staged"))
            shards = [args.model_file]
        else:
            hf_dir = args.model_dir
            shards = sorted(glob.glob(os.path.join(args.model_dir, "*.safetensors")))

        connector_sft = args.connector_source or _extract_connector(
            shards, args.prefix, os.path.join(tmp, "connector.safetensors")
        )

        # 1. Convert HF text model -> intermediate GGUF via stock llama.cpp (filtering custom prefix in-memory)
        raw_gguf = os.path.join(tmp, f"base_{args.outtype}.gguf")
        _run_llama_converter(args.llama_cpp, converter, args.prefix, [hf_dir, "--outtype", args.outtype, "--outfile", raw_gguf])

        # 2. Optional llama-quantize step
        base_for_inject = raw_gguf
        if args.quant:
            quant_gguf = os.path.join(tmp, f"base_{args.quant}.gguf")
            qcmd = [qbin, raw_gguf, quant_gguf, args.quant]
            print("Running:", " ".join(qcmd))
            subprocess.run(qcmd, check=True)
            base_for_inject = quant_gguf

        # 3. Re-inject connector tensors verbatim into the final GGUF
        inject_connector(
            base_gguf=base_for_inject,
            source_safetensors=connector_sft,
            output_gguf=args.output,
            prefix=args.prefix,
            proj_dtype=args.proj_dtype,
        )

        # 4. Optional mmproj export
        if args.mmproj_output:
            _run_llama_converter(args.llama_cpp, converter, args.prefix, [hf_dir, "--mmproj", "--outtype", "f16", "--outfile", args.mmproj_output])


if __name__ == "__main__":
    main()
