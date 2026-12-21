"""Losslessly strip unused trailing transformer blocks and/or lm_head (`output.weight`)
from an existing quantized `.gguf` text encoder without re-quantizing.

Example (MiniMax H3 uses only the first 50 of 64 layers of Qwen3-VL-32B):
    python tools/strip_gguf_layers.py --input "F:\\AI\\comfy-models\\models\\text_encoders\\Qwen3-VL-32B-Instruct-Q4_K_M.gguf" --output "F:\\AI\\comfy-models\\models\\text_encoders\\Qwen3-VL-32B-MiniMaxH3-50L-Q4_K_M.gguf" --max-layers 50
"""
import argparse
import os
import sys

import gguf
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inject_connector_gguf import _FastGGUFReader, _SKIP_META_PREFIXES


def _copy_metadata(reader: _FastGGUFReader, writer: gguf.GGUFWriter, overrides: dict):
    for key, field in reader.fields.items():
        if key.startswith(_SKIP_META_PREFIXES) or key == "general.architecture":
            continue
        if not field.types:
            continue
        main_type = field.types[0]
        if key in overrides:
            writer.add_key_value(key, overrides[key], main_type)
        elif main_type == gguf.GGUFValueType.ARRAY:
            sub_type = field.types[-1]
            val = reader.get_lazy_list(key) if key in reader._lazy_arrays else field.contents()
            writer.add_key_value(key, val, main_type, sub_type=sub_type)
        else:
            writer.add_key_value(key, field.contents(), main_type)


def _block_index(tensor_name: str):
    if tensor_name.startswith("blk."):
        parts = tensor_name.split(".", 2)
        if len(parts) >= 2 and parts[1].isdigit():
            return int(parts[1])
    return None


def strip_gguf_layers(
    input_gguf: str,
    output_gguf: str,
    max_layers: int = None,
    keep_lm_head: bool = False,
):
    reader = _FastGGUFReader(input_gguf)
    arch_field = reader.get_field("general.architecture")
    arch = arch_field.contents() if arch_field is not None else None
    if not arch:
        raise ValueError(f"Missing general.architecture in {input_gguf}")

    block_count_key = f"{arch}.block_count"
    orig_blocks_field = reader.get_field(block_count_key)
    orig_blocks = int(orig_blocks_field.contents()) if orig_blocks_field is not None else None

    overrides = {}
    if max_layers is not None:
        if max_layers <= 0:
            raise ValueError(f"--max-layers must be positive, got {max_layers}")
        if orig_blocks is not None and max_layers < orig_blocks:
            overrides[block_count_key] = max_layers

    writer = gguf.GGUFWriter(path=None, arch=arch)
    _copy_metadata(reader, writer, overrides)

    kept_count = 0
    dropped_blocks = set()
    dropped_extra = []
    total_bytes = 0
    kept_bytes = 0

    for tensor in tqdm(reader.tensors, desc="Registering kept tensors"):
        total_bytes += tensor.data.nbytes
        if not keep_lm_head and tensor.name == "output.weight":
            dropped_extra.append(tensor.name)
            continue
        blk = _block_index(tensor.name)
        if max_layers is not None and blk is not None and blk >= max_layers:
            dropped_blocks.add(blk)
            continue

        tdata = tensor.data
        while tdata.ndim > 1 and tdata.shape[0] == 1:
            tdata = tdata.squeeze(0)
        writer.add_tensor(tensor.name, tdata, raw_dtype=tensor.tensor_type)
        kept_count += 1
        kept_bytes += tensor.data.nbytes

    print(
        f"Input: {input_gguf} (arch={arch}, layers={orig_blocks}, {len(reader.tensors)} tensors, {total_bytes / 1e9:.2f} GB)"
    )
    print(
        f"Keeping {kept_count} tensors ({kept_bytes / 1e9:.2f} GB); "
        f"dropped {len(dropped_blocks)} blocks"
        + (f" ({min(dropped_blocks)}..{max(dropped_blocks)})" if dropped_blocks else "")
        + (f" + {', '.join(dropped_extra)}" if dropped_extra else "")
        + f" (saving {(total_bytes - kept_bytes) / 1e9:.2f} GB)"
    )

    os.makedirs(os.path.dirname(os.path.abspath(output_gguf)), exist_ok=True)
    print(f"Writing {output_gguf} ...")
    writer.write_header_to_file(path=output_gguf)
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=True)
    writer.close()
    print(f"Done! Saved: {output_gguf} ({os.path.getsize(output_gguf) / 1e9:.2f} GB)")


def main():
    parser = argparse.ArgumentParser(
        description="Losslessly strip unused trailing blocks and lm_head from an existing GGUF text encoder."
    )
    parser.add_argument("--input", required=True, help="Path to existing .gguf file")
    parser.add_argument("--output", required=True, help="Path to output stripped .gguf file")
    parser.add_argument(
        "--max-layers",
        type=int,
        default=None,
        help="Keep only blocks 0..N-1 (e.g. 50 for MiniMax H3 Qwen3-VL-32B)",
    )
    parser.add_argument(
        "--keep-lm-head",
        action="store_true",
        help="Keep output.weight (lm_head); by default it is stripped to save space on text encoders",
    )
    args = parser.parse_args()
    strip_gguf_layers(args.input, args.output, max_layers=args.max_layers, keep_lm_head=args.keep_lm_head)


if __name__ == "__main__":
    main()
