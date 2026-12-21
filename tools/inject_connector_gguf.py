"""Surgically inject connector/adapter tensors (e.g. Pruna p-h3-image `text_connector.*`)
from a `.safetensors` file into an existing quantized `.gguf` file without re-quantizing.

Example:
    python tools/inject_connector_gguf.py --base "F:\\AI\\comfy-models\\models\\text_encoders\\Qwen3VL-4B-Instruct-Q4_K_M.gguf" --source "F:\\AI\\comfy-models\\models\\text_encoders\\p-h3-image_text_encoder_int8_convrot.safetensors" --output "F:\\AI\\comfy-models\\models\\text_encoders\\p-h3-image-Qwen3VL-4B-Q4_K_M.gguf"
"""
import argparse
import os
import struct

import gguf
import numpy as np
import torch
from safetensors import safe_open
from tqdm import tqdm


class _FastGGUFReader(gguf.GGUFReader):
    """Standalone fast GGUFReader that skips eager numpy slicing of large metadata arrays."""
    LAZY_ARRAY_THRESHOLD = 64

    def __init__(self, path, mode="r"):
        self._lazy_arrays = {}
        self._pending_lazy = None
        self._mv = None
        super().__init__(path, mode=mode)

    def _push_field(self, field, skip_sum=False):
        if self._pending_lazy is not None:
            self._lazy_arrays[field.name] = self._pending_lazy
            self._pending_lazy = None
        return super()._push_field(field, skip_sum=skip_sum)

    def _get_field_parts(self, orig_offs, raw_type):
        if raw_type != gguf.GGUFValueType.ARRAY:
            return super()._get_field_parts(orig_offs, raw_type)
        offs = orig_offs
        raw_itype = self._get(offs, np.uint32)
        offs += int(raw_itype.nbytes)
        alen = self._get(offs, np.uint64)
        offs += int(alen.nbytes)
        count = int(alen[0])
        itype = gguf.GGUFValueType(int(raw_itype[0]))
        if count <= self.LAZY_ARRAY_THRESHOLD or itype == gguf.GGUFValueType.ARRAY:
            return super()._get_field_parts(orig_offs, raw_type)
        data_start = offs
        if itype == gguf.GGUFValueType.STRING:
            if self._mv is None:
                self._mv = memoryview(self.data)
            mv = self._mv
            fmt = ("<" if self.endianess == gguf.GGUFEndian.LITTLE else ">") + "Q"
            unpack_q = struct.Struct(fmt).unpack_from
            pos = data_start
            for _ in range(count):
                pos += 8 + unpack_q(mv, pos)[0]
            self._pending_lazy = (data_start, count, itype)
            return pos - orig_offs, [raw_itype, alen], [], [gguf.GGUFValueType.ARRAY, itype]
        nptype = self.gguf_scalar_to_np.get(itype)
        if nptype is not None:
            pos = data_start + count * np.dtype(nptype).itemsize
            self._pending_lazy = (data_start, count, itype)
            return pos - orig_offs, [raw_itype, alen], [], [gguf.GGUFValueType.ARRAY, itype]
        return super()._get_field_parts(orig_offs, raw_type)

    def get_lazy_list(self, field_name):
        info = self._lazy_arrays.get(field_name)
        if info is None:
            return None
        data_start, count, itype = info
        if itype == gguf.GGUFValueType.STRING:
            if self._mv is None:
                self._mv = memoryview(self.data)
            mv = self._mv
            fmt = ("<" if self.endianess == gguf.GGUFEndian.LITTLE else ">") + "Q"
            unpack_q = struct.Struct(fmt).unpack_from
            out = []
            pos = data_start
            for _ in range(count):
                slen = unpack_q(mv, pos)[0]
                pos += 8
                out.append(bytes(mv[pos:pos + slen]).decode("utf-8"))
                pos += slen
            return out
        nptype = self.gguf_scalar_to_np.get(itype)
        if nptype is not None:
            return self._get(data_start, nptype, count).tolist()
        return None


_SKIP_META_PREFIXES = ("GGUF.",)


def _copy_metadata(reader: _FastGGUFReader, writer: gguf.GGUFWriter):
    for key, field in reader.fields.items():
        if key.startswith(_SKIP_META_PREFIXES) or key == "general.architecture":
            continue
        if not field.types:
            continue
        main_type = field.types[0]
        if main_type == gguf.GGUFValueType.ARRAY:
            sub_type = field.types[-1]
            val = reader.get_lazy_list(key) if key in reader._lazy_arrays else field.contents()
            writer.add_key_value(key, val, main_type, sub_type=sub_type)
        else:
            writer.add_key_value(key, field.contents(), main_type)


def inject_connector(
    base_gguf: str,
    source_safetensors: str,
    output_gguf: str,
    prefix: str = "text_connector.",
    proj_dtype: str = "f16",
):
    reader = _FastGGUFReader(base_gguf)
    arch_field = reader.get_field("general.architecture")
    arch = arch_field.contents() if arch_field is not None else None
    if not arch:
        raise ValueError(f"Missing general.architecture in {base_gguf}")

    # Load connector tensors from safetensors
    injected = {}
    with safe_open(source_safetensors, framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith(prefix):
                t = f.get_tensor(k)
                if t.ndim >= 2 and proj_dtype == "f16":
                    arr = t.to(torch.float16).contiguous().numpy()
                    qtype = gguf.GGMLQuantizationType.F16
                else:
                    arr = t.to(torch.float32).contiguous().numpy()
                    qtype = gguf.GGMLQuantizationType.F32
                injected[k] = (arr, qtype)

    if not injected:
        raise ValueError(f"No tensors matching prefix {prefix!r} found in {source_safetensors}")

    print(f"Base GGUF: {base_gguf} (arch={arch}, {len(reader.tensors)} tensors)")
    print(f"Injecting {len(injected)} tensors with prefix {prefix!r}:")
    for k, (arr, qtype) in injected.items():
        print(f"  + {k}: shape={arr.shape}, dtype={qtype.name} ({arr.nbytes / 1e6:.2f} MB)")

    writer = gguf.GGUFWriter(path=None, arch=arch)
    _copy_metadata(reader, writer)

    # Add existing GGUF tensors verbatim (no re-quantization)
    existing_names = set()
    for tensor in tqdm(reader.tensors, desc="Registering base tensors"):
        if tensor.name in injected:
            continue
        tdata = tensor.data
        while tdata.ndim > 1 and tdata.shape[0] == 1:
            tdata = tdata.squeeze(0)
        writer.add_tensor(
            tensor.name,
            tdata,
            raw_dtype=tensor.tensor_type,
        )
        existing_names.add(tensor.name)

    # Add injected connector tensors
    for name, (arr, qtype) in injected.items():
        writer.add_tensor(name, arr, raw_dtype=qtype)

    os.makedirs(os.path.dirname(os.path.abspath(output_gguf)), exist_ok=True)
    print(f"Writing {output_gguf} ...")
    writer.write_header_to_file(path=output_gguf)
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=True)
    writer.close()
    print(f"Done! Saved: {output_gguf} ({os.path.getsize(output_gguf) / 1e9:.2f} GB)")


def main():
    parser = argparse.ArgumentParser(description="Surgically inject connector tensors into an existing GGUF.")
    parser.add_argument("--base", required=True, help="Path to existing base .gguf file")
    parser.add_argument("--source", required=True, help="Path to .safetensors containing connector tensors")
    parser.add_argument("--output", required=True, help="Output .gguf path")
    parser.add_argument("--prefix", default="text_connector.", help="Tensor key prefix to inject (default: text_connector.)")
    parser.add_argument("--proj-dtype", choices=["f16", "f32"], default="f16",
                        help="Dtype for 2D+ injected weights (1D tensors stay f32; default: f16)")
    args = parser.parse_args()
    inject_connector(args.base, args.source, args.output, prefix=args.prefix, proj_dtype=args.proj_dtype)


if __name__ == "__main__":
    main()
