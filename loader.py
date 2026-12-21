# (c) City96 || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
import warnings
import logging
import struct
import threading
import torch
import gguf
import numpy as np
import re
import os

from .ops import GGMLTensor
from .dequant import is_quantized, dequantize_tensor

try:
    import comfy.memory_management
    _TENSOR_FILE_SLICE_CLS = getattr(comfy.memory_management, "TensorFileSlice", None)
except Exception:
    _TENSOR_FILE_SLICE_CLS = None


class FastGGUFReader(gguf.GGUFReader):
    """GGUFReader that skips parsing large metadata arrays (e.g. 150k+ tokenizer entries)
    unless explicitly requested via get_lazy_list()."""
    LAZY_ARRAY_THRESHOLD = 64

    def __init__(self, path, mode='r'):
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

    def get_lazy_list(self, field_name, field_type):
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
            return tuple(out)
        nptype = self.gguf_scalar_to_np.get(itype)
        if nptype is not None:
            arr = self._get(data_start, nptype, count)
            return tuple(field_type(v) for v in arr.tolist())
        return None

IMG_ARCH_LIST = {"flux", "sd1", "sdxl", "sd3", "aura", "hidream", "cosmos", "ltxv", "hyvid", "wan", "lumina2", "qwen_image"}
TXT_ARCH_LIST = {"t5", "t5encoder", "llama", "mistral3", "qwen2", "qwen2vl", "qwen3", "qwen3vl", "qwen35", "gemma2", "gemma3"}
VIS_TYPE_LIST = {"clip-vision", "mmproj"}

def get_orig_shape(reader, tensor_name):
    field_key = f"comfy.gguf.orig_shape.{tensor_name}"
    field = reader.get_field(field_key)
    if field is None:
        return None
    # Has original shape metadata, so we try to decode it.
    if len(field.types) != 2 or field.types[0] != gguf.GGUFValueType.ARRAY or field.types[1] != gguf.GGUFValueType.INT32:
        raise TypeError(f"Bad original shape metadata for {field_key}: Expected ARRAY of INT32, got {field.types}")
    return torch.Size(tuple(int(field.parts[part_idx][0]) for part_idx in field.data))

def get_field(reader, field_name, field_type):
    field = reader.get_field(field_name)
    if field is None:
        return None
    elif field_type == str:
        # extra check here as this is used for checking arch string
        if len(field.types) != 1 or field.types[0] != gguf.GGUFValueType.STRING:
            raise TypeError(f"Bad type for GGUF {field_name} key: expected string, got {field.types!r}")
        return str(field.parts[field.data[-1]], encoding="utf-8")
    elif field_type in [int, float, bool]:
        return field_type(field.parts[field.data[-1]].item())
    else:
        raise TypeError(f"Unknown field type {field_type}")

def get_list_field(reader, field_name, field_type):
    if hasattr(reader, "get_lazy_list"):
        lazy = reader.get_lazy_list(field_name, field_type)
        if lazy is not None:
            return lazy
    field = reader.get_field(field_name)
    if field is None:
        return None
    elif field_type == str:
        return tuple(str(field.parts[part_idx], encoding="utf-8") for part_idx in field.data)
    elif field_type in [int, float, bool]:
        return tuple(field_type(field.parts[part_idx][0]) for part_idx in field.data)
    else:
        raise TypeError(f"Unknown field type {field_type}")

def get_gguf_metadata(reader):
    """Extract all simple metadata fields like safetensors"""
    metadata = {}
    for field_name in reader.fields:
        try:
            field = reader.get_field(field_name)
            if len(field.types) == 1:  # Simple scalar fields only
                if field.types[0] == gguf.GGUFValueType.STRING:
                    metadata[field_name] = str(field.parts[field.data[-1]], "utf-8")
                elif field.types[0] in (gguf.GGUFValueType.INT32, gguf.GGUFValueType.UINT32):
                    metadata[field_name] = int(field.parts[field.data[-1]].item())
                elif field.types[0] == gguf.GGUFValueType.F32:
                    metadata[field_name] = float(field.parts[field.data[-1]].item())
                elif field.types[0] == gguf.GGUFValueType.BOOL:
                    metadata[field_name] = bool(field.parts[field.data[-1]].item())
        except:
            continue
    return metadata

def gguf_sd_loader(path, handle_prefix="model.diffusion_model.", is_text_model=False):
    """
    Read state dict as fake tensors
    """
    reader = FastGGUFReader(path)

    # filter and strip prefix
    has_prefix = False
    if handle_prefix is not None:
        prefix_len = len(handle_prefix)
        tensor_names = set(tensor.name for tensor in reader.tensors)
        has_prefix = any(s.startswith(handle_prefix) for s in tensor_names)

    tensors = []
    for tensor in reader.tensors:
        sd_key = tensor_name = tensor.name
        if has_prefix:
            if not tensor_name.startswith(handle_prefix):
                continue
            sd_key = tensor_name[prefix_len:]
        tensors.append((sd_key, tensor))

    # detect and verify architecture
    compat = None
    arch_str = get_field(reader, "general.architecture", str)
    type_str = get_field(reader, "general.type", str)
    if arch_str in [None, "pig", "cow"]:
        if is_text_model:
            raise ValueError(f"This gguf file is incompatible with llama.cpp!\nConsider using safetensors or a compatible gguf file\n({path})")
        compat = "sd.cpp" if arch_str is None else arch_str
        # import here to avoid changes to convert.py breaking regular models
        from .tools.convert import detect_arch
        try:
            arch_str = detect_arch(set(val[0] for val in tensors)).arch
        except Exception as e:
            raise ValueError(f"This model is not currently supported - ({e})")
    elif arch_str not in TXT_ARCH_LIST and is_text_model:
        if type_str not in VIS_TYPE_LIST:
            raise ValueError(f"Unexpected text model architecture type in GGUF file: {arch_str!r}")
    elif arch_str not in IMG_ARCH_LIST and not is_text_model:
        raise ValueError(f"Unexpected architecture type in GGUF file: {arch_str!r}")

    if compat:
        logging.warning(f"Warning: This gguf model file is loaded in compatibility mode '{compat}' [arch:{arch_str}]")

    # main loading loop
    use_file_slice = (
        _TENSOR_FILE_SLICE_CLS is not None
        and getattr(comfy.memory_management, "aimdo_enabled", False)
    )
    file_ref = open(path, "rb") if use_file_slice else None
    file_lock = threading.Lock() if use_file_slice else None
    real_path = os.path.realpath(path) if use_file_slice else None

    state_dict = {}
    qtype_dict = {}
    for sd_key, tensor in tensors:
        tensor_name = tensor.name
        # torch_tensor = torch.from_numpy(tensor.data) # mmap

        # NOTE: line above replaced with this block to avoid persistent numpy warning about mmap
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
            torch_tensor = torch.from_numpy(tensor.data) # mmap

        if (
            use_file_slice
            and torch_tensor.storage_offset() == 0
            and torch_tensor.is_contiguous()
            and torch_tensor.numel() * torch_tensor.element_size() == tensor.data.nbytes
        ):
            storage = torch_tensor.untyped_storage()
            storage._comfy_tensor_file_slice = _TENSOR_FILE_SLICE_CLS(
                file_ref, file_lock, int(tensor.data_offset), int(tensor.data.nbytes)
            )
            storage._comfy_source_path = real_path

        shape = get_orig_shape(reader, tensor_name)
        if shape is None:
            shape = torch.Size(tuple(int(v) for v in reversed(tensor.shape)))
            # Workaround for stable-diffusion.cpp SDXL detection.
            if compat == "sd.cpp" and arch_str == "sdxl":
                if any([tensor_name.endswith(x) for x in (".proj_in.weight", ".proj_out.weight")]):
                    while len(shape) > 2 and shape[-1] == 1:
                        shape = shape[:-1]

        # add to state dict
        if tensor.tensor_type in {gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16}:
            torch_tensor = torch_tensor.view(*shape)
        state_dict[sd_key] = GGMLTensor(torch_tensor, tensor_type=tensor.tensor_type, tensor_shape=shape)

        # 1D tensors shouldn't be quantized, this is a fix for BF16
        if len(shape) <= 1 and tensor.tensor_type == gguf.GGMLQuantizationType.BF16:
            state_dict[sd_key] = dequantize_tensor(state_dict[sd_key], dtype=torch.float32)

        # keep track of loaded tensor types
        tensor_type_str = getattr(tensor.tensor_type, "name", repr(tensor.tensor_type))
        qtype_dict[tensor_type_str] = qtype_dict.get(tensor_type_str, 0) + 1

    # print loaded tensor type counts
    logging.info("gguf qtypes: " + ", ".join(f"{k} ({v})" for k, v in qtype_dict.items()))

    # mark largest tensor for vram estimation (skip token_embd & output/lm_head on text models)
    qsd = {k:v for k,v in state_dict.items() if is_quantized(v) and not (is_text_model and k in ("token_embd.weight", "output.weight"))}
    if len(qsd) > 0:
        max_key = max(qsd.keys(), key=lambda k: qsd[k].numel())
        state_dict[max_key].is_largest_weight = True

    # extra info to return
    extra = {
        "arch_str": arch_str,
        "metadata": get_gguf_metadata(reader)
    }
    return (state_dict, extra)

# for remapping llama.cpp -> original key names
T5_SD_MAP = {
    "enc.": "encoder.",
    ".blk.": ".block.",
    "token_embd": "shared",
    "output_norm": "final_layer_norm",
    "attn_q": "layer.0.SelfAttention.q",
    "attn_k": "layer.0.SelfAttention.k",
    "attn_v": "layer.0.SelfAttention.v",
    "attn_o": "layer.0.SelfAttention.o",
    "attn_norm": "layer.0.layer_norm",
    "attn_rel_b": "layer.0.SelfAttention.relative_attention_bias",
    "ffn_up": "layer.1.DenseReluDense.wi_1",
    "ffn_down": "layer.1.DenseReluDense.wo",
    "ffn_gate": "layer.1.DenseReluDense.wi_0",
    "ffn_norm": "layer.1.layer_norm",
}

LLAMA_SD_MAP = {
    "blk.": "model.layers.",
    "attn_norm": "input_layernorm",
    "attn_q_norm.": "self_attn.q_norm.",
    "attn_k_norm.": "self_attn.k_norm.",
    "attn_v_norm.": "self_attn.v_norm.",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
    "ffn_gate": "mlp.gate_proj",
    "ffn_norm": "post_attention_layernorm",
    "token_embd": "model.embed_tokens",
    "output_norm": "model.norm",
    "output.weight": "lm_head.weight",
}

GEMMA3_SD_MAP = LLAMA_SD_MAP.copy()
GEMMA3_SD_MAP.update({
    "ffn_norm": "pre_feedforward_layernorm",
    "post_ffw_norm": "post_feedforward_layernorm",
    "post_attention_norm": "post_attention_layernorm",
})

QWEN35_SD_MAP = {
    "blk.": "model.language_model.layers.",
    "attn_norm": "input_layernorm",
    "post_attention_norm": "post_attention_layernorm",
    "attn_q_norm.": "self_attn.q_norm.",
    "attn_k_norm.": "self_attn.k_norm.",
    "attn_qkv": "linear_attn.in_proj_qkv",
    "attn_gate": "linear_attn.in_proj_z",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "ssm_alpha": "linear_attn.in_proj_a",
    "ssm_beta": "linear_attn.in_proj_b",
    "ssm_out": "linear_attn.out_proj",
    "ssm_conv1d": "linear_attn.conv1d",
    "ssm_dt.bias": "linear_attn.dt_bias",
    "ssm_a": "linear_attn.A_log",
    "ssm_norm": "linear_attn.norm",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
    "ffn_gate": "mlp.gate_proj",
    "token_embd": "model.language_model.embed_tokens",
    "output_norm": "model.language_model.norm",
    "output.weight": "lm_head.weight",
}

CLIP_VISION_SD_MAP = {
    "mm.": "visual.merger.mlp.",
    "v.post_ln.": "visual.merger.ln_q.",
    "v.patch_embd": "visual.patch_embed.proj",
    "v.blk.": "visual.blocks.",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
    "ffn_gate": "mlp.gate_proj",
    "attn_out.": "attn.proj.",
    "ln1.": "norm1.",
    "ln2.": "norm2.",
}

QWEN3VL_VISION_SD_MAP = {
    "mm.0.": "visual.merger.linear_fc1.",
    "mm.2.": "visual.merger.linear_fc2.",
    "v.post_ln.": "visual.merger.norm.",
    "v.patch_embd": "visual.patch_embed.proj",
    "v.position_embd": "visual.pos_embed",
    "v.blk.": "visual.blocks.",
    "attn_qkv.": "attn.qkv.",
    "attn_out.": "attn.proj.",
    "ffn_up.": "mlp.linear_fc1.",
    "ffn_down.": "mlp.linear_fc2.",
    "ln1.": "norm1.",
    "ln2.": "norm2.",
}

def sd_map_replace(raw_sd, key_map):
    sd = {}
    for k,v in raw_sd.items():
        for s,d in key_map.items():
            k = k.replace(s,d)
        sd[k] = v
    return sd

def llama_permute(raw_sd, n_head, n_head_kv):
    # Reverse version of LlamaModel.permute in llama.cpp convert script
    sd = {}
    permute = lambda x,h: x.reshape(h, x.shape[0] // h // 2, 2, *x.shape[1:]).swapaxes(1, 2).reshape(x.shape)
    for k,v in raw_sd.items():
        if k.endswith(("q_proj.weight", "q_proj.bias")):
            v.data = permute(v.data, n_head)
        if k.endswith(("k_proj.weight", "k_proj.bias")):
            v.data = permute(v.data, n_head_kv)
        sd[k] = v
    return sd

def gemma3_norm_corrections(sd):
    # Reverse change from Gemma3Model modify_tensors in llama.cpp convert script
    norm_patterns = [
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "pre_feedforward_layernorm.weight",
        "post_feedforward_layernorm.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
        "model.norm.weight"
    ]
    corrected = 0
    for key in list(sd.keys()):
        if any(p in key for p in norm_patterns):
            if is_quantized(sd[key]):
                sd[key] = dequantize_tensor(sd[key], dtype=torch.float32) - 1.0
            else:
                sd[key] = sd[key].float() - 1.0
            corrected += 1
    #logging.info(f"Gemma3: Applied -1 norm correction to {corrected} tensors")
    return sd

def _unreorder_v_heads(tensor, dim, num_k_heads, num_v_per_k, head_dim):
    """Inverse of llama.cpp _LinearAttentionVReorderBase._reorder_v_heads (tiled -> grouped)."""
    shape = list(tensor.shape)
    if dim < 0:
        dim += len(shape)
    new_shape = shape[:dim] + [num_v_per_k, num_k_heads, head_dim] + shape[dim + 1:]
    tensor = tensor.reshape(*new_shape)
    perm = list(range(len(new_shape)))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return tensor.permute(*perm).contiguous().reshape(*shape)

def _rewrap_ggml(raw, orig):
    if isinstance(orig, GGMLTensor):
        out = GGMLTensor(raw, tensor_type=orig.tensor_type, tensor_shape=orig.tensor_shape)
        if getattr(orig, "is_largest_weight", False):
            out.is_largest_weight = True
        return out
    return raw

def qwen35_corrections(sd, metadata=None):
    # Reverse llama.cpp Qwen3.5 conversions:
    # 1. +1 RMSNorm offset (excluding linear_attn.norm which uses add=False)
    # 2. ssm_a = -exp(A_log) -> A_log = log(-ssm_a)
    # 3. 2D conv1d -> 3D (C, 1, K)
    # 4. V-head reorder (tiled -> grouped) when num_k_heads != num_v_heads
    metadata = metadata or {}
    num_k_heads = int(metadata.get("qwen35.ssm.group_count", 0))
    num_v_heads = int(metadata.get("qwen35.ssm.time_step_rank", 0))
    head_k_dim = int(metadata.get("qwen35.ssm.state_size", 0))
    inner_size = int(metadata.get("qwen35.ssm.inner_size", 0))
    head_v_dim = (inner_size // num_v_heads) if (inner_size > 0 and num_v_heads > 0) else head_k_dim
    need_v_reorder = (
        num_k_heads > 0 and num_v_heads > 0 and num_k_heads != num_v_heads
        and head_k_dim > 0 and head_v_dim > 0 and (num_v_heads % num_k_heads == 0)
    )
    num_v_per_k = (num_v_heads // num_k_heads) if need_v_reorder else 1
    qk_dim = 2 * num_k_heads * head_k_dim

    # Remap Qwen3.5 MTP (Multi-Token Prediction) layer at blk.{L}.* -> mtp.*
    mtp_eh_key = next((k for k in sd if k.endswith(".nextn.eh_proj.weight")), None)
    if mtp_eh_key is not None:
        mtp_prefix = mtp_eh_key[:-len("nextn.eh_proj.weight")]
        nextn_map = {
            "nextn.eh_proj.weight": "mtp.fc.weight",
            "nextn.enorm.weight": "mtp.pre_fc_norm_embedding.weight",
            "nextn.hnorm.weight": "mtp.pre_fc_norm_hidden.weight",
            "nextn.shared_head_norm.weight": "mtp.norm.weight",
        }
        for key in list(sd.keys()):
            if key.startswith(mtp_prefix):
                rest = key[len(mtp_prefix):]
                new_key = nextn_map.get(rest, f"mtp.layers.0.{rest}")
                sd[new_key] = sd.pop(key)

    norm_patterns = (
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
        "model.language_model.norm.weight",
        "model.norm.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "mtp.norm.weight",
    )
    for key in list(sd.keys()):
        val = sd[key]
        if any(p in key for p in norm_patterns):
            t = dequantize_tensor(val, dtype=torch.float32) if is_quantized(val) else torch.Tensor(val.data).float()
            sd[key] = t - 1.0
        elif key.endswith("linear_attn.A_log"):
            t = dequantize_tensor(val, dtype=torch.float32) if is_quantized(val) else torch.Tensor(val.data).float()
            t = torch.log((-t).clamp_min(1e-12))
            if need_v_reorder and t.ndim == 1:
                t = _unreorder_v_heads(t.unsqueeze(-1), 0, num_k_heads, num_v_per_k, 1).squeeze(-1)
            sd[key] = t
        elif key.endswith("linear_attn.dt_bias"):
            if need_v_reorder:
                t = dequantize_tensor(val, dtype=torch.float32) if is_quantized(val) else torch.Tensor(val.data).float()
                if t.ndim == 1:
                    t = _unreorder_v_heads(t.unsqueeze(-1), 0, num_k_heads, num_v_per_k, 1).squeeze(-1)
                sd[key] = t
        elif key.endswith("linear_attn.conv1d.weight"):
            t = dequantize_tensor(val, dtype=torch.float32) if is_quantized(val) else torch.Tensor(val.data)
            if need_v_reorder and t.ndim == 2:
                qk_part = t[:qk_dim]
                v_part = _unreorder_v_heads(t[qk_dim:], 0, num_k_heads, num_v_per_k, head_v_dim)
                t = torch.cat([qk_part, v_part], dim=0)
            if t.ndim == 2:
                t = t.unsqueeze(1)
            sd[key] = t
        elif need_v_reorder and key.endswith("linear_attn.in_proj_qkv.weight"):
            raw = torch.Tensor(val.data)
            qk_part = raw[:qk_dim]
            v_part = _unreorder_v_heads(raw[qk_dim:], 0, num_k_heads, num_v_per_k, head_v_dim)
            sd[key] = _rewrap_ggml(torch.cat([qk_part, v_part], dim=0), val)
        elif need_v_reorder and key.endswith("linear_attn.in_proj_z.weight"):
            raw = torch.Tensor(val.data)
            sd[key] = _rewrap_ggml(_unreorder_v_heads(raw, 0, num_k_heads, num_v_per_k, head_v_dim), val)
        elif need_v_reorder and key.endswith(("linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight")):
            raw = torch.Tensor(val.data)
            sd[key] = _rewrap_ggml(_unreorder_v_heads(raw, 0, num_k_heads, num_v_per_k, 1), val)
        elif need_v_reorder and key.endswith("linear_attn.out_proj.weight"):
            if is_quantized(val):
                block_size, type_size = gguf.GGML_QUANT_SIZES[val.tensor_type]
                if head_v_dim % block_size == 0:
                    raw = torch.Tensor(val.data)
                    head_bytes = (head_v_dim // block_size) * type_size
                    sd[key] = _rewrap_ggml(_unreorder_v_heads(raw, 1, num_k_heads, num_v_per_k, head_bytes), val)
                else:
                    t = dequantize_tensor(val, dtype=torch.bfloat16)
                    sd[key] = _unreorder_v_heads(t, 1, num_k_heads, num_v_per_k, head_v_dim)
            else:
                t = torch.Tensor(val.data)
                sd[key] = _unreorder_v_heads(t, 1, num_k_heads, num_v_per_k, head_v_dim)
    return sd

def strip_quant_suffix(name):
    pattern = r"[-_]?(?:ud-)?i?q[0-9]_[a-z0-9_\-]{1,8}$"
    match = re.search(pattern, name, re.IGNORECASE)
    if match:
        name = name[:match.start()]
    return name

def _remap_deepstack_keys(vsd):
    """Map v.deepstack.<layer_idx>.{norm,fc1,fc2}.* -> visual.deepstack_merger_list.<pos>.{norm,linear_fc1,linear_fc2}.*"""
    layer_indices = set()
    for k in vsd:
        if k.startswith("v.deepstack."):
            parts = k.split(".")
            if len(parts) >= 4 and parts[2].isdigit():
                layer_indices.add(int(parts[2]))
    if not layer_indices:
        return vsd
    idx_to_pos = {layer_idx: pos for pos, layer_idx in enumerate(sorted(layer_indices))}
    sub_map = {"norm": "norm", "fc1": "linear_fc1", "fc2": "linear_fc2"}
    out = {}
    for k, v in vsd.items():
        if k.startswith("v.deepstack."):
            parts = k.split(".", 4)
            if len(parts) == 5 and parts[2].isdigit() and parts[3] in sub_map:
                pos = idx_to_pos[int(parts[2])]
                out[f"visual.deepstack_merger_list.{pos}.{sub_map[parts[3]]}.{parts[4]}"] = v
                continue
        out[k] = v
    return out

def _find_mmproj_path(path, required=True):
    # get name to match w/o quant suffix
    tenc_fname = os.path.basename(path)
    tenc = os.path.splitext(tenc_fname)[0].lower()
    tenc = strip_quant_suffix(tenc)

    # try and find matching mmproj (in the same folder or an "mmproj" subfolder)
    target = []
    root = os.path.dirname(path)
    search_dirs = [root]
    mmproj_dir = os.path.join(root, "mmproj")
    if os.path.isdir(mmproj_dir):
        search_dirs.append(mmproj_dir)
    for d in search_dirs:
        in_mmproj_dir = (d == mmproj_dir)
        for fname in sorted(os.listdir(d)):
            name, ext = os.path.splitext(fname)
            if ext.lower() != ".gguf":
                continue
            if not in_mmproj_dir and "mmproj" not in name.lower():
                continue
            if tenc in name.lower():
                target.append(os.path.join(d, fname))

    if len(target) == 0:
        if required:
            logging.error(f"Error: Can't find mmproj file for '{tenc_fname}' (matching:'{tenc}')! Qwen-Image-Edit will be broken!")
        else:
            logging.info(f"No matching mmproj file found for '{tenc_fname}', loading text encoder only.")
        return None
    if len(target) > 1:
        logging.warning(f"Ambiguous mmproj for text encoder '{tenc_fname}', using '{os.path.basename(target[0])}' (or select one explicitly in CLIPLoaderGGUF).")
    return target[0]

def gguf_mmproj_loader(path, arch="qwen2vl", mmproj_path=None):
    # Reverse version of Qwen2VLVisionModel / Qwen3VLVisionModel.modify_tensors
    if mmproj_path == "none":
        return {}

    if mmproj_path is None or mmproj_path == "auto":
        logging.info("Attempting to find mmproj file for text encoder...")
        target = _find_mmproj_path(path, required=(arch == "qwen2vl"))
        if target is None:
            return {}
    else:
        target = mmproj_path

    logging.info(f"Using mmproj '{os.path.basename(target)}' for text encoder '{os.path.basename(path)}'.")
    vsd, _ = gguf_sd_loader(target, is_text_model=True)

    # concat 4D to 5D temporal patch_embed (Conv3D split into 2x Conv2D in llama.cpp)
    if "v.patch_embd.weight.1" in vsd:
        w1 = dequantize_tensor(vsd.pop("v.patch_embd.weight"), dtype=torch.float32)
        w2 = dequantize_tensor(vsd.pop("v.patch_embd.weight.1"), dtype=torch.float32)
        vsd["v.patch_embd.weight"] = torch.stack([w1, w2], dim=2)

    if arch in {"qwen3vl", "qwen35"}:
        vsd = _remap_deepstack_keys(vsd)
        vsd = sd_map_replace(vsd, QWEN3VL_VISION_SD_MAP)
    else:
        vsd = sd_map_replace(vsd, CLIP_VISION_SD_MAP)

    # handle split Q/K/V (older mmproj files that store Q, K, V separately instead of attn_qkv)
    if "visual.blocks.0.attn_q.weight" in vsd:
        attns = {}
        # filter out attentions + group
        for k in list(vsd.keys()):
            if any(x in k for x in ["attn_q.", "attn_k.", "attn_v."]):
                v = vsd.pop(k)
                k_attn, k_name = k.rsplit(".attn_", 1)
                k_attn += ".attn.qkv." + k_name.split(".")[-1]
                if k_attn not in attns:
                    attns[k_attn] = {}
                attns[k_attn][k_name] = dequantize_tensor(
                    v, dtype=(torch.bfloat16 if is_quantized(v) else torch.float16)
                )

        # recombine
        for k, v in attns.items():
            suffix = k.split(".")[-1]
            vsd[k] = torch.cat([
                v[f"q.{suffix}"],
                v[f"k.{suffix}"],
                v[f"v.{suffix}"],
            ], dim=0)
        del attns

    return vsd

def gguf_tokenizer_loader(path, temb_shape):
    # convert gguf tokenizer to spiece
    logging.info("Attempting to recreate sentencepiece tokenizer from GGUF file metadata...")
    try:
        from sentencepiece import sentencepiece_model_pb2 as model
    except ImportError:
        raise ImportError("Please make sure sentencepiece and protobuf are installed.\npip install sentencepiece protobuf")
    spm = model.ModelProto()

    reader = FastGGUFReader(path)

    if get_field(reader, "tokenizer.ggml.model", str) == "t5":
        if temb_shape == (256384, 4096): # probably UMT5
            spm.trainer_spec.model_type == 1 # Unigram (do we have a T5 w/ BPE?)
        else:
            raise NotImplementedError("Unknown model, can't set tokenizer!")
    else:
        raise NotImplementedError("Unknown model, can't set tokenizer!")

    spm.normalizer_spec.add_dummy_prefix = get_field(reader, "tokenizer.ggml.add_space_prefix", bool)
    spm.normalizer_spec.remove_extra_whitespaces = get_field(reader, "tokenizer.ggml.remove_extra_whitespaces", bool)

    tokens = get_list_field(reader, "tokenizer.ggml.tokens", str)
    scores = get_list_field(reader, "tokenizer.ggml.scores", float)
    toktypes = get_list_field(reader, "tokenizer.ggml.token_type", int)

    for idx, (token, score, toktype) in enumerate(zip(tokens, scores, toktypes)):
        # # These aren't present in the original?
        # if toktype == 5 and idx >= temb_shape[0]%1000):
        #     continue

        piece = spm.SentencePiece()
        piece.piece = token
        piece.score = score
        piece.type = toktype
        spm.pieces.append(piece)

    # unsure if any of these are correct
    spm.trainer_spec.byte_fallback = True
    spm.trainer_spec.vocab_size = len(tokens) # split off unused?
    spm.trainer_spec.max_sentence_length = 4096
    spm.trainer_spec.eos_id = get_field(reader, "tokenizer.ggml.eos_token_id", int)
    spm.trainer_spec.pad_id = get_field(reader, "tokenizer.ggml.padding_token_id", int)

    logging.info(f"Created tokenizer with vocab size of {len(spm.pieces)}")
    del reader
    return torch.ByteTensor(list(spm.SerializeToString()))

def gguf_tekken_tokenizer_loader(path, temb_shape):
    # convert ggml (hf) tokenizer metadata to tekken/comfy data
    logging.info("Attempting to recreate tekken tokenizer from GGUF file metadata...")
    import json
    import base64
    from transformers.convert_slow_tokenizer import bytes_to_unicode

    reader = FastGGUFReader(path)

    model_str = get_field(reader, "tokenizer.ggml.model", str)
    if model_str == "gpt2":
        if temb_shape == (131072, 5120): # probably Mistral
            data = {
                "config": {"num_vocab_tokens": 150000, "default_vocab_size": 131072},
                "vocab": [],
                "special_tokens": [],
            }
        else:
            raise NotImplementedError("Unknown model, can't set tokenizer!")
    else:
        raise NotImplementedError("Unknown model, can't set tokenizer!")

    tokens = get_list_field(reader, "tokenizer.ggml.tokens", str)
    toktypes = get_list_field(reader, "tokenizer.ggml.token_type", int)

    decoder = {v: k for k, v in bytes_to_unicode().items()}
    for idx, (token, toktype) in enumerate(zip(tokens, toktypes)):
        if toktype == 3:
            data["special_tokens"].append(
                {'rank': idx, 'token_str': token, 'is_control': True}
            )
        else:
            tok = bytes([decoder[char] for char in token])
            data["vocab"].append({
                "rank": len(data["vocab"]),
                "token_bytes": base64.b64encode(tok).decode("ascii"),
                "token_str": tok.decode("utf-8", errors="replace") # ?
            })

    logging.info(f"Created tekken tokenizer with vocab size of {len(data['vocab'])} (+{len(data['special_tokens'])})")
    del reader
    return torch.ByteTensor(list(json.dumps(data).encode('utf-8')))

def gguf_gemma3_tokenizer_loader(path):
    #TODO: merge into gguf_tokenizer_loader
    logging.info("Attempting to recreate sentencepiece tokenizer from GGUF file metadata...")
    try:
        from sentencepiece import sentencepiece_model_pb2 as model
    except ImportError:
        raise ImportError("Please install sentencepiece and protobuf.\npip install sentencepiece protobuf")
    spm = model.ModelProto()
    reader = FastGGUFReader(path)

    spm.normalizer_spec.name = "identity"
    spm.normalizer_spec.add_dummy_prefix = False
    spm.trainer_spec.model_type = 2
    spm.trainer_spec.input_format = "tsv"
    spm.trainer_spec.byte_fallback = True
    spm.trainer_spec.max_sentence_length = 4192
    spm.trainer_spec.bos_piece = "<bos>"

    tokens = get_list_field(reader, "tokenizer.ggml.tokens", str)
    scores = get_list_field(reader, "tokenizer.ggml.scores", float)
    toktype = get_list_field(reader, "tokenizer.ggml.token_type", int)
    
    if not tokens or not scores or not toktype:
        raise ValueError("Missing tokenizer metadata")
    
    for idx in range(len(tokens)):
        piece = spm.SentencePiece()
        piece.piece = tokens[idx]
        if idx == 3:  # UNK position
            piece.type = 2  # UNK Token
            piece.score = 0.0 # UNK Score
        else:
            piece.type = toktype[idx]
            piece.score = scores[idx]
        spm.pieces.append(piece)
    
    spm.trainer_spec.vocab_size = len(spm.pieces)
    logging.info(f"Created tokenizer with vocab size of {len(spm.pieces)}")
    
    del reader
    return torch.ByteTensor(list(spm.SerializeToString()))

def gguf_clip_loader(path, mmproj_path=None):
    sd, extra = gguf_sd_loader(path, is_text_model=True)
    arch = extra.get("arch_str", None)
    if arch in {"t5", "t5encoder"}:
        temb_key = "token_embd.weight"
        if temb_key in sd and sd[temb_key].shape == (256384, 4096):
            # non-standard Comfy-Org tokenizer
            sd["spiece_model"] = gguf_tokenizer_loader(path, sd[temb_key].shape)
        sd = sd_map_replace(sd, T5_SD_MAP)
    elif arch in {"llama", "mistral3", "qwen2", "qwen2vl", "qwen3", "qwen3vl", "qwen35", "gemma2", "gemma3"}:
        # TODO: pass model_options["vocab_size"] to loader somehow
        temb_key = "token_embd.weight"
        if temb_key in sd and sd[temb_key].shape[0] >= (64 * 1024):
            if arch in {"llama", "mistral3"} and sd[temb_key].shape == (131072, 5120):
                # non-standard Comfy-Org tokenizer
                sd["tekken_model"] = gguf_tekken_tokenizer_loader(path, sd[temb_key].shape)
            elif arch in {"gemma2", "gemma3"}:
                sd["spiece_model"] = gguf_gemma3_tokenizer_loader(path)
        if arch in {"gemma2", "gemma3"}:
            sd = sd_map_replace(sd, GEMMA3_SD_MAP)
            sd = gemma3_norm_corrections(sd)
        elif arch == "qwen35":
            sd = sd_map_replace(sd, QWEN35_SD_MAP)
            sd = qwen35_corrections(sd, extra.get("metadata"))
        else:
            sd = sd_map_replace(sd, LLAMA_SD_MAP)
        if arch == "llama":
            sd = llama_permute(sd, 32, 8) # L3 / Mistral
        if arch in {"qwen2vl", "qwen3vl", "qwen35"}:
            vsd = gguf_mmproj_loader(path, arch=arch, mmproj_path=mmproj_path)
            if arch == "qwen3vl" and vsd and "model.layers.49.self_attn.q_proj.weight" not in sd:
                # ComfyUI detect_te_model() expects "model.visual." for Qwen3-VL 2B/4B/8B,
                # while 32B (MiniMax H3, >=50 layers) expects "visual.".
                vsd = {f"model.{k}" if k.startswith("visual.") else k: v for k, v in vsd.items()}
            sd.update(vsd)
    else:
        pass
    return sd
