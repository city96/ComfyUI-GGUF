# (c) City96 || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
import torch
import logging
import inspect
import collections
import dataclasses

import nodes
import comfy.sd
import comfy.lora
import comfy.float
import comfy.utils
import comfy.ops
import comfy.model_patcher
import comfy.model_management
import folder_paths

from .ops import GGMLOps, GGMLTensor, move_patch_to_device, can_use_dynamic_vram, convert_sd_for_dynamic_vram, resolve_use_triton, get_ggml_ops, _is_ggml_qt, _fused_ggml_gemv, QuantizedTensor
from .loader import gguf_sd_loader, gguf_clip_loader
from .dequant import is_quantized, is_torch_compatible

def update_folder_names_and_paths(key, targets=[]):
    # check for existing key
    base = folder_paths.folder_names_and_paths.get(key, ([], {}))
    base = base[0] if isinstance(base[0], (list, set, tuple)) else []
    # find base key & add w/ fallback, sanity check + warning
    target = next((x for x in targets if x in folder_paths.folder_names_and_paths), targets[0])
    orig, _ = folder_paths.folder_names_and_paths.get(target, ([], {}))
    folder_paths.folder_names_and_paths[key] = (orig or base, {".gguf"})
    if base and base != orig:
        logging.warning(f"Unknown file list already present on key {key}: {base}")

# Add a custom keys for files ending in .gguf
update_folder_names_and_paths("unet_gguf", ["diffusion_models", "unet"])
update_folder_names_and_paths("clip_gguf", ["text_encoders", "clip"])

def _detach_mmap_module(m):
    """Clone CPU parameters in-place to detach from numpy memmap without bouncing through GPU."""
    for name, p in list(m.named_parameters(recurse=False)):
        if p is None or p.device.type != "cpu":
            continue
        raw = torch.Tensor(p.data).clone()
        tensor_type = getattr(p, "tensor_type", getattr(p.data, "tensor_type", None))
        if isinstance(p, GGMLTensor) or isinstance(p.data, GGMLTensor) or tensor_type is not None:
            tensor_shape = getattr(p, "tensor_shape", getattr(p.data, "tensor_shape", raw.shape))
            patches = getattr(p, "patches", getattr(p.data, "patches", []))
            new_t = GGMLTensor(
                raw,
                tensor_type=tensor_type,
                tensor_shape=tensor_shape,
                patches=patches.copy() if patches else [],
            )
            if getattr(p, "is_largest_weight", False) or getattr(p.data, "is_largest_weight", False):
                new_t.is_largest_weight = True
        else:
            new_t = raw
        setattr(m, name, torch.nn.Parameter(new_t, requires_grad=False))


class GGUFModelPatcher(comfy.model_patcher.ModelPatcher):
    patch_on_device = False

    def patch_weight_to_device(self, key, device_to=None, inplace_update=False):
        if key not in self.patches:
            return
        weight = comfy.utils.get_attr(self.model, key)

        patches = self.patches[key]
        if is_quantized(weight):
            out_weight = weight.to(device_to)
            patches = move_patch_to_device(patches, self.load_device if self.patch_on_device else self.offload_device)
            # TODO: do we ever have legitimate duplicate patches? (i.e. patch on top of patched weight)
            out_weight.patches = [(patches, key)]
        else:
            inplace_update = self.weight_inplace_update or inplace_update
            if key not in self.backup:
                self.backup[key] = collections.namedtuple('Dimension', ['weight', 'inplace_update'])(
                    weight.to(device=self.offload_device, copy=inplace_update), inplace_update
                )

            if device_to is not None:
                temp_weight = comfy.model_management.cast_to_device(weight, device_to, torch.float32, copy=True)
            else:
                temp_weight = weight.to(torch.float32, copy=True)

            out_weight = comfy.lora.calculate_weight(patches, temp_weight, key)
            out_weight = comfy.float.stochastic_rounding(out_weight, weight.dtype)

        if inplace_update:
            comfy.utils.copy_to_param(self.model, key, out_weight)
        else:
            comfy.utils.set_attr_param(self.model, key, out_weight)

    def unpatch_model(self, device_to=None, unpatch_weights=True):
        if unpatch_weights:
            for p in self.model.parameters():
                if is_torch_compatible(p):
                    continue
                patches = getattr(p, "patches", [])
                if len(patches) > 0:
                    p.patches = []
        # TODO: Find another way to not unload after patches
        return super().unpatch_model(device_to=device_to, unpatch_weights=unpatch_weights)


    def pin_weight_to_device(self, key):
        op_key = key.rsplit('.', 1)[0]
        if not self.mmap_released and op_key in self.named_modules_to_munmap:
            _detach_mmap_module(self.named_modules_to_munmap[op_key])
            del self.named_modules_to_munmap[op_key]
        weight, _, _ = comfy.model_patcher.get_key_weight(self.model, key)
        if weight is not None and (isinstance(weight, GGMLTensor) or isinstance(weight.data, GGMLTensor)):
            if comfy.model_management.pin_memory(torch.Tensor(weight.data)):
                self.pinned.add(key)
        else:
            super().pin_weight_to_device(key)

    def unpin_weight(self, key):
        if key in self.pinned:
            weight, _, _ = comfy.model_patcher.get_key_weight(self.model, key)
            if weight is not None and (isinstance(weight, GGMLTensor) or isinstance(weight.data, GGMLTensor)):
                comfy.model_management.unpin_memory(torch.Tensor(weight.data))
                self.pinned.remove(key)
                return
        super().unpin_weight(key)

    mmap_released = False
    named_modules_to_munmap = {}

    def _keep_module_on_cpu(self, n, m):
        weight_key = f"{n}.weight"
        if weight_key in self.patches or weight_key in self.weight_wrapper_patches:
            return False
        if n.endswith("lm_head") and isinstance(m, torch.nn.Linear):
            return True
        keep_fn = getattr(m, "keep_on_cpu", None)
        return keep_fn is not None and keep_fn()

    def _load_list(self, *args, **kwargs):
        loading = super()._load_list(*args, **kwargs)
        return [x for x in loading if not self._keep_module_on_cpu(x[-3], x[-2])]

    def load(self, *args, force_patch_weights=False, **kwargs):
        if not self.mmap_released:
            self.named_modules_to_munmap = dict(self.model.named_modules())

        # always call `patch_weight_to_device` even for lowvram
        super().load(*args, force_patch_weights=True, **kwargs)

        # make sure nothing stays linked to mmap after first load
        if not self.mmap_released:
            linked = []
            if kwargs.get("lowvram_model_memory", 0) > 0:
                for n, m in self.named_modules_to_munmap.items():
                    if self._keep_module_on_cpu(n, m):
                        continue
                    if hasattr(m, "weight"):
                        device = getattr(m.weight, "device", None)
                        if device == self.offload_device:
                            linked.append((n, m))
                            continue
                    if hasattr(m, "bias"):
                        device = getattr(m.bias, "device", None)
                        if device == self.offload_device:
                            linked.append((n, m))
                            continue
            if linked and self.load_device != self.offload_device:
                logging.info(f"Releasing mmap on CPU ({len(linked)})")
                for n, m in linked:
                    _detach_mmap_module(m)
            self.mmap_released = True
            self.named_modules_to_munmap = {}

    def clone(self, *args, **kwargs):
        src_cls = self.__class__
        self.__class__ = GGUFModelPatcher
        n = super().clone(*args, **kwargs)
        n.__class__ = GGUFModelPatcher
        self.__class__ = src_cls
        # GGUF specific clone values below
        n.patch_on_device = getattr(self, "patch_on_device", False)
        n.mmap_released = getattr(self, "mmap_released", False)
        if src_cls != GGUFModelPatcher:
            n.size = 0 # force recalc
        return n

class UnetLoaderGGUF:
    @classmethod
    def INPUT_TYPES(s):
        unet_names = [x for x in folder_paths.get_filename_list("unet_gguf")]
        return {
            "required": {
                "unet_name": (unet_names,),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_unet"
    CATEGORY = "bootleg"
    TITLE = "Unet Loader (GGUF)"

    def load_unet(self, unet_name, dequant_dtype=None, patch_dtype=None, patch_on_device=None):
        ops = GGMLOps()

        if dequant_dtype in ("default", None):
            ops.Linear.dequant_dtype = None
        elif dequant_dtype in ["target"]:
            ops.Linear.dequant_dtype = dequant_dtype
        else:
            ops.Linear.dequant_dtype = getattr(torch, dequant_dtype)

        if patch_dtype in ("default", None):
            ops.Linear.patch_dtype = None
        elif patch_dtype in ["target"]:
            ops.Linear.patch_dtype = patch_dtype
        else:
            ops.Linear.patch_dtype = getattr(torch, patch_dtype)

        # init model
        unet_path = folder_paths.get_full_path("unet", unet_name)
        sd, extra = gguf_sd_loader(unet_path)

        kwargs = {}
        valid_params = inspect.signature(comfy.sd.load_diffusion_model_state_dict).parameters
        if "metadata" in valid_params:
            kwargs["metadata"] = extra.get("metadata", {})

        model = comfy.sd.load_diffusion_model_state_dict(
            sd, model_options={"custom_operations": ops}, **kwargs,
        )
        if model is None:
            logging.error("ERROR UNSUPPORTED UNET {}".format(unet_path))
            raise RuntimeError("ERROR: Could not detect model type of: {}".format(unet_path))
        model = GGUFModelPatcher.clone(model)
        model.patch_on_device = patch_on_device
        return (model,)

class UnetLoaderGGUFAdvanced(UnetLoaderGGUF):
    @classmethod
    def INPUT_TYPES(s):
        unet_names = [x for x in folder_paths.get_filename_list("unet_gguf")]
        return {
            "required": {
                "unet_name": (unet_names,),
                "dequant_dtype": (["default", "target", "float32", "float16", "bfloat16"], {"default": "default"}),
                "patch_dtype": (["default", "target", "float32", "float16", "bfloat16"], {"default": "default"}),
                "patch_on_device": ("BOOLEAN", {"default": False}),
            }
        }
    TITLE = "Unet Loader (GGUF/Advanced)"

def _unsupported_gguf_generate(*args, **kwargs):
    raise NotImplementedError(
        "ComfyUI-GGUF Text Generate requires Dynamic VRAM (comfy_aimdo + comfy_kitchen). "
        "Remove --disable-dynamic-vram or use a native safetensors text encoder."
    )


def _patch_missing_mmproj_guard(cond_stage_model, clip_data):
    """Raise a clear error if an image input is passed to a VLM text encoder
    loaded without mmproj vision weights, instead of silently encoding zeros."""
    has_visual = any(
        any(k.startswith("visual.") or ".visual." in k for k in sd.keys())
        for sd in clip_data
    )
    if has_visual:
        return
    for m in cond_stage_model.modules():
        if not (hasattr(m, "preprocess_embed") and hasattr(m, "visual")):
            continue
        orig_preprocess = m.preprocess_embed

        def _make_guard(fallback_fn):
            def _guarded_preprocess(embed, device):
                if isinstance(embed, dict) and embed.get("type") == "image":
                    raise RuntimeError(
                        "ComfyUI-GGUF: Image input was provided, but no mmproj vision encoder is loaded. "
                        "Select an mmproj GGUF file (or set mmproj='auto' with a matching mmproj file) in CLIPLoader (GGUF)."
                    )
                return fallback_fn(embed, device)
            return _guarded_preprocess

        m.preprocess_embed = _make_guard(orig_preprocess)


def _patch_gguf_logits(cond_stage_model):
    """Route BaseGenerate.logits() through fused M=1 GEMV when lm_head /
    embed_tokens is a quantized GGMLLayout weight, avoiding a 1.5-3.1 GB FP32
    dequant allocation and VBAR eviction on every generated token."""
    for m in cond_stage_model.modules():
        if not (hasattr(m, "logits") and hasattr(m, "model")):
            continue
        inner = m.model
        if not (hasattr(inner, "lm_head") or hasattr(inner, "embed_tokens")):
            continue
        orig_logits = m.logits

        def _make_fast_logits(inner_model, fallback_fn):
            def _fast_logits(x):
                inp = x[:, -1:]
                mod = inner_model.lm_head if hasattr(inner_model, "lm_head") else inner_model.embed_tokens
                if (
                    getattr(mod, "comfy_cast_weights", False)
                    and _is_ggml_qt(mod.weight)
                    and mod.weight._params.use_triton
                ):
                    with comfy.ops.CastBiasWeightContext(mod, inp, dtype=mod.weight.dtype, offloadable=True) as (w, _b):
                        if _is_ggml_qt(w):
                            out = _fused_ggml_gemv(inp, w)
                            if out is not None:
                                return out
                            w = w.to(dtype=inp.dtype).dequantize()
                        return torch.nn.functional.linear(inp, w, None)
                return fallback_fn(x)
            return _fast_logits

        m.logits = _make_fast_logits(inner, orig_logits)
        # Qwen3.5 MTP verify_logits() calls CastBiasWeightContext(lm_head, x) directly
        # with x in bfloat16; align lm_head orig_dtype so it stays quantized and hits
        # _ggml_aten_linear instead of dequantizing 2+ GB per draft/verify step.
        if getattr(m, "mtp", None) is not None and hasattr(inner, "lm_head"):
            head_w = getattr(inner.lm_head, "weight", None)
            if _is_ggml_qt(head_w) and QuantizedTensor is not None:
                dev = comfy.model_management.text_encoder_device()
                mtp_dt = torch.bfloat16 if comfy.model_management.should_use_bf16(dev) else torch.float32
                if head_w.dtype != mtp_dt:
                    new_params = dataclasses.replace(head_w._params, orig_dtype=mtp_dt)
                    inner.lm_head.weight = torch.nn.Parameter(
                        QuantizedTensor(head_w._qdata, "GGMLLayout", new_params), requires_grad=False
                    )

        # NOTE: Temporary GGUF MTP override — force enabled native MTP modes (e.g.
        # "auto"/True -> M=8) to "3" (M=4). Our NVRTC __dp4a K-quant kernels run in
        # a single pass for M<=4 (80-88 tok/s) but take two BM=4 passes for M=5..8
        # (~50 tok/s), and even on single-pass Q8_0, K=3 slightly beats K=7 due to
        # lower draft lm_head overhead. Revisit or remove if ComfyUI changes MTP_MODES
        # keys or if a single-pass M=8 Tensor Core kernel is added later.
        if getattr(m, "mtp", None) is not None and hasattr(m, "generate"):
            orig_generate = m.generate

            def _make_mtp3_generate(fallback_fn):
                def _mtp3_generate(*args, **kwargs):
                    mtp_val = kwargs.get("mtp", True)
                    if mtp_val and not (isinstance(mtp_val, str) and mtp_val.startswith("dflash")):
                        kwargs["mtp"] = "3"
                    return fallback_fn(*args, **kwargs)
                return _mtp3_generate

            m.generate = _make_mtp3_generate(orig_generate)


def _enable_llama_cuda_graphs(cond_stage_model):
    """Enable ComfyUI's built-in FixedKV + CUDA graph capture on Llama2_-based
    text encoders (e.g. Qwen3-4B) that have init_decode_buffers() but default
    graph_dynamic_vbar_blocks=False in core."""
    for m in cond_stage_model.modules():
        if (
            hasattr(m, "init_decode_buffers")
            and hasattr(m, "graph_dynamic_vbar_blocks")
            and not m.graph_dynamic_vbar_blocks
            and not getattr(getattr(m, "config", None), "sliding_window", None)
        ):
            m.fixed_kv = True
            m.graph_dynamic_vbar_blocks = True
            m.prefetch_dynamic_vbars = True


_TE_COMPUTE_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


def _patch_te_compute_dtype(cond_stage_model, te_dtype):
    """Optionally run text encoding (LLM + mmproj vision encoder) in bf16/fp16
    instead of ComfyUI's default fp32. 'default' is a no-op."""
    target_dtype = _TE_COMPUTE_DTYPES.get(te_dtype)
    if target_dtype is None:
        return
    patched_tr = set()
    patched_vis = set()
    for m in cond_stage_model.modules():
        tr = getattr(m, "transformer", None)
        if tr is None or id(tr) in patched_tr:
            continue
        patched_tr.add(id(tr))

        for vis_attr in ("visual", "vision_model"):
            vis = getattr(tr, vis_attr, None)
            if vis is not None and id(vis) not in patched_vis:
                patched_vis.add(id(vis))
                orig_vis_fwd = vis.forward

                def _make_vis_fwd(fn, dt):
                    def _vis_fwd(x, *args, **kwargs):
                        if isinstance(x, torch.Tensor) and x.is_floating_point():
                            x = x.to(dt)
                        return fn(x, *args, **kwargs)
                    return _vis_fwd

                vis.forward = _make_vis_fwd(orig_vis_fwd, target_dtype)

                # Qwen3/3.5 vision pos_embed is often stored in fp32, which would
                # promote (bf16 + fp32) back to fp32 before the vision blocks.
                if hasattr(vis, "fast_pos_embed_interpolate"):
                    orig_pos_interp = vis.fast_pos_embed_interpolate

                    def _make_pos_interp(fn, dt):
                        def _pos_interp(*args, **kwargs):
                            out = fn(*args, **kwargs)
                            if isinstance(out, torch.Tensor) and out.is_floating_point():
                                out = out.to(dt)
                            return out
                        return _pos_interp

                    vis.fast_pos_embed_interpolate = _make_pos_interp(orig_pos_interp, target_dtype)

        orig_tr_fwd = tr.forward

        def _make_tr_fwd(fn, dt):
            def _tr_fwd(*args, **kwargs):
                if "embeds" in kwargs and isinstance(kwargs["embeds"], torch.Tensor):
                    kwargs["embeds"] = kwargs["embeds"].to(dt)
                if "dtype" in kwargs:
                    kwargs["dtype"] = dt
                embeds_info = kwargs.get("embeds_info")
                if embeds_info:
                    new_info = []
                    changed = False
                    for item in embeds_info:
                        if (
                            isinstance(item, dict)
                            and isinstance(item.get("extra"), dict)
                            and "deepstack" in item["extra"]
                        ):
                            item = dict(item)
                            ex = dict(item["extra"])
                            ex["deepstack"] = [
                                d.to(dt) if isinstance(d, torch.Tensor) else d
                                for d in ex["deepstack"]
                            ]
                            item["extra"] = ex
                            changed = True
                        new_info.append(item)
                    if changed:
                        kwargs["embeds_info"] = new_info
                return fn(*args, **kwargs)
            return _tr_fwd

        tr.forward = _make_tr_fwd(orig_tr_fwd, target_dtype)


class CLIPLoaderGGUF:
    @classmethod
    def INPUT_TYPES(s):
        base = nodes.CLIPLoader.INPUT_TYPES()
        return {
            "required": {
                "clip_name": (s.get_filename_list(),),
                "type": base["required"]["type"],
            },
            "optional": {
                "mmproj": (s.get_mmproj_filename_list(), {"default": "auto"}),
                "dequant_backend": (["auto", "triton", "pytorch"], {"default": "auto"}),
                "te_dtype": (["default", "bfloat16", "float16"], {"default": "default"}),
            },
        }

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "load_clip"
    CATEGORY = "bootleg"
    TITLE = "CLIPLoader (GGUF)"

    @classmethod
    def get_filename_list(s):
        files = []
        files += folder_paths.get_filename_list("clip")
        files += folder_paths.get_filename_list("clip_gguf")
        return sorted(files)

    @classmethod
    def get_mmproj_filename_list(s):
        gguf_files = sorted(folder_paths.get_filename_list("clip_gguf"))
        mmproj_files = [f for f in gguf_files if "mmproj" in f.lower()]
        return ["auto", "none"] + mmproj_files

    def load_data(self, ckpt_paths, mmproj_path=None, dequant_backend="auto"):
        use_dynamic = can_use_dynamic_vram()
        use_triton = resolve_use_triton(dequant_backend)
        default_dtype = comfy.model_management.text_encoder_dtype() if use_dynamic else None
        clip_data = []
        for p in ckpt_paths:
            if p.endswith(".gguf"):
                sd = gguf_clip_loader(p, mmproj_path=mmproj_path)
                if use_dynamic:
                    sd = convert_sd_for_dynamic_vram(sd, default_dtype=default_dtype, use_triton=use_triton)
            else:
                sd = comfy.utils.load_torch_file(p, safe_load=True)
                if "scaled_fp8" in sd: # NOTE: Scaled FP8 would require different custom ops, but only one can be active
                    raise NotImplementedError(f"Mixing scaled FP8 with GGUF is not supported! Use regular CLIP loader or switch model(s)\n({p})")
            clip_data.append(sd)
        return clip_data

    def load_patcher(self, clip_paths, clip_type, clip_data, dequant_backend="auto", te_dtype="default"):
        use_triton = resolve_use_triton(dequant_backend)
        clip = comfy.sd.load_text_encoder_state_dicts(
            clip_type = clip_type,
            state_dicts = clip_data,
            model_options = {
                "custom_operations": get_ggml_ops(use_triton),
                "initial_device": comfy.model_management.text_encoder_offload_device()
            },
            embedding_directory = folder_paths.get_folder_paths("embeddings"),
        )
        if can_use_dynamic_vram() and getattr(clip.patcher, "is_dynamic", lambda: False)():
            _enable_llama_cuda_graphs(clip.cond_stage_model)
            _patch_gguf_logits(clip.cond_stage_model)
        else:
            clip.patcher = GGUFModelPatcher.clone(clip.patcher)
            clip.cond_stage_model.generate = _unsupported_gguf_generate
        _patch_missing_mmproj_guard(clip.cond_stage_model, clip_data)
        _patch_te_compute_dtype(clip.cond_stage_model, te_dtype)
        return clip

    def load_clip(self, clip_name, type="stable_diffusion", mmproj="auto", dequant_backend="auto", te_dtype="default"):
        clip_path = folder_paths.get_full_path("clip", clip_name)
        mmproj_path = mmproj if mmproj in ("auto", "none", None) else folder_paths.get_full_path("clip", mmproj)
        clip_type = getattr(comfy.sd.CLIPType, type.upper(), comfy.sd.CLIPType.STABLE_DIFFUSION)
        return (self.load_patcher([clip_path], clip_type, self.load_data([clip_path], mmproj_path=mmproj_path, dequant_backend=dequant_backend), dequant_backend=dequant_backend, te_dtype=te_dtype),)

class DualCLIPLoaderGGUF(CLIPLoaderGGUF):
    @classmethod
    def INPUT_TYPES(s):
        base = nodes.DualCLIPLoader.INPUT_TYPES()
        file_options = (s.get_filename_list(), )
        return {
            "required": {
                "clip_name1": file_options,
                "clip_name2": file_options,
                "type": base["required"]["type"],
            }
        }

    TITLE = "DualCLIPLoader (GGUF)"

    def load_clip(self, clip_name1, clip_name2, type):
        clip_path1 = folder_paths.get_full_path("clip", clip_name1)
        clip_path2 = folder_paths.get_full_path("clip", clip_name2)
        clip_paths = (clip_path1, clip_path2)
        clip_type = getattr(comfy.sd.CLIPType, type.upper(), comfy.sd.CLIPType.STABLE_DIFFUSION)
        return (self.load_patcher(clip_paths, clip_type, self.load_data(clip_paths)),)

class TripleCLIPLoaderGGUF(CLIPLoaderGGUF):
    @classmethod
    def INPUT_TYPES(s):
        file_options = (s.get_filename_list(), )
        return {
            "required": {
                "clip_name1": file_options,
                "clip_name2": file_options,
                "clip_name3": file_options,
            }
        }

    TITLE = "TripleCLIPLoader (GGUF)"

    def load_clip(self, clip_name1, clip_name2, clip_name3, type="sd3"):
        clip_path1 = folder_paths.get_full_path("clip", clip_name1)
        clip_path2 = folder_paths.get_full_path("clip", clip_name2)
        clip_path3 = folder_paths.get_full_path("clip", clip_name3)
        clip_paths = (clip_path1, clip_path2, clip_path3)
        clip_type = getattr(comfy.sd.CLIPType, type.upper(), comfy.sd.CLIPType.STABLE_DIFFUSION)
        return (self.load_patcher(clip_paths, clip_type, self.load_data(clip_paths)),)

class QuadrupleCLIPLoaderGGUF(CLIPLoaderGGUF):
    @classmethod
    def INPUT_TYPES(s):
        file_options = (s.get_filename_list(), )
        return {
            "required": {
            "clip_name1": file_options,
            "clip_name2": file_options,
            "clip_name3": file_options,
            "clip_name4": file_options,
        }
    }

    TITLE = "QuadrupleCLIPLoader (GGUF)"

    def load_clip(self, clip_name1, clip_name2, clip_name3, clip_name4, type="stable_diffusion"):
        clip_path1 = folder_paths.get_full_path("clip", clip_name1)
        clip_path2 = folder_paths.get_full_path("clip", clip_name2)
        clip_path3 = folder_paths.get_full_path("clip", clip_name3)
        clip_path4 = folder_paths.get_full_path("clip", clip_name4)
        clip_paths = (clip_path1, clip_path2, clip_path3, clip_path4)
        clip_type = getattr(comfy.sd.CLIPType, type.upper(), comfy.sd.CLIPType.STABLE_DIFFUSION)
        return (self.load_patcher(clip_paths, clip_type, self.load_data(clip_paths)),)

NODE_CLASS_MAPPINGS = {
    "UnetLoaderGGUF": UnetLoaderGGUF,
    "CLIPLoaderGGUF": CLIPLoaderGGUF,
    "DualCLIPLoaderGGUF": DualCLIPLoaderGGUF,
    "TripleCLIPLoaderGGUF": TripleCLIPLoaderGGUF,
    "QuadrupleCLIPLoaderGGUF": QuadrupleCLIPLoaderGGUF,
    "UnetLoaderGGUFAdvanced": UnetLoaderGGUFAdvanced,
}

