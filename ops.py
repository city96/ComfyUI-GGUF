# (c) City96 || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
import dataclasses
import gguf
import torch
import logging

import comfy.ops
import comfy.lora
import comfy.model_management
from .dequant import dequantize_tensor, dequantize, dequantize_functions, is_quantized, is_torch_compatible, TRITON_AVAILABLE, _TRITON_DEQUANT_FUNCTIONS
from .triton_dequant import fused_ggml_gemv_triton
from .cuda_gemv import fused_ggml_gemv_cuda

try:
    import comfy.memory_management
    from comfy.quant_ops import QuantizedTensor, QuantizedLayout, register_layout_class, register_layout_op, _CK_AVAILABLE
except Exception:
    _CK_AVAILABLE = False
    QuantizedTensor = None
    QuantizedLayout = object
    register_layout_class = None
    register_layout_op = None

if _CK_AVAILABLE and QuantizedTensor is not None:
    class GGMLLayout(QuantizedLayout):
        @dataclasses.dataclass(frozen=True)
        class Params:
            orig_dtype: torch.dtype
            orig_shape: tuple
            tensor_type: object
            use_triton: bool = True
            transposed: bool = False

            def _tensor_fields(self):
                return []

            def to_device(self, device):
                return self

            def clone(self):
                return self

            def copy_from(self, src, non_blocking=False):
                object.__setattr__(self, "orig_dtype", src.orig_dtype)
                object.__setattr__(self, "orig_shape", src.orig_shape)
                object.__setattr__(self, "tensor_type", src.tensor_type)
                object.__setattr__(self, "use_triton", src.use_triton)
                object.__setattr__(self, "transposed", src.transposed)

        @classmethod
        def quantize(cls, tensor, **kwargs):
            raise NotImplementedError("GGMLLayout does not support runtime requantization")

        @classmethod
        def dequantize(cls, qdata, params):
            qtype = params.tensor_type
            dtype = params.orig_dtype
            raw_shape = (params.orig_shape[1], params.orig_shape[0]) if params.transposed else params.orig_shape
            if qtype in dequantize_functions:
                dequant_dtype = (
                    dtype
                    if (
                        params.use_triton
                        and qdata.is_cuda
                        and qtype in _TRITON_DEQUANT_FUNCTIONS
                        and dtype in (torch.float16, torch.bfloat16, torch.float32)
                    )
                    else None
                )
                out = dequantize(qdata, qtype, raw_shape, dtype=dequant_dtype, use_triton=params.use_triton)
                out = out if (dtype is None or out.dtype == dtype) else out.to(dtype)
            else:
                new = gguf.quants.dequantize(qdata.cpu().numpy(), qtype)
                out = torch.from_numpy(new).to(qdata.device, dtype=dtype)
            # QuantizedTensor.dequantize() applies the deferred transpose when params.transposed is True.
            return out

        @classmethod
        def get_plain_tensors(cls, qtensor):
            return (qtensor._qdata,)

        @classmethod
        def state_dict_tensors(cls, qdata, params):
            return {"weight": qdata}

    register_layout_class("GGMLLayout", GGMLLayout)

    def _fused_ggml_gemv(input_t, weight_t, bias=None):
        qdata = weight_t._qdata
        qtype = weight_t._params.tensor_type
        oshape = weight_t._params.orig_shape
        if weight_t._params.transposed:
            oshape = (oshape[1], oshape[0])
        out = fused_ggml_gemv_cuda(input_t, qdata, qtype, oshape, bias=bias)
        if out is not None:
            return out
        return fused_ggml_gemv_triton(input_t, qdata, qtype, oshape, bias=bias)

    def _try_ggml_linear(input_t, weight_t, bias_t=None):
        if (
            isinstance(weight_t, QuantizedTensor)
            and weight_t._layout_cls == "GGMLLayout"
            and weight_t._params.use_triton
        ):
            out = _fused_ggml_gemv(input_t, weight_t, bias=bias_t)
            if out is not None:
                return out
            # For huge vocab heads (e.g. MTP verify M=2..8 on 248k lm_head), run
            # per-token fused GEMV to avoid a 2-4 GB dense dequant + VBAR eviction.
            oshape = weight_t._params.orig_shape
            if weight_t._params.transposed:
                oshape = (oshape[1], oshape[0])
            if len(oshape) == 2 and oshape[0] >= 65536 and input_t.shape[-1] == oshape[1]:
                m = input_t.numel() // oshape[1]
                if 2 <= m <= 8:
                    flat = input_t.reshape(m, oshape[1])
                    rows = []
                    for i in range(m):
                        r = _fused_ggml_gemv(flat[i:i + 1], weight_t, bias=bias_t)
                        if r is None:
                            rows = None
                            break
                        rows.append(r)
                    if rows is not None:
                        return torch.cat(rows, dim=0).reshape(*input_t.shape[:-1], oshape[0])
        return None

    @register_layout_op(torch.ops.aten.t.default, GGMLLayout)
    def _ggml_aten_t(qt, args, kwargs):
        t = args[0]
        if isinstance(t, QuantizedTensor) and t._layout_cls == "GGMLLayout" and len(t._params.orig_shape) == 2:
            old = t._params
            new_params = dataclasses.replace(
                old,
                orig_shape=(old.orig_shape[1], old.orig_shape[0]),
                transposed=not old.transposed,
            )
            return QuantizedTensor(t._qdata, "GGMLLayout", new_params)
        return QuantizedTensor._dequant_and_fallback(torch.ops.aten.t.default, args, kwargs)

    @register_layout_op(torch.ops.aten.linear.default, GGMLLayout)
    def _ggml_aten_linear(qt, args, kwargs):
        input_t = args[0]
        weight_t = args[1]
        bias_t = args[2] if len(args) > 2 else kwargs.get("bias", None)
        if not (isinstance(weight_t, QuantizedTensor) and weight_t._params.transposed):
            out = _try_ggml_linear(input_t, weight_t, bias_t)
            if out is not None:
                return out
        return QuantizedTensor._dequant_and_fallback(torch.ops.aten.linear.default, args, kwargs)

    @register_layout_op(torch.ops.aten.mm.default, GGMLLayout)
    def _ggml_aten_mm(qt, args, kwargs):
        a, b = args[0], args[1]
        if isinstance(b, QuantizedTensor) and b._layout_cls == "GGMLLayout" and b._params.transposed:
            out = _try_ggml_linear(a, b, None)
            if out is not None:
                return out
        return QuantizedTensor._dequant_and_fallback(torch.ops.aten.mm.default, args, kwargs)

    @register_layout_op(torch.ops.aten.addmm.default, GGMLLayout)
    def _ggml_aten_addmm(qt, args, kwargs):
        bias, a, b = args[0], args[1], args[2]
        if isinstance(b, QuantizedTensor) and b._layout_cls == "GGMLLayout" and b._params.transposed:
            out = _try_ggml_linear(a, b, bias)
            if out is not None:
                return out
        return QuantizedTensor._dequant_and_fallback(torch.ops.aten.addmm.default, args, kwargs)
else:
    GGMLLayout = None
    _fused_ggml_gemv = None


def _is_ggml_qt(tensor):
    return (
        QuantizedTensor is not None
        and GGMLLayout is not None
        and isinstance(tensor, QuantizedTensor)
        and tensor._layout_cls == "GGMLLayout"
    )


def can_use_dynamic_vram():
    return (
        _CK_AVAILABLE
        and GGMLLayout is not None
        and getattr(comfy.memory_management, "aimdo_enabled", False)
    )


def resolve_use_triton(dequant_backend="auto"):
    if dequant_backend == "pytorch":
        return False
    if dequant_backend == "triton":
        if not TRITON_AVAILABLE:
            raise RuntimeError("dequant_backend='triton' requested, but Triton is not installed.")
        return True
    return TRITON_AVAILABLE


def convert_sd_for_dynamic_vram(sd, default_dtype=torch.float16, use_triton=True):
    """Wrap GGMLTensor weights in QuantizedTensor(GGMLLayout) so ComfyUI's
    ModelPatcherDynamic / comfy_aimdo can page, pin, and async-prefetch them natively."""
    out = {}
    for k, v in sd.items():
        if isinstance(v, GGMLTensor):
            qtype = getattr(v, "tensor_type", None)
            raw = torch.Tensor(v.data)
            if qtype in (None, gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
                out[k] = raw
            elif qtype == gguf.GGMLQuantizationType.BF16:
                out[k] = raw.view(torch.bfloat16).reshape(v.tensor_shape)
            else:
                params = GGMLLayout.Params(
                    orig_dtype=default_dtype,
                    orig_shape=tuple(v.tensor_shape),
                    tensor_type=qtype,
                    use_triton=use_triton,
                )
                out[k] = QuantizedTensor(raw, "GGMLLayout", params)
        else:
            out[k] = v
    return out

def chained_hasattr(obj, chained_attr):
    probe = obj
    for attr in chained_attr.split('.'):
        if hasattr(probe, attr):
            probe = getattr(probe, attr)
        else:
            return False
    return True

# A bakcward and forward compatible way to get `torch.compiler.disable`.
def get_torch_compiler_disable_decorator():
    def dummy_decorator(*args, **kwargs):
        def noop(x):
            return x
        return noop

    from packaging import version

    if not chained_hasattr(torch, "compiler.disable"):
        logging.info("ComfyUI-GGUF: Torch too old for torch.compile - bypassing")
        return dummy_decorator # torch too old
    elif version.parse(torch.__version__) >= version.parse("2.8"):
        logging.info("ComfyUI-GGUF: Allowing full torch compile")
        return dummy_decorator # torch compile works
    if chained_hasattr(torch, "_dynamo.config.nontraceable_tensor_subclasses"):
        logging.info("ComfyUI-GGUF: Allowing full torch compile (nightly)")
        return dummy_decorator # torch compile works, nightly before 2.8 release
    else:
        logging.info("ComfyUI-GGUF: Partial torch compile only, consider updating pytorch")
        return torch.compiler.disable

torch_compiler_disable = get_torch_compiler_disable_decorator()

class GGMLTensor(torch.Tensor):
    """
    Main tensor-like class for storing quantized weights
    """
    def __init__(self, *args, tensor_type, tensor_shape, patches=[], **kwargs):
        super().__init__()
        self.tensor_type = tensor_type
        self.tensor_shape = tensor_shape
        self.patches = patches

    def __new__(cls, *args, tensor_type, tensor_shape, patches=[], **kwargs):
        return super().__new__(cls, *args, **kwargs)

    def to(self, *args, **kwargs):
        new = super().to(*args, **kwargs)
        new.tensor_type = getattr(self, "tensor_type", None)
        new.tensor_shape = getattr(self, "tensor_shape", new.data.shape)
        new.patches = getattr(self, "patches", []).copy()
        return new

    def clone(self, *args, **kwargs):
        return self

    def detach(self, *args, **kwargs):
        return self

    def copy_(self, *args, **kwargs):
        # fixes .weight.copy_ in comfy/clip_model/CLIPTextModel
        try:
            return super().copy_(*args, **kwargs)
        except Exception as e:
            logging.warning(f"ignoring 'copy_' on tensor: {e}")

    def new_empty(self, size, *args, **kwargs):
        # Intel Arc fix, ref#50
        new_tensor = super().new_empty(size, *args, **kwargs)
        return GGMLTensor(
                new_tensor,
                tensor_type = getattr(self, "tensor_type", None),
                tensor_shape = size,
                patches = getattr(self, "patches", []).copy()
        )

    @property
    def shape(self):
        if not hasattr(self, "tensor_shape"):
            self.tensor_shape = self.size()
        return self.tensor_shape

class GGMLLayer(torch.nn.Module):
    """
    This (should) be responsible for de-quantizing on the fly
    """
    comfy_cast_weights = True
    dequant_dtype = None
    patch_dtype = None
    use_triton = True
    largest_layer = False
    torch_compatible_tensor_types = {None, gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16}

    def is_ggml_quantized(self, *, weight=None, bias=None):
        if weight is None:
            weight = self.weight
        if bias is None:
            bias = self.bias
        return is_quantized(weight) or is_quantized(bias)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        weight, bias = state_dict.get(f"{prefix}weight"), state_dict.get(f"{prefix}bias")
        # NOTE: using modified load for linear due to not initializing on creation, see GGMLOps todo
        if self.is_ggml_quantized(weight=weight, bias=bias) or _is_ggml_qt(weight) or _is_ggml_qt(bias) or isinstance(self, torch.nn.Linear):
            return self.ggml_load_from_state_dict(state_dict, prefix, *args, **kwargs)
        # Not strictly required, but fixes embedding shape mismatch. Threshold set in loader.py
        if isinstance(self, torch.nn.Embedding) and self.weight.shape[0] >= (64 * 1024):
            return self.ggml_load_from_state_dict(state_dict, prefix, *args, **kwargs)
        return super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def ggml_load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        prefix_len = len(prefix)
        for k,v in state_dict.items():
            if k[prefix_len:] == "weight":
                self.weight = torch.nn.Parameter(v, requires_grad=False)
                if not _is_ggml_qt(v) and not is_quantized(v):
                    self.weight_comfy_model_dtype = v.dtype
            elif k[prefix_len:] == "bias" and v is not None:
                self.bias = torch.nn.Parameter(v, requires_grad=False)
                if not _is_ggml_qt(v) and not is_quantized(v):
                    self.bias_comfy_model_dtype = v.dtype
            else:
                unexpected_keys.append(k)

        # For Linear layer with missing weight
        if self.weight is None and isinstance(self, torch.nn.Linear):
            if can_use_dynamic_vram():
                v = torch.empty((self.out_features, self.in_features), dtype=torch.float16, device="meta")
                self.weight_comfy_model_dtype = torch.float16
            else:
                v = torch.zeros((self.out_features, self.in_features), dtype=torch.float16)
            self.weight = torch.nn.Parameter(v, requires_grad=False)
            missing_keys.append(prefix+"weight")

        # for vram estimation (TODO: less fragile logic?)
        if getattr(self.weight, "is_largest_weight", False):
            self.largest_layer = True

    def _save_to_state_dict(self, *args, **kwargs):
        if self.is_ggml_quantized():
            return self.ggml_save_to_state_dict(*args, **kwargs)
        return super()._save_to_state_dict(*args, **kwargs)

    def ggml_save_to_state_dict(self, destination, prefix, keep_vars):
        # This is a fake state dict for vram estimation
        weight = torch.zeros_like(self.weight, device=torch.device("meta"))
        destination[prefix + "weight"] = weight
        if self.bias is not None:
            bias = torch.zeros_like(self.bias, device=torch.device("meta"))
            destination[prefix + "bias"] = bias

        # Take into account space required for dequantizing the largest tensor
        if self.largest_layer and not (isinstance(self, torch.nn.Embedding) and not getattr(self.weight, "patches", None)):
            shape = getattr(self.weight, "tensor_shape", self.weight.shape)
            dtype = self.dequant_dtype if self.dequant_dtype and self.dequant_dtype != "target" else torch.float16
            temp = torch.empty(*shape, device=torch.device("meta"), dtype=dtype)
            destination[prefix + "temp.weight"] = temp

        return
        # This would return the dequantized state dict
        destination[prefix + "weight"] = self.get_weight(self.weight)
        if bias is not None:
            destination[prefix + "bias"] = self.get_weight(self.bias)

    def get_weight(self, tensor, dtype):
        if tensor is None:
            return

        # consolidate and load patches to GPU in async
        patch_list = []
        device = tensor.device
        for patches, key in getattr(tensor, "patches", []):
            patch_list += move_patch_to_device(patches, device)

        # dequantize tensor while patches load
        weight = dequantize_tensor(tensor, dtype, self.dequant_dtype, use_triton=self.use_triton)

        # prevent propagating custom tensor class
        if isinstance(weight, GGMLTensor):
            weight = torch.Tensor(weight)

        # apply patches
        if len(patch_list) > 0:
            if self.patch_dtype is None:
                weight = comfy.lora.calculate_weight(patch_list, weight, key)
            else:
                # for testing, may degrade image quality
                patch_dtype = dtype if self.patch_dtype == "target" else self.patch_dtype
                weight = comfy.lora.calculate_weight(patch_list, weight, key, patch_dtype)
        return weight

    @torch_compiler_disable()
    def cast_bias_weight(s, input=None, dtype=None, device=None, bias_dtype=None):
        if input is not None:
            if dtype is None:
                dtype = getattr(input, "dtype", torch.float32)
            if bias_dtype is None:
                bias_dtype = dtype
            if device is None:
                device = input.device

        bias = None
        non_blocking = comfy.model_management.device_supports_non_blocking(device)
        if s.bias is not None:
            bias_tensor = s.bias if s.bias.device == device else s.bias.to(device, non_blocking=non_blocking)
            bias = s.get_weight(bias_tensor, dtype)
            bias = comfy.ops.cast_to(bias, bias_dtype, device, non_blocking=non_blocking, copy=False)

        weight_tensor = s.weight if s.weight.device == device else s.weight.to(device, non_blocking=non_blocking)
        weight = s.get_weight(weight_tensor, dtype)
        weight = comfy.ops.cast_to(weight, dtype, device, non_blocking=non_blocking, copy=False)
        return weight, bias

    def forward_comfy_cast_weights(self, input, *args, **kwargs):
        if self.is_ggml_quantized():
            out = self.forward_ggml_cast_weights(input, *args, **kwargs)
        else:
            out = super().forward_comfy_cast_weights(input, *args, **kwargs)

        # non-ggml forward might still propagate custom tensor class
        if isinstance(out, GGMLTensor):
            out = torch.Tensor(out)
        return out

    def forward_ggml_cast_weights(self, input):
        raise NotImplementedError

class GGMLOps(comfy.ops.manual_cast):
    """
    Dequantize weights on the fly before doing the compute
    """
    class Linear(GGMLLayer, comfy.ops.manual_cast.Linear):
        comfy_force_forward = True

        def __init__(self, in_features, out_features, bias=True, device=None, dtype=None):
            torch.nn.Module.__init__(self)
            # TODO: better workaround for reserved memory spike on windows
            # Issue is with `torch.empty` still reserving the full memory for the layer
            # Windows doesn't over-commit memory so without this 24GB+ of pagefile is used
            self.in_features = in_features
            self.out_features = out_features
            self.weight = None
            self.bias = None
            self.weight_comfy_model_dtype = dtype
            self.bias_comfy_model_dtype = dtype

        def forward_comfy_cast_weights(self, input):
            if (
                input.shape[-1] == self.in_features
                and 1 <= (input.numel() // self.in_features) <= 8
                and _is_ggml_qt(self.weight)
                and self.weight._params.use_triton
            ):
                with comfy.ops.CastBiasWeightContext(
                    self, input, dtype=self.weight.dtype, bias_dtype=input.dtype, offloadable=True
                ) as (weight, bias):
                    if _is_ggml_qt(weight):
                        out = _fused_ggml_gemv(input, weight, bias=bias)
                        if out is not None:
                            return out
                        weight = weight.to(dtype=input.dtype).dequantize()
                    return torch.nn.functional.linear(input, weight, bias)
            return super().forward_comfy_cast_weights(input)

        def forward_ggml_cast_weights(self, input):
            weight, bias = self.cast_bias_weight(input)
            return torch.nn.functional.linear(input, weight, bias)

    class Conv2d(GGMLLayer, comfy.ops.manual_cast.Conv2d):
        def forward_ggml_cast_weights(self, input):
            weight, bias = self.cast_bias_weight(input)
            return self._conv_forward(input, weight, bias)

    class Embedding(GGMLLayer, comfy.ops.manual_cast.Embedding):
        def keep_on_cpu(self):
            if self.weight is None:
                return False
            if _is_ggml_qt(self.weight):
                if self.max_norm is not None:
                    return False
                oshape = self.weight._params.orig_shape
                qdata = self.weight._qdata
                return len(oshape) == 2 and oshape[0] >= (64 * 1024) and qdata.ndim == 2 and qdata.shape[0] == oshape[0]
            if not self.is_ggml_quantized():
                return False
            if getattr(self.weight, "patches", None) or self.max_norm is not None:
                return False
            oshape = getattr(self.weight, "tensor_shape", self.weight.shape)
            return (
                len(oshape) == 2
                and oshape[0] >= (64 * 1024)
                and self.weight.data.ndim == 2
                and self.weight.data.shape[0] == oshape[0]
            )

        def _apply(self, fn, recurse=True):
            if self.keep_on_cpu():
                return self
            return super()._apply(fn, recurse=recurse)

        def host_rows(self, input, out_dtype=None):
            if _is_ggml_qt(self.weight):
                return self.forward_comfy_cast_weights(input, out_dtype=out_dtype)
            return super().host_rows(input, out_dtype=out_dtype)

        def forward_comfy_cast_weights(self, input, out_dtype=None):
            if (
                _is_ggml_qt(self.weight)
                and self.max_norm is None
                and not getattr(self, "weight_function", None)
                and getattr(self, "weight_lowvram_function", None) is None
            ):
                qdata = self.weight._qdata
                params = self.weight._params
                oshape = params.orig_shape
                if len(oshape) == 2 and qdata.ndim == 2 and qdata.shape[0] == oshape[0]:
                    if qdata.device == input.device:
                        rows = qdata[input]
                    else:
                        non_blocking = comfy.model_management.device_supports_non_blocking(input.device)
                        rows = qdata[input.to(qdata.device)].to(input.device, non_blocking=non_blocking)
                    target_dtype = out_dtype if out_dtype is not None else torch.float32
                    row_params = GGMLLayout.Params(
                        orig_dtype=target_dtype,
                        orig_shape=(*input.shape, oshape[1]),
                        tensor_type=params.tensor_type,
                        use_triton=params.use_triton,
                    )
                    return GGMLLayout.dequantize(rows, row_params)
            return super().forward_comfy_cast_weights(input, out_dtype=out_dtype)

        def forward_ggml_cast_weights(self, input, out_dtype=None):
            output_dtype = out_dtype
            if self.weight.dtype == torch.float16 or self.weight.dtype == torch.bfloat16:
                out_dtype = None
            patches = getattr(self.weight, "patches", None)
            oshape = getattr(self.weight, "tensor_shape", self.weight.shape)
            if (
                not patches
                and self.max_norm is None
                and len(oshape) == 2
                and self.weight.data.ndim == 2
                and self.weight.data.shape[0] == oshape[0]
            ):
                if self.weight.device == input.device:
                    rows = self.weight.data[input]
                else:
                    non_blocking = comfy.model_management.device_supports_non_blocking(input.device)
                    rows = self.weight.data[input.to(self.weight.device)].to(input.device, non_blocking=non_blocking)
                target_dtype = output_dtype if output_dtype is not None else (out_dtype if out_dtype is not None else torch.float32)
                row_tensor = GGMLTensor(
                    rows,
                    tensor_type=self.weight.tensor_type,
                    tensor_shape=torch.Size((*input.shape, oshape[1])),
                )
                out = dequantize_tensor(row_tensor, target_dtype, self.dequant_dtype, use_triton=self.use_triton)
                if isinstance(out, GGMLTensor):
                    out = torch.Tensor(out)
                return out.to(dtype=output_dtype) if output_dtype is not None and out.dtype != output_dtype else out

            weight, _bias = self.cast_bias_weight(self, device=input.device, dtype=out_dtype)
            return torch.nn.functional.embedding(
                input, weight, self.padding_idx, self.max_norm, self.norm_type, self.scale_grad_by_freq, self.sparse
            ).to(dtype=output_dtype)

    class LayerNorm(GGMLLayer, comfy.ops.manual_cast.LayerNorm):
        def forward_ggml_cast_weights(self, input):
            if self.weight is None:
                return super().forward_comfy_cast_weights(input)
            weight, bias = self.cast_bias_weight(input)
            return torch.nn.functional.layer_norm(input, self.normalized_shape, weight, bias, self.eps)

    class GroupNorm(GGMLLayer, comfy.ops.manual_cast.GroupNorm):
        def forward_ggml_cast_weights(self, input):
            weight, bias = self.cast_bias_weight(input)
            return torch.nn.functional.group_norm(input, self.num_groups, weight, bias, self.eps)


class GGMLOpsPyTorch(GGMLOps):
    """GGMLOps variant with Triton dequantization disabled per model."""
    class Linear(GGMLOps.Linear):
        use_triton = False

    class Conv2d(GGMLOps.Conv2d):
        use_triton = False

    class Embedding(GGMLOps.Embedding):
        use_triton = False

    class LayerNorm(GGMLOps.LayerNorm):
        use_triton = False

    class GroupNorm(GGMLOps.GroupNorm):
        use_triton = False


def get_ggml_ops(use_triton=True):
    return GGMLOps if use_triton else GGMLOpsPyTorch

def move_patch_to_device(item, device):
    if isinstance(item, torch.Tensor):
        return item.to(device, non_blocking=True)
    elif isinstance(item, tuple):
        return tuple(move_patch_to_device(x, device) for x in item)
    elif isinstance(item, list):
        return [move_patch_to_device(x, device) for x in item]
    else:
        return item
