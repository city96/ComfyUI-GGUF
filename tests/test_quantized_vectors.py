# With ComfyUI on PYTHONPATH, run from the parent of this checkout:
# python -m unittest ComfyUI-GGUF.tests.test_quantized_vectors
import tempfile
import unittest
from pathlib import Path

import gguf
import numpy as np
import torch

from ..dequant import is_quantized
from ..loader import gguf_sd_loader


class TestQuantizedVectors(unittest.TestCase):
    def test_loader_exposes_vector_values_but_leaves_matrices_packed(self):
        # A Q8_0 block stores 32 int8 values and one float16 scale.
        samples = np.arange(-16, 16, dtype=np.int8)
        block = np.concatenate([np.array([0.5], dtype=np.float16).view(np.uint8),
                                samples.view(np.uint8)])
        values = torch.from_numpy(samples.astype(np.float32)) * 0.5
        qtype = gguf.GGMLQuantizationType
        # Q6_K stores its fp16 scale at the end of each 256-element block.
        kblock = np.full(gguf.GGML_QUANT_SIZES[qtype.Q6_K][1], 0x11, dtype=np.uint8)
        kblock[-2:] = np.array([0.03125], dtype=np.float16).view(np.uint8)
        kvalues = torch.from_numpy(gguf.dequantize(kblock, qtype.Q6_K))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.gguf"
            writer = gguf.GGUFWriter(path, "flux")
            writer.add_tensor("norm.weight", block, raw_dtype=qtype.Q8_0)
            writer.add_tensor("k_vector", kblock, raw_dtype=qtype.Q6_K)
            writer.add_tensor("linear.weight", np.stack([block, block]), raw_dtype=qtype.Q8_0)
            writer.add_tensor("float_vector", values.numpy().astype(np.float16))
            writer.add_tensor("float32_vector", values.numpy())
            writer.add_tensor("int_vector", samples.astype(np.int32))
            writer.add_tensor("bf16_vector", gguf.quantize(values.numpy(), qtype.BF16),
                              raw_dtype=qtype.BF16)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            state, _ = gguf_sd_loader(path)

            norm = torch.nn.LayerNorm(32, elementwise_affine=True, bias=False)
            norm.load_state_dict({"weight": state["norm.weight"]})
            torch.testing.assert_close(norm.weight, values, rtol=0, atol=0)
            self.assertEqual(state["norm.weight"].dtype, torch.float32)
            self.assertEqual(tuple(state["norm.weight"].size()), (32,))

            torch.testing.assert_close(state["k_vector"], kvalues, rtol=0, atol=0)
            self.assertTrue(is_quantized(state["linear.weight"]))
            self.assertEqual(state["linear.weight"].dtype, torch.uint8)
            self.assertEqual(tuple(state["linear.weight"].size()), (2, 34))
            self.assertEqual(tuple(state["linear.weight"].shape), (2, 32))
            self.assertEqual(state["float_vector"].dtype, torch.float16)
            self.assertEqual(state["float32_vector"].dtype, torch.float32)
            self.assertEqual(state["int_vector"].dtype, torch.int32)
            torch.testing.assert_close(state["bf16_vector"], values, rtol=0, atol=0)
            del state  # Release memory-mapped tensors before unlinking on Windows.
