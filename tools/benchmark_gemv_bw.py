"""Benchmark NVRTC CUDA __dp4a GEMV effective memory bandwidth (GB/s).

Usage:
    # Synthetic representative shapes (Q4_K, Q5_K, Q6_K, Q6_K lm_head, Q8_0, IQ4_XS):
    python tools/benchmark_gemv_bw.py

    # Real GGUF model (all supported 2D quantized linear layers + tied/untied lm_head):
    python tools/benchmark_gemv_bw.py path/to/model.gguf
"""

import argparse
import os
import random
import statistics
import sys
from collections import defaultdict

import gguf
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import cuda_gemv

DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}

SYNTHETIC_SHAPES = [
    ("Q4_K",      gguf.GGMLQuantizationType.Q4_K,   144, 256, 12288,  4096),
    ("Q5_K",      gguf.GGMLQuantizationType.Q5_K,   176, 256, 12288,  4096),
    ("Q6_K",      gguf.GGMLQuantizationType.Q6_K,   210, 256, 12288,  4096),
    ("Q6_K_head", gguf.GGMLQuantizationType.Q6_K,   210, 256, 248320, 4096),
    ("Q8_0",      gguf.GGMLQuantizationType.Q8_0,    34,  32, 12288,  4096),
    ("IQ4_XS",    gguf.GGMLQuantizationType.IQ4_XS, 136, 256, 12288,  4096),
]


def _check_out(out, M, N, label):
    assert out is not None, f"CUDA GEMV returned None for {label} M={M}"
    assert out.shape == (M, N), f"Expected shape {(M, N)}, got {tuple(out.shape)} for {label}"


def bench_synthetic(batches, dtype, use_graph, runs):
    header_cols = [f"M={m:>d}".rjust(20) for m in batches]
    print(f"{'Layer':10s} {'Weight':>8s} | {' | '.join(header_cols)}")
    print("-" * (22 + 23 * len(batches)))

    for label, qtype, bsz, qk, N, K in SYNTHETIC_SHAPES:
        nb = K // qk
        w_bytes = N * nb * bsz
        qdata = torch.randint(0, 256, (N, nb * bsz), dtype=torch.uint8, device="cuda")
        iters = 10 if N > 50000 else 50
        cols = []
        for M in batches:
            x = torch.randn((M, K), dtype=dtype, device="cuda") * 0.1
            for _ in range(5):
                out = cuda_gemv.fused_ggml_gemv_cuda(x, qdata, qtype, (N, K))
                _check_out(out, M, N, label)
            torch.cuda.synchronize()

            vals = []
            if use_graph:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    for _ in range(iters):
                        out_g = cuda_gemv.fused_ggml_gemv_cuda(x, qdata, qtype, (N, K))
                for _ in range(3):
                    g.replay()
                torch.cuda.synchronize()
                for _ in range(runs):
                    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s.record()
                    g.replay()
                    e.record()
                    torch.cuda.synchronize()
                    _check_out(out_g, M, N, label)
                    vals.append(s.elapsed_time(e) / iters)
                del g, out_g
            else:
                for _ in range(runs):
                    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s.record()
                    for _ in range(iters):
                        out = cuda_gemv.fused_ggml_gemv_cuda(x, qdata, qtype, (N, K))
                        _check_out(out, M, N, label)
                    e.record()
                    torch.cuda.synchronize()
                    vals.append(s.elapsed_time(e) / iters)

            med = statistics.median(vals)
            gbps = (w_bytes / 1e9) / (med / 1e3)
            cols.append(f"{med:6.3f}ms ({gbps:5.1f}GB/s)")
        print(f"{label:10s} {w_bytes / 1e6:6.1f}MB | {' | '.join(cols)}")


def bench_gguf_file(model_path, batches, dtype, use_graph, runs):
    print(f"Model: {model_path}\n")
    reader = gguf.GGUFReader(model_path)

    layers = []
    by_qtype = defaultdict(list)
    skipped = defaultdict(int)
    has_output = any(t.name == "output.weight" for t in reader.tensors)
    total_bytes = 0

    for t in reader.tensors:
        # Include output.weight; if tied (no output.weight), include token_embd.weight as lm_head.
        if t.name == "token_embd.weight" and has_output:
            continue
        if t.tensor_type not in cuda_gemv._QTYPE_META:
            if t.tensor_type not in (
                gguf.GGMLQuantizationType.F32,
                gguf.GGMLQuantizationType.F16,
                gguf.GGMLQuantizationType.BF16,
            ):
                skipped[t.tensor_type.name] += 1
            continue
        if len(t.shape) != 2:
            continue
        K, N = int(t.shape[0]), int(t.shape[1])
        block_size = cuda_gemv._QTYPE_META[t.tensor_type][3]
        if K % block_size != 0:
            skipped[f"{t.tensor_type.name}(K={K})"] += 1
            continue
        raw = torch.from_numpy(t.data.copy()).to(device="cuda", dtype=torch.uint8)
        entry = (t.name, raw, t.tensor_type, (N, K), raw.numel())
        layers.append(entry)
        by_qtype[t.tensor_type.name].append(entry)
        total_bytes += raw.numel()

    print(f"Loaded {len(layers)} quantized 2D layers (incl. lm_head) onto CUDA: {total_bytes / 1e9:.3f} GB total")
    if skipped:
        print(f"Skipped unsupported/unaligned qtypes: {dict(skipped)}")

    unique_K = sorted({shape[1] for _, _, _, shape, _ in layers})
    rng = random.Random(42)

    for M in batches:
        xs = {K: torch.randn((M, K), dtype=dtype, device="cuda") * 0.1 for K in unique_K}

        # Warmup all layers with assertion
        for name, raw, qtype, shape, _ in layers:
            out = cuda_gemv.fused_ggml_gemv_cuda(xs[shape[1]], raw, qtype, shape)
            _check_out(out, M, shape[0], name)
        torch.cuda.synchronize()

        subsets = {"FULL": layers}
        for qname in sorted(by_qtype):
            subsets[qname] = by_qtype[qname]

        graphs = {}
        graph_outs = {}
        if use_graph:
            for key, sub in subsets.items():
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    outs = [cuda_gemv.fused_ggml_gemv_cuda(xs[shape[1]], raw, qtype, shape) for _, raw, qtype, shape, _ in sub]
                for _ in range(3):
                    g.replay()
                graphs[key] = g
                graph_outs[key] = outs
            torch.cuda.synchronize()

        schedule = list(subsets.keys()) * runs
        rng.shuffle(schedule)
        timings = defaultdict(list)

        for key in schedule:
            sub = subsets[key]
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            if use_graph:
                graphs[key].replay()
            else:
                for name, raw, qtype, shape, _ in sub:
                    out = cuda_gemv.fused_ggml_gemv_cuda(xs[shape[1]], raw, qtype, shape)
                    _check_out(out, M, shape[0], name)
            e.record()
            torch.cuda.synchronize()
            if use_graph:
                for (name, _, _, shape, _), out in zip(sub, graph_outs[key]):
                    _check_out(out, M, shape[0], name)
            timings[key].append(s.elapsed_time(e))

        full_med = statistics.median(timings["FULL"])
        full_min, full_max = min(timings["FULL"]), max(timings["FULL"])
        full_gbps = (total_bytes / 1e9) / (full_med / 1e3)
        max_steps = 1000.0 / full_med
        mode_tag = "CUDA Graph" if use_graph else "Eager"

        print(
            f"\n=== M={M} [{mode_tag}, {runs} randomized runs] "
            f"full={full_med:.2f}ms (min={full_min:.2f}, max={full_max:.2f}) "
            f"=> {full_gbps:.1f} GB/s | ceiling={max_steps:.1f} steps/s ==="
        )
        for qname in sorted(by_qtype):
            qbytes = sum(e[4] for e in by_qtype[qname])
            qmed = statistics.median(timings[qname])
            qmin, qmax = min(timings[qname]), max(timings[qname])
            qbw = (qbytes / 1e9) / (qmed / 1e3)
            print(
                f"  {qname:8s}: {len(by_qtype[qname]):3d}L | {qbytes / 1e6:6.1f} MB | "
                f"med={qmed:6.2f}ms (min={qmin:5.2f}, max={qmax:5.2f}) | {qbw:5.1f} GB/s"
            )

        graphs.clear()
        graph_outs.clear()


def main():
    parser = argparse.ArgumentParser(description="Benchmark ComfyUI-GGUF CUDA __dp4a GEMV bandwidth (GB/s)")
    parser.add_argument("model", nargs="?", help="Path to a .gguf file (omit for synthetic shapes)")
    parser.add_argument("--batches", default="1,4,8", help="Comma-separated M batch sizes (default: 1,4,8)")
    parser.add_argument("--dtype", default="bf16", choices=list(DTYPE_MAP.keys()), help="Activation dtype (default: bf16)")
    parser.add_argument("--runs", type=int, default=10, help="Timed runs per measurement (default: 10)")
    parser.add_argument("--eager", action="store_true", help="Disable CUDA Graph capture (measure eager Python loop)")
    args = parser.parse_args()

    batches = [int(x.strip()) for x in args.batches.split(",") if x.strip()]
    dtype = DTYPE_MAP[args.dtype]
    use_graph = not args.eager

    print(f"GPU:   {torch.cuda.get_device_name(0)} (dtype={args.dtype}, mode={'cuda_graph' if use_graph else 'eager'})")
    if args.model:
        bench_gguf_file(args.model, batches, dtype, use_graph, args.runs)
    else:
        print()
        bench_synthetic(batches, dtype, use_graph, args.runs)


if __name__ == "__main__":
    main()
