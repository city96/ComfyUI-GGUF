"""Benchmark GGUF and/or safetensors text encoders: load time, cold/warm encode speed,
and numerical accuracy (both input token embeddings and final conditioning output).

Examples:
    python tools/benchmark_te.py --model Qwen3-4B-UD-Q4_K_XL.gguf --clip-type lumina2
    python tools/benchmark_te.py --model Qwen3-4B-UD-Q4_K_XL.gguf qwen_3_4b_int8.safetensors --clip-type lumina2
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time


_DEFAULT_PROMPT = (
    "a serene mountain landscape at sunrise with golden light reflecting on a crystal clear lake"
)


def _worker(args):
    comfy_dir = os.path.abspath(args.comfy_dir)
    custom_nodes_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    pkg_name = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sys.path.insert(0, comfy_dir)
    sys.path.insert(0, custom_nodes_dir)

    if args.worker_mode in ("dynamic", "safetensors"):
        try:
            import comfy_aimdo.control
            comfy_aimdo.control.init()
        except Exception:
            if args.worker_mode == "dynamic":
                raise

    import importlib
    import torch
    import comfy.model_management
    import comfy.memory_management
    import comfy.model_patcher
    import comfy.sd

    if args.worker_mode == "dynamic":
        ok = comfy_aimdo.control.init_devices(
            d.index for d in comfy.model_management.get_all_torch_devices()
        )
        if not ok:
            raise RuntimeError("comfy_aimdo.control.init_devices() failed")
        comfy.memory_management.aimdo_enabled = True
        comfy.model_patcher.CoreModelPatcher = comfy.model_patcher.ModelPatcherDynamic
    elif args.worker_mode == "legacy":
        comfy.memory_management.aimdo_enabled = False
        comfy.model_patcher.CoreModelPatcher = comfy.model_patcher.ModelPatcher
    elif args.worker_mode == "safetensors":
        try:
            import comfy_aimdo.control
            if comfy_aimdo.control.init_devices(
                d.index for d in comfy.model_management.get_all_torch_devices()
            ):
                comfy.memory_management.aimdo_enabled = True
                comfy.model_patcher.CoreModelPatcher = comfy.model_patcher.ModelPatcherDynamic
        except Exception:
            pass

    if torch.cuda.is_available():
        torch.zeros(1, device="cuda").sum()
        torch.cuda.synchronize()

    clip_type = getattr(comfy.sd.CLIPType, args.clip_type.upper())

    t0 = time.perf_counter()
    if args.worker_mode == "safetensors":
        clip = comfy.sd.load_clip(
            ckpt_paths=[args.model],
            embedding_directory=None,
            clip_type=clip_type,
        )
    else:
        pkg = importlib.import_module(f"{pkg_name}.nodes")
        backend = "pytorch" if args.worker_triton == "off" else "auto"
        loader = pkg.CLIPLoaderGGUF()
        clip_data = loader.load_data([args.model], mmproj_path=args.mmproj, dequant_backend=backend)
        clip = loader.load_patcher([args.model], clip_type, clip_data, dequant_backend=backend)
    t_load = time.perf_counter() - t0

    tokens = clip.tokenize(args.prompt)

    # First (cold) encode
    t1 = time.perf_counter()
    cond = clip.encode_from_tokens(tokens)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_enc1 = time.perf_counter() - t1

    # Warm encodes (unhooked so timing is clean)
    warm_times = []
    for _ in range(max(1, args.runs)):
        tw = time.perf_counter()
        cond = clip.encode_from_tokens(tokens)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        warm_times.append(time.perf_counter() - tw)

    # Capture input token embeddings on one extra hooked pass
    captured_embed = []
    hooks = []
    for m in clip.cond_stage_model.modules():
        if isinstance(m, torch.nn.Embedding):
            def _hook(_mod, _inp, out):
                if isinstance(out, torch.Tensor):
                    captured_embed.append(out.detach().float().cpu())
            hooks.append(m.register_forward_hook(_hook))
    try:
        clip.encode_from_tokens(tokens)
    finally:
        for h in hooks:
            h.remove()

    embed_tensor = captured_embed[0] if captured_embed else None
    torch.save(
        {"cond": cond.detach().float().cpu(), "embed": embed_tensor},
        args.out_tensor,
    )
    result = {
        "mode": args.worker_mode,
        "triton": args.worker_triton,
        "model": os.path.basename(args.model),
        "patcher": type(clip.patcher).__name__,
        "load_s": t_load,
        "encode1_s": t_enc1,
        "encode_warm_s": sum(warm_times) / len(warm_times),
        "shape": list(cond.shape),
        "embed_shape": list(embed_tensor.shape) if embed_tensor is not None else None,
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(result, f)


def _run_subprocess(tag, mode, model_path, args, tmpdir, triton_mode="on"):
    out_json = os.path.join(tmpdir, f"{tag}.json")
    out_tensor = os.path.join(tmpdir, f"{tag}.pt")
    cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "--worker-mode", mode,
        "--worker-triton", triton_mode,
        "--model", model_path,
        "--clip-type", args.clip_type,
        "--mmproj", args.mmproj,
        "--prompt", args.prompt,
        "--runs", str(args.runs),
        "--comfy-dir", args.comfy_dir,
        "--out-json", out_json,
        "--out-tensor", out_tensor,
    ]
    label = mode if mode == "safetensors" else f"{mode}/triton={triton_mode}"
    print(f"Running [{label}] on {os.path.basename(model_path)} ...", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if not os.path.exists(out_json):
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise RuntimeError(f"Benchmark worker [{mode}] on {model_path} failed (exit={proc.returncode})")
    with open(out_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["tensor_path"] = out_tensor
    return data


def _accuracy(t_a, t_b):
    import torch.nn.functional as F
    if t_a is None or t_b is None:
        return None, None
    a = t_a.float().flatten()
    b = t_b.float().flatten()
    if a.shape != b.shape:
        return None, None
    max_abs = (a - b).abs().max().item()
    cos = F.cosine_similarity(a, b, dim=0).item()
    return max_abs, cos


def _fmt_acc(diff, cos, is_base=False):
    if is_base:
        return "baseline"
    if diff is None or cos is None:
        return "n/a"
    return f"{diff:.4f} / {cos:.6f}"


def _print_table(headers, rows):
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    fmt = "| " + " | ".join(f"{{:<{w}}}" for w in widths) + " |"
    print()
    print(fmt.format(*headers))
    print(sep)
    for r in rows:
        print(fmt.format(*r))
    print()


def _warm_os_cache(paths):
    for p in paths:
        if not p or not os.path.isfile(p):
            continue
        print(f"Pre-warming OS cache: {os.path.basename(p)} ...", flush=True)
        with open(p, "rb") as f:
            while f.read(64 * 1024 * 1024):
                pass


def main():
    default_comfy = os.path.abspath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
    )
    parser = argparse.ArgumentParser(
        description="Benchmark GGUF and/or safetensors text encoders (speed + embedding & output accuracy)."
    )
    parser.add_argument(
        "--model",
        nargs="+",
        required=True,
        help="One or more .gguf and/or .safetensors text encoder paths",
    )
    parser.add_argument("--clip-type", required=True, help="ComfyUI CLIPType (e.g. lumina2, moss_image, minimax, qwen_image)")
    parser.add_argument("--mmproj", default="auto", help="mmproj selector for GGUFs: auto, none, or path (default: auto)")
    parser.add_argument("--prompt", default=_DEFAULT_PROMPT, help="Prompt text to encode")
    parser.add_argument("--runs", type=int, default=2, help="Number of warm encode runs to average (default: 2)")
    parser.add_argument("--only-dynamic", action="store_true", help="Skip Legacy GGUFModelPatcher runs for GGUF models")
    parser.add_argument("--compare-triton", action="store_true", help="Compare Triton vs PyTorch fallback dequant for each GGUF")
    parser.add_argument("--no-triton", action="store_true", help="Disable Triton dequant kernels (force PyTorch fallback)")
    parser.add_argument("--warm-cache", action="store_true", help="Pre-read model files into OS RAM cache so all Enc 1 runs start on equal footing")
    parser.add_argument("--comfy-dir", default=default_comfy, help="Path to ComfyUI root directory")
    # Internal worker flags
    parser.add_argument("--worker-mode", choices=["dynamic", "legacy", "safetensors"], default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-triton", choices=["on", "off"], default="on", help=argparse.SUPPRESS)
    parser.add_argument("--out-json", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--out-tensor", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker_mode is not None:
        args.model = args.model[0]
        _worker(args)
        return

    import torch

    if args.warm_cache:
        cache_paths = list(args.model)
        if args.mmproj and os.path.isfile(args.mmproj):
            cache_paths.append(args.mmproj)
        _warm_os_cache(cache_paths)

    runs = []
    triton_default = "off" if args.no_triton else "on"
    with tempfile.TemporaryDirectory(prefix="gguf_bench_") as tmpdir:
        idx = 0
        for path in args.model:
            if path.lower().endswith(".gguf"):
                if args.compare_triton:
                    runs.append(_run_subprocess(f"run_{idx}_dyn_tr", "dynamic", path, args, tmpdir, triton_mode="on"))
                    idx += 1
                    runs.append(_run_subprocess(f"run_{idx}_dyn_pt", "dynamic", path, args, tmpdir, triton_mode="off"))
                    idx += 1
                else:
                    runs.append(_run_subprocess(f"run_{idx}_dyn", "dynamic", path, args, tmpdir, triton_mode=triton_default))
                    idx += 1
                if not args.only_dynamic:
                    runs.append(_run_subprocess(f"run_{idx}_leg", "legacy", path, args, tmpdir, triton_mode=triton_default))
                    idx += 1
            else:
                runs.append(_run_subprocess(f"run_{idx}_sft", "safetensors", path, args, tmpdir, triton_mode="on"))
                idx += 1

        tensors = [torch.load(r["tensor_path"], weights_only=True) for r in runs]

    # Pick baseline: first safetensors model if present, else PyTorch/Legacy fallback, else first run
    base_idx = next((i for i, r in enumerate(runs) if r["mode"] == "safetensors"), None)
    if base_idx is None and args.compare_triton:
        base_idx = next((i for i, r in enumerate(runs) if r["mode"] == "dynamic" and r.get("triton") == "off"), 0)
    elif base_idx is None:
        base_idx = next((i for i, r in enumerate(runs) if r["mode"] == "legacy"), 0)
    base_run = runs[base_idx]
    base_t = tensors[base_idx]

    def _mode_label(r):
        if r["mode"] == "safetensors":
            return "Safetensors"
        base_name = "GGUF Legacy" if r["mode"] == "legacy" else "GGUF Dynamic"
        if args.compare_triton or args.no_triton:
            return f"{base_name} ({'Triton' if r.get('triton') == 'on' else 'PyTorch'})"
        return base_name

    print(
        f"\nCLIPType: {args.clip_type} | Cond shape: {tuple(base_run['shape'])} | "
        f"Embed shape: {tuple(base_run['embed_shape']) if base_run['embed_shape'] else 'n/a'} | "
        f"Baseline: {base_run['model']} ({_mode_label(base_run)})"
    )

    headers = [
        "Model",
        "Mode",
        "Load (s)",
        "Enc 1 (s)",
        "Warm (s)",
        "vs Base",
        "Embed (MaxDiff / Cos)",
        "Cond (MaxDiff / Cos)",
    ]
    rows = []
    for i, (r, t) in enumerate(zip(runs, tensors)):
        is_base = (i == base_idx)
        speedup = base_run["encode_warm_s"] / r["encode_warm_s"] if r["encode_warm_s"] > 0 else 0.0
        emb_diff, emb_cos = _accuracy(t["embed"], base_t["embed"])
        cnd_diff, cnd_cos = _accuracy(t["cond"], base_t["cond"])
        rows.append([
            r["model"],
            _mode_label(r),
            f"{r['load_s']:.3f}",
            f"{r['encode1_s']:.3f}",
            f"{r['encode_warm_s']:.3f}",
            "1.00x" if is_base else f"{speedup:.2f}x",
            _fmt_acc(emb_diff, emb_cos, is_base),
            _fmt_acc(cnd_diff, cnd_cos, is_base),
        ])

    _print_table(headers, rows)


if __name__ == "__main__":
    main()
