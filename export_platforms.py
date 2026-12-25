#!/usr/bin/env python3
"""Multi-platform exporter for Magenta RT 3 LoRA runs (Linux CUDA, Apple Silicon, stock hosts)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

import mrt_lora as L

PRESETS = {
    "mlx-8bit":    dict(bits=8,    group_size=64,   mode="live",   desc="8-bit live-strength .mlxfn (macOS Metal + Linux CUDA)"),
    "m4-4bit":     dict(bits=4,    group_size=32,   mode="live",   desc="4-bit live-strength .mlxfn (24 GB M4 / low-RAM Macs)"),
    "merged-8bit": dict(bits=8,    group_size=64,   mode="merged", desc="8-bit fully merged (incl. depth decoder; stock hosts)"),
    "merged-4bit": dict(bits=4,    group_size=32,   mode="merged", desc="4-bit fully merged (smallest, stock hosts)"),
    "cuda-bf16":   dict(bits=None, group_size=None, mode="live",   desc="Unquantized bf16 live-strength .mlxfn (RTX 5090)"),
    "adapters":    dict(bits=None, group_size=None, mode="bundle", desc="Portable bf16 adapters + config only (~75-150 MB)"),
}


def export_bundle(run_dir: Path, out_dir: Path, name: str) -> Path:
    dest = out_dir / f"{name}_adapters"
    dest.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    adapters = {k: v.astype(mx.bfloat16) for k, v in mx.load(str(run_dir / "adapters.safetensors")).items()}
    mx.save_safetensors(str(dest / "adapters.safetensors"), adapters)
    (dest / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (dest / "manifest.json").write_text(
        json.dumps(
            {
                "name": name,
                "format": "mrt3_lora_adapters_bf16",
                "mlx_version": mx.__version__,
                "rank": cfg["rank"],
                "alpha": cfg["alpha"],
                "steps": cfg["steps"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return dest


def export_mlxfn(
    run_dir: Path,
    out_dir: Path,
    name: str,
    preset_name: str,
    strength: float = 1.0,
    keep_depth_live: bool = False,
    quantize_codec: bool = False,
) -> Path:
    from magenta_rt.mlx import export as X

    spec = PRESETS[preset_name]
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    adapters = {k: v.astype(mx.bfloat16) for k, v in mx.load(str(run_dir / "adapters.safetensors")).items()}
    base_scale = cfg["alpha"] / cfg["rank"]

    orig_load, orig_quant = X.load_weights, X.quantize_model
    try:
        def load_with_lora(sampler, *args, **kw):
            orig_load(sampler, *args, **kw)
            net = L.Net(sampler.depthformer)
            scale = base_scale * strength if spec["mode"] == "merged" else base_scale
            L.add_lora(net, cfg["rank"], scale)
            net.update(tree_unflatten(list(adapters.items())))
            if spec["mode"] == "merged":
                # Merge ALL stacks (encoder + temporal + depth) -> zero runtime cost
                L.merge_lora(net)
            else:
                if not keep_depth_live:
                    depth = net.decoder.depth_body
                    depth.update(tree_unflatten([(k, v * 0) for k, v in tree_flatten(depth.trainable_parameters())]))
                    L.merge_lora(depth)
                if spec["bits"] is None:
                    # Unquantized bf16 live strength uses training-path hooks + _KNOB directly
                    L.live_strength(sampler)

        def quantize_then_lora(sampler, **kw):
            # Keep SpectroStream codec unquantized by default for cleaner acoustic sheen.
            target = sampler if quantize_codec else sampler.depthformer
            orig_quant(target, **kw)
            if spec["mode"] == "live":
                n = L.live_lora(L.Net(sampler.depthformer))
                L.live_strength(sampler)
                print(f"[{preset_name}] attached live LoRA to {n} quantized projections (quantize_codec={quantize_codec})")

        X.load_weights = load_with_lora
        X.quantize_model = quantize_then_lora
        L._lean_loader()

        out_dir.mkdir(parents=True, exist_ok=True)
        X.main(
            restore=True,
            model_name="mrt3_base",
            bits=spec["bits"],
            quantize_group_size=spec["group_size"],
            num_cfgs=0,
            logit_guidance=True,
            dad_alpha=True,
            output_tokens=True,
            output_name=name,
            output_dir=str(out_dir),
        )
    finally:
        X.load_weights, X.quantize_model = orig_load, orig_quant

    dest = out_dir / name
    state_path = dest / f"{name}_state.safetensors"
    arrays, meta = mx.load(str(state_path), return_metadata=True)
    mx.eval(arrays)
    extra_meta = {
        "export_preset": preset_name,
        "export_mlx_version": mx.__version__,
        "export_mode": spec["mode"],
    }
    if spec["mode"] == "live":
        assert arrays["state_0"].shape == (1,) and arrays["state_0"].item() == 1.0
        extra_meta["lora_strength_state"] = "0"
    else:
        extra_meta["lora_merged_strength"] = str(strength)

    tmp = state_path.with_name(f"{name}_state.tmp.safetensors")
    mx.save_safetensors(str(tmp), arrays, metadata={**meta, **extra_meta})
    tmp.replace(state_path)
    (dest / "lora.json").write_text(
        json.dumps(
            {
                **cfg,
                "export_preset": preset_name,
                "export_mode": spec["mode"],
                "export_bits": spec["bits"],
                "export_mlx_version": mx.__version__,
                "log": cfg.get("log", [])[-1:],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return dest


def deploy_ssh(local_dir: Path, remote_spec: str) -> None:
    """Sync exported model folder to a remote host, e.g. m4.local:~/Documents/Magenta/magenta-rt-v3/models."""
    host, _, remote_base = remote_spec.partition(":")
    if remote_base.startswith("~/"):
        mkdir_cmd = f"mkdir -p ~/{shlex.quote(remote_base[2:])}"
    elif remote_base == "~":
        mkdir_cmd = "mkdir -p ~"
    else:
        mkdir_cmd = f"mkdir -p {shlex.quote(remote_base)}"
    subprocess.run(["ssh", host, mkdir_cmd], check=True)
    subprocess.run(["rsync", "-avh", "--progress", str(local_dir), f"{remote_spec.rstrip('/')}/"], check=True)


def main() -> None:
    from magenta_rt import paths

    p = argparse.ArgumentParser(description="Export a trained Magenta RT 3 LoRA for multiple target platforms.")
    p.add_argument("run", type=Path, help="Run directory containing adapters.safetensors and config.json")
    p.add_argument("name", help="Base output model name (e.g. thomas_newman)")
    p.add_argument(
        "--targets",
        nargs="+",
        default=["mlx-8bit"],
        choices=list(PRESETS),
        help="One or more platform presets to export",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=paths.models_dir(),
        help="Output root (default: ~/Documents/Magenta/magenta-rt-v3/models)",
    )
    p.add_argument("--strength", type=float, default=1.0, help="Fixed strength for merged-* presets")
    p.add_argument(
        "--keep-depth-live",
        action="store_true",
        help="Keep depth-decoder LoRA live (slower on M4, fine on RTX 5090)",
    )
    p.add_argument(
        "--quantize-codec",
        action="store_true",
        help="Also quantize SpectroStream codec (default: keep codec unquantized for better audio quality)",
    )
    p.add_argument(
        "--deploy",
        default=None,
        help="Optional rsync target, e.g. m4.local:~/Documents/Magenta/magenta-rt-v3/models",
    )
    a = p.parse_args()

    for target in a.targets:
        out_name = a.name if len(a.targets) == 1 else f"{a.name}_{target.replace('-', '_')}"
        if target == "adapters":
            dest = export_bundle(a.run, a.out_dir, a.name)
        else:
            dest = export_mlxfn(
                a.run, a.out_dir, out_name, target, a.strength, a.keep_depth_live, a.quantize_codec
            )
        print(f"Exported {target} -> {dest}")
        if a.deploy:
            deploy_ssh(dest, a.deploy)


if __name__ == "__main__":
    main()
