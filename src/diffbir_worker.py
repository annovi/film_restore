#!/usr/bin/env python3
"""
Run DiffBIR in an isolated process with cwd = DiffBIR repo (configs + weights layout).

Default checkpoints use DiffBIR **v2.1** (SD weights from `lxq007/DiffBIR-v2` on Hugging Face — no
`stabilityai` gated repo). For **v2** (`--version-override v2`) you need HF access to
`stabilityai/stable-diffusion-2-1-base` or a local `.ckpt`.

Fidelity presets: conservative CFG, `noise` start (v2.1 does not support `cond` start per upstream docs).

Usage:
  python diffbir_worker.py --diffbir-repo /path/to/DiffBIR \\
      --input-dir /tmp/in --output-dir /tmp/out --device mps --fidelity high
"""
from __future__ import annotations

import argparse
import os
import sys
from argparse import Namespace
from pathlib import Path


def _check_device(device: str) -> str:
    import torch

    if device == "cuda":
        if not torch.cuda.is_available():
            print("CUDA not available; falling back to CPU.")
            return "cpu"
    elif device == "mps":
        if not torch.backends.mps.is_available():
            print("MPS not available; falling back to CPU.")
            return "cpu"
    return device


def _build_namespace(worker_args: argparse.Namespace) -> Namespace:
    """Map CLI to DiffBIR inference Namespace (includes undocumented g_* used when guidance=True)."""
    fid = worker_args.fidelity
    # v2.1: SD base ckpt is on lxq007/DiffBIR-v2 (public). v2 needs stabilityai gated repo → 404/401 for many users.
    if fid == "high":
        version = "v2.1"
        sampler = "edm_dpm++_3m_sde"
        steps = worker_args.steps if worker_args.steps else 50
        cfg_scale = 6.0
        start_point_type = "noise"
        guidance = worker_args.guidance if worker_args.guidance is not None else True
        g_scale = 0.35
        pos_prompt = ""
        neg_prompt = (
            "low quality, blurry, low-resolution, noisy, unsharp, weird textures, "
            "painting, illustration, cartoon, deformed, fake, artificial"
        )
    elif fid == "balanced":
        version = "v2.1"
        sampler = "edm_dpm++_3m_sde"
        steps = worker_args.steps if worker_args.steps else 25
        cfg_scale = 6.0
        start_point_type = "noise"
        guidance = worker_args.guidance if worker_args.guidance is not None else False
        g_scale = 0.35
        pos_prompt = ""
        neg_prompt = "low quality, blurry, low-resolution, noisy, unsharp, weird textures"
    else:  # fast
        version = "v2.1"
        sampler = "edm_dpm++_3m_sde"
        steps = worker_args.steps if worker_args.steps else 10
        cfg_scale = 6.0
        start_point_type = "noise"
        guidance = False
        g_scale = 0.0
        pos_prompt = ""
        neg_prompt = "low quality, blurry, low-resolution, noisy, unsharp, weird textures"

    if worker_args.guidance is not None:
        guidance = worker_args.guidance

    if worker_args.g_scale is not None:
        g_scale = worker_args.g_scale
        if g_scale > 0 and not guidance:
            guidance = True

    if worker_args.version_override:
        version = worker_args.version_override
    if worker_args.steps:
        steps = worker_args.steps

    tiled = worker_args.tiled
    n = Namespace(
        task=worker_args.task,
        upscale=worker_args.upscale,
        version=version,
        train_cfg="",
        ckpt="",
        sampler=sampler,
        steps=steps,
        start_point_type=start_point_type,
        cleaner_tiled=tiled,
        cleaner_tile_size=worker_args.cleaner_tile_size,
        cleaner_tile_stride=worker_args.cleaner_tile_stride,
        vae_encoder_tiled=tiled,
        vae_encoder_tile_size=worker_args.vae_tile_size,
        vae_decoder_tiled=tiled,
        vae_decoder_tile_size=worker_args.vae_tile_size,
        cldm_tiled=tiled,
        cldm_tile_size=worker_args.cldm_tile_size,
        cldm_tile_stride=worker_args.cldm_tile_stride,
        captioner="none",
        pos_prompt=pos_prompt,
        neg_prompt=neg_prompt,
        cfg_scale=cfg_scale,
        rescale_cfg=False,
        noise_aug=0,
        s_churn=0.0,
        s_tmin=0.0,
        s_tmax=300.0,
        s_noise=1.0,
        eta=1.0,
        order=1,
        strength=1.0,
        batch_size=1,
        guidance=guidance,
        g_loss="w_mse",
        g_scale=g_scale if guidance else 0.0,
        g_start=1000,
        g_stop=0,
        g_space="rgb",
        g_repeat=1,
        input=str(worker_args.input_dir.resolve()),
        n_samples=1,
        output=str(worker_args.output_dir.resolve()),
        seed=worker_args.seed,
        device=worker_args.device,
        precision=worker_args.precision,
        llava_bit="4",
    )
    return n


def main() -> None:
    p = argparse.ArgumentParser(description="DiffBIR batch worker for film_restore")
    p.add_argument("--diffbir-repo", type=Path, required=True)
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "mps"])
    p.add_argument("--precision", type=str, default="fp32", choices=["fp32", "fp16", "bf16"])
    p.add_argument(
        "--fidelity",
        type=str,
        default="high",
        choices=["high", "balanced", "fast"],
        help="high: v2.1, more steps + optional guidance; fast: fewer steps (no stabilityai weights)",
    )
    p.add_argument("--task", type=str, default="sr", choices=["sr", "denoise", "face", "unaligned_face"])
    p.add_argument("--upscale", type=float, default=4.0)
    p.add_argument("--steps", type=int, default=0, help="0 = use fidelity default")
    p.add_argument(
        "--version-override",
        type=str,
        default="",
        choices=["", "v1", "v2", "v2.1"],
        help="Force v1/v2/v2.1 (default: v2.1). Use v2 only if you can access stabilityai SD weights on HF.",
    )
    p.add_argument("--no-tiled", action="store_true", help="Disable tiled inference (faster if it fits in memory)")
    p.add_argument("--cleaner-tile-size", type=int, default=512)
    p.add_argument("--cleaner-tile-stride", type=int, default=256)
    p.add_argument("--vae-tile-size", type=int, default=256)
    p.add_argument("--cldm-tile-size", type=int, default=512)
    p.add_argument("--cldm-tile-stride", type=int, default=256)
    p.add_argument("--seed", type=int, default=231)
    p.add_argument(
        "--guidance",
        default=None,
        action=argparse.BooleanOptionalAction,
        help="Override restoration guidance (default: on for high, off for balanced/fast)",
    )
    p.add_argument(
        "--g-scale",
        type=float,
        default=None,
        help="Restoration guidance strength (overrides preset default; 0.0 = off, 0.35 = default high)",
    )
    args = p.parse_args()

    repo = args.diffbir_repo.resolve()
    if not (repo / "diffbir").is_dir():
        print(f"Invalid DiffBIR repo (missing diffbir/): {repo}", file=sys.stderr)
        sys.exit(1)

    os.chdir(repo)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    args.device = _check_device(args.device)
    args.tiled = not args.no_tiled
    vo = args.version_override
    args.version_override = vo if vo else ""

    from accelerate.utils import set_seed
    from diffbir.inference import (
        BFRInferenceLoop,
        BIDInferenceLoop,
        BSRInferenceLoop,
        UnAlignedBFRInferenceLoop,
    )

    set_seed(args.seed)
    inf_args = _build_namespace(args)

    loops = {
        "sr": BSRInferenceLoop,
        "denoise": BIDInferenceLoop,
        "face": BFRInferenceLoop,
        "unaligned_face": UnAlignedBFRInferenceLoop,
    }
    print(f"DiffBIR: task={inf_args.task} version={inf_args.version} device={inf_args.device} steps={inf_args.steps}")
    loops[inf_args.task](inf_args).run()
    print("DiffBIR worker done.")


if __name__ == "__main__":
    main()
