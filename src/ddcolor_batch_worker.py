#!/usr/bin/env python3
"""
Run DDColor in an isolated process (PYTHONPATH = DDColor repo) to avoid basicsr
conflicts with Restormer / other stacks. Loads the model once, then processes
pairs from a JSON manifest.

Usage:
  PYTHONPATH=/path/to/DDColor python ddcolor_batch_worker.py \\
      --ckpt /path/to/model.pt --input-size 512 --model-size large \\
      --device cpu --manifest /path/to/manifest.json

manifest.json: [["/abs/in1.png","/abs/out1.jpg"], ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _pick_device(requested: str):
    import torch

    r = (requested or "cpu").lower()
    if r == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if r == "mps":
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if r == "cpu":
        return torch.device("cpu")
    # auto
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True, help="Path to DDColor .pt checkpoint")
    parser.add_argument("--input-size", type=int, default=512)
    parser.add_argument("--model-size", choices=("tiny", "large"), default="large")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    parser.add_argument("--manifest", required=True, help="JSON list of [input_path, output_path]")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    pairs = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(pairs, list) or not pairs:
        print("Manifest must be a non-empty list of [in, out] pairs", file=sys.stderr)
        sys.exit(1)

    from ddcolor import DDColor, ColorizationPipeline, build_ddcolor_model  # type: ignore

    device = _pick_device(args.device)
    model = build_ddcolor_model(
        DDColor,
        model_path=args.ckpt,
        input_size=args.input_size,
        model_size=args.model_size,
        device=device,
    )
    pipe = ColorizationPipeline(model, input_size=args.input_size, device=device)

    import cv2

    for item in pairs:
        if len(item) != 2:
            print(f"Bad manifest entry: {item}", file=sys.stderr)
            sys.exit(1)
        in_path, out_path = item[0], item[1]
        img = cv2.imread(in_path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"Failed to read {in_path}", file=sys.stderr)
            sys.exit(1)
        out = pipe.process(img)
        outp = Path(out_path)
        outp.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(outp), out)


if __name__ == "__main__":
    main()
