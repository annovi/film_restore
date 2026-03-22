#!/usr/bin/env bash
# ============================================================================
# compare_diffbir.sh — run multiple DiffBIR presets on the same input and
#   collect results side-by-side for visual comparison.
#
# Workflow:
#   1. (Optional) Downscale originals to a preview size so each run takes
#      minutes instead of hours.
#   2. Run each preset → separate output folder.
#   3. Open the output root and compare results visually.
#   4. Pick the best, re-run at full resolution.
#
# Usage:
#   bash scripts/compare_diffbir.sh [--full-res]
#
# Edit the PRESETS array below to add/remove configurations.
# ============================================================================
set -euo pipefail

PYTHON="${PYTHON:-.venv/bin/python}"
INPUT_DIR="${INPUT_DIR:-data/input}"
OUTPUT_ROOT="${OUTPUT_ROOT:-data/compare_diffbir}"
DEVICE="${DEVICE:-mps}"
PREVIEW_LONG_EDGE="${PREVIEW_LONG_EDGE:-2048}"
FULL_RES=false

if [[ "${1:-}" == "--full-res" ]]; then
    FULL_RES=true
    shift
fi

# ── Presets ──────────────────────────────────────────────────────────────────
# Each line: "label|flags"
#   label  — used as subfolder name under OUTPUT_ROOT
#   flags  — extra flags appended to restore_batch.py
#
# The "best quality" preset is first.  Add/remove/tweak as needed.
PRESETS=(
    # --- Highest quality (slow) ---
    "high_guided_50|--diffbir_fidelity high --diffbir_steps 50"

    # --- High quality, stronger guidance (more faithful to input) ---
    "high_guided_50_g050|--diffbir_fidelity high --diffbir_steps 50 --diffbir_g_scale 0.50"

    # --- High quality, lighter guidance (more creative cleanup) ---
    "high_guided_50_g020|--diffbir_fidelity high --diffbir_steps 50 --diffbir_g_scale 0.20"

    # --- High quality, no guidance (diffusion does its own thing) ---
    "high_no_guidance_50|--diffbir_fidelity high --diffbir_steps 50 --diffbir_no_guidance"

    # --- Balanced (25 steps, no guidance) — good speed/quality trade-off ---
    "balanced_25|--diffbir_fidelity balanced --diffbir_steps 25"

    # --- Fast preview (10 steps) ---
    "fast_10|--diffbir_fidelity fast --diffbir_steps 10"
)

# ── Downscale helper ─────────────────────────────────────────────────────────
PREVIEW_DIR="${OUTPUT_ROOT}/_preview_input"

downscale_inputs() {
    echo "==> Downscaling inputs (long edge → ${PREVIEW_LONG_EDGE}px) into ${PREVIEW_DIR}"
    mkdir -p "$PREVIEW_DIR"
    "$PYTHON" -c "
import sys, pathlib
from PIL import Image

src = pathlib.Path('${INPUT_DIR}')
dst = pathlib.Path('${PREVIEW_DIR}')
edge = int(${PREVIEW_LONG_EDGE})

for p in sorted(src.rglob('*')):
    if not p.is_file():
        continue
    if p.suffix.lower() not in ('.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp', '.webp'):
        continue
    img = Image.open(p)
    w, h = img.size
    if max(w, h) <= edge:
        img.save(dst / p.name)
        continue
    ratio = edge / max(w, h)
    nw, nh = int(w * ratio), int(h * ratio)
    img = img.resize((nw, nh), Image.LANCZOS)
    out_name = p.stem + '.png'
    img.save(dst / out_name)
    print(f'  {p.name}  {w}x{h} -> {nw}x{nh}')
print(f'Preview images ready in {dst}')
"
}

# ── Main ─────────────────────────────────────────────────────────────────────
mkdir -p "$OUTPUT_ROOT"

if $FULL_RES; then
    RUN_INPUT="$INPUT_DIR"
    echo "==> Running at FULL RESOLUTION from ${RUN_INPUT}"
else
    downscale_inputs
    RUN_INPUT="$PREVIEW_DIR"
    echo "==> Running at PREVIEW size (${PREVIEW_LONG_EDGE}px) from ${RUN_INPUT}"
fi

total=${#PRESETS[@]}
idx=0
for entry in "${PRESETS[@]}"; do
    IFS='|' read -r label flags <<< "$entry"
    idx=$((idx + 1))
    out="${OUTPUT_ROOT}/${label}"
    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "  [${idx}/${total}]  ${label}"
    echo "  flags: ${flags}"
    echo "  output: ${out}"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo ""

    # shellcheck disable=SC2086
    "$PYTHON" src/restore_batch.py \
        --input_dir "$RUN_INPUT" \
        --output_dir "$out" \
        --clahe \
        --denoise \
        --use_diffbir \
        --device "$DEVICE" \
        $flags \
    || echo "[WARN] Preset '${label}' failed — continuing with next."
done

echo ""
echo "============================================================"
echo "  All presets done.  Compare results in: ${OUTPUT_ROOT}/"
echo ""
ls -1d "${OUTPUT_ROOT}"/*/
echo "============================================================"
