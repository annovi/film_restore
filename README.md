# film_restore

Batch restore scanned film photos using a conservative classical pipeline:

- global color cast correction in LAB space
- optional CLAHE on luminance
- optional denoising
- optional Restormer post-processing

## Project structure

- `src/restore_batch.py`: main batch restoration script
- `src/diffbir_worker.py`: subprocess worker for [DiffBIR](https://github.com/XPixelGroup/DiffBIR)
- `CAPABILITIES.md`: full flag reference and pipeline order
- `data/input`: sample input folder
- `data/output*`: output folders
- `Restormer`: local Restormer checkout used for optional deep restoration
- `DiffBIR`: optional clone for diffusion restoration (`--use_diffbir`)

## Setup

Use a local virtual environment so dependencies are isolated.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For DiffBIR (optional), clone the repo and add extra packages (do **not** install DiffBIR’s CUDA `requirements.txt` on Mac):

```bash
git clone https://github.com/XPixelGroup/DiffBIR.git
pip install -r requirements-diffbir.txt
```

See **DiffBIR local patches** below if inference fails on macOS / CPU / MPS.

## Basic usage

```bash
.venv/bin/python src/restore_batch.py \
  --input_dir data/input \
  --output_dir data/output_basic \
  --clahe \
  --denoise
```

## Output format controls

By default, original file extensions are kept.

```bash
.venv/bin/python src/restore_batch.py \
  --input_dir data/input \
  --output_dir data/output_png \
  --output_format png
```

Available output formats:

- `keep` (default): preserve original extension
- `jpg`
- `png`
- `tiff`

If using JPEG output, set quality:

```bash
.venv/bin/python src/restore_batch.py \
  --input_dir data/input \
  --output_dir data/output_jpg \
  --output_format jpg \
  --jpeg_quality 92
```

## Optional Restormer integration

When `--use_restormer` is enabled, the script prefers a local `./Restormer` directory for imports.

```bash
.venv/bin/python src/restore_batch.py \
  --input_dir data/input \
  --output_dir data/output_restormer \
  --use_restormer \
  --restormer_ckpt /path/to/restormer_weights.pth \
  --device cpu
```

Notes:

- Keep using the same Python environment for both this script and Restormer dependencies.
- This repo adds `Restormer/basicsr/__init__.py` so `import basicsr` uses the Restormer-bundled package (not pip’s `basicsr` from `realesrgan`, which breaks on newer `torchvision`). The script also shims removed `torchvision.transforms.functional_tensor` before loading.
- Install **`einops`** for the Restormer architecture (`pip install einops`).
- **Apple Silicon / MPS:** Restormer cannot run on MPS (`convolution_overrideable not implemented`). With `--device mps`, Restormer automatically uses **CPU** (`--restormer_device auto`, default). You can still use `--device mps` for other stages if you add them later.

## Optional DiffBIR (diffusion, best quality / slow)

DiffBIR replaces Restormer + Real-ESRGAN/SwinIR in a single pass. There are **two stacks** — **v2.1** (default) and **v2** (`--diffbir_version v2`). Full comparison, weights, and example commands: **[CAPABILITIES.md](CAPABILITIES.md)** (section **Stage 2b — DiffBIR**, subsection **Two DiffBIR diffusion stacks**).

**v2.1 (omit `--diffbir_version`):**

```bash
.venv/bin/python src/restore_batch.py \
  --input_dir data/input \
  --output_dir data/output_diffbir_v21 \
  --clahe \
  --denoise \
  --use_diffbir \
  --diffbir_fidelity high \
  --device mps \
  --diffbir_precision fp32
```

**v2 (classic / paper stack):**

```bash
.venv/bin/python src/restore_batch.py \
  --input_dir data/input \
  --output_dir data/output_diffbir_v2 \
  --clahe \
  --denoise \
  --use_diffbir \
  --diffbir_version v2 \
  --diffbir_fidelity high \
  --device mps \
  --diffbir_precision fp32
```

Weights download into `DiffBIR/weights/` on first run. **v2** SD base comes from the public mirror [Manojb/stable-diffusion-2-1-base](https://huggingface.co/Manojb/stable-diffusion-2-1-base). **v2.1** SD+control weights come from [`lxq007/DiffBIR-v2`](https://huggingface.co/lxq007/DiffBIR-v2/tree/main). **Gated HF URLs** may still need a token:

```bash
pip install huggingface_hub
# Option A — env var (good for scripts)
export HF_TOKEN=hf_your_token_here

# Option B — interactive login (stores token in ~/.cache/huggingface/)
huggingface-cli login
```

Then re-run `restore_batch.py`. The DiffBIR patch uses `huggingface_hub` for `huggingface.co/.../resolve/...` URLs so your token is sent correctly (plain `urllib` often gets **401**).

See also [DiffBIR pretrained models](https://github.com/XPixelGroup/DiffBIR#pretrained_models) for manual downloads.

### Comparing DiffBIR presets (A/B testing)

Large images can take hours per run. Use the comparison script to iterate at **preview resolution**, then apply the winning preset at full res:

```bash
# Downscale to 2048px long edge, run 6 presets side-by-side
bash scripts/compare_diffbir.sh

# Once you pick a winner, re-run at full resolution
bash scripts/compare_diffbir.sh --full-res
```

Results land in `data/compare_diffbir/<preset_name>/`. Edit `scripts/compare_diffbir.sh` to tweak presets.
See [CAPABILITIES.md](CAPABILITIES.md) (section *Comparing presets*) for the full quality knobs table.

### DiffBIR local patches (applied in this repo’s `DiffBIR/` clone)

Upstream assumes CUDA in a few places; these edits keep CPU/MPS/macOS usable:

- `DiffBIR/diffbir/sampler/edm_sampler.py`: replace invalid `torch.Tuple[...]` with `typing.Tuple`.
- `DiffBIR/diffbir/utils/common.py`: VRAM tracing skips `torch.cuda.synchronize()` when CUDA is unavailable; `torch_load_checkpoint()` uses `weights_only=False` so PyTorch 2.6+ can load SD `.ckpt` pickles (Lightning metadata).
- `DiffBIR/diffbir/inference/custom_loop.py`: same safe `torch_load_checkpoint` for local paths.
- `DiffBIR/diffbir/inference/loop.py`: skip `torch.autocast` when `--precision fp32` (MPS/CPU only allow fp16/bf16 inside autocast).

Re-apply after re-cloning DiffBIR, or keep this clone.

## Reliability behavior

- The batch run continues if a file fails to process.
- Failed files are reported as warnings at the end of the run.

## Tests

```bash
pip install -r requirements.txt   # includes pytest
.venv/bin/python -m pytest tests/ -v
```

Skip slower integration tests (Real-ESRGAN, full `data/input/` baseline):

```bash
.venv/bin/python -m pytest tests/ -v -m "not slow"
```

Place SwinIR `.pth` / DDColor `.pt` checkpoints under `checkpoints/` to enable the optional slow tests for those backends.
