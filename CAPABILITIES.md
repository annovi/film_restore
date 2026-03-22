# Pipeline Capabilities

`film_restore` processes scanned film photos through a modular, multi-stage pipeline.
Each stage is optional and can be combined with others.

---

## Stage 1 — Classical Restoration (always runs)

### Color Cast Correction

Removes global color shifts (yellow/magenta/cyan tints common in aged film) using
gray-world correction in LAB color space.

| Flag | Default | Description |
|------|---------|-------------|
| `--cast_strength` | `1.0` | `0.0` = off, `1.0` = full correction, `>1.0` = overcorrect |

### CLAHE Contrast Enhancement

Adaptive histogram equalization on the luminance channel only, so colors stay
untouched while contrast is recovered.

| Flag | Default | Description |
|------|---------|-------------|
| `--clahe` | off | Enable CLAHE |
| `--clahe_clip` | `2.0` | Clip limit (lower = more conservative) |
| `--clahe_grid` | `8` | Tile grid size |

### Denoising

Conservative non-local means denoising to reduce chroma speckle and scan noise
without destroying film grain.

| Flag | Default | Description |
|------|---------|-------------|
| `--denoise` | off | Enable denoising |
| `--denoise_h` | `5` | Strength (5-8 typical for scans) |

---

## Stage 2 — Deep Restoration (optional)

### Restormer

Learned image restoration (denoising, deblurring) using the Restormer transformer
architecture. Requires a local clone of the Restormer repo and a pretrained checkpoint.

| Flag | Default | Description |
|------|---------|-------------|
| `--use_restormer` | off | Enable Restormer |
| `--restormer_ckpt` | — | Path to `.pth` checkpoint (required) |
| `--restormer_device` | `auto` | `auto`: use **CPU** when global `--device mps` (MPS lacks Restormer’s conv ops); else match `--device`. Override with `cpu` / `cuda` / `mps`. |

> **Note:** Cannot be combined with Real-ESRGAN in the same run (conflicting `basicsr`
> packages). Use SwinIR for super-resolution if you need both.

---

## Stage 2b — DiffBIR diffusion restoration (optional, replaces Stage 2 + 3)

[DiffBIR](https://github.com/XPixelGroup/DiffBIR) runs in a **subprocess** with `cwd` set to the cloned repo.
It performs blind degradation removal (noise, blur) plus super-resolution in one diffusion pass.
**Mutually exclusive** with `--use_restormer`, `--use_realesrgan`, and `--use_swinir`.

Worker **fidelity** presets set step count and optional restoration guidance (`high` = 50 steps + guidance on by default). Sampler / CFG follow the bundled [`src/diffbir_worker.py`](src/diffbir_worker.py) defaults (v2.1-oriented).

| Flag | Default | Description |
|------|---------|-------------|
| `--use_diffbir` | off | Enable DiffBIR after classical stages |
| `--diffbir_repo` | `./DiffBIR` | Path to cloned XPixelGroup/DiffBIR |
| `--diffbir_fidelity` | `high` | `high` (50 steps), `balanced` (25), or `fast` (10) |
| `--diffbir_task` | `sr` | `sr`, `denoise`, `face`, `unaligned_face` |
| `--diffbir_upscale` | `4` | Upscale factor (task `sr`); lower = faster |
| `--diffbir_steps` | `0` | Override diffusion steps; `0` = fidelity preset |
| `--diffbir_precision` | `fp32` | `fp32` safest on MPS; `fp16` often faster |
| `--diffbir_no_tiled` | off | Disable tiled inference if memory allows |
| `--diffbir_no_guidance` | off | Turn off restoration guidance (looser, more generative) |
| `--diffbir_g_scale` | `None` | Restoration guidance strength (preset default 0.35 for `high`). Higher = more faithful to input; 0 = off. |
| `--diffbir_version` | *(omit = v2.1)* | See **two diffusion stacks** below |

### Two DiffBIR diffusion stacks (`--diffbir_version`)

Both run **after** classical stages (cast / CLAHE / denoise). Pick **one** per run (omit flag = **v2.1**).

| | **v2.1 (default)** | **v2** (`--diffbir_version v2`) |
|---|-------------------|----------------------------------|
| **CLI** | Do **not** pass `--diffbir_version` | `--diffbir_version v2` |
| **Stage-1 (task `sr`)** | SwinIR (Real-ESRGAN-style degradations), then v2.1 pipeline | BSRNet (BSRGAN-style) |
| **Stable Diffusion base** | `sd2.1-base-zsnr-laionaes5.ckpt` on [`lxq007/DiffBIR-v2`](https://huggingface.co/lxq007/DiffBIR-v2/tree/main) | `v2-1_512-ema-pruned.ckpt` on [`Manojb/stable-diffusion-2-1-base`](https://huggingface.co/Manojb/stable-diffusion-2-1-base) (public mirror of SD 2.1 base) |
| **IRControlNet** | `DiffBIR_v2.1.pt` (`lxq007/DiffBIR-v2`) | `v2.pth` (`lxq007/DiffBIR-v2`) |
| **Diffusion config** | `diffusion_v2.1.yaml` (ZSNR-trained SD) | `diffusion.yaml` (standard SD 2.1 schedule) |
| **When to use** | **Recommended default** — one public bundle on `lxq007`, newer control net | Paper / classic stack; try if v2.1 look is worse on **your** scans |
| **Speed** | Similar to v2 for same `--diffbir_upscale`, `--diffbir_steps`, device | Same |

**Example — v2.1 (default):**

```bash
.venv/bin/python src/restore_batch.py \
  --input_dir data/input \
  --output_dir data/output_diffbir_v21 \
  --clahe --denoise \
  --use_diffbir \
  --diffbir_fidelity high \
  --device mps \
  --diffbir_precision fp32
```

**Example — v2:**

```bash
.venv/bin/python src/restore_batch.py \
  --input_dir data/input \
  --output_dir data/output_diffbir_v2 \
  --clahe --denoise \
  --use_diffbir \
  --diffbir_version v2 \
  --diffbir_fidelity high \
  --device mps \
  --diffbir_precision fp32
```

Weights cache under `DiffBIR/weights/` on first run. For gated Hugging Face URLs: `pip install huggingface_hub`, `HF_TOKEN` or `huggingface-cli login`, and accept the model license on the Hub if prompted.

### Comparing presets (A/B testing)

Large images (>4000px) take **hours per preset**. The comparison script downscales to a
preview size first, runs every preset, and writes results into labelled subfolders:

```bash
# Preview mode (default: 2048px long edge) — fast iteration
bash scripts/compare_diffbir.sh

# Full resolution — once you know which preset you like
bash scripts/compare_diffbir.sh --full-res
```

Environment variables: `INPUT_DIR`, `OUTPUT_ROOT`, `DEVICE`, `PREVIEW_LONG_EDGE`, `PYTHON`.

Edit the `PRESETS` array inside `scripts/compare_diffbir.sh` to add/remove configs.

**Quality knobs that matter most (ranked):**

| Knob | Effect | Recommendation |
|------|--------|----------------|
| `--diffbir_g_scale` | How tightly the output matches the input. **0.50** = very faithful, **0.20** = more creative, **0** = diffusion-only. | Start at **0.35** (default); raise to 0.5 if output changes too much, lower to 0.2 if it's too "stiff". |
| `--diffbir_steps` | More = higher quality + slower. Diminishing returns above ~50. | **50** for final, **10–25** for preview. |
| `--diffbir_no_guidance` | Disables restoration guidance entirely. | Try **with and without** — some images look better each way. |
| `--diffbir_fidelity` | Bundles steps + guidance + prompt. | Use `high` then fine-tune individual flags. |
| `--diffbir_upscale` | `4` (default) = 4× super-res. `2` or `1` if you don't need enlargement. | Lower upscale = much faster; increase only for final output. |

---

## Stage 3 — Super-Resolution (optional, pick one)

Two backends are available, mutually exclusive via the CLI (and with `--use_diffbir`).

### Real-ESRGAN

GAN-based upscaling. Weights auto-download on first use.

| Flag | Default | Description |
|------|---------|-------------|
| `--use_realesrgan` | off | Enable Real-ESRGAN |
| `--realesrgan_model` | `RealESRGAN_x2plus` | `RealESRGAN_x2plus` or `RealESRGAN_x4plus` |
| `--realesrgan_ckpt` | auto-download | Optional local `.pth` override |
| `--realesrgan_outscale` | native | Final resize scale |
| `--realesrgan_tile` | `0` (whole image) | Tile size for large images (256-512 recommended) |

### SwinIR

Transformer-based real-world super-resolution (vendored architecture, no extra clone needed).

| Flag | Default | Description |
|------|---------|-------------|
| `--use_swinir` | off | Enable SwinIR |
| `--swinir_ckpt` | — | Path to `.pth` checkpoint (required) |
| `--swinir_scale` | `4` | `2` or `4` (must match checkpoint) |
| `--swinir_large` | off | Use the large 9-block architecture |
| `--swinir_tile` | `0` (whole image) | Tile size (must be multiple of 8) |
| `--swinir_tile_overlap` | `32` | Overlap in pixels between tiles |

---

## Stage 4 — Colorization (optional, runs last)

### DDColor

Neural colorization for grayscale or desaturated images. Runs in an isolated
subprocess to avoid `basicsr` package conflicts with Restormer.

Requires a local clone of the [DDColor](https://github.com/piddnad/DDColor) repo.

| Flag | Default | Description |
|------|---------|-------------|
| `--use_ddcolor` | off | Enable DDColor |
| `--ddcolor_ckpt` | — | Path to `.pt` checkpoint (required) |
| `--ddcolor_repo` | `./DDColor` | Path to cloned DDColor repo |
| `--ddcolor_input_size` | `512` | Inference resolution |
| `--ddcolor_model_size` | `large` | `tiny` or `large` (must match checkpoint) |

> **Warning:** DDColor is trained on grayscale inputs. Running it on full-color photos
> may shift hues unnaturally.

---

## Output Controls

| Flag | Default | Description |
|------|---------|-------------|
| `--output_format` | `keep` | `keep`, `jpg`, `png`, or `tiff` |
| `--jpeg_quality` | `95` | JPEG quality (1-100) |

---

## Device Selection

All model-based stages share a single `--device` flag.

| Value | Description |
|-------|-------------|
| `cpu` | Default, always works |
| `cuda` | NVIDIA GPU (requires CUDA-enabled PyTorch) |
| `mps` | Apple Silicon GPU (auto-falls back to CPU for unsupported ops) |

---

## Pipeline Order

When multiple stages are enabled, they run in this fixed order on each image:

**Legacy path** (no DiffBIR):

```
Input image
  → Color cast correction
  → CLAHE (if --clahe)
  → Denoise (if --denoise)
  → Restormer (if --use_restormer)
  → Real-ESRGAN or SwinIR (if --use_realesrgan / --use_swinir)
  → DDColor (if --use_ddcolor)
  → Save to output directory
```

**Diffusion path** (`--use_diffbir`):

```
Input image
  → Color cast correction
  → CLAHE (if --clahe)
  → Denoise (if --denoise)
  → DiffBIR batch (degradation removal + SR in one pass)
  → DDColor (if --use_ddcolor)
  → Save to output directory
```

---

## Supported Input Formats

`.jpg`, `.jpeg`, `.png`, `.tif`, `.tiff`, `.bmp`

---

## Batch Behavior

- Recursively scans the input directory for images.
- Preserves subdirectory structure in the output directory.
- Continues processing if a single file fails; reports all failures at the end.
