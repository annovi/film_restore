import argparse
import json
import os
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

# -----------------------------
# Optional: Restormer integration
# -----------------------------
def _add_local_restormer_to_path() -> Path | None:
    """
    Prefer local ./Restormer imports over site-packages to avoid version drift.
    """
    project_root = Path(__file__).resolve().parent.parent
    restormer_root = project_root / "Restormer"
    if restormer_root.is_dir():
        root_str = str(restormer_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        return restormer_root
    return None


def load_restormer_model(checkpoint_path: str, device: str):
    """
    This is a lightweight adapter. You have two options:

    A) If you cloned the Restormer repo, add it to PYTHONPATH and import it:
       from basicsr.models.archs.restormer_arch import Restormer

    B) Or copy the Restormer model file into your project.

    Because Restormer repos differ slightly, you may need to adjust the import.
    """
    # Pip basicsr (pulled in by realesrgan) imports torchvision.transforms.functional_tensor,
    # removed in torchvision 0.15+. Shim first; prefer local ./Restormer/basicsr (has __init__.py).
    _patch_torchvision_functional_tensor_shim()
    restormer_root = _add_local_restormer_to_path()
    try:
        from basicsr.models.archs.restormer_arch import Restormer  # type: ignore
    except Exception as e:
        location_hint = (
            f"Local Restormer path checked: {restormer_root}"
            if restormer_root
            else "No local ./Restormer directory found next to src/."
        )
        raise RuntimeError(
            "Could not import Restormer. "
            "Use the project virtualenv and ensure compatible torch/torchvision/basicsr "
            "dependencies are installed.\n"
            f"{location_hint}\n"
            f"Original error: {e}"
        )

    model = Restormer(
        inp_channels=3,
        out_channels=3,
        dim=48,
        num_blocks=[4, 6, 6, 8],
        num_refinement_blocks=4,
        heads=[1, 2, 4, 8],
        ffn_expansion_factor=2.66,
        bias=False,
        LayerNorm_type='WithBias',
        dual_pixel_task=False,
    )

    ckpt = torch_load(checkpoint_path, map_location=device)
    # Some checkpoints store weights under different keys
    state_dict = ckpt.get("params", ckpt.get("state_dict", ckpt))
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    return model


def torch_load(path: str, map_location: str):
    import torch
    return torch.load(path, map_location=map_location)


def run_restormer(model, rgb_uint8: np.ndarray, device: str) -> np.ndarray:
    """
    Run Restormer on an RGB uint8 image.
    Returns RGB uint8.
    """
    import torch

    x = rgb_uint8.astype(np.float32) / 255.0
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.no_grad():
        y = model(x)
        y = torch.clamp(y, 0.0, 1.0)

    y = y.squeeze(0).permute(1, 2, 0).cpu().numpy()
    y = (y * 255.0).round().astype(np.uint8)
    return y


# -----------------------------
# Optional: Real-ESRGAN super-resolution
# -----------------------------
def resolve_restormer_device_str(global_device: str, restormer_device: str = "auto") -> str:
    """
    Restormer uses depthwise / grouped conv patterns that are not implemented on MPS
    (torch raises convolution_overrideable). Default ``auto`` runs Restormer on CPU when
    ``--device mps``, and otherwise matches ``--device``.
    """
    g = (global_device or "cpu").lower()
    r = (restormer_device or "auto").strip().lower()
    if r == "auto":
        if g == "mps":
            return "cpu"
        return g
    return r


def resolve_torch_device(device_str: str):
    """Map CLI device string to torch.device (supports mps on Apple Silicon)."""
    import torch

    s = (device_str or "cpu").lower()
    if s == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if s == "mps":
        if not getattr(torch.backends, "mps", None) or not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but not available in this PyTorch build.")
        return torch.device("mps")
    if s == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported --device {device_str!r} (use cpu, cuda, or mps).")


def _patch_torchvision_functional_tensor_shim():
    """
    basicsr < 1.4.3 imports torchvision.transforms.functional_tensor, removed in torchvision 0.15+.
    Register a tiny shim so realesrgan / basicsr can import before we load models.
    """
    import sys
    import types

    key = "torchvision.transforms.functional_tensor"
    if key in sys.modules:
        return
    try:
        import importlib

        importlib.import_module(key)
        return
    except ModuleNotFoundError:
        pass

    import torchvision.transforms.functional as F

    mod = types.ModuleType(key)
    mod.rgb_to_grayscale = F.rgb_to_grayscale
    sys.modules[key] = mod


def load_realesrgan(
    model_name: str,
    device_str: str,
    model_path: str | None = None,
    tile: int = 0,
):
    """
    Build RealESRGANer for RealESRGAN_x2plus or RealESRGAN_x4plus.
    Weights auto-download to realesrgan package weights/ unless model_path is set.
    """
    _patch_torchvision_functional_tensor_shim()
    import realesrgan
    import torch
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from basicsr.utils.download_util import load_file_from_url
    from realesrgan import RealESRGANer

    device = resolve_torch_device(device_str)
    use_half = device.type == "cuda"

    if model_name == "RealESRGAN_x4plus":
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
        netscale = 4
        file_url = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
    elif model_name == "RealESRGAN_x2plus":
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=2)
        netscale = 2
        file_url = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"
    else:
        raise ValueError(f"Unknown Real-ESRGAN model: {model_name}")

    if model_path:
        ckpt = model_path
    else:
        root = os.path.dirname(os.path.abspath(realesrgan.__file__))
        wdir = os.path.join(root, "weights")
        os.makedirs(wdir, exist_ok=True)
        ckpt = load_file_from_url(url=file_url, model_dir=wdir, progress=True, file_name=None)

    upsampler = RealESRGANer(
        scale=netscale,
        model_path=ckpt,
        model=model,
        tile=tile,
        tile_pad=10,
        pre_pad=0,
        half=use_half,
        device=device,
    )
    return upsampler


def run_realesrgan(upsampler, rgb_uint8: np.ndarray, outscale: float | None = None) -> np.ndarray:
    """
    RealESRGANer expects BGR uint8; we keep RGB in the rest of the pipeline.
    Falls back to CPU automatically when MPS raises 'not implemented' errors
    (e.g. x4plus convolutions that Metal doesn't support yet).
    """
    import torch

    bgr = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)
    try:
        output, _ = upsampler.enhance(bgr, outscale=outscale)
    except RuntimeError as e:
        if upsampler.device.type != "mps" or "not implemented" not in str(e).lower():
            raise
        warnings.warn(
            f"MPS does not support an operation needed by this model ({e}). "
            "Falling back to CPU for Real-ESRGAN. This is slower but correct.",
            UserWarning,
            stacklevel=2,
        )
        orig_device = upsampler.device
        upsampler.device = torch.device("cpu")
        upsampler.model = upsampler.model.float().cpu()
        try:
            output, _ = upsampler.enhance(bgr, outscale=outscale)
        finally:
            upsampler.device = orig_device
            upsampler.model = upsampler.model.to(orig_device)
    return cv2.cvtColor(output, cv2.COLOR_BGR2RGB)


# -----------------------------
# Optional: SwinIR real-world super-resolution (vendored arch)
# -----------------------------
def _import_swinir_net():
    """Import SwinIR from vendored third_party (JingyunLiang/SwinIR)."""
    here = Path(__file__).resolve().parent
    arch = here / "third_party" / "network_swinir.py"
    if not arch.is_file():
        raise RuntimeError(
            f"Missing {arch}. "
            "It should ship with this project (SwinIR arch, ICCV 2021)."
        )
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    from third_party.network_swinir import SwinIR as SwinIRNet  # type: ignore

    return SwinIRNet


def load_swinir_model(
    checkpoint_path: str,
    scale: int,
    device_str: str,
    large_model: bool = False,
):
    import torch

    SwinIRNet = _import_swinir_net()
    device = resolve_torch_device(device_str)

    if not large_model:
        model = SwinIRNet(
            upscale=scale,
            in_chans=3,
            img_size=64,
            window_size=8,
            img_range=1.0,
            depths=[6, 6, 6, 6, 6, 6],
            embed_dim=180,
            num_heads=[6, 6, 6, 6, 6, 6],
            mlp_ratio=2,
            upsampler="nearest+conv",
            resi_connection="1conv",
        )
        param_key = "params_ema"
    else:
        model = SwinIRNet(
            upscale=scale,
            in_chans=3,
            img_size=64,
            window_size=8,
            img_range=1.0,
            depths=[6, 6, 6, 6, 6, 6, 6, 6, 6],
            embed_dim=240,
            num_heads=[8, 8, 8, 8, 8, 8, 8, 8, 8],
            mlp_ratio=2,
            upsampler="nearest+conv",
            resi_connection="3conv",
        )
        param_key = "params_ema"

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state = ckpt[param_key] if isinstance(ckpt, dict) and param_key in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()
    model = model.to(device)
    return model, device, scale


def _swinir_infer_tiled(img_lq: Any, model, scale: int, window_size: int, tile: int, tile_overlap: int):
    """Match SwinIR main_test_swinir.test() tiling."""
    import torch

    if tile <= 0:
        return model(img_lq)

    b, c, h, w = img_lq.size()
    tile = min(tile, h, w)
    assert tile % window_size == 0, "tile size should be a multiple of window_size"
    stride = tile - tile_overlap
    sf = scale
    h_idx_list = list(range(0, h - tile, stride)) + [h - tile]
    w_idx_list = list(range(0, w - tile, stride)) + [w - tile]
    E = torch.zeros(b, c, h * sf, w * sf).type_as(img_lq)
    W = torch.zeros_like(E)

    for h_idx in h_idx_list:
        for w_idx in w_idx_list:
            in_patch = img_lq[..., h_idx : h_idx + tile, w_idx : w_idx + tile]
            out_patch = model(in_patch)
            out_patch_mask = torch.ones_like(out_patch)
            E[..., h_idx * sf : (h_idx + tile) * sf, w_idx * sf : (w_idx + tile) * sf].add_(out_patch)
            W[..., h_idx * sf : (h_idx + tile) * sf, w_idx * sf : (w_idx + tile) * sf].add_(out_patch_mask)
    return E.div_(W)


def run_swinir(
    model,
    device,
    scale: int,
    rgb_uint8: np.ndarray,
    tile: int | None,
    tile_overlap: int,
) -> np.ndarray:
    """SwinIR real-SR: tensor is NCHW RGB in [0,1], same as official demo."""
    import torch

    bgr = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR).astype(np.float32) / 255.0
    img_lq = np.transpose(bgr[:, :, [2, 1, 0]], (2, 0, 1))
    img_lq = torch.from_numpy(img_lq).float().unsqueeze(0).to(device)

    window_size = 8
    with torch.no_grad():
        _, _, h_old, w_old = img_lq.size()
        h_pad = (h_old // window_size + 1) * window_size - h_old
        w_pad = (w_old // window_size + 1) * window_size - w_old
        img_lq = torch.cat([img_lq, torch.flip(img_lq, [2])], 2)[:, :, : h_old + h_pad, :]
        img_lq = torch.cat([img_lq, torch.flip(img_lq, [3])], 3)[:, :, :, : w_old + w_pad]

        if tile is None or tile <= 0:
            output = model(img_lq)
        else:
            output = _swinir_infer_tiled(img_lq, model, scale, window_size, tile, tile_overlap)

        output = output[..., : h_old * scale, : w_old * scale]

    output = output.data.squeeze().float().cpu().clamp_(0, 1).numpy()
    if output.ndim == 3:
        output = np.transpose(output[[2, 1, 0], :, :], (1, 2, 0))
    bgr_u8 = (output * 255.0).round().astype(np.uint8)
    return cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2RGB)


# -----------------------------
# Optional: DDColor (subprocess — avoids basicsr package clash with Restormer)
# -----------------------------
def run_ddcolor_batch_subprocess(
    *,
    ddcolor_repo: Path,
    ckpt: str,
    input_size: int,
    model_size: str,
    device_str: str,
    pairs: list[tuple[str, str]],
) -> None:
    """pairs: list of (absolute_input_image_path, absolute_output_image_path)."""
    worker = Path(__file__).resolve().parent / "ddcolor_batch_worker.py"
    if not worker.is_file():
        raise RuntimeError(f"Missing DDColor batch worker script: {worker}")

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(pairs, f)
        manifest_path = f.name

    try:
        env = os.environ.copy()
        # Prefer DDColor's bundled basicsr + ddcolor package over Restormer on PYTHONPATH.
        env["PYTHONPATH"] = str(ddcolor_repo.resolve()) + os.pathsep + env.get("PYTHONPATH", "")
        cmd = [
            sys.executable,
            str(worker),
            "--ckpt",
            ckpt,
            "--input-size",
            str(input_size),
            "--model-size",
            model_size,
            "--device",
            device_str,
            "--manifest",
            manifest_path,
        ]
        subprocess.run(cmd, check=True, env=env)
    finally:
        try:
            os.unlink(manifest_path)
        except OSError:
            pass


# -----------------------------
# Optional: DiffBIR (subprocess — heavy deps + cwd-bound configs)
# -----------------------------
def run_diffbir_subprocess(
    *,
    diffbir_repo: Path,
    input_dir: Path,
    output_dir: Path,
    device_str: str,
    fidelity: str,
    task: str,
    upscale: float,
    steps: int,
    precision: str,
    tiled: bool,
    force_no_guidance: bool,
    version_override: str | None = None,
    g_scale: float | None = None,
) -> None:
    """Batch folder in -> folder out; input images must be named 000000.png, 000001.png, ..."""
    worker = Path(__file__).resolve().parent / "diffbir_worker.py"
    if not worker.is_file():
        raise RuntimeError(f"Missing DiffBIR worker script: {worker}")

    cmd = [
        sys.executable,
        str(worker),
        "--diffbir-repo",
        str(diffbir_repo.resolve()),
        "--input-dir",
        str(input_dir.resolve()),
        "--output-dir",
        str(output_dir.resolve()),
        "--device",
        device_str,
        "--precision",
        precision,
        "--fidelity",
        fidelity,
        "--task",
        task,
        "--upscale",
        str(upscale),
    ]
    if steps > 0:
        cmd.extend(["--steps", str(steps)])
    if not tiled:
        cmd.append("--no-tiled")
    if force_no_guidance:
        cmd.append("--no-guidance")
    if version_override:
        cmd.extend(["--version-override", version_override])
    if g_scale is not None:
        cmd.extend(["--g-scale", str(g_scale)])
    subprocess.run(cmd, check=True)


# -----------------------------
# Core restoration pipeline
# -----------------------------
def gray_world_lab_cast_correction(rgb: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """
    Correct global color cast using LAB gray-world style correction.
    strength in [0..1..2] (1.0 is normal).
    """
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L, A, B = cv2.split(lab)

    # Neutral target for A/B is ~128
    A_mean = np.mean(A)
    B_mean = np.mean(B)

    A = A - (A_mean - 128.0) * strength
    B = B - (B_mean - 128.0) * strength

    A = np.clip(A, 0, 255)
    B = np.clip(B, 0, 255)

    lab2 = cv2.merge([L, A, B]).astype(np.uint8)
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2RGB)


def clahe_on_luminance(rgb: np.ndarray, clip_limit: float = 2.0, tile_grid_size: int = 8) -> np.ndarray:
    """
    Mild contrast restoration (safe for film scans). Operates on LAB L channel.
    """
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    L, A, B = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid_size, tile_grid_size))
    L2 = clahe.apply(L)

    lab2 = cv2.merge([L2, A, B])
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2RGB)


def mild_denoise(rgb: np.ndarray, h: int = 5) -> np.ndarray:
    """
    Conservative denoise to reduce chroma speckle / scan noise.
    """
    # fastNlMeansDenoisingColored expects BGR
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    out = cv2.fastNlMeansDenoisingColored(bgr, None, h, h, 7, 21)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def restore_image(
    rgb: np.ndarray,
    cast_strength: float,
    do_clahe: bool,
    clahe_clip: float,
    clahe_grid: int,
    do_denoise: bool,
    denoise_h: int,
) -> np.ndarray:
    """
    Non-generative restoration pipeline.
    """
    out = rgb
    out = gray_world_lab_cast_correction(out, strength=cast_strength)

    if do_clahe:
        out = clahe_on_luminance(out, clip_limit=clahe_clip, tile_grid_size=clahe_grid)

    if do_denoise:
        out = mild_denoise(out, h=denoise_h)

    return out


def read_rgb(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.array(img)


def write_rgb(path: Path, rgb: np.ndarray, jpeg_quality: int = 95):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(rgb)
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        image.save(path, quality=jpeg_quality)
    elif suffix in {".tif", ".tiff"}:
        image.save(path, compression="tiff_lzw")
    else:
        image.save(path)


def is_image_file(p: Path) -> bool:
    return p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def output_suffix_for(input_path: Path, output_format: str) -> str:
    if output_format == "keep":
        return input_path.suffix
    if output_format in {"jpg", "jpeg"}:
        return ".jpg"
    if output_format == "png":
        return ".png"
    if output_format in {"tif", "tiff"}:
        return ".tiff"
    raise ValueError(f"Unsupported output format: {output_format}")


def main():
    parser = argparse.ArgumentParser(
        description="Restore scanned film photos (color cast + contrast + denoise) with optional "
        "Restormer, Real-ESRGAN / SwinIR, and DDColor."
    )
    parser.add_argument("--input_dir", required=True, help="Folder with scanned images")
    parser.add_argument("--output_dir", required=True, help="Folder for restored images")
    parser.add_argument(
        "--output_format",
        type=str,
        default="keep",
        choices=["keep", "jpg", "png", "tiff"],
        help="Output image format (keep original extension by default)",
    )
    parser.add_argument("--jpeg_quality", type=int, default=95, help="JPEG quality when output format is jpg")

    # Core restoration knobs
    parser.add_argument("--cast_strength", type=float, default=1.0, help="LAB cast correction strength (0.0=off, 1.0=normal)")
    parser.add_argument("--clahe", action="store_true", help="Enable mild CLAHE on luminance")
    parser.add_argument("--clahe_clip", type=float, default=2.0, help="CLAHE clip limit (lower = safer)")
    parser.add_argument("--clahe_grid", type=int, default=8, help="CLAHE tile grid size")
    parser.add_argument("--denoise", action="store_true", help="Enable conservative denoise")
    parser.add_argument("--denoise_h", type=int, default=5, help="Denoise strength (5-8 typical for scans)")

    # Optional Restormer
    parser.add_argument("--use_restormer", action="store_true", help="Run Restormer after basic correction")
    parser.add_argument("--restormer_ckpt", type=str, default="", help="Path to Restormer checkpoint .pth")
    parser.add_argument(
        "--restormer_device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device for Restormer only: auto = CPU if --device mps (MPS lacks required convs), else same as --device",
    )
    parser.add_argument("--device", type=str, default="cpu", help="cpu, cuda, or mps (if supported)")

    sr_group = parser.add_mutually_exclusive_group()
    sr_group.add_argument("--use_realesrgan", action="store_true", help="Real-ESRGAN super-resolution after prior stages")
    sr_group.add_argument("--use_swinir", action="store_true", help="SwinIR real-world SR (mutually exclusive with Real-ESRGAN)")

    parser.add_argument(
        "--realesrgan_model",
        type=str,
        default="RealESRGAN_x2plus",
        choices=["RealESRGAN_x2plus", "RealESRGAN_x4plus"],
        help="Real-ESRGAN checkpoint preset (weights auto-download on first run)",
    )
    parser.add_argument(
        "--realesrgan_ckpt",
        type=str,
        default="",
        help="Optional path to a Real-ESRGAN .pth (overrides auto-download for --realesrgan_model)",
    )
    parser.add_argument(
        "--realesrgan_outscale",
        type=float,
        default=None,
        help="Optional final resize scale passed to Real-ESRGAN (default: native model scale)",
    )
    parser.add_argument(
        "--realesrgan_tile",
        type=int,
        default=0,
        help="Real-ESRGAN tile size (0 = whole image; set 256-512 for large images or MPS issues)",
    )

    parser.add_argument("--swinir_ckpt", type=str, default="", help="Path to SwinIR real-SR .pth checkpoint")
    parser.add_argument("--swinir_scale", type=int, default=4, choices=[2, 4], help="SwinIR upscale factor (must match checkpoint)")
    parser.add_argument(
        "--swinir_large",
        action="store_true",
        help="Use large SwinIR real-SR architecture (match large / 9-block checkpoints)",
    )
    parser.add_argument(
        "--swinir_tile",
        type=int,
        default=0,
        help="SwinIR tile size for large images (0 = whole image; e.g. 192; must be multiple of 8)",
    )
    parser.add_argument("--swinir_tile_overlap", type=int, default=32, help="SwinIR tile overlap in pixels")

    parser.add_argument("--use_ddcolor", action="store_true", help="DDColor image colorization (last stage)")
    parser.add_argument("--ddcolor_ckpt", type=str, default="", help="Path to DDColor .pt weights")
    parser.add_argument(
        "--ddcolor_repo",
        type=str,
        default="",
        help="Path to cloned piddnad/DDColor repo (default: <project>/DDColor)",
    )
    parser.add_argument("--ddcolor_input_size", type=int, default=512, help="DDColor inference resolution (multiple of 8 typical)")
    parser.add_argument(
        "--ddcolor_model_size",
        type=str,
        default="large",
        choices=["tiny", "large"],
        help="DDColor encoder size (must match checkpoint)",
    )

    parser.add_argument(
        "--use_diffbir",
        action="store_true",
        help="DiffBIR diffusion restoration+SR (replaces Restormer / Real-ESRGAN / SwinIR in one pass)",
    )
    parser.add_argument(
        "--diffbir_repo",
        type=str,
        default="",
        help="Path to cloned XPixelGroup/DiffBIR repo (default: <project>/DiffBIR)",
    )
    parser.add_argument(
        "--diffbir_fidelity",
        type=str,
        default="high",
        choices=["high", "balanced", "fast"],
        help="high: faithful (cond start, more steps, restoration guidance); fast: fewer steps",
    )
    parser.add_argument(
        "--diffbir_task",
        type=str,
        default="sr",
        choices=["sr", "denoise", "face", "unaligned_face"],
        help="DiffBIR task: sr = blind super-res + restoration; denoise = no upscale",
    )
    parser.add_argument("--diffbir_upscale", type=float, default=4.0, help="DiffBIR upscale factor (task=sr)")
    parser.add_argument(
        "--diffbir_steps",
        type=int,
        default=0,
        help="Diffusion steps (0 = use fidelity preset default)",
    )
    parser.add_argument(
        "--diffbir_precision",
        type=str,
        default="fp32",
        choices=["fp32", "fp16", "bf16"],
        help="Use fp32 on Apple Silicon for fewer MPS dtype issues",
    )
    parser.add_argument(
        "--diffbir_no_tiled",
        action="store_true",
        help="Disable DiffBIR tiled inference (faster if memory allows)",
    )
    parser.add_argument(
        "--diffbir_no_guidance",
        action="store_true",
        help="Disable restoration guidance even for high fidelity (slightly more creative / less tied to input)",
    )
    parser.add_argument(
        "--diffbir_g_scale",
        type=float,
        default=None,
        help="Restoration guidance strength (default 0.35 for high; 0 = off). Higher = more faithful to input, lower = more creative.",
    )
    parser.add_argument(
        "--diffbir_version",
        type=str,
        default=None,
        choices=["v1", "v2", "v2.1"],
        help="DiffBIR weight family (default: worker preset, usually v2.1). Use v2 only with stabilityai HF access.",
    )

    args = parser.parse_args()
    project_root = Path(__file__).resolve().parent.parent

    if args.use_swinir and not args.swinir_ckpt:
        raise ValueError("--use_swinir requires --swinir_ckpt")

    if args.use_restormer and args.use_realesrgan:
        raise RuntimeError(
            "Cannot combine --use_restormer and --use_realesrgan in one run: both rely on different "
            "`basicsr` packages, and Python can only load one. Use SwinIR for super-resolution with "
            "Restormer, or run two passes (Restormer only, then Real-ESRGAN only)."
        )

    if args.use_ddcolor:
        if not args.ddcolor_ckpt:
            raise ValueError("--use_ddcolor requires --ddcolor_ckpt")
        ddcolor_repo = Path(args.ddcolor_repo) if args.ddcolor_repo else project_root / "DDColor"
        if not ddcolor_repo.is_dir() or not (ddcolor_repo / "ddcolor").is_dir():
            raise RuntimeError(
                f"DDColor repo not found at {ddcolor_repo}. Clone https://github.com/piddnad/DDColor "
                "into that path (or pass --ddcolor_repo)."
            )
    else:
        ddcolor_repo = None

    if args.use_diffbir:
        if args.use_restormer or args.use_realesrgan or args.use_swinir:
            raise RuntimeError(
                "Cannot combine --use_diffbir with --use_restormer, --use_realesrgan, or --use_swinir. "
                "DiffBIR already performs degradation removal and upscaling."
            )
        diffbir_repo = Path(args.diffbir_repo) if args.diffbir_repo else project_root / "DiffBIR"
        if not diffbir_repo.is_dir() or not (diffbir_repo / "diffbir").is_dir():
            raise RuntimeError(
                f"DiffBIR repo not found at {diffbir_repo}. Clone https://github.com/XPixelGroup/DiffBIR "
                "into that path (or pass --diffbir_repo)."
            )
    else:
        diffbir_repo = None

    if args.swinir_tile and args.swinir_tile % 8 != 0:
        raise ValueError("--swinir_tile must be a multiple of 8 (SwinIR window size).")

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Optional Restormer load
    restormer_model = None
    restormer_dev = resolve_restormer_device_str(args.device, args.restormer_device)
    if args.use_restormer:
        if not args.restormer_ckpt:
            raise ValueError("--use_restormer requires --restormer_ckpt")
        if restormer_dev != (args.device or "cpu").lower():
            if (args.device or "cpu").lower() == "mps":
                tqdm.write(
                    f"[INFO] Restormer using device={restormer_dev!r} "
                    "(PyTorch MPS does not implement the convolutions Restormer uses)."
                )
            else:
                tqdm.write(
                    f"[INFO] Restormer using device={restormer_dev!r} "
                    f"(differs from global --device {args.device!r})."
                )
        restormer_model = load_restormer_model(args.restormer_ckpt, device=restormer_dev)

    realesrgan_upsampler = None
    if args.use_realesrgan:
        realesrgan_upsampler = load_realesrgan(
            args.realesrgan_model,
            args.device,
            model_path=args.realesrgan_ckpt or None,
            tile=args.realesrgan_tile,
        )

    swinir_bundle = None
    if args.use_swinir:
        swinir_bundle = load_swinir_model(
            args.swinir_ckpt,
            scale=args.swinir_scale,
            device_str=args.device,
            large_model=args.swinir_large,
        )

    files = [p for p in sorted(in_dir.rglob("*")) if p.is_file() and is_image_file(p)]
    if not files:
        raise RuntimeError(f"No images found in {in_dir}")

    if not 1 <= args.jpeg_quality <= 100:
        raise ValueError("--jpeg_quality must be between 1 and 100")

    if args.use_ddcolor:
        warnings.warn(
            "DDColor is trained for colorizing grayscale / low-chroma inputs. "
            "Running it on full-color photos may change hues unnaturally.",
            UserWarning,
            stacklevel=1,
        )

    if args.use_diffbir:
        warnings.warn(
            "DiffBIR is slow and may alter fine detail. Default is v2.1 (lxq007/DiffBIR-v2). "
            "v2 uses SD weights from Manojb/stable-diffusion-2-1-base (public mirror). "
            "Use --diffbir_no_guidance for a looser look.",
            UserWarning,
            stacklevel=1,
        )

    failures: list[tuple[Path, str]] = []
    ddcolor_pairs: list[tuple[str, str]] = []

    def _run_ddcolor_batch() -> None:
        if not args.use_ddcolor or not ddcolor_pairs:
            return
        assert ddcolor_repo is not None
        try:
            run_ddcolor_batch_subprocess(
                ddcolor_repo=ddcolor_repo,
                ckpt=args.ddcolor_ckpt,
                input_size=args.ddcolor_input_size,
                model_size=args.ddcolor_model_size,
                device_str=args.device,
                pairs=ddcolor_pairs,
            )
        except Exception as e:
            tqdm.write(f"[WARN] DDColor batch failed: {e}")
            failures.append((in_dir, f"DDColor: {e}"))

    with tempfile.TemporaryDirectory(prefix="film_restore_work_") as work_tmp:
        tmp_in_root = Path(work_tmp) / "ddcolor_in"
        tmp_in_root.mkdir(parents=True, exist_ok=True)

        if args.use_diffbir:
            assert diffbir_repo is not None
            dib_in = Path(work_tmp) / "diffbir_in"
            dib_out = Path(work_tmp) / "diffbir_out"
            dib_in.mkdir(parents=True, exist_ok=True)
            dib_out.mkdir(parents=True, exist_ok=True)
            pending: dict[int, tuple[Path, Path]] = {}

            for idx, p in enumerate(tqdm(files, desc="Restoring")):
                try:
                    rgb = read_rgb(p)
                    restored = restore_image(
                        rgb=rgb,
                        cast_strength=args.cast_strength,
                        do_clahe=args.clahe,
                        clahe_clip=args.clahe_clip,
                        clahe_grid=args.clahe_grid,
                        do_denoise=args.denoise,
                        denoise_h=args.denoise_h,
                    )
                    write_rgb(dib_in / f"{idx:06d}.png", restored, jpeg_quality=95)
                    rel = p.relative_to(in_dir)
                    suffix = output_suffix_for(p, args.output_format)
                    out_path = out_dir / rel.with_suffix(suffix)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    pending[idx] = (p, out_path)
                except Exception as e:
                    failures.append((p, str(e)))
                    tqdm.write(f"[WARN] Skipped {p}: {e}")

            if pending:
                try:
                    run_diffbir_subprocess(
                        diffbir_repo=diffbir_repo,
                        input_dir=dib_in,
                        output_dir=dib_out,
                        device_str=args.device,
                        fidelity=args.diffbir_fidelity,
                        task=args.diffbir_task,
                        upscale=args.diffbir_upscale,
                        steps=args.diffbir_steps,
                        precision=args.diffbir_precision,
                        tiled=not args.diffbir_no_tiled,
                        force_no_guidance=args.diffbir_no_guidance,
                        version_override=args.diffbir_version,
                        g_scale=args.diffbir_g_scale,
                    )
                except Exception as e:
                    tqdm.write(f"[WARN] DiffBIR batch failed: {e}")
                    for src_p, _ in pending.values():
                        failures.append((src_p, f"DiffBIR: {e}"))
                    pending.clear()

            for idx, (src_p, out_path) in pending.items():
                try:
                    dib_img = dib_out / f"{idx:06d}.png"
                    if not dib_img.is_file():
                        raise FileNotFoundError(f"missing DiffBIR output {dib_img}")
                    rgb_out = read_rgb(dib_img)
                    if args.use_ddcolor:
                        tmp_in = tmp_in_root / f"{idx:06d}.png"
                        write_rgb(tmp_in, rgb_out, jpeg_quality=95)
                        ddcolor_pairs.append((str(tmp_in.resolve()), str(out_path.resolve())))
                    else:
                        write_rgb(out_path, rgb_out, jpeg_quality=args.jpeg_quality)
                except Exception as e:
                    failures.append((src_p, str(e)))
                    tqdm.write(f"[WARN] Post-DiffBIR failed {src_p}: {e}")

            _run_ddcolor_batch()

        else:
            for idx, p in enumerate(tqdm(files, desc="Restoring")):
                try:
                    rgb = read_rgb(p)

                    restored = restore_image(
                        rgb=rgb,
                        cast_strength=args.cast_strength,
                        do_clahe=args.clahe,
                        clahe_clip=args.clahe_clip,
                        clahe_grid=args.clahe_grid,
                        do_denoise=args.denoise,
                        denoise_h=args.denoise_h,
                    )

                    if restormer_model is not None:
                        restored = run_restormer(restormer_model, restored, device=restormer_dev)

                    if realesrgan_upsampler is not None:
                        restored = run_realesrgan(
                            realesrgan_upsampler,
                            restored,
                            outscale=args.realesrgan_outscale,
                        )

                    if swinir_bundle is not None:
                        model, dev, sc = swinir_bundle
                        tile = args.swinir_tile if args.swinir_tile > 0 else None
                        restored = run_swinir(
                            model,
                            dev,
                            sc,
                            restored,
                            tile=tile,
                            tile_overlap=args.swinir_tile_overlap,
                        )

                    rel = p.relative_to(in_dir)
                    suffix = output_suffix_for(p, args.output_format)
                    out_path = out_dir / rel.with_suffix(suffix)
                    out_path.parent.mkdir(parents=True, exist_ok=True)

                    if args.use_ddcolor:
                        tmp_in = tmp_in_root / f"{idx:06d}.png"
                        write_rgb(tmp_in, restored, jpeg_quality=95)
                        ddcolor_pairs.append((str(tmp_in.resolve()), str(out_path.resolve())))
                    else:
                        write_rgb(out_path, restored, jpeg_quality=args.jpeg_quality)
                except Exception as e:
                    failures.append((p, str(e)))
                    tqdm.write(f"[WARN] Skipped {p}: {e}")

            _run_ddcolor_batch()

    if failures:
        tqdm.write(f"[WARN] Completed with {len(failures)} failures out of {len(files)} images.")
    else:
        tqdm.write(f"[OK] Completed restoration for {len(files)} images.")


if __name__ == "__main__":
    main()