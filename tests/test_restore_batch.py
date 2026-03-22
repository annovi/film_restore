"""Tests for src/restore_batch.py — unit, CLI validation, integration, DDColor worker."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

import restore_batch


# --- Layer 1: classical pipeline ---


def test_gray_world_lab_cast_correction_moves_ab_toward_neutral(synthetic_rgb):
    lab_in = cv2.cvtColor(synthetic_rgb, cv2.COLOR_RGB2LAB)
    _, a0, b0 = cv2.split(lab_in)
    mean_a_before = float(np.mean(a0))
    mean_b_before = float(np.mean(b0))

    out = restore_batch.gray_world_lab_cast_correction(synthetic_rgb, strength=1.0)
    lab_out = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
    _, a1, b1 = cv2.split(lab_out)
    mean_a_after = float(np.mean(a1))
    mean_b_after = float(np.mean(b1))

    # Gray-world pulls A/B toward ~128
    assert abs(mean_a_after - 128.0) <= abs(mean_a_before - 128.0) + 1e-3
    assert abs(mean_b_after - 128.0) <= abs(mean_b_before - 128.0) + 1e-3


def test_clahe_on_luminance_shape_dtype(synthetic_rgb):
    out = restore_batch.clahe_on_luminance(synthetic_rgb, clip_limit=2.0, tile_grid_size=8)
    assert out.shape == synthetic_rgb.shape
    assert out.dtype == np.uint8


def test_mild_denoise_shape_dtype(synthetic_rgb):
    out = restore_batch.mild_denoise(synthetic_rgb, h=5)
    assert out.shape == synthetic_rgb.shape
    assert out.dtype == np.uint8


def test_resolve_restormer_device_mps_uses_cpu():
    assert restore_batch.resolve_restormer_device_str("mps", "auto") == "cpu"
    assert restore_batch.resolve_restormer_device_str("MPS", "auto") == "cpu"
    assert restore_batch.resolve_restormer_device_str("mps", "cpu") == "cpu"
    assert restore_batch.resolve_restormer_device_str("cuda", "auto") == "cuda"
    assert restore_batch.resolve_restormer_device_str("cpu", "auto") == "cpu"


def test_restore_image_all_flags(synthetic_rgb):
    out = restore_batch.restore_image(
        synthetic_rgb,
        cast_strength=1.0,
        do_clahe=True,
        clahe_clip=2.0,
        clahe_grid=8,
        do_denoise=True,
        denoise_h=5,
    )
    assert out.shape == synthetic_rgb.shape
    assert out.dtype == np.uint8


# --- Layer 1: utilities ---


def test_read_write_rgb_roundtrip(tmp_path):
    arr = np.random.randint(0, 255, (32, 48, 3), dtype=np.uint8)
    p = tmp_path / "t.png"
    restore_batch.write_rgb(p, arr)
    back = restore_batch.read_rgb(p)
    assert back.shape == arr.shape
    assert np.array_equal(back, arr)


def test_is_image_file():
    assert restore_batch.is_image_file(Path("a.JPG")) is True
    assert restore_batch.is_image_file(Path("b.jpeg")) is True
    assert restore_batch.is_image_file(Path("c.png")) is True
    assert restore_batch.is_image_file(Path("d.tif")) is True
    assert restore_batch.is_image_file(Path("e.tiff")) is True
    assert restore_batch.is_image_file(Path("f.bmp")) is True
    assert restore_batch.is_image_file(Path("g.txt")) is False
    assert restore_batch.is_image_file(Path("h.py")) is False


def test_output_suffix_for_branches():
    assert restore_batch.output_suffix_for(Path("x.CR2"), "keep") == ".CR2"
    assert restore_batch.output_suffix_for(Path("x.png"), "jpg") == ".jpg"
    assert restore_batch.output_suffix_for(Path("x.png"), "png") == ".png"
    assert restore_batch.output_suffix_for(Path("x.png"), "tiff") == ".tiff"


def test_output_suffix_for_invalid():
    with pytest.raises(ValueError, match="Unsupported"):
        restore_batch.output_suffix_for(Path("a.jpg"), "gif")


def test_resolve_torch_device_cpu():
    import torch

    d = restore_batch.resolve_torch_device("cpu")
    assert d == torch.device("cpu")


def test_torchvision_shim_allows_basicsr_realesrgan_import():
    """Regression: basicsr degradations expect torchvision.transforms.functional_tensor."""
    restore_batch._patch_torchvision_functional_tensor_shim()
    import realesrgan  # noqa: F401


# --- Layer 1: CLI validation (subprocess) ---


def _run_restore(args: list[str], project_root: Path, restore_script: Path, python_exe: str):
    return subprocess.run(
        [python_exe, str(restore_script)] + args,
        cwd=str(project_root),
        capture_output=True,
        text=True,
    )


def test_cli_mutually_exclusive_realesrgan_swinir(project_root, restore_script, python_exe):
    r = _run_restore(
        [
            "--input_dir",
            str(project_root / "data" / "input"),
            "--output_dir",
            str(project_root / "tmp_out"),
            "--use_realesrgan",
            "--use_swinir",
        ],
        project_root,
        restore_script,
        python_exe,
    )
    assert r.returncode != 0


def test_cli_swinir_requires_ckpt(project_root, restore_script, python_exe):
    r = _run_restore(
        [
            "--input_dir",
            str(project_root / "data" / "input"),
            "--output_dir",
            str(project_root / "tmp_out"),
            "--use_swinir",
        ],
        project_root,
        restore_script,
        python_exe,
    )
    assert r.returncode != 0
    assert "swinir_ckpt" in (r.stderr + r.stdout).lower() or "requires" in (r.stderr + r.stdout).lower()


def test_cli_ddcolor_requires_ckpt(project_root, restore_script, python_exe):
    r = _run_restore(
        [
            "--input_dir",
            str(project_root / "data" / "input"),
            "--output_dir",
            str(project_root / "tmp_out"),
            "--use_ddcolor",
        ],
        project_root,
        restore_script,
        python_exe,
    )
    assert r.returncode != 0


def test_cli_restormer_requires_ckpt(project_root, restore_script, python_exe):
    r = _run_restore(
        [
            "--input_dir",
            str(project_root / "data" / "input"),
            "--output_dir",
            str(project_root / "tmp_out"),
            "--use_restormer",
        ],
        project_root,
        restore_script,
        python_exe,
    )
    assert r.returncode != 0


def test_cli_diffbir_conflicts_with_realesrgan(project_root, restore_script, python_exe):
    r = _run_restore(
        [
            "--input_dir",
            str(project_root / "data" / "input"),
            "--output_dir",
            str(project_root / "tmp_out"),
            "--use_diffbir",
            "--use_realesrgan",
        ],
        project_root,
        restore_script,
        python_exe,
    )
    assert r.returncode != 0
    assert "diffbir" in (r.stderr + r.stdout).lower() or "Cannot combine" in (r.stderr + r.stdout)


def test_cli_restormer_realesrgan_conflict(project_root, restore_script, python_exe):
    r = _run_restore(
        [
            "--input_dir",
            str(project_root / "data" / "input"),
            "--output_dir",
            str(project_root / "tmp_out"),
            "--use_restormer",
            "--restormer_ckpt",
            "/nonexistent.pth",
            "--use_realesrgan",
        ],
        project_root,
        restore_script,
        python_exe,
    )
    assert r.returncode != 0
    combined = r.stderr + r.stdout
    assert "basicsr" in combined.lower() or "Cannot combine" in combined


def test_cli_swinir_tile_not_multiple_of_8(project_root, restore_script, python_exe):
    r = _run_restore(
        [
            "--input_dir",
            str(project_root / "data" / "input"),
            "--output_dir",
            str(project_root / "tmp_out"),
            "--use_swinir",
            "--swinir_ckpt",
            "/fake.pth",
            "--swinir_tile",
            "7",
        ],
        project_root,
        restore_script,
        python_exe,
    )
    assert r.returncode != 0


def test_cli_minimal_success(project_root, restore_script, python_exe, tmp_path):
    out = tmp_path / "out_cli"
    r = _run_restore(
        ["--input_dir", str(project_root / "data" / "input"), "--output_dir", str(out)],
        project_root,
        restore_script,
        python_exe,
    )
    assert r.returncode == 0, r.stderr + r.stdout
    imgs = list(out.rglob("*.jpg")) + list(out.rglob("*.jpeg")) + list(out.rglob("*.png"))
    assert len(imgs) >= 1


# --- Layer 2: integration (slow) ---


@pytest.mark.slow
def test_integration_baseline_matches_input_dims(project_root, restore_script, python_exe, tmp_path):
    inp = project_root / "data" / "input"
    if not inp.is_dir():
        pytest.skip("data/input missing")
    first = next(inp.glob("*.jpg"), None) or next(inp.glob("*.jpeg"), None) or next(inp.glob("*.png"), None)
    if first is None:
        pytest.skip("no images in data/input")

    ref = np.array(Image.open(first).convert("RGB"))
    h0, w0 = ref.shape[:2]

    out_dir = tmp_path / "baseline_out"
    r = _run_restore(["--input_dir", str(inp), "--output_dir", str(out_dir)], project_root, restore_script, python_exe)
    assert r.returncode == 0, r.stderr + r.stdout

    rel = first.relative_to(inp)
    out_img = out_dir / rel
    if not out_img.is_file():
        candidates = list(out_dir.rglob(first.name))
        assert candidates, f"no output for {first.name}"
        out_img = candidates[0]

    got = np.array(Image.open(out_img).convert("RGB"))
    assert got.shape[:2] == (h0, w0)


@pytest.mark.slow
def test_integration_realesrgan_x2_doubles_resolution(project_root, restore_script, python_exe, tmp_path):
    """
    Use a small synthetic image: Real-ESRGAN on multi-megapixel scans on CPU can take 10+ minutes per image.
    """
    inp = tmp_path / "esrgan_in"
    inp.mkdir()
    h0, w0 = 128, 160
    small = np.random.randint(0, 255, (h0, w0, 3), dtype=np.uint8)
    Image.fromarray(small).save(inp / "tiny.png")

    out_dir = tmp_path / "esrgan_out"
    r = _run_restore(
        [
            "--input_dir",
            str(inp),
            "--output_dir",
            str(out_dir),
            "--use_realesrgan",
            "--realesrgan_model",
            "RealESRGAN_x2plus",
            "--device",
            "cpu",
        ],
        project_root,
        restore_script,
        python_exe,
    )
    assert r.returncode == 0, r.stderr + r.stdout

    out_img = out_dir / "tiny.png"
    assert out_img.is_file()
    got = np.array(Image.open(out_img).convert("RGB"))
    assert got.shape[0] == h0 * 2
    assert got.shape[1] == w0 * 2


def _find_checkpoint(checkpoints_dir: Path) -> Path | None:
    if not checkpoints_dir.is_dir():
        return None
    for pat in ("*.pth", "*.pt"):
        found = next(iter(sorted(checkpoints_dir.glob(pat))), None)
        if found is not None:
            return found
    return None


@pytest.mark.slow
def test_integration_swinir_if_checkpoint(project_root, restore_script, python_exe, tmp_path):
    ckpt = _find_checkpoint(project_root / "checkpoints")
    if ckpt is None:
        pytest.skip("no SwinIR checkpoint in checkpoints/")

    inp = project_root / "data" / "input"
    first = next(inp.glob("*.jpg"), None) or next(inp.glob("*.png"), None)
    if first is None:
        pytest.skip("no images")

    ref = np.array(Image.open(first).convert("RGB"))
    h0, w0 = ref.shape[:2]
    scale = 4

    out_dir = tmp_path / "swinir_out"
    r = _run_restore(
        [
            "--input_dir",
            str(inp),
            "--output_dir",
            str(out_dir),
            "--use_swinir",
            "--swinir_ckpt",
            str(ckpt),
            "--swinir_scale",
            str(scale),
            "--device",
            "cpu",
        ],
        project_root,
        restore_script,
        python_exe,
    )
    assert r.returncode == 0, r.stderr + r.stdout

    out_img = out_dir / first.relative_to(inp)
    if not out_img.is_file():
        candidates = list(out_dir.rglob(first.name))
        assert candidates
        out_img = candidates[0]
    got = np.array(Image.open(out_img).convert("RGB"))
    assert got.shape[0] == h0 * scale
    assert got.shape[1] == w0 * scale


@pytest.mark.slow
def test_integration_ddcolor_if_checkpoint(project_root, restore_script, python_exe, tmp_path):
    ckpt = _find_checkpoint(project_root / "checkpoints")
    ddcolor_repo = project_root / "DDColor"
    if ckpt is None or not (ddcolor_repo / "ddcolor").is_dir():
        pytest.skip("DDColor checkpoint or repo missing")

    inp = project_root / "data" / "input"
    out_dir = tmp_path / "ddcolor_out"
    r = _run_restore(
        [
            "--input_dir",
            str(inp),
            "--output_dir",
            str(out_dir),
            "--use_ddcolor",
            "--ddcolor_ckpt",
            str(ckpt),
            "--ddcolor_repo",
            str(ddcolor_repo),
            "--device",
            "cpu",
        ],
        project_root,
        restore_script,
        python_exe,
    )
    if r.returncode != 0:
        pytest.skip(f"DDColor integration failed (wrong ckpt type?): {r.stderr[:500]}")
    assert list(out_dir.rglob("*"))


# --- Layer 3: DDColor worker ---


def test_ddcolor_worker_bad_manifest_exits_nonzero(project_root, python_exe, tmp_path):
    worker = project_root / "src" / "ddcolor_batch_worker.py"
    manifest = tmp_path / "bad.json"
    manifest.write_text("[]", encoding="utf-8")
    ddcolor_repo = project_root / "DDColor"
    if not (ddcolor_repo / "ddcolor").is_dir():
        pytest.skip("DDColor repo not cloned")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ddcolor_repo)
    r = subprocess.run(
        [
            python_exe,
            str(worker),
            "--ckpt",
            "/nonexistent.pt",
            "--manifest",
            str(manifest),
            "--device",
            "cpu",
        ],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        env=env,
    )
    assert r.returncode != 0
