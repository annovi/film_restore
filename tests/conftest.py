"""Pytest configuration and shared fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: integration tests with real models (deselect with '-m \"not slow\"')"
    )


@pytest.fixture(scope="session")
def project_root() -> Path:
    return _ROOT


@pytest.fixture(scope="session")
def data_input_dir(project_root: Path) -> Path:
    return project_root / "data" / "input"


@pytest.fixture
def synthetic_rgb() -> np.ndarray:
    """Small RGB uint8 image with a mild red cast for cast-correction tests."""
    h, w = 64, 64
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = 200
    img[:, :, 1] = 100
    img[:, :, 2] = 100
    return img


@pytest.fixture
def restore_script(project_root: Path) -> Path:
    return project_root / "src" / "restore_batch.py"


@pytest.fixture
def python_exe() -> str:
    return sys.executable
