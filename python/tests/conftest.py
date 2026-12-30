"""Tests that recognize speech need models: the repository's own, or a directory in PYTINYASR_TEST_MODELS.

data/jfk.wav: the inaugural address of John F. Kennedy, 1961, a work of the US government in the public domain.
"""

import gzip
import os
import shutil
import wave
from pathlib import Path

import pytest

from pytinyasr import LanguageDetector, Model

NAMES = ("en-ru-uk.tzf", "silero_vad.onnx", "tinylid.bin", "tinypar.tpar")
MODELS = Path(os.environ.get("PYTINYASR_TEST_MODELS") or Path(__file__).parents[2] / "models")


@pytest.fixture(scope="session")
def wav() -> Path:
    return Path(__file__).with_name("data") / "jfk.wav"


@pytest.fixture(scope="session")
def pcm(wav) -> memoryview:
    """The recording as int16 samples."""
    with wave.open(str(wav)) as file:
        return memoryview(file.readframes(file.getnframes())).cast("h")


@pytest.fixture(scope="session")
def files(tmp_path_factory) -> dict[str, Path]:
    if not all((MODELS / name).exists() or (MODELS / f"{name}.gz").exists() for name in NAMES):
        # a wrong directory must not look like a passed test
        missing = pytest.fail if "PYTINYASR_TEST_MODELS" in os.environ else pytest.skip
        missing(f"no {', '.join(NAMES)} in {MODELS}: set PYTINYASR_TEST_MODELS")
    found = {}
    for name in NAMES:
        found[name] = MODELS / name
        if not found[name].exists():
            found[name] = tmp_path_factory.getbasetemp() / name
            with gzip.open(MODELS / f"{name}.gz") as packed, open(found[name], "wb") as unpacked:
                shutil.copyfileobj(packed, unpacked)
    return found


@pytest.fixture(scope="session")
def model(files):
    with Model(files["en-ru-uk.tzf"], files["silero_vad.onnx"]) as model:
        yield model


@pytest.fixture(scope="session")
def detector(files):
    with LanguageDetector(files["tinylid.bin"], files["silero_vad.onnx"]) as detector:
        yield detector
