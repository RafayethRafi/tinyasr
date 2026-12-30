"""On-device speech recognition with tinyasr.

from pytinyasr import Model

with Model.from_pretrained("en") as model:
    print(model.transcribe("speech.wav", "en").text)
"""

from ._audio import SAMPLE_RATE
from ._model import LanguageDetector, Model, Stream
from ._types import (
    AudioError,
    Commit,
    Detection,
    DownloadError,
    EndOfTurn,
    Event,
    LanguageError,
    ModelError,
    Partial,
    Replace,
    Segment,
    TinyASRError,
    Transcript,
    Word,
    join_words,
)

__all__ = [
    "SAMPLE_RATE",
    "AudioError",
    "Commit",
    "Detection",
    "DownloadError",
    "EndOfTurn",
    "Event",
    "LanguageDetector",
    "LanguageError",
    "Model",
    "ModelError",
    "Partial",
    "Replace",
    "Segment",
    "Stream",
    "TinyASRError",
    "Transcript",
    "Word",
    "join_words",
]
