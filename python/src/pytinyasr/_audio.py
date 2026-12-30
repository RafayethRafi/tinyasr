"""Audio on its way into the engine: 16 kHz mono float32, copied one second at a time."""

from __future__ import annotations

import ctypes
import os
import wave
from array import array
from collections.abc import Iterable, Iterator
from typing import TypeAlias

from ._types import AudioError

SAMPLE_RATE = 16_000

# A buffer of float32 in [-1, 1] or int16 samples (a NumPy array, array.array, memoryview, ...): typed as object since
# Python 3.11 has no name for it. Or a WAV file's path, or an iterable of buffers.
Buffer: TypeAlias = object
Audio: TypeAlias = "str | os.PathLike[str] | Buffer | Iterable[Buffer]"


def chunks(audio: Audio) -> Iterator[ctypes.Array[ctypes.c_float]]:
    """The audio in pieces of at most a second, whatever its length."""
    if isinstance(audio, (str, os.PathLike)):
        yield from _wav(audio)
    elif _is_buffer(audio) or not isinstance(audio, Iterable):
        yield from buffer_chunks(audio)
    else:
        for part in audio:
            yield from buffer_chunks(part)


def buffer_chunks(data: Buffer) -> Iterator[ctypes.Array[ctypes.c_float]]:
    """A buffer's samples as float32. They are copied: the caller may reuse the buffer, even from another thread."""
    try:
        view = memoryview(data)  # type: ignore[arg-type]
    except TypeError:
        raise TypeError(f"audio must be a buffer of float32 or int16 samples, not {type(data).__name__}") from None
    if view.format not in ("f", "h"):
        hint = ""
        if view.format in ("B", "b", "c"):
            hint = "; bytes do not say what they hold: use memoryview(data).cast('h') for int16, .cast('f') for float32"
        raise TypeError(f"audio samples must be float32 or int16, not format {view.format!r}{hint}")
    if view.ndim != 1:
        raise ValueError(f"audio must be mono, one-dimensional, not of shape {view.shape}")
    for start in range(0, len(view), SAMPLE_RATE):
        part = view[start : start + SAMPLE_RATE]
        # tobytes() also takes a strided view, such as one channel of an interleaved array
        samples = part.tobytes() if view.format == "f" else array("f", [s / 32768 for s in part]).tobytes()
        yield (ctypes.c_float * len(part)).from_buffer_copy(samples)


def _is_buffer(value: object) -> bool:
    try:
        memoryview(value)  # type: ignore[arg-type]
    except TypeError:
        return False
    return True


def _wav(path: str | os.PathLike[str]) -> Iterator[ctypes.Array[ctypes.c_float]]:
    convert = "convert it first: ffmpeg -i INPUT -ar 16000 -ac 1 -c:a pcm_s16le OUTPUT.wav"
    with open(path, "rb") as file:
        try:
            wav = wave.open(file)  # noqa: SIM115 (closed below)
        except (wave.Error, EOFError) as error:
            raise AudioError(f"{os.fspath(path)} is not a PCM WAV file ({error}); {convert}") from error
        with wav:
            found = (wav.getframerate(), wav.getnchannels(), 8 * wav.getsampwidth())
            if found != (SAMPLE_RATE, 1, 16):
                raise AudioError(
                    f"{os.fspath(path)} has {found[0]} Hz, {found[1]} channel(s), {found[2]} bits, "
                    f"not 16000 Hz mono 16-bit; {convert}"
                )
            while data := wav.readframes(SAMPLE_RATE):
                # a file cut short can end in half a sample
                yield from buffer_chunks(memoryview(data)[: len(data) // 2 * 2].cast("h"))
