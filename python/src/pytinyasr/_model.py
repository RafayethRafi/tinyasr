"""Recognition: a model, live streams and recordings on it, and language identification."""

from __future__ import annotations

import ctypes
import json
import os
from collections.abc import Iterable, Iterator
from typing import Any, Self

from . import _download
from ._audio import SAMPLE_RATE, Audio, Buffer, buffer_chunks, chunks
from ._native import ErrorText, Handle, bounded, c_path, c_text, library
from ._types import (
    Commit,
    Detection,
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
)

DEFAULT_BEAM = 4
# the search is fast up to here; its time then explodes (64: slower than real time, 256: minutes for one sentence)
MAX_BEAM = 32
MAX_THREADS = 256


class _Closing:
    """close() and `with` for an object with a native handle."""

    _handle: Handle

    def close(self) -> None:
        """Free the native memory now. Closing again does nothing; any other use afterwards is a ValueError."""
        self._handle.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exception: object) -> None:
        self.close()


class Model(_Closing):
    """A recognizer with its voice activity detector.

    asr, vad: paths of an uncompressed .tzf file and of silero_vad.onnx. paragraphs: path of a .tpar file, to have long
    text split into paragraphs. threads: how many the engine may use for one step; the result is the same.

    One model serves any number of streams and recordings, also at the same time from several threads. Closing it
    closes those that are still open.
    """

    def __init__(
        self,
        asr: str | os.PathLike[str],
        vad: str | os.PathLike[str],
        *,
        paragraphs: str | os.PathLike[str] | None = None,
        threads: int = 1,
    ) -> None:
        threads = bounded(threads, "threads", MAX_THREADS)
        lib, reason = library(), ErrorText()
        pointer = lib.tinyasr_load_file(c_path(asr), c_path(vad), reason.buffer, len(reason.buffer))
        if not pointer:
            raise ModelError(f"cannot load {os.fspath(asr)} with {os.fspath(vad)}: {reason}")
        self._handle = Handle(pointer, lib.tinyasr_free)
        try:
            if paragraphs is not None:
                path = c_path(paragraphs)
                if not self._handle.call(lib.tinyasr_set_para_file, path, reason.buffer, len(reason.buffer)):
                    raise ModelError(f"cannot load {os.fspath(paragraphs)}: {reason}")
            self._handle.call(lib.tinyasr_set_threads, threads)
            count = self._handle.call(lib.tinyasr_lang_count)
            self._languages = tuple(self._handle.call(lib.tinyasr_lang, i).decode() for i in range(count))
        except BaseException:
            self._handle.close()
            raise

    @classmethod
    def from_pretrained(
        cls,
        name: str,
        *,
        paragraphs: bool = False,
        threads: int = 1,
        cache_dir: str | os.PathLike[str] | None = None,
        offline: bool = False,
    ) -> Self:
        """An official model by its name ("en-ru-uk") or by a language ("en"), downloaded unless it is in the cache.

        This is the only way a Model uses the network; offline=True forbids it. Files are checked against known
        SHA-256 sums each time, since the engine cannot tell that a model's weights are damaged.
        """
        threads = bounded(threads, "threads", MAX_THREADS)
        names = [_download.model_file(name), _download.VAD] + ([_download.PARAGRAPHS] if paragraphs else [])
        asr, vad, *rest = (_download.fetch(file, cache_dir, offline) for file in names)
        return cls(asr, vad, paragraphs=rest[0] if rest else None, threads=threads)

    @property
    def languages(self) -> tuple[str, ...]:
        """The codes of the languages the model has."""
        return self._languages

    def transcribe(
        self, audio: Audio, language: str, *, beam: int = DEFAULT_BEAM, context: str | None = None
    ) -> Transcript:
        """Recognize a whole recording: 16 kHz mono, as a WAV file's path, a buffer of float32 or int16 samples, or an
        iterable of such buffers.

        language: exactly one of `languages`; see LanguageDetector if it is not known. beam: width of the search, from 1
        (fastest) to 32. context: text with names and rare words that are likely to be said.
        """
        with _Recording(self._handle, language, beam, context) as recording:
            segments = tuple(recording.segments(audio))
            return Transcript(segments, recording.language, recording.samples / SAMPLE_RATE)

    def segments(
        self, audio: Audio, language: str, *, beam: int = DEFAULT_BEAM, context: str | None = None
    ) -> Iterator[Segment]:
        """Like transcribe(), but gives each segment as soon as it is recognized, in constant memory for any length.

        Nothing happens before the first segment is asked for, errors included.
        """
        with _Recording(self._handle, language, beam, context) as recording:
            yield from recording.segments(audio)

    def stream(
        self, language: str, *, beam: int = DEFAULT_BEAM, low_cpu: bool = False, context: str | None = None
    ) -> Stream:
        """Recognize live audio. low_cpu: update less often, for slow devices. The rest is as for transcribe()."""
        return Stream(self._handle, language, beam, low_cpu, context)


class _Recognition(_Closing):
    """What a stream and a recording share."""

    def __init__(self, model: Handle, kind: str, language: str, beam: int, context: str | None, *options: Any) -> None:
        lib, reason = library(), ErrorText()
        code = c_text(language, "language")
        beam = bounded(beam, "beam", MAX_BEAM)
        about = None if context is None else c_text(context, "context")
        create = getattr(lib, f"tinyasr_{kind}_new")
        before, after = options or ((), ())
        handle = model.open(
            lambda pointer: create(pointer, code, *before, beam, *after, reason.buffer, len(reason.buffer)),
            getattr(lib, f"tinyasr_{kind}_free"),
        )
        if handle is None:
            raise LanguageError(str(reason))
        self._lib, self._handle = lib, handle
        if about is not None:
            # the first of the C API's three texts, the one that also keeps acronyms and full names; 0: default score
            handle.call(getattr(lib, f"tinyasr_{kind}_set_context"), about, None, None, 0.0)
        self._language: str = handle.call(getattr(lib, f"tinyasr_{kind}_lang")).decode()

    @property
    def language(self) -> str:
        """The model's own code for the language."""
        return self._language


class _Recording(_Recognition):
    def __init__(self, model: Handle, language: str, beam: int, context: str | None) -> None:
        super().__init__(model, "file", language, beam, context)
        self.samples = 0

    def segments(self, audio: Audio) -> Iterator[Segment]:
        for chunk in chunks(audio):
            self._handle.call(self._lib.tinyasr_file_push, chunk, len(chunk))
            self.samples += len(chunk)
            yield from self._ready()
        self._handle.call(self._lib.tinyasr_file_finish)
        yield from self._ready()

    def _ready(self) -> Iterator[Segment]:
        while (words := self._handle.call(self._lib.tinyasr_file_next)) is not None:
            yield Segment(_words(json.loads(words)))


class Stream(_Recognition):
    """Live recognition, made by Model.stream(). push() and finish() return what changed, in order.

    Calls take as long as the recognition they do, and other Python threads run meanwhile. One stream does one call at
    a time; use several streams to recognize several sources at once.
    """

    def __init__(self, model: Handle, language: str, beam: int, low_cpu: bool, context: str | None) -> None:
        # no clock: the engine has its own
        super().__init__(model, "session", language, beam, context, (None,), (int(low_cpu),))

    def push(self, audio: Buffer) -> list[Event]:
        """Give the next 16 kHz mono samples, float32 or int16, of any length (0.1 s at a time is usual)."""
        events: list[Event] = []
        with self._handle.held():
            for chunk in buffer_chunks(audio):
                events += _events(self._handle.call(self._lib.tinyasr_session_push, chunk, len(chunk)))
        return events

    def finish(self) -> list[Event]:
        """The audio is over: every word still open becomes final. This closes the stream."""
        with self._handle.held():
            events = _events(self._handle.call(self._lib.tinyasr_session_finish))
            self.close()
        return events


class LanguageDetector(_Closing):
    """Tells which language is spoken (tinylid). Its answer is the language to give to a Model.

    model, vad: paths of an uncompressed tinylid.bin and of silero_vad.onnx.
    """

    # it hears at most 30 s of speech, so there is no use in giving it a long recording at once
    _WINDOW = 60 * SAMPLE_RATE

    def __init__(self, model: str | os.PathLike[str], vad: str | os.PathLike[str], *, threads: int = 1) -> None:
        threads = bounded(threads, "threads", MAX_THREADS)
        self._lib = library()
        with open(model, "rb") as file:
            data = file.read()
        with open(vad, "rb") as file:
            vad_data = file.read()
        pointer = self._lib.tinylid_load(data, len(data))
        if not pointer:
            raise ModelError(f"{os.fspath(model)} is not a language identification model")
        self._handle = Handle(pointer, self._lib.tinylid_free)
        try:
            if self._handle.call(self._lib.tinylid_set_vad, vad_data, len(vad_data)) != 0:
                raise ModelError(f"{os.fspath(vad)} is not a Silero VAD model")
            self._handle.call(self._lib.tinylid_set_threads, threads)
            count = self._handle.call(self._lib.tinylid_num_languages)
            codes = (self._handle.call(self._lib.tinylid_language, i).decode() for i in range(count))
            self._languages = tuple(code for code in codes if code not in ("other", "nospeech"))
        except BaseException:
            self._handle.close()
            raise

    @classmethod
    def from_pretrained(
        cls, *, threads: int = 1, cache_dir: str | os.PathLike[str] | None = None, offline: bool = False
    ) -> Self:
        """The official model, downloaded unless it is in the cache, as for Model.from_pretrained()."""
        threads = bounded(threads, "threads", MAX_THREADS)
        model, vad = (_download.fetch(file, cache_dir, offline) for file in (_download.LANGUAGE_ID, _download.VAD))
        return cls(model, vad, threads=threads)

    @property
    def languages(self) -> tuple[str, ...]:
        """The codes of the languages it can tell apart."""
        return self._languages

    def detect(self, audio: Audio, candidates: Iterable[str] = ()) -> Detection | None:
        """The likeliest of `candidates` (such as Model.languages; none: every language), or None without speech.

        It is always one of the candidates, even if the speech is in none of them: the probability is low then. Judged
        from the first minute of the audio in which somebody speaks.
        """
        if isinstance(candidates, str):
            raise TypeError("candidates must be a list of language codes, not a string")
        codes = list(candidates)
        if any("," in code or not code.strip() for code in codes):
            raise ValueError(f"not language codes: {codes}")
        listed = c_text(",".join(codes), "candidates")
        for window in _windows(chunks(audio), self._WINDOW):
            if found := self._detect(window, listed):
                return found
            if listed and self._detect(window, b""):
                raise LanguageError(f"none of {', '.join(codes)} is a language the detector knows")
        return None

    def _detect(self, samples: ctypes.Array[ctypes.c_float], candidates: bytes) -> Detection | None:
        code, probability = ctypes.create_string_buffer(64), ctypes.c_float()
        status = self._handle.call(
            self._lib.tinylid_detect, samples, len(samples), candidates, code, len(code), ctypes.byref(probability)
        )
        if status < 0:
            raise TinyASRError("language identification failed")
        return Detection(code.value.decode(), probability.value) if status else None


def _windows(parts: Iterator[ctypes.Array[ctypes.c_float]], size: int) -> Iterator[ctypes.Array[ctypes.c_float]]:
    """Joins parts, of any length, until they have `size` samples."""
    group, samples = [], 0
    for part in parts:
        group.append(part)
        samples += len(part)
        if samples >= size:
            yield (ctypes.c_float * samples).from_buffer_copy(b"".join(group))
            group, samples = [], 0
    if group:
        yield (ctypes.c_float * samples).from_buffer_copy(b"".join(group))


def _words(items: list[dict[str, Any]]) -> tuple[Word, ...]:
    return tuple(Word(item["text"], item["start"], item["end"], item.get("join", False)) for item in items)


def _events(data: bytes) -> list[Event]:
    return [_event(item) for item in json.loads(data)]


def _event(item: dict[str, Any]) -> Event:
    match item["type"]:
        case "commit":
            return Commit(_words(item["words"]))
        case "replace":
            return Replace(_words(item["words"]))
        case "partial":
            return Partial(_words(item["open"]), _words(item["tail"]))
        case "eou":
            return EndOfTurn(item["at"], item["p"])
        case kind:
            raise TinyASRError(f"unknown event from the engine: {kind!r}")
