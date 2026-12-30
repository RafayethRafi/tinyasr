"""What recognition returns, and the errors it raises."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TypeAlias


class TinyASRError(Exception):
    """Base of the errors of this package."""


class ModelError(TinyASRError):
    """A model file was refused: damaged, of another kind, or for another version."""


class LanguageError(TinyASRError, ValueError):
    """The model does not have the language, or was not given exactly one."""


class AudioError(TinyASRError, ValueError):
    """An audio file that cannot be read as 16 kHz mono 16-bit WAV."""


class DownloadError(TinyASRError):
    """A model could not be downloaded, or is not in the cache while offline."""


@dataclass(frozen=True, slots=True)
class Word:
    """A word with its punctuation, and its times in seconds from the start of the audio.

    `join`: written without a space before it (Chinese characters, Khmer syllables). With a paragraph model, a word
    whose text is a newline, or two, stands for a line or paragraph break.
    """

    text: str
    start: float
    end: float
    join: bool = False


def join_words(words: Iterable[Word]) -> str:
    """The words as text, with spaces only where the language writes them."""
    text = "".join(word.text if word.join else f" {word.text}" for word in words)
    return text.removeprefix(" ")


@dataclass(frozen=True, slots=True)
class Segment:
    """A piece of a recording, about a sentence."""

    words: tuple[Word, ...]

    @property
    def text(self) -> str:
        return join_words(self.words)

    @property
    def start(self) -> float:
        return self.words[0].start

    @property
    def end(self) -> float:
        return self.words[-1].end


@dataclass(frozen=True, slots=True)
class Transcript:
    """A whole recording. `language`: the model's own code for the language asked for; `duration` in seconds."""

    segments: tuple[Segment, ...]
    language: str
    duration: float

    @property
    def words(self) -> tuple[Word, ...]:
        return tuple(word for segment in self.segments for word in segment.words)

    @property
    def text(self) -> str:
        return join_words(self.words)


@dataclass(frozen=True, slots=True)
class Commit:
    """Final words, after all earlier ones."""

    words: tuple[Word, ...]


@dataclass(frozen=True, slots=True)
class Replace:
    """All final words again, now with paragraphs: they take the place of every earlier Commit."""

    words: tuple[Word, ...]


@dataclass(frozen=True, slots=True)
class Partial:
    """The words that are not final yet, in place of the previous Partial. `tail` is the newest and least sure part."""

    open: tuple[Word, ...]
    tail: tuple[Word, ...]


@dataclass(frozen=True, slots=True)
class EndOfTurn:
    """At a pause: how likely it is that the speaker has finished. It says nothing about the text being right."""

    at: float
    probability: float


Event: TypeAlias = Commit | Replace | Partial | EndOfTurn


@dataclass(frozen=True, slots=True)
class Detection:
    """The language heard, and its probability among the candidates."""

    language: str
    probability: float
