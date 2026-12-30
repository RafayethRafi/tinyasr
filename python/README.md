# pytinyasr

[tinyasr](../README.md) for Python: speech recognition on the CPU, for recordings and live audio, and spoken language
identification. The package is the engine and a thin layer over its C API. It needs Python 3.11 or newer (free-threaded
builds work too) and no other packages.

```python
from pytinyasr import Model

with Model.from_pretrained("en") as model:
    print(model.transcribe("speech.wav", "en").text)
```

## Install

From a checkout of this repository, with [Rust](https://rustup.rs) 1.87 or newer:

```sh
pip install ./python
```

## Recordings

`transcribe()` returns a `Transcript`: its `text`, its `segments` and `words` with times in seconds, the `language` and
the `duration`. `segments()` gives each segment as soon as it is recognized, in constant memory for any length:

```python
from pytinyasr import Model

with Model.from_pretrained("en", paragraphs=True, threads=4) as model:
    for segment in model.segments("speech.wav", "en", context="Kennedy, Capitol"):
        print(f"{segment.start:7.2f} {segment.end:7.2f} {segment.text}")
```

`context` is text with names and rare words that are likely to be said. `beam` is the width of the search, from 1
(fastest) to 32; the default is 4. `threads` changes the speed, never the result.

**Audio is 16 kHz mono**: a WAV file (16-bit PCM), a buffer of `float32` or `int16` samples such as a NumPy array or an
`array.array`, or an iterable of such buffers. Nothing is resampled or guessed. ffmpeg reads everything else:

```python
import subprocess
from pytinyasr import Model

command = ["ffmpeg", "-v", "error", "-i", "speech.mp3", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]
with Model.from_pretrained("en") as model, subprocess.Popen(command, stdout=subprocess.PIPE) as ffmpeg:
    blocks = iter(lambda: ffmpeg.stdout.read(32000), b"")
    for segment in model.segments((memoryview(block).cast("h") for block in blocks), "en"):
        print(segment.text)
```

## Live audio

`push()` and `finish()` return what changed:

| Event | Meaning |
|---|---|
| `Commit(words)` | These words are final. Append them. |
| `Partial(open, tail)` | Words that may still change. They replace the previous `Partial`. |
| `EndOfTurn(at, probability)` | A pause at `at` seconds. Above 0.5, the speaker has probably finished. |
| `Replace(words)` | Only at the end and with `paragraphs`: all the words again, now in paragraphs. |

```python
from pytinyasr import Commit, Model, Partial, join_words


def show(events):
    for event in events:
        if isinstance(event, Commit):
            print("final:", join_words(event.words))
        elif isinstance(event, Partial):
            print("  ...:", join_words(event.open + event.tail))


with Model.from_pretrained("en") as model, model.stream("en") as stream:
    for chunk in microphone():  # yours: 16 kHz mono float32 or int16, 0.1 s at a time for example
        show(stream.push(chunk))
    show(stream.finish())
```

`push()` takes as long as the recognition does. In an asyncio program, call it with `asyncio.to_thread()`.

## Which language?

A recognition is in exactly one language, one of `model.languages`. If you do not know which:

```python
from pytinyasr import LanguageDetector, Model

with LanguageDetector.from_pretrained() as detector, Model.from_pretrained("en-ru-uk") as model:
    found = detector.detect("speech.wav", model.languages)
    if found:  # None: nobody speaks
        print(found.language, found.probability, model.transcribe("speech.wav", found.language).text)
```

The answer is always one of the candidates, even if the speech is in none of them. Spellings of one language sound the
same: of `uz-Latn` and `uz-Cyrl`, it gives the one listed first.

## Models

`from_pretrained()` takes the name of an [official model](https://huggingface.co/TelegramMessenger/TinyASR) or a
language. It is the only thing here that uses the network. It downloads what is missing over HTTPS from a fixed
revision, and checks the SHA-256 of every file each time, also of cached ones: the engine cannot tell that a model's
weights are damaged. `offline=True` forbids downloads; `cache_dir` replaces the default directory (`~/.cache/pytinyasr`,
`~/Library/Caches/pytinyasr` or `%LOCALAPPDATA%\pytinyasr`).

For your own, uncompressed files, which are not checked: `Model("en-ru-uk.tzf", "silero_vad.onnx")` and
`LanguageDetector("tinylid.bin", "silero_vad.onnx")`. Use only model files that you trust.

## Threads, processes, lifetime

- One `Model` serves many recordings and streams at once, from any threads. Recognition does not hold the GIL.
- One stream or detector does one call at a time; calls from other threads wait.
- `with` or `close()` frees the native memory at once. Closing a model closes its streams, after a call in progress.
- The parent's objects raise `RuntimeError` in a process made with `fork()`. New ones work there only if no thread was
  recognizing at the moment of the fork; otherwise they can wait forever. With `multiprocessing`, use `spawn` or
  `forkserver` (`fork` is the default on Linux up to Python 3.13).
- Ctrl-C takes effect when the current step of the engine ends.

Errors are `TinyASRError`: `ModelError`, `DownloadError`, `LanguageError` and `AudioError`; the last two are also
`ValueError`. Using a closed object is a `ValueError`, as it is for files.

## Limits of the engine

They are the same from every language: the beam search can miss very fast speech
([#91](https://github.com/dkaraush/tinyasr/issues/91)), a recording can lose speech after a pause near its end
([#107](https://github.com/dkaraush/tinyasr/issues/107)), and a live session keeps growing while it hears speech but
recognizes no words ([#127](https://github.com/dkaraush/tinyasr/issues/127)); start a new stream then.

## Development

```sh
cd python
pip install -e . --group dev
pytest                       # recognition tests use ../models, or the directory in PYTINYASR_TEST_MODELS
mypy && ruff check . && ruff format --check .
python -m build              # dist/: a wheel for this platform and all Pythons, and an sdist with the engine's source
```

After a change of the engine, install again to rebuild it. When the C API changes, `tests/test_native.py` compares its
headers with `SIGNATURES` in `_native.py`; `API_VERSION` there must be `tinyasr_version()`. When the official models
change, run `python tools/update_models.py`.
