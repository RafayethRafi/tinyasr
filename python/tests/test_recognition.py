"""With real models: a file, a live stream, language identification."""

import threading
from array import array
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from pytinyasr import (
    Commit,
    EndOfTurn,
    LanguageDetector,
    LanguageError,
    Model,
    ModelError,
    Partial,
    Replace,
    _model,
    _native,
    join_words,
)

SPEECH = "ask not what your country can do for you"


def plain(text: str) -> str:
    return " ".join("".join(c for c in text.lower() if c.isalpha() or c.isspace()).split())


def live(stream, pcm, size=1600):
    """Everything a stream says, fed `size` samples at a time."""
    events = [e for i in range(0, len(pcm), size) for e in stream.push(pcm[i : i + size])]
    return events + stream.finish()


def committed(events):
    return [word for event in events if isinstance(event, Commit) for word in event.words]


# --- recordings


def test_transcribe(model, wav, pcm):
    transcript = model.transcribe(wav, "EN")
    assert SPEECH in plain(transcript.text)
    assert transcript.language == "en" and transcript.duration == len(pcm) / 16000
    times = [t for word in transcript.words for t in (word.start, word.end)]
    assert times == sorted(times) and times[0] >= 0 and times[-1] <= transcript.duration + 1
    assert transcript.segments[0].start == transcript.words[0].start


def test_every_input_gives_the_same(model, wav, pcm):
    expected = model.transcribe(wav, "en")
    floats = array("f", [s / 32768 for s in pcm])
    pieces = (pcm[i : i + 777] for i in range(0, len(pcm), 777))
    assert model.transcribe(pcm, "en") == model.transcribe(floats, "en") == model.transcribe(pieces, "en") == expected
    assert tuple(model.segments(wav, "en")) == expected.segments


def test_threads_do_not_change_the_result(files, model, wav):
    with Model(files["en-ru-uk.tzf"], files["silero_vad.onnx"], threads=4) as parallel:
        assert parallel.transcribe(wav, "en") == model.transcribe(wav, "en")


@pytest.mark.parametrize("samples", [0, 1, 639, 16000])
def test_nothing_said(model, samples):
    transcript = model.transcribe(array("f", bytes(4 * samples)), "en")
    assert transcript.segments == () and transcript.text == "" and transcript.duration == samples / 16000


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 3e38, 1e-40])
def test_strange_numbers_do_no_harm(model, value, pcm):
    noise = array("f", [value]) * 16000
    model.transcribe(noise, "en")
    assert SPEECH in plain(model.transcribe(pcm, "en").text)


def test_segments_can_be_left_early(model, wav):
    segments = model.segments(wav, "en")
    next(segments)
    segments.close()
    assert list(model._handle._children) == []


def test_paragraphs(files, pcm):
    with Model(files["en-ru-uk.tzf"], files["silero_vad.onnx"], paragraphs=files["tinypar.tpar"], threads=4) as model:
        text = model.transcribe((pcm for _ in range(8)), "en").text
        assert "\n" in text and " \n" not in text and "\n " not in text
        with model.stream("en") as stream:
            events = live(stream, memoryview(pcm.tobytes() * 3).cast("h"), 16000)
        [replace] = [e for e in events if isinstance(e, Replace)]
        assert plain(join_words(replace.words)) == plain(join_words(committed(events)))


def test_context_is_accepted(model, wav):
    assert SPEECH in plain(model.transcribe(wav, "en", context="Kennedy NASA").text)
    assert SPEECH in plain(model.transcribe(wav, "en", context="").text)


# --- live


@pytest.mark.parametrize("size", [160, 1600, 50000])
def test_stream(model, pcm, size):
    if size == 160:
        pcm = pcm[: 4 * 16000]
    with model.stream("en") as stream:
        events = live(stream, pcm, size)
    words = committed(events)
    assert "my fellow americans" in plain(join_words(words))
    assert [w.start for w in words] == sorted(w.start for w in words)
    assert any(isinstance(e, Partial) for e in events) and any(isinstance(e, EndOfTurn) for e in events)
    assert all(0 <= e.probability <= 1 for e in events if isinstance(e, EndOfTurn))


def test_finish_closes(model, pcm):
    stream = model.stream("en", low_cpu=True, beam=1)
    assert stream.push(array("f")) == [] and stream.language == "en"
    stream.push(pcm[:16000])
    stream.finish()
    stream.close()
    for use in (stream.finish, lambda: stream.push(pcm[:100])):
        with pytest.raises(ValueError, match="closed"):
            use()


def test_a_push_is_one_call(model, pcm):
    """finish() of another thread waits for the whole push, which keeps its events."""
    stream, events = model.stream("en", beam=1), []
    pushing = threading.Thread(target=lambda: events.extend(stream.push(pcm)))
    push, started = stream._lib.tinyasr_session_push, threading.Event()
    stream._lib = SimpleNamespace(
        tinyasr_session_push=lambda *arguments: (started.set(), push(*arguments))[1],
        tinyasr_session_finish=stream._lib.tinyasr_session_finish,
    )
    pushing.start()
    started.wait(10)
    last = stream.finish()
    pushing.join(30)
    assert SPEECH in plain(join_words(committed(events + last)))


# --- arguments


def test_options_reach_the_engine(files, monkeypatch):
    calls = []

    class Spy:
        def __getattr__(self, name):
            function = getattr(_native.library(), name)
            return lambda *arguments: (calls.append((name, *arguments[1:])), function(*arguments))[1]

    monkeypatch.setattr(_model, "library", Spy)
    with Model(files["en-ru-uk.tzf"], files["silero_vad.onnx"], threads=3) as model:
        model.stream("en", beam=5, low_cpu=True, context="Kennedy").close()
        model.stream("en").close()
        model.transcribe(array("f"), "en", beam=6, context="NASA")
    LanguageDetector(files["tinylid.bin"], files["silero_vad.onnx"], threads=2).close()
    assert [c for c in calls if c[0].endswith("set_threads")] == [
        ("tinyasr_set_threads", 3),
        ("tinylid_set_threads", 2),
    ]
    assert [c[1:5] for c in calls if c[0] == "tinyasr_session_new"] == [(b"en", None, 5, 1), (b"en", None, 4, 0)]
    assert [c[1:3] for c in calls if c[0] == "tinyasr_file_new"] == [(b"en", 6)]
    assert [c for c in calls if c[0].endswith("set_context")] == [
        ("tinyasr_session_set_context", b"Kennedy", None, None, 0.0),
        ("tinyasr_file_set_context", b"NASA", None, None, 0.0),
    ]


@pytest.mark.parametrize("language", ["de", "", "en,ru", "English"])
def test_language_must_be_one_of_the_models(model, language):
    with pytest.raises(LanguageError, match="en, ru, uk"):
        model.transcribe(array("f"), language)
    with pytest.raises(LanguageError):
        model.stream(language)


def test_arguments(files, model, tmp_path):
    asr, vad = files["en-ru-uk.tzf"], files["silero_vad.onnx"]
    for wrong in ({"beam": 0}, {"beam": 33}, {"language": "en\0"}, {"context": "a\0b"}):
        with pytest.raises(ValueError):
            model.stream(**{"language": "en", **wrong})
    with pytest.raises(ValueError, match="threads"):
        Model(asr, vad, threads=0)
    with pytest.raises(FileNotFoundError):
        Model(tmp_path / "missing.tzf", vad)
    for wrong_kind in ((vad, vad), (asr, asr)):
        with pytest.raises(ModelError, match="cannot load"):
            Model(*wrong_kind)
    with pytest.raises(ModelError, match="cannot load"):
        Model(asr, vad, paragraphs=vad)
    with pytest.raises(ModelError):
        LanguageDetector(asr, vad)
    with pytest.raises(ModelError):
        LanguageDetector(files["tinylid.bin"], asr)


def test_widest_beam(model, pcm):
    assert model.transcribe(pcm[: 3 * 16000], "en", beam=32).words


def test_path_with_other_letters(files, tmp_path):
    path = tmp_path / "модель é 模型.tzf"
    path.write_bytes(files["en-ru-uk.tzf"].read_bytes())
    with Model(path, files["silero_vad.onnx"]) as model:
        assert model.languages == ("en", "ru", "uk")


# --- several at once


def test_parallel_recognitions(model, pcm):
    speech = pcm[: 5 * 16000]
    expected = model.transcribe(speech, "en")

    def work(i):
        if i % 2:
            return model.transcribe(speech, "en") == expected
        with model.stream("en") as stream:
            return "fellow americans" in plain(join_words(committed(live(stream, speech))))

    with ThreadPoolExecutor(6) as pool:
        assert all(pool.map(work, range(12)))


def test_one_stream_from_many_threads(model, pcm):
    """The order of the audio is then anyone's guess, but nothing breaks."""
    with model.stream("en", beam=1) as stream, ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda i: stream.push(pcm[i : i + 1600]), range(0, 48000, 1600)))


def test_model_closed_while_in_use(files, pcm):
    model = Model(files["en-ru-uk.tzf"], files["silero_vad.onnx"], threads=2)
    started, outcomes = threading.Barrier(4), []

    def work():
        stream = model.stream("en")
        started.wait(30)
        try:
            while True:
                stream.push(pcm[:3200])
        except ValueError as error:
            outcomes.append(str(error))

    threads = [threading.Thread(target=work) for _ in range(3)]
    for thread in threads:
        thread.start()
    started.wait(30)
    model.close()
    for thread in threads:
        thread.join(30)
    assert outcomes == ["this tinyasr object is closed"] * 3


# --- languages


def test_detect(model, detector, wav, pcm):
    found = detector.detect(wav, model.languages)
    assert found.language == "en" and 0.5 < found.probability <= 1
    assert detector.detect(pcm).language == "en"
    assert "en" in detector.languages and "other" not in detector.languages


def test_detect_later_speech(detector, pcm):
    silence = array("h", bytes(2 * 16000 * 70))
    assert detector.detect(silence, ["en", "ru"]) is None
    assert detector.detect([silence, pcm], ["en", "ru"]).language == "en"


@pytest.mark.parametrize("size", [40, 160, 1600])
def test_detect_does_not_depend_on_the_blocks(detector, pcm, size):
    blocks = (pcm[i : i + size] for i in range(0, len(pcm), size))
    assert detector.detect(blocks) == detector.detect(pcm)


def test_candidates(detector, pcm):
    with pytest.raises(LanguageError, match="xx, yy"):
        detector.detect(pcm, ["xx", "yy"])
    with pytest.raises(TypeError):
        detector.detect(pcm, "en")
    for wrong in (["en,ru"], [""]):
        with pytest.raises(ValueError):
            detector.detect(pcm, wrong)
