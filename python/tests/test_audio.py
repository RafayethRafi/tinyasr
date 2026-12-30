import wave
from array import array

import pytest

from pytinyasr import AudioError
from pytinyasr._audio import chunks


def read(audio) -> list[float]:
    return [sample for chunk in chunks(audio) for sample in chunk]


def write_wav(path, frames=b"\0\0" * 100, rate=16000, channels=1, width=2):
    with wave.open(str(path), "wb") as file:
        file.setnchannels(channels)
        file.setsampwidth(width)
        file.setframerate(rate)
        file.writeframes(frames)
    return path


def test_int16_scale():
    assert read(array("h", [0, 1, -1, 32767, -32768])) == [0, 1 / 32768, -1 / 32768, 32767 / 32768, -1]


def test_float32_is_kept():
    assert read(array("f", [0.5, -1.5, 0])) == [0.5, -1.5, 0]


def test_pieces_of_a_second():
    assert [len(c) for c in chunks(array("h", bytes(2 * 40000)))] == [16000, 16000, 8000]
    assert list(chunks(array("h"))) == []


def test_samples_are_copied():
    data = array("f", [0.25])
    chunk = next(chunks(data))
    data[0] = 1
    assert chunk[0] == 0.25


def test_iterables():
    assert read(iter([array("f", [0.5]), array("h", [16384]), array("f")])) == [0.5, 0.5]


def test_numpy():
    np = pytest.importorskip("numpy")
    stereo = np.array([[0.5, 0.1], [0.25, 0.1]], dtype=np.float32)
    assert read(stereo[:, 0]) == [0.5, 0.25]  # strided
    readonly = np.array([0.5], dtype=np.float32)
    readonly.flags.writeable = False
    assert read(readonly) == [0.5]
    with pytest.raises(ValueError, match=r"mono.*\(2, 2\)"):
        read(stereo)
    for dtype in ("float64", "int32", ">f4", ">i2"):
        with pytest.raises(TypeError, match="float32 or int16"):
            read(np.zeros(4, dtype=dtype))


@pytest.mark.parametrize("data", [b"\0\0", bytearray(2), [b"\0\0"]])
def test_bytes_need_a_format(data):
    with pytest.raises(TypeError, match=r"cast\('h'\)"):
        read(data)


@pytest.mark.parametrize("data", [None, 5, [0.1, 0.2], object()])
def test_not_audio(data):
    with pytest.raises(TypeError, match="must be a buffer"):
        read(data)


def test_wav(tmp_path):
    path = write_wav(tmp_path / "a.wav", array("h", [0, 16384]).tobytes())
    assert read(path) == read(str(path)) == [0, 0.5]


@pytest.mark.parametrize("options", [{"rate": 8000}, {"channels": 2}, {"width": 1}, {"width": 4}])
def test_wav_of_another_format(tmp_path, options):
    with pytest.raises(AudioError, match="not 16000 Hz mono 16-bit; convert it first: ffmpeg"):
        read(write_wav(tmp_path / "a.wav", **options))


@pytest.mark.parametrize("data", [b"", b"RIFF", b"RIFF\0\0\0\0WAVE", b"ID3\4" + bytes(100)])
def test_not_a_wav(tmp_path, data):
    (tmp_path / "a.wav").write_bytes(data)
    with pytest.raises(AudioError, match="not a PCM WAV"):
        read(tmp_path / "a.wav")


def test_wav_cut_short(tmp_path):
    path = write_wav(tmp_path / "a.wav", bytes(200))
    path.write_bytes(path.read_bytes()[:-101])
    assert len(read(path)) == 49


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        read(tmp_path / "missing.wav")
