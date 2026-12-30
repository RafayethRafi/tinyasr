import gzip
import hashlib
import http.server
import io
import os
import threading

import pytest

from pytinyasr import DownloadError, Model, _download

DATA = os.urandom(5000) + bytes(3 << 20)
PACKED = gzip.compress(DATA)
NAME = "xx.tzf"


@pytest.fixture
def server(monkeypatch):
    """What the next downloads get; and how many there were."""

    class Server:
        body = PACKED
        requests = 0

        def open(self, url):
            assert url == "https://huggingface.co/some/models/resolve/123/models/xx.tzf.gz"
            self.requests += 1
            if isinstance(self.body, Exception):
                raise self.body
            return io.BytesIO(self.body)

    server = Server()
    entry = {
        "gz_size": len(PACKED), "gz_sha256": hashlib.sha256(PACKED).hexdigest(),
        "size": len(DATA), "sha256": hashlib.sha256(DATA).hexdigest(),
    }  # fmt: skip
    manifest = {"repository": "some/models", "revision": "123", "files": {NAME: entry}, "languages": {"x": NAME}}
    monkeypatch.setattr(_download, "_manifest", lambda: manifest)
    monkeypatch.setattr(_download, "_open", server.open)
    return server


def left(directory) -> list[str]:
    return sorted(p.name for p in directory.rglob("*") if p.is_file())


def test_download_once(server, tmp_path):
    path = _download.fetch(NAME, tmp_path)
    assert path.read_bytes() == DATA and left(tmp_path) == [NAME]
    assert _download.fetch(NAME, tmp_path) == _download.fetch(NAME, tmp_path, offline=True) == path
    assert server.requests == 1


def test_offline(server, tmp_path):
    with pytest.raises(DownloadError, match="offline"):
        _download.fetch(NAME, tmp_path, offline=True)
    assert server.requests == 0 and left(tmp_path) == []


def test_damaged_cache_is_replaced(server, tmp_path):
    path = _download.fetch(NAME, tmp_path)
    path.write_bytes(b"\1" + DATA[1:])
    with pytest.raises(DownloadError):
        _download.fetch(NAME, tmp_path, offline=True)
    assert _download.fetch(NAME, tmp_path).read_bytes() == DATA


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        (PACKED[:-1], "ended early"),
        (PACKED[: len(PACKED) // 2], "ended early"),
        (b"", "ended early"),
        (gzip.compress(DATA[:-1] + b"\1"), "checksum|ended early|larger"),
        (gzip.compress(bytes(50 << 20)), "larger|ended early|checksum"),
        (b"<html>not found</html>".ljust(len(PACKED)), "header"),
        (ConnectionResetError("reset"), "reset"),
        (TimeoutError("timed out"), "timed out"),
    ],
)
def test_bad_downloads_leave_nothing(server, tmp_path, body, reason):
    server.body = body
    with pytest.raises(DownloadError, match=reason):
        _download.fetch(NAME, tmp_path)
    assert left(tmp_path) == []


def test_unpacking_stops_at_the_known_size(server, tmp_path):
    """A small file that unpacks to a huge one is not written out."""
    bomb = gzip.compress(bytes(200 << 20))
    entry = {"gz_size": len(bomb), "gz_sha256": "", "size": 1000, "sha256": ""}
    output = io.BytesIO()
    with pytest.raises(OSError, match="larger"):
        _download._unpack(io.BytesIO(bomb), output, entry)
    assert output.tell() == 0


def test_more_data_than_announced_is_not_read(server, tmp_path):
    server.body = PACKED + b"more"
    assert _download.fetch(NAME, tmp_path).read_bytes() == DATA


def test_parallel_downloads(server, tmp_path):
    paths = []
    threads = [threading.Thread(target=lambda: paths.append(_download.fetch(NAME, tmp_path))) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(paths) == 8 and len(set(paths)) == 1 and left(tmp_path) == [NAME]


@pytest.mark.skipif(os.name == "nt" or not hasattr(os, "geteuid") or os.geteuid() == 0, reason="needs permissions")
def test_directory_that_cannot_be_written(server, tmp_path):
    tmp_path.chmod(0o500)
    with pytest.raises(DownloadError, match="ermission"):
        _download.fetch(NAME, tmp_path)
    tmp_path.chmod(0o700)


def test_redirect_must_stay_https(monkeypatch):
    class Redirect(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/elsewhere")
            self.end_headers()

        def log_message(self, *arguments):
            pass

    monkeypatch.setenv("no_proxy", "*")
    with http.server.HTTPServer(("127.0.0.1", 0), Redirect) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        with pytest.raises(OSError, match="without https"):
            _download._open(f"http://127.0.0.1:{server.server_port}/")
        server.shutdown()


def test_cache_directory_that_is_a_file(server, tmp_path):
    (tmp_path / "file").write_bytes(b"")
    for offline in (True, False):
        with pytest.raises(DownloadError):
            _download.fetch(NAME, tmp_path / "file", offline)


def test_names(server):
    assert _download.model_file("xx") == _download.model_file("x") == NAME
    for name in ("yy", "../xx", "xx.tzf", ""):
        with pytest.raises(ValueError, match="no official model"):
            _download.model_file(name)


def test_from_pretrained_offline(tmp_path):
    with pytest.raises(DownloadError, match=r"en-ru-uk\.tzf"):
        Model.from_pretrained("en", cache_dir=tmp_path, offline=True)


@pytest.mark.parametrize(
    ("name", "file"),
    [("en-ru-uk", "en-ru-uk"), ("en", "en-ru-uk"), ("EN", "en-ru-uk"), ("uz", "uz"), ("uz_cyrl", "uz"), ("zh", "zh"),
     ("no", "nl-sv-no-da-is-af"), ("sr", "bg-sr-hr-bs-sl-mk"), ("sr-Latn", "bg-sr-hr-bs-sl-mk")],
)  # fmt: skip
def test_official_names(name, file):
    assert _download.model_file(name) == f"{file}.tzf"


def test_official_manifest():
    manifest = _download._manifest()
    assert {_download.VAD, _download.PARAGRAPHS, _download.LANGUAGE_ID} < set(manifest["files"])
    assert set(manifest["languages"].values()) <= set(manifest["files"])
    assert manifest["languages"]["en"] == "en-ru-uk.tzf"
    for entry in manifest["files"].values():
        assert entry["size"] > 0 < entry["gz_size"]
        assert len(bytes.fromhex(entry["sha256"])) == len(bytes.fromhex(entry["gz_sha256"])) == 32
