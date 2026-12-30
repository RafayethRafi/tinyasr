"""The official models: where they are, and a cache of them. Nothing here runs unless from_pretrained() is called."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import secrets
import sys
import urllib.request
import zlib
from functools import cache
from pathlib import Path
from typing import IO, Any

from ._types import DownloadError

VAD = "silero_vad.onnx"
PARAGRAPHS = "tinypar.tpar"
LANGUAGE_ID = "tinylid.bin"

_BLOCK = 1 << 20


@cache
def _manifest() -> dict[str, Any]:
    """models.json, written by tools/update_models.py."""
    data: dict[str, Any] = json.loads(Path(__file__).with_name("models.json").read_text("utf-8"))
    return data


def model_file(name: str) -> str:
    """The file of a model given by its name or by a language."""
    manifest = _manifest()
    if f"{name}.tzf" in manifest["files"]:
        return f"{name}.tzf"
    # as the engine matches codes: any case, - or _, and a plain language ("no") for its variants ("no-Nynorsk")
    wanted = name.lower().replace("_", "-")
    codes = {code.lower().replace("_", "-"): str(file) for code, file in manifest["languages"].items()}
    for code, file in codes.items():
        if wanted in (code, code.split("-")[0]):
            return codes.get(wanted, file)
    names = ", ".join(sorted(file.removesuffix(".tzf") for file in manifest["files"] if file.endswith(".tzf")))
    raise ValueError(f"no official model or language {name!r}; the models are {names}")


def default_cache_dir() -> Path:
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "pytinyasr"


def fetch(name: str, cache_dir: str | os.PathLike[str] | None = None, offline: bool = False) -> Path:
    """The path of an official file, unpacked. Its checksum is right when this returns."""
    manifest = _manifest()
    entry = manifest["files"][name]
    # the checksum is part of the path: versions live side by side, and a file never changes under a running program
    directory = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    path: Path = directory / entry["sha256"][:16] / name
    if _is_intact(path, entry):
        return path
    if offline:
        raise DownloadError(f"{name} is not in {directory}, or cannot be read or is damaged, and offline=True")
    url = f"https://huggingface.co/{manifest['repository']}/resolve/{manifest['revision']}/models/{name}.gz"
    # a private name until the file is known to be right, so an interrupted or parallel download is never seen
    temporary = path.with_name(f".{name}.{secrets.token_hex(8)}")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with _open(url) as response, open(temporary, "xb") as output:
                _unpack(response, output, entry)
            try:
                os.replace(temporary, path)
            except PermissionError:
                # Windows: another process has just put the same file there and is reading it
                if not _is_intact(path, entry):
                    raise
        finally:
            temporary.unlink(missing_ok=True)
    except (OSError, http.client.HTTPException, zlib.error) as error:
        raise DownloadError(f"cannot download {url} to {directory}: {error}") from error
    return path


class _HttpsOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: Any, msg: Any, headers: Any, newurl: str) -> Any:
        if not newurl.startswith("https://"):
            raise OSError(f"redirected to an address without https: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(url: str) -> Any:
    request = urllib.request.Request(url, headers={"User-Agent": "pytinyasr"})  # noqa: S310 (https, built above)
    return urllib.request.build_opener(_HttpsOnly()).open(request, timeout=30)


def _unpack(response: Any, output: IO[bytes], entry: dict[str, Any]) -> None:
    """Unpacks the response into output. Never reads or writes more than the known sizes."""
    packed, unpacked = hashlib.sha256(), hashlib.sha256()
    gzip = zlib.decompressobj(wbits=31)
    left_in, left_out = entry["gz_size"], entry["size"]
    while left_in and (block := response.read(min(_BLOCK, left_in))):
        left_in -= len(block)
        packed.update(block)
        while block:
            data = gzip.decompress(block, left_out + 1)
            if len(data) > left_out:
                raise OSError("the file is larger than it should be")
            left_out -= len(data)
            unpacked.update(data)
            output.write(data)
            block = gzip.unconsumed_tail
    if packed.hexdigest() != entry["gz_sha256"] or unpacked.hexdigest() != entry["sha256"]:
        raise OSError("the checksum does not match" if not left_in else "the connection ended early")


def _is_intact(path: Path, entry: dict[str, Any]) -> bool:
    try:
        with open(path, "rb") as file:
            if os.fstat(file.fileno()).st_size != entry["size"]:
                return False
            return hashlib.file_digest(file, "sha256").hexdigest() == str(entry["sha256"])
    except OSError:
        return False
