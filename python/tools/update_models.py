"""Writes src/pytinyasr/models.json for the official models as they are now. Run it when they change:

    python tools/update_models.py            (downloads every model once, ~1.3 GB, and keeps none)

Needs the package installed: the languages of a model are what the engine reads from it.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import sys
import tempfile
import urllib.request
import zlib
from pathlib import Path
from typing import Any

from pytinyasr import Model

REPOSITORY = "TelegramMessenger/TinyASR"
API = f"https://huggingface.co/api/models/{REPOSITORY}"
OUTPUT = Path(__file__).parents[1] / "src" / "pytinyasr" / "models.json"
VAD = "silero_vad.onnx"
# for a language that several models have: the one the README reports
PREFERRED = {"en": "en-ru-uk.tzf", "fa": "fa.tzf", "bn": "bn.tzf"}


def get(url: str) -> Any:
    return urllib.request.urlopen(url, timeout=60)  # noqa: S310 (https constants)


def describe(revision: str, item: dict[str, Any], directory: Path) -> tuple[str, dict[str, Any]]:
    """Downloads one file, checks it against Hugging Face's checksum, and leaves it unpacked in directory."""
    name = Path(item["path"]).name.removesuffix(".gz")
    packed, unpacked, gzip = hashlib.sha256(), hashlib.sha256(), zlib.decompressobj(wbits=31)
    url = f"https://huggingface.co/{REPOSITORY}/resolve/{revision}/{item['path']}"
    with get(url) as response, open(directory / name, "wb") as output:
        while block := response.read(1 << 20):
            packed.update(block)
            data = gzip.decompress(block)
            unpacked.update(data)
            output.write(data)
        size = output.tell()
    if packed.hexdigest() != item["lfs"]["oid"] or not gzip.eof:
        sys.exit(f"{name}: damaged download")
    return name, {
        "gz_size": item["size"], "gz_sha256": packed.hexdigest(), "size": size, "sha256": unpacked.hexdigest()
    }  # fmt: skip


def main() -> None:
    revision = json.load(get(API))["sha"]
    items = [i for i in json.load(get(f"{API}/tree/{revision}/models")) if i["path"].endswith(".gz")]
    languages: dict[str, list[str]] = {}
    with tempfile.TemporaryDirectory() as temporary, concurrent.futures.ThreadPoolExecutor(6) as pool:
        directory = Path(temporary)
        files = dict(sorted(pool.map(lambda item: describe(revision, item, directory), items)))
        for name in files:
            if name.endswith(".tzf"):
                with Model(directory / name, directory / VAD) as model:
                    for language in model.languages:
                        languages.setdefault(language, []).append(name)
    unclear = [code for code, names in languages.items() if len(names) > 1 and code not in PREFERRED]
    if unclear:
        sys.exit(f"several models have {', '.join(unclear)}: choose one in PREFERRED")
    chosen = {code: PREFERRED.get(code, names[0]) for code, names in sorted(languages.items())}
    manifest = {"repository": REPOSITORY, "revision": revision, "files": files, "languages": chosen}
    OUTPUT.write_text(json.dumps(manifest, indent=1) + "\n", "utf-8")
    print(f"{len(files)} files, {len(chosen)} languages, revision {revision}")


if __name__ == "__main__":
    main()
