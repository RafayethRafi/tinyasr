"""Builds the engine as a shared library and puts it into the package. Needs cargo (Rust 1.87 or newer)."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

LIBRARY = {"win32": "tinyasr.dll", "darwin": "libtinyasr.dylib"}.get(sys.platform, "libtinyasr.so")


class EngineHook(BuildHookInterface):
    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        if self.target_name != "wheel":
            return
        root = Path(self.root)
        # an sdist carries the engine in native/; in the repository it is the directory above
        engine = root / "native" if (root / "native" / "Cargo.toml").is_file() else root.parent
        cargo = shutil.which("cargo")
        if cargo is None:
            raise RuntimeError("building pytinyasr needs Rust 1.87 or newer: https://rustup.rs")
        command = [cargo, "rustc", "--release", "--lib", "--features", "c-api", "--crate-type", "cdylib"]
        command += ["--config", "profile.release.strip=true", "--message-format=json-render-diagnostics"]
        environment, tag, target = dict(os.environ), sysconfig.get_platform(), None
        if sys.platform == "darwin":
            # the tag promises what the library needs, not what this Python was built for
            arch = tag.rsplit("-", 1)[1].replace("universal2", platform.machine())
            target, version = {"arm64": ("aarch64", "11.0"), "x86_64": ("x86_64", "10.12")}[arch]
            target += "-apple-darwin"
            environment["MACOSX_DEPLOYMENT_TARGET"], tag = version, f"macosx-{version}-{arch}"
        elif sys.platform == "win32":
            # a 32-bit or emulated Python cannot load a library for cargo's own architecture
            target = {"win32": "i686", "win-amd64": "x86_64", "win-arm64": "aarch64"}[tag] + "-pc-windows-msvc"
        if target and "CARGO_BUILD_TARGET" not in environment:
            command += ["--target", target]
        if sys.platform == "darwin":
            # the default is the library's path on the machine that built it
            command += ["--", "-C", f"link-arg=-Wl,-install_name,@rpath/{LIBRARY}"]
        # fixed arguments, no shell
        cargo_run = subprocess.run(command, cwd=engine, env=environment, stdout=subprocess.PIPE, check=True)  # noqa: S603
        # cargo's settings decide where it puts the library, so ask cargo
        files = [Path(f) for line in cargo_run.stdout.splitlines() for f in json.loads(line).get("filenames", ())]
        library = next(file for file in files if file.name == LIBRARY)
        shutil.copyfile(engine / library, root / "src" / "pytinyasr" / LIBRARY)
        # the library knows nothing of Python: one wheel per platform serves every version
        build_data["pure_python"] = False
        build_data["tag"] = f"py3-none-{tag.replace('-', '_').replace('.', '_')}"
