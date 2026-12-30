"""The C API (include/tinyasr.h, include/tinylid.h). Every call into native code goes through this module."""

from __future__ import annotations

import ctypes
import os
import sys
import threading
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from ctypes import POINTER, c_char_p, c_float, c_int, c_int32, c_size_t, c_uint32, c_void_p
from functools import cache
from pathlib import Path
from typing import Any

from ._types import TinyASRError

# tinyasr_version() these signatures are written for
API_VERSION = 10

FORKED = "tinyasr objects do not work after a fork: create them in the child process, or use another start method"

# name: (result, arguments); tests/test_native.py compares them with the headers
SIGNATURES: dict[str, tuple[Any, tuple[Any, ...]]] = {
    "tinyasr_version": (c_uint32, ()),
    "tinyasr_load_file": (c_void_p, (c_char_p, c_char_p, c_char_p, c_size_t)),
    "tinyasr_set_para_file": (c_int, (c_void_p, c_char_p, c_char_p, c_size_t)),
    "tinyasr_free": (None, (c_void_p,)),
    "tinyasr_lang_count": (c_uint32, (c_void_p,)),
    "tinyasr_lang": (c_char_p, (c_void_p, c_uint32)),
    "tinyasr_set_threads": (None, (c_void_p, c_uint32)),
    "tinyasr_session_new": (c_void_p, (c_void_p, c_char_p, c_void_p, c_uint32, c_int, c_char_p, c_size_t)),
    "tinyasr_session_push": (c_char_p, (c_void_p, c_void_p, c_size_t)),
    "tinyasr_session_finish": (c_char_p, (c_void_p,)),
    "tinyasr_session_lang": (c_char_p, (c_void_p,)),
    "tinyasr_session_set_context": (None, (c_void_p, c_char_p, c_char_p, c_char_p, c_float)),
    "tinyasr_session_free": (None, (c_void_p,)),
    "tinyasr_file_new": (c_void_p, (c_void_p, c_char_p, c_uint32, c_char_p, c_size_t)),
    "tinyasr_file_set_context": (None, (c_void_p, c_char_p, c_char_p, c_char_p, c_float)),
    "tinyasr_file_push": (None, (c_void_p, c_void_p, c_size_t)),
    "tinyasr_file_finish": (None, (c_void_p,)),
    "tinyasr_file_lang": (c_char_p, (c_void_p,)),
    "tinyasr_file_next": (c_char_p, (c_void_p,)),
    "tinyasr_file_free": (None, (c_void_p,)),
    "tinylid_load": (c_void_p, (c_void_p, c_size_t)),
    "tinylid_free": (None, (c_void_p,)),
    "tinylid_num_languages": (c_uint32, (c_void_p,)),
    "tinylid_language": (c_char_p, (c_void_p, c_uint32)),
    "tinylid_set_vad": (c_int32, (c_void_p, c_void_p, c_size_t)),
    "tinylid_set_threads": (None, (c_void_p, c_uint32)),
    "tinylid_detect": (
        c_int32,
        (c_void_p, c_void_p, c_size_t, c_char_p, c_char_p, c_size_t, POINTER(c_float)),
    ),
}


@cache
def library() -> ctypes.CDLL:
    """The engine, loaded on first use. ctypes lets other Python threads run during its calls."""
    name = {"win32": "tinyasr.dll", "darwin": "libtinyasr.dylib"}.get(sys.platform, "libtinyasr.so")
    try:
        lib = ctypes.CDLL(str(Path(__file__).with_name(name)))
    except OSError as error:
        raise TinyASRError(f"cannot load the tinyasr library: {error}") from error
    for function, (result, arguments) in SIGNATURES.items():
        native = getattr(lib, function)
        native.restype, native.argtypes = result, arguments
    if lib.tinyasr_version() != API_VERSION:
        raise TinyASRError(f"the tinyasr library has API version {lib.tinyasr_version()}, not {API_VERSION}")
    return lib


class Handle:
    """Owns one native object.

    Calls on it are serialized. It is freed exactly once: by close(), or else when it is collected. Closing it closes
    its children first (the recognitions of a model), and an open child keeps it alive.
    """

    def __init__(self, pointer: int, free: Callable[[int], None], parent: Handle | None = None) -> None:
        self._pointer = pointer
        self._pid = os.getpid()
        self._lock = threading.RLock()
        self._busy = False
        self._children: weakref.WeakSet[Handle] = weakref.WeakSet()
        # the finalizer refers to the parent, so the parent cannot be freed first, even by the cycle collector
        self._finalizer = weakref.finalize(self, _free, free, pointer, self._pid, parent)
        # not at exit: a daemon thread may still be inside the engine, and the system takes the memory back anyway
        self._finalizer.atexit = False

    def _forked(self) -> bool:
        # the engine's threads do not exist in a forked child, and any lock, also this object's, may be held for ever
        return os.getpid() != self._pid

    def _enter(self) -> None:
        # the lock lets its own thread in again; that only happens when a signal handler interrupts a call
        if self._busy:
            raise RuntimeError("a signal handler cannot use the tinyasr object whose call it interrupted")

    @contextmanager
    def held(self) -> Iterator[None]:
        """Keeps other threads out between several calls."""
        if self._forked():
            raise RuntimeError(FORKED)
        with self._lock:
            yield

    def call(self, function: Callable[..., Any], *arguments: Any) -> Any:
        """function(pointer, *arguments), with the object locked."""
        if self._forked():
            raise RuntimeError(FORKED)
        with self._lock:
            self._enter()
            if not self._finalizer.alive:
                raise ValueError("this tinyasr object is closed")
            self._busy = True
            try:
                return function(self._pointer, *arguments)
            finally:
                self._busy = False

    def open(self, create: Callable[[int], int | None], free: Callable[[int], None]) -> Handle | None:
        """A child made by create(pointer); None if that returns NULL."""

        def make(pointer: int) -> Handle | None:
            made = create(pointer)
            if not made:
                return None
            child = Handle(made, free, self)
            self._children.add(child)
            return child

        child: Handle | None = self.call(make)
        return child

    def close(self) -> None:
        if self._forked():
            return
        with self._lock:
            self._enter()
            for child in list(self._children):
                child.close()
            self._finalizer()


def _free(free: Callable[[int], None], pointer: int, pid: int, parent: Handle | None) -> None:
    # in a forked child freeing would wait for threads that do not exist there
    if os.getpid() == pid:
        free(pointer)


class ErrorText:
    """Room for the reason the engine gives when it refuses something."""

    def __init__(self) -> None:
        self.buffer = ctypes.create_string_buffer(1024)

    def __str__(self) -> str:
        return self.buffer.value.decode("utf-8", "replace")


def c_text(text: str, what: str) -> bytes:
    """UTF-8 for the C API, which would silently stop at a NUL."""
    if not isinstance(text, str):
        raise TypeError(f"{what} must be a string, not {type(text).__name__}")
    if "\0" in text:
        raise ValueError(f"{what} contains a NUL character")
    return text.encode()


def c_path(path: str | os.PathLike[str]) -> bytes:
    """A readable file's path for the C API. Python's own errors say more than the engine's "cannot read"."""
    with open(path, "rb"):
        pass
    try:
        return os.fsdecode(path).encode()
    except UnicodeEncodeError as error:
        raise ValueError(f"the engine needs a path that is valid UTF-8: {path!r}") from error


def bounded(value: int, what: str, most: int) -> int:
    """An integer from 1 to `most`: the engine trusts these numbers, and a huge one can end the process."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{what} must be an integer, not {type(value).__name__}")
    if not 1 <= value <= most:
        raise ValueError(f"{what} must be from 1 to {most}, not {value}")
    return value
