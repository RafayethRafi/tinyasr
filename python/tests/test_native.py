import ctypes
import gc
import os
import re
import signal
import subprocess
import sys
import threading
import warnings
from pathlib import Path

import pytest

from pytinyasr import _native
from pytinyasr._native import Handle, bounded, c_path, c_text

ROOT = Path(__file__).parents[1]
INCLUDE = next(d for d in (ROOT.parent / "include", ROOT / "native" / "include") if d.is_dir())

VALUES = {"uint32_t": ctypes.c_uint32, "int32_t": ctypes.c_int32, "int": ctypes.c_int, "float": ctypes.c_float,
          "size_t": ctypes.c_size_t, "void": None}  # fmt: skip


def ctype(declaration: str, name: str):
    """The ctypes type for a C one. Data and opaque pointers are void*, strings char*."""
    if "(*" in declaration:
        return ctypes.c_void_p
    kind = re.sub(r"\bconst\b|\w+$" if "*" not in declaration else r"\bconst\b", "", declaration).strip()
    if "*" in kind:
        base = kind.split("*")[0].strip()
        if base == "char":
            return ctypes.c_char_p
        return ctypes.POINTER(ctypes.c_float) if name == "p_out" else ctypes.c_void_p
    return VALUES[kind]


def prototypes(names) -> dict:
    found = {}
    for header in ("tinyasr.h", "tinylid.h"):
        text = re.sub(r"/\*.*?\*/|//[^\n]*", " ", (INCLUDE / header).read_text("utf-8"), flags=re.S)
        for result, name, arguments in re.findall(r"([\w\s]+?[\s*]+)(tiny\w+)\s*\(((?:[^()]|\([^()]*\))*)\)\s*;", text):
            if name not in names:
                continue
            split = [a.strip() for a in re.split(r",(?![^(]*\))", arguments)]
            types = () if split == ["void"] else tuple(ctype(a, re.findall(r"\w+", a)[-1]) for a in split)
            found[name] = (ctype(f"{result.strip()} result", "result"), types)
    return found


def test_signatures_are_those_of_the_headers():
    assert prototypes(_native.SIGNATURES) == _native.SIGNATURES


def test_import_loads_no_native_code():
    code = "import sys, pytinyasr; from pytinyasr import _native; sys.exit(_native.library.cache_info().currsize)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


class Freed(list):
    """Stands for the C API's free functions."""

    def handle(self, pointer, parent=None):
        return Handle(pointer, self.append) if parent is None else parent.open(lambda _: pointer, self.append)


def test_close_frees_once_children_first():
    freed = Freed()
    parent = freed.handle(1)
    children = [freed.handle(2, parent), freed.handle(3, parent)]
    children[0].close()
    children[0].close()
    assert freed == [2]
    parent.close()
    parent.close()
    assert freed == [2, 3, 1]
    for handle in (parent, *children):
        with pytest.raises(ValueError, match="closed"):
            handle.call(lambda pointer: pytest.fail("called with a freed pointer"))
    with pytest.raises(ValueError, match="closed"):
        parent.open(lambda _: 4, freed.append)


def test_collected_children_first():
    freed = Freed()
    parent = freed.handle(1)
    child = freed.handle(2, parent)
    del parent
    gc.collect()
    assert freed == []  # the child still needs it
    del child
    gc.collect()
    assert freed == [2, 1]


def test_collected_children_first_in_a_cycle():
    class Owner:
        """A Model or a Stream, which a program may tie together."""

    freed, model, stream = Freed(), Owner(), Owner()
    model.handle = freed.handle(1)
    stream.handle = freed.handle(2, model.handle)
    model.stream, stream.model = stream, model
    del model, stream
    gc.collect()
    assert freed == [2, 1]


def test_null_child():
    assert Freed().handle(1).open(lambda _: None, pytest.fail) is None


def test_lock_is_released_when_a_call_fails():
    handle = Freed().handle(1)
    with pytest.raises(ZeroDivisionError):
        handle.call(lambda pointer: 1 / 0)
    assert handle.call(lambda pointer: pointer) == 1


def test_reentry_is_refused():
    handle = Freed().handle(1)
    with pytest.raises(RuntimeError, match="signal handler"):
        handle.call(lambda pointer: handle.close())
    with pytest.raises(RuntimeError, match="signal handler"):
        handle.call(lambda pointer: handle.call(lambda pointer: None))


def test_close_waits_for_a_call():
    freed = Freed()
    handle = freed.handle(1)
    inside, go = threading.Event(), threading.Event()

    def work(pointer):
        inside.set()
        go.wait(10)
        freed.append("returned")

    caller = threading.Thread(target=handle.call, args=(work,))
    closer = threading.Thread(target=handle.close)
    caller.start()
    inside.wait(10)
    closer.start()
    closer.join(0.1)
    assert closer.is_alive() and freed == []
    go.set()
    caller.join(10)
    closer.join(10)
    assert freed == ["returned", 1]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork")
def test_fork_neither_uses_nor_frees():
    freed = Freed()
    handle = freed.handle(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        pid = os.fork()
    if pid == 0:
        code = 1
        try:
            handle.call(lambda pointer: None)
        except RuntimeError:
            handle.close()
            code = 0 if freed == [] else 2
        finally:
            os._exit(code)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
    handle.close()
    assert freed == [1]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork")
def test_fork_during_a_call_of_another_thread():
    """The child gets the lock as it was, held by a thread that does not exist there."""
    freed = Freed()
    handle = freed.handle(1)
    inside, go = threading.Event(), threading.Event()
    caller = threading.Thread(target=handle.call, args=(lambda pointer: (inside.set(), go.wait(10)),))
    caller.start()
    inside.wait(10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        pid = os.fork()
    if pid == 0:
        signal.alarm(3)  # ends the child if it waits for the lock
        try:
            handle.call(lambda pointer: None)
        except RuntimeError:
            handle.close()
            os._exit(0 if freed == [] else 2)
        finally:
            os._exit(1)
    status = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
    go.set()
    caller.join(10)
    assert status == 0


def test_strings(tmp_path):
    assert c_text("è", "x") == "è".encode()
    with pytest.raises(ValueError, match="NUL"):
        c_text("en\0ru", "language")
    with pytest.raises(TypeError, match="language must be a string"):
        c_text(None, "language")
    with pytest.raises(FileNotFoundError):
        c_path(tmp_path / "missing")


@pytest.mark.parametrize("value", [0, -1, 257, 2**32 + 1])
def test_bounded_range(value):
    with pytest.raises(ValueError, match="from 1 to 256"):
        bounded(value, "beam", 256)


@pytest.mark.parametrize("value", [True, 1.0, "1", None])
def test_bounded_type(value):
    with pytest.raises(TypeError):
        bounded(value, "beam", 256)
