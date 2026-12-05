"""Static Python standard-library exception subclass hierarchy."""

from __future__ import annotations

from collections.abc import Mapping

# Identical runtime aliases mapped to their canonical exception class name.
_EXCEPTION_ALIASES: dict[str, str] = {
    "IOError": "OSError",
    "EnvironmentError": "OSError",
    "WindowsError": "OSError",
    "re.error": "re.PatternError",
    "socket.error": "OSError",
    "socket.timeout": "TimeoutError",
}

# Direct parent mapping for standard Python builtin and common stdlib exceptions.
_EXCEPTION_PARENTS: dict[str, tuple[str, ...]] = {
    "BaseException": (),
    "BaseExceptionGroup": ("BaseException",),
    "GeneratorExit": ("BaseException",),
    "KeyboardInterrupt": ("BaseException",),
    "SystemExit": ("BaseException",),
    "asyncio.CancelledError": ("BaseException",),
    "Exception": ("BaseException",),
    "ExceptionGroup": ("BaseExceptionGroup", "Exception"),
    "ArithmeticError": ("Exception",),
    "FloatingPointError": ("ArithmeticError",),
    "OverflowError": ("ArithmeticError",),
    "ZeroDivisionError": ("ArithmeticError",),
    "AssertionError": ("Exception",),
    "AttributeError": ("Exception",),
    "BufferError": ("Exception",),
    "EOFError": ("Exception",),
    "ImportError": ("Exception",),
    "ModuleNotFoundError": ("ImportError",),
    "LookupError": ("Exception",),
    "IndexError": ("LookupError",),
    "KeyError": ("LookupError",),
    "MemoryError": ("Exception",),
    "NameError": ("Exception",),
    "UnboundLocalError": ("NameError",),
    "OSError": ("Exception",),
    "BlockingIOError": ("OSError",),
    "ChildProcessError": ("OSError",),
    "ConnectionError": ("OSError",),
    "BrokenPipeError": ("ConnectionError",),
    "ConnectionAbortedError": ("ConnectionError",),
    "ConnectionRefusedError": ("ConnectionError",),
    "ConnectionResetError": ("ConnectionError",),
    "FileExistsError": ("OSError",),
    "FileNotFoundError": ("OSError",),
    "InterruptedError": ("OSError",),
    "IsADirectoryError": ("OSError",),
    "NotADirectoryError": ("OSError",),
    "PermissionError": ("OSError",),
    "ProcessLookupError": ("OSError",),
    "TimeoutError": ("OSError",),
    "ReferenceError": ("Exception",),
    "RuntimeError": ("Exception",),
    "NotImplementedError": ("RuntimeError",),
    "PythonFinalizationError": ("RuntimeError",),
    "RecursionError": ("RuntimeError",),
    "StopAsyncIteration": ("Exception",),
    "StopIteration": ("Exception",),
    "SyntaxError": ("Exception",),
    "IndentationError": ("SyntaxError",),
    "TabError": ("IndentationError",),
    "_IncompleteInputError": ("SyntaxError",),
    "SystemError": ("Exception",),
    "TypeError": ("Exception",),
    "ValueError": ("Exception",),
    "UnicodeError": ("ValueError",),
    "UnicodeDecodeError": ("UnicodeError",),
    "UnicodeEncodeError": ("UnicodeError",),
    "UnicodeTranslateError": ("UnicodeError",),
    "Warning": ("Exception",),
    "DeprecationWarning": ("Warning",),
    "FutureWarning": ("Warning",),
    "PendingDeprecationWarning": ("Warning",),
    "RuntimeWarning": ("Warning",),
    "SyntaxWarning": ("Warning",),
    "UserWarning": ("Warning",),
    "BytesWarning": ("Warning",),
    "EncodingWarning": ("Warning",),
    "ImportWarning": ("Warning",),
    "ResourceWarning": ("Warning",),
    "UnicodeWarning": ("Warning",),
    # Common stdlib exceptions referenced by bundled stubs
    "re.PatternError": ("Exception",),
    "json.JSONDecodeError": ("ValueError",),
    "sqlite3.Error": ("Exception",),
    "sqlite3.DatabaseError": ("sqlite3.Error",),
    "sqlite3.IntegrityError": ("sqlite3.DatabaseError",),
    "sqlite3.OperationalError": ("sqlite3.DatabaseError",),
    "sqlite3.ProgrammingError": ("sqlite3.DatabaseError",),
    "subprocess.SubprocessError": ("Exception",),
    "subprocess.CalledProcessError": ("subprocess.SubprocessError",),
    "subprocess.TimeoutExpired": ("subprocess.SubprocessError",),
    "socket.gaierror": ("OSError",),
    "socket.herror": ("OSError",),
}

BUILTIN_EXCEPTION_NAMES: frozenset[str] = frozenset(
    name for name in _EXCEPTION_PARENTS if "." not in name
) | frozenset({"IOError", "EnvironmentError", "WindowsError"})

BROAD_EXCEPTION_NAMES: frozenset[str] = frozenset({"BaseException", "Exception"})


def normalize_exc_name(name: str) -> str:
    """Strip optional ``builtins.`` prefix and canonicalize Python exception aliases."""
    clean = name[len("builtins.") :] if name.startswith("builtins.") else name
    return _EXCEPTION_ALIASES.get(clean, clean)


def is_exception_subclass(
    child: str,
    parent: str,
    *,
    class_bases: Mapping[str, tuple[str, ...]] | None = None,
) -> bool | None:
    """Return True if ``child`` inherits from ``parent``, False if disjoint known classes, else None."""
    c = normalize_exc_name(child)
    p = normalize_exc_name(parent)
    if c == p:
        return True

    def _parents_of(cls_name: str) -> tuple[str, ...] | None:
        if cls_name in _EXCEPTION_PARENTS:
            return _EXCEPTION_PARENTS[cls_name]
        if class_bases and cls_name in class_bases:
            return tuple(normalize_exc_name(b) for b in class_bases[cls_name])
        return None

    c_known = _parents_of(c) is not None
    p_known = _parents_of(p) is not None
    if not c_known:
        return None

    stack = [c]
    visited: set[str] = set()
    saw_unknown_base = False
    while stack:
        cur = stack.pop()
        if cur == p:
            return True
        if cur in visited:
            continue
        visited.add(cur)
        parents = _parents_of(cur)
        if parents is None:
            saw_unknown_base = True
        else:
            stack.extend(parents)
    if saw_unknown_base or not p_known:
        return None
    return False


def exception_is_covered(
    exc_name: str,
    allowed_or_caught: tuple[str, ...],
    *,
    class_bases: Mapping[str, tuple[str, ...]] | None = None,
) -> bool:
    """Return True only when ``exc_name`` is provably matched by ``allowed_or_caught``."""
    for target in allowed_or_caught:
        if is_exception_subclass(exc_name, target, class_bases=class_bases) is True:
            return True
    return False
