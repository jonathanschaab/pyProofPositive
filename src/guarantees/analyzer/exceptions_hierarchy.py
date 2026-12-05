"""Static Python standard-library exception subclass hierarchy."""

from __future__ import annotations

# Direct parent mapping for standard Python builtin exceptions.
_EXCEPTION_PARENTS: dict[str, tuple[str, ...]] = {
    "BaseException": (),
    "BaseExceptionGroup": ("BaseException",),
    "GeneratorExit": ("BaseException",),
    "KeyboardInterrupt": ("BaseException",),
    "SystemExit": ("BaseException",),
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
    "IOError": ("OSError",),
    "EnvironmentError": ("OSError",),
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
}

BUILTIN_EXCEPTION_NAMES: frozenset[str] = frozenset(_EXCEPTION_PARENTS)
BROAD_EXCEPTION_NAMES: frozenset[str] = frozenset({"BaseException", "Exception"})


def normalize_exc_name(name: str) -> str:
    """Strip optional ``builtins.`` prefix from an exception name."""
    if name.startswith("builtins."):
        return name[len("builtins.") :]
    return name


def is_exception_subclass(child: str, parent: str) -> bool | None:
    """Return True if ``child`` inherits from ``parent``, False if disjoint builtins, else None."""
    c = normalize_exc_name(child)
    p = normalize_exc_name(parent)
    if c == p:
        return True
    if p in ("BaseException", "Exception") and c in _EXCEPTION_PARENTS:
        pass
    elif c not in _EXCEPTION_PARENTS or p not in _EXCEPTION_PARENTS:
        return None
    stack = [c]
    visited: set[str] = set()
    while stack:
        cur = stack.pop()
        if cur == p:
            return True
        if cur in visited:
            continue
        visited.add(cur)
        stack.extend(_EXCEPTION_PARENTS.get(cur, ()))
    return False


def exception_is_covered(exc_name: str, allowed_or_caught: tuple[str, ...]) -> bool:
    """Return True only when ``exc_name`` is provably matched by ``allowed_or_caught``."""
    for target in allowed_or_caught:
        if is_exception_subclass(exc_name, target) is True:
            return True
    return False
