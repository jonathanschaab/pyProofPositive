"""Bundled guarantees stubs for Python builtins and core container methods."""

@pure
@non_blocking
@terminates
@no_raise(allowed=(TypeError, OverflowError))
@complexity(O("1"))
@returns(type=int, ge=0)
def len(obj: object, /) -> int: ...

@pure
@non_blocking
@terminates
@no_raise(allowed=(TypeError,))
@complexity(O("1"))
def abs(x: object, /) -> object: ...

@pure
@terminates
@no_raise(allowed=(ValueError, TypeError))
@complexity(O("n"))
def min(iterable: object) -> object: ...

@pure
@terminates
@no_raise(allowed=(ValueError, TypeError))
@complexity(O("n"))
def max(iterable: object) -> object: ...

@pure
@terminates
@no_raise(allowed=(TypeError,))
def sum(iterable: object, /, start: object = 0) -> object: ...

@pure
@terminates
@no_raise(allowed=(TypeError,))
@complexity(O("n"))
def all(iterable: object, /) -> bool: ...

@pure
@terminates
@no_raise(allowed=(TypeError,))
@complexity(O("n"))
def any(iterable: object, /) -> bool: ...

@pure
@terminates
@no_raise(allowed=(TypeError,))
@complexity(O("n log n"))
def sorted(iterable: object, /) -> list: ...

@pure
@non_blocking
@terminates
@no_raise(allowed=(ValueError, TypeError))
@complexity(O("1"))
def range(start_or_stop: int, stop: int | None = None, step: int = 1, /) -> object: ...

@pure
@non_blocking
@terminates
@no_raise(allowed=(TypeError,))
@complexity(O("1"))
def enumerate(iterable: object, start: int = 0) -> object: ...

@pure
@non_blocking
@terminates
@no_raise(allowed=(TypeError, ValueError))
@complexity(O("1"))
def zip(a: object, b: object) -> object: ...

@pure
@non_blocking
@terminates
@no_raise(allowed=(TypeError,))
@complexity(O("1"))
def reversed(seq: object, /) -> object: ...

@pure
@terminates
@no_raise(allowed=(ValueError, TypeError, OverflowError))
@complexity(O("n^2"))
def int(x: object = 0, /) -> int: ...

@pure
@terminates
@no_raise(allowed=(ValueError, OverflowError, TypeError))
@complexity(O("n"))
def float(x: object = 0.0, /) -> float: ...

@pure
@non_blocking
@terminates
@no_raise
@complexity(O("1"))
def bool(x: object = False, /) -> bool: ...

@pure
@terminates
@no_raise(allowed=(ValueError, UnicodeDecodeError, TypeError, LookupError))
@complexity(O("n^2"))
def str(object: object = "") -> str: ...

@pure
@terminates
@no_raise(allowed=(TypeError,))
@complexity(O("n"))
def list(iterable: object = (), /) -> list: ...

@pure
@terminates
@no_raise(allowed=(TypeError,))
@complexity(O("n"))
def tuple(iterable: object = (), /) -> tuple: ...

@pure
@terminates
@no_raise(allowed=(TypeError, ValueError))
@complexity(O("n"))
def dict(x: object = (), /) -> dict: ...

@pure
@terminates
@no_raise(allowed=(TypeError,))
@complexity(O("n"))
def set(iterable: object = (), /) -> set: ...

@pure
@terminates
@no_raise(allowed=(TypeError,))
@complexity(O("n"))
def frozenset(iterable: object = (), /) -> frozenset: ...

@pure
@non_blocking
@terminates
@no_raise(allowed=(TypeError,))
@complexity(O("1"))
def isinstance(obj: object, cls: object, /) -> bool: ...

@pure
@non_blocking
@terminates
@no_raise(allowed=(TypeError,))
@complexity(O("1"))
def issubclass(cls: object, parent: object, /) -> bool: ...

@pure
@non_blocking
@terminates
@no_raise(allowed=(ValueError, OverflowError, TypeError))
@complexity(O("1"))
def round(number: float, ndigits: int | None = None) -> object: ...

@pure
@terminates
@no_raise(allowed=(ZeroDivisionError, OverflowError, ValueError, TypeError))
def pow(base: object, exp: object, mod: object = None) -> object: ...

@pure
@non_blocking
@terminates
@no_raise(allowed=(ZeroDivisionError, OverflowError, TypeError))
@complexity(O("1"))
def divmod(a: int, b: int, /) -> tuple: ...

@pure
@non_blocking
@terminates
@no_raise(allowed=(TypeError,))
@complexity(O("1"))
def ord(c: str, /) -> int: ...

@pure
@non_blocking
@terminates
@no_raise(allowed=(ValueError, OverflowError, TypeError))
@complexity(O("1"))
def chr(i: int, /) -> str: ...

@read_only
@nondeterministic
@no_io
@terminates
@no_raise(allowed=(ValueError,))
@complexity(O("n^2"))
def repr(x: object, /) -> str: ...

@pure
@non_blocking
@terminates
@no_raise
@complexity(O("1"))
def callable(x: object, /) -> bool: ...

@read_only
@nondeterministic
@no_io
@non_blocking
@terminates
@no_raise
@complexity(O("1"))
def id(x: object, /) -> int: ...

@read_only
@nondeterministic
@no_io
@non_blocking
@terminates
@no_raise(allowed=(TypeError,))
@complexity(O("n"))
def hash(x: object, /) -> int: ...

@io
@blocking
@sink("io")
@terminates
@no_raise(allowed=(OSError, UnicodeEncodeError, ValueError, TypeError))
def print(
    *values: object,
    sep: str | None = " ",
    end: str | None = "\n",
    file: object = None,
    flush: bool = False,
) -> None: ...

@io
@blocking
@sink("io")
@no_raise(allowed=(EOFError, OSError, UnicodeDecodeError, UnicodeEncodeError, ValueError, RuntimeError, KeyboardInterrupt))
def input(prompt: str = "", /) -> str: ...

@io
@blocking
@sink("file")
@no_raise(allowed=(OSError, ValueError, LookupError, TypeError))
def open(file: str) -> object: ...


class list:
    @impure
    @deterministic
    @no_io
    @non_blocking
    @terminates
    @no_raise
    @complexity(O("n"))
    def append(self, item: object, /) -> None: ...

    @impure
    @deterministic
    @no_io
    @terminates
    @no_raise(allowed=(TypeError,))
    @complexity(O("n"))
    def extend(self, items: object, /) -> None: ...

    @impure
    @deterministic
    @no_io
    @terminates
    @no_raise(allowed=(IndexError, OverflowError, TypeError))
    @complexity(O("n"))
    def pop(self, index: int = -1, /) -> object: ...

    @impure
    @deterministic
    @no_io
    @terminates
    @no_raise(allowed=(OverflowError, TypeError))
    @complexity(O("n"))
    def insert(self, index: int, item: object, /) -> None: ...

    @impure
    @deterministic
    @no_io
    @terminates
    @no_raise(allowed=(ValueError,))
    def remove(self, item: object, /) -> None: ...

    @impure
    @deterministic
    @no_io
    @terminates
    @no_raise
    @complexity(O("n"))
    def clear(self, /) -> None: ...

    @impure
    @deterministic
    @no_io
    @terminates
    @no_raise(allowed=(TypeError, ValueError))
    @complexity(O("n log n"))
    def sort(self, /) -> None: ...

    @impure
    @deterministic
    @no_io
    @terminates
    @no_raise
    @complexity(O("n"))
    def reverse(self, /) -> None: ...

    @pure
    @terminates
    @no_raise
    @complexity(O("n"))
    def copy(self, /) -> list: ...

    @pure
    @terminates
    @no_raise
    def count(self, item: object, /) -> int: ...

    @pure
    @terminates
    @no_raise(allowed=(ValueError, TypeError))
    def index(self, item: object, start: int = 0, stop: int = 9223372036854775807, /) -> int: ...


class dict:
    @pure
    @non_blocking
    @terminates
    @no_raise(allowed=(TypeError,))
    @complexity(O("1"))
    def get(self, key: object, default: object = None, /) -> object: ...

    @pure
    @non_blocking
    @terminates
    @no_raise
    @complexity(O("1"))
    def keys(self, /) -> object: ...

    @pure
    @non_blocking
    @terminates
    @no_raise
    @complexity(O("1"))
    def values(self, /) -> object: ...

    @pure
    @non_blocking
    @terminates
    @no_raise
    @complexity(O("1"))
    def items(self, /) -> object: ...

    @pure
    @terminates
    @no_raise
    @complexity(O("n"))
    def copy(self, /) -> dict: ...

    @impure
    @deterministic
    @no_io
    @terminates
    @no_raise(allowed=(TypeError, ValueError))
    @complexity(O("n"))
    def update(self, other: object = (), /) -> None: ...

    @impure
    @deterministic
    @no_io
    @non_blocking
    @terminates
    @no_raise(allowed=(KeyError, TypeError))
    @complexity(O("1"))
    def pop(self, key: object, default: object = None, /) -> object: ...

    @impure
    @deterministic
    @no_io
    @non_blocking
    @terminates
    @no_raise(allowed=(KeyError,))
    @complexity(O("1"))
    def popitem(self, /) -> tuple: ...

    @impure
    @deterministic
    @no_io
    @terminates
    @no_raise
    @complexity(O("n"))
    def clear(self, /) -> None: ...

    @impure
    @deterministic
    @no_io
    @non_blocking
    @terminates
    @no_raise(allowed=(TypeError,))
    @complexity(O("n"))
    def setdefault(self, key: object, default: object = None, /) -> object: ...


class set:
    @impure
    @deterministic
    @no_io
    @non_blocking
    @terminates
    @no_raise(allowed=(TypeError,))
    @complexity(O("n"))
    def add(self, item: object, /) -> None: ...

    @impure
    @deterministic
    @no_io
    @non_blocking
    @terminates
    @no_raise(allowed=(TypeError,))
    @complexity(O("1"))
    def discard(self, item: object, /) -> None: ...

    @impure
    @deterministic
    @no_io
    @non_blocking
    @terminates
    @no_raise(allowed=(KeyError, TypeError))
    @complexity(O("1"))
    def remove(self, item: object, /) -> None: ...

    @impure
    @nondeterministic
    @no_io
    @non_blocking
    @terminates
    @no_raise(allowed=(KeyError,))
    @complexity(O("1"))
    def pop(self, /) -> object: ...

    @impure
    @deterministic
    @no_io
    @terminates
    @no_raise
    @complexity(O("n"))
    def clear(self, /) -> None: ...

    @impure
    @deterministic
    @no_io
    @terminates
    @no_raise(allowed=(TypeError,))
    def update(self, other: object = (), /) -> None: ...

    @impure
    @deterministic
    @no_io
    @terminates
    @no_raise(allowed=(TypeError,))
    def intersection_update(self, other: object = (), /) -> None: ...

    @impure
    @deterministic
    @no_io
    @terminates
    @no_raise(allowed=(TypeError,))
    def difference_update(self, other: object = (), /) -> None: ...

    @impure
    @deterministic
    @no_io
    @terminates
    @no_raise(allowed=(TypeError,))
    @complexity(O("n"))
    def symmetric_difference_update(self, other: object, /) -> None: ...

    @pure
    @terminates
    @no_raise
    @complexity(O("n"))
    def copy(self, /) -> set: ...


class str:
    @pure
    @terminates
    @no_raise
    @complexity(O("n"))
    def lower(self, /) -> str: ...

    @pure
    @terminates
    @no_raise
    @complexity(O("n"))
    def upper(self, /) -> str: ...

    @pure
    @terminates
    @no_raise(allowed=(TypeError,))
    def strip(self, chars: str | None = None, /) -> str: ...

    @pure
    @terminates
    @no_raise(allowed=(TypeError,))
    def lstrip(self, chars: str | None = None, /) -> str: ...

    @pure
    @terminates
    @no_raise(allowed=(TypeError,))
    def rstrip(self, chars: str | None = None, /) -> str: ...

    @pure
    @terminates
    @no_raise(allowed=(OverflowError, TypeError))
    def replace(self, old: str, new: str, count: int = -1, /) -> str: ...

    @pure
    @terminates
    @no_raise(allowed=(ValueError, OverflowError, TypeError))
    @complexity(O("n"))
    def split(self, /, sep: str | None = None, maxsplit: int = -1) -> list: ...

    @pure
    @terminates
    @no_raise(allowed=(TypeError,))
    def join(self, items: object, /) -> str: ...

    @pure
    @terminates
    @no_raise(allowed=(KeyError, IndexError, ValueError, AttributeError, TypeError))
    def format(self, value: object) -> str: ...

    @pure
    @terminates
    @no_raise(allowed=(TypeError,))
    @complexity(O("n"))
    def startswith(self, prefix: str, start: int | None = None, end: int | None = None, /) -> bool: ...

    @pure
    @terminates
    @no_raise(allowed=(TypeError,))
    @complexity(O("n"))
    def endswith(self, suffix: str, start: int | None = None, end: int | None = None, /) -> bool: ...

    @pure
    @terminates
    @no_raise(allowed=(TypeError,))
    def find(self, sub: str, start: int | None = None, end: int | None = None, /) -> int: ...

    @pure
    @terminates
    @no_raise
    @complexity(O("n"))
    def isdigit(self, /) -> bool: ...

    @pure
    @terminates
    @no_raise
    @complexity(O("n"))
    def isalpha(self, /) -> bool: ...

    @pure
    @terminates
    @no_raise(allowed=(UnicodeEncodeError, LookupError, TypeError))
    @complexity(O("n"))
    def encode(self, /, encoding: str = "utf-8", errors: str = "strict") -> bytes: ...
