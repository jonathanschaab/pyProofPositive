"""Bundled guarantees stubs for Python builtins and core container methods."""

@pure
@terminates
@no_raise
@complexity(O("1"))
@returns(type=int, ge=0)
def len(obj: object) -> int: ...

@pure
@terminates
@no_raise
@complexity(O("1"))
@returns(ge=0)
def abs(x: int) -> int: ...

@pure
@terminates
@no_raise(allowed=(ValueError,))
@complexity(O("n"))
def min(iterable: object) -> object: ...

@pure
@terminates
@no_raise(allowed=(ValueError,))
@complexity(O("n"))
def max(iterable: object) -> object: ...

@pure
@terminates
@no_raise
@complexity(O("n"))
def sum(iterable: object) -> int: ...

@pure
@terminates
@no_raise
@complexity(O("n"))
def all(iterable: object) -> bool: ...

@pure
@terminates
@no_raise
@complexity(O("n"))
def any(iterable: object) -> bool: ...

@pure
@terminates
@no_raise
@complexity(O("n log n"))
def sorted(iterable: object) -> list: ...

@pure
@terminates
@no_raise(allowed=(ValueError,))
@complexity(O("1"))
def range(stop: int) -> object: ...

@pure
@terminates
@no_raise
@complexity(O("1"))
def enumerate(iterable: object) -> object: ...

@pure
@terminates
@no_raise
@complexity(O("1"))
def zip(a: object, b: object) -> object: ...

@pure
@terminates
@no_raise
@complexity(O("1"))
def reversed(seq: object) -> object: ...

@pure
@terminates
@no_raise(allowed=(ValueError, TypeError))
@complexity(O("1"))
def int(x: object) -> int: ...

@pure
@terminates
@no_raise(allowed=(ValueError, OverflowError, TypeError))
@complexity(O("1"))
def float(x: object) -> float: ...

@pure
@terminates
@no_raise
@complexity(O("1"))
def bool(x: object) -> bool: ...

@pure
@terminates
@no_raise
@complexity(O("n"))
def str(x: object) -> str: ...

@pure
@terminates
@no_raise
@complexity(O("n"))
def list(x: object) -> list: ...

@pure
@terminates
@no_raise
@complexity(O("n"))
def tuple(x: object) -> tuple: ...

@pure
@terminates
@no_raise
@complexity(O("n"))
def dict(x: object) -> dict: ...

@pure
@terminates
@no_raise
@complexity(O("n"))
def set(x: object) -> set: ...

@pure
@terminates
@no_raise
@complexity(O("n"))
def frozenset(x: object) -> frozenset: ...

@pure
@terminates
@no_raise
@complexity(O("1"))
def isinstance(obj: object, cls: object) -> bool: ...

@pure
@terminates
@no_raise
@complexity(O("1"))
def issubclass(cls: object, parent: object) -> bool: ...

@pure
@terminates
@no_raise
@complexity(O("1"))
def round(x: float) -> int: ...

@pure
@terminates
@no_raise(allowed=(ZeroDivisionError, OverflowError))
@complexity(O("1"))
def pow(base: int, exp: int) -> int: ...

@pure
@terminates
@no_raise(allowed=(ZeroDivisionError,))
@complexity(O("1"))
def divmod(a: int, b: int) -> tuple: ...

@pure
@terminates
@no_raise
@complexity(O("1"))
def ord(c: str) -> int: ...

@pure
@terminates
@no_raise(allowed=(ValueError,))
@complexity(O("1"))
def chr(i: int) -> str: ...

@pure
@terminates
@no_raise
@complexity(O("n"))
def repr(x: object) -> str: ...

@pure
@terminates
@no_raise
@complexity(O("1"))
def callable(x: object) -> bool: ...

@nondeterministic
@no_io
@terminates
@no_raise
@complexity(O("1"))
def id(x: object) -> int: ...

@nondeterministic
@no_io
@terminates
@no_raise(allowed=(TypeError,))
@complexity(O("1"))
def hash(x: object) -> int: ...

@io
@sink("io")
@terminates
@no_raise
def print(value: object) -> None: ...

@io
@blocking
@sink("io")
@no_raise(allowed=(EOFError,))
def input(prompt: str) -> str: ...

@io
@blocking
@sink("file")
@no_raise(allowed=(OSError,))
def open(file: str) -> object: ...


class list:
    @impure
    @no_io
    @terminates
    @no_raise
    @complexity(O("1"))
    def append(self, item: object) -> None: ...

    @impure
    @no_io
    @terminates
    @no_raise
    @complexity(O("n"))
    def extend(self, items: object) -> None: ...

    @impure
    @no_io
    @terminates
    @no_raise(allowed=(IndexError,))
    @complexity(O("1"))
    def pop(self) -> object: ...

    @impure
    @no_io
    @terminates
    @no_raise
    @complexity(O("n"))
    def insert(self, index: int, item: object) -> None: ...

    @impure
    @no_io
    @terminates
    @no_raise(allowed=(ValueError,))
    @complexity(O("n"))
    def remove(self, item: object) -> None: ...

    @impure
    @no_io
    @terminates
    @no_raise
    @complexity(O("1"))
    def clear(self) -> None: ...

    @impure
    @no_io
    @terminates
    @no_raise
    @complexity(O("n log n"))
    def sort(self) -> None: ...

    @impure
    @no_io
    @terminates
    @no_raise
    @complexity(O("n"))
    def reverse(self) -> None: ...

    @pure
    @terminates
    @no_raise
    @complexity(O("n"))
    def copy(self) -> list: ...

    @pure
    @terminates
    @no_raise
    @complexity(O("n"))
    def count(self, item: object) -> int: ...

    @pure
    @terminates
    @no_raise(allowed=(ValueError,))
    @complexity(O("n"))
    def index(self, item: object) -> int: ...


class dict:
    @pure
    @terminates
    @no_raise
    @complexity(O("1"))
    def get(self, key: object) -> object: ...

    @pure
    @terminates
    @no_raise
    @complexity(O("1"))
    def keys(self) -> object: ...

    @pure
    @terminates
    @no_raise
    @complexity(O("1"))
    def values(self) -> object: ...

    @pure
    @terminates
    @no_raise
    @complexity(O("1"))
    def items(self) -> object: ...

    @pure
    @terminates
    @no_raise
    @complexity(O("n"))
    def copy(self) -> dict: ...

    @impure
    @no_io
    @terminates
    @no_raise
    @complexity(O("n"))
    def update(self, other: object) -> None: ...

    @impure
    @no_io
    @terminates
    @no_raise(allowed=(KeyError,))
    @complexity(O("1"))
    def pop(self, key: object) -> object: ...

    @impure
    @no_io
    @terminates
    @no_raise
    @complexity(O("1"))
    def clear(self) -> None: ...

    @impure
    @no_io
    @terminates
    @no_raise
    @complexity(O("1"))
    def setdefault(self, key: object, default: object) -> object: ...


class set:
    @impure
    @no_io
    @terminates
    @no_raise
    @complexity(O("1"))
    def add(self, item: object) -> None: ...

    @impure
    @no_io
    @terminates
    @no_raise
    @complexity(O("1"))
    def discard(self, item: object) -> None: ...

    @impure
    @no_io
    @terminates
    @no_raise(allowed=(KeyError,))
    @complexity(O("1"))
    def remove(self, item: object) -> None: ...

    @impure
    @no_io
    @terminates
    @no_raise
    @complexity(O("1"))
    def clear(self) -> None: ...

    @impure
    @no_io
    @terminates
    @no_raise
    @complexity(O("n"))
    def update(self, other: object) -> None: ...

    @pure
    @terminates
    @no_raise
    @complexity(O("n"))
    def copy(self) -> set: ...


class str:
    @pure
    @terminates
    @no_raise
    @complexity(O("n"))
    def lower(self) -> str: ...

    @pure
    @terminates
    @no_raise
    @complexity(O("n"))
    def upper(self) -> str: ...

    @pure
    @terminates
    @no_raise
    @complexity(O("n"))
    def strip(self) -> str: ...

    @pure
    @terminates
    @no_raise
    @complexity(O("n"))
    def replace(self, old: str, new: str) -> str: ...

    @pure
    @terminates
    @no_raise
    @complexity(O("n"))
    def split(self, sep: str) -> list: ...

    @pure
    @terminates
    @no_raise
    @complexity(O("n"))
    def join(self, items: object) -> str: ...

    @pure
    @terminates
    @no_raise(allowed=(KeyError, IndexError, ValueError))
    @complexity(O("n"))
    def format(self, value: object) -> str: ...

    @pure
    @terminates
    @no_raise
    @complexity(O("n"))
    def startswith(self, prefix: str) -> bool: ...

    @pure
    @terminates
    @no_raise
    @complexity(O("n"))
    def endswith(self, suffix: str) -> bool: ...

    @pure
    @terminates
    @no_raise
    @complexity(O("n"))
    def find(self, sub: str) -> int: ...

    @pure
    @terminates
    @no_raise
    @complexity(O("n"))
    def isdigit(self) -> bool: ...

    @pure
    @terminates
    @no_raise
    @complexity(O("n"))
    def isalpha(self) -> bool: ...

    @pure
    @terminates
    @no_raise
    @complexity(O("n"))
    def encode(self) -> bytes: ...
