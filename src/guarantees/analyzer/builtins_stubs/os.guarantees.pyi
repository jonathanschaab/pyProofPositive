"""Bundled guarantees stubs for os."""

@io
@blocking
@sink("shell")
def system(command: str) -> int: ...

@io
@blocking
@sink("file")
def remove(path: str) -> None: ...

@io
@blocking
@sink("file")
def listdir(path: str | None = None) -> list: ...

@io
@nondeterministic
@no_raise(allowed=(TypeError,))
def getenv(key: str, default: object = None) -> object: ...

@io
@nondeterministic
@no_raise(allowed=(ValueError, OverflowError, TypeError, OSError))
def urandom(n: int, /) -> bytes: ...
