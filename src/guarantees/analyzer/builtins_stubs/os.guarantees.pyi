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
def listdir(path: str) -> list: ...

@io
@nondeterministic
@no_raise
def getenv(key: str) -> str: ...

@io
@nondeterministic
@no_raise
def urandom(n: int) -> bytes: ...
