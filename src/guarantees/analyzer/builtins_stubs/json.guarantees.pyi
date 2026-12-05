"""Bundled guarantees stubs for json."""

@pure
@terminates
@no_raise(allowed=(TypeError, ValueError))
@complexity(O("n"))
def dumps(obj: object) -> str: ...

@pure
@terminates
@no_raise(allowed=(ValueError, TypeError))
@complexity(O("n"))
def loads(s: str) -> object: ...

@io
@blocking
@sink("file")
def dump(obj: object, fp: object) -> None: ...

@io
@blocking
@sink("file")
def load(fp: object) -> object: ...
