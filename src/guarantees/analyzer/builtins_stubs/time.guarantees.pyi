"""Bundled guarantees stubs for time."""

@blocking
@io
@terminates
@no_raise(allowed=(ValueError,))
def sleep(secs: float) -> None: ...

@nondeterministic
@no_io
@non_blocking
@terminates
@no_raise
@complexity(O("1"))
def time() -> float: ...

@nondeterministic
@no_io
@non_blocking
@terminates
@no_raise
@complexity(O("1"))
def monotonic() -> float: ...

@nondeterministic
@no_io
@non_blocking
@terminates
@no_raise
@complexity(O("1"))
def perf_counter() -> float: ...
