"""Bundled guarantees stubs for random."""

@nondeterministic
@impure
@no_io
@non_blocking
@terminates
@no_raise
@complexity(O("1"))
def random() -> float: ...

@nondeterministic
@impure
@no_io
@non_blocking
@terminates
@no_raise(allowed=(ValueError, TypeError))
@complexity(O("1"))
def randint(a: int, b: int) -> int: ...

@nondeterministic
@impure
@no_io
@non_blocking
@terminates
@no_raise(allowed=(IndexError, TypeError))
@complexity(O("1"))
def choice(seq: object) -> object: ...

@nondeterministic
@impure
@no_io
@non_blocking
@terminates
@no_raise(allowed=(TypeError,))
@complexity(O("n"))
def shuffle(seq: list) -> None: ...
