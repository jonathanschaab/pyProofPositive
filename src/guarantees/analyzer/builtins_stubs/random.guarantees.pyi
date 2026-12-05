"""Bundled guarantees stubs for random."""

@nondeterministic
@impure
@no_io
@terminates
@no_raise
@complexity(O("1"))
def random() -> float: ...

@nondeterministic
@impure
@no_io
@terminates
@no_raise(allowed=(ValueError,))
@complexity(O("1"))
def randint(a: int, b: int) -> int: ...

@nondeterministic
@impure
@no_io
@terminates
@no_raise(allowed=(IndexError,))
@complexity(O("1"))
def choice(seq: object) -> object: ...

@nondeterministic
@impure
@no_io
@terminates
@no_raise
@complexity(O("n"))
def shuffle(seq: list) -> None: ...
