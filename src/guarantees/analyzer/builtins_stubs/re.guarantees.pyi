"""Bundled guarantees stubs for re."""

@pure
@terminates
@no_raise(allowed=(TypeError,))
@complexity(O("n"))
def escape(pattern: str) -> str: ...

@pure
@no_raise(allowed=(re.PatternError, TypeError, ValueError, OverflowError, RecursionError))
def match(pattern: str, string: str, flags: int = 0) -> object: ...

@pure
@no_raise(allowed=(re.PatternError, TypeError, ValueError, OverflowError, RecursionError))
def search(pattern: str, string: str, flags: int = 0) -> object: ...

@no_raise(allowed=(re.PatternError, TypeError, ValueError, IndexError, OverflowError, RecursionError))
def sub(pattern: str, repl: str, string: str, count: int = 0, flags: int = 0) -> str: ...
