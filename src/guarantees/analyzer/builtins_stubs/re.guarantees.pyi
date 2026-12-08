"""Bundled guarantees stubs for re."""

@pure
@terminates
@no_raise(allowed=(TypeError,))
@complexity(O("n"))
def escape(pattern: str) -> str: ...

@pure
@no_raise(allowed=(re.PatternError, TypeError, OverflowError))
def match(pattern: str, string: str) -> object: ...

@pure
@no_raise(allowed=(re.PatternError, TypeError, OverflowError))
def search(pattern: str, string: str) -> object: ...

@no_raise(allowed=(re.PatternError, TypeError, IndexError, OverflowError))
def sub(pattern: str, repl: str, string: str) -> str: ...
