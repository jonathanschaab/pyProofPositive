"""Bundled guarantees stubs for re."""

@pure
@terminates
@no_raise(allowed=(TypeError,))
@complexity(O("n"))
def escape(pattern: str) -> str: ...

@pure
@no_raise(allowed=(re.PatternError, TypeError))
def match(pattern: str, string: str) -> object: ...

@pure
@no_raise(allowed=(re.PatternError, TypeError))
def search(pattern: str, string: str) -> object: ...

@no_raise(allowed=(re.PatternError, TypeError, IndexError))
def sub(pattern: str, repl: str, string: str) -> str: ...
