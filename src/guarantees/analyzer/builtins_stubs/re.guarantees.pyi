"""Bundled guarantees stubs for re and hashlib/hmac/secrets helpers."""

@pure
@terminates
@no_raise
@complexity(O("n"))
def escape(pattern: str) -> str: ...

@pure
@no_raise(allowed=(ValueError,))
def match(pattern: str, string: str) -> object: ...

@pure
@no_raise(allowed=(ValueError,))
def search(pattern: str, string: str) -> object: ...

@pure
@no_raise(allowed=(ValueError,))
def sub(pattern: str, repl: str, string: str) -> str: ...
