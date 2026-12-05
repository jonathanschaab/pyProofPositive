"""Bundled guarantees stubs for html."""

@pure
@terminates
@no_raise
@sanitizer(sink="html")
@complexity(O("n"))
def escape(s: str) -> str: ...

@pure
@terminates
@no_raise
@complexity(O("n"))
def unescape(s: str) -> str: ...
