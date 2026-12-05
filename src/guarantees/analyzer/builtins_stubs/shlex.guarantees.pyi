"""Bundled guarantees stubs for shlex."""

@pure
@terminates
@no_raise
@sanitizer(sink="shell")
@complexity(O("n"))
def quote(s: str) -> str: ...
