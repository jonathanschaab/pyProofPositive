"""Bundled guarantees stubs for sys."""

@io
@no_raise(allowed=(SystemExit,))
def exit(code: int) -> None: ...
