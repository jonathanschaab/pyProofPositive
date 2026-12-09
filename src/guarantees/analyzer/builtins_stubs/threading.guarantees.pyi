"""Bundled guarantees stubs for threading."""

class Lock:
    @blocking
    @impure
    @no_io
    def acquire(self, /, blocking: bool = True, timeout: float = -1.0) -> bool: ...

    @impure
    @no_io
    @no_raise(allowed=(RuntimeError,))
    def release(self, /) -> None: ...


class RLock:
    @blocking
    @impure
    @no_io
    def acquire(self, /, blocking: bool = True, timeout: float = -1.0) -> bool: ...

    @impure
    @no_io
    @no_raise(allowed=(RuntimeError,))
    def release(self, /) -> None: ...
