"""Bundled guarantees stubs for threading."""

class Lock:
    @blocking
    @impure
    @no_io
    def acquire(self) -> bool: ...

    @impure
    @no_io
    @no_raise(allowed=(RuntimeError,))
    def release(self) -> None: ...


class RLock:
    @blocking
    @impure
    @no_io
    def acquire(self) -> bool: ...

    @impure
    @no_io
    @no_raise(allowed=(RuntimeError,))
    def release(self) -> None: ...
