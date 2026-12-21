"""Bundled guarantees stubs for asyncio."""

@read_only
@non_blocking
@no_io
@no_raise(allowed=(ValueError, TypeError, asyncio.CancelledError))
def sleep(delay: float) -> None: ...

@non_blocking
def gather(coro: object) -> list: ...

@non_blocking
def wait_for(coro: object, timeout: float) -> object: ...
