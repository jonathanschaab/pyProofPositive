"""Bundled guarantees stubs for asyncio."""

@non_blocking
@no_io
@terminates
@no_raise
def sleep(delay: float) -> None: ...

@non_blocking
def gather(coro: object) -> list: ...

@non_blocking
def wait_for(coro: object, timeout: float) -> object: ...
