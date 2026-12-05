"""Bundled guarantees stubs for logging."""

@io
@sink("log")
@terminates
@no_raise
def debug(msg: object) -> None: ...

@io
@sink("log")
@terminates
@no_raise
def info(msg: object) -> None: ...

@io
@sink("log")
@terminates
@no_raise
def warning(msg: object) -> None: ...

@io
@sink("log")
@terminates
@no_raise
def error(msg: object) -> None: ...

@io
@sink("log")
@terminates
@no_raise
def critical(msg: object) -> None: ...


class Logger:
    @io
    @sink("log")
    @terminates
    @no_raise
    def debug(self, msg: object) -> None: ...

    @io
    @sink("log")
    @terminates
    @no_raise
    def info(self, msg: object) -> None: ...

    @io
    @sink("log")
    @terminates
    @no_raise
    def warning(self, msg: object) -> None: ...

    @io
    @sink("log")
    @terminates
    @no_raise
    def error(self, msg: object) -> None: ...

    @io
    @sink("log")
    @terminates
    @no_raise
    def critical(self, msg: object) -> None: ...
