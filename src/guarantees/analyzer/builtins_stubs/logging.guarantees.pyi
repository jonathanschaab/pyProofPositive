"""Bundled guarantees stubs for logging."""

@io
@blocking
@sink("log")
@terminates
@no_raise(allowed=(OSError, KeyError, ValueError, TypeError))
def debug(msg: object) -> None: ...

@io
@blocking
@sink("log")
@terminates
@no_raise(allowed=(OSError, KeyError, ValueError, TypeError))
def info(msg: object) -> None: ...

@io
@blocking
@sink("log")
@terminates
@no_raise(allowed=(OSError, KeyError, ValueError, TypeError))
def warning(msg: object) -> None: ...

@io
@blocking
@sink("log")
@terminates
@no_raise(allowed=(OSError, KeyError, ValueError, TypeError))
def error(msg: object) -> None: ...

@io
@blocking
@sink("log")
@terminates
@no_raise(allowed=(OSError, KeyError, ValueError, TypeError))
def critical(msg: object) -> None: ...


class Logger:
    @io
    @blocking
    @sink("log")
    @terminates
    @no_raise(allowed=(OSError, KeyError, ValueError, TypeError))
    def debug(self, msg: object) -> None: ...

    @io
    @blocking
    @sink("log")
    @terminates
    @no_raise(allowed=(OSError, KeyError, ValueError, TypeError))
    def info(self, msg: object) -> None: ...

    @io
    @blocking
    @sink("log")
    @terminates
    @no_raise(allowed=(OSError, KeyError, ValueError, TypeError))
    def warning(self, msg: object) -> None: ...

    @io
    @blocking
    @sink("log")
    @terminates
    @no_raise(allowed=(OSError, KeyError, ValueError, TypeError))
    def error(self, msg: object) -> None: ...

    @io
    @blocking
    @sink("log")
    @terminates
    @no_raise(allowed=(OSError, KeyError, ValueError, TypeError))
    def critical(self, msg: object) -> None: ...
