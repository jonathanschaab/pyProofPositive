"""Bundled guarantees stubs for subprocess."""

@io
@blocking
@sink("shell")
def run(args: object) -> object: ...

@io
@blocking
@sink("shell")
def call(args: object) -> int: ...

@io
@blocking
@sink("shell")
def check_output(args: object) -> bytes: ...

@io
@blocking
@sink("shell")
def Popen(args: object) -> object: ...
