"""Bundled guarantees stubs for socket."""

@io
@blocking
@sink("network")
def create_connection(address: object) -> object: ...


class socket:
    @io
    @blocking
    @sink("network")
    def connect(self, address: object, /) -> None: ...

    @io
    @blocking
    @sink("network")
    def send(self, data: bytes) -> int: ...

    @io
    @blocking
    @sink("network")
    def sendall(self, data: bytes) -> None: ...

    @io
    @blocking
    @sink("network")
    def recv(self, bufsize: int) -> bytes: ...

    @io
    def close(self) -> None: ...
