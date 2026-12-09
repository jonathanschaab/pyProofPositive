"""Bundled guarantees stubs for sqlite3."""

@io
@blocking
@sink("file")
def connect(database: str) -> object: ...


class Cursor:
    @io
    @blocking
    @sink("sql")
    def execute(self, sql: str, parameters: object = (), /) -> object: ...

    @io
    @blocking
    @sink("sql")
    def executescript(self, sql: str, /) -> object: ...

    @io
    @blocking
    def fetchall(self, /) -> list: ...

    @io
    @blocking
    def fetchone(self, /) -> object: ...


class Connection:
    @io
    @blocking
    @sink("sql")
    def execute(self, sql: str, parameters: object = (), /) -> object: ...

    @io
    @blocking
    def commit(self, /) -> None: ...

    @io
    @blocking
    def close(self, /) -> None: ...
