"""Bundled guarantees stubs for json."""

@pure
@terminates
@no_raise(allowed=(TypeError, ValueError, RecursionError))
def dumps(
    obj: object,
    *,
    skipkeys: bool = False,
    ensure_ascii: bool = True,
    check_circular: bool = True,
    allow_nan: bool = True,
    cls: object = None,
    indent: object = None,
    separators: object = None,
    default: object = None,
    sort_keys: bool = False,
) -> str: ...

@pure
@terminates
@no_raise(allowed=(ValueError, TypeError, RecursionError))
@complexity(O("n"))
def loads(
    s: object,
    *,
    cls: object = None,
    object_hook: object = None,
    parse_float: object = None,
    parse_int: object = None,
    parse_constant: object = None,
    object_pairs_hook: object = None,
    strict: bool = True,
) -> object: ...

@io
@blocking
@sink("file")
def dump(
    obj: object,
    fp: object,
    *,
    skipkeys: bool = False,
    ensure_ascii: bool = True,
    check_circular: bool = True,
    allow_nan: bool = True,
    cls: object = None,
    indent: object = None,
    separators: object = None,
    default: object = None,
    sort_keys: bool = False,
) -> None: ...

@io
@blocking
@sink("file")
def load(
    fp: object,
    *,
    cls: object = None,
    object_hook: object = None,
    parse_float: object = None,
    parse_int: object = None,
    parse_constant: object = None,
    object_pairs_hook: object = None,
    strict: bool = True,
) -> object: ...
