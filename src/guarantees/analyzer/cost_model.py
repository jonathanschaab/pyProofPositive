"""Single source of truth for ghost time-tick and heap/stack memory cost models."""

from __future__ import annotations

from dataclasses import dataclass

from guarantees.complexity import BigO, O


@dataclass(frozen=True)
class MemoryModel:
    """Conservative CPython 64-bit allocation estimates (in bytes).

    Used to instrument the ``__bytes_allocated`` ghost counter for ``@max_memory``.
    See ``docs/soundness.md`` for model assumptions (e.g. arbitrary-precision ``int`` growth).
    """

    base_frame_bytes: int = 64
    int_bytes: int = 28
    float_bytes: int = 24
    bool_bytes: int = 0
    none_bytes: int = 0
    ref_slot_bytes: int = 8
    list_header_bytes: int = 56
    list_slot_bytes: int = 8
    tuple_header_bytes: int = 40
    tuple_slot_bytes: int = 8
    dict_header_bytes: int = 64
    dict_entry_bytes: int = 24
    set_header_bytes: int = 216
    set_entry_bytes: int = 16
    str_header_bytes: int = 49
    str_char_bytes: int = 4  # worst-case UCS-4 code points


DEFAULT_MEMORY_MODEL = MemoryModel()

# Asymptotic time cost table for primitive builtins and container methods.
# Single variable `n` denotes primary collection/string length (or integer value for gcd).
PRIMITIVE_TIME_COSTS: dict[str, BigO] = {
    "builtins.len": O("1"),
    "builtins.abs": O("1"),
    "builtins.int": O("1"),
    "builtins.float": O("1"),
    "builtins.bool": O("1"),
    "builtins.isinstance": O("1"),
    "builtins.issubclass": O("1"),
    "builtins.round": O("1"),
    "builtins.pow": O("1"),
    "builtins.divmod": O("1"),
    "builtins.ord": O("1"),
    "builtins.chr": O("1"),
    "builtins.range": O("1"),
    "builtins.enumerate": O("1"),
    "builtins.zip": O("1"),
    "builtins.reversed": O("1"),
    "builtins.callable": O("1"),
    "builtins.id": O("1"),
    "builtins.hash": O("1"),
    "builtins.min": O("n"),
    "builtins.max": O("n"),
    "builtins.sum": O("n"),
    "builtins.all": O("n"),
    "builtins.any": O("n"),
    "builtins.list": O("n"),
    "builtins.tuple": O("n"),
    "builtins.dict": O("n"),
    "builtins.set": O("n"),
    "builtins.frozenset": O("n"),
    "builtins.str": O("n"),
    "builtins.repr": O("n"),
    "builtins.sorted": O("n log n"),
    # list methods
    "list.append": O("1"),
    "list.pop": O("1"),
    "list.clear": O("1"),
    "list.copy": O("n"),
    "list.extend": O("n"),
    "list.insert": O("n"),
    "list.remove": O("n"),
    "list.reverse": O("n"),
    "list.count": O("n"),
    "list.index": O("n"),
    "list.sort": O("n log n"),
    # dict methods (expected O(1); see docs/soundness.md for hash-flooding caveat)
    "dict.get": O("1"),
    "dict.keys": O("1"),
    "dict.values": O("1"),
    "dict.items": O("1"),
    "dict.pop": O("1"),
    "dict.clear": O("1"),
    "dict.setdefault": O("1"),
    "dict.copy": O("n"),
    "dict.update": O("n"),
    # set methods
    "set.add": O("1"),
    "set.discard": O("1"),
    "set.remove": O("1"),
    "set.clear": O("1"),
    "set.copy": O("n"),
    "set.update": O("n"),
    # str methods
    "str.lower": O("n"),
    "str.upper": O("n"),
    "str.strip": O("n"),
    "str.replace": O("n"),
    "str.split": O("n"),
    "str.join": O("n"),
    "str.format": O("n"),
    "str.startswith": O("n"),
    "str.endswith": O("n"),
    "str.find": O("n"),
    "str.isdigit": O("n"),
    "str.isalpha": O("n"),
    "str.encode": O("n"),
    # math
    "math.sqrt": O("1"),
    "math.isqrt": O("1"),
    "math.floor": O("1"),
    "math.ceil": O("1"),
    "math.fabs": O("1"),
    "math.log": O("1"),
    "math.log2": O("1"),
    "math.isnan": O("1"),
    "math.isinf": O("1"),
    "math.isfinite": O("1"),
    "math.sin": O("1"),
    "math.cos": O("1"),
    "math.exp": O("1"),
    "math.gcd": O("log n"),
    # html / shlex / json
    "html.escape": O("n"),
    "html.unescape": O("n"),
    "shlex.quote": O("n"),
    "json.dumps": O("n"),
    "json.loads": O("n"),
}


def lookup_primitive_cost(canonical_name: str | None) -> BigO | None:
    if not canonical_name:
        return None
    if canonical_name in PRIMITIVE_TIME_COSTS:
        return PRIMITIVE_TIME_COSTS[canonical_name]
    short = canonical_name.removeprefix("builtins.")
    return PRIMITIVE_TIME_COSTS.get(short)
