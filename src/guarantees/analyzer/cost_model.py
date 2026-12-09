"""Single source of truth for ghost time-tick and heap/stack memory cost models."""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

from guarantees.complexity import BigO, O


@dataclass(frozen=True, slots=True)
class MemoryModel:
    """Conservative CPython 64-bit allocation upper bounds (in bytes).

    Covers CPython 3.11–3.14 64-bit object headers, minimum hash table sizes,
    and dynamic overallocation factors for incremental container growth.
    See ``docs/soundness.md`` for full model assumptions.
    """

    base_frame_bytes: int = 64
    int_bytes: int = 32  # covers up to ~2**60 (small ints are 28 B)
    float_bytes: int = 24
    bool_bytes: int = 0
    none_bytes: int = 0
    ref_slot_bytes: int = 8
    list_header_bytes: int = 56
    list_slot_bytes: int = 8
    list_append_slot_bytes: int = 12  # accounts for ~12.5% growth overallocation
    list_append_overhead_bytes: int = 48  # up to 6 spare slots for small lists
    tuple_header_bytes: int = 48  # Python 3.14 64-bit tuple() == 48 B
    tuple_slot_bytes: int = 8
    dict_header_bytes: int = 224  # min 8-slot table on non-empty dict (e.g. {1: 1} == 224 B)
    dict_empty_bytes: int = 64
    dict_entry_bytes: int = 72  # worst-case 64-bit combined table (2/3 load, power-of-2 doubling, up to 8 B indices)
    set_header_bytes: int = 216
    set_entry_bytes: int = 128  # conservative bound covering 8->32 slot resize at 5 items (728 B)
    str_header_bytes: int = 76  # worst-case compact UCS-4 header across CPython 3.11-3.14
    str_char_bytes: int = 4  # worst-case UCS-4 code points
    bytes_header_bytes: int = 33

    def dict_table_bytes(self, count: int) -> int:
        """Worst-case 64-bit CPython compact combined ``dict`` allocation (bytes) for ``count`` items.

        Models power-of-2 table capacity ``S >= 8`` with ``(S * 2) // 3 >= count``
        and the ``dk_indices`` element width (1, 2, 4, or 8 bytes) for a freshly
        constructed table with no prior deletions or ``popitem()`` calls (e.g.
        ``dict(d)``, ``{**d}``, dict literals/comprehensions). Note that
        ``d.copy()`` and ``d | other`` on an existing ``dict`` can retain a
        larger historical table after deletions or ``popitem()``.
        """
        if count <= 0:
            return self.dict_empty_bytes
        if count <= 5:
            return self.dict_header_bytes
        capacity = 1 << ((3 * count) // 2).bit_length()
        if capacity <= 128:
            index_width = 1
        elif capacity <= 32_768:
            index_width = 2
        elif capacity <= (1 << 31):
            index_width = 4
        else:
            index_width = 8
        usable = (capacity * 2) // 3
        struct_overhead = self.dict_header_bytes - (8 * 1 + 5 * 24)
        return max(self.dict_header_bytes, struct_overhead + capacity * index_width + usable * 24)


DEFAULT_MEMORY_MODEL = MemoryModel()


@dataclass(frozen=True, slots=True)
class PrimitiveCostSpec:
    """Arity- and receiver-aware asymptotic time cost descriptor.

    ``size_source`` identifies which expression supplies variable ``n``:
    - ``"const"``: constant independent of operand sizes
    - ``"self"``: method receiver (``recv.method(...)``)
    - ``"arg0"``: first positional argument (``fn(x, ...)``)
    - ``"all_args"``: sum of all positional iterable arguments (``s.update(a, b, ...)``)
    - ``"numeric_sum"``: ``O(n)`` on ``arg0`` only when ``start`` (default ``0``) and iterable elements are provably numeric (``int``/``float``/``bool``); sequence concatenation (e.g. ``sum(xs, [])``) is unmodeled
    - ``"arg0_or_const"``: ``O(1)`` for 2+ scalar args (``min(a, b)``), ``arg0`` for 1-arg iterable
    - ``"self_plus_arg0"``: sum of receiver and first arg sizes
    - ``"self_plus_all_args"``: receiver size plus sum of all positional iterable arguments
    - ``"self_strip_arg0"``: ``O(len(self))`` with no/``None`` ``chars``; ``O(len(self) + len(chars) + len(self) * len(chars))`` when explicit ``chars`` is supplied
    - ``"self_prefix_arg0"``: ``O(len(self))`` for a single string prefix/suffix; ``O(len(self) * len(arg0) + len(arg0))`` for a tuple of prefixes/suffixes
    - ``"self_times_arg1"``: product of receiver and second arg sizes (e.g. ``str.replace``)
    - ``"pop_method"``: ``O(1)`` only for 0-arg ``pop()`` or literal ``pop(-1)``; ``O(n)`` on ``self`` otherwise
    - ``"unknown"``: data/callback-dependent bound that cannot be bounded statically without special handling
    """

    bound: BigO | None
    size_source: str = "arg0"
    callback_kwargs: frozenset[str] = frozenset()
    arg0_kwarg: str | None = None
    arg0_optional: bool = False
    accepts_entry_kwargs: bool = False


class Arg0ResolutionStatus(Enum):
    """Outcome of binding a primitive's primary size-bearing operand."""

    BOUND = "bound"
    OMITTED_DEFAULT = "omitted_default"
    UNRESOLVED = "unresolved"


@dataclass(frozen=True, slots=True)
class Arg0Resolution:
    """Typed result of resolving ``arg0`` across positional and keyword arguments."""

    status: Arg0ResolutionStatus
    expr: ast.expr | None = None


def resolve_primitive_arg0(
    spec: PrimitiveCostSpec,
    pos_args: Sequence[ast.expr],
    keywords: Sequence[ast.keyword],
    *,
    allow_extra_kwargs: bool = True,
) -> Arg0Resolution:
    """Resolve a primitive's primary operand from positional and keyword arguments.

    Fails closed (``Arg0ResolutionStatus.UNRESOLVED``) on variadic unpacking
    (``*args`` / ``**kwargs``), duplicate positional+keyword bindings, missing
    required operands, or unexpected keyword arguments when ``arg0`` is omitted.
    """
    if any(isinstance(a, ast.Starred) for a in pos_args) or any(kw.arg is None for kw in keywords):
        return Arg0Resolution(Arg0ResolutionStatus.UNRESOLVED)

    kw_matches = (
        [kw.value for kw in keywords if kw.arg == spec.arg0_kwarg]
        if spec.arg0_kwarg is not None
        else []
    )
    if len(kw_matches) > 1:
        return Arg0Resolution(Arg0ResolutionStatus.UNRESOLVED)

    if pos_args:
        if kw_matches:
            return Arg0Resolution(Arg0ResolutionStatus.UNRESOLVED)
        if not allow_extra_kwargs and any(kw.arg != spec.arg0_kwarg for kw in keywords):
            return Arg0Resolution(Arg0ResolutionStatus.UNRESOLVED)
        return Arg0Resolution(Arg0ResolutionStatus.BOUND, pos_args[0])

    if kw_matches:
        if not allow_extra_kwargs and any(kw.arg != spec.arg0_kwarg for kw in keywords):
            return Arg0Resolution(Arg0ResolutionStatus.UNRESOLVED)
        return Arg0Resolution(Arg0ResolutionStatus.BOUND, kw_matches[0])

    if spec.arg0_optional and (not keywords or (allow_extra_kwargs and spec.accepts_entry_kwargs)):
        return Arg0Resolution(Arg0ResolutionStatus.OMITTED_DEFAULT)

    return Arg0Resolution(Arg0ResolutionStatus.UNRESOLVED)


PRIMITIVE_COST_SPECS: dict[str, PrimitiveCostSpec] = {
    "builtins.len": PrimitiveCostSpec(O("1"), "const"),
    "builtins.abs": PrimitiveCostSpec(O("1"), "const"),
    "builtins.bool": PrimitiveCostSpec(O("1"), "const"),
    "builtins.isinstance": PrimitiveCostSpec(O("1"), "const"),
    "builtins.issubclass": PrimitiveCostSpec(O("1"), "const"),
    "builtins.round": PrimitiveCostSpec(O("1"), "const"),
    "builtins.divmod": PrimitiveCostSpec(O("1"), "const"),
    "builtins.ord": PrimitiveCostSpec(O("1"), "const"),
    "builtins.chr": PrimitiveCostSpec(O("1"), "const"),
    "builtins.range": PrimitiveCostSpec(O("1"), "const"),
    "builtins.enumerate": PrimitiveCostSpec(O("1"), "const"),
    "builtins.zip": PrimitiveCostSpec(O("1"), "const"),
    "builtins.reversed": PrimitiveCostSpec(O("1"), "const"),
    "builtins.callable": PrimitiveCostSpec(O("1"), "const"),
    "builtins.id": PrimitiveCostSpec(O("1"), "const"),
    # String/bigint conversions & hashing depend on input size.
    "builtins.int": PrimitiveCostSpec(O("n^2"), "arg0", arg0_optional=True),
    "builtins.float": PrimitiveCostSpec(O("n"), "arg0", arg0_optional=True),
    "builtins.hash": PrimitiveCostSpec(O("n"), "arg0"),
    "builtins.pow": PrimitiveCostSpec(None, "unknown"),
    "builtins.min": PrimitiveCostSpec(O("n"), "arg0_or_const", frozenset({"key"})),
    "builtins.max": PrimitiveCostSpec(O("n"), "arg0_or_const", frozenset({"key"})),
    "builtins.sum": PrimitiveCostSpec(O("n"), "numeric_sum"),
    "builtins.all": PrimitiveCostSpec(O("n"), "arg0"),
    "builtins.any": PrimitiveCostSpec(O("n"), "arg0"),
    "builtins.list": PrimitiveCostSpec(O("n"), "arg0", arg0_optional=True),
    "builtins.tuple": PrimitiveCostSpec(O("n"), "arg0", arg0_optional=True),
    "builtins.dict": PrimitiveCostSpec(O("n"), "arg0", arg0_optional=True, accepts_entry_kwargs=True),
    "builtins.set": PrimitiveCostSpec(O("n"), "arg0", arg0_optional=True),
    "builtins.frozenset": PrimitiveCostSpec(O("n"), "arg0", arg0_optional=True),
    "builtins.str": PrimitiveCostSpec(O("n^2"), "arg0", arg0_kwarg="object", arg0_optional=True),
    "builtins.repr": PrimitiveCostSpec(O("n^2"), "arg0"),
    "builtins.sorted": PrimitiveCostSpec(O("n log n"), "arg0", frozenset({"key"})),
    # list methods (worst-case per-call costs; append/extend can reallocate and copy `self`)
    "list.append": PrimitiveCostSpec(O("n"), "self"),
    "list.pop": PrimitiveCostSpec(O("n"), "pop_method"),
    "list.clear": PrimitiveCostSpec(O("n"), "self"),
    "list.copy": PrimitiveCostSpec(O("n"), "self"),
    "list.extend": PrimitiveCostSpec(O("n"), "self_plus_arg0"),
    "list.insert": PrimitiveCostSpec(O("n"), "self"),
    "list.remove": PrimitiveCostSpec(O("n"), "self"),
    "list.reverse": PrimitiveCostSpec(O("n"), "self"),
    "list.count": PrimitiveCostSpec(O("n"), "self"),
    "list.index": PrimitiveCostSpec(O("n"), "self"),
    "list.sort": PrimitiveCostSpec(O("n log n"), "self", frozenset({"key"})),
    # dict methods (expected O(1) lookup under randomized SipHash; inserts can trigger O(n) rehash)
    "dict.get": PrimitiveCostSpec(O("1"), "const"),
    "dict.keys": PrimitiveCostSpec(O("1"), "const"),
    "dict.values": PrimitiveCostSpec(O("1"), "const"),
    "dict.items": PrimitiveCostSpec(O("1"), "const"),
    "dict.pop": PrimitiveCostSpec(O("1"), "const"),
    "dict.popitem": PrimitiveCostSpec(O("1"), "const"),
    "dict.clear": PrimitiveCostSpec(O("n"), "self"),
    "dict.setdefault": PrimitiveCostSpec(O("n"), "self"),
    "dict.copy": PrimitiveCostSpec(O("n"), "self"),
    "dict.update": PrimitiveCostSpec(O("n"), "self_plus_all_args", accepts_entry_kwargs=True),
    # set methods (inserts can trigger O(n) hash-table rehash)
    "set.add": PrimitiveCostSpec(O("n"), "self"),
    "set.discard": PrimitiveCostSpec(O("1"), "const"),
    "set.remove": PrimitiveCostSpec(O("1"), "const"),
    "set.pop": PrimitiveCostSpec(O("1"), "const"),
    "set.clear": PrimitiveCostSpec(O("n"), "self"),
    "set.copy": PrimitiveCostSpec(O("n"), "self"),
    "set.update": PrimitiveCostSpec(O("n"), "self_plus_all_args"),
    "set.intersection_update": PrimitiveCostSpec(O("n"), "self_plus_all_args"),
    "set.difference_update": PrimitiveCostSpec(O("n"), "all_args"),
    "set.symmetric_difference_update": PrimitiveCostSpec(O("n"), "self_plus_arg0"),
    # str methods
    "str.lower": PrimitiveCostSpec(O("n"), "self"),
    "str.upper": PrimitiveCostSpec(O("n"), "self"),
    "str.strip": PrimitiveCostSpec(O("n"), "self_strip_arg0"),
    "str.lstrip": PrimitiveCostSpec(O("n"), "self_strip_arg0"),
    "str.rstrip": PrimitiveCostSpec(O("n"), "self_strip_arg0"),
    "str.replace": PrimitiveCostSpec(O("n"), "self_times_arg1"),
    "str.split": PrimitiveCostSpec(O("n"), "self"),
    "str.join": PrimitiveCostSpec(None, "unknown"),
    "str.format": PrimitiveCostSpec(None, "unknown"),
    "str.startswith": PrimitiveCostSpec(O("n"), "self_prefix_arg0"),
    "str.endswith": PrimitiveCostSpec(O("n"), "self_prefix_arg0"),
    "str.find": PrimitiveCostSpec(O("n"), "self_times_arg0"),
    "str.isdigit": PrimitiveCostSpec(O("n"), "self"),
    "str.isalpha": PrimitiveCostSpec(O("n"), "self"),
    "str.encode": PrimitiveCostSpec(O("n"), "self"),
    # math
    "math.sqrt": PrimitiveCostSpec(O("1"), "const"),
    "math.isqrt": PrimitiveCostSpec(None, "unknown"),
    "math.floor": PrimitiveCostSpec(O("1"), "const"),
    "math.ceil": PrimitiveCostSpec(O("1"), "const"),
    "math.fabs": PrimitiveCostSpec(O("1"), "const"),
    "math.log": PrimitiveCostSpec(O("1"), "const"),
    "math.log2": PrimitiveCostSpec(O("1"), "const"),
    "math.isnan": PrimitiveCostSpec(O("1"), "const"),
    "math.isinf": PrimitiveCostSpec(O("1"), "const"),
    "math.isfinite": PrimitiveCostSpec(O("1"), "const"),
    "math.sin": PrimitiveCostSpec(O("1"), "const"),
    "math.cos": PrimitiveCostSpec(O("1"), "const"),
    "math.exp": PrimitiveCostSpec(O("1"), "const"),
    "math.gcd": PrimitiveCostSpec(O("log n"), "arg0", arg0_optional=True),
    # random / re / time
    "random.random": PrimitiveCostSpec(O("1"), "const"),
    "random.randint": PrimitiveCostSpec(O("1"), "const"),
    "random.choice": PrimitiveCostSpec(O("1"), "const"),
    "random.shuffle": PrimitiveCostSpec(O("n"), "arg0", arg0_kwarg="x"),
    "re.escape": PrimitiveCostSpec(O("n"), "arg0", arg0_kwarg="pattern"),
    "time.time": PrimitiveCostSpec(O("1"), "const"),
    "time.monotonic": PrimitiveCostSpec(O("1"), "const"),
    "time.perf_counter": PrimitiveCostSpec(O("1"), "const"),
    # html / shlex / json
    "html.escape": PrimitiveCostSpec(O("n"), "arg0", arg0_kwarg="s"),
    "html.unescape": PrimitiveCostSpec(O("n"), "arg0", arg0_kwarg="s"),
    "shlex.quote": PrimitiveCostSpec(O("n"), "arg0", arg0_kwarg="s"),
    "json.dumps": PrimitiveCostSpec(None, "unknown", frozenset({"cls", "default"})),
    "json.dump": PrimitiveCostSpec(None, "unknown", frozenset({"cls", "default"})),
    "json.loads": PrimitiveCostSpec(
        O("n"),
        "arg0",
        frozenset({"cls", "object_hook", "parse_float", "parse_int", "parse_constant", "object_pairs_hook"}),
        arg0_kwarg="s",
    ),
    "json.load": PrimitiveCostSpec(
        None,
        "unknown",
        frozenset({"cls", "object_hook", "parse_float", "parse_int", "parse_constant", "object_pairs_hook"}),
    ),
}

# Single source of truth for stdlib/builtin hook keyword arguments that invoke caller-supplied
# functions or subclasses (shared across effect, security, termination, lowering, and complexity).
CALLBACK_KWARGS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        **{k: spec.callback_kwargs for k, spec in PRIMITIVE_COST_SPECS.items() if spec.callback_kwargs},
        "builtins.list.sort": frozenset({"key"}),
    }
)

# Derived legacy mapping for callers expecting canonical -> BigO when statically bounded.
PRIMITIVE_TIME_COSTS: dict[str, BigO] = {
    k: spec.bound for k, spec in PRIMITIVE_COST_SPECS.items() if spec.bound is not None
}


def lookup_primitive_cost_spec(canonical_name: str | None) -> PrimitiveCostSpec | None:
    if not canonical_name:
        return None
    if canonical_name in PRIMITIVE_COST_SPECS:
        return PRIMITIVE_COST_SPECS[canonical_name]
    short = canonical_name.removeprefix("builtins.")
    return PRIMITIVE_COST_SPECS.get(short)


def lookup_primitive_cost(canonical_name: str | None) -> BigO | None:
    spec = lookup_primitive_cost_spec(canonical_name)
    return spec.bound if spec is not None else None
