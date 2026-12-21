"""Tests for static element-type propagation in the taint verifier under ``@constant_time``."""

from __future__ import annotations

import pytest

from guarantees.analyzer import Outcome, ProofBasis, ReasonCode, analyze_source
from guarantees.analyzer.backends.taint import analyze_constant_time_taint
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.stubs import StubRegistry
from tests.conftest import find_check


@pytest.mark.parametrize(
    ("fn_name", "src", "expected_basis"),
    [
        (
            "loop_add",
            """
from guarantees import constant_time

@constant_time(["secret"])
def loop_add(secret: int) -> int:
    acc = 0
    for i in range(16):
        acc ^= secret + i
    return acc
""",
            ProofBasis.DEDUCTIVE_EFFECT,
        ),
        (
            "add_lists",
            """
from guarantees import constant_time, requires

@constant_time(["secret"])
@requires(lambda secret: len(secret) >= 4)
def add_lists(secret: list[int], pub: list[int]) -> int:
    acc = 0
    for i in range(4):
        acc += secret[i] + pub[i]
    return acc
""",
            ProofBasis.DEDUCTIVE_SMT,
        ),
        (
            "subscript_bytes_secret",
            """
from guarantees import constant_time

@constant_time(["secret"])
def subscript_bytes_secret(data: bytes, secret: int) -> int:
    acc = 0
    for i in range(4):
        acc ^= data[i] ^ secret
    return acc
""",
            ProofBasis.DEDUCTIVE_EFFECT,
        ),
        (
            "iter_public_bytes_with_secret_int",
            """
from guarantees import constant_time

@constant_time(["secret"])
def iter_public_bytes_with_secret_int(data: bytes, secret: int) -> int:
    acc = 0
    for b in data:
        acc ^= secret + b
    return acc
""",
            ProofBasis.DEDUCTIVE_EFFECT,
        ),
        (
            "iter_public_list_int_with_secret_int",
            """
from guarantees import constant_time

@constant_time(["secret"])
def iter_public_list_int_with_secret_int(data: list[int], secret: int) -> int:
    acc = 0
    for x in data:
        acc ^= secret + x
    return acc
""",
            ProofBasis.DEDUCTIVE_EFFECT,
        ),
        (
            "iter_public_tuple_pair_with_secret_int",
            """
from guarantees import constant_time

@constant_time(["secret"])
def iter_public_tuple_pair_with_secret_int(data: tuple[int, int], secret: int) -> int:
    acc = 0
    for x in data:
        acc ^= secret + x
    return acc
""",
            ProofBasis.DEDUCTIVE_EFFECT,
        ),
        (
            "subscript_secret_tuple_pair",
            """
from guarantees import constant_time

@constant_time(["secret"])
def subscript_secret_tuple_pair(secret: tuple[int, int]) -> int:
    return secret[0] ^ secret[1]
""",
            ProofBasis.DEDUCTIVE_EFFECT,
        ),
        (
            "subscript_heterogeneous_tuple_int_slot",
            """
from guarantees import constant_time

@constant_time(["secret"])
def subscript_heterogeneous_tuple_int_slot(secret: tuple[int, str]) -> int:
    return secret[0] ^ 0xFF
""",
            ProofBasis.DEDUCTIVE_EFFECT,
        ),
        (
            "subscript_heterogeneous_tuple_negative_int_slot",
            """
from guarantees import constant_time

@constant_time(["secret"])
def subscript_heterogeneous_tuple_negative_int_slot(secret: tuple[str, int]) -> int:
    return secret[-1] ^ 0xFF
""",
            ProofBasis.DEDUCTIVE_EFFECT,
        ),
        (
            "subscript_secret_dict_values",
            """
from guarantees import constant_time

@constant_time(["secret"])
def subscript_secret_dict_values(table: dict[int, int], secret: int) -> int:
    acc = 0
    for i in range(4):
        acc ^= table[i] ^ secret
    return acc
""",
            ProofBasis.DEDUCTIVE_EFFECT,
        ),
        (
            "iter_enumerate_public_list",
            """
from guarantees import constant_time

@constant_time(["secret"])
def iter_enumerate_public_list(data: list[int], secret: int) -> int:
    acc = 0
    for i, x in enumerate(data):
        acc ^= secret + i + x
    return acc
""",
            ProofBasis.DEDUCTIVE_EFFECT,
        ),
        (
            "iter_reversed_public_list",
            """
from guarantees import constant_time

@constant_time(["secret"])
def iter_reversed_public_list(data: list[int], secret: int) -> int:
    acc = 0
    for x in reversed(data):
        acc ^= secret + x
    return acc
""",
            ProofBasis.DEDUCTIVE_EFFECT,
        ),
        (
            "iter_list_sorted_tuple_converters",
            """
from guarantees import constant_time

@constant_time(["secret"])
def iter_list_sorted_tuple_converters(data: tuple[int, ...], secret: int) -> int:
    acc = 0
    for x in sorted(list(data)):
        acc ^= secret + x
    for y in tuple(data):
        acc ^= secret ^ y
    return acc
""",
            ProofBasis.DEDUCTIVE_EFFECT,
        ),
        (
            "iter_public_set_and_frozenset",
            """
from guarantees import constant_time

@constant_time(["secret"])
def iter_public_set_and_frozenset(data: list[int], secret: int) -> int:
    acc = 0
    for x in set(data):
        acc ^= secret + x
    for y in frozenset(data):
        acc ^= secret ^ y
    return acc
""",
            ProofBasis.DEDUCTIVE_EFFECT,
        ),
        (
            "helper_return_list_int_subscript",
            """
from guarantees import constant_time, ensures, no_raise, pure

@pure
@no_raise
@ensures(lambda x, result: len(result) == 2)
def wrap_secret(x: int) -> list[int]:
    return [x, x + 1]

@constant_time(["secret"])
def helper_return_list_int_subscript(secret: int) -> int:
    buf = wrap_secret(secret)
    return buf[0] + buf[1]
""",
            ProofBasis.DEDUCTIVE_SMT,
        ),
        (
            "list_repeat_and_concat_preserve_elem_type",
            """
from guarantees import constant_time

@constant_time(["secret"])
def list_repeat_and_concat_preserve_elem_type(secret: int) -> int:
    buf = [0] * 4 + [1, 2]
    acc = 0
    for i in range(4):
        acc ^= buf[i] + secret
    return acc
""",
            ProofBasis.DEDUCTIVE_EFFECT,
        ),
    ],
)
def test_constant_time_verifies_with_propagated_element_types(
    fn_name: str,
    src: str,
    expected_basis: ProofBasis,
) -> None:
    res = find_check(analyze_source(src), "constant_time", function=fn_name)
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is expected_basis
    assert res.reason_code is None


def test_taint_propagates_bytearray_element_type_to_int() -> None:
    src = """
from guarantees import constant_time

@constant_time(["secret"])
def iter_public_bytearray_ctor(raw: bytes, secret: int) -> int:
    buf = bytearray(raw)
    acc = 0
    for b in buf:
        acc ^= secret ^ b
    return acc
"""
    mod = parse_source(src, filename="bytearray_ct.py")
    fn = mod.functions[0]
    cg = CallGraph.build([mod])
    findings, missing = analyze_constant_time_taint(
        fn, mod, ("secret",), cg, StubRegistry()
    )
    assert missing == []
    assert findings == []


@pytest.mark.parametrize(
    ("fn_name", "src", "expected_reason", "expected_basis"),
    [
        (
            "concat_secret_str_and_pub_str",
            """
from guarantees import constant_time

@constant_time(["secret"])
def concat_secret_str_and_pub_str(secret: str, pub: str) -> str:
    return secret + pub
""",
            ReasonCode.SECRET_BRANCH,
            ProofBasis.COUNTEREXAMPLE_STATIC,
        ),
        (
            "iter_secret_str_concat",
            """
from guarantees import constant_time

@constant_time(["secret"])
def iter_secret_str_concat(secret: str) -> str:
    acc = ""
    for ch in secret:
        acc = acc + ch
    return acc
""",
            ReasonCode.SECRET_BRANCH,
            ProofBasis.COUNTEREXAMPLE_STATIC,
        ),
        (
            "iter_pub_str_concat_secret_str",
            """
from guarantees import constant_time

@constant_time(["secret"])
def iter_pub_str_concat_secret_str(pub: str, secret: str) -> str:
    acc = secret
    for ch in pub:
        acc = acc + ch
    return acc
""",
            ReasonCode.SECRET_BRANCH,
            ProofBasis.COUNTEREXAMPLE_STATIC,
        ),
        (
            "secret_list_secret_index",
            """
from guarantees import constant_time

@constant_time(["secret_idx"])
def secret_list_secret_index(secret_list: list[int], secret_idx: int) -> int:
    return secret_list[secret_idx]
""",
            ReasonCode.SECRET_INDEX,
            ProofBasis.COUNTEREXAMPLE_SMT,
        ),
        (
            "iter_secret_list_of_lists_add",
            """
from guarantees import constant_time

@constant_time(["secret"])
def iter_secret_list_of_lists_add(secret: list[list[int]]) -> list[int]:
    y: list[int] = []
    for x in secret:
        y = x + [1]
    return y
""",
            ReasonCode.SECRET_BRANCH,
            ProofBasis.COUNTEREXAMPLE_STATIC,
        ),
        (
            "iter_pub_list_of_lists_add_secret",
            """
from guarantees import constant_time

@constant_time(["secret"])
def iter_pub_list_of_lists_add_secret(pub: list[list[int]], secret: list[int]) -> list[int]:
    y: list[int] = []
    for x in pub:
        y = x + secret
    return y
""",
            ReasonCode.SECRET_BRANCH,
            ProofBasis.COUNTEREXAMPLE_STATIC,
        ),
        (
            "secret_range_loop_bound",
            """
from guarantees import constant_time

@constant_time(["secret"])
def secret_range_loop_bound(secret: int) -> int:
    acc = 0
    for i in range(secret):
        acc ^= i
    return acc
""",
            ReasonCode.SECRET_BRANCH,
            ProofBasis.COUNTEREXAMPLE_STATIC,
        ),
        (
            "heterogeneous_tuple_str_slot",
            """
from guarantees import constant_time

@constant_time(["secret"])
def heterogeneous_tuple_str_slot(secret: tuple[int, str]) -> str:
    return secret[1] + "a"
""",
            ReasonCode.SECRET_BRANCH,
            ProofBasis.COUNTEREXAMPLE_STATIC,
        ),
        (
            "heterogeneous_tuple_slice_drops_position_type",
            """
from guarantees import constant_time

@constant_time(["secret"])
def heterogeneous_tuple_slice_drops_position_type(secret: tuple[int, str]) -> int:
    tail = secret[1:]
    return tail[0] ^ 1
""",
            ReasonCode.SECRET_BRANCH,
            ProofBasis.COUNTEREXAMPLE_STATIC,
        ),
        (
            "branch_join_mismatched_container_elem_types",
            """
from guarantees import constant_time

@constant_time(["secret"])
def branch_join_mismatched_container_elem_types(flag: bool, secret: int) -> int:
    if flag:
        xs = [1, 2]
    else:
        xs = ["a", "b"]
    return xs[0] + secret
""",
            ReasonCode.SECRET_BRANCH,
            ProofBasis.COUNTEREXAMPLE_STATIC,
        ),
        (
            "iter_secret_list_direct",
            """
from guarantees import constant_time

@constant_time(["secret"])
def iter_secret_list_direct(secret: list[int]) -> int:
    acc = 0
    for x in secret:
        acc ^= x
    return acc
""",
            ReasonCode.SECRET_BRANCH,
            ProofBasis.COUNTEREXAMPLE_SMT,
        ),
        (
            "iter_enumerate_secret_direct",
            """
from guarantees import constant_time

@constant_time(["secret"])
def iter_enumerate_secret_direct(secret: list[int]) -> int:
    acc = 0
    for i, x in enumerate(secret):
        acc ^= i ^ x
    return acc
""",
            ReasonCode.SECRET_BRANCH,
            ProofBasis.COUNTEREXAMPLE_STATIC,
        ),
        (
            "iter_reversed_secret_direct",
            """
from guarantees import constant_time

@constant_time(["secret"])
def iter_reversed_secret_direct(secret: list[int]) -> int:
    acc = 0
    for x in reversed(secret):
        acc ^= x
    return acc
""",
            ReasonCode.SECRET_BRANCH,
            ProofBasis.COUNTEREXAMPLE_STATIC,
        ),
    ],
)
def test_constant_time_still_refutes_negative_controls(
    fn_name: str,
    src: str,
    expected_reason: ReasonCode,
    expected_basis: ProofBasis,
) -> None:
    res = find_check(analyze_source(src), "constant_time", function=fn_name)
    assert res.outcome is Outcome.REFUTED
    assert res.proof_basis is expected_basis
    assert res.reason_code is expected_reason
