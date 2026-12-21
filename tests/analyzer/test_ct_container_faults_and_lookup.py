"""Tests for container fault channels and secret dict lookups under ``@constant_time``."""

from __future__ import annotations

import pytest

from guarantees.analyzer import Outcome, ProofBasis, ReasonCode, analyze_source
from tests.conftest import find_check


@pytest.mark.parametrize(
    ("fn_name", "src", "expected_reason", "expected_basis"),
    [
        (
            "read_secret_list_unguarded",
            """
from guarantees import constant_time

@constant_time(["secret"])
def read_secret_list_unguarded(secret: list[int]) -> int:
    return secret[0]
""",
            ReasonCode.SECRET_BRANCH,
            ProofBasis.COUNTEREXAMPLE_SMT,
        ),
        (
            "read_secret_dict_unguarded",
            """
from guarantees import constant_time

@constant_time(["secret"])
def read_secret_dict_unguarded(secret: dict[str, int]) -> int:
    return secret["admin"]
""",
            ReasonCode.SECRET_INDEX,
            ProofBasis.COUNTEREXAMPLE_STATIC,
        ),
        (
            "read_secret_dict_with_key_requires",
            """
from guarantees import constant_time, requires

@constant_time(["secret"])
@requires(lambda secret: "admin" in secret)
def read_secret_dict_with_key_requires(secret: dict[str, int]) -> int:
    return secret["admin"]
""",
            ReasonCode.SECRET_INDEX,
            ProofBasis.COUNTEREXAMPLE_STATIC,
        ),
        (
            "read_secret_list_caught_index_error",
            """
from guarantees import constant_time

@constant_time(["secret"])
def read_secret_list_caught_index_error(secret: list[int]) -> int:
    try:
        return secret[0]
    except IndexError:
        return -1
""",
            ReasonCode.SECRET_BRANCH,
            ProofBasis.COUNTEREXAMPLE_SMT,
        ),
        (
            "store_secret_list_unguarded",
            """
from guarantees import constant_time

@constant_time(["secret"])
def store_secret_list_unguarded(secret: list[int]) -> int:
    secret[0] = 1
    return 0
""",
            ReasonCode.SECRET_BRANCH,
            ProofBasis.COUNTEREXAMPLE_SMT,
        ),
        (
            "store_secret_dict",
            """
from guarantees import constant_time

@constant_time(["secret"])
def store_secret_dict(secret: dict[str, int]) -> int:
    secret["k"] = 1
    return 0
""",
            ReasonCode.SECRET_INDEX,
            ProofBasis.COUNTEREXAMPLE_STATIC,
        ),
        (
            "delete_secret_list_unguarded",
            """
from guarantees import constant_time

@constant_time(["secret"])
def delete_secret_list_unguarded(secret: list[int]) -> int:
    del secret[0]
    return 0
""",
            ReasonCode.SECRET_BRANCH,
            ProofBasis.COUNTEREXAMPLE_SMT,
        ),
        (
            "delete_secret_dict",
            """
from guarantees import constant_time

@constant_time(["secret"])
def delete_secret_dict(secret: dict[str, int]) -> int:
    del secret["k"]
    return 0
""",
            ReasonCode.SECRET_INDEX,
            ProofBasis.COUNTEREXAMPLE_STATIC,
        ),
    ],
)
def test_container_fault_and_dict_lookup_refuted(
    fn_name: str,
    src: str,
    expected_reason: ReasonCode,
    expected_basis: ProofBasis,
) -> None:
    res = find_check(analyze_source(src), "constant_time", function=fn_name)
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is expected_reason
    assert res.proof_basis is expected_basis


@pytest.mark.parametrize(
    ("fn_name", "src", "expected_basis"),
    [
        (
            "read_secret_list_bounded",
            """
from guarantees import constant_time, requires

@constant_time(["secret"])
@requires(lambda secret: len(secret) > 0)
def read_secret_list_bounded(secret: list[int]) -> int:
    return secret[0]
""",
            ProofBasis.DEDUCTIVE_SMT,
        ),
        (
            "store_secret_list_bounded",
            """
from guarantees import constant_time, requires

@constant_time(["secret"])
@requires(lambda secret: len(secret) > 0)
def store_secret_list_bounded(secret: list[int]) -> int:
    secret[0] = 1
    return 0
""",
            ProofBasis.DEDUCTIVE_SMT,
        ),
        (
            "delete_secret_list_bounded",
            """
from guarantees import constant_time, requires

@constant_time(["secret"])
@requires(lambda secret: len(secret) > 0)
def delete_secret_list_bounded(secret: list[int]) -> int:
    del secret[0]
    return 0
""",
            ProofBasis.DEDUCTIVE_SMT,
        ),
        (
            "read_fixed_tuple_inbounds",
            """
from guarantees import constant_time

@constant_time(["secret"])
def read_fixed_tuple_inbounds(secret: tuple[int, int]) -> int:
    return secret[0] ^ secret[1]
""",
            ProofBasis.DEDUCTIVE_EFFECT,
        ),
    ],
)
def test_guarded_container_access_and_fixed_tuple_verified(
    fn_name: str,
    src: str,
    expected_basis: ProofBasis,
) -> None:
    res = find_check(analyze_source(src), "constant_time", function=fn_name)
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is expected_basis
    assert res.reason_code is None


def test_secret_true_division_overflow_behavior() -> None:
    unguarded_src = """
from guarantees import constant_time

@constant_time(["secret"])
def div_secret_unguarded(secret: int) -> float:
    return secret / 2
"""
    unguarded = find_check(
        analyze_source(unguarded_src), "constant_time", function="div_secret_unguarded"
    )
    assert unguarded.outcome is Outcome.REFUTED

    bounded_src = """
from guarantees import constant_time, requires

@constant_time(["secret"])
@requires(lambda secret: -1000 <= secret <= 1000)
def div_secret_bounded(secret: int) -> float:
    return secret / 2
"""
    bounded = find_check(
        analyze_source(bounded_src), "constant_time", function="div_secret_bounded"
    )
    assert bounded.outcome is Outcome.VERIFIED
