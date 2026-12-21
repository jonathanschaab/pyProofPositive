"""Soundness tests for symbolic dict cardinality, numeric widening, roundtrip inverse gating, effect deps, and helper aliasing."""

from __future__ import annotations

from pathlib import Path

import pytest

from guarantees.analyzer.backends.smt_relational import check_roundtrip
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.config import AnalyzerConfig
from guarantees.analyzer.engine import analyze_paths, analyze_source
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.results import Outcome, ProofBasis, ReasonCode
from guarantees.analyzer.stubs import StubRegistry
from guarantees.specs import GuaranteeKind
from tests.conftest import find_check


@pytest.mark.parametrize(
    ("fn_name", "src"),
    [
        (
            "dict_two_keys_len",
            """
from guarantees import ensures, requires

@requires(lambda d: 1 in d and 2 in d)
@ensures(lambda d, result: result >= 2)
def dict_two_keys_len(d: dict[int, int]) -> int:
    return len(d)
""",
        ),
        (
            "dict_bool_keys_exhaustive",
            """
from guarantees import ensures, requires

@requires(lambda d: len(d) >= 1)
@ensures(lambda d, result: result)
def dict_bool_keys_exhaustive(d: dict[bool, int]) -> bool:
    return (True in d) or (False in d)
""",
        ),
    ],
)
def test_symbolic_dict_cardinality_witnesses_are_inconclusive(fn_name: str, src: str) -> None:
    res = find_check(analyze_source(src), "ensures", function=fn_name)
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.proof_basis is ProofBasis.UNPROVEN_SUBSET


def test_symbolic_dict_unguarded_lookup_still_refutes() -> None:
    src = """
from guarantees import no_raise

@no_raise
def unguarded_lookup(d: dict[str, int], k: str) -> int:
    return d[k]
"""
    res = find_check(analyze_source(src), "no_raise", function="unguarded_lookup")
    assert res.outcome is Outcome.REFUTED
    assert res.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert res.reason_code is ReasonCode.KEY_ERROR


def test_numeric_widening_verifies_in_call_binding() -> None:
    src = """
import time
from guarantees import no_raise

@no_raise(allowed=(ValueError, OverflowError, TypeError))
def sleep_int_widening() -> None:
    time.sleep(1)
"""
    res = find_check(analyze_source(src), "no_raise", function="sleep_int_widening")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.DEDUCTIVE_SMT


def test_workspace_numeric_widening_is_inconclusive() -> None:
    src = """
from guarantees import no_raise

@no_raise
def scale(x: float) -> float:
    return x

@no_raise
def accept_int(n: int) -> int:
    return n + 1

@no_raise
def opt_scale(x: float | None) -> float:
    if x is None:
        return 0.0
    return x

@no_raise
def widened_workspace_calls() -> None:
    _ = scale(2)
    _ = scale(True)
    _ = accept_int(True)
    _ = opt_scale(2)
    _ = opt_scale(True)
"""
    res = find_check(analyze_source(src), "no_raise", function="widened_workspace_calls")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.UNSUPPORTED_CONSTRUCT


def test_int_to_float_widening_overflow_refutes_at_stub_boundary(tmp_path: Path) -> None:
    stub_file = tmp_path / "ext_fp_ovf.guarantees.pyi"
    stub_file.write_text(
        """
from guarantees import no_raise

@no_raise
def scale(x: float) -> float: ...
""",
        encoding="utf-8",
    )
    src_file = tmp_path / "app.py"
    src_file.write_text(
        """
import ext_fp_ovf
from guarantees import no_raise

@no_raise
def caller(n: int) -> float:
    return ext_fp_ovf.scale(n)
""",
        encoding="utf-8",
    )
    cfg = AnalyzerConfig(stub_paths=(tmp_path,))
    res = find_check(analyze_paths([src_file], config=cfg), "no_raise", function="caller")
    assert res.outcome is Outcome.REFUTED
    assert res.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert res.reason_code is ReasonCode.OVERFLOW_ERROR


def test_int_to_float_widening_pure_python_callee_verifies() -> None:
    src = """
from guarantees import no_raise

@no_raise
def scale(x: float) -> float:
    return x

@no_raise
def caller(n: int) -> float:
    return scale(n)
"""
    res = find_check(analyze_source(src), "no_raise", function="caller")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.UNSUPPORTED_CONSTRUCT


def test_explicit_float_conversion_pure_python_callee_verifies() -> None:
    src = """
from guarantees import no_raise

@no_raise
def scale(x: float) -> float:
    return x

@no_raise(allowed=(OverflowError,))
def caller(n: int) -> float:
    return scale(float(n))
"""
    res = find_check(analyze_source(src), "no_raise", function="caller")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.DEDUCTIVE_SMT


def test_optional_int_to_float_widening_reports_none_dereference() -> None:
    src = """
from guarantees import no_raise

@no_raise
def scale(x: float) -> float:
    return x

@no_raise
def caller(n: int | None) -> float:
    return scale(n)
"""
    res = find_check(analyze_source(src), "no_raise", function="caller")
    assert res.outcome is Outcome.REFUTED
    assert res.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert res.reason_code is ReasonCode.NONE_DEREFERENCE


def test_stub_incompatible_argument_type_is_inconclusive(tmp_path: Path) -> None:
    stub_file = tmp_path / "ext_demo.guarantees.pyi"
    stub_file.write_text(
        """
from guarantees import no_raise

@no_raise
def take_int(x: int) -> int: ...
""",
        encoding="utf-8",
    )
    src_file = tmp_path / "app.py"
    src_file.write_text(
        """
import ext_demo
from guarantees import no_raise

@no_raise
def caller() -> int:
    return ext_demo.take_int("bad")
""",
        encoding="utf-8",
    )
    cfg = AnalyzerConfig(stub_paths=(tmp_path,))
    rep = analyze_paths([src_file], config=cfg)
    res = find_check(rep, "no_raise", function="caller")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.proof_basis is ProofBasis.UNPROVEN_SUBSET
    assert res.reason_code is ReasonCode.UNSUPPORTED_CONSTRUCT


def test_workspace_incompatible_argument_type_refutes_with_type_error() -> None:
    src = """
from guarantees import no_raise

@no_raise
def take_int(x: int) -> int:
    return x + 1

@no_raise
def caller() -> int:
    return take_int("bad")
"""
    res = find_check(analyze_source(src), "no_raise", function="caller")
    assert res.outcome is Outcome.REFUTED
    assert res.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert res.reason_code is ReasonCode.UNHANDLED_RAISE
    assert "TypeError" in res.message


_WRAPPED_INVERSE_SRC = """
from guarantees import roundtrip

def flip_sign(fn):
    def wrapper(y):
        return -fn(y)
    return wrapper

@flip_sign
def decode(y: int) -> int:
    return y - 1

@roundtrip(decode)
def encode(x: int) -> int:
    return x + 1
"""


@pytest.mark.parametrize("only_functions", [frozenset(), frozenset({"encode"})])
def test_roundtrip_wrapped_unannotated_inverse_is_inconclusive(
    only_functions: frozenset[str],
) -> None:
    cfg = AnalyzerConfig(only_functions=only_functions)
    rep = analyze_source(_WRAPPED_INVERSE_SRC, config=cfg)
    res = find_check(rep, "roundtrip", function="encode")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert all(r.function != "decode" for r in rep.results)


def test_direct_check_roundtrip_rejects_wrapped_unannotated_inverse() -> None:
    mod = parse_source(_WRAPPED_INVERSE_SRC, filename="rt_mod.py", module_name="rt_mod")
    callgraph = CallGraph.build([mod])
    stubs = StubRegistry.load()
    encode_fn = next(f for f in mod.functions if f.name == "encode")
    rt_spec = encode_fn.get_guarantees(GuaranteeKind.ROUNDTRIP)[0]
    res = check_roundtrip(encode_fn, mod, rt_spec, callgraph, stubs)
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.UNSUPPORTED_CONSTRUCT


def test_roundtrip_cross_module_star_import_inverse_is_inconclusive(tmp_path: Path) -> None:
    dec_file = tmp_path / "dec_mod.py"
    dec_file.write_text(
        """
from math import *

def decode(y: int) -> int:
    return y - 1
""",
        encoding="utf-8",
    )
    enc_file = tmp_path / "enc_mod.py"
    enc_file.write_text(
        """
from dec_mod import decode
from guarantees import roundtrip

@roundtrip(decode)
def encode(x: int) -> int:
    return x + 1
""",
        encoding="utf-8",
    )
    rep = analyze_paths([dec_file, enc_file], config=AnalyzerConfig(only_functions=frozenset({"encode"})))
    res = find_check(rep, "roundtrip", function="encode")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert all(r.function != "decode" for r in rep.results)


def test_roundtrip_clean_unannotated_inverse_verifies() -> None:
    src = """
from guarantees import roundtrip

def decode(y: int) -> int:
    return y - 1

@roundtrip(decode)
def encode(x: int) -> int:
    return x + 1
"""
    res = find_check(analyze_source(src), "roundtrip", function="encode")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.DEDUCTIVE_SMT


def test_roundtrip_untyped_inverse_passes_gatekeeper_to_type_check() -> None:
    src = """
from guarantees import roundtrip

def decode(y):
    return y - 1

@roundtrip(decode)
def encode(x: int) -> int:
    return x + 1
"""
    res = find_check(analyze_source(src), "roundtrip", function="encode")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.RETURN_TYPE_MISMATCH


@pytest.mark.parametrize(
    ("caller_guarantee", "caller_src", "expected_outcome"),
    [
        (
            "no_io",
            """
from guarantees import no_io, pure

GLOBAL_OFFSET = 5

@pure
@no_io
def reads_global(x: int) -> int:
    return x + GLOBAL_OFFSET

@no_io
def caller(x: int) -> int:
    return reads_global(x)
""",
            Outcome.VERIFIED,
        ),
        (
            "read_only",
            """
from guarantees import pure, read_only

GLOBAL_OFFSET = 5

@pure
@read_only
def reads_global(x: int) -> int:
    return x + GLOBAL_OFFSET

@read_only
def caller(x: int) -> int:
    return reads_global(x)
""",
            Outcome.VERIFIED,
        ),
        (
            "no_io",
            """
from guarantees import no_io, pure

@pure
def logs_and_returns(x: int) -> int:
    print(x)
    return x

@no_io
def caller(x: int) -> int:
    return logs_and_returns(x)
""",
            Outcome.REFUTED,
        ),
    ],
)
def test_effect_callee_dependency_precision(
    caller_guarantee: str, caller_src: str, expected_outcome: Outcome
) -> None:
    rep = analyze_source(caller_src)
    res = find_check(rep, caller_guarantee, function="caller")
    assert res.outcome is expected_outcome


@pytest.mark.parametrize(
    ("fn_name", "src", "outcome", "reason"),
    [
        (
            "mut_after_del_caller",
            """
from guarantees import no_raise, requires

def _mut_after_del(a: list[int], b: list[int]) -> list[int]:
    del b
    a.append(1)
    return a

@requires(lambda xs: len(xs) >= 1)
@no_raise
def mut_after_del_caller(xs: list[int]) -> int:
    out = _mut_after_del(xs, xs)
    return out[0]
""",
            Outcome.INCONCLUSIVE,
            ReasonCode.ALIASING_UNSUPPORTED,
        ),
        (
            "mut_via_local_caller",
            """
from guarantees import no_raise, requires

def _mut_via_local(a: list[int], b: list[int]) -> list[int]:
    c = a
    del b
    c.append(1)
    return c

@requires(lambda xs: len(xs) >= 1)
@no_raise
def mut_via_local_caller(xs: list[int]) -> int:
    out = _mut_via_local(xs, xs)
    return out[0]
""",
            Outcome.INCONCLUSIVE,
            ReasonCode.ALIASING_UNSUPPORTED,
        ),
        (
            "read_both_caller",
            """
from guarantees import no_raise, requires

def _read_both(a: list[int], b: list[int]) -> int:
    return a[0] + b[0]

@requires(lambda xs: len(xs) >= 1)
@no_raise
def read_both_caller(xs: list[int]) -> int:
    return _read_both(xs, xs)
""",
            Outcome.VERIFIED,
            None,
        ),
    ],
)
def test_inline_private_pairwise_aliasing_guard(
    fn_name: str, src: str, outcome: Outcome, reason: ReasonCode | None
) -> None:
    res = find_check(analyze_source(src), "no_raise", function=fn_name)
    assert res.outcome is outcome
    assert res.reason_code is reason
