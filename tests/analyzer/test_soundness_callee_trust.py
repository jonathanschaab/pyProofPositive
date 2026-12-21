"""Soundness regression tests for modular assume-guarantee callee contract verification."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from guarantees.analyzer.cli import main
from guarantees.analyzer.config import AnalyzerConfig
from guarantees.analyzer.engine import analyze_paths, analyze_source
from guarantees.analyzer.results import Outcome, ProofBasis, ReasonCode
from tests.conftest import find_check


def test_refuted_no_raise_callee_downgrades_caller() -> None:
    src = """
from guarantees import no_raise

@no_raise
def bad(x: int) -> int:
    return 1 // x

@no_raise
def caller(x: int) -> int:
    return bad(x)
"""
    rep = analyze_source(src)
    r_bad = find_check(rep, "no_raise", function="bad")
    r_caller = find_check(rep, "no_raise", function="caller")

    assert r_bad.outcome is Outcome.REFUTED
    assert r_caller.outcome is Outcome.INCONCLUSIVE
    assert r_caller.proof_basis is ProofBasis.UNPROVEN_SUBSET
    assert r_caller.reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT
    assert any(
        h.code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT
        and "bad" in h.message
        and "@no_raise" in h.message
        and "REFUTED" in h.message
        for h in r_caller.hints
    )


def test_refuted_returns_callee_downgrades_caller_ensures() -> None:
    src = """
from guarantees import ensures, no_raise, returns

@no_raise
@returns(type=int, gt=0)
def bad_pos(x: int) -> int:
    return -1

@ensures(lambda x, result: result > 0)
@no_raise
def caller(x: int) -> int:
    return bad_pos(x)
"""
    rep = analyze_source(src)
    assert find_check(rep, "no_raise", function="bad_pos").outcome is Outcome.VERIFIED
    assert find_check(rep, "returns", function="bad_pos").outcome is Outcome.REFUTED

    r_ens = find_check(rep, "ensures", function="caller")
    assert r_ens.outcome is Outcome.INCONCLUSIVE
    assert r_ens.proof_basis is ProofBasis.UNPROVEN_SUBSET
    assert r_ens.reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT
    assert any("bad_pos" in h.message and "@returns" in h.message for h in r_ens.hints)


def test_only_filter_still_verifies_relied_upon_callee_contracts() -> None:
    src = """
from guarantees import ensures, no_raise, returns

@no_raise
@returns(type=int, gt=0)
def bad_pos(x: int) -> int:
    return -1

@ensures(lambda x, result: result > 0)
def caller(x: int) -> int:
    return bad_pos(x)
"""
    rep = analyze_source(src, config=AnalyzerConfig(only_guarantees=frozenset({"ensures"})))
    assert len(rep.results) == 1
    r_ens = rep.results[0]
    assert r_ens.function == "caller"
    assert r_ens.guarantee == "ensures"
    assert r_ens.outcome is Outcome.INCONCLUSIVE
    assert r_ens.reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT
    assert rep.exit_code() == 2


def test_refuted_pure_callee_downgrades_smt_caller_relying_on_no_mutation() -> None:
    src = """
from guarantees import no_raise, pure, requires

@pure
@no_raise
def mutator(xs: list[int]) -> int:
    xs.clear()
    return 0

@requires(lambda xs: len(xs) > 0)
@no_raise
def caller(xs: list[int]) -> int:
    mutator(xs)
    return xs[0]
"""
    rep = analyze_source(src)
    assert find_check(rep, "pure", function="mutator").outcome is Outcome.REFUTED
    r_caller = find_check(rep, "no_raise", function="caller")
    assert r_caller.outcome is Outcome.INCONCLUSIVE
    assert r_caller.reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT
    assert any("mutator" in h.message and "@pure" in h.message for h in r_caller.hints)


def test_refuted_complexity_callee_downgrades_caller() -> None:
    src = """
from guarantees import O, complexity

@complexity(O("1"))
def linear_work(xs: list[int]) -> int:
    total = 0
    for x in xs:
        total += x
    return total

@complexity(O("1"))
def caller(xs: list[int]) -> int:
    return linear_work(xs)
"""
    rep = analyze_source(src)
    assert find_check(rep, "complexity", function="linear_work").outcome is Outcome.REFUTED
    r_caller = find_check(rep, "complexity", function="caller")
    assert r_caller.outcome is Outcome.INCONCLUSIVE
    assert r_caller.proof_basis is ProofBasis.UNPROVEN_SUBSET
    assert r_caller.reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT
    assert any("linear_work" in h.message and "@complexity" in h.message for h in r_caller.hints)


def test_refuted_max_memory_callee_downgrades_caller() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=16)
def leaky(n: int) -> list[int]:
    return [0] * 100

@max_memory(bytes=512)
def caller(n: int) -> list[int]:
    return leaky(n)
"""
    rep = analyze_source(src)
    assert find_check(rep, "max_memory", function="leaky").outcome is Outcome.REFUTED
    r_caller = find_check(rep, "max_memory", function="caller")
    assert r_caller.outcome is Outcome.INCONCLUSIVE
    assert r_caller.reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT
    assert any("leaky" in h.message and "@max_memory" in h.message for h in r_caller.hints)


def test_refuted_terminates_callee_downgrades_caller() -> None:
    src = """
from guarantees import terminates

@terminates
def spin(x: int) -> int:
    while True:
        x += 1
    return x

@terminates
def caller(x: int) -> int:
    return spin(x)
"""
    rep = analyze_source(src)
    assert find_check(rep, "terminates", function="spin").outcome is Outcome.REFUTED
    r_caller = find_check(rep, "terminates", function="caller")
    assert r_caller.outcome is Outcome.INCONCLUSIVE
    assert r_caller.reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT
    assert any("spin" in h.message and "@terminates" in h.message for h in r_caller.hints)


def test_refuted_terminates_callback_callee_downgrades_caller() -> None:
    src = """
from guarantees import terminates

@terminates
def bad_key(x: int) -> int:
    while True:
        x += 1
    return x

@terminates
def caller(xs: list[int]) -> list[int]:
    return sorted(xs, key=bad_key)
"""
    rep = analyze_source(src)
    assert find_check(rep, "terminates", function="bad_key").outcome is Outcome.REFUTED
    r_caller = find_check(rep, "terminates", function="caller")
    assert r_caller.outcome is Outcome.INCONCLUSIVE
    assert r_caller.reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT
    assert any("bad_key" in h.message for h in r_caller.hints)


def test_inconclusive_eval_callee_downgrades_caller() -> None:
    src = """
from guarantees import no_raise

@no_raise
def bad(x: int) -> int:
    return eval("1 // 0")

@no_raise
def caller(x: int) -> int:
    return bad(x)
"""
    rep = analyze_source(src)
    r_bad = find_check(rep, "no_raise", function="bad")
    r_caller = find_check(rep, "no_raise", function="caller")

    assert r_bad.outcome is Outcome.INCONCLUSIVE
    assert r_bad.reason_code is ReasonCode.DYNAMIC_EXEC
    assert r_caller.outcome is Outcome.INCONCLUSIVE
    assert r_caller.proof_basis is ProofBasis.UNPROVEN_SUBSET
    assert r_caller.reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT
    assert any("bad" in h.message and "DYNAMIC_EXEC" in h.message for h in r_caller.hints)


def test_gatekeeper_rejected_callee_downgrades_caller_across_guarantee_kinds() -> None:
    src = """
from guarantees import no_raise, pure

def custom_wrap(fn):
    return fn

@custom_wrap
@no_raise
def wrapped(x: int) -> int:
    return x + 1

@pure
def caller(x: int) -> int:
    return wrapped(x)
"""
    rep = analyze_source(src)
    assert find_check(rep, "no_raise", function="wrapped").outcome is Outcome.INCONCLUSIVE
    r_caller = find_check(rep, "pure", function="caller")
    assert r_caller.outcome is Outcome.INCONCLUSIVE
    assert r_caller.reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT
    assert any("wrapped" in h.message for h in r_caller.hints)

    rep_fn = analyze_source(src, config=AnalyzerConfig(only_functions=frozenset({"caller"})))
    assert len(rep_fn.results) == 1
    assert rep_fn.results[0].outcome is Outcome.INCONCLUSIVE
    assert rep_fn.results[0].reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT


def test_transitive_chain_fixed_point_propagation() -> None:
    src = """
from guarantees import no_raise

@no_raise
def c(x: int) -> int:
    return 1 // x

@no_raise
def b(x: int) -> int:
    return c(x)

@no_raise
def a(x: int) -> int:
    return b(x)
"""
    rep = analyze_source(src)
    assert find_check(rep, "no_raise", function="c").outcome is Outcome.REFUTED
    r_b = find_check(rep, "no_raise", function="b")
    r_a = find_check(rep, "no_raise", function="a")
    assert r_b.outcome is Outcome.INCONCLUSIVE
    assert r_b.reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT
    assert r_a.outcome is Outcome.INCONCLUSIVE
    assert r_a.reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT

    rep_a = analyze_source(src, config=AnalyzerConfig(only_functions=frozenset({"a"})))
    assert len(rep_a.results) == 1
    assert rep_a.results[0].function == "a"
    assert rep_a.results[0].outcome is Outcome.INCONCLUSIVE
    assert rep_a.results[0].reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT
    assert rep_a.exit_code() == 2


def test_private_inlined_helper_calling_bad_decorated_callee() -> None:
    src = """
from guarantees import no_raise

@no_raise
def bad(x: int) -> int:
    return 1 // x

def _inner(x: int) -> int:
    return bad(x)

def _helper(x: int) -> int:
    return _inner(x)

@no_raise
def caller(x: int) -> int:
    return _helper(x)
"""
    rep = analyze_source(src)
    assert find_check(rep, "no_raise", function="bad").outcome is Outcome.REFUTED
    r_caller = find_check(rep, "no_raise", function="caller")
    assert r_caller.outcome is Outcome.INCONCLUSIVE
    assert r_caller.reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT
    assert any("bad" in h.message for h in r_caller.hints)

    rep_fn = analyze_source(src, config=AnalyzerConfig(only_functions=frozenset({"caller"})))
    assert len(rep_fn.results) == 1
    assert rep_fn.results[0].function == "caller"
    assert rep_fn.results[0].outcome is Outcome.INCONCLUSIVE
    assert rep_fn.results[0].reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT
    assert rep_fn.exit_code() == 2


@pytest.mark.parametrize(
    ("bad_body", "expected_reason_fragment"),
    [
        ('return eval("1 // 0")', "DYNAMIC_EXEC"),
        ("return 1 // x", "DIVISION_BY_ZERO"),
    ],
    ids=["eval_inconclusive_callee", "div_by_zero_refuted_callee"],
)
def test_cli_function_filter_catches_bad_callee_and_exits_nonzero(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    bad_body: str,
    expected_reason_fragment: str,
) -> None:
    mod = tmp_path / "mod.py"
    mod.write_text(
        f"""
from guarantees import no_raise

@no_raise
def bad(x: int) -> int:
    {bad_body}

@no_raise
def caller(x: int) -> int:
    return bad(x)
""",
        encoding="utf-8",
    )
    code = main(["check", str(mod), "--function", "caller", "--format", "json"])
    assert code == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["total"] == 1
    assert payload["summary"]["verified"] == 0
    assert payload["summary"]["inconclusive"] == 1
    res = payload["results"][0]
    assert res["function"] == "caller"
    assert res["guarantee"] == "no_raise"
    assert res["outcome"] == "INCONCLUSIVE"
    assert res["reason_code"] == "UNVERIFIED_CALLEE_CONTRACT"
    assert any(
        "bad" in h["message"] and expected_reason_fragment in h["message"]
        for h in res["hints"]
    )


def test_cross_module_bad_callee_downgrades_caller_under_function_filter(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "mod_b.py").write_text(
        """
from guarantees import no_raise

@no_raise
def bad(x: int) -> int:
    return 1 // x
""",
        encoding="utf-8",
    )
    (tmp_path / "mod_a.py").write_text(
        """
from guarantees import no_raise
from mod_b import bad

@no_raise
def caller(x: int) -> int:
    return bad(x)
""",
        encoding="utf-8",
    )
    rep = analyze_paths(
        [tmp_path],
        config=AnalyzerConfig(only_functions=frozenset({"caller"})),
    )
    assert len(rep.results) == 1
    assert rep.results[0].outcome is Outcome.INCONCLUSIVE
    assert rep.results[0].reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT

    code = main(["check", str(tmp_path), "--function", "caller", "--format", "json"])
    assert code == 2
    data = json.loads(capsys.readouterr().out)
    assert data["summary"]["total"] == 1
    assert data["results"][0]["outcome"] == "INCONCLUSIVE"


def test_roundtrip_inverse_calling_bad_callee_downgrades_caller() -> None:
    src = """
from guarantees import no_raise, pure, roundtrip

@no_raise
def bad_helper(y: int) -> int:
    return 1 // y

@pure
def decode(y: int) -> int:
    _ = bad_helper(y)
    return y - 1

@roundtrip(decode)
def encode(x: int) -> int:
    return x + 1
"""
    rep = analyze_source(src, config=AnalyzerConfig(only_functions=frozenset({"encode"})))
    r_rt = find_check(rep, "roundtrip", function="encode")
    assert r_rt.outcome is Outcome.INCONCLUSIVE
    assert r_rt.reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT


def test_mutual_recursion_verified_scc_stays_verified_and_refuted_member_downgrades_peer() -> None:
    good_src = """
from guarantees import no_raise, terminates

@terminates
@no_raise
def is_even(n: int) -> bool:
    # decreases: n
    if n <= 0:
        return True
    return is_odd(n - 1)

@terminates
@no_raise
def is_odd(n: int) -> bool:
    # decreases: n
    if n <= 0:
        return False
    return is_even(n - 1)
"""
    rep_good = analyze_source(good_src)
    assert find_check(rep_good, "terminates", function="is_even").outcome is Outcome.VERIFIED
    assert find_check(rep_good, "terminates", function="is_odd").outcome is Outcome.VERIFIED
    assert find_check(rep_good, "no_raise", function="is_even").outcome is Outcome.VERIFIED
    assert find_check(rep_good, "no_raise", function="is_odd").outcome is Outcome.VERIFIED

    bad_src = """
from guarantees import no_raise

@no_raise
def is_even(n: int) -> bool:
    if n <= 0:
        return True
    return is_odd(n - 1)

@no_raise
def is_odd(n: int) -> bool:
    if n <= 0:
        return (1 // n) == 0
    return is_even(n - 1)
"""
    rep_bad = analyze_source(bad_src)
    assert find_check(rep_bad, "no_raise", function="is_odd").outcome is Outcome.REFUTED
    r_even = find_check(rep_bad, "no_raise", function="is_even")
    assert r_even.outcome is Outcome.INCONCLUSIVE
    assert r_even.reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT


def test_verified_callee_and_inlined_helper_keep_caller_verified_under_function_filter(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = tmp_path / "good_mod.py"
    mod.write_text(
        """
from guarantees import no_raise

@no_raise
def unrelated_bad(x: int) -> int:
    return 1 // x

@no_raise
def good(x: int) -> int:
    return x + 1

def _helper(x: int) -> int:
    return good(x)

@no_raise
def caller(x: int) -> int:
    return _helper(x)
""",
        encoding="utf-8",
    )
    code = main(["check", str(mod), "--function", "caller", "--format", "json"])
    assert code == 0
    data = json.loads(capsys.readouterr().out)
    assert data["summary"]["total"] == 1
    assert data["summary"]["verified"] == 1
    assert data["results"][0]["function"] == "caller"
    assert data["results"][0]["outcome"] == "VERIFIED"


def test_orthogonal_callee_guarantee_refutation_does_not_downgrade_unrelated_caller_pure() -> None:
    src = """
from guarantees import no_raise, pure

@pure
@no_raise
def pure_but_divides(x: int) -> int:
    return 1 // x

@pure
def caller(x: int) -> int:
    return pure_but_divides(x)
"""
    rep = analyze_source(src)
    assert find_check(rep, "pure", function="pure_but_divides").outcome is Outcome.VERIFIED
    assert find_check(rep, "no_raise", function="pure_but_divides").outcome is Outcome.REFUTED
    assert find_check(rep, "pure", function="caller").outcome is Outcome.VERIFIED


def test_shadowed_decorator_callee_downgrades_caller_under_function_filter() -> None:
    src = """
from guarantees import no_raise, pure

pure = lambda fn: fn

@pure
@no_raise
def shadowed_callee(x: int) -> int:
    return x + 1

@no_raise
def caller(x: int) -> int:
    return shadowed_callee(x)
"""
    rep = analyze_source(src, config=AnalyzerConfig(only_functions=frozenset({"caller"})))
    assert len(rep.results) == 1
    r_caller = rep.results[0]
    assert r_caller.function == "caller"
    assert r_caller.outcome is Outcome.INCONCLUSIVE
    assert r_caller.reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT
    assert any("shadowed_callee" in h.message for h in r_caller.hints)
    assert rep.exit_code() == 2


def test_inconclusive_non_blocking_awaited_callee_downgrades_async_caller() -> None:
    src = """
from guarantees import non_blocking

def custom_wrap(fn):
    return fn

@custom_wrap
@non_blocking
async def wrapped_step() -> int:
    return 1

@non_blocking
async def caller(n: int) -> int:
    return (await wrapped_step()) + n
"""
    rep = analyze_source(src, config=AnalyzerConfig(only_functions=frozenset({"caller"})))
    assert len(rep.results) == 1
    r_caller = rep.results[0]
    assert r_caller.outcome is Outcome.INCONCLUSIVE
    assert r_caller.reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT
    assert any("wrapped_step" in h.message for h in r_caller.hints)
    assert rep.exit_code() == 2
