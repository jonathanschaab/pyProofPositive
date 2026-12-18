"""Regression and negative-control tests for security, concurrency, and shape soundness."""

from __future__ import annotations

from pathlib import Path

import pytest

from guarantees.analyzer import Outcome, ProofBasis, ReasonCode, analyze_paths, analyze_source
from guarantees.analyzer.backends.taint import check_constant_time, check_no_leak
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.stubs import StubRegistry
from guarantees.specs import GuaranteeKind
from tests.conftest import find_check


# ---------------------------------------------------------------------------
# 1. @constant_time fail-closed non-scalar / unknown-typed binary & aug ops
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fn_name", "src"),
    [
        (
            "mult_unknown_elem_by_secret",
            """
from typing import Any
from guarantees import constant_time

@constant_time(["secret"])
def mult_unknown_elem_by_secret(rows: list, secret: int) -> Any:
    return rows[0] * secret
""",
        ),
        (
            "mult_secret_by_unknown_elem",
            """
from typing import Any
from guarantees import constant_time

@constant_time(["secret"])
def mult_secret_by_unknown_elem(rows: list, secret: int) -> Any:
    return secret * rows[0]
""",
        ),
        (
            "aug_mult_local_unknown_by_secret",
            """
from typing import Any
from guarantees import constant_time

@constant_time(["secret"])
def aug_mult_local_unknown_by_secret(rows: list, secret: int) -> Any:
    r = rows[0]
    r *= secret
    return r
""",
        ),
        (
            "aug_mult_subscript_by_secret",
            """
from typing import Any
from guarantees import constant_time

@constant_time(["secret"])
def aug_mult_subscript_by_secret(rows: list, secret: int) -> Any:
    rows[0] *= secret
    return rows
""",
        ),
        (
            "aug_mult_attr_by_secret",
            """
from typing import Any
from guarantees import constant_time

@constant_time(["secret"])
def aug_mult_attr_by_secret(box: Any, secret: int) -> Any:
    box.buf *= secret
    return box
""",
        ),
        (
            "add_unknown_elem_and_secret",
            """
from typing import Any
from guarantees import constant_time

@constant_time(["secret"])
def add_unknown_elem_and_secret(rows: list, secret: str) -> Any:
    return rows[0] + secret
""",
        ),
        (
            "add_str_concat_secret",
            """
from guarantees import constant_time

@constant_time(["secret"])
def add_str_concat_secret(prefix: str, secret: str) -> str:
    return prefix + secret
""",
        ),
        (
            "aug_add_local_unknown_and_secret",
            """
from typing import Any
from guarantees import constant_time

@constant_time(["secret"])
def aug_add_local_unknown_and_secret(rows: list, secret: str) -> Any:
    r = rows[0]
    r += secret
    return r
""",
        ),
        (
            "aug_mult_secret_str_by_const",
            """
from guarantees import constant_time

@constant_time(["secret"])
def aug_mult_secret_str_by_const(secret: str) -> str:
    r = secret
    r *= 4
    return r
""",
        ),
        (
            "aug_add_secret_str_and_const",
            """
from guarantees import constant_time

@constant_time(["secret"])
def aug_add_secret_str_and_const(secret: str) -> str:
    r = secret
    r += "x"
    return r
""",
        ),
        (
            "set_union_secret",
            """
from guarantees import constant_time

@constant_time(["secret"])
def set_union_secret(pub: set[int], secret: set[int]) -> set[int]:
    return pub | secret
""",
        ),
    ],
)
def test_constant_time_rejects_non_scalar_or_unknown_binary_and_aug_ops(
    fn_name: str,
    src: str,
) -> None:
    res = find_check(analyze_source(src), "constant_time", function=fn_name)
    assert res.outcome is Outcome.REFUTED
    assert res.proof_basis is ProofBasis.COUNTEREXAMPLE_STATIC
    assert res.reason_code is ReasonCode.SECRET_BRANCH


@pytest.mark.parametrize(
    ("fn_name", "src"),
    [
        (
            "scalar_int_mult_and_add",
            """
from guarantees import constant_time

@constant_time(["secret"])
def scalar_int_mult_and_add(x: int, secret: int) -> int:
    return (x * secret) + (secret ^ 0xFF)
""",
        ),
        (
            "scalar_int_aug_ops",
            """
from guarantees import constant_time

@constant_time(["secret"])
def scalar_int_aug_ops(x: int, secret: int) -> int:
    acc = x
    acc *= secret
    acc += secret
    acc -= 1
    return acc
""",
        ),
        (
            "scalar_float_mult_and_add",
            """
from guarantees import constant_time

@constant_time(["secret"])
def scalar_float_mult_and_add(x: float, secret: float) -> float:
    return x * secret + 1.0
""",
        ),
    ],
)
def test_constant_time_allows_provably_scalar_binary_and_aug_ops(
    fn_name: str,
    src: str,
) -> None:
    res = find_check(analyze_source(src), "constant_time", function=fn_name)
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.DEDUCTIVE_EFFECT
    assert res.reason_code is None


# ---------------------------------------------------------------------------
# 2. Cross-module workspace_funcs and bmc_depth forwarding in taint SMT refine
# ---------------------------------------------------------------------------


def test_taint_smt_refinement_resolves_cross_module_helpers(tmp_path: Path) -> None:
    helper_py = tmp_path / "sec_helpers.py"
    caller_py = tmp_path / "sec_caller.py"
    helper_py.write_text(
        """
from guarantees import deterministic, ensures, no_raise, pure

@pure
@deterministic
@no_raise
@ensures(lambda x, result: result == 0)
def zero_helper(x: int) -> int:
    return x - x

@pure
@deterministic
@no_raise
@ensures(lambda x, result: result == x + 1)
def inc_helper(x: int) -> int:
    return x + 1
""",
        encoding="utf-8",
    )
    caller_py.write_text(
        """
import sec_helpers
from guarantees import constant_time, no_leak

@no_leak(["secret"])
def cross_mod_no_leak_safe(pub: int, secret: int) -> int:
    return pub + sec_helpers.zero_helper(secret)

@no_leak(["secret"])
def cross_mod_no_leak_bad(pub: int, secret: int) -> int:
    return pub + sec_helpers.inc_helper(secret)

@constant_time(["secret"])
def cross_mod_ct_safe(pub: int, secret: int) -> int:
    z = sec_helpers.zero_helper(secret)
    if z > 0:
        return pub
    return pub + 1

@constant_time(["secret"])
def cross_mod_ct_bad(pub: int, secret: int) -> int:
    z = sec_helpers.inc_helper(secret)
    if z > 0:
        return pub
    return pub + 1
""",
        encoding="utf-8",
    )

    rep = analyze_paths([helper_py, caller_py])

    nl_safe = find_check(rep, "no_leak", function="cross_mod_no_leak_safe")
    assert nl_safe.outcome is Outcome.VERIFIED
    assert nl_safe.proof_basis is ProofBasis.DEDUCTIVE_SMT

    nl_bad = find_check(rep, "no_leak", function="cross_mod_no_leak_bad")
    assert nl_bad.outcome is Outcome.REFUTED
    assert nl_bad.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert nl_bad.reason_code is ReasonCode.SECRET_LEAK

    ct_safe = find_check(rep, "constant_time", function="cross_mod_ct_safe")
    assert ct_safe.outcome is Outcome.VERIFIED
    assert ct_safe.proof_basis is ProofBasis.DEDUCTIVE_SMT

    ct_bad = find_check(rep, "constant_time", function="cross_mod_ct_bad")
    assert ct_bad.outcome is Outcome.REFUTED
    assert ct_bad.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert ct_bad.reason_code is ReasonCode.SECRET_BRANCH


def test_taint_checkers_forward_bmc_depth_to_smt_refinement() -> None:
    src = """
from guarantees import constant_time, no_leak

@no_leak(["secret"])
def delayed_leak(secret: int, n: int) -> int:
    acc = 0
    for i in range(n):
        if i == 2:
            acc = secret
    return acc

@constant_time(["secret"])
def delayed_branch(secret: int, n: int) -> int:
    acc = 0
    for i in range(n):
        if i == 2:
            if secret > 0:
                acc += 1
    return acc
"""
    mod = parse_source(src, filename="bmc_taint.py", module_name="bmc_taint")
    cg = CallGraph.build([mod])
    stubs = StubRegistry.load()

    fn_nl = mod.functions_by_qualname["delayed_leak"]
    spec_nl = fn_nl.get_guarantees(GuaranteeKind.NO_LEAK)[0]
    shallow_nl = check_no_leak(fn_nl, mod, spec_nl, cg, stubs, bmc_depth=1)
    assert shallow_nl.outcome is Outcome.INCONCLUSIVE
    assert shallow_nl.reason_code is ReasonCode.WEAK_INVARIANT
    assert "BMC depth 1" in shallow_nl.message

    deep_nl = check_no_leak(fn_nl, mod, spec_nl, cg, stubs, bmc_depth=4)
    assert deep_nl.outcome is Outcome.REFUTED
    assert deep_nl.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert deep_nl.reason_code is ReasonCode.SECRET_LEAK

    fn_ct = mod.functions_by_qualname["delayed_branch"]
    spec_ct = fn_ct.get_guarantees(GuaranteeKind.CONSTANT_TIME)[0]
    shallow_ct = check_constant_time(fn_ct, mod, spec_ct, cg, stubs, bmc_depth=1)
    assert shallow_ct.outcome is Outcome.INCONCLUSIVE
    assert shallow_ct.reason_code is ReasonCode.WEAK_INVARIANT
    assert "BMC depth 1" in shallow_ct.message

    deep_ct = check_constant_time(fn_ct, mod, spec_ct, cg, stubs, bmc_depth=4)
    assert deep_ct.outcome is Outcome.REFUTED
    assert deep_ct.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert deep_ct.reason_code is ReasonCode.SECRET_BRANCH


# ---------------------------------------------------------------------------
# 3. @thread_safe instance locks cannot protect globals / class attrs / nonlocals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("qualname", "src"),
    [
        (
            "Worker.bump",
            """
import threading
from guarantees import thread_safe

GLOBAL_COUNTER = 0

class Worker:
    def __init__(self) -> None:
        self.lock = threading.Lock()

    @thread_safe
    def bump(self) -> int:
        global GLOBAL_COUNTER
        with self.lock:
            GLOBAL_COUNTER += 1
            return GLOBAL_COUNTER
""",
        ),
        (
            "Worker.read_global",
            """
import threading
from guarantees import thread_safe

GLOBAL_COUNTER = 0

def _reset_global() -> None:
    global GLOBAL_COUNTER
    GLOBAL_COUNTER = 1

class Worker:
    def __init__(self) -> None:
        self.lock = threading.Lock()

    @thread_safe
    def read_global(self) -> int:
        with self.lock:
            return GLOBAL_COUNTER
""",
        ),
        (
            "Worker.append_global",
            """
import threading
from guarantees import thread_safe

GLOBAL_ITEMS: list[int] = []

class Worker:
    def __init__(self) -> None:
        self.lock = threading.Lock()

    @thread_safe
    def append_global(self, x: int) -> None:
        with self.lock:
            GLOBAL_ITEMS.append(x)
""",
        ),
        (
            "Worker.bump_class_attr",
            """
import threading
from guarantees import thread_safe

class Worker:
    SHARED = 0

    def __init__(self) -> None:
        self.lock = threading.Lock()

    @thread_safe
    def bump_class_attr(self) -> int:
        with self.lock:
            Worker.SHARED += 1
            return Worker.SHARED
""",
        ),
        (
            "Worker.bump_other_instance",
            """
import threading
from guarantees import thread_safe

class Worker:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.count = 0

    @thread_safe
    def bump_other_instance(self, other: "Worker") -> int:
        with self.lock:
            other.count += 1
            return other.count
""",
        ),
    ],
)
def test_thread_safe_rejects_instance_lock_protecting_shared_non_instance_state(
    qualname: str,
    src: str,
) -> None:
    res = find_check(analyze_source(src), "thread_safe", function=qualname)
    assert res.outcome is Outcome.REFUTED
    assert res.proof_basis is ProofBasis.COUNTEREXAMPLE_STATIC
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


def test_thread_safe_rejects_instance_lock_on_imported_global(tmp_path: Path) -> None:
    state_py = tmp_path / "shared_state.py"
    worker_py = tmp_path / "worker_mod.py"
    state_py.write_text("COUNTER = 0\n", encoding="utf-8")
    worker_py.write_text(
        """
import threading
import shared_state
from guarantees import thread_safe

class Worker:
    def __init__(self) -> None:
        self.lock = threading.Lock()

    @thread_safe
    def bump_imported(self) -> int:
        with self.lock:
            shared_state.COUNTER += 1
            return shared_state.COUNTER
""",
        encoding="utf-8",
    )
    res = find_check(analyze_paths([state_py, worker_py]), "thread_safe", function="Worker.bump_imported")
    assert res.outcome is Outcome.REFUTED
    assert res.proof_basis is ProofBasis.COUNTEREXAMPLE_STATIC
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


@pytest.mark.parametrize(
    ("qualname", "src"),
    [
        (
            "bump_global_with_module_lock",
            """
import threading
from guarantees import thread_safe

GLOBAL_LOCK = threading.Lock()
GLOBAL_COUNTER = 0

@thread_safe
def bump_global_with_module_lock() -> int:
    global GLOBAL_COUNTER
    with GLOBAL_LOCK:
        GLOBAL_COUNTER += 1
        return GLOBAL_COUNTER
""",
        ),
        (
            "Worker.bump_self_attr",
            """
import threading
from guarantees import thread_safe

class Worker:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.count = 0

    @thread_safe
    def bump_self_attr(self) -> int:
        with self.lock:
            self.count += 1
            return self.count
""",
        ),
        (
            "Worker.bump_global_and_self_with_module_lock",
            """
import threading
from guarantees import thread_safe

GLOBAL_LOCK = threading.Lock()
GLOBAL_COUNTER = 0

class Worker:
    def __init__(self) -> None:
        self.count = 0

    @thread_safe
    def bump_global_and_self_with_module_lock(self) -> int:
        global GLOBAL_COUNTER
        with GLOBAL_LOCK:
            GLOBAL_COUNTER += 1
            self.count += 1
            total = GLOBAL_COUNTER + self.count
        return total
""",
        ),
    ],
)
def test_thread_safe_accepts_properly_scoped_locks(
    qualname: str,
    src: str,
) -> None:
    res = find_check(analyze_source(src), "thread_safe", function=qualname)
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.DEDUCTIVE_EFFECT
    assert res.reason_code is None


# ---------------------------------------------------------------------------
# 4. @sanitized demotes FormattedValue on truncating/mutating specs & !r/!a
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fn_name", "src"),
    [
        (
            "html_precision_truncation",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render_html(s: str) -> None:
    pass

@sanitized(arg="user", sink="html")
def html_precision_truncation(user: str) -> None:
    render_html(f"{html.escape(user):.3}")
""",
        ),
        (
            "html_width_and_precision_truncation",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render_html(s: str) -> None:
    pass

@sanitized(arg="user", sink="html")
def html_width_and_precision_truncation(user: str) -> None:
    render_html(f"{html.escape(user):10.3s}")
""",
        ),
        (
            "html_custom_fill_char",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render_html(s: str) -> None:
    pass

@sanitized(arg="user", sink="html")
def html_custom_fill_char(user: str) -> None:
    render_html(f"{html.escape(user):'<20}")
""",
        ),
        (
            "html_dynamic_format_spec",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render_html(s: str) -> None:
    pass

@sanitized(arg="user", sink="html")
def html_dynamic_format_spec(user: str, spec: str) -> None:
    render_html(f"{html.escape(user):{spec}}")
""",
        ),
        (
            "html_repr_conversion",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render_html(s: str) -> None:
    pass

@sanitized(arg="user", sink="html")
def html_repr_conversion(user: str) -> None:
    render_html(f"{html.escape(user)!r}")
""",
        ),
        (
            "html_ascii_conversion",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render_html(s: str) -> None:
    pass

@sanitized(arg="user", sink="html")
def html_ascii_conversion(user: str) -> None:
    render_html(f"{html.escape(user)!a}")
""",
        ),
        (
            "sql_precision_truncation",
            """
import sqlite3
from guarantees import sanitized, sanitizer

@sanitizer("sql")
def escape_sql(s: str) -> str:
    return s.replace("'", "''")

@sanitized(arg="user", sink="sql")
def sql_precision_truncation(cur: sqlite3.Cursor, user: str) -> None:
    cur.execute(f"SELECT '{escape_sql(user):.1}'")
""",
        ),
        (
            "shell_precision_truncation",
            """
import shlex
from guarantees import sanitized, sink

@sink("shell")
def run_shell(cmd: str) -> None:
    pass

@sanitized(arg="user", sink="shell")
def shell_precision_truncation(user: str) -> None:
    run_shell(f"echo {shlex.quote(user):.3}")
""",
        ),
    ],
)
def test_sanitized_demotes_formatted_value_on_non_identity_spec_or_repr_conversion(
    fn_name: str,
    src: str,
) -> None:
    res = find_check(analyze_source(src), "sanitized", function=fn_name)
    assert res.outcome is Outcome.REFUTED
    assert res.proof_basis is ProofBasis.COUNTEREXAMPLE_STATIC
    assert res.reason_code is ReasonCode.UNSANITIZED_SINK


@pytest.mark.parametrize(
    ("fn_name", "src"),
    [
        (
            "plain_escaped_fstring",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render_html(s: str) -> None:
    pass

@sanitized(arg="user", sink="html")
def plain_escaped_fstring(user: str) -> None:
    render_html(f"{html.escape(user)}")
""",
        ),
        (
            "prefixed_escaped_fstring",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render_html(s: str) -> None:
    pass

@sanitized(arg="user", sink="html")
def prefixed_escaped_fstring(user: str) -> None:
    render_html(f"hello {html.escape(user)}")
""",
        ),
        (
            "identity_str_conversion_and_spec",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render_html(s: str) -> None:
    pass

@sanitized(arg="user", sink="html")
def identity_str_conversion_and_spec(user: str) -> None:
    render_html(f"{html.escape(user)!s:s}")
""",
        ),
        (
            "clean_value_formatted_alongside_sanitized",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render_html(s: str) -> None:
    pass

@sanitized(arg="user", sink="html")
def clean_value_formatted_alongside_sanitized(row_id: int, user: str) -> None:
    render_html(f"{row_id:04d}: {html.escape(user)}")
""",
        ),
    ],
)
def test_sanitized_preserves_plain_and_identity_fstrings(
    fn_name: str,
    src: str,
) -> None:
    res = find_check(analyze_source(src), "sanitized", function=fn_name)
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.DEDUCTIVE_EFFECT
    assert res.reason_code is None


# ---------------------------------------------------------------------------
# 5. Shape verification: method `.dot()` is INCONCLUSIVE for non-1-D operands
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fn_name", "guarantee", "src"),
    [
        (
            "method_dot_2d_2d",
            "broadcast_safe",
            """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe

@broadcast_safe
def method_dot_2d_2d(
    x: Annotated[Any, Shape("M", "K")],
    y: Annotated[Any, Shape("K", "N")],
) -> Any:
    return x.dot(y)
""",
        ),
        (
            "method_dot_2d_1d",
            "broadcast_safe",
            """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe

@broadcast_safe
def method_dot_2d_1d(
    x: Annotated[Any, Shape("M", "K")],
    y: Annotated[Any, Shape("K")],
) -> Any:
    return x.dot(y)
""",
        ),
        (
            "method_dot_3d_2d",
            "broadcast_safe",
            """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe

@broadcast_safe
def method_dot_3d_2d(
    x: Annotated[Any, Shape("B", "M", "K")],
    y: Annotated[Any, Shape("K", "N")],
) -> Any:
    return x.dot(y)
""",
        ),
        (
            "method_dot_0d_1d",
            "broadcast_safe",
            """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe

@broadcast_safe
def method_dot_0d_1d(
    x: Annotated[Any, Shape()],
    y: Annotated[Any, Shape("K")],
) -> Any:
    return x.dot(y)
""",
        ),
        (
            "method_dot_2d_preserves_shape",
            "preserves_shape",
            """
from typing import Annotated, Any
from guarantees import Shape, preserves_shape

@preserves_shape
def method_dot_2d_preserves_shape(
    x: Annotated[Any, Shape("N", "N")],
    y: Annotated[Any, Shape("N", "N")],
) -> Any:
    return x.dot(y)
""",
        ),
    ],
)
def test_shapes_method_dot_non_1d_is_inconclusive(
    fn_name: str,
    guarantee: str,
    src: str,
) -> None:
    res = find_check(analyze_source(src), guarantee, function=fn_name)
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.proof_basis is ProofBasis.UNPROVEN_SUBSET
    assert res.reason_code is ReasonCode.UNSUPPORTED_CONSTRUCT
    assert "NumPy" in res.message and "PyTorch" in res.message


@pytest.mark.parametrize(
    ("fn_name", "src", "outcome", "basis", "reason"),
    [
        (
            "method_dot_1d_ok",
            """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe

@broadcast_safe
def method_dot_1d_ok(
    x: Annotated[Any, Shape("K")],
    y: Annotated[Any, Shape("K")],
) -> Any:
    return x.dot(y)
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "method_dot_1d_mismatch",
            """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe

@broadcast_safe
def method_dot_1d_mismatch(
    x: Annotated[Any, Shape("M")],
    y: Annotated[Any, Shape("N")],
) -> Any:
    return x.dot(y)
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.BROADCAST_INCOMPATIBLE,
        ),
        (
            "numpy_dot_2d_ok",
            """
from typing import Annotated, Any
import numpy as np
from guarantees import Shape, broadcast_safe

@broadcast_safe
def numpy_dot_2d_ok(
    x: Annotated[Any, Shape("M", "K")],
    y: Annotated[Any, Shape("K", "N")],
) -> Any:
    return np.dot(x, y)
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "torch_dot_1d_ok",
            """
from typing import Annotated, Any
import torch
from guarantees import Shape, broadcast_safe

@broadcast_safe
def torch_dot_1d_ok(
    x: Annotated[Any, Shape("K")],
    y: Annotated[Any, Shape("K")],
) -> Any:
    return torch.dot(x, y)
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "torch_dot_2d_refuted",
            """
from typing import Annotated, Any
import torch
from guarantees import Shape, broadcast_safe

@broadcast_safe
def torch_dot_2d_refuted(
    x: Annotated[Any, Shape("M", "K")],
    y: Annotated[Any, Shape("K", "N")],
) -> Any:
    return torch.dot(x, y)
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.BROADCAST_INCOMPATIBLE,
        ),
    ],
)
def test_shapes_unambiguous_dot_variants(
    fn_name: str,
    src: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    res = find_check(analyze_source(src), "broadcast_safe", function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason
