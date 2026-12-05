"""Symbolic asymptotic complexity descriptors (Big-O)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction

from guarantees.exceptions import InvalidSpecError

_TOKEN_RE = re.compile(
    r"\s*(?:"
    r"(?P<POW>\*\*|\^)"
    r"|(?P<PLUS>\+)"
    r"|(?P<MUL>\*)"
    r"|(?P<SLASH>/)"
    r"|(?P<LPAREN>\()"
    r"|(?P<RPAREN>\))"
    r"|(?P<NUM>\d+(?:\.\d+)?)"
    r"|(?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<BAD>.)"
    r")"
)


@dataclass(frozen=True)
class Term:
    """A single positive asymptotic product term (ignoring constant factors).

    Each mapping holds strictly positive exponents keyed by variable name:
    - ``exp_bases``: ``base ** var`` (base > 1)
    - ``poly_exps``: ``var ** p`` (p > 0)
    - ``log_exps``: ``(log var) ** q`` (q > 0)
    """

    exp_bases: tuple[tuple[str, Fraction], ...] = ()
    poly_exps: tuple[tuple[str, Fraction], ...] = ()
    log_exps: tuple[tuple[str, Fraction], ...] = ()

    @classmethod
    def constant(cls) -> Term:
        return cls()

    @classmethod
    def from_maps(
        cls,
        exp_bases: dict[str, Fraction] | None = None,
        poly_exps: dict[str, Fraction] | None = None,
        log_exps: dict[str, Fraction] | None = None,
    ) -> Term:
        eb = tuple(sorted((k, v) for k, v in (exp_bases or {}).items() if v > 1))
        pe = tuple(sorted((k, v) for k, v in (poly_exps or {}).items() if v > 0))
        le = tuple(sorted((k, v) for k, v in (log_exps or {}).items() if v > 0))
        return cls(exp_bases=eb, poly_exps=pe, log_exps=le)

    def variables(self) -> frozenset[str]:
        return frozenset(
            k for mapping in (self.exp_bases, self.poly_exps, self.log_exps) for k, _ in mapping
        )

    def _var_rank(self, var: str) -> tuple[Fraction, Fraction, Fraction]:
        eb = dict(self.exp_bases).get(var, Fraction(0))
        pe = dict(self.poly_exps).get(var, Fraction(0))
        le = dict(self.log_exps).get(var, Fraction(0))
        return (eb, pe, le)

    def is_constant(self) -> bool:
        return not (self.exp_bases or self.poly_exps or self.log_exps)

    def le(self, other: Term) -> bool:
        """Return True when ``self`` is provably O(``other``) componentwise."""
        for var in self.variables() | other.variables():
            if self._var_rank(var) > other._var_rank(var):
                return False
        return True

    def mul(self, other: Term) -> Term:
        eb = dict(self.exp_bases)
        for k, v in other.exp_bases:
            eb[k] = eb.get(k, Fraction(1)) * v
        pe = dict(self.poly_exps)
        for k, v in other.poly_exps:
            pe[k] = pe.get(k, Fraction(0)) + v
        le = dict(self.log_exps)
        for k, v in other.log_exps:
            le[k] = le.get(k, Fraction(0)) + v
        return Term.from_maps(eb, pe, le)

    def power(self, exp: Fraction) -> Term:
        if exp < 0:
            raise InvalidSpecError(f"Negative exponent {exp} is not valid in Big-O.")
        if exp == 0:
            return Term.constant()
        eb: dict[str, Fraction] = {}
        for k, base in self.exp_bases:
            if exp.denominator != 1:
                raise InvalidSpecError("Fractional powers of exponential Big-O terms are unsupported.")
            eb[k] = base ** int(exp)
        pe = {k: v * exp for k, v in self.poly_exps}
        le = {k: v * exp for k, v in self.log_exps}
        return Term.from_maps(eb, pe, le)

    def rename_vars(self, mapping: dict[str, str]) -> Term:
        eb: dict[str, Fraction] = {}
        for k, v in self.exp_bases:
            nk = mapping.get(k, k)
            eb[nk] = eb.get(nk, Fraction(1)) * v
        pe: dict[str, Fraction] = {}
        for k, v in self.poly_exps:
            nk = mapping.get(k, k)
            pe[nk] = pe.get(nk, Fraction(0)) + v
        le: dict[str, Fraction] = {}
        for k, v in self.log_exps:
            nk = mapping.get(k, k)
            le[nk] = le.get(nk, Fraction(0)) + v
        return Term.from_maps(eb, pe, le)

    def format(self) -> str:
        if self.is_constant():
            return "1"
        parts: list[str] = []
        for var, base in self.exp_bases:
            parts.append(f"{_fmt_frac(base)}^{var}")
        for var, exp in self.poly_exps:
            if exp == 1:
                parts.append(var)
            elif exp == Fraction(1, 2):
                parts.append(f"sqrt {var}")
            else:
                parts.append(f"{var}^{_fmt_frac(exp)}")
        for var, exp in self.log_exps:
            if exp == 1:
                parts.append(f"log {var}")
            else:
                parts.append(f"log^{_fmt_frac(exp)} {var}")
        return " ".join(parts)


def _fmt_frac(val: Fraction) -> str:
    if val.denominator == 1:
        return str(val.numerator)
    return f"({val.numerator}/{val.denominator})"


def _simplify_terms(terms: list[Term]) -> tuple[Term, ...]:
    unique: list[Term] = []
    for t in terms:
        if t not in unique:
            unique.append(t)
    kept: list[Term] = []
    for i, t in enumerate(unique):
        if any(i != j and t.le(other) for j, other in enumerate(unique)):
            continue
        kept.append(t)
    if not kept:
        return (Term.constant(),)
    kept.sort(key=lambda t: (t.format(),))
    return tuple(kept)


@dataclass(frozen=True)
class BigO:
    """Canonical asymptotic upper-bound class supporting algebraic composition."""

    terms: tuple[Term, ...]
    raw: str = ""

    @classmethod
    def constant(cls) -> BigO:
        return cls(terms=(Term.constant(),), raw="1")

    @classmethod
    def from_terms(cls, terms: list[Term]) -> BigO:
        simplified = _simplify_terms(terms)
        return cls(terms=simplified, raw=" + ".join(t.format() for t in simplified))

    @classmethod
    def parse(cls, expr: str) -> BigO:
        if not isinstance(expr, str) or not expr.strip():
            raise InvalidSpecError("Big-O expression must be a non-empty string.")
        tokens = _tokenize(expr)
        parser = _BigOParser(tokens, expr)
        terms = parser.parse_sum()
        if parser.pos != len(tokens):
            tok_kind, tok_val = tokens[parser.pos]
            raise InvalidSpecError(
                f"Unexpected token {tok_val!r} ({tok_kind}) in Big-O expression {expr!r}."
            )
        simplified = _simplify_terms(terms)
        return cls(terms=simplified, raw=expr.strip())

    def variables(self) -> frozenset[str]:
        out: set[str] = set()
        for t in self.terms:
            out.update(t.variables())
        return frozenset(out)

    def add(self, other: BigO) -> BigO:
        return BigO.from_terms([*self.terms, *other.terms])

    def mul(self, other: BigO) -> BigO:
        products = [a.mul(b) for a in self.terms for b in other.terms]
        return BigO.from_terms(products)

    def rename_vars(self, mapping: dict[str, str]) -> BigO:
        return BigO.from_terms([t.rename_vars(mapping) for t in self.terms])

    def dominates(self, other: BigO) -> bool:
        """Return True iff ``other`` is provably within ``O(self)``."""
        return all(any(t.le(bound) for bound in self.terms) for t in other.terms)

    def __le__(self, other: object) -> bool:
        if not isinstance(other, BigO):
            return NotImplemented
        return other.dominates(self)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, BigO):
            return NotImplemented
        return other.dominates(self) and not self.dominates(other)

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, BigO):
            return NotImplemented
        return self.dominates(other)

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, BigO):
            return NotImplemented
        return self.dominates(other) and not other.dominates(self)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BigO):
            return NotImplemented
        return self.terms == other.terms

    def __hash__(self) -> int:
        return hash(self.terms)

    def format_inner(self) -> str:
        return " + ".join(t.format() for t in self.terms)

    def __str__(self) -> str:
        return f"O({self.format_inner()})"

    def __repr__(self) -> str:
        return f"O({self.format_inner()!r})"


def O(expr: str) -> BigO:  # noqa: N802 — specified public API helper name
    """Construct a validated :class:`BigO` complexity bound, e.g. ``O("n log n")``."""
    return BigO.parse(expr)


def _tokenize(expr: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(expr):
        m = _TOKEN_RE.match(expr, pos)
        if m is None:
            break
        pos = m.end()
        kind = m.lastgroup
        if kind is None:
            continue
        val = m.group(kind)
        if kind == "BAD":
            raise InvalidSpecError(f"Invalid character {val!r} in Big-O expression {expr!r}.")
        tokens.append((kind, val))
    if not tokens:
        raise InvalidSpecError(f"Empty Big-O expression {expr!r}.")
    return tokens


class _BigOParser:
    def __init__(self, tokens: list[tuple[str, str]], src: str) -> None:
        self.tokens = tokens
        self.src = src
        self.pos = 0

    def _peek(self) -> tuple[str, str] | None:
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return None

    def _consume(self, expected_kind: str | None = None) -> tuple[str, str]:
        tok = self._peek()
        if tok is None:
            raise InvalidSpecError(f"Unexpected end of Big-O expression {self.src!r}.")
        if expected_kind is not None and tok[0] != expected_kind:
            raise InvalidSpecError(
                f"Expected {expected_kind} but found {tok[1]!r} in Big-O expression {self.src!r}."
            )
        self.pos += 1
        return tok

    def parse_sum(self) -> list[Term]:
        terms = self._parse_product()
        while (tok := self._peek()) is not None and tok[0] == "PLUS":
            self._consume("PLUS")
            terms.extend(self._parse_product())
        return terms

    def _parse_product(self) -> list[Term]:
        acc = self._parse_factor()
        while (tok := self._peek()) is not None:
            if tok[0] == "MUL":
                self._consume("MUL")
                rhs = self._parse_factor()
                acc = [a.mul(b) for a in acc for b in rhs]
            elif tok[0] in ("IDENT", "NUM", "LPAREN"):
                rhs = self._parse_factor()
                acc = [a.mul(b) for a in acc for b in rhs]
            else:
                break
        return acc

    def _parse_number(self) -> Fraction:
        tok = self._peek()
        if tok is not None and tok[0] == "LPAREN":
            self._consume("LPAREN")
            num = self._parse_number()
            if (nxt := self._peek()) is not None and nxt[0] == "SLASH":
                self._consume("SLASH")
                den = self._parse_number()
                if den == 0:
                    raise InvalidSpecError(f"Division by zero in Big-O exponent: {self.src!r}.")
                num = num / den
            self._consume("RPAREN")
            return num
        _, raw = self._consume("NUM")
        return Fraction(raw)

    def _parse_var_name(self) -> str:
        tok = self._peek()
        if tok is not None and tok[0] == "LPAREN":
            self._consume("LPAREN")
            _, name = self._consume("IDENT")
            self._consume("RPAREN")
            return name
        _, name = self._consume("IDENT")
        return name

    def _parse_factor(self) -> list[Term]:
        tok = self._peek()
        if tok is None:
            raise InvalidSpecError(f"Expected factor in Big-O expression {self.src!r}.")

        kind, val = tok
        if kind == "LPAREN":
            self._consume("LPAREN")
            inner = self.parse_sum()
            self._consume("RPAREN")
            return self._maybe_power(inner)

        if kind == "NUM":
            num = Fraction(self._consume("NUM")[1])
            if num <= 0:
                raise InvalidSpecError(
                    f"Non-positive constant {val!r} is not valid in Big-O expression {self.src!r}."
                )
            if (nxt := self._peek()) is not None and nxt[0] == "POW":
                self._consume("POW")
                var = self._parse_var_name()
                if num <= 1:
                    return [Term.constant()]
                return [Term.from_maps(exp_bases={var: num})]
            return [Term.constant()]

        if kind == "IDENT":
            if val == "O" and self.pos + 1 < len(self.tokens) and self.tokens[self.pos + 1][0] == "LPAREN":
                raise InvalidSpecError(
                    f"Pass the inner expression without wrapping in O(...): got {self.src!r}."
                )
            self._consume("IDENT")
            if val in ("log", "log2", "ln"):
                exp = Fraction(1)
                if (nxt := self._peek()) is not None and nxt[0] == "POW":
                    self._consume("POW")
                    exp = self._parse_number()
                    if exp <= 0:
                        raise InvalidSpecError(f"Log exponent must be positive in {self.src!r}.")
                var = self._parse_var_name()
                base = [Term.from_maps(log_exps={var: exp})]
                return self._maybe_power(base)
            if val == "sqrt":
                var = self._parse_var_name()
                base = [Term.from_maps(poly_exps={var: Fraction(1, 2)})]
                return self._maybe_power(base)
            base = [Term.from_maps(poly_exps={val: Fraction(1)})]
            return self._maybe_power(base)

        raise InvalidSpecError(f"Unexpected token {val!r} in Big-O expression {self.src!r}.")

    def _maybe_power(self, terms: list[Term]) -> list[Term]:
        if (nxt := self._peek()) is not None and nxt[0] == "POW":
            self._consume("POW")
            exp = self._parse_number()
            if len(terms) == 1:
                return [terms[0].power(exp)]
            if exp.denominator != 1 or exp < 1:
                raise InvalidSpecError(
                    f"Sum powers must be positive integers in Big-O expression {self.src!r}."
                )
            out = list(terms)
            for _ in range(int(exp) - 1):
                out = [a.mul(b) for a in out for b in terms]
            return out
        return terms
