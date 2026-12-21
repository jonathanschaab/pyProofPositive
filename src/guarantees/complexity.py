"""Symbolic asymptotic complexity descriptors (Big-O)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction

from guarantees.exceptions import InvalidSpecError

_LOG_OPS = frozenset({"log", "log2", "log10", "ln"})
_RESERVED_NAMES = _LOG_OPS | frozenset({"sqrt", "O"})
_MAX_EXPONENT = Fraction(1024)
_MAX_EXP_BASE_BITS = 4096

_TOKEN_RE = re.compile(
    r"\s*(?:"
    r"(?P<POW>\*\*|\^)"
    r"|(?P<PLUS>\+)"
    r"|(?P<MUL>\*)"
    r"|(?P<SLASH>/)"
    r"|(?P<LPAREN>\()"
    r"|(?P<RPAREN>\))"
    r"|(?P<SCI>\d+(?:\.\d+)?[eE][+-]?\d+)"
    r"|(?P<NUM>\d+(?:\.\d+)?)"
    r"|(?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<BAD>.)"
    r")"
)


def _validate_var_name(name: str, context: str = "") -> str:
    if not isinstance(name, str) or not name.isidentifier() or name in _RESERVED_NAMES:
        suffix = f" in Big-O expression {context!r}" if context else ""
        raise InvalidSpecError(
            f"Invalid or reserved complexity variable {name!r}{suffix}; "
            "nested operators such as 'log log n' are unsupported."
        )
    return name


def _parse_fraction_literal(raw: str, src: str) -> Fraction:
    try:
        return Fraction(raw)
    except (ValueError, ZeroDivisionError) as exc:
        raise InvalidSpecError(f"Invalid numeric literal {raw!r} in Big-O expression {src!r}.") from exc


def _validate_entry_tuple(
    entries: tuple[tuple[str, Fraction], ...],
    *,
    field: str,
    min_exclusive: Fraction,
) -> None:
    prev: str | None = None
    for item in entries:
        if not isinstance(item, tuple) or len(item) != 2:
            raise InvalidSpecError(f"Term.{field} entries must be (var, Fraction) pairs.")
        var, val = item
        _validate_var_name(var)
        if not isinstance(val, Fraction):
            raise InvalidSpecError(f"Term.{field}[{var!r}] must be a Fraction, got {type(val).__name__}.")
        if val <= min_exclusive:
            raise InvalidSpecError(
                f"Term.{field}[{var!r}] must be > {min_exclusive}, got {val}."
            )
        if prev is not None and var <= prev:
            raise InvalidSpecError(f"Term.{field} keys must be strictly sorted and unique.")
        prev = var


def _lookup_entry(entries: tuple[tuple[str, Fraction], ...], var: str) -> Fraction:
    for k, v in entries:
        if k == var:
            return v
        if k > var:
            break
    return Fraction(0)


@dataclass(frozen=True, slots=True)
class Term:
    """A single positive asymptotic product term (ignoring constant factors).

    Each sorted tuple holds strictly validated exponents keyed by variable name:
    - ``exp_bases``: ``base ** var`` (base > 1)
    - ``poly_exps``: ``var ** p`` (p > 0)
    - ``log_exps``: ``(log var) ** q`` (q > 0)
    """

    exp_bases: tuple[tuple[str, Fraction], ...] = ()
    poly_exps: tuple[tuple[str, Fraction], ...] = ()
    log_exps: tuple[tuple[str, Fraction], ...] = ()

    def __post_init__(self) -> None:
        _validate_entry_tuple(self.exp_bases, field="exp_bases", min_exclusive=Fraction(1))
        _validate_entry_tuple(self.poly_exps, field="poly_exps", min_exclusive=Fraction(0))
        _validate_entry_tuple(self.log_exps, field="log_exps", min_exclusive=Fraction(0))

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
        eb_list: list[tuple[str, Fraction]] = []
        for k, v in sorted((exp_bases or {}).items()):
            _validate_var_name(k)
            if v < 1:
                raise InvalidSpecError(
                    f"Exponential base for {k!r} must be >= 1 in Big-O (decaying bases are unsupported), got {v}."
                )
            if v > 1:
                eb_list.append((k, v))
        pe_list: list[tuple[str, Fraction]] = []
        for k, v in sorted((poly_exps or {}).items()):
            _validate_var_name(k)
            if v < 0:
                raise InvalidSpecError(f"Polynomial exponent for {k!r} cannot be negative, got {v}.")
            if v > 0:
                pe_list.append((k, v))
        le_list: list[tuple[str, Fraction]] = []
        for k, v in sorted((log_exps or {}).items()):
            _validate_var_name(k)
            if v < 0:
                raise InvalidSpecError(f"Logarithmic exponent for {k!r} cannot be negative, got {v}.")
            if v > 0:
                le_list.append((k, v))
        return cls(exp_bases=tuple(eb_list), poly_exps=tuple(pe_list), log_exps=tuple(le_list))

    def variables(self) -> frozenset[str]:
        return frozenset(
            k for mapping in (self.exp_bases, self.poly_exps, self.log_exps) for k, _ in mapping
        )

    def _var_rank(self, var: str) -> tuple[Fraction, Fraction, Fraction]:
        return (
            _lookup_entry(self.exp_bases, var),
            _lookup_entry(self.poly_exps, var),
            _lookup_entry(self.log_exps, var),
        )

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
            prod = eb.get(k, Fraction(1)) * v
            if prod.numerator.bit_length() > _MAX_EXP_BASE_BITS or prod.denominator.bit_length() > _MAX_EXP_BASE_BITS:
                raise InvalidSpecError(f"Exponential Big-O base for {k!r} exceeds representation limit.")
            eb[k] = prod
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
        if exp > _MAX_EXPONENT:
            raise InvalidSpecError(
                f"Exponent {exp} exceeds maximum allowed Big-O exponent {_MAX_EXPONENT}."
            )
        if exp == 0:
            return Term.constant()
        eb: dict[str, Fraction] = {}
        for k, base in self.exp_bases:
            if exp.denominator != 1:
                raise InvalidSpecError("Fractional powers of exponential Big-O terms are unsupported.")
            int_exp = int(exp)
            if base.numerator.bit_length() * int_exp > _MAX_EXP_BASE_BITS:
                raise InvalidSpecError(
                    f"Exponential Big-O base {base}^{int_exp} exceeds representation limit."
                )
            eb[k] = base ** int_exp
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
    unique = list(dict.fromkeys(terms))
    kept: list[Term] = []
    for i, t in enumerate(unique):
        if any(i != j and t.le(other) for j, other in enumerate(unique)):
            continue
        kept.append(t)
    if not kept:
        return (Term.constant(),)
    kept.sort(key=lambda t: (t.exp_bases, t.poly_exps, t.log_exps))
    return tuple(kept)


def _mul_simplified(lhs: list[Term], rhs: list[Term]) -> list[Term]:
    return list(_simplify_terms([a.mul(b) for a in lhs for b in rhs]))


def _pow_terms(terms: list[Term], exp: int) -> list[Term]:
    base = list(_simplify_terms(terms))
    acc = [Term.constant()]
    n = exp
    while n > 0:
        if n & 1:
            acc = _mul_simplified(acc, base)
        n >>= 1
        if n > 0:
            base = _mul_simplified(base, base)
    return acc


@dataclass(frozen=True, slots=True)
class BigO:
    """Canonical asymptotic upper-bound class supporting algebraic composition."""

    terms: tuple[Term, ...]
    raw: str = ""

    def __post_init__(self) -> None:
        if not self.terms:
            raise InvalidSpecError("BigO requires at least one Term.")
        for t in self.terms:
            if not isinstance(t, Term):
                raise InvalidSpecError(f"BigO terms must be Term instances, got {type(t).__name__}.")
        object.__setattr__(self, "terms", _simplify_terms(list(self.terms)))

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
        """Return True when ``other`` is provably within ``O(self)`` componentwise.

        Sound sufficient condition: may return False for some multivariate bounds
        such as AM-GM relations (e.g. ``O("n^2 + m^2").dominates(O("n * m"))``).
        """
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
        assert kind is not None
        val = m.group(kind)
        if kind == "BAD":
            raise InvalidSpecError(f"Invalid character {val!r} in Big-O expression {expr!r}.")
        if kind == "SCI":
            raise InvalidSpecError(
                f"Scientific notation literal {val!r} is unsupported in Big-O expression {expr!r}; "
                "write positive constants as '1' or explicit decimals."
            )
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
        return list(_simplify_terms(terms))

    def _parse_product(self) -> list[Term]:
        acc = self._parse_factor()
        while (tok := self._peek()) is not None:
            if tok[0] == "MUL":
                self._consume("MUL")
                rhs = self._parse_factor()
                acc = _mul_simplified(acc, rhs)
            elif tok[0] in ("IDENT", "NUM", "LPAREN"):
                rhs = self._parse_factor()
                acc = _mul_simplified(acc, rhs)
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
        return _parse_fraction_literal(raw, self.src)

    def _try_parse_paren_rational(self) -> Fraction | None:
        """Try parsing a parenthesized rational literal ``(a/b)`` or ``(a)``."""
        saved = self.pos
        try:
            self._consume("LPAREN")
            num = self._parse_number()
            if (nxt := self._peek()) is not None and nxt[0] == "SLASH":
                self._consume("SLASH")
                den = self._parse_number()
                if den == 0:
                    raise InvalidSpecError(f"Division by zero in Big-O base: {self.src!r}.")
                num = num / den
            self._consume("RPAREN")
            return num
        except InvalidSpecError as exc:
            if "Division by zero" in str(exc):
                raise
            self.pos = saved
            return None

    def _parse_var_name(self) -> tuple[str, bool]:
        """Parse a complexity variable name and report whether it was parenthesized."""
        tok = self._peek()
        if tok is not None and tok[0] == "LPAREN":
            self._consume("LPAREN")
            _, name = self._consume("IDENT")
            self._consume("RPAREN")
            return (_validate_var_name(name, self.src), True)
        _, name = self._consume("IDENT")
        return (_validate_var_name(name, self.src), False)

    def _parse_numeric_base_power(self, num: Fraction) -> list[Term]:
        if num <= 0:
            raise InvalidSpecError(
                f"Non-positive constant {num} is not valid in Big-O expression {self.src!r}."
            )
        if (nxt := self._peek()) is not None and nxt[0] == "POW":
            self._consume("POW")
            exp_tok = self._peek()
            if exp_tok is not None and exp_tok[0] in ("NUM", "LPAREN"):
                const_exp = (
                    self._parse_number()
                    if exp_tok[0] == "NUM"
                    else self._try_parse_paren_rational()
                )
                if const_exp is not None:
                    if const_exp < 0 or const_exp > _MAX_EXPONENT:
                        raise InvalidSpecError(
                            f"Constant exponent {const_exp} out of range in Big-O expression {self.src!r}."
                        )
                    return [Term.constant()]
            var, _ = self._parse_var_name()
            if num < 1:
                raise InvalidSpecError(
                    f"Decaying exponential base {num}^{var} is not valid in Big-O expression {self.src!r}; "
                    "bases must be >= 1."
                )
            if num == 1:
                return [Term.constant()]
            return [Term.from_maps(exp_bases={var: num})]
        return [Term.constant()]

    def _parse_factor(self) -> list[Term]:
        tok = self._peek()
        if tok is None:
            raise InvalidSpecError(f"Expected factor in Big-O expression {self.src!r}.")

        kind, val = tok
        if kind == "LPAREN":
            rat = self._try_parse_paren_rational()
            if rat is not None:
                return self._parse_numeric_base_power(rat)
            self._consume("LPAREN")
            inner = self.parse_sum()
            self._consume("RPAREN")
            return self._maybe_power(inner)

        if kind == "NUM":
            num = _parse_fraction_literal(self._consume("NUM")[1], self.src)
            return self._parse_numeric_base_power(num)

        if kind == "IDENT":
            if val == "O" and self.pos + 1 < len(self.tokens) and self.tokens[self.pos + 1][0] == "LPAREN":
                raise InvalidSpecError(
                    f"Pass the inner expression without wrapping in O(...): got {self.src!r}."
                )
            self._consume("IDENT")
            if val in _LOG_OPS:
                has_prefix_exp = False
                exp = Fraction(1)
                if (nxt := self._peek()) is not None and nxt[0] == "POW":
                    self._consume("POW")
                    exp = self._parse_number()
                    if exp <= 0 or exp > _MAX_EXPONENT:
                        raise InvalidSpecError(
                            f"Log exponent must be in (0, {_MAX_EXPONENT}] in {self.src!r}."
                        )
                    has_prefix_exp = True
                var, was_paren = self._parse_var_name()
                base = [Term.from_maps(log_exps={var: exp})]
                if (nxt := self._peek()) is not None and nxt[0] == "POW":
                    if has_prefix_exp:
                        raise InvalidSpecError(
                            f"Ambiguous stacked exponents on log in {self.src!r}; "
                            "write 'log^k n' or '(log n)^k'."
                        )
                    if not was_paren:
                        raise InvalidSpecError(
                            f"Ambiguous unparenthesized power after '{val} {var}' in {self.src!r}; "
                            "write 'log^k n' or '(log n)^k' for polylog, or 'log n' for log(n^k)."
                        )
                    return self._maybe_power(base)
                return base
            if val == "sqrt":
                var, was_paren = self._parse_var_name()
                base = [Term.from_maps(poly_exps={var: Fraction(1, 2)})]
                if (nxt := self._peek()) is not None and nxt[0] == "POW" and not was_paren:
                    raise InvalidSpecError(
                        f"Ambiguous unparenthesized power after 'sqrt {var}' in {self.src!r}; "
                        "write '(sqrt n)^k' or 'n^(k/2)'."
                    )
                return self._maybe_power(base)
            _validate_var_name(val, self.src)
            base = [Term.from_maps(poly_exps={val: Fraction(1)})]
            return self._maybe_power(base)

        raise InvalidSpecError(f"Unexpected token {val!r} in Big-O expression {self.src!r}.")

    def _maybe_power(self, terms: list[Term]) -> list[Term]:
        if (nxt := self._peek()) is not None and nxt[0] == "POW":
            self._consume("POW")
            exp = self._parse_number()
            if exp <= 0:
                raise InvalidSpecError(
                    f"Exponent must be positive in Big-O expression {self.src!r}; write '1' for O(1)."
                )
            if exp > _MAX_EXPONENT:
                raise InvalidSpecError(
                    f"Exponent {exp} exceeds maximum allowed Big-O exponent {_MAX_EXPONENT} "
                    f"in {self.src!r}."
                )
            simplified = list(_simplify_terms(terms))
            if len(simplified) == 1:
                return [simplified[0].power(exp)]
            if exp.denominator != 1:
                raise InvalidSpecError(
                    f"Sum powers must be positive integers in Big-O expression {self.src!r}."
                )
            return _pow_terms(simplified, int(exp))
        return terms
