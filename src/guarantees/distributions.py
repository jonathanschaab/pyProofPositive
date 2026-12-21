"""Input probability distribution descriptors for @percentile_complexity."""

from __future__ import annotations

import copy
import keyword
import math
import random
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from guarantees.exceptions import InvalidSpecError


def _require_finite_float(name: str, value: int | float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidSpecError(f"{name} must be a real number, got {type(value).__name__}.")
    try:
        result = float(value)
    except OverflowError as exc:
        raise InvalidSpecError(f"{name} overflows float64: {type(value).__name__}.") from exc
    if not math.isfinite(result):
        raise InvalidSpecError(f"{name} must be finite, got {value!r}.")
    return result


def _require_strict_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidSpecError(f"{name} must be an int, got {type(value).__name__}.")
    return value


def _extract_pairs(
    raw: Mapping[Any, Any] | Iterable[tuple[Any, Any]], owner: str
) -> list[tuple[Any, Any]]:
    if isinstance(raw, Mapping):
        return list(raw.items())
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Iterable):
        raise InvalidSpecError(f"{owner} expects a mapping or iterable of (key, value) pairs.")
    items: list[tuple[Any, Any]] = []
    for entry in raw:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise InvalidSpecError(f"{owner} entries must be 2-tuples, got {entry!r}.")
        items.append((entry[0], entry[1]))
    return items


def _strict_key_tag(key: Any) -> tuple[Any, ...]:
    """Tag key by exact type category so ``True``, ``1``, ``1.0``, and ``NaN`` do not collide."""
    if isinstance(key, bool):
        return (bool, key)
    if isinstance(key, float) and math.isnan(key):
        return (float, "nan")
    return (type(key), key)


def _is_immutable_scalar(value: Any) -> bool:
    return isinstance(value, (int, float, bool, str, bytes, type(None)))


def _clone_element(value: Any) -> Any:
    return value if _is_immutable_scalar(value) else copy.deepcopy(value)


class Distribution(ABC):
    """Base interface for immutable input probability distributions."""

    @abstractmethod
    def sample(self, rng: random.Random) -> Any:
        """Draw a single sample using the supplied deterministic RNG."""

    def is_finite_discrete(self) -> bool:
        return False

    def enumerate_pmf(self, max_points: int = 1024) -> list[tuple[Any, float]] | None:
        """Return exact ``(value, probability)`` pairs when finite and within ``max_points``."""
        del max_points
        return None


@dataclass(frozen=True, slots=True)
class DiscreteUniform(Distribution):
    """Uniform distribution over inclusive integer interval ``[low, high]``."""

    low: int
    high: int

    def __post_init__(self) -> None:
        lo = _require_strict_int("low", self.low)
        hi = _require_strict_int("high", self.high)
        if lo > hi:
            raise InvalidSpecError(f"DiscreteUniform requires low <= high, got [{lo}, {hi}].")

    def sample(self, rng: random.Random) -> int:
        return rng.randint(self.low, self.high)

    def is_finite_discrete(self) -> bool:
        return True

    def enumerate_pmf(self, max_points: int = 1024) -> list[tuple[int, float]] | None:
        count = self.high - self.low + 1
        if count > max_points:
            return None
        prob = 1.0 / count
        return [(v, prob) for v in range(self.low, self.high + 1)]


@dataclass(frozen=True, slots=True)
class Uniform(Distribution):
    """Continuous uniform distribution over ``[low, high]``."""

    low: float
    high: float

    def __post_init__(self) -> None:
        lo = _require_finite_float("low", self.low)
        hi = _require_finite_float("high", self.high)
        if lo > hi:
            raise InvalidSpecError(f"Uniform requires low <= high, got [{lo}, {hi}].")
        object.__setattr__(self, "low", lo)
        object.__setattr__(self, "high", hi)

    def sample(self, rng: random.Random) -> float:
        span = self.high - self.low
        if math.isfinite(span):
            return rng.uniform(self.low, self.high)
        u = rng.random()
        return self.low * (1.0 - u) + self.high * u


@dataclass(frozen=True, slots=True)
class Bernoulli(Distribution):
    """Boolean distribution returning ``True`` with probability ``p``."""

    p: float

    def __post_init__(self) -> None:
        prob = _require_finite_float("p", self.p)
        if not (0.0 <= prob <= 1.0):
            raise InvalidSpecError(f"Bernoulli requires 0 <= p <= 1, got {prob!r}.")
        object.__setattr__(self, "p", prob)

    def sample(self, rng: random.Random) -> bool:
        return rng.random() < self.p

    def is_finite_discrete(self) -> bool:
        return True

    def enumerate_pmf(self, max_points: int = 1024) -> list[tuple[bool, float]] | None:
        items: list[tuple[bool, float]] = []
        if self.p > 0.0:
            items.append((True, self.p))
        if self.p < 1.0:
            items.append((False, 1.0 - self.p))
        if len(items) > max_points:
            return None
        return items


@dataclass(frozen=True, slots=True)
class Categorical(Distribution):
    """Finite discrete distribution normalized from strictly positive weights."""

    entries: tuple[tuple[Any, float], ...]

    def __init__(self, entries: Mapping[Any, float] | Iterable[tuple[Any, float]]) -> None:
        raw_items = _extract_pairs(entries, "Categorical")
        if not raw_items:
            raise InvalidSpecError("Categorical distribution requires at least one entry.")
        parsed: list[tuple[Any, float]] = []
        seen_tags: list[tuple[Any, ...]] = []
        seen_hashable: set[tuple[Any, ...]] = set()
        for key, weight in raw_items:
            tag = _strict_key_tag(key)
            try:
                is_dup = tag in seen_hashable
                if not is_dup:
                    seen_hashable.add(tag)
            except TypeError:
                is_dup = any(t == tag for t in seen_tags)
            if is_dup:
                raise InvalidSpecError(f"Duplicate key {key!r} in Categorical distribution.")
            seen_tags.append(tag)
            w = _require_finite_float(f"weight[{key!r}]", weight)
            if w <= 0.0:
                raise InvalidSpecError(f"Categorical weight for {key!r} must be > 0, got {w!r}.")
            parsed.append((key, w))
        w_max = max(w for _, w in parsed)
        scaled = [w / w_max for _, w in parsed]
        total = math.fsum(scaled)
        if not (total > 0.0 and math.isfinite(total)):
            raise InvalidSpecError("Categorical weights could not be normalized cleanly.")
        normalized_items: list[tuple[Any, float]] = []
        for (k, orig_w), sw in zip(parsed, scaled):
            prob = sw / total
            if not (prob > 0.0 and math.isfinite(prob)):
                raise InvalidSpecError(
                    f"Categorical weight {orig_w!r} for key {k!r} underflows to zero "
                    f"when normalized against maximum weight {w_max!r}."
                )
            normalized_items.append((k, prob))
        object.__setattr__(self, "entries", tuple(normalized_items))

    def __replace__(self, /, **changes: Any) -> Categorical:
        unknown = set(changes) - {"entries"}
        if unknown:
            raise TypeError(f"Unexpected keyword argument(s): {', '.join(sorted(unknown))}")
        new_entries = changes.get("entries", self.entries)
        return Categorical(new_entries)

    def __repr__(self) -> str:
        return f"Categorical({self.entries!r})"

    def sample(self, rng: random.Random) -> Any:
        target = rng.random()
        acc = 0.0
        for key, prob in self.entries:
            acc += prob
            if target < acc:
                return key
        return self.entries[-1][0]

    def is_finite_discrete(self) -> bool:
        return True

    def enumerate_pmf(self, max_points: int = 1024) -> list[tuple[Any, float]] | None:
        if len(self.entries) > max_points:
            return None
        return list(self.entries)


@dataclass(frozen=True, slots=True)
class Normal(Distribution):
    """Gaussian distribution with mean ``mean`` and strictly positive ``std``."""

    mean: float
    std: float

    def __post_init__(self) -> None:
        mu = _require_finite_float("mean", self.mean)
        sigma = _require_finite_float("std", self.std)
        if sigma <= 0.0:
            raise InvalidSpecError(f"Normal requires std > 0, got {sigma!r}.")
        object.__setattr__(self, "mean", mu)
        object.__setattr__(self, "std", sigma)

    def sample(self, rng: random.Random) -> float:
        return rng.gauss(self.mean, self.std)


@dataclass(frozen=True, slots=True)
class Geometric(Distribution):
    """Geometric distribution over positive integers ``k >= 1`` with success probability ``p``."""

    p: float

    def __post_init__(self) -> None:
        prob = _require_finite_float("p", self.p)
        if not (0.0 < prob <= 1.0):
            raise InvalidSpecError(f"Geometric requires 0 < p <= 1, got {prob!r}.")
        object.__setattr__(self, "p", prob)

    def sample(self, rng: random.Random) -> int:
        if self.p == 1.0:
            return 1
        u = rng.random()
        while u <= 0.0:
            u = rng.random()
        log_u = math.log(u)
        denom = math.log1p(-self.p)
        if denom == 0.0:
            denom = -self.p
        ratio = log_u / denom
        if math.isfinite(ratio):
            return max(1, math.ceil(ratio))
        exact = Fraction(log_u) / Fraction(denom)
        return max(1, math.ceil(exact))


@dataclass(frozen=True, slots=True)
class ListDist(Distribution):
    """Distribution over Python lists with sampled non-negative int length and i.i.d. elements."""

    element: Distribution
    length: Distribution

    def __post_init__(self) -> None:
        if not isinstance(self.element, Distribution):
            raise InvalidSpecError("ListDist.element must be a Distribution.")
        if not isinstance(self.length, Distribution):
            raise InvalidSpecError("ListDist.length must be a Distribution.")
        if isinstance(self.length, (Uniform, Normal, Bernoulli, JointDist, ListDist)):
            raise InvalidSpecError(
                f"ListDist.length must produce non-negative integers, got {type(self.length).__name__}."
            )
        if isinstance(self.length, DiscreteUniform) and self.length.low < 0:
            raise InvalidSpecError("ListDist.length cannot produce negative lengths.")
        if isinstance(self.length, Categorical):
            for key, _ in self.length.entries:
                if isinstance(key, bool) or not isinstance(key, int) or key < 0:
                    raise InvalidSpecError(
                        f"ListDist.length Categorical key must be a non-negative int, got {key!r}."
                    )

    def sample(self, rng: random.Random) -> list[Any]:
        raw = self.length.sample(rng)
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
            raise InvalidSpecError(f"ListDist sampled invalid length {raw!r}; expected non-negative int.")
        return [self.element.sample(rng) for _ in range(raw)]

    def is_finite_discrete(self) -> bool:
        return self.element.is_finite_discrete() and self.length.is_finite_discrete()

    def enumerate_pmf(self, max_points: int = 1024) -> list[tuple[list[Any], float]] | None:
        len_pmf = self.length.enumerate_pmf(max_points=max_points)
        elem_pmf = self.element.enumerate_pmf(max_points=max_points)
        if len_pmf is None or elem_pmf is None:
            return None
        out: list[tuple[list[Any], float]] = []
        k = len(elem_pmf)
        for length_val, p_len in len_pmf:
            if isinstance(length_val, bool) or not isinstance(length_val, int) or length_val < 0:
                return None
            if length_val == 0:
                if len(out) + 1 > max_points:
                    return None
                out.append(([], p_len))
                continue
            if k == 0:
                continue
            if k > 1 and length_val > 30:
                return None
            count = k ** length_val
            if len(out) + count > max_points:
                return None
            if k == 1:
                # Singleton element support: one outcome per length, built directly
                # (avoids copying every prefix on each of `length_val` iterations).
                ev, pe = elem_pmf[0]
                out.append(([_clone_element(ev) for _ in range(length_val)], p_len * pe**length_val))
                continue
            acc: list[tuple[list[Any], float]] = [([], p_len)]
            for _ in range(length_val):
                nxt: list[tuple[list[Any], float]] = []
                for prefix, pp in acc:
                    for ev, pe in elem_pmf:
                        nxt.append(
                            ([*(_clone_element(item) for item in prefix), _clone_element(ev)], pp * pe)
                        )
                acc = nxt
            out.extend(acc)
        return out


@dataclass(frozen=True, slots=True)
class JointDist(Distribution):
    """Independent joint distribution mapping parameter names to distributions."""

    params: tuple[tuple[str, Distribution], ...]

    def __init__(self, params: Mapping[str, Distribution] | Iterable[tuple[str, Distribution]]) -> None:
        raw = _extract_pairs(params, "JointDist")
        if not raw:
            raise InvalidSpecError("JointDist requires at least one parameter distribution.")
        validated: list[tuple[str, Distribution]] = []
        seen: set[str] = set()
        for name, dist in raw:
            if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name):
                raise InvalidSpecError(f"Invalid parameter name {name!r} in JointDist.")
            if name in seen:
                raise InvalidSpecError(f"Duplicate parameter {name!r} in JointDist.")
            if not isinstance(dist, Distribution):
                raise InvalidSpecError(f"Distribution for {name!r} must be a Distribution instance.")
            seen.add(name)
            validated.append((name, dist))
        object.__setattr__(self, "params", tuple(validated))

    def as_dict(self) -> dict[str, Distribution]:
        return dict(self.params)

    def sample(self, rng: random.Random) -> dict[str, Any]:
        return {name: dist.sample(rng) for name, dist in self.params}

    def is_finite_discrete(self) -> bool:
        return all(dist.is_finite_discrete() for _, dist in self.params)

    def enumerate_pmf(self, max_points: int = 1024) -> list[tuple[dict[str, Any], float]] | None:
        acc: list[tuple[dict[str, Any], float]] = [({}, 1.0)]
        for name, dist in self.params:
            pmf = dist.enumerate_pmf(max_points=max_points)
            if pmf is None:
                return None
            if len(acc) * len(pmf) > max_points:
                return None
            nxt: list[tuple[dict[str, Any], float]] = []
            for base_map, base_p in acc:
                for val, p in pmf:
                    merged = {k: _clone_element(v) for k, v in base_map.items()}
                    merged[name] = _clone_element(val)
                    nxt.append((merged, base_p * p))
            acc = nxt
        return acc
