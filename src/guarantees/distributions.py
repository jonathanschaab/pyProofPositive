"""Input probability distribution descriptors for @percentile_complexity."""

from __future__ import annotations

import math
import random
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from guarantees.exceptions import InvalidSpecError


def _require_finite_float(name: str, value: int | float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidSpecError(f"{name} must be a real number, got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result):
        raise InvalidSpecError(f"{name} must be finite, got {value!r}.")
    return result


def _require_strict_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidSpecError(f"{name} must be an int, got {type(value).__name__}.")
    return value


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


@dataclass(frozen=True)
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


@dataclass(frozen=True)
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
        return rng.uniform(self.low, self.high)


@dataclass(frozen=True)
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
        if max_points < 2:
            return None
        items: list[tuple[bool, float]] = []
        if self.p > 0.0:
            items.append((True, self.p))
        if self.p < 1.0:
            items.append((False, 1.0 - self.p))
        return items


@dataclass(frozen=True)
class Categorical(Distribution):
    """Finite discrete distribution normalized from positive weights."""

    entries: tuple[tuple[Any, float], ...]

    def __init__(self, weights: Mapping[Any, float] | tuple[tuple[Any, float], ...]) -> None:
        raw_items = list(weights.items()) if isinstance(weights, Mapping) else list(weights)
        if not raw_items:
            raise InvalidSpecError("Categorical distribution requires at least one entry.")
        parsed: list[tuple[Any, float]] = []
        total = 0.0
        for key, weight in raw_items:
            w = _require_finite_float(f"weight[{key!r}]", weight)
            if w <= 0.0:
                raise InvalidSpecError(f"Categorical weight for {key!r} must be > 0, got {w!r}.")
            parsed.append((key, w))
            total += w
        normalized = tuple((k, w / total) for k, w in parsed)
        object.__setattr__(self, "entries", normalized)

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


@dataclass(frozen=True)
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


@dataclass(frozen=True)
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
        return max(1, math.ceil(math.log(u) / math.log(1.0 - self.p)))


@dataclass(frozen=True)
class ListDist(Distribution):
    """Distribution over Python lists with sampled length and i.i.d. elements."""

    element: Distribution
    length: Distribution

    def __post_init__(self) -> None:
        if not isinstance(self.element, Distribution):
            raise InvalidSpecError("ListDist.element must be a Distribution.")
        if not isinstance(self.length, Distribution):
            raise InvalidSpecError("ListDist.length must be a Distribution.")
        if isinstance(self.length, DiscreteUniform) and self.length.low < 0:
            raise InvalidSpecError("ListDist.length cannot produce negative lengths.")

    def sample(self, rng: random.Random) -> list[Any]:
        n = int(self.length.sample(rng))
        if n < 0:
            raise InvalidSpecError(f"ListDist sampled negative length {n}.")
        return [self.element.sample(rng) for _ in range(n)]


@dataclass(frozen=True)
class JointDist(Distribution):
    """Independent joint distribution mapping parameter names to distributions."""

    params: tuple[tuple[str, Distribution], ...]

    def __init__(self, params: Mapping[str, Distribution] | tuple[tuple[str, Distribution], ...]) -> None:
        raw = list(params.items()) if isinstance(params, Mapping) else list(params)
        if not raw:
            raise InvalidSpecError("JointDist requires at least one parameter distribution.")
        validated: list[tuple[str, Distribution]] = []
        seen: set[str] = set()
        for name, dist in raw:
            if not isinstance(name, str) or not name.isidentifier():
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
                    merged = dict(base_map)
                    merged[name] = val
                    nxt.append((merged, base_p * p))
            acc = nxt
        return acc
