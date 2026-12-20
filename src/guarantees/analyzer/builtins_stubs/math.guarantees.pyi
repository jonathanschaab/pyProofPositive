"""Bundled guarantees stubs for math."""

@pure
@non_blocking
@terminates
@requires(lambda x: x >= 0)
@no_raise(allowed=(ValueError, OverflowError, TypeError))
@returns(type=float, ge=0.0)
@complexity(O("1"))
def sqrt(x: float, /) -> float: ...

@pure
@non_blocking
@terminates
@no_raise(allowed=(ValueError, OverflowError, TypeError))
@complexity(O("1"))
def floor(x: float, /) -> int: ...

@pure
@non_blocking
@terminates
@no_raise(allowed=(ValueError, OverflowError, TypeError))
@complexity(O("1"))
def ceil(x: float, /) -> int: ...

@pure
@non_blocking
@terminates
@no_raise(allowed=(OverflowError, TypeError))
@complexity(O("1"))
def fabs(x: float, /) -> float: ...

@pure
@non_blocking
@terminates
@requires(lambda x: x > 0)
@no_raise(allowed=(ValueError, ZeroDivisionError, OverflowError, TypeError))
@complexity(O("1"))
def log(x: float, base: float = 2.718281828459045, /) -> float: ...

@pure
@non_blocking
@terminates
@requires(lambda x: x > 0)
@no_raise(allowed=(ValueError, OverflowError, TypeError))
@complexity(O("1"))
def log2(x: float, /) -> float: ...

@pure
@non_blocking
@terminates
@no_raise(allowed=(OverflowError, TypeError))
@complexity(O("1"))
def isnan(x: float, /) -> bool: ...

@pure
@non_blocking
@terminates
@no_raise(allowed=(OverflowError, TypeError))
@complexity(O("1"))
def isinf(x: float, /) -> bool: ...

@pure
@non_blocking
@terminates
@no_raise(allowed=(OverflowError, TypeError))
@complexity(O("1"))
def isfinite(x: float, /) -> bool: ...

@pure
@non_blocking
@terminates
@no_raise(allowed=(ValueError, OverflowError, TypeError))
@complexity(O("1"))
def sin(x: float, /) -> float: ...

@pure
@non_blocking
@terminates
@no_raise(allowed=(ValueError, OverflowError, TypeError))
@complexity(O("1"))
def cos(x: float, /) -> float: ...

@pure
@non_blocking
@terminates
@no_raise(allowed=(OverflowError, TypeError))
@complexity(O("1"))
def exp(x: float, /) -> float: ...

@pure
@terminates
@no_raise(allowed=(TypeError,))
@returns(type=int, ge=0)
@complexity(O("log n"))
def gcd(a: int = 0, b: int = 0, /) -> int: ...

@pure
@terminates
@requires(lambda n: n >= 0)
@no_raise(allowed=(ValueError, TypeError))
@returns(type=int, ge=0)
def isqrt(n: int, /) -> int: ...
