"""Bundled guarantees stubs for math."""

@pure
@terminates
@requires(lambda x: x >= 0)
@no_raise(allowed=(ValueError,))
@returns(type=float, ge=0.0)
@complexity(O("1"))
def sqrt(x: float) -> float: ...

@pure
@terminates
@no_raise
@complexity(O("1"))
def floor(x: float) -> int: ...

@pure
@terminates
@no_raise
@complexity(O("1"))
def ceil(x: float) -> int: ...

@pure
@terminates
@no_raise
@returns(type=float, ge=0.0)
@complexity(O("1"))
def fabs(x: float) -> float: ...

@pure
@terminates
@requires(lambda x: x > 0)
@no_raise(allowed=(ValueError,))
@complexity(O("1"))
def log(x: float) -> float: ...

@pure
@terminates
@requires(lambda x: x > 0)
@no_raise(allowed=(ValueError,))
@complexity(O("1"))
def log2(x: float) -> float: ...

@pure
@terminates
@no_raise
@complexity(O("1"))
def isnan(x: float) -> bool: ...

@pure
@terminates
@no_raise
@complexity(O("1"))
def isinf(x: float) -> bool: ...

@pure
@terminates
@no_raise
@complexity(O("1"))
def isfinite(x: float) -> bool: ...

@pure
@terminates
@no_raise
@returns(type=float, ge=-1.0, le=1.0)
@complexity(O("1"))
def sin(x: float) -> float: ...

@pure
@terminates
@no_raise
@returns(type=float, ge=-1.0, le=1.0)
@complexity(O("1"))
def cos(x: float) -> float: ...

@pure
@terminates
@no_raise(allowed=(OverflowError,))
@complexity(O("1"))
def exp(x: float) -> float: ...

@pure
@terminates
@no_raise
@returns(type=int, ge=0)
@complexity(O("log n"))
def gcd(a: int, b: int) -> int: ...

@pure
@terminates
@requires(lambda n: n >= 0)
@no_raise(allowed=(ValueError,))
@returns(type=int, ge=0)
@complexity(O("1"))
def isqrt(n: int) -> int: ...
