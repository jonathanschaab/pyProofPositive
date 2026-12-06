"""Bundled guarantees stubs for shlex.

Note: ``shlex.quote`` produces POSIX-shell quoting only and is NOT safe for
Windows ``cmd.exe`` command lines.
"""

@pure
@terminates
@no_raise(allowed=(TypeError,))
@sanitizer(sink="shell", arg="s")
@complexity(O("n"))
def quote(s: str) -> str: ...
