"""Bundled guarantees stubs for html.

Note: ``html.escape`` escapes HTML text and quoted attributes (when ``quote=True``);
it does not neutralize JavaScript URLs (``href="javascript:..."``), ``<script>``
bodies, CSS contexts, or unquoted attributes.
"""

@pure
@terminates
@no_raise(allowed=(TypeError,))
@sanitizer(sink="html", arg="s")
@complexity(O("n"))
def escape(s: str, quote: bool = True) -> str: ...

@pure
@terminates
@no_raise(allowed=(TypeError, ValueError))
@complexity(O("n"))
def unescape(s: str) -> str: ...
