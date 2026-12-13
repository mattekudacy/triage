"""
triage.mcp_errors
~~~~~~~~~~~~~~~~~
Copy an MCP error's JSON-RPC code into Step.metadata, so RulesClassifier's
structured-code matching can read it (see triage/classifier/rules.py).

Usage::

    try:
        result = await session.read_resource(uri)
    except Exception as exc:
        record_step(Step(
            index=0,
            action="read_resource",
            error=str(exc),
            metadata=mcp_error_metadata(exc),
        ))
        raise

Only errors sent as JSON-RPC errors carry a code. A *tool* that fails on an
MCP server built with the official Python SDK (including "Unknown tool: x" and
bad arguments) comes back as an ordinary result with its error flag set
(``isError``/``is_error``), with no exception and no code, so there is nothing
here to extract from it.

The exception is matched by class name — ``McpError`` (mcp 1.x) or
``MCPError`` (mcp 2.x) — so this module does not import ``mcp``.
"""

from __future__ import annotations

_MCP_ERROR_NAMES = frozenset({"McpError", "MCPError"})


def mcp_error_metadata(exc: BaseException) -> dict[str, int]:
    """Return ``{"json_rpc_code": code}`` for an MCP error, else ``{}``.

    The MCP error may be ``exc`` itself, its explicit cause
    (``raise ... from mcp_error``), or a member of an exception group, which
    is how errors often leave the SDK's transport context managers. Implicit
    ``__context__`` is not followed: an exception raised while handling an MCP
    error is not necessarily caused by it.

    If errors with *different* codes are found, returns ``{}`` rather than
    picking one.

    The result is a new dict, so it can be passed straight to
    ``Step(metadata=...)`` or merged with other keys.
    """
    codes: set[int] = set()
    seen: set[int] = set()
    pending: list[BaseException] = [exc]
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))

        if any(cls.__name__ in _MCP_ERROR_NAMES for cls in type(current).__mro__):
            code = getattr(getattr(current, "error", None), "code", None)
            if isinstance(code, int) and not isinstance(code, bool):
                codes.add(code)
            continue

        if current.__cause__ is not None:
            pending.append(current.__cause__)
        # Duck-typed: BaseExceptionGroup is not a builtin on Python 3.10.
        members = getattr(current, "exceptions", None)
        if isinstance(members, (tuple, list)):
            pending.extend(m for m in members if isinstance(m, BaseException))

    if len(codes) != 1:
        return {}
    return {"json_rpc_code": codes.pop()}
