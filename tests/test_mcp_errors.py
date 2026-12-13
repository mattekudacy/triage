"""Tests for triage.mcp_errors."""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from triage import Agent, FailurePolicy, FailureType, RecoveryAction, Step, mcp_error_metadata
from triage.classifier.rules import RulesClassifier
from triage.taxonomy import FailureContext
from triage.trajectory import Trajectory


class _ErrorData:
    def __init__(self, code: Any) -> None:
        self.code = code


class McpError(Exception):
    """Same name and ``.error.code`` shape as the mcp 1.x exception."""

    def __init__(self, code: Any, message: str = "boom") -> None:
        super().__init__(message)
        self.error = _ErrorData(code)


class MCPError(McpError):
    """mcp 2.x spelling."""


class _Group(Exception):
    """Stand-in for ExceptionGroup, which Python 3.10 lacks."""

    def __init__(self, *exceptions: BaseException) -> None:
        super().__init__("group")
        self.exceptions = exceptions


@pytest.mark.parametrize("cls", [McpError, MCPError])
def test_extracts_code_from_both_sdk_spellings(cls: type[McpError]) -> None:
    assert mcp_error_metadata(cls(-32601)) == {"json_rpc_code": -32601}


def test_subclass_of_mcp_error_is_matched() -> None:
    class UrlElicitationRequiredError(McpError):
        pass

    assert mcp_error_metadata(UrlElicitationRequiredError(-32042)) == {"json_rpc_code": -32042}


def test_returns_new_dict_each_call() -> None:
    exc = McpError(-32700)
    first = mcp_error_metadata(exc)
    first["http_status"] = 500
    assert mcp_error_metadata(exc) == {"json_rpc_code": -32700}


def test_other_exception_with_error_code_is_ignored() -> None:
    class VendorError(Exception):
        error = _ErrorData(-32601)

    assert mcp_error_metadata(VendorError()) == {}


@pytest.mark.parametrize("code", [None, "-32601", -32601.0, True])
def test_non_integer_code_is_ignored(code: Any) -> None:
    assert mcp_error_metadata(McpError(code)) == {}


def test_mcp_error_without_error_attribute() -> None:
    exc = McpError(-32601)
    del exc.error
    assert mcp_error_metadata(exc) == {}


def test_follows_explicit_cause() -> None:
    wrapper = RuntimeError("tool failed")
    wrapper.__cause__ = McpError(-32603)
    assert mcp_error_metadata(wrapper) == {"json_rpc_code": -32603}


def test_ignores_implicit_context() -> None:
    try:
        try:
            raise McpError(-32601)
        except McpError:
            raise KeyError("unrelated bug in the handler")  # noqa: B904
    except KeyError as exc:
        assert mcp_error_metadata(exc) == {}


def test_looks_inside_nested_exception_groups() -> None:
    group = _Group(ValueError("x"), _Group(McpError(-32700)))
    assert mcp_error_metadata(group) == {"json_rpc_code": -32700}


def test_same_code_twice_in_group_is_kept() -> None:
    group = _Group(McpError(-32603), McpError(-32603))
    assert mcp_error_metadata(group) == {"json_rpc_code": -32603}


def test_conflicting_codes_return_nothing() -> None:
    assert mcp_error_metadata(_Group(McpError(-32601), McpError(-32603))) == {}


def test_cyclic_cause_terminates() -> None:
    a, b = RuntimeError("a"), RuntimeError("b")
    a.__cause__, b.__cause__ = b, a
    assert mcp_error_metadata(a) == {}


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        (-32601, FailureType.WRONG_TOOL_CALLED),
        (-32700, FailureType.SCHEMA_MISMATCH),
        (-32603, FailureType.EXTERNAL_FAULT),
        (-32602, FailureType.UNKNOWN),  # ambiguous: extracted but not mapped
    ],
)
def test_extracted_code_drives_rules_classifier(code: int, expected: FailureType) -> None:
    trajectory = Trajectory()
    trajectory.append(
        Step(index=0, action="call", error="boom", metadata=mcp_error_metadata(McpError(code)))
    )
    assert RulesClassifier().classify(trajectory, "task") is expected


# -- against the installed mcp SDK ------------------------------------------

# A minimal stdio MCP server that answers every post-handshake request with the
# JSON-RPC error code given on the command line. Hand-written so that the code on
# the wire does not depend on which server API the installed SDK version has.
_SERVER = textwrap.dedent(
    """
    import json, sys
    code = int(sys.argv[1])
    for line in sys.stdin:
        msg = json.loads(line)
        if "id" not in msg:
            continue
        reply = {"jsonrpc": "2.0", "id": msg["id"]}
        if msg["method"] == "initialize":
            reply["result"] = {
                "protocolVersion": msg["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "stub", "version": "0"},
            }
        else:
            reply["error"] = {"code": code, "message": "server said no"}
        print(json.dumps(reply), flush=True)
    """
)


async def test_end_to_end_with_real_mcp_client(tmp_path: Path) -> None:
    mcp = pytest.importorskip("mcp")
    from mcp.client.stdio import stdio_client

    script = tmp_path / "stub_server.py"
    script.write_text(_SERVER)
    params = mcp.StdioServerParameters(command=sys.executable, args=[str(script), "-32601"])
    seen: list[FailureType] = []

    async def my_agent(task: str, *, record_step: Any, **kwargs: Any) -> None:
        async with stdio_client(params) as (read, write):
            async with mcp.ClientSession(read, write) as session:
                await session.initialize()
                try:
                    await session.call_tool("anything", {})
                except Exception as exc:
                    record_step(
                        Step(
                            index=0,
                            action="call_tool",
                            error=str(exc),
                            metadata=mcp_error_metadata(exc),
                        )
                    )
                    raise

    async def abort(ctx: FailureContext) -> RecoveryAction:
        seen.append(ctx.failure_type)
        return RecoveryAction.ABORT("done")

    agent = Agent(my_agent, policy=FailurePolicy(WRONG_TOOL_CALLED=abort))
    with pytest.raises(Exception, match="done"):
        await agent.run("task")

    assert seen == [FailureType.WRONG_TOOL_CALLED]


async def test_error_escaping_the_sdk_context_managers(tmp_path: Path) -> None:
    """Extraction also works on whatever the transport re-raises, group or not."""
    mcp = pytest.importorskip("mcp")
    from mcp.client.stdio import stdio_client

    script = tmp_path / "stub_server.py"
    script.write_text(_SERVER)
    params = mcp.StdioServerParameters(command=sys.executable, args=[str(script), "-32700"])

    with pytest.raises(BaseException) as info:  # noqa: PT011 - may be a group
        async with stdio_client(params) as (read, write):
            async with mcp.ClientSession(read, write) as session:
                await session.initialize()
                await session.call_tool("anything", {})

    assert mcp_error_metadata(info.value) == {"json_rpc_code": -32700}
