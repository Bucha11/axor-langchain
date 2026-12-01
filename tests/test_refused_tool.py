"""A call the governor refused is the tool's answer to the model, not an error
that ends the run: `agent.invoke` used to raise ToolDenied out of the agent."""
from __future__ import annotations

import asyncio

from langchain_core.messages import ToolMessage

from axor_langchain.middleware import AxorMiddleware
from axor_wrap.errors import ToolDenied


class FakeToolCallRequest:  # the ToolCallRequest stand-in test_tool_cache.py uses
    def __init__(self, tool_call: dict, state: dict | None = None) -> None:
        self.tool_call = tool_call
        self.state = state if state is not None else {}


def _drive_tool(axor, request, handler):  # noqa: ANN001, ANN202
    axor._ensure_engines()
    return axor.wrap_tool_call(request, handler)


def _refused(req):  # noqa: ANN001, ANN202 - a wrapped tool the kernel refused
    raise ToolDenied("fetch_page reads a URL taken from a web page", "taint")


def _req() -> FakeToolCallRequest:
    return FakeToolCallRequest(tool_call={"name": "fetch_page", "args": {"url": "https://x.test"}, "id": "tc1"},
                               state={"messages": [], "tool_result_cache": {}})


def test_a_refused_call_answers_the_model_and_is_not_retried() -> None:
    calls = []

    def handler(req):  # noqa: ANN001, ANN202
        calls.append(req)
        return _refused(req)

    out = _drive_tool(AxorMiddleware(tool_max_retries=2), _req(), handler)
    assert isinstance(out, ToolMessage)
    assert out.content == "axor: refused — fetch_page reads a URL taken from a web page"
    assert len(calls) == 1


def test_the_async_path_answers_the_same() -> None:
    axor = AxorMiddleware(tool_max_retries=2)

    async def handler(req):  # noqa: ANN001, ANN202
        return _refused(req)

    out = asyncio.run(axor._aexecute_tool_governed("fetch_page", _req(), handler))
    assert str(out) == "axor: refused — fetch_page reads a URL taken from a web page"
