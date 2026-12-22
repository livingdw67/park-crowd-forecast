"""The real providers' tool loops against stub clients: no network."""

import json
from types import SimpleNamespace as NS

import pytest

from park_agent.providers.anthropic_provider import AnthropicProvider
from park_agent.providers.openai_compatible import OpenAICompatibleProvider
from park_agent.types import FINAL_ROUND, Tool, Usage

pytestmark = pytest.mark.anyio
TOOLS = [Tool("look", "Look something up", {"type": "object", "properties": {}})]


@pytest.fixture
def anyio_backend():
    return "asyncio"


async def found(name, args):
    return json.dumps({"found": 7}), False


class Chat:
    """Chat Completions that calls a tool whenever it is offered one and may use it."""

    def __init__(self):
        self.requests = []

    async def create(self, **params):
        self.requests.append(params)
        if params.get("tools") and params.get("tool_choice") != "none":
            call = NS(id=f"c{len(self.requests)}", function=NS(name="look", arguments="{}"))
            message = NS(content=None, tool_calls=[call],
                         model_dump=lambda **_: {"role": "assistant", "tool_calls": [{"id": call.id}]})
        else:
            message = NS(content="crowd 7", tool_calls=None)
        return NS(choices=[NS(finish_reason="stop", message=message)], usage=NS(prompt_tokens=10, completion_tokens=2))


class Messages:
    """The Anthropic messages API, with the same habit."""

    def __init__(self):
        self.requests = []

    async def create(self, **params):
        self.requests.append(params)
        if params.get("tool_choice") == {"type": "none"}:
            content = [NS(type="text", text="crowd 7")]
        else:
            content = [NS(type="tool_use", id=f"t{len(self.requests)}", name="look", input={})]
        return NS(stop_reason="end_turn", content=content, usage=NS(input_tokens=10, output_tokens=2))


@pytest.mark.parametrize("hosted", [True, False])
async def test_openai_loop_answers_from_what_it_found_when_rounds_run_out(hosted):
    chat = Chat()
    provider = OpenAICompatibleProvider("p", NS(chat=NS(completions=chat)), hosted=hosted)
    out = await provider.run_tools("m", "sys", "How busy?", TOOLS, found, 2, "none", Usage())
    assert (out.text, out.rounds, len(out.calls)) == ("crowd 7", 3, 2)
    last = chat.requests[-1]
    assert last["messages"][-1] == {"role": "user", "content": FINAL_ROUND}
    # OpenAI keeps the tools but may not call them; a local server that may ignore tool_choice gets none
    assert (last.get("tool_choice"), "tools" in last) == (("none", True) if hosted else (None, False))


async def test_anthropic_loop_answers_from_what_it_found_when_rounds_run_out():
    api = Messages()
    out = await AnthropicProvider(client=NS(messages=api)).run_tools("claude-haiku-5-5", "sys", "How busy?", TOOLS,
                                                                     found, 2, "low", Usage())
    assert (out.text, out.rounds, len(out.calls)) == ("crowd 7", 3, 2)
    assert api.requests[-1]["messages"][-1]["content"][-1] == {"type": "text", "text": FINAL_ROUND}
