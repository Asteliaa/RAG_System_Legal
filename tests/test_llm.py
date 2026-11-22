import pytest
from pydantic import BaseModel

from compliance_assistant.llm.client import LLMError, complete_json, extract_json, strip_reasoning


class Out(BaseModel):
    route: str


@pytest.mark.parametrize(
    "raw",
    [
        '{"route": "qa"}',
        'Sure! ```json\n{"route": "qa"}\n```',
        '<think>hmm {"route": "x"}</think>{"route": "qa"}',
        'prefix {"route": "qa", "nested": {"a": "}"}} suffix',
    ],
)
def test_extract_json_variants(raw):
    assert extract_json(raw)["route"] == "qa"


def test_strip_reasoning():
    assert strip_reasoning("<think>secret</think> answer") == "answer"


class FlakyLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def complete(self, messages, *, small=False):
        self.seen.append(messages)
        return self.replies.pop(0)

    def stream(self, messages, *, small=False):
        yield self.complete(messages)


def test_complete_json_reasks_with_the_validation_error():
    llm = FlakyLLM(["not json", '{"route": "qa"}'])
    assert complete_json(llm, [{"role": "user", "content": "x"}], Out).route == "qa"
    assert "not valid JSON" in llm.seen[1][-1]["content"]


def test_complete_json_gives_up():
    llm = FlakyLLM(["nope", "still nope"])
    with pytest.raises(LLMError):
        complete_json(llm, [{"role": "user", "content": "x"}], Out)


def test_no_think_is_added_unless_thinking_is_enabled():
    from compliance_assistant.config import Settings
    from compliance_assistant.llm.client import OpenAICompatibleLLM

    llm = OpenAICompatibleLLM(Settings(llm_provider="openai_compatible", llm_thinking=False))
    with_system = llm._messages(
        [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    )
    assert with_system[0]["content"].endswith("/no_think") and with_system[1]["content"] == "U"
    assert llm._messages([{"role": "user", "content": "U"}])[0] == {
        "role": "system",
        "content": "/no_think",
    }
    thinking = OpenAICompatibleLLM(Settings(llm_provider="openai_compatible", llm_thinking=True))
    msgs = [{"role": "user", "content": "U"}]
    assert thinking._messages(msgs) == msgs
