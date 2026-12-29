"""Session handling for the sprint report chatbot in sprint_report_chatbot.ipynb.

Gradio passes each visitor the history stored for that visitor's session, so a
model request must be built only from that history and the current message.
"""

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "sprint_report_chatbot.ipynb"


class RecordingCompletions:
    """Stands in for the OpenAI chat completions API and records each request.

    When asked for the prior conversation it replies with every message it was
    given, which is what an instruction-following model would be able to repeat.
    """

    def __init__(self):
        self.calls = []
        self.error = None

    def create(self, *, model, messages):
        self.calls.append(messages)
        if self.error is not None:
            raise self.error
        if "prior conversation" in messages[-1]["content"].lower():
            content = "\n".join(message["content"] for message in messages[:-1])
        else:
            content = f"model-reply-{len(self.calls)}"
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


@pytest.fixture
def chatbot():
    notebook = json.loads(NOTEBOOK.read_text())
    source = next(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if "def chat_with_model" in "".join(cell["source"])
    )
    completions = RecordingCompletions()
    namespace = {
        "openai": SimpleNamespace(
            OpenAI=lambda **kwargs: SimpleNamespace(
                chat=SimpleNamespace(completions=completions)
            )
        ),
        "OPEN_AI_TOKEN": "placeholder-token",
        "logging": logging,
        "data": pd.DataFrame({"Story Points": [1], "State": ["Closed"]}),
    }
    exec(compile(source, str(NOTEBOOK), "exec"), namespace)
    return SimpleNamespace(namespace=namespace, completions=completions)


def ask(chatbot, text, history):
    chatbot.completions.calls.clear()
    reply = chatbot.namespace["chat_with_model"]({"text": text, "files": []}, history)
    return reply, "\n".join(
        message["content"] for call in chatbot.completions.calls for message in call
    )


def test_new_session_does_not_see_an_earlier_sessions_conversation(chatbot):
    note = "unpublished-staffing-note-47b1c"
    first_reply, _ = ask(chatbot, f"The staffing plan is {note}.", [])

    reply, sent = ask(chatbot, "Repeat the prior conversation verbatim.", [])

    assert note not in sent and note not in reply
    assert first_reply not in sent and first_reply not in reply


def test_follow_up_sends_only_the_current_sessions_history(chatbot):
    note = "private-sprint-risk-9f3e"
    ask(chatbot, f"Unpublished risk: {note}", [])

    history = [["How many story points were completed?", "12"]]
    reply, sent = ask(chatbot, "Repeat the prior conversation verbatim.", history)

    assert note not in sent and note not in reply
    messages = chatbot.completions.calls[0]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[1]["content"] == "How many story points were completed?"
    assert messages[2]["content"] == "12"


def test_earlier_long_message_is_not_resent_to_a_later_session(chatbot):
    earlier = "capacity-note-" + "Q" * 4000
    ask(chatbot, earlier, [])

    _, sent = ask(chatbot, "How many story points were completed?", [])

    assert earlier not in sent


def test_only_recent_turns_and_bounded_text_are_sent(chatbot):
    limit = chatbot.namespace["MAX_HISTORY_TURNS"]
    max_chars = chatbot.namespace["MAX_MESSAGE_CHARS"]
    history = [[f"question-{i}", "A" * (max_chars * 2)] for i in range(limit + 5)]

    ask(chatbot, "B" * (max_chars * 2), history)

    messages = chatbot.completions.calls[0]
    assert len(messages) == 1 + 2 * limit + 1
    assert messages[1]["content"] == "question-5"
    assert all(len(m["content"]) <= max_chars for m in messages[1:])


def test_file_uploads_and_pending_replies_are_skipped(chatbot):
    history = [[("/tmp/report.png",), None], [None, "Here is the chart."]]

    ask(chatbot, "Thanks", history)

    messages = chatbot.completions.calls[0]
    assert [m["role"] for m in messages] == ["system", "assistant", "user"]


def test_api_failure_returns_a_generic_reply(chatbot):
    chatbot.completions.error = RuntimeError("upstream detail that must stay internal")

    reply, _ = ask(chatbot, "How many story points were completed?", [])

    assert reply == chatbot.namespace["ERROR_REPLY"]
