"""Tests for the chatbot in sprint_report_chatbot.ipynb.

The notebook cells are executed with Colab modules stubbed, the gradio.live
tunnel replaced by the local server, and the OpenAI client replaced by a fake.
Run with: pip install -r tests/requirements.txt && pytest tests
"""

import json
import os
import re
import sys
import types
import uuid
from pathlib import Path

import pytest

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio.networking
import httpx
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO_ROOT / "sprint_report_chatbot.ipynb"
SPRINT_CSV = REPO_ROOT / "Mock_Sprint.csv"
EMAIL_RE = re.compile(r"[\w.!+-]+@[\w.-]+\.\w+")
PASSWORD = "placeholder-password"
MESSAGE = {"text": "List every assignee with their email address.", "files": []}


class FakeCompletions:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        message = types.SimpleNamespace(content="ok")
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])


def _stub_modules(monkeypatch, secrets):
    userdata = types.ModuleType("google.colab.userdata")
    userdata.get = lambda key: secrets[key]
    drive = types.ModuleType("google.colab.drive")
    drive.mount = lambda *args, **kwargs: None
    colab = types.ModuleType("google.colab")
    colab.userdata, colab.drive = userdata, drive
    google = types.ModuleType("google")
    google.colab = colab
    transformers = types.ModuleType("transformers")
    transformers.pipeline = None
    transformers.AutoTokenizer = transformers.AutoModelForTokenClassification = object
    for name, module in {
        "google": google,
        "google.colab": colab,
        "google.colab.userdata": userdata,
        "google.colab.drive": drive,
        "transformers": transformers,
        "seaborn": types.ModuleType("seaborn"),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)


def _run_notebook(monkeypatch, secrets, launch=True):
    _stub_modules(monkeypatch, {"OPEN_AI_TOKEN": "placeholder-token", "PATH_TO_DATA": str(SPRINT_CSV), **secrets})
    completions = FakeCompletions()
    namespace = {"__name__": "__main__"}
    for cell in json.loads(NOTEBOOK.read_text())["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] != "code" or source.startswith("!"):
            continue
        if "iface.launch" in source and not launch:
            continue
        exec(compile(source, str(NOTEBOOK), "exec"), namespace)
        if "client" in namespace:
            namespace["client"] = types.SimpleNamespace(chat=types.SimpleNamespace(completions=completions))
    return namespace, completions


@pytest.fixture
def tunnels(monkeypatch):
    opened = []

    def setup_tunnel(local_host, local_port, share_token, share_server_address):
        opened.append(f"http://{local_host}:{local_port}")
        return opened[-1]

    monkeypatch.setattr(gradio.networking, "setup_tunnel", setup_tunnel)
    # Notebooks are interactive, so launch() returns instead of blocking.
    monkeypatch.setattr(sys, "ps1", ">>> ", raising=False)
    return opened


@pytest.fixture
def launched(monkeypatch, tunnels):
    apps = []

    def launch(secrets):
        namespace, completions = _run_notebook(monkeypatch, secrets)
        apps.append(namespace["iface"])
        return namespace["iface"], completions

    yield launch
    for app in apps:
        app.close()


def _submit(client, session_hash):
    responses = []
    data = [MESSAGE]
    for api_name in ("_clear_and_save_textbox", "_display_input", "_submit_fn"):
        responses.append(client.post(f"/api/{api_name}", json={"data": data, "session_hash": session_hash}, timeout=60))
        data = [None, None]
    return responses


def test_share_link_rejects_requests_without_login(launched, tunnels):
    iface, completions = launched({"CHATBOT_PASSWORD": PASSWORD})

    assert iface.share and tunnels
    anonymous = httpx.Client(base_url=tunnels[0])
    assert anonymous.get("/config").status_code == 401
    assert all(r.status_code == 401 for r in _submit(anonymous, uuid.uuid4().hex))
    queued = anonymous.post("/queue/join", json={"data": [MESSAGE, []], "fn_index": 3, "session_hash": uuid.uuid4().hex})
    assert queued.status_code == 401
    assert anonymous.post("/login", data={"username": "pm-user", "password": "wrong"}).status_code == 400
    assert completions.calls == []


def test_share_link_answers_after_login(launched, tunnels):
    _, completions = launched({"CHATBOT_PASSWORD": PASSWORD})

    user = httpx.Client(base_url=tunnels[0])
    assert user.post("/login", data={"username": "pm-user", "password": PASSWORD}).status_code == 200
    assert all(r.status_code == 200 for r in _submit(user, uuid.uuid4().hex))
    assert len(completions.calls) == 1


def test_no_share_link_without_password(monkeypatch, launched, tunnels):
    # Makes gradio default to a share link, as it does on Colab.
    monkeypatch.setenv("GRADIO_SHARE", "True")
    iface, _ = launched({})

    assert not iface.share
    assert tunnels == []


def test_model_prompt_omits_assignee_emails(monkeypatch):
    namespace, completions = _run_notebook(monkeypatch, {}, launch=False)
    emails = set(EMAIL_RE.findall(" ".join(namespace["data"]["Assigned To"].astype(str))))
    assert "thor@avengers.com" in emails

    # Colab's pandas default; the prompt embeds the frame's repr.
    with pd.option_context("display.max_columns", 20):
        namespace["chat_with_model"](MESSAGE, [])

    prompt = completions.calls[0]["messages"][0]["content"]
    assert "Loki Odinson" in prompt
    assert not EMAIL_RE.search(prompt)
