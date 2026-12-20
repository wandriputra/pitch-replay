import json
import math
import os
import stat
import threading

import pytest

pytest.importorskip("anthropic")

from pitch_replay.app import ai  # noqa: E402
from pitch_replay.synthetic import synthetic_clip  # noqa: E402


@pytest.fixture(autouse=True)
def config_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("PITCH_REPLAY_CONFIG_DIR", str(tmp_path / "config"))
    return tmp_path / "config"


# Key storage ---------------------------------------------------------------


def test_key_is_saved_in_the_app_folder_readable_only_by_the_user(config_dir):
    keys = ai.KeyStore()
    assert keys.get() is None and keys.masked() == "belum ada"
    keys.set("  sk-ant-api03-abcdefghijklmnop1234  ")
    path = config_dir / "credentials.json"
    assert keys.get() == "sk-ant-api03-abcdefghijklmnop1234"
    assert keys.masked() == "sk-ant-…1234"
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(config_dir).st_mode) == 0o700
    assert (
        "sk-ant" not in (config_dir / "settings.json").read_text()
        if (config_dir / "settings.json").exists()
        else True
    )
    keys.delete()
    assert keys.get() is None and not path.exists()


def test_default_app_folder_on_macos(monkeypatch, tmp_path):
    monkeypatch.delenv("PITCH_REPLAY_CONFIG_DIR")
    monkeypatch.setattr(ai.sys, "platform", "darwin")
    monkeypatch.setenv("HOME", str(tmp_path))
    assert ai.app_dir() == tmp_path / "Library" / "Application Support" / "pitch-replay"


def test_empty_key_is_rejected():
    with pytest.raises(ValueError):
        ai.KeyStore().set("   ")


# Settings ------------------------------------------------------------------


def test_settings_round_trip_and_default_model(config_dir):
    s = ai.Settings.load()
    assert s.model == "claude-opus-5-5"
    s.model = "claude-haiku-5-5"
    s.save()
    assert ai.Settings.load().model == "claude-haiku-5-5"
    assert "sk-" not in (config_dir / "settings.json").read_text()


def test_unknown_model_in_settings_falls_back_to_default(config_dir):
    config_dir.mkdir(parents=True)
    (config_dir / "settings.json").write_text(json.dumps({"model": "gpt-4"}))
    assert ai.Settings.load().model == "claude-opus-5-5"


# Context sent to the model ---------------------------------------------------


def test_player_rows_and_context_for_selected_players():
    clip = synthetic_clip(4.0)
    rows = ai.player_rows(clip)
    assert rows and {"track", "role", "distance_m", "top_speed_kmh"} <= set(rows[0])
    chosen = [rows[0]["track"], rows[1]["track"]]
    context = ai.build_context(clip, chosen, title="demo")
    text = json.dumps(context, allow_nan=False)  # strict JSON: no NaN anywhere
    assert [p["track"] for p in context["players"]] == chosen
    assert "teams" in context and "home" in context["teams"]
    assert context["clip"]["title"] == "demo"
    assert "video" not in text.lower() or "source_video" not in text
    for player in context["players"]:
        assert set(player["time_in_third_pct"]) == {
            "defensive",
            "middle",
            "attacking",
        } or (player["time_in_third_pct"] is None)


def test_context_has_no_nan_values():
    clip = synthetic_clip(1.0)
    context = ai.build_context(clip, [], title="x")

    def walk(v):
        if isinstance(v, float):
            assert math.isfinite(v)
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)

    walk(context)


# Chat session ----------------------------------------------------------------


class FakeStream:
    def __init__(self, parts, stop_reason="end_turn"):
        self.parts, self.stop_reason = parts, stop_reason

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    @property
    def text_stream(self):
        yield from self.parts

    def get_final_message(self):
        class M:
            pass

        m = M()
        m.stop_reason = self.stop_reason
        m.content = []
        return m


class FakeClient:
    def __init__(self, stream=None, error=None):
        self.calls, self._stream, self._error = [], stream, error

        class Messages:
            def stream(_, **kw):
                self.calls.append(kw)
                if self._error:
                    raise self._error
                return self._stream

        class Beta:
            messages = Messages()

        self.beta = Beta()


def _run(session, text):
    done = threading.Event()
    deltas, result = [], {}
    session.send(
        text,
        on_delta=deltas.append,
        on_done=lambda reply, error: (
            result.update(reply=reply, error=error),
            done.set(),
        ),
    )
    assert done.wait(5)
    return deltas, result


def test_chat_streams_reply_and_keeps_history():
    client = FakeClient(FakeStream(["Tim ", "kandang ", "menekan."]))
    session = ai.ChatSession(client=client, model="claude-opus-5-5")
    session.attach_data({"teams": {"home": {"distance_m": 100}}}, label="2 pemain")
    deltas, result = _run(session, "Bagaimana pressing tim kandang?")
    assert "".join(deltas) == "Tim kandang menekan."
    assert result == {"reply": "Tim kandang menekan.", "error": None}
    call = client.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert (
        call["fallbacks"] == "default"
        and "server-side-fallback-2026-07-01" in call["betas"]
    )
    assert call["cache_control"] == {"type": "ephemeral"}
    assert "analis" in call["system"].lower()
    roles = [m["role"] for m in call["messages"]]
    assert roles == ["user", "user"]
    assert '"distance_m": 100' in call["messages"][0]["content"]
    assert [m["role"] for m in session.messages][-1] == "assistant"


def test_haiku_requests_have_no_server_side_fallback():
    client = FakeClient(FakeStream(["ok"]))
    session = ai.ChatSession(client=client, model="claude-haiku-5-5")
    _run(session, "halo")
    assert "fallbacks" not in client.calls[0] and "betas" not in client.calls[0]


def test_refusal_is_reported_and_not_added_to_history():
    client = FakeClient(FakeStream([], stop_reason="refusal"))
    session = ai.ChatSession(client=client, model="claude-opus-5-5")
    _, result = _run(session, "??")
    assert result["reply"] is None and "menolak" in result["error"]
    assert session.messages == []


def test_api_errors_become_readable_messages():
    import anthropic
    import httpx2

    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx2.Response(401, request=request)
    error = anthropic.AuthenticationError("bad key", response=response, body=None)
    session = ai.ChatSession(client=FakeClient(error=error), model="claude-opus-5-5")
    _, result = _run(session, "halo")
    assert "API key" in result["error"]
    assert session.messages == []  # a failed turn is not kept


def test_missing_key_gives_setup_hint(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ai.MissingKey):
        ai.make_client(None, allow_environment=False)


# Custom providers ----------------------------------------------------------------


def test_keys_are_kept_per_provider(config_dir):
    ai.KeyStore("anthropic").set("sk-ant-aaaaaaaaaaaa1111")
    ai.KeyStore("openai").set("sk-or-bbbbbbbbbbbb2222")
    assert ai.KeyStore("anthropic").get().endswith("1111")
    assert ai.KeyStore("openai").get().endswith("2222")
    ai.KeyStore("openai").delete()
    assert ai.KeyStore("openai").get() is None
    assert ai.KeyStore("anthropic").get().endswith("1111")


def test_settings_keep_provider_base_urls_and_models(config_dir):
    s = ai.Settings.load()
    assert s.provider == "anthropic" and s.active_model() == "claude-opus-5-5"
    s.provider, s.openai_base_url, s.openai_model = (
        "openai",
        "http://localhost:11434/v1",
        "llama3.1",
    )
    s.anthropic_base_url, s.model = (
        "https://gateway.example/anthropic",
        "claude-custom-name",
    )
    s.save()
    loaded = ai.Settings.load()
    assert loaded.provider == "openai" and loaded.active_model() == "llama3.1"
    assert loaded.base_url() == "http://localhost:11434/v1"
    assert loaded.model == "claude-custom-name"  # custom names allowed behind a gateway


def test_anthropic_client_uses_custom_base_url():
    client = ai.make_client("sk-ant-x", base_url="https://gateway.example/anthropic")
    assert str(client.base_url).startswith("https://gateway.example/anthropic")


def test_openai_compatible_client_needs_a_base_url_but_not_a_key():
    with pytest.raises(ai.MissingKey, match="Base URL"):
        ai.make_client(None, provider="openai", base_url="")
    client = ai.make_client(
        None, provider="openai", base_url="http://localhost:11434/v1"
    )
    assert str(client.base_url).startswith("http://localhost:11434/v1")


def test_gateway_requests_have_no_server_side_fallback():
    client = FakeClient(FakeStream(["ok"]))
    session = ai.ChatSession(client=client, model="claude-opus-5-5", fallback=False)
    _run(session, "halo")
    assert "fallbacks" not in client.calls[0] and "betas" not in client.calls[0]


class Chunk:
    def __init__(self, content=None, finish=None):
        class Delta:
            pass

        delta = Delta()
        delta.content = content

        class Choice:
            pass

        choice = Choice()
        choice.delta, choice.finish_reason = delta, finish
        self.choices = [choice]


class FakeOpenAI:
    def __init__(self, chunks):
        self.calls = []
        outer = self

        class Completions:
            def create(_, **kw):
                outer.calls.append(kw)
                return iter(chunks)

        class Chat:
            completions = Completions()

        self.chat = Chat()


def test_openai_compatible_chat_streams_and_sends_system_prompt():
    client = FakeOpenAI([Chunk("Tim "), Chunk("tamu."), Chunk(None, "stop")])
    session = ai.ChatSession(client=client, model="llama3.1", provider="openai")
    session.attach_data({"teams": {}}, label="tim")
    deltas, result = _run(session, "Ringkas")
    assert result == {"reply": "Tim tamu.", "error": None}
    call = client.calls[0]
    assert call["model"] == "llama3.1" and call["stream"] is True
    assert call["messages"][0] == {"role": "system", "content": ai.SYSTEM_PROMPT}
    assert [m["role"] for m in call["messages"]] == ["system", "user", "user"]
    assert session.messages[-1] == {"role": "assistant", "content": "Tim tamu."}


def test_openai_compatible_content_filter_is_a_refusal():
    client = FakeOpenAI([Chunk(None, "content_filter")])
    session = ai.ChatSession(client=client, model="m", provider="openai")
    _, result = _run(session, "??")
    assert result["reply"] is None and "menolak" in result["error"]
