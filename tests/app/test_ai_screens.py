import time

import pytest

pygame = pytest.importorskip("pygame")
pytest.importorskip("anthropic")

from pitch_replay.app import ai  # noqa: E402
from pitch_replay.app.home import App  # noqa: E402
from pitch_replay.app.ui import TextInput  # noqa: E402
from pitch_replay.synthetic import synthetic_clip  # noqa: E402
from pitch_replay.tracking import save_clip  # noqa: E402


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    monkeypatch.setenv("PITCH_REPLAY_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    yield
    pygame.quit()


class FakeQueue:
    busy_key = stage = None

    def submit(self, job):
        pass

    def pending_keys(self):
        return []

    def close(self):
        pass


class FakeStream:
    def __init__(self, parts):
        self.parts = parts

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    @property
    def text_stream(self):
        yield from self.parts

    def get_final_message(self):
        class M:
            stop_reason = "end_turn"
            content = [{"type": "text", "text": "".join(self.parts)}]

        return M()


class FakeClient:
    def __init__(self):
        self.calls = []
        outer = self

        class Messages:
            def stream(_, **kw):
                outer.calls.append(kw)
                return FakeStream(["Analisis ", "selesai."])

        class Beta:
            messages = Messages()

        class Models:
            def retrieve(_, model):
                class Info:
                    display_name = ai.MODELS[model]

                return Info()

        self.beta, self.models = Beta(), Models()


def make_app(tmp_path, client=None):
    keys_seen = []

    def factory(settings):
        key = ai.KeyStore(settings.provider).get()
        keys_seen.append((settings.provider, key))
        if settings.provider == "anthropic" and not key:
            raise ai.MissingKey(
                "Belum ada API key. Simpan key Anthropic di Pengaturan AI."
            )
        return client or FakeClient()

    app = App(tmp_path, queue=FakeQueue(), ai_client_factory=factory)
    app.open_window()
    app.keys_seen = keys_seen
    return app


def click(app, label):
    app.draw(app.surface)
    button = next(b for b in app.buttons if b.label == label and b.enabled)
    x, y, w, h = button.rect
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(x + 1, y + 1)))


def labels(app):
    app.draw(app.surface)
    return [b.label for b in app.buttons if b.enabled]


def type_text(app, text):
    app.handle(pygame.event.Event(pygame.TEXTINPUT, text=text))


def wait(cond, timeout=20):
    deadline = time.time() + timeout
    while not cond() and time.time() < deadline:
        time.sleep(0.05)
    assert cond()


# Text input --------------------------------------------------------------------


def test_text_input_typing_backspace_paste_and_submit():
    box = TextInput(placeholder="Tanya")
    box.handle(pygame.event.Event(pygame.TEXTINPUT, text="halo"))
    box.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_BACKSPACE, mod=0))
    assert box.text == "hal"
    box.handle(
        pygame.event.Event(pygame.KEYDOWN, key=pygame.K_v, mod=pygame.KMOD_META),
        paste=lambda: " dari clipboard\n",
    )
    assert box.text == "hal dari clipboard"
    assert (
        box.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0))
        == "submit"
    )


def test_masked_input_never_draws_the_secret():
    pygame.init()
    box = TextInput(masked=True)
    box.text = "sk-ant-secret"
    assert box.display_text() == "•" * len("sk-ant-secret")


# Settings ------------------------------------------------------------------------


def test_settings_save_key_test_connection_and_choose_model(tmp_path):
    app = make_app(tmp_path)
    click(app, "nav:AI")
    assert app.screen_name == "ai_settings"
    type_text(app, "sk-ant-api03-abcdefghijkl9876")
    click(app, "Simpan")
    assert ai.KeyStore().get() == "sk-ant-api03-abcdefghijkl9876"
    assert app.ai_inputs["key"].text == ""  # the field is cleared after saving
    click(app, "Tes koneksi")
    wait(lambda: app.ai_status and "Terhubung" in app.ai_status[0])
    click(app, "Claude Sonnet 5.5")
    assert ai.Settings.load().model == "claude-sonnet-5-5"


def test_delete_key_asks_first(tmp_path):
    ai.KeyStore().set("sk-ant-x-12345678901")
    app = make_app(tmp_path)
    click(app, "nav:AI")
    click(app, "Hapus key")
    assert app.screen_name == "message" and ai.KeyStore().get()
    click(app, "Hapus")
    assert ai.KeyStore().get() is None and app.screen_name == "ai_settings"


# Analysis chat ---------------------------------------------------------------------


def _open_analysis(tmp_path, client=None):
    save_clip(synthetic_clip(3.0), tmp_path / "build" / "demo")
    app = make_app(tmp_path, client)
    app.show_stats("demo", tmp_path / "build" / "demo")
    click(app, "Analisis AI")
    assert app.screen_name == "analysis"
    wait(lambda: isinstance(app.analysis["rows"], list))
    return app


def test_select_players_send_data_and_chat(tmp_path):
    ai.KeyStore().set("sk-ant-api03-abcdefghijkl9876")
    client = FakeClient()
    app = _open_analysis(tmp_path, client)
    rows = app.analysis["rows"]
    click(app, "Semua kandang")
    home_tracks = {r["track"] for r in rows if r["role"] == "home"}
    assert app.analysis["selected"] == home_tracks
    click(app, f"Kirim data ({len(home_tracks)} pemain)")
    wait(lambda: any(t["role"] == "data" for t in app.analysis["session"].transcript))
    type_text(app, "Siapa yang paling banyak berlari?")
    app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0))
    session = app.analysis["session"]
    wait(lambda: not session.busy and len(client.calls) == 1)
    assert session.transcript[-1] == {"role": "assistant", "text": "Analisis selesai."}
    sent = client.calls[0]["messages"]
    assert sent[0]["content"].startswith("Data analisis") and sent[-1]["content"] == (
        "Siapa yang paling banyak berlari?"
    )
    assert app.keys_seen == [("anthropic", "sk-ant-api03-abcdefghijkl9876")]
    app.draw(app.surface)  # transcript renders


def test_chat_without_key_explains_how_to_set_it_up(tmp_path):
    app = _open_analysis(tmp_path)
    type_text(app, "halo")
    app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0))
    assert "Pengaturan AI" in app.analysis["notice"]
    assert "Pengaturan AI" in labels(app)


def test_combined_live_stats_cannot_open_player_analysis(tmp_path):
    app = make_app(tmp_path)
    from pitch_replay.app.aggregate import combine

    app.show_stats("Gabungan", data=combine([]))
    app.draw(app.surface)
    assert not any(b.label == "Analisis AI" and b.enabled for b in app.buttons)


def test_openai_compatible_provider_settings(tmp_path):
    app = make_app(tmp_path)
    click(app, "nav:AI")
    click(app, "OpenAI-compatible")
    assert ai.Settings.load().provider == "openai"
    click(app, "field:base_url")
    type_text(app, "http://localhost:11434/v1")
    app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_TAB, mod=0))
    assert app.ai_focus == "model"
    type_text(app, "llama3.1")
    click(app, "Simpan")
    s = ai.Settings.load()
    assert (s.openai_base_url, s.openai_model) == (
        "http://localhost:11434/v1",
        "llama3.1",
    )
    assert ai.KeyStore("openai").get() is None  # a local server needs no key
    click(app, "Anthropic")
    assert app.ai_inputs["base_url"].text == ""  # each provider keeps its own fields


def test_anthropic_gateway_base_url_and_custom_model(tmp_path):
    app = make_app(tmp_path)
    click(app, "nav:AI")
    click(app, "field:base_url")
    type_text(app, "https://gateway.example/anthropic")
    click(app, "field:model")
    app.ai_inputs["model"].text = ""
    type_text(app, "claude-opus-5-5-gateway")
    click(app, "Simpan")
    s = ai.Settings.load()
    assert s.anthropic_base_url == "https://gateway.example/anthropic"
    assert s.model == "claude-opus-5-5-gateway" and not s.fallback()


def test_chat_with_openai_compatible_provider(tmp_path):
    s = ai.Settings.load()
    s.provider, s.openai_base_url, s.openai_model = (
        "openai",
        "http://localhost:11434/v1",
        "llama3.1",
    )
    s.save()

    class Chunk:
        def __init__(self, text):
            class D:
                content = text

            class C:
                delta, finish_reason = D(), None

            self.choices = [C()]

    calls = []

    class Completions:
        def create(self, **kw):
            calls.append(kw)
            return iter([Chunk("Halo "), Chunk("analis.")])

    class Chat:
        completions = Completions()

    class FakeOpenAI:
        chat = Chat()

    app = _open_analysis(tmp_path, FakeOpenAI())
    type_text(app, "Ringkas")
    app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0))
    session = app.analysis["session"]
    wait(lambda: not session.busy and calls)
    assert session.provider == "openai" and session.model == "llama3.1"
    assert session.transcript[-1] == {"role": "assistant", "text": "Halo analis."}


def test_markdown_reply_is_laid_out_without_raw_markup():
    from pitch_replay.app.ai_screens import layout_markdown
    from pitch_replay.app.ui import Fonts

    pygame.init()
    fonts = Fonts()
    reply = (
        "# Ringkasan Pola Permainan\n\n## Yang ditunjukkan data\n\n"
        "**Catatan:** semua entri `home`. Ini kalimat panjang yang harus dibungkus "
        "beberapa kali supaya muat di dalam lebar panel chat yang terbatas.\n\n"
        "| Metrik | Home | Away |\n|---|---|---|\n| Penguasaan bola | 0,17 | **0,83** |\n\n"
        "- poin satu\n1. nomor satu\n---\nselesai"
    )
    width = 420
    ops, height = layout_markdown(reply, fonts, width)
    texts = [op[3] for op in ops if op[0] == "text"]
    assert height > 0 and texts
    assert not any(
        "**" in t or t.startswith("#") or "|" in t or "`" in t for t in texts
    )
    assert "Ringkasan" in " ".join(texts) and "0,83" in texts and "•" in texts
    assert {"Metrik", "Home", "Away"} <= set(texts)  # header cells are never split
    for op in ops:
        if op[0] == "text":
            _, x, y, text, font, colour = op
            assert x + font.size(text)[0] <= width + 1, text
    assert any(op[0] == "rule" for op in ops)  # table header rule and the --- rule
