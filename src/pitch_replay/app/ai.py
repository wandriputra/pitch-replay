"""AI analysis chat (bring your own Anthropic API key).

The key is stored in the app's own data folder, readable only by the user
(mode 600 inside a 700 folder), never in the repository or the settings file.
Only numbers derived from tracking are sent: team totals and the players the
analyst selects, identified by tracking ID. No footage, file paths or names
of the analyst's machine are sent.
"""

import json
import math
import os
import sys
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

MODELS = {
    "claude-opus-5-5": "Claude Opus 5.5",
    "claude-sonnet-5-5": "Claude Sonnet 5.5",
    "claude-haiku-5-5": "Claude Haiku 5.5",
}
DEFAULT_MODEL = "claude-opus-5-5"
# Server-side refusal fallback is offered for these models (not Haiku 5.5).
FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"

SYSTEM_PROMPT = """Kamu adalah analis sepak bola yang membantu tim analis membaca data tracking.

Data berasal dari rekaman siaran yang dilacak otomatis:
- Hanya pemain yang terlihat di layar yang terukur; angka tim bukan total satu pertandingan.
- Pemain dikenali dengan ID tracking, bukan nama atau nomor punggung. Satu pemain bisa punya lebih dari satu ID bila sempat hilang dari layar.
- "home"/"away" ditentukan dari posisi di awal klip, bukan nama klub.
- Umpan, ball carry, tekanan dan field tilt adalah perkiraan dari kedekatan pemain dengan bola; deteksi bola di siaran sering bolong.
- Nilai null berarti tidak terukur.

Cara menjawab:
- Jawab dalam bahasa Indonesia, ringkas dan terstruktur, dengan angka dari data sebagai dasar.
- Bedakan dengan jelas antara yang ditunjukkan data dan interpretasi taktismu.
- Jangan mengarang angka, nama pemain atau kejadian yang tidak ada di data. Bila data tidak cukup untuk menjawab, katakan apa yang kurang.
- Bila membandingkan pemain, sebut ID tracking dan timnya."""


# Storage --------------------------------------------------------------------


def app_dir() -> Path:
    """The app's own data folder (overridable with PITCH_REPLAY_CONFIG_DIR)."""
    override = os.environ.get("PITCH_REPLAY_CONFIG_DIR")
    if override:
        return Path(override)
    home = Path(os.path.expanduser("~"))
    if sys.platform == "darwin":
        return home / "Library" / "Application Support" / "pitch-replay"
    if sys.platform.startswith("win"):
        return Path(os.environ.get("APPDATA", home)) / "pitch-replay"
    return Path(os.environ.get("XDG_CONFIG_HOME", home / ".config")) / "pitch-replay"


def _private_write(path: Path, text: str) -> None:
    """Atomic write readable only by the current user."""
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    temp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.chmod(temp, 0o600)
    os.replace(temp, path)


PROVIDERS = {"anthropic": "Anthropic", "openai": "OpenAI-compatible"}


class KeyStore:
    """API keys per provider, in the app folder (credentials.json, mode 600)."""

    def __init__(self, provider: str = "anthropic"):
        if provider not in PROVIDERS:
            raise ValueError(f"unknown provider: {provider}")
        self.provider = provider

    @property
    def path(self) -> Path:
        return app_dir() / "credentials.json"

    @property
    def _field(self) -> str:
        return f"{self.provider}_api_key"

    def _all(self) -> dict:
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def get(self) -> str | None:
        return self._all().get(self._field) or None

    def set(self, key: str) -> None:
        key = (key or "").strip()
        if not key:
            raise ValueError("API key kosong")
        data = self._all()
        data[self._field] = key
        _private_write(self.path, json.dumps(data))

    def delete(self) -> None:
        data = self._all()
        data.pop(self._field, None)
        if data:
            _private_write(self.path, json.dumps(data))
        else:
            self.path.unlink(missing_ok=True)

    def masked(self) -> str:
        key = self.get()
        if not key:
            return "belum ada"
        return f"{key[:7]}…{key[-4:]}" if len(key) > 12 else "…" + key[-2:]


@dataclass
class Settings:
    provider: str = "anthropic"
    model: str = DEFAULT_MODEL  # Anthropic model
    anthropic_base_url: str = ""  # empty: api.anthropic.com
    openai_base_url: str = ""
    openai_model: str = ""

    @staticmethod
    def path() -> Path:
        return app_dir() / "settings.json"

    @classmethod
    def load(cls) -> "Settings":
        try:
            data = json.loads(cls.path().read_text())
        except (OSError, ValueError):
            return cls()
        known = {k: str(v) for k, v in data.items() if k in cls.__dataclass_fields__}
        s = cls(**known)
        if s.provider not in PROVIDERS:
            s.provider = "anthropic"
        # Behind a gateway the model may have any name; direct, it must be known.
        if not s.model or (not s.anthropic_base_url and s.model not in MODELS):
            s.model = DEFAULT_MODEL
        return s

    def save(self) -> None:
        _private_write(self.path(), json.dumps(asdict(self), indent=2))

    def active_model(self) -> str:
        return self.model if self.provider == "anthropic" else self.openai_model

    def base_url(self) -> str:
        return (
            self.anthropic_base_url
            if self.provider == "anthropic"
            else self.openai_base_url
        )

    def fallback(self) -> bool:
        """Server-side refusal fallback: only direct to Anthropic, known models."""
        return (
            self.provider == "anthropic"
            and not self.anthropic_base_url
            and self.model in FALLBACK_MODELS
        )

    def describe(self) -> str:
        host = self.base_url() or (
            "api.anthropic.com" if self.provider == "anthropic" else ""
        )
        return f"{PROVIDERS[self.provider]} · {self.active_model() or 'model belum diisi'} · {host}"


# Client -----------------------------------------------------------------------


class MissingKey(RuntimeError):
    """Configuration needed before a request can be made."""


def make_client(
    key: str | None,
    allow_environment: bool = True,
    provider: str = "anthropic",
    base_url: str = "",
):
    base_url = (base_url or "").strip()
    if provider == "openai":
        if not base_url:
            raise MissingKey("Isi Base URL server OpenAI-compatible di Pengaturan AI.")
        import openai

        # Local servers (Ollama, LM Studio) accept any key; the SDK needs one.
        return openai.OpenAI(api_key=key or "not-needed", base_url=base_url)
    import anthropic

    options = {"base_url": base_url} if base_url else {}
    if key:
        return anthropic.Anthropic(api_key=key, **options)
    if allow_environment and os.environ.get("ANTHROPIC_API_KEY"):
        return anthropic.Anthropic(**options)
    raise MissingKey("Belum ada API key. Simpan key Anthropic di Pengaturan AI.")


def client_for(settings: Settings):
    """Client for the provider chosen in settings, with its stored key."""
    return make_client(
        KeyStore(settings.provider).get(),
        provider=settings.provider,
        base_url=settings.base_url(),
    )


def readable_error(exc: Exception) -> str:
    if isinstance(exc, MissingKey):
        return str(exc)
    status = getattr(exc, "status_code", None)
    name = type(exc).__name__
    if name == "AuthenticationError" or status == 401:
        return "API key tidak valid atau sudah dicabut. Periksa di Pengaturan AI."
    if name == "PermissionDeniedError" or status == 403:
        return "API key ini tidak punya akses ke model yang dipilih."
    if name == "NotFoundError" or status == 404:
        return "Model atau alamat tidak ditemukan. Periksa Base URL dan nama model."
    if name == "RateLimitError" or status == 429:
        return "Batas pemakaian API tercapai. Coba lagi sebentar lagi."
    if name == "BadRequestError" or status == 400:
        return f"Permintaan ditolak server: {getattr(exc, 'message', exc)}"
    if status is not None:
        return f"Error dari server AI ({status}). Coba lagi nanti."
    if name in ("APIConnectionError", "APITimeoutError"):
        return (
            "Tidak bisa terhubung ke server AI. Periksa koneksi internet dan Base URL."
        )
    return f"Gagal: {exc}"


def test_connection(client, model: str, provider: str = "anthropic") -> str:
    """Check the key, address and model without generating tokens."""
    if provider == "anthropic":
        info = client.models.retrieve(model)
        return f"Terhubung. Model {getattr(info, 'display_name', model)} siap dipakai."
    ids = [m.id for m in client.models.list()]
    if not model:
        return f"Terhubung ({len(ids)} model tersedia). Isi nama model."
    if model in ids:
        return f"Terhubung. Model {model} tersedia."
    return (
        f"Terhubung, tapi model {model} tidak ada di daftar server ({len(ids)} model)."
    )


# Data sent to the model ---------------------------------------------------------


def _clean(value):
    """JSON-safe: NaN/inf become null, floats are rounded, numpy is unwrapped."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return round(value, 2) if math.isfinite(value) else None
    return value


def player_rows(clip) -> list[dict]:
    """One row per home/away track, for the player picker."""
    from .. import stats

    summary = stats.summary(clip)
    rows = []
    for track, t in summary["tracks"].items():
        if t["role"] not in ("home", "away"):
            continue
        top = t["top_speed_smoothed_mps"]
        rows.append(
            {
                "track": int(track),
                "role": t["role"],
                "distance_m": t["distance_m"],
                "top_speed_kmh": None if top is None else top * 3.6,
                "sprints": t["sprints"],
                "observed_s": t["observed_frames"] / clip.meta.fps,
            }
        )
    rows.sort(key=lambda r: (r["role"] != "home", -r["observed_s"]))
    return rows


def build_context(clip, tracks: list[int], title: str, metrics=None) -> dict:
    """Team totals for the whole clip plus details of the selected players."""
    from .. import stats
    from ..metrics import MatchMetrics

    m = metrics or MatchMetrics(clip)
    summary = stats.summary(clip)
    last = clip.meta.n_frames - 1
    pair = lambda a: None if a is None else {"home": a[last][0], "away": a[last][1]}  # noqa: E731
    tilt = m.field_tilt(last) if clip.meta.n_frames else None
    teams = {}
    for i, role in enumerate(("home", "away")):
        team = dict(summary["teams"][role])
        team.update(
            possession_share=summary["possession_share"][role],
            passes=summary["pass_count"][role],
            distance_m=m.distance[last][i] if clip.meta.n_frames else None,
            high_speed_running_m=m.hsr[last][i] if clip.meta.n_frames else None,
            field_tilt_share=None if tilt is None else tilt[i],
        )
        teams[role] = team
    events = {
        "progressive_passes": pair(m.progressive_passes),
        "line_breaking_passes": pair(m.line_breaks),
        "ball_carries": pair(m.carries),
        "progressive_carries": pair(m.progressive_carries),
    }

    speed = stats.smoothed_speed(clip)
    usable = stats._usable_rows(clip)
    third = clip.meta.pitch_length / 6
    directions = m.directions
    players = []
    for track in tracks:
        info = summary["tracks"].get(str(track))
        if info is None:
            continue
        rows = usable.loc[usable.track_id == track]
        own = speed.loc[(speed.track_id == track) & (speed.speed_mps >= 20 / 3.6)]
        time_in_third = None
        if directions and len(rows):
            x = directions[info["role"]] * rows.x.to_numpy(float)
            time_in_third = {
                "defensive": float(np.mean(x < -third) * 100),
                "middle": float(np.mean(np.abs(x) <= third) * 100),
                "attacking": float(np.mean(x > third) * 100),
            }
        players.append(
            {
                "track": int(track),
                "team": info["role"],
                "observed_s": info["observed_frames"] / clip.meta.fps,
                "distance_m": info["distance_m"],
                "top_speed_kmh": None
                if info["top_speed_smoothed_mps"] is None
                else info["top_speed_smoothed_mps"] * 3.6,
                "mean_speed_kmh": None
                if info["mean_speed_mps"] is None
                else info["mean_speed_mps"] * 3.6,
                "sprints": info["sprints"],
                "high_speed_running_m": float(own.speed_mps.sum() / clip.meta.fps),
                "mean_position_m": None
                if not len(rows)
                else {"x": rows.x.mean(), "y": rows.y.mean()},
                "time_in_third_pct": time_in_third,
            }
        )
    return _clean(
        {
            "clip": {
                "title": title,
                "duration_s": clip.meta.n_frames / clip.meta.fps,
                "pitch_m": [clip.meta.pitch_length, clip.meta.pitch_width],
                "coordinates": "metres from the centre spot; x along the length, y across (negative = far touchline)",
                "home_attacks": None
                if not directions
                else ("+x" if directions["home"] > 0 else "-x"),
                "attack_direction_source": summary["attack_directions"]["source"],
            },
            "teams": teams,
            "on_ball_events": events,
            "players": players,
        }
    )


# Chat --------------------------------------------------------------------------


class ChatSession:
    """Conversation with streaming replies on a background thread.

    `messages` is what the API sees (Anthropic assistant turns keep their full
    content, thinking blocks included, as that API requires); `transcript` is
    what the UI shows.
    """

    def __init__(
        self,
        client,
        model: str = DEFAULT_MODEL,
        provider: str = "anthropic",
        fallback: bool = True,
    ):
        self.client, self.model, self.provider = client, model, provider
        self.fallback = (
            fallback and provider == "anthropic" and model in FALLBACK_MODELS
        )
        self.messages: list[dict] = []
        self.transcript: list[dict] = []
        self.busy = False
        self._lock = threading.Lock()

    def attach_data(self, context: dict, label: str) -> None:
        body = json.dumps(context, ensure_ascii=False, indent=1, allow_nan=False)
        with self._lock:
            self.messages.append(
                {
                    "role": "user",
                    "content": f"Data analisis ({label}):\n```json\n{body}\n```",
                }
            )
            self.transcript.append({"role": "data", "text": f"Data terkirim: {label}"})

    def _anthropic_params(self, messages) -> dict:
        params = {
            "model": self.model,
            "max_tokens": 16000,
            "system": SYSTEM_PROMPT,
            "messages": messages,
            "cache_control": {"type": "ephemeral"},
        }
        if self.fallback:
            params.update(betas=[FALLBACK_BETA], fallbacks="default")
        return params

    def _stream_anthropic(self, messages, emit):
        with self.client.beta.messages.stream(
            **self._anthropic_params(messages)
        ) as stream:
            for piece in stream.text_stream:
                emit(piece)
            final = stream.get_final_message()
        if final.stop_reason == "refusal":
            return None
        return final.content

    def _stream_openai(self, messages, emit):
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, *messages],
            stream=True,
        )
        parts, finish = [], None
        try:
            for chunk in stream:
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                piece = getattr(choice.delta, "content", None)
                if piece:
                    parts.append(piece)
                    emit(piece)
                finish = choice.finish_reason or finish
        finally:
            close = getattr(stream, "close", None)
            if close:
                close()
        return None if finish == "content_filter" else "".join(parts)

    def send(self, text: str, on_delta, on_done) -> None:
        text = text.strip()
        if not text or self.busy:
            return
        with self._lock:
            self.busy = True
            self.messages.append({"role": "user", "content": text})
            self.transcript.append({"role": "user", "text": text})
            reply = {"role": "assistant", "text": ""}
            self.transcript.append(reply)
            messages = list(self.messages)

        def emit(piece):
            with self._lock:
                reply["text"] += piece
            on_delta(piece)

        def run():
            error, content = None, None
            try:
                stream = (
                    self._stream_anthropic
                    if self.provider == "anthropic"
                    else self._stream_openai
                )
                content = stream(messages, emit)
                if content is None:
                    error = "Model menolak menjawab permintaan ini. Coba ubah pertanyaannya."
            except Exception as exc:  # shown to the analyst, never raised in the UI
                error = readable_error(exc)
            with self._lock:
                text_reply = reply["text"]
                if error is None:
                    self.messages.append({"role": "assistant", "content": content})
                else:
                    # A failed turn is not kept: drop the question and partial reply.
                    self.messages.pop()
                    self.transcript.remove(reply)
                    self.transcript.append({"role": "error", "text": error})
                self.busy = False
            on_done(None if error else text_reply, error)

        threading.Thread(target=run, daemon=True, name="ai-chat").start()
