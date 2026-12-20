"""AI settings and analysis-chat screens, mixed into the home App."""

import threading

from . import ai, ui

SUGGESTIONS = (
    "Ringkas pola permainan kedua tim",
    "Bandingkan pemain yang dipilih",
    "Siapa paling banyak lari cepat, dan apa artinya?",
)
LIST_ROW_H = 34


def _flow(spans, fonts, base, colour, x0, width, y, line_h, ops):
    """Word-wrap styled spans into text ops; returns the y below the last line."""
    import re as _re

    x, line_has = x0, False
    for text, style in spans:
        font = (
            fonts.mono
            if style == "code"
            else (fonts.body_strong if style == "bold" and base is fonts.body else base)
        )
        col = ui.ACCENT if style == "code" else colour
        for token in _re.split(r"(\s+)", text):
            if not token:
                continue
            if token.isspace():
                if line_has:
                    x += font.size(" ")[0]
                continue
            tw = font.size(token)[0]
            if line_has and x + tw > x0 + width:
                y, x, line_has = y + line_h, x0, False
            while tw > x0 + width - x and len(token) > 1:  # a word wider than the line
                cut = len(token)
                while cut > 1 and font.size(token[:cut])[0] > x0 + width - x:
                    cut -= 1
                ops.append(("text", x, y, token[:cut], font, col))
                token = token[cut:]
                y, x = y + line_h, x0
                tw = font.size(token)[0]
            ops.append(("text", x, y, token, font, col))
            x, line_has = x + tw, True
    return y + line_h


def layout_plain(text, fonts, width, colour):
    ops, y, line_h = [], 0, fonts.body.get_height() + 4
    for paragraph in text.split("\n"):
        y = _flow(
            [(paragraph, "normal")], fonts, fonts.body, colour, 0, width, y, line_h, ops
        )
    return ops, y


def layout_markdown(text, fonts, width):
    """Lay out a Markdown reply: (ops, height). Ops are ("text", x, y, str,
    font, colour), ("rule", x, y, w) and ("box", x, y, w, h)."""
    from .markdown import parse_blocks

    ops, y = [], 0
    body_h = fonts.body.get_height() + 4
    for block in parse_blocks(text):
        kind = block[0]
        if kind in ("h1", "h2", "h3"):
            font = {
                "h1": fonts.display_m,
                "h2": fonts.display_s,
                "h3": fonts.body_strong,
            }[kind]
            y += 6 if y else 0
            y = (
                _flow(
                    block[1],
                    fonts,
                    font,
                    ui.INK,
                    0,
                    width,
                    y,
                    font.get_height() + 2,
                    ops,
                )
                + 4
            )
        elif kind == "p":
            y = _flow(block[1], fonts, fonts.body, ui.INK, 0, width, y, body_h, ops) + 6
        elif kind == "li":
            _, spans, marker, level = block
            indent = 14 * level
            ops.append(("text", indent, y, marker, fonts.body, ui.ACCENT))
            text_x = indent + max(fonts.body.size(marker)[0] + 8, 18)
            y = (
                _flow(
                    spans,
                    fonts,
                    fonts.body,
                    ui.INK,
                    text_x,
                    width - text_x,
                    y,
                    body_h,
                    ops,
                )
                + 2
            )
        elif kind == "hr":
            ops.append(("rule", 0, y + 6, width))
            y += 14
        elif kind == "code":
            line_h = fonts.mono.get_height() + 2
            ops.append(("box", 0, y, width, len(block[1]) * line_h + 12))
            for i, line in enumerate(block[1]):
                ops.append(("text", 8, y + 6 + i * line_h, line, fonts.mono, ui.INK))
            y += len(block[1]) * line_h + 18
        elif kind == "table":
            y = _layout_table(block[1], fonts, width, y, ops) + 8
    return ops, max(y, body_h)


def _layout_table(rows, fonts, width, y, ops):
    font = fonts.small
    pad = 12
    ncols = max(len(r) for r in rows)
    natural = [0] * ncols
    for r, row in enumerate(rows):
        measure = fonts.body_strong if r == 0 else font  # the header row is bold
        for i, cell in enumerate(row):
            text = "".join(t for t, _ in cell)
            natural[i] = max(natural[i], measure.size(text)[0] + pad)
    total = sum(natural)
    widths = (
        natural
        if total <= width
        else [max(48, int(n * width / total)) for n in natural]
    )
    while sum(widths) > width and max(widths) > 48:  # make the minimums fit too
        widths[widths.index(max(widths))] -= 1
    line_h = font.get_height() + 3
    for r, row in enumerate(rows):
        x, bottom = 0, y + line_h
        for i in range(ncols):
            cell = row[i] if i < len(row) else []
            if r == 0:  # header row in bold
                cell = [(t, "bold") for t, _ in cell]
            cell_font = fonts.body_strong if r == 0 else font
            end = _flow(cell, fonts, font if r else cell_font, ui.INK if r else ui.INK_2,
                        x, widths[i] - pad, y + 3, line_h, ops)  # fmt: skip
            bottom = max(bottom, end)
            x += widths[i]
        y = bottom + 3
        ops.append(("rule", 0, y, min(width, sum(widths))))
        y += 3
    return y


class AIScreens:
    """Needs from App: fonts, buttons, _button, _buttons_right, _header, _frame,
    show_message, close_message, screen_name, stats_* attributes."""

    def _init_ai(self, factory) -> None:
        # factory(settings) -> client; the default reads the stored key.
        self._ai_factory = factory or ai.client_for
        self.ai_settings = ai.Settings.load()
        self.ai_inputs = {
            "base_url": ui.TextInput(),
            "model": ui.TextInput(),
            "key": ui.TextInput(masked=True),
        }
        self.ai_focus = "key"
        self._load_ai_inputs()
        self.ai_status: tuple[str, tuple] | None = None
        self.ai_back = "home"
        self.analysis: dict | None = None

    @property
    def ai_keys(self) -> ai.KeyStore:
        return ai.KeyStore(self.ai_settings.provider)

    def _load_ai_inputs(self) -> None:
        s = self.ai_settings
        anthropic = s.provider == "anthropic"
        inputs = self.ai_inputs
        inputs["base_url"].text = s.base_url()
        inputs["base_url"].placeholder = (
            "Opsional: gateway/proxy (kosong = api.anthropic.com)"
            if anthropic
            else "Wajib, mis. https://openrouter.ai/api/v1 atau http://localhost:11434/v1"
        )
        inputs["model"].text = s.active_model()
        inputs["model"].placeholder = (
            "Nama model" if anthropic else "Nama model di server, mis. llama3.1"
        )
        inputs["key"].text = ""
        inputs["key"].placeholder = (
            "Tempel API key Anthropic (Cmd+V)"
            if anthropic
            else "API key (kosongkan untuk server lokal) — Cmd+V"
        )
        self._focus_ai("key")

    def _focus_ai(self, name: str) -> None:
        self.ai_focus = name
        for field, box in self.ai_inputs.items():
            box.focused = field == name

    def _reset_ai_session(self) -> None:
        if self.analysis is not None:
            self.analysis["session"] = None  # the next message uses the new setup

    # Navigation ------------------------------------------------------------
    def open_ai_settings(self) -> None:
        if self.screen_name not in ("ai_settings", "message"):
            self.ai_back = self.screen_name
        self.screen_name = "ai_settings"
        self.ai_status = None
        self._load_ai_inputs()

    def open_analysis(self) -> None:
        folder = self.stats_folder
        if folder is None:
            return
        self.analysis = {
            "folder": folder,
            "title": self.stats_title,
            "rows": "Memuat daftar pemain…",
            "selected": set(),
            "session": None,
            "notice": None,
            "list_scroll": 0,
            "chat_scroll": 0,
            "input": ui.TextInput(
                placeholder="Tanyakan sesuatu tentang data ini… (Enter untuk kirim)"
            ),
            "clip": None,
            "sending_data": False,
        }
        self.screen_name = "analysis"
        state = self.analysis

        def load():
            from ..tracking import load_clip

            try:
                clip = load_clip(folder)
                rows = ai.player_rows(clip)
            except Exception as exc:
                state["rows"] = f"Gagal memuat pemain: {exc}"
                return
            state["clip"], state["rows"] = clip, rows

        threading.Thread(target=load, daemon=True).start()

    # Settings actions --------------------------------------------------------
    def choose_provider(self, provider: str) -> None:
        self.ai_settings.provider = provider
        self.ai_settings.save()
        self.ai_status = None
        self._load_ai_inputs()
        self._reset_ai_session()

    def save_ai(self) -> None:
        s, inputs = self.ai_settings, self.ai_inputs
        base_url = inputs["base_url"].text.strip().rstrip("/")
        model = inputs["model"].text.strip()
        if s.provider == "anthropic":
            if model and model not in ai.MODELS and not base_url:
                self.ai_status = (
                    "Nama model custom hanya untuk gateway: isi Base URL, atau pilih model di atas.",
                    ui.DANGER,
                )
                return
            s.anthropic_base_url, s.model = base_url, model or ai.DEFAULT_MODEL
        else:
            if not base_url:
                self.ai_status = (
                    "Base URL wajib diisi untuk OpenAI-compatible.",
                    ui.DANGER,
                )
                return
            s.openai_base_url, s.openai_model = base_url, model
        if inputs["key"].text.strip():
            self.ai_keys.set(inputs["key"].text)
        s.save()
        inputs["key"].text = ""
        self._reset_ai_session()
        missing = s.provider == "openai" and not model
        self.ai_status = (
            ("Tersimpan. Isi nama model sebelum chat.", ui.ACCENT)
            if missing
            else ("Pengaturan tersimpan.", ui.OK)
        )

    def ask_delete_key(self) -> None:
        def delete():
            self.ai_keys.delete()
            self.close_message()
            self.ai_status = ("API key dihapus dari aplikasi.", ui.INK_2)
            self._reset_ai_session()

        provider = ai.PROVIDERS[self.ai_settings.provider]
        self.show_message(
            f"Hapus API key {provider} dari aplikasi ini? Chat dengan provider ini "
            "berhenti sampai key baru disimpan.",
            [("Hapus", delete), ("Batal", self.close_message)],
        )

    def choose_model(self, model: str) -> None:
        self.ai_settings.model = model
        self.ai_settings.save()
        self.ai_inputs["model"].text = model
        self._reset_ai_session()

    def test_ai_connection(self) -> None:
        self.ai_status = ("Menghubungi server…", ui.INK_2)
        settings = self.ai_settings

        def run():
            try:
                client = self._ai_factory(settings)
                message = ai.test_connection(
                    client, settings.active_model(), settings.provider
                )
                colour = ui.OK if message.startswith("Terhubung.") else ui.ACCENT
                self.ai_status = (message, colour)
            except Exception as exc:
                self.ai_status = (ai.readable_error(exc), ui.DANGER)

        threading.Thread(target=run, daemon=True).start()

    # Analysis actions ----------------------------------------------------------
    def _session(self):
        state = self.analysis
        if state["session"] is None:
            try:
                if not self.ai_settings.active_model():
                    raise ai.MissingKey("Isi nama model di Pengaturan AI.")
                client = self._ai_factory(self.ai_settings)
            except ai.MissingKey as exc:
                state["notice"] = str(exc)
                return None
            except ImportError:
                state["notice"] = (
                    'Butuh paket AI: uv pip install -e ".[dev,extract,ai]"'
                )
                return None
            settings = self.ai_settings
            state["session"] = ai.ChatSession(
                client,
                settings.active_model(),
                provider=settings.provider,
                fallback=settings.fallback(),
            )
        state["notice"] = None
        return state["session"]

    def select_team(self, role: str | None) -> None:
        state = self.analysis
        rows = state["rows"] if isinstance(state["rows"], list) else []
        state["selected"] = (
            set() if role is None else {r["track"] for r in rows if r["role"] == role}
        )

    def toggle_player(self, track: int) -> None:
        selected = self.analysis["selected"]
        selected.symmetric_difference_update({track})

    def send_data(self) -> None:
        state = self.analysis
        session = self._session()
        if session is None or state["clip"] is None:
            return
        tracks = sorted(state["selected"])
        label = f"statistik tim + {len(tracks)} pemain" if tracks else "statistik tim"
        state["sending_data"] = True

        def run():
            try:
                context = ai.build_context(state["clip"], tracks, title=state["title"])
                session.attach_data(context, label)
            except Exception as exc:
                state["notice"] = f"Gagal menyiapkan data: {exc}"
            state["sending_data"] = False

        threading.Thread(target=run, daemon=True).start()

    def send_question(self, text: str | None = None) -> None:
        state = self.analysis
        box = state["input"]
        text = (text if text is not None else box.text).strip()
        if not text:
            return
        session = self._session()
        if session is None or session.busy:
            return
        box.text = ""
        state["chat_scroll"] = 0  # follow the new reply
        session.send(text, on_delta=lambda _: None, on_done=lambda *_: None)

    # Events ----------------------------------------------------------------------
    def handle_ai_event(self, event) -> bool:
        """Keyboard and wheel input for the AI screens; True when consumed."""
        import pygame

        if self.screen_name == "ai_settings":
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                self.screen_name = self.ai_back
                return True
            if event.type == pygame.KEYDOWN and event.key == pygame.K_TAB:
                order = list(self.ai_inputs)
                self._focus_ai(order[(order.index(self.ai_focus) + 1) % len(order)])
                return True
            if event.type in (pygame.TEXTINPUT, pygame.KEYDOWN):
                if self.ai_inputs[self.ai_focus].handle(event) == "submit":
                    self.save_ai()
                return True
        elif self.screen_name == "analysis" and self.analysis is not None:
            state = self.analysis
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                self.screen_name = "stats"
                return True
            if event.type in (pygame.TEXTINPUT, pygame.KEYDOWN):
                if state["input"].handle(event) == "submit":
                    self.send_question()
                return True
            if event.type == pygame.MOUSEWHEEL:
                left, _ = self._frame(self.content_surface)
                left += self.surface.get_width() - self.content_surface.get_width()
                key = "list_scroll" if self._mouse[0] < left + 380 else "chat_scroll"
                step = LIST_ROW_H if key == "list_scroll" else 40
                state[key] = max(
                    0,
                    state[key] + (-event.y if key == "list_scroll" else event.y) * step,
                )
                return True
        return False

    # Drawing -----------------------------------------------------------------------
    def _draw_ai_settings(self, surface) -> None:
        f = self.fonts
        y = self._header(
            surface,
            "Pengaturan AI",
            back=lambda: setattr(self, "screen_name", self.ai_back),
        )
        left, width = self._frame(surface)
        col = min(width, 760)
        s = self.ai_settings
        anthropic = s.provider == "anthropic"

        ui.draw_text(surface, f.display_s, "PROVIDER", (left, y))
        y += 34
        x = left
        for provider, name in ai.PROVIDERS.items():
            x = self._button(
                x, y, name, lambda p=provider: self.choose_provider(p),
                variant="primary" if provider == s.provider else "secondary",
            )  # fmt: skip
        y += ui.BUTTON_H + 18

        def field(name, label, y):
            ui.draw_text(surface, f.small, label, (left, y), ui.INK_2)
            rect = (left, y + 20, col, 36)
            self.ai_inputs[name].draw(surface, f.body, rect)
            self.buttons.append(
                ui.Button(
                    rect, f"field:{name}", lambda n=name: self._focus_ai(n), True, "row"
                )
            )
            return y + 20 + 36 + 12

        y = field("base_url", "Base URL" + (" (opsional)" if anthropic else ""), y)
        if anthropic:
            x = left
            for model, name in ai.MODELS.items():
                x = self._button(
                    x, y, name, lambda m=model: self.choose_model(m),
                    variant="primary" if model == s.model else "secondary",
                )  # fmt: skip
            y += ui.BUTTON_H + 8
        y = field(
            "model",
            "Model" + (" (nama custom hanya dengan Base URL)" if anthropic else ""),
            y,
        )
        key_label = f"API key · tersimpan: {self.ai_keys.masked()}"
        y = field("key", key_label, y)

        x = self._button(left, y, "Simpan", self.save_ai, variant="primary")
        x = self._button(x, y, "Tes koneksi", self.test_ai_connection)
        self._button(
            x,
            y,
            "Hapus key",
            self.ask_delete_key,
            self.ai_keys.get() is not None,
            variant="danger",
        )
        y += ui.BUTTON_H + 10
        if self.ai_status:
            text, colour = self.ai_status
            for line in ui.wrap(f.small, text, col)[:2]:
                ui.draw_text(surface, f.small, line, (left, y), colour)
                y += 20
        y += 6
        host = s.base_url() or (
            "api.anthropic.com" if anthropic else "server yang kamu isi"
        )
        notes = [
            f"Key disimpan di {self.ai_keys.path} (izin 600, di luar repo). Tab pindah kolom.",
            f"Data yang dikirim: angka tracking saja (statistik tim dan pemain terpilih, ID "
            f"tracking), tanpa video atau path, ke {host} saat kamu menekan Kirim data atau "
            "mengirim pertanyaan. Pemakaian ditagihkan oleh provider-mu.",
        ]
        for note in notes:
            for line in ui.wrap(f.small, note, col):
                ui.draw_text(surface, f.small, line, (left, y), ui.INK_3)
                y += 20
            y += 4

    def _draw_analysis(self, surface) -> None:
        import pygame

        f = self.fonts
        state = self.analysis
        y = self._header(
            surface,
            f"Analisis AI · {state['title']}",
            back=lambda: setattr(self, "screen_name", "stats"),
            actions=[("Pengaturan AI", self.open_ai_settings, True, "quiet")],
        )
        left, width = self._frame(surface)
        bottom = surface.get_height() - ui.SPACE_LG
        list_w = 360
        session = state["session"]

        # Player picker -------------------------------------------------------
        ui.draw_text(surface, f.display_s, "PEMAIN", (left, y))
        y2 = y + 34
        x = self._button(left, y2, "Semua kandang", lambda: self.select_team("home"))
        x = self._button(x, y2, "Semua tamu", lambda: self.select_team("away"))
        self._button(
            x, y2, "Kosongkan", lambda: self.select_team(None), variant="quiet"
        )
        list_top = y2 + ui.BUTTON_H + 10
        list_bottom = bottom - 2 * ui.BUTTON_H - 64
        rows = state["rows"]
        if isinstance(rows, str):
            ui.draw_text(
                surface, f.small, rows, (left, list_top + 8), ui.INK_2, width=list_w
            )
        else:
            colours = self._team_colours(state)
            visible = max(1, (list_bottom - list_top) // LIST_ROW_H)
            state["list_scroll"] = min(
                state["list_scroll"], max(0, (len(rows) - visible) * LIST_ROW_H)
            )
            first = state["list_scroll"] // LIST_ROW_H
            ry = list_top
            for row in rows[first : first + visible]:
                chosen = row["track"] in state["selected"]
                box = (left, ry + 9, 16, 16)
                pygame.draw.rect(
                    surface,
                    ui.ACCENT if chosen else ui.RULE,
                    box,
                    0 if chosen else 1,
                    border_radius=3,
                )
                if chosen:
                    pygame.draw.lines(
                        surface,
                        ui.ACCENT_INK,
                        False,
                        [
                            (left + 3, ry + 17),
                            (left + 7, ry + 21),
                            (left + 13, ry + 12),
                        ],
                        2,
                    )
                ui.swatch(surface, colours[row["role"]], (left + 26, ry + 11, 12, 12))
                ui.draw_text(
                    surface, f.mono, f"#{row['track']}", (left + 46, ry + 9), ui.INK
                )
                top = (
                    "–"
                    if row["top_speed_kmh"] is None
                    else f"{row['top_speed_kmh']:.0f} km/h"
                )
                meta = f"{row['distance_m']:.0f} m · {top} · {row['sprints']} sprint"
                ui.draw_text(
                    surface,
                    f.small,
                    meta,
                    (left + 100, ry + 10),
                    ui.INK_2,
                    width=list_w - 100,
                )
                # The whole row toggles: an invisible button with the track label.
                self.buttons.append(
                    ui.Button(
                        (left, ry + 4, list_w, LIST_ROW_H - 6),
                        f"#{row['track']}",
                        lambda t=row["track"]: self.toggle_player(t),
                        True,
                        "row",
                    )
                )
                ui.rule(surface, left, ry + LIST_ROW_H, list_w)
                ry += LIST_ROW_H
            if len(rows) > visible:
                ui.draw_text(
                    surface,
                    f.small,
                    f"Scroll untuk {len(rows) - visible} pemain lain",
                    (left, ry + 6),
                    ui.INK_3,
                )
        n = len(state["selected"])
        send_y = bottom - ui.BUTTON_H - 48
        label = f"Kirim data ({n} pemain)" if n else "Kirim data tim"
        busy = state["sending_data"] or (session is not None and session.busy)
        self._button(
            left,
            send_y,
            label,
            self.send_data,
            state["clip"] is not None and not busy,
            w=list_w,
            variant="primary",
        )
        ui.draw_text(
            surface, f.small, "Statistik tim + pemain terpilih (ID tracking). Tanpa video.",
            (left, send_y + ui.BUTTON_H + 8), ui.INK_3, width=list_w,
        )  # fmt: skip

        # Chat ----------------------------------------------------------------------
        cx = left + list_w + ui.SPACE_XL
        cw = left + width - cx
        input_y = bottom - 44
        chat_top, chat_bottom = y, input_y - ui.SPACE_MD
        ui.panel(surface, (cx, chat_top, cw, chat_bottom - chat_top))
        ui.draw_text(
            surface,
            f.small,
            self.ai_settings.describe(),
            (cx + cw - ui.SPACE_MD, chat_top + 10),
            ui.INK_3,
            align="right",
            width=cw - 2 * ui.SPACE_MD,
        )
        # Separates the provider line from messages scrolled underneath it.
        ui.rule(surface, cx + ui.SPACE_MD, chat_top + 34, cw - 2 * ui.SPACE_MD)
        if state["notice"]:
            ui.draw_text(
                surface,
                f.body,
                state["notice"],
                (cx + ui.SPACE_MD, chat_top + 40),
                ui.ACCENT,
                width=cw - 2 * ui.SPACE_MD,
            )
            self._button(
                cx + ui.SPACE_MD,
                chat_top + 72,
                "Pengaturan AI",
                self.open_ai_settings,
                variant="primary",
            )
        elif session is None or not session.transcript:
            self._draw_chat_empty(surface, (cx, chat_top, cw, chat_bottom - chat_top))
        else:
            self._draw_transcript(
                surface, session, (cx, chat_top + 40, cw, chat_bottom - chat_top - 44)
            )
        state["input"].draw(surface, f.body, (cx, input_y, cw - 110, 40))
        can_send = bool(state["input"].text.strip()) and not (
            session is not None and session.busy
        )
        self._button(
            cx + cw - 100,
            input_y + 5,
            "Kirim",
            self.send_question,
            can_send,
            w=100,
            variant="primary",
        )

    def _team_colours(self, state) -> dict:
        clip = state["clip"]
        if clip is None:
            return {"home": "#E63946", "away": "#2A6FDB"}
        from ..colours import display_colours

        return display_colours(
            {"home": clip.meta.home.colour, "away": clip.meta.away.colour}
        )

    def _draw_chat_empty(self, surface, rect) -> None:
        f = self.fonts
        x, y, w, h = rect
        lines = [
            "Pilih pemain di kiri lalu tekan Kirim data, kemudian tanyakan apa saja.",
            "Contoh pertanyaan:",
        ]
        ty = y + 48
        for line in lines:
            ui.draw_text(
                surface, f.body, line, (x + ui.SPACE_MD, ty), ui.INK_2, width=w - 32
            )
            ty += 28
        for suggestion in SUGGESTIONS:
            self._button(
                x + ui.SPACE_MD,
                ty,
                suggestion,
                lambda s=suggestion: self.send_question(s),
            )
            ty += ui.BUTTON_H + 8

    def _draw_transcript(self, surface, session, rect) -> None:
        """Messages laid out bottom-up so the newest reply stays in view.

        Replies are rendered as Markdown (headings, bold, lists, tables);
        layouts are cached until a message grows or the width changes.
        """
        import pygame

        f = self.fonts
        x, y, w, h = rect
        inner = w - 2 * ui.SPACE_MD - 16
        cache = self.analysis.setdefault("layout_cache", {})
        blocks = []
        for entry in list(session.transcript):
            role, text = entry["role"], entry["text"]
            key = (id(entry), role, len(text), inner)
            if key not in cache:
                if role == "assistant":
                    cache[key] = layout_markdown(text or "…", f, inner)
                else:
                    colour = {"user": ui.INK, "data": ui.ACCENT, "error": ui.DANGER}[
                        role
                    ]
                    cache[key] = layout_plain(text, f, inner, colour)
            title = {"user": "Kamu", "assistant": "AI"}.get(role)
            blocks.append((role, title, *cache[key]))
        heights = [height + (22 if title else 0) + 18 for _, title, _, height in blocks]
        total = sum(heights)
        scroll = min(self.analysis["chat_scroll"], max(0, total - h))
        self.analysis["chat_scroll"] = scroll
        cursor = y + h - total + scroll if total > h else y
        surface.set_clip(pygame.Rect(x, y, w, h))
        ox = x + ui.SPACE_MD + 8
        for (role, title, ops, height), bh in zip(blocks, heights):
            if cursor + bh >= y and cursor <= y + h:
                ty = cursor + 6
                if title:
                    colour = ui.ACCENT if role == "assistant" else ui.INK_2
                    ui.draw_text(surface, f.small, title, (x + ui.SPACE_MD, ty), colour)
                    ty += 22
                if role == "user":
                    pygame.draw.rect(
                        surface, ui.RAISED, (x + ui.SPACE_MD, ty - 4, w - 2 * ui.SPACE_MD, height + 6),
                        border_radius=ui.RADIUS,
                    )  # fmt: skip
                for op in ops:
                    if op[0] == "text":
                        _, ox_, oy_, text, font, colour = op
                        surface.blit(
                            font.render(text, True, colour), (ox + ox_, ty + oy_)
                        )
                    elif op[0] == "rule":
                        _, rx, ry, rw = op
                        pygame.draw.line(
                            surface,
                            ui.RULE,
                            (ox + rx, ty + ry),
                            (ox + rx + rw, ty + ry),
                        )
                    elif op[0] == "box":
                        _, bx, by, bw, bh_ = op
                        pygame.draw.rect(
                            surface,
                            ui.PAPER,
                            (ox + bx, ty + by, bw, bh_),
                            border_radius=ui.RADIUS,
                        )
            cursor += bh
        surface.set_clip(None)
