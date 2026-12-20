"""Playback controls under every viewer layout: back, play, skip, seek, speed.

Drawn with pygame in the app's colour tokens; hit-testing is pure so the
layout can be tested without a display.
"""

from .app import ui

BAR_H = 52
_BTN_H = 32


class Transport:
    def layout(self, width: int, height: int) -> dict:
        top = height - BAR_H
        by = top + (BAR_H - _BTN_H) // 2
        x = 16
        rects = {"bar": (0, top, width, BAR_H)}
        for name, w in (("back", 96), ("rewind", 44), ("play", 52), ("forward", 44)):
            rects[name] = (x, by, w, _BTN_H)
            x += w + (16 if name == "back" else 6)
        rects["time"] = (x + 10, by, 150, _BTN_H)
        speed_w = 56
        rects["speed"] = (width - 16 - speed_w, by, speed_w, _BTN_H)
        track_x = x + 10 + 150 + 12
        track_w = max(40, rects["speed"][0] - 16 - track_x)
        rects["track"] = (track_x, top + 8, track_w, BAR_H - 16)  # generous hit area
        return rects

    def hit(self, pos, width: int, height: int):
        """(control, None), ("seek", fraction 0-1) or None outside the bar."""
        px, py = pos
        lay = self.layout(width, height)
        bx, by, bw, bh = lay["bar"]
        if not (by <= py < by + bh):
            return None
        for name in ("back", "rewind", "play", "forward", "speed"):
            x, y, w, h = lay[name]
            if x <= px < x + w and y <= py < y + h:
                return name, None
        x, y, w, h = lay["track"]
        if x - 6 <= px <= x + w + 6:
            return "seek", min(1.0, max(0.0, (px - x) / w))
        return None

    def draw(self, surface, fonts, playback, hover=None, dragging=False) -> None:
        import pygame

        width, height = surface.get_size()
        lay = self.layout(width, height)
        pygame.draw.rect(surface, ui.PANEL, lay["bar"])
        ui.rule(surface, 0, lay["bar"][1], width)

        def button(name, label, variant="secondary"):
            ui.Button(lay[name], label, None, True, variant).draw(
                surface, fonts.button, hover_pos if hover == name else (-1, -1)
            )

        hover_pos = pygame.mouse.get_pos() if hover else (-1, -1)
        button("back", "‹ Kembali", "quiet")
        button("rewind", "−5s")
        button("play", "Putar" if playback.paused else "Jeda", "primary")
        button("forward", "+5s")
        button("speed", f"{playback.speed:g}×")

        fps = playback.fps
        now = playback.position / fps
        total = max(0, playback.n_frames - 1) / fps
        clock = f"{int(now // 60):02d}:{now % 60:04.1f} / {int(total // 60):02d}:{total % 60:04.1f}"
        tx, ty, tw, th = lay["time"]
        ui.draw_text(
            surface,
            fonts.mono,
            clock,
            (tx, ty + (th - fonts.mono.get_height()) // 2),
            ui.INK,
        )

        x, y, w, h = lay["track"]
        mid = y + h // 2
        fraction = 0.0 if total <= 0 else now / total
        pygame.draw.rect(surface, ui.RULE, (x, mid - 2, w, 4), border_radius=2)
        filled = round(w * fraction)
        pygame.draw.rect(surface, ui.ACCENT, (x, mid - 2, filled, 4), border_radius=2)
        radius = 8 if dragging or hover == "seek" else 6
        pygame.draw.circle(surface, ui.ACCENT, (x + filled, mid), radius)
        pygame.draw.circle(surface, ui.PAPER, (x + filled, mid), radius, 2)
