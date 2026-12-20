"""Design tokens and small immediate-mode widgets for the pygame home menu.

Hallmark · app UI · genre: modern-minimal · tone: technical/utilitarian
Paper: dark pitch green (matches the replay viewer) · one amber accent, used
only for the primary action and the active state · display: DIN Condensed ·
body: Helvetica Neue · numbers and times: SF Mono (all bundled with macOS;
other systems fall back to pygame's default face).
"""

from dataclasses import dataclass

# Colour tokens (sRGB renderings of the OKLCH values noted beside them).
# Graphite-navy neutrals with one electric-lime accent for primary actions
# and "needs your attention"; team colours always come from the clip.
PAPER = (11, 15, 22)  # oklch(17% 0.015 255)
PANEL = (17, 22, 31)  # oklch(21% 0.018 255)
RAISED = (26, 32, 44)  # oklch(26% 0.02 255)
RULE = (40, 48, 63)  # oklch(33% 0.025 255)
INK = (233, 237, 242)  # oklch(94% 0.006 250)
INK_2 = (148, 158, 175)  # oklch(69% 0.02 255)
INK_3 = (96, 106, 124)  # oklch(52% 0.022 255)
ACCENT = (198, 242, 78)  # oklch(90% 0.2 125) electric lime
ACCENT_HOVER = (216, 249, 126)  # oklch(93% 0.17 125)
ACCENT_INK = (14, 20, 6)  # oklch(18% 0.03 125)
DANGER = (241, 102, 96)  # oklch(68% 0.17 25)
OK = (88, 214, 178)  # oklch(80% 0.12 175) teal, distinct from the accent
FOCUS = ACCENT


def hex_colour(rgb) -> str:
    return "#{:02X}{:02X}{:02X}".format(*rgb)


# Spacing (4 pt scale) and sizes.
SPACE_XS, SPACE_SM, SPACE_MD, SPACE_LG, SPACE_XL = 4, 8, 16, 24, 32
RADIUS = 4
BUTTON_H = 30
ROW_H = 44
HEADER_H = 64
STATUS_H = 30


class Fonts:
    """The three faces, created after pygame.font.init()."""

    def __init__(self):
        import pygame

        def face(names, size, bold=False):
            try:
                return pygame.font.SysFont(names, size, bold=bold)
            except Exception:
                return pygame.font.Font(None, size)

        display = "dincondensed,avenirnextcondensed"
        body = "helveticaneue,avenirnext"
        mono = "sfnsmono,menlo"
        self.display_l = face(display, 40)
        self.display_m = face(display, 28)
        self.display_s = face(display, 22)
        self.body = face(body, 16)
        self.body_strong = face(body, 16, bold=True)
        self.small = face(body, 14)
        self.button = face(body, 14, bold=True)
        self.mono = face(mono, 14)
        self.mono_l = face(mono, 26)


@dataclass
class Button:
    rect: tuple[int, int, int, int]
    label: str
    action: object = None
    enabled: bool = True
    variant: str = "secondary"  # primary · secondary · danger · quiet

    def hit(self, pos) -> bool:
        x, y, w, h = self.rect
        return self.enabled and x <= pos[0] < x + w and y <= pos[1] < y + h

    def draw(self, surface, font, mouse=(-1, -1), pressed=False, focused=False) -> None:
        import pygame

        if self.variant == "hit":  # click target drawn by its owner
            return
        hover = self.hit(mouse)
        if pressed and self.enabled:  # the press sinks the control by a pixel
            self.rect = (self.rect[0], self.rect[1] + 1, self.rect[2], self.rect[3])
        x, y, w, h = self.rect
        if self.variant == "row":  # a whole clickable list row: only a hover hint
            if hover:
                pygame.draw.rect(surface, RULE, self.rect, 1, border_radius=RADIUS)
            return
        fill, border, text = None, RULE, INK
        if not self.enabled:
            fill, border, text = None, RULE, INK_3
        elif self.variant == "primary":
            fill = ACCENT_HOVER if hover else ACCENT
            border, text = fill, ACCENT_INK
        elif self.variant == "danger":
            fill = RAISED if hover else None
            border, text = DANGER, DANGER
        elif self.variant == "quiet":
            border, text = None, INK if hover else INK_2
        else:
            fill = RULE if hover else RAISED
        if fill is not None:
            pygame.draw.rect(surface, fill, self.rect, border_radius=RADIUS)
        if border is not None:
            pygame.draw.rect(surface, border, self.rect, 1, border_radius=RADIUS)
        label = font.render(self.label, True, text)
        lx = x + (w - label.get_width()) // 2
        ly = y + (h - label.get_height()) // 2
        surface.blit(label, (lx, ly))
        if focused and self.enabled:  # keyboard focus: instant, 2 px, accent
            ring = (x - 3, y - 3, w + 6, h + 6)
            pygame.draw.rect(surface, FOCUS, ring, 2, border_radius=RADIUS + 2)
        if self.variant == "quiet" and hover and self.enabled:
            base = ly + label.get_height()
            pygame.draw.line(surface, text, (lx, base), (lx + label.get_width(), base))


def button_width(font, label: str, pad: int = 2 * SPACE_MD) -> int:
    return font.size(label)[0] + pad


def fit(font, text: str, width: int) -> str:
    """Shorten text with an ellipsis so it fits in width pixels."""
    if font.size(text)[0] <= width:
        return text
    while text and font.size(text + "…")[0] > width:
        text = text[:-1]
    return text.rstrip() + "…"


def draw_text(surface, font, text, pos, colour=INK, align="left", width=None) -> int:
    """Draw one line, right-aligned at pos when asked. Returns the drawn width."""
    if width is not None:
        text = fit(font, text, width)
    image = font.render(text, True, colour)
    x, y = pos
    if align == "right":
        x -= image.get_width()
    surface.blit(image, (x, y))
    return image.get_width()


def rule(surface, x: int, y: int, w: int, colour=RULE) -> None:
    import pygame

    pygame.draw.line(surface, colour, (x, y), (x + w, y))


def panel(surface, rect, colour=PANEL) -> None:
    import pygame

    pygame.draw.rect(surface, colour, rect, border_radius=RADIUS)


def dot(surface, colour, centre, radius: int = 5) -> None:
    import pygame

    pygame.draw.circle(surface, colour, centre, radius)


def badge(surface, font, text: str, colour, pos) -> int:
    """A status: coloured dot plus label. Returns the width used."""
    x, y = pos
    dot(surface, colour, (x + 4, y + font.get_height() // 2), 4)
    return 14 + draw_text(surface, font, text, (x + 14, y), colour)


def swatch(surface, colour_hex: str, rect) -> None:
    import pygame

    pygame.draw.rect(surface, colour_hex, rect, border_radius=2)
    pygame.draw.rect(surface, INK_2, rect, 1, border_radius=2)


def share_bar(surface, rect, home_share: float, home_hex: str, away_hex: str) -> None:
    """Two-sided bar: home share from the left, away share from the right."""
    import pygame

    x, y, w, h = rect
    split = x + round(w * home_share)
    pygame.draw.rect(surface, home_hex, (x, y, max(0, split - x), h))
    pygame.draw.rect(surface, away_hex, (split, y, max(0, x + w - split), h))
    pygame.draw.line(surface, PAPER, (split, y), (split, y + h - 1), 2)


def wrap(font, text: str, width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if font.size(candidate)[0] <= width or not line:
            line = candidate
        else:
            lines.append(line)
            line = word
    return lines + ([line] if line else [])


@dataclass
class TextInput:
    """Single-line text field: typing, backspace, paste and Enter to submit."""

    text: str = ""
    placeholder: str = ""
    masked: bool = False
    focused: bool = True

    def display_text(self) -> str:
        return "•" * len(self.text) if self.masked else self.text

    def handle(self, event, paste=None) -> str | None:
        import pygame

        if event.type == pygame.TEXTINPUT:
            self.text += event.text
        elif event.type == pygame.KEYDOWN:
            command = getattr(event, "mod", 0) & (pygame.KMOD_META | pygame.KMOD_CTRL)
            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                return "submit"
            if event.key == pygame.K_BACKSPACE:
                if command:
                    self.text = ""
                else:
                    self.text = self.text[:-1]
            elif event.key == pygame.K_v and command:
                pasted = (paste or clipboard_text)() or ""
                if self.masked:  # keys never contain whitespace
                    self.text += "".join(pasted.split())
                else:  # one line: newlines become spaces, a trailing one is dropped
                    self.text += (
                        pasted.replace("\r", "").rstrip("\n").replace("\n", " ")
                    )
        return None

    def draw(self, surface, font, rect) -> None:
        import time

        import pygame

        x, y, w, h = rect
        pygame.draw.rect(surface, RAISED, rect, border_radius=RADIUS)
        pygame.draw.rect(
            surface, ACCENT if self.focused else RULE, rect, 1, border_radius=RADIUS
        )
        inner = w - 2 * SPACE_MD
        ty = y + (h - font.get_height()) // 2
        if not self.text:
            draw_text(
                surface, font, self.placeholder, (x + SPACE_MD, ty), INK_3, width=inner
            )
            caret_x = x + SPACE_MD
        else:
            shown = self.display_text()
            while shown and font.size(shown)[0] > inner - 4:
                shown = shown[1:]  # keep the end of long text visible
            caret_x = x + SPACE_MD + draw_text(surface, font, shown, (x + SPACE_MD, ty))
        if self.focused and int(time.monotonic() * 2) % 2 == 0:
            pygame.draw.line(
                surface, INK, (caret_x + 1, ty), (caret_x + 1, ty + font.get_height())
            )


def clipboard_text() -> str:
    try:
        import pygame

        if not pygame.scrap.get_init():
            pygame.scrap.init()
        return pygame.scrap.get_text() or ""
    except Exception:
        return ""


def icon(surface, name: str, centre, colour, size: int = 22) -> None:
    """Small line icons for the navigation rail, drawn from primitives."""
    import pygame

    cx, cy = centre
    half = size // 2
    if name == "library":  # 2 x 2 tiles
        g = size // 2 - 2
        for dx in (-g - 1, 1):
            for dy in (-g - 1, 1):
                pygame.draw.rect(
                    surface, colour, (cx + dx, cy + dy, g, g), 2, border_radius=2
                )
    elif name == "live":  # record dot in a ring
        pygame.draw.circle(surface, colour, centre, half, 2)
        pygame.draw.circle(surface, colour, centre, half // 2)
    elif name == "stats":  # three bars
        w = max(3, size // 6)
        for i, frac in enumerate((0.45, 0.9, 0.65)):
            bh = round(size * frac)
            pygame.draw.rect(
                surface,
                colour,
                (cx - half + i * (w + 4) + 1, cy + half - bh, w, bh),
                border_radius=1,
            )
    elif name == "ai":  # speech bubble with dots
        pygame.draw.rect(
            surface,
            colour,
            (cx - half, cy - half + 2, size, size - 6),
            2,
            border_radius=5,
        )
        pygame.draw.polygon(
            surface,
            colour,
            [(cx - 4, cy + half - 5), (cx - 8, cy + half + 1), (cx + 1, cy + half - 5)],
        )
        for dx in (-5, 0, 5):
            pygame.draw.circle(surface, colour, (cx + dx, cy - 1), 2)
    elif name == "pitch":  # the brand mark: a pitch outline
        w, h = size + 10, size
        pygame.draw.rect(
            surface, colour, (cx - w // 2, cy - h // 2, w, h), 2, border_radius=2
        )
        pygame.draw.line(surface, colour, (cx, cy - h // 2), (cx, cy + h // 2 - 1), 2)
        pygame.draw.circle(surface, colour, centre, h // 4, 2)


def chip(surface, font, text: str, colour, pos) -> int:
    """Status pill: tinted outline, coloured dot and label. Returns its width."""
    import pygame

    x, y = pos
    w = font.size(text)[0] + 26
    h = font.get_height() + 8
    pygame.draw.rect(surface, RAISED, (x, y, w, h), border_radius=h // 2)
    pygame.draw.rect(surface, colour, (x, y, w, h), 1, border_radius=h // 2)
    pygame.draw.circle(surface, colour, (x + 10, y + h // 2), 3)
    draw_text(surface, font, text, (x + 18, y + 4), INK)
    return w


def duration(seconds: float) -> str:
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    return (
        f"{hours}:{rest // 60:02d}:{rest % 60:02d}"
        if hours
        else f"{rest // 60:02d}:{rest % 60:02d}"
    )


def file_size(n: int) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.1f} MB"
