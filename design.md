# Design — pitch-replay

The locked design system for the desktop app (pygame menu, viewer, dashboard
and calibration window). Every screen follows it; change this file before
changing the system. Source of truth for values: `src/pitch_replay/app/ui.py`.

## Genre
Modern-minimal, technical tone: an analyst's working tool, dense but calm.

## Shell
- Navigation rail on the left (88 px): brand mark, then Pustaka · Live ·
  Statistik · AI. The active item has a 3 px accent bar and a raised fill.
- Status bar at the bottom (30 px): background work on the left (recording,
  extract stage and queue), the AI provider on the right.
- Page header (64 px): page title in display caps on the left, actions on the
  right; primary action rightmost, "Kembali" as a quiet button.
- The viewer has its own transport bar (52 px): Kembali, −5s, Putar/Jeda,
  +5s, clock, seek bar (click or drag), speed.

## Colour (OKLCH, rendered to sRGB in ui.py)
- paper `oklch(17% 0.015 255)` · panel `oklch(21% 0.018 255)` · raised
  `oklch(26% 0.02 255)` · rule `oklch(33% 0.025 255)`
- ink `oklch(94% 0.006 250)` · ink-2 `oklch(69% 0.02 255)` · ink-3
  `oklch(52% 0.022 255)`
- accent `oklch(90% 0.2 125)` electric lime — primary actions, focus ring,
  "needs your attention", seek progress. One accent only.
- ok `oklch(80% 0.12 175)` teal · danger `oklch(68% 0.17 25)`
- Team colours always come from the clip (measured kits, lifted for contrast).
  The pitch keeps its green: it is a pitch, not chrome.

## Typography
- Display: DIN Condensed (bold, upper case for titles and card labels).
- Body: Helvetica Neue regular; bold for names and table headers.
- Numbers, times, sizes: SF Mono (Menlo fallback), right-aligned in tables.
- No italic headings.

## Components
- Buttons: primary (accent fill), secondary (raised fill), danger (red
  outline), quiet (text, underline on hover). States: hover, pressed (sinks
  1 px), disabled (ink-3), keyboard focus (2 px accent ring, Tab / Enter).
- Status chips: pill with coloured dot and outline (Terkalibrasi, Hasil siap,
  Extract berjalan). Words, not check glyphs.
- Tables: hairline rules between rows, small ink-3 column labels.
- Key-figure tiles: label, home value with swatch, away value with swatch;
  possession adds a two-colour share bar.
- Spacing on a 4 pt scale (4 · 8 · 16 · 24 · 32); radius 4.

## Motion
None beyond state changes; the viewer only redraws when something changed.
