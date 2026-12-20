"""The small Markdown subset chat models use, parsed for the pygame chat.

Blocks: headings, paragraphs, bullet and numbered list items, tables, rules
and fenced code. Inline: **bold**, `code`, *italic* (shown plain).
"""

import re

_INLINE = re.compile(r"(\*\*[^*]+\*\*|__[^_]+__|`[^`]+`|\*[^*\s][^*]*\*)")
_BULLET = re.compile(r"^(\s*)[-*+]\s+(.*)$")
_NUMBERED = re.compile(r"^(\s*)(\d+[.)])\s+(.*)$")
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*$")
_RULE = re.compile(r"^\s*([-*_])(\s*\1){2,}\s*$")
_TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def parse_inline(text: str) -> list[tuple[str, str]]:
    spans = []
    for part in _INLINE.split(text):
        if not part:
            continue
        if part.startswith(("**", "__")) and len(part) > 4:
            spans.append((part[2:-2], "bold"))
        elif part.startswith("`") and len(part) > 2:
            spans.append((part[1:-1], "code"))
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            spans.append((part[1:-1], "normal"))
        else:
            spans.append((part, "normal"))
    merged = []  # join neighbours of the same style
    for text_, style in spans:
        if merged and merged[-1][1] == style:
            merged[-1] = (merged[-1][0] + text_, style)
        else:
            merged.append((text_, style))
    return merged


def _cells(line: str) -> list[list[tuple[str, str]]]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [parse_inline(cell.strip()) for cell in line.split("|")]


def parse_blocks(text: str) -> list[tuple]:
    """("h1".."h3", spans) · ("p", spans) · ("li", spans, marker, level)
    · ("table", rows) · ("hr",) · ("code", lines)."""
    blocks, paragraph = [], []
    lines = text.replace("\r", "").split("\n")

    def flush():
        if paragraph:
            blocks.append(("p", parse_inline(" ".join(paragraph))))
            paragraph.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("```"):
            flush()
            code = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            blocks.append(("code", code))
        elif not stripped:
            flush()
        elif stripped.startswith("|") and stripped.count("|") >= 2:
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                if not _TABLE_SEPARATOR.match(lines[i]):
                    rows.append(_cells(lines[i]))
                i += 1
            blocks.append(("table", rows))
            continue
        elif _RULE.match(stripped):
            flush()
            blocks.append(("hr",))
        elif m := _HEADING.match(stripped):
            flush()
            level = min(3, len(m.group(1)))
            blocks.append((f"h{level}", parse_inline(m.group(2))))
        elif m := _BULLET.match(line):
            flush()
            blocks.append(("li", parse_inline(m.group(2)), "•", len(m.group(1)) // 2))
        elif m := _NUMBERED.match(line):
            flush()
            blocks.append(
                ("li", parse_inline(m.group(3)), m.group(2), len(m.group(1)) // 2)
            )
        else:
            paragraph.append(stripped)
        i += 1
    flush()
    return blocks
