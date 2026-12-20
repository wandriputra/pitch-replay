from pitch_replay.app.markdown import parse_blocks, parse_inline


def test_inline_bold_code_and_italic_markers_are_removed():
    spans = parse_inline("Pemain **#19** lari `13 m` dan *cepat*")
    assert spans == [
        ("Pemain ", "normal"),
        ("#19", "bold"),
        (" lari ", "normal"),
        ("13 m", "code"),
        (" dan cepat", "normal"),  # italic is shown plain, merged with its neighbours
    ]


def test_blocks_headings_lists_rules_and_paragraphs():
    text = "# Judul\n\n## Sub\nTeks biasa\nlanjut\n\n- satu\n- **dua**\n1. pertama\n---\nakhir"
    kinds = [b[0] for b in parse_blocks(text)]
    assert kinds == ["h1", "h2", "p", "li", "li", "li", "hr", "p"]
    blocks = parse_blocks(text)
    assert blocks[2][1] == [("Teks biasa lanjut", "normal")]
    assert blocks[3][2] == "•" and blocks[5][2] == "1."
    assert blocks[4][1] == [("dua", "bold")]


def test_tables_become_rows_of_cells_without_the_separator():
    text = "| Metrik | Home | Away |\n|---|---|---|\n| Penguasaan | 0,17 | **0,83** |"
    ((kind, rows),) = parse_blocks(text)
    assert kind == "table"
    assert [[c[0][0] for c in row] for row in rows] == [
        ["Metrik", "Home", "Away"],
        ["Penguasaan", "0,17", "0,83"],
    ]
    assert rows[1][2] == [("0,83", "bold")]


def test_fenced_code_is_kept_verbatim():
    blocks = parse_blocks("```\na  b\n  c\n```")
    assert blocks == [("code", ["a  b", "  c"])]
