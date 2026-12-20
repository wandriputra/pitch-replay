from pathlib import Path

import pitch_replay.app.home as home
from pitch_replay.cli import main


def test_no_subcommand_and_home_open_menu(monkeypatch):
    calls = []
    monkeypatch.setattr(home, "run_home", lambda root: calls.append(root))
    assert main([]) == 0
    assert main(["home"]) == 0
    assert calls == [Path.cwd(), Path.cwd()]
