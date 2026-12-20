import json

from pitch_replay.app import worker
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import save_clip


def test_worker_writes_stats_after_extract(tmp_path, monkeypatch, capsys):
    calls = []

    def fake_main(argv):
        calls.append(argv)
        save_clip(synthetic_clip(), tmp_path / "tracking")
        return 0

    monkeypatch.setattr(worker, "cli_main", fake_main)
    code = worker.main(
        ["v.mp4", "c.json", str(tmp_path / "tracking"), str(tmp_path / "s.json")]
    )
    assert code == 0
    assert calls == [
        [
            "extract",
            "v.mp4",
            "-o",
            str(tmp_path / "tracking"),
            "--calibration",
            "c.json",
        ]
    ]
    stats = json.loads((tmp_path / "s.json").read_text())
    assert "possession_frames" in stats
    assert "stats: 1/1" in capsys.readouterr().out


def test_worker_stops_on_extract_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "cli_main", lambda argv: 2)
    code = worker.main(
        ["v.mp4", "c.json", str(tmp_path / "t"), str(tmp_path / "s.json")]
    )
    assert code == 2 and not (tmp_path / "s.json").exists()
