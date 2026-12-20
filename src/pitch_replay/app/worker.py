"""Subprocess entry: extract one chunk, then write its team-level stats.

python -m pitch_replay.app.worker VIDEO CALIBRATION OUT_DIR STATS_JSON
"""

import json
import os
import sys
from pathlib import Path

from ..cli import main as cli_main


def main(argv: list[str] | None = None) -> int:
    video, calibration, out_dir, stats_json = argv if argv is not None else sys.argv[1:]
    code = cli_main(["extract", video, "-o", out_dir, "--calibration", calibration])
    if code:
        return code
    from ..tracking import load_clip
    from .aggregate import chunk_stats

    print("stats: 0/1", flush=True)
    stats = chunk_stats(load_clip(Path(out_dir)))
    target = Path(stats_json)
    temp = target.with_suffix(target.suffix + ".tmp")
    temp.write_text(json.dumps(stats, indent=2))
    os.replace(temp, target)
    print("stats: 1/1", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
