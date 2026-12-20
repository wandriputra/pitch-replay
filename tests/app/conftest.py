"""App tests reuse the generated broadcast fixture from the extract tests."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "extract"))
