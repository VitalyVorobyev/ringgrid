"""The committed stub matches the source and the imported package."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

GENERATOR = Path(__file__).resolve().parents[1] / "tools" / "generate_typing_artifacts.py"


def _run(*args: str | Path) -> None:
    done = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


def test_stub_is_up_to_date() -> None:
    _run(GENERATOR, "--check")


def test_stub_matches_the_runtime(tmp_path: Path) -> None:
    pytest.importorskip("mypy")
    # typeshed gives `(str, Enum)` classes the constructor of `str`.
    allowlist = tmp_path / "allowlist.txt"
    allowlist.write_text(r"ringgrid\._api\.(CircleRefinementMethod|DetectionFrame)\.__new__")
    _run("-m", "mypy.stubtest", "ringgrid", "--concise", "--allowlist", allowlist)
