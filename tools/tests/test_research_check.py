from __future__ import annotations

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "research_check", REPO_ROOT / "research" / "check.py"
)
research_check = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(research_check)

HEADER = "    Claim: C3, C4\n    Status: diagnostic\n    Commit: 732a2fe8, radsym 9d42db8\n"


def _wiki(root: Path) -> Path:
    research = root / "research"
    for name, text in {
        "README.md": "[e01](experiments/e01-one/README.md) [q](questions/c1.md#top)\n",
        "questions/c1.md": "[back](../README.md) [web](https://example.org/x)\n",
        "experiments/e01-one/README.md": HEADER,
    }.items():
        path = research / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return research


def _append(path: Path, text: str) -> None:
    path.write_text(path.read_text(encoding="utf-8") + text, encoding="utf-8")


def test_consistent_wiki_passes(tmp_path: Path) -> None:
    assert research_check.check(_wiki(tmp_path)) == []


def test_links(tmp_path: Path) -> None:
    research = _wiki(tmp_path)
    (tmp_path.parent / "outside.md").write_text("", encoding="utf-8")
    _append(
        research / "questions/c1.md",
        "[a](gone.md) [b](../../../outside.md) `[c](code.md)`\n",
    )
    assert research_check.check(research) == [
        "research/questions/c1.md: dead link: gone.md",
        "research/questions/c1.md: link leaves the repository: ../../../outside.md",
    ]


def test_header(tmp_path: Path) -> None:
    research = _wiki(tmp_path)
    readme = research / "experiments/e01-one/README.md"
    readme.write_text("    Claim: C9\n    Status: diagnostic\n", encoding="utf-8")
    assert research_check.check(research) == [
        "research/experiments/e01-one/README.md: invalid 'Claim: C9'",
        "research/experiments/e01-one/README.md: no 'Commit:' line",
    ]
    readme.write_text(
        "    Claim: C1\n    Status: planned\n    Commit: none\n", encoding="utf-8"
    )
    assert research_check.check(research) == []


def test_index_and_language(tmp_path: Path) -> None:
    research = _wiki(tmp_path)
    (research / "experiments/e02-two").mkdir()
    _append(
        research / "questions/c1.md", "`\u043a\u043e\u0434` \u0442\u0435\u043a\u0441\u0442\n"
    )
    (research / "questions/c2.md").write_text("new\n", encoding="utf-8")
    assert research_check.check(research) == [
        "research/questions/c1.md: Cyrillic text: \u0442\u0435\u043a\u0441\u0442",
        "research/experiments/e02-two: no README.md",
        "research/experiments/e02-two: not linked from research/README.md",
        "research/questions/c2.md: not linked from research/README.md",
    ]
