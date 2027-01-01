#!/usr/bin/env python3
"""Check that the research wiki hangs together. Standard library only.

Links in every Markdown file lead to files of this repository; every
experiments/eNN-* folder has a README with a valid header; the index links every
experiment and every question; all text is in English.
"""

import re
import sys
from pathlib import Path

CODE_RE = re.compile(r"^```.*?^```|`[^`\n]*`", re.DOTALL | re.MULTILINE)
LINK_RE = re.compile(r"\]\(<?([^)\s>#]+)[^)\n]*\)")
CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
EXPERIMENT_RE = re.compile(r"e\d\d-")
COMMIT = r"[0-9a-f]{7,40}\b.*"
HEADER = {
    "Claim": r"C[1-5](, C[1-5])*|background",
    "Status": r"settled|diagnostic|planned",
    "Commit": COMMIT,
}


def links(path: Path) -> list[str]:
    """Relative link targets outside code."""
    text = CODE_RE.sub("", path.read_text(encoding="utf-8"))
    return [link for link in LINK_RE.findall(text) if ":" not in link]


def check_header(readme: Path) -> list[str]:
    text = readme.read_text(encoding="utf-8")
    found = {
        key: m[1].strip() if (m := re.search(rf"^ *{key}:(.*)$", text, re.M)) else None
        for key in HEADER
    }
    rules = dict(HEADER)
    if found["Status"] == "planned":  # no result yet, so no commit either
        rules["Commit"] = f"none|{COMMIT}"
    errors = []
    for key, rule in rules.items():
        if found[key] is None:
            errors.append(f"no '{key}:' line")
        elif not re.fullmatch(rule, found[key]):
            errors.append(f"invalid '{key}: {found[key]}'")
    return errors


def check(research: Path) -> list[str]:
    repo = research.parent.resolve()
    errors = []

    def report(path: Path, message: str) -> None:
        errors.append(f"{path.relative_to(research.parent)}: {message}")

    for page in sorted(research.rglob("*.md")):
        for link in links(page):
            target = (page.parent / link).resolve()
            if not target.is_relative_to(repo):
                report(page, f"link leaves the repository: {link}")
            elif not target.exists():
                report(page, f"dead link: {link}")
        prose = CODE_RE.sub("", page.read_text(encoding="utf-8"))
        if m := CYRILLIC_RE.search(prose):
            report(page, f"Cyrillic text: {prose[m.start() :].splitlines()[0][:40]}")

    index = research / "README.md"
    if not index.exists():
        return [*errors, "research/README.md: missing"]
    indexed = {(research / link).resolve() for link in links(index)}
    for folder in sorted((research / "experiments").glob("e*")):
        if not (folder.is_dir() and EXPERIMENT_RE.match(folder.name)):
            continue
        readme = folder / "README.md"
        if readme.exists():
            for message in check_header(readme):
                report(readme, message)
        else:
            report(folder, "no README.md")
        if not indexed & {folder.resolve(), readme.resolve()}:
            report(folder, "not linked from research/README.md")
    for page in sorted((research / "questions").glob("*.md")):
        if page.resolve() not in indexed:
            report(page, "not linked from research/README.md")
    return errors


if __name__ == "__main__":
    problems = check(Path(__file__).resolve().parent)
    print(*problems, f"[research] {len(problems)} problem(s)", sep="\n")
    sys.exit(bool(problems))
