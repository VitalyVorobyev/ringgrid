#!/usr/bin/env python3
"""Generate/check the typing stub of the ringgrid Python package.

``python/ringgrid/_api.pyi`` is the public API of ``python/ringgrid/_api.py``
(what its ``__all__`` lists) without the bodies. It is derived from the source,
so neither this script nor its ``--check`` needs the built extension;
``tests/test_typing_artifacts.py`` compares the stub with the imported package.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "python" / "ringgrid" / "_api.py"
OUTPUT = SOURCE.with_suffix(".pyi")
HEADER = """\
# Generated from _api.py by tools/generate_typing_artifacts.py. Do not edit.
from __future__ import annotations

"""
ELLIPSIS = ast.Constant(...)


def is_public(name: str) -> bool:
    return not name.startswith("_") or name in ("__init__", "__post_init__")


def stub_function(node: ast.FunctionDef) -> ast.FunctionDef:
    node.body = [ast.Expr(ELLIPSIS)]
    node.args.defaults = [ELLIPSIS for _ in node.args.defaults]
    node.args.kw_defaults = [None if d is None else ELLIPSIS for d in node.args.kw_defaults]
    return node


def stub_attribute(node: ast.AnnAssign) -> ast.AnnAssign:
    annotation = node.annotation
    if isinstance(annotation, ast.Subscript) and isinstance(annotation.value, ast.Name):
        if annotation.value.id == "_Setting":  # a DetectConfig attribute of the inner type
            node.annotation, node.value = annotation.slice, None
        if annotation.value.id == "ClassVar":
            node.value = None
    if node.value is not None:
        node.value = ELLIPSIS
    return node


def stub_class(node: ast.ClassDef) -> ast.ClassDef:
    body: list[ast.stmt] = []
    for item in node.body:
        if isinstance(item, ast.FunctionDef) and is_public(item.name):
            body.append(stub_function(item))
        elif isinstance(item, ast.AnnAssign):
            body.append(stub_attribute(item))
        elif isinstance(item, ast.Assign):  # enum members and __slots__
            body.append(item)
    node.body = body or [ast.Expr(ELLIPSIS)]
    return node


def stub_statement(node: ast.stmt) -> ast.stmt:
    if isinstance(node, ast.ClassDef):
        return stub_class(node)
    if isinstance(node, ast.FunctionDef):
        return stub_function(node)
    if isinstance(node, ast.Assign) and names_defined(node) == ["__version__"]:
        return ast.AnnAssign(ast.Name("__version__"), ast.Name("str"), None, 1)
    return node


def names_defined(node: ast.stmt) -> list[str]:
    if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
        return [node.name]
    if isinstance(node, ast.Assign):
        return [t.id for t in node.targets if isinstance(t, ast.Name)]
    return []


def names_used(node: ast.stmt) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def generate() -> str:
    module = ast.parse(SOURCE.read_text(encoding="utf-8"))
    defined = {name: node for node in module.body for name in names_defined(node)}
    public = ast.literal_eval(defined["__all__"].value)  # type: ignore[attr-defined]

    # The public names, and what their signatures refer to.
    stubs: dict[str, ast.stmt] = {}
    pending = ["__all__", *public]
    while pending:
        name = pending.pop()
        if name in defined and name not in stubs:
            stubs[name] = stub_statement(defined[name])
            pending.extend(names_used(stubs[name]))
    used = set().union(*(names_used(node) for node in stubs.values()))

    lines = []
    for node in module.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if getattr(node, "level", 0) or getattr(node, "module", None) == "__future__":
                continue
            node.names = [a for a in node.names if (a.asname or a.name) in used]
            if node.names:
                lines.append(ast.unparse(node))
    for name in defined:
        if name in stubs:
            lines.append(ast.unparse(ast.fix_missing_locations(stubs[name])))
    text = re.sub(r":\n +\.\.\.$", ": ...", "\n\n".join(lines), flags=re.MULTILINE)
    return f"{HEADER}{text}\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the stub is out of date")
    args = parser.parse_args()

    expected = generate()
    if args.check:
        current = OUTPUT.read_text(encoding="utf-8") if OUTPUT.exists() else ""
        # Compared as syntax trees: the layout ast.unparse gives depends on
        # the Python version.
        if ast.dump(ast.parse(current)) != ast.dump(ast.parse(expected)):
            print(f"{OUTPUT} is out of date, run: python {Path(__file__)}", file=sys.stderr)
            return 1
        print("typing artifacts are up to date")
        return 0

    OUTPUT.write_text(expected, encoding="utf-8")
    print(f"wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
