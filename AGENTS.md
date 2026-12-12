# ringgrid — agent notes

`ringgrid` is a pure-Rust detector for ring calibration targets (hex or rect
lattice; coded, plain or sparse coded rings) with Python, WebAssembly and C/C++
bindings.

Read these first; they are the single source of truth and are kept current:

- [`.claude/CLAUDE.md`](.claude/CLAUDE.md) — engineering principles, module
  layout, pipeline stages, public API tiers, versioning, feature flags and
  decision-making rules.
- [`docs/development.md`](docs/development.md) — setup, repository map, daily
  workflows, the checks CI runs, the regression gate and the documentation
  rules.

Before wrapping up a change, run at least:

```sh
cargo fmt --all
cargo clippy --all-targets --all-features -- -D warnings
cargo test --workspace
.venv/bin/python tools/ci/maintainability_guardrails.py --check static
```

and, when touching `crates/ringgrid-py/`,
`.venv/bin/python -m pytest crates/ringgrid-py/tests -q`.
