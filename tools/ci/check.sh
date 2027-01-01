#!/usr/bin/env bash
# Run the checks CI runs, locally, with one line of output per step.
#
#   tools/ci/check.sh [rust] [docs] [python] [wasm] [c] [gate] [all]
#
# No argument: rust and docs. `all`: everything except the gate. `gate`: the
# accuracy regression gate. Full output of each step: tools/out/check/<step>.txt.
# `all` runs the workspace and the binding crates side by side: they build into
# different target folders.
set -uo pipefail
cd "$(dirname "$0")/../.."
LOG=tools/out/check
PY="$PWD/.venv/bin/python"
mkdir -p "$LOG"
rm -f "$LOG"/*.failed

step() { # step <name> <command...>
  local name=$1 start=$SECONDS
  shift
  if "$@" >"$LOG/$name.txt" 2>&1; then
    printf 'ok    %4ds  %s\n' $((SECONDS - start)) "$name"
  else
    printf 'FAIL  %4ds  %s  (%s)\n' $((SECONDS - start)) "$name" "$LOG/$name.txt"
    tail -n 15 "$LOG/$name.txt" | sed 's/^/        /'
    touch "$LOG/$name.failed"
  fi
}

excluded_crate() { # fmt and clippy of a crate outside the workspace
  step "$1-fmt" cargo fmt --manifest-path "crates/ringgrid-$1/Cargo.toml" --all --check
  step "$1-clippy" cargo clippy --manifest-path "crates/ringgrid-$1/Cargo.toml" --all-targets -- -D warnings
}

python_build() {
  step py-build env VIRTUAL_ENV="$PWD/.venv" .venv/bin/maturin develop -m crates/ringgrid-py/Cargo.toml --release
}

run_rust() {
  step fmt cargo fmt --all --check
  step clippy cargo clippy --workspace --all-targets --all-features -- -D warnings
  step guardrails python3 tools/ci/maintainability_guardrails.py
  step schemas cargo xtask emit-schemas --check
  # Release: the golden snapshots are skipped in debug builds.
  step tests cargo test --workspace --all-targets --all-features --release
  # `-p ringgrid` alone is the only build without the `parallel` feature.
  step golden-sequential cargo test --release -p ringgrid --test golden_entry_points
  step tests-no-default cargo test -p ringgrid --no-default-features --release
}

run_docs() {
  step user-docs python3 tools/ci/maintainability_guardrails.py --check-user-docs
  step doc-links python3 tools/ci/maintainability_guardrails.py --check-doc-links
  step research python3 research/check.py
  step rustdoc env RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps
  step doctests cargo test --doc --workspace
  step book mdbook build book
}

run_python() {
  excluded_crate py
  step py-typing "$PY" crates/ringgrid-py/tools/generate_typing_artifacts.py --check
  python_build
  step py-tests "$PY" -m pytest crates/ringgrid-py/tests -q
  step tools-tests "$PY" -m pytest tools/tests -q
}

run_wasm() {
  excluded_crate wasm
  step wasm-tests cargo test --manifest-path crates/ringgrid-wasm/Cargo.toml
  step wasm-node wasm-pack test --node --release crates/ringgrid-wasm
  step wasm-build wasm-pack build crates/ringgrid-wasm --target web --release
}

run_c() {
  excluded_crate c
  step c-header bash -c 'cbindgen --config crates/ringgrid-c/cbindgen.toml crates/ringgrid-c | diff -u crates/ringgrid-c/include/ringgrid.h -'
  step c-tests cargo test --manifest-path crates/ringgrid-c/Cargo.toml --release
}

run_gate() {
  step gate-build cargo build --release
  python_build
  for bench in reference distortion blur2 target_matrix; do
    step "gate-$bench" bash "tools/run_${bench}_benchmark.sh" &
  done
  wait
  # On its own: its report holds runtimes.
  if [ -d data/rtv3d_0 ]; then
    step gate-rtv3d "$PY" tools/run_rtv3d_eval.py
  else
    echo "skip         gate-rtv3d  (no data/rtv3d_0)"
  fi
  step gate-baseline "$PY" tools/ci/check_regression_baseline.py
  tail -n 1 "$LOG/gate-baseline.txt"
}

run_scopes() {
  for scope in "$@"; do "run_$scope"; done
}

[ $# -eq 0 ] && set -- rust docs
for scope in "$@"; do
  case $scope in
    rust | docs | python | wasm | c | gate) ;;
    all) [ $# -eq 1 ] || { echo "all takes no other scope" >&2; exit 2; } ;;
    *) echo "unknown scope: $scope" >&2; exit 2 ;;
  esac
done

if [ "$*" = all ]; then
  run_scopes rust docs &
  run_scopes c wasm python &
  wait
else
  run_scopes "$@"
fi

if ls "$LOG"/*.failed >/dev/null 2>&1; then
  echo "failed: $(cd "$LOG" && ls ./*.failed | sed 's|^\./||; s|\.failed$||' | tr '\n' ' ')"
  exit 1
fi
echo "all passed"
