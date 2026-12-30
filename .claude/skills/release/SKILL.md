---
name: release
description: Cut a ringgrid release - version bump, checks, tag, publishing to crates.io, PyPI and npm, vcpkg hash, verification. Use when the user asks to release or bump the version.
---

# Release

Publishing cannot be undone. Release only when the user asked for it.

## 1. Bump (in the release PR)

`X.Y.Z` lives in more places than cargo can inherit, because the binding crates are outside the workspace:

```sh
OLD=0.21.0 NEW=X.Y.Z
sed -i '' "s/$OLD/$NEW/" Cargo.toml crates/ringgrid-{py,wasm,c}/Cargo.toml crates/ringgrid-py/pyproject.toml \
  crates/ringgrid-c/CMakeLists.txt crates/ringgrid-c/vcpkg/vcpkg.json
# Minor bump only: the `ringgrid = { path, version = "X.Y" }` lines of the cli, py, wasm and c crates,
# and the install line in crates/ringgrid/README.md.
sed -i '' -E 's/SHA512 [0-9a-f]{128}/SHA512 0/' crates/ringgrid-c/vcpkg/portfile.cmake
for d in . crates/ringgrid-{py,wasm,c}; do (cd $d && cargo update --workspace); done
git grep -n "$OLD" -- '*.toml' '*.json' '*.txt' '*.cmake' '*.md' ':!CHANGELOG.md' ':!docs/migrations'
```

- `cargo update --workspace` only: a plain `cargo update` pulls in unreviewed dependencies.
- `CHANGELOG.md`: move Unreleased under `## [X.Y.Z] - <date>`. Write it for users: what they notice, what they must change.
- Breaking release: `docs/migrations/<old>-to-<new>.md` and its line in that folder's README.
- The hash stays `0` until the tag exists; the port then fails with the expected hash instead of a stale one.

## 2. Check

```sh
tools/ci/check.sh all && tools/ci/check.sh gate
cargo publish -p ringgrid --dry-run --allow-dirty
```

Merge the PR when every CI check is green.

## 3. Tag

```sh
git switch main && git pull --ff-only
git tag -a vX.Y.Z -m "ringgrid X.Y.Z" && git push origin vX.Y.Z
```

The tag starts the crates.io, PyPI, npm and GitHub-release workflows. A macOS wheel job cancelled with "not acquired by
Runner" stops the PyPI upload: `gh run rerun <id> --failed`.

## 4. vcpkg hash (a PR of its own)

```sh
curl -fsSL https://github.com/VitalyVorobyev/ringgrid/archive/vX.Y.Z.tar.gz | shasum -a 512
```

Put it in place of the `0` in `crates/ringgrid-c/vcpkg/portfile.cmake`.

## 5. Verify what was published

Install each package fresh, outside the repo: `cargo install ringgrid --version X.Y.Z --features cli --locked --root <tmp>`,
the wheel in a new venv, `npm i @vitavision/ringgrid@X.Y.Z`. Detect `testdata/target_3_split_00.png` against
`testdata/board_ringgrid.json` with each, **in the same scale mode** (the CLI defaults to adaptive, the libraries to
a fixed prior): same IDs, centres within about 0.01 px. Report versions and marker counts.
