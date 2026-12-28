# avkit agent guide

Media crates used by other projects, barm/adbreak among them, as git dependencies pinned by rev (a change reaches
them only when their pin moves). avkit depends on none of them. This repository is public: don't mention private
projects, hosts or paths in code, docs or commit messages.

- One job per crate; new self-contained functionality gets its own crate.
- `unsafe`: the pure crates and those built on the others (`mpegts`, `captions`, `fmp4`, `fmp4-scan`, `fmp4-shrink`, `video-compare`) `#![forbid(unsafe_code)]`. FFI to Apple's
  frameworks lives only in `apple-media` (`vt.rs`, `at.rs`), `metal-deinterlace` and `apple-coreml`, and to Netflix's libvmaf only in `vmaf`.
- `vmaf` compiles libvmaf from source, so the workspace's checks need Meson, Ninja and `xxd` on the PATH. Meson and Ninja come from
  `flake.nix`: `scripts/check.sh` finds them itself, and `nix develop` opens a shell with them. Only `video-compare`
  depends on `vmaf`: keep it out of the crates other projects build.
- Test fixtures live in each crate's `tests/fixtures`.
- Before committing: `cargo fmt --all`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`.
- Land changes through squash-merged PRs. GitHub checks only the formatting: clippy and the tests need a Mac, and
  `scripts/check.sh` runs them before every push (once per clone: `git config core.hooksPath .githooks`). Say in the PR that they passed.
