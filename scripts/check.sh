#!/bin/zsh
# The checks that need a Mac, run before every push (.githooks/pre-push). GitHub is often short of Macs and drops the jobs
# after 15 minutes, so its workflow keeps only what runs on Linux. Low priority, so other work on the Mac isn't slowed.
set -eu
cd "${0:A:h}/.."
run() {
  local name=$1; shift
  print -P "%B==> $name%b"
  local out
  if ! out=$(taskpolicy -b "$@" 2>&1); then
    print -r -- "$out" | tail -80
    print -P "%F{red}%Bcheck failed: $name%b%f"
    exit 1
  fi
}
run "fmt" cargo fmt --all --check
run "clippy" cargo clippy --locked --workspace --all-targets -- -D warnings
run "tests" cargo test --locked --workspace
print -P "%F{green}%Ball checks passed%b%f"
