#!/usr/bin/env bash
# Build the Linux wheel into dist/. Run it from the repo root inside a
# quay.io/pypa/manylinux_2_28_{x86_64,aarch64} container, so the wheel needs
# only glibc 2.28 (built on the runner itself, it would need the runner's glibc).
#
#   scripts/build-linux-wheel.sh
#
# The wheel is abi3: built with one Python, it installs on 3.9 and later.
set -euo pipefail

python=/opt/python/cp312-cp312/bin/python

if ! command -v cargo >/dev/null; then
    curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
fi
export PATH="$HOME/.cargo/bin:${python%/*}:$PATH"
"$python" -m pip install --quiet "maturin>=1.9.4,<2.0"

maturin build --release --locked --compatibility manylinux_2_28 --interpreter "$python" --out dist
