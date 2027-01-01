#!/usr/bin/env sh
set -eu

REPO_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
uv run --project "$REPO_ROOT" --no-sync sphinx-build -W -b html \
    "$REPO_ROOT/docs/source" "$REPO_ROOT/docs/build/html"
