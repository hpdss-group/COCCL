#!/usr/bin/env bash
# Assemble the DCU COCCL line into an RCCL 2.22.3 source tree:
#   - apply dcu/rccl-hooks.patch (the L1 integration edits)
#   - replace <rccl>/src/coccl-extend with this branch's layer (L2)
#
# Usage: ./dcu/prepare.sh [/path/to/rccl-2.22.3-source]
# Default target: dcu/rccl-fork (the placeholder directory in this branch).
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(dirname "$HERE")
PATCH="$HERE/rccl-hooks.patch"
RCCL=${1:-$HERE/rccl-fork}

if [ ! -d "$RCCL" ]; then
  echo "error: RCCL source tree not found: $RCCL" >&2
  echo "       clone it there first, or pass a path: $0 /path/to/rccl" >&2
  exit 2
fi
if [ ! -f "$RCCL/src/collectives.cc" ] || [ ! -f "$RCCL/CMakeLists.txt" ]; then
  echo "error: $RCCL does not look like an RCCL source tree" >&2
  exit 2
fi

echo "==> applying $PATCH to $RCCL"
if ! git -C "$RCCL" apply --check "$PATCH" 2>/dev/null; then
  if ! (cd "$RCCL" && patch -p1 --forward --dry-run < "$PATCH" >/dev/null 2>&1); then
    echo "error: the hook patch does not apply to this tree." >&2
    echo "       base it on custom-rccl r-coccl-2.22.3 (75036cd) or a clean RCCL 2.22.3." >&2
    exit 1
  fi
fi

# git apply if possible (keeps things in git's world), otherwise patch(1).
if git -C "$RCCL" apply "$PATCH" 2>/dev/null; then
  :
else
  (cd "$RCCL" && patch -p1 --forward < "$PATCH")
fi

echo "==> installing src/coccl-extend"
rm -rf "$RCCL/src/coccl-extend"
cp -a "$ROOT/src/coccl-extend" "$RCCL/src/"

echo "==> done"
echo "    cd $RCCL && make new"
