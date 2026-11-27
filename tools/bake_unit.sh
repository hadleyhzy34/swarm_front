#!/usr/bin/env bash
# Import + bake a unit model: game/assets/units/<key>/<key>.glb -> <key>.unit.res
# Usage: tools/bake_unit.sh <key> [--from=<previous_key>] [--fps=30]
#   --from  copy the sidecar (<key>.unit.json) of a previous version if this model has none yet.
# Without a sidecar and without --from, one is generated from the model ("_generated": review it).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GODOT="${GODOT:-/Applications/Godot.app/Contents/MacOS/Godot}"
KEY="${1:?usage: tools/bake_unit.sh <key> [--from=<previous_key>] [--fps=30]}"
shift
"$GODOT" --headless --path "$ROOT/game" --import >/dev/null 2>&1 || true
"$GODOT" --headless --path "$ROOT/game" --script res://tools/bake_unit.gd -- "$KEY" "$@"
