#!/usr/bin/env bash
# Validate map files, random maps and building styles (docs/02_tutorials/02_MAPS.md). Exit 1 on errors.
#   tools/check_maps.sh                 every map in game/data/maps/ + random maps for seeds 1..12
#   tools/check_maps.sh --seeds=50      more random seeds
#   tools/check_maps.sh --map=lakeside  one map file
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GODOT="${GODOT:-/Applications/Godot.app/Contents/MacOS/Godot}"
cmake --build "$ROOT/build" --target swarmfront_gdext >/dev/null
"$GODOT" --headless --path "$ROOT/game" --script res://tools/check_maps.gd -- "$@" 2>&1 | grep -vE "^Godot Engine|^\s*$|^WARNING: .*leaked|^\s+at: |ObjectDB instances leaked|resources still in use"
exit "${PIPESTATUS[0]}"
