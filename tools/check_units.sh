#!/usr/bin/env bash
# Validate models, unit types, factions and scenarios together. Exit 1 on errors.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GODOT="${GODOT:-/Applications/Godot.app/Contents/MacOS/Godot}"
"$GODOT" --headless --path "$ROOT/game" --import >/dev/null 2>&1 || true
"$GODOT" --headless --path "$ROOT/game" --script res://tools/check_units.gd 2>&1 | grep -vE "^Godot Engine|^\s*$|^WARNING: .*leaked|^\s+at: "
exit "${PIPESTATUS[0]}"
