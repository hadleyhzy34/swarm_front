#!/usr/bin/env bash
# Open the Unit Lab on a baked unit. Usage: tools/unit_lab.sh [soldier] [--count=8000] [--closeup]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GODOT="${GODOT:-/Applications/Godot.app/Contents/MacOS/Godot}"
KEY="${1:-soldier}"; shift || true
cmake --build "$ROOT/build" --target swarmfront_gdext >/dev/null
exec "$GODOT" --path "$ROOT/game" res://scenes/unit_lab.tscn -- --unit="$KEY" "$@"
