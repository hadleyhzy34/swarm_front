#!/usr/bin/env bash
# Dev loop: rebuild the (debug) extension and launch the game with the installed Godot.
# Extra arguments are passed to the game, e.g.  tools/play.sh --reveal --seed=7
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GODOT="${GODOT:-/Applications/Godot.app/Contents/MacOS/Godot}"
[ -d "$ROOT/build" ] || cmake -S "$ROOT" -B "$ROOT/build" -G Ninja
cmake --build "$ROOT/build" --target swarmfront_gdext
[ -d "$ROOT/game/.godot" ] || "$GODOT" --headless --path "$ROOT/game" --import >/dev/null 2>&1 || true
"$ROOT/tools/check_units.sh" | grep -E "ERROR|warning|FAILED" || true   # report unit/data problems, keep playing
exec "$GODOT" --path "$ROOT/game" -- "$@"
