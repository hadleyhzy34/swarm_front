#!/usr/bin/env bash
# Build the release GDExtension and export a standalone macOS app to dist/Swarmfront.app.
# Requires the Godot export templates matching your Godot version (Editor > Manage Export Templates).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GODOT="${GODOT:-/Applications/Godot.app/Contents/MacOS/Godot}"

cmake -S "$ROOT" -B "$ROOT/build-release" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSF_BUILD_TESTS=OFF -DGODOTCPP_TARGET=template_release
cmake --build "$ROOT/build-release" --target swarmfront_gdext

# Refuse to package broken unit data (missing sidecars, stale bakes, unknown keys, ...).
if ! "$ROOT/tools/check_units.sh"; then
    echo "check_units failed: fix the errors above before packaging." >&2
    exit 1
fi
mkdir -p "$ROOT/dist"
# Import resources first (Godot's headless editor may crash on exit after importing; harmless).
"$GODOT" --headless --path "$ROOT/game" --import >/dev/null 2>&1 || true
"$GODOT" --headless --path "$ROOT/game" --export-release "macOS" "$ROOT/dist/Swarmfront.app"
echo
echo "Built: $ROOT/dist/Swarmfront.app"
echo "Run:   open \"$ROOT/dist/Swarmfront.app\""
