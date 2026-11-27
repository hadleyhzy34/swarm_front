#!/usr/bin/env bash
# Build the environment textures (docs/01_milestones/01_ENVIRONMENT_ART.md). All sources are CC0 and are
# downloaded to .cache/ (not part of the game); only the processed results go into game/assets/.
#
#   game/assets/environment/sky.exr                  Poly Haven HDRI with the sun disk clamped out
#                                                    (the DirectionalLight3D is the sun; see main.gd)
#   game/assets/terrain/terrain_albedo_height.png    RGB albedo, A height      (8 slices, stacked vertically)
#   game/assets/terrain/terrain_normal_rough_ao.png  RG normal, B roughness, A AO
#   game/assets/props/building_*.png                 same layout, building materials (512 px)
#
# Terrain layer order = array slice order in terrain.gdshader (0-7 = splat channels in
# SimWorld::get_splat_images; road and cobbles are placed by the road field, SimWorld::get_road_image).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GODOT="${GODOT:-/Applications/Godot.app/Contents/MacOS/Godot}"
CACHE="$ROOT/.cache"
#        grass    meadow   field     forest    road       earth     rock    riverbed  cobbles
LAYERS=(Grass004 Grass001 Ground037 Ground023 Ground079S Ground078 Rock030 Gravel026 PavingStones046)
#           plaster   brick    stone     clay tiles       slate tiles      wood
BUILDING=(Plaster007 Bricks097 Bricks108A RoofingTiles014A RoofingTiles013A Planks023A)
SKY=kloofendal_48d_partly_cloudy_puresky
SKY_CLAMP=4.0

mkdir -p "$CACHE/terrain_src" "$CACHE/sky_src"
for id in "${LAYERS[@]}" "${BUILDING[@]}"; do
  if [ ! -f "$CACHE/terrain_src/$id/${id}_1K-JPG_Color.jpg" ]; then
    echo "downloading $id (ambientCG)"
    tmp="$(mktemp -d)"
    curl -sSL -m 300 -o "$tmp/$id.zip" "https://ambientcg.com/get?file=${id}_1K-JPG.zip"
    mkdir -p "$CACHE/terrain_src/$id"
    unzip -o -q -j "$tmp/$id.zip" "*.jpg" -d "$CACHE/terrain_src/$id"   # only the texture maps
    rm -rf "$tmp"
  fi
done
SKY_HDR="$CACHE/sky_src/${SKY}_2k.hdr"
if [ ! -f "$SKY_HDR" ]; then
  echo "downloading $SKY (Poly Haven)"
  curl -sSL -m 300 -o "$SKY_HDR" "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/${SKY}_2k.hdr"
fi

"$GODOT" --headless --path "$ROOT/game" --script res://tools/prepare_sky.gd -- "$SKY_HDR" "$SKY_CLAMP"
"$GODOT" --headless --path "$ROOT/game" --script res://tools/pack_materials.gd -- "$CACHE/terrain_src" res://assets/terrain terrain 1024 "${LAYERS[@]}"
"$GODOT" --headless --path "$ROOT/game" --script res://tools/pack_materials.gd -- "$CACHE/terrain_src" res://assets/props building 512 "${BUILDING[@]}"
"$GODOT" --headless --path "$ROOT/game" --import >/dev/null 2>&1 || true
echo "done: game/assets/environment/, game/assets/terrain/, game/assets/props/"
