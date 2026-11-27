#!/usr/bin/env python3
"""Generate game/assets/units/soldier/soldier.glb: a skinned, animated demo soldier.

This script stands in for the ARTIST step (a Blender glTF export). It produces exactly
what the pipeline expects from a real asset, so you can replace it with your own .glb:

  * one skeleton (joint names below), model facing +X, Y up, 1 unit = 1 m, origin at the feet
  * one mesh, skinned to that skeleton, split into MATERIALS that follow the naming rule
        p<part>_<name>[__team][__skin][__hard]
      part 0      = always visible
      part 1..8   = optional parts toggled per instance (helmet, cap, backpack, ...)
      __team      = tinted with the team colour
      __skin      = skin-tone variation
      __hard      = metal/wood (no cloth tint, glossier)
  * animations named  idle_loop, move_loop, fire, death  ("_loop" = looping clip)

Pure Python, no dependencies.  Usage:  python3 tools/make_demo_soldier.py
"""
import json
import math
import os
import struct

OUT = os.path.join(os.path.dirname(__file__), "..", "game", "assets", "units", "soldier", "soldier.glb")

# ----------------------------------------------------------------------------- skeleton
# (name, parent, global rest position). Rest rotations are identity: arms hang down.
BONES = [
    ("root", None, (0.0, 0.0, 0.0)),
    ("hips", "root", (0.0, 0.95, 0.0)),
    ("spine", "hips", (0.0, 1.10, 0.0)),
    ("chest", "spine", (0.0, 1.30, 0.0)),
    ("neck", "chest", (0.0, 1.55, 0.0)),
    ("head", "neck", (0.0, 1.62, 0.0)),
    ("upperarm_l", "chest", (0.0, 1.47, -0.22)),
    ("lowerarm_l", "upperarm_l", (0.0, 1.19, -0.23)),
    ("hand_l", "lowerarm_l", (0.0, 0.94, -0.24)),
    ("upperarm_r", "chest", (0.0, 1.47, 0.22)),
    ("lowerarm_r", "upperarm_r", (0.0, 1.19, 0.23)),
    ("hand_r", "lowerarm_r", (0.0, 0.94, 0.24)),
    ("thigh_l", "hips", (0.0, 0.92, -0.10)),
    ("shin_l", "thigh_l", (0.0, 0.50, -0.10)),
    ("foot_l", "shin_l", (0.0, 0.09, -0.10)),
    ("thigh_r", "hips", (0.0, 0.92, 0.10)),
    ("shin_r", "thigh_r", (0.0, 0.50, 0.10)),
    ("foot_r", "shin_r", (0.0, 0.09, 0.10)),
    ("weapon", "chest", (0.20, 1.18, 0.10)),  # every weapon part is skinned rigidly to this
]
BONE_INDEX = {b[0]: i for i, b in enumerate(BONES)}
GPOS = {b[0]: b[2] for b in BONES}


def local_rest(name):
    parent = dict((b[0], b[1]) for b in BONES)[name]
    g = GPOS[name]
    if parent is None:
        return g
    p = GPOS[parent]
    return (g[0] - p[0], g[1] - p[1], g[2] - p[2])


# ----------------------------------------------------------------------------- materials
# Linear-space base colours (glTF baseColorFactor is linear).
def lin(c):
    return tuple(((x + 0.055) / 1.055) ** 2.4 if x > 0.04045 else x / 12.92 for x in c)


MATERIALS = {
    "p0_uniform": lin((0.42, 0.40, 0.29)),
    "p0_webbing": lin((0.55, 0.49, 0.35)),
    "p0_skin__skin": lin((0.80, 0.62, 0.50)),
    "p0_boots__hard": lin((0.16, 0.13, 0.10)),
    "p0_armband__team": lin((0.85, 0.85, 0.85)),
    "p1_helmet__hard": lin((0.33, 0.36, 0.28)),
    "p1_helmetband__team": lin((0.85, 0.85, 0.85)),
    "p2_cap": lin((0.45, 0.42, 0.30)),
    "p3_backpack": lin((0.47, 0.43, 0.31)),
    "p3_packflap__team": lin((0.85, 0.85, 0.85)),
    "p4_bedroll": lin((0.38, 0.42, 0.35)),
    "p5_gear__hard": lin((0.30, 0.32, 0.26)),
    "p6_rifle__hard": lin((0.42, 0.27, 0.15)),
    "p6_riflemetal__hard": lin((0.12, 0.12, 0.13)),
    "p7_mg__hard": lin((0.11, 0.11, 0.12)),
    "p8_tube__hard": lin((0.33, 0.36, 0.25)),
}

# ----------------------------------------------------------------------------- geometry
prims = {m: {"pos": [], "nrm": [], "jnt": [], "idx": []} for m in MATERIALS}


def add_quad(mat, bone, a, b, c, d):
    """Quad a-b-c-d (counter-clockwise seen from outside, glTF convention)."""
    P = prims[mat]
    u = [b[i] - a[i] for i in range(3)]
    v = [d[i] - a[i] for i in range(3)]
    n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
    ln = math.sqrt(sum(x * x for x in n)) or 1.0
    n = [x / ln for x in n]
    base = len(P["pos"])
    for p in (a, b, c, d):
        P["pos"].append(tuple(p))
        P["nrm"].append(tuple(n))
        P["jnt"].append(BONE_INDEX[bone])
    P["idx"] += [base, base + 1, base + 2, base, base + 2, base + 3]


def box(mat, bone, c, s, taper=1.0):
    """Axis-aligned box centred at c, size s; `taper` scales the top face (shoulders, boots)."""
    hx, hy, hz = s[0] / 2, s[1] / 2, s[2] / 2
    tx, tz = hx * taper, hz * taper

    def P(x, y, z):
        return (c[0] + x, c[1] + y, c[2] + z)

    b = [P(-hx, -hy, -hz), P(hx, -hy, -hz), P(hx, -hy, hz), P(-hx, -hy, hz)]
    t = [P(-tx, hy, -tz), P(tx, hy, -tz), P(tx, hy, tz), P(-tx, hy, tz)]
    add_quad(mat, bone, t[0], t[3], t[2], t[1])  # top
    add_quad(mat, bone, b[0], b[1], b[2], b[3])  # bottom
    add_quad(mat, bone, b[0], t[0], t[1], b[1])  # -z
    add_quad(mat, bone, b[1], t[1], t[2], b[2])  # +x
    add_quad(mat, bone, b[2], t[2], t[3], b[3])  # +z
    add_quad(mat, bone, b[3], t[3], t[0], b[0])  # -x


def add_tri(mat, bone, a, b, c):
    """Triangle a-b-c, counter-clockwise seen from outside."""
    P = prims[mat]
    u = [b[i] - a[i] for i in range(3)]
    v = [c[i] - a[i] for i in range(3)]
    n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
    ln = math.sqrt(sum(x * x for x in n)) or 1.0
    base = len(P["pos"])
    for p in (a, b, c):
        P["pos"].append(tuple(p))
        P["nrm"].append(tuple(x / ln for x in n))
        P["jnt"].append(BONE_INDEX[bone])
    P["idx"] += [base, base + 1, base + 2]


def cylinder(mat, bone, c, r, length, axis, segs=10):
    """Capped cylinder along axis 'x', 'y' or 'z' (right-handed parametrisation per axis)."""
    def P(along, a):
        ca, sa = math.cos(a) * r, math.sin(a) * r
        if axis == "x":
            return (c[0] + along, c[1] + ca, c[2] + sa)
        if axis == "y":
            return (c[0] + ca, c[1] + along, c[2] - sa)
        return (c[0] + ca, c[1] + sa, c[2] + along)

    h = length / 2
    centre = {+1: P(h, 0.0), -1: P(-h, 0.0)}
    for sign in (1, -1):  # cap centres: P() at radius 0
        off = [0.0, 0.0, 0.0]
        off["xyz".index(axis)] = sign * h
        centre[sign] = (c[0] + off[0], c[1] + off[1], c[2] + off[2])
    for i in range(segs):
        a0, a1 = 2 * math.pi * i / segs, 2 * math.pi * (i + 1) / segs
        add_quad(mat, bone, P(-h, a0), P(-h, a1), P(h, a1), P(h, a0))
        add_tri(mat, bone, centre[1], P(h, a0), P(h, a1))
        add_tri(mat, bone, centre[-1], P(-h, a1), P(-h, a0))


def dome(mat, bone, c, r, segs=12, rings=3, brim=0.025):
    """Helmet: hemisphere plus a flared brim."""
    def P(ring, i):
        phi = (math.pi / 2) * ring / rings
        a = 2 * math.pi * i / segs
        rr = r * math.cos(phi)
        return (c[0] + rr * math.cos(a), c[1] + r * math.sin(phi), c[2] + rr * math.sin(a))

    for k in range(rings):
        for i in range(segs):
            add_quad(mat, bone, P(k, i), P(k + 1, i), P(k + 1, i + 1), P(k, i + 1))
    for i in range(segs):  # brim ring
        a0, a1 = 2 * math.pi * i / segs, 2 * math.pi * (i + 1) / segs
        o0 = (c[0] + (r + brim * 2) * math.cos(a0), c[1] - brim, c[2] + (r + brim * 2) * math.sin(a0))
        o1 = (c[0] + (r + brim * 2) * math.cos(a1), c[1] - brim, c[2] + (r + brim * 2) * math.sin(a1))
        add_quad(mat, bone, P(0, i), P(0, i + 1), o1, o0)


# --- body (part 0)
box("p0_uniform", "hips", (0.0, 0.95, 0.0), (0.22, 0.20, 0.36))
box("p0_uniform", "spine", (0.0, 1.16, 0.0), (0.22, 0.24, 0.36))
box("p0_uniform", "chest", (0.0, 1.40, 0.0), (0.25, 0.28, 0.44), taper=0.92)
for side, z in (("l", -1), ("r", 1)):
    box("p0_uniform", f"upperarm_{side}", (0.0, 1.32, 0.225 * z), (0.11, 0.30, 0.11))
    box("p0_armband__team", f"upperarm_{side}", (0.0, 1.38, 0.225 * z), (0.12, 0.06, 0.12))
    box("p0_uniform", f"lowerarm_{side}", (0.0, 1.06, 0.235 * z), (0.095, 0.26, 0.095))
    box("p0_skin__skin", f"hand_{side}", (0.01, 0.89, 0.24 * z), (0.08, 0.10, 0.06))
    box("p0_uniform", f"thigh_{side}", (0.0, 0.71, 0.10 * z), (0.16, 0.42, 0.15))
    box("p0_uniform", f"shin_{side}", (0.0, 0.31, 0.10 * z), (0.13, 0.40, 0.13))
    box("p0_boots__hard", f"foot_{side}", (0.04, 0.05, 0.10 * z), (0.27, 0.10, 0.12), taper=0.85)
box("p0_webbing", "spine", (0.0, 1.04, 0.0), (0.25, 0.06, 0.39))
for z in (-1, 1):
    box("p0_webbing", "spine", (0.135, 1.07, 0.10 * z), (0.06, 0.09, 0.11))
    box("p0_webbing", "chest", (0.13, 1.36, 0.08 * z), (0.02, 0.30, 0.04))
box("p0_skin__skin", "neck", (0.0, 1.57, 0.0), (0.09, 0.08, 0.09))
box("p0_skin__skin", "head", (0.0, 1.72, 0.0), (0.20, 0.24, 0.18), taper=0.9)
box("p0_skin__skin", "head", (0.105, 1.70, 0.0), (0.03, 0.05, 0.04))  # nose
# --- part 1: steel helmet with team band
dome("p1_helmet__hard", "head", (0.0, 1.79, 0.0), 0.148)
cylinder("p1_helmetband__team", "head", (0.0, 1.815, 0.0), 0.144, 0.035, "y", segs=12)
# --- part 2: field cap (alternative headgear)
box("p2_cap", "head", (0.0, 1.855, 0.0), (0.21, 0.07, 0.19))
box("p2_cap", "head", (0.125, 1.83, 0.0), (0.07, 0.015, 0.15))
# --- part 3: backpack (team-coloured flap on top: readable from above)
box("p3_backpack", "chest", (-0.19, 1.34, 0.0), (0.14, 0.30, 0.30))
box("p3_packflap__team", "chest", (-0.19, 1.505, 0.0), (0.15, 0.03, 0.31))
# --- part 4: bedroll on top of the pack
cylinder("p4_bedroll", "chest", (-0.19, 1.57, 0.0), 0.06, 0.40, "z")
# --- part 5: canteen + entrenching tool
cylinder("p5_gear__hard", "hips", (-0.04, 0.96, 0.21), 0.045, 0.14, "y", segs=8)
box("p5_gear__hard", "hips", (-0.14, 0.98, -0.13), (0.03, 0.26, 0.12))
# --- weapons, all on the "weapon" bone, modelled pointing +X from the bone origin
W = GPOS["weapon"]
# part 6: rifle
box("p6_rifle__hard", "weapon", (W[0] - 0.22, W[1] - 0.02, W[2]), (0.30, 0.09, 0.05))
box("p6_rifle__hard", "weapon", (W[0] + 0.15, W[1], W[2]), (0.45, 0.05, 0.045))
box("p6_riflemetal__hard", "weapon", (W[0] + 0.50, W[1] + 0.01, W[2]), (0.36, 0.025, 0.025))
box("p6_riflemetal__hard", "weapon", (W[0] + 0.02, W[1] + 0.035, W[2]), (0.10, 0.03, 0.03))
# part 7: light machine gun (thick jacket, drum, bipod)
box("p7_mg__hard", "weapon", (W[0] - 0.20, W[1] - 0.02, W[2]), (0.26, 0.08, 0.05))
box("p7_mg__hard", "weapon", (W[0] + 0.10, W[1], W[2]), (0.36, 0.10, 0.07))
cylinder("p7_mg__hard", "weapon", (W[0] + 0.50, W[1] + 0.01, W[2]), 0.035, 0.50, "x", segs=8)
cylinder("p7_mg__hard", "weapon", (W[0] + 0.08, W[1] + 0.09, W[2]), 0.08, 0.05, "z", segs=10)
for z in (-1, 1):
    box("p7_mg__hard", "weapon", (W[0] + 0.62, W[1] - 0.12, W[2] + 0.05 * z), (0.02, 0.24, 0.02))
# part 8: anti-tank launcher tube
cylinder("p8_tube__hard", "weapon", (W[0] + 0.12, W[1] + 0.05, W[2]), 0.05, 1.40, "x", segs=10)
box("p8_tube__hard", "weapon", (W[0] + 0.05, W[1] - 0.04, W[2]), (0.05, 0.12, 0.04))


# ----------------------------------------------------------------------------- animation
def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def qaxis(axis, a):
    s = math.sin(a / 2)
    return {"x": (s, 0, 0, math.cos(a / 2)), "y": (0, s, 0, math.cos(a / 2)), "z": (0, 0, s, math.cos(a / 2))}[axis]


def euler(rx=0.0, ry=0.0, rz=0.0):
    # Rotation about Z swings a downward limb FORWARD (+X) for positive angles.
    return qmul(qaxis("z", rz), qmul(qaxis("y", ry), qaxis("x", rx)))


# Poses are {bone: (rx, ry, rz)} plus {"<bone>.t": (dx, dy, dz)} offsets from rest.
LOW_READY = {
    "upperarm_r": (0.25, 0, 0.30), "lowerarm_r": (0.1, 0, 1.0),
    "upperarm_l": (-0.75, 0, 0.55), "lowerarm_l": (-0.2, 0, 1.0),
    "weapon": (0, 0, -0.40), "weapon.t": (0.02, -0.06, -0.06),
}
AIM = {
    "upperarm_r": (0.15, 0, 1.15), "lowerarm_r": (0, 0, 1.25),
    "upperarm_l": (-0.2, 0, 1.4), "lowerarm_l": (0, 0, 0.35),
    "weapon": (0, 0, 0.0), "weapon.t": (0.05, 0.31, 0.0),
    "head": (0, 0, -0.18), "chest": (0, -0.12, 0),
}


def pose(*parts, **kw):
    p = {}
    for d in parts:
        p.update(d)
    p.update(kw)
    return p


def walk_key(phase):
    """Jog cycle at phase 0..1 (left foot plants at 0, right at 0.5)."""
    def leg(ph):
        thigh = 0.55 * math.cos(2 * math.pi * ph)
        shin = -0.15 - 0.85 * max(0.0, math.sin(2 * math.pi * (ph - 0.5)))
        return thigh, shin
    tl, sl = leg(phase)
    tr, sr = leg(phase + 0.5)
    bob = 0.035 * math.cos(4 * math.pi * phase)
    return pose(LOW_READY, {
        "thigh_l": (0, 0, tl), "shin_l": (0, 0, sl), "foot_l": (0, 0, -0.5 * sl - 0.2 * tl),
        "thigh_r": (0, 0, tr), "shin_r": (0, 0, sr), "foot_r": (0, 0, -0.5 * sr - 0.2 * tr),
        "hips.t": (0, -0.02 + bob, 0), "spine": (0, 0.12 * math.cos(2 * math.pi * phase), -0.12),
        "chest": (0, -0.08 * math.cos(2 * math.pi * phase), -0.05),
    })


CLIPS = {
    "idle_loop": [(0.0, pose(LOW_READY)),
                  (1.0, pose(LOW_READY, chest=(0, 0.04, 0.03), head=(0, 0.25, 0.02), spine=(0.02, 0, 0))),
                  (2.0, pose(LOW_READY, chest=(0, -0.03, -0.01), head=(0, -0.15, 0))),
                  (3.0, pose(LOW_READY))],
    "move_loop": [(i / 8 * 0.8, walk_key(i / 8)) for i in range(9)],
    "fire": [(0.0, pose(AIM)),
             (0.05, pose(AIM, {"weapon": (0, 0, 0.12), "weapon.t": (-0.03, 0.33, 0.0), "chest": (0, -0.12, 0.06)})),
             (0.22, pose(AIM)),
             (0.6, pose(AIM))],
    "death": [(0.0, pose(LOW_READY)),
              (0.25, pose(LOW_READY, {"chest": (0, 0, 0.35), "head": (0, 0, 0.4), "hips.t": (0, -0.08, 0),
                                      "thigh_l": (0, 0, 0.5), "shin_l": (0, 0, -0.9), "thigh_r": (0, 0, 0.3), "shin_r": (0, 0, -0.7),
                                      "upperarm_r": (0.4, 0, -0.3), "upperarm_l": (-0.5, 0, -0.2), "weapon": (0.6, 0, 0.8)})),
              (0.75, pose({"root": (0, 0, 0.95), "chest": (0, 0, 0.2), "head": (0, 0, 0.3), "hips.t": (0, -0.1, 0),
                           "thigh_l": (0, 0, 0.6), "shin_l": (0, 0, -0.6), "thigh_r": (0, 0, 0.2), "shin_r": (0, 0, -0.3),
                           "upperarm_r": (0.9, 0, -0.6), "upperarm_l": (-1.0, 0, -0.4), "weapon": (1.2, 0, 1.6), "weapon.t": (0, -0.1, 0.35)})),
              (1.2, pose({"root": (0, 0, 1.48), "chest": (0, 0, 0.05), "head": (0.3, 0, 0.1), "hips.t": (0, -0.08, 0),
                          "thigh_l": (0, 0, 0.35), "shin_l": (0, 0, -0.5), "thigh_r": (0, 0, 0.05), "shin_r": (0, 0, -0.1),
                          "upperarm_r": (1.3, 0, -0.9), "upperarm_l": (-1.4, 0, -0.5), "lowerarm_l": (0, 0, 0.6),
                          "weapon": (1.5, 0, 1.57), "weapon.t": (0.1, -0.25, 0.45)})),
              (1.5, pose({"root": (0, 0, 1.48), "chest": (0, 0, 0.05), "head": (0.3, 0, 0.1), "hips.t": (0, -0.08, 0),
                          "thigh_l": (0, 0, 0.35), "shin_l": (0, 0, -0.5), "thigh_r": (0, 0, 0.05), "shin_r": (0, 0, -0.1),
                          "upperarm_r": (1.3, 0, -0.9), "upperarm_l": (-1.4, 0, -0.5), "lowerarm_l": (0, 0, 0.6),
                          "weapon": (1.5, 0, 1.57), "weapon.t": (0.1, -0.25, 0.45)}))],
}

# ----------------------------------------------------------------------------- glTF writer
bin_data = bytearray()
buffer_views, accessors = [], []


def add_blob(raw, target=None):
    while len(bin_data) % 4:
        bin_data.append(0)
    bv = {"buffer": 0, "byteOffset": len(bin_data), "byteLength": len(raw)}
    if target:
        bv["target"] = target
    bin_data.extend(raw)
    buffer_views.append(bv)
    return len(buffer_views) - 1


def add_accessor(values, ctype, atype, target=None, minmax=False):
    comps = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}[atype]
    flat = [x for v in values for x in (v if isinstance(v, (tuple, list)) else (v,))]
    fmt = {5126: "f", 5123: "H"}[ctype]
    bv = add_blob(struct.pack("<%d%s" % (len(flat), fmt), *flat), target)
    acc = {"bufferView": bv, "componentType": ctype, "count": len(values), "type": atype}
    if minmax:
        acc["min"] = [min(flat[i::comps]) for i in range(comps)]
        acc["max"] = [max(flat[i::comps]) for i in range(comps)]
    accessors.append(acc)
    return len(accessors) - 1


materials, primitives = [], []
for i, (name, col) in enumerate(MATERIALS.items()):
    hard = "__hard" in name
    materials.append({"name": name, "pbrMetallicRoughness": {
        "baseColorFactor": [col[0], col[1], col[2], 1.0],
        "metallicFactor": 0.3 if hard else 0.0, "roughnessFactor": 0.5 if hard else 0.85}})
    P = prims[name]
    if not P["pos"]:
        continue
    primitives.append({
        "attributes": {
            "POSITION": add_accessor(P["pos"], 5126, "VEC3", 34962, minmax=True),
            "NORMAL": add_accessor(P["nrm"], 5126, "VEC3", 34962),
            "JOINTS_0": add_accessor([(j, 0, 0, 0) for j in P["jnt"]], 5123, "VEC4", 34962),
            "WEIGHTS_0": add_accessor([(1.0, 0.0, 0.0, 0.0) for _ in P["jnt"]], 5126, "VEC4", 34962),
        },
        "indices": add_accessor(P["idx"], 5123, "SCALAR", 34963),
        "material": i,
    })

nodes = []
for name, parent, _ in BONES:
    children = [j for j, b in enumerate(BONES) if b[1] == name]
    n = {"name": name, "translation": list(local_rest(name))}
    if children:
        n["children"] = children
    nodes.append(n)
mesh_node = len(nodes)
nodes.append({"name": "soldier", "mesh": 0, "skin": 0})

ibm = []
for name, _, g in BONES:  # inverse bind = translate(-global rest), column-major
    ibm.append((1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -g[0], -g[1], -g[2], 1))
skin = {"joints": list(range(len(BONES))), "inverseBindMatrices": add_accessor(ibm, 5126, "MAT4"), "skeleton": 0}

animations = []
for clip, keys in CLIPS.items():
    times = [k[0] for k in keys]
    t_acc = add_accessor(times, 5126, "SCALAR", minmax=True)
    samplers, channels = [], []
    rot_bones = sorted({b for _, p in keys for b in p if not b.endswith(".t")})
    pos_bones = sorted({b[:-2] for _, p in keys for b in p if b.endswith(".t")})
    for b in rot_bones:
        out = add_accessor([euler(*p.get(b, (0, 0, 0))) for _, p in keys], 5126, "VEC4")
        samplers.append({"input": t_acc, "output": out, "interpolation": "LINEAR"})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": BONE_INDEX[b], "path": "rotation"}})
    for b in pos_bones:
        rest = local_rest(b)
        vals = []
        for _, p in keys:
            d = p.get(b + ".t", (0, 0, 0))
            vals.append((rest[0] + d[0], rest[1] + d[1], rest[2] + d[2]))
        out = add_accessor(vals, 5126, "VEC3")
        samplers.append({"input": t_acc, "output": out, "interpolation": "LINEAR"})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": BONE_INDEX[b], "path": "translation"}})
    animations.append({"name": clip, "samplers": samplers, "channels": channels})

gltf = {
    "asset": {"version": "2.0", "generator": "swarmfront make_demo_soldier.py"},
    "scene": 0,
    "scenes": [{"nodes": [0, mesh_node]}],
    "nodes": nodes,
    "meshes": [{"name": "soldier", "primitives": primitives}],
    "skins": [skin],
    "materials": materials,
    "animations": animations,
    "buffers": [{"byteLength": 0}],
    "bufferViews": buffer_views,
    "accessors": accessors,
}
while len(bin_data) % 4:
    bin_data.append(0)
gltf["buffers"][0]["byteLength"] = len(bin_data)
js = json.dumps(gltf, separators=(",", ":")).encode()
while len(js) % 4:
    js += b" "
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "wb") as f:
    f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(bin_data)))
    f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
    f.write(struct.pack("<II", len(bin_data), 0x004E4942) + bytes(bin_data))
sidecar = {
    "_doc": "Sidecar for tools/bake_unit.gd (written by make_demo_soldier.py).",
    "forward": "+x",
    "move_speed": 2.2,
    "default_parts": ["helmet", "backpack", "bedroll", "gear", "rifle"],
}
with open(OUT.replace(".glb", ".unit.json"), "w") as f:
    json.dump(sidecar, f, indent=2)
    f.write("\n")
tris = sum(len(p["idx"]) for p in prims.values()) // 3
print(f"wrote {os.path.normpath(OUT)}: {len(BONES)} bones, {tris} triangles, {len(primitives)} materials, clips={list(CLIPS)}")
