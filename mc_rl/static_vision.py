"""Local, level-camera measurements for visible wood and exposed coal on terraced ground.

Calibrated to MineRL's 130-degree square camera. The local frame uses nearest
cardinal axes, with positive lateral motion towards the right of the image.
"""

import math

import cv2
import numpy as np

FOCAL = 256 / math.tan(math.radians(65))


def runs(mask):
    starts = np.flatnonzero(np.diff(np.r_[0, mask, 0]))
    return list(zip(starts[::2], starts[1::2]))


def local(s, base):
    a = math.radians(base)
    return np.array(
        [
            -s["x"] * math.cos(a) - s["z"] * math.sin(a),
            -s["x"] * math.sin(a) + s["z"] * math.cos(a),
        ]
    )


def geometry(pov, s, item, *, adaptive=True):
    """Use RGB silhouettes, planar ground contact and unit block boundaries.

    A vertical log is one block across. The coal drill uses a broad ore face
    with a nominal three-block width. No level XML or target poses are read.
    """
    if abs(s["pitch"]) > 1:
        return None
    base = round(s["yaw"] / 90) * 90
    yaw = math.radians(s["yaw"] - base)
    if abs(yaw) > 0.32:
        return None
    pos = local(s, base)
    # Rectify yaw before fitting the vertical sides of a visible resource.
    yy, xx = np.mgrid[:512, :512].astype("float32")
    dx = (xx - 255.5) / FOCAL
    z = math.cos(yaw) + math.sin(yaw) * dx
    u = 255.5 + FOCAL * (math.cos(yaw) * dx - math.sin(yaw)) / np.maximum(0.01, z)
    v = 255.5 + (yy - 255.5) / np.maximum(0.01, z)
    rgb = cv2.remap(np.ascontiguousarray(pov), u, v, cv2.INTER_NEAREST)
    r, g, b = rgb.astype("int16").transpose(2, 0, 1)
    rock = (np.ptp(rgb, axis=2) < 7) & (r > 14) & (r < 170)
    dirt = (r > g + 8) & (g > b + 5) & (r < 172)
    if item == "wood":
        # Bark is darker than the top of a grassy rise. Only use the exposed crown.
        resource = dirt & (r > g * 1.09) & (g > b * 1.25)
        width = 1
    else:
        resource = rock
        width = 3
    mask = resource[:242, 194:318]
    tops = np.where(mask.any(0), mask.argmax(0), 256)
    choices = []
    for l, h in runs(tops < 235):
        if h - l < 5:
            continue
        top = int(np.min(tops[l:h]))
        for i, j in runs(tops[l:h] <= top + 3):
            a, c = 194 + l + i, 194 + l + j
            if c - a < 5 or c - a > 110:
                continue
            if item == "coal":
                patch = r[top : min(244, top + 22), a:c]
                # Mipmapping averages distant ore specks into their background.
                # Require local contrast on a neutral stone face.
                cutoff = (
                    min(75.0, max(56.0, 0.71 * np.percentile(patch, 70)))
                    if adaptive
                    else 56.0
                )
                if (patch < cutoff).mean() < 0.025:
                    continue
            choices.append((abs((a + c) * 0.5 - 256) + top * 0.12, a, c, top))
    if not choices:
        return None
    _, a, c, top = min(choices)
    # Side faces widen an off-axis silhouette. Fit a unit-aligned front plane.
    raw_z = FOCAL * width / (c - a)
    gx = round(pos[0] + ((a + c) * 0.5 - 256) * raw_z / FOCAL - 0.5) + 0.5 - pos[0]
    span = width + max(0, abs(gx) - width / 2) / (raw_z + 1)
    gz = round(pos[1] + FOCAL * span / (c - a)) - pos[1]
    walls = stone_walls(rock, pos, gz)
    fluids = pools(rgb, pos)
    for liquid in fluids:
        l, r0, f, e = liquid["rect"]
        walls.append([l - 0.25, r0 + 0.25, f - 0.25, e + 0.25])
    walls.sort(key=lambda b: (b[2], abs(b[0] + b[1])))
    # A grass riser has a wide dirt face. Use the bottom of each band,
    # compensating for the elevation already gained by the next terrace.
    levels = []
    for low, high in reversed(runs(dirt[:, 100:412].mean(1) > 0.29)):
        if high - low < 4 or high <= 256 or len(levels) >= 2:
            continue
        f = round(pos[1] + FOCAL * (1.62 - len(levels)) / (high - 256)) - pos[1]
        if 1 < f < gz and (not levels or f > levels[-1] + 1):
            levels.append(f)
    return {
        "base": base,
        "goal": [gx, gz],
        "walls": walls[:2],
        "steps": levels,
        "pools": fluids,
        "box": [
            (a + c) / 1024,
            (top + min(511, 256 + FOCAL * 1.62 / gz)) / 1024,
            (c - a) / 512,
            (min(511, 256 + FOCAL * 1.62 / gz) - top) / 512,
            1.0,
        ],
    }


def pools(rgb, pos):
    """Project connected, saturated surface patches onto the ground plane."""
    r, g, b = rgb.astype("int16").transpose(2, 0, 1)
    masks = {
        "water": (b > r + 36) & (4 * g < 3 * b) & (b > g + 24),
        "lava": (r >= 175) & (g * 5 > r) & (4 * g < 3 * r) & (b * 3 < r) & (g > b + 18),
    }
    result = []
    for material, mask in masks.items():
        mask[:275] = False
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
        for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
            if area < 70 or h < 3 or w < 6 or area < 0.28 * w * h:
                continue
            # The near grass lip occludes the bottom of the liquid, while
            # the far lip is measured at the slightly lower fluid surface.
            f = round(pos[1] + 1.62 * FOCAL / (y + h - 256)) - pos[1]
            e = round(pos[1] + 1.74 * FOCAL / (y - 256)) - pos[1]
            if not 1.2 < f < e or f > 8:
                continue
            yy, xx = np.where(labels == i)
            lateral = (xx - 255.5) * 1.74 / (yy - 255.5)
            left = round(pos[0] + np.percentile(lateral, 1)) - pos[0]
            right = round(pos[0] + np.percentile(lateral, 99)) - pos[0]
            if left < right:
                result.append({"kind": material, "rect": [left, right, f, e]})
    return result


def stone_walls(rock, pos, gz):
    # Neutral stone above a grassy base: estimate the nearest visible edge
    # separately per column, then pool only the samples on a common plane.
    bottom = 511 - rock[::-1].argmax(0)
    bottom[~rock.any(0)] = 0
    depth = 1.62 * FOCAL / np.maximum(1, bottom - 255)
    planes = np.round(depth + pos[1]) - pos[1]
    walls = []
    for f in sorted(set(planes[(bottom > 278) & (depth < gz - 1.25)])):
        if f < 1.3 or f > 7.8:
            continue
        for l, h in runs((planes == f) & (bottom > 278)):
            if (h - l) * f / FOCAL < 0.49:
                continue
            left = round(pos[0] + (l - 256) * f / FOCAL) - pos[0]
            right = round(pos[0] + (h - 256) * f / FOCAL) - pos[0]
            if right > left and left < 4.5 and right > -4.5:
                walls.append([left, right, f, f + 1])
    return walls


def refresh_walls(pov, pos, origin, goal_z, known):
    """Fuse newly exposed wall faces after a stride, in the opening frame.

    Only invoked with the level camera aligned to its initial cardinal axis.
    Nearer views fill occluded portions. Keep walls already behind the camera
    until the player's bounding box can no longer intersect them.
    """
    r = pov[:, :, 0]
    rock = (np.ptp(pov, axis=2) < 7) & (r > 14) & (r < 170)
    dx, dz = pos - origin
    walls = [w.copy() for w in known if w[3] - dz > -0.32]
    for l, r, f, e in stone_walls(rock, pos, goal_z):
        # Reject clipped near faces and very distant projections.
        if f < 1.6 or f > 7.25 or max(abs(l), abs(r)) > 2 * f:
            continue
        l, r, f, e = l + dx, r + dx, f + dz, e + dz
        for w in walls:
            if abs(w[2] - f) < 0.35 and l <= w[1] + 0.01 and r >= w[0] - 0.01:
                w[0], w[1] = min(l, w[0]), max(r, w[1])
                break
        else:
            walls.append([l, r, f, e])
    walls.sort(key=lambda w: (round(w[2], 3), abs(w[0] + w[1])))
    return walls[:2]
