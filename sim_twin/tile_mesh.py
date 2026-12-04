"""The face-down tile's visible shape: a box with rounded edges, in two layers. numpy only (build_usd.py writes it).

Why: step 5's twin tiles were sharp boxes. Lit from above, their green layer's vertical sides rendered as a dark band
round every tile, which the real ones don't show: their edges are rounded and glossy, and from the wrist camera their
sides read as ivory under a thin green rim (frames 2026-12-04). The probe put the largest part of v13's drift in the
twin on its tiles (docs/sim_twin_step5_findings.md).

The surface is the box's six faces as grids, each point moved to the inner box (the box less `radius` on every side)
plus `radius` along the way out from it: flat in the middle of each face, a quarter circle across every edge, an
eighth of a sphere at every corner. Normals are that way out, so the shading is smooth across the edges.
"""
import numpy as np

EDGE_STEPS = 4          # grid steps across each rounded edge


def axis_nodes(half, radius, split=None, steps=EDGE_STEPS):
    """Grid positions along one axis from -half to half: fine across each rounded band, one step across the flat, and
    a node at `split` (the layers' seam) if given."""
    band = np.linspace(half - radius, half, steps + 1)
    nodes = np.concatenate([-band[::-1], band])
    if split is not None:
        nodes = np.append(nodes, split)
    return np.unique(np.round(nodes, 9))


def rounded_box(size, radius, split_z=None):
    """(points (n, 3), normals (n, 3), quads (m, 4) indices, centroid z of each quad). size: full extents (x, y, z),
    centred on the origin. split_z: a z the quads break at (the layers' seam)."""
    h = np.asarray(size, float) / 2
    inner = h - radius
    nodes = [axis_nodes(h[0], radius), axis_nodes(h[1], radius), axis_nodes(h[2], radius, split_z)]
    points, normals, quads = [], [], []
    for axis in range(3):
        a, b = [k for k in range(3) if k != axis]
        for sign in (-1.0, 1.0):
            ua, ub = nodes[a], nodes[b]
            grid = np.zeros((len(ua), len(ub), 3))
            grid[..., axis] = sign * h[axis]
            grid[..., a] = ua[:, None]
            grid[..., b] = ub[None, :]
            p = grid.reshape(-1, 3)
            c = np.clip(p, -inner, inner)
            out = p - c
            n = out / np.linalg.norm(out, axis=1, keepdims=True)
            base = sum(len(x) for x in points)
            points.append(c + radius * n)
            normals.append(n)
            ia, ib = np.meshgrid(np.arange(len(ua) - 1), np.arange(len(ub) - 1), indexing="ij")
            corners = [(ia, ib), (ia + 1, ib), (ia + 1, ib + 1), (ia, ib + 1)]
            q = np.stack([base + i * len(ub) + j for i, j in corners], axis=-1).reshape(-1, 4)
            # each face's quads wound counter-clockwise seen from outside
            if (sign > 0) != (np.cross(np.eye(3)[a], np.eye(3)[b])[axis] > 0):
                q = q[:, ::-1]
            quads.append(q)
    points, normals, quads = np.concatenate(points), np.concatenate(normals), np.concatenate(quads)
    centre_z = points[quads][:, :, 2].mean(axis=1)
    return points, normals, quads, centre_z


def layers(size, radius, back_m):
    """{"back": (points, normals, quads), "face": ...}: the rounded box split at the back layer's seam, each part with
    only its own points (re-indexed)."""
    seam = size[2] / 2 - back_m
    points, normals, quads, centre_z = rounded_box(size, radius, seam)
    out = {}
    for name, keep in (("back", centre_z > seam), ("face", centre_z <= seam)):
        q = quads[keep]
        used = np.unique(q)
        remap = np.full(len(points), -1)
        remap[used] = np.arange(len(used))
        out[name] = (points[used], normals[used], remap[q])
    return out
