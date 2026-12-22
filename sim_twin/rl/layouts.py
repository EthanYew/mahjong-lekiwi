"""Where the tiles go at an episode's start, for a batch of copies at once (torch, no Isaac: tests run it in the repo's env).

A layout is the target and up to 13 neighbours, in the arm's base frame: (x, y, yaw_deg) per tile, yaw 0 being the tile's
long side along base x, as data/layouts.json has it. Training draws them; evaluation lays even-hand14 (spec.LAYOUT).

Training layouts (docs/sim_rl_pickup.md, "Reset events"): a hand of two rows of seven around the target, like
even-hand14 but with its own gaps (at least MIN_GAP_M between tiles), turned +-15 degrees as a whole, sometimes every
tile sideways; then all of it, some of it or none of it kept (a full hand, a few neighbours, a lone tile). The target
is one slot of that hand, so its neighbours sit where a real hand's would. even-hand14 itself (gaps 25 and 15 mm, square)
is one point of this continuum, never laid exactly in training.
"""
import torch

from sim_twin import spec

TILE_LONG_M, TILE_SHORT_M = spec.TILE_SIZE_M[0], spec.TILE_SIZE_M[1]
MAX_TILES = 14
ROWS, COLS = 2, 7
MIN_GAP_M, MAX_GAP_M = 0.006, 0.030     # between neighbours' sides, before the jitter (0.5 mm, 1 degree) takes <1.5 mm
JITTER_M, JITTER_DEG = 0.0005, 1.0
GROUP_TURN_DEG = 15.0
SIDEWAYS_P = 0.2                        # every tile turned ~90 degrees, as the daytime demos had some
KEEP = {"lone": 0.25, "few": 0.25, "full": 0.5}     # what share of episodes keeps none, a quarter, or all of the hand
FEW_KEEP_P = 0.25
# Neighbours are only laid where a real one could lie: on the mat, clear of the LeKiwi's front, inside the table.
NEIGHBOUR_X_RANGE = (0.06, 0.36)
NEIGHBOUR_Y_RANGE = (-0.33, 0.33)


def _rotate(x, y, deg):
    a = torch.deg2rad(deg)
    c, s = torch.cos(a), torch.sin(a)
    return c * x - s * y, s * x + c * y


def training_layouts(target_xy, n=None, generator=None, device=None):
    """(tiles: n x 14 x 3 [x, y, yaw_deg], present: n x 14 bool) with the target at index 0, at target_xy (n x 2).
    Absent neighbours have present False (the sim parks them away from the arm)."""
    target_xy = torch.as_tensor(target_xy, dtype=torch.float32, device=device)
    n = target_xy.shape[0]
    dev = target_xy.device

    def u(lo, hi, *shape):
        return torch.rand(*shape, generator=generator, device=dev) * (hi - lo) + lo

    sideways = torch.rand(n, generator=generator, device=dev) < SIDEWAYS_P
    along_x = torch.where(sideways, TILE_SHORT_M, TILE_LONG_M)     # a tile's extent along the hand's local x
    along_y = torch.where(sideways, TILE_LONG_M, TILE_SHORT_M)
    pitch_x = along_x + u(MIN_GAP_M, MAX_GAP_M, n)                 # between the rows
    pitch_y = along_y + u(MIN_GAP_M, MAX_GAP_M, n)                 # along a row
    turn = u(-GROUP_TURN_DEG, GROUP_TURN_DEG, n)
    slot_row = torch.randint(0, ROWS, (n,), generator=generator, device=dev)
    slot_col = torch.randint(0, COLS, (n,), generator=generator, device=dev)

    rows = torch.arange(ROWS, device=dev).repeat_interleave(COLS)           # 14 slots, row-major
    cols = torch.arange(COLS, device=dev).repeat(ROWS)
    local_x = (rows[None] - slot_row[:, None]) * pitch_x[:, None]           # the target's slot at the origin
    local_y = (cols[None] - slot_col[:, None]) * pitch_y[:, None]
    dx, dy = _rotate(local_x, local_y, turn[:, None])
    yaw = turn[:, None] + torch.where(sideways, 90.0, 0.0)[:, None] + u(-JITTER_DEG, JITTER_DEG, n, MAX_TILES)
    x = target_xy[:, :1] + dx + u(-JITTER_M, JITTER_M, n, MAX_TILES)
    y = target_xy[:, 1:] + dy + u(-JITTER_M, JITTER_M, n, MAX_TILES)

    # the target's slot first
    target_slot = slot_row * COLS + slot_col
    order = torch.argsort((torch.arange(MAX_TILES, device=dev)[None] != target_slot[:, None]).int(), dim=1, stable=True)
    tiles = torch.stack([x, y, yaw], -1).gather(1, order[..., None].expand(-1, -1, 3))
    tiles[:, 0, :2] = target_xy          # exactly where the hover pool solved for

    kind = torch.rand(n, generator=generator, device=dev)
    keep_p = torch.where(kind < KEEP["lone"], 0.0, torch.where(kind < KEEP["lone"] + KEEP["few"], FEW_KEEP_P, 1.0))
    present = torch.rand(n, MAX_TILES, generator=generator, device=dev) < keep_p[:, None]
    inside = ((tiles[..., 0] > NEIGHBOUR_X_RANGE[0]) & (tiles[..., 0] < NEIGHBOUR_X_RANGE[1])
              & (tiles[..., 1] > NEIGHBOUR_Y_RANGE[0]) & (tiles[..., 1] < NEIGHBOUR_Y_RANGE[1]))
    present = present & inside
    present[:, 0] = True
    return tiles, present


def even_hand(target_index, jitter_m=0.0, jitter_deg=0.0, generator=None, device=None):
    """even-hand14 with spot `target_index` (n, 0-13) as the target, its other 13 spots the neighbours: (tiles, present)
    as training_layouts. jitter: how far each tile is laid off its spot, as a person lays them."""
    spots = spec.spots()
    base = torch.tensor([[*s["base_xy"], s["yaw_deg"]] for s in spots], dtype=torch.float32, device=device)
    target_index = torch.as_tensor(target_index, device=device)
    n = target_index.shape[0]
    order = torch.argsort((torch.arange(MAX_TILES, device=device)[None] != target_index[:, None]).int(), dim=1, stable=True)
    tiles = base[order]
    noise = torch.rand(n, MAX_TILES, 3, generator=generator, device=device) * 2 - 1
    tiles = tiles + noise * torch.tensor([jitter_m, jitter_m, jitter_deg], device=device)
    return tiles, torch.ones(n, MAX_TILES, dtype=torch.bool, device=device)


def tile_corners(tiles):
    """... x 4 x 2 corners of each tile's footprint (base xy)."""
    hx, hy = TILE_LONG_M / 2, TILE_SHORT_M / 2
    cx = torch.tensor([hx, hx, -hx, -hx], device=tiles.device)
    cy = torch.tensor([hy, -hy, -hy, hy], device=tiles.device)
    rx, ry = _rotate(cx, cy, tiles[..., 2:3])
    return torch.stack([tiles[..., 0:1] + rx, tiles[..., 1:2] + ry], -1)


def min_gap(a, b):
    """Smallest distance between the footprints of tiles a and b (... x 3 each), from a separating-axis test: negative
    where they overlap. Exact for rectangles."""
    ca, cb = tile_corners(a), tile_corners(b)
    gaps = []
    for tile in (a, b):
        rad = torch.deg2rad(tile[..., 2])
        for axis in (torch.stack([torch.cos(rad), torch.sin(rad)], -1),
                     torch.stack([-torch.sin(rad), torch.cos(rad)], -1)):
            pa = (ca * axis[..., None, :]).sum(-1)
            pb = (cb * axis[..., None, :]).sum(-1)
            gaps.append(torch.maximum(pb.amin(-1) - pa.amax(-1), pa.amin(-1) - pb.amax(-1)))
    return torch.stack(gaps, -1).amax(-1)


def yaw_to_world_deg(yaw_base_deg):
    """A tile's yaw in the base frame as the world's (the base is pitched; spec._yaw_world, batched)."""
    R = torch.as_tensor(spec.base_rotation(), dtype=torch.float32, device=yaw_base_deg.device)
    a = torch.deg2rad(yaw_base_deg)
    axis = torch.stack([torch.cos(a), torch.sin(a), torch.zeros_like(a)], -1) @ R.T
    return torch.rad2deg(torch.atan2(axis[..., 1], axis[..., 0]))


def base_to_world(p):
    """Base-frame points (... x 3) in the world (spec.base_to_world, batched)."""
    R = torch.as_tensor(spec.base_rotation(), dtype=p.dtype, device=p.device)
    return p @ R.T + torch.as_tensor(spec.base_position(), dtype=p.dtype, device=p.device)


def world_to_base(p):
    R = torch.as_tensor(spec.base_rotation(), dtype=p.dtype, device=p.device)
    return (p - torch.as_tensor(spec.base_position(), dtype=p.dtype, device=p.device)) @ R


def table_z_base(xy):
    """The policy's table under base-frame xy (spec.TABLE_PLANE: config's, the bench's, unless SIMTWIN_POLICY_TABLE)."""
    z0, sx, sy = spec.TABLE_PLANE
    return z0 + sx * xy[..., 0] + sy * xy[..., 1]


def mat_z_base(xy):
    """The mat's top under base-frame xy, where the twin lays tiles (spec.mat_z: config's unless SIMTWIN_MAT=touched)."""
    z0, sx, sy = spec.MAT_PLANE
    return z0 + sx * xy[..., 0] + sy * xy[..., 1]


def laid_for_tops(xy, plane):
    """Over config's mat only (real_render refuses SIMTWIN_MAT=touched).
    Where mdp.place_tiles must lay tiles for their tops to centre on xy (... x 2, base frame) as the scan maps mean
    it: the top's centre at (x, y, plane + the tile's thickness), plane = (z0, slope x, slope y) the true table's.
    place_tiles takes where a tile stands on config's table and stacks the tile along the table's normal, which leans
    in the base frame: given the map's xy as they are, the tops land about 4 mm too far out."""
    z0, sx, sy = plane[..., 0], plane[..., 1], plane[..., 2]
    top = torch.cat([xy, (z0 + sx * xy[..., 0] + sy * xy[..., 1] + spec.TILE_SIZE_M[2])[..., None]], -1)
    stand = base_to_world(top)
    stand[..., 2] = 0.0                                       # straight down the normal, to config's table
    return world_to_base(stand)[..., :2]
