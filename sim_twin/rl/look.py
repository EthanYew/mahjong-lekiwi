"""The wrist picture's look made again from the renderer's own parts (docs/sim_rl_pickup.md, step 3): the mat's print,
which Newton can't draw, and the light.

Newton shades a point as its colour times (a soft ambient light by the way the surface faces, plus one directional light
with shadows). Asked for the colour, the facing, the distance and the unclipped light beside the picture, the light
comes apart from the colour exactly (`direct_light`), and the picture is put together again (`relight`) with:
- the mat printed: the real mat's photo where the bench has it (assets/standard_mat.jpg, as build_usd.build_mat lays
  it) or anywhere, stripes of any width, colour and direction, or plain as drawn;
- the light's balance: its level, how much of it is the directional light, and how dark its shadows are (Newton leaves
  30% of the light in them);
- a gloss on the tiles: the light's highlight, and the sky's reflection at a glancing angle.

Only torch here, no Isaac: camera.relit_wrist_rgb feeds it. `Draws` holds each copy's look for the episode, drawn from a
generator of its own, so a picture with the look and one without it differ in nothing else.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields
from pathlib import Path

import torch

from sim_twin import spec

ASSETS = Path(__file__).resolve().parents[1] / "assets"
PLAIN, PHOTO, STRIPES = 0, 1, 2
PRINT_SHARES = (1 / 3, 1 / 3, 1 / 3)        # plain, the photo, stripes
N_STRIPES, N_COLOURS = 64, 6
STRIPE_M = (0.004, 0.040)                   # the real mat's run from about 4 to 25 mm
TEXTURE_PX_PER_MM = 1.0                     # about the picture's own at the hover: finer only aliases
SHADOW_LEFT = 0.3                           # newton's lighting.py, shadow_min_visibility
SKY, GROUND = (0.4, 0.4, 0.45), (0.1, 0.1, 0.12)    # newton's render.py, its ambient light (times 0.5)
NEWTON_LIGHT = (-0.57735026, 0.57735026, -0.57735026)       # the way its default light travels, in the world
NEWTON_DIRECT_SHARE = 0.577 / (0.577 + 0.2)         # of the light on the level mat as Newton draws it
NEWTON_LEVEL = 0.577 + 0.2


def to_linear(c):
    return torch.where(c <= 0.04045, c / 12.92, ((c.clamp_min(0) + 0.055) / 1.055) ** 2.4)


def to_srgb(c):
    c = c.clamp(0, 1)
    return torch.where(c <= 0.0031308, c * 12.92, 1.055 * c.clamp_min(1e-8) ** (1 / 2.4) - 0.055)


def light_travel(azimuth_deg, elevation_deg):
    """The way the light travels (world, unit) from an azimuth (+x toward +y) and elevation, as scene.lights has them."""
    a, e = math.radians(azimuth_deg), math.radians(elevation_deg)
    return (-math.cos(e) * math.cos(a), -math.cos(e) * math.sin(a), -math.sin(e))


@dataclass
class Draws:
    """Each copy's look (n x ...)."""
    kind: torch.Tensor          # PLAIN, PHOTO or STRIPES
    shift: torch.Tensor         # x 2: the print moved, m
    yaw: torch.Tensor           # the print turned, rad
    tint: torch.Tensor          # x 3: the print's colours times this
    edges: torch.Tensor         # x N_STRIPES: the stripes' far edges, m
    colours: torch.Tensor       # x N_STRIPES x 3: their colours, linear
    level: torch.Tensor         # the light on the open mat
    direct: torch.Tensor        # the directional light's share of it
    shadow: torch.Tensor        # what's left of the directional light in a shadow
    gloss: torch.Tensor         # the tiles' highlight
    sheen: torch.Tensor         # ... and their glancing reflection

    def put(self, ids, other):
        for f in fields(self):
            getattr(self, f.name)[ids] = getattr(other, f.name)


def draw(n, device, generator=None, shares=PRINT_SHARES):
    """Training's looks: n of them."""
    u = lambda lo, hi, *s: torch.rand(n, *s, device=device, generator=generator) * (hi - lo) + lo  # noqa: E731
    pick = u(0, 1)
    kind = torch.where(pick < shares[0], PLAIN, torch.where(pick < shares[0] + shares[1], PHOTO, STRIPES))
    photo = kind == PHOTO
    yaw = torch.where(photo, u(-0.17, 0.17), u(-math.pi / 2, math.pi / 2))      # the photo near the bench's way round
    palette = to_linear(u(0.05, 0.95, N_COLOURS, 3))
    which = torch.randint(0, N_COLOURS, (n, N_STRIPES), device=device, generator=generator)
    return Draws(kind=kind, shift=u(-0.2, 0.2, 2), yaw=yaw, tint=u(0.7, 1.3, 3), edges=u(*STRIPE_M, N_STRIPES).cumsum(1),
                 colours=palette.gather(1, which[..., None].expand(-1, -1, 3)), level=u(0.45, 1.0), direct=u(0.2, 0.9),
                 shadow=u(0.0, 0.5), gloss=u(0.0, 0.4), sheen=u(0.0, 0.5))


def fixed(n, device, printed=True, lit=True, direct=0.85):
    """One look for every copy, the bench's as far as it's known: the real mat's photo in its fitted place (`printed`),
    a hard light with dark shadows and a gloss on the tiles (`lit`; fit_lighting.py's fill share of 0.15 for both its
    sessions). With neither it is the picture as Newton draws it."""
    one = lambda v: torch.full((n,), float(v), device=device)  # noqa: E731
    return Draws(kind=torch.full((n,), PHOTO if printed else PLAIN, dtype=torch.long, device=device),
                 shift=torch.zeros(n, 2, device=device), yaw=one(0), tint=torch.ones(n, 3, device=device),
                 edges=torch.ones(n, N_STRIPES, device=device).cumsum(1), colours=torch.zeros(n, N_STRIPES, 3, device=device),
                 level=one(NEWTON_LEVEL), direct=one(direct if lit else NEWTON_DIRECT_SHARE),
                 shadow=one(0.05 if lit else SHADOW_LEFT), gloss=one(0.25 if lit else 0), sheen=one(0.25 if lit else 0))


class MatPhoto:
    """assets/standard_mat.jpg by base-frame place, as build_usd.build_mat lays it: repeated along the stripes,
    mirrored across them past the photo's edges."""

    def __init__(self, device):
        import numpy as np
        from PIL import Image
        meta = json.loads((ASSETS / "standard_mat.json").read_text())
        self.length, self.width = meta["size_m"]
        self.x0, self.y0 = spec.MAT_X_RANGE_M[0], spec.MAT_Y_CENTRE_M - self.width / 2
        self.flip, self.offset = meta.get("y_flip", False), meta.get("y_offset_m", 0.0)
        size = [round(v * 1000 * TEXTURE_PX_PER_MM) for v in (self.length, self.width)]
        image = Image.open(ASSETS / "standard_mat.jpg").convert("RGB").resize(size, Image.Resampling.BOX)
        self.texture = to_linear(torch.as_tensor(np.array(image), device=device).float() / 255)     # rows x columns x 3

    def at(self, xy):
        """Linear colour at base-frame places (... x 2)."""
        h, w = self.texture.shape[:2]
        u = torch.remainder((xy[..., 0] - self.x0) / self.length, 1.0)
        v = (xy[..., 1] + self.offset - self.y0) / self.width
        v = (torch.remainder(v + 1, 2) - 1).abs()
        v = 1 - v if self.flip else v
        return self.texture[((1 - v) * h).long().clamp(0, h - 1), (u * w).long().clamp(0, w - 1)]     # v = 0: the last row


def printed(d: Draws, photo: MatPhoto, xy):
    """The mat's printed colour (linear) at base-frame places n x H x W x 2; PLAIN copies' mean nothing."""
    c, s = torch.cos(d.yaw)[:, None, None], torch.sin(d.yaw)[:, None, None]
    x, y = xy[..., 0] - 0.2, xy[..., 1]                             # turned about the middle of the tiles
    moved = torch.stack([c * x + s * y + 0.2, -s * x + c * y], -1) + d.shift[:, None, None]
    n = len(xy)
    across = (moved[..., 1] + 0.6).reshape(n, -1).contiguous()       # the stripes start well off the table
    k = torch.searchsorted(d.edges, across).clamp(max=N_STRIPES - 1)
    stripes = d.colours.gather(1, k[..., None].expand(-1, -1, 3)).reshape(*xy.shape[:-1], 3)
    out = torch.where((d.kind == PHOTO)[:, None, None, None], photo.at(moved), stripes)
    return (out * d.tint[:, None, None]).clamp(0, 1)


def ambient(normals):
    """Newton's ambient light by the way a surface faces (world normals ... x 3)."""
    h = (0.5 * (normals[..., 2:] + 1)).clamp(0, 1)
    return 0.5 * (h * normals.new_tensor(SKY) + (1 - h) * normals.new_tensor(GROUND))


def direct_light(hdr, albedo, normals):
    """The directional light on each pixel (... ), shadows in it: what the ambient light doesn't explain."""
    k = albedo.argmax(-1, keepdim=True)                              # the strongest channel: least rounding
    total = hdr.gather(-1, k) / albedo.gather(-1, k).clamp_min(1e-3)
    return (total - ambient(normals).gather(-1, k))[..., 0].clamp_min(0)


def relight(d: Draws, colour, normals, direct, travel, view, tiles):
    """The picture (sRGB, n x H x W x 3) from linear colours, world normals, `direct_light`, the way the light travels,
    the way each pixel looks (unit, from the camera) and the tiles' mask."""
    e = lambda v: v[:, None, None]  # noqa: E731
    to_light = -travel
    facing = (normals * to_light).sum(-1).clamp_min(0)
    seen = torch.where(facing > 1e-3, direct / facing.clamp_min(1e-3), torch.zeros_like(direct)).clamp(0, 1)
    seen = ((seen - SHADOW_LEFT) / (1 - SHADOW_LEFT)).clamp(0, 1)              # 1 lit, 0 in a shadow
    seen = e(d.shadow) + (1 - e(d.shadow)) * seen
    level_light = to_light[2].clamp_min(0.2)
    soft = ambient(normals) / ambient(normals.new_tensor([0.0, 0.0, 1.0])).mean()
    light = (e(d.level * (1 - d.direct))[..., None] * soft
             + (e(d.level * d.direct) * facing / level_light * seen)[..., None])
    half = torch.nn.functional.normalize(to_light - view, dim=-1)
    shine = e(d.gloss) * (normals * half).sum(-1).clamp(0, 1) ** 60 * seen * e(d.direct)
    glance = e(d.sheen) * (1 + (normals * view).sum(-1)).clamp(0, 1) ** 4 * e(d.level)
    return to_srgb(colour * light + ((shine + glance) * tiles)[..., None])
