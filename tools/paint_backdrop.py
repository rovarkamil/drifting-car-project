"""Paints the 360 degree bay city behind the ramp and writes public/textures/bay.webp.

A heightfield world (coast, city blocks, forest, mountains) is ray cast column by
column into a cylindrical panorama, shaded in flat painted tones, then brushed
with a Kuwahara filter. Horizontally the image wraps; vertically it spans
tan(elevation) from TAN_TOP to TAN_BOTTOM.
"""
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "public" / "textures" / "bay.webp"

W, SS = 8192, 2
TAN_TOP, TAN_BOTTOM = 0.30, -0.80
HPX = int(round(W / (2 * np.pi) * (TAN_TOP - TAN_BOTTOM)))
EYE = 285.0
SUN_AZ = 2.3
SUN_TAN = 0.62
rng = np.random.default_rng(34)


def hexc(s):
    return np.array([int(s[i : i + 2], 16) for i in (0, 2, 4)], np.float32) / 255


def lerp(a, b, t):
    return a + (b - a) * t


def sstep(a, b, t):
    t = np.clip((t - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def hash2(i, j, seed):
    n = (i.astype(np.int64) * 374761393 + j.astype(np.int64) * 668265263 + seed * 144269) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFFFF).astype(np.float32) / 0xFFFFFF


def noise(x, z, scale, seed):
    x, z = x / scale, z / scale
    i, j = np.floor(x), np.floor(z)
    fx, fz = (x - i).astype(np.float32), (z - j).astype(np.float32)
    fx, fz = fx * fx * (3 - 2 * fx), fz * fz * (3 - 2 * fz)
    a, b = hash2(i, j, seed), hash2(i + 1, j, seed)
    c, d = hash2(i, j + 1, seed), hash2(i + 1, j + 1, seed)
    return lerp(lerp(a, b, fx), lerp(c, d, fx), fz) * 2 - 1


def fbm(x, z, scale, seed, octaves=4, ridged=False):
    out, amp, total = 0, 1.0, 0
    for o in range(octaves):
        n = noise(x + o * 91.7, z - o * 53.1, scale / 2**o, seed + o)
        out = out + amp * ((1 - 2 * np.abs(n)) if ridged else n)
        total += amp
        amp *= 0.5
    return out / total


# ------------------------------------------------------------------ world
def shore_distance(x, z):
    """Positive on land. The bay opens towards -x and curls round to the south."""
    r = np.hypot(x, z)
    a = np.arctan2(z, x)
    bend = 520 * np.sin(z / 900) + 260 * np.sin(z / 370 + 1.3)
    coast = x + 620 + bend * 0.55 + 0.00009 * (z - 300) ** 2 * np.sign(z + 1500) * 0.6
    headland = 1150 - np.hypot((x + 2350) / 1.5, z - 2650)
    far_shore = r - 9500 - 2200 * np.sin(a * 3 + 0.6) - 900 * np.sin(a * 7)
    isle = 520 - np.hypot((x + 4300) / 1.7, z + 1200)
    return np.maximum(np.maximum(coast, headland), np.maximum(far_shore, isle)) + 45 * noise(x, z, 260, 5)


def terrain(x, z):
    r = np.hypot(x, z)
    s = shore_distance(x, z)
    a = np.arctan2(z, x)
    knoll = 96 * np.exp(-((r / 210) ** 2)) + 26 * np.exp(-((r / 520) ** 2)) + 7 * fbm(x, z, 190, 25) * np.exp(-((r / 700) ** 2))
    inland = np.clip(s, 0, None)
    flat = 5 * sstep(0, 80, inland) + 14 * sstep(200, 1500, inland)
    hills = sstep(1500, 3400, inland) * (95 + 150 * np.clip(fbm(x, z, 1700, 11), -0.4, 1))
    spur = 190 * np.exp(-(((a - 0.95) / 0.30) ** 2)) * sstep(700, 1700, r) * (0.7 + 0.5 * fbm(x, z, 700, 21))
    spur2 = 150 * np.exp(-(((a + 1.75) / 0.25) ** 2)) * sstep(900, 1900, r) * sstep(100, 700, inland)
    ranges = sstep(7000, 15000, r) * (480 + 620 * np.clip(fbm(x, z, 11000, 31, 3), -0.2, 1))
    ranges2 = sstep(17000, 30000, r) * (1100 + 1400 * np.clip(fbm(x, z, 18000, 41, 3), -0.2, 1))
    # Distant shores rise gently; a sheer coast would alias into stripes at this range.
    ranges = ranges * (0.02 + 0.98 * sstep(0, 5200, inland))
    ranges2 = ranges2 * (0.02 + 0.98 * sstep(0, 7000, inland))
    isle = 120 * np.exp(-((np.hypot((x + 4300) / 1.7, z + 1200) / 330) ** 2)) + 210 * np.exp(-((np.hypot((x + 2350) / 1.5, z - 2650) / 620) ** 2))
    land = 1.2 + knoll + flat + hills + spur + spur2 + isle + ranges + ranges2
    return np.where(s > 0, land, -4.0 + 0.0 * s), s


# City layout: rotated street grid, each block split into lots.
STREET = 0.36
BX, BZ = 92.0, 66.0


def city_fields(x, z, ground, shore):
    c, s = np.cos(STREET), np.sin(STREET)
    u, v = c * x + s * z, -s * x + c * z
    bi, bj = np.floor(u / BX), np.floor(v / BZ)
    fu, fv = u - bi * BX, v - bj * BZ
    street = 7.5
    split_u = np.where(hash2(bi, bj, 3) > 0.45, 3, 2)
    split_v = np.where(hash2(bi, bj, 4) > 0.35, 2, 1)
    wu, wv = (BX - 2 * street) / split_u, (BZ - 2 * street) / split_v
    li = np.clip(np.floor((fu - street) / wu), 0, split_u - 1)
    lj = np.clip(np.floor((fv - street) / wv), 0, split_v - 1)
    kid = bi * 7 + li, bj * 5 + lj
    r1, r2, r3 = hash2(*kid, 7), hash2(*kid, 8), hash2(*kid, 9)
    hx, hz = wu * (0.30 + 0.15 * r1), wv * (0.30 + 0.15 * r2)
    cx = street + (li + 0.5) * wu
    cz = street + (lj + 0.5) * wv
    dx, dz = fu - cx, fv - cz

    # Density is judged at the block centre so a tower is never cut in half.
    ub, vb = (bi + 0.5) * BX, (bj + 0.5) * BZ
    xb, zb = c * ub - s * vb, s * ub + c * vb
    gb, sb = terrain(xb, zb)
    rb = np.hypot(xb, zb)
    downtown = np.exp(-((np.hypot(xb - 200, zb + 1500) / 620) ** 2)) + np.exp(-((np.hypot(xb + 150, zb - 1650) / 700) ** 2)) + 0.8 * np.exp(-((np.hypot(xb - 1500, zb - 150) / 520) ** 2))
    beachfront = np.exp(-(((sb - 150) / 110) ** 2))
    allowed = (sb > 85) & (gb < 62) & (rb > 700) & (rb < 5600)
    keep = r3 < 0.42 + 0.55 * np.clip(downtown + beachfront * 0.6, 0, 1) + 0.18 * sstep(3000, 1500, rb)
    tall = 9 + 15 * r1 + (28 + 105 * r2**1.7) * np.clip(downtown, 0, 1.1) + 42 * beachfront * r3
    inside = (np.abs(dx) < hx) & (np.abs(dz) < hz) & allowed & keep
    podium = (np.abs(dx) < hx * 1.18) & (np.abs(dz) < hz * 1.18) & allowed & keep & (tall > 45)
    height = np.where(inside, tall, np.where(podium, 9.0, 0.0))
    # Rooftop plant rooms give the skyline small steps.
    top = inside & (np.abs(dx + hx * 0.2) < hx * 0.45) & (np.abs(dz) < hz * 0.4) & (tall > 22)
    height = height + np.where(top, 3.5 + 4 * r3, 0)
    road = allowed & ((fu < street - 2) | (fu > BX - street + 2) | (fv < street - 2) | (fv > BZ - street + 2))
    return height.astype(np.float32), road, allowed, r2, r3, dx, dz, hx, hz


def canopy(x, z, size, seed):
    """Tree crowns as jittered domes; returns height in [0,1] and a per tree tint."""
    gx, gz = np.floor(x / size), np.floor(z / size)
    best = np.zeros(x.shape, np.float32)
    tint = np.zeros(x.shape, np.float32)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            a, b = gx + i, gz + j
            px = (a + 0.15 + 0.7 * hash2(a, b, seed)) * size
            pz = (b + 0.15 + 0.7 * hash2(a, b, seed + 1)) * size
            rad = size * (0.50 + 0.35 * hash2(a, b, seed + 2))
            d = np.sqrt(np.clip(1 - ((x - px) ** 2 + (z - pz) ** 2) / rad**2, 0, 1)) * (0.6 + 0.4 * hash2(a, b, seed + 3))
            m = d > best
            best = np.where(m, d, best)
            tint = np.where(m, hash2(a, b, seed + 4), tint)
    return best.astype(np.float32), tint


class Grid:
    def __init__(self, half, step, crown):
        self.half, self.step = half, step
        ax = np.arange(-half, half, step, dtype=np.float32) + step / 2
        x, z = np.meshgrid(ax, ax, indexing="ij")
        g, s = terrain(x, z)
        self.ground = g.astype(np.float32)
        self.shore = s.astype(np.float32)
        h = self.ground.copy()
        self.kind = np.zeros(x.shape, np.uint8)  # 0 water 1 sand 2 green 3 road 4 building 5 lot
        self.kind[s > 0] = 1
        self.kind[s > (38 if step < 10 else -1)] = 2
        self.tint = np.zeros(x.shape, np.float32)
        if step < 10:
            b, road, allowed, r2, r3, dx, dz, hx, hz = city_fields(x, z, g, s)
            self.kind[allowed & (s > 38)] = 5
            self.kind[road & (s > 38)] = 3
            self.kind[b > 0] = 4
            green = (self.kind == 2) | ((self.kind == 5) & (noise(x, z, 60, 77) > -0.05))
            cr, tint = canopy(x, z, crown, 60)
            open_ground = noise(x, z, 170, 88) > 0.66
            cr = np.where(green & ~open_ground, cr, 0)
            self.kind[(self.kind == 5) & (cr > 0.05)] = 2
            h = h + b + cr * crown * 0.75
            self.tint = np.where(b > 0, r2, tint).astype(np.float32)
            self.tint2 = r3.astype(np.float32)
            self.dx, self.dz, self.hx, self.hz = (q.astype(np.float32) for q in (dx, dz, hx, hz))
            self.crown = cr
        else:
            self.tint2 = self.dx = self.dz = self.hx = self.hz = self.crown = self.tint
        h = np.where(self.kind == 0, 0, h)
        self.h = h.astype(np.float32)
        if step > 10:
            self.h = cv2.GaussianBlur(self.h, (0, 0), 1.4)
        gx, gz = np.gradient(self.h, step)
        self.sunlit = np.clip((-gx * np.cos(SUN_AZ) - gz * np.sin(SUN_AZ) + SUN_TAN) / np.sqrt(gx**2 + gz**2 + 1) / np.hypot(1, SUN_TAN), -1, 1).astype(np.float32)
        # Height below which each cell sits in cast shadow.
        sh = np.full(h.shape, -1e3, np.float32)
        reach = 26 if step < 10 else 14
        for n in range(1, reach + 1):
            d = n * step * (1.6 if step < 10 else 1.0)
            ox, oz = int(round(np.cos(SUN_AZ) * d / step)), int(round(np.sin(SUN_AZ) * d / step))
            if ox == 0 and oz == 0:
                continue
            sh = np.maximum(sh, np.roll(self.h, (-ox, -oz), (0, 1)) - d * SUN_TAN)
        self.shadow = sh

    def index(self, x, z):
        n = self.h.shape[0]
        i = np.clip(((x + self.half) / self.step).astype(np.int32), 0, n - 1)
        j = np.clip(((z + self.half) / self.step).astype(np.int32), 0, n - 1)
        return i, j


print("world")
grids = [Grid(760, 0.5, 6.0), Grid(4600, 2.3, 10.0), Grid(52000, 26.0, 10.0)]

# ------------------------------------------------------------------ ray cast
print("ray cast", W * SS, HPX * SS)
ranges = np.concatenate([np.geomspace(40, 755, 1500), np.geomspace(757, 4590, 2100), np.geomspace(4600, 50000, 1600)]).astype(np.float32)
level = np.where(ranges < 756, 0, np.where(ranges < 4595, 1, 2))
tans = np.linspace(TAN_TOP, TAN_BOTTOM, HPX * SS, dtype=np.float32)
haze_far, haze_near = hexc("b7c3e4"), hexc("8f9fd0")


def paint_clouds():
    """Cumulus as one relief: domes are merged, softened and lit from the upper left."""
    w, h = W, HPX // 2
    px = W / (2 * np.pi)
    relief = np.zeros((h, w), np.float32)
    for k in range(12):
        x0 = (k + rng.uniform(0.1, 0.9)) / 12 * w
        base = (TAN_TOP - rng.uniform(0.060, 0.120)) * px
        span = rng.uniform(130, 330)
        for u in rng.normal(0, 0.45, int(span / 2.2)).clip(-1, 1):
            lift = (1 - abs(u) ** 1.5) * span * 0.26
            r = rng.uniform(0.5, 1) * (9 + 0.42 * lift)
            cx, cy = x0 + u * span, base - r * 0.45 - rng.uniform(0, 1) * lift
            ys = np.arange(max(0, int(cy - r)), min(h, int(cy + r) + 1))
            cols = np.arange(int(cx - r), int(cx + r) + 1)
            d = 1 - ((cols - cx)[None] ** 2 + (ys - cy)[:, None] ** 2) / r**2
            idx = np.ix_(ys, cols % w)
            relief[idx] = np.maximum(relief[idx], np.sqrt(np.clip(d, 0, 1)) * r)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    turn = xx / w * 2 * np.pi
    ring = w / (2 * np.pi)
    wob = fbm(np.cos(turn) * ring + yy * 1.7, np.sin(turn) * ring - yy * 1.3, 26, 171, 3)
    relief = cv2.GaussianBlur(relief, (0, 0), 1.6)
    mask = sstep(2.0, 4.5, relief + 5 * wob * np.clip(relief / 4, 0, 1))
    soft = cv2.GaussianBlur(relief, (0, 0), 3.0) + 7 * wob
    gy, gx = np.gradient(soft)
    f = (gy * 0.80 + gx * 0.45) / np.sqrt(1 + gx**2 + gy**2) + 0.012 * soft
    col = lerp(hexc("b3c2e4"), hexc("d6dcef"), sstep(-0.16, -0.06, f)[..., None])
    col = lerp(col, hexc("fbf3ea"), sstep(0.16, 0.26, f)[..., None])
    out = np.concatenate([col, mask[..., None]], 2).astype(np.float32)
    out = cv2.resize(out, (W * SS, h * SS), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    return np.concatenate([out, np.zeros((HPX * SS - h * SS, W * SS, 4), np.float32)], 0)


CLOUDS = paint_clouds()


def pick(name, i, j, lv):
    out = np.empty(i.shape, np.float32)
    for q, g in enumerate(grids):
        m = lv == q
        out[m] = getattr(g, name)[i[m], j[m]]
    return out


def shade_columns(az):
    ca, sa = np.cos(az)[:, None], np.sin(az)[:, None]
    X, Z = ca * ranges[None], sa * ranges[None]
    H = np.empty(X.shape, np.float32)
    I, J = np.empty(X.shape, np.int32), np.empty(X.shape, np.int32)
    for q, g in enumerate(grids):
        m = level == q
        i, j = g.index(X[:, m], Z[:, m])
        I[:, m], J[:, m] = i, j
        H[:, m] = g.h[i, j]
    slope = np.maximum.accumulate((H - EYE) / ranges[None], axis=1)
    K = np.stack([np.searchsorted(row, tans, side="left") for row in slope])
    sky = K >= len(ranges)
    K = np.minimum(K, len(ranges) - 1)
    cols = np.arange(len(az))[:, None]
    i, j, lv, r = I[cols, K], J[cols, K], level[K], ranges[K]
    x, z = X[cols, K], Z[cols, K]
    y = EYE + tans[None] * r
    h = pick("h", i, j, lv)
    kind = pick("kind", i, j, lv).astype(np.uint8)
    lit = pick("sunlit", i, j, lv)
    tint = pick("tint", i, j, lv)
    shaded = pick("shadow", i, j, lv) > np.minimum(y, h) + 0.6
    shore = pick("shore", i, j, lv)
    n1 = fbm(x, z, 90, 101, 3)
    n2 = noise(x, z, 14, 111)

    # Vegetation and open ground: three flat tones with warm lights and violet shade.
    f = lit * 0.9 + 0.12 * n1 + 0.10 * (tint - 0.5)
    f = np.where(shaded, np.minimum(f, 0.18), f)
    deep, mid, light, top = hexc("35506a"), hexc("56795f"), hexc("8a9f5e"), hexc("c9bd77")
    green = lerp(deep, mid, sstep(0.10, 0.24, f)[..., None])
    green = lerp(green, light, sstep(0.42, 0.52, f)[..., None])
    green = lerp(green, top, (sstep(0.70, 0.78, f) * 0.75)[..., None])
    col = green

    # Bare hill faces turn ochre pink like the reference's sunlit ridges.
    far = lv == 2
    ridge = far & (kind == 2)
    rf = 0.50 + (lit - 0.527) * 1.7 + 0.10 * fbm(x, z, 1400, 121, 3)
    rock = lerp(hexc("5868a4"), hexc("8d9c90"), sstep(0.22, 0.38, rf)[..., None])
    rock = lerp(rock, hexc("e6b08e"), (sstep(0.64, 0.78, rf) * 0.8)[..., None])
    col = np.where(ridge[..., None], rock, col)

    # Water: bright shallows, deeper blue offshore, long horizontal strokes.
    depth = np.clip(-shore, 0, None)
    streak = noise(az[:, None] * 260, tans[None] * 5200 / (1 + r / 1500), 1.0, 131)
    sea = lerp(hexc("a7d6e2"), hexc("6fb0dd"), sstep(0, 170, depth)[..., None])
    sea = lerp(sea, hexc("4a86cb"), sstep(160, 1500, depth)[..., None])
    sea = sea + (0.030 * np.sign(streak) * (np.abs(streak) > 0.42))[..., None]
    foam = (depth > 3) & (depth < 13 + 6 * n1) | ((depth > 24) & (depth < 28 + 5 * n2))
    sea = np.where((foam & (r < 6000))[..., None], hexc("eaf3f6"), sea)
    col = np.where((kind == 0)[..., None], sea, col)

    col = np.where((kind == 1)[..., None], lerp(hexc("d8c3a6"), hexc("f0dcb8"), sstep(-0.2, 0.3, n1)[..., None]), col)
    road = np.where(shaded[..., None], hexc("6f74a4"), hexc("a79fb4"))
    col = np.where((kind == 3)[..., None], road, col)
    lot = np.where(shaded[..., None], hexc("6d77a2"), hexc("b9a7a4"))
    col = np.where((kind == 5)[..., None], lot, col)

    # Buildings: find which face the ray met, then paint floors and window bays.
    b = kind == 4
    dx, dz, hx, hz = (pick(k, i, j, lv) for k in ("dx", "dz", "hx", "hz"))
    t2 = pick("tint2", i, j, lv)
    face_u = (hx - np.abs(dx)) < (hz - np.abs(dz))
    c, s = np.cos(STREET), np.sin(STREET)
    nx = np.where(face_u, np.sign(dx) * c, -np.sign(dz) * s)
    nz = np.where(face_u, np.sign(dx) * s, np.sign(dz) * c)
    wall_lit = nx * np.cos(SUN_AZ) + nz * np.sin(SUN_AZ) > 0.12
    wall_lit &= ~shaded
    wall = b & (y < h - 0.8)
    walls = np.stack([hexc(q) for q in ("f6e3d0", "eec4a6", "d3cbe0", "ecd3a4", "cf9f94", "b9c8e2")])
    base = walls[np.clip((t2 * 6).astype(int), 0, 5)]
    shade_wall = base * hexc("8088bd") * 0.98 + 0.04
    wc = np.where(wall_lit[..., None], base, shade_wall)
    along = np.where(face_u, dz, dx)
    floor = np.mod(y, 3.6) / 3.6
    bay = np.mod(along + 50, 4.2) / 4.2
    win = (floor > 0.34) & (floor < 0.80) & np.where(tint > 0.5, (bay > 0.2) & (bay < 0.82), True)
    fade = np.clip(1.25 - r / 2600, 0.12, 1)
    glassc = np.where(wall_lit[..., None], hexc("93a4c8"), hexc("4c5a92"))
    wc = np.where((win & wall)[..., None], lerp(wc, glassc, (0.72 * fade)[..., None]), wc)
    roof = np.where(shaded[..., None], hexc("9497bf"), lerp(hexc("d9c2bd"), hexc("cf8d78"), (t2 > 0.72).astype(np.float32)[..., None]))
    col = np.where(b[..., None], np.where(wall[..., None], wc, roof), col)

    # Aerial perspective, bluer up close and paler at the horizon.
    a = 1 - np.exp(-np.clip(r - 250, 0, None) / 8200)
    haze = lerp(haze_near, haze_far, sstep(1500, 16000, r)[..., None])
    col = lerp(col, haze, (np.clip(a, 0, 0.93) * 0.70)[..., None])

    t = tans[None]
    skyc = lerp(hexc("d6e0f1"), hexc("78a6e2"), sstep(0.02, 0.30, t)[..., None] * np.ones((len(az), 1, 1), np.float32))
    a0 = int(round(az[0] / (2 * np.pi) * W * SS))
    cl = CLOUDS[:, a0 : a0 + len(az)].transpose(1, 0, 2)
    skyc = lerp(skyc, cl[..., :3], cl[..., 3:] * 0.96)
    skyc = lerp(skyc, haze_far, (0.55 * sstep(0.12, 0.0, t))[..., None])
    return np.where(sky[..., None], skyc, col).transpose(1, 0, 2).astype(np.float32)


az = (np.arange(W * SS) + 0.5) / (W * SS) * 2 * np.pi
rows = []
for k in range(0, W * SS, 512):
    block = shade_columns(az[k : k + 512].astype(np.float32))
    rows.append(cv2.resize(block, (block.shape[1] // SS, HPX), interpolation=cv2.INTER_AREA))
img = np.concatenate(rows, 1)


# ------------------------------------------------------------------ brushwork
def kuwahara(src, r):
    """Each pixel takes the mean of its calmest quadrant, which reads as flat strokes."""
    pad = r * 2
    p = cv2.copyMakeBorder(src, pad, pad, 0, 0, cv2.BORDER_REFLECT)
    p = np.concatenate([p[:, -pad:], p, p[:, :pad]], 1)
    k = (r + 1, r + 1)
    mean = cv2.blur(p, k)
    var = (cv2.blur(p * p, k) - mean * mean).sum(2)
    o = r // 2 + (r % 2)
    best, out = None, None
    for dx, dy in ((-o, -o), (o, -o), (-o, o), (o, o)):
        m, v = np.roll(mean, (dy, dx), (0, 1)), np.roll(var, (dy, dx), (0, 1))
        if best is None:
            best, out = v, m
        else:
            t = v < best
            out = np.where(t[..., None], m, out)
            best = np.where(t, v, best)
    return out[pad:-pad, pad:-pad]


print("brush")
painted = kuwahara(img, 3)
# Keep the city crisp where it is far away, loosen the strokes on the near forest.
v = np.linspace(TAN_TOP, TAN_BOTTOM, HPX)[:, None, None]
loose = kuwahara(kuwahara(img, 7), 4)
painted = lerp(painted, loose, sstep(-0.30, -0.50, v))
detail = img - cv2.GaussianBlur(img, (0, 0), 1.6)
painted = painted + detail * 0.35

stroke = cv2.GaussianBlur(rng.normal(size=(HPX, W)).astype(np.float32), (0, 0), sigmaX=9, sigmaY=1.2)
stroke /= stroke.std()
painted *= 1 + 0.018 * stroke[..., None]
g = painted.mean(2, keepdims=True)
painted = g + (painted - g) * 1.10
OUT.parent.mkdir(parents=True, exist_ok=True)
out = (np.clip(painted, 0, 1) * 255 + 0.5).astype(np.uint8)[:, :, ::-1]
cv2.imwrite(str(OUT), out, [cv2.IMWRITE_WEBP_QUALITY, 88])
print(OUT, out.shape, OUT.stat().st_size // 1024, "KB")
