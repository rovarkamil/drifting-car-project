"""Sculpts the Skyline R34 from signed distance fields and writes public/models/r34.glb.

Units are metres. x = lateral, y = up, z = forward, origin on the ground midway
between the axles. Only the x >= 0 half is evaluated; the mesh is mirrored.
"""
from pathlib import Path

import fast_simplification
import numpy as np
import trimesh
from scipy.interpolate import PchipInterpolator, splev, splprep
from scipy.ndimage import map_coordinates
from skimage.measure import marching_cubes

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "public" / "models" / "r34.glb"

H = 0.0085
AXLE_F, AXLE_R = 1.335, -1.330
WHEEL_R = 0.332

xs = np.arange(-3 * H, 1.06, H, dtype=np.float32)
ys = np.arange(0.04, 1.44, H, dtype=np.float32)
zs = np.arange(-2.52, 2.44, H, dtype=np.float32)
X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
AX = np.abs(X)


# ---------------------------------------------------------------- 2D helpers
def polygon_sdf(px, py, pts):
    pts = np.asarray(pts, dtype=np.float64)
    d = np.full(px.shape, 1e9)
    inside = np.zeros(px.shape, dtype=bool)
    for a, b in zip(pts, np.roll(pts, -1, axis=0)):
        ex, ey = b - a
        wx, wy = px - a[0], py - a[1]
        t = np.clip((wx * ex + wy * ey) / (ex * ex + ey * ey + 1e-12), 0, 1)
        d = np.minimum(d, (wx - t * ex) ** 2 + (wy - t * ey) ** 2)
        crosses = (a[1] > py) != (b[1] > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            inside ^= crosses & (px < a[0] + (py - a[1]) / (ey if ey else 1e-12) * ex)
    return np.where(inside, -1, 1) * np.sqrt(d)


class Profile:
    """A 2D SDF baked to a fine grid so it can be sampled with warped coordinates."""

    def __init__(self, pts, lo, hi, step=0.004):
        self.lo, self.step = lo, step
        u = np.arange(lo[0], hi[0], step)
        v = np.arange(lo[1], hi[1], step)
        U, V = np.meshgrid(u, v, indexing="ij")
        self.grid = polygon_sdf(U, V, pts).astype(np.float32)

    def __call__(self, u, v):
        c = np.stack([(u - self.lo[0]) / self.step, (v - self.lo[1]) / self.step])
        return map_coordinates(self.grid, c.reshape(2, -1), order=1, mode="nearest").reshape(u.shape)


def side_profile(pts):
    return Profile(pts, (-2.9, -0.2), (2.8, 1.7))


def smooth_closed(pts, n=260, s=0.0):
    p = np.asarray(pts + pts[:1], dtype=float)
    tck, _ = splprep(p.T, s=s, per=True, k=3)
    return np.stack(splev(np.linspace(0, 1, n, endpoint=False), tck), 1)


def smoothstep(a, b, t):
    t = np.clip((t - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def bell(t, c, w):
    return np.exp(-(((t - c) / w) ** 2))


# ---------------------------------------------------------------- 3D operators
def round_and(a, b, r):
    return np.minimum(-r, np.maximum(a, b)) + np.hypot(np.maximum(r + a, 0), np.maximum(r + b, 0))


def round_or(a, b, r):
    return -round_and(-a, -b, r)


def box(cx, cy, cz, hx, hy, hz, r=0.0, px=None, py=None, pz=None):
    qx = np.abs((AX if px is None else px) - cx) - hx + r
    qy = np.abs((Y if py is None else py) - cy) - hy + r
    qz = np.abs((Z if pz is None else pz) - cz) - hz + r
    outer = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2 + np.maximum(qz, 0) ** 2)
    return outer + np.minimum(np.maximum(qx, np.maximum(qy, qz)), 0) - r


def front_prism(pts):
    """Polygon in the (x, y) front view, extruded along z."""
    U, V = np.meshgrid(xs, ys, indexing="ij")
    return polygon_sdf(np.abs(U), V, pts).astype(np.float32)[:, :, None]


def top_prism(pts):
    U, V = np.meshgrid(xs, zs, indexing="ij")
    return polygon_sdf(np.abs(U), V, pts).astype(np.float32)[:, None, :]


def side_prism(pts):
    U, V = np.meshgrid(ys, zs, indexing="ij")
    return polygon_sdf(V, U, pts).astype(np.float32)[None, :, :]


# ---------------------------------------------------------------- body shell
print("body")
plan = PchipInterpolator(
    [-2.42, -2.36, -2.24, -2.05, -1.70, -1.33, -0.95, -0.60, 0.0, 0.60, 0.95, 1.33, 1.65, 1.90, 2.06, 2.18, 2.25, 2.285],
    [0.30, 0.68, 0.815, 0.858, 0.884, 0.893, 0.884, 0.862, 0.855, 0.862, 0.884, 0.893, 0.880, 0.852, 0.822, 0.765, 0.64, 0.34],
)
nose_x = np.array([0, 0.34, 0.60, 0.74, 0.82, 0.86, 0.95])
nose_drop = PchipInterpolator(nose_x, [0, 0.006, 0.032, 0.082, 0.165, 0.26, 0.40])
tail_drop = PchipInterpolator([0, 0.30, 0.68, 0.815, 0.858, 0.95], [0, 0.010, 0.050, 0.150, 0.27, 0.40])

side_body = side_profile([
    (2.270, 0.150), (2.290, 0.30), (2.286, 0.44), (2.268, 0.548), (2.232, 0.566),
    (2.205, 0.650), (2.158, 0.738), (1.85, 0.792), (1.45, 0.846), (1.05, 0.896), (0.74, 0.932),
    (0.30, 0.945), (-0.80, 0.955), (-1.62, 0.985), (-1.95, 1.000), (-2.285, 1.003),
    (-2.315, 0.960), (-2.300, 0.800), (-2.335, 0.700), (-2.400, 0.640), (-2.410, 0.45),
    (-2.375, 0.300), (-2.200, 0.215), (-1.75, 0.165), (1.75, 0.150),
])

z_warp = Z + nose_drop(np.clip(AX, 0, 0.95)) * smoothstep(1.2, 2.0, Z) - tail_drop(np.clip(AX, 0, 0.95)) * smoothstep(-1.3, -2.0, Z)

hood = smoothstep(0.70, 0.95, Z) * (1 - smoothstep(2.08, 2.20, Z))
bulge = 0.020 * (1 - smoothstep(0.33, 0.40, AX + 0.07 * (Z - 1.0)))
fender_crown = 0.014 * smoothstep(0.60, 0.70, AX) * bell(Z, 1.30, 0.55)
hood_dip = -0.006 * bell(AX, 0.55, 0.10)
lift = hood * (bulge + hood_dip) + fender_crown
crown = 0.030 * (AX / 0.85) ** 2

shell_side = side_body(z_warp, Y - lift + crown)

half_width = plan(np.clip(zs, -2.42, 2.285)).astype(np.float32)[None, None, :]
flare = (
    0.017 * bell(Z, AXLE_F, 0.40) * bell(Y, 0.60, 0.24)
    + 0.022 * bell(Z, AXLE_R, 0.46) * bell(Y, 0.62, 0.27)
)
shoulder = 0.36 * np.maximum(Y - 0.822, 0)
scallop = 0.016 * bell(Y, 0.60, 0.13) * smoothstep(1.02, 0.70, np.abs(Z + 0.02))
tuck = 0.18 * np.maximum(0.30 - Y, 0)
shell_plan = (AX - half_width - flare + shoulder + scallop + tuck) * 0.93

body_solid = round_and(shell_side, shell_plan, 0.022)

for zc, r in ((AXLE_F, 0.392), (AXLE_R, 0.384)):
    arch = np.hypot(np.hypot(Z - zc, Y - WHEEL_R - 0.004) - r, AX - 0.884) - 0.021
    body_solid = round_or(body_solid, np.maximum(arch, 0.30 - Y), 0.012)

skirt = box(0.846, 0.215, 0.0, 0.038, 0.058, 0.985, 0.012, py=Y - 0.02 * (AX - 0.846))
body_solid = np.minimum(body_solid, skirt)

# Front lip: a thin blade that follows the bumper's curve.
lip_z = Z + nose_drop(np.clip(AX, 0, 0.95))
lip = np.maximum(np.abs(Y - 0.126) - 0.017, np.maximum(lip_z - 2.325, np.maximum(1.70 - Z, AX - np.interp(zs, [1.7, 2.0, 2.2], [0.90, 0.865, 0.80])[None, None, :])))
body_solid = np.minimum(body_solid, lip)
rear_valance = box(0, 0.23, -2.24, 0.60, 0.04, 0.12, 0.012)
body_solid = np.minimum(body_solid, rear_valance)

# ---------------------------------------------------------------- greenhouse
print("greenhouse")
cabin_pts = [
    (0.900, 0.86), (0.800, 0.925), (0.520, 1.075), (0.230, 1.222), (0.080, 1.284), (-0.120, 1.328), (-0.400, 1.350),
    (-0.700, 1.342), (-0.960, 1.304), (-1.180, 1.232), (-1.460, 1.110), (-1.750, 0.985), (-1.900, 0.90),
]
cabin_side = side_profile(cabin_pts)
glass_curve = 0.13 * (AX / 0.70) ** 2
cabin_warp = Z + glass_curve * smoothstep(-0.25, 0.35, Z) - 0.10 * (AX / 0.70) ** 2 * smoothstep(-0.7, -1.2, Z)
cabin_plan = AX - (0.775 - 0.055 * smoothstep(-0.55, -1.7, Z)) + 0.46 * np.maximum(Y - 0.93, 0) + 0.10 * np.maximum(Y - 1.18, 0)
cabin_solid = round_and(cabin_side(cabin_warp, Y + 0.022 * (AX / 0.6) ** 2), cabin_plan * 0.90, 0.045)

door_window = side_prism([(0.500, 0.970), (0.270, 1.098), (0.020, 1.218), (-0.130, 1.258), (-0.390, 1.272), (-0.430, 0.972)])
quarter_window = side_prism([(-0.495, 0.974), (-0.458, 1.271), (-0.700, 1.256), (-0.880, 1.200), (-1.075, 1.090), (-1.150, 1.020), (-1.110, 0.982)])
side_glass = np.maximum(np.minimum(door_window, quarter_window) - 0.012, 0.50 - AX)
windshield = np.maximum(front_prism([(0, 0.952), (0.640, 0.946), (0.632, 0.975), (0.505, 1.205), (0.455, 1.232), (0.30, 1.250), (0, 1.262)]), 0.02 - Z)
rear_glass = np.maximum(front_prism([(0, 1.016), (0.560, 1.010), (0.572, 1.03), (0.460, 1.216), (0.42, 1.236), (0, 1.250)]), Z + 0.86)
windows = np.minimum(side_glass, np.minimum(windshield, rear_glass))

# ---------------------------------------------------------------- openings
print("openings")


def wheel_well(zc, r):
    ring = np.hypot(Z - zc, Y - WHEEL_R - 0.004) - r
    return np.maximum(ring, 0.50 - AX)


wells = np.minimum(wheel_well(AXLE_F, 0.374), wheel_well(AXLE_R, 0.366))
front_only = 1.75 - Z
main_intake = np.maximum(front_prism([(0, 0.190), (0.445, 0.190), (0.520, 0.405), (0.492, 0.440), (0, 0.440)]), front_only)
brake_duct = np.maximum(front_prism([(0.550, 0.215), (0.760, 0.235), (0.785, 0.345), (0.640, 0.412), (0.600, 0.405)]), 1.86 - Z)
grille = np.maximum(front_prism([(0, 0.594), (0.355, 0.594), (0.385, 0.676), (0, 0.690)]), front_only)
lamp = np.maximum(front_prism([(0.418, 0.590), (0.600, 0.562), (0.720, 0.566), (0.95, 0.606), (0.95, 0.712), (0.720, 0.735), (0.440, 0.702)]), 1.955 - Z)
hood_vent = np.maximum(top_prism([(0, 1.60), (0.175, 1.60), (0.255, 1.36), (0, 1.32)]), 0.70 - Y)
fender_vent = np.maximum(side_prism([(0.905, 0.560), (0.800, 0.585), (0.775, 0.700), (0.880, 0.690)]), 0.70 - AX)
tail_zone = Z + 2.1
tail_lights = np.full_like(X, 9.0)
for tx in (0.70, 0.475):
    tail_lights = np.minimum(tail_lights, np.maximum(np.hypot(AX - tx, Y - 0.815) - (0.088 if tx > 0.6 else 0.074), tail_zone))
carves = [main_intake, brake_duct, grille, lamp, hood_vent, fender_vent, tail_lights]
openings = np.minimum.reduce(carves)

paint_solid = round_or(body_solid, cabin_solid, 0.018)

# Trim that shares the paint: wing and mirrors.
print("wing, mirrors")
wing_y = 1.235 - 0.13 * (Z + 2.16)
wing = np.maximum(box(0, 0, -2.165, 0.735, 0.017, 0.135, 0.012, py=Y - wing_y - 0.012 * (AX / 0.7) ** 2), -9)
end_plate = box(0.742, 1.222, -2.165, 0.011, 0.062, 0.165, 0.010, py=Y + 0.13 * (Z + 2.16))
post = box(0.545, 1.10, -2.125, 0.016, 0.130, 0.060, 0.010, pz=Z + 0.22 * (Y - 1.10))
spoiler = np.minimum(wing, np.minimum(end_plate, post))

mx, my, mz = AX - 0.905, Y - 1.005, Z - 0.545 + 0.25 * (AX - 0.905)
mirror = np.maximum(((np.abs(mx / 0.108) ** 3.6 + np.abs(my / 0.066) ** 3.6 + np.abs(mz / 0.085) ** 2.4) ** (1 / 3.2) - 1) * 0.066, -(mz + 0.045))
stalk = box(0.805, 0.962, 0.560, 0.060, 0.014, 0.030, 0.010)
mirror = round_or(mirror, stalk, 0.02)

paint = np.maximum(paint_solid, -np.minimum(windows, np.minimum(openings, wells)))
paint = np.minimum(paint, np.minimum(spoiler, mirror))

# ---------------------------------------------------------------- inner parts
glass = np.maximum(np.maximum(cabin_solid + 0.011, 0.90 - Y), windows - 0.03)
inner = np.maximum(body_solid + 0.038, -wells)
lamp_shell = np.maximum(body_solid + 0.010, lamp - 0.004)
# Lens circles poke through a dark housing, so carve the housing around them.
lens = np.full_like(X, 9.0)
for lx, ly, lr in ((0.522, 0.640, 0.050), (0.672, 0.646, 0.056)):
    lens = np.minimum(lens, np.hypot(AX - lx, Y - ly) - lr)
lamp_glow = np.maximum(body_solid + 0.007, np.maximum(lens, 1.8 - Z))
indicator = np.maximum(body_solid + 0.006, np.maximum(front_prism([(0.768, 0.592), (0.95, 0.618), (0.95, 0.696), (0.768, 0.714)]), 1.965 - Z))
lamp_glow = np.minimum(lamp_glow, indicator)
tail_glow = np.maximum(body_solid + 0.012, tail_lights + 0.012)
intake_bars = np.maximum(np.minimum(np.abs(Y - 0.312) - 0.010, np.abs(AX - 0.27) - 0.009), np.maximum(body_solid + 0.018, main_intake))
exhaust = np.maximum(np.abs(np.hypot(AX - 0.52, Y - 0.285) - 0.052) - 0.007, np.maximum(-2.47 - Z, Z + 2.1))

# Aliased min() pairs leave sub-voxel slivers; they are dropped by component size below.


# ---------------------------------------------------------------- meshing
def sample(field, p):
    c = np.stack([(p[:, 0] - xs[0]) / H, (p[:, 1] - ys[0]) / H, (p[:, 2] - zs[0]) / H])
    return map_coordinates(field, c, order=1, mode="nearest")


def field_normals(field, p, e=0.006):
    g = []
    for k in range(3):
        o = np.zeros(3)
        o[k] = e
        a, b = p + o, p - o
        g.append(sample(field, np.c_[np.abs(a[:, 0]), a[:, 1:]]) - sample(field, np.c_[np.abs(b[:, 0]), b[:, 1:]]))
    n = np.stack(g, 1)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)


occluder = np.minimum(paint, inner)


def occlusion(p, n):
    ao = np.zeros(len(p))
    for h in (0.03, 0.07, 0.14):
        q = p + n * h
        ao += np.clip(sample(occluder, np.c_[np.abs(q[:, 0]), q[:, 1:]]) / h, 0, 1)
    return ao / 3


def mesh_field(field, target, min_faces=200):
    v, f, _, _ = marching_cubes(np.pad(field, 1, constant_values=1.0), 0.0, spacing=(H, H, H))
    v += np.array([xs[0], ys[0], zs[0]]) - H
    f = f[:, ::-1]
    m = trimesh.Trimesh(v, f, process=False)
    m = m.slice_plane([0, 0, 0], [1, 0, 0], cap=False)
    m.merge_vertices()
    parts = [c for c in m.split(only_watertight=False) if len(c.faces) > min_faces]
    m = trimesh.util.concatenate(parts)
    v, f = np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.int32)
    if len(f) > target:
        v, f = fast_simplification.simplify(v, f, 1 - target / len(f), agg=3)
    v[np.abs(v[:, 0]) < H * 0.6, 0] = 0
    n = field_normals(field, v)
    n[v[:, 0] == 0, 0] = 0
    ao = occlusion(v, n)
    # Winding must agree with the field gradient.
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    if (fn * n[f[:, 0]]).sum(1).mean() < 0:
        f = f[:, ::-1]
    mv, mn = v * [-1, 1, 1], n * [-1, 1, 1]
    V = np.r_[v, mv]
    N = np.r_[n, mn]
    F = np.r_[f, f[:, ::-1] + len(v)]
    return V, N, F, np.r_[ao, ao]


def to_trimesh(V, N, F, ao, name):
    shade = np.clip(ao * 255, 0, 255).astype(np.uint8)
    color = np.stack([shade, shade, shade, np.full_like(shade, 255)], 1)
    m = trimesh.Trimesh(V, F, vertex_normals=N, process=False)
    m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=color)
    m.metadata["name"] = name
    return m


scene = trimesh.Scene()
for name, field, target in (
    ("paint", paint, 70000),
    ("glass", glass, 5000),
    ("inner", inner, 7000),
    ("lamp", lamp_shell, 1600),
    ("lampGlow", lamp_glow, 2400),
    ("tail", tail_glow, 1400),
    ("bars", intake_bars, 1200),
    ("exhaust", exhaust, 1000),
):
    V, N, F, ao = mesh_field(field, target, 40)
    print(name, len(F))
    scene.add_geometry(to_trimesh(V, N, F, ao, name), node_name=name, geom_name=name)


# ---------------------------------------------------------------- wheel
# Local axes: the axle is x, the outer face points to +x.
print("wheel")
h = 0.0045
wx = np.arange(-0.15, 0.15, h)
wr = np.arange(-0.35, 0.35, h)
WX, WY, WZ = np.meshgrid(wx, wr, wr, indexing="ij")
R = np.hypot(WY, WZ)
A = np.arctan2(WY, WZ)

tire = np.maximum(np.abs(WX) - 0.124, R - WHEEL_R)
tire = round_and(np.abs(WX) - 0.124, R - WHEEL_R, 0.028)
tire = np.maximum(tire, 0.236 - R)
groove = np.minimum(np.abs(np.abs(WX) - 0.035) - 0.005, np.abs(np.abs(WX) - 0.080) - 0.004)
tire = np.maximum(tire, -np.maximum(groove, 0.322 - R))

rim_ring = np.maximum(np.abs(R - 0.232) - 0.011, np.abs(WX) - 0.116)
rim_lip = np.maximum(np.abs(R - 0.236) - 0.014, np.abs(WX - 0.112) - 0.010)
sector = np.pi / 3
a = (A + sector / 2) % sector - sector / 2
along, across = R * np.cos(a), R * np.sin(a)
dish = 0.094 - 0.030 * smoothstep(0.23, 0.05, R)
width = 0.043 - 0.045 * np.clip(along - 0.05, 0, 0.2) * 0.8
spoke = np.maximum(np.abs(across) - width, np.maximum(np.abs(WX - dish) - 0.016, np.maximum(along - 0.232, 0.03 - along)))
slot = np.maximum(np.abs(across) - 0.007, np.maximum(0.105 - along, np.maximum(along - 0.205, dish - WX)))
hub = np.maximum(R - 0.068, np.abs(WX - 0.055) - 0.024)
nuts = np.hypot(R * np.cos((A + 0.628) % (2 * np.pi / 5) - 0.628) - 0.048, R * np.sin((A + 0.628) % (2 * np.pi / 5) - 0.628)) - 0.009
hub = np.minimum(hub, np.maximum(nuts, np.abs(WX - 0.080) - 0.012))
rim = np.minimum(np.minimum(rim_ring, rim_lip), np.minimum(round_or(np.maximum(spoke, -slot), hub, 0.012), 9))
disc = np.maximum(np.maximum(R - 0.172, 0.06 - R), np.abs(WX - 0.012) - 0.014)
caliper = np.maximum(np.maximum(np.abs(R - 0.150) - 0.040, np.abs(A - np.pi * 0.86) - 0.36), np.abs(WX - 0.020) - 0.034)


def mesh_wheel(field, target, name):
    v, f, _, _ = marching_cubes(np.pad(field, 1, constant_values=1.0).astype(np.float32), 0.0, spacing=(h, h, h))
    v = (v + np.array([wx[0], wr[0], wr[0]]) - h).astype(np.float32)
    f = f[:, ::-1].astype(np.int32)
    v, f = fast_simplification.simplify(v, f, max(0.0, 1 - target / len(f)), agg=3)
    g = []
    for k in range(3):
        o = np.zeros(3)
        o[k] = 0.004
        pick = lambda p: map_coordinates(field, np.stack([(p[:, 0] - wx[0]) / h, (p[:, 1] - wr[0]) / h, (p[:, 2] - wr[0]) / h]), order=1, mode="nearest")
        g.append(pick(v + o) - pick(v - o))
    n = np.stack(g, 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    if (fn * n[f[:, 0]]).sum(1).mean() < 0:
        f = f[:, ::-1]
    scene.add_geometry(to_trimesh(v, n, f, np.ones(len(v)), name), node_name=name, geom_name=name)
    print(name, len(f))


mesh_wheel(tire, 5000, "tire")
mesh_wheel(rim, 11000, "rim")
mesh_wheel(disc, 900, "disc")
mesh_wheel(caliper, 500, "caliper")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_bytes(scene.export(file_type="glb", include_normals=True))
print(OUT, OUT.stat().st_size // 1024, "KB")
