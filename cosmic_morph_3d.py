"""3D Cosmic Metamorphosis: Gargantua Black Hole -> Flapping 3D Butterfly -> Blooming 3D Rose."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import time

import numpy as np
import pygame

# ---------------- SETTINGS ----------------
W, H = 1080, 1060
RW, RH = W // 2, H // 2
FPS = 60
BG = (3, 3, 10)
N_PARTICLES = 15000
FOV = 1120.0
R_BH = 1.04
CYCLE_SEC = 18.0
# ------------------------------------------

THEMES: list[dict[str, object]] = [
    {
        "name": "Interstellar Prism",
        "bh_core": (255, 248, 224),
        "bh_hot": (255, 142, 38),
        "bh_cool": (176, 38, 118),
        "bh_doppler": (150, 226, 255),
        "bf_inner": (28, 236, 255),
        "bf_outer": (138, 72, 255),
        "bf_vein": (255, 220, 108),
        "bf_dust": (255, 236, 175),
        "rs_core": (255, 232, 244),
        "rs_petal": (255, 42, 128),
        "rs_tip": (255, 186, 98),
        "rs_leaf": (42, 224, 174),
        "flare": (155, 215, 255),
    },
    {
        "name": "Quantum Aurora",
        "bh_core": (240, 255, 255),
        "bh_hot": (48, 228, 255),
        "bh_cool": (68, 76, 225),
        "bh_doppler": (175, 255, 215),
        "bf_inner": (52, 255, 188),
        "bf_outer": (46, 152, 255),
        "bf_vein": (255, 235, 130),
        "bf_dust": (190, 255, 240),
        "rs_core": (235, 245, 255),
        "rs_petal": (146, 92, 255),
        "rs_tip": (92, 240, 255),
        "rs_leaf": (74, 245, 168),
        "flare": (120, 245, 225),
    },
    {
        "name": "Solar Supernova",
        "bh_core": (255, 252, 235),
        "bh_hot": (255, 92, 38),
        "bh_cool": (145, 18, 86),
        "bh_doppler": (255, 226, 140),
        "bf_inner": (255, 172, 48),
        "bf_outer": (255, 52, 118),
        "bf_vein": (255, 246, 175),
        "bf_dust": (255, 210, 120),
        "rs_core": (255, 242, 225),
        "rs_petal": (255, 62, 74),
        "rs_tip": (255, 208, 112),
        "rs_leaf": (110, 225, 130),
        "flare": (255, 188, 118),
    },
]


@dataclass
class MorphAssets:
    stars_dir: np.ndarray
    stars_col: np.ndarray
    stars_phase: np.ndarray
    # Act I: Black Hole (disk + view-aligned lens arcs + photon ring)
    bh_kind: np.ndarray        # 0=disk, 1=lens, 2=photon/corona
    bh_r: np.ndarray
    bh_ang: np.ndarray
    bh_y: np.ndarray
    bh_speed: np.ndarray
    bh_heat: np.ndarray
    # Act II: 3D Flapping Morpho Butterfly (wings + body + wake dust)
    bf_kind: np.ndarray        # 0=wing, 1=body/antennae, 2=wake
    bf_side: np.ndarray
    bf_wx: np.ndarray
    bf_wy: np.ndarray
    bf_wz: np.ndarray
    bf_grad: np.ndarray        # 0..1 radial membrane factor or vein highlight
    bf_is_vein: np.ndarray
    bf_phase: np.ndarray
    # Act III: Blooming 3D Crystal Rose (petals + stem/leaves + embers)
    rs_kind: np.ndarray        # 0=petal, 1=stem/leaf, 2=ember/ring
    rs_theta: np.ndarray
    rs_up: np.ndarray
    rs_phi: np.ndarray
    rs_cut: np.ndarray
    rs_sx: np.ndarray
    rs_sy: np.ndarray
    rs_sz: np.ndarray
    rs_phase: np.ndarray
    # Random per-particle shimmer/seed
    p_seed: np.ndarray


def _smoothstep(x: float) -> float:
    u = max(0.0, min(1.0, x))
    return u * u * (3.0 - 2.0 * u)


def _act_weights(t: float) -> tuple[float, float, float, float, float]:
    """Return (w_bh, w_bf, w_rs, m1, m2) for smooth 3-act choreography."""
    if t < 5.0:
        return 1.0, 0.0, 0.0, 0.0, 0.0
    if t < 6.8:
        m1 = _smoothstep((t - 5.0) / 1.8)
        return 1.0 - m1, m1, 0.0, m1, 0.0
    if t < 11.4:
        return 0.0, 1.0, 0.0, 0.0, 0.0
    if t < 13.2:
        m2 = _smoothstep((t - 11.4) / 1.8)
        return 0.0, 1.0 - m2, m2, 0.0, m2
    return 0.0, 0.0, 1.0, 0.0, 0.0


def build_morph_assets(seed: int = 42) -> MorphAssets:
    """Precompute 15,000 mathematically coupled 3D targets across 3 cosmic acts."""
    rng = np.random.default_rng(seed)
    n = N_PARTICLES

    # Deep-field 3D parallax starfield
    n_stars = 300
    s_u = rng.uniform(-1.0, 1.0, n_stars)
    s_phi = rng.uniform(0.0, 2.0 * math.pi, n_stars)
    s_sr = np.sqrt(1.0 - s_u * s_u)
    stars_dir = np.stack([s_sr * np.cos(s_phi), s_u, s_sr * np.sin(s_phi)], axis=1).astype(np.float32)
    stars_phase = rng.uniform(0.0, 2.0 * math.pi, n_stars).astype(np.float32)
    palette = np.array([[220, 232, 255], [255, 238, 210], [185, 222, 255], [248, 215, 255]], dtype=np.float32)
    stars_col = palette[rng.integers(0, len(palette), n_stars)]

    # ---- ACT I: INTERSTELLAR GARGANTUA BLACK HOLE ----
    n_disk = 9300
    n_lens = 3900
    n_ring = n - n_disk - n_lens

    bh_kind = np.empty(n, dtype=np.int8)
    bh_r = np.empty(n, dtype=np.float32)
    bh_ang = np.empty(n, dtype=np.float32)
    bh_y = np.empty(n, dtype=np.float32)
    bh_speed = np.empty(n, dtype=np.float32)
    bh_heat = np.empty(n, dtype=np.float32)

    # Accretion disk (spiral plasma density lanes)
    u_d = rng.random(n_disk).astype(np.float32)
    r_d = 1.15 + 2.75 * (u_d ** 1.85)
    arm_base = rng.uniform(0.0, 2.0 * math.pi, n_disk).astype(np.float32)
    # Cluster subtly into 2 bright spiral density waves
    ang_d = arm_base + 0.35 * np.sin(2.0 * arm_base - 3.2 * np.log(r_d))
    y_d = rng.normal(0.0, 0.022 + 0.038 * (r_d - 1.15)).astype(np.float32)
    bh_kind[:n_disk] = 0
    bh_r[:n_disk] = r_d
    bh_ang[:n_disk] = ang_d
    bh_y[:n_disk] = y_d
    bh_speed[:n_disk] = 3.05 / (r_d ** 1.25)
    bh_heat[:n_disk] = np.clip(1.0 - (r_d - 1.15) / 2.6, 0.0, 1.0)

    # Gravitationally lensed upper & lower bent-light halos (view-aligned polar)
    u_l = rng.random(n_lens).astype(np.float32)
    r_l = 1.06 + 0.68 * (u_l ** 2.35)
    # Lock Einstein arches symmetrically over top (0..pi) and under bottom (-pi..0)
    arch_sign = np.where(rng.random(n_lens) < 0.56, 1.0, -1.0).astype(np.float32)
    ang_raw = rng.normal(math.pi * 0.5, 0.52, n_lens).astype(np.float32)
    ang_l = arch_sign * np.clip(ang_raw, 0.12, math.pi - 0.12)
    bh_kind[n_disk:n_disk + n_lens] = 1
    bh_r[n_disk:n_disk + n_lens] = r_l
    bh_ang[n_disk:n_disk + n_lens] = ang_l
    bh_y[n_disk:n_disk + n_lens] = rng.normal(0.0, 0.055, n_lens).astype(np.float32)
    bh_speed[n_disk:n_disk + n_lens] = 0.0
    bh_heat[n_disk:n_disk + n_lens] = np.clip(1.0 - (r_l - 1.06) / 0.62, 0.0, 1.0)

    # Razor-bright photon ring + faint polar light wisps
    u_r = rng.random(n_ring).astype(np.float32)
    r_p = 1.045 + 0.065 * (u_r ** 1.6)
    ang_p = rng.uniform(0.0, 2.0 * math.pi, n_ring).astype(np.float32)
    bh_kind[n_disk + n_lens:] = 2
    bh_r[n_disk + n_lens:] = r_p
    bh_ang[n_disk + n_lens:] = ang_p
    bh_y[n_disk + n_lens:] = rng.normal(0.0, 0.04, n_ring).astype(np.float32)
    bh_speed[n_disk + n_lens:] = 2.4
    bh_heat[n_disk + n_lens:] = 1.0

    # Pair particles smoothly by azimuth angle so transitions spiral cleanly
    az_bh = np.mod(bh_ang, 2.0 * math.pi)
    perm_bh = np.argsort(az_bh)
    bh_kind = bh_kind[perm_bh]
    bh_r = bh_r[perm_bh]
    bh_ang = bh_ang[perm_bh]
    bh_y = bh_y[perm_bh]
    bh_speed = bh_speed[perm_bh]
    bh_heat = bh_heat[perm_bh]

    # ---- ACT II: 3D LIVING BIOLUMINESCENT MORPHO BUTTERFLY ----
    n_wing = 11700
    n_body = 1500
    n_wake = n - n_wing - n_body

    bf_kind = np.empty(n, dtype=np.int8)
    bf_side = np.zeros(n, dtype=np.float32)
    bf_wx = np.zeros(n, dtype=np.float32)
    bf_wy = np.zeros(n, dtype=np.float32)
    bf_wz = np.zeros(n, dtype=np.float32)
    bf_grad = np.zeros(n, dtype=np.float32)
    bf_is_vein = np.zeros(n, dtype=bool)
    bf_phase = rng.uniform(0.0, 2.0 * math.pi, n).astype(np.float32)

    # Temple Fay butterfly wings: 35% scalloped luminous outline, 45% membrane, 20% veins
    role = rng.random(n_wing).astype(np.float32)
    is_margin = role < 0.35
    is_vein = (role >= 0.35) & (role < 0.55)
    th_w = rng.uniform(0.0, 24.0 * math.pi, n_wing).astype(np.float32)
    # Concentrate vein particles along crisp radial angles
    vein_angles = np.array([0.32, 0.62, 0.92, 1.24, 1.62, 2.05, 2.45, 2.82], dtype=np.float32)
    th_rib = vein_angles[rng.integers(0, len(vein_angles), n_wing)] + rng.normal(0.0, 0.018, n_wing).astype(np.float32)
    th_rib = np.where(rng.random(n_wing) < 0.5, th_rib, 2.0 * math.pi - th_rib)
    th_w = np.where(is_vein, th_rib, th_w)

    r_fay = (
        np.exp(np.cos(th_w)) - 2.0 * np.cos(4.0 * th_w) + np.sin(th_w / 12.0) ** 5
    ).astype(np.float32)
    rad_f = np.sqrt(rng.uniform(0.14, 1.0, n_wing)).astype(np.float32)
    rad_f = np.where(is_margin, rng.uniform(0.955, 1.0, n_wing).astype(np.float32), rad_f)
    rad_f = np.where(is_vein, rng.uniform(0.32, 0.96, n_wing).astype(np.float32), rad_f)

    scale_bf = 0.66
    bx_raw = scale_bf * rad_f * r_fay * np.sin(th_w)
    by_raw = scale_bf * rad_f * r_fay * np.cos(th_w) - 0.16
    side_w = np.where(bx_raw >= 0.0, 1.0, -1.0).astype(np.float32)
    wx_w = np.abs(bx_raw)
    wz_w = 0.25 * np.sin(math.pi * np.clip(wx_w / 2.4, 0.0, 1.0)) - 0.07 * (by_raw / 2.1) ** 2

    bf_kind[:n_wing] = 0
    bf_side[:n_wing] = side_w
    bf_wx[:n_wing] = wx_w
    bf_wy[:n_wing] = by_raw
    bf_wz[:n_wing] = wz_w
    bf_grad[:n_wing] = rad_f
    bf_is_vein[:n_wing] = is_vein | is_margin

    # Body (head + thorax + tapered abdomen) and glowing curved antennae
    n_ant = 420
    n_core = n_body - n_ant
    s_b = rng.uniform(0.0, 1.0, n_core).astype(np.float32)
    by_b = -1.08 + 1.88 * s_b
    radius_b = 0.078 * np.sin(math.pi * np.clip((s_b + 0.05) / 1.05, 0.0, 1.0)) + 0.028 * np.exp(-((s_b - 0.72) / 0.14) ** 2)
    ang_b = rng.uniform(0.0, 2.0 * math.pi, n_core).astype(np.float32)
    bx_b = radius_b * np.cos(ang_b)
    bz_b = radius_b * np.sin(ang_b)

    s_a = (rng.random(n_ant) ** 0.8).astype(np.float32)
    a_side = np.where(rng.random(n_ant) < 0.5, 1.0, -1.0).astype(np.float32)
    ax_b = a_side * (0.04 + 0.52 * (s_a ** 1.45)) + rng.normal(0.0, 0.01, n_ant).astype(np.float32)
    ay_b = 0.78 + 0.92 * s_a
    az_b = 0.34 * (s_a ** 1.55) + rng.normal(0.0, 0.01, n_ant).astype(np.float32)

    s_idx = n_wing
    bf_kind[s_idx:s_idx + n_core] = 1
    bf_wx[s_idx:s_idx + n_core] = bx_b
    bf_wy[s_idx:s_idx + n_core] = by_b
    bf_wz[s_idx:s_idx + n_core] = bz_b
    bf_grad[s_idx:s_idx + n_core] = 1.0
    bf_is_vein[s_idx:s_idx + n_core] = True

    s_idx2 = s_idx + n_core
    bf_kind[s_idx2:n_wing + n_body] = 1
    bf_wx[s_idx2:n_wing + n_body] = ax_b
    bf_wy[s_idx2:n_wing + n_body] = ay_b
    bf_wz[s_idx2:n_wing + n_body] = az_b
    bf_grad[s_idx2:n_wing + n_body] = s_a
    bf_is_vein[s_idx2:n_wing + n_body] = True

    # Wingtip bioluminescent fairy-dust ribbons
    w_idx = n_wing + n_body
    w_side = np.where(rng.random(n_wake) < 0.5, 1.0, -1.0).astype(np.float32)
    w_u = rng.random(n_wake).astype(np.float32)
    bf_kind[w_idx:] = 2
    bf_side[w_idx:] = w_side
    bf_wx[w_idx:] = w_u
    bf_wy[w_idx:] = rng.normal(0.0, 0.14, n_wake).astype(np.float32)
    bf_wz[w_idx:] = rng.normal(0.0, 0.14, n_wake).astype(np.float32)
    bf_grad[w_idx:] = 1.0 - w_u

    # Azimuth sort across butterfly to keep morph streams ribbon-smooth
    az_bf = np.mod(np.arctan2(bf_wy, bf_side * bf_wx + 1e-4), 2.0 * math.pi)
    perm_bf = np.argsort(az_bf)
    bf_kind = bf_kind[perm_bf]
    bf_side = bf_side[perm_bf]
    bf_wx = bf_wx[perm_bf]
    bf_wy = bf_wy[perm_bf]
    bf_wz = bf_wz[perm_bf]
    bf_grad = bf_grad[perm_bf]
    bf_is_vein = bf_is_vein[perm_bf]
    bf_phase = bf_phase[perm_bf]

    # ---- ACT III: BLOOMING 3D PAUL NYLANDER CRYSTAL ROSE ----
    n_petals = 11400
    n_stem = 2100
    n_embers = n - n_petals - n_stem

    rs_kind = np.empty(n, dtype=np.int8)
    rs_theta = np.zeros(n, dtype=np.float32)
    rs_up = np.zeros(n, dtype=np.float32)
    rs_phi = np.zeros(n, dtype=np.float32)
    rs_cut = np.zeros(n, dtype=np.float32)
    rs_sx = np.zeros(n, dtype=np.float32)
    rs_sy = np.zeros(n, dtype=np.float32)
    rs_sz = np.zeros(n, dtype=np.float32)
    rs_phase = rng.uniform(0.0, 2.0 * math.pi, n).astype(np.float32)

    theta_p = (20.5 * math.pi * (rng.random(n_petals) ** 1.32)).astype(np.float32)
    # 42% locked along outer rim of every petal so overlapping spiral margins gleam
    is_rim = rng.random(n_petals) < 0.42
    up_p = np.where(
        is_rim,
        rng.uniform(0.93, 1.0, n_petals).astype(np.float32),
        np.sqrt(rng.uniform(0.18, 0.94, n_petals)).astype(np.float32),
    )
    phi_p = ((math.pi * 0.5) * np.exp(-theta_p / (8.0 * math.pi))).astype(np.float32)
    petal_cut = (1.0 - 0.5 * ((1.25 * (1.0 - np.mod(3.6 * theta_p, 2.0 * math.pi) / math.pi) ** 2 - 0.25) ** 2)).astype(np.float32)

    rs_kind[:n_petals] = 0
    rs_theta[:n_petals] = theta_p
    rs_up[:n_petals] = up_p
    rs_phi[:n_petals] = phi_p
    rs_cut[:n_petals] = petal_cut

    # Curved 3D emerald stem + 4-sepal calyx + 2 sculpted crystal leaves
    n_stalk = 900
    n_leaves = n_stem - n_stalk
    st_u = rng.random(n_stalk).astype(np.float32)
    st_ang = rng.uniform(0.0, 2.0 * math.pi, n_stalk).astype(np.float32)
    st_rad = 0.048 * (1.0 + 0.65 * (1.0 - st_u) ** 3)
    sy_s = 0.48 - 2.90 * st_u
    sx_s = 0.18 * np.sin(st_u * 3.1) + st_rad * np.cos(st_ang)
    sz_s = 0.14 * (st_u ** 1.4) + st_rad * np.sin(st_ang)

    lf_side = np.where(rng.random(n_leaves) < 0.5, 1.0, -1.0).astype(np.float32)
    lf_u = rng.random(n_leaves).astype(np.float32)
    lf_v = rng.uniform(-1.0, 1.0, n_leaves).astype(np.float32)
    # Outline emphasis on rose leaves
    lf_v = np.where(rng.random(n_leaves) < 0.35, np.sign(lf_v) * 0.95, lf_v)
    lf_width = 0.52 * np.sin(math.pi * (lf_u ** 0.72))
    attach_y = np.where(lf_side > 0.0, -0.58, -1.08).astype(np.float32)
    lx_s = lf_side * (0.06 + 1.32 * lf_u)
    ly_s = attach_y + 0.38 * lf_u - 0.24 * (lf_u ** 2) + lf_width * lf_v * 0.42
    lz_s = 0.12 + 0.46 * lf_u + lf_width * lf_v * 0.55

    r_idx = n_petals
    rs_kind[r_idx:r_idx + n_stalk] = 1
    rs_sx[r_idx:r_idx + n_stalk] = sx_s
    rs_sy[r_idx:r_idx + n_stalk] = sy_s
    rs_sz[r_idx:r_idx + n_stalk] = sz_s

    r_idx2 = r_idx + n_stalk
    rs_kind[r_idx2:n_petals + n_stem] = 1
    rs_sx[r_idx2:n_petals + n_stem] = lx_s
    rs_sy[r_idx2:n_petals + n_stem] = ly_s
    rs_sz[r_idx2:n_petals + n_stem] = lz_s

    # Floating crystal pollen embers + orbital floor halo around rose base
    e_idx = n_petals + n_stem
    e_ang = rng.uniform(0.0, 2.0 * math.pi, n_embers).astype(np.float32)
    e_rad = rng.uniform(1.15, 2.95, n_embers).astype(np.float32)
    e_y = rng.uniform(-2.1, 2.2, n_embers).astype(np.float32)
    rs_kind[e_idx:] = 2
    rs_sx[e_idx:] = e_rad * np.cos(e_ang)
    rs_sy[e_idx:] = e_y
    rs_sz[e_idx:] = e_rad * np.sin(e_ang)
    rs_up[e_idx:] = e_ang
    rs_phi[e_idx:] = e_rad

    az_rs = np.where(rs_kind == 0, np.mod(rs_theta, 2.0 * math.pi), np.mod(np.arctan2(rs_sz, rs_sx), 2.0 * math.pi))
    perm_rs = np.argsort(az_rs)
    rs_kind = rs_kind[perm_rs]
    rs_theta = rs_theta[perm_rs]
    rs_up = rs_up[perm_rs]
    rs_phi = rs_phi[perm_rs]
    rs_cut = rs_cut[perm_rs]
    rs_sx = rs_sx[perm_rs]
    rs_sy = rs_sy[perm_rs]
    rs_sz = rs_sz[perm_rs]
    rs_phase = rs_phase[perm_rs]

    return MorphAssets(
        stars_dir=stars_dir,
        stars_col=stars_col,
        stars_phase=stars_phase,
        bh_kind=bh_kind,
        bh_r=bh_r,
        bh_ang=bh_ang,
        bh_y=bh_y,
        bh_speed=bh_speed,
        bh_heat=bh_heat,
        bf_kind=bf_kind,
        bf_side=bf_side,
        bf_wx=bf_wx,
        bf_wy=bf_wy,
        bf_wz=bf_wz,
        bf_grad=bf_grad,
        bf_is_vein=bf_is_vein,
        bf_phase=bf_phase,
        rs_kind=rs_kind,
        rs_theta=rs_theta,
        rs_up=rs_up,
        rs_phi=rs_phi,
        rs_cut=rs_cut,
        rs_sx=rs_sx,
        rs_sy=rs_sy,
        rs_sz=rs_sz,
        rs_phase=rs_phase,
        p_seed=rng.uniform(0.0, 1.0, n).astype(np.float32),
    )


def _camera_params(t: float) -> tuple[float, float, float]:
    """Return continuous cinematic (yaw, pitch, cam_dist) across all 3 acts."""
    if t < 5.0:
        u = t / 5.0
        return 0.35 + 0.55 * u, 0.18 + 0.14 * math.sin(u * math.pi), 9.2 - 0.5 * u
    if t < 6.8:
        m = _smoothstep((t - 5.0) / 1.8)
        return 0.90 + 1.85 * m, 0.18 + 0.14 * math.sin(m * math.pi), 8.7 + 0.9 * m
    if t < 11.4:
        u = (t - 6.8) / 4.6
        return 2.75 + 0.65 * math.sin(u * math.pi) - 0.25 * u, 0.22 - 0.08 * math.sin(u * math.pi), 9.4 - 0.4 * math.sin(u * math.pi)
    if t < 13.2:
        m = _smoothstep((t - 11.4) / 1.8)
        return 3.15 + 1.75 * m, 0.22 + 0.34 * m, 9.0 + 0.8 * m
    u = min(1.0, (t - 13.2) / 4.8)
    return 4.90 + 1.25 * u, 0.56 + 0.30 * _smoothstep(u), 9.6 - 0.70 * _smoothstep(u)


def _eval_scene_points(
    assets: MorphAssets,
    theme: dict[str, object],
    t: float,
    yaw: float,
    pitch: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate coupled 3D positions (px, py, pz) and RGB radiance colors at time t."""
    w_bh, w_bf, w_rs, m1, m2 = _act_weights(t)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)

    px = np.zeros(N_PARTICLES, dtype=np.float32)
    py = np.zeros(N_PARTICLES, dtype=np.float32)
    pz = np.zeros(N_PARTICLES, dtype=np.float32)
    col = np.zeros((N_PARTICLES, 3), dtype=np.float32)

    # ---- Evaluate Act I: Gargantua Black Hole ----
    if w_bh > 0.001:
        ang = assets.bh_ang + t * assets.bh_speed
        ign = _smoothstep(min(1.0, t / 1.15))
        scale_i = 0.22 + 0.78 * ign

        # Disk coordinates in XZ plane
        ax = assets.bh_r * np.cos(ang) * scale_i
        az = assets.bh_r * np.sin(ang) * scale_i
        ay = assets.bh_y * scale_i

        # View-aligned Einstein halo flowing symmetrically along upper & lower arches
        lens_base = np.abs(assets.bh_ang)
        lens_flow = 0.12 + ((lens_base - 0.12 + t * 0.55) % (math.pi - 0.24))
        ang_lens = np.where(assets.bh_ang >= 0.0, lens_flow, -lens_flow)
        lx_cam = assets.bh_r * np.cos(ang_lens) * scale_i
        ly_cam = assets.bh_r * np.sin(ang_lens) * scale_i
        lz_cam = assets.bh_y
        ly1 = ly_cam * cp - lz_cam * sp
        lz1 = ly_cam * sp + lz_cam * cp
        lx_w = lx_cam * cy - lz1 * sy
        lz_w = lx_cam * sy + lz1 * cy

        is_lens = assets.bh_kind == 1
        bx = np.where(is_lens, lx_w, ax)
        by = np.where(is_lens, ly1, ay)
        bz = np.where(is_lens, lz_w, az)

        # Relativistic Doppler beaming (brighter & cooler cyan-white when orbiting toward camera)
        vx_dir = -np.sin(ang)
        vz_dir = np.cos(ang)
        vz_cam_vel = (-vx_dir * sy + vz_dir * cy) * cp
        doppler = np.where(assets.bh_kind == 0, np.clip(1.0 - 0.36 * vz_cam_vel, 0.55, 1.48), 1.0)

        heat = assets.bh_heat
        c_core = np.array(theme["bh_core"], dtype=np.float32)
        c_hot = np.array(theme["bh_hot"], dtype=np.float32)
        c_cool = np.array(theme["bh_cool"], dtype=np.float32)
        c_dopp = np.array(theme["bh_doppler"], dtype=np.float32)

        bh_c = np.where(
            heat[:, None] > 0.55,
            c_hot * (1.0 - (heat[:, None] - 0.55) / 0.45) + c_core * ((heat[:, None] - 0.55) / 0.45),
            c_cool * (1.0 - heat[:, None] / 0.55) + c_hot * (heat[:, None] / 0.55),
        )
        d_shift = np.clip((doppler - 1.02) * 1.45, 0.0, 0.55)[:, None]
        bh_c = bh_c * (1.0 - d_shift) + c_dopp * d_shift
        bh_c = np.clip(bh_c * (0.72 + 0.48 * doppler[:, None]) * (0.3 + 0.7 * ign), 0.0, 255.0)

        px += w_bh * bx
        py += w_bh * by
        pz += w_bh * bz
        col += w_bh * bh_c

    # ---- Evaluate Act II: 3D Living Flapping Morpho Butterfly ----
    if w_bf > 0.001:
        flap_base = 0.56 * math.sin(t * 4.4) + 0.11 * math.sin(t * 8.8)
        body_lift = -0.22 * math.cos(t * 4.4)
        wx = assets.bf_wx
        wy = assets.bf_wy
        wz = assets.bf_wz

        local_flap = flap_base - 0.18 * np.clip(wx / 2.2, 0.0, 1.0) * math.cos(t * 4.4)
        cf = np.cos(local_flap)
        sf = np.sin(local_flap)

        wing_x = assets.bf_side * (wx * cf - wz * sf)
        wing_z = wx * sf + wz * cf
        wing_y = wy + body_lift

        # Dynamic swirling fairy-dust wake ribbons trailing both wingtips
        wake_phase = (t * 0.72 + assets.bf_wx * 1.35 + assets.bf_phase * 0.1) % 1.0
        tip_ang = 0.56 * np.sin((t - wake_phase * 0.55) * 4.4)
        wake_x = assets.bf_side * (1.75 * np.cos(tip_ang) + 0.95 * wake_phase) + wy * 1.85
        wake_y = -0.22 * np.cos((t - wake_phase * 0.55) * 4.4) - 1.65 * wake_phase + wy * 2.1
        wake_z = 1.75 * np.sin(tip_ang) - 1.35 * wake_phase + wz * 2.4

        is_body = assets.bf_kind == 1
        is_wake = assets.bf_kind == 2
        fx = np.where(is_wake, wake_x, np.where(is_body, wx, wing_x))
        fy = np.where(is_wake, wake_y, np.where(is_body, wy + body_lift, wing_y))
        fz = np.where(is_wake, wake_z, np.where(is_body, wz, wing_z))

        c_in = np.array(theme["bf_inner"], dtype=np.float32)
        c_out = np.array(theme["bf_outer"], dtype=np.float32)
        c_vn = np.array(theme["bf_vein"], dtype=np.float32)
        c_dst = np.array(theme["bf_dust"], dtype=np.float32)

        g_w = assets.bf_grad[:, None]
        bf_c = c_in * (1.0 - g_w) + c_out * g_w
        bf_c = np.where(assets.bf_is_vein[:, None], 0.35 * bf_c + 0.82 * c_vn, bf_c)
        twk = (0.65 + 0.35 * np.sin(t * 6.0 + assets.bf_phase))[:, None]
        bf_c = np.where(is_wake[:, None], c_dst * ((1.0 - wake_phase[:, None]) * 1.15) * twk, bf_c * twk)

        px += w_bf * fx
        py += w_bf * fy
        pz += w_bf * fz
        col += w_bf * np.clip(bf_c, 0.0, 255.0)

    # ---- Evaluate Act III: Blooming 3D Paul Nylander Crystal Rose ----
    if w_rs > 0.001:
        bloom = _smoothstep((t - 13.0) / 4.4)
        phi_eff = assets.rs_phi * (0.48 + 0.52 * bloom)
        up = assets.rs_up
        y_c = 1.95653 * (up ** 2) * ((1.27689 * up - 1.0) ** 2) * np.sin(phi_eff)
        r_petal = assets.rs_cut * (up * np.sin(phi_eff) + y_c * np.cos(phi_eff)) * (0.58 + 0.44 * bloom)
        h_petal = assets.rs_cut * (up * np.cos(phi_eff) - y_c * np.sin(phi_eff))

        rose_scale = 2.85
        rx_p = rose_scale * r_petal * np.cos(assets.rs_theta)
        rz_p = rose_scale * r_petal * np.sin(assets.rs_theta)
        ry_p = 0.35 + rose_scale * h_petal

        # Rising crystal pollen + floor orbital sparkle
        ey = (assets.rs_sy + t * 0.42) % 4.3 - 2.15
        ea = assets.rs_up + t * 0.45
        ex = assets.rs_phi * np.cos(ea)
        ez = assets.rs_phi * np.sin(ea)

        is_stem = assets.rs_kind == 1
        is_emb = assets.rs_kind == 2
        rx = np.where(is_emb, ex, np.where(is_stem, assets.rs_sx, rx_p))
        ry = np.where(is_emb, ey, np.where(is_stem, assets.rs_sy, ry_p))
        rz = np.where(is_emb, ez, np.where(is_stem, assets.rs_sz, rz_p))

        c_core = np.array(theme["rs_core"], dtype=np.float32)
        c_pet = np.array(theme["rs_petal"], dtype=np.float32)
        c_tip = np.array(theme["rs_tip"], dtype=np.float32)
        c_leaf = np.array(theme["rs_leaf"], dtype=np.float32)

        inner_k = np.clip(assets.rs_theta / (20.5 * math.pi), 0.0, 1.0)[:, None]
        rim_k = np.clip((up - 0.85) / 0.15, 0.0, 1.0)[:, None]
        p_col = c_pet * (1.0 - 0.48 * inner_k) + c_core * (0.55 * inner_k)
        p_col = (p_col * (1.0 - 0.62 * rim_k) + c_tip * (0.85 * rim_k)) * (0.72 + 0.38 * rim_k)

        emb_twk = (0.55 + 0.45 * np.sin(t * 5.2 + assets.rs_phase))[:, None]
        rs_c = np.where(is_stem[:, None], c_leaf, p_col)
        rs_c = np.where(is_emb[:, None], c_tip * emb_twk, rs_c)

        px += w_rs * rx
        py += w_rs * ry
        pz += w_rs * rz
        col += w_rs * np.clip(rs_c, 0.0, 255.0)

    # ---- Supernova Helical 3D Vortex Swirl during Morph Transitions ----
    swirl = math.sin(math.pi * max(m1, m2))
    if swirl > 0.002:
        rad_xz = np.sqrt(px * px + pz * pz) + 1e-4
        swirl_ang = swirl * (2.6 + 1.8 / (rad_xz + 0.55))
        cs = np.cos(swirl_ang)
        sn = np.sin(swirl_ang)
        sx_n = (px * cs - pz * sn) * (1.0 + 0.42 * swirl)
        sz_n = (px * sn + pz * cs) * (1.0 + 0.42 * swirl)
        sy_n = py * (1.0 + 0.28 * swirl) + 0.35 * swirl * np.sin(assets.p_seed * 12.0 + t * 4.0)
        px, py, pz = sx_n, sy_n, sz_n
        col = np.clip(col * (1.0 + 0.45 * swirl), 0.0, 255.0)

    return px, py, pz, col


def _render_cloud(
    assets: MorphAssets,
    theme: dict[str, object],
    t: float,
    yaw: float,
    pitch: float,
    cam_dist: float,
    hdr_acc: np.ndarray,
    sharp_buf: np.ndarray,
    weight: float,
    draw_sharp: bool,
) -> tuple[float, float]:
    """Project 3D particles into HDR half-res volumetric buffer and crisp HD spark buffer."""
    px, py, pz, col = _eval_scene_points(assets, theme, t, yaw, pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)

    x1 = px * cy + pz * sy
    z1 = -px * sy + pz * cy
    y_cam = py * cp + z1 * sp
    z_cam = -py * sp + z1 * cp

    depth = cam_dist + z_cam
    valid = depth > 1.5
    w_bh, _, _, _, _ = _act_weights(t)
    bh_px_r = (R_BH * FOV / cam_dist) * (0.3 + 0.7 * _smoothstep(min(1.0, t / 1.15)))

    inv_z = FOV / np.maximum(1.5, depth)
    sx = np.rint(W * 0.5 + x1 * inv_z).astype(np.int32)
    sy_s = np.rint(H * 0.5 - y_cam * inv_z).astype(np.int32)

    if w_bh > 0.08:
        # Occlude back-side plasma hidden behind the pitch-black event horizon
        dist2 = (sx - W * 0.5) ** 2 + (sy_s - H * 0.5) ** 2
        occluded = (z_cam > 0.06) & (dist2 < (bh_px_r * 0.97) ** 2) & (w_bh > 0.45)
        valid &= ~occluded

    in_bounds = valid & (sx >= 2) & (sx < W - 2) & (sy_s >= 2) & (sy_s < H - 2)
    sx_v = sx[in_bounds]
    sy_v = sy_s[in_bounds]
    c_v = col[in_bounds] * weight

    # Half-res HDR accumulation via np.bincount (3 fast passes)
    hx = sx_v >> 1
    hy = sy_v >> 1
    flat = hy * RW + hx
    total_px = RH * RW
    for ch in range(3):
        hdr_acc[:, :, ch] += np.bincount(flat, weights=c_v[:, ch], minlength=total_px).reshape(RH, RW)

    if draw_sharp:
        c_u8 = np.clip(c_v, 0, 255).astype(np.uint8)
        sharp_buf[sx_v, sy_v] = np.maximum(sharp_buf[sx_v, sy_v], c_u8)
        # Subtle near-camera crisp bokeh cross for close particles
        near = inv_z[in_bounds] > (FOV / cam_dist) * 1.06
        if np.any(near):
            nx, ny = sx_v[near], sy_v[near]
            nc = (c_u8[near] // 2)
            sharp_buf[nx + 1, ny] = np.maximum(sharp_buf[nx + 1, ny], nc)
            sharp_buf[nx - 1, ny] = np.maximum(sharp_buf[nx - 1, ny], nc)
            sharp_buf[nx, ny + 1] = np.maximum(sharp_buf[nx, ny + 1], nc)
            sharp_buf[nx, ny - 1] = np.maximum(sharp_buf[nx, ny - 1], nc)

    return w_bh, bh_px_r


def draw_morph_frame(screen: pygame.Surface, assets: MorphAssets, theme_idx: int, t: float) -> None:
    """Render one frame of 3D Cosmic Metamorphosis with optical HDR bloom & flare."""
    theme = THEMES[theme_idx]
    screen.fill(BG)

    yaw, pitch, cam_dist = _camera_params(t)
    w_bh, _, _, m1, m2 = _act_weights(t)
    swirl = math.sin(math.pi * max(m1, m2))
    bh_px_r = (R_BH * FOV / cam_dist) * (0.3 + 0.7 * _smoothstep(min(1.0, t / 1.15)))

    # 1. Deep-Field Parallax Starfield (with Black Hole horizon occlusion)
    cy, sy = math.cos(yaw * 0.45), math.sin(yaw * 0.45)
    cp, sp = math.cos(pitch * 0.45), math.sin(pitch * 0.45)
    sd = assets.stars_dir
    sx1 = sd[:, 0] * cy + sd[:, 2] * sy
    sz1 = -sd[:, 0] * sy + sd[:, 2] * cy
    sy_c = sd[:, 1] * cp + sz1 * sp
    sz_c = -sd[:, 1] * sp + sz1 * cp
    vis_s = sz_c > 0.05
    if np.any(vis_s):
        inv_s = FOV / np.maximum(0.25, sz_c[vis_s] * 1.05)
        stx = W * 0.5 + sx1[vis_s] * inv_s
        sty = H * 0.5 - sy_c[vis_s] * inv_s
        tw = 0.52 + 0.48 * np.sin(t * 2.8 + assets.stars_phase[vis_s])
        scols = np.clip(assets.stars_col[vis_s] * tw[:, None], 0.0, 255.0)
        for i in range(len(stx)):
            px_i, py_i = int(stx[i]), int(sty[i])
            if not (2 <= px_i < W - 2 and 2 <= py_i < H - 2):
                continue
            if w_bh > 0.45 and ((px_i - W * 0.5) ** 2 + (py_i - H * 0.5) ** 2) < (bh_px_r * 1.02) ** 2:
                continue
            r_c, g_c, b_c = int(scols[i, 0]), int(scols[i, 1]), int(scols[i, 2])
            screen.set_at((px_i, py_i), (r_c, g_c, b_c))

    # Subtle ambient dark event-horizon disk silhouette when Black Hole is active
    if w_bh > 0.25:
        pygame.draw.circle(screen, (1, 1, 5), (W // 2, H // 2), max(2, int(bh_px_r * 0.96)))

    # 2. Hybrid Dual-Layer HDR Accumulation + Razor-Sharp Spark Splat
    hdr_acc = np.zeros((RH, RW, 3), dtype=np.float32)
    sharp_buf = np.zeros((W, H, 3), dtype=np.uint8)

    # Motion-blur velocity echoes during supernova morphs
    if swirl > 0.08:
        _render_cloud(assets, theme, max(0.0, t - 0.045), yaw - 0.04, pitch, cam_dist, hdr_acc, sharp_buf, 0.42 * swirl, False)
        _render_cloud(assets, theme, max(0.0, t - 0.090), yaw - 0.08, pitch, cam_dist, hdr_acc, sharp_buf, 0.20 * swirl, False)

    _render_cloud(assets, theme, t, yaw, pitch, cam_dist, hdr_acc, sharp_buf, 1.0, True)

    # Film HDR tone curve -> smooth glow without harsh clipping
    hdr_u8 = np.clip(255.0 * (1.0 - np.exp(-hdr_acc / 195.0)), 0, 255).astype(np.uint8)
    hdr_surf = pygame.image.frombuffer(hdr_u8.tobytes(), (RW, RH), "RGB")
    vol_glow = pygame.transform.smoothscale(hdr_surf, (W, H))

    sharp_surf = pygame.surfarray.make_surface(sharp_buf)

    # 3. Optical Cinema Post-Processing (Tight Bloom + Wide Aura + Anamorphic Flare)
    bloom_tight = pygame.transform.smoothscale(pygame.transform.smoothscale(sharp_surf, (W // 4, H // 4)), (W, H))
    bloom_wide = pygame.transform.smoothscale(hdr_surf, (W // 8, H // 8))
    bloom_wide = pygame.transform.smoothscale(bloom_wide, (W, H))

    screen.blit(bloom_wide, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
    screen.blit(vol_glow, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
    screen.blit(bloom_tight, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
    screen.blit(sharp_surf, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

    # Subtle horizontal cinema anamorphic lens flare (opaque 24-bit additive, zero alpha bugs!)
    flare_k = 0.20 + 0.36 * swirl + 0.14 * w_bh
    flare_strip = pygame.transform.smoothscale(hdr_surf, (max(8, W // 26), max(8, H // 5)))
    flare_full = pygame.transform.smoothscale(flare_strip, (W, H))
    f_tint = tuple(min(255, int(c * flare_k)) for c in theme["flare"])
    flare_full.fill(f_tint, special_flags=pygame.BLEND_RGB_MULT)
    screen.blit(flare_full, (0, 0), special_flags=pygame.BLEND_RGB_ADD)


def act_label(t: float) -> str:
    if t < 5.4:
        return "Act I: Gargantua 3D"
    if t < 12.0:
        return "Act II: Morpho 3D"
    return "Act III: Crystal Rose"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="3D Cosmic Metamorphosis live preview.")
    parser.add_argument("--theme", type=int, default=0, choices=(0, 1, 2))
    parser.add_argument("--frames", type=int, default=None)
    args = parser.parse_args(argv)

    pygame.init()
    try:
        win_w, win_h = 820, 805
        screen = pygame.display.set_mode((win_w, win_h))
        pygame.display.set_caption("3D Cosmic Metamorphosis")
        canvas = pygame.Surface((W, H))
        assets = build_morph_assets()

        theme_idx = args.theme
        elapsed, paused = 0.0, False
        clock = pygame.time.Clock()
        last = time.monotonic()
        frames = 0
        running = True
        while running:
            now = time.monotonic()
            dt = min(0.08, now - last)
            last = now
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                    elif event.key == pygame.K_r:
                        elapsed = 0.0
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_c:
                        theme_idx = (theme_idx + 1) % len(THEMES)
                    elif event.key == pygame.K_1:
                        elapsed = 1.8
                    elif event.key == pygame.K_2:
                        elapsed = 7.4
                    elif event.key == pygame.K_3:
                        elapsed = 14.0
            if not paused:
                elapsed = (elapsed + dt) % CYCLE_SEC
            draw_morph_frame(canvas, assets, theme_idx, elapsed)
            screen.blit(pygame.transform.smoothscale(canvas, (win_w, win_h)), (0, 0))
            pygame.display.flip()
            frames += 1
            if args.frames is not None and frames >= args.frames:
                break
            clock.tick(FPS)
    finally:
        pygame.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
