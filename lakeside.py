"""
Procedural pixel-grid lakeside animation engine.

Renders a 144x144 RGB scene with a lakeside tree, hanging moss, a gently
rocking rope swing, shimmering water sparkles, atmospheric light beams,
and seasonal particles (winter snow, autumn leaves, summer fireflies).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np

WIDTH = 144
HEIGHT = 144
TAU = 2.0 * math.pi
SWING_PERIOD = 6.2
SPARKLE_COUNT = 16
FLAKE_COUNT = 72


def smoothstep(x: np.ndarray | float) -> np.ndarray | float:
    """Hermite smoothstep clamped to [0, 1]."""
    c = np.clip(x, 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


@dataclass(frozen=True)
class SeasonPalette:
    sky_top: tuple[float, float, float]
    sky_mid: tuple[float, float, float]
    sky_horizon: tuple[float, float, float]
    mountain: tuple[float, float, float]
    treeline: tuple[float, float, float]
    water_top: tuple[float, float, float]
    water_bot: tuple[float, float, float]
    water_ripple: tuple[float, float, float]
    shore_top: tuple[float, float, float]
    shore_bot: tuple[float, float, float]
    shore_shadow: tuple[float, float, float]
    beam_color: tuple[float, float, float]
    beam_strength: float
    moss_color: tuple[float, float, float]
    particle_colors: tuple[tuple[float, float, float], ...]
    particle_label: str


SEASONS: dict[str, SeasonPalette] = {
    "winter": SeasonPalette(
        sky_top=(162, 184, 210),
        sky_mid=(198, 214, 232),
        sky_horizon=(220, 232, 245),
        mountain=(156, 174, 196),
        treeline=(32, 46, 62),
        water_top=(46, 64, 84),
        water_bot=(28, 42, 58),
        water_ripple=(78, 102, 128),
        shore_top=(232, 242, 252),
        shore_bot=(204, 222, 242),
        shore_shadow=(154, 178, 206),
        beam_color=(245, 250, 255),
        beam_strength=0.14,
        moss_color=(96, 88, 66),
        particle_colors=((245, 250, 255), (215, 230, 248)),
        particle_label="flakes",
    ),
    "autumn": SeasonPalette(
        sky_top=(158, 134, 146),
        sky_mid=(224, 178, 138),
        sky_horizon=(244, 208, 158),
        mountain=(142, 118, 126),
        treeline=(58, 40, 34),
        water_top=(76, 68, 78),
        water_bot=(44, 42, 54),
        water_ripple=(148, 116, 94),
        shore_top=(178, 126, 72),
        shore_bot=(132, 86, 46),
        shore_shadow=(92, 58, 34),
        beam_color=(255, 224, 168),
        beam_strength=0.20,
        moss_color=(168, 92, 42),
        particle_colors=((214, 96, 38), (234, 154, 48), (168, 62, 32)),
        particle_label="leaves",
    ),
    "summer": SeasonPalette(
        sky_top=(104, 168, 228),
        sky_mid=(166, 212, 244),
        sky_horizon=(218, 238, 248),
        mountain=(116, 152, 178),
        treeline=(32, 68, 46),
        water_top=(48, 106, 138),
        water_bot=(28, 72, 102),
        water_ripple=(98, 164, 192),
        shore_top=(108, 156, 74),
        shore_bot=(76, 122, 54),
        shore_shadow=(52, 88, 38),
        beam_color=(255, 248, 214),
        beam_strength=0.18,
        moss_color=(62, 112, 54),
        particle_colors=((242, 248, 156), (206, 238, 128)),
        particle_label="fireflies",
    ),
    "christmas": SeasonPalette(
        sky_top=(42, 58, 92),
        sky_mid=(78, 102, 144),
        sky_horizon=(142, 168, 204),
        mountain=(68, 86, 118),
        treeline=(20, 32, 48),
        water_top=(32, 48, 72),
        water_bot=(18, 28, 44),
        water_ripple=(76, 104, 142),
        shore_top=(218, 232, 248),
        shore_bot=(178, 200, 226),
        shore_shadow=(124, 148, 182),
        beam_color=(255, 236, 194),
        beam_strength=0.14,
        moss_color=(72, 78, 68),
        particle_colors=((248, 252, 255), (210, 228, 248)),
        particle_label="flakes",
    ),
}


class LakesideScene:
    """Stateful procedural renderer for the lakeside animation."""

    def __init__(self, width: int = WIDTH, height: int = HEIGHT, season: str = "christmas") -> None:
        self.width = width
        self.height = height
        self.season = season if season in SEASONS else "christmas"

        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        self.xx = xx
        self.yy = yy

        # Precompute geometry masks that don't move frame-to-frame
        self._build_geometry()
        self._init_particles()
        self._base_cache: dict[str, np.ndarray] = {}

    @staticmethod
    def knot_y(x: float | np.ndarray) -> float | np.ndarray:
        """Y-coordinate along the lower arching branch where the swing ropes attach."""
        # Arches from right trunk (x=126, y=38) up toward (x=55, y=22) then droops left
        t = np.maximum(0.0, (126.0 - x) / 126.0)
        return 38.0 - 20.0 * np.sin(t * 2.15) + 14.0 * (t ** 2.3)

    @staticmethod
    def upper_branch_y(x: float | np.ndarray) -> float | np.ndarray:
        """Y-coordinate along the upper arching branch."""
        t = np.maximum(0.0, (128.0 - x) / 128.0)
        return 19.0 - 11.0 * np.sin(t * 2.3) + 6.0 * (t ** 2.0)

    def _build_geometry(self) -> None:
        xx, yy = self.xx, self.yy
        w, h = self.width, self.height

        # 1. Mountain silhouette behind the lake
        mtn_peak = 49.0 - 28.0 * np.exp(-((xx - 64.0) / 34.0) ** 2) - 9.0 * np.sin(xx * 0.08)
        self.mountain_mask = (yy >= mtn_peak) & (yy < 66.0)

        # 2. Distant treeline along far shore (y ~ 58..66)
        tree_noise = (
            3.2 * np.sin(xx * 0.45 + 0.4)
            + 2.1 * np.sin(xx * 1.15 + 1.7)
            + 1.4 * np.cos(xx * 2.4)
        )
        treeline_top = 58.0 + tree_noise
        self.treeline_mask = (yy >= treeline_top) & (yy <= 66.5)

        # Far shore tiny lights / mist dots
        rng = np.random.default_rng(42)
        self.shore_lights_x = rng.integers(4, w - 24, size=18)
        self.shore_lights_y = np.full(18, 65)
        self.shore_lights_phase = rng.uniform(0, TAU, size=18)

        # 3. Lake & snowy shore boundary (y ~ 103..107)
        shore_curve = 104.0 + 1.8 * np.sin(xx * 0.065 + 0.8) + 0.9 * np.cos(xx * 0.19)
        self.shore_curve = shore_curve
        self.water_mask = (yy > 66.0) & (yy < shore_curve)
        self.shore_mask = yy >= shore_curve

        # 4. Tree trunk on the right (x ~ 121..144, flaring at base)
        trunk_flare = 10.0 * np.exp(-((yy - 109.0) / 8.0) ** 2) * (yy < 114.0)
        trunk_left = 123.0 - 2.0 * np.sin(yy * 0.08) - trunk_flare
        self.trunk_mask = (xx >= trunk_left) & (yy <= 112.0 - 0.15 * (144.0 - xx))

        # Bark texture
        bark = 0.5 + 0.5 * np.sin(xx * 1.6 + np.sin(yy * 0.25) * 2.2)
        bark_fine = 0.5 + 0.5 * np.cos(yy * 0.45 + xx * 0.7)
        self.bark_shade = 0.65 * bark + 0.35 * bark_fine

        # 5. Main branches
        ky = self.knot_y(xx)
        lower_thick = np.clip(1.0 + 3.4 * (xx / w) ** 1.35, 0.8, 4.6)
        self.lower_branch_mask = (xx <= 128.0) & (np.abs(yy - ky) <= lower_thick)

        uy = self.upper_branch_y(xx)
        upper_thick = np.clip(0.9 + 2.8 * (xx / w) ** 1.25, 0.7, 3.8)
        self.upper_branch_mask = (xx <= 130.0) & (np.abs(yy - uy) <= upper_thick)

        # Secondary twigs
        twig_mask = np.zeros((h, w), dtype=bool)
        twigs = [
            (116, 34, 88, 56, 1.1),
            (98, 25, 72, 10, 0.9),
            (78, 23, 52, 8, 0.8),
            (54, 24, 30, 12, 0.8),
            (40, 28, 12, 20, 0.7),
            (108, 16, 86, 4, 0.8),
            (62, 14, 40, 3, 0.7),
            (28, 18, 6, 9, 0.6),
        ]
        for x0, y0, x1, y1, r in twigs:
            dx, dy = x1 - x0, y1 - y0
            len2 = dx * dx + dy * dy
            proj = np.clip(((xx - x0) * dx + (yy - y0) * dy) / len2, 0.0, 1.0)
            dist = np.hypot(xx - (x0 + proj * dx), yy - (y0 + proj * dy))
            twig_mask |= dist <= r * (1.0 - 0.45 * proj)

        self.tree_mask = self.trunk_mask | self.lower_branch_mask | self.upper_branch_mask | twig_mask

        # 6. Hanging moss / foliage strands (parameters for gentle breeze sway)
        rng_moss = np.random.default_rng(7)
        moss_xs = np.array([10, 16, 23, 31, 38, 45, 51, 59, 68, 76, 84, 92, 101, 111, 118])
        self.moss_strands: list[tuple[int, float, float, float]] = []
        for mx in moss_xs:
            # Attach to either upper or lower branch
            use_upper = rng_moss.random() < 0.35
            my0 = float(self.upper_branch_y(mx) if use_upper else self.knot_y(mx))
            mlen = float(rng_moss.uniform(12.0, 36.0))
            mphase = float(rng_moss.uniform(0.0, TAU))
            self.moss_strands.append((int(mx), my0, mlen, mphase))

        # 7. Beam angle field (for atmospheric sunbeams)
        self.beam_angle = (xx - 12.0) / np.maximum(yy + 18.0, 1.0)

        # 8. Christmas tree geometry on the left snowy bank (cx=30, y=68..112)
        cx = 30.0
        tiers = [
            (69.0, 80.0, 6.5),
            (77.0, 90.0, 10.5),
            (86.0, 100.0, 14.0),
            (95.0, 109.0, 17.5),
        ]
        xmas_needles = np.zeros((h, w), dtype=bool)
        xmas_snow = np.zeros((h, w), dtype=bool)
        for y_top, y_bot, half_w in tiers:
            in_y = (yy >= y_top) & (yy <= y_bot)
            frac = np.clip((yy - y_top) / (y_bot - y_top), 0.0, 1.0)
            edge_w = half_w * frac + 0.8 * np.sin(yy * 1.3)
            tier_mask = in_y & (np.abs(xx - cx) <= edge_w)
            xmas_needles |= tier_mask
            xmas_snow |= tier_mask & (yy >= y_bot - 1.5) & ((np.abs(xx - cx) > edge_w * 0.45))

        self.xmas_needles_mask = xmas_needles
        self.xmas_snow_mask = xmas_snow
        self.xmas_trunk_mask = (np.abs(xx - cx) <= 2.2) & (yy >= 108.0) & (yy <= 114.0)
        self.xmas_shadow = np.exp(-((xx - cx) / 14.0) ** 2) * np.exp(-((yy - 114.5) / 2.5) ** 2)

        rng_xmas = np.random.default_rng(2026)
        light_pts: list[tuple[int, int, int, float]] = []
        palette_lights = [
            (255, 72, 72),    # red
            (255, 214, 74),   # gold
            (96, 210, 255),   # ice blue
            (116, 245, 142),  # green
            (255, 246, 215),  # warm white
        ]
        for y_top, y_bot, half_w in tiers:
            for _ in range(5):
                ly = float(rng_xmas.uniform(y_top + 2.0, y_bot - 1.5))
                frac = (ly - y_top) / (y_bot - y_top)
                lx = float(cx + rng_xmas.uniform(-half_w * frac * 0.78, half_w * frac * 0.78))
                c_idx = int(rng_xmas.integers(0, len(palette_lights)))
                ph = float(rng_xmas.uniform(0.0, TAU))
                light_pts.append((int(round(lx)), int(round(ly)), c_idx, ph))
        self.xmas_light_colors = palette_lights
        self.xmas_lights = light_pts

    def _init_particles(self) -> None:
        rng = np.random.default_rng(123)
        self.flake_x0 = rng.uniform(0, self.width, size=FLAKE_COUNT)
        self.flake_y0 = rng.uniform(0, self.height, size=FLAKE_COUNT)
        self.flake_speed = rng.uniform(7.5, 16.5, size=FLAKE_COUNT)
        self.flake_sway_amp = rng.uniform(1.5, 4.5, size=FLAKE_COUNT)
        self.flake_sway_freq = rng.uniform(0.6, 1.6, size=FLAKE_COUNT)
        self.flake_phase = rng.uniform(0, TAU, size=FLAKE_COUNT)
        self.flake_color_idx = rng.integers(0, 6, size=FLAKE_COUNT)

        # Water sparkles
        self.sparkle_x = rng.uniform(6, self.width - 26, size=SPARKLE_COUNT)
        self.sparkle_y = rng.uniform(68, 101, size=SPARKLE_COUNT)
        self.sparkle_phase = rng.uniform(0, TAU, size=SPARKLE_COUNT)
        self.sparkle_speed = rng.uniform(2.0, 4.5, size=SPARKLE_COUNT)

    def _get_base_layer(self, season: str) -> np.ndarray:
        """Build and cache the static background (sky, mountains, treeline, shore, tree)."""
        if season in self._base_cache:
            return self._base_cache[season].copy()

        pal = SEASONS[season]
        h, w = self.height, self.width
        img = np.zeros((h, w, 3), dtype=np.float32)

        # Sky gradient
        sky_t = np.clip(self.yy / 66.0, 0.0, 1.0)
        for c in range(3):
            top_mid = pal.sky_top[c] * (1.0 - sky_t) + pal.sky_mid[c] * sky_t
            img[:, :, c] = top_mid * (1.0 - sky_t ** 2) + pal.sky_horizon[c] * (sky_t ** 2)

        # Subtle sky dither / mist
        mist = 4.0 * np.sin(self.xx * 0.11 + self.yy * 0.07)
        img += mist[:, :, None]

        # Mountains
        for c in range(3):
            img[:, :, c] = np.where(
                self.mountain_mask,
                pal.mountain[c] * 0.65 + img[:, :, c] * 0.35,
                img[:, :, c],
            )

        # Treeline
        for c in range(3):
            img[:, :, c] = np.where(self.treeline_mask, pal.treeline[c], img[:, :, c])

        # Water base
        wt = np.clip((self.yy - 66.0) / 38.0, 0.0, 1.0)
        for c in range(3):
            water_col = pal.water_top[c] * (1.0 - wt) + pal.water_bot[c] * wt
            img[:, :, c] = np.where(self.water_mask, water_col, img[:, :, c])

        # Shore base
        st = np.clip((self.yy - self.shore_curve) / 40.0, 0.0, 1.0)
        for c in range(3):
            shore_col = pal.shore_top[c] * (1.0 - st) + pal.shore_bot[c] * st
            img[:, :, c] = np.where(self.shore_mask, shore_col, img[:, :, c])

        # Soft shadow near tree trunk base
        trunk_shadow = np.exp(-((self.xx - 126.0) / 14.0) ** 2) * np.exp(-((self.yy - 110.0) / 7.0) ** 2)
        for c in range(3):
            img[:, :, c] = np.where(
                self.shore_mask,
                img[:, :, c] * (1.0 - 0.55 * trunk_shadow) + pal.shore_shadow[c] * (0.55 * trunk_shadow),
                img[:, :, c],
            )

        # Tree trunk & branches with bark shading
        bark_r = 34.0 + 28.0 * self.bark_shade
        bark_g = 24.0 + 20.0 * self.bark_shade
        bark_b = 20.0 + 16.0 * self.bark_shade
        img[:, :, 0] = np.where(self.tree_mask, bark_r, img[:, :, 0])
        img[:, :, 1] = np.where(self.tree_mask, bark_g, img[:, :, 1])
        img[:, :, 2] = np.where(self.tree_mask, bark_b, img[:, :, 2])

        self._base_cache[season] = img
        return img.copy()

    def set_season(self, season: str) -> None:
        if season in SEASONS:
            self.season = season

    def render_frame(self, t: float) -> tuple[np.ndarray, dict]:
        """Render a single RGB uint8 frame at simulation time `t` seconds."""
        pal = SEASONS[self.season]
        img = self._get_base_layer(self.season)

        # Progressive intro from pure black (t=0) to full animated scene (t~3.3s)
        sky_w = float(smoothstep(t / 1.0))
        land_w = float(smoothstep((t - 0.55) / 1.0))
        tree_w = float(smoothstep((t - 1.1) / 1.0))
        prop_w = float(smoothstep((t - 1.7) / 1.0))
        fx_w = float(smoothstep((t - 2.2) / 1.1))

        if sky_w < 1.0 or land_w < 1.0 or tree_w < 1.0:
            land_mask = self.treeline_mask | self.water_mask | self.shore_mask
            base_w = np.where(self.tree_mask, tree_w, np.where(land_mask, land_w, sky_w))
            img *= base_w[:, :, None]

        # 1. Animated water ripples & trunk reflection
        if land_w > 0.0:
            wave = 0.5 + 0.5 * np.sin(self.yy * 0.85 - t * 2.2 + 0.4 * np.sin(self.xx * 0.14 + t * 0.7))
            ripple_strength = 0.28 * (wave ** 3.0) * land_w
            for c in range(3):
                img[:, :, c] = np.where(
                    self.water_mask,
                    img[:, :, c] * (1.0 - ripple_strength) + pal.water_ripple[c] * ripple_strength,
                    img[:, :, c],
                )

            # Subtle dark trunk reflection in water on the right
            refl_mask = self.water_mask & (self.xx >= 116.0 + 2.0 * np.sin(self.yy * 0.6 + t * 2.0))
            img[refl_mask] *= 0.65

        # Far-shore twinkling lights
        if land_w > 0.0:
            for lx, ly, lph in zip(self.shore_lights_x, self.shore_lights_y, self.shore_lights_phase):
                glow = (0.35 + 0.65 * (0.5 + 0.5 * math.sin(t * 1.8 + lph))) * land_w
                img[ly, lx] = np.clip(img[ly, lx] + np.array([170, 195, 220]) * glow, 0, 255)

        # 2. Water sparkles (16)
        if fx_w > 0.0:
            for sx, sy, sph, ssp in zip(
                self.sparkle_x, self.sparkle_y, self.sparkle_phase, self.sparkle_speed
            ):
                twinkle = (max(0.0, math.sin(t * ssp + sph)) ** 3) * fx_w
                if twinkle > 0.08:
                    ix = int(round(sx + 0.8 * math.sin(t + sph)))
                    iy = int(round(sy))
                    if 0 <= ix < self.width and 66 < iy < 103:
                        img[iy, ix] = np.clip(img[iy, ix] + np.array([210, 230, 250]) * twinkle, 0, 255)

        # 3. Atmospheric light beams
        if fx_w > 0.0:
            a = self.beam_angle + 0.04 * math.sin(t * 0.35)
            b = (0.5 + 0.5 * np.sin(a * 23.0 + 1.3)) * (0.5 + 0.5 * np.sin(a * 41.0 + 0.4))
            beam = smoothstep((b - 0.42) / 0.3) * smoothstep((self.yy - 16.0) / 22.0) * (1.0 - smoothstep((self.yy - 95.0) / 25.0))
            beam_mask = ~self.tree_mask
            for c in range(3):
                img[:, :, c] += beam * beam_mask * pal.beam_color[c] * pal.beam_strength * fx_w

        # 4. Hanging moss / vines (swaying gently in the breeze)
        if tree_w > 0.0:
            moss_col = np.array(pal.moss_color, dtype=np.float32)
            for mx, my0, mlen, mphase in self.moss_strands:
                steps = int(mlen)
                for dy in range(steps):
                    frac = dy / max(mlen, 1.0)
                    sway = 1.6 * frac * math.sin(t * 1.2 + mphase + dy * 0.12)
                    px = int(round(mx + sway))
                    py = int(round(my0 + dy))
                    if 0 <= px < self.width and 0 <= py < self.height:
                        alpha = 0.85 * (1.0 - 0.55 * frac) * tree_w
                        img[py, px] = img[py, px] * (1.0 - alpha) + moss_col * alpha

        # 4b. Decorated Christmas tree on the snowy shore
        tree_lights_on = 0
        if self.season == "christmas" and prop_w > 0.0:
            for c in range(3):
                img[:, :, c] = img[:, :, c] * (1.0 - 0.45 * self.xmas_shadow * prop_w) + pal.shore_shadow[c] * (0.45 * self.xmas_shadow * prop_w)
            trunk_col = np.array([72.0, 46.0, 28.0], dtype=np.float32)
            img[self.xmas_trunk_mask] = img[self.xmas_trunk_mask] * (1.0 - prop_w) + trunk_col * prop_w

            needle_shade = 0.5 + 0.5 * np.sin(self.xx * 1.1 + self.yy * 0.9)
            for c, (base_v, var_v) in enumerate(((18.0, 14.0), (58.0, 36.0), (32.0, 18.0))):
                ncol = base_v + var_v * needle_shade
                img[:, :, c] = np.where(
                    self.xmas_needles_mask,
                    img[:, :, c] * (1.0 - prop_w) + ncol * prop_w,
                    img[:, :, c],
                )
            snow_tip = np.array([224.0, 236.0, 248.0], dtype=np.float32)
            img[self.xmas_snow_mask] = img[self.xmas_snow_mask] * (1.0 - prop_w) + snow_tip * prop_w

            # Golden star on top (cx=30, y=67)
            star_glow = (0.72 + 0.28 * math.sin(t * 3.2)) * prop_w
            star_col = np.array([255.0, 222.0, 96.0], dtype=np.float32) * star_glow
            for sx, sy in ((30, 67), (29, 67), (31, 67), (30, 66), (30, 68)):
                img[sy, sx] = np.clip(img[sy, sx] * (1.0 - prop_w) + star_col, 0, 255)

            # Twinkling Christmas lights
            for lx, ly, c_idx, ph in self.xmas_lights:
                pulse = (0.25 + 0.75 * (0.5 + 0.5 * math.sin(t * 2.8 + ph))) * prop_w
                if pulse > 0.45:
                    tree_lights_on += 1
                lcol = np.array(self.xmas_light_colors[c_idx], dtype=np.float32)
                img[ly, lx] = np.clip(img[ly, lx] * (1.0 - pulse) + lcol * pulse, 0, 255)

        # 5. The swing: two ropes from the branch, a plank seat, rocking in the breeze
        th = 0.065 * math.sin(TAU * t / SWING_PERIOD)
        swing_deg = math.degrees(th)
        if prop_w > 0.0:
            rope_xs = (74.0, 102.0)
            rope_len = 62.0
            ends: list[tuple[float, float]] = []

            rope_col = np.array([186.0, 162.0, 108.0], dtype=np.float32)
            for rx in rope_xs:
                ky = float(self.knot_y(rx))
                ex = rx + rope_len * math.sin(th)
                ey = ky + rope_len * math.cos(th)
                ends.append((ex, ey))

                for yy_i in range(int(round(ky)), int(round(ey)) - 1):
                    q = (yy_i - ky) / max(ey - ky, 1e-5)
                    px = rx + q * (ex - rx)
                    ix = int(round(px))
                    if 0 <= ix < self.width and 0 <= yy_i < self.height:
                        ra = 0.8 * prop_w
                        img[yy_i, ix] = img[yy_i, ix] * (1.0 - ra) + rope_col * ra

            # Swing shadow on snow below
            (ex1, ey1), (ex2, ey2) = ends
            mid_x = 0.5 * (ex1 + ex2)
            shadow_g = np.exp(-((self.xx - mid_x) / 14.0) ** 2) * np.exp(-((self.yy - 114.0) / 2.2) ** 2) * prop_w
            for c in range(3):
                img[:, :, c] = img[:, :, c] * (1.0 - 0.35 * shadow_g) + pal.shore_shadow[c] * (0.35 * shadow_g)

            # Plank seat connecting (ex1, ey1) and (ex2, ey2)
            plank_top = np.array([224.0, 206.0, 174.0], dtype=np.float32)
            plank_bot = np.array([112.0, 92.0, 66.0], dtype=np.float32)
            x_start = max(0, int(math.floor(min(ex1, ex2))) - 2)
            x_end = min(self.width - 1, int(math.ceil(max(ex1, ex2))) + 2)
            for px in range(x_start, x_end + 1):
                frac = (px - ex1) / max(ex2 - ex1, 1e-5)
                py = int(round(ey1 + frac * (ey2 - ey1)))
                if 0 <= py < self.height:
                    img[py, px] = img[py, px] * (1.0 - prop_w) + plank_top * prop_w
                if 0 <= py + 1 < self.height:
                    img[py + 1, px] = img[py + 1, px] * (1.0 - prop_w) + plank_bot * prop_w

        # 6. Falling particles (snowflakes / autumn leaves / summer fireflies)
        if fx_w > 0.0:
            p_colors = pal.particle_colors
            for i in range(FLAKE_COUNT):
                if self.season == "summer":
                    px = (self.flake_x0[i] + 5.0 * math.sin(t * 0.7 + self.flake_phase[i])) % self.width
                    py = (self.flake_y0[i] + 4.0 * math.cos(t * 0.5 + self.flake_phase[i])) % (self.height - 10)
                    pulse = max(0.0, math.sin(t * 2.4 + self.flake_phase[i])) ** 2
                    if pulse < 0.15:
                        continue
                    alpha = 0.9 * pulse * fx_w
                else:
                    py = (self.flake_y0[i] + t * self.flake_speed[i]) % self.height
                    px = (
                        self.flake_x0[i]
                        + self.flake_sway_amp[i] * math.sin(t * self.flake_sway_freq[i] + self.flake_phase[i])
                    ) % self.width
                    alpha = 0.85 * fx_w

                ix, iy = int(px), int(py)
                if 0 <= ix < self.width and 0 <= iy < self.height:
                    col = np.array(p_colors[self.flake_color_idx[i] % len(p_colors)], dtype=np.float32)
                    img[iy, ix] = img[iy, ix] * (1.0 - alpha) + col * alpha

        frame = np.clip(img, 0, 255).astype(np.uint8)
        meta = {
            "t": round(t, 2),
            "season": self.season,
            "sparkles": SPARKLE_COUNT,
            "particles": FLAKE_COUNT,
            "particle_label": pal.particle_label,
            "swing_deg": round(swing_deg, 1),
            "tree_lights": tree_lights_on,
        }
        return frame, meta
