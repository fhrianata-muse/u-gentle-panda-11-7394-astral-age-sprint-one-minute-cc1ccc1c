"""Astral Age Sprint — procedural video generator, v2 (run316 rework).

Implements the DESIGN.md package in ~/workspace/makefun/agy-designs/run316/
(Neon design lead; code authored in this session): eight 1080x1920 scenes
of an 80s New Age space-magic pilot with domain-warped fBm nebulae,
analytic banded planet + ring shading, liquid-chrome torus and ziggurat,
Catmull-Rom spline silhouettes (hooded traveller, star-whale), a 4-scale
optical bloom ladder, and a midnight-to-dawn bookend. Assembled with
ffmpeg into a 60.0 s vertical MP4 (H.264, 24 fps, AAC synth-pad).

Deterministic: fixed seed, no clocks, no network, no external assets.
Run: python3 generate_video.py  (writes ./out/)
"""

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SEED = 3161984
W, H = 1080, 1920
FPS = 24
OUT = Path(__file__).resolve().parent / "out"


def hx(code):
    code = code.lstrip("#")
    return tuple(int(code[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def ramp(stops):
    """Piecewise-linear RGB lookup from (pos, hex) stops; returns f(t array)."""
    xs = np.array([s[0] for s in stops], dtype=np.float32)
    cs = np.array([hx(s[1]) for s in stops], dtype=np.float32)

    def apply(t):
        t = np.clip(t, 0.0, 1.0)
        out = np.stack([np.interp(t, xs, cs[:, c]) for c in range(3)], axis=-1)
        return out.astype(np.float32)

    return apply


def smoothstep(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def noise_low(rng, gw, gh):
    small = rng.random((gh, gw)).astype(np.float32)
    img = Image.fromarray((small * 255).astype(np.uint8), "L")
    return np.asarray(img.resize((W // 4, H // 4), Image.BICUBIC), dtype=np.float32) / 255.0


def fbm_warp(rng, octaves, base, warp, warp_freq):
    """Domain-warped fBm at quarter resolution, upscaled smooth."""
    acc = np.zeros((H // 4, W // 4), dtype=np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        g = max(2, int(base * (2 ** o)))
        acc += amp * noise_low(rng, g, int(g * H / W))
        total += amp
        amp *= 0.54
    acc /= total
    wx = noise_low(rng, warp_freq, int(warp_freq * H / W)) - 0.5
    wy = noise_low(rng, warp_freq, int(warp_freq * H / W)) - 0.5
    big = Image.fromarray((acc * 255).astype(np.uint8), "L").resize((W, H), Image.BICUBIC)
    field = np.asarray(big, dtype=np.float32) / 255.0
    shift = int(warp * 90)
    field = np.roll(field, shift // 3, axis=1) * 0.35 + field * 0.65
    field = field + warp * 0.35 * (np.asarray(
        Image.fromarray((wx * 255 + 127).astype(np.uint8), "L").resize((W, H), Image.BICUBIC),
        dtype=np.float32) / 255.0 - 0.5)
    return np.clip(field, 0.0, 1.0)


def sky_base(stops):
    yy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    col = ramp(stops)(np.repeat(yy, W, axis=1))
    return col


def nebula(base, rng, stops, octaves=5, freq=2.3, warp=0.42, lo=0.30, hi=0.85,
           gamma=1.25, opacity=0.82, mask=None):
    field = fbm_warp(rng, octaves, freq, warp, 2)
    t = smoothstep(lo, hi, field) ** gamma
    layer = ramp(stops)(t) * opacity
    if mask is not None:
        layer = layer * mask[..., None]
    return 1.0 - (1.0 - base) * (1.0 - layer)


def to_img(arr):
    return Image.fromarray((np.clip(arr, 0.0, 1.0) * 255).astype(np.uint8), "RGB")


def from_img(img):
    return np.asarray(img, dtype=np.float32) / 255.0


def bloom(base, emissive, ladder=((4, 0.85), (15, 0.65), (44, 0.45), (105, 0.28))):
    """Multi-scale optical bloom: emissive float layer over base float."""
    acc = np.zeros_like(base)
    src = to_img(emissive)
    for sigma, weight in ladder:
        if sigma > 16:
            small = src.resize((W // 4, H // 4), Image.BILINEAR)
            blurred = small.filter(ImageFilter.GaussianBlur(sigma / 4))
            blurred = blurred.resize((W, H), Image.BICUBIC)
        else:
            blurred = src.filter(ImageFilter.GaussianBlur(sigma))
        acc += weight * (np.asarray(blurred, dtype=np.float32) / 255.0)
    return 1.0 - (1.0 - base) * np.exp(-1.15 * acc)


def stars(arr, rng, n_a, n_b, n_c, dim=1.0, y_max=0.95):
    img = to_img(arr)
    d = ImageDraw.Draw(img)
    for _ in range(n_a):
        x, y = rng.uniform(0, W), rng.uniform(0, H * y_max)
        v = int(255 * dim * rng.uniform(0.25, 0.65))
        d.point((x, y), fill=(v, v, int(v * 0.95)))
    layer = Image.new("RGB", (W, H), (0, 0, 0))
    ld = ImageDraw.Draw(layer)
    for _ in range(n_b):
        x, y = rng.uniform(0, W), rng.uniform(0, H * y_max)
        r = rng.uniform(1.6, 2.6)
        v = int(255 * dim * rng.uniform(0.65, 0.95))
        ld.ellipse([x - r, y - r, x + r, y + r], fill=(v, v, int(v * 0.96)))
    for _ in range(n_c):
        x, y = rng.uniform(40, W - 40), rng.uniform(40, H * y_max - 40)
        s = rng.uniform(14, 30)
        col = (255, 249, 230)
        ld.line([x - s, y, x + s, y], fill=col, width=2)
        ld.line([x, y - s, x, y + s], fill=col, width=2)
        ld.ellipse([x - 3, y - 3, x + 3, y + 3], fill=col)
    layer = layer.filter(ImageFilter.GaussianBlur(1.1))
    out = 1.0 - (1.0 - from_img(img)) * (1.0 - from_img(layer))
    return out


def catmull_rom(points, closed=False, subdiv=12):
    pts = list(points)
    if closed:
        ext = [pts[-1]] + pts + [pts[0], pts[1]]
    else:
        ext = [pts[0]] + pts + [pts[-1]]
    out = []
    for i in range(len(ext) - 3):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        for j in range(subdiv):
            t = j / subdiv
            t2, t3 = t * t, t * t * t
            x = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
            y = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
            out.append((x, y))
    out.append(pts[0] if closed else pts[-1])
    return out


def silhouette_mask(points, closed=True):
    """2x supersampled spline silhouette -> soft alpha mask at full res."""
    big = Image.new("L", (W * 2, H * 2), 0)
    bd = ImageDraw.Draw(big)
    poly = [(x * 2, y * 2) for x, y in catmull_rom(points, closed=closed)]
    bd.polygon(poly, fill=255)
    return big.resize((W, H), Image.LANCZOS)


def finish(arr, rng, grain_sigma=3.2):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt(((xx / W - 0.5) / 0.68) ** 2 + ((yy / H - 0.48) / 0.62) ** 2)
    vig = 1.0 - 0.38 * smoothstep(0.65, 1.38, d) ** 1.6
    arr = arr * vig[..., None]
    arr = arr / (1.0 + 0.14 * np.clip(arr - 0.85, 0.0, None))
    g = rng.normal(0, grain_sigma / 255.0, (H, W, 1)).astype(np.float32)
    mid = np.clip(1.0 - np.abs(arr - 0.45), 0.35, 1.0)
    arr = arr + g * mid
    return to_img(arr)


CHROME = [(0.0, "#0B123A"), (0.30, "#225C88"), (0.44, "#58E6FF"), (0.50, "#FFFFFF"),
          (0.56, "#FF6EE4"), (0.72, "#7C2488"), (1.0, "#0A0B2E")]


def planet(arr, cx, cy, rad, band_stops, ring_col, tilt_deg=18.0, light=(-0.55, -0.58),
           dawn=False):
    """Analytic banded gas giant with translucent ringlets, numpy shaded."""
    x0, x1 = int(cx - rad * 1.02), int(cx + rad * 1.02)
    y0, y1 = int(cy - rad * 1.02), int(cy + rad * 1.02)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx = (xx - cx) / rad
    dy = (yy - cy) / rad
    r2 = dx * dx + dy * dy
    inside = r2 <= 1.0
    nz = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
    th = math.radians(-tilt_deg)
    lat = -dx * math.sin(th) + dy * math.cos(th)
    wave = 0.14 * np.sin(dx * 5.1 + 1.3) * np.sin(dy * 3.7 + 0.4)
    band = 0.5 + 0.5 * np.sin((lat + wave) * math.pi * 3.0)
    col = ramp(band_stops)(band)
    lx, ly = light
    diff = smoothstep(-0.18, 0.88, dx * lx + dy * ly + nz * 0.62)
    shade = 0.10 + 0.90 * diff
    fres = (1.0 - nz) ** 3.2 * np.clip(dx * lx + dy * ly + 0.35, 0.0, 1.0)
    rim_col = np.array(hx("#FFE4B2") if dawn else hx("#52E5FF"), dtype=np.float32)
    col = col * shade[..., None] + fres[..., None] * rim_col[None, None, :] * 0.8
    alpha = smoothstep(1.0, 1.0 - 2.5 / rad, np.sqrt(r2))
    region = arr[y0:y1, x0:x1]
    arr[y0:y1, x0:x1] = region * (1 - alpha[..., None]) + col * alpha[..., None]
    # ringlets: rear half first (behind disc), front half after
    rw_out, rw_in, aspect = rad * 2.49, rad * 1.38, 0.27
    gx0, gx1 = max(0, int(cx - rw_out - 8)), min(W, int(cx + rw_out + 8))
    gy0, gy1 = max(0, int(cy - rw_out * aspect - 30)), min(H, int(cy + rw_out * aspect + 30))
    gy, gx = np.mgrid[gy0:gy1, gx0:gx1].astype(np.float32)
    ex = (gx - cx) * math.cos(th) - (gy - cy) * math.sin(th)
    ey = ((gx - cx) * math.sin(th) + (gy - cy) * math.cos(th)) / aspect
    rr = np.sqrt(ex * ex + ey * ey)
    bands = 0.55 + 0.45 * np.sin(rr * 0.55) * np.sin(rr * 0.19 + 2.0)
    gap = smoothstep(rad * 1.86, rad * 1.90, rr) * (1.0 - smoothstep(rad * 2.02, rad * 2.06, rr))
    ring_a = smoothstep(rw_in - 6, rw_in + 26, rr) * (1.0 - smoothstep(rw_out - 30, rw_out, rr))
    ring_a = ring_a * (1.0 - gap) * (0.25 + 0.75 * bands)
    rc = np.array(hx(ring_col), dtype=np.float32)
    ring_rgb = rc[None, None, :] * (0.55 + 0.45 * bands[..., None])
    for front in (False, True):
        side = (ey >= 0) if front else (ey < 0)
        a = ring_a * side * (0.85 if front else 0.6)
        reg = arr[gy0:gy1, gx0:gx1]
        arr[gy0:gy1, gx0:gx1] = reg * (1 - a[..., None]) + ring_rgb * a[..., None]
        if not front:  # redraw the disc over the rear ringlets
            sub = arr[y0:y1, x0:x1]
            arr[y0:y1, x0:x1] = sub * (1 - alpha[..., None]) + col * alpha[..., None]
    return arr


def orb_disc(img, cx, cy, r, core_hex, band_hex):
    """Small chrome orb: dark dome, bright horizon band, star glint."""
    d = ImageDraw.Draw(img)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=tuple(int(c * 255) for c in hx(band_hex)))
    d.pieslice([cx - r, cy - r, cx + r, cy + r], start=0, end=180,
               fill=tuple(int(c * 255) for c in hx("#0A0D32")))
    band_y = cy + r * 0.08
    d.line([cx - r * 0.92, band_y, cx + r * 0.92, band_y],
           fill=tuple(int(c * 255) for c in hx(core_hex)), width=max(3, int(r * 0.16)))
    d.ellipse([cx - r * 0.30, cy - r * 0.52, cx - r * 0.02, cy - r * 0.24], fill=(255, 255, 255))
    return img


def sigil_mini(d, cx, cy, r, col):
    d.polygon([(cx, cy - r), (cx + r * 0.68, cy), (cx, cy + r), (cx - r * 0.68, cy)],
              outline=col, width=5)
    d.ellipse([cx - r * 0.36, cy - r * 0.36, cx + r * 0.36, cy + r * 0.36], outline=col, width=4)
    d.line([cx, cy - r * 1.35, cx, cy + r * 1.35], fill=col, width=4)
    for a in (0, math.pi / 2):
        d.line([cx - r * 0.5 * math.cos(a), cy - r * 0.5 * math.sin(a),
                cx + r * 0.5 * math.cos(a), cy + r * 0.5 * math.sin(a)], fill=col, width=3)


def traveller(arr, cx, hem_y, height, rim_hex, pose="down", portal_side=1):
    """Sculpted hooded traveller: spline cloak, fold shading, star eyes.

    Built on a float canvas; returns (arr, emissive) with sigil/orb/rim
    light on the emissive layer for the bloom pass.
    """
    img = to_img(arr)
    emis = Image.new("RGB", (W, H), (0, 0, 0))
    apex_y = hem_y - height
    hw = height * 0.272  # hem half width
    sw = height * 0.227  # shoulder half width
    outline = [
        (cx, apex_y), (cx + hw * 0.20, apex_y + height * 0.045),
        (cx + hw * 0.34, apex_y + height * 0.10), (cx + hw * 0.40, apex_y + height * 0.17),
        (cx + sw * 0.62, apex_y + height * 0.235), (cx + sw, apex_y + height * 0.30),
        (cx + sw * 0.94, apex_y + height * 0.55), (cx + hw * 0.97, apex_y + height * 0.86),
        (cx + hw, hem_y), (cx - hw, hem_y), (cx - hw * 0.97, apex_y + height * 0.86),
        (cx - sw * 0.94, apex_y + height * 0.55), (cx - sw, apex_y + height * 0.30),
        (cx - sw * 0.62, apex_y + height * 0.235), (cx - hw * 0.40, apex_y + height * 0.17),
        (cx - hw * 0.34, apex_y + height * 0.10), (cx - hw * 0.20, apex_y + height * 0.045),
    ]
    mask = silhouette_mask(outline)
    folds = np.zeros((H, W), dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    for fx, amp in ((cx - hw * 0.52, 0.5), (cx, 0.85), (cx + hw * 0.48, 0.62)):
        folds += amp * np.exp(-((xx - fx) ** 2) / (2 * (hw * 0.30) ** 2))
    vert = np.clip(1.10 - (yy - apex_y) / height * 0.55, 0.40, 1.10)
    body = (np.array(hx("#12062A"), dtype=np.float32)[None, None, :]
            + np.array(hx("#4A1E96"), dtype=np.float32)[None, None, :] * (folds * vert)[..., None] * 0.85)
    m = (np.asarray(mask, dtype=np.float32) / 255.0)[..., None]
    base = from_img(img)
    base = base * (1 - m) + np.clip(body, 0, 1) * m
    img = to_img(base)
    d = ImageDraw.Draw(img)
    ed = ImageDraw.Draw(emis)
    face_cx, face_cy = cx, apex_y + height * 0.155
    fw, fh = height * 0.062, height * 0.070
    d.ellipse([face_cx - fw * 1.35, face_cy - fh * 1.30, face_cx + fw * 1.35, face_cy + fh * 1.30],
              fill=(13, 5, 34))
    d.ellipse([face_cx - fw, face_cy - fh, face_cx + fw, face_cy + fh], fill=(5, 3, 16))
    for sgn in (-1, 1):
        ex = face_cx + sgn * height * 0.030
        s = height * 0.024
        for dr in (d, ed):
            dr.line([ex - s, face_cy, ex + s, face_cy], fill=(255, 251, 232), width=4)
            dr.line([ex, face_cy - s, ex, face_cy + s], fill=(255, 251, 232), width=4)
            dr.ellipse([ex - 4, face_cy - 4, ex + 4, face_cy + 4], fill=(255, 251, 232))
    sig_cy = apex_y + height * 0.375
    sigil_mini(ed, cx, sig_cy, height * 0.088, (255, 224, 120))
    sigil_mini(d, cx, sig_cy, height * 0.088, (255, 214, 107))
    rim = np.clip(m[..., 0] - np.asarray(mask.filter(ImageFilter.GaussianBlur(7)),
                                         dtype=np.float32) / 255.0 * 1.15, 0, 1)
    rim_img = Image.fromarray((rim * 255).astype(np.uint8), "L")
    rim_col = Image.new("RGB", (W, H), tuple(int(c * 255) for c in hx(rim_hex)))
    emis.paste(rim_col, (0, 0), rim_img.point(lambda v: int(v * 0.9)))
    orb_r = height * 0.067
    if pose == "down":
        ox, oy = cx, apex_y + height * 0.565
        d.line([cx - sw * 0.8, apex_y + height * 0.44, ox - orb_r * 0.5, oy], fill=(94, 40, 168), width=int(height * 0.055))
        d.line([cx + sw * 0.8, apex_y + height * 0.44, ox + orb_r * 0.5, oy], fill=(94, 40, 168), width=int(height * 0.055))
    elif pose == "raise":
        ox, oy = cx + hw * 0.35, apex_y - height * 0.075
        arm = catmull_rom([(cx + sw * 0.8, apex_y + height * 0.30),
                           (cx + hw * 0.52, apex_y + height * 0.10),
                           (cx + hw * 0.40, apex_y - height * 0.01)])
        for i in range(len(arm) - 1):
            d.line([arm[i], arm[i + 1]], fill=(94, 40, 168), width=int(height * 0.062))
    else:  # reach
        ox, oy = cx - hw * 0.72, apex_y + height * 0.60
        arm = catmull_rom([(cx + sw * 0.55, apex_y + height * 0.24),
                           (cx + hw * 1.15, apex_y + height * 0.16),
                           (cx + hw * 1.72, apex_y + height * 0.045)])
        for i in range(len(arm) - 1):
            d.line([arm[i], arm[i + 1]], fill=(110, 50, 185), width=int(height * 0.058))
        d.line([cx - sw * 0.75, apex_y + height * 0.46, ox + orb_r * 0.4, oy],
               fill=(94, 40, 168), width=int(height * 0.055))
    img = orb_disc(img, ox, oy, orb_r, "#FFFFFF", "#4CF4FF")
    ed.ellipse([ox - orb_r * 0.5, oy - orb_r * 0.5, ox + orb_r * 0.5, oy + orb_r * 0.5],
               fill=(140, 240, 255))
    return from_img(img), from_img(emis)


def crystal3(arr, cx, base_y, tip_y, half_w, lit, mid, shadow, emis=None):
    """Three-facet crystal spire with a bright ridge line."""
    img = to_img(arr)
    d = ImageDraw.Draw(img)
    d.polygon([(cx - half_w, base_y), (cx, tip_y), (cx - half_w * 0.12, base_y)],
              fill=tuple(int(c * 255) for c in hx(lit)))
    d.polygon([(cx - half_w * 0.12, base_y), (cx, tip_y), (cx + half_w * 0.30, base_y)],
              fill=tuple(int(c * 255) for c in hx(mid)))
    d.polygon([(cx + half_w * 0.30, base_y), (cx, tip_y), (cx + half_w, base_y)],
              fill=tuple(int(c * 255) for c in hx(shadow)))
    d.line([(cx, tip_y), (cx - half_w * 0.12, base_y)], fill=(230, 255, 255), width=4)
    if emis is not None:
        ed = ImageDraw.Draw(emis)
        ed.line([(cx, tip_y), (cx - half_w * 0.12, base_y)],
                fill=tuple(int(c * 255) for c in hx(lit)), width=3)
    return from_img(img)


RIDGE_PTS = [(0, 1500), (140, 1330), (300, 1420), (430, 1300), (560, 1380),
             (700, 1290), (830, 1400), (950, 1320), (1080, 1440), (1080, 1920), (0, 1920)]
SPIRES = [(60, 1900, 1560, 62), (190, 1920, 1660, 52), (330, 1900, 1600, 58),
          (760, 1900, 1580, 60), (900, 1920, 1650, 54), (1020, 1900, 1540, 64)]


def ridge_scene(arr, emis_img, warm):
    img = to_img(arr)
    d = ImageDraw.Draw(img)
    d.polygon(RIDGE_PTS, fill=(26, 10, 42) if warm else (13, 6, 30))
    rim = (255, 224, 138) if warm else (76, 242, 255)
    for i in range(len(RIDGE_PTS) - 3):
        d.line([RIDGE_PTS[i], RIDGE_PTS[i + 1]], fill=rim, width=6)
    arr = from_img(img)
    for cx, by, ty, hw_ in SPIRES:
        if warm:
            arr = crystal3(arr, cx, by, ty, hw_, "#FFF0B0", "#E6984A", "#581E42", emis_img)
        else:
            arr = crystal3(arr, cx, by, ty, hw_, "#7CF8FF", "#8C4AE0", "#1C0D42", emis_img)
    return arr


def scene0(rng):
    arr = sky_base([(0.0, "#050312"), (0.28, "#140B38"), (0.55, "#2C1256"),
                    (0.78, "#1A0D40"), (1.0, "#070416")])
    arr = nebula(arr, rng, [(0.0, "#060414"), (0.38, "#361266"), (0.68, "#B82E9E"),
                            (0.90, "#EC7CE0"), (1.0, "#FFE4F8")], opacity=0.82)
    arr = nebula(arr, rng, [(0.0, "#000000"), (0.50, "#116888"), (0.82, "#3BE8FF"),
                            (1.0, "#D8FFFF")], octaves=4, freq=2.8, warp=0.35, opacity=0.48)
    arr = stars(arr, rng, 420, 55, 14)
    arr = planet(arr, 540, 566, 340, [(0.0, "#0B0A2B"), (0.25, "#2F196E"), (0.45, "#6B34B8"),
                                      (0.65, "#C65EE0"), (0.85, "#8FEAFF"), (1.0, "#E5FBFF")],
                 "#BEE0FF")
    emis = Image.new("RGB", (W, H), (0, 0, 0))
    arr = ridge_scene(arr, emis, warm=False)
    arr, temis = traveller(arr, 540, 1517, 547, "#8CF2FF", "down")
    emis_arr = np.maximum(from_img(emis), temis)
    arr = bloom(arr, emis_arr, ((4, 0.85), (14, 0.65), (42, 0.45), (96, 0.28)))
    return arr


def scene7(rng):
    arr = sky_base([(0.0, "#140822"), (0.26, "#3B1548"), (0.50, "#8C3468"),
                    (0.68, "#E87D62"), (0.78, "#FFD482"), (1.0, "#280C26")])
    arr = nebula(arr, rng, [(0.0, "#160824"), (0.36, "#6E225C"), (0.66, "#D45E78"),
                            (0.88, "#F8B47E"), (1.0, "#FFF0C4")], opacity=0.84)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    glow = np.exp(-(((xx - 540) / 810) ** 2 + ((yy - 1382) / 384) ** 2))
    arr = 1 - (1 - arr) * (1 - glow[..., None] * np.array(hx("#FFB85C"), dtype=np.float32) * 0.78)
    arr = stars(arr, rng, 240, 28, 8, dim=0.55, y_max=0.5)
    arr = planet(arr, 540, 566, 340, [(0.0, "#280F36"), (0.25, "#6A2264"), (0.45, "#B64E8A"),
                                      (0.65, "#E69E92"), (0.85, "#FFE4B2"), (1.0, "#FFF3D0")],
                 "#FFE6A0", dawn=True)
    emis = Image.new("RGB", (W, H), (0, 0, 0))
    arr = ridge_scene(arr, emis, warm=True)
    arr, temis = traveller(arr, 540, 1517, 547, "#FFE69E", "raise")
    emis_arr = np.maximum(from_img(emis), temis)
    sun = to_img(emis_arr)
    ed = ImageDraw.Draw(sun)
    ox, oy = 540 + 547 * 0.272 * 0.35, 1517 - 547 - 547 * 0.075
    for k in range(24):
        a = k * 2 * math.pi / 24
        ln = 190 if k % 2 == 0 else 130
        ed.line([ox, oy, ox + ln * math.cos(a), oy + ln * math.sin(a)], fill=(255, 240, 190), width=4)
    ed.ellipse([ox - 118, oy - 118, ox + 118, oy + 118], outline=(255, 246, 200), width=5)
    ed.ellipse([ox - 74, oy - 74, ox + 74, oy + 74], outline=(255, 246, 200), width=4)
    arr = bloom(arr, from_img(sun), ((5, 1.0), (18, 0.85), (54, 0.62), (130, 0.40)))
    return arr


def scene1(rng):
    arr = sky_base([(0.0, "#060D24"), (0.24, "#0E2B48"), (0.45, "#1B5874"),
                    (0.55, "#78D8F0"), (0.575, "#F5FCFF"), (0.60, "#0A2438"), (1.0, "#050D18")])
    arr = nebula(arr, rng, [(0.0, "#071428"), (0.42, "#12617C"), (0.74, "#42CFE6"),
                            (1.0, "#D6FCFF")], freq=2.5, warp=0.45, opacity=0.78)
    arr = nebula(arr, rng, [(0.0, "#000000"), (0.52, "#7A1E76"), (0.85, "#E664B8"),
                            (1.0, "#FFD6EE")], octaves=4, freq=2.0, warp=0.38, opacity=0.55)
    arr = stars(arr, rng, 240, 35, 12, y_max=0.55)
    # analytic liquid-chrome torus in its bounding box
    cx, cy, R, r = 540, 643, 308, 140
    x0, x1, y0, y1 = cx - R - r - 6, cx + R + r + 6, cy - R - r - 6, cy + R + r + 6
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    ex, ey = (xx - cx) / R, (yy - cy) / (R * 0.72)
    q = np.sqrt(ex * ex + ey * ey)
    tube = np.clip((q - 1.0) * R / r, -1.0, 1.0)
    dome = np.sqrt(np.clip(1.0 - tube * tube, 0.0, 1.0))
    refl_y = tube * 0.85 - dome * 0.30 * np.sign(ey + 1e-6)
    col = ramp(CHROME)(np.clip(refl_y * 0.5 + 0.5, 0.0, 1.0))
    fres = (1.0 - dome) ** 3.5
    col = col + fres[..., None] * np.array(hx("#88F4FF"), dtype=np.float32) * 0.5
    alpha = smoothstep(1.0, 0.965, np.abs(tube)) * smoothstep(0.0, 0.05, dome + 0.05)
    reg = arr[y0:y1, x0:x1]
    arr[y0:y1, x0:x1] = reg * (1 - alpha[..., None]) + np.clip(col, 0, 1) * alpha[..., None]
    # mirror sea: flipped sky band, sine-rippled, depth-blurred
    horizon = int(0.575 * H)
    top = arr[int(0.15 * H):horizon]
    sea = top[::-1]
    sea_img = Image.fromarray((np.clip(sea, 0, 1) * 255).astype(np.uint8), "RGB")
    sea_img = sea_img.resize((W, H - horizon), Image.BICUBIC)
    sea = from_img(sea_img)
    rows = sea.shape[0]
    for i in range(rows):
        off = int((2 + 24 * i / rows) * math.sin(i * 0.11) * 0.4 + 8 * math.sin(i * 0.05))
        sea[i] = np.roll(sea[i], off, axis=0)
    sea = from_img(to_img(sea).filter(ImageFilter.GaussianBlur(2.2)))
    tintv = np.linspace(0.82, 0.45, rows, dtype=np.float32)[:, None, None]
    arr[horizon:] = sea * tintv * np.array(hx("#A8D8EE"), dtype=np.float32)[None, None, :]
    emis = Image.new("RGB", (W, H), (0, 0, 0))
    ed = ImageDraw.Draw(emis)
    ed.line([0, horizon, W, horizon], fill=(230, 251, 255), width=5)
    for gx, gy in ((383, 451), (729, 806)):
        s = 118
        ed.line([gx - s, gy, gx + s, gy], fill=(255, 255, 255), width=4)
        ed.line([gx, gy - s, gx, gy + s], fill=(255, 255, 255), width=4)
    arr = bloom(arr, from_img(emis), ((4, 0.90), (16, 0.70), (48, 0.45), (110, 0.30)))
    return arr


def scene2(rng):
    arr = sky_base([(0.0, "#090318"), (0.38, "#280D4E"), (0.68, "#3D1264"), (1.0, "#110524")])
    arr = nebula(arr, rng, [(0.0, "#080318"), (0.45, "#5E1A84"), (0.78, "#C836A8"),
                            (1.0, "#FF9EE8")], freq=2.4, warp=0.40, opacity=0.75)
    arr = stars(arr, rng, 310, 45, 10)
    cx, cy = 540, 778
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    ang = np.arctan2(yy - cy, xx - cx)
    swirl = 0.5 + 0.5 * np.sin(ang * 3 + rr * 0.045 - (rr / 260) ** 1.4 * 2.6)
    vortex = ramp([(0.0, "#0A0830"), (0.35, "#2042C8"), (0.70, "#4CEEFF"),
                   (0.92, "#DCF9FF"), (1.0, "#FFFFFF")])(np.clip(swirl * 1.15 - rr / 900, 0, 1))
    vmask = smoothstep(262, 200, rr)
    arr = arr * (1 - vmask[..., None]) + vortex * vmask[..., None]
    emis = Image.new("RGB", (W, H), (0, 0, 0))
    ed = ImageDraw.Draw(emis)
    for i in range(56):
        a = i * 2 * math.pi / 56
        r0, r1 = 421, 481
        ed.line([cx + r0 * math.cos(a), cy + r0 * math.sin(a),
                 cx + r1 * math.cos(a), cy + r1 * math.sin(a)], fill=(255, 224, 130), width=5)
    ed.ellipse([cx - 419, cy - 419, cx + 419, cy + 419], outline=(255, 224, 130), width=6)
    ed.ellipse([cx - 376, cy - 376, cx + 376, cy + 376], outline=(255, 104, 232), width=6)
    for k in range(2):
        sq = [(cx + 330 * math.cos(k * math.pi / 8 + i * math.pi / 2 + math.pi / 4),
               cy + 330 * math.sin(k * math.pi / 8 + i * math.pi / 2 + math.pi / 4)) for i in range(4)]
        ed.polygon(sq, outline=(255, 240, 184), width=5)
    ed.ellipse([cx - 261, cy - 261, cx + 261, cy + 261], outline=(77, 244, 255), width=8)
    ed.ellipse([cx - 120, cy - 120, cx + 120, cy + 120], fill=(255, 255, 250))
    img = to_img(arr)
    d = ImageDraw.Draw(img)
    for i in range(15):  # perspective crystal bridge
        t = i / 14
        y = 1075 + 845 * (t ** 1.6)
        wdt = 162 + 788 * (t ** 1.7)
        nxt = 1075 + 845 * (((i + 1) / 14) ** 1.6)
        d.polygon([(540 - wdt / 2, y), (540 + wdt / 2, y), (540 + wdt / 2, min(nxt, 1920)),
                   (540 - wdt / 2, min(nxt, 1920))],
                  fill=(26 + int(30 * t), 11, 59 + int(50 * t)))
        d.line([540 - wdt / 2, y, 540 + wdt / 2, y], fill=(255, 82, 220), width=5)
    arr = from_img(img)
    arr = bloom(arr, from_img(emis), ((4, 0.95), (14, 0.78), (38, 0.55), (92, 0.32)))
    return arr


def scene3(rng):
    arr = sky_base([(0.0, "#041520"), (0.32, "#0D4B5C"), (0.62, "#146E78"),
                    (0.85, "#103A4E"), (1.0, "#071224")])
    arr = nebula(arr, rng, [(0.0, "#04141E"), (0.40, "#115E6E"), (0.72, "#48DDD2"),
                            (0.95, "#C8FFF4")], freq=2.6, warp=0.48, opacity=0.82)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    shaft = np.exp(-(((xx - 530) / 260) ** 2)) * np.linspace(0.9, 0.25, H)[:, None]
    arr = 1 - (1 - arr) * (1 - shaft[..., None] * np.array(hx("#9AFFF0"), dtype=np.float32) * 0.42)
    arr = stars(arr, rng, 280, 40, 12, y_max=0.6)
    emis = Image.new("RGB", (W, H), (0, 0, 0))
    spires = [(54, 1008, 102, "#46F0E2", "#2A9DB5", "#0E3A55"), (259, 1171, 95, "#FF7CE0", "#A83CE8", "#3A1160"),
              (378, 1392, 67, "#46F0E2", "#2A9DB5", "#0E3A55"), (443, 1546, 45, "#9EF8F2", "#3FBFB2", "#123E4A"),
              (1026, 1008, 102, "#46F0E2", "#2A9DB5", "#0E3A55"), (821, 1181, 95, "#FF7CE0", "#A83CE8", "#3A1160"),
              (713, 1373, 69, "#46F0E2", "#2A9DB5", "#0E3A55"), (637, 1546, 45, "#9EF8F2", "#3FBFB2", "#123E4A"),
              (97, 1565, 97, "#C478FF", "#6429B0", "#260E52"), (1026 - 43, 1565, 97, "#C478FF", "#6429B0", "#260E52")]
    for cx, ty, hw_, lit, mid, shd in spires:
        arr = crystal3(arr, cx, 1980, ty, hw_, lit, mid, shd, emis)
    img = to_img(arr)
    d = ImageDraw.Draw(img)
    ed = ImageDraw.Draw(emis)
    shards = [(583, 278, 100, 35, "#FF4FD4"), (486, 451, 127, 48, "#46F0E2"), (648, 566, 146, 54, "#FFD65E"),
              (356, 749, 123, 45, "#FFD65E"), (540, 778, 202, 73, "#FFD65E"), (745, 720, 108, 39, "#46F0E2"),
              (421, 1046, 157, 58, "#46F0E2"), (670, 989, 169, 63, "#FF4FD4"), (529, 1296, 173, 63, "#FF4FD4"),
              (454, 1430, 108, 39, "#46F0E2"), (637, 1430, 115, 43, "#FFD65E")]
    for cx, cy, hh, ww, col in shards:
        cc = tuple(int(c * 255) for c in hx(col))
        d.polygon([(cx, cy - hh), (cx + ww, cy), (cx, cy + hh), (cx - ww, cy)], outline=cc, width=5)
        d.polygon([(cx, cy - hh), (cx + ww, cy), (cx, cy)], fill=tuple(int(c * 0.55) for c in cc))
        ed.polygon([(cx, cy - hh), (cx + ww, cy), (cx, cy + hh), (cx - ww, cy)], outline=cc, width=3)
    arr = from_img(img)
    mist = Image.new("RGB", (W, H), (0, 0, 0))
    ImageDraw.Draw(mist).ellipse([170, 1640, 910, 1830], fill=(70, 130, 125))
    arr = bloom(arr, np.maximum(from_img(emis), from_img(mist) * 0.6),
                ((4, 0.85), (14, 0.65), (36, 0.42), (84, 0.25)))
    return arr


def scene4(rng):
    arr = sky_base([(0.0, "#0A0622"), (0.25, "#2C0E56"), (0.55, "#5E1478"),
                    (0.80, "#38105A"), (0.865, "#8E46B8"), (0.87, "#08041C"), (1.0, "#160836")])
    arr = nebula(arr, rng, [(0.0, "#09051E"), (0.42, "#5C157A"), (0.74, "#D434A6"),
                            (0.96, "#FFA0E8")], freq=2.3, warp=0.42, opacity=0.80)
    arr = stars(arr, rng, 290, 38, 12, y_max=0.8)
    img = to_img(arr)
    d = ImageDraw.Draw(img)
    tiers, base_y, top_y = 9, 1728, 893
    chrome_ramp = ramp([(0.0, "#DCF8FF"), (0.30, "#4CE8FF"), (0.52, "#FFFFFF"),
                        (0.68, "#F046CC"), (1.0, "#120B38")])
    for i in range(tiers):
        t0, t1 = i / tiers, (i + 1) / tiers
        y0 = base_y - (base_y - top_y) * t0
        y1 = base_y - (base_y - top_y) * t1
        w0 = 950 * (1 - t0 * 0.74) / 2
        w1 = 950 * (1 - t1 * 0.74) / 2
        grad = np.zeros((int(y0 - y1) + 2, int(2 * w0) + 2, 3), dtype=np.float32)
        band = np.linspace(1.0, 0.0, grad.shape[0], dtype=np.float32)[:, None]
        grad[:] = chrome_ramp(band) * (0.82 + 0.18 * np.cos(np.linspace(-1, 1, grad.shape[1]))[None, :, None] ** 2)
        tile = Image.fromarray((grad * 255).astype(np.uint8), "RGB")
        mask = Image.new("L", tile.size, 0)
        ImageDraw.Draw(mask).polygon([(w0 - w0, tile.height), (w0 + w0, tile.height),
                                      (w0 + w1, 0), (w0 - w1, 0)], fill=255)
        img.paste(tile, (int(540 - w0), int(y1)), mask)
        neon = (58, 242, 255) if i % 2 == 0 else (255, 92, 224)
        d.line([540 - w0, y0, 540 + w0, y0], fill=neon, width=5)
    d = ImageDraw.Draw(img)
    for i in range(30):  # glowing central staircase
        t = i / 30
        y = 1728 - (1728 - 893) * t
        wdt = 146 * (1 - t * 0.7)
        d.line([540 - wdt / 2, y, 540 + wdt / 2, y], fill=(58, 240, 255), width=3)
    emis = Image.new("RGB", (W, H), (0, 0, 0))
    ed = ImageDraw.Draw(emis)
    ed.polygon([(432, 816), (648, 816), (540, 566)], outline=(255, 255, 255), width=6)
    ed.ellipse([540 - 189, 701 - 189, 540 + 189, 701 + 189], outline=(255, 226, 138), width=5)
    for i in range(16):
        a = i * 2 * math.pi / 16
        ed.line([540 + 189 * math.cos(a), 701 + 189 * math.sin(a),
                 540 + 216 * math.cos(a), 701 + 216 * math.sin(a)], fill=(255, 226, 138), width=4)
    ed.rectangle([540 - 18, 0, 540 + 18, 566], fill=(255, 255, 255))
    ed.rectangle([540 - 51, 0, 540 + 51, 566], fill=(110, 246, 255))
    img = orb_disc(img, 540, 700, 52, "#FFFFFF", "#FF92E4")
    arr = from_img(img)
    d = ImageDraw.Draw(img)  # neon floor grid
    for i in range(8):
        y = 1670 + int(250 * (i / 8) ** 1.7)
        d.line([40, y, W - 40, y], fill=(120, 40, 130), width=4)
    for k in range(-5, 6):
        d.line([540 + k * 60, 1670, 540 + k * 210, 1920], fill=(120, 40, 130), width=4)
    arr = from_img(img)
    arr = bloom(arr, from_img(emis), ((4, 0.95), (16, 0.75), (46, 0.52), (110, 0.32)))
    return arr


def scene5(rng):
    arr = sky_base([(0.0, "#110828"), (0.35, "#2C124E"), (0.68, "#240E42"), (1.0, "#090418")])
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    band_mask = np.exp(-(((yy - (1728 - 0.86 * xx)) / 652) ** 2))
    arr = nebula(arr, rng, [(0.0, "#0A051E"), (0.35, "#68226E"), (0.62, "#C85892"),
                            (0.84, "#EBA882"), (1.0, "#FFE4BE")], freq=2.1, warp=0.48,
                 opacity=0.86, mask=band_mask)
    arr = nebula(arr, rng, [(0.0, "#000000"), (0.50, "#283A8A"), (0.85, "#5CE6FF")],
                 octaves=4, freq=3.0, warp=0.35, opacity=0.38)
    arr = stars(arr, rng, 460, 62, 14)
    body = [(913, 547), (853, 515), (778, 541), (594, 682), (410, 960), (238, 1354),
            (124, 1276), (38, 1334), (146, 1469), (124, 1647), (238, 1565),
            (286, 1450), (475, 1248), (670, 970), (821, 778), (896, 643)]
    mask = silhouette_mask(body)
    img = to_img(arr)
    m = (np.asarray(mask, dtype=np.float32) / 255.0)[..., None]
    whale_col = np.zeros((H, W, 3), dtype=np.float32)
    whale_col[:] = hx("#12104A")
    grad = np.linspace(0.75, 1.25, W, dtype=np.float32)[None, :, None]
    whale_col = whale_col * grad + np.array(hx("#282288"), dtype=np.float32)[None, None, :] * 0.25
    base = from_img(img)
    base = base * (1 - m) + np.clip(whale_col, 0, 1) * m
    img = to_img(base)
    d = ImageDraw.Draw(img)
    fin = [(751, 874), (632, 1171), (437, 1488), (567, 1219), (621, 1046)]
    d.polygon([(x, y) for x, y in catmull_rom(fin, closed=True)], fill=(24, 20, 84))
    far = [(815, 797), (913, 989), (859, 835)]
    d.polygon(far, fill=(20, 16, 66))
    emis = Image.new("RGB", (W, H), (0, 0, 0))
    ed = ImageDraw.Draw(emis)
    rim = np.clip(m[..., 0] - np.asarray(mask.filter(ImageFilter.GaussianBlur(7)),
                                         dtype=np.float32) / 255.0 * 1.15, 0, 1)
    dorsal = np.zeros((H, W), dtype=np.float32)
    dorsal[:1050, :] = 1.0
    rim_img = Image.fromarray((rim * dorsal * 255).astype(np.uint8), "L")
    emis.paste(Image.new("RGB", (W, H), (114, 244, 255)), (0, 0), rim_img.point(lambda v: int(v * 0.95)))
    nodes = [(870, 586), (772, 643), (653, 758), (745, 816), (540, 874), (605, 989),
             (448, 1085), (524, 1181), (346, 1306), (221, 1450), (119, 1392)]
    edges = [(0, 1), (1, 2), (1, 3), (0, 3), (2, 3), (2, 4), (2, 5), (3, 5), (4, 5),
             (4, 6), (5, 7), (6, 7), (6, 8), (7, 8), (8, 9), (9, 10)]
    for a, b in edges:
        ed.line([nodes[a], nodes[b]], fill=(110, 190, 220), width=4)
    for nx, ny in nodes:
        ed.ellipse([nx - 7, ny - 7, nx + 7, ny + 7], fill=(255, 251, 232))
        ed.line([nx - 18, ny, nx + 18, ny], fill=(255, 251, 232), width=2)
        ed.line([nx, ny - 18, nx, ny + 18], fill=(255, 251, 232), width=2)
    for _ in range(90):  # stardust wake
        t = rng.uniform(0, 1)
        wx_ = 130 - 120 * t + rng.normal(0, 22)
        wy_ = 1565 + 380 * t + rng.normal(0, 30)
        r = rng.uniform(1.5, 3.5)
        ed.ellipse([wx_ - r, wy_ - r, wx_ + r, wy_ + r], fill=(180, 230, 255))
    arr = from_img(img)
    arr = bloom(arr, from_img(emis), ((3, 0.90), (12, 0.72), (34, 0.45), (78, 0.25)))
    return arr


def scene6(rng):
    arr = sky_base([(0.0, "#0A041C"), (0.30, "#2C0E56"), (0.62, "#4A1678"), (1.0, "#14062A")])
    arr = nebula(arr, rng, [(0.0, "#0A041C"), (0.40, "#4C1674"), (0.72, "#BA329E"),
                            (0.94, "#F49EE8")], freq=2.2, warp=0.44, opacity=0.82)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    wash = np.exp(-(((xx - 740) / 700) ** 2 + ((yy - 566) / 700) ** 2))
    arr = 1 - (1 - arr) * (1 - wash[..., None] * np.array(hx("#FF8CE0"), dtype=np.float32) * 0.55)
    arr = stars(arr, rng, 340, 48, 12)
    img = to_img(arr)
    d = ImageDraw.Draw(img)
    ledge = [(0, 1700), (180, 1642), (420, 1668), (690, 1740), (690, 1920), (0, 1920)]
    d.polygon(ledge, fill=(20, 8, 40))
    for i in range(len(ledge) - 3):
        d.line([ledge[i], ledge[i + 1]], fill=(216, 168, 255), width=5)
    arr = from_img(img)
    arr = crystal3(arr, 97, 1900, 1690, 52, "#FF7CE0", "#8C3FD9", "#2A0D4E")
    arr = crystal3(arr, 551, 1900, 1720, 46, "#9EF8F2", "#5E9ED9", "#241046")
    arr, temis = traveller(arr, 270, 1690, 797, "#FFF0E0", "reach")
    emis = Image.new("RGB", (W, H), (0, 0, 0))
    ed = ImageDraw.Draw(emis)
    px, py = 740, 566
    for i in range(44):
        a = i * 2 * math.pi / 44
        ed.line([px + 297 * math.cos(a), py + 297 * math.sin(a),
                 px + 340 * math.cos(a), py + 340 * math.sin(a)], fill=(255, 230, 153), width=5)
    ed.ellipse([px - 286, py - 286, px + 286, py + 286], outline=(255, 212, 242), width=5)
    ed.ellipse([px - 189, py - 189, px + 189, py + 189], outline=(255, 212, 242), width=5)
    for k in range(8):
        a = k * math.pi / 4
        ln = 410 if k % 2 == 0 else 292
        ed.line([px, py, px + ln * math.cos(a), py + ln * math.sin(a)], fill=(255, 255, 255), width=6)
    ed.ellipse([px - 103, py - 103, px + 103, py + 103], fill=(255, 255, 255))
    emis_arr = np.maximum(from_img(emis), temis)
    arr = bloom(arr, emis_arr, ((5, 1.0), (18, 0.85), (52, 0.60), (128, 0.38)))
    return arr


SCENES = [scene0, scene1, scene2, scene3, scene4, scene5, scene6, scene7]


def render_scenes():
    OUT.mkdir(parents=True, exist_ok=True)
    for i, fn in enumerate(SCENES):
        rng = np.random.default_rng(SEED + i * 977)
        arr = fn(rng)
        img = finish(arr, rng)
        path = OUT / f"scene-{i}.png"
        img.save(path)
        print(f"scene {i}: {path} {path.stat().st_size} bytes", flush=True)


def assemble():
    inputs, filters = [], []
    for i in range(8):
        inputs += ["-loop", "1", "-i", str(OUT / f"scene-{i}.png")]
    for i in range(8):
        filters.append(f"[{i}:v]scale=1080:1920,zoompan=z='1+0.07*on/191':x='iw/2-(iw/zoom/2)':"
                       f"y='ih/2-(ih/zoom/2)':d=192:s=1080x1920:fps=24,format=yuv420p[v{i}]")
    prev = "v0"
    for k in range(1, 8):
        off = 8 * k - 0.625
        filters.append(f"[{prev}][v{k}]xfade=transition=fade:duration=0.625:offset={off:.3f}[x{k}]")
        prev = f"x{k}"
    chain = ";".join(filters)
    pad = ("sine=frequency=110:duration=60,volume=0.16[a0];"
           "sine=frequency=164.81:duration=60,volume=0.11[a1];"
           "sine=frequency=220:duration=60,volume=0.08[a2];"
           "sine=frequency=329.63:duration=60,volume=0.05[a3];"
           "[a0][a1][a2][a3]amix=inputs=4:normalize=0,"
           "afade=t=in:st=0:d=3,afade=t=out:st=56:d=4[aout]")
    cmd = ["ffmpeg", "-y", *inputs, "-filter_complex", f"{chain};{pad}",
           "-map", f"[{prev}]", "-map", "[aout]", "-t", "60",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "24", "-crf", "26",
           "-preset", "medium", "-c:a", "aac", "-b:a", "128k", "-ar", "44100",
           str(OUT / "video.mp4")]
    print("ffmpeg:", " ".join(cmd[:6]), "...", flush=True)
    subprocess.run(cmd, check=True)


def main():
    render_scenes()
    assemble()
    video = OUT / "video.mp4"
    print(f"done: {video} {video.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
