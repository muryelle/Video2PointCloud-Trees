#!/usr/bin/env python3
"""
Génère la figure de synchronisation (frames vidéo, GPS RTK et orientation)
pour une vidéo de la campagne (ex. Red_TP_02 — référence Redmi).

Usage:
    python scripts/plot_synchronisation.py
    python scripts/plot_synchronisation.py --video data/videos/Sam_TP_06.mp4 --fps 1 --cursor-sec 62.0
"""

import argparse
import csv
import json
import math
import os
import subprocess
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------------------
# Chargement & synchronisation des données
# ---------------------------------------------------------------------------

def probe_video(video_path: str, time_offset: str):
    """Extrait la durée et la fenêtre temporelle locale de la vidéo (logique tree3dmodelisation.py)."""
    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_format", "-show_streams",
        video_path,
    ]
    out = subprocess.check_output(cmd, text=True)
    info = json.loads(out)
    creation_time = info["format"]["tags"]["creation_time"]
    duration = float(info["format"]["duration"])

    end_utc = datetime.strptime(creation_time, "%Y-%m-%dT%H:%M:%S.%fZ")
    start_utc = end_utc - timedelta(seconds=duration)

    off = datetime.strptime(time_offset, "%H:%M:%S.%f").time()
    off_td = timedelta(hours=off.hour, minutes=off.minute, seconds=off.second, microseconds=off.microsecond)

    start_loc = start_utc + off_td
    end_loc = end_utc + off_td
    return duration, start_loc, end_loc


def load_gps(gps_csv: str, start_loc: datetime, end_loc: datetime):
    """Charge la trace GNSS RTK (campagne_hiver_redmi_2025.csv) sur l'intervalle vidéo."""
    rows = []
    with open(gps_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tstr = row["Time"].split(" GMT")[0]
            dt = datetime.strptime(tstr, "%m/%d/%Y %H:%M:%S.%f")
            if start_loc <= dt <= end_loc:
                t = (dt - start_loc).total_seconds()
                rows.append((
                    t,
                    float(row["Lat"]),
                    float(row["Lon"]),
                    float(row["Ortho Height"]),
                ))
    rows.sort(key=lambda r: r[0])
    if not rows:
        raise ValueError("Aucun point GPS trouvé dans l'intervalle temporel de la vidéo.")
    return rows


def load_orientation(ori_csv: str, start_loc: datetime, end_loc: datetime, time_offset: str):
    """Charge et déduplique l'orientation smartphone (Orientation_Redmi_2025.csv) sur l'intervalle vidéo."""
    if not ori_csv or not os.path.exists(ori_csv):
        return []
    off = datetime.strptime(time_offset, "%H:%M:%S.%f").time()
    off_td = timedelta(hours=off.hour, minutes=off.minute, seconds=off.second, microseconds=off.microsecond)

    rows = []
    seen_ns = set()
    with open(ori_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ts_ns = int(row["time"])
            if ts_ns in seen_ns:
                continue
            dt = datetime.utcfromtimestamp(ts_ns / 1e9) + off_td
            if start_loc <= dt <= end_loc:
                seen_ns.add(ts_ns)
                t = (dt - start_loc).total_seconds()
                yaw_deg = math.degrees(float(row["yaw"]))
                az_deg = (yaw_deg + 360.0) % 360.0
                pitch_deg = math.degrees(float(row["pitch"]))
                roll_signed = math.degrees(float(row["roll"]))
                roll_360 = (roll_signed + 360.0) % 360.0
                rows.append((t, az_deg, pitch_deg, roll_360, roll_signed))
    rows.sort(key=lambda r: r[0])
    if not rows:
        raise ValueError("Aucune donnée d'orientation trouvée dans l'intervalle temporel de la vidéo.")
    return rows


def interp_linear(t_target: float, xs: list, ys: list) -> float:
    if t_target <= xs[0]:
        return ys[0]
    if t_target >= xs[-1]:
        return ys[-1]
    lo, hi = 0, len(xs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= t_target:
            lo = mid
        else:
            hi = mid
    dt = xs[hi] - xs[lo]
    frac = (t_target - xs[lo]) / dt if dt > 0 else 0.0
    return ys[lo] + frac * (ys[hi] - ys[lo])


def interp_angle_deg(t_target: float, xs: list, degs: list, mod360: bool = True) -> float:
    if t_target <= xs[0]:
        val = degs[0]
    elif t_target >= xs[-1]:
        val = degs[-1]
    else:
        lo, hi = 0, len(xs) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if xs[mid] <= t_target:
                lo = mid
            else:
                hi = mid
        dt = xs[hi] - xs[lo]
        frac = (t_target - xs[lo]) / dt if dt > 0 else 0.0
        diff = (degs[hi] - degs[lo] + 180.0) % 360.0 - 180.0
        val = degs[lo] + frac * diff
    if mod360:
        return val % 360.0
    return (val + 180.0) % 360.0 - 180.0


def build_frame_table(duration: float, fps: int, gps_rows: list, ori_rows: list):
    """Construit la table synchronisée frame par frame."""
    gt = [r[0] for r in gps_rows]
    glat = [r[1] for r in gps_rows]
    glon = [r[2] for r in gps_rows]
    galt = [r[3] for r in gps_rows]

    if ori_rows:
        ot = [r[0] for r in ori_rows]
        oaz = [r[1] for r in ori_rows]
        opitch = [r[2] for r in ori_rows]
        oroll360 = [r[3] for r in ori_rows]
        orollsgn = [r[4] for r in ori_rows]
    else:
        ot = gt
        oaz = [0.0] * len(gt)
        opitch = [0.0] * len(gt)
        oroll360 = [0.0] * len(gt)
        orollsgn = [0.0] * len(gt)

    num_frames = math.ceil(duration * fps)
    table = []
    for i in range(num_frames):
        t = i / float(fps)
        table.append({
            "frame_idx": i + 1,
            "Images": f"image-{i + 1}.png",
            "Time_sec": t,
            "Latitude": interp_linear(t, gt, glat),
            "Longitude": interp_linear(t, gt, glon),
            "Altitude_corrigee": interp_linear(t, gt, galt),
            "Azimuth": interp_angle_deg(t, ot, oaz, mod360=True),
            "Pitch": interp_linear(t, ot, opitch),
            "Roll_360": interp_angle_deg(t, ot, oroll360, mod360=True),
            "Roll": interp_angle_deg(t, ot, orollsgn, mod360=False),
        })
    return table


def extract_filmstrip(video_path: str, duration: float, n_thumbs: int, cache_dir: str | None = None):
    """Extrait n_thumbs vignettes régulièrement espacées sur toute la durée de la vidéo."""
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        out_dir = cache_dir
    else:
        out_dir = tempfile.mkdtemp(prefix="sync_thumbs_")

    thumbs = []
    for i in range(n_thumbs):
        t = (i + 0.5) * duration / n_thumbs
        p = os.path.join(out_dir, f"thumb_{i:02d}.jpg")
        if not os.path.exists(p):
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-ss", f"{t:.3f}",
                "-i", video_path,
                "-frames:v", "1",
                "-vf", "scale=180:-1",
                p,
            ]
            subprocess.run(cmd, check=True)
        thumbs.append(Image.open(p).convert("RGB"))
    return thumbs


# ---------------------------------------------------------------------------
# Utilitaires graphiques (Pillow haute résolution 2x supersampling)
# ---------------------------------------------------------------------------

def load_font(name: str, size: int):
    font_dirs = [
        r"C:\Windows\Fonts",
        "/usr/share/fonts/truetype/dejavu",
        "/usr/share/fonts/truetype/liberation",
    ]
    for d in font_dirs:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def format_mmss(sec: float) -> str:
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m}:{s:05.2f}" if sec % 1 != 0 else f"{m}:{int(s):02d}.0"


def draw_dashed_rect(draw: ImageDraw.ImageDraw, box, outline, width=3, dash=14, gap=10):
    x0, y0, x1, y1 = box
    # Top & Bottom
    for y in (y0, y1):
        x = x0
        while x < x1:
            draw.line([(x, y), (min(x + dash, x1), y)], fill=outline, width=width)
            x += dash + gap
    # Left & Right
    for x in (x0, x1):
        y = y0
        while y < y1:
            draw.line([(x, y), (x, min(y + dash, y1))], fill=outline, width=width)
            y += dash + gap


def draw_dotted_line(draw: ImageDraw.ImageDraw, p0, p1, fill, width=2, dot=4, gap=8):
    x0, y0 = p0
    x1, y1 = p1
    dx = x1 - x0
    dy = y1 - y0
    dist = math.hypot(dx, dy)
    if dist == 0:
        return
    ux, uy = dx / dist, dy / dist
    cur = 0.0
    while cur < dist:
        nxt = min(cur + dot, dist)
        draw.line(
            [(x0 + ux * cur, y0 + uy * cur), (x0 + ux * nxt, y0 + uy * nxt)],
            fill=fill,
            width=width,
        )
        cur += dot + gap


def nice_ticks(vmin: float, vmax: float, target_n: int = 4):
    span = vmax - vmin
    if span <= 0:
        return [vmin]
    raw_step = span / max(1, target_n)
    mag = 10 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    if norm <= 1.2:
        step = 1.0 * mag
    elif norm <= 2.5:
        step = 2.0 * mag
    elif norm <= 5.5:
        step = 5.0 * mag
    else:
        step = 10.0 * mag
    first = math.ceil(vmin / step) * step
    ticks = []
    val = first
    while val <= vmax + step * 1e-6:
        ticks.append(round(val, 10))
        val += step
    return ticks


def render_sync_figure(
    video_name: str,
    duration: float,
    fps: int,
    start_loc: datetime,
    end_loc: datetime,
    gps_rows: list,
    ori_rows: list,
    frame_table: list,
    thumbs: list,
    cursor_sec: float,
    output_png: str,
    campaign_label: str = "Campagne",
    gps_source: str = "GPS RTK",
    orientation_source: str = "Orientation",
):
    """Rend la figure complète en haute résolution (2x supersampling -> LANCZOS)."""
    S = 2  # Facteur de supersampling pour un rendu vectoriel ultra-net
    W_out, H_out = 2200, 1780
    W, H = W_out * S, H_out * S

    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Polices
    f_banner = load_font("segoeuib.ttf", 34 * S)
    f_strip_tag = load_font("segoeuib.ttf", 16 * S)
    f_box_title = load_font("segoeuib.ttf", 22 * S)
    f_source_tag = load_font("segoeui.ttf", 14 * S)
    f_y_title = load_font("segoeuib.ttf", 14 * S)
    f_tick = load_font("segoeui.ttf", 14 * S)
    f_tick_bold = load_font("segoeuib.ttf", 14 * S)
    f_callout = load_font("segoeuib.ttf", 15 * S)
    f_tbl_hdr = load_font("segoeuib.ttf", 18 * S)
    f_tbl_cell = load_font("segoeui.ttf", 17 * S)
    f_tbl_bold = load_font("segoeuib.ttf", 17 * S)
    f_footer = load_font("segoeuii.ttf", 14 * S)

    # -----------------------------------------------------------------------
    # Géométrie globale
    # -----------------------------------------------------------------------
    margin = 20 * S

    # 1) Bandeau vertical gauche ("SYNCHRONISATION DES DONNÉES")
    banner_x0 = margin
    banner_x1 = margin + 78 * S
    banner_y0 = margin
    banner_y1 = H - margin

    draw.rectangle([banner_x0, banner_y0, banner_x1, banner_y1], fill=(230, 240, 224))
    draw_dashed_rect(
        draw,
        [banner_x0, banner_y0, banner_x1, banner_y1],
        outline=(118, 140, 100),
        width=2 * S,
        dash=10 * S,
        gap=7 * S,
    )

    # Texte pivoté 90° CCW dans le bandeau gauche
    banner_text = "SYNCHRONISATION DES DONNÉES"
    tb = draw.textbbox((0, 0), banner_text, font=f_banner)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    txt_img = Image.new("RGBA", (tw + 20 * S, th + 20 * S), (0, 0, 0, 0))
    td = ImageDraw.Draw(txt_img)
    td.text((10 * S, 10 * S), banner_text, font=f_banner, fill=(22, 32, 20, 255))
    rot_txt = txt_img.rotate(90, expand=True)
    bx = banner_x0 + (banner_x1 - banner_x0 - rot_txt.width) // 2
    by = banner_y0 + (banner_y1 - banner_y0 - rot_txt.height) // 2
    img.paste(rot_txt, (bx, by), rot_txt)

    # Zone principale à droite du bandeau
    content_x0 = banner_x1 + 22 * S
    content_x1 = W - margin

    # Colonne axe Y à gauche des plots (style gris-ardoise comme la référence)
    yaxis_w = 128 * S
    plot_x0 = content_x0 + yaxis_w
    plot_x1 = content_x1 - 8 * S
    plot_w = plot_x1 - plot_x0

    # -----------------------------------------------------------------------
    # 2) Filmstrip vidéo en haut (aligné exactement sur [plot_x0, plot_x1])
    # -----------------------------------------------------------------------
    strip_y0 = margin
    strip_h = 178 * S
    strip_y1 = strip_y0 + strip_h

    # Barre sombre englobante du filmstrip
    draw.rectangle([plot_x0, strip_y0, plot_x1, strip_y1], fill=(26, 40, 46))
    # Petite bande gauche assortie
    draw.rectangle([content_x0, strip_y0, plot_x0, strip_y1], fill=(38, 54, 62))
    # Texte dans la bande gauche du filmstrip
    lbl1 = "FRAMES"
    lbl2 = "VIDÉO"
    lbl3 = f"({fps} fps)"
    for idx_l, (txt_l, dy_l, fnt_l, col_l) in enumerate([
        (lbl1, -24 * S, f_strip_tag, (240, 246, 248)),
        (lbl2, 0 * S, f_strip_tag, (240, 246, 248)),
        (lbl3, 24 * S, f_source_tag, (186, 204, 212)),
    ]):
        bb = draw.textbbox((0, 0), txt_l, font=fnt_l)
        lw = bb[2] - bb[0]
        lh = bb[3] - bb[1]
        draw.text(
            (content_x0 + (yaxis_w - lw) // 2, strip_y0 + strip_h // 2 + dy_l - lh // 2),
            txt_l,
            font=fnt_l,
            fill=col_l,
        )

    # Placement des vignettes dans [plot_x0, plot_x1]
    pad_top = 28 * S
    pad_bot = 10 * S
    thumb_h = strip_h - pad_top - pad_bot
    n_thumbs = len(thumbs)
    cell_w = plot_w / n_thumbs

    cursor_frac = max(0.0, min(1.0, cursor_sec / duration))
    cursor_x = int(round(plot_x0 + cursor_frac * plot_w))
    cursor_thumb_idx = min(n_thumbs - 1, int(cursor_frac * n_thumbs))

    for i, th_img in enumerate(thumbs):
        tx0 = int(round(plot_x0 + i * cell_w)) + 2 * S
        tx1 = int(round(plot_x0 + (i + 1) * cell_w)) - 2 * S
        tw_box = max(4, tx1 - tx0)
        # Crop / resize en gardant le sujet central bien cadré
        src_w, src_h = th_img.size
        target_ratio = tw_box / thumb_h
        src_ratio = src_w / src_h
        if src_ratio > target_ratio:
            new_w = int(src_h * target_ratio)
            left = (src_w - new_w) // 2
            cropped = th_img.crop((left, 0, left + new_w, src_h))
        else:
            new_h = int(src_w / target_ratio)
            top = max(0, int((src_h - new_h) * 0.35))
            cropped = th_img.crop((0, top, src_w, min(src_h, top + new_h)))
        resized = cropped.resize((tw_box, thumb_h), Image.LANCZOS)
        img.paste(resized, (tx0, strip_y0 + pad_top))

        # Cadre discret ou surbrillance sur la vignette du curseur
        if i == cursor_thumb_idx:
            draw.rectangle(
                [tx0 - 2 * S, strip_y0 + pad_top - 2 * S, tx1 + 2 * S, strip_y0 + pad_top + thumb_h + 2 * S],
                outline=(235, 50, 45),
                width=3 * S,
            )
        else:
            draw.rectangle(
                [tx0, strip_y0 + pad_top, tx1, strip_y0 + pad_top + thumb_h],
                outline=(60, 78, 86),
                width=1 * S,
            )

    # En-tête dans la barre du filmstrip
    strip_title = (
        f"{video_name}  •  {campaign_label} ({start_loc.strftime('%d/%m/%Y')}  "
        f"{start_loc.strftime('%H:%M:%S')} → {end_loc.strftime('%H:%M:%S')} CET  •  "
        f"Durée {duration:.1f} s  •  {len(frame_table)} frames @ {fps} fps)"
    )
    draw.text((plot_x0 + 10 * S, strip_y0 + 5 * S), strip_title, font=f_source_tag, fill=(225, 236, 240))

    # -----------------------------------------------------------------------
    # 3) Panneaux temporels synchronisés (GPS + Orientation)
    # -----------------------------------------------------------------------
    # Sélection de la frame du curseur
    cursor_frame_idx = min(len(frame_table) - 1, max(0, int(round(cursor_sec * fps))))
    cursor_row = frame_table[cursor_frame_idx]
    cursor_sec_exact = cursor_row["Time_sec"]
    cursor_x = int(round(plot_x0 + (cursor_sec_exact / duration) * plot_w))

    gt = [r[0] for r in gps_rows]
    glat = [r[1] for r in gps_rows]
    glon = [r[2] for r in gps_rows]
    if ori_rows:
        ot = [r[0] for r in ori_rows]
        oaz = [r[1] for r in ori_rows]
        opitch = [r[2] for r in ori_rows]
        oroll360 = [r[3] for r in ori_rows]
    else:
        ot = gt
        oaz = [0.0] * len(gt)
        opitch = [0.0] * len(gt)
        oroll360 = [0.0] * len(gt)

    lat_span = max(glat) - min(glat)
    lat_pad = lat_span * 0.18 if lat_span > 0 else 0.0001
    lat_lim = (min(glat) - lat_pad, max(glat) + lat_pad)
    lat_ticks = nice_ticks(min(glat), max(glat), target_n=5)
    lon_span = max(glon) - min(glon)
    lon_pad = lon_span * 0.18 if lon_span > 0 else 0.0001
    lon_lim = (min(glon) - lon_pad, max(glon) + lon_pad)
    lon_ticks = nice_ticks(min(glon), max(glon), target_n=5)

    panels = [
        {
            "name": "Latitude",
            "group": "GPS RTK",
            "source": f"{gps_source} (RTK Fix)",
            "ylabel": "Latitude (°)",
            "xs": gt,
            "ys": glat,
            "color": (225, 45, 40),
            "ylim": lat_lim,
            "yticks": lat_ticks,
            "yfmt": "{:.5f}",
            "cursor_val": cursor_row["Latitude"],
            "callout_fmt": "{:.5f}°",
            "break_jump": None,
            "tag_pos": "top-left",
            "accent_strip": (132, 146, 152),
        },
        {
            "name": "Longitude",
            "group": "GPS RTK",
            "source": None,
            "ylabel": "Longitude (°)",
            "xs": gt,
            "ys": glon,
            "color": (225, 45, 40),
            "ylim": lon_lim,
            "yticks": lon_ticks,
            "yfmt": "{:.5f}",
            "cursor_val": cursor_row["Longitude"],
            "callout_fmt": "{:.5f}°",
            "break_jump": None,
            "tag_pos": "bottom-left",
            "callout_pos": "auto",
            "accent_strip": (132, 146, 152),
        },
        {
            "name": "Azimuth",
            "group": "Orientation",
            "source": f"{orientation_source} (Capteurs)",
            "ylabel": "Azimuth (°)",
            "xs": ot,
            "ys": oaz,
            "color": (21, 101, 192),
            "ylim": (-15.0, 375.0),
            "yticks": [0.0, 90.0, 180.0, 270.0, 360.0],
            "yfmt": "{:.0f}°",
            "cursor_val": cursor_row["Azimuth"],
            "callout_fmt": "{:.2f}°",
            "break_jump": 180.0,
            "tag_pos": "bottom-left",
            "callout_pos": "top",
            "accent_strip": (116, 138, 156),
        },
        {
            "name": "Pitch",
            "group": "Orientation",
            "source": None,
            "ylabel": "Pitch (°)",
            "xs": ot,
            "ys": opitch,
            "color": (0, 121, 107),
            "ylim": (-92.0, -62.0),
            "yticks": [-90.0, -82.5, -75.0, -67.5],
            "yfmt": "{:.1f}°",
            "cursor_val": cursor_row["Pitch"],
            "callout_fmt": "{:.2f}°",
            "break_jump": None,
            "tag_pos": "bottom-left",
            "callout_pos": "top",
            "accent_strip": (116, 138, 156),
        },
        {
            "name": "Roll",
            "group": "Orientation",
            "source": None,
            "ylabel": "Roll (0–360°)",
            "xs": ot,
            "ys": oroll360,
            "color": (123, 31, 162),
            "ylim": (92.0, 248.0),
            "yticks": [120.0, 150.0, 180.0, 210.0, 240.0],
            "yfmt": "{:.0f}°",
            "cursor_val": cursor_row["Roll_360"],
            "callout_fmt": "{:.2f}°",
            "break_jump": 180.0,
            "tag_pos": "top-left",
            "callout_pos": "top",
            "accent_strip": (116, 138, 156),
        },
    ]

    plots_top = strip_y1 + 6 * S
    panel_h = 212 * S
    panel_gap = 8 * S
    group_extra_gap = 12 * S  # Séparation subtile entre GPS et Orientation

    time_ticks = [0, 20, 40, 60, 80, 100, 120]

    def t_to_x(t_val: float) -> float:
        return plot_x0 + (t_val / duration) * plot_w

    cur_y = plots_top
    panel_boxes = []

    for p_idx, p in enumerate(panels):
        if p_idx == 2:
            # Fine barre de transition entre bloc GPS et bloc Orientation
            cur_y += group_extra_gap
        py0 = cur_y
        py1 = cur_y + panel_h
        panel_boxes.append((py0, py1))

        # Fond gris-ardoise axe Y à gauche
        draw.rectangle([content_x0, py0, plot_x0, py1], fill=p["accent_strip"])
        draw.rectangle([content_x0, py0, plot_x0, py1], outline=(70, 82, 88), width=2 * S)

        # Fond crème chaud de la zone de courbe (comme la référence)
        draw.rectangle([plot_x0, py0, plot_x1, py1], fill=(255, 253, 240))
        draw.rectangle([plot_x0, py0, plot_x1, py1], outline=(55, 65, 70), width=2 * S)

        ymin, ymax = p["ylim"]

        def v_to_y(val: float) -> float:
            frac = (val - ymin) / (ymax - ymin)
            return py1 - frac * (py1 - py0)

        # Grille verticale (temps)
        for tt in time_ticks:
            gx = t_to_x(tt)
            if plot_x0 + 4 * S < gx < plot_x1 - 4 * S:
                draw_dotted_line(draw, (gx, py0 + 2 * S), (gx, py1 - 2 * S), fill=(185, 182, 170), width=1 * S, dot=3 * S, gap=6 * S)
            # Petit tick en bas
            draw.line([(gx, py1 - 6 * S), (gx, py1)], fill=(60, 65, 70), width=2 * S)
            # Label temps en bas de chaque panneau (style référence)
            if tt > 0:
                tlbl = format_mmss(tt)
                bb = draw.textbbox((0, 0), tlbl, font=f_tick)
                tw_t = bb[2] - bb[0]
                th_t = bb[3] - bb[1]
                draw.text((gx - tw_t / 2, py1 - th_t - 6 * S), tlbl, font=f_tick, fill=(65, 70, 75))

        # Grille horizontale & ticks Y
        for yt in p["yticks"]:
            gy = v_to_y(yt)
            if py0 + 4 * S < gy < py1 - 4 * S:
                draw_dotted_line(draw, (plot_x0 + 2 * S, gy), (plot_x1 - 2 * S, gy), fill=(185, 182, 170), width=1 * S, dot=3 * S, gap=6 * S)
            draw.line([(plot_x0 - 6 * S, gy), (plot_x0, gy)], fill=(30, 35, 38), width=2 * S)
            ylbl = p["yfmt"].format(yt)
            bb = draw.textbbox((0, 0), ylbl, font=f_tick_bold)
            yw = bb[2] - bb[0]
            yh = bb[3] - bb[1]
            draw.text((plot_x0 - yw - 10 * S, gy - yh / 2 - 1 * S), ylbl, font=f_tick_bold, fill=(22, 26, 28))

        # Titre vertical de l'axe Y à l'extrême gauche de la bande grise
        y_title_txt = p["ylabel"]
        yb = draw.textbbox((0, 0), y_title_txt, font=f_y_title)
        ytw, yth = yb[2] - yb[0], yb[3] - yb[1]
        y_img = Image.new("RGBA", (ytw + 8 * S, yth + 8 * S), (0, 0, 0, 0))
        yd = ImageDraw.Draw(y_img)
        yd.text((4 * S, 4 * S), y_title_txt, font=f_y_title, fill=(245, 248, 250, 255))
        y_rot = y_img.rotate(90, expand=True)
        img.paste(y_rot, (content_x0 + 5 * S, py0 + (panel_h - y_rot.height) // 2), y_rot)

        # Courbe de données (en cassant les sauts de modulo si break_jump défini)
        xs = p["xs"]
        ys = p["ys"]
        br = p["break_jump"]
        seg = []
        for k in range(len(xs)):
            if k > 0 and br is not None and abs(ys[k] - ys[k - 1]) > br:
                if len(seg) >= 2:
                    draw.line(seg, fill=p["color"], width=2 * S, joint="curve")
                seg = []
            px = t_to_x(xs[k])
            py_pt = max(py0 + 2 * S, min(py1 - 2 * S, v_to_y(ys[k])))
            seg.append((px, py_pt))
        if len(seg) >= 2:
            draw.line(seg, fill=p["color"], width=2 * S, joint="curve")

        # Ligne verticale de synchronisation + point rouge + encart valeur
        draw.line([(cursor_x, py0), (cursor_x, py1)], fill=(95, 118, 134), width=2 * S)
        cy = max(py0 + 8 * S, min(py1 - 8 * S, v_to_y(p["cursor_val"])))
        r_dot = 6 * S
        draw.ellipse(
            [cursor_x - r_dot, cy - r_dot, cursor_x + r_dot, cy + r_dot],
            fill=(220, 25, 25),
            outline=(45, 15, 15),
            width=2 * S,
        )

        # Encart blanc de valeur sur le curseur (style "Frame 249 : 62.00 s | 48.08448°")
        callout_txt = f"image-{cursor_row['frame_idx']}.png ({format_mmss(cursor_sec_exact)}) : {p['callout_fmt'].format(p['cursor_val'])}"
        cb = draw.textbbox((0, 0), callout_txt, font=f_callout)
        cw = cb[2] - cb[0] + 18 * S
        ch = cb[3] - cb[1] + 10 * S
        cx0 = cursor_x + 10 * S
        if cx0 + cw > plot_x1 - 8 * S:
            cx0 = cursor_x - cw - 10 * S
        cpos = p.get("callout_pos", "auto")
        if cpos == "top":
            cy0 = py0 + 10 * S
        elif cpos == "bottom":
            cy0 = py1 - ch - 26 * S
        else:
            cy0 = py1 - ch - 26 * S
            if cy > cy0 - 12 * S:
                cy0 = py0 + 10 * S
        draw.rectangle([cx0, cy0, cx0 + cw, cy0 + ch], fill=(255, 255, 255), outline=(90, 102, 110), width=2 * S)
        draw.text((cx0 + 9 * S, cy0 + 4 * S), callout_txt, font=f_callout, fill=(25, 30, 35))

        # Boîte blanche de titre de la variable (exactement comme "Latitude" / "Longitude" dans la référence)
        box_w = 178 * S
        box_h = 44 * S
        bx0 = plot_x0 + 12 * S
        if p["tag_pos"] == "top-left":
            by0 = py0 + 10 * S
        else:
            by0 = py1 - box_h - 24 * S
        draw.rectangle([bx0, by0, bx0 + box_w, by0 + box_h], fill=(255, 255, 255), outline=(45, 55, 60), width=2 * S)
        # Pastille de couleur à gauche dans la boîte titre
        draw.rectangle([bx0 + 6 * S, by0 + 8 * S, bx0 + 14 * S, by0 + box_h - 8 * S], fill=p["color"])
        tb_p = draw.textbbox((0, 0), p["name"], font=f_box_title)
        tw_p = tb_p[2] - tb_p[0]
        th_p = tb_p[3] - tb_p[1]
        draw.text(
            (bx0 + 24 * S + (box_w - 28 * S - tw_p) // 2, by0 + (box_h - th_p) // 2 - 2 * S),
            p["name"],
            font=f_box_title,
            fill=(20, 24, 28),
        )

        # Étiquette discrète de source en haut à droite (une fois par bloc : GPS / Orientation)
        if p["source"]:
            src_txt = f"{p['group']}  •  {p['source']}"
            sb = draw.textbbox((0, 0), src_txt, font=f_source_tag)
            sw = sb[2] - sb[0] + 16 * S
            sh = sb[3] - sb[1] + 8 * S
            sx0 = plot_x1 - sw - 10 * S
            sy0 = py0 + 8 * S
            draw.rectangle([sx0, sy0, sx0 + sw, sy0 + sh], fill=(246, 248, 250), outline=(170, 180, 188), width=1 * S)
            draw.text((sx0 + 8 * S, sy0 + 3 * S), src_txt, font=f_source_tag, fill=(55, 68, 78))

        cur_y = py1 + panel_gap

    # Prolonge la ligne de curseur entre le filmstrip et le haut du 1er panneau + entre les panneaux
    draw.line([(cursor_x, strip_y1), (cursor_x, plots_top)], fill=(220, 35, 35), width=3 * S)
    for idx_b in range(len(panel_boxes) - 1):
        draw.line([(cursor_x, panel_boxes[idx_b][1]), (cursor_x, panel_boxes[idx_b + 1][0])], fill=(95, 118, 134), width=2 * S)

    # -----------------------------------------------------------------------
    # 4) Tableau synchronisé en bas (style identique à la référence)
    # -----------------------------------------------------------------------
    tbl_top = cur_y + 18 * S
    tbl_x0 = content_x0
    tbl_x1 = plot_x1
    tbl_w = tbl_x1 - tbl_x0

    cols = [
        ("Images", 0.145),
        ("Temps (s)", 0.095),
        ("Latitude (°)", 0.135),
        ("Longitude (°)", 0.135),
        ("Altitude_corrigee (m)", 0.160),
        ("Azimuth (°)", 0.115),
        ("Pitch (°)", 0.105),
        ("Roll (°)", 0.110),
    ]
    col_xs = [tbl_x0]
    acc = tbl_x0
    for _, frac in cols:
        acc += int(round(frac * tbl_w))
        col_xs.append(acc)
    col_xs[-1] = tbl_x1

    # Lignes à afficher : 6 premières frames + séparateur "..." + frame du curseur
    display_rows = []
    for i in range(6):
        display_rows.append(("data", frame_table[i], False))
    display_rows.append(("ellipsis", None, False))
    display_rows.append(("data", cursor_row, True))

    hdr_h = 46 * S
    row_h = 40 * S
    ell_h = 28 * S

    # En-tête du tableau
    draw.rectangle([tbl_x0, tbl_top, tbl_x1, tbl_top + hdr_h], fill=(238, 242, 245))
    draw.line([(tbl_x0, tbl_top), (tbl_x1, tbl_top)], fill=(45, 55, 60), width=2 * S)
    draw.line([(tbl_x0, tbl_top + hdr_h), (tbl_x1, tbl_top + hdr_h)], fill=(65, 75, 82), width=2 * S)

    for ci, (cname, _) in enumerate(cols):
        cx0, cx1 = col_xs[ci], col_xs[ci + 1]
        bb = draw.textbbox((0, 0), cname, font=f_tbl_hdr)
        th_c = bb[3] - bb[1]
        draw.text((cx0 + 12 * S, tbl_top + (hdr_h - th_c) // 2 - 2 * S), cname, font=f_tbl_hdr, fill=(18, 24, 28))

    ry = tbl_top + hdr_h
    for kind, row, is_highlight in display_rows:
        h_cur = ell_h if kind == "ellipsis" else row_h
        if is_highlight:
            bg = (254, 238, 236)
        elif kind == "ellipsis":
            bg = (250, 251, 252)
        else:
            bg = (255, 255, 255)

        draw.rectangle([tbl_x0, ry, tbl_x1, ry + h_cur], fill=bg)
        draw.line([(tbl_x0, ry + h_cur), (tbl_x1, ry + h_cur)], fill=(205, 212, 218), width=1 * S)

        if kind == "ellipsis":
            for ci in range(len(cols)):
                cx0 = col_xs[ci]
                draw.text((cx0 + 16 * S, ry + 1 * S), "...", font=f_tbl_bold, fill=(120, 130, 138))
        else:
            vals = [
                row["Images"],
                f"{row['Time_sec']:.2f}",
                f"{row['Latitude']:.7f}",
                f"{row['Longitude']:.7f}",
                f"{row['Altitude_corrigee']:.3f}",
                f"{row['Azimuth']:.4f}",
                f"{row['Pitch']:.4f}",
                f"{row['Roll_360']:.4f}",
            ]
            fnt_use = f_tbl_bold if is_highlight else f_tbl_cell
            txt_col = (165, 25, 22) if is_highlight else (28, 32, 36)
            for ci, val_str in enumerate(vals):
                cx0 = col_xs[ci]
                bb = draw.textbbox((0, 0), val_str, font=fnt_use)
                th_v = bb[3] - bb[1]
                draw.text((cx0 + 12 * S, ry + (h_cur - th_v) // 2 - 2 * S), val_str, font=fnt_use, fill=txt_col)

        ry += h_cur

    # Bordures verticales et contour extérieur du tableau
    tbl_bot = ry
    for x_col in col_xs:
        draw.line([(x_col, tbl_top), (x_col, tbl_bot)], fill=(195, 202, 208), width=1 * S)
    draw.rectangle([tbl_x0, tbl_top, tbl_x1, tbl_bot], outline=(75, 85, 92), width=2 * S)

    # Note de bas de figure
    note = (
        f"Synchronisation par interpolation temporelle ({fps} fps, décalage GMT +01:00)  •  "
        f"Curseur rouge : {cursor_row['Images']} à t = {cursor_sec_exact:.2f} s ({format_mmss(cursor_sec_exact)})  •  "
        f"Roll représenté en convention continue [0°–360°] (Roll signé équivalent = {cursor_row['Roll']:+.2f}°)"
    )
    draw.text((tbl_x0 + 4 * S, tbl_bot + 10 * S), note, font=f_footer, fill=(85, 95, 102))

    # Downsample 2x -> 1x avec filtre LANCZOS pour un antialiasing parfait
    final_img = img.resize((W_out, H_out), Image.LANCZOS)
    os.makedirs(os.path.dirname(os.path.abspath(output_png)), exist_ok=True)
    final_img.save(output_png, format="PNG", dpi=(300, 300))
    print(f"Figure enregistrée : {output_png} ({W_out}x{H_out} px)")


def render_report_figure(
    video_name: str,
    duration: float,
    fps: int,
    start_loc: datetime,
    end_loc: datetime,
    gps_rows: list,
    ori_rows: list,
    frame_table: list,
    thumbs: list,
    cursor_sec: float,
    output_png: str,
    campaign_label: str = "Campagne",
    gps_source: str = "GPS RTK",
    orientation_source: str = "Orientation",
):
    """Rend une figure optimisée pour insertion dans un rapport A4 (Word/LaTeX, 300 DPI, typographie lisible)."""
    S = 2
    W_out, H_out = 2400, 1920
    W, H = W_out * S, H_out * S

    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Polices dimensionnées pour rester parfaitement lisibles sur page A4 (16 cm de large)
    f_banner = load_font("segoeuib.ttf", 44 * S)
    f_strip_left = load_font("segoeuib.ttf", 24 * S)
    f_strip_sub = load_font("segoeui.ttf", 20 * S)
    f_strip_hdr = load_font("segoeuib.ttf", 22 * S)
    f_box_title = load_font("segoeuib.ttf", 28 * S)
    f_group_tag = load_font("segoeuib.ttf", 21 * S)
    f_y_title = load_font("segoeuib.ttf", 21 * S)
    f_tick = load_font("segoeuib.ttf", 22 * S)
    f_time_tick = load_font("segoeuib.ttf", 23 * S)
    f_time_lbl = load_font("segoeuib.ttf", 22 * S)
    f_callout = load_font("segoeuib.ttf", 23 * S)
    f_tbl_hdr = load_font("segoeuib.ttf", 24 * S)
    f_tbl_cell = load_font("segoeui.ttf", 24 * S)
    f_tbl_bold = load_font("segoeuib.ttf", 24 * S)

    margin = 24 * S

    # 1) Bandeau vertical gauche ("SYNCHRONISATION DES DONNÉES")
    banner_x0 = margin
    banner_x1 = margin + 88 * S
    banner_y0 = margin
    banner_y1 = H - margin

    draw.rectangle([banner_x0, banner_y0, banner_x1, banner_y1], fill=(230, 240, 224))
    draw_dashed_rect(
        draw,
        [banner_x0, banner_y0, banner_x1, banner_y1],
        outline=(108, 132, 92),
        width=3 * S,
        dash=12 * S,
        gap=8 * S,
    )

    banner_text = "SYNCHRONISATION DES DONNÉES"
    tb = draw.textbbox((0, 0), banner_text, font=f_banner)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    txt_img = Image.new("RGBA", (tw + 24 * S, th + 24 * S), (0, 0, 0, 0))
    td = ImageDraw.Draw(txt_img)
    td.text((12 * S, 12 * S), banner_text, font=f_banner, fill=(22, 34, 20, 255))
    rot_txt = txt_img.rotate(90, expand=True)
    bx = banner_x0 + (banner_x1 - banner_x0 - rot_txt.width) // 2
    by = banner_y0 + (banner_y1 - banner_y0 - rot_txt.height) // 2
    img.paste(rot_txt, (bx, by), rot_txt)

    # Géométrie zone droite
    content_x0 = banner_x1 + 22 * S
    content_x1 = W - margin
    yaxis_w = 186 * S
    plot_x0 = content_x0 + yaxis_w
    plot_x1 = content_x1
    plot_w = plot_x1 - plot_x0

    # Frame curseur
    cursor_frame_idx = min(len(frame_table) - 1, max(0, int(round(cursor_sec * fps))))
    cursor_row = frame_table[cursor_frame_idx]
    cursor_sec_exact = cursor_row["Time_sec"]
    cursor_x = int(round(plot_x0 + (cursor_sec_exact / duration) * plot_w))

    # 2) Filmstrip vidéo en haut (16 vignettes plus grandes et nettes)
    strip_y0 = margin
    strip_h = 224 * S
    strip_y1 = strip_y0 + strip_h

    draw.rectangle([plot_x0, strip_y0, plot_x1, strip_y1], fill=(24, 38, 44))
    draw.rectangle([content_x0, strip_y0, plot_x0, strip_y1], fill=(38, 54, 64))
    draw.rectangle([content_x0, strip_y0, plot_x1, strip_y1], outline=(38, 50, 56), width=2 * S)

    for txt_l, dy_l, fnt_l, col_l in [
        ("FRAMES", -32 * S, f_strip_left, (244, 248, 250)),
        ("VIDÉO", 0 * S, f_strip_left, (244, 248, 250)),
        (f"({fps} fps)", 34 * S, f_strip_sub, (186, 206, 216)),
    ]:
        bb = draw.textbbox((0, 0), txt_l, font=fnt_l)
        lw, lh = bb[2] - bb[0], bb[3] - bb[1]
        draw.text(
            (content_x0 + (yaxis_w - lw) // 2, strip_y0 + strip_h // 2 + dy_l - lh // 2),
            txt_l,
            font=fnt_l,
            fill=col_l,
        )

    pad_top = 38 * S
    pad_bot = 10 * S
    thumb_h = strip_h - pad_top - pad_bot
    n_thumbs = len(thumbs)
    cell_w = plot_w / n_thumbs
    cursor_thumb_idx = min(n_thumbs - 1, int((cursor_sec_exact / duration) * n_thumbs))

    for i, th_img in enumerate(thumbs):
        tx0 = int(round(plot_x0 + i * cell_w)) + 3 * S
        tx1 = int(round(plot_x0 + (i + 1) * cell_w)) - 3 * S
        tw_box = max(4, tx1 - tx0)
        src_w, src_h = th_img.size
        target_ratio = tw_box / thumb_h
        src_ratio = src_w / src_h
        if src_ratio > target_ratio:
            new_w = int(src_h * target_ratio)
            left = (src_w - new_w) // 2
            cropped = th_img.crop((left, 0, left + new_w, src_h))
        else:
            new_h = int(src_w / target_ratio)
            top = max(0, int((src_h - new_h) * 0.35))
            cropped = th_img.crop((0, top, src_w, min(src_h, top + new_h)))
        resized = cropped.resize((tw_box, thumb_h), Image.LANCZOS)
        img.paste(resized, (tx0, strip_y0 + pad_top))

        if i == cursor_thumb_idx:
            draw.rectangle(
                [tx0 - 3 * S, strip_y0 + pad_top - 3 * S, tx1 + 3 * S, strip_y0 + pad_top + thumb_h + 3 * S],
                outline=(235, 45, 40),
                width=4 * S,
            )
        else:
            draw.rectangle(
                [tx0, strip_y0 + pad_top, tx1, strip_y0 + pad_top + thumb_h],
                outline=(62, 80, 88),
                width=1 * S,
            )

    strip_title = (
        f"Vidéo {video_name} ({campaign_label})  •  "
        f"{start_loc.strftime('%d/%m/%Y  %H:%M:%S')} → {end_loc.strftime('%H:%M:%S')}  •  "
        f"{len(frame_table)} images à {fps} fps ({duration:.0f} s)"
    )
    draw.text((plot_x0 + 12 * S, strip_y0 + 7 * S), strip_title, font=f_strip_hdr, fill=(235, 243, 247))

    # 3) 5 Panneaux temporels synchronisés (GPS RTK + Orientation)
    gt = [r[0] for r in gps_rows]
    glat = [r[1] for r in gps_rows]
    glon = [r[2] for r in gps_rows]
    if ori_rows:
        ot = [r[0] for r in ori_rows]
        oaz = [r[1] for r in ori_rows]
        opitch = [r[2] for r in ori_rows]
        oroll360 = [r[3] for r in ori_rows]
    else:
        ot = gt
        oaz = [0.0] * len(gt)
        opitch = [0.0] * len(gt)
        oroll360 = [0.0] * len(gt)

    def auto_range_ticks(vals, n_ticks=3, pad_frac=0.14):
        lo, hi = min(vals), max(vals)
        span = hi - lo if hi > lo else 1.0
        yl0, yl1 = lo - span * pad_frac, hi + span * pad_frac
        tks = nice_ticks(lo, hi, target_n=n_ticks)
        if len(tks) > 4:
            # Garder 3 à 4 ticks bien espacés
            step_i = max(1, len(tks) // 3)
            tks = tks[::step_i]
        if len(tks) < 2:
            tks = [lo, (lo + hi) / 2.0, hi]
        return (yl0, yl1), tks

    lat_lim, lat_ticks = auto_range_ticks(glat, n_ticks=3, pad_frac=0.18)
    lon_lim, lon_ticks = auto_range_ticks(glon, n_ticks=3, pad_frac=0.18)
    pit_lim, pit_ticks = auto_range_ticks(opitch, n_ticks=3, pad_frac=0.15)
    rol_lim, rol_ticks = auto_range_ticks(oroll360, n_ticks=3, pad_frac=0.16)

    # Choisit automatiquement le côté du label pour éviter tout chevauchement avec le début de la courbe
    def pick_tag_pos(vals, lim):
        v0 = vals[0]
        mid = 0.5 * (lim[0] + lim[1])
        return "bottom-left" if v0 > mid else "top-left"

    def pick_callout_pos(cval, lim):
        mid = 0.5 * (lim[0] + lim[1])
        return "bottom" if cval > mid else "top"

    panels = [
        {
            "name": "Latitude",
            "group_badge": "GPS RTK (GNSS)",
            "ylabel": "Latitude (°)",
            "xs": gt,
            "ys": glat,
            "color": (215, 38, 34),
            "ylim": lat_lim,
            "yticks": lat_ticks,
            "yfmt": "{:.5f}",
            "cursor_val": cursor_row["Latitude"],
            "callout_fmt": "{:.5f}°",
            "break_jump": None,
            "tag_pos": pick_tag_pos(glat, lat_lim),
            "callout_pos": pick_callout_pos(cursor_row["Latitude"], lat_lim),
            "accent_strip": (132, 146, 152),
        },
        {
            "name": "Longitude",
            "group_badge": None,
            "ylabel": "Longitude (°)",
            "xs": gt,
            "ys": glon,
            "color": (215, 38, 34),
            "ylim": lon_lim,
            "yticks": lon_ticks,
            "yfmt": "{:.5f}",
            "cursor_val": cursor_row["Longitude"],
            "callout_fmt": "{:.5f}°",
            "break_jump": None,
            "tag_pos": pick_tag_pos(glon, lon_lim),
            "callout_pos": pick_callout_pos(cursor_row["Longitude"], lon_lim),
            "accent_strip": (132, 146, 152),
        },
        {
            "name": "Azimuth",
            "group_badge": f"Orientation ({orientation_source})",
            "ylabel": "Azimuth (°)",
            "xs": ot,
            "ys": oaz,
            "color": (21, 101, 192),
            "ylim": (-18.0, 378.0),
            "yticks": [0.0, 180.0, 360.0],
            "yfmt": "{:.0f}°",
            "cursor_val": cursor_row["Azimuth"],
            "callout_fmt": "{:.1f}°",
            "break_jump": 180.0,
            "tag_pos": pick_tag_pos(oaz, (-18.0, 378.0)),
            "callout_pos": pick_callout_pos(cursor_row["Azimuth"], (-18.0, 378.0)),
            "accent_strip": (116, 138, 156),
        },
        {
            "name": "Pitch",
            "group_badge": None,
            "ylabel": "Pitch (°)",
            "xs": ot,
            "ys": opitch,
            "color": (0, 121, 107),
            "ylim": pit_lim,
            "yticks": pit_ticks,
            "yfmt": "{:.0f}°",
            "cursor_val": cursor_row["Pitch"],
            "callout_fmt": "{:.1f}°",
            "break_jump": None,
            "tag_pos": pick_tag_pos(opitch, pit_lim),
            "callout_pos": pick_callout_pos(cursor_row["Pitch"], pit_lim),
            "accent_strip": (116, 138, 156),
        },
        {
            "name": "Roll",
            "group_badge": None,
            "ylabel": "Roll (0–360°)",
            "xs": ot,
            "ys": oroll360,
            "color": (123, 31, 162),
            "ylim": rol_lim,
            "yticks": rol_ticks,
            "yfmt": "{:.0f}°",
            "cursor_val": cursor_row["Roll_360"],
            "callout_fmt": "{:.1f}°",
            "break_jump": 180.0,
            "tag_pos": pick_tag_pos(oroll360, rol_lim),
            "callout_pos": pick_callout_pos(cursor_row["Roll_360"], rol_lim),
            "accent_strip": (116, 138, 156),
        },
    ]

    plots_top = strip_y1 + 10 * S
    panel_h = 204 * S
    panel_gap = 8 * S
    group_extra_gap = 14 * S
    t_step = 20 if duration <= 140 else (30 if duration <= 220 else 60)
    time_ticks = list(range(0, int(duration) + 1, t_step))

    def t_to_x(t_val: float) -> float:
        return plot_x0 + (t_val / duration) * plot_w

    cur_y = plots_top
    panel_boxes = []

    for p_idx, p in enumerate(panels):
        if p_idx == 2:
            cur_y += group_extra_gap
        py0 = cur_y
        py1 = cur_y + panel_h
        panel_boxes.append((py0, py1))

        # Bande grise axe Y à gauche
        draw.rectangle([content_x0, py0, plot_x0, py1], fill=p["accent_strip"])
        draw.rectangle([content_x0, py0, plot_x0, py1], outline=(62, 74, 80), width=2 * S)

        # Zone courbe fond crème chaud
        draw.rectangle([plot_x0, py0, plot_x1, py1], fill=(255, 253, 242))
        draw.rectangle([plot_x0, py0, plot_x1, py1], outline=(50, 60, 66), width=2 * S)

        ymin, ymax = p["ylim"]

        def v_to_y(val: float) -> float:
            return py1 - ((val - ymin) / (ymax - ymin)) * (py1 - py0)

        # Grille verticale
        for tt in time_ticks:
            gx = t_to_x(tt)
            if plot_x0 + 6 * S < gx < plot_x1 - 6 * S:
                draw_dotted_line(draw, (gx, py0 + 2 * S), (gx, py1 - 2 * S), fill=(190, 186, 174), width=2 * S, dot=4 * S, gap=7 * S)
            draw.line([(gx, py1 - 7 * S), (gx, py1)], fill=(55, 62, 68), width=2 * S)

        # Grille horizontale + graduations Y
        for yt in p["yticks"]:
            gy = v_to_y(yt)
            if py0 + 6 * S < gy < py1 - 6 * S:
                draw_dotted_line(draw, (plot_x0 + 2 * S, gy), (plot_x1 - 2 * S, gy), fill=(190, 186, 174), width=2 * S, dot=4 * S, gap=7 * S)
            draw.line([(plot_x0 - 7 * S, gy), (plot_x0, gy)], fill=(25, 30, 34), width=2 * S)
            ylbl = p["yfmt"].format(yt)
            bb = draw.textbbox((0, 0), ylbl, font=f_tick)
            yw, yh = bb[2] - bb[0], bb[3] - bb[1]
            draw.text((plot_x0 - yw - 12 * S, gy - yh / 2 - 2 * S), ylbl, font=f_tick, fill=(20, 24, 28))

        # Titre vertical Y à gauche de la bande grise
        y_title_txt = p["ylabel"]
        yb = draw.textbbox((0, 0), y_title_txt, font=f_y_title)
        ytw, yth = yb[2] - yb[0], yb[3] - yb[1]
        y_img = Image.new("RGBA", (ytw + 10 * S, yth + 10 * S), (0, 0, 0, 0))
        yd = ImageDraw.Draw(y_img)
        yd.text((5 * S, 5 * S), y_title_txt, font=f_y_title, fill=(246, 249, 250, 255))
        y_rot = y_img.rotate(90, expand=True)
        img.paste(y_rot, (content_x0 + 8 * S, py0 + (panel_h - y_rot.height) // 2), y_rot)

        # Courbe épaisse bien lisible à l'impression A4
        xs = p["xs"]
        ys = p["ys"]
        br = p["break_jump"]
        seg = []
        for k in range(len(xs)):
            if k > 0 and br is not None and abs(ys[k] - ys[k - 1]) > br:
                if len(seg) >= 2:
                    draw.line(seg, fill=p["color"], width=3 * S, joint="curve")
                seg = []
            px = t_to_x(xs[k])
            py_pt = max(py0 + 3 * S, min(py1 - 3 * S, v_to_y(ys[k])))
            seg.append((px, py_pt))
        if len(seg) >= 2:
            draw.line(seg, fill=p["color"], width=3 * S, joint="curve")

        # Curseur vertical + point rouge + encart concis
        draw.line([(cursor_x, py0), (cursor_x, py1)], fill=(88, 110, 126), width=3 * S)
        cy = max(py0 + 10 * S, min(py1 - 10 * S, v_to_y(p["cursor_val"])))
        r_dot = 7 * S
        draw.ellipse(
            [cursor_x - r_dot, cy - r_dot, cursor_x + r_dot, cy + r_dot],
            fill=(220, 25, 25),
            outline=(40, 12, 12),
            width=2 * S,
        )

        # Encart valeur lisible
        mm = int(cursor_sec_exact // 60)
        ss = int(round(cursor_sec_exact - mm * 60))
        callout_txt = f"{cursor_row['Images']} ({mm}:{ss:02d}) : {p['callout_fmt'].format(p['cursor_val'])}"
        cb = draw.textbbox((0, 0), callout_txt, font=f_callout)
        cw = cb[2] - cb[0] + 24 * S
        ch = cb[3] - cb[1] + 14 * S
        cx0 = cursor_x + 14 * S
        if cx0 + cw > plot_x1 - 10 * S:
            cx0 = cursor_x - cw - 14 * S
        cy0 = (py0 + 12 * S) if p["callout_pos"] == "top" else (py1 - ch - 12 * S)
        draw.rectangle([cx0, cy0, cx0 + cw, cy0 + ch], fill=(255, 255, 255), outline=(85, 98, 108), width=2 * S)
        draw.text((cx0 + 12 * S, cy0 + 5 * S), callout_txt, font=f_callout, fill=(22, 28, 34))

        # Boîte titre variable (style référence)
        box_w = 216 * S
        box_h = 52 * S
        bx0 = plot_x0 + 14 * S
        by0 = (py0 + 12 * S) if p["tag_pos"] == "top-left" else (py1 - box_h - 12 * S)
        draw.rectangle([bx0, by0, bx0 + box_w, by0 + box_h], fill=(255, 255, 255), outline=(45, 55, 62), width=2 * S)
        draw.rectangle([bx0 + 7 * S, by0 + 9 * S, bx0 + 17 * S, by0 + box_h - 9 * S], fill=p["color"])
        tb_p = draw.textbbox((0, 0), p["name"], font=f_box_title)
        tw_p, th_p = tb_p[2] - tb_p[0], tb_p[3] - tb_p[1]
        draw.text(
            (bx0 + 26 * S + (box_w - 32 * S - tw_p) // 2, by0 + (box_h - th_p) // 2 - 3 * S),
            p["name"],
            font=f_box_title,
            fill=(18, 22, 26),
        )

        # Badge de bloc sobre en haut à droite (GPS RTK / Orientation)
        if p["group_badge"]:
            gb_txt = p["group_badge"]
            gb = draw.textbbox((0, 0), gb_txt, font=f_group_tag)
            gw = gb[2] - gb[0] + 24 * S
            gh = gb[3] - gb[1] + 12 * S
            gx0 = plot_x1 - gw - 12 * S
            gy0 = py0 + 10 * S
            draw.rectangle([gx0, gy0, gx0 + gw, gy0 + gh], fill=(244, 247, 250), outline=(145, 160, 170), width=2 * S)
            draw.text((gx0 + 12 * S, gy0 + 4 * S), gb_txt, font=f_group_tag, fill=(42, 56, 68))

        cur_y = py1 + panel_gap

    # Prolonge le curseur entre filmstrip et panneaux
    draw.line([(cursor_x, strip_y1), (cursor_x, plots_top)], fill=(220, 35, 35), width=3 * S)
    for idx_b in range(len(panel_boxes) - 1):
        draw.line([(cursor_x, panel_boxes[idx_b][1]), (cursor_x, panel_boxes[idx_b + 1][0])], fill=(88, 110, 126), width=3 * S)

    # Axe temporel partagé, propre et très lisible sous le dernier panneau
    axis_y = panel_boxes[-1][1] + 6 * S
    for tt in time_ticks:
        gx = t_to_x(tt)
        mm = int(tt // 60)
        ss = int(tt % 60)
        tlbl = f"{mm}:{ss:02d}"
        bb = draw.textbbox((0, 0), tlbl, font=f_time_tick)
        tw_t, th_t = bb[2] - bb[0], bb[3] - bb[1]
        tx_lbl = max(plot_x0, min(plot_x1 - tw_t, gx - tw_t / 2))
        draw.text((tx_lbl, axis_y), tlbl, font=f_time_tick, fill=(32, 38, 44))
    # Étiquette "Temps (min:s)" à gauche de la ligne temporelle
    tlbl_axis = "Temps (min:s) →"
    bb_a = draw.textbbox((0, 0), tlbl_axis, font=f_time_lbl)
    draw.text((plot_x0 - (bb_a[2] - bb_a[0]) - 14 * S, axis_y + 1 * S), tlbl_axis, font=f_time_lbl, fill=(52, 62, 70))

    # 4) Tableau synchronisé grand format (lisible en A4)
    tbl_top = axis_y + 48 * S
    tbl_x0 = content_x0
    tbl_x1 = plot_x1
    tbl_w = tbl_x1 - tbl_x0

    cols = [
        ("Images", 0.130),
        ("Temps (s)", 0.095),
        ("Latitude (°)", 0.135),
        ("Longitude (°)", 0.140),
        ("Altitude (m)", 0.120),
        ("Azimuth (°)", 0.125),
        ("Pitch (°)", 0.125),
        ("Roll (°)", 0.130),
    ]
    col_xs = [tbl_x0]
    acc = tbl_x0
    for _, frac in cols:
        acc += int(round(frac * tbl_w))
        col_xs.append(acc)
    col_xs[-1] = tbl_x1

    display_rows = []
    for i in range(5):
        display_rows.append(("data", frame_table[i], False))
    display_rows.append(("ellipsis", None, False))
    display_rows.append(("data", cursor_row, True))

    hdr_h = 56 * S
    row_h = 50 * S
    ell_h = 34 * S

    draw.rectangle([tbl_x0, tbl_top, tbl_x1, tbl_top + hdr_h], fill=(235, 241, 245))
    draw.line([(tbl_x0, tbl_top), (tbl_x1, tbl_top)], fill=(40, 50, 56), width=3 * S)
    draw.line([(tbl_x0, tbl_top + hdr_h), (tbl_x1, tbl_top + hdr_h)], fill=(60, 70, 78), width=2 * S)

    for ci, (cname, _) in enumerate(cols):
        cx0 = col_xs[ci]
        bb = draw.textbbox((0, 0), cname, font=f_tbl_hdr)
        th_c = bb[3] - bb[1]
        draw.text((cx0 + 16 * S, tbl_top + (hdr_h - th_c) // 2 - 3 * S), cname, font=f_tbl_hdr, fill=(16, 22, 28))

    ry = tbl_top + hdr_h
    for kind, row, is_highlight in display_rows:
        h_cur = ell_h if kind == "ellipsis" else row_h
        if is_highlight:
            bg = (254, 236, 234)
        elif kind == "ellipsis":
            bg = (249, 250, 252)
        else:
            bg = (255, 255, 255)

        draw.rectangle([tbl_x0, ry, tbl_x1, ry + h_cur], fill=bg)
        draw.line([(tbl_x0, ry + h_cur), (tbl_x1, ry + h_cur)], fill=(202, 210, 216), width=1 * S)

        if kind == "ellipsis":
            for ci in range(len(cols)):
                cx0 = col_xs[ci]
                draw.text((cx0 + 22 * S, ry + 1 * S), "...", font=f_tbl_bold, fill=(115, 125, 134))
        else:
            vals = [
                row["Images"],
                f"{row['Time_sec']:.2f}",
                f"{row['Latitude']:.6f}",
                f"{row['Longitude']:.6f}",
                f"{row['Altitude_corrigee']:.3f}",
                f"{row['Azimuth']:.3f}",
                f"{row['Pitch']:.3f}",
                f"{row['Roll_360']:.3f}",
            ]
            fnt_use = f_tbl_bold if is_highlight else f_tbl_cell
            txt_col = (165, 22, 20) if is_highlight else (24, 28, 32)
            for ci, val_str in enumerate(vals):
                cx0 = col_xs[ci]
                bb = draw.textbbox((0, 0), val_str, font=fnt_use)
                th_v = bb[3] - bb[1]
                draw.text((cx0 + 16 * S, ry + (h_cur - th_v) // 2 - 3 * S), val_str, font=fnt_use, fill=txt_col)

        ry += h_cur

    tbl_bot = ry
    for x_col in col_xs:
        draw.line([(x_col, tbl_top), (x_col, tbl_bot)], fill=(192, 200, 206), width=1 * S)
    draw.rectangle([tbl_x0, tbl_top, tbl_x1, tbl_bot], outline=(65, 75, 82), width=2 * S)

    # Recadrage propre en bas pour éliminer tout espace blanc inutile
    final_H_hi = min(H, tbl_bot + margin)
    # Redessine le bas du bandeau gauche si ajusté
    if final_H_hi < H:
        img = img.crop((0, 0, W, final_H_hi))
        draw = ImageDraw.Draw(img)
        draw.rectangle([banner_x0, banner_y0, banner_x1, final_H_hi - margin], fill=(230, 240, 224))
        draw_dashed_rect(
            draw,
            [banner_x0, banner_y0, banner_x1, final_H_hi - margin],
            outline=(108, 132, 92),
            width=3 * S,
            dash=12 * S,
            gap=8 * S,
        )
        by_new = banner_y0 + ((final_H_hi - margin) - banner_y0 - rot_txt.height) // 2
        img.paste(rot_txt, (bx, by_new), rot_txt)
        H_out = final_H_hi // S

    final_img = img.resize((W_out, H_out), Image.LANCZOS)
    os.makedirs(os.path.dirname(os.path.abspath(output_png)), exist_ok=True)
    final_img.save(output_png, format="PNG", dpi=(300, 300))
    print(f"Figure rapport enregistrée : {output_png} ({W_out}x{H_out} px, 300 DPI)")


def save_sync_csv(frame_table: list, csv_path: str):
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    fieldnames = [
        "Images", "Time_sec", "Latitude", "Longitude",
        "Altitude_corrigee", "Azimuth", "Pitch", "Roll_360", "Roll",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in frame_table:
            w.writerow({k: row[k] for k in fieldnames})
    print(f"Table synchronisée enregistrée : {csv_path} ({len(frame_table)} lignes)")


def main():
    parser = argparse.ArgumentParser(description="Plot synchronisation frames, GPS RTK et orientation.")
    parser.add_argument("--video", required=True, help="Chemin vers la vidéo")
    parser.add_argument("--project-root", default=".", help="Racine du projet")
    parser.add_argument("--gps", default=None, help="Fichier CSV GPS RTK (détection automatique Redmi/Samsung)")
    parser.add_argument("--orientation", default=None, help="Fichier CSV orientation (détection automatique Redmi/Samsung)")
    parser.add_argument("--time-offset", default="01:00:00.000000", help="Décalage GMT (HH:MM:SS.ffffff)")
    parser.add_argument("--fps", type=int, default=4, help="Fréquence d'extraction des frames (fps)")
    parser.add_argument("--n-thumbs", type=int, default=24, help="Nombre de vignettes dans le filmstrip")
    parser.add_argument("--cursor-sec", type=float, default=62.0, help="Instant mis en évidence par le curseur vertical (s)")
    parser.add_argument("--thumbs-cache", default=None, help="Dossier cache optionnel pour les vignettes")
    parser.add_argument("--style", choices=["detail", "rapport"], default="rapport", help="Mise en page ('rapport' A4 300 DPI ou 'detail')")
    parser.add_argument("--out-png", default=None, help="Chemin de l'image PNG de sortie")
    parser.add_argument("--out-csv", default=None, help="Chemin du CSV synchronisé de sortie")
    args = parser.parse_args()

    project_root = Path(args.project_root).expanduser().resolve()
    video_path = Path(args.video).expanduser()
    if not video_path.is_absolute():
        video_path = project_root / video_path
    if not video_path.exists():
        raise FileNotFoundError(f"Vidéo introuvable : {video_path}")

    stem = video_path.stem
    if stem.lower().startswith("red"):
        phone_label = "Redmi"
        campaign_label = "Campagne Hiver Redmi"
        gps_default = "campagne_hiver_redmi_2025.csv"
        orientation_default = "Orientation_Redmi_2025.csv"
    elif stem.lower().startswith("sam"):
        phone_label = "Samsung"
        campaign_label = "Campagne Hiver Samsung"
        gps_default = "campagne_hiver_samsung_2025.csv"
        orientation_default = "Orientation_Samsung_2025.csv"
    else:
        phone_label = "Smartphone"
        campaign_label = "Campagne personnalisée"
        gps_default = ""
        orientation_default = ""

    gps_path = Path(args.gps).expanduser() if args.gps else (
        project_root / "data/gps_data" / gps_default if gps_default else None
    )
    orientation_path = Path(args.orientation).expanduser() if args.orientation else (
        project_root / "data/gyro_data" / orientation_default if orientation_default else None
    )
    if gps_path and not gps_path.is_absolute():
        gps_path = project_root / gps_path
    if orientation_path and not orientation_path.is_absolute():
        orientation_path = project_root / orientation_path

    out_png = args.out_png or str(project_root / "output" /
                                  f"{stem}_synchronisation_{args.fps}fps_{args.style}.png")
    out_csv = args.out_csv or str(project_root / "output" /
                                  f"{stem}_sync_data_{args.fps}fps.csv")
    if args.out_png and not os.path.isabs(args.out_png):
        out_png = str(project_root / args.out_png)
    if args.out_csv and not os.path.isabs(args.out_csv):
        out_csv = str(project_root / args.out_csv)

    video_name = video_path.name
    duration, start_loc, end_loc = probe_video(str(video_path), args.time_offset)
    print(f"Vidéo : {video_name} | durée = {duration:.3f} s | fenêtre = {start_loc} -> {end_loc}")

    if gps_path is None:
        raise ValueError("Fichier GPS RTK requis avec --gps pour une vidéo personnalisée.")
    gps_rows = load_gps(str(gps_path), start_loc, end_loc)
    ori_rows = load_orientation(
        str(orientation_path) if orientation_path else None,
        start_loc,
        end_loc,
        args.time_offset,
    )
    print(f"Points chargés : {len(gps_rows)} GPS RTK, {len(ori_rows)} orientation (uniques)")

    frame_table = build_frame_table(duration, args.fps, gps_rows, ori_rows)
    thumbs = extract_filmstrip(str(video_path), duration, args.n_thumbs, cache_dir=args.thumbs_cache)

    save_sync_csv(frame_table, out_csv)
    render_fn = render_report_figure if args.style == "rapport" else render_sync_figure
    render_fn(
        video_name=video_name,
        duration=duration,
        fps=args.fps,
        start_loc=start_loc,
        end_loc=end_loc,
        gps_rows=gps_rows,
        ori_rows=ori_rows,
        frame_table=frame_table,
        thumbs=thumbs,
        cursor_sec=args.cursor_sec,
        output_png=out_png,
        campaign_label=campaign_label,
        gps_source=gps_path.name if gps_path else "GPS RTK",
        orientation_source=orientation_path.name if orientation_path else "Non disponible",
    )


if __name__ == "__main__":
    main()
