#!/usr/bin/env python3
"""
Generate a detailed acquisition diagram for any recorded video.

Usage:
    python scripts/plot_acquisition_video.py --video data/videos/Red_FE_08.mp4 --fps 1
    python scripts/plot_acquisition_video.py --video data/videos/Sam_TP_06.mp4 --fps 1
"""

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_ROOT = SCRIPT_DIR.parent


def load_font(name: str, size: int):
    for directory in (r"C:\Windows\Fonts", "/usr/share/fonts/truetype/dejavu",
                      "/usr/share/fonts/truetype/liberation"):
        path = os.path.join(directory, name)
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def dotted_line(draw, p0, p1, fill, width=2, dot=4, gap=7):
    x0, y0 = p0
    x1, y1 = p1
    distance = math.hypot(x1 - x0, y1 - y0)
    if distance == 0:
        return
    ux, uy = (x1 - x0) / distance, (y1 - y0) / distance
    position = 0.0
    while position < distance:
        end = min(position + dot, distance)
        draw.line([
            (x0 + ux * position, y0 + uy * position),
            (x0 + ux * end, y0 + uy * end),
        ], fill=fill, width=width)
        position += dot + gap


def arrow(draw, p0, p1, fill, width=3, head_size=12):
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    distance = math.hypot(dx, dy)
    if distance < 1e-6:
        return
    ux, uy = dx / distance, dy / distance
    end = (p1[0] - ux * head_size * 0.65, p1[1] - uy * head_size * 0.65)
    draw.line([p0, end], fill=fill, width=width)
    px, py = -uy, ux
    left = (
        p1[0] - ux * head_size + px * head_size * 0.52,
        p1[1] - uy * head_size + py * head_size * 0.52,
    )
    right = (
        p1[0] - ux * head_size - px * head_size * 0.52,
        p1[1] - uy * head_size - py * head_size * 0.52,
    )
    draw.polygon([p1, left, right], fill=fill)


def fit_circle_kasa(xs, ys):
    if len(xs) < 3:
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        return mx, my

    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    u = [x - mx for x in xs]
    v = [y - my for y in ys]
    suu = sum(a * a for a in u)
    svv = sum(b * b for b in v)
    suv = sum(a * b for a, b in zip(u, v))
    suuu = sum(a * a * a for a in u)
    svvv = sum(b * b * b for b in v)
    suvv = sum(a * b * b for a, b in zip(u, v))
    svuu = sum(b * a * a for b, a in zip(v, u))
    determinant = suu * svv - suv * suv
    if abs(determinant) < 1e-9:
        return mx, my
    uc = (0.5 * (suuu + suvv) * svv - 0.5 * (svvv + svuu) * suv) / determinant
    vc = (suu * 0.5 * (svvv + svuu) - suv * 0.5 * (suuu + suvv)) / determinant
    return mx + uc, my + vc


def probe_video(video_path: str, time_offset: str):
    command = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", str(video_path),
    ]
    info = json.loads(subprocess.check_output(command, text=True))
    creation_time = info["format"]["tags"]["creation_time"]
    duration = float(info["format"]["duration"])
    end_utc = datetime.strptime(creation_time, "%Y-%m-%dT%H:%M:%S.%fZ")
    start_utc = end_utc - timedelta(seconds=duration)

    offset = datetime.strptime(time_offset, "%H:%M:%S.%f").time()
    offset_delta = timedelta(
        hours=offset.hour,
        minutes=offset.minute,
        seconds=offset.second,
        microseconds=offset.microsecond,
    )
    return duration, start_utc + offset_delta, end_utc + offset_delta


def interp_linear(time_target, source_times, source_values):
    if time_target <= source_times[0]:
        return source_values[0]
    if time_target >= source_times[-1]:
        return source_values[-1]
    low, high = 0, len(source_times) - 1
    while high - low > 1:
        middle = (low + high) // 2
        if source_times[middle] <= time_target:
            low = middle
        else:
            high = middle
    fraction = (time_target - source_times[low]) / (source_times[high] - source_times[low])
    return source_values[low] + fraction * (source_values[high] - source_values[low])


def interp_angle(time_target, source_times, source_values):
    if time_target <= source_times[0]:
        return source_values[0] % 360.0
    if time_target >= source_times[-1]:
        return source_values[-1] % 360.0
    low, high = 0, len(source_times) - 1
    while high - low > 1:
        middle = (low + high) // 2
        if source_times[middle] <= time_target:
            low = middle
        else:
            high = middle
    fraction = (time_target - source_times[low]) / (source_times[high] - source_times[low])
    difference = (source_values[high] - source_values[low] + 180.0) % 360.0 - 180.0
    return (source_values[low] + fraction * difference) % 360.0


def load_gps(gps_csv, start_local, end_local):
    rows = []
    with open(gps_csv, "r", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            timestamp = row["Time"].split(" GMT")[0]
            acquired = datetime.strptime(timestamp, "%m/%d/%Y %H:%M:%S.%f")
            if start_local <= acquired <= end_local:
                rows.append((
                    (acquired - start_local).total_seconds(),
                    float(row["Lat"]),
                    float(row["Lon"]),
                ))
    rows.sort(key=lambda row: row[0])
    if not rows:
        raise ValueError(f"Aucun point GPS RTK trouvé dans l'intervalle vidéo : {gps_csv}")
    return rows


def load_orientation(orientation_csv, start_local, end_local, time_offset):
    if not orientation_csv or not Path(orientation_csv).exists():
        return []
    offset = datetime.strptime(time_offset, "%H:%M:%S.%f").time()
    offset_delta = timedelta(hours=offset.hour, minutes=offset.minute,
                             seconds=offset.second, microseconds=offset.microsecond)
    rows = []
    seen = set()
    with open(orientation_csv, "r", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            timestamp_ns = int(row["time"])
            if timestamp_ns in seen:
                continue
            acquired = datetime.utcfromtimestamp(timestamp_ns / 1e9) + offset_delta
            if start_local <= acquired <= end_local:
                seen.add(timestamp_ns)
                rows.append((
                    (acquired - start_local).total_seconds(),
                    math.degrees(float(row["yaw"])) % 360.0,
                    math.degrees(float(row["pitch"])),
                ))
    rows.sort(key=lambda row: row[0])
    return rows


def build_frame_table(duration, fps, gps_rows, orientation_rows):
    gps_times = [row[0] for row in gps_rows]
    gps_lats = [row[1] for row in gps_rows]
    gps_lons = [row[2] for row in gps_rows]

    if orientation_rows:
        orientation_times = [row[0] for row in orientation_rows]
        azimuths = [row[1] for row in orientation_rows]
        pitches = [row[2] for row in orientation_rows]
    else:
        orientation_times = gps_times
        azimuths = [0.0] * len(gps_times)
        pitches = [0.0] * len(gps_times)

    rows = []
    for index in range(math.ceil(duration * fps)):
        time_seconds = index / float(fps)
        rows.append({
            "Images": f"image-{index + 1}.png",
            "Time_sec": time_seconds,
            "Latitude": interp_linear(time_seconds, gps_times, gps_lats),
            "Longitude": interp_linear(time_seconds, gps_times, gps_lons),
            "Azimuth": interp_angle(time_seconds, orientation_times, azimuths),
            "Pitch": interp_linear(time_seconds, orientation_times, pitches),
        })
    return rows


def resolve_campaign_files(project_root, video_path, gps_arg, orientation_arg):
    stem = video_path.stem
    if stem.lower().startswith("red"):
        phone = "Redmi"
        default_gps = "campagne_hiver_redmi_2025.csv"
        default_orientation = "Orientation_Redmi_2025.csv"
    elif stem.lower().startswith("sam"):
        phone = "Samsung"
        default_gps = "campagne_hiver_samsung_2025.csv"
        default_orientation = "Orientation_Samsung_2025.csv"
    else:
        phone = "Smartphone"
        default_gps = ""
        default_orientation = ""

    gps = Path(gps_arg).expanduser() if gps_arg else project_root / "data/gps_data" / default_gps
    orientation = (
        Path(orientation_arg).expanduser()
        if orientation_arg
        else project_root / "data/gyro_data" / default_orientation
    )
    return phone, gps, orientation


def save_sync_csv(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["Images", "Time_sec", "Latitude", "Longitude", "Azimuth", "Pitch"]
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_or_build_table(args, video_path, project_root, gps_path, orientation_path):
    stem = video_path.stem
    sync_path = Path(args.sync_csv).expanduser() if args.sync_csv else (
        project_root / "output" / f"{stem}_sync_data_{args.fps}fps.csv"
    )
    if sync_path.exists():
        with open(sync_path, "r", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        for row in rows:
            row["Time_sec"] = float(row["Time_sec"])
            row["Latitude"] = float(row["Latitude"])
            row["Longitude"] = float(row["Longitude"])
            row["Azimuth"] = float(row.get("Azimuth", 0.0))
            row["Pitch"] = float(row.get("Pitch", 0.0))
        images_dir = (
            Path(args.images_dir).expanduser()
            if args.images_dir
            else project_root / "trees" / stem / "images"
        )
        if not images_dir.is_absolute():
            images_dir = project_root / images_dir
        frame_count = (
            len([
                path for path in images_dir.iterdir()
                if path.suffix.lower() in (".png", ".jpg", ".jpeg")
            ])
            if images_dir.exists()
            else 0
        )
        if frame_count == 0 or len(rows) == frame_count:
            print(f"Table synchronisée chargée : {sync_path} ({len(rows)} frames)")
            return rows
        print(
            f"CSV obsolète ignoré : {len(rows)} lignes pour "
            f"{frame_count} frames extraites."
        )

    duration, start_local, end_local = probe_video(video_path, args.time_offset)
    gps_rows = load_gps(gps_path, start_local, end_local)
    orientation_rows = load_orientation(
        orientation_path, start_local, end_local, args.time_offset
    )
    rows = build_frame_table(duration, args.fps, gps_rows, orientation_rows)
    images_dir = (
        Path(args.images_dir).expanduser()
        if args.images_dir
        else project_root / "trees" / stem / "images"
    )
    if not images_dir.is_absolute():
        images_dir = project_root / images_dir
    if images_dir.exists():
        frame_count = len([
            path for path in images_dir.iterdir()
            if path.suffix.lower() in (".png", ".jpg", ".jpeg")
        ])
        if frame_count > 0:
            rows = rows[:frame_count]
            for index, row in enumerate(rows, start=1):
                row["Images"] = f"image-{index}.png"
    save_sync_csv(sync_path, rows)
    print(
        f"Table synchronisée générée : {sync_path} "
        f"({len(rows)} frames, {len(gps_rows)} GPS, {len(orientation_rows)} orientations)"
    )
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Generate an acquisition diagram for any Red/Sam or custom video."
    )
    parser.add_argument("--video", required=True, help="Video path")
    parser.add_argument("--fps", type=int, default=1, help="Frame extraction frequency")
    parser.add_argument("--project-root", default=str(DEFAULT_ROOT), help="Project root")
    parser.add_argument("--gps", default=None, help="RTK GPS CSV (auto-selected for Red/Sam)")
    parser.add_argument("--orientation", default=None, help="Sensor Logger orientation CSV")
    parser.add_argument("--time-offset", default="01:00:00.000000",
                        help="GMT offset in HH:MM:SS.ffffff format")
    parser.add_argument("--sync-csv", default=None, help="Optional synchronized frame CSV")
    parser.add_argument("--images-dir", default=None, help="Frame directory")
    parser.add_argument("--out-png", default=None, help="Output PNG")
    parser.add_argument("--antenna-height", type=float, default=2.0,
                        help="RTK antenna height in metres")
    parser.add_argument("--phone", default=None, help="Display name override")
    args = parser.parse_args()

    project_root = Path(args.project_root).expanduser().resolve()
    video_path = Path(args.video).expanduser()
    if not video_path.is_absolute():
        video_path = project_root / video_path
    if not video_path.exists():
        raise FileNotFoundError(f"Vidéo introuvable : {video_path}")

    phone, gps_path, orientation_path = resolve_campaign_files(
        project_root, video_path, args.gps, args.orientation
    )
    phone = args.phone or phone

    rows = load_or_build_table(args, video_path, project_root, gps_path, orientation_path)
    if not rows:
        raise ValueError("Aucune frame synchronisée disponible.")

    stem = video_path.stem
    images_dir = (
        Path(args.images_dir).expanduser()
        if args.images_dir
        else project_root / "trees" / stem / "images"
    )
    if not images_dir.is_absolute():
        images_dir = project_root / images_dir

    lats = [row["Latitude"] for row in rows]
    lons = [row["Longitude"] for row in rows]
    lat0 = sum(lats) / len(lats)
    lon0 = sum(lons) / len(lons)
    es = [(lon - lon0) * 111412.84 * math.cos(math.radians(lat0)) for lon in lons]
    ns = [(lat - lat0) * 111132.92 for lat in lats]
    cx, cy = fit_circle_kasa(es, ns)
    points = [
        (
            e - cx, n - cy, row["Azimuth"], row["Pitch"],
            row["Time_sec"], row["Images"],
        )
        for e, n, row in zip(es, ns, rows)
    ]

    radii = [math.hypot(point[0], point[1]) for point in points]
    radius_mean = sum(radii) / len(radii)
    radius_std = math.sqrt(sum((radius - radius_mean) ** 2 for radius in radii) / len(radii))
    distance = sum(
        math.hypot(points[index][0] - points[index - 1][0],
                   points[index][1] - points[index - 1][1])
        for index in range(1, len(points))
    )
    duration = points[-1][4]
    speed = distance / duration if duration > 0 else 0.0

    S = 2
    W_out, H_out = 2400, 1460
    W, H = W_out * S, H_out * S
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_title = load_font("segoeuib.ttf", 34 * S)
    f_sub = load_font("segoeui.ttf", 20 * S)
    f_ptitle = load_font("segoeuib.ttf", 24 * S)
    f_lbl = load_font("segoeuib.ttf", 19 * S)
    f_small = load_font("segoeui.ttf", 16 * S)
    f_small_b = load_font("segoeuib.ttf", 16 * S)

    C_DARK = (24, 30, 38)
    C_MUTED = (88, 100, 112)
    C_RED = (208, 48, 42)
    C_BLUE = (26, 98, 174)
    C_GREEN = (46, 125, 50)
    C_BORDER = (172, 184, 194)

    M = 34 * S
    header_height = 96 * S
    draw.text(
        (M, M + 12 * S),
        f"Schéma d'acquisition terrain : {stem}.mp4 ({args.fps} fps)",
        font=f_title, fill=C_DARK,
    )
    draw.text(
        (M, M + 56 * S),
        f"Rayon R = {radius_mean:.1f} ± {radius_std:.1f} m : "
        f"Distance = {distance:.1f} m : "
        f"Vitesse = {speed:.2f} m/s ({speed * 3.6:.2f} km/h) : "
        f"{len(points)} frames",
        font=f_sub, fill=C_MUTED,
    )

    top = M + header_height + 24 * S
    bottom = H - M
    gap = 28 * S
    left_width = int((W - 2 * M - gap) * 0.49)
    left_box = (M, top, M + left_width, bottom)
    right_top = (
        M + left_width + gap, top, W - M,
        top + int((bottom - top) * 0.46),
    )
    right_bottom = (
        M + left_width + gap, right_top[3] + 22 * S, W - M, bottom,
    )
    for box in (left_box, right_top, right_bottom):
        draw.rounded_rectangle(
            box, radius=12 * S, fill=(252, 253, 254),
            outline=C_BORDER, width=2 * S,
        )

    lx0, ly0, lx1, ly1 = left_box
    draw.text(
        (lx0 + 22 * S, ly0 + 16 * S),
        "(A) Vue en plan — Trajectoire orbitale & visées caméra",
        font=f_ptitle, fill=C_DARK,
    )
    map_side = min(lx1 - lx0 - 110 * S, ly1 - ly0 - 190 * S)
    mx0 = int((lx0 + lx1 - map_side) / 2) + 12 * S
    my0 = ly0 + 66 * S
    mx1, my1 = mx0 + map_side, my0 + map_side
    mcx, mcy = (mx0 + mx1) / 2, (my0 + my1) / 2
    max_m = max(16.0, math.ceil(max(radii) * 1.15))
    scale = (map_side / 2 - 16 * S) / max_m

    draw.rectangle(
        [mx0, my0, mx1, my1], fill=(255, 255, 255),
        outline=(182, 192, 200), width=2 * S,
    )
    dotted_line(draw, (mx0, mcy), (mx1, mcy), (218, 224, 230), width=2 * S)
    dotted_line(draw, (mcx, my0), (mcx, my1), (218, 224, 230), width=2 * S)

    ring_step = max(5, int(math.ceil(max_m / 3 / 5) * 5))
    for ring in range(ring_step, int(max_m) + 1, ring_step):
        ring_pixels = ring * scale
        draw.ellipse(
            [mcx - ring_pixels, mcy - ring_pixels,
             mcx + ring_pixels, mcy + ring_pixels],
            outline=(206, 214, 222), width=2 * S,
        )

    orbit_pixels = [
        (mcx + point[0] * scale, mcy - point[1] * scale)
        for point in points
    ]
    draw.line(orbit_pixels, fill=C_RED, width=4 * S, joint="curve")

    for index in range(0, len(points), max(1, len(points) // 12)):
        east, north, azimuth, _, _, _ = points[index]
        px, py = mcx + east * scale, mcy - north * scale
        camera_radians = math.radians((azimuth + 180.0) % 360.0)
        length = 2.6 * scale
        tx = px + math.sin(camera_radians) * length
        ty = py - math.cos(camera_radians) * length
        arrow(draw, (px, py), (tx, ty), C_BLUE, width=2 * S, head_size=9 * S)

    for fraction in (0.18, 0.45, 0.72, 0.92):
        index = min(len(orbit_pixels) - 1, int(fraction * (len(orbit_pixels) - 1)))
        start = max(0, index - 4)
        arrow(draw, orbit_pixels[start], orbit_pixels[index],
              C_RED, width=4 * S, head_size=14 * S)

    quadrant_indices = [
        int(round(fraction * (len(points) - 1)))
        for fraction in (0.0, 0.25, 0.5, 0.75)
    ]
    for number, point_index in enumerate(quadrant_indices, start=1):
        qx, qy = orbit_pixels[point_index]
        draw.ellipse(
            [qx - 9 * S, qy - 9 * S, qx + 9 * S, qy + 9 * S],
            fill=(255, 255, 255), outline=C_DARK, width=3 * S,
        )
        draw.ellipse(
            [qx - 5 * S, qy - 5 * S, qx + 5 * S, qy + 5 * S],
            fill=C_RED,
        )
        label = f"Q{number} ({points[point_index][4]:.0f}s)"
        angle = math.atan2(qy - mcy, qx - mcx)
        ox = qx + math.cos(angle) * 28 * S
        oy = qy + math.sin(angle) * 24 * S
        bbox = draw.textbbox((0, 0), label, font=f_small_b)
        width = bbox[2] - bbox[0] + 10 * S
        height = bbox[3] - bbox[1] + 6 * S
        tx0 = max(mx0 + 6 * S, min(mx1 - width - 6 * S, ox - width / 2))
        ty0 = max(my0 + 6 * S, min(my1 - height - 6 * S, oy - height / 2))
        draw.rounded_rectangle(
            [tx0, ty0, tx0 + width, ty0 + height],
            radius=5 * S, fill=(255, 255, 255),
            outline=C_DARK, width=1 * S,
        )
        draw.text((tx0 + 5 * S, ty0 + 2 * S), label, font=f_small_b, fill=C_DARK)

    draw.ellipse(
        [mcx - 12 * S, mcy - 12 * S, mcx + 12 * S, mcy + 12 * S],
        fill=C_GREEN, outline=(255, 255, 255), width=3 * S,
    )

    rx0, ry0, rx1, ry1 = right_top
    draw.text(
        (rx0 + 22 * S, ry0 + 16 * S),
        "(B) Coupe verticale — Géométrie de visée",
        font=f_ptitle, fill=C_DARK,
    )
    ground_y = ry1 - 68 * S
    draw.line(
        [(rx0 + 40 * S, ground_y), (rx1 - 40 * S, ground_y)],
        fill=(120, 112, 98), width=4 * S,
    )
    draw.rectangle(
        [rx0 + 40 * S, ground_y, rx1 - 40 * S, ground_y + 14 * S],
        fill=(224, 236, 214),
    )

    operator_x = rx0 + 180 * S
    draw.line(
        [(operator_x, ground_y), (operator_x - 14 * S, ground_y - 54 * S)],
        fill=C_DARK, width=5 * S,
    )
    draw.line(
        [(operator_x, ground_y), (operator_x + 14 * S, ground_y - 54 * S)],
        fill=C_DARK, width=5 * S,
    )
    draw.line(
        [(operator_x, ground_y - 54 * S), (operator_x, ground_y - 120 * S)],
        fill=C_DARK, width=7 * S,
    )
    draw.ellipse(
        [operator_x - 16 * S, ground_y - 154 * S,
         operator_x + 16 * S, ground_y - 122 * S],
        fill=(70, 82, 94),
    )
    draw.line(
        [(operator_x - 24 * S, ground_y - 60 * S),
         (operator_x - 24 * S, ground_y - 188 * S)],
        fill=(90, 100, 110), width=4 * S,
    )
    draw.ellipse(
        [operator_x - 36 * S, ground_y - 204 * S,
         operator_x - 12 * S, ground_y - 180 * S],
        fill=(220, 145, 24), outline=C_DARK, width=2 * S,
    )
    draw.text(
        (operator_x - 126 * S, ground_y - 226 * S),
        f"GNSS RTK (H = {args.antenna_height:.1f} m)",
        font=f_small_b, fill=(166, 98, 12),
    )

    camera_x, camera_y = operator_x + 36 * S, ground_y - 116 * S
    draw.line(
        [(operator_x, ground_y - 104 * S), (camera_x, camera_y)],
        fill=C_DARK, width=5 * S,
    )
    draw.rectangle(
        [camera_x - 6 * S, camera_y - 16 * S,
         camera_x + 6 * S, camera_y + 16 * S],
        fill=C_BLUE, outline=C_DARK, width=2 * S,
    )

    tree_x = rx1 - 240 * S
    draw.rectangle(
        [tree_x - 14 * S, ground_y - 135 * S,
         tree_x + 14 * S, ground_y],
        fill=(116, 82, 52),
    )
    draw.ellipse(
        [tree_x - 105 * S, ground_y - 310 * S,
         tree_x + 105 * S, ground_y - 110 * S],
        fill=(178, 214, 168), outline=C_GREEN, width=3 * S,
    )
    draw.text(
        (tree_x - 56 * S, ground_y - 222 * S),
        stem, font=f_small_b, fill=(32, 92, 36),
    )

    pitches = [point[3] for point in points]
    pitch_min = min(pitches)
    pitch_max = max(pitches)
    pitch_mean = sum(pitches) / len(pitches)
    if pitch_min == pitch_max:
        pitch_min, pitch_max = pitch_mean - 1.0, pitch_mean + 1.0

    def target_y(pitch):
        fraction = (pitch - pitch_min) / (pitch_max - pitch_min)
        return ground_y - (95 * S + fraction * 220 * S)

    for pitch, color, dy_label in (
        (pitch_min, (175, 82, 78), 10 * S),
        (pitch_mean, C_RED, -26 * S),
        (pitch_max, (206, 126, 18), -28 * S),
    ):
        ex = tree_x - 108 * S
        ey = target_y(pitch)
        arrow(
            draw, (camera_x + 8 * S, camera_y), (ex, ey),
            color, width=3 * S, head_size=12 * S,
        )
        lx = camera_x + (ex - camera_x) * 0.44
        ly = camera_y + (ey - camera_y) * 0.44 + dy_label
        draw.text(
            (lx, ly), f"Pitch {pitch:.1f}°",
            font=f_small_b, fill=color,
        )

    cote_y = ground_y + 34 * S
    draw.line([(operator_x, cote_y), (tree_x, cote_y)], fill=C_DARK, width=2 * S)
    radius_label = (
        f"Distance d'acquisition moyenne : R = "
        f"{radius_mean:.1f} ± {radius_std:.1f} m"
    )
    bbox = draw.textbbox((0, 0), radius_label, font=f_lbl)
    label_width = bbox[2] - bbox[0]
    label_x = (operator_x + tree_x - label_width) / 2
    draw.rectangle(
        [label_x - 12 * S, cote_y - 16 * S,
         label_x + label_width + 12 * S, cote_y + 14 * S],
        fill=(252, 253, 254),
    )
    draw.text((label_x, cote_y - 13 * S), radius_label, font=f_lbl, fill=C_DARK)

    bx0, by0, bx1, by1 = right_bottom
    draw.text(
        (bx0 + 22 * S, by0 + 16 * S),
        f"(C) Vues extraites aux 4 quadrants ({args.fps} fps)",
        font=f_ptitle, fill=C_DARK,
    )
    pad = 22 * S
    gap_frame = 18 * S
    frame_width = (bx1 - bx0 - 2 * pad - 3 * gap_frame) // 4
    frame_y0 = by0 + 62 * S
    frame_height = by1 - frame_y0 - 68 * S

    for number, point_index in enumerate(quadrant_indices, start=1):
        frame_x0 = bx0 + pad + (number - 1) * (frame_width + gap_frame)
        frame_x1 = frame_x0 + frame_width
        _, _, azimuth, pitch, time_seconds, image_name = points[point_index]
        frame_path = images_dir / image_name
        if not frame_path.exists():
            print(f"Image introuvable : {frame_path}")
            continue

        frame_image = Image.open(frame_path).convert("RGB")
        source_width, source_height = frame_image.size
        target_ratio = frame_width / frame_height
        source_ratio = source_width / source_height
        if source_ratio > target_ratio:
            new_width = int(source_height * target_ratio)
            frame_crop = frame_image.crop((
                (source_width - new_width) // 2, 0,
                (source_width + new_width) // 2, source_height,
            ))
        else:
            new_height = int(source_width / target_ratio)
            top_crop = max(0, int((source_height - new_height) * 0.35))
            frame_crop = frame_image.crop((
                0, top_crop, source_width,
                min(source_height, top_crop + new_height),
            ))

        img.paste(
            frame_crop.resize((frame_width, frame_height), Image.LANCZOS),
            (frame_x0, frame_y0),
        )
        draw.rectangle(
            [frame_x0, frame_y0, frame_x1, frame_y0 + frame_height],
            outline=C_DARK, width=2 * S,
        )
        tag = f"Q{number} • {image_name}"
        tag_bbox = draw.textbbox((0, 0), tag, font=f_small_b)
        draw.rectangle(
            [frame_x0, frame_y0,
             frame_x0 + tag_bbox[2] - tag_bbox[0] + 14 * S,
             frame_y0 + tag_bbox[3] - tag_bbox[1] + 10 * S],
            fill=(24, 30, 38),
        )
        draw.text(
            (frame_x0 + 7 * S, frame_y0 + 4 * S),
            tag, font=f_small_b, fill=(255, 255, 255),
        )

        caption1 = f"t = {int(time_seconds)} s  •  Az = {azimuth:.0f}°"
        caption2 = f"Pitch = {pitch:.1f}°"
        cap1_bbox = draw.textbbox((0, 0), caption1, font=f_small_b)
        cap2_bbox = draw.textbbox((0, 0), caption2, font=f_small)
        draw.text(
            (frame_x0 + (frame_width - (cap1_bbox[2] - cap1_bbox[0])) / 2,
             frame_y0 + frame_height + 10 * S),
            caption1, font=f_small_b, fill=C_DARK,
        )
        draw.text(
            (frame_x0 + (frame_width - (cap2_bbox[2] - cap2_bbox[0])) / 2,
             frame_y0 + frame_height + 34 * S),
            caption2, font=f_small, fill=C_MUTED,
        )

    out_path = (
        Path(args.out_png).expanduser()
        if args.out_png
        else project_root / "output" / f"{stem}_schema_acquisition_rapport.png"
    )
    if not out_path.is_absolute():
        out_path = project_root / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    final_image = img.resize((W_out, H_out), Image.LANCZOS)
    final_image.save(out_path, format="PNG", dpi=(300, 300))
    print(
        f"Schéma d'acquisition enregistré : {out_path} "
        f"({W_out}x{H_out} px, 300 DPI)"
    )


if __name__ == "__main__":
    main()
