#!/usr/bin/env python3
"""
Estimate tree height, crown diameters and DBH from a georeferenced LAZ file.

Example:
    python scripts/analyze_tree_metrics.py --laz output/pcd/laz/Sam_TP_06.laz
"""

import argparse
import math
import os
import shutil
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial import Delaunay, ConvexHull


def find_las2txt():
    executable = shutil.which("las2txt64")
    if executable:
        return executable
    candidates = [
        r"C:\lastools\bin\las2txt64.exe",
        r"C:\lastools\las2txt64.exe",
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(
        "las2txt64 introuvable. Ajoutez LAStools au PATH ou installez-le."
    )


def load_laz(laz_path):
    las2txt = find_las2txt()
    command = [
        las2txt,
        "-i", laz_path,
        "-parse", "xyzRGB",
        "-stdout",
    ]
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.CalledProcessError as error:
        raise RuntimeError(error.stderr or "Impossible de lire le fichier LAZ.") from error

    rows = []
    for line in result.stdout.splitlines():
        fields = line.strip().split()
        if len(fields) < 3:
            continue
        try:
            rows.append([float(fields[0]), float(fields[1]), float(fields[2])])
        except ValueError:
            continue
    if not rows:
        raise ValueError("Le fichier LAZ ne contient aucun point XYZ valide.")
    return np.asarray(rows, dtype=np.float64)


def percentile(a, value):
    return float(np.percentile(a, value))


def convex_hull(points):
    unique = np.unique(points, axis=0)
    if len(unique) < 3:
        return unique
    points_sorted = sorted(map(tuple, unique.tolist()))

    def cross(o, a, b):
        return (
            (a[0] - o[0]) * (b[1] - o[1])
            - (a[1] - o[1]) * (b[0] - o[0])
        )

    lower = []
    for point in points_sorted:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper = []
    for point in reversed(points_sorted):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def fit_circle_kasa(points):
    if len(points) < 3:
        return None
    x = points[:, 0]
    y = points[:, 1]
    cx = float(np.mean(x))
    cy = float(np.mean(y))
    u = x - cx
    v = y - cy
    suu = float(u @ u)
    svv = float(v @ v)
    suv = float(u @ v)
    suuu = float(u @ (u * u))
    svvv = float(v @ (v * v))
    suvv = float(u @ (v * v))
    svuu = float(v @ (u * u))
    determinant = suu * svv - suv * suv
    if abs(determinant) < 1e-12:
        return cx, cy, float(np.sqrt(np.mean(u * u + v * v)))
    uc = (
        0.5 * (suuu + suvv) * svv
        - 0.5 * (svvv + svuu) * suv
    ) / determinant
    vc = (
        suu * 0.5 * (svvv + svuu)
        - suv * 0.5 * (suuu + suvv)
    ) / determinant
    center_x = cx + uc
    center_y = cy + vc
    radius = float(np.sqrt(np.mean((u - uc) ** 2 + (v - vc) ** 2)))
    return center_x, center_y, radius


def robust_circle_fit(points, seed_count=2500, seed=42, inlier_tolerance=0.12):
    if len(points) < 30:
        return None
    rng = np.random.default_rng(seed)
    sample_count = min(len(points), seed_count)
    sample = points[rng.choice(len(points), sample_count, replace=False)]
    best = None
    best_inliers = None

    for _ in range(500):
        indices = rng.choice(len(sample), 20, replace=False)
        circle = fit_circle_kasa(sample[indices])
        if circle is None:
            continue
        cx, cy, radius = circle
        if not (0.03 <= radius <= 1.5):
            continue
        residual = np.abs(np.hypot(sample[:, 0] - cx, sample[:, 1] - cy) - radius)
        indices_inliers = np.flatnonzero(residual <= inlier_tolerance)
        if len(indices_inliers) < 30:
            continue
        if best_inliers is None or len(indices_inliers) > len(best_inliers):
            best = circle
            best_inliers = indices_inliers

    if best is None:
        circle = fit_circle_kasa(sample)
        if circle is None:
            return None
        cx, cy, radius = circle
        residual = np.abs(np.hypot(sample[:, 0] - cx, sample[:, 1] - cy) - radius)
        best_inliers = np.flatnonzero(residual <= inlier_tolerance)

    cx, cy, _ = best
    full_residual = np.abs(np.hypot(points[:, 0] - cx, points[:, 1] - cy) - best[2])
    inlier_mask = full_residual <= inlier_tolerance
    if np.count_nonzero(inlier_mask) < 30:
        return None
    return fit_circle_kasa(points[inlier_mask])


def crown_metrics(points, ground_z, height, crown_fraction=0.25):
    crown_threshold = ground_z + height * crown_fraction
    crown_points = points[points[:, 2] >= crown_threshold, :2]
    if len(crown_points) < 3:
        crown_points = points[:, :2]

    hull = convex_hull(crown_points)
    if len(hull) < 2:
        return 0.0, 0.0, 0.0, 0.0, crown_points

    xs = hull[:, 0]
    ys = hull[:, 1]
    width_east_west = float(np.ptp(xs))
    width_north_south = float(np.ptp(ys))
    diameter_max = 0.0
    pair = (None, None)
    for index, a in enumerate(hull):
        differences = hull - a
        distances = np.sqrt(np.sum(differences * differences, axis=1))
        candidate = int(np.argmax(distances))
        if distances[candidate] > diameter_max:
            diameter_max = float(distances[candidate])
            pair = (index, candidate)
    return width_east_west, width_north_south, diameter_max, 0.0, crown_points


def alpha_shape(points, alpha=0.8, seed_count=5000):
    """Return an ordered concave-hull boundary from a 2D point set."""
    if len(points) < 4:
        return convex_hull(points)
    rng = np.random.default_rng(42)
    if len(points) > seed_count:
        points = points[rng.choice(len(points), seed_count, replace=False)]
    unique = np.unique(points, axis=0)
    if len(unique) < 4:
        return convex_hull(unique)

    triangulation = Delaunay(unique)
    boundary_edges = {}
    threshold = max(alpha, 0.05)
    threshold_sq = threshold * threshold

    for triangle in triangulation.simplices:
        vertices = unique[triangle]
        edges = ((0, 1), (1, 2), (2, 0))
        for edge in edges:
            a = int(triangle[edge[0]])
            b = int(triangle[edge[1]])
            length_sq = float(np.sum((unique[a] - unique[b]) ** 2))
            if length_sq > threshold_sq:
                continue
            key = tuple(sorted((a, b)))
            boundary_edges[key] = boundary_edges.get(key, 0) + 1

    edge_points = set()
    segments = []
    for (a, b), count in boundary_edges.items():
        if count == 1:
            edge_points.add(a)
            edge_points.add(b)
            segments.append((a, b))
    if len(segments) < 3:
        return convex_hull(unique)

    adjacency = {index: [] for index in edge_points}
    for a, b in segments:
        adjacency[a].append(b)
        adjacency[b].append(a)

    start = min(adjacency, key=lambda index: (unique[index, 1], unique[index, 0]))
    ordered_indices = [start]
    previous = None
    current = start
    while True:
        candidates = adjacency[current]
        next_candidates = [candidate for candidate in candidates if candidate != previous]
        if not next_candidates:
            break
        if len(next_candidates) == 1:
            nxt = next_candidates[0]
        else:
            current_point = unique[current]
            def angle(candidate):
                vector = unique[candidate] - current_point
                return math.atan2(vector[1], vector[0])
            nxt = min(next_candidates, key=lambda candidate: abs(angle(candidate) - angle(previous)))
        if nxt in ordered_indices:
            break
        ordered_indices.append(nxt)
        previous, current = current, nxt
    boundary = unique[ordered_indices]
    return boundary


def polygon_area(boundary):
    if len(boundary) < 3:
        return 0.0
    x = boundary[:, 0]
    y = boundary[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def render_report(output_path, points, ground_z, height, slice_z, slice_points,
                  circle, crown_points, metrics):
    point_size = 1.2
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
    })
    fig = plt.figure(figsize=(24, 6), dpi=150)
    outer = fig.add_gridspec(
        1,
        5,
        width_ratios=[1.0, 1.0, 1.0, 1.0, 1.0],
        left=0.06,
        right=0.98,
        bottom=0.14,
        top=0.82,
        wspace=0.28,
    )

    x_all = points[:, 0]
    y_all = points[:, 1]
    z_all = points[:, 2]
    z_rel = z_all - ground_z
    crown_points_relative = crown_points.copy()
    crown_x_origin = float(np.min(crown_points[:, 0]))
    crown_y_origin = float(np.min(crown_points[:, 1]))
    crown_points_relative[:, 0] -= crown_x_origin
    crown_points_relative[:, 1] -= crown_y_origin

    slice_points_relative = slice_points.copy()
    slice_x_origin = float(np.min(slice_points[:, 0])) if len(slice_points) else 0.0
    slice_y_origin = float(np.min(slice_points[:, 1])) if len(slice_points) else 0.0
    if len(slice_points_relative):
        slice_points_relative[:, 0] -= slice_x_origin
        slice_points_relative[:, 1] -= slice_y_origin
    max_points = 60000
    if len(points) > max_points:
        rng = np.random.default_rng(42)
        sample = rng.choice(len(points), max_points, replace=False)
    else:
        sample = np.arange(len(points))

    ax_xy = fig.add_subplot(outer[0, 0])
    ax_y = fig.add_subplot(outer[0, 1])
    ax_xy.set_facecolor("white")
    ax_y.set_facecolor("white")
    ax_xy.set_aspect("equal", adjustable="box")
    ax_y.set_aspect("equal", adjustable="box")

    # Two side elevations, X and Y.
    step = max(1, len(sample) // 30000)

    def draw_elevation(axis, horizontal, label):
        minimum = float(np.min(horizontal))
        relative = horizontal - minimum
        limit = max(float(np.percentile(relative, 99.5)), 0.5)
        axis.scatter(relative[::step], z_rel[sample][::step],
                     s=point_size, c="black", linewidths=0)
        axis.set_xlim(-0.05 * limit, limit * 1.12)
        axis.set_ylim(-0.5 - 0.08 * height, height + 1.0)
        axis.set_xlabel(f"{label} (m)")
        axis.grid(True, linewidth=0.6, alpha=0.45)

    draw_elevation(ax_xy, x_all[sample], "X")
    draw_elevation(ax_y, y_all[sample], "Y")
    ax_xy.set_title(f"H = {height:.2f} m", pad=10)
    ax_xy.text(
        0.02, 0.97, "A",
        transform=ax_xy.transAxes,
        ha="left", va="top",
        fontsize=12, fontweight="bold",
    )
    ax_xy.set_ylabel("Z (m)")
    ax_y.set_ylabel("Z (m)")
    ax_y.yaxis.set_label_position("right")
    ax_y.text(
        0.02, 0.97, "B",
        transform=ax_y.transAxes,
        ha="left", va="top",
        fontsize=12, fontweight="bold",
    )

    # Plan view of the complete point cloud.
    ax_plan = fig.add_subplot(outer[0, 2])
    ax_plan.set_aspect("equal")
    ax_plan.set_facecolor("white")
    if len(crown_points_relative) > 50000:
        rng = np.random.default_rng(31)
        crown_plan_draw = crown_points_relative[
            rng.choice(len(crown_points_relative), 50000, replace=False)
        ]
    else:
        crown_plan_draw = crown_points_relative
    ax_plan.scatter(
        crown_plan_draw[:, 0],
        crown_plan_draw[:, 1],
        s=point_size,
        c="black",
        linewidths=0,
    )
    plan_xmin = float(np.min(crown_points_relative[:, 0]))
    plan_xmax = float(np.max(crown_points_relative[:, 0]))
    plan_ymin = float(np.min(crown_points_relative[:, 1]))
    plan_ymax = float(np.max(crown_points_relative[:, 1]))
    plan_xpad = 0.12 * (plan_xmax - plan_xmin)
    plan_ypad = 0.12 * (plan_ymax - plan_ymin)
    ax_plan.set_xlim(plan_xmin - plan_xpad, plan_xmax + plan_xpad)
    ax_plan.set_ylim(plan_ymin - plan_ypad, plan_ymax + plan_ypad)

    ax_plan.set_title(
        "Vue en plan du houppier\n"
        f"Dmean = {metrics['crown_mean_diameter_m']:.2f} m"
    )
    ax_plan.text(
        0.02, 0.97, "C",
        transform=ax_plan.transAxes,
        ha="left", va="top",
        fontsize=12, fontweight="bold",
    )
    ax_plan.text(
        0.03, 0.97,
        f"E-O {metrics['crown_ew_m']:.2f} m\n"
        f"N-S {metrics['crown_ns_m']:.2f} m",
        transform=ax_plan.transAxes,
        va="top",
        fontsize=9,
        color=(0.20, 0.20, 0.20),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                  edgecolor=(0.75, 0.75, 0.75), alpha=0.95),
    )
    ax_plan.set_xlabel("X (m)")
    ax_plan.set_ylabel("Y (m)")
    ax_plan.grid(True, linewidth=0.5, alpha=0.45)

    # Crown plan and concave envelope.
    ax_crown = fig.add_subplot(outer[0, 3])
    ax_crown.set_aspect("equal", adjustable="box")
    crown_lower = crown_points_relative
    if len(crown_lower) > 30000:
        rng = np.random.default_rng(7)
        crown_draw = crown_lower[rng.choice(len(crown_lower), 30000, replace=False)]
    else:
        crown_draw = crown_lower
    ax_crown.scatter(crown_draw[:, 0], crown_draw[:, 1],
                     s=point_size, c="black", linewidths=0, label="points")
    crown_xmin = float(np.min(crown_lower[:, 0]))
    crown_xmax = float(np.max(crown_lower[:, 0]))
    crown_ymin = float(np.min(crown_lower[:, 1]))
    crown_ymax = float(np.max(crown_lower[:, 1]))
    crown_xpad = 0.12 * (crown_xmax - crown_xmin)
    crown_ypad = 0.12 * (crown_ymax - crown_ymin)
    ax_crown.set_xlim(crown_xmin - crown_xpad, crown_xmax + crown_xpad)
    ax_crown.set_ylim(crown_ymin - crown_ypad, crown_ymax + crown_ypad)

    crown_boundary = alpha_shape(crown_points_relative, alpha=1.7, seed_count=6000)
    boundary_is_valid = (
        len(crown_boundary) >= 3
        and polygon_area(crown_boundary) > 1.0
    )
    if not boundary_is_valid:
        try:
            crown_sample = crown_points_relative
            if len(crown_sample) > 12000:
                rng = np.random.default_rng(23)
                crown_sample = crown_sample[rng.choice(len(crown_sample), 12000, replace=False)]
            hull = ConvexHull(crown_sample)
            crown_boundary = crown_sample[hull.vertices]
            boundary_is_valid = True
        except Exception:
            boundary_is_valid = False

    if boundary_is_valid:
        boundary_closed = np.vstack([crown_boundary, crown_boundary[0]])
        ax_crown.plot(boundary_closed[:, 0], boundary_closed[:, 1],
                      color=(0.0, 0.65, 0.65), linewidth=1.2,
                      label="concave hull")
        crown_area = polygon_area(crown_boundary)
    else:
        crown_area = metrics["crown_ew_m"] * metrics["crown_ns_m"]
    ax_crown.set_title(
        f"PA = {crown_area:.2f} m²",
        loc="left",
    )
    ax_crown.text(
        0.02, 0.97, "D",
        transform=ax_crown.transAxes,
        ha="left", va="top",
        fontsize=12, fontweight="bold",
    )
    ax_crown.legend(loc="lower right", frameon=False, fontsize=8)
    ax_crown.grid(True, linewidth=0.5, alpha=0.45)
    ax_crown.set_xlabel("X (m)")
    ax_crown.set_ylabel("Y (m)")

    # Horizontal trunk slice and fitted circle.
    ax_dbh = fig.add_subplot(outer[0, 4])
    ax_dbh.set_aspect("equal", adjustable="box")
    if circle is not None:
        circle_x = circle[0] - slice_x_origin
        circle_y = circle[1] - slice_y_origin
    else:
        circle_x = 0.0
        circle_y = 0.0

    trunk_relative_x = slice_points_relative[:, 0]
    trunk_relative_y = slice_points_relative[:, 1]
    if len(slice_points_relative) > 3000:
        rng = np.random.default_rng(11)
        slice_draw = slice_points_relative[
            rng.choice(len(slice_points_relative), 3000, replace=False)
        ]
    else:
        slice_draw = slice_points_relative
    ax_dbh.scatter(slice_draw[:, 0], slice_draw[:, 1],
                   s=point_size, c="black", linewidths=0, label="points stem slice")

    if circle is not None:
        cx, cy, radius = circle_x, circle_y, circle[2]
        circle_patch = plt.Circle(
            (cx, cy),
            radius,
            fill=False,
            edgecolor=(0.80, 0.08, 0.08),
            linewidth=1.8,
            label="fitted circle",
        )
        ax_dbh.add_patch(circle_patch)
        residual = np.abs(
            np.hypot(
                slice_points_relative[:, 0] - cx,
                slice_points_relative[:, 1] - cy,
            ) - radius
        )
        rmse_cm = 100.0 * float(np.sqrt(np.mean(residual * residual)))
    else:
        rmse_cm = float("nan")
    ax_dbh.set_title(
        f"DBH = {metrics['dbh_m'] * 100:.1f} cm"
        f"{' (RMSE = %.2f cm)' % rmse_cm if math.isfinite(rmse_cm) else ''}",
        loc="left",
        pad=8,
    )
    ax_dbh.text(
        0.02, 0.97, "E",
        transform=ax_dbh.transAxes,
        ha="left", va="top",
        fontsize=12, fontweight="bold",
    )
    ax_dbh.grid(True, linewidth=0.5, alpha=0.45)
    ax_dbh.set_xlabel("X (m)")
    ax_dbh.set_ylabel("Y (m)")
    if circle is not None:
        margin = 0.15 * radius
        ax_dbh.set_xlim(cx - radius - margin, cx + radius + margin)
        ax_dbh.set_ylim(cy - radius - margin, cy + radius + margin)
    ax_dbh.legend(loc="lower right", frameon=False, fontsize=8)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Estime la hauteur, les diamètres du houppier et le DBH depuis un LAZ."
    )
    parser.add_argument(
        "--laz",
        default="output/pcd/laz/Sam_TP_06.laz",
        help="Fichier LAZ d'entrée",
    )
    parser.add_argument("--dbh-height", type=float, default=1.30,
                        help="Hauteur du DBH au-dessus du sol (m)")
    parser.add_argument("--slice-thickness", type=float, default=0.20,
                        help="Épaisseur totale de la coupe de DBH (m)")
    parser.add_argument("--crown-fraction", type=float, default=0.25,
                        help="Fraction de hauteur définissant le houppier")
    parser.add_argument("--out-csv", default="output/Sam_TP_06_tree_metrics.csv",
                        help="CSV de sortie")
    parser.add_argument("--out-png", default="output/Sam_TP_06_tree_metrics.png",
                        help="Figure de sortie")
    args = parser.parse_args()

    if not os.path.exists(args.laz):
        raise FileNotFoundError(f"Fichier LAZ introuvable : {args.laz}")

    points = load_laz(args.laz)

    z_values = points[:, 2]
    ground_z = percentile(z_values, 1.0)
    top_z = percentile(z_values, 99.5)
    height = top_z - ground_z

    crown_ew, crown_ns, crown_max, _, crown_points = crown_metrics(
        points,
        ground_z,
        height,
        crown_fraction=args.crown_fraction,
    )
    crown_mean = (crown_ew + crown_ns) / 2.0

    slice_z = ground_z + args.dbh_height
    half_thickness = args.slice_thickness / 2.0
    slice_mask = np.abs(points[:, 2] - slice_z) <= half_thickness
    slice_points = points[slice_mask, :2]

    circle = robust_circle_fit(slice_points)
    if circle is None:
        dbh = 0.0
    else:
        dbh = 2.0 * circle[2]

    crown_boundary = alpha_shape(crown_points, alpha=1.7, seed_count=6000)
    if len(crown_boundary) < 3 or polygon_area(crown_boundary) <= 1.0:
        try:
            crown_sample = crown_points
            if len(crown_sample) > 12000:
                rng = np.random.default_rng(23)
                crown_sample = crown_sample[rng.choice(len(crown_sample), 12000, replace=False)]
            crown_hull = ConvexHull(crown_sample)
            crown_boundary = crown_sample[crown_hull.vertices]
        except Exception:
            crown_boundary = np.empty((0, 2), dtype=np.float64)
    crown_area = polygon_area(crown_boundary) if len(crown_boundary) >= 3 else 0.0

    stem = os.path.splitext(os.path.basename(args.laz))[0]
    out_csv = args.out_csv
    if args.out_csv == "output/Sam_TP_06_tree_metrics.csv":
        out_csv = os.path.join("output", f"{stem}_tree_metrics.csv")
    out_png = args.out_png
    if args.out_png == "output/Sam_TP_06_tree_metrics.png":
        out_png = os.path.join("output", f"{stem}_tree_metrics.png")

    metrics = {
        "laz": args.laz,
        "point_count": len(points),
        "ground_z_m": ground_z,
        "top_z_m": top_z,
        "height_m": height,
        "crown_ew_m": crown_ew,
        "crown_ns_m": crown_ns,
        "crown_max_diameter_m": crown_max,
        "crown_mean_diameter_m": crown_mean,
        "crown_area_m2": crown_area,
        "dbh_height_m": args.dbh_height,
        "dbh_m": dbh,
        "dbh_slice_points": len(slice_points),
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, "w", encoding="utf-8") as file:
        file.write("metric,value\n")
        for key, value in metrics.items():
            file.write(f"{key},{value}\n")

    render_report(
        out_png,
        points,
        ground_z,
        height,
        slice_z,
        slice_points,
        circle,
        crown_points,
        metrics,
    )

    print(f"Points lus : {len(points):,}".replace(",", " "))
    print(f"Sol Z: {ground_z:.3f} m | Sommet Z: {top_z:.3f} m")
    print(f"Hauteur estimée: {height:.2f} m")
    print(
        f"Houppier: E-O {crown_ew:.2f} m | "
        f"N-S {crown_ns:.2f} m | diamètre moyen {crown_mean:.2f} m"
    )
    print(
        f"DBH à {args.dbh_height:.2f} m au-dessus du sol: "
        f"{dbh:.3f} m ({dbh * 100:.1f} cm)"
    )
    print(f"Coupe transversale: {len(slice_points):,} points".replace(",", " "))
    print(f"Résultats CSV: {out_csv}")
    print(f"Figure PNG: {out_png}")


if __name__ == "__main__":
    main()
