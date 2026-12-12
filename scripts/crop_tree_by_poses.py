#!/usr/bin/env python3
"""
Supprime automatiquement les éléments environnants autour de l'arbre cible
en se basant sur la géométrie des poses caméras géoréférencées (images.txt) :
  1. Triangulation du centre cible par intersection aux moindres carrés des axes optiques caméras
  2. Enveloppe radiale des poses R_cam(θ) : filtrage hors orbite avec marge de retrait
  3. Segmentation par composante connexe 3D (voxels 0,25 m) ancrée sur le tronc au-dessus du sol
     + conservation du collet/base du tronc jusqu'au sol
  4. Export direct du nuage nettoyé en LAZ (EPSG:2154, RGB 16 bits) + figure comparative Avant/Après

Usage:
    python scripts/crop_tree_by_poses.py --dataset trees/Red_FE_08
"""

import argparse
import math
import os
import subprocess
from collections import deque

from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------------------
# Géodésie & géométrie
# ---------------------------------------------------------------------------

def qvec2rotmat(qw, qx, qy, qz):
    return [
        [1 - 2 * qy * qy - 2 * qz * qz, 2 * qx * qy - 2 * qz * qw, 2 * qx * qz + 2 * qy * qw],
        [2 * qx * qy + 2 * qz * qw, 1 - 2 * qx * qx - 2 * qz * qz, 2 * qy * qz - 2 * qx * qw],
        [2 * qx * qz - 2 * qy * qw, 2 * qy * qz + 2 * qx * qw, 1 - 2 * qx * qx - 2 * qy * qy],
    ]


def mat3_T_vec(R, v):
    return [
        R[0][0] * v[0] + R[1][0] * v[1] + R[2][0] * v[2],
        R[0][1] * v[0] + R[1][1] * v[1] + R[2][1] * v[2],
        R[0][2] * v[0] + R[1][2] * v[1] + R[2][2] * v[2],
    ]


def mat3_vec(M, v):
    return [
        M[0][0] * v[0] + M[0][1] * v[1] + M[0][2] * v[2],
        M[1][0] * v[0] + M[1][1] * v[1] + M[1][2] * v[2],
        M[2][0] * v[0] + M[2][1] * v[1] + M[2][2] * v[2],
    ]


def ecef_to_wgs84(x, y, z):
    a = 6378137.0
    f = 1.0 / 298.257223563
    b = a * (1.0 - f)
    e2 = 2.0 * f - f * f
    ep2 = (a * a - b * b) / (b * b)
    p = math.hypot(x, y)
    lon = math.atan2(y, x)
    th = math.atan2(z * a, p * b)
    st, ct = math.sin(th), math.cos(th)
    lat = math.atan2(z + ep2 * b * st * st * st, p - e2 * a * ct * ct * ct)
    sl = math.sin(lat)
    N = a / math.sqrt(1.0 - e2 * sl * sl)
    return math.degrees(lat), math.degrees(lon), p / math.cos(lat) - N


def ecef_to_enu_mat(lat0_deg, lon0_deg):
    la, lo = math.radians(lat0_deg), math.radians(lon0_deg)
    sl, cl, so, co = math.sin(la), math.cos(la), math.sin(lo), math.cos(lo)
    return [[-so, co, 0.0], [-sl * co, -sl * so, cl], [cl * co, cl * so, sl]]


def wgs84_to_lambert93(lat_deg, lon_deg):
    a = 6378137.0
    f = 1.0 / 298.257222101
    e = math.sqrt(2.0 * f - f * f)
    phi0, phi1, phi2, lam0 = map(math.radians, (46.5, 44.0, 49.0, 3.0))
    X0, Y0 = 700000.0, 6600000.0

    def iso_lat(phi):
        s = e * math.sin(phi)
        return math.log(math.tan(math.pi / 4.0 + phi / 2.0) * ((1.0 - s) / (1.0 + s)) ** (e / 2.0))

    def gn(phi):
        return math.cos(phi) / math.sqrt(1.0 - (e * math.sin(phi)) ** 2)

    L1, L2, L0 = iso_lat(phi1), iso_lat(phi2), iso_lat(phi0)
    n = math.log(gn(phi2) / gn(phi1)) / (L1 - L2)
    C = (a * gn(phi1) / n) * math.exp(n * L1)
    Xs, Ys = X0, Y0 + C * math.exp(-n * L0)
    phi, lam = math.radians(lat_deg), math.radians(lon_deg)
    R = C * math.exp(-n * iso_lat(phi))
    gamma = n * (lam - lam0)
    return Xs + R * math.sin(gamma), Ys - R * math.cos(gamma)


def load_font(name: str, size: int):
    for d in (r"C:\Windows\Fonts", "/usr/share/fonts/truetype/dejavu"):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Filtrage basé sur les poses caméras
# ---------------------------------------------------------------------------

def compute_pose_envelope(images_txt: str, n_sectors: int = 36):
    """Calcule le centre cible (intersection des rayons optiques) et le rayon orbital R_cam(θ)."""
    cams_ecef = []
    rays_ecef = []
    cam_order = []
    lines = [l.strip() for l in open(images_txt, encoding="utf-8") if not l.startswith("#") and l.strip()]
    for i in range(0, len(lines), 2):
        p = lines[i].split()
        qw, qx, qy, qz = map(float, p[1:5])
        tx, ty, tz = map(float, p[5:8])
        im_name = p[9]
        try:
            idx_num = int(im_name.split("-")[1].split(".")[0])
        except Exception:
            idx_num = i
        R = qvec2rotmat(qw, qx, qy, qz)
        cam_order.append((idx_num, mat3_T_vec(R, [-tx, -ty, -tz]), mat3_T_vec(R, [0.0, 0.0, 1.0])))
    cam_order.sort(key=lambda x: x[0])
    cams_ecef = [x[1] for x in cam_order]
    rays_ecef = [x[2] for x in cam_order]

    cx0 = sum(c[0] for c in cams_ecef) / len(cams_ecef)
    cy0 = sum(c[1] for c in cams_ecef) / len(cams_ecef)
    cz0 = sum(c[2] for c in cams_ecef) / len(cams_ecef)
    lat0, lon0, _ = ecef_to_wgs84(cx0, cy0, cz0)
    M_enu = ecef_to_enu_mat(lat0, lon0)

    cams_enu = [mat3_vec(M_enu, [c[0] - cx0, c[1] - cy0, c[2] - cz0]) for c in cams_ecef]
    rays_enu = [mat3_vec(M_enu, d) for d in rays_ecef]

    # Intersection 2D aux moindres carrés des axes optiques caméras -> centre arbre
    A00 = A01 = A11 = b0 = b1 = 0.0
    for c, d in zip(cams_enu, rays_enu):
        dh = math.hypot(d[0], d[1])
        if dh < 1e-6:
            continue
        nx, ny = -d[1] / dh, d[0] / dh
        rhs = nx * c[0] + ny * c[1]
        A00 += nx * nx
        A01 += nx * ny
        A11 += ny * ny
        b0 += nx * rhs
        b1 += ny * rhs
    det = A00 * A11 - A01 * A01
    tx_c = (A11 * b0 - A01 * b1) / det
    ty_c = (A00 * b1 - A01 * b0) / det

    # Rayon orbital angulaire R_cam(θ) découpé en secteurs angulaires
    sec_vals = [[] for _ in range(n_sectors)]
    cams_rel = []
    for c in cams_enu:
        e, n, u = c[0] - tx_c, c[1] - ty_c, c[2]
        r = math.hypot(e, n)
        ang = math.atan2(n, e) % (2.0 * math.pi)
        si = min(n_sectors - 1, int(ang / (2.0 * math.pi) * n_sectors))
        sec_vals[si].append(r)
        cams_rel.append((e, n, u))

    global_mean_r = sum(math.hypot(c[0], c[1]) for c in cams_rel) / len(cams_rel)
    r_sector = []
    for si in range(n_sectors):
        if sec_vals[si]:
            r_sector.append(min(sec_vals[si]))
        else:
            r_sector.append(global_mean_r)
    # Lissage léger circulaire (moyenne sur 3 secteurs voisins)
    r_smooth = [
        (r_sector[(i - 1) % n_sectors] + r_sector[i] + r_sector[(i + 1) % n_sectors]) / 3.0
        for i in range(n_sectors)
    ]

    return (cx0, cy0, cz0), M_enu, (tx_c, ty_c), cams_rel, r_smooth


def main():
    parser = argparse.ArgumentParser(description="Isolation automatique de l'arbre basée sur les poses caméras.")
    parser.add_argument("--dataset", default="trees/Red_FE_08", help="Dossier dataset COLMAP")
    parser.add_argument("--margin-m", type=float, default=2.2, help="Marge de retrait vers l'intérieur des poses (m)")
    parser.add_argument("--max-ratio", type=float, default=0.76, help="Ratio maximal r / R_cam(θ) conservé")
    parser.add_argument("--voxel", type=float, default=0.25, help="Taille des voxels 3D pour composante connexe (m)")
    parser.add_argument("--ground-cut", type=float, default=0.35, help="Hauteur au-dessus du sol pour isoler le tronc (m)")
    parser.add_argument("--keep-ground-r", type=float, default=0.9, help="Rayon conservé autour du pied de tronc jusqu'au sol (m)")
    parser.add_argument("--crs", type=int, default=2154, help="Code EPSG de sortie")
    args = parser.parse_args()

    folder_name = os.path.basename(os.path.normpath(args.dataset))
    images_txt = os.path.join(args.dataset, "ecef_txt", "images.txt")
    points_txt = os.path.join(args.dataset, "ecef_txt", "points3D.txt")

    origin_ecef, M_enu, (tx_c, ty_c), cams_rel, r_smooth = compute_pose_envelope(images_txt)
    n_sec = len(r_smooth)
    r_cam_mean = sum(math.hypot(c[0], c[1]) for c in cams_rel) / len(cams_rel)
    print(f"Poses caméras : {len(cams_rel)} | Rayon moyen autour du centre optique : {r_cam_mean:.2f} m")

    # 1) Chargement & Filtre géométrique 1 (intérieur de l'enveloppe des poses)
    cand_pts = []     # (e_rel, n_rel, u, x_ecef, y_ecef, z_ecef, r, g, b)
    before_vis = []   # sous-échantillon avant filtrage (1/4)
    z_near_trunk = []
    n_total = 0

    cx0, cy0, cz0 = origin_ecef
    with open(points_txt, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            n_total += 1
            p = line.split()
            x, y, z = float(p[1]), float(p[2]), float(p[3])
            cr, cg, cb = int(p[4]), int(p[5]), int(p[6])
            e0, n0, u = mat3_vec(M_enu, [x - cx0, y - cy0, z - cz0])
            e, n = e0 - tx_c, n0 - ty_c

            if n_total % 4 == 0 and abs(e) <= 16.0 and abs(n) <= 16.0 and -4.0 <= u <= 22.0:
                before_vis.append((e, n, u, cr, cg, cb))

            r = math.hypot(e, n)
            ang = math.atan2(n, e) % (2.0 * math.pi)
            si = min(n_sec - 1, int(ang / (2.0 * math.pi) * n_sec))
            r_lim = min(r_smooth[si] - args.margin_m, r_smooth[si] * args.max_ratio)

            if r <= r_lim and -4.0 <= u <= 24.0:
                cand_pts.append((e, n, u, x, y, z, cr, cg, cb))
                if r <= 2.5:
                    z_near_trunk.append(u)

    z_near_trunk.sort()
    z_ground = z_near_trunk[int(0.03 * len(z_near_trunk))] if z_near_trunk else -2.0
    print(f"Points bruts : {n_total:,} -> Après filtre enveloppe poses : {len(cand_pts):,} (Z_sol = {z_ground:+.2f} m)".replace(",", " "))

    # 2) Filtre 2 : Composante connexe 3D (voxels) ancrée sur le tronc (au-dessus du sol)
    vs = args.voxel
    vox_counts = {}
    for idx, pt in enumerate(cand_pts):
        e, n, u = pt[0], pt[1], pt[2]
        if u > z_ground + args.ground_cut:
            key = (int(math.floor(e / vs)), int(math.floor(n / vs)), int(math.floor((u - z_ground) / vs)))
            vox_counts[key] = vox_counts.get(key, 0) + 1

    # Filtre les voxels isolés de bruit (ex. < 2 points)
    valid_vox = {k for k, cnt in vox_counts.items() if cnt >= 2}

    # Trouve les voxels "graines" du tronc (rayon <= 2.0 m autour du centre optique, hauteur 1.0 à 4.0 m)
    seed_vox = [
        k for k in valid_vox
        if math.hypot((k[0] + 0.5) * vs, (k[1] + 0.5) * vs) <= 2.0
        and 1.0 <= (k[2] + 0.5) * vs <= 4.0
    ]
    if not seed_vox:
        raise RuntimeError("Aucun voxel tronc trouvé autour du centre des poses !")

    # BFS 26-connexe à partir du tronc
    visited = set(seed_vox)
    q = deque(seed_vox)
    offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)]
    while q:
        vx, vy, vz = q.popleft()
        for dx, dy, dz in offsets:
            nb = (vx + dx, vy + dy, vz + dz)
            if nb in valid_vox and nb not in visited:
                visited.add(nb)
                q.append(nb)

    # Estimation du centre précis du tronc à h = 0,5..2,5 m (pour garder le pied de tronc jusqu'au sol)
    trunk_es = [(k[0] + 0.5) * vs for k in visited if 0.5 <= (k[2] + 0.5) * vs <= 2.5]
    trunk_ns = [(k[1] + 0.5) * vs for k in visited if 0.5 <= (k[2] + 0.5) * vs <= 2.5]
    te_c = sum(trunk_es) / len(trunk_es) if trunk_es else 0.0
    tn_c = sum(trunk_ns) / len(trunk_ns) if trunk_ns else 0.0
    print(f"Centre exact du tronc détecté : E={te_c:+.2f} m, N={tn_c:+.2f} m | Voxels arbre : {len(visited):,}".replace(",", " "))

    # Sélection finale des points de l'arbre isolé
    kept_pts = []
    for pt in cand_pts:
        e, n, u = pt[0], pt[1], pt[2]
        if u > z_ground + args.ground_cut:
            key = (int(math.floor(e / vs)), int(math.floor(n / vs)), int(math.floor((u - z_ground) / vs)))
            if key in visited:
                kept_pts.append(pt)
        elif u >= z_ground - 0.10:
            # Conserve uniquement le pied du tronc / collet (supprime buissons/voitures/trottoirs)
            if math.hypot(e - te_c, n - tn_c) <= args.keep_ground_r:
                kept_pts.append(pt)

    pct_removed = 100.0 * (1.0 - len(kept_pts) / n_total)
    print(f"Arbre isolé conservé : {len(kept_pts):,} points ({100 - pct_removed:.1f} %) — {pct_removed:.1f} % d'éléments environnants supprimés".replace(",", " "))

    # 3) Export direct en LAZ (EPSG:2154, RGB 16 bits)
    tmp_txt = os.path.join(args.dataset, "ecef_txt", f"{folder_name}_{args.crs}_isolated_tmp.txt")
    out_laz = os.path.abspath(os.path.join("output", "pcd", "laz", f"{folder_name}_{args.crs}_isolated.laz"))
    os.makedirs(os.path.dirname(out_laz), exist_ok=True)
    with open(tmp_txt, "w", encoding="utf-8") as fout:
        for e, n, u, x, y, z, cr, cg, cb in kept_pts:
            lat, lon, h_ell = ecef_to_wgs84(x, y, z)
            lx, ly = wgs84_to_lambert93(lat, lon)
            fout.write(f"{lx:.4f} {ly:.4f} {h_ell:.4f} {cr} {cg} {cb}\n")

    subprocess.run([
        "txt2las64", "-i", tmp_txt,
        "-parse", "xyzRGB", "-scale_rgb_up",
        "-set_scale", "0.001", "0.001", "0.001",
        "-epsg", str(args.crs),
        "-o", out_laz,
    ], check=True)
    os.remove(tmp_txt)
    laz_mb = os.path.getsize(out_laz) / (1024 * 1024)
    print(f"LAZ arbre isolé enregistré : {out_laz} ({laz_mb:.2f} Mo)")

    # 4) Figure comparative Avant / Après (300 DPI)
    S = 2
    W_out, H_out = 2400, 1420
    W, H = W_out * S, H_out * S
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_title = load_font("segoeuib.ttf", 33 * S)
    f_sub = load_font("segoeui.ttf", 19 * S)
    f_pt = load_font("segoeuib.ttf", 23 * S)
    f_small = load_font("segoeui.ttf", 16 * S)
    f_small_b = load_font("segoeuib.ttf", 16 * S)

    C_DARK = (24, 30, 38)
    C_MUTED = (88, 100, 112)
    C_BLUE = (24, 96, 174)
    C_RED = (208, 48, 42)
    C_GREEN = (38, 130, 62)
    C_BORDER = (172, 184, 194)

    M = 32 * S
    HDR_H = 96 * S
    draw.text((M, M + 12 * S), "Isolation automatique de l'arbre", font=f_title, fill=C_DARK)
    draw.text(
        (M, M + 56 * S),
        f"{folder_name} : Brut {n_total:,} pts : Isolé {len(kept_pts):,} pts ({pct_removed:.1f} % supprimés)".replace(",", " "),
        font=f_sub,
        fill=C_MUTED,
    )

    TOP = M + HDR_H + 22 * S
    BOT = H - M
    GAP = 24 * S
    COL_W = (W - 2 * M - GAP) // 2
    ROW_H = (BOT - TOP - GAP) // 2

    boxes = [
        (M, TOP, M + COL_W, TOP + ROW_H),
        (M + COL_W + GAP, TOP, W - M, TOP + ROW_H),
        (M, TOP + ROW_H + GAP, M + COL_W, BOT),
        (M + COL_W + GAP, TOP + ROW_H + GAP, W - M, BOT),
    ]
    for b in boxes:
        draw.rounded_rectangle(b, radius=12 * S, fill=(252, 253, 254), outline=C_BORDER, width=2 * S)

    # Prépare les nuages après filtrage pour affichage (1/2 -> très net)
    after_vis = [(pt[0], pt[1], pt[2], pt[6], pt[7], pt[8]) for i, pt in enumerate(kept_pts) if i % 2 == 0]
    zs_kept = sorted(pt[2] - z_ground for pt in kept_pts)
    h_iso = zs_kept[int(0.995 * len(zs_kept))] if zs_kept else 12.0

    # --- Panneaux haut : Vues en plan (Avant / Après) ---
    def draw_plan(box, title, pts_list, show_env=True, accent=C_RED):
        x0, y0, x1, y1 = box
        draw.text((x0 + 20 * S, y0 + 12 * S), title, font=f_pt, fill=C_DARK)
        side = min(x1 - x0 - 80 * S, y1 - y0 - 84 * S)
        px0 = int((x0 + x1 - side) / 2)
        py0 = y0 + 50 * S
        px1, py1 = px0 + side, py0 + side
        pcx, pcy = (px0 + px1) / 2, (py0 + py1) / 2
        lim = 15.0
        sc = (side / 2 - 8 * S) / lim
        draw.rectangle([px0, py0, px1, py1], fill=(246, 248, 250), outline=(170, 180, 190), width=2 * S)

        pts_s = sorted(pts_list, key=lambda t: t[2])
        for e, n, u, cr, cg, cb in pts_s:
            if abs(e) > lim or abs(n) > lim:
                continue
            ix, iy = int(pcx + e * sc), int(pcy - n * sc)
            draw.rectangle([ix - 1, iy - 1, ix + 1, iy + 1], fill=(cr, cg, cb))

        # Poses caméras en bleu
        cpix = [(pcx + c[0] * sc, pcy - c[1] * sc) for c in cams_rel]
        draw.line(cpix, fill=C_BLUE, width=3 * S, joint="curve")

        # Polygone d'enveloppe de découpe en vert pointillé
        if show_env:
            env_pix = []
            for si in range(n_sec + 1):
                ang = (si % n_sec + 0.5) / n_sec * 2.0 * math.pi
                r_lim = min(r_smooth[si % n_sec] - args.margin_m, r_smooth[si % n_sec] * args.max_ratio)
                env_pix.append((pcx + math.cos(ang) * r_lim * sc, pcy - math.sin(ang) * r_lim * sc))
            draw.line(env_pix, fill=C_GREEN, width=3 * S)

        # Légende compacte en bas
        draw.text((px0, py1 + 8 * S), "Bleu : poses caméras (159)   •   Vert : limite radiale de découpe R_cam(θ)", font=f_small, fill=C_MUTED)

    draw_plan(boxes[0], f"(A) AVANT - Vue de dessus ({n_total:,} pts)".replace(",", " "), before_vis, show_env=True)
    draw_plan(boxes[1], f"(B) APRÈS - Arbre isolé ({len(kept_pts):,} pts)".replace(",", " "), after_vis, show_env=True)

    # --- Panneaux bas : Coupes verticales isométriques (Avant / Après) ---
    def draw_elev(box, title, pts_list):
        x0, y0, x1, y1 = box
        draw.text((x0 + 20 * S, y0 + 12 * S), title, font=f_pt, fill=C_DARK)
        px0, py0 = x0 + 76 * S, y0 + 50 * S
        px1, py1 = x1 - 24 * S, y1 - 44 * S
        draw.rectangle([px0, py0, px1, py1], fill=(246, 248, 250), outline=(170, 180, 190), width=2 * S)

        zmin, zmax = -0.6, max(14.5, h_iso + 1.5)
        sc = (py1 - py0 - 14 * S) / (zmax - zmin)
        ecx = (px0 + px1) / 2
        half_e = ((px1 - px0) / 2 - 10 * S) / sc

        def to_px(ev, zr):
            return ecx + ev * sc, py1 - 6 * S - (zr - zmin) * sc

        for zv in (0, 5, 10, 15):
            if zv <= zmax:
                _, gy = to_px(0, zv)
                draw.line([(px0, gy), (px1, gy)], fill=(224, 230, 236), width=1 * S)
                lbl = f"{zv} m"
                bb = draw.textbbox((0, 0), lbl, font=f_small)
                draw.text((px0 - (bb[2] - bb[0]) - 8 * S, gy - (bb[3] - bb[1]) / 2 - 2 * S), lbl, font=f_small, fill=C_DARK)

        pts_s = sorted(pts_list, key=lambda t: t[1])
        for e, n, u, cr, cg, cb in pts_s:
            zr = u - z_ground
            if abs(e) > half_e or zr < zmin or zr > zmax:
                continue
            ix, iy = to_px(e, zr)
            draw.rectangle([ix - 1, iy - 1, ix + 1, iy + 1], fill=(cr, cg, cb))

        draw.text((ecx - 110 * S, py1 + 10 * S), f"Coupe verticale Est–Hauteur (échelle 1:1 • H ≈ {h_iso:.1f} m)", font=f_small, fill=C_MUTED)

    draw_elev(boxes[2], "(C) AVANT - Vue en face (sol, voitures, façades inclus)", before_vis)
    draw_elev(boxes[3], "(D) APRÈS - arbre isolé seul (LAZ nettoyé)", after_vis)

    final_img = img.resize((W_out, H_out), Image.LANCZOS)
    out_png = f"output/{folder_name}_isolation_poses_rapport.png"
    final_img.save(out_png, format="PNG", dpi=(300, 300))
    print(f"Figure Avant/Après enregistrée : {out_png} ({W_out}x{H_out} px, 300 DPI)")


if __name__ == "__main__":
    main()
