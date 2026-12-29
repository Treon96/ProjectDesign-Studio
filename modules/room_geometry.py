"""Геометрия произвольных (непрямоугольных) помещений: полигоны, площадь, клампинг и контур из VGGT-облака."""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def _sanitize_polygon(pts: list[Any], min_pts: int = 3) -> list[list[float]]:
    out: list[list[float]] = []
    for p in pts or []:
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            x, z = float(p[0]), float(p[1])
        elif isinstance(p, dict) and "x" in p and ("z" in p or "y" in p):
            x = float(p["x"])
            z = float(p.get("z", p.get("y", 0.0)))
        else:
            continue
        if not (math.isfinite(x) and math.isfinite(z)):
            continue
        if out and math.hypot(x - out[-1][0], z - out[-1][1]) < 0.03:
            continue
        out.append([round(x, 3), round(z, 3)])
    if len(out) >= 2 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) < 0.03:
        out.pop()
    return out if len(out) >= min_pts else []


def _ensure_ccw(poly: list[list[float]]) -> list[list[float]]:
    """Гарантирует положительную (CCW) ориентацию вершин в плоскости (x, z)."""
    if len(poly) < 3:
        return poly
    s = 0.0
    n = len(poly)
    for i in range(n):
        x1, z1 = poly[i]
        x2, z2 = poly[(i + 1) % n]
        s += (x1 * z2 - x2 * z1)
    if s < 0.0:
        return list(reversed(poly))
    return poly


def build_room_polygon(
    shape: str,
    width_m: float,
    length_m: float,
    params: dict[str, Any] | None = None,
    custom_polygon: list[Any] | None = None,
) -> list[list[float]]:
    """
    Строит замкнутый CCW-полигон комнаты [(x, z), ...] в метрах.
    Поддерживаемые формы: rect, l_shape, niche, bay, rounded, custom.
    """
    W = max(1.0, float(width_m or 3.2))
    L = max(1.0, float(length_m or 4.2))
    sh = str(shape or "rect").strip().lower()
    pr = params or {}

    if sh == "custom":
        san = _sanitize_polygon(custom_polygon or [])
        if san:
            return _ensure_ccw(san)
        sh = "rect"

    if sh == "l_shape":
        cut_w = max(0.35, min(W * 0.65, float(pr.get("cut_w_m", W * 0.38))))
        cut_l = max(0.35, min(L * 0.65, float(pr.get("cut_l_m", L * 0.36))))
        corner = str(pr.get("corner", "ne")).lower()
        if corner == "nw":
            pts = [[cut_w, 0.0], [W, 0.0], [W, L], [0.0, L], [0.0, cut_l], [cut_w, cut_l]]
        elif corner == "sw":
            pts = [[0.0, 0.0], [W, 0.0], [W, L], [cut_w, L], [cut_w, L - cut_l], [0.0, L - cut_l]]
        elif corner == "se":
            pts = [[0.0, 0.0], [W, 0.0], [W, L - cut_l], [W - cut_w, L - cut_l], [W - cut_w, L], [0.0, L]]
        else:
            pts = [[0.0, 0.0], [W - cut_w, 0.0], [W - cut_w, cut_l], [W, cut_l], [W, L], [0.0, L]]
        return _ensure_ccw([[round(x, 3), round(z, 3)] for x, z in pts])

    if sh == "niche":
        nw = max(0.4, min(W * 0.6, float(pr.get("niche_w_m", W * 0.38))))
        nd = max(0.25, min(1.8, float(pr.get("niche_d_m", min(0.75, L * 0.2)))))
        x0 = (W - nw) * 0.5
        x1 = x0 + nw
        # Карман / ниша на дальней стене (z < 0 -> сдвигаем все z на +nd, чтобы координаты были >= 0)
        pts = [
            [0.0, nd],
            [x0, nd],
            [x0, 0.0],
            [x1, 0.0],
            [x1, nd],
            [W, nd],
            [W, L + nd],
            [0.0, L + nd],
        ]
        # Нормализуем по общей длине L, если пользователь задал габаритный L
        scale_z = L / (L + nd)
        return _ensure_ccw([[round(x, 3), round(z * scale_z, 3)] for x, z in pts])

    if sh == "bay":
        bw = max(0.6, min(W * 0.78, float(pr.get("bay_w_m", W * 0.58))))
        bd = max(0.25, min(1.6, float(pr.get("bay_d_m", min(0.85, L * 0.22)))))
        x0 = (W - bw) * 0.5
        x1 = x0 + bw
        in_l = max(0.8, L - bd)
        bevel = bw * 0.18
        pts = [
            [0.0, bd],
            [x0, bd],
            [x0 + bevel, 0.0],
            [x1 - bevel, 0.0],
            [x1, bd],
            [W, bd],
            [W, in_l + bd],
            [0.0, in_l + bd],
        ]
        return _ensure_ccw([[round(x, 3), round(z, 3)] for x, z in pts])

    if sh == "rounded":
        r = max(0.35, min(W * 0.45, L * 0.42, float(pr.get("radius_m", min(W, L) * 0.32))))
        segs = max(4, min(16, int(pr.get("segments", 8))))
        pts: list[list[float]] = [[0.0, L], [W, L], [W, r]]
        # Скругление дальней (северной) стены — два угла SE/NE->NW
        cx_r, cz_r = W - r, r
        for i in range(1, segs + 1):
            ang = 0.0 - (math.pi * 0.5) * (i / segs)
            pts.append([cx_r + r * math.cos(ang), cz_r + r * math.sin(ang)])
        cx_l, cz_l = r, r
        for i in range(0, segs + 1):
            ang = -math.pi * 0.5 - (math.pi * 0.5) * (i / segs)
            pts.append([cx_l + r * math.cos(ang), cz_l + r * math.sin(ang)])
        return _ensure_ccw([[round(x, 3), round(z, 3)] for x, z in pts])

    return [[0.0, 0.0], [round(W, 3), 0.0], [round(W, 3), round(L, 3)], [0.0, round(L, 3)]]


def get_effective_room_polygon(layout: dict[str, Any] | None) -> list[list[float]]:
    if not isinstance(layout, dict):
        return build_room_polygon("rect", 3.2, 4.2)
    W = float(layout.get("width_m", 3.2) or 3.2)
    L = float(layout.get("length_m", 4.2) or 4.2)
    sh = str(layout.get("room_shape", "rect") or "rect").lower()
    raw_poly = layout.get("room_polygon")
    if isinstance(raw_poly, list) and len(raw_poly) >= 3:
        san = _sanitize_polygon(raw_poly)
        if san:
            return _ensure_ccw(san)
    return build_room_polygon(sh, W, L, layout.get("shape_params"))


def polygon_area_m2(poly: list[list[float]]) -> float:
    """Формула Гаусса (Shoelace) для точной площади полигона в м²."""
    n = len(poly or [])
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, z1 = float(poly[i][0]), float(poly[i][1])
        x2, z2 = float(poly[(i + 1) % n][0]), float(poly[(i + 1) % n][1])
        s += x1 * z2 - x2 * z1
    return round(abs(s) * 0.5, 3)


def polygon_perimeter_m(poly: list[list[float]]) -> float:
    n = len(poly or [])
    if n < 2:
        return 0.0
    p = 0.0
    for i in range(n):
        x1, z1 = float(poly[i][0]), float(poly[i][1])
        x2, z2 = float(poly[(i + 1) % n][0]), float(poly[(i + 1) % n][1])
        p += math.hypot(x2 - x1, z2 - z1)
    return round(p, 3)


def polygon_bounds(poly: list[list[float]]) -> tuple[float, float, float, float]:
    """Возвращает (min_x, min_z, max_x, max_z)."""
    if not poly:
        return (0.0, 0.0, 3.2, 4.2)
    xs = [float(p[0]) for p in poly]
    zs = [float(p[1]) for p in poly]
    return (min(xs), min(zs), max(xs), max(zs))


def point_in_polygon(x: float, z: float, poly: list[list[float]]) -> bool:
    """Ray-casting проверка принадлежности точки замкнутому полигону."""
    n = len(poly or [])
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, zi = float(poly[i][0]), float(poly[i][1])
        xj, zj = float(poly[j][0]), float(poly[j][1])
        intersects = ((zi > z) != (zj > z)) and (
            x < (xj - xi) * (z - zi) / ((zj - zi) if abs(zj - zi) > 1e-9 else 1e-9) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def _closest_point_on_segment(px: float, pz: float, ax: float, az: float, bx: float, bz: float) -> tuple[float, float]:
    vx, vz = bx - ax, bz - az
    vv = vx * vx + vz * vz
    if vv < 1e-12:
        return ax, az
    t = max(0.0, min(1.0, ((px - ax) * vx + (pz - az) * vz) / vv))
    return ax + t * vx, az + t * vz


def clamp_point_to_polygon(x: float, z: float, poly: list[list[float]], inset_m: float = 0.0) -> tuple[float, float]:
    if not poly or len(poly) < 3:
        return x, z
    if point_in_polygon(x, z, poly):
        return x, z
    best_d = 1e18
    bx, bz = x, z
    n = len(poly)
    cx = sum(float(p[0]) for p in poly) / n
    cz = sum(float(p[1]) for p in poly) / n
    for i in range(n):
        ax, az = float(poly[i][0]), float(poly[i][1])
        px2, pz2 = float(poly[(i + 1) % n][0]), float(poly[(i + 1) % n][1])
        qx, qz = _closest_point_on_segment(x, z, ax, az, px2, pz2)
        d = math.hypot(qx - x, qz - z)
        if d < best_d:
            best_d = d
            bx, bz = qx, qz
    if inset_m > 0.0:
        dx, dz = cx - bx, cz - bz
        ln = math.hypot(dx, dz)
        if ln > 1e-6:
            bx += (dx / ln) * min(inset_m, ln * 0.5)
            bz += (dz / ln) * min(inset_m, ln * 0.5)
    return bx, bz


def clamp_aabb_to_polygon(
    x_min: float,
    z_min: float,
    eff_w: float,
    eff_d: float,
    poly: list[list[float]],
) -> tuple[float, float]:
    """Сдвигает AABB (x_min, z_min, eff_w, eff_d) внутрь ограничивающего полигона."""
    bx0, bz0, bx1, bz1 = polygon_bounds(poly)
    nx = max(bx0, min(max(bx0, bx1 - eff_w), x_min))
    nz = max(bz0, min(max(bz0, bz1 - eff_d), z_min))
    cx = nx + eff_w * 0.5
    cz = nz + eff_d * 0.5
    if not point_in_polygon(cx, cz, poly):
        ncx, ncz = clamp_point_to_polygon(cx, cz, poly, inset_m=min(eff_w, eff_d) * 0.35)
        nx = max(bx0, min(max(bx0, bx1 - eff_w), ncx - eff_w * 0.5))
        nz = max(bz0, min(max(bz0, bz1 - eff_d), ncz - eff_d * 0.5))
    return round(nx, 3), round(nz, 3)


def extract_room_polygon_from_pointcloud(
    points_xyz: np.ndarray,
    width_m: float,
    length_m: float,
    height_m: float = 2.7,
) -> tuple[str, list[list[float]]]:
    """
    Пытается выделить непрямоугольный контур комнаты из 3D-облака VGGT (срез по высоте 0.6..2.1 м).
    Возвращает (shape_name, polygon_xz) в локальных координатах [0..width_m] x [0..length_m].
    Если контур близок к прямоугольнику (fill_ratio >= 0.86), возвращает ('rect', rect_poly).
    """
    rect_poly = build_room_polygon("rect", width_m, length_m)
    try:
        import cv2

        pts = np.asarray(points_xyz, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[0] < 120 or pts.shape[1] < 3:
            return "rect", rect_poly
        # Фильтруем точки стен на уровне 0.55..2.15 м, убирая пол/потолок
        mask_y = (pts[:, 1] >= max(0.3, height_m * 0.18)) & (pts[:, 1] <= min(height_m - 0.25, height_m * 0.85))
        wall_pts = pts[mask_y]
        if wall_pts.shape[0] < 80:
            wall_pts = pts
        xs = wall_pts[:, 0]
        zs = wall_pts[:, 2]
        x0, x1 = float(np.percentile(xs, 2)), float(np.percentile(xs, 98))
        z0, z1 = float(np.percentile(zs, 2)), float(np.percentile(zs, 98))
        if (x1 - x0) < 0.8 or (z1 - z0) < 0.8:
            return "rect", rect_poly

        grid = 64
        pad = 4
        canvas = np.zeros((grid + pad * 2, grid + pad * 2), dtype=np.uint8)
        ix = np.clip(((xs - x0) / max(1e-4, x1 - x0) * (grid - 1)).astype(np.int32) + pad, 0, grid + pad * 2 - 1)
        iz = np.clip(((zs - z0) / max(1e-4, z1 - z0) * (grid - 1)).astype(np.int32) + pad, 0, grid + pad * 2 - 1)
        canvas[iz, ix] = 255
        kernel = np.ones((5, 5), dtype=np.uint8)
        closed = cv2.morphologyEx(canvas, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return "rect", rect_poly
        main_cnt = max(contours, key=cv2.contourArea)
        cnt_area = float(cv2.contourArea(main_cnt))
        _, _, bw, bh = cv2.boundingRect(main_cnt)
        bbox_area = float(max(1, bw * bh))
        fill_ratio = cnt_area / bbox_area
        if fill_ratio >= 0.86 or fill_ratio < 0.35:
            return "rect", rect_poly

        peri = float(cv2.arcLength(main_cnt, True))
        approx = cv2.approxPolyDP(main_cnt, 0.045 * peri, True)
        if approx is None or len(approx) < 5 or len(approx) > 14:
            return "rect", rect_poly

        bx0, bz0, bx1, bz1 = float(approx[:, 0, 0].min()), float(approx[:, 0, 1].min()), float(approx[:, 0, 0].max()), float(approx[:, 0, 1].max())
        span_x = max(1e-4, bx1 - bx0)
        span_z = max(1e-4, bz1 - bz0)
        poly = [
            [
                round(((float(p[0][0]) - bx0) / span_x) * float(width_m), 3),
                round(((float(p[0][1]) - bz0) / span_z) * float(length_m), 3),
            ]
            for p in approx
        ]
        poly = _ensure_ccw(_sanitize_polygon(poly, min_pts=5))
        if not poly:
            return "rect", rect_poly
        shape_name = "l_shape" if len(poly) == 6 else ("rounded" if len(poly) >= 9 else "custom")
        return shape_name, poly
    except Exception:
        return "rect", rect_poly
