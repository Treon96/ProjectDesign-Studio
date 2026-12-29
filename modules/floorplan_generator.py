"""
Динамический CAD-генератор 2D-планировок помещений (масштабный чертёж PNG).
Поддерживает:
  - реальные пропорции стен (ширина x длина) и произвольные полигональные контуры (Г-форма, ниша, эркер, скругление, custom),
  - корректный расчёт поворота (`rot_deg`), глубины (`d_m` / `l_m`) и клампинга мебели строго внутрь стен,
  - русские подписи мебели, читаемые цвета и чистый штамп без спецсимволов (□) и «Авто (определить...)».
"""
from __future__ import annotations

import io
import math
from PIL import Image, ImageDraw, ImageFont

from modules.room_geometry import (
    clamp_aabb_to_polygon,
    get_effective_room_polygon,
    point_in_polygon,
    polygon_area_m2,
    polygon_bounds,
)


_KIND_RU_LABELS: dict[str, str] = {
    "sofa": "Диван",
    "sofa_corner": "Угл. диван",
    "armchair": "Кресло",
    "coffee_table": "Журн. столик",
    "round_table": "Кругл. стол",
    "dining_table": "Обед. стол",
    "desk": "Рабочий стол",
    "chair": "Стул",
    "office_chair": "Раб. кресло",
    "bed": "Кровать",
    "nightstand": "Тумба",
    "dresser": "Комод",
    "cabinet": "Шкаф",
    "wardrobe_sliding": "Шкаф-купе",
    "bookshelf": "Стеллаж",
    "tv_console": "ТВ-тумба",
    "kitchen": "Кухня",
    "kitchen_island": "Остров",
    "fridge": "Холодильник",
    "washer": "Стиральная",
    "bathtub": "Ванна",
    "vanity": "Раковина",
    "toilet": "Унитаз",
    "plant": "Растение",
    "lamp": "Торшер",
    "arc_lamp": "Торшер-дуга",
    "chandelier": "Люстра",
    "light_spot": "Спот",
    "mirror": "Зеркало",
    "wall_art": "Картина",
    "curtains": "Шторы",
    "pouf": "Пуф",
    "rug": "Ковёр",
    "door": "Дверь",
}

_KIND_DEFAULT_COLOR: dict[str, str] = {
    "sofa": "#94A3B8",
    "sofa_corner": "#94A3B8",
    "armchair": "#CBD5E1",
    "bed": "#E2E8F0",
    "cabinet": "#D6CFC2",
    "wardrobe_sliding": "#CBD5E1",
    "dresser": "#C4A882",
    "nightstand": "#C4A882",
    "coffee_table": "#D4B996",
    "dining_table": "#D4B996",
    "round_table": "#D4B996",
    "desk": "#CBD5E1",
    "chair": "#E2E8F0",
    "pouf": "#D6D3D1",
    "rug": "#F1F5F9",
    "plant": "#86EFAC",
    "door": "#92400E",
    "curtains": "#E2E8F0",
    "chandelier": "#FDE68A",
    "light_spot": "#FEF08A",
}


def _clean_text(text: str) -> str:
    txt = str(text or "")
    for bad in ("✨", "★", "⭐", "📐", "🛋️", "🛋", "📷", "📸"):
        txt = txt.replace(bad, "")
    out = []
    for ch in txt:
        cp = ord(ch)
        if cp >= 0x1F000 or (0x2600 <= cp <= 0x27BF and cp not in (0x00D7,)):
            continue
        out.append(ch)
    cleaned = "".join(out)
    while "  " in cleaned:
        cleaned = cleaned.replace("  ", " ")
    return cleaned.strip()


def _resolve_room_label(room_type: str, items: list[dict] | None = None) -> str:
    raw = _clean_text(room_type)
    low = raw.lower()
    if raw and not low.startswith("авто") and "определить по фото" not in low:
        return raw.split("(")[0].strip() or "Помещение"
    kinds = {str(it.get("kind", "")).lower() for it in (items or [])}
    if "bed" in kinds:
        return "Спальня"
    if "bathtub" in kinds or "toilet" in kinds or "vanity" in kinds:
        return "Ванная комната"
    if "kitchen" in kinds or "fridge" in kinds:
        return "Кухня"
    if "desk" in kinds and "sofa" not in kinds:
        return "Кабинет"
    if "sofa" in kinds or "sofa_corner" in kinds or "tv_console" in kinds:
        return "Гостиная"
    return "Жилое помещение"


def _get_font(size: int, bold: bool = False):
    try:
        path = "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def _is_dark_hex(hex_col: str) -> bool:
    s = str(hex_col or "").strip().lstrip("#")
    if len(s) != 6:
        return False
    try:
        r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        return lum < 125.0
    except Exception:
        return False


def _draw_wall_hatching(draw: ImageDraw.ImageDraw, x1: int, y1: int, x2: int, y2: int, step: int = 10, width: int = 1):
    """Рисует диагональную конструктивную штриховку строго внутри прямоугольника стены."""
    w = x2 - x1
    h = y2 - y1
    for offset in range(-h, w + h, max(4, step)):
        p1x = x1 + offset
        pts = []
        if x1 <= p1x <= x2:
            pts.append((p1x, y1))
        bx = p1x - h
        if x1 <= bx <= x2:
            pts.append((bx, y2))
        ly = y1 + (p1x - x1)
        if y1 < ly < y2:
            pts.append((x1, ly))
        ry = y1 + (p1x - x2)
        if y1 < ry < y2:
            pts.append((x2, ry))
        if len(pts) >= 2:
            draw.line([pts[0], pts[1]], fill="#64748B", width=width)


def _draw_window_and_radiator(draw, rx1, ry1, rx2, ry2, wt, wall_side: str, f_micro, panoramic: bool = False, S: int = 1):
    """Отрисовывает оконный блок (стандартный или панорамный) на заданной стене."""
    rw, rh = rx2 - rx1, ry2 - ry1
    ratio = 0.84 if panoramic else 0.56
    win_label = "Панорамное окно" if panoramic else "Оконный блок"
    side = str(wall_side or "Сверху").lower()
    lw = max(1, 2 * S)
    w1 = max(1, S)
    pad = 10 * S
    sill = 7 * S
    off2 = 2 * S
    if "справ" in side or "вост" in side:
        win_h = int(rh * ratio)
        wy1 = ry1 + (rh - win_h) // 2
        wy2 = wy1 + win_h
        draw.rectangle([rx2, wy1, rx2 + wt - 1, wy2], fill="#FFFFFF")
        draw.rectangle([rx2 - sill, wy1 - pad, rx2 + off2, wy2 + pad], fill="#E2E8F0", outline="#64748B", width=w1)
        draw.rectangle([rx2 + off2, wy1, rx2 + wt - off2, wy2], fill="#E0F2FE", outline="#0284C7", width=lw)
        draw.line([(rx2 + wt // 2, wy1), (rx2 + wt // 2, wy2)], fill="#38BDF8", width=lw)
        draw.line([(rx2 + off2, (wy1 + wy2) // 2), (rx2 + wt - off2, (wy1 + wy2) // 2)], fill="#0284C7", width=lw)
        draw.text((rx2 + wt + 6 * S, wy1 + win_h // 2 - 6 * S), "Окно" if not panoramic else "Панорама", fill="#0369A1", font=f_micro)
    elif "слев" in side or "запад" in side:
        win_h = int(rh * ratio)
        wy1 = ry1 + (rh - win_h) // 2
        wy2 = wy1 + win_h
        draw.rectangle([rx1 - wt + 1, wy1, rx1, wy2], fill="#FFFFFF")
        draw.rectangle([rx1 - off2, wy1 - pad, rx1 + sill, wy2 + pad], fill="#E2E8F0", outline="#64748B", width=w1)
        draw.rectangle([rx1 - wt + off2, wy1, rx1 - off2, wy2], fill="#E0F2FE", outline="#0284C7", width=lw)
        draw.line([(rx1 - wt // 2, wy1), (rx1 - wt // 2, wy2)], fill="#38BDF8", width=lw)
        draw.line([(rx1 - wt + off2, (wy1 + wy2) // 2), (rx1 - off2, (wy1 + wy2) // 2)], fill="#0284C7", width=lw)
        lbl_txt = "Окно" if not panoramic else "Панорама"
        draw.text((rx1 + 8 * S, max(ry1 + 6 * S, wy1 + win_h // 2 - 6 * S)), lbl_txt, fill="#0369A1", font=f_micro)
    elif "сниз" in side or "юг" in side:
        win_w = int(rw * ratio)
        wx1 = rx1 + (rw - win_w) // 2
        wx2 = wx1 + win_w
        draw.rectangle([wx1, ry2, wx2, ry2 + wt - 1], fill="#FFFFFF")
        draw.rectangle([wx1 - pad, ry2 - sill, wx2 + pad, ry2 + off2], fill="#E2E8F0", outline="#64748B", width=w1)
        draw.rectangle([wx1, ry2 + off2, wx2, ry2 + wt - off2], fill="#E0F2FE", outline="#0284C7", width=lw)
        draw.line([(wx1, ry2 + wt // 2), (wx2, ry2 + wt // 2)], fill="#38BDF8", width=lw)
    else:  # Сверху (Север)
        win_w = int(rw * ratio)
        wx1 = rx1 + (rw - win_w) // 2
        wx2 = wx1 + win_w
        draw.rectangle([wx1, ry1 - wt + 1, wx2, ry1], fill="#FFFFFF")
        draw.rectangle([wx1 - pad, ry1 - off2, wx2 + pad, ry1 + sill], fill="#E2E8F0", outline="#64748B", width=w1)
        draw.rectangle([wx1, ry1 - wt + off2, wx2, ry1 - off2], fill="#E0F2FE", outline="#0284C7", width=lw)
        draw.line([(wx1, ry1 - wt // 2), (wx2, ry1 - wt // 2)], fill="#38BDF8", width=lw)
        draw.line([((wx1 + wx2) // 2, ry1 - wt + off2), ((wx1 + wx2) // 2, ry1 - off2)], fill="#0284C7", width=lw)
        if not panoramic:
            rad_x1, rad_y1 = wx1 + 18 * S, ry1 + 10 * S
            rad_w = max(40 * S, win_w - 36 * S)
            draw.rectangle([rad_x1, rad_y1, rad_x1 + rad_w, rad_y1 + 12 * S], fill="#FFFFFF", outline="#64748B", width=w1)
            for rx_rib in range(rad_x1 + 6 * S, rad_x1 + rad_w - 4 * S, 8 * S):
                draw.line([(rx_rib, rad_y1), (rx_rib, rad_y1 + 12 * S)], fill="#94A3B8", width=w1)
        draw.text((wx1 + 10 * S, ry1 - wt - 14 * S), win_label, fill="#0369A1", font=f_micro)


def _draw_door(draw, rx1, ry1, rx2, ry2, wt, door_side: str, f_micro, S: int = 1):
    """Отрисовывает шаблонный дверной проём 800 мм (fallback, если в техсцене нет объекта kind='door')."""
    door_w = min(76 * S, (rx2 - rx1) // 4, (ry2 - ry1) // 4)
    door_w = max(48 * S, door_w)
    lw2 = max(2, 2 * S)
    lw3 = max(3, 3 * S)
    side = str(door_side or "Снизу").lower()
    if "слев" in side or "запад" in side:
        dy1 = ry2 - 28 * S - door_w
        dy2 = dy1 + door_w
        draw.rectangle([rx1 - wt, dy1, rx1, dy2], fill="#FFFFFF")
        draw.line([(rx1 - wt, dy1), (rx1, dy1)], fill="#0F172A", width=lw2)
        draw.line([(rx1 - wt, dy2), (rx1, dy2)], fill="#0F172A", width=lw2)
        draw.line([(rx1, dy2), (rx1 + door_w, dy2)], fill="#DC2626", width=lw3)
        draw.arc([rx1 - door_w, dy2 - door_w, rx1 + door_w, dy2 + door_w], start=270, end=360, fill="#F87171", width=lw2)
    elif "справ" in side or "вост" in side:
        dy1 = ry2 - 28 * S - door_w
        dy2 = dy1 + door_w
        draw.rectangle([rx2, dy1, rx2 + wt, dy2], fill="#FFFFFF")
        draw.line([(rx2, dy1), (rx2 + wt, dy1)], fill="#0F172A", width=lw2)
        draw.line([(rx2, dy2), (rx2 + wt, dy2)], fill="#0F172A", width=lw2)
        draw.line([(rx2, dy2), (rx2 - door_w, dy2)], fill="#DC2626", width=lw3)
        draw.arc([rx2 - door_w, dy2 - door_w, rx2 + door_w, dy2 + door_w], start=180, end=270, fill="#F87171", width=lw2)
    elif "сверх" in side or "север" in side:
        dx1 = rx1 + 28 * S
        dx2 = dx1 + door_w
        draw.rectangle([dx1, ry1 - wt, dx2, ry1], fill="#FFFFFF")
        draw.line([(dx1, ry1 - wt), (dx1, ry1)], fill="#0F172A", width=lw2)
        draw.line([(dx2, ry1 - wt), (dx2, ry1)], fill="#0F172A", width=lw2)
        draw.line([(dx1, ry1), (dx1, ry1 + door_w)], fill="#DC2626", width=lw3)
        draw.arc([dx1 - door_w, ry1 - door_w, dx1 + door_w, ry1 + door_w], start=0, end=90, fill="#F87171", width=lw2)
    else:  # Снизу (Юг)
        dx1 = rx1 + 28 * S
        dx2 = dx1 + door_w
        draw.rectangle([dx1, ry2, dx2, ry2 + wt], fill="#FFFFFF")
        draw.line([(dx1, ry2), (dx1, ry2 + wt)], fill="#0F172A", width=lw2)
        draw.line([(dx2, ry2), (dx2, ry2 + wt)], fill="#0F172A", width=lw2)
        draw.line([(dx1, ry2), (dx1, ry2 - door_w)], fill="#DC2626", width=lw3)
        draw.arc([dx1 - door_w, ry2 - door_w, dx1 + door_w, ry2 + door_w], start=270, end=360, fill="#F87171", width=lw2)
        draw.text((dx1, ry2 + wt + 4 * S), "Вход 800 мм", fill="#B91C1C", font=f_micro)


def _draw_explicit_door_item(
    draw: ImageDraw.ImageDraw,
    item: dict,
    rx1: int,
    ry1: int,
    rx2: int,
    ry2: int,
    wt: int,
    bx0: float,
    bz0: float,
    bx1: float,
    bz1: float,
    scale: float,
    room_poly: list[list[float]],
    is_poly_room: bool,
    f_micro,
    S: int = 1,
):
    """Отрисовывает реальную дверь из layout_3d['items'] строго в её 3D-координатах на ближайшей стене."""
    raw_w = max(0.55, float(item.get("w_m", item.get("width_m", 0.90)) or 0.90))
    raw_d = max(0.05, float(item.get("d_m", item.get("l_m", item.get("depth_m", 0.14))) or 0.14))
    eff_w, eff_d = _effective_footprint_m(item)
    cx_m = float(item.get("x_m", 0.0) or 0.0) + eff_w * 0.5
    cz_m = float(item.get("y_m", 0.0) or 0.0) + eff_d * 0.5
    door_mm = int(round(max(raw_w, raw_d if raw_w < 0.45 else raw_w) * 1000))
    leaf_m = max(raw_w, raw_d) if min(raw_w, raw_d) <= 0.35 else raw_w
    door_px = max(int(36 * S), int(round(leaf_m * scale)))
    lw2 = max(2, 2 * S)
    lw3 = max(3, 3 * S)
    margin = 4 * S
    lbl = f"Вход {door_mm} мм"

    if not is_poly_room:
        dists = {
            "top": abs(cz_m - bz0),
            "bottom": abs(bz1 - cz_m),
            "left": abs(cx_m - bx0),
            "right": abs(bx1 - cx_m),
        }
        wall = min(dists, key=lambda k: dists[k])
        if wall in ("top", "bottom"):
            door_px = min(door_px, max(int(36 * S), (rx2 - rx1) - 2 * margin))
            cx_px = int(round(rx1 + (cx_m - bx0) * scale))
            dx1 = max(rx1 + margin, min(rx2 - door_px - margin, cx_px - door_px // 2))
            dx2 = dx1 + door_px
            if wall == "top":
                draw.rectangle([dx1, ry1 - wt, dx2, ry1], fill="#FFFFFF")
                draw.line([(dx1, ry1 - wt), (dx1, ry1)], fill="#0F172A", width=lw2)
                draw.line([(dx2, ry1 - wt), (dx2, ry1)], fill="#0F172A", width=lw2)
                draw.line([(dx1, ry1), (dx1, ry1 + door_px)], fill="#DC2626", width=lw3)
                draw.arc([dx1 - door_px, ry1 - door_px, dx1 + door_px, ry1 + door_px], start=0, end=90, fill="#F87171", width=lw2)
                draw.text((dx1, max(4 * S, ry1 - wt - 15 * S)), lbl, fill="#B91C1C", font=f_micro)
            else:
                draw.rectangle([dx1, ry2, dx2, ry2 + wt], fill="#FFFFFF")
                draw.line([(dx1, ry2), (dx1, ry2 + wt)], fill="#0F172A", width=lw2)
                draw.line([(dx2, ry2), (dx2, ry2 + wt)], fill="#0F172A", width=lw2)
                draw.line([(dx1, ry2), (dx1, ry2 - door_px)], fill="#DC2626", width=lw3)
                draw.arc([dx1 - door_px, ry2 - door_px, dx1 + door_px, ry2 + door_px], start=270, end=360, fill="#F87171", width=lw2)
                draw.text((dx1, ry2 + wt + 4 * S), lbl, fill="#B91C1C", font=f_micro)
        else:
            door_px = min(door_px, max(int(36 * S), (ry2 - ry1) - 2 * margin))
            cy_px = int(round(ry1 + (cz_m - bz0) * scale))
            dy1 = max(ry1 + margin, min(ry2 - door_px - margin, cy_px - door_px // 2))
            dy2 = dy1 + door_px
            if wall == "left":
                draw.rectangle([rx1 - wt, dy1, rx1, dy2], fill="#FFFFFF")
                draw.line([(rx1 - wt, dy1), (rx1, dy1)], fill="#0F172A", width=lw2)
                draw.line([(rx1 - wt, dy2), (rx1, dy2)], fill="#0F172A", width=lw2)
                draw.line([(rx1, dy2), (rx1 + door_px, dy2)], fill="#DC2626", width=lw3)
                draw.arc([rx1 - door_px, dy2 - door_px, rx1 + door_px, dy2 + door_px], start=270, end=360, fill="#F87171", width=lw2)
                draw.text((max(4 * S, rx1 - wt - 70 * S), dy1 + door_px // 2 - 6 * S), lbl, fill="#B91C1C", font=f_micro)
            else:
                draw.rectangle([rx2, dy1, rx2 + wt, dy2], fill="#FFFFFF")
                draw.line([(rx2, dy1), (rx2 + wt, dy1)], fill="#0F172A", width=lw2)
                draw.line([(rx2, dy2), (rx2 + wt, dy2)], fill="#0F172A", width=lw2)
                draw.line([(rx2, dy2), (rx2 - door_px, dy2)], fill="#DC2626", width=lw3)
                draw.arc([rx2 - door_px, dy2 - door_px, rx2 + door_px, dy2 + door_px], start=180, end=270, fill="#F87171", width=lw2)
                draw.text((rx2 + wt + 6 * S, dy1 + door_px // 2 - 6 * S), lbl, fill="#B91C1C", font=f_micro)
        return

    # Для полигональной комнаты — проекция на ближайший сегмент стены
    n_v = len(room_poly)
    if n_v < 3:
        return
    best_dist = 1e9
    best_seg = None
    for i in range(n_v):
        ax, az = float(room_poly[i][0]), float(room_poly[i][1])
        bx_e, bz_e = float(room_poly[(i + 1) % n_v][0]), float(room_poly[(i + 1) % n_v][1])
        dx, dz = bx_e - ax, bz_e - az
        seg_len_sq = dx * dx + dz * dz
        if seg_len_sq < 1e-6:
            continue
        t = max(0.0, min(1.0, ((cx_m - ax) * dx + (cz_m - az) * dz) / seg_len_sq))
        px_e, pz_e = ax + t * dx, az + t * dz
        d = math.hypot(cx_m - px_e, cz_m - pz_e)
        if d < best_dist:
            best_dist = d
            best_seg = (ax, az, bx_e, bz_e, px_e, pz_e, math.sqrt(seg_len_sq))
    if best_seg is None:
        return
    ax, az, bx_e, bz_e, px_e, pz_e, seg_len = best_seg
    ux, uz = (bx_e - ax) / seg_len, (bz_e - az) / seg_len
    nx, nz = -uz, ux
    if not point_in_polygon(px_e + nx * 0.15, pz_e + nz * 0.15, room_poly):
        nx, nz = -nx, -nz
    half_l = min(leaf_m * 0.5, max(0.25, seg_len * 0.45))
    p1x = rx1 + (px_e - ux * half_l - bx0) * scale
    p1y = ry1 + (pz_e - uz * half_l - bz0) * scale
    p2x = rx1 + (px_e + ux * half_l - bx0) * scale
    p2y = ry1 + (pz_e + uz * half_l - bz0) * scale
    leaf_px = max(int(24 * S), int(round(half_l * 2.0 * scale)))
    draw.line([(p1x, p1y), (p2x, p2y)], fill="#FFFFFF", width=wt + 2 * S)
    lx_end = p1x + nx * leaf_px
    ly_end = p1y + nz * leaf_px
    draw.line([(p1x, p1y), (lx_end, ly_end)], fill="#DC2626", width=lw3)
    draw.arc([p1x - leaf_px, p1y - leaf_px, p1x + leaf_px, p1y + leaf_px], start=0, end=360, fill="#FCA5A5", width=max(1, S))
    tx_lbl = int(round((p1x + p2x) * 0.5 - nx * (wt + 14 * S) - 24 * S))
    ty_lbl = int(round((p1y + p2y) * 0.5 - nz * (wt + 14 * S) - 6 * S))
    draw.text((tx_lbl, ty_lbl), lbl, fill="#B91C1C", font=f_micro)


def _draw_furniture_for_room(draw, room_type: str, rx1, ry1, rx2, ry2, f_header, f_small, f_micro):
    """Отрисовывает базовую эргономичную расстановку при отсутствии layout_spec/items."""
    rw, rh = rx2 - rx1, ry2 - ry1
    if "Лоджия" in room_type or "Балкон" in room_type:
        tx1, ty1 = rx1 + 22, ry1 + 35
        tw, th = min(130, int(rw * 0.36)), min(85, int(rh * 0.25))
        draw.rectangle([tx1, ty1, tx1 + tw, ty1 + th], fill="#F8FAFC", outline="#0F172A", width=2)
        draw.text((tx1 + 8, ty1 + th // 2 - 6), "Столик", fill="#0F172A", font=f_micro)
        lx1, ly1 = rx2 - min(135, int(rw * 0.45)) - 15, ry2 - min(135, int(rh * 0.32)) - 20
        draw.ellipse([lx1, ly1, lx1 + min(125, int(rw * 0.42)), ly1 + min(125, int(rh * 0.28))], fill="#334155", outline="#0F172A", width=2)
        draw.text((lx1 + 18, ly1 + 40), "Лаунж", fill="#FFFFFF", font=f_small)
    elif "Ванная" in room_type:
        bw, bh = int(rw * 0.44), min(120, int(rh * 0.32))
        draw.rectangle([rx1 + 14, ry1 + 18, rx1 + 14 + bw, ry1 + 18 + bh], fill="#E0F2FE", outline="#0284C7", width=2)
        draw.text((rx1 + 35, ry1 + 18 + bh // 2 - 6), "Ванна / Душевая", fill="#0369A1", font=f_small)
    elif "Спальня" in room_type:
        kw, kh = min(210, int(rw * 0.36)), min(230, int(rh * 0.48))
        kx1, ky1 = rx1 + 52, ry1 + 65
        draw.rectangle([kx1, ky1, kx1 + kw, ky1 + kh], fill="#FFFFFF", outline="#334155", width=2)
        draw.rectangle([kx1 + 14, ky1 + 12, kx1 + kw // 2 - 6, ky1 + 52], fill="#E2E8F0", outline="#94A3B8")
        draw.rectangle([kx1 + kw // 2 + 6, ky1 + 12, kx1 + kw - 14, ky1 + 52], fill="#E2E8F0", outline="#94A3B8")
        draw.text((kx1 + 25, ky1 + kh // 2 - 10), "Кровать", fill="#0F172A", font=f_header)
    elif "Кухня" in room_type:
        cw = min(72, int(rh * 0.16))
        draw.rectangle([rx1 + 4, ry1 + 4, rx1 + int(rw * 0.56), ry1 + cw], fill="#F8FAFC", outline="#0F172A", width=2)
        draw.text((rx1 + 25, ry1 + 18), "Кухонный гарнитур", fill="#0F172A", font=f_micro)
    else:
        sx, sy = rx1 + 36, ry1 + 56
        sw, sh = min(260, int(rw * 0.44)), min(105, int(rh * 0.24))
        draw.rectangle([sx, sy, sx + sw, sy + sh], fill="#334155", outline="#0F172A", width=2)
        draw.text((sx + 25, sy + sh // 2 - 8), "Диван", fill="#FFFFFF", font=f_header)
        draw.ellipse([sx + sw // 3, sy + sh + 24, sx + sw // 3 + 110, sy + sh + 86], fill="#FFFFFF", outline="#0F172A", width=2)
        draw.text((sx + sw // 3 + 22, sy + sh + 48), "Столик", fill="#0F172A", font=f_small)


def _effective_footprint_m(item: dict) -> tuple[float, float]:
    """Возвращает реальную проекцию (eff_w, eff_d) на план с учётом поворота `rot_deg` и поля `d_m`/`l_m`."""
    raw_w = max(0.05, float(item.get("w_m", item.get("width_m", 0.6)) or 0.6))
    raw_d = max(0.05, float(item.get("d_m", item.get("l_m", item.get("depth_m", 0.6))) or 0.6))
    rot_deg = float(item.get("rot_deg", item.get("rotation_deg", 0.0)) or 0.0)
    if abs(rot_deg) < 0.01:
        return raw_w, raw_d
    rad = math.radians(rot_deg)
    c, s = abs(math.cos(rad)), abs(math.sin(rad))
    return raw_w * c + raw_d * s, raw_w * s + raw_d * c


def _draw_dynamic_layout_items(
    draw: ImageDraw.ImageDraw,
    items: list[dict],
    ox_px: float,
    oy_px: float,
    min_x_m: float,
    min_z_m: float,
    scale: float,
    room_poly: list[list[float]],
    f_small,
    f_micro,
    S: int = 1,
):
    """
    Отрисовывает реальную мебель из layout_3d/layout_spec:
      - поддерживает как `d_m` (Three.js), так и `l_m` (legacy),
      - учитывает поворот `rot_deg`,
      - гарантированно удерживает все контуры внутри стен комнаты (полигон / прямоугольник),
      - рисует ковры первым слоем, потолочные люстры пунктиром сверху (двери рисует _draw_explicit_door_item).
    """
    def _sort_key(it: dict) -> int:
        k = str(it.get("kind", "")).lower()
        if k == "rug":
            return 0
        if k in ("chandelier", "light_spot"):
            return 3
        if k in ("curtains", "wall_art", "mirror", "door"):
            return 2
        return 1

    lw2 = max(2, 2 * S)
    lw1 = max(1, S)
    ordered = sorted(items, key=_sort_key)
    for item in ordered:
        kind = str(item.get("kind", "rect")).lower()
        if kind == "door":
            continue
        raw_w = max(0.05, float(item.get("w_m", item.get("width_m", 0.6)) or 0.6))
        raw_d = max(0.05, float(item.get("d_m", item.get("l_m", item.get("depth_m", 0.6))) or 0.6))
        eff_w, eff_d = _effective_footprint_m(item)
        ix_m = float(item.get("x_m", 0.0) or 0.0)
        iz_m = float(item.get("y_m", 0.0) or 0.0)
        ix_m, iz_m = clamp_aabb_to_polygon(ix_m, iz_m, eff_w, eff_d, room_poly)

        px1 = int(round(ox_px + (ix_m - min_x_m) * scale))
        py1 = int(round(oy_px + (iz_m - min_z_m) * scale))
        pw = max((12 if kind in ("curtains", "wall_art", "mirror") else 18) * S, int(round(eff_w * scale)))
        pl = max((8 if kind in ("curtains", "wall_art", "mirror") else 18) * S, int(round(eff_d * scale)))
        px2, py2 = px1 + pw, py1 + pl

        fill_col = str(item.get("color") or _KIND_DEFAULT_COLOR.get(kind, "#E2E8F0"))
        if not fill_col.startswith("#"):
            fill_col = _KIND_DEFAULT_COLOR.get(kind, "#E2E8F0")
        raw_lbl = _clean_text(item.get("label") or "")
        label = raw_lbl if raw_lbl and raw_lbl.lower() != kind else _KIND_RU_LABELS.get(kind, kind)
        shape = str(item.get("shape", "circle" if kind in ("round_table", "pouf", "plant", "lamp", "chandelier", "light_spot") else "rect"))

        if kind == "rug":
            draw.rectangle([px1, py1, px2, py2], fill="#F8FAFC", outline="#94A3B8", width=lw2)
            if pw > 18 * S and pl > 18 * S:
                draw.rectangle([px1 + 5 * S, py1 + 5 * S, px2 - 5 * S, py2 - 5 * S], outline="#CBD5E1", width=lw1)
            continue

        if kind in ("chandelier", "light_spot"):
            cx, cy = (px1 + px2) // 2, (py1 + py2) // 2
            rad = max(10 * S, min(pw, pl) // 2)
            draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline="#D97706", width=lw2)
            draw.line([(cx - rad, cy), (cx + rad, cy)], fill="#D97706", width=lw1)
            draw.line([(cx, cy - rad), (cx, cy + rad)], fill="#D97706", width=lw1)
            draw.text((cx + rad + 4 * S, cy - 6 * S), label[:10], fill="#92400E", font=f_micro)
            continue

        if kind == "curtains":
            draw.rectangle([px1, py1, px2, py2], fill="#E0F2FE", outline="#0284C7", width=lw1)
            continue

        if shape == "circle":
            draw.ellipse([px1, py1, px2, py2], fill=fill_col, outline="#0F172A", width=lw2)
            if kind == "plant" and pw > 12 * S and pl > 12 * S:
                draw.ellipse([px1 + 4 * S, py1 + 4 * S, px2 - 4 * S, py2 - 4 * S], fill="#4ADE80", outline="#15803D", width=lw1)
        else:
            draw.rectangle([px1, py1, px2, py2], fill=fill_col, outline="#0F172A", width=lw2)
            if kind in ("sofa", "sofa_corner"):
                if pw >= pl:
                    draw.rectangle([px1 + 4 * S, py1 + 4 * S, px2 - 4 * S, py1 + max(8 * S, pl // 4)], fill="#334155")
                else:
                    draw.rectangle([px1 + 4 * S, py1 + 4 * S, px1 + max(8 * S, pw // 4), py2 - 4 * S], fill="#334155")
            elif kind == "bed":
                draw.rectangle([px1 + 4 * S, py1 + 4 * S, px2 - 4 * S, py1 + max(10 * S, pl // 5)], fill="#CBD5E1", outline="#64748B", width=lw1)
            elif kind == "dresser":
                draw.line([(px1 + 4 * S, py2 - 5 * S), (px2 - 4 * S, py2 - 5 * S)], fill="#0F172A", width=lw1)

        short_lbl = label.split("/")[0].strip()
        if len(short_lbl) > 15:
            short_lbl = short_lbl[:14] + "."
        dim_lbl = f"{int(round(raw_w * 100))}×{int(round(raw_d * 100))}"
        txt_col = "#FFFFFF" if _is_dark_hex(fill_col) else "#0F172A"
        tx = px1 + 4 * S
        ty = py1 + max(2 * S, pl // 2 - 11 * S)
        if pw >= 44 * S and pl >= 30 * S:
            draw.text((tx, ty), short_lbl, fill=txt_col, font=f_micro)
            draw.text((tx, ty + 11 * S), dim_lbl, fill=txt_col, font=f_micro)
        else:
            draw.text((px1, max(10 * S, py1 - 12 * S)), short_lbl, fill="#0F172A", font=f_micro)


def generate_variant_floorplan(layout_spec: dict) -> bytes:
    """Генерирует персональный 2D-чертёж для конкретного варианта или живой техсцены layout_3d."""
    return generate_floorplan_image(
        room_type=layout_spec.get("room_type", "Гостиная"),
        width_m=layout_spec.get("width_m", 4.5),
        length_m=layout_spec.get("length_m", 3.5),
        window_wall=layout_spec.get("window_wall", "Сверху"),
        door_wall=layout_spec.get("door_wall", "Снизу"),
        layout_spec=layout_spec,
    )


def generate_floorplan_image(
    room_type: str,
    width_m: float = 4.5,
    length_m: float = 3.5,
    window_wall: str = "Сверху",
    door_wall: str = "Снизу",
    layout_spec: dict | None = None,
) -> bytes:
    """
    Генерирует масштабный 2D-чертёж комнаты высокого разрешения (2300×1560 px, ~300 DPI для A4)
    с реальным соотношением сторон, точной позицией двери из layout_3d, штриховкой стен и штампом.
    """
    S = 2
    w, h = 1150 * S, 780 * S
    img = Image.new("RGB", (w, h), color="#FFFFFF")
    draw = ImageDraw.Draw(img)

    f_header = _get_font(13 * S, bold=True)
    f_body = _get_font(11 * S, bold=False)
    f_small = _get_font(10 * S, bold=False)
    f_micro = _get_font(9 * S, bold=False)
    lw1 = max(1, S)
    lw2 = max(2, 2 * S)
    lw3 = max(3, 3 * S)

    for x in range(0, w, 25 * S):
        draw.line([(x, 0), (x, h)], fill="#F1F5F9", width=lw1)
    for y in range(0, h, 25 * S):
        draw.line([(0, y), (w, y)], fill="#F1F5F9", width=lw1)

    spec_dict = dict(layout_spec or {})
    spec_dict.setdefault("width_m", float(width_m))
    spec_dict.setdefault("length_m", float(length_m))
    room_poly = get_effective_room_polygon(spec_dict)
    is_poly_room = (str(spec_dict.get("room_shape", "rect")).lower() != "rect") or len(room_poly) != 4

    bx0, bz0, bx1, bz1 = polygon_bounds(room_poly)
    span_w = max(1.0, bx1 - bx0)
    span_l = max(1.0, bz1 - bz0)
    area = round(polygon_area_m2(room_poly), 1)
    width_mm = int(round(span_w * 1000))
    length_mm = int(round(span_l * 1000))

    max_rw, max_rh = 760 * S, 490 * S
    scale = min(max_rw / span_w, max_rh / span_l)
    rw = max(220 * S, int(round(span_w * scale)))
    rh = max(220 * S, int(round(span_l * scale)))

    rx1 = 135 * S + (max_rw - rw) // 2
    ry1 = 80 * S + (max_rh - rh) // 2
    rx2 = rx1 + rw
    ry2 = ry1 + rh

    items_list = list(spec_dict.get("items") or [])
    door_items = [it for it in items_list if str(it.get("kind", "")).lower() == "door"]
    human_room = _resolve_room_label(room_type, items_list)
    wt = 18 * S

    if is_poly_room:
        poly_px = [(int(round(rx1 + (px - bx0) * scale)), int(round(ry1 + (pz - bz0) * scale))) for px, pz in room_poly]
        draw.polygon(poly_px, fill="#FCFDFE")
        mask_img = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask_img).polygon(poly_px, fill=255)
        floor_layer = Image.new("RGB", (w, h), "#FCFDFE")
        fl_draw = ImageDraw.Draw(floor_layer)
        pw_t, ph_t = 54 * S, 18 * S
        for row_idx, py in enumerate(range(ry1, ry2, ph_t)):
            off = (row_idx % 2) * (pw_t // 2)
            for px in range(rx1 - off, rx2, pw_t):
                fl_draw.rectangle([px, py, px + pw_t, py + ph_t], outline="#ECEFF3", width=lw1)
        img.paste(floor_layer, (0, 0), mask_img)

        n_v = len(poly_px)
        for i in range(n_v):
            a = poly_px[i]
            b = poly_px[(i + 1) % n_v]
            draw.line([a, b], fill="#CBD5E1", width=wt)
            draw.line([a, b], fill="#0F172A", width=lw3)
            seg_len_m = math.hypot(room_poly[(i + 1) % n_v][0] - room_poly[i][0], room_poly[(i + 1) % n_v][1] - room_poly[i][1])
            if seg_len_m >= 0.45:
                mx = (a[0] + b[0]) // 2
                my = (a[1] + b[1]) // 2
                draw.text((mx - 14 * S, my - 16 * S), f"{seg_len_m:.2f} м", fill="#334155", font=f_micro)
        for d_it in door_items:
            _draw_explicit_door_item(draw, d_it, rx1, ry1, rx2, ry2, wt, bx0, bz0, bx1, bz1, scale, room_poly, True, f_micro, S=S)
    else:
        draw.rectangle([rx1, ry1, rx2, ry2], fill="#FCFDFE")
        if any(k in human_room for k in ["Кухня", "Ванная", "Прихожая", "Лоджия", "Балкон"]):
            tile = 36 * S
            for tx in range(rx1, rx2, tile):
                draw.line([(tx, ry1), (tx, ry2)], fill="#E2E8F0", width=lw1)
            for ty in range(ry1, ry2, tile):
                draw.line([(rx1, ty), (rx2, ty)], fill="#E2E8F0", width=lw1)
        else:
            pw_t, ph_t = 54 * S, 18 * S
            for row_idx, py in enumerate(range(ry1, ry2, ph_t)):
                offset = (row_idx % 2) * (pw_t // 2)
                for px in range(rx1 - offset, rx2, pw_t):
                    cx1, cy1 = max(rx1, px), py
                    cx2, cy2 = min(rx2, px + pw_t), min(ry2, py + ph_t)
                    if cx2 > cx1 and cy2 > cy1:
                        draw.rectangle([cx1, cy1, cx2, cy2], outline="#ECEFF3", width=lw1)

        wall_fill = "#E2E8F0"
        walls = [
            (rx1 - wt, ry1 - wt, rx2 + wt, ry1),
            (rx1 - wt, ry2, rx2 + wt, ry2 + wt),
            (rx1 - wt, ry1, rx1, ry2),
            (rx2, ry1, rx2 + wt, ry2),
        ]
        for wx1, wy1, wx2, wy2 in walls:
            draw.rectangle([wx1, wy1, wx2, wy2], fill=wall_fill)
            _draw_wall_hatching(draw, wx1, wy1, wx2, wy2, step=10 * S, width=lw1)

        draw.rectangle([rx1, ry1, rx2, ry2], outline="#0F172A", width=lw3)
        draw.rectangle([rx1 - wt, ry1 - wt, rx2 + wt, ry2 + wt], outline="#0F172A", width=lw2)

        is_panoramic = bool(spec_dict.get("panoramic_window", False))
        _draw_window_and_radiator(draw, rx1, ry1, rx2, ry2, wt, window_wall, f_micro, panoramic=is_panoramic, S=S)
        if door_items:
            for d_it in door_items:
                _draw_explicit_door_item(draw, d_it, rx1, ry1, rx2, ry2, wt, bx0, bz0, bx1, bz1, scale, room_poly, False, f_micro, S=S)
        else:
            _draw_door(draw, rx1, ry1, rx2, ry2, wt, door_wall, f_micro, S=S)

    if items_list:
        _draw_dynamic_layout_items(draw, items_list, rx1, ry1, bx0, bz0, scale, room_poly, f_small, f_micro, S=S)
    else:
        _draw_furniture_for_room(draw, human_room, rx1, ry1, rx2, ry2, f_header, f_small, f_micro)

    def draw_dim(x1, y1, x2, y2, text, vertical=False):
        draw.line([(x1, y1), (x2, y2)], fill="#0F172A", width=lw2)
        for px, py in [(x1, y1), (x2, y2)]:
            draw.line([(px - 5 * S, py + 5 * S), (px + 5 * S, py - 5 * S)], fill="#0F172A", width=lw2)
        if vertical:
            draw.text((max(8 * S, x1 - 78 * S), (y1 + y2) // 2 - 8 * S), text, fill="#0F172A", font=f_header)
        else:
            draw.text(((x1 + x2) // 2 - 58 * S, y1 - 21 * S), text, fill="#0F172A", font=f_header)

    draw_dim(rx1, ry1 - wt - 24 * S, rx2, ry1 - wt - 24 * S, f"{width_mm} мм ({span_w:.2f} м)")
    draw_dim(rx1 - wt - 26 * S, ry1, rx1 - wt - 26 * S, ry2, f"{length_mm} мм", vertical=True)

    bx, by = w - 390 * S, h - 158 * S
    bw, bh = 370 * S, 140 * S
    draw.rectangle([bx, by, bx + bw, by + bh], fill="#FFFFFF", outline="#0F172A", width=lw2)
    draw.line([(bx, by + 35 * S), (bx + bw, by + 35 * S)], fill="#0F172A", width=lw2)
    draw.line([(bx, by + 70 * S), (bx + bw, by + 70 * S)], fill="#0F172A", width=lw1)
    draw.line([(bx, by + 105 * S), (bx + bw, by + 105 * S)], fill="#0F172A", width=lw1)
    draw.line([(bx + 105 * S, by), (bx + 105 * S, by + bh)], fill="#0F172A", width=lw1)

    short_room = human_room[:24] + "." if len(human_room) > 25 else human_room
    style_label = _clean_text(spec_dict.get("style") or "Базовый план")
    if len(style_label) > 28:
        style_label = style_label[:27] + "."
    total_badge = f" • {_clean_text(spec_dict['total_str'])}" if spec_dict.get("total_str") else ""
    shape_tag = " (сложн. контур)" if is_poly_room else ""

    draw.text((bx + 12 * S, by + 10 * S), "ВАРИАНТ", fill="#64748B", font=f_small)
    draw.text((bx + 115 * S, by + 8 * S), style_label, fill="#0F172A", font=f_header)
    draw.text((bx + 12 * S, by + 44 * S), "ЗОНА", fill="#64748B", font=f_small)
    draw.text((bx + 115 * S, by + 42 * S), f"{short_room} ({area} м²){shape_tag}", fill="#0284C7", font=f_header)
    draw.text((bx + 12 * S, by + 79 * S), "ГАБАРИТЫ", fill="#64748B", font=f_small)
    draw.text((bx + 115 * S, by + 78 * S), f"{span_w:.2f} × {span_l:.2f} м • АР-01", fill="#0F172A", font=f_body)
    draw.text((bx + 12 * S, by + 114 * S), "БЮДЖЕТ", fill="#64748B", font=f_small)
    draw.text((bx + 115 * S, by + 113 * S), f"Итого{total_badge}" if total_badge else "AI Architect 4.0", fill="#059669", font=f_body)

    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=6)
    return buf.getvalue()
