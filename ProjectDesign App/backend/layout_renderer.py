"""
Интерактивный 3D-конструктор расстановки мебели и конвертер расстановки -> AI-рендер (ControlNet Depth + Edges).
Позволяет расставить/повернуть/добавить объекты в 3D и получить фотореалистичную визуализацию с заданного ракурса.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from PIL import Image

FURNITURE_CATALOG: list[dict[str, Any]] = [
    {"kind": "sofa", "label": "Диван прямой", "w_m": 2.00, "d_m": 0.90, "h_m": 0.82, "color": "#475569"},
    {"kind": "sofa_corner", "label": "Диван угловой", "w_m": 2.50, "d_m": 1.55, "h_m": 0.85, "color": "#526074"},
    {"kind": "armchair", "label": "Кресло уютное", "w_m": 0.78, "d_m": 0.80, "h_m": 0.82, "color": "#64748b"},
    {"kind": "coffee_table", "label": "Журнальный столик", "w_m": 0.85, "d_m": 0.55, "h_m": 0.45, "color": "#b48a60"},
    {"kind": "round_table", "label": "Круглый стол", "w_m": 1.05, "d_m": 1.05, "h_m": 0.75, "color": "#a87d56"},
    {"kind": "dining_table", "label": "Обеденный стол", "w_m": 1.35, "d_m": 0.85, "h_m": 0.75, "color": "#a47a53"},
    {"kind": "desk", "label": "Рабочий стол", "w_m": 1.20, "d_m": 0.60, "h_m": 0.75, "color": "#9a7450"},
    {"kind": "chair", "label": "Стул / кресло", "w_m": 0.48, "d_m": 0.50, "h_m": 0.82, "color": "#526072"},
    {"kind": "office_chair", "label": "Кресло рабочее", "w_m": 0.60, "d_m": 0.60, "h_m": 0.96, "color": "#3e444e"},
    {"kind": "bed", "label": "Кровать двуспальная", "w_m": 1.60, "d_m": 2.05, "h_m": 0.95, "color": "#607086"},
    {"kind": "nightstand", "label": "Прикроватная тумба", "w_m": 0.46, "d_m": 0.40, "h_m": 0.52, "color": "#8c694c"},
    {"kind": "dresser", "label": "Комод", "w_m": 1.00, "d_m": 0.45, "h_m": 0.86, "color": "#916b4c"},
    {"kind": "cabinet", "label": "Шкаф до потолка", "w_m": 1.20, "d_m": 0.58, "h_m": 2.20, "color": "#7c6a58"},
    {"kind": "wardrobe_sliding", "label": "Шкаф-купе с зеркалом", "w_m": 1.80, "d_m": 0.62, "h_m": 2.20, "color": "#8b6d54"},
    {"kind": "bookshelf", "label": "Стеллаж", "w_m": 0.90, "d_m": 0.36, "h_m": 1.95, "color": "#8c7258"},
    {"kind": "tv_console", "label": "ТВ-тумба с ТВ", "w_m": 1.50, "d_m": 0.42, "h_m": 1.20, "color": "#334155"},
    {"kind": "kitchen", "label": "Кухонный гарнитур", "w_m": 2.20, "d_m": 0.62, "h_m": 2.15, "color": "#5c6878"},
    {"kind": "kitchen_island", "label": "Кухонный остров", "w_m": 1.65, "d_m": 0.90, "h_m": 0.92, "color": "#687482"},
    {"kind": "fridge", "label": "Холодильник", "w_m": 0.88, "d_m": 0.68, "h_m": 1.98, "color": "#9ca3af"},
    {"kind": "washer", "label": "Стиральная машина", "w_m": 0.60, "d_m": 0.56, "h_m": 0.85, "color": "#e2e8f0"},
    {"kind": "bathtub", "label": "Ванна", "w_m": 1.65, "d_m": 0.74, "h_m": 0.58, "color": "#e8ecef"},
    {"kind": "vanity", "label": "Тумба с раковиной", "w_m": 0.85, "d_m": 0.48, "h_m": 1.80, "color": "#947458"},
    {"kind": "toilet", "label": "Унитаз", "w_m": 0.42, "d_m": 0.64, "h_m": 0.84, "color": "#eef2f6"},
    {"kind": "plant", "label": "Растение в кашпо", "w_m": 0.52, "d_m": 0.52, "h_m": 1.35, "color": "#2f6f4e"},
    {"kind": "lamp", "label": "Торшер", "w_m": 0.45, "d_m": 0.45, "h_m": 1.65, "color": "#cbd5e1"},
    {"kind": "arc_lamp", "label": "Торшер изогнутый", "w_m": 0.50, "d_m": 1.05, "h_m": 1.80, "color": "#cbd5e1"},
    {"kind": "chandelier", "label": "Люстра потолочная", "w_m": 0.65, "d_m": 0.65, "h_m": 0.68, "color": "#d4af37"},
    {"kind": "light_spot", "label": "Светильник / спот (динамический свет)", "w_m": 0.28, "d_m": 0.28, "h_m": 0.24, "color": "#fff1d0"},
    {"kind": "mirror", "label": "Зеркало напольное", "w_m": 0.72, "d_m": 0.14, "h_m": 1.68, "color": "#b4c6d4"},
    {"kind": "wall_art", "label": "Картина / панно", "w_m": 0.90, "d_m": 0.08, "h_m": 0.65, "color": "#a89882"},
    {"kind": "curtains", "label": "Шторы с карнизом", "w_m": 2.10, "d_m": 0.18, "h_m": 2.40, "color": "#d6cfc2"},
    {"kind": "pouf", "label": "Пуф / оттоманка", "w_m": 0.62, "d_m": 0.62, "h_m": 0.42, "color": "#6b7280"},
    {"kind": "rug", "label": "Ковёр", "w_m": 2.00, "d_m": 1.40, "h_m": 0.03, "color": "#94a3b8"},
    {"kind": "door", "label": "Дверь (на стену)", "w_m": 0.90, "d_m": 0.14, "h_m": 2.10, "color": "#8b684c"},
    # Расширение каталога (35–54): прихожая, хранение, спальня, кухня, ванная, гостиная, климат и свет
    {"kind": "shoe_rack", "label": "Обувница", "w_m": 0.80, "d_m": 0.32, "h_m": 0.95, "color": "#8f6f52"},
    {"kind": "hallway_bench", "label": "Банкетка в прихожую", "w_m": 1.00, "d_m": 0.38, "h_m": 0.46, "color": "#6f6a63"},
    {"kind": "coat_rack", "label": "Вешалка-стойка", "w_m": 0.48, "d_m": 0.48, "h_m": 1.78, "color": "#3c4148"},
    {"kind": "corner_wardrobe", "label": "Угловой шкаф", "w_m": 1.10, "d_m": 1.10, "h_m": 2.20, "color": "#7b6957"},
    {"kind": "vitrine", "label": "Шкаф-витрина", "w_m": 0.85, "d_m": 0.42, "h_m": 1.95, "color": "#685848"},
    {"kind": "wall_shelf", "label": "Настенная полка", "w_m": 1.10, "d_m": 0.24, "h_m": 0.30, "color": "#a27e59"},
    {"kind": "vanity_table", "label": "Туалетный столик", "w_m": 1.00, "d_m": 0.45, "h_m": 1.35, "color": "#a89179"},
    {"kind": "single_bed", "label": "Кровать односпальная", "w_m": 1.00, "d_m": 2.00, "h_m": 0.90, "color": "#6a798e"},
    {"kind": "crib", "label": "Детская кроватка", "w_m": 1.25, "d_m": 0.68, "h_m": 0.95, "color": "#d9cfc1"},
    {"kind": "bar_stool", "label": "Барный стул", "w_m": 0.42, "d_m": 0.42, "h_m": 0.95, "color": "#4f5660"},
    {"kind": "dishwasher", "label": "Посудомоечная машина", "w_m": 0.60, "d_m": 0.60, "h_m": 0.85, "color": "#b8c0c8"},
    {"kind": "oven_tower", "label": "Пенал с духовкой", "w_m": 0.60, "d_m": 0.60, "h_m": 2.15, "color": "#58626e"},
    {"kind": "dining_bench", "label": "Скамья обеденная", "w_m": 1.30, "d_m": 0.40, "h_m": 0.46, "color": "#967251"},
    {"kind": "shower_cabin", "label": "Душевая кабина", "w_m": 0.95, "d_m": 0.95, "h_m": 2.10, "color": "#d6e2e8"},
    {"kind": "wall_tv", "label": "ТВ настенный", "w_m": 1.35, "d_m": 0.08, "h_m": 0.78, "color": "#1e242b"},
    {"kind": "fireplace", "label": "Биокамин / камин", "w_m": 1.20, "d_m": 0.36, "h_m": 1.00, "color": "#5c5a57"},
    {"kind": "wall_sconce", "label": "Бра настенное", "w_m": 0.22, "d_m": 0.18, "h_m": 0.34, "color": "#e0c27d"},
    {"kind": "track_light", "label": "Трековый светильник", "w_m": 1.20, "d_m": 0.14, "h_m": 0.22, "color": "#2f353c"},
    {"kind": "ac_unit", "label": "Кондиционер", "w_m": 0.90, "d_m": 0.24, "h_m": 0.30, "color": "#e8ecef"},
    {"kind": "radiator", "label": "Радиатор отопления", "w_m": 1.00, "d_m": 0.12, "h_m": 0.55, "color": "#dde3e8"},
]

_DEFAULT_HEIGHT_BY_KIND = {entry["kind"]: entry["h_m"] for entry in FURNITURE_CATALOG}

# Английские названия объектов конструктора для промпта SDXL (единственное / множественное число)
_KIND_PROMPT_EN: dict[str, tuple[str, str]] = {
    "sofa": ("sofa", "sofas"),
    "sofa_corner": ("L-shaped sectional corner sofa", "sectional sofas"),
    "armchair": ("lounge armchair", "lounge armchairs"),
    "coffee_table": ("coffee table", "coffee tables"),
    "round_table": ("round wooden dining table", "round tables"),
    "dining_table": ("dining table", "dining tables"),
    "desk": ("work desk", "work desks"),
    "chair": ("chair", "chairs"),
    "office_chair": ("ergonomic office chair", "office chairs"),
    "bed": ("double bed with bedding", "double beds"),
    "nightstand": ("bedside nightstand", "bedside nightstands"),
    "dresser": ("rigid wooden chest of drawers dresser with flat wood top and horizontal drawer handles", "wooden dressers"),
    "cabinet": ("tall floor-to-ceiling wardrobe", "tall wardrobes"),
    "wardrobe_sliding": ("sliding door wardrobe with mirror", "sliding wardrobes"),
    "bookshelf": ("bookshelf", "bookshelves"),
    "tv_console": ("tv console with wall-mounted tv", "tv consoles"),
    "kitchen": ("kitchen cabinets with countertop", "kitchen cabinet runs"),
    "kitchen_island": ("kitchen island counter", "kitchen islands"),
    "fridge": ("modern stainless steel refrigerator", "refrigerators"),
    "washer": ("front-load washing machine", "washing machines"),
    "bathtub": ("freestanding bathtub", "bathtubs"),
    "vanity": ("bathroom vanity cabinet with sink and mirror", "bathroom vanities"),
    "toilet": ("modern ceramic toilet", "toilets"),
    "plant": ("large potted plant", "large potted plants"),
    "lamp": ("floor lamp", "floor lamps"),
    "arc_lamp": ("arc floor lamp", "arc floor lamps"),
    "chandelier": ("ceiling chandelier light fixture", "chandeliers"),
    "light_spot": ("adjustable spotlight fixture", "spotlights"),
    "mirror": ("tall framed floor mirror", "mirrors"),
    "wall_art": ("framed wall painting artwork", "framed paintings"),
    "curtains": ("soft flowing fabric window curtains and white sheer tulle drapery on metal rod framing glass window", "fabric window curtains"),
    "pouf": ("pouf", "poufs"),
    "rug": ("area rug on the floor", "area rugs"),
    "door": ("wooden interior door in frame", "wooden interior doors"),
    "shoe_rack": ("wooden entryway shoe cabinet", "shoe cabinets"),
    "hallway_bench": ("upholstered entryway bench", "entryway benches"),
    "coat_rack": ("minimalist standing coat rack", "coat racks"),
    "corner_wardrobe": ("corner wardrobe closet", "corner wardrobes"),
    "vitrine": ("glass display cabinet vitrine", "glass display cabinets"),
    "wall_shelf": ("floating wooden wall shelf", "wall shelves"),
    "vanity_table": ("vanity dressing table with mirror", "vanity tables"),
    "single_bed": ("single bed with bedding", "single beds"),
    "crib": ("wooden baby crib", "baby cribs"),
    "bar_stool": ("modern bar stool", "bar stools"),
    "dishwasher": ("stainless steel dishwasher", "dishwashers"),
    "oven_tower": ("tall kitchen oven cabinet tower", "oven towers"),
    "dining_bench": ("wooden dining bench", "dining benches"),
    "shower_cabin": ("glass walk-in shower enclosure", "shower cabins"),
    "wall_tv": ("wall-mounted flat screen tv", "wall-mounted tvs"),
    "fireplace": ("modern fireplace mantel with warm flame", "fireplaces"),
    "wall_sconce": ("modern brass wall sconce lamp", "wall sconces"),
    "track_light": ("ceiling black track light fixture", "track lights"),
    "ac_unit": ("white wall-mounted air conditioner", "air conditioners"),
    "radiator": ("white sectional wall radiator", "radiators"),
}
_COUNT_WORDS_EN = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


_ITEM_PRIORITY = {
    "sofa": 100,
    "sofa_corner": 100,
    "bed": 100,
    "wardrobe": 92,
    "kitchen_unit": 92,
    "dresser": 88,
    "armchair": 86,
    "dining_table": 85,
    "desk": 85,
    "coffee_table": 80,
    "bookshelf": 78,
    "tv_stand": 76,
    "tv_console": 76,
    "bathtub": 90,
    "vanity": 82,
    "toilet": 78,
    "curtains": 75,
    "door": 74,
    "pouf": 68,
    "chair": 64,
    "office_chair": 64,
    "floor_lamp": 58,
    "lamp": 58,
    "arc_lamp": 58,
    "plant": 56,
    "nightstand": 52,
    "mirror": 50,
    "wall_art": 46,
    "rug": 42,
    "chandelier": 38,
    "light_spot": 32,
}


def _wall_center_point(wall_name: str, w_m: float, l_m: float, h_m: float) -> tuple[float, float, float]:
    wl = str(wall_name or "").lower()
    if "север" in wl:
        return (w_m * 0.5, h_m * 0.48, 0.0)
    if "юг" in wl:
        return (w_m * 0.5, h_m * 0.48, l_m)
    if "запад" in wl:
        return (0.0, h_m * 0.48, l_m * 0.5)
    if "восток" in wl:
        return (w_m, h_m * 0.48, l_m * 0.5)
    return (w_m * 0.5, h_m * 0.48, 0.0)


def filter_visible_layout_items(
    layout_3d: dict[str, Any],
    camera_pose: dict[str, Any] | None,
    aspect: float = 1.5,
    max_items: int = 8,
) -> tuple[list[dict[str, Any]], bool, bool]:
    """
    Проецирует предметы из layout_3d в frustum конкретной камеры и возвращает
    (visible_items_до_max_items, window_visible, door_visible).
    """
    items = list(layout_3d.get("items") or [])
    if not camera_pose:
        seen_k: set[str] = set()
        uniq: list[dict[str, Any]] = []
        for it in items:
            k = str(it.get("kind", ""))
            if k not in seen_k:
                seen_k.add(k)
                uniq.append(it)
            if len(uniq) >= max_items:
                break
        return uniq, True, True

    from modules.photoreal_3d_baker import _camera_basis
    import math as _math

    w_m = float(layout_3d.get("width_m", 3.2))
    l_m = float(layout_3d.get("length_m", 4.2))
    h_m = float(layout_3d.get("height_m", 2.7))

    cam, fwd, right, up, fov_deg = _camera_basis(camera_pose)
    tan_y = _math.tan(_math.radians(max(25.0, min(110.0, fov_deg)) * 0.5))
    tan_x = tan_y * max(0.5, float(aspect))

    def _point_in_frustum(px: float, py: float, pz: float, margin: float = 0.08) -> tuple[bool, float]:
        rx = px - float(cam[0])
        ry = py - float(cam[1])
        rz = pz - float(cam[2])
        zc = rx * float(fwd[0]) + ry * float(fwd[1]) + rz * float(fwd[2])
        if zc <= 0.15:
            return False, 99.0
        xc = rx * float(right[0]) + ry * float(right[1]) + rz * float(right[2])
        yc = rx * float(up[0]) + ry * float(up[1]) + rz * float(up[2])
        u_n = (xc / (zc * tan_x)) * 0.5 + 0.5
        v_n = 0.5 - (yc / (zc * tan_y)) * 0.5
        ok = (-margin <= u_n <= 1.0 + margin) and (-margin <= v_n <= 1.0 + margin)
        return ok, zc

    has_door_item = False
    door_visible = False
    has_curtains_visible = False
    visible_scored: list[tuple[float, dict[str, Any]]] = []

    for it in items:
        kind = str(it.get("kind", ""))
        ew = float(it.get("w_m", it.get("width_m", 0.6)) or 0.6)
        ed = float(it.get("d_m", it.get("depth_m", 0.6)) or 0.6)
        eh = float(it.get("h_m", it.get("height_m", 0.8)) or 0.8)
        rot = abs(float(it.get("rot_deg", it.get("rotation_deg", 0.0)) or 0.0)) % 180.0
        if 45.0 < rot < 135.0:
            ew, ed = ed, ew
        x0 = float(it.get("x_m", 0.0) or 0.0)
        z0 = float(it.get("y_m", 0.0) or 0.0)
        y0 = float(it.get("elevation_m", 0.0) or 0.0)
        if kind == "chandelier":
            y0 = max(0.0, h_m - eh)
        x1, z1, y1 = x0 + ew, z0 + ed, y0 + eh
        cx, cy, cz = (x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5

        pts = (
            (cx, cy, cz),
            (x0, y0 + eh * 0.25, z0),
            (x1, y0 + eh * 0.25, z1),
            (x0, y1, z1),
            (x1, y1, z0),
        )
        hits = 0
        min_z = 99.0
        for px, py, pz in pts:
            ok, zc = _point_in_frustum(px, py, pz)
            if ok:
                hits += 1
                if zc < min_z:
                    min_z = zc

        if kind == "door":
            has_door_item = True
            if hits >= 1:
                door_visible = True
        if kind == "curtains" and hits >= 1:
            has_curtains_visible = True

        if hits >= 1:
            prio = float(_ITEM_PRIORITY.get(kind, 50))
            score = prio + hits * 6.0 - min_z * 2.5
            visible_scored.append((score, it))

    # Проверка видимости окна и двери по положению стен
    wx, wy, wz = _wall_center_point(str(layout_3d.get("window_wall", "Сверху (Север)")), w_m, l_m, h_m)
    win_center_vis, _ = _point_in_frustum(wx, wy, wz, margin=0.14)
    win_left_vis, _ = _point_in_frustum(wx * 0.55 + (0.0 if wx in (0.0, w_m) else 0.0), wy, wz, margin=0.14)
    window_visible = bool(win_center_vis or win_left_vis or has_curtains_visible)

    if not has_door_item:
        dx, dy, dz = _wall_center_point(str(layout_3d.get("door_wall", "Снизу (Юг)")), w_m, l_m, h_m)
        door_visible, _ = _point_in_frustum(dx, dy, dz, margin=0.10)

    visible_scored.sort(key=lambda pair: pair[0], reverse=True)
    picked: list[dict[str, Any]] = []
    seen_kinds: set[str] = set()
    for _sc, it in visible_scored:
        k = str(it.get("kind", ""))
        if k == "door" and not door_visible:
            continue
        if k == "curtains" and not window_visible:
            continue
        if k in seen_kinds:
            continue
        seen_kinds.add(k)
        picked.append(it)
        if len(picked) >= max_items:
            break

    return picked, window_visible, door_visible


def describe_layout_furniture_en(
    layout_3d: dict[str, Any],
    topdown: bool = False,
    camera_pose: dict[str, Any] | None = None,
    max_items: int = 8,
) -> str:
    """
    Описывает реально расставленную пользователем мебель для промпта SD/SDXL.
    При переданном camera_pose фильтрует только видимые в этом кадре предметы (без утечки невидимых дверей/окон).
    """
    window_visible = True
    door_visible = False
    if camera_pose is not None and not topdown:
        items_src, window_visible, door_visible = filter_visible_layout_items(
            layout_3d=layout_3d,
            camera_pose=camera_pose,
            max_items=max_items,
        )
    else:
        items_src = list(layout_3d.get("items") or [])

    counts: dict[str, int] = {}
    order: list[str] = []
    for it in items_src:
        kind = str(it.get("kind", ""))
        if kind not in counts:
            order.append(kind)
        counts[kind] = counts.get(kind, 0) + 1

    phrases: list[str] = []
    for kind in order:
        sing, plur = _KIND_PROMPT_EN.get(kind, (kind.replace("_", " "), kind.replace("_", " ") + "s"))
        n = counts[kind]
        phrases.append(sing if n == 1 else f"{_COUNT_WORDS_EN.get(n, str(n))} {plur}")

    if door_visible and "door" not in counts and not topdown:
        phrases.append("closed wooden interior door with door handle and frame")

    w_m = float(layout_3d.get("width_m", 3.0))
    l_m = float(layout_3d.get("length_m", 4.0))
    window_en = (
        "panoramic window with daylight glass and window frame"
        if layout_3d.get("panoramic_window", True)
        else "glass window with daylight and window frame"
    )
    head = (
        "top-down overhead cutaway floorplan interior"
        if topdown
        else f"interior of {w_m:.1f}x{l_m:.1f}m room"
    )
    furniture = ", ".join(phrases) if phrases else "minimal furniture"
    if window_visible or camera_pose is None or topdown:
        return f"{head} with {furniture}, {window_en}"
    return f"{head} with {furniture}"


def build_initial_layout_3d(layout_spec: dict[str, Any] | None, config: dict[str, Any]) -> dict[str, Any]:
    """Строит начальную редактируемую 3D-расстановку из layout_spec или конфига комнаты."""
    spec = layout_spec or {}
    width_m = float(spec.get("width_m", config.get("width_m", 3.0)))
    length_m = float(spec.get("length_m", config.get("length_m", 4.0)))
    height_m = float(spec.get("height_m", config.get("ceiling_h", 2.7)))
    window_wall = spec.get("window_wall", config.get("window_wall", "Сверху (Север)"))
    if not window_wall or "авто" in str(window_wall).lower() or str(window_wall).strip().lower() == "auto":
        window_wall = "Сверху (Север)"
    door_wall = spec.get("door_wall", config.get("door_wall", "Снизу (Юг)"))
    if not door_wall or "авто" in str(door_wall).lower() or str(door_wall).strip().lower() == "auto":
        door_wall = "Снизу (Юг)"
    panoramic_window = bool(spec.get("panoramic_window", True))

    items_out: list[dict[str, Any]] = []
    for idx, it in enumerate(spec.get("items") or []):
        kind = str(it.get("kind", "armchair"))
        min_d = 0.04 if kind in ("door", "wall_art", "mirror", "curtains") else 0.25
        item_h = round(max(0.02, float(it.get("h_m", _DEFAULT_HEIGHT_BY_KIND.get(kind, 0.85)))), 2)
        raw_elev = it.get("elevation_m")
        if raw_elev is None:
            if kind in ("chandelier", "light_spot"):
                eff_elev = round(max(0.2, height_m - item_h), 2)
            elif kind == "wall_art":
                eff_elev = 1.35
            elif kind == "curtains":
                eff_elev = round(max(0.0, height_m - item_h - 0.04), 2)
            else:
                eff_elev = 0.0
        else:
            eff_elev = round(max(0.0, min(6.0, float(raw_elev))), 2)
        entry_out: dict[str, Any] = {
            "id": str(it.get("id", f"{kind}_{idx}")),
            "kind": kind,
            "label": str(it.get("label", kind)),
            "x_m": round(float(it.get("x_m", 0.5)), 2),
            "y_m": round(float(it.get("y_m", 0.5)), 2),
            "elevation_m": eff_elev,
            "w_m": round(max(min_d, float(it.get("w_m", 0.8))), 2),
            "d_m": round(max(min_d, float(it.get("l_m", it.get("d_m", 0.8)))), 2),
            "h_m": item_h,
            "rot_deg": round(float(it.get("rot_deg", 0.0)), 1),
            "color": str(it.get("color", "#64748b")),
            "light_enabled": bool(it.get("light_enabled", True)),
            "light_intensity": round(float(it.get("light_intensity", 1.15 if kind in ("chandelier", "light_spot") else 1.0)), 2),
            "light_color": str(it.get("light_color", "#ffe8c2")),
        }
        if it.get("texture_url"):
            entry_out["texture_url"] = it.get("texture_url")
        items_out.append(entry_out)

    if not items_out:
        # Стартовый минимальный набор, если до генерации layout_spec ещё не создан
        items_out = [
            {
                "id": "sofa_0",
                "kind": "sofa",
                "label": "Диван",
                "x_m": round(max(0.2, width_m * 0.15), 2),
                "y_m": round(max(0.4, length_m * 0.45), 2),
                "w_m": round(min(2.0, width_m * 0.65), 2),
                "d_m": 0.90,
                "h_m": 0.85,
                "rot_deg": 0.0,
                "color": "#475569",
            },
            {
                "id": "table_0",
                "kind": "coffee_table",
                "label": "Журнальный столик",
                "x_m": round(max(0.3, width_m * 0.35), 2),
                "y_m": round(max(0.3, length_m * 0.25), 2),
                "w_m": 0.85,
                "d_m": 0.55,
                "h_m": 0.45,
                "rot_deg": 0.0,
                "color": "#b48a60",
            },
        ]

    if not any(str(it.get("kind", "")) == "door" for it in items_out):
        d_low = (door_wall or "").lower()
        door_h = round(min(2.10, max(1.85, height_m - 0.12)), 2)
        if "север" in d_low or "сверх" in d_low:
            dx, dy, drot = round(max(0.1, width_m * 0.5 - 0.45), 2), 0.0, 0.0
        elif "запад" in d_low or "слев" in d_low:
            dx, dy, drot = 0.0, round(max(0.1, length_m * 0.5 - 0.45), 2), 90.0
        elif "восток" in d_low or "справ" in d_low:
            dx, dy, drot = round(max(0.0, width_m - 0.14), 2), round(max(0.1, length_m * 0.5 - 0.45), 2), 90.0
        else:
            dx, dy, drot = round(max(0.1, width_m * 0.5 - 0.45), 2), round(max(0.0, length_m - 0.14), 2), 0.0
        items_out.append({
            "id": "door_0",
            "kind": "door",
            "label": "Дверь",
            "x_m": dx,
            "y_m": dy,
            "elevation_m": 0.0,
            "w_m": 0.90,
            "d_m": 0.14,
            "h_m": door_h,
            "rot_deg": drot,
            "color": "#8b684c",
        })

    out_dict: dict[str, Any] = {
        "width_m": round(width_m, 2),
        "length_m": round(length_m, 2),
        "height_m": round(height_m, 2),
        "window_wall": window_wall,
        "door_wall": door_wall,
        "panoramic_window": panoramic_window,
        "texture_mode": str(spec.get("texture_mode", "design") or "design"),
        "items": items_out,
    }
    if isinstance(spec.get("room_textures"), dict):
        out_dict["room_textures"] = spec["room_textures"]
    try:
        from backend.hq_assets_sync import get_hq_library_summary
        out_dict["hq_textures"] = get_hq_library_summary().get("hq_textures") or {}
    except Exception:
        out_dict["hq_textures"] = {}
    return out_dict


def build_technical_scene_from_design(
    layout_spec: dict[str, Any] | None,
    config: dict[str, Any] | None,
    design_views: list[dict[str, Any]] | None = None,
    selectable_zones: list[dict[str, Any]] | None = None,
    empty_room: bool = False,
) -> dict[str, Any]:
    """
    Собирает полную замкнутую «техническую 3D-сцену» (без слепых пятен) из сгенерированного дизайна:
      1. Строит базовую расстановку `layout_3d` по габаритам, окну, двери и найденным объектам.
      2. Снимает реальные цвета найденных предметов с рендеров варианта и привязывает зоны перегенерации.
      3. Дополняет слепые/пустые зоны (дверь, потолочный свет, при необходимости ковёр/акцент в палитре),
         чтобы 3D-коробка была цельной и сразу редактировалась в конструкторе «3. Объекты».
      4. Извлекает чистые текстуры пола/стен/потолка/окна из лучших ракурсов дизайна.
    """
    base = build_initial_layout_3d(layout_spec, config)
    if empty_room:
        base["items"] = [it for it in (base.get("items") or []) if str(it.get("kind", "")) == "door"]
    W = float(base.get("width_m", 3.0))
    L = float(base.get("length_m", 4.0))
    H = float(base.get("height_m", 2.7))
    spec = layout_spec or {}

    kind_aliases: dict[str, tuple[str, ...]] = {
        "pouf": ("pouf", "armchair", "chair"),
        "armchair": ("armchair", "pouf", "sofa"),
        "cabinet": ("cabinet", "wardrobe_sliding", "bookshelf", "dresser"),
        "wardrobe_sliding": ("wardrobe_sliding", "cabinet"),
        "tv_console": ("tv_console", "tv_stand", "dresser"),
        "dining_table": ("dining_table", "table", "desk"),
        "coffee_table": ("coffee_table", "round_table", "nightstand"),
        "wall_art": ("wall_art", "art"),
        "chandelier": ("chandelier", "pendant"),
    }

    # Собираем PIL-ракурсы для снятия реальных цветов предметов с дизайна
    view_pils: dict[int, Any] = {}
    for idx, v in enumerate(design_views or []):
        im = v.get("image") if isinstance(v, dict) else v
        v_idx = int(v.get("view_idx", idx)) if isinstance(v, dict) else idx
        if im is not None:
            view_pils[v_idx] = im

    zones_by_kind: list[dict[str, Any]] = []
    for z in selectable_zones or []:
        if not isinstance(z, dict) or z.get("is_exterior") or z.get("is_surface"):
            continue
        bbox = z.get("bbox_norm")
        if isinstance(bbox, list) and len(bbox) == 4:
            zones_by_kind.append(z)

    try:
        from modules.object_3d_gen import _sample_zone_hex
    except Exception:
        _sample_zone_hex = None
    try:
        from modules.room_3d_viewer import _extract_furniture_patch_texture
    except Exception:
        _extract_furniture_patch_texture = None

    used_zone_ids: set[str] = set()
    items = list(base.get("items") or [])
    for it in items:
        k = str(it.get("kind", ""))
        if k in ("door", "chandelier"):
            continue
        aliases = kind_aliases.get(k, (k,))
        matched_z = None
        for ak in aliases:
            for z in zones_by_kind:
                zid = str(z.get("id", ""))
                if zid in used_zone_ids:
                    continue
                if str(z.get("kind", "")) == ak:
                    matched_z = z
                    break
            if matched_z is not None:
                break
        if matched_z is not None:
            zid = str(matched_z.get("id", ""))
            used_zone_ids.add(zid)
            v_i = int(matched_z.get("view_idx", 0))
            pil_src = view_pils.get(v_i) or (next(iter(view_pils.values()), None))
            bbox_norm = [float(c) for c in matched_z["bbox_norm"]]
            if pil_src is not None and _sample_zone_hex is not None:
                try:
                    it["color"] = _sample_zone_hex(pil_src, bbox_norm)
                except Exception:
                    pass
            if pil_src is not None and _extract_furniture_patch_texture is not None:
                try:
                    ptex = _extract_furniture_patch_texture(pil_src, bbox_norm)
                    if ptex:
                        it["texture_url"] = ptex
                except Exception:
                    pass
            it["zone_id"] = zid
            it["view_idx"] = v_i
            it["bbox_norm"] = list(matched_z["bbox_norm"])

    # Закрываем слепые зоны: гарантируем потолочный светильник и минимум наполнения в пустой комнате
    if H >= 2.15 and not any(str(it.get("kind", "")) == "chandelier" for it in items):
        items.append({
            "id": "tech_chandelier_0",
            "kind": "chandelier",
            "label": "Потолочный светильник",
            "x_m": round(max(0.2, W * 0.5 - 0.22), 2),
            "y_m": round(max(0.2, L * 0.5 - 0.22), 2),
            "elevation_m": round(max(0.2, H - 0.34), 2),
            "w_m": 0.44,
            "d_m": 0.44,
            "h_m": 0.34,
            "rot_deg": 0.0,
            "color": "#e5dcc8",
        })

    if not empty_room:
        floor_items = [it for it in items if str(it.get("kind", "")) not in ("door", "chandelier", "rug")]
        if len(floor_items) == 0 and W >= 1.6 and L >= 1.8:
            accent_hex = str(spec.get("accent_hex") or "#6b7280")
            items.append({
                "id": "tech_pouf_fill",
                "kind": "pouf",
                "label": "Мягкий пуф",
                "x_m": round(max(0.15, W * 0.5 - 0.35), 2),
                "y_m": round(max(0.15, L * 0.5 - 0.35), 2),
                "w_m": round(min(0.75, W * 0.42), 2),
                "d_m": round(min(0.75, L * 0.38), 2),
                "h_m": 0.44,
                "rot_deg": 0.0,
                "color": accent_hex,
            })

        if not any(str(it.get("kind", "")) == "rug" for it in items) and W >= 1.9 and L >= 2.2:
            rug_w = round(min(1.85, max(1.0, W * 0.55)), 2)
            rug_d = round(min(1.45, max(0.95, L * 0.42)), 2)
            items.append({
                "id": "tech_rug_0",
                "kind": "rug",
                "label": "Ковёр",
                "x_m": round(max(0.1, (W - rug_w) * 0.5), 2),
                "y_m": round(max(0.1, (L - rug_d) * 0.5), 2),
                "w_m": rug_w,
                "d_m": rug_d,
                "h_m": 0.03,
                "rot_deg": 0.0,
                "color": str(spec.get("accent_hex") or "#c8bfb2"),
            })

    base["items"] = items
    base["source"] = "technical_from_design"
    base["technical_ready"] = True
    base["blind_spots_filled"] = True
    base["auto_expanded"] = bool(spec.get("auto_expanded", False))
    base["texture_mode"] = str(base.get("texture_mode", "design") or "design")
    base["tech_textures"] = {
        "floor_hex": "#b8966e",
        "wall_hex": "#e2e8f0",
        "ceiling_hex": "#f1f5f9",
    }

    if design_views:
        try:
            from modules.room_3d_viewer import _extract_room_textures
            norm_views = []
            for idx, v in enumerate(design_views):
                im = v.get("image") if isinstance(v, dict) else v
                if im is not None:
                    norm_views.append({"view_idx": int(v.get("view_idx", idx)) if isinstance(v, dict) else idx, "image": im})
            if norm_views:
                base["room_textures"] = _extract_room_textures(norm_views, selectable_zones=selectable_zones)
        except Exception:
            pass

    try:
        from backend.hq_assets_sync import get_hq_library_summary
        hq_sum = get_hq_library_summary()
        base["hq_textures"] = hq_sum.get("hq_textures") or {}
    except Exception:
        base["hq_textures"] = {}

    return base


def _wall_opening_box(wall_name: str, w_m: float, l_m: float, h_m: float, is_window: bool, panoramic: bool):
    """Возвращает 3D AABB оконного или дверного проёма на нужной стене."""
    low = (wall_name or "").lower()
    depth_pad = 0.35
    if is_window:
        y_bot = 0.25 if panoramic else 0.85
        y_top = min(h_m - 0.18, 2.45 if panoramic else 2.25)
        span_ratio = 0.72 if panoramic else 0.50
    else:
        y_bot = 0.0
        y_top = min(h_m - 0.20, 2.10)
        span_ratio = 0.28

    if "север" in low or "сверх" in low:  # z = 0
        span = min(w_m - 0.3, w_m * span_ratio)
        cx = w_m * 0.5
        return (cx - span / 2, y_bot, -depth_pad), (cx + span / 2, y_top, 0.02)
    if "юг" in low or "сниз" in low:  # z = l_m
        span = min(w_m - 0.3, w_m * span_ratio)
        cx = w_m * 0.5
        return (cx - span / 2, y_bot, l_m - 0.02), (cx + span / 2, y_top, l_m + depth_pad)
    if "запад" in low or "слев" in low:  # x = 0
        span = min(l_m - 0.3, l_m * span_ratio)
        cz = l_m * 0.5
        return (-depth_pad, y_bot, cz - span / 2), (0.02, y_top, cz + span / 2)
    # справа / восток: x = w_m
    span = min(l_m - 0.3, l_m * span_ratio)
    cz = l_m * 0.5
    return (w_m - 0.02, y_bot, cz - span / 2), (w_m + depth_pad, y_top, cz + span / 2)


def _intersect_ray_aabb(ray_o: np.ndarray, ray_d: np.ndarray, bmin: tuple, bmax: tuple) -> np.ndarray:
    """Аналитическое пересечение массива лучей (N, 3) с AABB снаружи (возвращает t_hit или inf)."""
    inv_d = np.where(np.abs(ray_d) > 1e-6, 1.0 / ray_d, 1e6)
    bmin_v = np.array(bmin, dtype=np.float32)
    bmax_v = np.array(bmax, dtype=np.float32)
    t1 = (bmin_v - ray_o) * inv_d
    t2 = (bmax_v - ray_o) * inv_d
    tmin = np.max(np.minimum(t1, t2), axis=-1)
    tmax = np.min(np.maximum(t1, t2), axis=-1)
    # Если камера снаружи (tmin > 0) — берём tmin; если внутри, не перекрываем всю сцену
    hit = np.where((tmax >= np.maximum(tmin, 0.0)) & (tmin > 0.05), tmin, np.inf)
    return hit


def render_layout_control_maps(
    layout_3d: dict[str, Any],
    camera_pose: dict[str, Any] | None = None,
    width_px: int = 768,
    height_px: int = 512,
) -> tuple[Image.Image, Image.Image, Image.Image]:
    """
    Выполняет быстрый аналитический 3D ray-cast по расстановке мебели `layout_3d`
    с позиции `camera_pose` и формирует:
      - preview_img: схематичный затенённый вид сцены для визуального контроля,
      - depth_map_img: карту глубины для ControlNet Depth (255 = близко, 0 = далеко),
      - arch_lines_img: карту чётких контуров стен/окна/мебели (белые линии на чёрном) для ControlNet Canny/LSD.
    """
    w_m = float(layout_3d.get("width_m", 3.0))
    l_m = float(layout_3d.get("length_m", 4.0))
    h_m = float(layout_3d.get("height_m", 2.7))

    pose = camera_pose or {}
    cam_x = float(pose.get("x_m", w_m * 0.5))
    cam_y = float(pose.get("y_m", min(h_m - 0.35, 1.45)))
    cam_z = float(pose.get("z_m", max(0.35, l_m - 0.35)))
    yaw_rad = math.radians(float(pose.get("yaw_deg", 0.0)))
    pitch_rad = math.radians(float(pose.get("pitch_deg", -4.0)))
    fov_deg = float(pose.get("fov_deg", 66.0))

    # Базис камеры: при yaw=0 смотрит вдоль -Z (к северной стене z=0)
    fwd = np.array([
        math.cos(pitch_rad) * math.sin(yaw_rad),
        math.sin(pitch_rad),
        -math.cos(pitch_rad) * math.cos(yaw_rad),
    ], dtype=np.float32)
    fwd /= max(1e-6, float(np.linalg.norm(fwd)))
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(fwd, world_up)
    if np.linalg.norm(right) < 1e-4:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        right /= float(np.linalg.norm(right))
    up = np.cross(right, fwd)

    aspect = width_px / float(height_px)
    tan_half_y = math.tan(math.radians(fov_deg * 0.5))
    tan_half_x = tan_half_y * aspect

    u = np.linspace(-1.0, 1.0, width_px, dtype=np.float32) * tan_half_x
    v = np.linspace(1.0, -1.0, height_px, dtype=np.float32) * tan_half_y
    uu, vv = np.meshgrid(u, v)

    dirs = (
        fwd[None, None, :]
        + uu[:, :, None] * right[None, None, :]
        + vv[:, :, None] * up[None, None, :]
    )
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    dirs_flat = dirs.reshape(-1, 3)
    n_rays = dirs_flat.shape[0]
    cam_o = np.array([cam_x, cam_y, cam_z], dtype=np.float32)

    # 1. Пересечение со стенами комнаты (прямоугольник или произвольный полигон) + пол/потолок
    t_best = np.full(n_rays, 25.0, dtype=np.float32)
    obj_id = np.zeros(n_rays, dtype=np.int32)

    room_poly = None
    room_shape = str(layout_3d.get("room_shape", "rect") or "rect").lower()
    raw_poly = layout_3d.get("room_polygon")
    if (room_shape != "rect" or (isinstance(raw_poly, list) and len(raw_poly) >= 3)):
        try:
            from modules.room_geometry import get_effective_room_polygon, point_in_polygon
            cand_poly = get_effective_room_polygon(layout_3d)
            if len(cand_poly) >= 3 and (room_shape != "rect" or len(cand_poly) != 4):
                room_poly = cand_poly
        except Exception:
            room_poly = None

    if room_poly is not None:
        # Пол Y=0 и потолок Y=H (клиппинг по полигону)
        eps = 0.02
        for pid, y_val in ((3, 0.0), (4, h_m)):
            denom = dirs_flat[:, 1]
            valid = np.abs(denom) > 1e-5
            t = np.where(valid, (y_val - cam_o[1]) / np.where(valid, denom, 1.0), np.inf)
            cand_mask = (t > 0.05) & (t < t_best)
            idxs = np.nonzero(cand_mask)[0]
            if idxs.size:
                hx = cam_o[0] + t[idxs] * dirs_flat[idxs, 0]
                hz = cam_o[2] + t[idxs] * dirs_flat[idxs, 2]
                in_poly = np.array([point_in_polygon(float(hx[k]), float(hz[k]), room_poly) for k in range(idxs.size)], dtype=bool)
                ok_idx = idxs[in_poly]
                if ok_idx.size:
                    t_best[ok_idx] = t[ok_idx]
                    obj_id[ok_idx] = pid
        # Вертикальные сегменты стен полигона
        n_v = len(room_poly)
        dx_r = dirs_flat[:, 0]
        dz_r = dirs_flat[:, 2]
        for ei in range(n_v):
            ax, az = float(room_poly[ei][0]), float(room_poly[ei][1])
            bx, bz = float(room_poly[(ei + 1) % n_v][0]), float(room_poly[(ei + 1) % n_v][1])
            ex, ez = bx - ax, bz - az
            denom = dx_r * ez - dz_r * ex
            valid = np.abs(denom) > 1e-5
            qx, qz = ax - cam_o[0], az - cam_o[2]
            t = np.where(valid, (qx * ez - qz * ex) / np.where(valid, denom, 1.0), np.inf)
            s = np.where(valid, (qx * dz_r - qz * dx_r) / np.where(valid, denom, 1.0), -1.0)
            hy = cam_o[1] + t * dirs_flat[:, 1]
            inside = valid & (t > 0.05) & (t < t_best) & (s >= -0.01) & (s <= 1.01) & (hy >= -eps) & (hy <= h_m + eps)
            t_best = np.where(inside, t, t_best)
            obj_id = np.where(inside, 1 + (ei % 4), obj_id)
    else:
        room_planes = [
            (1, 0, 0.0),      # wall X=0
            (2, 0, w_m),      # wall X=W
            (3, 1, 0.0),      # floor Y=0
            (4, 1, h_m),      # ceiling Y=H
            (5, 2, 0.0),      # wall Z=0
            (6, 2, l_m),      # wall Z=L
        ]
        for pid, axis, plane_val in room_planes:
            denom = dirs_flat[:, axis]
            valid = np.abs(denom) > 1e-5
            t = np.where(valid, (plane_val - cam_o[axis]) / np.where(valid, denom, 1.0), np.inf)
            pos_mask = t > 0.05
            hit_pts = cam_o[None, :] + t[:, None] * dirs_flat
            eps = 0.015
            inside = (
                pos_mask
                & (hit_pts[:, 0] >= -eps) & (hit_pts[:, 0] <= w_m + eps)
                & (hit_pts[:, 1] >= -eps) & (hit_pts[:, 1] <= h_m + eps)
                & (hit_pts[:, 2] >= -eps) & (hit_pts[:, 2] <= l_m + eps)
                & (t < t_best)
            )
            t_best = np.where(inside, t, t_best)
            obj_id = np.where(inside, pid, obj_id)

    # 2. Оконная ниша (добавляет реальный углублённый экстерьер на глубине и чёткую раму)
    win_min, win_max = _wall_opening_box(
        layout_3d.get("window_wall", "Сверху (Север)"),
        w_m,
        l_m,
        h_m,
        is_window=True,
        panoramic=bool(layout_3d.get("panoramic_window", True)),
    )
    hit_pts_room = cam_o[None, :] + t_best[:, None] * dirs_flat
    in_window = (
        (hit_pts_room[:, 0] >= win_min[0]) & (hit_pts_room[:, 0] <= win_max[0])
        & (hit_pts_room[:, 1] >= win_min[1]) & (hit_pts_room[:, 1] <= win_max[1])
        & (hit_pts_room[:, 2] >= win_min[2]) & (hit_pts_room[:, 2] <= win_max[2])
    )
    t_best = np.where(in_window, t_best + 2.2, t_best)
    obj_id = np.where(in_window, 7, obj_id)

    has_explicit_door = any(str(it.get("kind", "")) == "door" for it in (layout_3d.get("items") or []))
    if not has_explicit_door:
        door_min, door_max = _wall_opening_box(
            layout_3d.get("door_wall", "Снизу (Юг)"),
            w_m,
            l_m,
            h_m,
            is_window=False,
            panoramic=False,
        )
        in_door = (
            (hit_pts_room[:, 0] >= door_min[0]) & (hit_pts_room[:, 0] <= door_max[0])
            & (hit_pts_room[:, 1] >= door_min[1]) & (hit_pts_room[:, 1] <= door_max[1])
            & (hit_pts_room[:, 2] >= door_min[2]) & (hit_pts_room[:, 2] <= door_max[2])
        )
        obj_id = np.where(in_door, 8, obj_id)

    # 3. Расставленные 3D-объекты мебели (поддержка вращения вокруг Y!)
    shade_map = np.zeros(n_rays, dtype=np.float32)
    shade_map = np.where(obj_id == 3, 0.72, shade_map)  # пол
    shade_map = np.where(obj_id == 4, 0.92, shade_map)  # потолок
    shade_map = np.where(np.isin(obj_id, [1, 2, 5, 6]), 0.82, shade_map)  # стены
    shade_map = np.where(obj_id == 7, 1.00, shade_map)  # окно (яркое)
    shade_map = np.where(obj_id == 8, 0.55, shade_map)  # дверь

    for idx, item in enumerate(layout_3d.get("items") or []):
        iw = float(item.get("w_m", 0.8))
        id_m = float(item.get("d_m", 0.8))
        ih = float(item.get("h_m", 0.85))
        elev_m = float(item.get("elevation_m", 0.0) or 0.0)
        if str(item.get("kind", "")) == "chandelier" and elev_m <= 0.01:
            elev_m = max(0.2, h_m - ih)
        cx = float(item.get("x_m", 0.5)) + iw * 0.5
        cz = float(item.get("y_m", 0.5)) + id_m * 0.5
        cy = elev_m + ih * 0.5
        ang = math.radians(float(item.get("rot_deg", 0.0)))

        cos_a, sin_a = math.cos(ang), math.sin(ang)
        rel_o = cam_o - np.array([cx, cy, cz], dtype=np.float32)
        loc_o = np.array([
            rel_o[0] * cos_a - rel_o[2] * sin_a,
            rel_o[1],
            rel_o[0] * sin_a + rel_o[2] * cos_a,
        ], dtype=np.float32)
        loc_d = np.stack([
            dirs_flat[:, 0] * cos_a - dirs_flat[:, 2] * sin_a,
            dirs_flat[:, 1],
            dirs_flat[:, 0] * sin_a + dirs_flat[:, 2] * cos_a,
        ], axis=-1)

        t_item = _intersect_ray_aabb(
            loc_o[None, :],
            loc_d,
            (-iw * 0.5, -ih * 0.5, -id_m * 0.5),
            (iw * 0.5, ih * 0.5, id_m * 0.5),
        )
        front = t_item < t_best
        t_best = np.where(front, t_item, t_best)
        obj_id = np.where(front, 20 + idx, obj_id)
        shade_map = np.where(front, 0.35 + ((idx % 4) * 0.10), shade_map)

    z_2d = t_best.reshape(height_px, width_px)
    id_2d = obj_id.reshape(height_px, width_px)

    # Нормализация глубины: учитываем высоту камеры (включая вид «Сверху»), чтобы мебель не проваливалась в чёрный
    z_min_valid = float(np.min(z_2d))
    z_max_valid = float(np.max(np.where(z_2d < 24.0, z_2d, z_min_valid + 1.0)))
    if cam_y > h_m + 0.15:
        z_near_norm = max(0.25, z_min_valid * 0.88)
        z_span = max(1.5, (z_max_valid - z_near_norm) * 1.05)
        depth_norm = np.clip(1.0 - (z_2d - z_near_norm) / z_span, 0.04, 1.0)
    else:
        z_far_norm = max(4.2, math.hypot(w_m, l_m) + 2.4)
        depth_norm = np.clip(1.0 - (z_2d - 0.35) / z_far_norm, 0.04, 1.0)
    depth_u8 = np.clip(np.power(depth_norm, 0.85) * 255.0, 10.0, 255.0).astype(np.uint8)
    depth_rgb = cv2.cvtColor(depth_u8, cv2.COLOR_GRAY2RGB)

    # Границы между разными объектами/стенами/окном + градиент глубины -> белые линии на чёрном фоне
    id_diff_x = np.abs(np.diff(id_2d, axis=1, prepend=id_2d[:, :1])) > 0
    id_diff_y = np.abs(np.diff(id_2d, axis=0, prepend=id_2d[:1, :])) > 0
    edge_mask = (id_diff_x | id_diff_y).astype(np.uint8) * 255
    edge_canny = cv2.Canny(depth_u8, 18, 48)
    combined_edges = cv2.bitwise_or(edge_mask, edge_canny)
    combined_edges = cv2.dilate(combined_edges, np.ones((2, 2), np.uint8), iterations=1)
    arch_lines_rgb = cv2.cvtColor(combined_edges, cv2.COLOR_GRAY2RGB)

    # Превью сцены (затенённая 3D-болванка комнаты и мебели)
    preview_gray = np.clip((shade_map.reshape(height_px, width_px) * 0.65 + depth_norm * 0.35) * 255.0, 0, 255).astype(np.uint8)
    preview_bgr = cv2.cvtColor(preview_gray, cv2.COLOR_GRAY2BGR)
    preview_bgr[combined_edges > 0] = (230, 190, 90)
    preview_rgb = cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB)

    return (
        Image.fromarray(preview_rgb, mode="RGB"),
        Image.fromarray(depth_rgb, mode="RGB"),
        Image.fromarray(arch_lines_rgb, mode="RGB"),
    )
