"""
Генератор детализированной библиотеки 3D-моделей (.glb) для каталога конструктора и фото-реконструкции.

Каждый узел/меш внутри .glb получает семантическое имя (`body`, `accent_wood`, `accent_metal`,
`accent_foliage`, `accent_glass`, `accent_screen`, `accent_cushion`), что позволяет 3D-движку
аккуратно переносить цвет/текстуру рендера на корпус, не перекрашивая зелень растений, стёкла,
экраны и металлическую фурнитуру.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np
import trimesh


def _rgba(r: int, g: int, b: int, a: int = 255) -> np.ndarray:
    return np.array([r, g, b, a], dtype=np.uint8)


def _part_box(
    name: str,
    sx: float,
    sy: float,
    sz: float,
    tx: float,
    ty: float,
    tz: float,
    col: tuple[int, int, int] | np.ndarray,
    rot_x: float = 0.0,
    rot_y: float = 0.0,
    rot_z: float = 0.0,
) -> trimesh.Trimesh:
    m = trimesh.creation.box(extents=[max(0.008, sx), max(0.008, sy), max(0.008, sz)])
    if rot_x:
        m.apply_transform(trimesh.transformations.rotation_matrix(rot_x, [1, 0, 0]))
    if rot_y:
        m.apply_transform(trimesh.transformations.rotation_matrix(rot_y, [0, 1, 0]))
    if rot_z:
        m.apply_transform(trimesh.transformations.rotation_matrix(rot_z, [0, 0, 1]))
    m.apply_translation([tx, ty, tz])
    rgba = np.array([col[0], col[1], col[2], 255], dtype=np.uint8)
    m.visual = trimesh.visual.ColorVisuals(mesh=m, face_colors=np.tile(rgba, (len(m.faces), 1)))
    m.metadata["part_name"] = name
    return m


def _part_cyl(
    name: str,
    r_top: float,
    h: float,
    tx: float,
    ty: float,
    tz: float,
    col: tuple[int, int, int],
    sections: int = 16,
    rot_x: float = 0.0,
    rot_z: float = 0.0,
) -> trimesh.Trimesh:
    m = trimesh.creation.cylinder(radius=max(0.006, r_top), height=max(0.01, h), sections=sections)
    # Cylinder в trimesh вытянут по Z -> переводим в Y-up
    m.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [1, 0, 0]))
    if rot_x:
        m.apply_transform(trimesh.transformations.rotation_matrix(rot_x, [1, 0, 0]))
    if rot_z:
        m.apply_transform(trimesh.transformations.rotation_matrix(rot_z, [0, 0, 1]))
    m.apply_translation([tx, ty, tz])
    rgba = np.array([col[0], col[1], col[2], 255], dtype=np.uint8)
    m.visual = trimesh.visual.ColorVisuals(mesh=m, face_colors=np.tile(rgba, (len(m.faces), 1)))
    m.metadata["part_name"] = name
    return m


def _part_cone_frustum(
    name: str,
    r_bottom: float,
    r_top: float,
    h: float,
    tx: float,
    ty: float,
    tz: float,
    col: tuple[int, int, int],
    sections: int = 20,
) -> trimesh.Trimesh:
    angles = np.linspace(0.0, 2.0 * math.pi, sections, endpoint=False)
    verts = []
    # Bottom ring + center, Top ring + center
    for y, r in ((0.0, r_bottom), (h, r_top)):
        for a in angles:
            verts.append([r * math.cos(a), y, r * math.sin(a)])
    bot_c = len(verts)
    verts.append([0.0, 0.0, 0.0])
    top_c = len(verts)
    verts.append([0.0, h, 0.0])
    faces = []
    for i in range(sections):
        ni = (i + 1) % sections
        b0, b1 = i, ni
        t0, t1 = sections + i, sections + ni
        faces.append([b0, b1, t1])
        faces.append([b0, t1, t0])
        faces.append([bot_c, b1, b0])
        faces.append([top_c, t0, t1])
    m = trimesh.Trimesh(vertices=np.array(verts, dtype=np.float32), faces=np.array(faces, dtype=np.int32))
    m.fix_normals()
    m.apply_translation([tx, ty, tz])
    rgba = np.array([col[0], col[1], col[2], 255], dtype=np.uint8)
    m.visual = trimesh.visual.ColorVisuals(mesh=m, face_colors=np.tile(rgba, (len(m.faces), 1)))
    m.metadata["part_name"] = name
    return m


def _part_leaf(tx: float, ty: float, tz: float, yaw: float, pitch: float, length: float, width: float, col: tuple[int, int, int]) -> trimesh.Trimesh:
    """Строит плавный изогнутый трёхсегментный лист растения."""
    pts = []
    faces = []
    segs = 4
    for i in range(segs + 1):
        t = i / segs
        w_cur = width * math.sin(max(0.08, t) * math.pi * 0.92)
        z_cur = t * length
        y_arch = math.sin(t * math.pi) * (length * 0.16) - (t ** 2) * (length * 0.24)
        pts.append([-w_cur * 0.5, y_arch, z_cur])
        pts.append([0.0, y_arch + 0.012, z_cur])
        pts.append([w_cur * 0.5, y_arch, z_cur])
    # Двусторонняя толщина (верх + низ с отступом 4 мм)
    n_top = len(pts)
    for x, y, z in list(pts):
        pts.append([x, y - 0.005, z])
    for i in range(segs):
        r0 = i * 3
        r1 = (i + 1) * 3
        faces.extend([
            [r0, r1, r1 + 1], [r0, r1 + 1, r0 + 1],
            [r0 + 1, r1 + 1, r1 + 2], [r0 + 1, r1 + 2, r0 + 2],
            [n_top + r0, n_top + r1 + 1, n_top + r1], [n_top + r0, n_top + r0 + 1, n_top + r1 + 1],
            [n_top + r0 + 1, n_top + r1 + 2, n_top + r1 + 1], [n_top + r0 + 1, n_top + r0 + 2, n_top + r1 + 2],
        ])
    m = trimesh.Trimesh(vertices=np.array(pts, dtype=np.float32), faces=np.array(faces, dtype=np.int32))
    m.fix_normals()
    m.apply_transform(trimesh.transformations.rotation_matrix(pitch, [1, 0, 0]))
    m.apply_transform(trimesh.transformations.rotation_matrix(yaw, [0, 1, 0]))
    m.apply_translation([tx, ty, tz])
    rgba = np.array([col[0], col[1], col[2], 255], dtype=np.uint8)
    m.visual = trimesh.visual.ColorVisuals(mesh=m, face_colors=np.tile(rgba, (len(m.faces), 1)))
    m.metadata["part_name"] = "accent_foliage"
    return m


def _export_scene_parts(parts: Iterable[trimesh.Trimesh], out_path: Path) -> None:
    grouped: dict[str, list[trimesh.Trimesh]] = {}
    all_parts = list(parts)
    for p in all_parts:
        pname = str(p.metadata.get("part_name") or "body")
        grouped.setdefault(pname, []).append(p)

    # Сначала находим min_y по всей модели, чтобы опустить точно на y = 0
    combo = trimesh.util.concatenate(all_parts)
    min_y = float(combo.bounds[0][1])
    cx = float((combo.bounds[0][0] + combo.bounds[1][0]) * 0.5)
    cz = float((combo.bounds[0][2] + combo.bounds[1][2]) * 0.5)

    scene = trimesh.Scene()
    for pname, plist in grouped.items():
        merged = trimesh.util.concatenate(plist) if len(plist) > 1 else plist[0].copy()
        merged.apply_translation([-cx, -min_y, -cz])
        merged.fix_normals()
        _ = merged.vertex_normals
        scene.add_geometry(merged, node_name=pname, geom_name=pname)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    scene.export(str(out_path), file_type="glb", include_normals=True)


def build_all_catalog_glbs(models_dir: Path) -> list[str]:
    """Создаёт полный набор из 32 детализированных .glb-моделей каталога."""
    wood = (146, 106, 72)
    dark_wood = (92, 66, 46)
    oak = (196, 162, 120)
    fabric = (178, 170, 158)
    cushion = (224, 218, 206)
    white = (234, 232, 228)
    metal = (175, 182, 190)
    dark_metal = (52, 58, 68)
    brass = (206, 174, 96)
    glass = (165, 206, 224)
    screen = (24, 28, 36)
    ceramic = (212, 198, 178)

    created: list[str] = []

    def save(kind: str, parts: list[trimesh.Trimesh]):
        _export_scene_parts(parts, models_dir / f"{kind}.glb")
        created.append(kind)

    # 1. plant (новое детальное растение с горшком, грунтом, стеблями и изогнутыми листьями)
    p_parts = [
        _part_cone_frustum("body", 0.16, 0.22, 0.42, 0, 0, 0, ceramic, sections=20),
        _part_cyl("accent_soil", 0.20, 0.03, 0, 0.405, 0, (70, 52, 38), sections=18),
    ]
    for i in range(9):
        ang = (2.0 * math.pi * i) / 9.0 + (0.25 if i % 2 else 0.0)
        stem_h = 0.48 + (i % 3) * 0.16
        lean = 0.24 + (i % 2) * 0.18
        col_leaf = (62, 118, 66) if i % 2 == 0 else (78, 138, 76)
        p_parts.append(_part_cyl("accent_foliage", 0.012, stem_h, math.sin(ang) * 0.04, 0.40 + stem_h * 0.45, math.cos(ang) * 0.04, (56, 102, 54), 8, rot_x=lean * math.cos(ang), rot_z=-lean * math.sin(ang)))
        p_parts.append(_part_leaf(math.sin(ang) * 0.07, 0.44 + stem_h * 0.85, math.cos(ang) * 0.07, ang, -0.35 + (i % 3) * 0.12, 0.34 + (i % 2) * 0.08, 0.16, col_leaf))
    save("plant", p_parts)

    # 2. sofa (современный скандинавский диван 2.00 x 0.90 x 0.82 с акцентами)
    save("sofa", [
        _part_box("body", 1.98, 0.16, 0.86, 0, 0.22, 0.02, fabric),
        _part_box("body", 1.98, 0.62, 0.18, 0, 0.50, -0.34, fabric),
        _part_box("body", 0.14, 0.44, 0.86, -0.92, 0.36, 0.0, fabric),
        _part_box("body", 0.14, 0.44, 0.86, 0.92, 0.36, 0.0, fabric),
        *[_part_box("accent_cushion", 0.56, 0.13, 0.70, -0.58 + i * 0.58, 0.36, 0.06, cushion) for i in range(3)],
        *[_part_box("accent_cushion", 0.54, 0.34, 0.14, -0.58 + i * 0.58, 0.57, -0.20, cushion, rot_x=0.14) for i in range(3)],
        _part_box("accent_throw", 0.18, 0.26, 0.26, -0.72, 0.50, 0.04, (132, 152, 138), rot_z=0.18),
        _part_box("accent_throw", 0.18, 0.26, 0.26, 0.72, 0.50, 0.04, (186, 146, 118), rot_z=-0.18),
        *[_part_cyl("accent_wood", 0.024, 0.14, lx, 0.07, lz, oak, 12) for lx in (-0.90, 0.90) for lz in (-0.36, 0.36)],
    ])

    # 3. sofa_corner (угловой диван с оттоманкой)
    save("sofa_corner", [
        _part_box("body", 2.50, 0.18, 0.90, 0.0, 0.22, -0.30, fabric),
        _part_box("body", 0.90, 0.18, 1.55, 0.80, 0.22, 0.02, fabric),
        _part_box("body", 2.50, 0.64, 0.20, 0.0, 0.54, -0.66, fabric),
        _part_box("body", 0.16, 0.48, 0.90, -1.16, 0.38, -0.30, fabric),
        _part_box("body", 0.16, 0.48, 1.55, 1.16, 0.38, 0.02, fabric),
        *[_part_box("accent_cushion", 0.68, 0.14, 0.72, -0.70 + i * 0.72, 0.38, -0.25, cushion) for i in range(3)],
        _part_box("accent_cushion", 0.72, 0.14, 0.74, 0.78, 0.38, 0.42, cushion),
        *[_part_box("accent_cushion", 0.66, 0.36, 0.14, -0.70 + i * 0.72, 0.60, -0.50, cushion, rot_x=0.14) for i in range(3)],
        *[_part_cyl("accent_wood", 0.025, 0.12, lx, 0.06, lz, oak, 10) for lx in (-1.12, 1.12) for lz in (-0.64, 0.68)],
    ])

    # 4. armchair (современное скандинавское кресло 0.78 x 0.80 x 0.82)
    save("armchair", [
        _part_box("body", 0.78, 0.16, 0.78, 0, 0.22, 0.01, fabric),
        _part_box("body", 0.78, 0.62, 0.16, 0, 0.52, -0.31, fabric),
        _part_box("body", 0.12, 0.44, 0.78, -0.33, 0.35, 0.01, fabric),
        _part_box("body", 0.12, 0.44, 0.78, 0.33, 0.35, 0.01, fabric),
        _part_box("accent_cushion", 0.52, 0.13, 0.64, 0, 0.36, 0.06, cushion),
        _part_box("accent_cushion", 0.50, 0.34, 0.14, 0, 0.56, -0.18, cushion, rot_x=0.16),
        *[_part_cyl("accent_wood", 0.024, 0.14, lx, 0.07, lz, oak, 12) for lx in (-0.32, 0.32) for lz in (-0.30, 0.32)],
    ])

    # 5. chair & 6. office_chair (точные габариты 0.48 x 0.82 x 0.50)
    save("chair", [
        _part_box("accent_cushion", 0.46, 0.06, 0.46, 0, 0.45, 0.01, cushion),
        _part_box("body", 0.48, 0.03, 0.48, 0, 0.41, 0, oak),
        _part_box("body", 0.46, 0.36, 0.05, 0, 0.64, -0.21, oak, rot_x=0.06),
        *[_part_cyl("accent_wood", 0.02, 0.41, lx, 0.205, lz, oak, 10) for lx in (-0.20, 0.20) for lz in (-0.20, 0.20)],
    ])
    save("office_chair", [
        _part_cyl("accent_metal", 0.025, 0.34, 0, 0.24, 0, dark_metal, 12),
        *[_part_box("accent_metal", 0.56, 0.03, 0.04, 0, 0.06, 0, dark_metal, rot_y=i * math.pi / 5) for i in range(5)],
        _part_box("body", 0.50, 0.09, 0.50, 0, 0.45, 0, (62, 68, 78)),
        _part_box("body", 0.46, 0.52, 0.08, 0, 0.74, -0.21, (62, 68, 78), rot_x=0.08),
        _part_box("accent_metal", 0.06, 0.22, 0.26, -0.27, 0.56, 0, dark_metal),
        _part_box("accent_metal", 0.06, 0.22, 0.26, 0.27, 0.56, 0, dark_metal),
    ])

    # 7. pouf (мягкий фактурный пуф с дубовым цоколем)
    save("pouf", [
        _part_cyl("body", 0.30, 0.31, 0, 0.20, 0, fabric, 24),
        _part_cyl("accent_cushion", 0.28, 0.08, 0, 0.38, 0, cushion, 24),
        _part_cyl("accent_wood", 0.26, 0.05, 0, 0.025, 0, oak, 24),
    ])

    # 8. coffee_table, 9. round_table, 10. dining_table, 11. desk
    save("coffee_table", [
        _part_box("body", 0.85, 0.045, 0.55, 0, 0.425, 0, oak),
        _part_box("accent_wood", 0.76, 0.025, 0.44, 0, 0.17, 0, wood),
        *[_part_cyl("accent_wood", 0.022, 0.40, lx, 0.20, lz, oak, 10) for lx in (-0.36, 0.36) for lz in (-0.21, 0.21)],
    ])
    save("round_table", [
        _part_cyl("body", 0.52, 0.05, 0, 0.725, 0, oak, 28),
        _part_cyl("accent_wood", 0.06, 0.68, 0, 0.36, 0, dark_wood, 18),
        _part_cyl("accent_wood", 0.28, 0.03, 0, 0.015, 0, dark_wood, 24),
    ])
    save("dining_table", [
        _part_box("body", 1.35, 0.055, 0.85, 0, 0.72, 0, oak),
        *[_part_box("accent_wood", 0.065, 0.69, 0.065, lx, 0.345, lz, dark_wood) for lx in (-0.58, 0.58) for lz in (-0.34, 0.34)],
    ])
    save("desk", [
        _part_box("body", 1.20, 0.045, 0.60, 0, 0.725, 0, oak),
        _part_box("body", 0.36, 0.70, 0.56, 0.38, 0.35, 0, wood),
        _part_box("accent_metal", 0.04, 0.70, 0.52, -0.54, 0.35, 0, dark_metal),
        *[_part_box("accent_metal", 0.10, 0.018, 0.02, 0.38, 0.22 + i * 0.20, 0.29, brass) for i in range(3)],
    ])

    # 12. bed (1.60 x 2.05 x 0.95 — каркас дуб, мягкое изголовье, матрас/подушки, контрастный плед)
    save("bed", [
        _part_box("accent_wood", 1.60, 0.18, 2.02, 0, 0.19, 0.01, oak),
        *[_part_cyl("accent_wood", 0.028, 0.10, lx, 0.05, lz, dark_wood, 10) for lx in (-0.74, 0.74) for lz in (-0.94, 0.94)],
        _part_box("body", 1.60, 0.94, 0.11, 0, 0.47, -0.97, fabric),
        _part_box("accent_cushion", 1.52, 0.22, 1.88, 0, 0.35, 0.04, cushion),
        _part_box("accent_throw", 1.56, 0.07, 1.18, 0, 0.47, 0.38, (148, 128, 108)),
        _part_box("accent_cushion", 0.56, 0.12, 0.38, -0.38, 0.51, -0.66, cushion),
        _part_box("accent_cushion", 0.56, 0.12, 0.38, 0.38, 0.51, -0.66, cushion),
    ])

    # 13. nightstand & 14. dresser (реалистичные 0.46x0.52x0.40 и 1.00x0.86x0.45)
    save("nightstand", [
        _part_box("body", 0.46, 0.44, 0.40, 0, 0.29, 0, wood),
        _part_box("accent_wood", 0.48, 0.03, 0.42, 0, 0.515, 0, oak),
        *[_part_box("accent_metal", 0.11, 0.02, 0.025, 0, 0.20 + i * 0.20, 0.21, brass) for i in range(2)],
        *[_part_cyl("accent_wood", 0.018, 0.07, lx, 0.035, lz, dark_wood, 8) for lx in (-0.19, 0.19) for lz in (-0.16, 0.16)],
    ])
    save("dresser", [
        _part_box("body", 1.00, 0.74, 0.45, 0, 0.45, 0, wood),
        # Тёмные теневые швы между ящиками + деревянные фасады (без fabric!), чтобы SD не превращал комод в мягкий пуф/ткань
        *[_part_box("accent_wood", 0.96, 0.014, 0.016, 0, 0.315 + row * 0.23, 0.226, dark_wood) for row in range(2)],
        *[_part_box("accent_wood", 0.92, 0.195, 0.028, 0, 0.20 + row * 0.23, 0.232, oak) for row in range(3)],
        _part_box("accent_wood", 1.06, 0.045, 0.49, 0, 0.84, 0.01, oak),
        *[_part_box("accent_metal", 0.16, 0.022, 0.032, sx, 0.20 + row * 0.23, 0.254, brass) for row in range(3) for sx in (-0.24, 0.24)],
        *[_part_cyl("accent_wood", 0.024, 0.08, lx, 0.04, lz, dark_wood, 10) for lx in (-0.44, 0.44) for lz in (-0.18, 0.18)],
    ])

    # 15. cabinet & 16. wardrobe_sliding (с рельефными створками, разделительным швом, цоколем и ручками)
    save("cabinet", [
        _part_box("body", 1.20, 2.10, 0.54, 0, 1.14, -0.02, fabric),
        _part_box("body", 0.575, 2.02, 0.035, -0.295, 1.13, 0.268, fabric),
        _part_box("body", 0.575, 2.02, 0.035, 0.295, 1.13, 0.268, fabric),
        _part_box("accent_wood", 1.22, 0.04, 0.58, 0, 2.18, 0.0, oak),
        _part_box("accent_wood", 1.16, 0.09, 0.54, 0, 0.045, 0, dark_wood),
        _part_box("accent_metal", 0.022, 0.36, 0.03, -0.06, 1.10, 0.295, brass),
        _part_box("accent_metal", 0.022, 0.36, 0.03, 0.06, 1.10, 0.295, brass),
    ])
    save("wardrobe_sliding", [
        _part_box("body", 1.80, 2.20, 0.62, 0, 1.12, 0, wood),
        _part_box("accent_glass", 0.82, 2.02, 0.03, -0.44, 1.12, 0.315, glass),
        _part_box("body", 0.82, 2.02, 0.03, 0.44, 1.12, 0.315, oak),
        _part_box("accent_metal", 0.025, 2.08, 0.04, 0.0, 1.12, 0.32, metal),
    ])

    # 17. bookshelf & 18. tv_console
    save("bookshelf", [
        _part_box("body", 0.04, 1.95, 0.38, -0.48, 0.975, 0, dark_wood),
        _part_box("body", 0.04, 1.95, 0.38, 0.48, 0.975, 0, dark_wood),
        _part_box("body", 1.00, 1.95, 0.03, 0, 0.975, -0.175, dark_wood),
        *[_part_box("body", 0.96, 0.03, 0.36, 0, 0.06 + i * 0.46, 0, oak) for i in range(5)],
        _part_box("accent_cushion", 0.26, 0.24, 0.20, -0.22, 1.12, 0.02, (168, 88, 72)),
        _part_box("accent_cushion", 0.22, 0.22, 0.20, 0.18, 0.65, 0.02, (84, 118, 136)),
    ])
    save("tv_console", [
        _part_box("body", 1.60, 0.44, 0.42, 0, 0.25, 0, wood),
        _part_cyl("accent_metal", 0.04, 0.22, 0, 0.56, -0.06, dark_metal, 12),
        _part_box("accent_screen", 1.28, 0.72, 0.05, 0, 0.96, -0.06, screen),
        _part_box("accent_metal", 1.32, 0.76, 0.03, 0, 0.96, -0.08, dark_metal),
    ])

    # 19. kitchen & 20. kitchen_island
    save("kitchen", [
        _part_box("body", 2.20, 0.84, 0.60, 0, 0.42, 0, fabric),
        _part_box("body", 2.24, 0.05, 0.64, 0, 0.865, 0.01, white),
        _part_box("body", 2.20, 0.72, 0.34, 0, 1.88, -0.13, white),
        _part_box("accent_metal", 0.52, 0.03, 0.44, -0.52, 0.895, 0.0, dark_metal),
        _part_box("accent_metal", 0.48, 0.02, 0.42, 0.50, 0.89, 0.0, metal),
        _part_cyl("accent_metal", 0.016, 0.22, 0.50, 1.00, -0.16, metal, 10),
    ])
    save("kitchen_island", [
        _part_box("body", 1.60, 0.86, 0.84, 0, 0.43, 0, fabric),
        _part_box("body", 1.70, 0.06, 0.96, 0, 0.89, 0.04, white),
    ])

    # 21. fridge & 22. washer
    save("fridge", [
        _part_box("body", 0.88, 1.98, 0.68, 0, 0.99, 0, metal),
        _part_box("accent_metal", 0.03, 0.58, 0.04, -0.05, 1.25, 0.35, dark_metal),
        _part_box("accent_metal", 0.03, 0.58, 0.04, 0.05, 1.25, 0.35, dark_metal),
    ])
    save("washer", [
        _part_box("body", 0.60, 0.85, 0.56, 0, 0.425, 0, white),
        _part_box("accent_glass", 0.32, 0.32, 0.06, 0, 0.44, 0.27, glass),
        _part_box("accent_metal", 0.56, 0.12, 0.03, 0, 0.78, 0.28, metal),
    ])

    # 23. bathtub, 24. vanity, 25. toilet
    save("bathtub", [
        _part_box("body", 1.65, 0.56, 0.74, 0, 0.28, 0, white),
        _part_box("accent_glass", 1.44, 0.04, 0.56, 0, 0.55, 0, (195, 224, 236)),
        _part_cyl("accent_metal", 0.025, 0.22, -0.68, 0.65, 0, metal, 12),
    ])
    save("vanity", [
        _part_box("body", 0.85, 0.78, 0.48, 0, 0.39, 0, wood),
        _part_box("body", 0.88, 0.08, 0.50, 0, 0.82, 0, white),
        _part_cyl("accent_metal", 0.02, 0.18, 0, 0.94, -0.15, metal, 10),
        _part_box("accent_glass", 0.80, 0.72, 0.03, 0, 1.48, -0.22, glass),
    ])
    save("toilet", [
        _part_cyl("body", 0.18, 0.38, 0, 0.19, 0.06, white, 18),
        _part_box("body", 0.36, 0.06, 0.40, 0, 0.40, 0.06, white),
        _part_box("body", 0.36, 0.44, 0.18, 0, 0.62, -0.18, white),
    ])

    # 26. lamp & 27. arc_lamp & 28. chandelier
    save("lamp", [
        _part_cyl("accent_metal", 0.17, 0.03, 0, 0.015, 0, dark_metal, 20),
        _part_cyl("accent_metal", 0.018, 1.38, 0, 0.70, 0, brass, 12),
        _part_cone_frustum("body", 0.22, 0.14, 0.32, 0, 1.32, 0, cushion, sections=22),
    ])
    save("arc_lamp", [
        _part_cyl("accent_metal", 0.20, 0.04, 0, 0.02, -0.45, dark_metal, 20),
        _part_cyl("accent_metal", 0.018, 1.50, 0, 0.75, -0.45, brass, 12),
        _part_box("accent_metal", 0.03, 0.03, 0.85, 0, 1.72, -0.04, brass, rot_x=0.35),
        _part_cone_frustum("body", 0.20, 0.10, 0.24, 0, 1.56, 0.36, white, sections=22),
    ])
    save("chandelier", [
        _part_cyl("accent_metal", 0.06, 0.04, 0, 0.66, 0, dark_metal, 16),
        _part_cyl("accent_metal", 0.014, 0.38, 0, 0.47, 0, brass, 10),
        _part_cyl("accent_metal", 0.30, 0.022, 0, 0.26, 0, brass, 24),
        *[_part_cyl("accent_cushion", 0.062, 0.11, 0.27 * math.cos(i * math.pi / 3), 0.19, 0.27 * math.sin(i * math.pi / 3), (255, 248, 232), 14) for i in range(6)],
    ])

    # 29. mirror, 30. wall_art, 31. curtains
    save("mirror", [
        _part_box("body", 0.72, 1.68, 0.05, 0, 0.84, 0, brass),
        _part_box("accent_glass", 0.64, 1.60, 0.03, 0, 0.84, 0.02, glass),
    ])
    save("wall_art", [
        _part_box("body", 0.90, 0.65, 0.04, 0, 0.325, 0, dark_wood),
        _part_box("accent_cushion", 0.82, 0.57, 0.03, 0, 0.325, 0.015, cushion),
    ])
    # Реалистичные шторы: тёмный карниз, плавные боковые тканевые портьеры и центральный ровный белый тюль
    # (без жёстких зазоров между цилиндрами, чтобы Canny не читал шторы как деревянные рейки!)
    curtain_parts = [
        _part_cyl("accent_metal", 0.018, 2.16, 0, 2.38, 0.01, dark_metal, 12, rot_z=math.pi / 2.0),
        _part_cyl("accent_metal", 0.028, 0.04, -1.08, 2.38, 0.01, brass, 12, rot_z=math.pi / 2.0),
        _part_cyl("accent_metal", 0.028, 0.04, 1.08, 2.38, 0.01, brass, 12, rot_z=math.pi / 2.0),
        # Центральный гладкий полупрозрачный слой тюля (низкий контраст, мягкое полотно)
        _part_box("accent_cushion", 1.08, 2.30, 0.014, 0.0, 1.18, -0.018, (242, 245, 248)),
    ]
    for side_sign in (-1.0, 1.0):
        base_x = side_sign * 0.78
        # Непрерывная основа портьеры без просветов + мягкие закруглённые складки поверх
        curtain_parts.append(_part_box("body", 0.50, 2.32, 0.032, base_x, 1.18, 0.024, cushion))
        for p_idx in range(4):
            u = (p_idx / 3.0) - 0.5
            px = base_x + u * 0.36
            pz = 0.042 + 0.014 * math.sin(p_idx * math.pi)
            curtain_parts.append(_part_cyl("body", 0.056, 2.32, px, 1.18, pz, cushion, sections=14))
        curtain_parts.append(_part_cyl("accent_metal", 0.022, 0.018, base_x - 0.14, 2.37, 0.01, brass, sections=10, rot_z=math.pi / 2.0))
        curtain_parts.append(_part_cyl("accent_metal", 0.022, 0.018, base_x + 0.14, 2.37, 0.01, brass, sections=10, rot_z=math.pi / 2.0))
    save("curtains", curtain_parts)

    # 32. rug
    save("rug", [
        _part_box("body", 2.00, 0.024, 1.40, 0, 0.012, 0, fabric),
        _part_box("accent_cushion", 1.84, 0.026, 1.24, 0, 0.014, 0, cushion),
    ])

    # 33. door (выраженная коробка/наличник, филёнки и контрастная нажимная ручка, чтобы SD не делал зеркало)
    save("door", [
        _part_box("body", 0.075, 2.12, 0.16, -0.43, 1.06, 0, dark_wood),
        _part_box("body", 0.075, 2.12, 0.16, 0.43, 1.06, 0, dark_wood),
        _part_box("body", 0.94, 0.08, 0.16, 0, 2.08, 0, dark_wood),
        _part_box("body", 0.78, 2.02, 0.055, 0, 1.01, 0, wood),
        _part_box("accent_wood", 0.60, 0.80, 0.075, 0, 1.44, 0.008, oak),
        _part_box("accent_wood", 0.60, 0.60, 0.075, 0, 0.49, 0.008, oak),
        _part_box("accent_metal", 0.045, 0.14, 0.018, 0.30, 1.00, 0.038, dark_metal),
        _part_box("accent_metal", 0.13, 0.028, 0.048, 0.255, 1.02, 0.062, brass),
        _part_box("accent_metal", 0.045, 0.14, 0.018, 0.30, 1.00, -0.038, dark_metal),
        _part_box("accent_metal", 0.13, 0.028, 0.048, 0.255, 1.02, -0.062, brass),
    ])

    # 34. light_spot (передвижной точечный светильник / спот)
    save("light_spot", [
        _part_cyl("accent_metal", 0.10, 0.04, 0, 0.21, 0, dark_metal, 18),
        _part_cyl("accent_metal", 0.022, 0.10, 0, 0.15, 0, brass, 12),
        _part_cone_frustum("accent_metal", 0.08, 0.055, 0.11, 0, 0.03, 0, dark_metal, sections=18),
        _part_cyl("accent_cushion", 0.062, 0.022, 0, 0.02, 0, (255, 244, 212), 18),
    ])

    # 35. shoe_rack (обувница с 3 откидными фасадами)
    save("shoe_rack", [
        _part_box("body", 0.80, 0.90, 0.30, 0, 0.49, 0, wood),
        _part_box("accent_wood", 0.82, 0.03, 0.32, 0, 0.94, 0, oak),
        _part_box("accent_wood", 0.74, 0.26, 0.02, 0, 0.77, 0.16, oak),
        _part_box("accent_wood", 0.74, 0.26, 0.02, 0, 0.49, 0.16, oak),
        _part_box("accent_wood", 0.74, 0.26, 0.02, 0, 0.21, 0.16, oak),
        _part_box("accent_metal", 0.16, 0.02, 0.02, 0, 0.83, 0.18, brass),
        _part_box("accent_metal", 0.16, 0.02, 0.02, 0, 0.55, 0.18, brass),
        _part_box("accent_metal", 0.16, 0.02, 0.02, 0, 0.27, 0.18, brass),
        _part_box("accent_metal", 0.04, 0.04, 0.04, -0.35, 0.02, -0.11, dark_metal),
        _part_box("accent_metal", 0.04, 0.04, 0.04, 0.35, 0.02, -0.11, dark_metal),
        _part_box("accent_metal", 0.04, 0.04, 0.04, -0.35, 0.02, 0.11, dark_metal),
        _part_box("accent_metal", 0.04, 0.04, 0.04, 0.35, 0.02, 0.11, dark_metal),
    ])

    # 36. hallway_bench (мягкая банкетка с полкой для обуви)
    save("hallway_bench", [
        _part_box("body", 1.00, 0.10, 0.38, 0, 0.41, 0, fabric),
        _part_box("accent_cushion", 0.96, 0.05, 0.34, 0, 0.45, 0, cushion),
        _part_box("accent_wood", 0.90, 0.025, 0.30, 0, 0.16, 0, oak),
        _part_box("accent_metal", 0.035, 0.36, 0.035, -0.45, 0.18, -0.15, dark_metal),
        _part_box("accent_metal", 0.035, 0.36, 0.035, 0.45, 0.18, -0.15, dark_metal),
        _part_box("accent_metal", 0.035, 0.36, 0.035, -0.45, 0.18, 0.15, dark_metal),
        _part_box("accent_metal", 0.035, 0.36, 0.035, 0.45, 0.18, 0.15, dark_metal),
    ])

    # 37. coat_rack (напольная вешалка-стойка)
    save("coat_rack", [
        _part_cyl("accent_metal", 0.22, 0.04, 0, 0.02, 0, dark_metal, 20),
        _part_cyl("accent_metal", 0.026, 1.72, 0, 0.90, 0, dark_metal, 14),
        _part_box("accent_metal", 0.38, 0.022, 0.022, 0, 1.62, 0, brass),
        _part_box("accent_metal", 0.022, 0.022, 0.38, 0, 1.56, 0, brass),
        _part_box("accent_metal", 0.26, 0.022, 0.022, 0, 1.32, 0, dark_metal),
        _part_cyl("accent_wood", 0.032, 0.06, 0, 1.76, 0, oak, 12),
    ])

    # 38. corner_wardrobe (угловой шкаф Г-образной формы)
    save("corner_wardrobe", [
        _part_box("body", 1.10, 2.20, 0.56, 0, 1.10, -0.27, wood),
        _part_box("body", 0.56, 2.20, 0.54, -0.27, 1.10, 0.28, wood),
        _part_box("accent_wood", 0.50, 2.08, 0.02, 0.26, 1.10, 0.02, oak),
        _part_box("accent_wood", 0.02, 2.08, 0.50, 0.02, 1.10, 0.26, oak),
        _part_box("accent_metal", 0.02, 0.32, 0.025, 0.08, 1.08, 0.04, brass),
        _part_box("accent_metal", 0.025, 0.32, 0.02, 0.04, 1.08, 0.08, brass),
    ])

    # 39. vitrine (шкаф-витрина со стеклянными дверцами)
    save("vitrine", [
        _part_box("body", 0.85, 1.95, 0.40, 0, 0.975, -0.01, dark_wood),
        _part_box("accent_wood", 0.77, 0.03, 0.34, 0, 0.55, 0.0, oak),
        _part_box("accent_wood", 0.77, 0.03, 0.34, 0, 1.05, 0.0, oak),
        _part_box("accent_wood", 0.77, 0.03, 0.34, 0, 1.50, 0.0, oak),
        _part_box("accent_glass", 0.36, 1.72, 0.02, -0.20, 0.98, 0.20, glass),
        _part_box("accent_glass", 0.36, 1.72, 0.02, 0.20, 0.98, 0.20, glass),
        _part_box("accent_metal", 0.02, 0.22, 0.025, -0.04, 1.02, 0.22, brass),
        _part_box("accent_metal", 0.02, 0.22, 0.025, 0.04, 1.02, 0.22, brass),
    ])

    # 40. wall_shelf (подвесная настенная полка)
    save("wall_shelf", [
        _part_box("body", 1.10, 0.04, 0.24, 0, 0.06, 0, oak),
        _part_box("accent_metal", 0.025, 0.14, 0.20, -0.42, 0.13, -0.02, dark_metal),
        _part_box("accent_metal", 0.025, 0.14, 0.20, 0.42, 0.13, -0.02, dark_metal),
        _part_box("accent_wood", 0.18, 0.16, 0.14, -0.18, 0.16, 0, wood),
        _part_cyl("accent_cushion", 0.06, 0.18, 0.24, 0.17, 0, cushion, 12),
    ])

    # 41. vanity_table (туалетный столик с зеркалом)
    save("vanity_table", [
        _part_box("body", 1.00, 0.14, 0.45, 0, 0.70, 0, wood),
        _part_box("accent_wood", 0.44, 0.10, 0.02, -0.24, 0.70, 0.23, oak),
        _part_box("accent_wood", 0.44, 0.10, 0.02, 0.24, 0.70, 0.23, oak),
        _part_box("accent_metal", 0.04, 0.63, 0.04, -0.45, 0.315, -0.18, brass),
        _part_box("accent_metal", 0.04, 0.63, 0.04, 0.45, 0.315, -0.18, brass),
        _part_box("accent_metal", 0.04, 0.63, 0.04, -0.45, 0.315, 0.18, brass),
        _part_box("accent_metal", 0.04, 0.63, 0.04, 0.45, 0.315, 0.18, brass),
        _part_box("accent_metal", 0.56, 0.58, 0.04, 0, 1.06, -0.19, brass),
        _part_box("accent_glass", 0.50, 0.52, 0.025, 0, 1.06, -0.17, glass),
    ])

    # 42. single_bed (односпальная кровать)
    save("single_bed", [
        _part_box("body", 1.00, 0.28, 2.00, 0, 0.14, 0, wood),
        _part_box("accent_cushion", 0.94, 0.22, 1.92, 0, 0.39, 0.02, cushion),
        _part_box("body", 1.00, 0.90, 0.09, 0, 0.45, -0.955, oak),
        _part_box("accent_cushion", 0.58, 0.13, 0.36, 0, 0.55, -0.68, (242, 240, 236)),
        _part_box("accent_cushion", 0.95, 0.08, 1.15, 0, 0.52, 0.36, fabric),
    ])

    # 43. crib (детская кроватка с рейками)
    crib_parts = [
        _part_box("body", 1.25, 0.06, 0.68, 0, 0.32, 0, oak),
        _part_box("accent_cushion", 1.18, 0.11, 0.62, 0, 0.405, 0, (242, 240, 236)),
        _part_box("body", 0.05, 0.95, 0.68, -0.60, 0.475, 0, oak),
        _part_box("body", 0.05, 0.95, 0.68, 0.60, 0.475, 0, oak),
        _part_box("body", 1.25, 0.05, 0.05, 0, 0.90, 0.315, oak),
        _part_box("body", 1.25, 0.05, 0.05, 0, 0.90, -0.315, oak),
    ]
    for ri in range(7):
        rx = -0.48 + ri * 0.16
        crib_parts.append(_part_cyl("accent_wood", 0.015, 0.58, rx, 0.61, 0.315, oak, 8))
        crib_parts.append(_part_cyl("accent_wood", 0.015, 0.58, rx, 0.61, -0.315, oak, 8))
    save("crib", crib_parts)

    # 44. bar_stool (высокий барный стул)
    save("bar_stool", [
        _part_cyl("body", 0.19, 0.06, 0, 0.72, 0, fabric, 20),
        _part_box("accent_cushion", 0.34, 0.22, 0.05, 0, 0.84, -0.17, fabric),
        _part_cyl("accent_metal", 0.02, 0.72, -0.14, 0.36, -0.14, dark_metal, 10),
        _part_cyl("accent_metal", 0.02, 0.72, 0.14, 0.36, -0.14, dark_metal, 10),
        _part_cyl("accent_metal", 0.02, 0.72, -0.14, 0.36, 0.14, dark_metal, 10),
        _part_cyl("accent_metal", 0.02, 0.72, 0.14, 0.36, 0.14, dark_metal, 10),
        _part_box("accent_metal", 0.30, 0.025, 0.025, 0, 0.24, 0.14, brass),
        _part_box("accent_metal", 0.30, 0.025, 0.025, 0, 0.24, -0.14, brass),
    ])

    # 45. dishwasher (посудомоечная машина)
    save("dishwasher", [
        _part_box("body", 0.60, 0.82, 0.58, 0, 0.41, -0.01, (205, 210, 216)),
        _part_box("accent_wood", 0.60, 0.035, 0.60, 0, 0.835, 0, oak),
        _part_box("accent_metal", 0.58, 0.11, 0.02, 0, 0.74, 0.29, dark_metal),
        _part_box("accent_metal", 0.38, 0.022, 0.03, 0, 0.66, 0.31, brass),
    ])

    # 46. oven_tower (высокий кухонный пенал с духовым шкафом)
    save("oven_tower", [
        _part_box("body", 0.60, 2.15, 0.58, 0, 1.075, -0.01, wood),
        _part_box("accent_wood", 0.56, 0.68, 0.02, 0, 0.38, 0.29, oak),
        _part_box("accent_metal", 0.56, 0.58, 0.03, 0, 1.06, 0.29, dark_metal),
        _part_box("accent_glass", 0.46, 0.38, 0.02, 0, 1.03, 0.31, (28, 32, 38)),
        _part_box("accent_metal", 0.42, 0.025, 0.035, 0, 1.25, 0.33, brass),
        _part_box("accent_wood", 0.56, 0.72, 0.02, 0, 1.76, 0.29, oak),
    ])

    # 47. dining_bench (деревянная обеденная скамья)
    save("dining_bench", [
        _part_box("body", 1.30, 0.055, 0.40, 0, 0.43, 0, oak),
        _part_box("accent_wood", 0.055, 0.40, 0.34, -0.56, 0.20, 0, dark_wood),
        _part_box("accent_wood", 0.055, 0.40, 0.34, 0.56, 0.20, 0, dark_wood),
        _part_box("accent_metal", 1.12, 0.035, 0.04, 0, 0.16, 0, dark_metal),
    ])

    # 48. shower_cabin (угловая душевая кабина со стеклом)
    save("shower_cabin", [
        _part_box("body", 0.95, 0.10, 0.95, 0, 0.05, 0, (238, 242, 245)),
        _part_box("accent_glass", 0.92, 1.98, 0.02, 0, 1.09, 0.46, glass),
        _part_box("accent_glass", 0.02, 1.98, 0.92, 0.46, 1.09, 0, glass),
        _part_box("accent_metal", 0.95, 0.035, 0.035, 0, 2.08, 0.46, dark_metal),
        _part_box("accent_metal", 0.035, 0.035, 0.95, 0.46, 2.08, 0, dark_metal),
        _part_box("accent_metal", 0.035, 2.02, 0.035, 0.46, 1.09, 0.46, dark_metal),
        _part_cyl("accent_metal", 0.018, 1.35, -0.38, 1.35, -0.38, dark_metal, 10),
        _part_cyl("accent_metal", 0.12, 0.02, -0.26, 1.98, -0.26, dark_metal, 18),
    ])

    # 49. wall_tv (тонкий настенный телевизор)
    save("wall_tv", [
        _part_box("body", 1.35, 0.78, 0.04, 0, 0.39, 0, dark_metal),
        _part_box("accent_glass", 1.30, 0.73, 0.02, 0, 0.39, 0.02, (20, 24, 30)),
        _part_box("accent_metal", 0.45, 0.25, 0.03, 0, 0.39, -0.03, (60, 64, 70)),
    ])

    # 50. fireplace (современный биокамин с порталом и линией огня)
    save("fireplace", [
        _part_box("body", 1.20, 0.96, 0.34, 0, 0.48, 0, (226, 224, 218)),
        _part_box("accent_wood", 1.26, 0.06, 0.38, 0, 0.97, 0.01, dark_wood),
        _part_box("accent_metal", 0.76, 0.42, 0.22, 0, 0.44, 0.07, (32, 35, 40)),
        _part_box("accent_cushion", 0.56, 0.09, 0.04, 0, 0.32, 0.15, (240, 140, 48)),
    ])

    # 51. wall_sconce (настенное латунное бра)
    save("wall_sconce", [
        _part_cyl("accent_metal", 0.07, 0.03, 0, 0.17, -0.07, brass, 16, rot_x=math.pi / 2.0),
        _part_cyl("accent_metal", 0.015, 0.10, 0, 0.17, -0.01, brass, 10, rot_x=math.pi / 2.0),
        _part_cyl("accent_cushion", 0.075, 0.24, 0, 0.17, 0.04, (252, 236, 200), 18),
    ])

    # 52. track_light (потолочная трековая шина с 3 спотами)
    track_parts = [
        _part_box("accent_metal", 1.20, 0.035, 0.045, 0, 0.19, 0, dark_metal),
    ]
    for sx in (-0.42, 0.0, 0.42):
        track_parts.append(_part_cyl("accent_metal", 0.018, 0.06, sx, 0.15, 0, dark_metal, 10))
        track_parts.append(_part_cyl("accent_metal", 0.042, 0.11, sx, 0.08, 0.02, dark_metal, 14, rot_x=0.35))
        track_parts.append(_part_cyl("accent_cushion", 0.034, 0.015, sx, 0.03, 0.04, (255, 244, 212), 14, rot_x=0.35))
    save("track_light", track_parts)

    # 53. ac_unit (настенный блок кондиционера)
    save("ac_unit", [
        _part_box("body", 0.90, 0.28, 0.22, 0, 0.15, 0, (240, 243, 246)),
        _part_box("accent_metal", 0.84, 0.045, 0.04, 0, 0.04, 0.10, (190, 198, 206)),
        _part_box("accent_metal", 0.12, 0.02, 0.015, 0.30, 0.16, 0.115, dark_metal),
    ])

    # 54. radiator (секционный радиатор отопления)
    rad_parts = [
        _part_box("body", 0.98, 0.045, 0.09, 0, 0.52, 0, (238, 241, 244)),
        _part_box("body", 0.98, 0.045, 0.09, 0, 0.08, 0, (238, 241, 244)),
    ]
    for ri in range(10):
        rx = -0.45 + ri * 0.10
        rad_parts.append(_part_box("body", 0.072, 0.54, 0.10, rx, 0.29, 0, (244, 246, 248)))
    save("radiator", rad_parts)

    return created


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent.parent / "frontend" / "models"
    kinds = build_all_catalog_glbs(out_dir)
    print(f"Built {len(kinds)} detailed .glb models in {out_dir}")
