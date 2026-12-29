"""
Генератор локальной библиотеки реалистичных многодетальных 3D-моделей мебели в формате glTF 2.0 Binary (.glb).
Создаёт 15 детальных моделей для `frontend/models/*.glb` без внешних зависимостей,
с реальными пропорциями, подушками, ножками, столешницами, раковиной/верхними шкафами кухни и PBR-материалами.
"""
from __future__ import annotations

import json
import math
import os
import struct
from typing import Any

import numpy as np

MODELS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "frontend",
    "models",
)


def _create_box_mesh(
    cx: float, cy: float, cz: float,
    sx: float, sy: float, sz: float,
    rot_x: float = 0.0, rot_z: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Строит 3D-параллелепипед с честными гранями и нормалями (24 вершины, 12 треугольников)."""
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    faces = [
        # normal, 4 corners (CCW looking from outside)
        ((0, 0, 1), [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),
        ((0, 0, -1), [(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz)]),
        ((1, 0, 0), [(hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz)]),
        ((-1, 0, 0), [(-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz)]),
        ((0, 1, 0), [(-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz)]),
        ((0, -1, 0), [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)]),
    ]
    verts = []
    norms = []
    inds = []

    rx_c, rx_s = math.cos(rot_x), math.sin(rot_x)
    rz_c, rz_s = math.cos(rot_z), math.sin(rot_z)

    def _xform(px: float, py: float, pz: float, is_dir: bool = False) -> tuple[float, float, float]:
        # Rotate around X then Z
        y1 = py * rx_c - pz * rx_s
        z1 = py * rx_s + pz * rx_c
        x1 = px
        x2 = x1 * rz_c - y1 * rz_s
        y2 = x1 * rz_s + y1 * rz_c
        z2 = z1
        if is_dir:
            return x2, y2, z2
        return x2 + cx, y2 + cy, z2 + cz

    for idx_f, (n, pts) in enumerate(faces):
        base = idx_f * 4
        nx, ny, nz = _xform(n[0], n[1], n[2], is_dir=True)
        for px, py, pz in pts:
            verts.append(_xform(px, py, pz))
            norms.append((nx, ny, nz))
        inds.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    return (
        np.array(verts, dtype=np.float32),
        np.array(norms, dtype=np.float32),
        np.array(inds, dtype=np.uint32),
    )


def _create_cylinder_mesh(
    cx: float, cy: float, cz: float,
    r_top: float, r_bot: float, height: float,
    segments: int = 16,
    hollow: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Строит 3D-цилиндр / конус / абажур с центрированием (cx, cy, cz)."""
    hy = height * 0.5
    verts: list[tuple[float, float, float]] = []
    norms: list[tuple[float, float, float]] = []
    inds: list[int] = []

    slope = (r_bot - r_top) / max(1e-5, height)
    ring_base = len(verts)
    for i in range(segments + 1):
        ang = (2.0 * math.pi * i) / segments
        ca, sa = math.cos(ang), math.sin(ang)
        nlen = math.hypot(1.0, slope)
        nx, ny, nz = ca / nlen, slope / nlen, sa / nlen
        verts.append((cx + r_bot * ca, cy - hy, cz + r_bot * sa))
        norms.append((nx, ny, nz))
        verts.append((cx + r_top * ca, cy + hy, cz + r_top * sa))
        norms.append((nx, ny, nz))

    for i in range(segments):
        b0 = ring_base + i * 2
        inds.extend([b0, b0 + 1, b0 + 2, b0 + 1, b0 + 3, b0 + 2])

    if not hollow:
        # Top cap
        tc = len(verts)
        verts.append((cx, cy + hy, cz))
        norms.append((0.0, 1.0, 0.0))
        for i in range(segments + 1):
            ang = (2.0 * math.pi * i) / segments
            verts.append((cx + r_top * math.cos(ang), cy + hy, cz + r_top * math.sin(ang)))
            norms.append((0.0, 1.0, 0.0))
        for i in range(segments):
            inds.extend([tc, tc + 1 + i + 1, tc + 1 + i])

        # Bottom cap
        bc = len(verts)
        verts.append((cx, cy - hy, cz))
        norms.append((0.0, -1.0, 0.0))
        for i in range(segments + 1):
            ang = (2.0 * math.pi * i) / segments
            verts.append((cx + r_bot * math.cos(ang), cy - hy, cz + r_bot * math.sin(ang)))
            norms.append((0.0, -1.0, 0.0))
        for i in range(segments):
            inds.extend([bc, bc + 1 + i, bc + 1 + i + 1])

    return (
        np.array(verts, dtype=np.float32),
        np.array(norms, dtype=np.float32),
        np.array(inds, dtype=np.uint32),
    )


class _GlbBuilder:
    """Минимальный чистый сборщик glTF 2.0 Binary (.glb) с PBR-материалами."""

    def __init__(self) -> None:
        self.materials: list[dict[str, Any]] = []
        self.primitives: list[dict[str, Any]] = []
        self.buffer_views: list[dict[str, Any]] = []
        self.accessors: list[dict[str, Any]] = []
        self.bin_chunks: list[bytes] = []
        self.byte_offset = 0

    def add_material(
        self,
        name: str,
        rgba: tuple[float, float, float, float],
        roughness: float = 0.72,
        metallic: float = 0.05,
        double_sided: bool = False,
    ) -> int:
        idx = len(self.materials)
        mat: dict[str, Any] = {
            "name": name,
            "pbrMetallicRoughness": {
                "baseColorFactor": [float(c) for c in rgba],
                "metallicFactor": float(metallic),
                "roughnessFactor": float(roughness),
            },
        }
        if double_sided:
            mat["doubleSided"] = True
        self.materials.append(mat)
        return idx

    def _append_bytes(self, raw: bytes, target: int) -> tuple[int, int]:
        pad = (4 - (len(raw) % 4)) % 4
        padded = raw + (b"\x00" * pad)
        bv_idx = len(self.buffer_views)
        self.buffer_views.append({
            "buffer": 0,
            "byteOffset": self.byte_offset,
            "byteLength": len(raw),
            "target": target,
        })
        self.bin_chunks.append(padded)
        self.byte_offset += len(padded)
        return bv_idx, len(raw)

    def add_part(self, mesh_tuple: tuple[np.ndarray, np.ndarray, np.ndarray], material_idx: int) -> None:
        verts, norms, inds = mesh_tuple
        if len(verts) == 0 or len(inds) == 0:
            return
        bv_pos, _ = self._append_bytes(verts.tobytes(), 34962)  # ARRAY_BUFFER
        acc_pos = len(self.accessors)
        self.accessors.append({
            "bufferView": bv_pos,
            "componentType": 5126,
            "count": int(len(verts)),
            "type": "VEC3",
            "min": [float(x) for x in verts.min(axis=0)],
            "max": [float(x) for x in verts.max(axis=0)],
        })

        bv_nrm, _ = self._append_bytes(norms.tobytes(), 34962)
        acc_nrm = len(self.accessors)
        self.accessors.append({
            "bufferView": bv_nrm,
            "componentType": 5126,
            "count": int(len(norms)),
            "type": "VEC3",
        })

        bv_idx, _ = self._append_bytes(inds.tobytes(), 34963)  # ELEMENT_ARRAY_BUFFER
        acc_idx = len(self.accessors)
        self.accessors.append({
            "bufferView": bv_idx,
            "componentType": 5125,  # UNSIGNED_INT
            "count": int(len(inds)),
            "type": "SCALAR",
        })

        self.primitives.append({
            "attributes": {"POSITION": acc_pos, "NORMAL": acc_nrm},
            "indices": acc_idx,
            "material": material_idx,
        })

    def to_glb_bytes(self) -> bytes:
        bin_body = b"".join(self.bin_chunks)
        gltf = {
            "asset": {"version": "2.0", "generator": "ProjectDesign GLB Library 1.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0, "name": "FurnitureRoot"}],
            "meshes": [{"primitives": self.primitives}],
            "materials": self.materials,
            "bufferViews": self.buffer_views,
            "accessors": self.accessors,
            "buffers": [{"byteLength": len(bin_body)}],
        }
        json_raw = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        json_pad = (4 - (len(json_raw) % 4)) % 4
        json_chunk_data = json_raw + (b" " * json_pad)

        bin_pad = (4 - (len(bin_body) % 4)) % 4
        bin_chunk_data = bin_body + (b"\x00" * bin_pad)

        total_len = 12 + 8 + len(json_chunk_data) + 8 + len(bin_chunk_data)
        header = struct.pack("<III", 0x46546C67, 2, total_len)
        json_hdr = struct.pack("<II", len(json_chunk_data), 0x4E4F534A)
        bin_hdr = struct.pack("<II", len(bin_chunk_data), 0x004E4942)
        return header + json_hdr + json_chunk_data + bin_hdr + bin_chunk_data


def _build_sofa_glb() -> bytes:
    """Многодетальный диван (вписывается в условный размер 2.1 x 0.85 x 0.95 м, лицевая часть -> +Z)."""
    b = _GlbBuilder()
    m_fabric = b.add_material("sofa_fabric", (0.82, 0.79, 0.73, 1.0), roughness=0.88, metallic=0.02)
    m_cushion = b.add_material("sofa_cushion", (0.87, 0.84, 0.78, 1.0), roughness=0.90, metallic=0.02)
    m_pillow = b.add_material("sofa_pillow", (0.55, 0.65, 0.58, 1.0), roughness=0.85, metallic=0.02)
    m_wood = b.add_material("wood_legs", (0.36, 0.24, 0.14, 1.0), roughness=0.55, metallic=0.05)

    for lx in (-0.96, 0.96):
        for lz in (-0.40, 0.40):
            b.add_part(_create_cylinder_mesh(lx, 0.06, lz, 0.026, 0.018, 0.12, 12), m_wood)
    # Каркас + сиденье (3 подушки)
    b.add_part(_create_box_mesh(0.0, 0.21, 0.0, 2.08, 0.18, 0.92), m_fabric)
    for px in (-0.58, 0.0, 0.58):
        b.add_part(_create_box_mesh(px, 0.36, 0.06, 0.56, 0.14, 0.74), m_cushion)
    # Спинка (на стороне -Z) и 3 спинные подушки + 2 подлокотника
    b.add_part(_create_box_mesh(0.0, 0.52, -0.37, 2.08, 0.62, 0.20), m_fabric)
    for px in (-0.58, 0.0, 0.58):
        b.add_part(_create_box_mesh(px, 0.59, -0.22, 0.55, 0.34, 0.16, rot_x=-0.16), m_cushion)
    for ax in (-0.95, 0.95):
        b.add_part(_create_box_mesh(ax, 0.43, 0.02, 0.18, 0.42, 0.88), m_fabric)
    # Декоративные боковые подушечки
    b.add_part(_create_box_mesh(-0.75, 0.52, -0.10, 0.18, 0.28, 0.28, rot_z=0.20), m_pillow)
    b.add_part(_create_box_mesh(0.75, 0.52, -0.10, 0.18, 0.28, 0.28, rot_z=-0.20), m_pillow)
    return b.to_glb_bytes()


def _build_armchair_glb() -> bytes:
    b = _GlbBuilder()
    m_velvet = b.add_material("armchair_velvet", (0.76, 0.72, 0.64, 1.0), roughness=0.86, metallic=0.02)
    m_cush = b.add_material("armchair_cush", (0.83, 0.79, 0.71, 1.0), roughness=0.90, metallic=0.02)
    m_wood = b.add_material("wood_legs", (0.34, 0.22, 0.13, 1.0), roughness=0.52, metallic=0.05)

    for lx in (-0.36, 0.36):
        for lz in (-0.35, 0.35):
            b.add_part(_create_cylinder_mesh(lx, 0.075, lz, 0.024, 0.016, 0.15, 12), m_wood)
    b.add_part(_create_box_mesh(0.0, 0.23, 0.0, 0.84, 0.16, 0.84), m_velvet)
    b.add_part(_create_box_mesh(0.0, 0.37, 0.05, 0.56, 0.14, 0.68), m_cush)
    b.add_part(_create_box_mesh(0.0, 0.54, -0.32, 0.84, 0.56, 0.18, rot_x=-0.12), m_velvet)
    for ax in (-0.35, 0.35):
        b.add_part(_create_box_mesh(ax, 0.44, 0.02, 0.14, 0.36, 0.80), m_velvet)
    return b.to_glb_bytes()


def _build_table_glb(kind: str) -> bytes:
    b = _GlbBuilder()
    m_oak = b.add_material("oak_top", (0.74, 0.56, 0.38, 1.0), roughness=0.45, metallic=0.04)
    m_dark = b.add_material("metal_legs", (0.16, 0.18, 0.22, 1.0), roughness=0.38, metallic=0.75)

    if kind == "coffee_table":
        b.add_part(_create_cylinder_mesh(0.0, 0.42, 0.0, 0.45, 0.43, 0.04, 24), m_oak)
        b.add_part(_create_cylinder_mesh(0.0, 0.18, 0.0, 0.32, 0.32, 0.02, 20), m_oak)
        for lx, lz in ((-0.26, -0.26), (0.26, -0.26), (-0.26, 0.26), (0.26, 0.26)):
            b.add_part(_create_cylinder_mesh(lx, 0.21, lz, 0.02, 0.015, 0.42, 10), m_dark)
    elif kind == "desk":
        b.add_part(_create_box_mesh(0.0, 0.73, 0.0, 1.30, 0.04, 0.65), m_oak)
        b.add_part(_create_box_mesh(0.42, 0.37, 0.0, 0.42, 0.68, 0.58), m_oak)
        for lx in (-0.58, 0.60):
            for lz in (-0.27, 0.27):
                b.add_part(_create_box_mesh(lx, 0.36, lz, 0.04, 0.72, 0.04), m_dark)
        # Монитор на столе для распознавания кабинета ControlNet'ом
        b.add_part(_create_box_mesh(0.0, 0.96, -0.18, 0.56, 0.32, 0.03), m_dark)
        b.add_part(_create_box_mesh(0.0, 0.79, -0.19, 0.08, 0.09, 0.08), m_dark)
    else:  # dining_table
        b.add_part(_create_box_mesh(0.0, 0.73, 0.0, 1.40, 0.045, 0.85), m_oak)
        b.add_part(_create_box_mesh(0.0, 0.68, 0.0, 1.26, 0.06, 0.72), m_oak)
        for lx in (-0.61, 0.61):
            for lz in (-0.34, 0.34):
                b.add_part(_create_cylinder_mesh(lx, 0.36, lz, 0.032, 0.024, 0.72, 12), m_oak)
    return b.to_glb_bytes()


def _build_chair_glb() -> bytes:
    b = _GlbBuilder()
    m_wood = b.add_material("chair_wood", (0.58, 0.42, 0.27, 1.0), roughness=0.50, metallic=0.05)
    m_seat = b.add_material("chair_pad", (0.82, 0.80, 0.76, 1.0), roughness=0.85, metallic=0.02)

    for lx in (-0.20, 0.20):
        for lz in (-0.20, 0.20):
            b.add_part(_create_cylinder_mesh(lx, 0.21, lz, 0.018, 0.014, 0.42, 10), m_wood)
    b.add_part(_create_box_mesh(0.0, 0.44, 0.0, 0.48, 0.06, 0.48), m_seat)
    for lx in (-0.20, 0.20):
        b.add_part(_create_box_mesh(lx, 0.62, -0.21, 0.035, 0.40, 0.04, rot_x=-0.10), m_wood)
    b.add_part(_create_box_mesh(0.0, 0.72, -0.22, 0.44, 0.20, 0.04, rot_x=-0.10), m_seat)
    return b.to_glb_bytes()


def _build_bed_glb() -> bytes:
    b = _GlbBuilder()
    m_frame = b.add_material("bed_frame", (0.52, 0.46, 0.40, 1.0), roughness=0.75, metallic=0.02)
    m_matt = b.add_material("bed_mattress", (0.93, 0.92, 0.90, 1.0), roughness=0.90, metallic=0.01)
    m_duvet = b.add_material("bed_duvet", (0.78, 0.81, 0.84, 1.0), roughness=0.88, metallic=0.01)
    m_pil = b.add_material("bed_pillow", (0.96, 0.96, 0.95, 1.0), roughness=0.86, metallic=0.01)

    b.add_part(_create_box_mesh(0.0, 0.14, 0.0, 1.80, 0.28, 2.05), m_frame)
    # Изголовье (-Z)
    b.add_part(_create_box_mesh(0.0, 0.56, -0.96, 1.84, 0.88, 0.12), m_frame)
    # Матрас и одеяло
    b.add_part(_create_box_mesh(0.0, 0.36, 0.04, 1.72, 0.18, 1.92), m_matt)
    b.add_part(_create_box_mesh(0.0, 0.39, 0.28, 1.76, 0.16, 1.42), m_duvet)
    # 2 подушки у изголовья
    for px in (-0.42, 0.42):
        b.add_part(_create_box_mesh(px, 0.50, -0.68, 0.70, 0.12, 0.44, rot_x=0.22), m_pil)
    return b.to_glb_bytes()


def _build_cabinet_glb(kind: str) -> bytes:
    b = _GlbBuilder()
    m_body = b.add_material("cabinet_body", (0.85, 0.82, 0.77, 1.0), roughness=0.62, metallic=0.04)
    m_wood = b.add_material("cabinet_trim", (0.64, 0.48, 0.33, 1.0), roughness=0.55, metallic=0.05)
    m_brass = b.add_material("brass_handle", (0.78, 0.62, 0.32, 1.0), roughness=0.28, metallic=0.88)

    if kind == "bookshelf":
        b.add_part(_create_box_mesh(-0.48, 0.975, 0.0, 0.04, 1.95, 0.38), m_wood)
        b.add_part(_create_box_mesh(0.48, 0.975, 0.0, 0.04, 1.95, 0.38), m_wood)
        b.add_part(_create_box_mesh(0.0, 0.975, -0.17, 0.96, 1.95, 0.03), m_body)
        for sy in (0.08, 0.52, 0.96, 1.42, 1.90):
            b.add_part(_create_box_mesh(0.0, sy, 0.0, 0.96, 0.035, 0.36), m_wood)
        # Книги на полках для правдоподобного силуэта
        b.add_part(_create_box_mesh(-0.22, 0.66, 0.02, 0.24, 0.24, 0.22), m_body)
        b.add_part(_create_box_mesh(0.20, 1.12, 0.02, 0.28, 0.28, 0.22), m_brass)
    elif kind == "tv_console":
        m_screen = b.add_material("tv_screen", (0.09, 0.11, 0.14, 1.0), roughness=0.18, metallic=0.25)
        for lx in (-0.70, 0.70):
            for lz in (-0.15, 0.15):
                b.add_part(_create_cylinder_mesh(lx, 0.08, lz, 0.018, 0.014, 0.16, 10), m_brass)
        b.add_part(_create_box_mesh(0.0, 0.34, 0.0, 1.60, 0.36, 0.42), m_wood)
        for dx in (-0.52, 0.0, 0.52):
            b.add_part(_create_box_mesh(dx, 0.34, 0.215, 0.48, 0.28, 0.02), m_body)
        # Ножка + экран ТВ
        b.add_part(_create_box_mesh(0.0, 0.58, -0.05, 0.22, 0.14, 0.08), m_screen)
        b.add_part(_create_box_mesh(0.0, 0.92, -0.04, 1.18, 0.66, 0.04), m_screen)
    else:  # wardrobe cabinet
        b.add_part(_create_box_mesh(0.0, 1.10, -0.01, 1.20, 2.20, 0.54), m_body)
        for dx in (-0.295, 0.295):
            b.add_part(_create_box_mesh(dx, 1.12, 0.27, 0.57, 2.06, 0.03), m_body)
        for hx in (-0.04, 0.04):
            b.add_part(_create_box_mesh(hx, 1.10, 0.30, 0.018, 0.45, 0.025), m_brass)
    return b.to_glb_bytes()


def _build_kitchen_glb() -> bytes:
    """Многодетальный кухонный гарнитур: нижние тумбы, столешница, мойка/смеситель, открытый фартук и верхние шкафы."""
    b = _GlbBuilder()
    m_lower = b.add_material("kitchen_lower", (0.42, 0.48, 0.52, 1.0), roughness=0.52, metallic=0.06)
    m_stone = b.add_material("kitchen_counter", (0.90, 0.89, 0.86, 1.0), roughness=0.28, metallic=0.05)
    m_upper = b.add_material("kitchen_upper", (0.86, 0.85, 0.82, 1.0), roughness=0.58, metallic=0.04)
    m_steel = b.add_material("kitchen_steel", (0.72, 0.75, 0.78, 1.0), roughness=0.22, metallic=0.90)

    # Нижний ряд с цоколем + 3 фасада + столешница
    b.add_part(_create_box_mesh(0.0, 0.43, 0.0, 2.20, 0.86, 0.58), m_lower)
    for fx in (-0.72, 0.0, 0.72):
        b.add_part(_create_box_mesh(fx, 0.46, 0.30, 0.68, 0.72, 0.02), m_lower)
    b.add_part(_create_box_mesh(0.0, 0.88, 0.02, 2.24, 0.045, 0.64), m_stone)

    # Мойка + изогнутый смеситель и варочная панель на столешнице
    b.add_part(_create_box_mesh(-0.55, 0.905, 0.02, 0.52, 0.02, 0.42), m_steel)
    b.add_part(_create_cylinder_mesh(-0.55, 1.02, -0.14, 0.015, 0.018, 0.22, 10), m_steel)
    b.add_part(_create_box_mesh(-0.55, 1.12, -0.07, 0.028, 0.025, 0.15), m_steel)
    b.add_part(_create_box_mesh(0.55, 0.908, 0.02, 0.58, 0.015, 0.48), m_steel)

    # Задний фартук и верхние навесные шкафы (оставляют реалистичный просвет 0.9..1.48м)
    b.add_part(_create_box_mesh(0.0, 1.22, -0.29, 2.20, 0.64, 0.03), m_stone)
    b.add_part(_create_box_mesh(0.0, 1.85, -0.12, 2.20, 0.70, 0.34), m_upper)
    for ux in (-0.72, 0.0, 0.72):
        b.add_part(_create_box_mesh(ux, 1.85, 0.06, 0.68, 0.66, 0.02), m_upper)
    return b.to_glb_bytes()


def _build_plant_glb() -> bytes:
    b = _GlbBuilder()
    m_pot = b.add_material("ceramic_pot", (0.88, 0.84, 0.78, 1.0), roughness=0.62, metallic=0.04)
    m_soil = b.add_material("soil", (0.24, 0.18, 0.13, 1.0), roughness=0.95, metallic=0.0)
    m_leaf = b.add_material("plant_leaf", (0.22, 0.50, 0.28, 1.0), roughness=0.65, metallic=0.02, double_sided=True)

    b.add_part(_create_cylinder_mesh(0.0, 0.20, 0.0, 0.18, 0.13, 0.40, 18), m_pot)
    b.add_part(_create_cylinder_mesh(0.0, 0.39, 0.0, 0.16, 0.16, 0.03, 16), m_soil)
    b.add_part(_create_cylinder_mesh(0.0, 0.66, 0.0, 0.015, 0.022, 0.54, 8), m_leaf)
    for i in range(10):
        ang = i * (2.0 * math.pi / 10.0)
        tier_y = 0.68 + (i % 3) * 0.18
        r_out = 0.16 + (i % 2) * 0.05
        lx = math.cos(ang) * r_out
        lz = math.sin(ang) * r_out
        b.add_part(_create_box_mesh(lx, tier_y, lz, 0.12, 0.015, 0.28, rot_x=0.45 * math.cos(ang), rot_z=-0.45 * math.sin(ang)), m_leaf)
    return b.to_glb_bytes()


def _build_lamp_glb() -> bytes:
    b = _GlbBuilder()
    m_brass = b.add_material("lamp_brass", (0.76, 0.60, 0.30, 1.0), roughness=0.28, metallic=0.88)
    m_shade = b.add_material("lamp_shade", (0.95, 0.91, 0.82, 1.0), roughness=0.82, metallic=0.02, double_sided=True)

    b.add_part(_create_cylinder_mesh(0.0, 0.025, 0.0, 0.18, 0.19, 0.05, 20), m_brass)
    b.add_part(_create_cylinder_mesh(0.0, 0.78, 0.0, 0.018, 0.02, 1.48, 12), m_brass)
    b.add_part(_create_cylinder_mesh(0.0, 1.48, 0.0, 0.18, 0.24, 0.32, 22, hollow=True), m_shade)
    return b.to_glb_bytes()


def _build_pouf_glb() -> bytes:
    b = _GlbBuilder()
    m_fabric = b.add_material("pouf_fabric", (0.70, 0.72, 0.68, 1.0), roughness=0.88, metallic=0.02)
    m_base = b.add_material("pouf_base", (0.28, 0.24, 0.20, 1.0), roughness=0.55, metallic=0.08)

    b.add_part(_create_cylinder_mesh(0.0, 0.03, 0.0, 0.24, 0.24, 0.06, 20), m_base)
    b.add_part(_create_cylinder_mesh(0.0, 0.22, 0.0, 0.26, 0.27, 0.34, 22), m_fabric)
    b.add_part(_create_cylinder_mesh(0.0, 0.40, 0.0, 0.22, 0.26, 0.04, 22), m_fabric)
    return b.to_glb_bytes()


def _build_rug_glb() -> bytes:
    b = _GlbBuilder()
    m_outer = b.add_material("rug_outer", (0.78, 0.74, 0.67, 1.0), roughness=0.95, metallic=0.0)
    m_inner = b.add_material("rug_inner", (0.64, 0.60, 0.54, 1.0), roughness=0.95, metallic=0.0)
    b.add_part(_create_box_mesh(0.0, 0.010, 0.0, 2.00, 0.020, 1.40), m_outer)
    b.add_part(_create_box_mesh(0.0, 0.016, 0.0, 1.72, 0.012, 1.12), m_inner)
    return b.to_glb_bytes()


MODEL_GENERATORS = {
    "sofa": _build_sofa_glb,
    "armchair": _build_armchair_glb,
    "coffee_table": lambda: _build_table_glb("coffee_table"),
    "dining_table": lambda: _build_table_glb("dining_table"),
    "desk": lambda: _build_table_glb("desk"),
    "chair": _build_chair_glb,
    "bed": _build_bed_glb,
    "cabinet": lambda: _build_cabinet_glb("cabinet"),
    "bookshelf": lambda: _build_cabinet_glb("bookshelf"),
    "tv_console": lambda: _build_cabinet_glb("tv_console"),
    "kitchen": _build_kitchen_glb,
    "plant": _build_plant_glb,
    "lamp": _build_lamp_glb,
    "pouf": _build_pouf_glb,
    "rug": _build_rug_glb,
}


def ensure_glb_models_exist(models_dir: str = MODELS_DIR, force: bool = False) -> list[str]:
    """Гарантирует наличие локальной библиотеки .glb-моделей для всех категорий мебели."""
    expected = [os.path.join(models_dir, f"{kind}.glb") for kind in MODEL_GENERATORS]
    if not force and all(os.path.isfile(p) and os.path.getsize(p) >= 100 for p in expected):
        return expected

    os.makedirs(models_dir, exist_ok=True)
    paths: list[str] = []
    for kind, gen_fn in MODEL_GENERATORS.items():
        out_path = os.path.join(models_dir, f"{kind}.glb")
        if force or not os.path.isfile(out_path) or os.path.getsize(out_path) < 100:
            data = gen_fn()
            with open(out_path, "wb") as f:
                f.write(data)
        paths.append(out_path)
    return paths
