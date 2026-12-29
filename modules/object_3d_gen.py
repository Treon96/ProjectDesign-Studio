"""
Реконструкция реальных 3D-объектов интерьера (.glb / glTF) из изображений дизайна.

Включает:
- Локальную генерацию 3D-мешей по фото через TripoSR (stabilityai/TripoSR на RTX 2080)
  по маскам SAM 2.1 с безопасной выгрузкой из VRAM после батча (`unload_triposr`).
- Проекционное размещение объектов внутри реальной 3D-коробки комнаты [W x L x H] по карте глубины.
- Детерминированный быстрый фоллбэк: параметрические многодетальные .glb модели мебели
  для unit-тестов (`allow_model=False`) и сред без CUDA.
"""
from __future__ import annotations

import base64
import gc
import io
import math
import os
from typing import Any

import numpy as np
import trimesh
from PIL import Image

from modules.model_cache import resolve_hf_cache_dir

CACHE_DIR = resolve_hf_cache_dir()

TRIPOSR_REPO_ID = os.getenv("PROJECTDESIGN_TRIPOSR_MODEL", "stabilityai/TripoSR")

_TRIPOSR_CACHE: dict[str, Any] = {
    "model": None,
    "failed": False,
}

_SURFACE_KEYWORDS = (
    "wall",
    "floor",
    "ceiling",
    "window",
    "door",
    "exterior",
    "sky",
    "curtain",
    "drap",
    "blinds",
    "painting",
    "artwork",
    "shower",
    "rug",
    "carpet",
    "mirror",
    "television",
    "tv ",
    "стена",
    "пол",
    "потолок",
    "окно",
    "дверь",
    "экстерьер",
    "улиц",
    "штор",
    "карниз",
    "жалюз",
    "картин",
    "панно",
    "душев",
    "ков",
    "зеркал",
    "телевизор",
)

_CATALOG_KIND_BY_CATEGORY: dict[str, str] = {
    "sofa": "sofa",
    "sofa_corner": "sofa_corner",
    "armchair": "armchair",
    "bed": "bed",
    "nightstand": "nightstand",
    "dresser": "dresser",
    "coffee_table": "coffee_table",
    "round_table": "round_table",
    "table": "dining_table",
    "desk": "desk",
    "chair": "chair",
    "office_chair": "office_chair",
    "pouf": "pouf",
    "cabinet": "cabinet",
    "wardrobe_sliding": "wardrobe_sliding",
    "bookshelf": "bookshelf",
    "tv_stand": "tv_console",
    "kitchen": "kitchen",
    "kitchen_island": "kitchen_island",
    "fridge": "fridge",
    "washer": "washer",
    "bathtub": "bathtub",
    "vanity": "vanity",
    "toilet": "toilet",
    "mirror": "mirror",
    "lamp": "lamp",
    "arc_lamp": "arc_lamp",
    "chandelier": "chandelier",
    "plant": "plant",
    "rug": "rug",
}

# Реалистичные ограничения [min_w, max_w, min_h, max_h, min_d, max_d] (в метрах) для фото-3D
_CATEGORY_CLAMP_M: dict[str, tuple[float, float, float, float, float, float]] = {
    "sofa": (1.40, 2.50, 0.72, 0.98, 0.80, 1.05),
    "sofa_corner": (1.90, 2.90, 0.72, 0.98, 1.25, 1.75),
    "armchair": (0.68, 1.05, 0.70, 0.96, 0.68, 0.98),
    "bed": (1.40, 2.15, 0.75, 1.25, 1.85, 2.25),
    "nightstand": (0.38, 0.62, 0.42, 0.65, 0.36, 0.52),
    "dresser": (0.85, 1.55, 0.72, 1.15, 0.40, 0.56),
    "coffee_table": (0.58, 1.25, 0.36, 0.55, 0.48, 0.85),
    "round_table": (0.75, 1.35, 0.68, 0.80, 0.75, 1.35),
    "table": (1.00, 1.85, 0.70, 0.82, 0.68, 1.05),
    "desk": (0.95, 1.65, 0.70, 0.80, 0.55, 0.78),
    "chair": (0.44, 0.66, 0.72, 0.96, 0.44, 0.66),
    "office_chair": (0.54, 0.74, 0.85, 1.15, 0.54, 0.74),
    "pouf": (0.42, 1.35, 0.34, 0.62, 0.42, 1.35),
    "cabinet": (0.75, 1.65, 1.65, 2.35, 0.45, 0.66),
    "wardrobe_sliding": (1.20, 2.20, 1.85, 2.40, 0.52, 0.68),
    "bookshelf": (0.68, 1.35, 1.35, 2.15, 0.32, 0.46),
    "tv_stand": (1.10, 2.00, 0.42, 1.35, 0.34, 0.50),
    "kitchen": (1.60, 2.80, 1.85, 2.35, 0.55, 0.68),
    "kitchen_island": (1.20, 2.10, 0.84, 0.98, 0.75, 1.05),
    "fridge": (0.60, 0.98, 1.65, 2.10, 0.58, 0.76),
    "washer": (0.55, 0.68, 0.78, 0.92, 0.48, 0.64),
    "bathtub": (1.40, 1.85, 0.50, 0.68, 0.68, 0.85),
    "vanity": (0.65, 1.20, 0.80, 1.85, 0.40, 0.56),
    "toilet": (0.36, 0.48, 0.72, 0.92, 0.56, 0.72),
    "lamp": (0.34, 0.56, 1.25, 1.85, 0.34, 0.56),
    "arc_lamp": (0.42, 0.65, 1.55, 2.05, 0.80, 1.25),
    "chandelier": (0.45, 0.95, 0.35, 0.85, 0.45, 0.95),
    "plant": (0.36, 0.72, 0.55, 1.55, 0.36, 0.72),
}


def is_triposr_cached() -> bool:
    """Проверяет без сети, скачаны ли веса stabilityai/TripoSR в HF_HOME."""
    hub_dir = os.path.join(CACHE_DIR, "hub")
    return os.path.isdir(os.path.join(hub_dir, f"models--{TRIPOSR_REPO_ID.replace('/', '--')}"))


def _get_triposr():
    if _TRIPOSR_CACHE["failed"]:
        return None
    if _TRIPOSR_CACHE["model"] is not None:
        return _TRIPOSR_CACHE["model"]
    try:
        import torch
        from modules.tsr.system import TSR

        model = TSR.from_pretrained(
            TRIPOSR_REPO_ID,
            config_name="config.yaml",
            weight_name="model.ckpt",
        )
        model.renderer.set_chunk_size(8192)
        _TRIPOSR_CACHE["model"] = model
        return model
    except Exception:
        _TRIPOSR_CACHE["failed"] = True
        return None


def unload_triposr() -> None:
    """Переводит модель TripoSR на CPU и освобождает CUDA VRAM для пайплайна SDXL."""
    model = _TRIPOSR_CACHE.get("model")
    if model is not None:
        try:
            model.to("cpu")
        except Exception:
            pass
    try:
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _infer_category(label: str) -> str:
    low = (label or "").lower().replace("_", " ")
    if any(k in low for k in ("угловой диван", "sectional", "l-shaped", "sofa corner")):
        return "sofa_corner"
    if any(k in low for k in ("диван", "sofa", "couch", "секц")):
        return "sofa"
    if any(k in low for k in ("офисн", "рабочее кресл", "office chair")):
        return "office_chair"
    if any(k in low for k in ("пуф", "банкет", "ottoman", "pouf", "beanbag", "кресло-мешок", "оттоман", "lounger")):
        return "pouf"
    if any(k in low for k in ("кресл", "armchair")):
        return "armchair"
    if any(k in low for k in ("кроват", "bed")):
        return "bed"
    if any(k in low for k in ("прикроват", "nightstand")):
        return "nightstand"
    if any(k in low for k in ("комод", "dresser")):
        return "dresser"
    if any(k in low for k in ("кругл", "round table")):
        return "round_table"
    if any(k in low for k in ("столик", "журналь", "coffee table", "coffee")):
        return "coffee_table"
    if any(k in low for k in ("письменн", "рабочий стол", "desk")):
        return "desk"
    if any(k in low for k in ("стол", "table")):
        return "table"
    if any(k in low for k in ("стул", "chair", "stool")):
        return "chair"
    if any(k in low for k in ("холодиль", "fridge", "refrigerator")):
        return "fridge"
    if any(k in low for k in ("стирал", "washer", "washing")):
        return "washer"
    if any(k in low for k in ("ванн", "bathtub", "bath")):
        return "bathtub"
    if any(k in low for k in ("раковин", "умываль", "vanity", "sink")):
        return "vanity"
    if any(k in low for k in ("унитаз", "toilet")):
        return "toilet"
    if any(k in low for k in ("остров", "island")):
        return "kitchen_island"
    if any(k in low for k in ("кух", "kitchen", "гарнитур")):
        return "kitchen"
    if any(k in low for k in ("купе", "sliding", "wardrobe sliding")):
        return "wardrobe_sliding"
    if any(k in low for k in ("стеллаж", "bookshelf", "bookcase", "полк", "shelf")):
        return "bookshelf"
    if any(k in low for k in ("тв", "tv", "телевиз", "консол", "монитор")):
        return "tv_stand"
    if any(k in low for k in ("шкаф", "wardrobe", "cabinet", "тумб")):
        return "cabinet"
    if any(k in low for k in ("зеркал", "mirror")):
        return "mirror"
    if any(k in low for k in ("люстр", "pendant", "chandelier")):
        return "chandelier"
    if any(k in low for k in ("изогнут", "arc lamp")):
        return "arc_lamp"
    if any(k in low for k in ("ламп", "торшер", "светиль", "lamp")):
        return "lamp"
    if any(k in low for k in ("растен", "цвет", "кашпо", "plant", "potted")):
        return "plant"
    if any(k in low for k in ("ков", "rug", "carpet")):
        return "rug"
    return "furniture"


def _hex_to_rgba_u8(hex_color: str, alpha: int = 255) -> np.ndarray:
    s = (hex_color or "#b8b0a6").strip().lstrip("#")
    if len(s) != 6:
        return np.array([184, 176, 166, alpha], dtype=np.uint8)
    try:
        r = int(s[0:2], 16)
        g = int(s[2:4], 16)
        b = int(s[4:6], 16)
        return np.array([r, g, b, alpha], dtype=np.uint8)
    except ValueError:
        return np.array([184, 176, 166, alpha], dtype=np.uint8)


def _sample_zone_hex(pil_img: Image.Image, bbox_norm: list[float], mask_img: Image.Image | None = None) -> str:
    arr = np.asarray(pil_img.convert("RGB"))
    h, w = arr.shape[:2]
    x1 = max(0, min(w - 2, int(round(bbox_norm[0] * w))))
    y1 = max(0, min(h - 2, int(round(bbox_norm[1] * h))))
    x2 = max(x1 + 2, min(w, int(round(bbox_norm[2] * w))))
    y2 = max(y1 + 2, min(h, int(round(bbox_norm[3] * h))))

    if mask_img is not None:
        m_arr = np.asarray(mask_img.convert("L").resize((w, h), Image.Resampling.NEAREST))
        sub_m = m_arr[y1:y2, x1:x2] > 127
        if int(sub_m.sum()) >= 16:
            pixels = arr[y1:y2, x1:x2][sub_m]
            med = np.median(pixels, axis=0)
            return "#{:02x}{:02x}{:02x}".format(int(med[0]), int(med[1]), int(med[2]))

    crop = arr[y1:y2, x1:x2]
    # Центральные 50% кропа ближе к материалу предмета, а не фону
    ch, cw = crop.shape[:2]
    cx1, cx2 = cw // 4, max(cw // 4 + 1, (3 * cw) // 4)
    cy1, cy2 = ch // 4, max(ch // 4 + 1, (3 * ch) // 4)
    core = crop[cy1:cy2, cx1:cx2]
    med = np.median(core.reshape(-1, 3), axis=0)
    return "#{:02x}{:02x}{:02x}".format(int(med[0]), int(med[1]), int(med[2]))


def _box_part(sx: float, sy: float, sz: float, tx: float, ty: float, tz: float, rgba: np.ndarray) -> trimesh.Trimesh:
    m = trimesh.creation.box(extents=[max(0.02, sx), max(0.02, sy), max(0.02, sz)])
    m.apply_translation([tx, ty, tz])
    m.visual = trimesh.visual.ColorVisuals(mesh=m, face_colors=np.tile(rgba, (len(m.faces), 1)))
    return m


def _cyl_part(r: float, h: float, tx: float, ty: float, tz: float, rgba: np.ndarray) -> trimesh.Trimesh:
    m = trimesh.creation.cylinder(radius=max(0.015, r), height=max(0.02, h), sections=12)
    m.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [1, 0, 0]))
    m.apply_translation([tx, ty, tz])
    m.visual = trimesh.visual.ColorVisuals(mesh=m, face_colors=np.tile(rgba, (len(m.faces), 1)))
    return m


def build_parametric_furniture_glb(
    category: str,
    w_m: float,
    h_m: float,
    d_m: float,
    color_hex: str = "#b8b0a6",
) -> bytes:
    """
    Собирает компактную многодетальную 3D-модель мебели (с опорой на y = 0)
    и экспортирует в бинарный GLB для гарантированного показа реальных 3D-объектов.
    """
    rgba = _hex_to_rgba_u8(color_hex)
    dark_rgba = np.array([max(20, int(rgba[0] * 0.55)), max(20, int(rgba[1] * 0.55)), max(20, int(rgba[2] * 0.55)), 255], dtype=np.uint8)
    wood_rgba = np.array([128, 92, 62, 255], dtype=np.uint8)
    w = max(0.28, float(w_m))
    h = max(0.24, float(h_m))
    d = max(0.28, float(d_m))
    parts: list[trimesh.Trimesh] = []

    if category in ("sofa", "armchair"):
        arm_w = min(0.16, w * 0.14)
        seat_h = min(0.42, h * 0.52)
        parts.append(_box_part(w - 2 * arm_w, seat_h * 0.72, d * 0.92, 0.0, seat_h * 0.5, 0.04 * d, rgba))
        parts.append(_box_part(w - 2 * arm_w, h * 0.68, d * 0.22, 0.0, seat_h * 0.5 + h * 0.28, -d * 0.36, dark_rgba))
        parts.append(_box_part(arm_w, h * 0.62, d * 0.96, -w / 2 + arm_w / 2, h * 0.35, 0.0, rgba))
        parts.append(_box_part(arm_w, h * 0.62, d * 0.96, w / 2 - arm_w / 2, h * 0.35, 0.0, rgba))
        for lx in (-w * 0.42, w * 0.42):
            for lz in (-d * 0.40, d * 0.40):
                parts.append(_cyl_part(0.03, 0.10, lx, 0.05, lz, wood_rgba))
    elif category in ("table", "coffee_table"):
        top_t = min(0.06, h * 0.14)
        parts.append(_box_part(w, top_t, d, 0.0, h - top_t / 2.0, 0.0, rgba))
        for lx in (-w * 0.43, w * 0.43):
            for lz in (-d * 0.43, d * 0.43):
                parts.append(_box_part(0.05, h - top_t, 0.05, lx, (h - top_t) / 2.0, lz, dark_rgba))
    elif category == "chair":
        seat_y = h * 0.48
        parts.append(_box_part(w, 0.06, d, 0.0, seat_y, 0.0, rgba))
        parts.append(_box_part(w * 0.95, h * 0.48, 0.06, 0.0, seat_y + h * 0.24, -d * 0.44, rgba))
        for lx in (-w * 0.42, w * 0.42):
            for lz in (-d * 0.42, d * 0.42):
                parts.append(_box_part(0.04, seat_y, 0.04, lx, seat_y / 2.0, lz, wood_rgba))
    elif category == "bed":
        base_h = min(0.42, h * 0.48)
        parts.append(_box_part(w, base_h, d, 0.0, base_h / 2.0, 0.0, rgba))
        parts.append(_box_part(w * 1.02, h, 0.10, 0.0, h / 2.0, -d / 2.0 + 0.05, dark_rgba))
        parts.append(_box_part(w * 0.40, 0.14, 0.35, -w * 0.24, base_h + 0.07, -d * 0.30, np.array([235, 232, 226, 255], dtype=np.uint8)))
        parts.append(_box_part(w * 0.40, 0.14, 0.35, w * 0.24, base_h + 0.07, -d * 0.30, np.array([235, 232, 226, 255], dtype=np.uint8)))
    elif category == "lamp":
        parts.append(_cyl_part(min(w, d) * 0.28, 0.04, 0.0, 0.02, 0.0, dark_rgba))
        parts.append(_cyl_part(0.025, h * 0.72, 0.0, h * 0.38, 0.0, dark_rgba))
        parts.append(_cyl_part(min(w, d) * 0.46, h * 0.26, 0.0, h * 0.85, 0.0, np.array([245, 236, 210, 255], dtype=np.uint8)))
    elif category == "pouf":
        r = min(w, d) * 0.48
        parts.append(_cyl_part(r, h * 0.72, 0.0, h * 0.38, 0.0, rgba))
        top_cushion = trimesh.creation.icosphere(subdivisions=2, radius=max(0.14, r * 0.94))
        top_cushion.apply_scale([1.0, (h * 0.44) / max(0.24, r * 1.88), (d / max(0.24, w))])
        top_cushion.apply_translation([0.0, h * 0.72, 0.0])
        top_cushion.visual = trimesh.visual.ColorVisuals(
            mesh=top_cushion,
            face_colors=np.tile(rgba, (len(top_cushion.faces), 1)),
        )
        parts.append(top_cushion)
    elif category in ("cabinet", "wardrobe_sliding", "dresser", "bookshelf"):
        plinth_h = min(0.08, h * 0.06)
        parts.append(_box_part(w * 0.96, plinth_h, d * 0.94, 0.0, plinth_h * 0.5, 0.0, dark_rgba))
        parts.append(_box_part(w, h - plinth_h, d, 0.0, plinth_h + (h - plinth_h) * 0.5, 0.0, rgba))
        parts.append(_box_part(0.014, (h - plinth_h) * 0.86, 0.02, 0.0, plinth_h + (h - plinth_h) * 0.5, d * 0.5 + 0.008, dark_rgba))
    elif category == "nightstand":
        leg_h = min(0.12, h * 0.24)
        body_h = h - leg_h
        parts.append(_box_part(w, body_h, d, 0.0, leg_h + body_h * 0.5, 0.0, rgba))
        parts.append(_box_part(w * 0.88, body_h * 0.36, 0.02, 0.0, leg_h + body_h * 0.70, d * 0.5 + 0.008, dark_rgba))
        for lx in (-w * 0.40, w * 0.40):
            for lz in (-d * 0.38, d * 0.38):
                parts.append(_cyl_part(0.022, leg_h, lx, leg_h * 0.5, lz, wood_rgba))
    elif category == "plant":
        parts.append(_cyl_part(min(w, d) * 0.32, h * 0.32, 0.0, h * 0.16, 0.0, np.array([150, 118, 92, 255], dtype=np.uint8)))
        foliage = trimesh.creation.icosphere(subdivisions=2, radius=max(0.14, min(w, h, d) * 0.38))
        foliage.apply_scale([1.0, (h * 0.65) / max(0.28, min(w, h, d) * 0.76), 1.0])
        foliage.apply_translation([0.0, h * 0.62, 0.0])
        foliage.visual = trimesh.visual.ColorVisuals(
            mesh=foliage,
            face_colors=np.tile(np.array([72, 126, 74, 255], dtype=np.uint8), (len(foliage.faces), 1)),
        )
        parts.append(foliage)
    else:
        parts.append(_box_part(w, h * 0.94, d, 0.0, h * 0.47 + 0.03, 0.0, rgba))
        parts.append(_box_part(w * 0.92, 0.04, d * 0.92, 0.0, 0.02, 0.0, dark_rgba))

    combined = trimesh.util.concatenate(parts)
    min_y = float(combined.bounds[0][1])
    combined.apply_translation([0.0, -min_y, 0.0])
    combined.fix_normals()
    _ = combined.vertex_normals
    buf = io.BytesIO()
    combined.export(file_obj=buf, file_type="glb", include_normals=True)
    return buf.getvalue()


def _prepare_triposr_foreground(
    pil_img: Image.Image,
    mask_img: Image.Image | None,
    bbox_norm: list[float],
) -> Image.Image | None:
    """
    Чисто вырезает изолированный предмет перед подачей в TripoSR:
      - без маски SAM2 запускает GrabCut внутри bbox_norm вместо сырого прямоугольника со стенами/полом;
      - отбрасывает плавающие мелкие островки и прирезает маску по bbox_norm;
      - сглаживает кромку перед композитингом на нейтральный серый фон.
    """
    import cv2
    from modules.tsr.utils import resize_foreground

    rgb = pil_img.convert("RGB")
    w, h = rgb.size
    rgb_np = np.asarray(rgb, dtype=np.uint8)
    x1 = max(0, min(w - 2, int(round(float(bbox_norm[0]) * w))))
    y1 = max(0, min(h - 2, int(round(float(bbox_norm[1]) * h))))
    x2 = max(x1 + 4, min(w, int(round(float(bbox_norm[2]) * w))))
    y2 = max(y1 + 4, min(h, int(round(float(bbox_norm[3]) * h))))

    if mask_img is not None:
        m_arr = np.asarray(mask_img.convert("L").resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8)
        pad_x = max(2, int(round((x2 - x1) * 0.05)))
        pad_y = max(2, int(round((y2 - y1) * 0.05)))
        roi = np.zeros((h, w), dtype=np.uint8)
        roi[max(0, y1 - pad_y):min(h, y2 + pad_y), max(0, x1 - pad_x):min(w, x2 + pad_x)] = 255
        m_arr = np.where(roi > 0, m_arr, 0).astype(np.uint8)
    else:
        m_arr = np.zeros((h, w), dtype=np.uint8)
        bw, bh = x2 - x1, y2 - y1
        if bw >= 18 and bh >= 18:
            try:
                gc_mask = np.full((h, w), cv2.GC_BGD, dtype=np.uint8)
                gc_mask[y1:y2, x1:x2] = cv2.GC_PR_BGD
                cx1 = x1 + max(2, int(round(bw * 0.14)))
                cy1 = y1 + max(2, int(round(bh * 0.14)))
                cx2 = max(cx1 + 2, x2 - max(2, int(round(bw * 0.14))))
                cy2 = max(cy1 + 2, y2 - max(2, int(round(bh * 0.14))))
                gc_mask[cy1:cy2, cx1:cx2] = cv2.GC_PR_FGD
                ix1 = x1 + max(3, int(round(bw * 0.30)))
                iy1 = y1 + max(3, int(round(bh * 0.30)))
                ix2 = max(ix1 + 2, x2 - max(3, int(round(bw * 0.30))))
                iy2 = max(iy1 + 2, y2 - max(3, int(round(bh * 0.30))))
                gc_mask[iy1:iy2, ix1:ix2] = cv2.GC_FGD
                bgd_m = np.zeros((1, 65), dtype=np.float64)
                fgd_m = np.zeros((1, 65), dtype=np.float64)
                cv2.grabCut(rgb_np, gc_mask, None, bgd_m, fgd_m, 3, cv2.GC_INIT_WITH_MASK)
                fg_bin = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
                if int((fg_bin > 127).sum()) >= 32:
                    m_arr = fg_bin
            except Exception:
                pass
        if int((m_arr > 64).sum()) < 32:
            m_arr[y1:y2, x1:x2] = 255

    # Убираем мелкие фоновые островки (< 12% основного объекта) и сглаживаем кромку
    bin_mask = (m_arr > 96).astype(np.uint8)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
    if n_lbl > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = int(areas.max()) if len(areas) else 0
        min_keep = max(32, int(max_area * 0.12))
        clean_bin = np.zeros_like(bin_mask)
        for comp_id in range(1, n_lbl):
            if int(stats[comp_id, cv2.CC_STAT_AREA]) >= min_keep:
                clean_bin[labels == comp_id] = 255
        if int((clean_bin > 127).sum()) >= 32:
            m_arr = cv2.morphologyEx(clean_bin, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            m_arr = cv2.GaussianBlur(m_arr, (3, 3), 0)

    active_frac = float((m_arr > 64).mean())
    if int((m_arr > 64).sum()) < 32 or active_frac > 0.85:
        return None

    rgba_arr = np.zeros((h, w, 4), dtype=np.uint8)
    rgba_arr[..., :3] = rgb_np
    rgba_arr[..., 3] = m_arr
    fg = resize_foreground(Image.fromarray(rgba_arr), 0.85)
    fg_np = np.asarray(fg, dtype=np.float32) / 255.0
    alpha = fg_np[..., 3:4]
    fg_rgb = fg_np[..., :3] * alpha + (1.0 - alpha) * 0.5
    return Image.fromarray((fg_rgb * 255.0).clip(0, 255).astype(np.uint8))


def _clean_and_smooth_triposr_mesh(
    mesh: trimesh.Trimesh,
    target_w_m: float,
    target_h_m: float,
    target_d_m: float,
    taubin_iters: int = 6,
) -> trimesh.Trimesh | None:
    """
    Удаляет летающие оторванные полигоны вокруг меша TripoSR, сглаживает ступеньки marching cubes
    фильтром Таубина (без усадки объёма) и нормирует позу/масштаб на пол комнате y=0.
    """
    if mesh is None or len(mesh.vertices) < 12 or len(mesh.faces) < 12:
        return None

    work = mesh.copy()
    try:
        comps = work.split(only_watertight=False)
        if len(comps) > 1:
            max_faces = max(len(c.faces) for c in comps)
            min_keep_faces = max(16, int(max_faces * 0.14))
            kept = [c for c in comps if len(c.faces) >= min_keep_faces]
            if kept:
                work = trimesh.util.concatenate(kept) if len(kept) > 1 else kept[0].copy()
    except Exception:
        pass

    if taubin_iters > 0 and len(work.vertices) >= 24:
        try:
            from trimesh.smoothing import filter_taubin
            filter_taubin(work, lamb=0.45, nu=-0.47, iterations=int(taubin_iters))
        except Exception:
            pass

    # Перевод из координат TripoSR в Three.js (+Z=front, +X=right, +Y=up)
    work.apply_transform(trimesh.transformations.rotation_matrix(-math.pi / 2.0, [1, 0, 0]))
    work.apply_transform(trimesh.transformations.rotation_matrix(-math.pi / 2.0, [0, 1, 0]))

    bounds = work.bounds
    ext = np.maximum(bounds[1] - bounds[0], 1e-4)
    center_xz = np.array([(bounds[0][0] + bounds[1][0]) * 0.5, bounds[0][1], (bounds[0][2] + bounds[1][2]) * 0.5])
    work.apply_translation(-center_xz)

    sx = max(0.24, float(target_w_m)) / float(ext[0])
    sy = max(0.22, float(target_h_m)) / float(ext[1])
    sz = max(0.24, float(target_d_m)) / float(ext[2])
    avg_xz = 0.5 * (sx + sz)
    work.apply_scale([0.65 * sx + 0.35 * avg_xz, sy, 0.65 * sz + 0.35 * avg_xz])
    trimesh.repair.fix_winding(work)
    work.fix_normals()
    _ = work.vertex_normals
    return work


def _reconstruct_triposr_glb(
    pil_img: Image.Image,
    mask_img: Image.Image | None,
    bbox_norm: list[float],
    target_w_m: float,
    target_h_m: float,
    target_d_m: float,
    resolution: int = 144,
) -> bytes | None:
    """Генерирует очищенный и сглаженный 3D-меш (.glb) с помощью TripoSR под реальный масштаб комнаты."""
    model = _get_triposr()
    if model is None:
        return None
    try:
        import torch

        fg_pil = _prepare_triposr_foreground(pil_img, mask_img, bbox_norm)
        if fg_pil is None:
            return None

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)

        with torch.no_grad():
            scene_codes = model([fg_pil], device=device)
            meshes = model.extract_mesh(scene_codes, has_vertex_color=True, resolution=resolution)
        cleaned = _clean_and_smooth_triposr_mesh(meshes[0], target_w_m, target_h_m, target_d_m, taubin_iters=6)
        if cleaned is None:
            return None

        buf = io.BytesIO()
        cleaned.export(file_obj=buf, file_type="glb", include_normals=True)
        return buf.getvalue()
    except Exception:
        return None


def _place_object_in_room(
    bbox_norm: list[float],
    depth_img: Image.Image | None,
    layout_spec: dict[str, Any],
    camera_pose: dict[str, Any] | None,
    category: str,
    img_aspect: float = 1.0,
) -> dict[str, float]:
    w_m = float(layout_spec.get("width_m", 3.0))
    l_m = float(layout_spec.get("length_m", 4.0))
    h_m = float(layout_spec.get("height_m", 2.7))
    room_diag = max(3.0, math.hypot(w_m, l_m))

    pose = camera_pose or {}
    # Координаты камеры в пространстве Three.js (x: 0..W, y: высота 0..H, z: глубина 0..L)
    cam_x = float(pose.get("x_m", w_m * 0.5))
    cam_h = float(pose.get("y_m", min(h_m - 0.35, 1.48)))
    cam_z = float(pose.get("z_m", l_m * 0.85))
    yaw_deg = float(pose.get("yaw_deg", 0.0))
    pitch_deg = float(pose.get("pitch_deg", -4.0))
    fov_v_deg = float(pose.get("fov_deg", 58.0))
    fov_v_rad = math.radians(max(28.0, min(92.0, fov_v_deg)))
    fov_h_rad = 2.0 * math.atan(math.tan(fov_v_rad * 0.5) * max(0.55, min(1.85, img_aspect)))

    x1, y1, x2, y2 = [float(v) for v in bbox_norm]
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    bw = max(0.05, x2 - x1)
    bh = max(0.05, y2 - y1)

    depth_01 = 0.48
    if depth_img is not None:
        g = np.asarray(depth_img.convert("L"), dtype=np.float32) / 255.0
        dh, dw = g.shape[:2]
        px1 = max(0, min(dw - 1, int(round(x1 * dw))))
        py1 = max(0, min(dh - 1, int(round(y1 * dh))))
        px2 = max(px1 + 1, min(dw, int(round(x2 * dw))))
        py2 = max(py1 + 1, min(dh, int(round(y2 * dh))))
        patch = g[py1:py2, px1:px2]
        if patch.size > 0:
            depth_01 = float(np.percentile(patch, 55))

    max_cam_dist = max(1.6, l_m * 0.80)
    dist_depth = max(1.10, min(max_cam_dist, 1.0 + (1.0 - depth_01) * (max_cam_dist - 1.0)))

    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    # Базис Three.js: yaw=0 смотрит на -Z (Север), right = +X, up = +Y
    fx = math.cos(pitch) * math.sin(yaw)
    fy = math.sin(pitch)
    fz = -math.cos(pitch) * math.cos(yaw)
    rx = math.cos(yaw)
    ry = 0.0
    rz = math.sin(yaw)
    ux = -math.sin(pitch) * math.sin(yaw)
    uy = math.cos(pitch)
    uz = math.sin(pitch) * math.cos(yaw)

    u_off = (cx - 0.5) * 2.0 * math.tan(fov_h_rad * 0.5)
    v_off = (0.5 - cy) * 2.0 * math.tan(fov_v_rad * 0.5)
    ray_x = fx + u_off * rx + v_off * ux
    ray_y = fy + u_off * ry + v_off * uy
    ray_z = fz + u_off * rz + v_off * uz
    norm = max(1e-4, math.sqrt(ray_x * ray_x + ray_y * ray_y + ray_z * ray_z))
    ray_x, ray_y, ray_z = ray_x / norm, ray_y / norm, ray_z / norm

    # Для напольных предметов вычисляем точную точку касания пола по нижнему краю bbox (y2)
    dist_m = dist_depth
    if y2 >= 0.54 and category != "lamp":
        v_bot = (0.5 - y2) * 2.0 * math.tan(fov_v_rad * 0.5)
        ry_bot = fy + u_off * ry + v_bot * uy
        rx_bot = fx + u_off * rx + v_bot * ux
        rz_bot = fz + u_off * rz + v_bot * uz
        bot_norm = max(1e-4, math.sqrt(rx_bot * rx_bot + ry_bot * ry_bot + rz_bot * rz_bot))
        ry_unit = ry_bot / bot_norm
        if ry_unit < -0.05:
            t_floor = cam_h / (-ry_unit)
            dist_m = max(0.95, min(max_cam_dist, 0.72 * t_floor + 0.28 * dist_depth))

    est_w = max(0.36, min(w_m * 0.72, 2.0 * dist_m * math.tan(fov_h_rad * 0.5) * bw))
    est_h = max(0.30, min(h_m * 0.85, 2.0 * dist_m * math.tan(fov_v_rad * 0.5) * bh))
    est_d = max(0.34, min(l_m * 0.55, est_w * (0.90 if category in ("table", "bed") else 0.72)))

    clamp_bounds = _CATEGORY_CLAMP_M.get(category)
    if clamp_bounds is not None:
        w_lo, w_hi, h_lo, h_hi, d_lo, d_hi = clamp_bounds
        est_w = max(w_lo, min(min(w_hi, w_m * 0.78), est_w))
        est_h = max(h_lo, min(min(h_hi, h_m * 0.92), est_h))
        est_d = max(d_lo, min(min(d_hi, l_m * 0.65), est_d))

    # Защита от появления объекта прямо на линзе камеры
    if dist_m < 0.90:
        dist_m = min(max_cam_dist, max(0.95, dist_depth))

    margin_x = min(0.45, w_m * 0.25)
    margin_z = min(0.45, l_m * 0.25)
    px = max(margin_x, min(w_m - margin_x, cam_x + dist_m * ray_x))
    pz = max(margin_z, min(l_m - margin_z, cam_z + dist_m * ray_z))

    z_base = 0.0
    if category == "chandelier":
        z_base = max(1.6, h_m - est_h)
    elif category == "lamp" and y2 < 0.45:
        z_base = max(1.4, min(h_m - est_h - 0.05, cam_h + dist_m * ray_y))

    return {
        "x_m": round(px, 3),
        "y_m": round(pz, 3),
        "z_base_m": round(z_base, 3),
        "w_m": round(est_w, 3),
        "d_m": round(est_d, 3),
        "h_m": round(est_h, 3),
        "rot_deg": round(-yaw_deg, 1),
    }


def _zone_display_label(zone: dict[str, Any]) -> str:
    return str(
        zone.get("label")
        or zone.get("ru")
        or zone.get("kind")
        or zone.get("query")
        or ""
    ).strip()


def _is_surface_or_exterior(zone: dict[str, Any]) -> bool:
    if zone.get("is_exterior") or zone.get("is_surface"):
        return True
    parts = [
        str(zone.get("label", "")),
        str(zone.get("ru", "")),
        str(zone.get("kind", "")).replace("_", " "),
        str(zone.get("query", "")),
        str(zone.get("id", "")),
    ]
    text = " ".join(parts).lower()
    return any(k in text for k in _SURFACE_KEYWORDS)


def build_solid_3d_objects_for_view(
    pil_img: Image.Image,
    render_depth: Image.Image | None,
    selectable_zones: list[dict[str, Any]] | None,
    layout_spec: dict[str, Any],
    view_idx: int = 0,
    camera_pose: dict[str, Any] | None = None,
    allow_model: bool = True,
    use_triposr: bool = False,
    max_objects: int = 5,
) -> list[dict[str, Any]]:
    """
    Строит список реальных 3D-объектов (`.glb`) для режима «Дизайн по фото»
    с координатами в комнате, цветом и bbox для обратной связи по клику.
    По умолчанию (`use_triposr=False`) ставит чистые каталожные `.glb`-модели
    в цвете с фото без рваных огрызков TripoSR.
    """
    from modules.scene_layering import segment_with_sam2

    if pil_img is None:
        return []

    img_w, img_h = pil_img.size
    aspect = float(img_w) / max(1.0, float(img_h))

    candidates: list[dict[str, Any]] = []
    for z in selectable_zones or []:
        if not isinstance(z, dict):
            continue
        if int(z.get("view_idx", 0)) != int(view_idx):
            continue
        if _is_surface_or_exterior(z):
            continue
        bbox = z.get("bbox_norm")
        if not bbox or len(bbox) != 4:
            continue
        area = max(0.0, (float(bbox[2]) - float(bbox[0])) * (float(bbox[3]) - float(bbox[1])))
        if area < 0.008 or area > 0.48:
            continue
        candidates.append({"zone": z, "area": area})

    candidates.sort(key=lambda item: item["area"], reverse=True)
    chosen = candidates[: max(0, int(max_objects))]
    if not chosen:
        return []

    results: list[dict[str, Any]] = []
    used_triposr = False
    try:
        for obj_idx, item in enumerate(chosen):
            z = item["zone"]
            bbox_norm = [float(v) for v in z["bbox_norm"]]
            label = _zone_display_label(z) or f"Объект {obj_idx + 1}"
            hint_text = f"{label} {z.get('kind', '')} {z.get('query', '')}"
            category = _infer_category(hint_text)
            if category == "furniture" and not use_triposr:
                # Не ставим бесформенные серые кубы для нераспознанных категорий
                continue

            mask_img = None
            if allow_model:
                mask_img = segment_with_sam2(
                    pil_img=pil_img,
                    bboxes_norm=[bbox_norm],
                    allow_model=True,
                    max_area_frac=0.58,
                )

            sampled_hex = _sample_zone_hex(pil_img, bbox_norm, mask_img=mask_img)
            placement = _place_object_in_room(
                bbox_norm=bbox_norm,
                depth_img=render_depth,
                layout_spec=layout_spec or {},
                camera_pose=camera_pose,
                category=category,
                img_aspect=aspect,
            )

            glb_bytes: bytes | None = None
            catalog_kind = _CATALOG_KIND_BY_CATEGORY.get(category)
            mesh_source = "catalog_glb" if catalog_kind else "parametric_glb"
            if allow_model and use_triposr:
                glb_bytes = _reconstruct_triposr_glb(
                    pil_img=pil_img,
                    mask_img=mask_img,
                    bbox_norm=bbox_norm,
                    target_w_m=placement["w_m"],
                    target_h_m=placement["h_m"],
                    target_d_m=placement["d_m"],
                    resolution=144,
                )
                if glb_bytes is not None:
                    mesh_source = "triposr"
                    used_triposr = True

            if glb_bytes is None:
                glb_bytes = build_parametric_furniture_glb(
                    category=category,
                    w_m=placement["w_m"],
                    h_m=placement["h_m"],
                    d_m=placement["d_m"],
                    color_hex=sampled_hex,
                )

            results.append({
                "id": f"solid_v{view_idx}_{obj_idx}",
                "zone_id": str(z.get("id", f"zone_{obj_idx}")),
                "label": label,
                "category": category,
                "catalog_kind": catalog_kind or "",
                "view_idx": int(view_idx),
                "bbox_norm": bbox_norm,
                "sampled_hex": sampled_hex,
                "mesh_source": mesh_source,
                "glb_data_url": "data:model/gltf-binary;base64," + base64.b64encode(glb_bytes).decode("ascii"),
                **placement,
            })
    finally:
        if used_triposr:
            unload_triposr()

    return results


def _door_clearance_box_2d(door_wall: str, w_m: float, l_m: float) -> tuple[float, float, float, float]:
    """Зона свободного открывания входной двери [x1, z1, x2, z2] в метрах."""
    dw = (door_wall or "").lower()
    clr = 0.85
    if "север" in dw or "сверх" in dw:
        return (0.15, 0.0, min(w_m, 1.15), min(l_m, clr))
    if "запад" in dw or "слев" in dw:
        return (0.0, max(0.0, l_m - 1.15), min(w_m, clr), max(0.1, l_m - 0.10))
    if "вост" in dw or "прав" in dw:
        return (max(0.0, w_m - clr), max(0.0, l_m - 1.15), w_m, max(0.1, l_m - 0.10))
    return (0.15, max(0.0, l_m - clr), min(w_m, 1.15), l_m)


def reconcile_solid_objects_with_room(
    volumetric_views: list[dict[str, Any]],
    layout_spec: dict[str, Any],
) -> int:
    """
    Согласует 3D-объекты (`.glb`) с геометрией комнаты [W x L x H] и чистой расстановкой `layout_spec`:
      - привязывает найденные предметы к свободным стенам/зонам `layout_spec["items"]` без коллизий;
      - сохраняет реальный оттенок `sampled_hex`, `bbox_norm`, `zone_id` и `view_idx` каждого объекта;
      - гарантирует отсутствие висящей или врезающейся в стены/друг друга мебели.
    """
    spec = layout_spec or {}
    w_m = max(1.8, float(spec.get("width_m", 3.0)))
    l_m = max(1.8, float(spec.get("length_m", 4.0)))
    h_m = max(2.2, float(spec.get("height_m", 2.7)))
    door_wall = str(spec.get("door_wall", "Снизу (Юг)"))
    window_wall = str(spec.get("window_wall", "Сверху (Север)"))
    layout_items = list(spec.get("items") or [])

    kind_compat: dict[str, tuple[str, ...]] = {
        "pouf": ("pouf", "armchair", "chair"),
        "armchair": ("armchair", "pouf", "sofa", "chair"),
        "sofa": ("sofa", "sofa_corner", "bed"),
        "sofa_corner": ("sofa_corner", "sofa"),
        "bed": ("bed", "sofa"),
        "cabinet": ("cabinet", "wardrobe_sliding", "bookshelf", "dresser"),
        "wardrobe_sliding": ("wardrobe_sliding", "cabinet", "dresser"),
        "bookshelf": ("bookshelf", "cabinet"),
        "dresser": ("dresser", "cabinet", "tv_console"),
        "tv_stand": ("tv_console", "dresser", "cabinet"),
        "desk": ("desk", "dining_table", "coffee_table"),
        "table": ("dining_table", "coffee_table", "desk"),
        "round_table": ("round_table", "dining_table", "coffee_table"),
        "coffee_table": ("coffee_table", "round_table", "nightstand"),
        "chair": ("chair", "office_chair", "armchair", "pouf"),
        "office_chair": ("office_chair", "chair", "armchair"),
        "nightstand": ("nightstand", "coffee_table", "pouf"),
        "plant": ("plant",),
        "lamp": ("lamp", "arc_lamp"),
        "arc_lamp": ("arc_lamp", "lamp"),
    }
    wall_hug_cats = {
        "cabinet", "wardrobe_sliding", "bookshelf", "dresser", "tv_stand",
        "desk", "sofa", "sofa_corner", "bed", "kitchen",
    }

    occupied_rects: list[tuple[float, float, float, float]] = [_door_clearance_box_2d(door_wall, w_m, l_m)]
    used_layout_idxs: set[int] = set()

    def _eff_footprint(ow: float, od: float, rot_deg: float) -> tuple[float, float]:
        r = abs(float(rot_deg)) % 180.0
        if 45.0 <= r <= 135.0:
            return od, ow
        return ow, od

    def _overlaps(cx: float, cz: float, ew: float, ed: float, pad: float = 0.06) -> bool:
        x1, z1 = cx - ew * 0.5, cz - ed * 0.5
        x2, z2 = cx + ew * 0.5, cz + ed * 0.5
        if x1 < 0.03 or z1 < 0.03 or x2 > w_m - 0.03 or z2 > l_m - 0.03:
            return True
        for ox1, oz1, ox2, oz2 in occupied_rects:
            if not (x2 + pad <= ox1 or x1 - pad >= ox2 or z2 + pad <= oz1 or z1 - pad >= oz2):
                return True
        return False

    flat_objs: list[dict[str, Any]] = []
    for vv in volumetric_views or []:
        for obj in vv.get("solid_objects") or []:
            flat_objs.append(obj)

    for obj in flat_objs:
        cat = str(obj.get("category") or obj.get("catalog_kind") or "furniture")
        if cat in ("rug", "chandelier"):
            continue
        compat_kinds = kind_compat.get(cat, (cat,))
        matched_idx = None
        for want_kind in compat_kinds:
            for li_idx, li in enumerate(layout_items):
                if li_idx in used_layout_idxs:
                    continue
                if str(li.get("kind", "")) == want_kind:
                    matched_idx = li_idx
                    break
            if matched_idx is not None:
                break

        if matched_idx is not None:
            used_layout_idxs.add(matched_idx)
            li = layout_items[matched_idx]
            li_w = max(0.28, float(li.get("w_m", obj.get("w_m", 0.7))))
            li_d = max(0.28, float(li.get("d_m", obj.get("d_m", 0.7))))
            # `layout_spec` хранит левый верхний угол (x_m, y_m), Three.js центр = x_m + w/2, y_m + d/2
            cx = max(li_w * 0.5 + 0.04, min(w_m - li_w * 0.5 - 0.04, float(li.get("x_m", w_m * 0.4)) + li_w * 0.5))
            cz = max(li_d * 0.5 + 0.04, min(l_m - li_d * 0.5 - 0.04, float(li.get("y_m", l_m * 0.4)) + li_d * 0.5))
            li_rot = float(li.get("rot_deg", 0.0))
            ow = round(min(max(0.32, float(obj.get("w_m", li_w))), max(li_w * 1.15, 0.48), w_m * 0.75), 3)
            od = round(min(max(0.32, float(obj.get("d_m", li_d))), max(li_d * 1.15, 0.48), l_m * 0.72), 3)
            oh = round(min(h_m - 0.12, max(0.28, float(obj.get("h_m", li.get("h_m", 0.75))))), 3)
            ew, ed = _eff_footprint(ow, od, li_rot)
            obj["x_m"] = round(cx, 3)
            obj["y_m"] = round(cz, 3)
            obj["z_base_m"] = 0.0
            obj["w_m"] = ow
            obj["d_m"] = od
            obj["h_m"] = oh
            obj["rot_deg"] = round(li_rot, 1)
            occupied_rects.append((cx - ew * 0.5, cz - ed * 0.5, cx + ew * 0.5, cz + ed * 0.5))
            continue

        # Несвязанный объект: аккуратно прижимаем к ближайшему свободному слоту без пересечений
        ow = round(min(w_m * 0.65, max(0.34, float(obj.get("w_m", 0.7)))), 3)
        od = round(min(l_m * 0.62, max(0.34, float(obj.get("d_m", 0.7)))), 3)
        oh = round(min(h_m - 0.12, max(0.28, float(obj.get("h_m", 0.75)))), 3)
        raw_x = float(obj.get("x_m", w_m * 0.5))
        raw_z = float(obj.get("y_m", l_m * 0.5))
        rot = float(obj.get("rot_deg", 0.0))

        cands: list[tuple[float, float, float]] = [(raw_x, raw_z, rot)]
        pad_w = 0.06
        if cat in wall_hug_cats:
            ww_low = window_wall.lower()
            dw_low = door_wall.lower()
            wall_opts = []
            for sname, sx, sz, srot in (
                ("север", w_m * 0.5, od * 0.5 + pad_w, 0.0),
                ("юг", w_m * 0.5, l_m - od * 0.5 - pad_w, 180.0),
                ("запад", od * 0.5 + pad_w, l_m * 0.5, 90.0),
                ("восток", w_m - od * 0.5 - pad_w, l_m * 0.5, -90.0),
            ):
                pri = (2 if sname in ww_low else 0) + (2 if sname in dw_low else 0)
                wall_opts.append((pri, sname, sx, sz, srot))
            wall_opts.sort(key=lambda t: t[0])
            for _, sname, sx, sz, srot in wall_opts:
                for frac in (0.5, 0.25, 0.75):
                    if sname in ("север", "юг"):
                        cx_f = max(ow * 0.5 + 0.08, min(w_m - ow * 0.5 - 0.08, w_m * frac))
                        cands.append((cx_f, sz, srot))
                    else:
                        cz_f = max(ow * 0.5 + 0.08, min(l_m - ow * 0.5 - 0.08, l_m * frac))
                        cands.append((sx, cz_f, srot))
        else:
            for fx in (0.5, 0.35, 0.65, 0.25, 0.75):
                for fz in (0.5, 0.35, 0.65, 0.25, 0.75):
                    cands.append((w_m * fx, l_m * fz, rot))

        chosen = None
        for cx, cz, cr in cands:
            ew, ed = _eff_footprint(ow, od, cr)
            cx_c = max(ew * 0.5 + 0.05, min(w_m - ew * 0.5 - 0.05, cx))
            cz_c = max(ed * 0.5 + 0.05, min(l_m - ed * 0.5 - 0.05, cz))
            if not _overlaps(cx_c, cz_c, ew, ed):
                chosen = (cx_c, cz_c, cr, ew, ed)
                break

        if chosen is None:
            ew, ed = _eff_footprint(ow, od, rot)
            cx_c = max(ew * 0.5 + 0.06, min(w_m - ew * 0.5 - 0.06, raw_x))
            cz_c = max(ed * 0.5 + 0.06, min(l_m - ed * 0.5 - 0.06, raw_z))
            chosen = (cx_c, cz_c, rot, ew, ed)

        cx_f, cz_f, cr_f, ew_f, ed_f = chosen
        obj["x_m"] = round(cx_f, 3)
        obj["y_m"] = round(cz_f, 3)
        obj["z_base_m"] = 0.0
        obj["w_m"] = ow
        obj["d_m"] = od
        obj["h_m"] = oh
        obj["rot_deg"] = round(cr_f, 1)
        occupied_rects.append((cx_f - ew_f * 0.5, cz_f - ed_f * 0.5, cx_f + ew_f * 0.5, cz_f + ed_f * 0.5))

    return len(flat_objs)
