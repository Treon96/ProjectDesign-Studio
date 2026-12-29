"""
FastAPI Backend для ProjectDesign App (Вариант 1: единый серверный движок для Windows и Android).
Переиспользует все локальные и облачные AI-модули из родительской директории ../modules.
"""
import base64
import io
import logging
import os
import random
import re
import sys
import tempfile
import threading
import zipfile
from contextlib import asynccontextmanager, contextmanager
from typing import Any
from urllib.parse import urlparse

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(APP_DIR)

for _p in (APP_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

ENV_CANDIDATES = [
    os.path.join(os.path.dirname(sys.executable), ".env") if getattr(sys, "frozen", False) else "",
    os.path.join(REPO_ROOT, ".env"),
]
ENV_PATH = next((p for p in ENV_CANDIDATES if p and os.path.isfile(p)), os.path.join(REPO_ROOT, ".env"))
if os.path.isfile(ENV_PATH):
    load_dotenv(ENV_PATH, override=True)
from modules.model_cache import get_cache_dir_info, resolve_hf_cache_dir, set_hf_cache_dir  # noqa: E402
from modules.model_registry import (  # noqa: E402
    DOWNLOAD_MANAGER,
    add_scan_dir,
    delete_profile,
    discover_local_models,
    get_public_catalog,
    resolve_model_execution_spec,
    set_active_profile,
    upsert_profile,
)
from modules.external_api_engine import (  # noqa: E402
    generate_design_variants_via_api,
    render_view_via_api,
    test_api_connection,
)
resolve_hf_cache_dir()

from modules.ai_architect import (  # noqa: E402
    DEFAULT_ROOM_TYPE,
    EXTERIOR_EDIT_PRESETS,
    INTERIOR_EDIT_PRESETS,
    ROOM_FURNITURE_PROMPTS,
    STYLE_DEFINITIONS,
    _build_fallback_plan,
    analyze_and_plan_room,
    build_object_edit_prompt,
    build_style_prompt,
)
from modules.floorplan_generator import (  # noqa: E402
    generate_floorplan_image,
    generate_variant_floorplan,
)
from modules.local_render_engine import (  # noqa: E402
    DEFAULT_SD_ENGINE,
    GenerationCancelledError,
    build_object_mask,
    design_room_from_photo,
    generate_design_variants,
    generate_equirectangular_360_panorama,
    get_gpu_status,
    inpaint_consistent_layout_view,
    is_sd_engine_warm,
    normalize_engine_name,
    regenerate_object_in_view,
    unload_all_models,
    upscale_panorama_360_tiled,
    upscale_render_hires_tiled,
)
from modules.photoreal_3d_baker import (  # noqa: E402
    bake_room_shell_uv_textures,
    build_equirectangular_control_maps,
    decode_world_depth_16bit,
    render_analytic_cubemap_from_layout,
    warp_views_to_target_camera,
)
from modules.collage_builder import build_layout_collage  # noqa: E402
from modules.pdf_generator import generate_project_pdf  # noqa: E402
from modules.photo_analyzer import analyze_room_photo  # noqa: E402
from modules.render_inspector import (  # noqa: E402
    detect_exterior_zones_cv,
    infer_window_and_door_walls_from_media,
    inspect_variant_renders,
    is_auto_wall_value,
)
from modules.room_3d_viewer import _img_to_data_url, build_viewer_payload  # noqa: E402
from modules.video_processor import (  # noqa: E402
    build_shooting_guide_svg,
    extract_keyframes_from_video,
)
from modules.vggt_reconstructor import reconstruct_multiview_geometry  # noqa: E402

import copy  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from backend.glb_library import MODELS_DIR, ensure_glb_models_exist  # noqa: E402
from backend.ops_journal import build_logs_zip, clear_ops, get_ops, record_op  # noqa: E402
from backend.layout_renderer import (  # noqa: E402
    FURNITURE_CATALOG,
    build_initial_layout_3d,
    build_technical_scene_from_design,
    describe_layout_furniture_en,
    filter_visible_layout_items,
    render_layout_control_maps,
)
from backend.schemas import (  # noqa: E402
    AnalyzeRequest,
    CatalogUpscaleAllRequest,
    ClientLogEntryRequest,
    CreateCatalogRequest,
    CreateCollageRequest,
    CreateSessionRequest,
    DownloadPresetRequest,
    EstimateDimensionsRequest,
    EstimateItemSchema,
    ExportPdfRequest,
    GalleryUpscaleRequest,
    GenerateRequest,
    RebuildTechSceneRequest,
    RegenerateObjectRequest,
    Render360PanoramaRequest,
    RenderFromLayoutRequest,
    ReorderGalleryRequest,
    SaveLayoutRequest,
    SaveModelProfileRequest,
    SaveProjectDiskRequest,
    ScanModelsRequest,
    SeedSaveRequest,
    SelectVariantRequest,
    SetActiveModelRequest,
    SetCacheDirRequest,
    StopGenerationRequest,
    TestModelRequest,
    UpdateCatalogRequest,
    UpdateEstimateRequest,
    UpdateGalleryShotRequest,
    UpdatePdfOptionsRequest,
    Upscale3DSceneRequest,
)
from backend.session_store import (  # noqa: E402
    SessionStore,
    delete_seed_entry,
    load_saved_seeds,
    save_seed_entry,
)
from backend.volumetric_3d import (  # noqa: E402
    build_technical_scene_3d_payload,
    build_volumetric_3d_payload,
)

store = SessionStore()

MAX_PHOTO_COUNT = 16
MAX_PHOTO_BYTES = 25 * 1024 * 1024
MAX_VIDEO_BYTES = 250 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024
ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif"}
ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
Image.MAX_IMAGE_PIXELS = 40_000_000


async def _read_upload_bytes_limited(uf: UploadFile, max_bytes: int, label: str = "Файл") -> bytes:
    """Читает UploadFile чанками с жёстким лимитом памяти (HTTP 413 при превышении)."""
    buf = bytearray()
    while True:
        chunk = await uf.read(UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        if len(buf) + len(chunk) > max_bytes:
            mb = max(1, round(max_bytes / (1024 * 1024), 1))
            raise HTTPException(status_code=413, detail=f"{label} превышает допустимый размер ({mb} МБ)")
        buf.extend(chunk)
    return bytes(buf)


async def _stream_upload_to_tempfile(uf: UploadFile, suffix: str, max_bytes: int) -> str:
    """Пишет загруженное видео потоком во временный файл без удержания всего файла в RAM."""
    tmp_path = None
    total = 0
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = tmp.name
            while True:
                chunk = await uf.read(UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    mb = max(1, round(max_bytes / (1024 * 1024), 1))
                    raise HTTPException(status_code=413, detail=f"Видео превышает допустимый размер ({mb} МБ)")
                tmp.write(chunk)
        if total == 0:
            if tmp_path and os.path.isfile(tmp_path):
                os.remove(tmp_path)
            raise HTTPException(status_code=400, detail="Пустой видеофайл")
        return tmp_path
    except Exception:
        if tmp_path and os.path.isfile(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass
        raise

_JOB_STATE_LOCK = threading.Lock()
_GPU_EXEC_LOCK = threading.Lock()
_SESSION_JOBS: dict[str, dict[str, Any]] = {}


def _set_job_progress(
    session: dict[str, Any],
    *,
    active: bool,
    phase: str = "",
    done: int = 0,
    total: int = 0,
    percent: int = 0,
    eta_min_s: int = 0,
    eta_max_s: int = 0,
    warm_model: bool = False,
) -> None:
    """Обновляет потокобезопасный статус прогресса текущей задачи в сессии."""
    now = time.time()
    prev = session.get("job_progress") or {}
    started_at = float(prev.get("started_at") or now) if active else 0.0
    if active and not prev.get("active"):
        started_at = now
    session["job_progress"] = {
        "active": bool(active),
        "phase": str(phase or ""),
        "done": int(max(0, done)),
        "total": int(max(0, total)),
        "percent": int(max(0, min(100, percent))),
        "eta_min_s": int(max(0, eta_min_s)),
        "eta_max_s": int(max(0, eta_max_s)),
        "warm_model": bool(warm_model),
        "started_at": started_at,
        "updated_at": now,
    }


def _build_room_material_lock_en(style: str, layout_dict: dict[str, Any] | None = None) -> str:
    """Фиксированный короткий паспорт материалов комнаты — удерживает единые пол, стены и текстиль на всех ракурсах и 360°."""
    st_low = str(style or "").lower()
    if "лофт" in st_low or "loft" in st_low:
        return "same exposed brick and concrete walls, dark oak floor, cognac leather, matte black metal, warm light"
    if "минимал" in st_low or "minimal" in st_low:
        return "same smooth warm white walls, light ash wood floor, oatmeal linen, clean natural daylight"
    if "джапан" in st_low or "japandi" in st_low:
        return "same warm beige limewash walls, pale oak floor, bouclé linen textiles, walnut accents, soft daylight"
    if "класси" in st_low or "classic" in st_low or "неокласс" in st_low:
        return "same molded ivory walls, herringbone oak parquet, velvet beige sofa, brass accents, soft daylight"
    if "хай-тек" in st_low or "hi-tech" in st_low or "соврем" in st_low or "modern" in st_low:
        return "same matte light grey walls, wide oak plank floor, warm taupe fabric, soft architectural daylight"
    return "same matte white walls, warm light oak parquet floor, beige linen sofa, natural wood, soft daylight"


def _extract_ref_palette_lock_en(pil_img: Image.Image | None) -> str:
    """Извлекает лаконичную цветовую и световую подпись эталонного кадра для строгой консистентности."""
    if pil_img is None:
        return ""
    try:
        import numpy as _np
        arr = _np.asarray(pil_img.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR), dtype=_np.float32)
        mean_luma = float(arr.mean())
        r_m, g_m, b_m = float(arr[..., 0].mean()), float(arr[..., 1].mean()), float(arr[..., 2].mean())
        warmth = "warm golden lighting" if (r_m - b_m) > 12.0 else ("cool crisp daylight" if (b_m - r_m) > 10.0 else "neutral soft daylight")
        tone = "bright airy" if mean_luma >= 158.0 else ("cozy moody" if mean_luma <= 105.0 else "balanced natural")
        return f"exact same interior palette, {tone} exposure, {warmth}, identical materials and flooring"
    except Exception:
        return "exact same interior palette, identical materials and flooring"


def _format_optics_prompt_en(optics: dict[str, Any] | None) -> tuple[str, str]:
    """Преобразует настройки оптики камеры (фокус, диафрагма, выравнивание вертикалей) в токены промпта."""
    if not isinstance(optics, dict):
        return "", ""
    pos: list[str] = []
    neg: list[str] = []
    focal = optics.get("focal_mm")
    if focal is not None:
        try:
            f_mm = float(focal)
            if f_mm <= 20:
                pos.append("ultra-wide 16mm architectural lens")
            elif f_mm <= 28:
                pos.append("24mm wide-angle architectural interior lens")
            elif f_mm <= 40:
                pos.append("35mm natural perspective interior lens")
            else:
                pos.append("50mm editorial interior lens, compressed perspective")
        except Exception:
            pass
    ap = str(optics.get("aperture") or "").strip().lower()
    if ap in ("f/1.8", "f/2.0", "f/2.8", "shallow"):
        pos.append("shallow depth of field, soft bokeh background")
    elif ap in ("f/8", "f/11", "deep"):
        pos.append("deep depth of field, sharp front to back focus")
    elif ap:
        pos.append("natural depth of field")
    if optics.get("verticals_lock"):
        pos.append("tilt-shift lens, perfectly straight vertical walls")
        neg.append("tilted walls, distorted perspective, fisheye")
    return ", ".join(pos), ", ".join(neg)


_CUSTOM_STYLE_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("Лофт", ("лофт", "loft", "кирпич", "brick", "бетон", "concrete", "индустр")),
    ("Скандинавский", ("сканди", "scandi", "нордич", "nordic", "икеа", "ikea")),
    ("Джапанди", ("джапанд", "japandi", "японск", "ваби", "wabi", "ротанг", "бамбук")),
    ("Минимализм", ("минимал", "minimal", "лаконич", "строг", "чистые линии")),
    ("Неоклассика", ("неокласс", "класси", "classic", "молдинг", "лепнин", "хрустал", "бархат")),
    ("Современный", ("современ", "modern", "контемп", "contemporary", "хай-тек", "hi-tech")),
    ("Бохо / Эко", ("бохо", "boho", "эко", "eco", "дерев", "растен", "терракот")),
    ("Прованс", ("прованс", "provence", "кантри", "country", "пастел", "цветоч")),
]


def infer_custom_catalog_name(
    style: str = "",
    custom_prompt: str = "",
    wishes: str = "",
    existing_names: set[str] | None = None,
) -> str:
    """Подбирает читаемое название каталога по стилю или описанию (локально без вызова LLM)."""
    st_clean = str(style or "").strip()
    st_low = st_clean.lower()
    base = ""
    if st_clean and "без стиля" not in st_low and "кастом" not in st_low and "custom" not in st_low and "свой" not in st_low:
        base = st_clean.split("(")[0].strip() or st_clean
    else:
        hay = f"{custom_prompt or ''} {wishes or ''}".lower()
        for label, keys in _CUSTOM_STYLE_KEYWORDS:
            if any(k in hay for k in keys):
                base = label
                break
        if not base:
            base = "Кастомный каталог"
    used = {str(n).strip().lower() for n in (existing_names or set())}
    if base.lower() not in used:
        return base
    idx = 2
    while f"{base} {idx}".lower() in used:
        idx += 1
    return f"{base} {idx}"


def _sync_session_catalogs(session: dict[str, Any], preferred_catalog_id: str | None = None) -> tuple[dict[str, dict[str, Any]], str]:
    """Синхронизирует именованные каталоги `session['catalogs']` с legacy `layout_gallery`."""
    gmap = session.setdefault("layout_gallery", {})
    refs = session.setdefault("layout_gallery_ref", {})
    cats = session.setdefault("catalogs", {})
    for st_name, shots in list(gmap.items()):
        shots = shots or []
        matching = next((c for c in cats.values() if c.get("style") == st_name), None)
        if matching is None:
            cid = f"cat_{abs(hash(st_name)) % 1000000}"
            while cid in cats:
                cid = f"{cid}_x"
            used = {c.get("name", "") for c in cats.values()}
            cats[cid] = {
                "id": cid,
                "name": infer_custom_catalog_name(style=st_name, existing_names=used),
                "style": st_name,
                "reference_shot_id": refs.get(st_name) or (shots[0]["id"] if shots else None),
                "shot_ids": [str(s.get("id")) for s in shots if s.get("id") is not None],
            }
        else:
            matching["shot_ids"] = [str(s.get("id")) for s in shots if s.get("id") is not None]
            if refs.get(st_name):
                matching["reference_shot_id"] = refs[st_name]
            elif shots and not matching.get("reference_shot_id"):
                matching["reference_shot_id"] = shots[0].get("id")
    active_cid = preferred_catalog_id if (preferred_catalog_id and preferred_catalog_id in cats) else session.get("active_catalog_id")
    if not active_cid or active_cid not in cats:
        act_st = session.get("active_variant_style") or ""
        by_st = next((cid for cid, c in cats.items() if c.get("style") == act_st), None)
        active_cid = by_st or next(iter(cats.keys()), "")
    session["active_catalog_id"] = active_cid or None
    return cats, active_cid or ""


_PRICE_BASE_BY_KIND_RUB: dict[str, int] = {
    "sofa": 55000, "sofa_corner": 82000, "armchair": 24000, "coffee_table": 11000,
    "round_table": 28000, "dining_table": 32000, "desk": 18000, "chair": 7500,
    "office_chair": 15000, "bed": 48000, "nightstand": 9500, "dresser": 22000,
    "cabinet": 46000, "wardrobe_sliding": 64000, "bookshelf": 17000, "tv_console": 19000,
    "kitchen": 145000, "kitchen_island": 58000, "fridge": 62000, "washer": 42000,
    "bathtub": 46000, "vanity": 29000, "toilet": 21000, "plant": 5500,
    "lamp": 8500, "arc_lamp": 12500, "chandelier": 16000, "light_spot": 3200,
    "mirror": 11000, "wall_art": 6500, "curtains": 14000, "pouf": 7000,
    "rug": 14500, "door": 24000,
}


def _build_estimate_rows_from_layout_3d(
    session: dict[str, Any],
    entry: dict[str, Any] | None = None,
    budget_tier: str = "Стандарт",
) -> list[dict[str, Any]]:
    """Строит честную смету из живой техсцены layout_3d (мебель + отделка по точной площади полигона)."""
    live = session.get("layout_3d")
    if not isinstance(live, dict) or not live.get("items"):
        return list(((entry or {}).get("inspection") or {}).get("estimate_rows") or [])

    from modules.room_geometry import get_effective_room_polygon, polygon_area_m2, polygon_perimeter_m
    poly = get_effective_room_polygon(live)
    area_m2 = max(1.0, polygon_area_m2(poly))
    perim_m = max(4.0, polygon_perimeter_m(poly))
    h_m = max(2.0, float(live.get("height_m", 2.7) or 2.7))

    b_low = str(budget_tier or "").lower()
    mult = 0.72 if "эконом" in b_low else (1.48 if "прем" in b_low else 1.0)

    def _fmt_rub(val: int) -> str:
        return f"{int(round(val / 100.0) * 100):,} ₽".replace(",", " ")

    rows: list[dict[str, Any]] = []
    total = 0

    wall_area = round(max(4.0, perim_m * h_m * 0.85), 1)
    finish_floor = int(area_m2 * 2900 * mult)
    finish_walls = int(wall_area * 1250 * mult)
    finish_ceil = int(area_m2 * 1450 * mult)
    for title, sz, cost in (
        ("Напольное покрытие + укладка", f"{area_m2:.1f} м²", finish_floor),
        ("Подготовка и окраска стен", f"{wall_area:.1f} м²", finish_walls),
        ("Потолок (отделка / натяжной)", f"{area_m2:.1f} м²", finish_ceil),
    ):
        total += cost
        rows.append({"item": title, "size": sz, "source_tag": "Техсцена (расчёт)", "price": _fmt_rub(cost), "cost": cost})

    for it in live.get("items") or []:
        kind = str(it.get("kind", "")).lower()
        label = str(it.get("label") or kind or "Объект").strip()
        rw = float(it.get("w_m", 0.6) or 0.6)
        rd = float(it.get("d_m", 0.6) or 0.6)
        rh = float(it.get("h_m", 0.8) or 0.8)
        base_p = int(_PRICE_BASE_BY_KIND_RUB.get(kind, 12000) * mult)
        total += base_p
        rows.append({
            "item": label,
            "size": f"{int(round(rw * 100))}×{int(round(rd * 100))}×{int(round(rh * 100))} см",
            "source_tag": "3D-расстановка",
            "price": _fmt_rub(base_p),
            "cost": base_p,
        })

    rows.append({
        "item": "ИТОГО ПО ПРОЕКТУ",
        "size": f"{area_m2:.1f} м²",
        "source_tag": "Живая техсцена",
        "price": _fmt_rub(total),
        "cost": total,
        "is_total": True,
    })
    return rows


from backend.session_store import _resolve_writable_data_root  # noqa: E402
DEFAULT_EXPORT_ROOT = (
    os.path.join(_resolve_writable_data_root(), "Project_Results")
    if getattr(sys, "frozen", False)
    else os.path.join(REPO_ROOT, "Project_Results")
)


def _is_auto_room_label(val: Any) -> bool:
    s = str(val or "").strip().lower()
    return (not s) or s.startswith("✨") or s.startswith("авто") or "авто (" in s or "auto" == s


def _resolve_effective_room_type(session: dict[str, Any], override: str = "") -> str:
    """Возвращает согласованное человекочитаемое название комнаты для PDF, коллажа и 2D-чертежа."""
    ov = str(override or "").strip()
    if ov and not _is_auto_room_label(ov):
        return ov
    cfg_rt = str((session.get("config") or {}).get("room_type") or "").strip()
    if cfg_rt and not _is_auto_room_label(cfg_rt):
        return cfg_rt
    layout_rt = str((session.get("layout_3d") or {}).get("room_type") or "").strip()
    if layout_rt and not _is_auto_room_label(layout_rt):
        return layout_rt
    plan = session.get("plan") or {}
    for pk in ("detected_room_type", "room_type"):
        pv = str(plan.get(pk) or "").strip()
        if pv and not _is_auto_room_label(pv):
            return pv
    return "Помещение"


def _pick_richest_design_ref(variant_entry: dict[str, Any] | None) -> Image.Image | None:
    """Выбирает наиболее насыщенный по деталям кадр варианта (избегает пустых белых стен для IP-Adapter)."""
    if not isinstance(variant_entry, dict):
        return None
    import numpy as _np

    cands: list[Image.Image] = []
    for v in (variant_entry.get("views") or []):
        if isinstance(v, dict) and v.get("image") is not None:
            cands.append(v["image"])
    if not cands and variant_entry.get("image") is not None:
        cands.append(variant_entry["image"])

    best_img = None
    best_score = -1.0
    for im in cands:
        try:
            arr = _np.asarray(im.convert("RGB").resize((160, 160), Image.Resampling.BILINEAR), dtype=_np.float32)
            luma = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
            white_frac = float((luma > 228).mean())
            if white_frac > 0.72:
                continue
            std_luma = float(luma.std())
            sat_std = float(arr.std(axis=2).mean())
            score = std_luma + sat_std * 1.4 - white_frac * 25.0
            if std_luma >= 26.0 and score > best_score:
                best_score = score
                best_img = im
        except Exception:
            continue
    return best_img


def _normalize_product_url(raw: str) -> str:
    """Нормализует ссылку на товар: допускает только http/https, отклоняет javascript:/data:/file:."""
    val = str(raw or "").strip()
    if not val:
        return ""
    low = val.lower()
    if low.startswith(("javascript:", "data:", "vbscript:", "file:")):
        return ""
    if low.startswith(("http://", "https://")):
        parsed = urlparse(val)
        return val if parsed.netloc else ""
    if "://" in val:
        return ""
    if re.match(r"^[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}(/.*)?$", val):
        cand = f"https://{val}"
        parsed = urlparse(cand)
        return cand if parsed.netloc else ""
    return ""


def _extract_url_domain_label(url: str, custom_label: str = "") -> str:
    lbl = str(custom_label or "").strip()
    if lbl:
        return lbl
    if not url:
        return ""
    try:
        host = urlparse(url).netloc.lower()
        if host.startswith("www."):
            host = host[4:]
        return host or "Ссылка"
    except Exception:
        return "Ссылка"


def _parse_price_number(price_num: float | None, price_text: str = "") -> float | None:
    if price_num is not None:
        try:
            v = float(price_num)
            if v >= 0.0:
                return v
        except Exception:
            pass
    txt = str(price_text or "").replace("\u00a0", " ").replace(" ", "")
    m = re.search(r"\d+(?:[.,]\d{1,2})?", txt)
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", "."))
    except Exception:
        return None


def _format_rub_amount(val: float) -> str:
    v = float(val or 0.0)
    if abs(v - round(v)) < 0.005:
        return f"{int(round(v)):,} ₽".replace(",", " ")
    whole = int(v)
    frac = f"{v - whole:.2f}"[1:]
    return f"{whole:,}{frac} ₽".replace(",", " ")


def _normalize_custom_estimate_rows(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, r in enumerate(raw_rows or []):
        if not isinstance(r, dict):
            continue
        item_name = str(r.get("item") or "").strip()
        if not item_name:
            continue
        rid = str(r.get("id") or f"est_{idx}_{int(time.time() * 1000) % 100000}").strip()
        size = str(r.get("size") or "—").strip() or "—"
        raw_p_num = r.get("price_num")
        p_text = str(r.get("price_text") or "").strip()
        parsed_cost = _parse_price_number(raw_p_num, p_text)
        if p_text:
            disp_price = p_text
        elif parsed_cost is not None:
            disp_price = _format_rub_amount(parsed_cost)
        else:
            disp_price = "—"
        clean_url = _normalize_product_url(str(r.get("url") or ""))
        u_label = _extract_url_domain_label(clean_url, str(r.get("url_label") or "")) if clean_url else ""
        note = str(r.get("note") or "").strip()
        src_tag = str(r.get("source_tag") or "Вручную").strip() or "Вручную"
        included = bool(r.get("included", True))
        out.append({
            "id": rid,
            "item": item_name,
            "size": size,
            "price_num": parsed_cost,
            "price_text": p_text,
            "price": disp_price,
            "cost": float(parsed_cost) if parsed_cost is not None else None,
            "url": clean_url,
            "url_label": u_label,
            "note": note,
            "source_tag": src_tag,
            "included": included,
        })
    return out


def _resolve_effective_estimate_rows(
    session: dict[str, Any],
    entry: dict[str, Any] | None = None,
    budget_tier: str = "Стандарт",
    for_export: bool = True,
) -> list[dict[str, Any]]:
    custom_rows = session.get("custom_estimate_rows")
    if custom_rows is not None:
        normalized = _normalize_custom_estimate_rows(custom_rows)
        rows_out = [dict(r) for r in normalized if (not for_export or r.get("included", True))]
        total = sum(float(r["cost"]) for r in rows_out if r.get("cost") is not None and r.get("included", True))
        inc_count = sum(1 for r in rows_out if r.get("included", True))
        rows_out.append({
            "item": "ИТОГО ПО ПРОЕКТУ",
            "size": f"{inc_count} поз.",
            "source_tag": "Пользовательская смета",
            "price": _format_rub_amount(total),
            "cost": total,
            "url": "",
            "url_label": "",
            "note": "",
            "is_total": True,
        })
        return rows_out
    return _build_estimate_rows_from_layout_3d(session, entry=entry, budget_tier=budget_tier)


def _is_loopback_request(request: Request) -> bool:
    host = str(getattr(getattr(request, "client", None), "host", "") or "").strip().lower()
    return host in ("127.0.0.1", "::1", "localhost", "testclient")


def _estimate_generation_eta_sec(
    engine: str,
    num_views: int,
    num_styles: int,
    warm_model: bool,
    is_layout: bool = False,
) -> tuple[int, int]:
    """Оценивает вилку времени ожидания (мин..макс в секундах) с учётом прогрева модели."""
    eng = normalize_engine_name(engine)
    jobs = max(1, int(num_views)) * max(1, int(num_styles))
    if eng == "sdxl_turbo":
        per_min, per_max = (45, 70) if is_layout else (50, 80)
        cold_min, cold_max = (0, 0) if warm_model else (50, 95)
    elif eng == "sdxl":
        per_min, per_max = (24, 42) if is_layout else (28, 48)
        cold_min, cold_max = (0, 0) if warm_model else (65, 130)
    else:
        per_min, per_max = (9, 17) if is_layout else (11, 20)
        cold_min, cold_max = (0, 0) if warm_model else (30, 75)
    post_min, post_max = 6, 14
    return int(jobs * per_min + cold_min + post_min), int(jobs * per_max + cold_max + post_max)


def _get_session_job_entry(sid: str) -> dict[str, Any]:
    with _JOB_STATE_LOCK:
        entry = _SESSION_JOBS.get(sid)
        if entry is None:
            idle_ev = threading.Event()
            idle_ev.set()
            entry = {
                "cancel": threading.Event(),
                "idle": idle_ev,
                "active": 0,
            }
            _SESSION_JOBS[sid] = entry
        return entry


@contextmanager
def _cancellable_job(sid: str, acquire_gpu: bool = True):
    """Контекст выполняемой генерации/3D-задачи с поддержкой отмены и безопасной блокировкой GPU."""
    entry = _get_session_job_entry(sid)
    with _JOB_STATE_LOCK:
        entry["cancel"].clear()
        entry["active"] += 1
        entry["idle"].clear()

    gpu_acquired = False
    if acquire_gpu:
        gpu_acquired = _GPU_EXEC_LOCK.acquire(timeout=180.0)

    def _is_cancelled() -> bool:
        return entry["cancel"].is_set()

    try:
        yield _is_cancelled
    finally:
        if gpu_acquired:
            _GPU_EXEC_LOCK.release()
        with _JOB_STATE_LOCK:
            entry["active"] = max(0, entry["active"] - 1)
            if entry["active"] == 0:
                entry["idle"].set()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    os.makedirs(store.media_root, exist_ok=True)
    store.cleanup_old_sessions(max_age_hours=48.0)
    ensure_glb_models_exist()
    yield


app = FastAPI(
    title="ProjectDesign App API",
    version="1.0.0",
    description="Единый AI Interior Designer API для Windows Desktop и Android Capacitor клиентов",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIR = os.path.join(APP_DIR, "frontend")
ASSETS_DIR = os.path.join(FRONTEND_DIR, "assets")
LOGS_DIR = os.path.join(APP_DIR, "logs")
HQ_ASSETS_DIR = os.path.join(APP_DIR, "assets_hq")
HQ_MODELS_DIR = os.path.join(HQ_ASSETS_DIR, "models")
HQ_TEXTURES_DIR = os.path.join(HQ_ASSETS_DIR, "textures")
os.makedirs(LOGS_DIR, exist_ok=True)
ensure_glb_models_exist()
if os.path.isdir(ASSETS_DIR):
    app.mount("/assets", StaticFiles(directory=ASSETS_DIR), name="assets")
if os.path.isdir(MODELS_DIR):
    app.mount("/models", StaticFiles(directory=MODELS_DIR), name="models")
if os.path.isdir(HQ_TEXTURES_DIR):
    app.mount("/hq-textures", StaticFiles(directory=HQ_TEXTURES_DIR), name="hq_textures")
if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/hq-models/{filename}", include_in_schema=False)
def serve_hq_or_fallback_model(filename: str):
    """Отдаёт high-detail CC0-модель .glb, если скачана в assets_hq/models, иначе — базовую из /models."""
    safe_name = os.path.basename(filename)
    hq_path = os.path.join(HQ_MODELS_DIR, safe_name)
    if os.path.isfile(hq_path):
        return FileResponse(hq_path, media_type="model/gltf-binary", headers={"Cache-Control": "public, max-age=3600"})
    fb_path = os.path.join(MODELS_DIR, safe_name)
    if os.path.isfile(fb_path):
        return FileResponse(fb_path, media_type="model/gltf-binary", headers={"Cache-Control": "public, max-age=3600"})
    raise HTTPException(status_code=404, detail=f"Model '{safe_name}' not found")


_STYLE_TOKEN_GROUPS: dict[str, tuple[str, ...]] = {
    "scandi": ("scandinavian", "nordic", "сканди", "light oak", "white walls"),
    "japandi": ("japandi", "wabi-sabi", "джапанди", "walnut wood slats", "microcement"),
    "minimalism": ("minimalist", "минимализм", "alabaster", "shadow-gap"),
    "loft": ("loft", "лофт", "concrete", "exposed brick", "steel frame", "edison"),
    "neoclassic": ("neoclassical", "неоклассик", "moldings", "herringbone", "brass"),
    "contemporary": ("contemporary", "контемпорари", "modular sofa"),
    "hitech": ("high-tech", "хай-тек", "хайтек", "futuristic", "glossy architectural", "chrome"),
    "eco": ("biophilic", "eco", "эко", "биофиль", "timber", "rattan", "limewash"),
    "midcentury": ("mid-century", "1960s", "teak", "sputnik", "mustard"),
    "provence": ("provence", "прованс", "lavender", "whitewashed distressed"),
    "mediterranean": ("mediterranean", "средиземномор", "terracotta", "azure", "coastal"),
    "art_deco": ("art deco", "арт-деко", "ардеко", "emerald velvet", "marble fireplace", "fluted glass"),
    "boho": ("boho", "бохо", "macrame", "kilim"),
    "zen": ("japanese zen", "дзен", "shoji", "tatami", "cedar"),
    "classic": ("warm classic", "классический", "wainscoting", "tufted"),
    "dark_palette": ("charcoal black", "чёрн", "черн", "темн", "dark moody", "graphite"),
    "light_palette": ("bright white", "белый", "светл", "cream", "ivory", "alabaster"),
    "warm_wood": ("walnut", "teak", "орех", "тик", "cognac leather"),
    "emerald_green": ("emerald", "изумруд", "sage", "olive", "шалфей", "оливк"),
    "terracotta_warm": ("terracotta", "терракот", "brick", "кирпич"),
    "concrete_stone": ("concrete", "microcement", "бетон", "marble", "мрамор"),
}


def _build_style_fingerprint(
    style_name: str,
    prompt_en: str = "",
    custom_prompt: str = "",
) -> dict[str, Any]:
    """Строит компактный отпечаток стиля по названию и фактическому промпту генерации."""
    clean_style = str(style_name or "").strip()
    is_custom = ("без стиля" in clean_style.lower()) or (not clean_style)
    hay = f"{clean_style} {prompt_en} {custom_prompt}".lower()
    tokens: list[str] = []
    for tok, kws in _STYLE_TOKEN_GROUPS.items():
        if any(kw in hay for kw in kws):
            tokens.append(tok)
    return {
        "style": clean_style,
        "is_custom_no_style": is_custom,
        "prompt_snippet": str(prompt_en or "")[:240],
        "custom_prompt": str(custom_prompt or "")[:240],
        "style_tokens": sorted(set(tokens)),
    }


def _detect_style_mismatch(
    ref_shot: dict[str, Any] | None,
    new_style: str,
    new_prompt_en: str,
    new_custom_prompt: str = "",
) -> dict[str, Any] | None:
    """Сравнивает отпечаток стиля эталонного кадра и новой генерации (по стилю и промпту)."""
    if not isinstance(ref_shot, dict):
        return None
    old_fp = ref_shot.get("style_fingerprint")
    if not isinstance(old_fp, dict):
        old_fp = _build_style_fingerprint(
            str(ref_shot.get("gen_style") or ref_shot.get("style") or ""),
            str(ref_shot.get("prompt_en") or ""),
            str(ref_shot.get("custom_prompt") or ""),
        )
    new_fp = _build_style_fingerprint(new_style, new_prompt_en, new_custom_prompt)
    old_style = str(old_fp.get("style") or ref_shot.get("style") or "").strip()
    new_style_c = str(new_fp.get("style") or "").strip()
    old_tokens = set(old_fp.get("style_tokens") or [])
    new_tokens = set(new_fp.get("style_tokens") or [])

    style_differs = bool(old_style and new_style_c and old_style.lower() != new_style_c.lower())
    custom_conflict = False
    if old_fp.get("is_custom_no_style") or new_fp.get("is_custom_no_style"):
        if old_tokens and new_tokens:
            union_sz = len(old_tokens | new_tokens)
            jaccard = (len(old_tokens & new_tokens) / union_sz) if union_sz else 1.0
            if jaccard < 0.35:
                custom_conflict = True
        elif str(old_fp.get("custom_prompt") or "").strip().lower() != str(new_fp.get("custom_prompt") or "").strip().lower():
            if old_fp.get("custom_prompt") or new_fp.get("custom_prompt"):
                custom_conflict = True

    # Явное расхождение по промпту даже при одном и том же названии стиля
    prompt_conflict = False
    if (not style_differs) and old_tokens and new_tokens:
        primary_families = {
            "scandi", "japandi", "minimalism", "loft", "neoclassic", "hitech",
            "eco", "midcentury", "provence", "mediterranean", "art_deco", "boho", "zen", "classic",
        }
        old_fam = old_tokens & primary_families
        new_fam = new_tokens & primary_families
        if old_fam and new_fam and not (old_fam & new_fam):
            prompt_conflict = True

    if not (style_differs or custom_conflict or prompt_conflict):
        return None

    if style_differs:
        reason = f"Эталон каталога создан в стиле «{old_style}», а текущая генерация использует «{new_style_c}»."
    elif prompt_conflict:
        reason = f"Промпт новой генерации заметно расходится по стилю с эталоном «{old_style}»."
    else:
        reason = "Текстовое описание стиля (промпт) заметно отличается от эталонного кадра каталога."

    return {
        "mismatch": True,
        "ref_style": old_style,
        "new_style": new_style_c,
        "ref_prompt_snippet": str(old_fp.get("prompt_snippet") or "")[:140],
        "new_prompt_snippet": str(new_fp.get("prompt_snippet") or "")[:140],
        "ref_tokens": sorted(old_tokens),
        "new_tokens": sorted(new_tokens),
        "reason": reason,
    }


def _sanitize_csv_cell(val: Any) -> str:
    """Нейтрализует CSV-инъекции формул (=, +, -, @, таб, CR) и экранирует разделители."""
    txt = str(val if val is not None else "").replace(";", ",").replace("\r", " ").replace("\n", " ").strip()
    if txt and txt[0] in ("=", "+", "-", "@", "\t"):
        return "'" + txt
    return txt


def _normalize_pdf_options_dict(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Нормализует параметры сборки PDF (единый формат для PUT /pdf-options, save-project и export)."""
    src = dict(raw or {})
    raw_mode = str(src.get("layout_mode") or "").strip().lower()
    if raw_mode == "cards":
        layout_mode = "cards"
        inc_collage = False
    elif raw_mode in ("collage_only", "both"):
        layout_mode = "collage_only"
        inc_collage = True
    else:
        inc_collage_flag = src.get("include_collage")
        if inc_collage_flag is False:
            layout_mode = "cards"
            inc_collage = False
        else:
            layout_mode = "collage_only"
            inc_collage = True

    def _opt_str_list(v: Any) -> list[str] | None:
        if v is None:
            return None
        if isinstance(v, list):
            return [str(x).strip() for x in v if str(x).strip()]
        return [ln.strip() for ln in str(v).splitlines() if ln.strip()]

    return {
        "project_title": str(src.get("project_title") or "")[:140],
        "client_note": str(src.get("client_note") or "")[:800],
        "room_name_override": str(src.get("room_name_override") or "")[:100],
        "style_override": str(src.get("style_override") or "")[:100],
        "designer_name": str(src.get("designer_name") or "")[:100],
        "diagnosis_override": (str(src["diagnosis_override"]).strip()[:2000] if src.get("diagnosis_override") is not None and str(src.get("diagnosis_override")).strip() else None),
        "materials_override": (str(src["materials_override"]).strip()[:2000] if src.get("materials_override") is not None and str(src.get("materials_override")).strip() else None),
        "zoning_override": _opt_str_list(src.get("zoning_override")),
        "lighting_override": _opt_str_list(src.get("lighting_override")),
        "include_diagnosis": bool(src.get("include_diagnosis", True)),
        "include_palette": bool(src.get("include_palette", True)),
        "include_photo_redesign": bool(src.get("include_photo_redesign", True)),
        "include_collage": bool(inc_collage),
        "include_floorplan": bool(src.get("include_floorplan", True)),
        "include_estimate": bool(src.get("include_estimate", True)),
        "layout_mode": layout_mode,
        "collage_template": str(src.get("collage_template") or "auto")[:40],
        "cover_shot_id": (str(src.get("cover_shot_id")).strip() if src.get("cover_shot_id") else None),
    }


def _require_session(sid: str) -> dict[str, Any]:
    session = store.get_session(sid)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Сессия '{sid}' не найдена")
    return session


def _serialize_variant(sid: str, style_name: str, entry: dict[str, Any]) -> dict[str, Any]:
    """Преобразует внутренний словарь варианта (с PIL-картинками) в JSON-ответ с URL."""
    ver = store.get_session(sid).get("regen_version", 1)
    views_out = []
    raw_views_list = entry.get("views", [])
    n_views_norm = max(1, len(raw_views_list))
    for v_pos, v in enumerate(raw_views_list):
        v_idx = int(v.get("view_idx", 0))
        img_url = f"/api/media/{sid}/{v['filename']}?v={ver}" if v.get("filename") else None
        before_url = f"/api/media/{sid}/{v['before_filename']}?v={ver}" if v.get("before_filename") else None
        ang_val = v.get("angle_deg")
        views_out.append({
            "view_idx": v_idx,
            "angle_deg": float(ang_val) if ang_val is not None else round(v_pos * 360.0 / n_views_norm, 1),
            "seed": v.get("seed"),
            "elapsed": v.get("elapsed"),
            "image_url": img_url,
            "before_url": before_url,
        })

    insp = entry.get("inspection") or {}
    est_rows = insp.get("estimate_rows") or []
    return {
        "style": style_name,
        "image_url": views_out[0]["image_url"] if views_out else None,
        "before_url": views_out[0]["before_url"] if views_out else None,
        "prompt_en": entry.get("prompt_en", ""),
        "negative_en": entry.get("negative_en", ""),
        "elapsed": entry.get("elapsed", 0.0),
        "tech_scene_built": bool(entry.get("tech_scene_built", False)),
        "tech_scene_view_indices": list(entry.get("tech_scene_view_indices") or []),
        "views": views_out,
        "inspection_summary": {
            "detector_used": insp.get("detector_used", False),
            "detected_count": len(insp.get("detected_items", [])),
            "exterior_count": len(insp.get("exterior_zones", [])),
            "selectable_zones": insp.get("selectable_zones", []),
            "total_estimate": insp.get("total_rub"),
            "total_str": insp.get("total_str", "—"),
            "estimate_rows": est_rows,
        },
    }


def _serialize_session(session: dict[str, Any]) -> dict[str, Any]:
    sid = session["session_id"]
    ver = session.get("regen_version", 1)
    media_out = [
        {
            "idx": m["idx"],
            "url": f"/api/media/{sid}/{m['filename']}?v={ver}",
            "source_type": m["source_type"],
            "width": m["width"],
            "height": m["height"],
            "sharpness": m.get("sharpness"),
            "angle_hint": m.get("angle_hint"),
        }
        for m in session["source_media"]
    ]
    variants_out = {
        st_name: _serialize_variant(sid, st_name, entry)
        for st_name, entry in session["variants"].items()
    }
    layout_variants_out = {
        st_name: _serialize_variant(sid, st_name, entry)
        for st_name, entry in (session.get("layout_variants") or {}).items()
    }
    gallery_out: dict[str, list[dict[str, Any]]] = {}
    gallery_refs = session.get("layout_gallery_ref") or {}
    for st_name, shots in (session.get("layout_gallery") or {}).items():
        shots_list = shots or []
        ref_id = gallery_refs.get(st_name)
        if shots_list and not any(str(s.get("id")) == str(ref_id) for s in shots_list):
            ref_id = shots_list[0].get("id")
        gallery_out[st_name] = [
            {
                "id": sh.get("id"),
                "index": sh.get("index"),
                "label": sh.get("label"),
                "note": sh.get("note") or "",
                "include_in_pdf": bool(sh.get("include_in_pdf", True)),
                "style": st_name,
                "image_url": _append_version_param(sh.get("image_url", ""), ver),
                "preview_url": _append_version_param(sh.get("preview_url", ""), ver),
                "camera_pose": sh.get("camera_pose"),
                "seed": sh.get("seed"),
                "ts": sh.get("ts"),
                "engine": sh.get("engine") or "",
                "sdxl_model": sh.get("sdxl_model") or "",
                "is_hires": bool(sh.get("is_hires", False)),
                "is_reference": bool(sh.get("id") == ref_id),
                "image_size": list(sh["image"].size) if sh.get("image") is not None else None,
                "prompt_en": str(sh.get("prompt_en") or "")[:280],
                "custom_prompt": str(sh.get("custom_prompt") or "")[:240],
                "gen_style": sh.get("gen_style") or st_name,
                "style_fingerprint": sh.get("style_fingerprint") or _build_style_fingerprint(
                    str(sh.get("gen_style") or st_name),
                    str(sh.get("prompt_en") or ""),
                    str(sh.get("custom_prompt") or ""),
                ),
            }
            for sh in shots_list
        ]
    collages_out = [
        {
            "id": col.get("id"),
            "label": col.get("label") or "Коллаж",
            "template": col.get("template") or "auto",
            "theme": col.get("theme") or "light",
            "image_url": _append_version_param(col.get("image_url", ""), ver),
            "shot_ids": list(col.get("shot_ids") or []),
            "ts": col.get("ts") or "",
            "size": list(col["image"].size) if col.get("image") is not None else col.get("size"),
        }
        for col in (session.get("layout_collages") or [])
    ]
    cats_map, active_cid = _sync_session_catalogs(session)
    cats_out = [
        {
            "id": cid,
            "name": c.get("name") or "Каталог",
            "style": c.get("style") or "",
            "reference_shot_id": c.get("reference_shot_id"),
            "shot_count": len(gallery_out.get(c.get("style") or "", [])),
        }
        for cid, c in cats_map.items()
    ]
    live_est_rows = _resolve_effective_estimate_rows(
        session,
        entry=(session.get("layout_variants") or {}).get(session.get("active_variant_style") or "")
        or (session.get("variants") or {}).get(session.get("active_variant_style") or ""),
        budget_tier=str((session.get("config") or {}).get("budget_tier") or "Стандарт"),
        for_export=True,
    )
    return {
        "session_id": sid,
        "config": session["config"],
        "source_media": media_out,
        "multi_view_3d_ready": len(media_out) >= 2,
        "cv_summary": session.get("cv_summary"),
        "plan": session.get("plan"),
        "variants": variants_out,
        "layout_variants": layout_variants_out,
        "layout_gallery": gallery_out,
        "catalogs": cats_out,
        "active_catalog_id": active_cid or None,
        "live_estimate_rows": live_est_rows,
        "custom_estimate_active": session.get("custom_estimate_rows") is not None,
        "custom_estimate_rows": session.get("custom_estimate_rows"),
        "pdf_options": dict(session.get("pdf_options") or {}),
        "layout_collages": collages_out,
        "has_photo_3d": bool(variants_out),
        "has_layout_3d": bool(layout_variants_out),
        "active_variant_style": session.get("active_variant_style"),
        "active_3d_source": session.get("active_3d_source", "photo"),
        "panorama_360_url": _append_version_param(session.get("panorama_360_url") or "", ver) or None,
        "saved_project_id": session.get("saved_project_id"),
        "saved_project_title": session.get("saved_project_title"),
        "last_saved_at": session.get("last_saved_at"),
        "regen_version": ver,
        "undo_count": len(session.get("undo_stack", [])),
    }


def _resolve_3d_entry(
    session: dict[str, Any],
    style_name: str | None = None,
    scene_source: str = "auto",
) -> tuple[str | None, dict[str, Any] | None, str]:
    """
    Возвращает (style_name, variant_entry, resolved_source) для 3D-сцены
    без смешивания вариантов дизайна по фото и рендеров по 3D-расстановке.
    """
    photo_map = session.get("variants") or {}
    layout_map = session.get("layout_variants") or {}
    st = style_name or session.get("active_variant_style")
    req_src = str(scene_source or "auto").strip().lower()
    if req_src not in ("photo", "layout"):
        pref = str(session.get("active_3d_source") or "photo").strip().lower()
        req_src = pref if pref in ("photo", "layout") else "photo"

    if req_src == "layout":
        if st and st in layout_map:
            return st, layout_map[st], "layout"
        if layout_map:
            first_st = next(iter(layout_map.keys()))
            return first_st, layout_map[first_st], "layout"
        if scene_source == "layout":
            return st, None, "layout"

    if st and st in photo_map:
        return st, photo_map[st], "photo"
    if photo_map:
        first_st = next(iter(photo_map.keys()))
        return first_st, photo_map[first_st], "photo"
    if scene_source != "photo" and layout_map:
        first_st = st if (st and st in layout_map) else next(iter(layout_map.keys()))
        return first_st, layout_map[first_st], "layout"
    return st, None, req_src


@app.get("/", include_in_schema=False)
def serve_frontend():
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.isfile(index_path):
        return FileResponse(index_path, headers={"Cache-Control": "no-cache"})
    return JSONResponse({"status": "ok", "message": "ProjectDesign App API (frontend not built yet)"})


@app.get("/styles.css", include_in_schema=False)
def serve_frontend_css():
    css_path = os.path.join(FRONTEND_DIR, "styles.css")
    if os.path.isfile(css_path):
        return FileResponse(css_path, media_type="text/css", headers={"Cache-Control": "no-cache"})
    raise HTTPException(status_code=404, detail="styles.css not found")


@app.get("/app.js", include_in_schema=False)
def serve_frontend_js():
    js_path = os.path.join(FRONTEND_DIR, "app.js")
    if os.path.isfile(js_path):
        return FileResponse(js_path, media_type="application/javascript", headers={"Cache-Control": "no-cache"})
    raise HTTPException(status_code=404, detail="app.js not found")


@app.get("/scene3d.js", include_in_schema=False)
def serve_frontend_scene3d_js():
    js_path = os.path.join(FRONTEND_DIR, "scene3d.js")
    if os.path.isfile(js_path):
        return FileResponse(js_path, media_type="application/javascript", headers={"Cache-Control": "no-cache"})
    raise HTTPException(status_code=404, detail="scene3d.js not found")


@app.get("/manifest.json", include_in_schema=False)
def serve_manifest_json():
    manifest_path = os.path.join(FRONTEND_DIR, "manifest.json")
    if os.path.isfile(manifest_path):
        return FileResponse(manifest_path, media_type="application/manifest+json", headers={"Cache-Control": "no-cache"})
    raise HTTPException(status_code=404, detail="manifest.json not found")


@app.get("/motion.css", include_in_schema=False)
def serve_frontend_motion_css():
    css_path = os.path.join(FRONTEND_DIR, "motion.css")
    if os.path.isfile(css_path):
        return FileResponse(css_path, media_type="text/css", headers={"Cache-Control": "no-cache"})
    raise HTTPException(status_code=404, detail="motion.css not found")


@app.get("/ui-kit.js", include_in_schema=False)
def serve_frontend_ui_kit_js():
    js_path = os.path.join(FRONTEND_DIR, "ui-kit.js")
    if os.path.isfile(js_path):
        return FileResponse(js_path, media_type="application/javascript", headers={"Cache-Control": "no-cache"})
    raise HTTPException(status_code=404, detail="ui-kit.js not found")


@app.get("/api/network-info")
def api_network_info():
    """Возвращает локальные Wi-Fi IPv4 адреса ПК для быстрого подключения Android-клиента."""
    import socket

    ips: list[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                ips.append(ip)
    except Exception:
        pass
    try:
        _, _, host_ips = socket.gethostbyname_ex(socket.gethostname())
        for ip in host_ips:
            if ip and not ip.startswith("127.") and ip not in ips:
                ips.append(ip)
    except Exception:
        pass

    port = int(os.environ.get("PROJECTDESIGN_PORT", "8765"))
    return {
        "port": port,
        "lan_ips": ips,
        "urls": [f"http://{ip}:{port}" for ip in ips],
    }


@app.get("/api/health")
def api_health():
    """Возвращает состояние бэкенда, GPU и поддерживаемых стилей/комнат/AI-движков."""
    gpu = get_gpu_status()
    return {
        "status": "ok",
        "app": "ProjectDesign App",
        "step": 4,
        "gpu": gpu,
        "default_engine": DEFAULT_SD_ENGINE,
        "supported_engines": ["sdxl", "sd15"],
        "styles_count": len(STYLE_DEFINITIONS),
        "room_types": [DEFAULT_ROOM_TYPE] + list(ROOM_FURNITURE_PROMPTS.keys()),
        "models_summary": {
            "needs_setup": bool(get_public_catalog().get("needs_setup")),
            "active_label": resolve_model_execution_spec(engine=DEFAULT_SD_ENGINE).get("label", ""),
            "cache_dir": get_cache_dir_info().get("cache_dir", ""),
        },
    }


@app.get("/api/styles")
def api_styles():
    """Возвращает все доступные стили интерьера, включая свободный режим «Без стиля»."""
    styles_list = []
    for name, info in STYLE_DEFINITIONS.items():
        styles_list.append({
            "name": name,
            "is_no_style": bool(info.get("is_custom_no_style", False)),
            "desc": info.get("desc", ""),
            "colors": info.get("colors", []),
            "materials": info.get("materials", ""),
        })
    return {
        "styles": styles_list,
        "no_style_key": "✨ Без стиля (своё описание)",
        "no_style_hint": (
            "Не ориентируетесь в названиях стилей? Выберите «✨ Без стиля (своё описание)» "
            "и просто опишите своё видение простыми словами на русском или английском в окне промпта ниже "
            "(например: «светлые бежевые стены, мягкий изумрудный диван, тёплая LED-подсветка и дубовый пол»)."
        ),
        "interior_edit_presets": INTERIOR_EDIT_PRESETS,
        "exterior_edit_presets": EXTERIOR_EDIT_PRESETS,
    }


@app.get("/api/guide")
def api_guide():
    """Возвращает SVG-схему и памятку для съёмки фото и видео-обзора."""
    return {
        "svg": build_shooting_guide_svg(),
        "video_tips": {
            "duration": "15–25 секунд для плавного полного круга 360° без рывков (или 8–12 сек для одной стены)",
            "trajectory": "Встаньте в центр помещения на высоте ~1.4–1.5 м и плавно поворачивайтесь. Для маленьких комнат снимайте вертикально (0.5x), для просторных — горизонтально",
            "lens": "Широкоугольный объектив 0.5x/0.6x или 1x, не меняйте зум во время записи",
            "lighting": "Включите ровный свет и зафиксируйте экспозицию (AE/AF Lock) на стене средней яркости",
            "distance": "Не подносите камеру ближе 0.8–1.0 м к откосам, шторам и крупной мебели",
        },
        "photo_tips": {
            "recommended_count": "6–10 фото по кругу (для вертикальной съёмки в маленькой комнате оптимально 8–10 фото с шагом 35–45°, для горизонтальной 4–6 фото)",
            "overlap": "Нахлёст соседних кадров 25–30% для точной 3D-сшивки",
            "single_photo_note": "1 фото подходит для быстрой концепции и осмотра 2.5D; 6–12 фото или видео 20–25 сек открывают полную 3D-сцену 360°",
        },
    }


@app.get("/api/seeds")
def api_list_seeds():
    """Возвращает сохранённые сиды с диска."""
    return {"seeds": load_saved_seeds()}


@app.post("/api/seeds/random")
def api_random_seed():
    """Генерирует случайный Seed БЕЗ запуска генерации рендера."""
    return {"seed": random.randint(100, 999999)}


@app.post("/api/seeds/save")
def api_save_seed(req: SeedSaveRequest):
    """Сохраняет Seed с пользовательской подписью."""
    seeds = save_seed_entry(req.seed, req.note)
    return {"saved": True, "seeds": seeds}


@app.delete("/api/seeds/{seed_val}")
def api_delete_seed(seed_val: int):
    """Удаляет Seed из сохранённых."""
    seeds = delete_seed_entry(seed_val)
    return {"deleted": True, "seeds": seeds}


@app.post("/api/sessions")
def api_create_session(req: CreateSessionRequest | None = None):
    """Создаёт новую рабочую сессию проектирования."""
    cfg = req.model_dump() if req is not None else CreateSessionRequest().model_dump()
    cfg.setdefault("auto_dims", False)
    cfg.setdefault("dims_ready", True)
    session = store.create_session(cfg)
    return _serialize_session(session)


@app.get("/api/sessions/{sid}")
def api_get_session(sid: str):
    """Возвращает текущее состояние сессии."""
    session = _require_session(sid)
    return _serialize_session(session)


class _QuietProgressAccessFilter(logging.Filter):
    """Скрывает повторяющийся спам GET /api/sessions/.../progress 200 OK в окне консоли uvicorn."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
            if "/progress" in msg and "GET " in msg and "200" in msg:
                return False
        except Exception:
            pass
        return True


def _install_quiet_progress_log_filter() -> None:
    acc = logging.getLogger("uvicorn.access")
    if not any(isinstance(f, _QuietProgressAccessFilter) for f in acc.filters):
        acc.addFilter(_QuietProgressAccessFilter())


_install_quiet_progress_log_filter()


@app.get("/api/sessions/{sid}/progress")
def api_get_session_progress(sid: str):
    """Возвращает живой прогресс выполнения длительной операции (генерация / оценка / рендер) и свободную VRAM."""
    session = _require_session(sid)
    prog = dict(session.get("job_progress") or {
        "active": False,
        "phase": "",
        "done": 0,
        "total": 0,
        "percent": 0,
        "eta_min_s": 0,
        "eta_max_s": 0,
        "warm_model": False,
        "started_at": 0.0,
        "updated_at": 0.0,
    })
    prog["warm_sdxl"] = bool(is_sd_engine_warm("sdxl"))
    prog["warm_sdxl_turbo"] = bool(is_sd_engine_warm("sdxl_turbo"))
    prog["warm_sd15"] = bool(is_sd_engine_warm("sd15"))
    prog["gpu_free_gb"] = None
    prog["gpu_total_gb"] = None
    try:
        import torch

        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info(0)
            prog["gpu_free_gb"] = round(float(free_b) / (1024.0 ** 3), 2)
            prog["gpu_total_gb"] = round(float(total_b) / (1024.0 ** 3), 2)
    except Exception:
        pass
    return prog


def _extract_exif_ts(pil_raw: Image.Image) -> str:
    """Извлекает EXIF DateTimeOriginal/DateTime для хронологической сортировки кадров с телефона."""
    try:
        exif = pil_raw.getexif()
        if not exif:
            return ""
        for tag in (36867, 36868, 306):
            val = exif.get(tag)
            if val:
                return str(val).strip()
    except Exception:
        pass
    return ""


def _sort_media_items_smart(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Упорядочивает загруженные фото так, чтобы порядок выбора файлов не ломал обход 360°:
      1) Если есть разные EXIF-таймстемпы съёмки — сортируем по времени съёмки.
      2) Иначе (например фото из мессенджеров без EXIF) — выстраиваем цепочку перекрытия
         правой половины кадра с левой половиной следующего кадра (<0.05с).
    """
    if len(items) <= 2:
        return items

    ts_list = [str(it.get("exif_ts") or "") for it in items]
    valid_ts = [t for t in ts_list if t]
    if len(valid_ts) >= max(2, len(items) // 2) and len(set(valid_ts)) >= 2:
        return sorted(items, key=lambda it: (it.get("exif_ts") or "9999", it.get("orig_idx", 0)))

    import numpy as np

    feats: list[tuple[np.ndarray, np.ndarray]] = []
    for it in items:
        small = it["pil"].resize((64, 48), Image.Resampling.BILINEAR)
        arr = np.asarray(small, dtype=np.float32) / 255.0
        left_half = arr[:, :32, :].reshape(-1)
        right_half = arr[:, 32:, :].reshape(-1)
        feats.append((left_half, right_half))

    # Начинаем с кадра с самой высокой средней яркостью (обычно вид к окну), чтобы обход был предсказуемым
    start_idx = max(
        range(len(items)),
        key=lambda i: float((items[i].get("cv_info") or {}).get("brightness_value", 0.0)),
    )
    used = [False] * len(items)
    ordered_indices = [start_idx]
    used[start_idx] = True

    while len(ordered_indices) < len(items):
        cur_r = feats[ordered_indices[-1]][1]
        best_next = None
        best_dist = 1e18
        for cand in range(len(items)):
            if used[cand]:
                continue
            d = float(np.mean(np.abs(cur_r - feats[cand][0])))
            if d < best_dist:
                best_dist = d
                best_next = cand
        if best_next is None:
            break
        used[best_next] = True
        ordered_indices.append(best_next)

    return [items[i] for i in ordered_indices]


@app.post("/api/sessions/{sid}/media/photos")
async def api_upload_photos(sid: str, files: list[UploadFile] = File(...)):
    """Загружает 1 или несколько фотографий помещения в сессию с автоупорядочиванием."""
    session = _require_session(sid)
    if not files:
        raise HTTPException(status_code=400, detail="Файлы фотографий не переданы")
    if len(files) > MAX_PHOTO_COUNT:
        raise HTTPException(status_code=400, detail=f"Можно загрузить максимум {MAX_PHOTO_COUNT} фото за один раз")

    raw_items = []
    for orig_idx, uf in enumerate(files):
        ext = os.path.splitext(uf.filename or "")[1].lower()
        ctype = str(uf.content_type or "").lower()
        if ext and ext not in ALLOWED_IMAGE_EXTS:
            raise HTTPException(status_code=400, detail=f"Неподдерживаемый формат фото '{uf.filename}' ({ext})")
        if ctype and not ctype.startswith("image/") and ctype != "application/octet-stream":
            raise HTTPException(status_code=400, detail=f"Файл '{uf.filename}' не является изображением")
        raw = await _read_upload_bytes_limited(uf, MAX_PHOTO_BYTES, label=f"Фото '{uf.filename}'")
        if not raw:
            continue
        try:
            opened = Image.open(io.BytesIO(raw))
            exif_ts = _extract_exif_ts(opened)
            pil = ImageOps.exif_transpose(opened).convert("RGB")
            # Нормализуем сверхвысокое разрешение смартфона до 1280px, чтобы не тормозить диск и VGGT
            max_side = max(pil.size)
            if max_side > 1280:
                scale = 1280.0 / float(max_side)
                pil = pil.resize(
                    (max(64, int(round(pil.size[0] * scale))), max(64, int(round(pil.size[1] * scale)))),
                    Image.Resampling.LANCZOS,
                )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Не удалось прочитать фото '{uf.filename}': {exc}") from exc

        cv_info = analyze_room_photo(io.BytesIO(raw))
        raw_items.append({
            "orig_idx": orig_idx,
            "exif_ts": exif_ts,
            "pil": pil,
            "cv_info": cv_info,
        })

    if not raw_items:
        raise HTTPException(status_code=400, detail="Не найдено ни одного валидного изображения")

    ordered_items = _sort_media_items_smart(raw_items)
    media_list = []
    for idx, item in enumerate(ordered_items):
        pil = item["pil"]
        fname = f"source_photo_{idx}.png"
        store.save_pil_image(sid, fname, pil)
        media_list.append({
            "idx": idx,
            "filename": fname,
            "source_type": "photo",
            "width": pil.size[0],
            "height": pil.size[1],
            "sharpness": None,
            "angle_hint": None,
            "pil": pil,
            "cv_info": item["cv_info"],
        })

    session["source_media"] = media_list
    session["cv_summary"] = media_list[0]["cv_info"]
    session["vggt_pre_geom"] = None
    session["config"]["dims_ready"] = False
    return _serialize_session(session)


@app.post("/api/sessions/{sid}/media/video")
async def api_upload_video(
    sid: str,
    file: UploadFile = File(...),
    target_frames: int = Query(default=6, ge=2, le=12),
):
    """Извлекает ключевые кадры из загруженного видео-обзора комнаты."""
    session = _require_session(sid)
    suffix = os.path.splitext(file.filename or "video.mp4")[1].lower() or ".mp4"
    if suffix not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(status_code=400, detail=f"Неподдерживаемый формат видео '{file.filename}' ({suffix})")
    ctype = str(file.content_type or "").lower()
    if ctype and not ctype.startswith("video/") and ctype != "application/octet-stream":
        raise HTTPException(status_code=400, detail=f"Файл '{file.filename}' не является видео")

    tmp_path = None
    try:
        tmp_path = await _stream_upload_to_tempfile(file, suffix=suffix, max_bytes=MAX_VIDEO_BYTES)
        res = extract_keyframes_from_video(tmp_path, target_frames=target_frames)
    finally:
        if tmp_path and os.path.isfile(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass

    if not res.get("success") or not res.get("frames"):
        raise HTTPException(status_code=400, detail=res.get("error", "Не удалось извлечь кадры из видео"))

    frames = res["frames"]
    angles = res.get("angles_deg", [])
    sharp_scores = res.get("sharpness_scores", [])
    media_list = []
    for idx, pil in enumerate(frames):
        fname = f"video_frame_{idx}.png"
        store.save_pil_image(sid, fname, pil)
        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        buf.seek(0)
        cv_info = analyze_room_photo(buf)
        media_list.append({
            "idx": idx,
            "filename": fname,
            "source_type": "video_frame",
            "width": pil.size[0],
            "height": pil.size[1],
            "sharpness": sharp_scores[idx] if idx < len(sharp_scores) else None,
            "angle_hint": angles[idx] if idx < len(angles) else None,
            "pil": pil,
            "cv_info": cv_info,
        })

    session["source_media"] = media_list
    session["cv_summary"] = media_list[0]["cv_info"] if media_list else None
    session["vggt_pre_geom"] = None
    session["config"]["dims_ready"] = False
    out = _serialize_session(session)
    out["video_meta"] = {
        "duration_sec": res.get("duration_sec"),
        "fps": res.get("fps"),
        "total_frames": res.get("total_frames"),
        "extracted_count": len(media_list),
    }
    return out


@app.post("/api/sessions/{sid}/stop")
def api_stop_generation(sid: str, req: StopGenerationRequest | None = None):
    """Останавливает активную генерацию на текущем шаге и при unload=True полностью очищает VRAM/RAM моделей."""
    _require_session(sid)
    do_unload = True if req is None else bool(req.unload)
    entry = _get_session_job_entry(sid)
    was_running = False
    with _JOB_STATE_LOCK:
        was_running = entry["active"] > 0
        entry["cancel"].set()

    # Ждём корректного завершения текущего шага рабочего потока до снятия весов с CUDA
    finished_cleanly = entry["idle"].wait(timeout=12.0)

    gpu_info = get_gpu_status()
    unloaded = False
    if do_unload and finished_cleanly:
        acquired = _GPU_EXEC_LOCK.acquire(timeout=5.0)
        if acquired:
            try:
                res = unload_all_models(include_aux=True)
                gpu_info = res.get("gpu", gpu_info)
                unloaded = True
            finally:
                _GPU_EXEC_LOCK.release()

    return {
        "stopped": True,
        "was_running": was_running,
        "finished_cleanly": finished_cleanly,
        "unloaded": unloaded,
        "gpu": gpu_info,
    }


@app.post("/api/gpu/unload")
def api_unload_gpu_models():
    """Принудительно выгружает все кэшированные AI-модели (если GPU не занят генерацией)."""
    acquired = _GPU_EXEC_LOCK.acquire(timeout=3.0)
    if not acquired:
        raise HTTPException(status_code=409, detail="Идёт активная генерация — используйте кнопку Стоп")
    try:
        res = unload_all_models(include_aux=True)
        return res
    finally:
        _GPU_EXEC_LOCK.release()


@app.post("/api/sessions/{sid}/estimate-dimensions")
def api_estimate_dimensions(sid: str, req: EstimateDimensionsRequest):
    """Автоматически оценивает габариты помещения по загруженным фото/видео (VGGT)."""
    session = _require_session(sid)
    media = session.get("source_media") or []
    if not media:
        raise HTTPException(status_code=400, detail="Сначала загрузите фото или видео помещения")

    indices = req.selected_view_indices if req.selected_view_indices is not None else [m["idx"] for m in media]
    chosen = [m for m in media if m["idx"] in set(indices)]
    if not chosen:
        chosen = list(media)
    pils = [m["pil"] for m in chosen]
    angles = [m.get("angle_hint") for m in chosen]

    cur_cfg = session.get("config") or {}
    req_win = req.window_wall if req.window_wall is not None else cur_cfg.get("window_wall")
    req_door = req.door_wall if req.door_wall is not None else cur_cfg.get("door_wall")

    media_sig = tuple(
        (int(m["idx"]), int(m.get("width", 0)), int(m.get("height", 0)), str(m.get("filename", "")))
        for m in chosen
    )
    sig = (media_sig, str(req_win or ""), str(req_door or ""), bool(req.use_model))
    dim_cache = session.get("estimate_dims_cache") or {}
    cached_sigs = dim_cache.get("sigs") or ([dim_cache.get("sig")] if dim_cache.get("sig") else [])
    if sig in cached_sigs and isinstance(dim_cache.get("result"), dict):
        cached = dim_cache["result"]
        session["config"].update(cached["config_patch"])
        session["vggt_pre_geom"] = cached["vggt_pre_geom"]
        _set_job_progress(session, active=False, phase="Кэш габаритов", done=1, total=1, percent=100)
        return {
            "room_dims": cached["room_dims"],
            "wall_info": cached["wall_info"],
            "source": f"{cached['source']}_cached",
            "confidence": cached["confidence"],
            "cached": True,
            "session": _serialize_session(session),
        }

    # Якорим ось 0° (Север) на ракурс с самым выраженным окном, чтобы результат не зависел от порядка загрузки фото
    anchor_idx = 0
    if is_auto_wall_value(req_win) and len(pils) >= 2:
        try:
            ext_z = [z for z in detect_exterior_zones_cv(pils) if z.get("is_exterior")]
            if ext_z:
                best_z = max(ext_z, key=lambda z: float(z.get("area_rel", 0.0)))
                anchor_idx = int(best_z.get("view_idx", 0))
        except Exception:
            anchor_idx = 0

    t_est_start = time.perf_counter()
    record_op(sid, "estimate_dims", f"Старт оценки габаритов ({len(pils)} кадр.)", details={"use_model": bool(req.use_model)})
    _set_job_progress(
        session,
        active=True,
        phase=f"Оценка геометрии VGGT ({len(pils)} кадр.)...",
        done=0,
        total=2,
        percent=15,
        eta_min_s=15 if req.use_model else 2,
        eta_max_s=95 if req.use_model else 6,
    )
    try:
        with _cancellable_job(sid) as cancel_check:
            if cancel_check():
                raise GenerationCancelledError("Оценка размеров остановлена пользователем")
            if bool(req.use_model):
                # Освобождаем GPU VRAM от тяжёлых моделей перед VGGT, чтобы не сваливаться на медленный CPU
                try:
                    from modules.local_render_engine import unload_sd_pipelines
                    from modules.object_3d_gen import unload_triposr
                    from modules.scene_layering import unload_layering_models
                    unload_sd_pipelines()
                    unload_triposr()
                    unload_layering_models()
                except Exception:
                    pass
            geom = reconstruct_multiview_geometry(
                images=pils,
                user_dims={"width_m": req.width_m, "length_m": req.length_m, "height_m": req.ceiling_h},
                angle_hints=angles,
                allow_model=bool(req.use_model),
                unload_after=False,
                auto_dims=True,
                anchor_view_idx=anchor_idx,
                build_full_depths=False,
            )
            if cancel_check():
                raise GenerationCancelledError("Оценка размеров остановлена пользователем")
    except GenerationCancelledError as exc:
        _set_job_progress(session, active=False, phase="Остановлено", done=0, total=2, percent=0)
        record_op(sid, "estimate_dims", str(exc), level="warn", duration_s=time.perf_counter() - t_est_start)
        raise HTTPException(status_code=499, detail=str(exc))
    r_dims = geom.get("room_dims") or {"width_m": req.width_m, "length_m": req.length_m, "height_m": req.ceiling_h}
    eff_w = float(r_dims.get("width_m", req.width_m))
    eff_l = float(r_dims.get("length_m", req.length_m))
    eff_h = float(r_dims.get("height_m", req.ceiling_h))

    _set_job_progress(
        session,
        active=True,
        phase="Поиск окна и двери по ключевым ракурсам...",
        done=1,
        total=2,
        percent=72,
        eta_min_s=3,
        eta_max_s=15,
    )
    wall_info = infer_window_and_door_walls_from_media(
        source_images=pils,
        requested_window_wall=req_win,
        requested_door_wall=req_door,
        camera_poses=geom.get("camera_poses"),
        angle_hints=angles,
        use_detector=bool(req.use_model),
    )
    est_elapsed = time.perf_counter() - t_est_start
    record_op(
        sid,
        "estimate_dims",
        f"Готово: {eff_w:.1f}x{eff_l:.1f}x{eff_h:.1f}м ({geom.get('source', 'fallback')}), окно={wall_info['window_wall']}",
        duration_s=est_elapsed,
        details={"vggt_timings": geom.get("timings") or {}, "wall_info": wall_info},
    )

    r_shape = str(r_dims.get("room_shape") or geom.get("room_shape") or "rect")
    r_poly = r_dims.get("room_polygon") or geom.get("room_polygon")
    cfg_patch = {
        "width_m": eff_w,
        "length_m": eff_l,
        "ceiling_h": eff_h,
        "room_shape": r_shape,
        "room_polygon": r_poly,
        "auto_dims": True,
        "dims_ready": True,
        "dims_estimated_source": geom.get("source", "heuristic_fallback"),
        "window_wall": wall_info["window_wall"],
        "door_wall": wall_info["door_wall"],
        "window_detected": wall_info["window_detected"],
        "door_detected": wall_info["door_detected"],
        "window_wall_source": wall_info["window_source"],
        "door_wall_source": wall_info["door_source"],
    }
    session["config"].update(cfg_patch)
    if isinstance(session.get("layout_3d"), dict) and r_shape != "rect" and r_poly:
        session["layout_3d"]["room_shape"] = r_shape
        session["layout_3d"]["room_polygon"] = r_poly
    pre_geom_entry = {
        "indices": [m["idx"] for m in chosen],
        "geom": geom,
    }
    session["vggt_pre_geom"] = pre_geom_entry
    room_dims_out = {"width_m": eff_w, "length_m": eff_l, "height_m": eff_h}
    sig_resolved = (media_sig, str(wall_info["window_wall"]), str(wall_info["door_wall"]), bool(req.use_model))
    session["estimate_dims_cache"] = {
        "sig": sig,
        "sigs": [sig, sig_resolved],
        "result": {
            "config_patch": cfg_patch,
            "vggt_pre_geom": pre_geom_entry,
            "room_dims": room_dims_out,
            "wall_info": wall_info,
            "source": geom.get("source", "heuristic_fallback"),
            "confidence": geom.get("confidence", 0.35),
        },
    }
    _set_job_progress(session, active=False, phase="Готово", done=2, total=2, percent=100)
    return {
        "room_dims": room_dims_out,
        "wall_info": wall_info,
        "source": geom.get("source", "heuristic_fallback"),
        "confidence": geom.get("confidence", 0.35),
        "session": _serialize_session(session),
    }


@app.post("/api/sessions/{sid}/analyze")
def api_analyze_session(sid: str, req: AnalyzeRequest):
    """Анализирует выбранные фото комнаты (CV + Gemini/fallback архитектор) и строит план."""
    session = _require_session(sid)
    selected_pils = []
    if session["source_media"]:
        indices = req.selected_view_indices
        if indices is not None:
            selected_pils = [
                session["source_media"][i]["pil"]
                for i in indices
                if 0 <= i < len(session["source_media"])
            ]
        else:
            selected_pils = [m["pil"] for m in session["source_media"]]

    cv_summary = session.get("cv_summary")
    if selected_pils and cv_summary is None:
        buf = io.BytesIO()
        selected_pils[0].save(buf, format="PNG")
        buf.seek(0)
        cv_summary = analyze_room_photo(buf)
        session["cv_summary"] = cv_summary

    plan = analyze_and_plan_room(
        images=selected_pils,
        room_type=req.room_type,
        width_m=req.width_m,
        length_m=req.length_m,
        style=req.style,
        budget_tier=req.budget_tier,
        light_type=req.light_type,
        wishes=req.wishes,
        cv_summary=cv_summary,
    )
    session["plan"] = plan
    return {"cv_summary": cv_summary, "plan": plan}


@app.post("/api/sessions/{sid}/generate")
def api_generate_variants(sid: str, req: GenerateRequest):
    """
    Запускает выборочную генерацию дизайн-вариантов (по 1 фото, N выбранным ракурсам или без фото)
    для указанных стилей (включая «✨ Без стиля (своё описание)»).
    """
    session = _require_session(sid)
    if not req.styles:
        raise HTTPException(status_code=400, detail="Выберите хотя бы один стиль")

    active_pils: list[Image.Image] = []
    active_media_meta: list[dict[str, Any]] = []
    if req.use_uploaded_photos and session["source_media"]:
        if req.selected_view_indices is not None:
            for idx in req.selected_view_indices:
                if 0 <= idx < len(session["source_media"]):
                    m_item = session["source_media"][idx]
                    active_pils.append(m_item["pil"])
                    active_media_meta.append(m_item)
            if not active_pils:
                raise HTTPException(status_code=400, detail="Указанные ракурсы не найдены в загруженных медиа")
        else:
            active_media_meta = list(session["source_media"])
            active_pils = [m["pil"] for m in active_media_meta]

    eff_w, eff_l, eff_h = float(req.width_m), float(req.length_m), float(req.ceiling_h)
    pre_vggt_geom = None
    dims_source = "manual"
    room_shell_en = (session.get("plan") or {}).get("room_shell_en", "")
    norm_eng = normalize_engine_name(req.engine)
    warm_eng = bool(is_sd_engine_warm(norm_eng))
    num_gen_views = max(1, len(active_pils))
    total_gen_jobs = max(1, len(req.styles) * num_gen_views)
    eta_min_s, eta_max_s = _estimate_generation_eta_sec(norm_eng, num_gen_views, len(req.styles), warm_eng)
    _set_job_progress(
        session,
        active=True,
        phase=f"{'Прогрев модели' if not warm_eng else 'Подготовка карт'}: {norm_eng.upper()}...",
        done=0,
        total=total_gen_jobs,
        percent=4,
        eta_min_s=eta_min_s,
        eta_max_s=eta_max_s,
        warm_model=warm_eng,
    )
    try:
        with _cancellable_job(sid) as cancel_check:
            if cancel_check():
                raise GenerationCancelledError("Генерация остановлена пользователем")
            if req.auto_dims and active_pils:
                sel_idxs = [m["idx"] for m in active_media_meta]
                cached_pre = session.get("vggt_pre_geom") or {}
                if cached_pre.get("indices") == sel_idxs and isinstance(cached_pre.get("geom"), dict):
                    pre_vggt_geom = cached_pre["geom"]
                elif len(active_pils) >= 2:
                    _set_job_progress(
                        session,
                        active=True,
                        phase="Оценка геометрии VGGT...",
                        done=0,
                        total=total_gen_jobs,
                        percent=6,
                        eta_min_s=eta_min_s,
                        eta_max_s=eta_max_s,
                        warm_model=warm_eng,
                    )
                    pre_vggt_geom = reconstruct_multiview_geometry(
                        images=active_pils,
                        user_dims={"width_m": eff_w, "length_m": eff_l, "height_m": eff_h},
                        angle_hints=[m.get("angle_hint") for m in active_media_meta],
                        allow_model=bool(req.use_detector),
                        auto_dims=True,
                        build_full_depths=False,
                    )
                    if cancel_check():
                        raise GenerationCancelledError("Генерация остановлена пользователем")
                    session["vggt_pre_geom"] = {"indices": sel_idxs, "geom": pre_vggt_geom}

                if isinstance(pre_vggt_geom, dict) and pre_vggt_geom.get("source") == "vggt_1b":
                    rd = pre_vggt_geom.get("room_dims") or {}
                    eff_w = float(rd.get("width_m", eff_w))
                    eff_l = float(rd.get("length_m", eff_l))
                    eff_h = float(rd.get("height_m", eff_h))
                    dims_source = "vggt_1b"

            wall_info = infer_window_and_door_walls_from_media(
                source_images=active_pils if active_pils else None,
                requested_window_wall=req.window_wall,
                requested_door_wall=req.door_wall,
                camera_poses=pre_vggt_geom.get("camera_poses") if isinstance(pre_vggt_geom, dict) else None,
                angle_hints=[m.get("angle_hint") for m in active_media_meta] if active_media_meta else None,
                use_detector=bool(req.use_detector),
            )
            eff_win_wall = wall_info["window_wall"]
            eff_door_wall = wall_info["door_wall"]

            session["config"].update({
                "room_type": req.room_type,
                "width_m": eff_w,
                "length_m": eff_l,
                "ceiling_h": eff_h,
                "auto_dims": bool(req.auto_dims),
                "dims_ready": True,
                "dims_estimated_source": dims_source,
                "budget_tier": req.budget_tier,
                "light_type": req.light_type,
                "wishes": req.wishes,
                "custom_prompt": req.custom_prompt,
                "window_wall": eff_win_wall,
                "door_wall": eff_door_wall,
                "window_detected": wall_info["window_detected"],
                "door_detected": wall_info["door_detected"],
                "window_wall_source": wall_info["window_source"],
                "door_wall_source": wall_info["door_source"],
                "seed": req.seed,
            })

            def _on_gen_progress(done_jobs: int, total_jobs: int, stage_label: str) -> None:
                pct = 8 + int(80.0 * (float(done_jobs) / max(1, total_jobs)))
                phase_txt = (
                    f"{norm_eng.upper()}: {stage_label} • готово {done_jobs}/{total_jobs}"
                    if done_jobs < total_jobs
                    else "Анализ объектов и сборка техсцены..."
                )
                _set_job_progress(
                    session,
                    active=True,
                    phase=phase_txt,
                    done=done_jobs,
                    total=total_jobs,
                    percent=min(89, pct),
                    eta_min_s=eta_min_s,
                    eta_max_s=eta_max_s,
                    warm_model=warm_eng,
                )

            area = round(eff_w * eff_l, 2)
            exec_spec = resolve_model_execution_spec(
                profile_id=req.model_profile_id,
                custom_model_path=req.custom_model_path,
                engine=norm_eng,
                sdxl_model=req.sdxl_model,
            )
            if exec_spec.get("kind") == "api":
                raw_results = generate_design_variants_via_api(
                    source_image=active_pils if active_pils else None,
                    styles=req.styles,
                    room_type=req.room_type,
                    api_cfg=exec_spec["api_config"],
                    area=area,
                    wishes=req.wishes,
                    room_shell_en=room_shell_en,
                    seed=req.seed,
                    steps=req.steps,
                    guidance_scale=req.guidance_scale,
                    mode=req.mode,
                    progress_cb=_on_gen_progress,
                    custom_prompt=req.custom_prompt,
                    cancel_check=cancel_check,
                )
            else:
                raw_results = generate_design_variants(
                    source_image=active_pils if active_pils else None,
                    styles=req.styles,
                    room_type=req.room_type,
                    area=area,
                    wishes=req.wishes,
                    room_shell_en=room_shell_en,
                    seed=req.seed,
                    geometry_flex=req.geometry_flex,
                    guidance_end=req.guidance_end,
                    steps=req.steps,
                    guidance_scale=req.guidance_scale,
                    mode=req.mode,
                    strength=req.strength,
                    geometry_scale=req.geometry_scale,
                    progress_cb=_on_gen_progress,
                    custom_prompt=req.custom_prompt,
                    engine=exec_spec.get("engine") or norm_eng,
                    sdxl_model=exec_spec.get("sdxl_model") or req.sdxl_model,
                    custom_model_path=exec_spec.get("custom_model_path"),
                    light_type=req.light_type,
                    cancel_check=cancel_check,
                )
            if cancel_check():
                raise GenerationCancelledError("Генерация остановлена пользователем")
    except GenerationCancelledError as exc:
        _set_job_progress(session, active=False, phase="Остановлено", done=0, total=total_gen_jobs, percent=0)
        raise HTTPException(status_code=499, detail=str(exc))
    except Exception:
        _set_job_progress(session, active=False, phase="Ошибка", done=0, total=total_gen_jobs, percent=0)
        raise

    _set_job_progress(
        session,
        active=True,
        phase="Распознавание мебели и сборка техсцены...",
        done=total_gen_jobs,
        total=total_gen_jobs,
        percent=92,
        eta_min_s=eta_min_s,
        eta_max_s=eta_max_s,
        warm_model=True,
    )

    session["regen_version"] = session.get("regen_version", 1) + 1
    session["undo_stack"] = []
    new_variants: dict[str, dict[str, Any]] = {}

    for s_idx, item in enumerate(raw_results):
        st_name = item["style"]
        safe_slug = f"v{s_idx}"
        saved_views = []
        raw_views = item.get("views") or [{"view_idx": 0, "image": item["image"], "before": item.get("before"), "seed": req.seed}]
        for v_pos, v in enumerate(raw_views):
            v_idx = int(v.get("view_idx", 0))
            out_fname = f"gen_{safe_slug}_view{v_idx}.png"
            store.save_pil_image(sid, out_fname, v["image"])
            before_fname = None
            if v.get("before") is not None:
                before_fname = f"before_{safe_slug}_view{v_idx}.png"
                store.save_pil_image(sid, before_fname, v["before"])
            src_meta = active_media_meta[v_pos] if v_pos < len(active_media_meta) else {}
            angle_val = v.get("angle_deg")
            if angle_val is None and src_meta.get("angle_hint") is not None:
                angle_val = src_meta.get("angle_hint")
            if angle_val is None:
                angle_val = round(v_pos * 360.0 / max(1, len(raw_views)), 1)
            v_entry_saved = {
                "view_idx": v_idx,
                "angle_deg": angle_val,
                "source_type": v.get("source_type") or src_meta.get("source_type") or ("photo" if active_pils else "generated"),
                "image": v["image"],
                "before": v.get("before"),
                "depth": v.get("depth"),
                "arch_lines": v.get("arch_lines"),
                "canny": v.get("canny"),
                "seed": v.get("seed", req.seed),
                "elapsed": v.get("elapsed"),
                "filename": out_fname,
                "before_filename": before_fname,
            }
            if pre_vggt_geom is not None and v_pos < len(pre_vggt_geom.get("camera_poses") or []):
                cal_p = pre_vggt_geom["camera_poses"][v_pos]
                v_entry_saved["camera_pose"] = dict(cal_p)
                v_entry_saved["fov_v_deg"] = float(cal_p.get("fov_deg", 58.0))
                v_entry_saved["angle_deg"] = float(cal_p.get("yaw_deg", angle_val))
                v_entry_saved["vggt_calibrated"] = (pre_vggt_geom.get("source") == "vggt_1b")
                v_entry_saved["vggt_meta"] = {
                    "source": pre_vggt_geom.get("source", "heuristic_fallback"),
                    "confidence": pre_vggt_geom.get("confidence", 0.35),
                    "baseline_m": pre_vggt_geom.get("baseline_m", 0.0),
                    "room_dims": {"width_m": eff_w, "length_m": eff_l, "height_m": eff_h},
                }
                pre_meshes = pre_vggt_geom.get("vggt_meshes") or []
                if v_pos < len(pre_meshes) and isinstance(pre_meshes[v_pos], dict):
                    v_entry_saved.update(pre_meshes[v_pos])
            saved_views.append(v_entry_saved)

        # На этапе генерации дизайна НЕ запускаем тяжёлый OWL-ViT и авто-заполнение техсцены:
        # пользователь сам выберет нужные ракурсы дизайна при переходе во вкладку «4. 3D-студия».
        inspection = inspect_variant_renders(
            views=saved_views,
            style=st_name,
            room_type=req.room_type,
            budget_tier=req.budget_tier,
            width_m=eff_w,
            length_m=eff_l,
            window_wall=eff_win_wall,
            door_wall=eff_door_wall,
            source_images=active_pils if active_pils else None,
            use_detector=False,
            height_m=eff_h,
        )

        new_variants[st_name] = {
            "style": st_name,
            "image": saved_views[0]["image"] if saved_views else item.get("image"),
            "before": saved_views[0].get("before") if saved_views else item.get("before"),
            "prompt_en": item.get("prompt_en", ""),
            "negative_en": item.get("negative_en", ""),
            "elapsed": item.get("elapsed", 0.0),
            "views": saved_views,
            "source_views": list(active_pils) if len(active_pils) == len(saved_views) else None,
            "inspection": inspection,
            "technical_scene": None,
            "tech_scene_built": False,
            "tech_scene_view_indices": [],
        }

    session["variants"] = new_variants
    session["layout_3d_user_edited"] = False
    session["active_3d_source"] = "photo"
    if new_variants:
        first_style = next(iter(new_variants.keys()))
        session["active_variant_style"] = first_style
        session["layout_3d"] = None
        record_op(
            sid,
            "generate",
            f"Сгенерированы варианты: {', '.join(new_variants.keys())} ({len(active_pils) or 1} ракурс.)",
            details={"engine": req.engine, "views": len(active_pils) or 1},
        )
    else:
        session["layout_3d"] = None

    if session.get("plan") is None:
        session["plan"] = _build_fallback_plan(
            req.room_type,
            req.width_m,
            req.length_m,
            session["active_variant_style"] or req.styles[0],
            req.budget_tier,
            req.light_type,
            req.wishes,
            session.get("cv_summary"),
        )

    _set_job_progress(session, active=False, phase="Готово", done=total_gen_jobs, total=total_gen_jobs, percent=100, warm_model=True)
    return _serialize_session(session)


@app.post("/api/sessions/{sid}/active-variant")
def api_select_active_variant(sid: str, req: SelectVariantRequest):
    """Выбирает активный вариант стиля для 3D-рендера, чертежа, сметы и PDF."""
    session = _require_session(sid)
    layout_map = session.get("layout_variants") or {}
    if req.style in session["variants"]:
        entry = session["variants"][req.style]
    elif req.style in layout_map:
        entry = layout_map[req.style]
    else:
        raise HTTPException(status_code=404, detail=f"Вариант стиля '{req.style}' не найден в сессии")
    session["active_variant_style"] = req.style
    if req.style in session["variants"] and not session.get("layout_3d_user_edited"):
        t_scene = entry.get("technical_scene")
        if t_scene is None:
            insp = entry.get("inspection") or {}
            t_scene = build_technical_scene_from_design(
                layout_spec=insp.get("layout_spec"),
                config=session.get("config") or {},
                design_views=entry.get("views"),
                selectable_zones=insp.get("selectable_zones"),
            )
            entry["technical_scene"] = t_scene
        session["layout_3d"] = copy.deepcopy(t_scene)
    return {
        "active_variant_style": req.style,
        "variant": _serialize_variant(sid, req.style, entry),
        "layout_3d": session.get("layout_3d"),
    }


@app.post("/api/sessions/{sid}/technical-scene-from-design")
def api_rebuild_technical_scene(sid: str, req: RebuildTechSceneRequest | None = None):
    """Распознаёт мебель только по выбранным ракурсам дизайна и собирает техсцену (или пустую комнату)."""
    session = _require_session(sid)
    st_name = (req.style if req and req.style else None) or session.get("active_variant_style")
    if not st_name or st_name not in session["variants"]:
        raise HTTPException(status_code=404, detail="Сначала сгенерируйте хотя бы один вариант дизайна")
    session["active_variant_style"] = st_name
    entry = session["variants"][st_name]
    all_views = list(entry.get("views") or [])
    req_idxs = req.selected_view_indices if req and req.selected_view_indices is not None else None
    if req_idxs is not None:
        sel_set = {int(i) for i in req_idxs}
        chosen_views = [v for pos, v in enumerate(all_views) if int(v.get("view_idx", pos)) in sel_set]
        if not chosen_views:
            raise HTTPException(status_code=400, detail="Выберите хотя бы один ракурс дизайна для наполнения техсцены")
    else:
        chosen_views = all_views

    chosen_view_indices = [int(v.get("view_idx", pos)) for pos, v in enumerate(chosen_views)]
    cfg = dict(session.get("config") or {})
    src_views_all = entry.get("source_views")
    chosen_src_pils = None
    if isinstance(src_views_all, list) and len(src_views_all) == len(all_views):
        chosen_src_pils = [src_views_all[i] for i in chosen_view_indices if 0 <= i < len(src_views_all)]

    eff_w = float(cfg.get("width_m", 3.2))
    eff_l = float(cfg.get("length_m", 4.2))
    eff_h = float(cfg.get("ceiling_h", 2.7))
    eff_win = str(cfg.get("window_wall", "Сверху (Север)"))
    eff_door = str(cfg.get("door_wall", "Снизу (Юг)"))

    if req and req.empty_room:
        from modules.render_inspector import build_variant_estimate, detect_exterior_zones_cv
        ext_zones = detect_exterior_zones_cv([v.get("image") for v in chosen_views if v.get("image") is not None])
        est_rows, total_rub = build_variant_estimate([], st_name, cfg.get("room_type", "Комната"), cfg.get("budget_tier", "Стандарт"), eff_w, eff_l, False, eff_h)
        inspection = dict(entry.get("inspection") or {})
        inspection.update({
            "detected_items": [],
            "exterior_zones": ext_zones,
            "selectable_zones": ext_zones,
            "detector_used": False,
            "estimate_rows": est_rows,
            "total_rub": total_rub,
            "layout_spec": {
                "style": st_name,
                "room_type": cfg.get("room_type", "Комната"),
                "width_m": eff_w,
                "length_m": eff_l,
                "height_m": eff_h,
                "window_wall": eff_win,
                "door_wall": eff_door,
                "panoramic_window": True,
                "items": [],
            },
        })
    else:
        _set_job_progress(
            session,
            active=True,
            phase=f"Распознавание мебели по {len(chosen_views)} выбранным ракурсам...",
            done=0,
            total=2,
            percent=25,
            eta_min_s=4,
            eta_max_s=18,
        )
        try:
            inspection = inspect_variant_renders(
                views=chosen_views,
                style=st_name,
                room_type=cfg.get("room_type", "✨ Авто (определить по фото и тексту)"),
                budget_tier=cfg.get("budget_tier", "Стандарт (цена/качество)"),
                width_m=eff_w,
                length_m=eff_l,
                window_wall=eff_win,
                door_wall=eff_door,
                source_images=chosen_src_pils,
                use_detector=bool(req.use_detector if req is not None else True),
                height_m=eff_h,
            )
            _set_job_progress(
                session,
                active=True,
                phase="Сборка технической 3D-сцены...",
                done=1,
                total=2,
                percent=80,
                eta_min_s=2,
                eta_max_s=6,
            )
        except Exception:
            _set_job_progress(session, active=False, phase="Ошибка", done=0, total=2, percent=0)
            raise

    t_scene = build_technical_scene_from_design(
        layout_spec=inspection.get("layout_spec"),
        config=cfg,
        design_views=chosen_views,
        selectable_zones=inspection.get("selectable_zones"),
        empty_room=bool(req and req.empty_room),
    )
    entry["inspection"] = inspection
    entry["technical_scene"] = t_scene
    entry["tech_scene_built"] = True
    entry["tech_scene_view_indices"] = chosen_view_indices
    session["layout_3d"] = copy.deepcopy(t_scene)
    session["layout_3d_user_edited"] = False
    _set_job_progress(session, active=False, phase="Готово", done=2, total=2, percent=100)
    record_op(
        sid,
        "build_tech_scene",
        f"Техсцена собрана ({len(t_scene.get('items') or [])} объектов по ракурсам {chosen_view_indices})",
        details={"style": st_name, "views": chosen_view_indices, "empty": bool(req and req.empty_room)},
    )
    return {
        "active_variant_style": st_name,
        "tech_scene_built": True,
        "selected_view_indices": chosen_view_indices,
        "layout_3d": session["layout_3d"],
        "session": _serialize_session(session),
    }


@app.get("/api/layout-catalog")
def api_layout_catalog():
    """Возвращает каталог 3D-объектов мебели для интерактивного конструктора расстановки."""
    return {"items": FURNITURE_CATALOG}


@app.get("/api/sessions/{sid}/layout-3d")
def api_get_layout_3d(sid: str, reset: bool = Query(default=False)):
    """Возвращает 3D-расстановку мебели сессии (пользовательскую или из активного варианта)."""
    session = _require_session(sid)
    if not reset and session.get("layout_3d") is not None:
        return {"layout_3d": session["layout_3d"]}

    st_name = session.get("active_variant_style")
    if st_name and st_name in session["variants"]:
        entry = session["variants"][st_name]
        insp = entry.get("inspection") or {}
        layout_3d = build_technical_scene_from_design(
            layout_spec=insp.get("layout_spec"),
            config=session.get("config") or {},
            design_views=entry.get("views"),
            selectable_zones=insp.get("selectable_zones"),
        )
        entry["technical_scene"] = layout_3d
    else:
        layout_3d = build_initial_layout_3d(None, session.get("config") or {})
    session["layout_3d"] = copy.deepcopy(layout_3d)
    session["layout_3d_user_edited"] = False
    return {"layout_3d": session["layout_3d"]}


@app.post("/api/sessions/{sid}/layout-3d")
def api_save_layout_3d(sid: str, req: SaveLayoutRequest):
    """Сохраняет изменённую пользователем 3D-расстановку мебели в сессию."""
    session = _require_session(sid)
    session["layout_3d"] = req.layout_3d.model_dump()
    session["layout_3d_user_edited"] = True
    return {"saved": True, "layout_3d": session["layout_3d"]}


def _decode_data_url_pil(data_url: str | None, size: tuple[int, int]) -> Image.Image | None:
    """Декодирует base64 / data-URL в PIL.Image с ресайзом под целевое разрешение."""
    if not data_url:
        return None
    import base64

    try:
        raw_b64 = data_url.split(",", 1)[-1]
        img = Image.open(io.BytesIO(base64.b64decode(raw_b64))).convert("RGB")
        if img.size != size:
            img = img.resize(size, Image.Resampling.LANCZOS)
        return img
    except Exception:
        return None


def _decode_captured_control_triplet(
    preview_b64: str | None,
    depth_b64: str | None,
    normal_b64: str | None,
    width_px: int,
    height_px: int,
) -> tuple[Image.Image, Image.Image, Image.Image, Image.Image | None] | None:
    """Строит (preview, depth, merged_canny, normal) из захваченных Three.js data-URL карт."""
    depth_cap = _decode_data_url_pil(depth_b64, (width_px, height_px))
    if depth_cap is None:
        return None
    import cv2
    import numpy as np

    preview_cap = _decode_data_url_pil(preview_b64, (width_px, height_px)) or depth_cap
    normal_cap = _decode_data_url_pil(normal_b64, (width_px, height_px))

    depth_u8 = np.asarray(depth_cap.convert("L"), dtype=np.uint8)
    # Медианная очистка убирает 1px-всплески по стыкам стен/плинтусов перед построением Depth и Canny
    depth_clean = cv2.medianBlur(depth_u8, 3)
    depth_cap = Image.fromarray(cv2.cvtColor(depth_clean, cv2.COLOR_GRAY2RGB), mode="RGB")

    def _filter_small_edges(edge_mask: np.ndarray, min_area: int = 18) -> np.ndarray:
        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(edge_mask, connectivity=8)
        if num_l <= 1:
            return edge_mask
        out_m = np.zeros_like(edge_mask)
        keep = stats[:, cv2.CC_STAT_AREA] >= min_area
        keep[0] = False
        out_m[keep[labels]] = 255
        return out_m

    depth_blur = cv2.GaussianBlur(depth_clean, (3, 3), 0)
    edges = _filter_small_edges(cv2.Canny(depth_blur, 32, 88), min_area=18)
    if normal_cap is not None:
        norm_np = cv2.GaussianBlur(np.asarray(normal_cap.convert("RGB"), dtype=np.uint8), (3, 3), 0)
        edges_n = _filter_small_edges(cv2.Canny(norm_np, 55, 135), min_area=20)
        edges = cv2.bitwise_or(edges, edges_n)
    if preview_cap is not None and preview_cap is not depth_cap:
        prev_np = cv2.GaussianBlur(np.asarray(preview_cap.convert("RGB"), dtype=np.uint8), (5, 5), 0)
        edges_p = _filter_small_edges(cv2.Canny(prev_np, 95, 200), min_area=28)
        edges = cv2.bitwise_or(edges, edges_p)
    # Без cv2.dilate(2x2): тонкие 1px-линии не «впечатываются» пунктиром в рендер
    lines_img = Image.fromarray(cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB), mode="RGB")
    return preview_cap, depth_cap, lines_img, normal_cap


def _harmonize_circular_view_lighting(view_img: Image.Image, ref_img: Image.Image) -> Image.Image:
    """Мягко выравнивает цветовую температуру и экспозицию круговых ракурсов под базовый кадр 0 (без швов на стенах)."""
    try:
        import cv2
        import numpy as np

        src_rgb = np.array(view_img.convert("RGB"), dtype=np.uint8)
        ref_small = np.array(ref_img.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR), dtype=np.uint8)
        src_small = np.array(view_img.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR), dtype=np.uint8)
        src_lab = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        s_stats_lab = cv2.cvtColor(src_small, cv2.COLOR_RGB2LAB).astype(np.float32)
        r_stats_lab = cv2.cvtColor(ref_small, cv2.COLOR_RGB2LAB).astype(np.float32)

        blended = src_lab.copy()
        for ch_idx, alpha in ((0, 0.42), (1, 0.62), (2, 0.62)):
            s_mean, s_std = float(s_stats_lab[..., ch_idx].mean()), max(2.0, float(s_stats_lab[..., ch_idx].std()))
            r_mean, r_std = float(r_stats_lab[..., ch_idx].mean()), max(2.0, float(r_stats_lab[..., ch_idx].std()))
            scale = max(0.75, min(1.32, r_std / s_std))
            mapped = (src_lab[..., ch_idx] - s_mean) * scale + r_mean
            blended[..., ch_idx] = src_lab[..., ch_idx] * (1.0 - alpha) + mapped * alpha

        out_rgb = cv2.cvtColor(np.clip(blended, 0.0, 255.0).astype(np.uint8), cv2.COLOR_LAB2RGB)
        return Image.fromarray(out_rgb)
    except Exception:
        return view_img


def _wall_dir_vec(wall_name: str) -> tuple[float, float]:
    low = (wall_name or "").lower()
    if "север" in low or "сверх" in low:
        return (0.0, -1.0)
    if "юг" in low or "сниз" in low:
        return (0.0, 1.0)
    if "запад" in low or "слев" in low:
        return (-1.0, 0.0)
    if "восток" in low or "справ" in low:
        return (1.0, 0.0)
    return (0.0, -1.0)


def _trim_phrases_head(text: str, max_words: int = 44) -> str:
    """Оставляет начальные фразы-запятые в пределах max_words слов (запас под CLIP 77 токенов)."""
    chunks = [c.strip() for c in str(text or "").split(",") if c.strip()]
    kept: list[str] = []
    used = 0
    for ch in chunks:
        wc = len(ch.split())
        if used + wc <= max_words or not kept:
            kept.append(ch)
            used += wc
        else:
            break
    return ", ".join(kept)


_CORE_NEG_QUALITY = (
    "low quality, blurry, cartoon, sketch, 3d render, wireframe, dotted lines, overexposed"
)


def _trim_phrases_keep_tail(text: str, max_words: int = 66) -> str:
    """Усекает негативный промпт до max_words слов: ВСЕГДА сохраняет ядро качества и важные анти-теги с конца."""
    chunks = [c.strip() for c in str(text or "").split(",") if c.strip()]
    core_chunks = [c.strip() for c in _CORE_NEG_QUALITY.split(",") if c.strip()]
    core_low = {c.lower() for c in core_chunks}

    seen_low: set[str] = set()
    extras: list[str] = []
    for ch in chunks:
        low = ch.lower()
        if low in core_low or low in seen_low:
            continue
        seen_low.add(low)
        extras.append(ch)

    budget = max(8, max_words - sum(len(c.split()) for c in core_chunks))
    kept_rev: list[str] = []
    used = 0
    for ch in reversed(extras):
        wc = len(ch.split())
        if used + wc <= budget:
            kept_rev.append(ch)
            used += wc
    return ", ".join(core_chunks + list(reversed(kept_rev)))


def _build_view_contextual_prompts(
    base_prompt: str,
    base_neg: str,
    camera_pose: dict[str, Any] | None,
    layout_dict: dict[str, Any],
    is_followup_360: bool,
    user_wishes: str = "",
) -> tuple[str, str]:
    """
    Адаптирует prompt/negative под направление и frustum конкретной камеры:
      - если камера смотрит ОТ окна или окно не попадает во frustum — убирает шторы/окно из промпта и запрещает ложные окна;
      - если камера смотрит ОТ двери или дверь не попадает во frustum — убирает дверь из промпта и запрещает вторую дверь;
      - в 360°-дорисовке без явного запроса ковра запрещает выдумывать контрастный зигзаг-ковёр;
      - удерживает промпт в пределах лимита CLIP (77 токенов).
    """
    import math as _math

    pose = camera_pose or {}
    yaw_rad = _math.radians(float(pose.get("yaw_deg", 0.0)))
    fwd_x = _math.sin(yaw_rad)
    fwd_z = -_math.cos(yaw_rad)

    win_x, win_z = _wall_dir_vec(str(layout_dict.get("window_wall", "Сверху (Север)")))
    door_x, door_z = _wall_dir_vec(str(layout_dict.get("door_wall", "Снизу (Юг)")))
    win_dot = fwd_x * win_x + fwd_z * win_z
    door_dot = fwd_x * door_x + fwd_z * door_z

    win_vis_frustum = True
    door_vis_frustum = True
    has_frustum = all(k in pose for k in ("x_m", "y_m", "z_m"))
    if has_frustum:
        _vis_items, win_vis_frustum, door_vis_frustum = filter_visible_layout_items(
            layout_3d=layout_dict,
            camera_pose=pose,
            max_items=5,
        )

    v_prompt = str(base_prompt or "")
    v_neg = str(base_neg or "")

    if win_dot < -0.35 and (not has_frustum or not win_vis_frustum):
        v_prompt = re.sub(r",?\s*[^,]*(?:curtains?|drapes?|window|sheer\s+tulle)[^,]*", "", v_prompt, flags=re.I)
        v_prompt = re.sub(r"\s*,\s*,+", ", ", v_prompt).strip(" ,")
        v_neg = f"{v_neg}, curtains, window drapes, sheer curtains, extra window, false window"

    if door_dot < -0.35 and (not has_frustum or not door_vis_frustum):
        v_prompt = re.sub(r",?\s*[^,]*(?:wooden\s+interior\s+door|interior\s+door|\bdoor\s+in\s+frame\b|\bdoors?\b)[^,]*", "", v_prompt, flags=re.I)
        v_prompt = re.sub(r"\s*,\s*,+", ", ", v_prompt).strip(" ,")
        v_neg = f"{v_neg}, extra door, door on window wall, side door behind curtain"

    w_low = (user_wishes or "").lower()
    if is_followup_360 and ("ковер" not in w_low and "ковёр" not in w_low and "rug" not in w_low):
        v_prompt = re.sub(r",?\s*[^,]*(?:area\s+rug|\brug\b|carpet)[^,]*", "", v_prompt, flags=re.I)
        v_prompt = re.sub(r"\s*,\s*,+", ", ", v_prompt).strip(" ,")
        v_neg = f"{v_neg}, patterned rug, black and white rug, chevron rug, extra carpet"

    v_prompt = _trim_phrases_head(v_prompt, max_words=56)
    if "consistent room" in base_prompt.lower() and "consistent room" not in v_prompt.lower():
        v_prompt = f"{_trim_phrases_head(v_prompt, max_words=36)}, consistent room, same walls floor lighting"
    v_neg = _trim_phrases_keep_tail(v_neg, max_words=66)
    return v_prompt, v_neg


def _resolve_layout_control_maps_with_normal(
    req: RenderFromLayoutRequest,
    width_px: int,
    height_px: int,
) -> tuple[Image.Image, Image.Image, Image.Image, Image.Image | None]:
    """
    Использует реальный 3D-рендер из Three.js .glb-сцены (Depth + Edges + Normal), если передан фронтендом;
    иначе автоматически строит аналитические карты через backend.layout_renderer.
    """
    decoded = _decode_captured_control_triplet(
        req.capture_preview_b64,
        req.capture_depth_b64,
        req.capture_normal_b64,
        width_px=width_px,
        height_px=height_px,
    )
    if decoded is not None:
        return decoded

    prev_fb, depth_fb, lines_fb = render_layout_control_maps(
        layout_3d=req.layout_3d.model_dump(),
        camera_pose=req.camera_pose.model_dump(),
        width_px=width_px,
        height_px=height_px,
    )
    return prev_fb, depth_fb, lines_fb, None


def _resolve_layout_control_maps(
    req: RenderFromLayoutRequest,
    width_px: int,
    height_px: int,
) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Совместимая обёртка: возвращает (preview, depth, lines) из 3D-сцены или фолбэка."""
    p, d, l, _n = _resolve_layout_control_maps_with_normal(req, width_px=width_px, height_px=height_px)
    return p, d, l


@app.post("/api/sessions/{sid}/layout-preview-maps")
def api_preview_layout_maps(sid: str, req: RenderFromLayoutRequest):
    """Формирует карты глубины и контуров (ControlNet preview) для текущей 3D-расстановки и камеры."""
    _require_session(sid)
    preview_img, depth_img, lines_img = _resolve_layout_control_maps(req, width_px=576, height_px=384)
    return {
        "preview_url": _img_to_data_url(preview_img, max_side=576),
        "depth_url": _img_to_data_url(depth_img, max_side=576),
        "lines_url": _img_to_data_url(lines_img, max_side=576),
    }


@app.post("/api/sessions/{sid}/render-from-layout")
def api_render_from_layout(sid: str, req: RenderFromLayoutRequest):
    """
    Генерирует фотореалистичную визуализацию строго по 3D-расстановке мебели и положению камеры:
      1. Строит карты Depth и Edges по 3D-сцене конструктора (из .glb или raycast-фолбэка);
      2. Запускает ControlNet-генерацию для указанного стиля(ей);
      3. Сохраняет результат как новый активный ракурс для объёмной 3D-сцены и отчётов.
    """
    session = _require_session(sid)
    if not req.styles:
        raise HTTPException(status_code=400, detail="Выберите хотя бы один стиль")

    layout_dict = req.layout_3d.model_dump()
    pose_dict = req.camera_pose.model_dump()
    session["layout_3d"] = layout_dict

    cfg = session["config"]
    cfg.update({
        "room_type": req.room_type,
        "width_m": layout_dict["width_m"],
        "length_m": layout_dict["length_m"],
        "ceiling_h": layout_dict["height_m"],
        "window_wall": layout_dict["window_wall"],
        "door_wall": layout_dict["door_wall"],
        "budget_tier": req.budget_tier,
        "light_type": req.light_type,
        "wishes": req.wishes,
        "custom_prompt": req.custom_prompt,
        "seed": req.seed,
    })

    eng = normalize_engine_name(req.engine)
    is_batch_corners = bool(getattr(req, "batch_independent_views", False)) and bool(req.extra_views)
    is_circular = bool(req.extra_views) and not is_batch_corners
    is_xl_eng = eng in ("sdxl", "sdxl_turbo")
    if is_circular:
        target_w, target_h = (960, 640) if is_xl_eng else (768, 512)
    else:
        target_w, target_h = (1024, 688) if is_xl_eng else (768, 512)
    preview_img, depth_img, lines_img, normal_img = _resolve_layout_control_maps_with_normal(
        req,
        width_px=target_w,
        height_px=target_h,
    )
    world_depth_0 = decode_world_depth_16bit(req.capture_world_depth_b64, size=(target_w, target_h))

    area = round(float(layout_dict["width_m"]) * float(layout_dict["length_m"]), 2)
    room_shell_en = (session.get("plan") or {}).get("room_shell_en", "")
    session["regen_version"] = session.get("regen_version", 1) + 1

    preview_fname = "layout_preview_ref.png"
    preview_url = store.save_pil_image(sid, preview_fname, preview_img)
    depth_url = store.save_pil_image(sid, "layout_depth_ref.png", depth_img)
    lines_url = store.save_pil_image(sid, "layout_lines_ref.png", lines_img)

    furniture_en_override = describe_layout_furniture_en(
        layout_dict,
        topdown=bool(req.topdown_view),
        camera_pose=None if req.topdown_view else pose_dict,
        max_items=8,
    )
    out_urls: list[str] = []

    view_control_specs: list[dict[str, Any]] = [{
        "view_idx": 0,
        "angle_deg": float(pose_dict.get("yaw_deg", 0.0)),
        "fov_v_deg": float(pose_dict.get("fov_deg", 68.0)) if is_circular else None,
        "camera_pose": dict(pose_dict),
        "source_type": "circular_layout" if is_circular else "layout_single",
        "preview": preview_img,
        "depth": depth_img,
        "lines": lines_img,
        "normal": normal_img,
        "world_depth": world_depth_0,
    }]
    for ex_idx, ex in enumerate(req.extra_views or [], start=1):
        ex_pose_final = (
            ex.camera_pose.model_dump()
            if ex.camera_pose is not None
            else {**pose_dict, "yaw_deg": float(ex.angle_deg), "fov_deg": float(ex.fov_v_deg)}
        )
        dec = _decode_captured_control_triplet(
            ex.capture_preview_b64,
            ex.capture_depth_b64,
            ex.capture_normal_b64,
            width_px=target_w,
            height_px=target_h,
        )
        if dec is not None:
            ex_prev, ex_d, ex_l, ex_n = dec
        else:
            ex_pose = dict(ex_pose_final)
            ex_prev, ex_d, ex_l = render_layout_control_maps(
                layout_3d=layout_dict,
                camera_pose=ex_pose,
                width_px=target_w,
                height_px=target_h,
            )
            ex_n = None
        ex_wdepth = decode_world_depth_16bit(getattr(ex, "capture_world_depth_b64", None), size=(target_w, target_h))
        view_control_specs.append({
            "view_idx": ex_idx,
            "angle_deg": float(ex.angle_deg),
            "fov_v_deg": float(ex.fov_v_deg),
            "camera_pose": ex_pose_final,
            "source_type": "circular_layout",
            "preview": ex_prev,
            "depth": ex_d,
            "lines": ex_l,
            "normal": ex_n,
            "world_depth": ex_wdepth,
        })

    warm_layout_eng = bool(is_sd_engine_warm(eng))
    total_layout_jobs = max(1, len(req.styles) * len(view_control_specs))
    eta_l_min, eta_l_max = _estimate_generation_eta_sec(eng, len(view_control_specs), len(req.styles), warm_layout_eng, is_layout=True)
    done_layout_jobs = 0
    _set_job_progress(
        session,
        active=True,
        phase=f"Рендер по расстановке [{eng.upper()}]: старт...",
        done=0,
        total=total_layout_jobs,
        percent=5,
        eta_min_s=eta_l_min,
        eta_max_s=eta_l_max,
        warm_model=warm_layout_eng,
    )
    try:
        with _cancellable_job(sid) as cancel_check:
            for s_idx, st_name in enumerate(req.styles):
                if cancel_check():
                    raise GenerationCancelledError("Генерация по расстановке остановлена пользователем")
                prompt_en, negative_en = build_style_prompt(
                    style=st_name,
                    room_type=req.room_type,
                    area=area,
                    wishes=req.wishes,
                    mode="full_design",
                    room_shell_en=room_shell_en,
                    custom_prompt=req.custom_prompt,
                    furniture_override_en=furniture_en_override,
                )
                has_tv_item = any(
                    str(it.get("kind", "")) in ("tv_console", "tv_stand", "television", "tv")
                    for it in (layout_dict.get("items") or [])
                )
                has_mirror_item = any(
                    str(it.get("kind", "")) in ("mirror", "wardrobe_sliding")
                    for it in (layout_dict.get("items") or [])
                )
                has_curtains_item = any(str(it.get("kind", "")) == "curtains" for it in (layout_dict.get("items") or []))
                has_dresser_item = any(str(it.get("kind", "")) == "dresser" for it in (layout_dict.get("items") or []))
                extra_anti_neg_parts: list[str] = []
                if not has_tv_item:
                    extra_anti_neg_parts.append("wall-mounted television, black TV screen, flatscreen monitor on wall")
                if not has_mirror_item:
                    extra_anti_neg_parts.append("door replaced by mirror, reflective mirror door, wall mirror instead of door")
                if has_curtains_item:
                    extra_anti_neg_parts.append("wooden slats covering window, bamboo blinds, vertical wood panels instead of curtains, slatted wall")
                if has_dresser_item:
                    extra_anti_neg_parts.append("fabric dresser, upholstered chest of drawers, cloth covered dresser, puffy dresser")
                extra_anti_neg = ", ".join(extra_anti_neg_parts)
                if extra_anti_neg:
                    negative_en = f"{negative_en}, {extra_anti_neg}"
                optics_pos_en, optics_neg_en = _format_optics_prompt_en(getattr(req, "optics", None))
                if optics_pos_en:
                    prompt_en = f"{prompt_en}, {optics_pos_en}"
                if optics_neg_en:
                    negative_en = f"{negative_en}, {optics_neg_en}"
                if is_circular:
                    prompt_en = f"{_trim_phrases_head(prompt_en, max_words=36)}, consistent room, same walls floor lighting"
                style_seed = int(req.seed) + s_idx * 17
                views: list[dict[str, Any]] = []
                rendered_for_bake: list[dict[str, Any]] = []
                first_view_img = None
                use_design_tex = str(layout_dict.get("texture_mode", "design") or "design") != "technical"
                mat_lock_en = _build_room_material_lock_en(st_name, layout_dict)
                gallery_map = session.setdefault("layout_gallery", {})
                # Выбор именованного каталога (если передан catalog_id)
                cats_now, _act_cid = _sync_session_catalogs(session, preferred_catalog_id=getattr(req, "catalog_id", None))
                target_cat_style = st_name
                req_cid = getattr(req, "catalog_id", None)
                req_ref_id = getattr(req, "reference_shot_id", None)
                style_mismatch_warning = None
                if req_cid and req_cid in cats_now:
                    cat_style = cats_now[req_cid].get("style") or st_name
                    # Если явно передан catalog_id другого стиля без ручной фиксации эталона — не смешиваем IP-Adapter чужого стиля
                    if cat_style != st_name and not req_ref_id and not is_circular:
                        match_cid = next((cid for cid, c in cats_now.items() if (c.get("style") or "") == st_name), None)
                        if match_cid:
                            req_cid = match_cid
                            target_cat_style = st_name
                        else:
                            # Создаём/маршрутизируем в отдельный ключ стиля, чтобы эталон старого стиля не перекрасил новый
                            target_cat_style = st_name
                            req_cid = None
                    else:
                        target_cat_style = cat_style
                existing_gallery_shots = gallery_map.get(target_cat_style) or []
                ref_id = req_ref_id or (session.get("layout_gallery_ref") or {}).get(target_cat_style)
                active_ref_shot = next((s for s in existing_gallery_shots if str(s.get("id")) == str(ref_id)), None)
                if active_ref_shot is None and existing_gallery_shots:
                    active_ref_shot = existing_gallery_shots[0]
                if not is_circular and active_ref_shot is not None:
                    style_mismatch_warning = _detect_style_mismatch(active_ref_shot, st_name, prompt_en, req.custom_prompt)
                strict_cons = bool(getattr(req, "strict_consistency", True))
                gallery_ref_img = (
                    active_ref_shot.get("image")
                    if (strict_cons and not is_circular and active_ref_shot is not None)
                    else None
                )
                design_ref_img = (
                    gallery_ref_img
                    if gallery_ref_img is not None
                    else (_pick_richest_design_ref(session["variants"].get(st_name)) if (strict_cons and use_design_tex) else None)
                )
                ref_palette_lock = _extract_ref_palette_lock_en(gallery_ref_img) if strict_cons else ""
                cons_mode = str(getattr(req, "consistency_mode", "style") or "style").strip().lower()
                for vc in view_control_specs:
                    if cancel_check():
                        raise GenerationCancelledError("Генерация по расстановке остановлена пользователем")
                    _set_job_progress(
                        session,
                        active=True,
                        phase=f"Рендер [{eng.upper()}]: {st_name} • ракурс {done_layout_jobs + 1}/{total_layout_jobs}",
                        done=done_layout_jobs,
                        total=total_layout_jobs,
                        percent=6 + int(84.0 * (float(done_layout_jobs) / total_layout_jobs)),
                        eta_min_s=eta_l_min,
                        eta_max_s=eta_l_max,
                        warm_model=warm_layout_eng,
                    )
                    v_idx = int(vc["view_idx"])
                    v_seed = style_seed
                    vc_wdepth = vc.get("world_depth")
                    can_seq_inpaint = is_circular and bool(rendered_for_bake) and (vc_wdepth is not None)
                    vc_pose = vc.get("camera_pose")
                    vc_furn_en = describe_layout_furniture_en(
                        layout_dict,
                        topdown=bool(req.topdown_view),
                        camera_pose=None if req.topdown_view else vc_pose,
                        max_items=8,
                    )
                    vc_base_prompt, vc_base_neg = build_style_prompt(
                        style=st_name,
                        room_type=req.room_type,
                        area=area,
                        wishes=req.wishes,
                        mode="full_design",
                        room_shell_en=room_shell_en,
                        custom_prompt=req.custom_prompt,
                        furniture_override_en=vc_furn_en,
                    )
                    if extra_anti_neg:
                        vc_base_neg = f"{vc_base_neg}, {extra_anti_neg}"
                    if optics_pos_en:
                        vc_base_prompt = f"{vc_base_prompt}, {optics_pos_en}"
                    if optics_neg_en:
                        vc_base_neg = f"{vc_base_neg}, {optics_neg_en}"
                    if is_circular:
                        vc_base_prompt = f"{_trim_phrases_head(vc_base_prompt, max_words=32)}, consistent room, {mat_lock_en}"
                    else:
                        photo_anchors = "photorealistic interior photograph, raw photo, natural lighting"
                        lock_tail = f", {ref_palette_lock}" if ref_palette_lock else ""
                        opt_head = f", {optics_pos_en}" if optics_pos_en else ""
                        vc_base_prompt = f"{photo_anchors}{opt_head}, {_trim_phrases_head(vc_base_prompt, max_words=40)}, {mat_lock_en}{lock_tail}"
                    v_prompt, v_neg = _build_view_contextual_prompts(
                        base_prompt=vc_base_prompt,
                        base_neg=vc_base_neg,
                        camera_pose=vc_pose,
                        layout_dict=layout_dict,
                        is_followup_360=can_seq_inpaint,
                        user_wishes=req.wishes,
                    )
                    layout_exec_spec = resolve_model_execution_spec(
                        profile_id=req.model_profile_id,
                        custom_model_path=req.custom_model_path,
                        engine=eng,
                        sdxl_model=req.sdxl_model,
                    )
                    is_api_layout = layout_exec_spec.get("kind") == "api"
                    # Строгая 3D-привязка (Warp-Inpaint) для одиночных ракурсов из уже отрендеренной галереи комнаты
                    gallery_warp_sources = []
                    if (not is_api_layout) and (not is_circular) and cons_mode == "warp_3d" and (vc_wdepth is not None) and existing_gallery_shots:
                        ordered_shots = ([active_ref_shot] if active_ref_shot is not None else []) + [
                            s for s in reversed(existing_gallery_shots) if s is not active_ref_shot
                        ]
                        for sh in ordered_shots:
                            if sh.get("image") is not None and sh.get("world_depth") is not None and sh.get("camera_pose") is not None:
                                gallery_warp_sources.append({
                                    "image": sh["image"],
                                    "world_depth": sh["world_depth"],
                                    "camera_pose": sh["camera_pose"],
                                })
                            if len(gallery_warp_sources) >= 3:
                                break
                    did_gallery_warp = False
                    if (not is_api_layout) and can_seq_inpaint:
                        warped_rgb, unseen_mask, unseen_ratio = warp_views_to_target_camera(
                            source_views=rendered_for_bake,
                            target_pose=vc.get("camera_pose") or {},
                            target_world_depth=vc_wdepth,
                            target_preview=vc["preview"],
                        )
                        if unseen_ratio >= 0.025:
                            out_img, used_depth, used_lines = inpaint_consistent_layout_view(
                                warped_image=warped_rgb,
                                unseen_mask=unseen_mask,
                                prompt_en=v_prompt,
                                negative_en=v_neg,
                                soft_depth_map=vc["depth"],
                                arch_lines_map=vc["lines"],
                                normal_map=vc["normal"],
                                style_ref_image=first_view_img,
                                seed=v_seed,
                                geometry_flex=req.geometry_flex,
                                guidance_end=req.guidance_end,
                                steps=req.steps,
                                guidance_scale=req.guidance_scale,
                                engine=layout_exec_spec.get("engine") or eng,
                                sdxl_model=layout_exec_spec.get("sdxl_model") or req.sdxl_model,
                                custom_model_path=layout_exec_spec.get("custom_model_path"),
                                light_type=req.light_type,
                                ip_adapter_scale=0.52,
                                cancel_check=cancel_check,
                            )
                        else:
                            out_img, used_depth, used_lines = warped_rgb, vc["depth"], vc["lines"]
                    elif (not is_api_layout) and gallery_warp_sources:
                        warped_rgb, unseen_mask, unseen_ratio = warp_views_to_target_camera(
                            source_views=gallery_warp_sources,
                            target_pose=vc.get("camera_pose") or {},
                            target_world_depth=vc_wdepth,
                            target_preview=vc["preview"],
                        )
                        if 0.02 <= unseen_ratio <= 0.94:
                            out_img, used_depth, used_lines = inpaint_consistent_layout_view(
                                warped_image=warped_rgb,
                                unseen_mask=unseen_mask,
                                prompt_en=v_prompt,
                                negative_en=v_neg,
                                soft_depth_map=vc["depth"],
                                arch_lines_map=vc["lines"],
                                normal_map=vc["normal"],
                                style_ref_image=gallery_ref_img,
                                seed=v_seed,
                                geometry_flex=req.geometry_flex,
                                guidance_end=req.guidance_end,
                                steps=req.steps,
                                guidance_scale=req.guidance_scale,
                                engine=layout_exec_spec.get("engine") or eng,
                                sdxl_model=layout_exec_spec.get("sdxl_model") or req.sdxl_model,
                                custom_model_path=layout_exec_spec.get("custom_model_path"),
                                light_type=req.light_type,
                                ip_adapter_scale=0.56,
                                cancel_check=cancel_check,
                            )
                            did_gallery_warp = True
                    if is_api_layout or (not can_seq_inpaint and not did_gallery_warp):
                        if strict_cons and first_view_img is not None:
                            style_kw = {"style_ref_image": first_view_img, "ip_adapter_scale": 0.32 if not is_xl_eng else 0.50, "strict_style_lock": True}
                        elif strict_cons and design_ref_img is not None:
                            style_kw = {"style_ref_image": design_ref_img, "ip_adapter_scale": 0.28 if not is_xl_eng else 0.46, "strict_style_lock": True}
                        else:
                            style_kw = {}
                        if is_api_layout:
                            out_img = render_view_via_api(
                                source_image=vc["preview"],
                                prompt_en=v_prompt,
                                negative_en=v_neg,
                                api_cfg=layout_exec_spec["api_config"],
                                width=vc["preview"].size[0],
                                height=vc["preview"].size[1],
                                steps=req.steps,
                                guidance_scale=req.guidance_scale,
                                seed=v_seed,
                                depth_map=vc["depth"],
                                lines_map=vc["lines"],
                                cancel_check=cancel_check,
                            )
                            used_depth, used_lines = vc["depth"], vc["lines"]
                        else:
                            out_img, used_depth, used_lines = design_room_from_photo(
                                source_image=vc["preview"],
                                prompt_en=v_prompt,
                                negative_en=v_neg,
                                seed=v_seed,
                                geometry_flex=req.geometry_flex,
                                guidance_end=req.guidance_end,
                                steps=req.steps,
                                guidance_scale=req.guidance_scale,
                                soft_depth_map=vc["depth"],
                                arch_lines_map=vc["lines"],
                                normal_map=vc["normal"],
                                engine=layout_exec_spec.get("engine") or eng,
                                sdxl_model=layout_exec_spec.get("sdxl_model") or req.sdxl_model,
                                custom_model_path=layout_exec_spec.get("custom_model_path"),
                                light_type=req.light_type,
                                is_layout_render=True,
                                cancel_check=cancel_check,
                                **style_kw,
                            )
                    done_layout_jobs += 1
                    if first_view_img is None:
                        first_view_img = out_img
                    elif is_circular and not can_seq_inpaint:
                        out_img = _harmonize_circular_view_lighting(out_img, first_view_img)
                    if vc_wdepth is not None:
                        rendered_for_bake.append({
                            "image": out_img,
                            "world_depth": vc_wdepth,
                            "camera_pose": vc.get("camera_pose"),
                        })
                    out_fname = f"layout_gen_{s_idx}_view{v_idx}.png"
                    saved_url = store.save_pil_image(sid, out_fname, out_img)
                    if v_idx == 0:
                        out_urls.append(saved_url)
                    v_entry: dict[str, Any] = {
                        "view_idx": v_idx,
                        "angle_deg": vc["angle_deg"],
                        "source_type": vc["source_type"],
                        "is_layout_render": True,
                        "camera_pose": vc.get("camera_pose"),
                        "image": out_img,
                        "before": vc["preview"],
                        "depth": used_depth,
                        "arch_lines": used_lines,
                        "canny": None,
                        "seed": v_seed,
                        "elapsed": 0.0,
                        "filename": out_fname,
                        "before_filename": preview_fname,
                    }
                    if vc["fov_v_deg"] is not None:
                        v_entry["fov_v_deg"] = vc["fov_v_deg"]
                    views.append(v_entry)

                baked_planes_urls: dict[str, str] = {}
                if is_circular and len(rendered_for_bake) >= 2:
                    baked_imgs = bake_room_shell_uv_textures(
                        rendered_views=rendered_for_bake,
                        width_m=float(layout_dict["width_m"]),
                        length_m=float(layout_dict["length_m"]),
                        height_m=float(layout_dict.get("height_m", 2.7)),
                        tex_size=1024,
                    )
                    for plane_name, plane_pil in baked_imgs.items():
                        b_fname = f"baked_plane_{s_idx}_{plane_name}.jpg"
                        baked_planes_urls[plane_name] = store.save_pil_image(sid, b_fname, plane_pil)

                if cancel_check():
                    raise GenerationCancelledError("Генерация по расстановке остановлена пользователем")
                inspection = inspect_variant_renders(
                    views=views,
                    style=st_name,
                    room_type=req.room_type,
                    budget_tier=req.budget_tier,
                    width_m=float(layout_dict["width_m"]),
                    length_m=float(layout_dict["length_m"]),
                    window_wall=layout_dict["window_wall"],
                    door_wall=layout_dict["door_wall"],
                    panoramic_window_override=bool(layout_dict.get("panoramic_window", True)),
                    use_detector=False,
                    height_m=float(layout_dict.get("height_m", 2.7)),
                )

                layout_buckets = session.setdefault("layout_variants", {})
                layout_buckets[st_name] = {
                    "style": st_name,
                    "image": views[0]["image"],
                    "before": preview_img,
                    "prompt_en": prompt_en,
                    "negative_en": negative_en,
                    "elapsed": 0.0,
                    "views": views,
                    "inspection": inspection,
                    "layout_3d_rendered": True,
                    "baked_planes": baked_planes_urls,
                }
                if (not is_circular) and req.append_to_gallery and views:
                    g_list = session.setdefault("layout_gallery", {}).setdefault(target_cat_style, [])
                    views_to_add = views if is_batch_corners else [views[0]]
                    for b_idx, v_item in enumerate(views_to_add):
                        next_idx = (max((int(s.get("index", 0)) for s in g_list), default=0) + 1)
                        shot_fname = f"layout_shot_{s_idx}_{next_idx}.png"
                        shot_prev_fname = f"layout_shot_prev_{s_idx}_{next_idx}.png"
                        v_im = v_item["image"]
                        v_prev = v_item.get("before") or preview_img
                        raw_shot_url = store.save_pil_image(sid, shot_fname, v_im)
                        raw_prev_url = store.save_pil_image(sid, shot_prev_fname, v_prev)
                        lbl = f"Угол {b_idx + 1}" if is_batch_corners else f"Ракурс {next_idx}"
                        shot_prompt_en = v_item.get("prompt_en") or prompt_en
                        g_list.append({
                            "id": f"shot_{s_idx}_{next_idx}_{int(time.time() * 1000) % 100000}",
                            "index": next_idx,
                            "label": lbl,
                            "note": "",
                            "include_in_pdf": True,
                            "style": target_cat_style,
                            "gen_style": st_name,
                            "filename": shot_fname,
                            "preview_filename": shot_prev_fname,
                            "image": v_im,
                            "world_depth": world_depth_0 if b_idx == 0 else None,
                            "depth": v_item.get("depth"),
                            "lines": v_item.get("arch_lines"),
                            "normal": normal_img if b_idx == 0 else None,
                            "prompt_en": shot_prompt_en,
                            "negative_en": v_item.get("negative_en") or negative_en,
                            "custom_prompt": str(req.custom_prompt or ""),
                            "style_fingerprint": _build_style_fingerprint(st_name, shot_prompt_en, req.custom_prompt),
                            "image_url": raw_shot_url,
                            "preview_url": raw_prev_url,
                            "camera_pose": dict(v_item.get("camera_pose") or pose_dict),
                            "seed": style_seed,
                            "engine": req.engine,
                            "sdxl_model": req.sdxl_model,
                            "is_hires": False,
                            "ts": time.strftime("%H:%M:%S"),
                        })
                        if target_cat_style not in session.setdefault("layout_gallery_ref", {}):
                            session["layout_gallery_ref"][target_cat_style] = g_list[-1]["id"]
                    if len(g_list) > 30:
                        del g_list[:-30]
                    _sync_session_catalogs(session, preferred_catalog_id=req_cid)
    except GenerationCancelledError as exc:
        _set_job_progress(session, active=False, phase="Остановлено", done=0, total=total_layout_jobs, percent=0)
        raise HTTPException(status_code=499, detail=str(exc))
    except Exception:
        _set_job_progress(session, active=False, phase="Ошибка", done=0, total=total_layout_jobs, percent=0)
        raise

    _set_job_progress(session, active=False, phase="Готово", done=total_layout_jobs, total=total_layout_jobs, percent=100, warm_model=True)

    if not session.get("active_variant_style") or session["active_variant_style"] not in session["variants"]:
        session["active_variant_style"] = req.styles[0]
    session["active_3d_source"] = "layout"
    record_op(
        sid,
        "render_from_layout",
        f"3D-рендер по расстановке готов ({req.styles[0]}, ракурсов: {len(view_control_specs)})",
        details={"engine": req.engine, "texture_mode": layout_dict.get("texture_mode", "design")},
    )
    serialized = _serialize_session(session)
    return {
        "active_variant_style": session["active_variant_style"],
        "layout_style": req.styles[0],
        "active_3d_source": "layout",
        "regen_version": session["regen_version"],
        "preview_url": preview_url,
        "depth_url": depth_url,
        "lines_url": lines_url,
        "result_url": out_urls[0] if out_urls else "",
        "prompt_en": prompt_en if req.styles else "",
        "style_mismatch_warning": style_mismatch_warning if 'style_mismatch_warning' in locals() else None,
        "layout_gallery": serialized.get("layout_gallery", {}),
        "session": serialized,
    }


@app.delete("/api/sessions/{sid}/layout-gallery/{shot_id}")
def api_delete_layout_gallery_shot(sid: str, shot_id: str, style: str | None = Query(default=None)):
    """Удаляет один сохранённый ракурс из галереи комнаты."""
    session = _require_session(sid)
    gmap = session.get("layout_gallery") or {}
    refs = session.get("layout_gallery_ref") or {}
    removed = False
    target_styles = [style] if style and style in gmap else list(gmap.keys())
    for st_k in target_styles:
        before_n = len(gmap.get(st_k) or [])
        gmap[st_k] = [sh for sh in (gmap.get(st_k) or []) if str(sh.get("id")) != str(shot_id)]
        if len(gmap[st_k]) < before_n:
            removed = True
            if str(refs.get(st_k)) == str(shot_id):
                if gmap[st_k]:
                    refs[st_k] = gmap[st_k][0]["id"]
                else:
                    refs.pop(st_k, None)
    if not removed:
        raise HTTPException(status_code=404, detail="Ракурс в галерее не найден")
    return {"deleted": True, "layout_gallery": _serialize_session(session).get("layout_gallery", {})}


@app.post("/api/sessions/{sid}/layout-gallery/{shot_id}/set-reference")
def api_set_layout_gallery_reference(sid: str, shot_id: str, style: str | None = Query(default=None)):
    """Назначает выбранный ракурс галереи главным эталоном стиля для всех следующих ракурсов и 360°-сферы."""
    session = _require_session(sid)
    gmap = session.get("layout_gallery") or {}
    target_styles = [style] if style and style in gmap else list(gmap.keys())
    for st_k in target_styles:
        found = next((sh for sh in (gmap.get(st_k) or []) if str(sh.get("id")) == str(shot_id)), None)
        if found is not None:
            session.setdefault("layout_gallery_ref", {})[st_k] = found["id"]
            if st_k in (session.get("layout_variants") or {}) and found.get("image") is not None:
                session["layout_variants"][st_k]["image"] = found["image"]
            return {"status": "ok", "reference_id": found["id"], "style": st_k, "layout_gallery": _serialize_session(session).get("layout_gallery", {})}
    raise HTTPException(status_code=404, detail="Ракурс в галерее не найден")


@app.post("/api/sessions/{sid}/layout-gallery/{shot_id}/upscale")
def api_upscale_layout_gallery_shot(sid: str, shot_id: str, req: GalleryUpscaleRequest):
    """Выполняет быстрый тайловый ControlNet Hires-апскейл (1.5×) выбранного кадра галереи."""
    session = _require_session(sid)
    gmap = session.get("layout_gallery") or {}
    target_styles = [req.style] if req.style and req.style in gmap else list(gmap.keys())
    found = None
    found_style = None
    for st_k in target_styles:
        sh = next((s for s in (gmap.get(st_k) or []) if str(s.get("id")) == str(shot_id)), None)
        if sh is not None:
            found = sh
            found_style = st_k
            break
    if found is None or found.get("image") is None:
        raise HTTPException(status_code=404, detail="Ракурс в галерее не найден")

    t0 = time.time()
    eng = normalize_engine_name(req.engine)
    try:
        with _cancellable_job(sid) as cancel_check:
            up_img = upscale_render_hires_tiled(
                image=found["image"],
                prompt_en=str(found.get("prompt_en") or "photorealistic interior design, crisp architectural details"),
                negative_en=str(found.get("negative_en") or "blurry, lowres, artifacts, deformed furniture"),
                scale=float(req.scale),
                strength=0.28,
                steps=6 if eng == "sdxl_turbo" else 10,
                seed=int(found.get("seed") or 42),
                engine=eng,
                sdxl_model=req.sdxl_model,
                soft_depth_map=found.get("depth"),
                arch_lines_map=found.get("lines"),
                cancel_check=cancel_check,
            )
    except GenerationCancelledError as exc:
        raise HTTPException(status_code=499, detail=str(exc))

    session["regen_version"] = session.get("regen_version", 1) + 1
    ver = session["regen_version"]
    up_fname = f"layout_shot_hi_{found.get('index', 1)}.png"
    raw_up_url = store.save_pil_image(sid, up_fname, up_img)
    found["image"] = up_img
    found["image_url"] = raw_up_url
    found["filename"] = up_fname
    found["is_hires"] = True
    if found_style and str((session.get("layout_gallery_ref") or {}).get(found_style)) == str(shot_id):
        if found_style in (session.get("layout_variants") or {}):
            session["layout_variants"][found_style]["image"] = up_img
    elapsed = round(time.time() - t0, 2)
    record_op(sid, "upscale_gallery_shot", f"Hires {req.scale:.1f}× готов ({found.get('label')}, {up_img.size[0]}×{up_img.size[1]}, {elapsed}с)")
    return {
        "status": "ok",
        "shot_id": shot_id,
        "image_url": _append_version_param(raw_up_url, ver),
        "size": list(up_img.size),
        "elapsed": elapsed,
        "layout_gallery": _serialize_session(session).get("layout_gallery", {}),
    }


@app.delete("/api/sessions/{sid}/layout-gallery")
def api_clear_layout_gallery(sid: str, style: str | None = Query(default=None)):
    """Очищает галерею сохранённых ракурсов (для стиля или целиком)."""
    session = _require_session(sid)
    gmap = session.get("layout_gallery") or {}
    refs = session.get("layout_gallery_ref") or {}
    if style:
        gmap.pop(style, None)
        refs.pop(style, None)
    else:
        gmap.clear()
        refs.clear()
    session["layout_gallery"] = gmap
    session["layout_gallery_ref"] = refs
    return {"cleared": True, "layout_gallery": _serialize_session(session).get("layout_gallery", {})}


@app.patch("/api/sessions/{sid}/layout-gallery/{shot_id}")
def api_update_layout_gallery_shot(sid: str, shot_id: str, req: UpdateGalleryShotRequest):
    """Обновляет метаданные ракурса каталога (название, подпись, участие в PDF)."""
    session = _require_session(sid)
    gmap = session.get("layout_gallery") or {}
    target_styles = [req.style] if req.style and req.style in gmap else list(gmap.keys())
    for st_k in target_styles:
        found = next((sh for sh in (gmap.get(st_k) or []) if str(sh.get("id")) == str(shot_id)), None)
        if found is not None:
            if req.label is not None:
                found["label"] = str(req.label).strip() or found.get("label") or f"Ракурс {found.get('index', 1)}"
            if req.note is not None:
                found["note"] = str(req.note).strip()
            if req.include_in_pdf is not None:
                found["include_in_pdf"] = bool(req.include_in_pdf)
            return {
                "status": "ok",
                "shot_id": shot_id,
                "style": st_k,
                "layout_gallery": _serialize_session(session).get("layout_gallery", {}),
            }
    raise HTTPException(status_code=404, detail="Ракурс в каталоге не найден")


@app.post("/api/sessions/{sid}/catalogs")
def api_create_catalog(sid: str, req: CreateCatalogRequest):
    """Создаёт новый именованный каталог ракурсов внутри текущей сессии."""
    session = _require_session(sid)
    cats, _ = _sync_session_catalogs(session)
    existing_names = {c.get("name", "") for c in cats.values()}
    name = (req.name or "").strip() or infer_custom_catalog_name(
        style=req.style,
        custom_prompt=req.custom_prompt,
        wishes=req.wishes,
        existing_names=existing_names,
    )
    cid = f"cat_{int(time.time() * 1000) % 1000000}_{len(cats) + 1}"
    # Уникальный ключ в layout_gallery, чтобы разные каталоги не смешивали кадры
    base_style = (req.style or "").strip() or name
    style_key = base_style
    gmap = session.setdefault("layout_gallery", {})
    suffix = 2
    while style_key in gmap and any(c.get("style") == style_key for c in cats.values()):
        style_key = f"{base_style} ({suffix})"
        suffix += 1
    gmap.setdefault(style_key, [])
    cats[cid] = {
        "id": cid,
        "name": name[:80],
        "style": style_key,
        "reference_shot_id": None,
        "shot_ids": [],
    }
    session["active_catalog_id"] = cid
    serialized = _serialize_session(session)
    return {
        "status": "ok",
        "catalog": cats[cid],
        "active_catalog_id": cid,
        "catalogs": serialized.get("catalogs", []),
        "layout_gallery": serialized.get("layout_gallery", {}),
    }


@app.patch("/api/sessions/{sid}/catalogs/{catalog_id}")
def api_rename_catalog(sid: str, catalog_id: str, req: UpdateCatalogRequest):
    """Переименовывает существующий каталог ракурсов."""
    session = _require_session(sid)
    cats, _ = _sync_session_catalogs(session)
    cat = cats.get(catalog_id)
    if cat is None:
        raise HTTPException(status_code=404, detail="Каталог не найден")
    cat["name"] = str(req.name).strip()[:80]
    serialized = _serialize_session(session)
    return {"status": "ok", "catalog": cat, "catalogs": serialized.get("catalogs", [])}


@app.delete("/api/sessions/{sid}/catalogs/{catalog_id}")
def api_delete_catalog(sid: str, catalog_id: str):
    """Удаляет каталог и его ракурсы (сохраняя остальные каталоги сессии)."""
    session = _require_session(sid)
    cats, _ = _sync_session_catalogs(session)
    cat = cats.pop(catalog_id, None)
    if cat is None:
        raise HTTPException(status_code=404, detail="Каталог не найден")
    st_k = cat.get("style") or ""
    if st_k:
        (session.get("layout_gallery") or {}).pop(st_k, None)
        (session.get("layout_gallery_ref") or {}).pop(st_k, None)
    if session.get("active_catalog_id") == catalog_id:
        session["active_catalog_id"] = next(iter(cats.keys()), None)
    serialized = _serialize_session(session)
    return {
        "deleted": True,
        "active_catalog_id": serialized.get("active_catalog_id"),
        "catalogs": serialized.get("catalogs", []),
        "layout_gallery": serialized.get("layout_gallery", {}),
    }


@app.post("/api/sessions/{sid}/layout-gallery/upscale-all")
def api_upscale_catalog_all(sid: str, req: CatalogUpscaleAllRequest):
    """Последовательно выполняет Hires-апскейл всех неапскейленных кадров выбранного каталога."""
    session = _require_session(sid)
    cats, active_cid = _sync_session_catalogs(session, preferred_catalog_id=req.catalog_id)
    gmap = session.get("layout_gallery") or {}
    target_style = req.style
    if not target_style and req.catalog_id and req.catalog_id in cats:
        target_style = cats[req.catalog_id].get("style")
    if not target_style and active_cid and active_cid in cats:
        target_style = cats[active_cid].get("style")
    if not target_style or target_style not in gmap:
        target_style = next(iter(gmap.keys()), "")
    shots = list(gmap.get(target_style) or [])
    if not shots:
        raise HTTPException(status_code=404, detail="В каталоге нет ракурсов для апскейла")

    todo = [sh for sh in shots if req.force_all or not sh.get("is_hires")]
    if not todo:
        return {
            "status": "ok",
            "upscaled_count": 0,
            "skipped_count": len(shots),
            "layout_gallery": _serialize_session(session).get("layout_gallery", {}),
        }

    eng = normalize_engine_name(req.engine)
    total = len(todo)
    t0 = time.time()
    upscaled_n = 0
    _set_job_progress(session, active=True, phase=f"Апскейл каталога (0/{total})...", done=0, total=total, percent=4)
    try:
        with _cancellable_job(sid) as cancel_check:
            for idx, sh in enumerate(todo):
                if cancel_check():
                    raise GenerationCancelledError("Апскейл каталога остановлен пользователем")
                _set_job_progress(
                    session,
                    active=True,
                    phase=f"Апскейл каталога: {sh.get('label') or f'Ракурс {idx + 1}'} ({idx + 1}/{total})",
                    done=idx,
                    total=total,
                    percent=int(5 + 90.0 * idx / max(1, total)),
                )
                if sh.get("image") is None:
                    continue
                up_img = upscale_render_hires_tiled(
                    image=sh["image"],
                    prompt_en=str(sh.get("prompt_en") or "photorealistic interior design, crisp architectural details"),
                    negative_en=str(sh.get("negative_en") or "blurry, lowres, artifacts, deformed furniture"),
                    scale=float(req.scale),
                    strength=0.28,
                    steps=6 if eng == "sdxl_turbo" else 10,
                    seed=int(sh.get("seed") or 42),
                    engine=eng,
                    sdxl_model=req.sdxl_model,
                    soft_depth_map=sh.get("depth"),
                    arch_lines_map=sh.get("lines"),
                    cancel_check=cancel_check,
                )
                session["regen_version"] = session.get("regen_version", 1) + 1
                up_fname = f"layout_shot_hi_{sh.get('index', idx + 1)}_{int(time.time() * 1000) % 10000}.png"
                sh["image"] = up_img
                sh["image_url"] = store.save_pil_image(sid, up_fname, up_img)
                sh["filename"] = up_fname
                sh["is_hires"] = True
                upscaled_n += 1
                try:
                    import torch as _t_cache
                    if _t_cache.cuda.is_available():
                        _t_cache.cuda.empty_cache()
                except Exception:
                    pass
    except GenerationCancelledError as exc:
        _set_job_progress(session, active=False, phase="Остановлено", done=upscaled_n, total=total, percent=0)
        raise HTTPException(status_code=499, detail=str(exc))
    finally:
        _set_job_progress(session, active=False, phase="Готово", done=upscaled_n, total=total, percent=100)

    elapsed = round(time.time() - t0, 2)
    record_op(sid, "upscale_catalog_all", f"Апскейл каталога завершён: {upscaled_n}/{total} ({elapsed}с)")
    return {
        "status": "ok",
        "upscaled_count": upscaled_n,
        "skipped_count": max(0, len(shots) - total),
        "elapsed": elapsed,
        "layout_gallery": _serialize_session(session).get("layout_gallery", {}),
    }


@app.post("/api/sessions/{sid}/layout-gallery/reorder")
def api_reorder_layout_gallery(sid: str, req: ReorderGalleryRequest):
    """Изменяет порядок ракурсов в каталоге и PDF-альбоме."""
    session = _require_session(sid)
    gmap = session.get("layout_gallery") or {}
    st_k = req.style if (req.style and req.style in gmap) else (session.get("active_variant_style") or next(iter(gmap.keys()), ""))
    if not st_k or st_k not in gmap:
        raise HTTPException(status_code=404, detail="Каталог ракурсов пуст")
    current = gmap[st_k]
    by_id = {str(s.get("id")): s for s in current}
    reordered = []
    seen = set()
    for s_id in req.shot_ids:
        key = str(s_id)
        if key in by_id and key not in seen:
            reordered.append(by_id[key])
            seen.add(key)
    for s in current:
        key = str(s.get("id"))
        if key not in seen:
            reordered.append(s)
    gmap[st_k] = reordered
    return {"status": "ok", "style": st_k, "layout_gallery": _serialize_session(session).get("layout_gallery", {})}


def _collect_gallery_shots_for_style(
    session: dict[str, Any],
    style_name: str | None = None,
    shot_ids: list[str] | None = None,
    only_pdf_selected: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    gmap = session.get("layout_gallery") or {}
    refs = session.get("layout_gallery_ref") or {}
    st_k = style_name if (style_name and style_name in gmap) else (
        session.get("active_variant_style") if (session.get("active_variant_style") in gmap) else next(iter(gmap.keys()), "")
    )
    if not st_k or st_k not in gmap:
        return style_name or "", []
    all_shots = gmap.get(st_k) or []
    ref_id = refs.get(st_k) or (all_shots[0]["id"] if all_shots else None)

    def _enrich(sh: dict[str, Any]) -> dict[str, Any]:
        return {**sh, "is_reference": bool(sh.get("id") == ref_id)}

    if shot_ids is not None and len(shot_ids) > 0:
        by_id = {str(s.get("id")): s for s in all_shots}
        picked = [_enrich(by_id[str(sid)]) for sid in shot_ids if str(sid) in by_id and by_id[str(sid)].get("image") is not None]
        return st_k, picked
    if shot_ids is not None and len(shot_ids) == 0:
        return st_k, []
    if only_pdf_selected:
        return st_k, [_enrich(s) for s in all_shots if bool(s.get("include_in_pdf", True)) and s.get("image") is not None]
    return st_k, [_enrich(s) for s in all_shots if s.get("image") is not None]


def _get_floorplan_png_for_session(session: dict[str, Any], entry: dict[str, Any] | None = None) -> bytes | None:
    """Строит актуальный 2D-чертёж по живой техсцене layout_3d (или fallback по inspection)."""
    live_layout = session.get("layout_3d")
    cfg = session.get("config") or {}
    if isinstance(live_layout, dict) and live_layout.get("width_m") and live_layout.get("length_m"):
        try:
            spec = {
                "room_type": _resolve_effective_room_type(session),
                "width_m": float(live_layout.get("width_m", 3.0)),
                "length_m": float(live_layout.get("length_m", 4.0)),
                "height_m": float(live_layout.get("height_m", 2.7)),
                "window_wall": live_layout.get("window_wall", "Сверху (Север)"),
                "door_wall": live_layout.get("door_wall", "Снизу (Юг)"),
                "panoramic_window": bool(live_layout.get("panoramic_window", True)),
                "room_shape": str(live_layout.get("room_shape", "rect")),
                "room_polygon": live_layout.get("room_polygon"),
                "shape_params": live_layout.get("shape_params"),
                "style": session.get("active_variant_style") or "",
                "items": list(live_layout.get("items") or []),
            }
            est_rows = _resolve_effective_estimate_rows(
                session,
                entry=entry,
                budget_tier=str(cfg.get("budget_tier") or "Стандарт"),
                for_export=True,
            )
            tot_row = next((r for r in est_rows if r.get("is_total")), None)
            if tot_row:
                spec["total_str"] = tot_row.get("price", "")
            return generate_variant_floorplan(spec)
        except Exception:
            pass
    layout_spec = ((entry or {}).get("inspection") or {}).get("layout_spec")
    if layout_spec:
        try:
            return generate_variant_floorplan(layout_spec)
        except Exception:
            pass
    return None


@app.post("/api/sessions/{sid}/layout-gallery/collage")
def api_create_layout_collage(sid: str, req: CreateCollageRequest):
    """Собирает презентационный коллаж высокого разрешения из выбранных ракурсов каталога."""
    session = _require_session(sid)
    st_k, shots = _collect_gallery_shots_for_style(
        session,
        style_name=req.style,
        shot_ids=req.shot_ids if req.shot_ids else None,
        only_pdf_selected=not bool(req.shot_ids),
    )
    if not shots:
        raise HTTPException(status_code=400, detail="Нет выбранных ракурсов в каталоге для сборки коллажа")

    cfg = session.get("config") or {}
    w_m = float(cfg.get("width_m", 3.0) or 3.0)
    l_m = float(cfg.get("length_m", 4.0) or 4.0)
    room_type = cfg.get("room_type", "Гостиная")
    st_disp = st_k or session.get("active_variant_style") or ""
    plan = session.get("plan") or _build_fallback_plan(
        room_type, w_m, l_m, st_disp, cfg.get("budget_tier", ""), cfg.get("light_type", ""), cfg.get("wishes", ""), session.get("cv_summary")
    )
    _, entry, _ = _resolve_3d_entry(session, style_name=st_disp, scene_source="auto")
    fp_png = _get_floorplan_png_for_session(session, entry) if req.include_floorplan else None
    palette = (plan.get("colors") or [])[:4] if req.include_palette else None

    subtitle = f"{room_type} • {w_m:.2f} × {l_m:.2f} м ({round(w_m * l_m, 2)} м²) • {st_disp}".strip(" •")
    collage_img = build_layout_collage(
        shots=shots,
        template=req.template,
        theme=req.theme,
        title=req.title.strip() or ("ДИЗАЙН-ПРОЕКТ ИНТЕРЬЕРА" if req.template == "presentation" else ""),
        subtitle=subtitle if (req.title.strip() or req.template == "presentation") else "",
        floorplan_png=fp_png,
        palette_colors=palette,
        show_labels=req.show_labels,
    )

    session["regen_version"] = session.get("regen_version", 1) + 1
    ver = session["regen_version"]
    col_id = f"col_{int(time.time() * 1000) % 1000000}_{len(session.get('layout_collages') or []) + 1}"
    col_fname = f"layout_collage_{col_id}.png"
    raw_url = store.save_pil_image(sid, col_fname, collage_img)

    col_item = {
        "id": col_id,
        "label": req.title.strip() or f"Коллаж ({len(shots)} ракурс.)",
        "template": req.template,
        "theme": req.theme,
        "filename": col_fname,
        "image": collage_img,
        "image_url": raw_url,
        "shot_ids": [str(s.get("id")) for s in shots],
        "ts": time.strftime("%H:%M:%S"),
        "size": list(collage_img.size),
    }
    collages = session.setdefault("layout_collages", [])
    collages.append(col_item)
    if len(collages) > 12:
        del collages[:-12]

    record_op(sid, "create_collage", f"Собран коллаж ({req.template}, {len(shots)} ракурс., {collage_img.size[0]}×{collage_img.size[1]})")
    serialized = _serialize_session(session)
    return {
        "status": "ok",
        "collage": {
            "id": col_id,
            "label": col_item["label"],
            "template": req.template,
            "image_url": _append_version_param(raw_url, ver),
            "size": list(collage_img.size),
        },
        "layout_collages": serialized.get("layout_collages", []),
        "session": serialized,
    }


@app.delete("/api/sessions/{sid}/layout-gallery/collage/{collage_id}")
def api_delete_layout_collage(sid: str, collage_id: str):
    """Удаляет сохранённый коллаж из сессии."""
    session = _require_session(sid)
    cols = session.get("layout_collages") or []
    before = len(cols)
    session["layout_collages"] = [c for c in cols if str(c.get("id")) != str(collage_id)]
    if len(session["layout_collages"]) == before:
        raise HTTPException(status_code=404, detail="Коллаж не найден")
    return {"deleted": True, "layout_collages": _serialize_session(session).get("layout_collages", [])}


@app.get("/api/projects")
def api_list_saved_projects():
    """Возвращает список проектов, сохранённых пользователем на диск."""
    return {"projects": store.list_saved_projects()}


@app.post("/api/sessions/{sid}/save-project")
def api_save_project_to_disk(sid: str, req: SaveProjectDiskRequest | None = None):
    """Явно сохраняет текущий проект (включая актуальные pdf_options) на диск."""
    session = _require_session(sid)
    title = req.title if req is not None else ""
    if req is not None and isinstance(req.pdf_options, dict):
        session["pdf_options"] = _normalize_pdf_options_dict(req.pdf_options)
    try:
        summary = store.save_project_to_disk(sid, title=title)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Не удалось сохранить проект на диск: {exc}") from exc
    record_op(sid, "save_project", f"Проект сохранён на диск: {summary['title']} ({summary['project_id']})")
    return {"status": "ok", "project": summary, "projects": store.list_saved_projects()}


@app.put("/api/sessions/{sid}/pdf-options")
def api_update_pdf_options(sid: str, req: UpdatePdfOptionsRequest):
    """Сохраняет настройки оформления и разделов PDF в сессии без запуска экспорта."""
    session = _require_session(sid)
    session["pdf_options"] = _normalize_pdf_options_dict(req.model_dump())
    return {"status": "ok", "pdf_options": session["pdf_options"]}


@app.post("/api/projects/{project_id}/load")
def api_load_project_from_disk(project_id: str):
    """Загружает ранее сохранённый проект с диска в новую активную сессию."""
    session = store.load_project_from_disk(project_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Сохранённый проект не найден")
    record_op(session["session_id"], "load_project", f"Проект загружен с диска: {session.get('saved_project_title')}")
    return _serialize_session(session)


@app.delete("/api/projects/{project_id}")
def api_delete_saved_project(project_id: str):
    """Удаляет сохранённый проект с диска."""
    ok = store.delete_saved_project(project_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Сохранённый проект не найден")
    return {"deleted": True, "projects": store.list_saved_projects()}


def _append_version_param(url: str | None, ver: int) -> str:
    if not url:
        return ""
    base = str(url).split("?", 1)[0]
    return f"{base}?v={ver}"


def _decode_data_url_rgb(data_url: str | None, face_size: int = 512) -> Image.Image | None:
    if not data_url:
        return None
    try:
        raw_b64 = str(data_url).split(",", 1)[-1]
        im = Image.open(io.BytesIO(base64.b64decode(raw_b64))).convert("RGB")
        if im.size != (face_size, face_size):
            im = im.resize((face_size, face_size), Image.Resampling.BILINEAR)
        return im
    except Exception as exc:
        print(f"[Pano360] decode face failed: {exc}")
        return None


@app.post("/api/sessions/{sid}/render-360-panorama")
def api_render_360_panorama(sid: str, req: Render360PanoramaRequest):
    """
    Генерирует бесшовную 360° equirectangular-панораму комнаты (2:1)
    из 6 граней кубмапа (реальный WebGL .glb или аналитический fallback) с circular padding,
    привязкой к эталонному 1-ракурсному рендеру и Hires-проходом.
    """
    session = _require_session(sid)
    if not req.styles:
        raise HTTPException(status_code=400, detail="Выберите хотя бы один стиль")

    t_start = time.time()
    eng = normalize_engine_name(req.engine)
    layout_dict = req.layout_3d.model_dump()
    if session.get("layout_3d") and session["layout_3d"].get("room_textures") and not layout_dict.get("room_textures"):
        layout_dict["room_textures"] = session["layout_3d"]["room_textures"]
    session["layout_3d"] = layout_dict

    face_keys = ("px", "nx", "py", "ny", "pz", "nz")
    face_size = 512
    preview_faces: dict[str, Image.Image] = {}
    depth_faces: dict[str, Any] = {}
    if req.cubemap_preview_b64 and req.cubemap_world_depth_b64:
        for fk in face_keys:
            im_p = _decode_data_url_rgb(req.cubemap_preview_b64.get(fk), face_size=face_size)
            arr_d = decode_world_depth_16bit(req.cubemap_world_depth_b64.get(fk), size=(face_size, face_size))
            if im_p is not None and arr_d is not None:
                preview_faces[fk] = im_p
                depth_faces[fk] = arr_d

    if len(preview_faces) == 6 and len(depth_faces) == 6:
        cubemap_source = "webgl_glb"
    else:
        cubemap_source = "analytic_fallback"
        eye_pos = (
            float(req.camera_pose.x_m),
            float(req.camera_pose.y_m),
            float(req.camera_pose.z_m),
        )
        preview_faces, depth_faces = render_analytic_cubemap_from_layout(
            layout_dict,
            eye_pos=eye_pos,
            face_size=face_size,
        )

    out_w, out_h = (1536, 768)
    eq_preview, eq_depth, eq_edges = build_equirectangular_control_maps(
        preview_faces=preview_faces,
        world_depth_faces=depth_faces,
        out_w=out_w,
        out_h=out_h,
    )

    st_name = req.styles[0]
    area = round(float(layout_dict["width_m"]) * float(layout_dict["length_m"]), 2)
    room_shell_en = (session.get("plan") or {}).get("room_shell_en", "")
    furn_en = describe_layout_furniture_en(layout_dict, topdown=False, camera_pose=None, max_items=6)
    prompt_en, negative_en = build_style_prompt(
        style=st_name,
        room_type=req.room_type,
        area=area,
        wishes=req.wishes,
        mode="full_design",
        room_shell_en=room_shell_en,
        custom_prompt=req.custom_prompt,
        furniture_override_en=furn_en,
    )
    has_tv_item = any(
        str(it.get("kind", "")) in ("tv_console", "tv_stand", "television", "tv")
        for it in (layout_dict.get("items") or [])
    )
    if not has_tv_item:
        negative_en = f"{negative_en}, wall-mounted television, black TV screen, flatscreen monitor on wall"

    session["regen_version"] = session.get("regen_version", 1) + 1
    _set_job_progress(
        session,
        active=True,
        phase=f"360° Фотореал-панорама [{eng.upper()}]: генерация сферы...",
        done=0,
        total=1,
        percent=18,
        eta_min_s=22 if eng == "sd15" else 80,
        eta_max_s=55 if eng == "sd15" else 160,
        warm_model=bool(is_sd_engine_warm(eng)),
    )
    try:
        with _cancellable_job(sid) as cancel_check:
            # Привязываем стиль и материалы сферы к ⭐ эталонному кадру галереи -> последнему 1-ракурсному рендеру
            g_shots = (session.get("layout_gallery") or {}).get(st_name) or []
            g_ref_id = (session.get("layout_gallery_ref") or {}).get(st_name)
            g_ref_shot = next((s for s in g_shots if str(s.get("id")) == str(g_ref_id)), None)
            if g_ref_shot is None and g_shots:
                g_ref_shot = g_shots[0]
            layout_ref_img = (g_ref_shot.get("image") if g_ref_shot else None) or (session.get("layout_variants", {}).get(st_name) or {}).get("image")
            design_ref_img = layout_ref_img or (session.get("variants", {}).get(st_name) or {}).get("image")
            ref_source = "layout_render" if layout_ref_img is not None else ("design_photo" if design_ref_img is not None else "none")
            mat_lock_en = _build_room_material_lock_en(st_name, layout_dict)
            pano_img, used_depth, _used_edges = generate_equirectangular_360_panorama(
                eq_preview=eq_preview,
                eq_depth=eq_depth,
                eq_edges=eq_edges,
                prompt_en=f"{prompt_en}, {mat_lock_en}",
                negative_en=negative_en,
                seed=int(req.seed),
                steps=int(req.steps),
                guidance_scale=float(req.guidance_scale),
                engine=eng,
                sdxl_model=req.sdxl_model,
                light_type=req.light_type,
                style_ref_image=design_ref_img,
                ip_adapter_scale=0.52,
                cancel_check=cancel_check,
            )
    except GenerationCancelledError as exc:
        _set_job_progress(session, active=False, phase="Остановлено", done=0, total=1, percent=0)
        raise HTTPException(status_code=499, detail=str(exc))
    except Exception:
        _set_job_progress(session, active=False, phase="Ошибка", done=0, total=1, percent=0)
        raise

    ver = session["regen_version"]
    raw_pano_url = store.save_pil_image(sid, "pano_360_0.png", pano_img)
    raw_depth_url = store.save_pil_image(sid, "pano_360_depth.png", used_depth)
    raw_prev_url = store.save_pil_image(sid, "pano_360_preview.png", eq_preview)
    pano_url = _append_version_param(raw_pano_url, ver)
    depth_url = _append_version_param(raw_depth_url, ver)
    prev_url = _append_version_param(raw_prev_url, ver)

    session["panorama_360_url"] = raw_pano_url
    session["panorama_360_image"] = pano_img
    session["panorama_360_depth"] = used_depth
    session["panorama_360_edges"] = _used_edges if _used_edges is not None else eq_edges
    session["panorama_360_prompt_en"] = f"{prompt_en}, {mat_lock_en}"
    session["panorama_360_negative_en"] = negative_en
    session["panorama_360_style"] = st_name
    l_buckets = session.setdefault("layout_variants", {})
    if st_name in l_buckets:
        l_buckets[st_name]["panorama_360_url"] = raw_pano_url
    else:
        l_buckets[st_name] = {
            "style": st_name,
            "image": pano_img,
            "before": eq_preview,
            "prompt_en": prompt_en,
            "negative_en": negative_en,
            "elapsed": round(time.time() - t_start, 2),
            "views": [{
                "view_idx": 0,
                "angle_deg": 0.0,
                "source_type": "panorama_360",
                "is_layout_render": True,
                "image": pano_img,
                "before": eq_preview,
                "depth": used_depth,
                "arch_lines": eq_edges,
                "seed": int(req.seed),
                "filename": "pano_360_0.png",
                "before_filename": "pano_360_preview.png",
            }],
            "inspection": {
                "layout_spec": {
                    "width_m": float(layout_dict["width_m"]),
                    "length_m": float(layout_dict["length_m"]),
                    "height_m": float(layout_dict.get("height_m", 2.7)),
                    "window_wall": layout_dict.get("window_wall", "Сверху (Север)"),
                    "door_wall": layout_dict.get("door_wall", "Снизу (Юг)"),
                    "panoramic": bool(layout_dict.get("panoramic_window", True)),
                    "items": list(layout_dict.get("items") or []),
                },
                "detected_items": [],
                "exterior_zones": [],
                "selectable_zones": [],
                "estimate_rows": [],
            },
            "layout_3d_rendered": True,
            "panorama_360_url": raw_pano_url,
        }
    if not session.get("active_variant_style"):
        session["active_variant_style"] = st_name
    session["active_3d_source"] = "layout"
    elapsed = round(time.time() - t_start, 2)
    final_size = list(pano_img.size)
    _set_job_progress(session, active=False, phase="Готово", done=1, total=1, percent=100, warm_model=True)
    record_op(
        sid,
        "render_360_panorama",
        f"Бесшовная 360°-панорама готова ({st_name}, {final_size[0]}×{final_size[1]}, src={cubemap_source}, ref={ref_source}, {elapsed}с)",
        details={"engine": eng, "size": final_size, "cubemap_source": cubemap_source, "ref_source": ref_source},
    )
    return {
        "status": "ok",
        "panorama_360_url": pano_url,
        "depth_url": depth_url,
        "preview_url": prev_url,
        "style": st_name,
        "engine": eng,
        "cubemap_source": cubemap_source,
        "ref_source": ref_source,
        "size": final_size,
        "elapsed": elapsed,
        "session": _serialize_session(session),
    }


@app.post("/api/sessions/{sid}/upscale-3d-scene")
def api_upscale_3d_scene(sid: str, req: Upscale3DSceneRequest):
    """Выполняет бесшовный тайловый Hires-апскейл готовой 360°-панорамы или 3D-сцены (устраняет мыло и лесенки)."""
    session = _require_session(sid)
    t0 = time.time()
    eng = normalize_engine_name(req.engine)
    eff_mode = str(req.mode or "auto").strip().lower()
    has_pano = session.get("panorama_360_image") is not None

    if eff_mode == "panorama360" or (eff_mode == "auto" and has_pano):
        pano_img = session.get("panorama_360_image")
        if pano_img is None:
            raise HTTPException(status_code=404, detail="360°-панорама ещё не сгенерирована")
        tw, th = (2560, 1280) if float(req.scale) >= 1.5 else (2048, 1024)
        _set_job_progress(
            session,
            active=True,
            phase=f"Апскейл 360°-сферы [{eng.upper()}] до {tw}×{th}...",
            done=0,
            total=1,
            percent=20,
            eta_min_s=18 if eng == "sd15" else 60,
            eta_max_s=45 if eng == "sd15" else 130,
            warm_model=bool(is_sd_engine_warm(eng)),
        )
        try:
            with _cancellable_job(sid) as cancel_check:
                up_pano = upscale_panorama_360_tiled(
                    pano_image=pano_img,
                    prompt_en=str(session.get("panorama_360_prompt_en") or "photorealistic interior design, smooth plaster walls, clean sharp architectural edges"),
                    negative_en=str(session.get("panorama_360_negative_en") or "blurry, jagged edges, aliasing, pixelated, visible seam"),
                    target_w=tw,
                    target_h=th,
                    strength=0.24,
                    steps=6 if eng == "sdxl_turbo" else (10 if eng == "sdxl" else 8),
                    seed=int((session.get("config") or {}).get("seed", 42)),
                    engine=eng,
                    sdxl_model=req.sdxl_model,
                    eq_depth=session.get("panorama_360_depth"),
                    eq_edges=session.get("panorama_360_edges"),
                    light_type=str((session.get("config") or {}).get("light_type", "")),
                    cancel_check=cancel_check,
                )
        except GenerationCancelledError as exc:
            _set_job_progress(session, active=False, phase="Остановлено", done=0, total=1, percent=0)
            raise HTTPException(status_code=499, detail=str(exc))
        except Exception:
            _set_job_progress(session, active=False, phase="Ошибка", done=0, total=1, percent=0)
            raise

        session["regen_version"] = session.get("regen_version", 1) + 1
        ver = session["regen_version"]
        raw_url = store.save_pil_image(sid, "panorama_360_hi.png", up_pano)
        session["panorama_360_image"] = up_pano
        session["panorama_360_url"] = raw_url
        st_k = req.style or session.get("panorama_360_style") or session.get("active_variant_style")
        if st_k and st_k in (session.get("layout_variants") or {}):
            session["layout_variants"][st_k]["panorama_360_url"] = raw_url
        elapsed = round(time.time() - t0, 2)
        _set_job_progress(session, active=False, phase="Готово", done=1, total=1, percent=100, warm_model=True)
        record_op(sid, "upscale_3d_scene", f"Апскейл 360°-панорамы готов ({up_pano.size[0]}×{up_pano.size[1]}, {elapsed}с)", details={"engine": eng, "mode": "panorama360"})
        return {
            "status": "ok",
            "mode": "panorama360",
            "panorama_360_url": _append_version_param(raw_url, ver),
            "size": list(up_pano.size),
            "elapsed": elapsed,
            "session": _serialize_session(session),
        }

    # volumetric: ищем активный вариант расстановки (или дизайна)
    src_bucket = session.get("layout_variants") or {}
    st_k = req.style or session.get("active_variant_style")
    var = src_bucket.get(st_k) if st_k else None
    if var is None and src_bucket:
        st_k = next(iter(src_bucket.keys()))
        var = src_bucket[st_k]
    if var is None:
        src_bucket = session.get("variants") or {}
        st_k = req.style or session.get("active_variant_style")
        var = src_bucket.get(st_k) if st_k else None
        if var is None and src_bucket:
            st_k = next(iter(src_bucket.keys()))
            var = src_bucket[st_k]
    if var is None or var.get("image") is None:
        raise HTTPException(status_code=404, detail="Нет готового 3D-рендера для апскейла")

    views_list = list(var.get("views") or [])
    if not views_list:
        views_list = [{"view_idx": 0, "image": var["image"], "filename": f"hi_{st_k}_0.png"}]
    target_views = views_list[:6]
    total_v = len(target_views)
    _set_job_progress(
        session,
        active=True,
        phase=f"Апскейл 3D-сцены [{eng.upper()}]: 0/{total_v} ракурсов...",
        done=0,
        total=total_v,
        percent=12,
        eta_min_s=total_v * (10 if eng == "sd15" else 22),
        eta_max_s=total_v * (22 if eng == "sd15" else 48),
        warm_model=bool(is_sd_engine_warm(eng)),
    )
    first_up_url = ""
    first_up_img = None
    try:
        with _cancellable_job(sid) as cancel_check:
            for i, v in enumerate(target_views):
                if v.get("image") is None:
                    continue
                _set_job_progress(
                    session,
                    active=True,
                    phase=f"Апскейл 3D-сцены [{eng.upper()}]: ракурс {i + 1}/{total_v}",
                    done=i,
                    total=total_v,
                    percent=12 + int(80.0 * (float(i) / max(1, total_v))),
                    warm_model=bool(is_sd_engine_warm(eng)),
                )
                up_im = upscale_render_hires_tiled(
                    image=v["image"],
                    prompt_en=str(var.get("prompt_en") or "photorealistic interior design, crisp architectural details"),
                    negative_en=str(var.get("negative_en") or "blurry, lowres, jagged edges, artifacts, deformed furniture"),
                    scale=float(req.scale),
                    strength=0.24,
                    steps=6 if eng == "sdxl_turbo" else 10,
                    seed=int(v.get("seed") or 42),
                    engine=eng,
                    sdxl_model=req.sdxl_model,
                    soft_depth_map=v.get("depth"),
                    arch_lines_map=v.get("arch_lines"),
                    light_type=str((session.get("config") or {}).get("light_type", "")),
                    cancel_check=cancel_check,
                )
                fname = f"vol_hi_{i}.png"
                raw_u = store.save_pil_image(sid, fname, up_im)
                v["image"] = up_im
                v["filename"] = fname
                if first_up_img is None:
                    first_up_img = up_im
                    first_up_url = raw_u
    except GenerationCancelledError as exc:
        _set_job_progress(session, active=False, phase="Остановлено", done=0, total=total_v, percent=0)
        raise HTTPException(status_code=499, detail=str(exc))
    except Exception:
        _set_job_progress(session, active=False, phase="Ошибка", done=0, total=total_v, percent=0)
        raise

    session["regen_version"] = session.get("regen_version", 1) + 1
    ver = session["regen_version"]
    if first_up_img is not None:
        var["image"] = first_up_img
    elapsed = round(time.time() - t0, 2)
    _set_job_progress(session, active=False, phase="Готово", done=total_v, total=total_v, percent=100, warm_model=True)
    sz = list(first_up_img.size) if first_up_img is not None else [0, 0]
    record_op(sid, "upscale_3d_scene", f"Апскейл 3D-сцены готов ({total_v} ракурс(ов), {sz[0]}×{sz[1]}, {elapsed}с)", details={"engine": eng, "mode": "volumetric"})
    return {
        "status": "ok",
        "mode": "volumetric",
        "image_url": _append_version_param(first_up_url, ver) if first_up_url else "",
        "size": sz,
        "views_upscaled": total_v,
        "elapsed": elapsed,
        "session": _serialize_session(session),
    }


@app.get("/api/sessions/{sid}/3d-payload")
def api_get_3d_payload(
    sid: str,
    view_idx: int = Query(default=0, ge=0),
    allow_depth_model: bool = Query(default=True),
    use_triposr: bool = Query(default=False),
    scene_source: str = Query(default="auto"),
):
    """Возвращает полный объёмный 3D payload (Depth Unprojection) для выбранного источника ('photo' или 'layout')."""
    session = _require_session(sid)
    st_name, entry, resolved_src = _resolve_3d_entry(session, scene_source=scene_source)
    if entry is None or not st_name:
        if scene_source == "layout":
            raise HTTPException(status_code=404, detail="Сначала выполните визуализацию по 3D-расстановке в конструкторе")
        if scene_source == "photo":
            raise HTTPException(status_code=404, detail="Сначала сгенерируйте дизайн по фото/видео на вкладке 1")
        raise HTTPException(status_code=404, detail="Сначала сгенерируйте хотя бы один вариант дизайна")

    insp = entry.get("inspection") or {}
    layout_spec = insp.get("layout_spec")
    if not layout_spec:
        raise HTTPException(status_code=500, detail="В инспекции варианта отсутствует layout_spec")

    use_auto_dims = bool((session.get("config") or {}).get("auto_dims", False))
    is_layout_r = bool(resolved_src == "layout" or entry.get("layout_3d_rendered", False))
    try:
        with _cancellable_job(sid) as cancel_check:
            if cancel_check():
                raise GenerationCancelledError("Построение 3D-сцены остановлено пользователем")
            if is_layout_r:
                payload = build_volumetric_3d_payload(
                    layout_spec=layout_spec,
                    views=entry.get("views", []),
                    selectable_zones=insp.get("selectable_zones", []),
                    active_view_idx=view_idx,
                    allow_depth_model=allow_depth_model,
                    is_layout_render=True,
                    use_triposr=bool(use_triposr),
                    source_images=entry.get("source_views"),
                    auto_dims=use_auto_dims,
                )
                baked_planes = entry.get("baked_planes") or {}
                if baked_planes:
                    payload.setdefault("room_textures", {})["baked_planes"] = dict(baked_planes)
                    payload.setdefault("solid_3d", {})["has_baked_photoreal"] = True
            else:
                # Новый пайплайн: Дизайн -> замкнутая Техническая сцена -> Финальная 3D-сцена (без слепых пятен)
                if session.get("layout_3d") is None:
                    t_scene = entry.get("technical_scene")
                    if t_scene is None:
                        t_scene = build_technical_scene_from_design(
                            layout_spec=layout_spec,
                            config=session.get("config") or {},
                            design_views=entry.get("views"),
                            selectable_zones=insp.get("selectable_zones"),
                        )
                        entry["technical_scene"] = t_scene
                    session["layout_3d"] = copy.deepcopy(t_scene)
                payload = build_technical_scene_3d_payload(
                    technical_layout=session["layout_3d"],
                    design_views=entry.get("views", []),
                    selectable_zones=insp.get("selectable_zones", []),
                    active_view_idx=view_idx,
                    use_triposr=bool(use_triposr),
                )
            if cancel_check():
                raise GenerationCancelledError("Построение 3D-сцены остановлено пользователем")
    except GenerationCancelledError as exc:
        raise HTTPException(status_code=499, detail=str(exc))

    session["active_3d_source"] = resolved_src
    if session.get("layout_3d") is None:
        session["layout_3d"] = build_initial_layout_3d(layout_spec, session.get("config") or {})
    payload["layout_3d"] = session["layout_3d"]
    try:
        from backend.hq_assets_sync import get_hq_library_summary
        payload["hq_textures"] = get_hq_library_summary().get("hq_textures") or {}
    except Exception:
        payload["hq_textures"] = {}
    payload["config"] = dict(session.get("config") or {})
    payload["active_variant_style"] = st_name
    payload["scene_source"] = resolved_src
    payload["has_photo_3d"] = bool(session.get("variants"))
    payload["has_layout_3d"] = bool(session.get("layout_variants"))
    raw_p360 = (entry.get("panorama_360_url") if isinstance(entry, dict) else None) or session.get("panorama_360_url")
    payload["panorama_360_url"] = _append_version_param(raw_p360, session.get("regen_version", 1)) if raw_p360 else None
    payload["regen_version"] = session.get("regen_version", 1)
    return payload


def _decode_binary_mask_data_url(data_url: str, target_size: tuple[int, int], expand_px: int = 0) -> Image.Image | None:
    """Декодирует PNG data URL свободной кисти в бинарную L-маску целевого размера."""
    if not data_url or not isinstance(data_url, str) or "base64," not in data_url:
        return None
    try:
        from PIL import ImageFilter

        b64 = data_url.split("base64,", 1)[1].strip()
        raw = base64.b64decode(b64)
        mask_im = Image.open(io.BytesIO(raw)).convert("L")
        if mask_im.size != target_size:
            mask_im = mask_im.resize(target_size, Image.Resampling.NEAREST)
        mask_bin = mask_im.point(lambda p: 255 if p > 127 else 0, mode="L")
        if mask_bin.getbbox() is None:
            return None
        if expand_px > 0:
            k = min(21, max(3, (int(expand_px) // 2) * 2 + 1))
            mask_bin = mask_bin.filter(ImageFilter.MaxFilter(size=k))
        return mask_bin
    except Exception:
        return None


@app.post("/api/sessions/{sid}/regenerate-object")
def api_regenerate_object(sid: str, req: RegenerateObjectRequest):
    """Перегенерирует выбранную пользователем область (mask_data_url, bbox_norm или uv) на указанном ракурсе."""
    session = _require_session(sid)
    st_hint = req.style or session.get("active_variant_style")
    src_pref = req.scene_source if req.scene_source in ("photo", "layout") else ("photo" if st_hint in session["variants"] else "auto")
    st_name, entry, resolved_src = _resolve_3d_entry(session, style_name=req.style, scene_source=src_pref)
    if not st_name or entry is None:
        raise HTTPException(status_code=404, detail="Активный вариант стиля не найден")
    views = entry.get("views", [])
    target_view = next((v for v in views if int(v.get("view_idx", 0)) == int(req.view_idx)), None)
    if target_view is None:
        raise HTTPException(status_code=404, detail=f"Ракурс {req.view_idx} не найден в варианте '{st_name}'")

    if req.bbox_norm is None and req.uv is None and not req.mask_data_url:
        raise HTTPException(status_code=400, detail="Необходимо передать mask_data_url, bbox_norm или uv для области редактирования")

    src_img: Image.Image = target_view["image"]
    depth_img = target_view.get("depth")
    canny_img = target_view.get("canny") or target_view.get("arch_lines")

    before_fname = f"regen_before_{st_name.replace(' ', '_')}_view{req.view_idx}.png"
    mask = _decode_binary_mask_data_url(req.mask_data_url, src_img.size, expand_px=req.expand_px) if req.mask_data_url else None
    if mask is None:
        mask = build_object_mask(
            image=src_img,
            bbox_norm=req.bbox_norm,
            uv=req.uv,
            depth_map=depth_img,
            expand_px=req.expand_px,
            radius_ratio=req.radius_ratio,
            allow_sam=bool(req.use_detector),
        )
    seed_to_use = int(req.seed) if req.seed is not None else int(session["config"].get("seed", 42))

    try:
        with _cancellable_job(sid) as cancel_check:
            if cancel_check():
                raise GenerationCancelledError("Перегенерация объекта остановлена пользователем")
            if req.action == "erase":
                from modules.scene_layering import inpaint_background_lama

                prompt_en = "LaMa object removal & seamless background inpainting"
                new_img = inpaint_background_lama(
                    pil_img=src_img,
                    mask_img=mask,
                    dilate_px=max(8, req.expand_px),
                    allow_model=bool(req.use_detector or max(src_img.size) >= 384),
                )
            else:
                prompt_en, negative_en = build_object_edit_prompt(
                    user_text=req.prompt,
                    style=st_name,
                    is_exterior=req.is_exterior,
                    fallback_label=req.fallback_label,
                )
                new_img, _used_mask = regenerate_object_in_view(
                    source_image=src_img,
                    mask_image=mask,
                    prompt_en=prompt_en,
                    negative_en=negative_en,
                    depth_map=depth_img,
                    canny_map=canny_img,
                    strength=req.strength,
                    control_scale=req.control_scale,
                    seed=seed_to_use,
                    steps=req.steps,
                    guidance_scale=req.guidance_scale,
                    is_exterior=req.is_exterior,
                    engine=normalize_engine_name(req.engine),
                    light_type=session["config"].get("light_type", ""),
                    cancel_check=cancel_check,
                )
            if cancel_check():
                raise GenerationCancelledError("Перегенерация объекта остановлена пользователем")
    except GenerationCancelledError as exc:
        raise HTTPException(status_code=499, detail=str(exc))

    # Сохраняем снимок для Undo только после успешного завершения правки
    session["undo_stack"].append({
        "style": st_name,
        "view_idx": req.view_idx,
        "scene_source": resolved_src,
        "image": src_img.copy(),
        "inspection": entry.get("inspection"),
    })

    session["regen_version"] = session.get("regen_version", 1) + 1
    before_url = store.save_pil_image(sid, before_fname, src_img)
    mask_fname = f"regen_mask_view{req.view_idx}.png"
    mask_url = store.save_pil_image(sid, mask_fname, mask)

    target_view["image"] = new_img
    target_view.pop("render_depth", None)
    target_view.pop("layered_3d", None)
    target_view.pop("objects_3d", None)
    target_view.pop("objects_3d_mode", None)
    if target_view.get("filename"):
        after_url = store.save_pil_image(sid, target_view["filename"], new_img)
    else:
        target_view["filename"] = f"regen_after_view{req.view_idx}.png"
        after_url = store.save_pil_image(sid, target_view["filename"], new_img)

    if views and int(views[0].get("view_idx", 0)) == int(req.view_idx):
        entry["image"] = new_img

    cfg = session["config"]
    source_pils = [m["pil"] for m in session["source_media"]] if session["source_media"] else None
    entry["inspection"] = inspect_variant_renders(
        views=views,
        style=st_name,
        room_type=cfg.get("room_type", "Гостиная"),
        budget_tier=cfg.get("budget_tier", "Стандарт (цена/качество)"),
        width_m=float(cfg.get("width_m", 3.0)),
        length_m=float(cfg.get("length_m", 4.0)),
        window_wall=cfg.get("window_wall", "Сверху (Север)"),
        door_wall=cfg.get("door_wall", "Снизу (Юг)"),
        source_images=source_pils,
        use_detector=req.use_detector,
    )

    return {
        "regen_version": session["regen_version"],
        "active_variant_style": st_name,
        "scene_source": resolved_src,
        "view_idx": req.view_idx,
        "before_url": before_url,
        "after_url": after_url,
        "mask_url": mask_url,
        "prompt_en": prompt_en,
        "undo_count": len(session["undo_stack"]),
        "variant": _serialize_variant(sid, st_name, entry),
    }


@app.post("/api/sessions/{sid}/undo")
def api_undo_object_edit(sid: str):
    """Откатывает последнюю точечную перегенерацию объекта."""
    session = _require_session(sid)
    stack = session.get("undo_stack") or []
    if not stack:
        raise HTTPException(status_code=400, detail="История изменений пуста")

    snap = stack.pop()
    st_name = snap["style"]
    v_idx = snap["view_idx"]
    snap_src = snap.get("scene_source", "photo")
    bucket = session.get("layout_variants", {}) if snap_src == "layout" else session["variants"]
    entry = bucket.get(st_name)
    if entry is None:
        entry = session["variants"].get(st_name) or session.get("layout_variants", {}).get(st_name)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Вариант '{st_name}' не найден")

    target_view = next((v for v in entry.get("views", []) if int(v.get("view_idx", 0)) == int(v_idx)), None)
    if target_view is None:
        raise HTTPException(status_code=404, detail=f"Ракурс {v_idx} не найден")

    session["regen_version"] = session.get("regen_version", 1) + 1
    target_view["image"] = snap["image"]
    target_view.pop("render_depth", None)
    target_view.pop("layered_3d", None)
    target_view.pop("objects_3d", None)
    target_view.pop("objects_3d_mode", None)
    if target_view.get("filename"):
        restored_url = store.save_pil_image(sid, target_view["filename"], snap["image"])
    else:
        target_view["filename"] = f"restored_view{v_idx}.png"
        restored_url = store.save_pil_image(sid, target_view["filename"], snap["image"])

    if entry.get("views") and int(entry["views"][0].get("view_idx", 0)) == int(v_idx):
        entry["image"] = snap["image"]
    if snap.get("inspection") is not None:
        entry["inspection"] = snap["inspection"]

    return {
        "regen_version": session["regen_version"],
        "active_variant_style": st_name,
        "scene_source": snap_src,
        "view_idx": v_idx,
        "restored_url": restored_url,
        "undo_count": len(stack),
        "variant": _serialize_variant(sid, st_name, entry),
    }


@app.get("/api/sessions/{sid}/floorplan")
def api_get_floorplan(sid: str):
    """Возвращает 2D-чертёж планировки высокого разрешения по живой техсцене layout_3d (PNG)."""
    session = _require_session(sid)
    st_name = session.get("active_variant_style")
    cfg = session["config"]
    _resolved_st, active_entry, _src = _resolve_3d_entry(session, style_name=st_name, scene_source="auto")
    live_fp = _get_floorplan_png_for_session(session, active_entry)
    if live_fp:
        return Response(content=live_fp, media_type="image/png")

    png_bytes = generate_floorplan_image(
        room_type=cfg.get("room_type", "Гостиная"),
        width_m=float(cfg.get("width_m", 3.0)),
        length_m=float(cfg.get("length_m", 4.0)),
        window_wall=cfg.get("window_wall", "Сверху (Север)"),
        door_wall=cfg.get("door_wall", "Снизу (Юг)"),
    )
    return Response(content=png_bytes, media_type="image/png")


@app.put("/api/sessions/{sid}/estimate")
def api_update_estimate(sid: str, req: UpdateEstimateRequest):
    """Сохраняет пользовательскую смету (ручные цены, новые пункты, ссылки на товары) или сбрасывает к авторасчёту."""
    session = _require_session(sid)
    if req.reset_to_auto:
        session["custom_estimate_rows"] = None
    else:
        session["custom_estimate_rows"] = _normalize_custom_estimate_rows([r.model_dump() for r in req.rows])
    budget = str((session.get("config") or {}).get("budget_tier") or "Стандарт")
    live_rows = _resolve_effective_estimate_rows(session, budget_tier=budget, for_export=True)
    record_op(sid, "update_estimate", "Смета сброшена к авторасчёту" if req.reset_to_auto else f"Смета обновлена ({len(session.get('custom_estimate_rows') or [])} поз.)")
    return {
        "status": "ok",
        "custom_estimate_active": session.get("custom_estimate_rows") is not None,
        "custom_estimate_rows": session.get("custom_estimate_rows") or [],
        "live_estimate_rows": live_rows,
    }


def _build_pdf_bytes_for_session(session: dict[str, Any], req: ExportPdfRequest | None = None) -> tuple[bytes, str]:
    """Собирает PDF-буклет по актуальному состоянию сессии, выбранным кадрам каталога и опциям коллажа."""
    req_style = req.style if req is not None else None
    st_name, entry, _src = _resolve_3d_entry(session, style_name=req_style, scene_source="auto")

    gmap = session.get("layout_gallery") or {}
    if not st_name and gmap:
        st_name = next(iter(gmap.keys()))
    if not st_name and entry is None and not gmap:
        raise HTTPException(status_code=404, detail="Сначала сгенерируйте хотя бы один вариант дизайна или ракурс по расстановке")

    cfg = session.get("config") or {}
    live_layout = session.get("layout_3d") or {}
    width_m = float(live_layout.get("width_m") or cfg.get("width_m", 3.0) or 3.0)
    length_m = float(live_layout.get("length_m") or cfg.get("length_m", 4.0) or 4.0)
    height_m = float(live_layout.get("height_m") or cfg.get("height_m", 2.7) or 2.7)
    room_type = _resolve_effective_room_type(session)
    budget = cfg.get("budget_tier", "Стандарт (цена/качество)")
    light = cfg.get("light_type", "Умеренное освещение")

    plan = dict(session.get("plan") or _build_fallback_plan(
        room_type, width_m, length_m, st_name or "", budget, light, cfg.get("wishes", ""), session.get("cv_summary")
    ))

    if req is not None:
        if req.custom_estimate_rows is not None:
            session["custom_estimate_rows"] = _normalize_custom_estimate_rows([r.model_dump() for r in req.custom_estimate_rows])
        if req.room_name_override.strip():
            room_type = req.room_name_override.strip()
        if req.style_override.strip():
            st_name = req.style_override.strip()
        if req.diagnosis_override is not None:
            plan["photo_diagnosis"] = req.diagnosis_override.strip()
        if req.materials_override is not None:
            plan["materials"] = req.materials_override.strip()
        if req.zoning_override is not None:
            plan["zoning_plan"] = [str(z).strip() for z in req.zoning_override if str(z).strip()]
        if req.lighting_override is not None:
            plan["lighting"] = [str(l).strip() for l in req.lighting_override if str(l).strip()]
        session["pdf_options"] = _normalize_pdf_options_dict(req.model_dump())

    # Гарантируем, что палитра и материалы соответствуют экспортируемому стилю (в т.ч. при смене стиля в 3D-студии)
    if st_name and st_name in STYLE_DEFINITIONS:
        st_def = STYLE_DEFINITIONS[st_name]
        plan_style_hint = str(plan.get("style") or "").strip().lower()
        if (not plan_style_hint) or (plan_style_hint != st_name.strip().lower()):
            if st_def.get("colors"):
                plan["colors"] = [dict(c) for c in st_def["colors"]]
            if (req is None or req.materials_override is None) and st_def.get("materials"):
                plan["materials"] = st_def["materials"]
            plan["style"] = st_name

    inc_floorplan = True if req is None else bool(req.include_floorplan)
    inc_estimate = True if req is None else bool(req.include_estimate)
    inc_photo_redesign = True if req is None else bool(req.include_photo_redesign)
    inc_diagnosis = True if req is None else bool(req.include_diagnosis)
    inc_palette = True if req is None else bool(req.include_palette)
    designer_name = "" if req is None else str(req.designer_name or "").strip()

    # Взаимоисключающие режимы: "collage_only" (по умолчанию, приоритет) | "cards"
    if req is None:
        saved_po = _normalize_pdf_options_dict(session.get("pdf_options") or {})
        pdf_layout_mode = saved_po["layout_mode"]
        inc_collage = saved_po["include_collage"]
    else:
        raw_mode = str(getattr(req, "layout_mode", "collage_only") or "collage_only").strip().lower()
        if raw_mode == "cards":
            pdf_layout_mode = "cards"
            inc_collage = False
        else:
            pdf_layout_mode = "collage_only"
            inc_collage = True

    floorplan_png = _get_floorplan_png_for_session(session, entry) if inc_floorplan else None
    est_rows = _resolve_effective_estimate_rows(session, entry=entry, budget_tier=budget, for_export=True) if inc_estimate else None
    if not inc_estimate:
        plan = {**plan, "furniture": []}

    sel_ids = req.selected_gallery_shot_ids if (req is not None and req.selected_gallery_shot_ids is not None) else None
    target_g_style = st_name
    if req is not None and getattr(req, "catalog_id", None):
        cats_now, _ = _sync_session_catalogs(session, preferred_catalog_id=req.catalog_id)
        if req.catalog_id in cats_now:
            target_g_style = cats_now[req.catalog_id].get("style") or st_name
    g_style, selected_layout_shots = _collect_gallery_shots_for_style(
        session,
        style_name=target_g_style,
        shot_ids=sel_ids,
        only_pdf_selected=(sel_ids is None),
    )
    if not st_name and g_style:
        st_name = g_style

    cover_img = None
    if req is not None and req.cover_shot_id:
        for _st_k, shots in gmap.items():
            found = next((s for s in (shots or []) if str(s.get("id")) == str(req.cover_shot_id)), None)
            if found is not None and found.get("image") is not None:
                cover_img = found["image"]
                break

    collage_img = None
    if inc_collage:
        if req is not None and req.collage_id:
            found_col = next((c for c in (session.get("layout_collages") or []) if str(c.get("id")) == str(req.collage_id)), None)
            if found_col is not None:
                collage_img = found_col.get("image")
        if collage_img is None and selected_layout_shots:
            try:
                collage_img = build_layout_collage(
                    shots=selected_layout_shots,
                    template=req.collage_template if req is not None else "auto",
                    theme="light",
                    title=(req.project_title if req is not None else "") or "СВОДНЫЙ КОЛЛАЖ ПРОЕКТА",
                    subtitle=f"{room_type} • {width_m:.2f} × {length_m:.2f} м • {st_name or ''}".strip(" •"),
                    floorplan_png=floorplan_png,
                    palette_colors=(plan.get("colors") or [])[:4],
                    show_labels=True,
                )
            except Exception:
                collage_img = None

    # Для блока ДО/ПОСЛЕ предпочитаем оригинальный photo-вариант и подкладываем исходники для ВСЕХ ракурсов
    photo_entry = (session.get("variants") or {}).get(st_name or "") or entry or {}
    src_media_list = session.get("source_media") or []
    paired_photo_views: list[dict[str, Any]] = []
    for idx_v, v in enumerate(photo_entry.get("views") or []):
        if not isinstance(v, dict):
            continue
        v_copy = dict(v)
        if v_copy.get("before") is None:
            v_i = int(v_copy.get("view_idx", idx_v))
            src_hit = next((m for m in src_media_list if int(m.get("idx", -1)) == v_i), None)
            if src_hit is None and idx_v < len(src_media_list):
                src_hit = src_media_list[idx_v]
            if src_hit is not None and src_hit.get("pil") is not None:
                v_copy["before"] = src_hit["pil"]
        paired_photo_views.append(v_copy)

    project_data = {
        "room": room_type,
        "width_m": width_m,
        "length_m": length_m,
        "height_m": height_m,
        "area": round(width_m * length_m, 2),
        "style": st_name or "",
        "budget": budget,
        "light": light,
        "wishes": cfg.get("wishes", ""),
    }
    pdf_bytes = generate_project_pdf(
        project_data=project_data,
        plan_data=plan,
        floorplan_png=floorplan_png,
        before_img=photo_entry.get("before"),
        after_img=photo_entry.get("image"),
        after_views=paired_photo_views or photo_entry.get("views"),
        estimate_rows=est_rows,
        layout_shots=selected_layout_shots,
        cover_img=cover_img,
        collage_img=collage_img,
        include_photo_redesign=inc_photo_redesign,
        project_title=(req.project_title if req is not None else "") or session.get("saved_project_title") or "",
        client_note=req.client_note if req is not None else "",
        layout_mode=pdf_layout_mode,
        designer_name=designer_name,
        include_diagnosis=inc_diagnosis,
        include_palette=inc_palette,
    )
    return pdf_bytes, st_name or "design"


@app.get("/api/sessions/{sid}/pdf")
def api_get_pdf(sid: str):
    """Генерирует и отдаёт PDF-отчёт для активного варианта (совместимый GET)."""
    session = _require_session(sid)
    pdf_bytes, _st = _build_pdf_bytes_for_session(session, req=None)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="design_project.pdf"'},
    )


@app.post("/api/sessions/{sid}/pdf")
def api_export_custom_pdf(sid: str, req: ExportPdfRequest):
    """Генерирует многостраничный PDF-альбом с выбранными кадрами каталога, обложкой и коллажем."""
    session = _require_session(sid)
    pdf_bytes, _st = _build_pdf_bytes_for_session(session, req=req)
    record_op(sid, "export_pdf", f"Собран PDF-альбом ({len(pdf_bytes) // 1024} КБ)")
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="design_project_{sid}.pdf"'},
    )


@app.get("/api/sessions/{sid}/download-design")
def api_download_design_bundle(
    sid: str,
    style: str | None = Query(default=None),
    scene_source: str = Query(default="auto"),
):
    """Скачивает готовый дизайн-проект целиком в одном ZIP-архиве (рендеры PNG + 2D-чертёж + PDF + смета CSV)."""
    session = _require_session(sid)
    st_name, entry, resolved_src = _resolve_3d_entry(session, style_name=style, scene_source=scene_source)
    if not st_name or entry is None:
        raise HTTPException(status_code=404, detail="Сначала сгенерируйте хотя бы один вариант дизайна")

    cfg = session.get("config") or {}
    width_m = float(cfg.get("width_m", 3.0))
    length_m = float(cfg.get("length_m", 4.0))
    room_type = _resolve_effective_room_type(session)
    budget = cfg.get("budget_tier", "Стандарт (цена/качество)")
    light = cfg.get("light_type", "Умеренное освещение")

    plan = session.get("plan") or _build_fallback_plan(
        room_type, width_m, length_m, st_name, budget, light, cfg.get("wishes", ""), session.get("cv_summary")
    )
    insp = entry.get("inspection") or {}
    floorplan_png = _get_floorplan_png_for_session(session, entry)
    est_rows = _resolve_effective_estimate_rows(session, entry=entry, budget_tier=budget, for_export=True)

    safe_style = re.sub(r"[^a-zA-Z0-9а-яА-ЯёЁ_-]+", "_", st_name).strip("_") or "design"
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, v in enumerate(entry.get("views") or [], start=1):
            im = v.get("image")
            if im is None:
                continue
            ibuf = io.BytesIO()
            im.convert("RGB").save(ibuf, format="PNG")
            zf.writestr(f"renders/{safe_style}_view_{idx}.png", ibuf.getvalue())

        # Если также есть рендер по расстановке для сравнения — вложим и его
        lay_entry = (session.get("layout_variants") or {}).get(st_name)
        if lay_entry is not None and resolved_src != "layout":
            for idx, v in enumerate(lay_entry.get("views") or [], start=1):
                im = v.get("image")
                if im is None:
                    continue
                ibuf = io.BytesIO()
                im.convert("RGB").save(ibuf, format="PNG")
                zf.writestr(f"renders_layout/{safe_style}_layout_view_{idx}.png", ibuf.getvalue())

        # Вкладываем все ракурсы из галереи расстановки
        g_shots = (session.get("layout_gallery") or {}).get(st_name) or []
        for idx, sh in enumerate(g_shots, start=1):
            im = sh.get("image")
            if im is None:
                continue
            ibuf = io.BytesIO()
            im.convert("RGB").save(ibuf, format="PNG")
            zf.writestr(f"renders_gallery/{safe_style}_shot_{idx}.png", ibuf.getvalue())

        # Вкладываем собранные коллажи
        for idx, col in enumerate(session.get("layout_collages") or [], start=1):
            im = col.get("image")
            if im is None:
                continue
            ibuf = io.BytesIO()
            im.convert("RGB").save(ibuf, format="PNG")
            zf.writestr(f"collages/{safe_style}_collage_{idx}.png", ibuf.getvalue())

        if floorplan_png:
            zf.writestr(f"floorplan_{safe_style}.png", floorplan_png)

        if est_rows:
            csv_lines = ["Позиция;Габариты;Источник;Стоимость;Ссылка;Комментарий"]
            for row in est_rows:
                vals = [
                    _sanitize_csv_cell(row.get("item") or row.get("name") or ""),
                    _sanitize_csv_cell(row.get("size") or row.get("qty") or "—"),
                    _sanitize_csv_cell(row.get("source_tag") or ""),
                    _sanitize_csv_cell(row.get("price") or row.get("cost_str") or "—"),
                    _sanitize_csv_cell(row.get("url") or ""),
                    _sanitize_csv_cell(row.get("note") or ""),
                ]
                csv_lines.append(";".join(vals))
            zf.writestr(f"estimate_{safe_style}.csv", ("\ufeff" + "\n".join(csv_lines)).encode("utf-8"))

        try:
            pdf_bytes, _pdf_st = _build_pdf_bytes_for_session(session, req=None)
            zf.writestr(f"design_project_{safe_style}.pdf", pdf_bytes)
        except Exception:
            pass

    return Response(
        content=zip_buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="design_{sid}.zip"'},
    )


@app.get("/api/sessions/{sid}/logs")
def api_get_session_logs(
    sid: str,
    limit: int = Query(default=250, ge=1, le=600),
    level: str | None = Query(default=None),
):
    """Возвращает журнал операций сессии (тайминги, шаги GPU/AI, ошибки клиента и сервера)."""
    _require_session(sid)
    return {
        "session_id": sid,
        "gpu": get_gpu_status(),
        "entries": get_ops(sid, limit=limit, level=level),
    }


@app.post("/api/sessions/{sid}/logs/client")
def api_post_client_log(sid: str, req: ClientLogEntryRequest):
    """Сохраняет клиентскую запись (JS-ошибка или шаг UI) в общий журнал операций."""
    _require_session(sid)
    entry = record_op(
        sid,
        stage=req.stage,
        message=req.message,
        level=req.level,
        source="client",
        duration_s=req.duration_s,
        details=req.details,
    )
    return {"logged": True, "entry": entry}


@app.delete("/api/sessions/{sid}/logs")
def api_clear_session_logs(sid: str):
    """Очищает журнал операций текущей сессии."""
    _require_session(sid)
    removed = clear_ops(sid)
    return {"cleared": removed}


@app.get("/api/sessions/{sid}/logs/export.zip")
def api_export_session_logs_zip(sid: str):
    """Упаковывает журнал операций и диагностику в ZIP-архив (сохраняет копию в logs/ и отдаёт на скачивание)."""
    session = _require_session(sid)
    zip_bytes, fname, saved_path = build_logs_zip(sid, session, logs_dir=LOGS_DIR)
    record_op(sid, "logs_export", f"Логи упакованы в {fname}", details={"saved_path": saved_path})
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@app.get("/api/export-info")
def api_export_info():
    """Возвращает корневую папку сохранения результатов проекта."""
    os.makedirs(DEFAULT_EXPORT_ROOT, exist_ok=True)
    return {"default_root": DEFAULT_EXPORT_ROOT}


# ---- Менеджер локальных/кастомных моделей, пресетов загрузки и внешних API ----
@app.get("/api/models/catalog")
def api_models_catalog():
    """Возвращает каталог встроенных, найденных локально и пользовательских моделей (ключи замаскированы)."""
    return get_public_catalog()


@app.post("/api/models/cache-dir")
def api_models_set_cache_dir(request: Request, req: SetCacheDirRequest):
    """Меняет целевую папку хранения и загрузки моделей HF_HOME без перезапуска (loopback-only)."""
    if not _is_loopback_request(request):
        raise HTTPException(status_code=403, detail="Смена папки моделей доступна только в локальном запуске")
    try:
        info = set_hf_cache_dir(req.cache_dir)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"status": "ok", "cache_dir_info": info, "catalog": get_public_catalog()}


@app.post("/api/models/scan")
def api_models_scan(request: Request, req: ScanModelsRequest):
    """Добавляет папку пользователя в список автопоиска и сканирует её на .safetensors/.ckpt/Diffusers."""
    if not _is_loopback_request(request):
        raise HTTPException(status_code=403, detail="Сканирование локальных папок доступно только локально")
    try:
        add_scan_dir(req.folder)
        found = discover_local_models(extra_dirs=[req.folder])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"status": "ok", "discovered_local": found, "catalog": get_public_catalog()}


@app.post("/api/models/profiles")
def api_models_upsert_profile(req: SaveModelProfileRequest):
    """Создаёт или обновляет профиль кастомной локальной модели или внешнего API."""
    try:
        prof = upsert_profile(req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"status": "ok", "profile": prof, "catalog": get_public_catalog()}


@app.delete("/api/models/profiles/{profile_id}")
def api_models_delete_profile(profile_id: str):
    """Удаляет пользовательский профиль модели."""
    if not delete_profile(profile_id):
        raise HTTPException(status_code=404, detail="Профиль модели не найден")
    return {"status": "ok", "catalog": get_public_catalog()}


@app.post("/api/models/active")
def api_models_set_active(req: SetActiveModelRequest):
    """Выбирает активный профиль модели (пустая строка — встроенный SD 1.5 по умолчанию)."""
    try:
        active_id = set_active_profile(req.profile_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {"status": "ok", "active_profile_id": active_id, "catalog": get_public_catalog()}


@app.post("/api/models/test")
def api_models_test(req: TestModelRequest):
    """Проверяет доступность локального файла/папки/repo_id или внешнего HTTP API."""
    if req.kind == "local":
        mp = str(req.model_path or "").strip()
        if not mp:
            raise HTTPException(status_code=400, detail="Укажите путь к модели или Hugging Face repo_id")
        if os.path.isfile(mp) and mp.lower().endswith((".safetensors", ".ckpt")):
            mb = round(os.path.getsize(mp) / (1024.0 ** 2), 1)
            return {"ok": True, "message": f"Файл модели найден ({mb} МБ)"}
        if os.path.isdir(mp) and os.path.isfile(os.path.join(mp, "model_index.json")):
            return {"ok": True, "message": "Папка Diffusers валидна (найден model_index.json)"}
        if "/" in mp and not os.path.exists(mp):
            return {"ok": True, "message": f"Похоже на Hugging Face repo_id: {mp} (скачается при первом запуске)"}
        return {"ok": False, "message": "Путь не найден или не является .safetensors / .ckpt / Diffusers-папкой"}

    exec_spec = resolve_model_execution_spec(
        profile_id=req.profile_id,
        api_override={
            "provider": req.provider,
            "base_url": req.base_url,
            "model_name": req.model_name,
            "api_key": req.api_key or "",
        },
    )
    if not exec_spec["api_config"].get("api_key") and req.profile_id:
        stored_spec = resolve_model_execution_spec(profile_id=req.profile_id)
        if stored_spec.get("kind") == "api":
            exec_spec["api_config"]["api_key"] = stored_spec["api_config"].get("api_key", "")
    return test_api_connection(exec_spec["api_config"])


@app.post("/api/models/download-preset")
def api_models_download_preset(request: Request, req: DownloadPresetRequest):
    """Запускает фоновую загрузку заготовленного набора моделей в текущий HF_HOME."""
    if not _is_loopback_request(request):
        raise HTTPException(status_code=403, detail="Загрузка весов на ПК доступна только в локальном запуске")
    try:
        st = DOWNLOAD_MANAGER.start_download(req.preset_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"status": "ok", "download_status": st}


@app.get("/api/models/download-status")
def api_models_download_status():
    """Возвращает прогресс загрузки набора моделей и актуальные статусы пресетов."""
    return {
        "download_status": DOWNLOAD_MANAGER.get_status(),
        "catalog": get_public_catalog(),
    }


@app.post("/api/models/download-cancel")
def api_models_download_cancel():
    """Останавливает текущую загрузку моделей."""
    return {"status": "ok", "download_status": DOWNLOAD_MANAGER.cancel()}


@app.post("/api/pick-model-file")
def api_pick_model_file(request: Request):
    """Открывает системный диалог выбора .safetensors/.ckpt файла (loopback-only)."""
    if not _is_loopback_request(request):
        raise HTTPException(status_code=403, detail="Выбор файла доступен только в локальном запуске")
    init_dir = get_cache_dir_info().get("cache_dir", DEFAULT_EXPORT_ROOT)
    try:
        if getattr(sys, "frozen", False):
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            try:
                picked = filedialog.askopenfilename(
                    initialdir=init_dir,
                    title="Выберите файл модели (.safetensors / .ckpt)",
                    filetypes=[("Model Weights", "*.safetensors *.ckpt"), ("All files", "*.*")],
                ) or ""
            finally:
                root.destroy()
            picked = picked.strip()
        else:
            script = (
                "import tkinter as tk; from tkinter import filedialog; "
                "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); "
                f"p = filedialog.askopenfilename(initialdir={init_dir!r}, title='Выберите файл модели', "
                "filetypes=[('Model Weights', '*.safetensors *.ckpt'), ('All files', '*.*')]); "
                "print(p or ''); r.destroy()"
            )
            proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120)
            picked = (proc.stdout or "").strip()
        if not picked:
            return {"cancelled": True, "path": ""}
        return {"cancelled": False, "path": os.path.abspath(picked)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Не удалось открыть диалог файла: {exc}")


@app.post("/api/pick-folder")
def api_pick_folder(request: Request):
    """Открывает системный диалог выбора папки на локальной машине (loopback-only subprocess для tkinter)."""
    if not _is_loopback_request(request):
        raise HTTPException(status_code=403, detail="Диалог выбора папки доступен только в локальном запуске")
    try:
        if getattr(sys, "frozen", False):
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            try:
                picked = filedialog.askdirectory(initialdir=DEFAULT_EXPORT_ROOT, title="Выберите папку для сохранения") or ""
            finally:
                root.destroy()
            picked = picked.strip()
        else:
            script = (
                "import tkinter as tk; from tkinter import filedialog; "
                "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); "
                f"p = filedialog.askdirectory(initialdir={DEFAULT_EXPORT_ROOT!r}, title='Выберите папку для сохранения'); "
                "print(p or ''); r.destroy()"
            )
            proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120)
            picked = (proc.stdout or "").strip()
        if not picked:
            return {"cancelled": True, "path": ""}
        return {"cancelled": False, "path": os.path.abspath(picked)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Не удалось открыть диалог папки: {exc}")


@app.post("/api/open-folder")
def api_open_folder(request: Request, body: dict[str, Any]):
    """Открывает папку в проводнике Windows (только loopback)."""
    if not _is_loopback_request(request):
        raise HTTPException(status_code=403, detail="Открытие проводника доступно только локально")
    target = str((body or {}).get("path") or DEFAULT_EXPORT_ROOT).strip()
    if not target or not os.path.exists(target):
        target = DEFAULT_EXPORT_ROOT
        os.makedirs(target, exist_ok=True)
    folder = target if os.path.isdir(target) else os.path.dirname(target)
    try:
        if hasattr(os, "startfile"):
            os.startfile(folder)
        return {"opened": True, "path": folder}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Не удалось открыть папку: {exc}")


@app.post("/api/sessions/{sid}/export-to-disk")
def api_export_to_disk(sid: str, request: Request, body: dict[str, Any]):
    """Сохраняет PDF / ZIP / PNG-коллаж / CSV в Project_Results/ или выбранную пользователем папку."""
    session = _require_session(sid)
    kind = str((body or {}).get("kind") or "pdf").strip().lower()
    raw_dir = str((body or {}).get("target_dir") or "").strip()
    default_root_abs = os.path.abspath(DEFAULT_EXPORT_ROOT)
    if raw_dir:
        cand_dir = os.path.abspath(raw_dir)
        in_default = cand_dir == default_root_abs or cand_dir.startswith(default_root_abs + os.sep)
        if not in_default and not _is_loopback_request(request):
            raise HTTPException(
                status_code=403,
                detail="Сохранение в произвольную папку доступно только в локальном запуске",
            )
        target_dir = cand_dir
    else:
        target_dir = default_root_abs
    os.makedirs(target_dir, exist_ok=True)

    safe_ts = time.strftime("%Y%m%d_%H%M%S")
    fname = f"design_{sid}_{safe_ts}.bin"
    payload_bytes = b""

    if kind == "pdf":
        pdf_cfg = (body or {}).get("pdf_options") or {}
        req_obj = ExportPdfRequest(**pdf_cfg) if isinstance(pdf_cfg, dict) and pdf_cfg else None
        payload_bytes, _st = _build_pdf_bytes_for_session(session, req=req_obj)
        fname = f"design_project_{sid}_{safe_ts}.pdf"
    elif kind == "zip":
        resp = api_download_design_bundle(sid, style=(body or {}).get("style"), scene_source="auto")
        payload_bytes = resp.body
        fname = f"design_bundle_{sid}_{safe_ts}.zip"
    elif kind == "csv":
        est_rows = _resolve_effective_estimate_rows(
            session,
            budget_tier=str((session.get("config") or {}).get("budget_tier") or "Стандарт"),
            for_export=True,
        )
        lines = ["Позиция;Габариты;Источник;Стоимость;Ссылка;Комментарий"]
        for row in est_rows:
            lines.append(";".join([
                _sanitize_csv_cell(row.get("item") or ""),
                _sanitize_csv_cell(row.get("size") or "—"),
                _sanitize_csv_cell(row.get("source_tag") or ""),
                _sanitize_csv_cell(row.get("price") or "—"),
                _sanitize_csv_cell(row.get("url") or ""),
                _sanitize_csv_cell(row.get("note") or ""),
            ]))
        payload_bytes = ("\ufeff" + "\n".join(lines)).encode("utf-8")
        fname = f"estimate_{sid}_{safe_ts}.csv"
    elif kind == "collage":
        col_id = (body or {}).get("collage_id")
        col = next((c for c in (session.get("layout_collages") or []) if str(c.get("id")) == str(col_id)), None)
        if col is None:
            col = (session.get("layout_collages") or [None])[-1]
        if col is None or col.get("image") is None:
            raise HTTPException(status_code=404, detail="Сначала соберите коллаж")
        ib = io.BytesIO()
        col["image"].convert("RGB").save(ib, format="PNG")
        payload_bytes = ib.getvalue()
        fname = f"collage_{sid}_{safe_ts}.png"
    elif kind == "image":
        src_url = str((body or {}).get("media_url") or "")
        raw_fn = os.path.basename(src_url.split("?", 1)[0])
        mp = store.resolve_media_path(sid, raw_fn)
        if mp is None or not os.path.isfile(mp):
            raise HTTPException(status_code=404, detail="Файл изображения не найден")
        with open(mp, "rb") as rf:
            payload_bytes = rf.read()
        fname = f"{os.path.splitext(raw_fn)[0]}_{safe_ts}{os.path.splitext(raw_fn)[1] or '.png'}"
    else:
        raise HTTPException(status_code=400, detail=f"Неподдерживаемый тип экспорта: {kind}")

    out_path = os.path.join(target_dir, fname)
    with open(out_path, "wb") as wf:
        wf.write(payload_bytes)
    record_op(sid, "export_to_disk", f"Сохранено на диск: {fname}", details={"path": out_path, "kind": kind})
    return {"saved": True, "path": out_path, "filename": fname, "dir": target_dir, "size_bytes": len(payload_bytes)}


@app.get("/api/media/{sid}/{filename}")
def api_get_media(sid: str, filename: str):
    """Безопасно отдаёт сохранённое изображение из runtime_media с запретом кэширования."""
    path = store.resolve_media_path(sid, filename)
    if path is None:
        raise HTTPException(status_code=404, detail="Файл не найден")
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store, max-age=0"})
