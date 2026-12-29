"""
Сегментация переднего плана (SAM 2.1 Tiny) и дорисовка бесшовного фона комнаты (Big-LaMa)
для построения многослойной 3D-сцены без чёрных дыр/разрывов и мгновенного удаления объектов.

Все веса кэшируются в `HF_HOME` (по умолчанию существующий локальный кэш либо `%LOCALAPPDATA%\\ProjectDesignApp\\models_cache`) и исполняются на CPU (~1–3с),
не занимая видеопамять (VRAM) RTX 2080 8 GB, отведённую под SDXL.
"""
from __future__ import annotations

import gc
import os
import cv2
import numpy as np
from PIL import Image
from dotenv import load_dotenv

from modules.model_cache import resolve_hf_cache_dir

ENV_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
load_dotenv(ENV_PATH, override=True)

CACHE_DIR = resolve_hf_cache_dir()

SAM2_MODEL_ID = os.getenv("PROJECTDESIGN_SAM2_MODEL", "facebook/sam2.1-hiera-tiny")
LAMA_REPO_ID = os.getenv("PROJECTDESIGN_LAMA_REPO", "fashn-ai/LaMa")

_LAYER_CACHE = {
    "sam2_proc": None,
    "sam2_model": None,
    "sam2_failed": False,
    "lama_model": None,
    "lama_failed": False,
}


def is_sam2_lama_cached() -> dict[str, bool]:
    """Проверяет без обращения к сети, скачаны ли веса SAM 2.1 и LaMa в HF_HOME."""
    hub_dir = os.path.join(CACHE_DIR, "hub")
    sam2_ok = os.path.isdir(os.path.join(hub_dir, f"models--{SAM2_MODEL_ID.replace('/', '--')}"))
    lama_ok = os.path.isdir(os.path.join(hub_dir, f"models--{LAMA_REPO_ID.replace('/', '--')}"))
    return {"sam2_cached": sam2_ok, "lama_cached": lama_ok}


def _get_sam2():
    if _LAYER_CACHE["sam2_failed"]:
        return None, None
    if _LAYER_CACHE["sam2_model"] is not None:
        return _LAYER_CACHE["sam2_proc"], _LAYER_CACHE["sam2_model"]
    try:
        from transformers import Sam2Model, Sam2Processor

        try:
            proc = Sam2Processor.from_pretrained(SAM2_MODEL_ID, local_files_only=True)
            model = Sam2Model.from_pretrained(SAM2_MODEL_ID, local_files_only=True)
        except Exception:
            if is_sam2_lama_cached().get("sam2_cached"):
                raise
            proc = Sam2Processor.from_pretrained(SAM2_MODEL_ID)
            model = Sam2Model.from_pretrained(SAM2_MODEL_ID)
        model.eval()
        _LAYER_CACHE["sam2_proc"] = proc
        _LAYER_CACHE["sam2_model"] = model
        return proc, model
    except Exception:
        _LAYER_CACHE["sam2_failed"] = True
        return None, None


def _get_lama():
    if _LAYER_CACHE["lama_failed"]:
        return None
    if _LAYER_CACHE["lama_model"] is not None:
        return _LAYER_CACHE["lama_model"]
    try:
        import torch
        from huggingface_hub import hf_hub_download

        try:
            w_path = hf_hub_download(LAMA_REPO_ID, "big-lama.pt", local_files_only=True)
        except Exception:
            if is_sam2_lama_cached().get("lama_cached"):
                raise
            w_path = hf_hub_download(LAMA_REPO_ID, "big-lama.pt")
        model = torch.jit.load(w_path, map_location="cpu")
        model.eval()
        _LAYER_CACHE["lama_model"] = model
        return model
    except Exception:
        _LAYER_CACHE["lama_failed"] = True
        return None


def unload_layering_models(reset_failed: bool = False) -> None:
    """Выгружает кэшированные модели SAM 2.1 и Big-LaMa из памяти и сбрасывает кэш CUDA."""
    for key in ("sam2_model", "lama_model"):
        mod = _LAYER_CACHE.get(key)
        if mod is not None:
            try:
                if hasattr(mod, "to"):
                    mod.to("cpu")
            except Exception:
                pass
        _LAYER_CACHE[key] = None
    _LAYER_CACHE["sam2_proc"] = None
    if reset_failed:
        _LAYER_CACHE["sam2_failed"] = False
        _LAYER_CACHE["lama_failed"] = False

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _clean_sam_mask(mask_255: np.ndarray) -> np.ndarray:
    """Убирает мелкие перфорации внутри фактурных предметов (ротанг/ткань), не закрашивая крупные просветы."""
    bin_u8 = (mask_255 > 127).astype(np.uint8)
    if int(bin_u8.sum()) < 16:
        return mask_255
    closed = cv2.morphologyEx(bin_u8 * 255, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    h, w = closed.shape[:2]
    max_hole_area = max(32, int(h * w * 0.015))
    inv = (closed == 0).astype(np.uint8)
    n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(inv)
    for cid in range(1, n_lbl):
        x, y, bw, bh, area = stats[cid]
        touches_border = (x == 0 or y == 0 or (x + bw) >= w or (y + bh) >= h)
        if not touches_border and area <= max_hole_area:
            closed[lbls == cid] = 255
    cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cleaned


def _shrink_for_cpu_model(pil_img: Image.Image, max_side: int = 768) -> Image.Image:
    w, h = pil_img.size
    if max(w, h) <= max_side:
        return pil_img.convert("RGB")
    scale = max_side / float(max(w, h))
    nw = max(64, int(round(w * scale)))
    nh = max(64, int(round(h * scale)))
    return pil_img.convert("RGB").resize((nw, nh), Image.Resampling.LANCZOS)


def segment_with_sam2(
    pil_img: Image.Image,
    bboxes_norm: list[list[float]] | None = None,
    point_uv: list[float] | tuple[float, float] | None = None,
    allow_model: bool = True,
    max_area_frac: float = 0.58,
) -> Image.Image | None:
    """
    Выделяет точную попиксельную маску ('L', 255 = объект, 0 = фон) через SAM 2.1 Tiny
    по списку прямоугольников `bboxes_norm` и/или точке клика `point_uv`.
    Возвращает None, если SAM 2 отключён/недоступен или ничего не нашёл.
    """
    if not allow_model:
        return None
    proc, model = _get_sam2()
    if proc is None or model is None:
        return None

    import torch

    orig_w, orig_h = pil_img.size
    work_img = _shrink_for_cpu_model(pil_img, max_side=768)
    ww, wh = work_img.size

    union_mask = np.zeros((wh, ww), dtype=np.uint8)
    valid_found = 0

    try:
        with torch.no_grad():
            if bboxes_norm:
                px_boxes = []
                for b in bboxes_norm:
                    if not b or len(b) != 4:
                        continue
                    x1 = max(0.0, min(float(ww - 2), float(b[0]) * ww))
                    y1 = max(0.0, min(float(wh - 2), float(b[1]) * wh))
                    x2 = max(x1 + 4.0, min(float(ww), float(b[2]) * ww))
                    y2 = max(y1 + 4.0, min(float(wh), float(b[3]) * wh))
                    px_boxes.append([x1, y1, x2, y2])

                if px_boxes:
                    inputs = proc(images=work_img, input_boxes=[px_boxes], return_tensors="pt")
                    out = model(**inputs)
                    masks = proc.post_process_masks(
                        out.pred_masks,
                        inputs["original_sizes"],
                        binarize=False,
                    )[0]
                    scores = out.iou_scores[0]  # (N_boxes, 3)
                    for i in range(masks.shape[0]):
                        best_k = int(scores[i].argmax().item())
                        m_bin = (masks[i, best_k].cpu().numpy() > 0.0).astype(np.uint8)
                        area_frac = float(m_bin.mean())
                        if 0.002 <= area_frac <= max_area_frac:
                            union_mask = np.maximum(union_mask, m_bin * 255)
                            valid_found += 1

            if point_uv is not None and len(point_uv) >= 2:
                u = max(0.01, min(0.99, float(point_uv[0])))
                v = max(0.01, min(0.99, float(point_uv[1])))
                pts = [[[[u * ww, v * wh]]]]
                lbls = [[[1]]]
                inputs = proc(
                    images=work_img,
                    input_points=pts,
                    input_labels=lbls,
                    return_tensors="pt",
                )
                out = model(**inputs)
                masks = proc.post_process_masks(
                    out.pred_masks,
                    inputs["original_sizes"],
                    binarize=False,
                )[0]
                scores = out.iou_scores[0, 0]
                # При точечном клике предпочитаем компактный предмет (индексы отсортированы от лучшего)
                best_k = int(scores.argmax().item())
                chosen = None
                for cand_k in np.argsort(-scores.cpu().numpy()):
                    m_cand = (masks[0, int(cand_k)].cpu().numpy() > 0.0).astype(np.uint8)
                    af = float(m_cand.mean())
                    if 0.002 <= af <= min(max_area_frac, 0.52):
                        chosen = m_cand
                        break
                if chosen is None:
                    m_cand = (masks[0, best_k].cpu().numpy() > 0.0).astype(np.uint8)
                    if 0.001 <= float(m_cand.mean()) <= 0.65:
                        chosen = m_cand
                if chosen is not None:
                    union_mask = np.maximum(union_mask, chosen * 255)
                    valid_found += 1
    except Exception:
        return None

    if valid_found == 0 or int((union_mask > 127).sum()) < 20:
        return None

    union_mask = _clean_sam_mask(union_mask)
    if (ww, wh) != (orig_w, orig_h):
        union_mask = cv2.resize(union_mask, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    return Image.fromarray(union_mask, mode="L")


def inpaint_background_lama(
    pil_img: Image.Image,
    mask_img: Image.Image,
    dilate_px: int = 9,
    allow_model: bool = True,
) -> Image.Image:
    """
    Удаляет объекты под маской и бесшовно дорисовывает пол/стены с помощью Big-LaMa (или TELEA fallback).
    """
    orig_w, orig_h = pil_img.size
    mask_l = mask_img.convert("L").resize((orig_w, orig_h), Image.Resampling.BILINEAR)
    raw_bin = (np.asarray(mask_l, dtype=np.uint8) > 96).astype(np.uint8)
    if int(raw_bin.sum()) < 16:
        return pil_img.convert("RGB")

    # Расширяем маску на несколько пикселей, чтобы захватить кромку тени мебели без ореолов
    if dilate_px > 0:
        k = dilate_px * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        dilated_bin = cv2.dilate(raw_bin, kernel, iterations=1)
    else:
        dilated_bin = raw_bin

    work_img = _shrink_for_cpu_model(pil_img, max_side=768)
    ww, wh = work_img.size
    work_mask = cv2.resize(dilated_bin * 255, (ww, wh), interpolation=cv2.INTER_NEAREST)
    work_mask_bin = (work_mask > 127).astype(np.uint8)

    lama = _get_lama() if allow_model else None
    result_work = None

    if lama is not None:
        try:
            import torch

            pad_w = ((ww + 7) // 8) * 8
            pad_h = ((wh + 7) // 8) * 8
            rgb_np = np.zeros((pad_h, pad_w, 3), dtype=np.float32)
            # Заполняем краями padding, чтобы FFT/conv внутри LaMa не темнила границы
            img_pad = cv2.copyMakeBorder(
                np.asarray(work_img, dtype=np.uint8),
                0, pad_h - wh, 0, pad_w - ww,
                borderType=cv2.BORDER_REFLECT_101 if min(ww, wh) > 8 else cv2.BORDER_REPLICATE,
            )
            rgb_np[:, :, :] = img_pad.astype(np.float32) / 255.0

            m_np = np.zeros((pad_h, pad_w), dtype=np.float32)
            m_np[:wh, :ww] = work_mask_bin.astype(np.float32)

            img_t = torch.from_numpy(rgb_np.transpose(2, 0, 1))[None]
            m_t = torch.from_numpy(m_np)[None, None]
            with torch.no_grad():
                pred = lama(img_t, m_t)[0, :, :wh, :ww].clamp(0.0, 1.0).cpu().numpy()
            result_work = (pred.transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
        except Exception:
            result_work = None

    if result_work is None:
        bgr = cv2.cvtColor(np.asarray(work_img, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        inp_bgr = cv2.inpaint(bgr, (work_mask_bin * 255).astype(np.uint8), 7, cv2.INPAINT_TELEA)
        result_work = cv2.cvtColor(inp_bgr, cv2.COLOR_BGR2RGB)

    if (ww, wh) != (orig_w, orig_h):
        result_full = cv2.resize(result_work, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)
    else:
        result_full = result_work

    # Мягкое вклеивание исключительно по области расширенной маски — нетронутый фон 100% оригинальный
    feather = cv2.GaussianBlur((dilated_bin * 255).astype(np.uint8), (7, 7), 0).astype(np.float32) / 255.0
    alpha = np.maximum(feather, raw_bin.astype(np.float32))[:, :, None]
    src_f = np.asarray(pil_img.convert("RGB"), dtype=np.float32)
    out_f = np.clip(result_full.astype(np.float32) * alpha + src_f * (1.0 - alpha), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out_f, mode="RGB")


def _extract_foreground_boxes_from_zones_and_depth(
    pil_img: Image.Image,
    render_depth: Image.Image | None,
    selectable_zones: list[dict] | None,
    view_idx: int,
) -> list[list[float]]:
    """
    Собирает bbox_norm потенциальной передней мебели (столы, стулья, диваны, шкафы, кашпо):
      1. Из уже найденных OWL-ViT/инспектором интерьерных зон этого ракурса;
      2. Дополнительно по выступающим объектам карты глубины (high-pass Depth > порога),
         если детектор не был запущен или пропустил предмет.
    """
    boxes: list[list[float]] = []
    for z in (selectable_zones or []):
        if z.get("is_exterior") or z.get("is_surface"):
            continue
        if int(z.get("view_idx", 0)) != int(view_idx):
            continue
        b = z.get("bbox_norm")
        if isinstance(b, (list, tuple)) and len(b) == 4:
            bw = float(b[2]) - float(b[0])
            bh = float(b[3]) - float(b[1])
            if 0.03 <= bw <= 0.85 and 0.04 <= bh <= 0.85:
                boxes.append([float(b[0]), float(b[1]), float(b[2]), float(b[3])])

    if not boxes and render_depth is not None:
        d_arr = np.asarray(render_depth.convert("L").resize((192, 192), Image.Resampling.BILINEAR), dtype=np.float32)
        bg_approx = cv2.GaussianBlur(d_arr, (45, 45), 0)
        relief = d_arr - bg_approx
        # Ищем объекты, заметно выступающие ближе к камере в нижней/средней части кадра
        salient = ((relief > 11.0) & (np.arange(192)[:, None] > 30)).astype(np.uint8)
        salient = cv2.morphologyEx(salient, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        salient = cv2.morphologyEx(salient, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        num_lbl, _lbls, stats, _ = cv2.connectedComponentsWithStats(salient)
        for idx_c in range(1, num_lbl):
            x, y, bw, bh, area = stats[idx_c]
            if area >= 90 and bw >= 8 and bh >= 10:
                boxes.append([
                    round(x / 192.0, 4),
                    round(y / 192.0, 4),
                    round((x + bw) / 192.0, 4),
                    round((y + bh) / 192.0, 4),
                ])

    return boxes[:10]


def _smooth_erased_depth_regions(
    orig_depth: Image.Image,
    fg_mask: Image.Image,
) -> Image.Image:
    """
    Восстанавливает глубину фоновой сцены под удалённой мебелью в ТОЧНОЙ шкале orig_depth:
      - Вне маски сохраняется 100% оригинальная глубина стен/пола (без дрейфа min/max шкалы Depth-Anything);
      - Внутри маски глубина плавно дорисовывается по фону (стена/пол позади предмета) и гарантированно не ближе, чем сам предмет.
    """
    d_arr = np.asarray(orig_depth.convert("L"), dtype=np.uint8)
    w, h = orig_depth.size
    m_arr = np.asarray(fg_mask.convert("L").resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8)
    mask_bin = (m_arr > 80).astype(np.uint8)
    if int(mask_bin.sum()) < 16:
        return orig_depth.convert("L")

    dil = cv2.dilate(mask_bin, np.ones((15, 15), np.uint8), iterations=1)
    # Дорисовываем глубину фона по соседним пикселям стены/пола вокруг предмета
    inpainted_d = cv2.inpaint(d_arr, (dil * 255).astype(np.uint8), 11, cv2.INPAINT_TELEA)
    blur_d = cv2.GaussianBlur(inpainted_d, (21, 21), 0)
    # Гарантируем, что в области передней мебели фон никогда не вылезет ближе самой мебели
    bg_region_d = np.minimum(blur_d, np.maximum(0, d_arr.astype(np.int16) - 6).astype(np.uint8))

    feather = cv2.GaussianBlur((dil * 255).astype(np.uint8), (15, 15), 0).astype(np.float32) / 255.0
    alpha = np.maximum(feather, mask_bin.astype(np.float32))
    merged = np.clip(bg_region_d.astype(np.float32) * alpha + d_arr.astype(np.float32) * (1.0 - alpha), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(merged, mode="L")


def _pick_flattest_patch(
    arr: np.ndarray,
    y0_frac: float,
    y1_frac: float,
    x0_frac: float,
    x1_frac: float,
    patch_w: int = 96,
    patch_h: int = 96,
    max_bright_mean: float | None = None,
) -> np.ndarray:
    """Выбирает в заданной зоне самый однородный участок (с минимумом перепадов яркости и швов)."""
    h, w = arr.shape[:2]
    y0, y1 = max(0, int(h * y0_frac)), min(h, int(h * y1_frac))
    x0, x1 = max(0, int(w * x0_frac)), min(w, int(w * x1_frac))
    roi = arr[y0:y1, x0:x1]
    rh, rw = roi.shape[:2]
    if rh < 16 or rw < 16:
        return arr[int(h * 0.2):int(h * 0.4), int(w * 0.2):int(w * 0.4)]

    pw = min(patch_w, max(16, rw // 2))
    ph = min(patch_h, max(16, rh // 2))
    best_patch = roi[:ph, :pw]
    best_score = 1e12

    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY).astype(np.float32)
    step_y = max(8, (rh - ph) // 3)
    step_x = max(8, (rw - pw) // 4)
    for py in range(0, max(1, rh - ph + 1), step_y):
        for px in range(0, max(1, rw - pw + 1), step_x):
            sub_g = gray[py:py + ph, px:px + pw]
            gx = np.abs(np.diff(sub_g, axis=1)).mean()
            gy = np.abs(np.diff(sub_g, axis=0)).mean()
            mean_val = float(sub_g.mean())
            score = float(gx + gy + sub_g.std() * 0.35)
            if max_bright_mean is not None and mean_val > max_bright_mean:
                score += 220.0
            if mean_val < 48.0:
                score += 180.0
            if score < best_score:
                best_score = score
                best_patch = roi[py:py + ph, px:px + pw]
    return best_patch


def extract_clean_textures_from_bg(clean_bg: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """Извлекает чистые бесмебельные фрагменты пола и стены (избегая пересвеченных окон, замазок LaMa и теней)."""
    arr = np.asarray(clean_bg.convert("RGB"), dtype=np.uint8)
    # Проверяем боковые и центральные зоны пола, чтобы мебель/пятна LaMa в центре не давали серый пол
    floor_zones = [
        (0.72, 0.96, 0.04, 0.40),
        (0.72, 0.96, 0.60, 0.96),
        (0.72, 0.96, 0.20, 0.80),
    ]
    best_floor = None
    best_f_score = -1e9
    for y0, y1, x0, x1 in floor_zones:
        cand = _pick_flattest_patch(arr, y0, y1, x0, x1, patch_w=112, patch_h=88, max_bright_mean=236.0)
        if cand is None or cand.size == 0:
            continue
        f32 = cand.astype(np.float32)
        chroma = float(np.std(f32.mean(axis=(0, 1))))
        luma = float(f32.mean())
        tex_std = float(f32.std())
        # Предпочитаем естественный пол (тёплый тон/фактура, не плоское серое пятно и не глубокая тень)
        score = chroma * 1.6 + min(tex_std, 22.0) * 0.45 + (12.0 if 75.0 <= luma <= 215.0 else -25.0)
        if tex_std < 2.2:
            score -= 35.0
        if score > best_f_score:
            best_f_score = score
            best_floor = cand
    floor_patch = best_floor if best_floor is not None else _pick_flattest_patch(arr, 0.72, 0.96, 0.20, 0.80, patch_w=128, patch_h=96, max_bright_mean=236.0)
    wall_patch = _pick_flattest_patch(arr, 0.12, 0.48, 0.08, 0.92, patch_w=112, patch_h=112, max_bright_mean=224.0)
    return floor_patch, wall_patch


def build_layered_room_assets(
    pil_img: Image.Image,
    render_depth: Image.Image | None = None,
    selectable_zones: list[dict] | None = None,
    view_idx: int = 0,
    allow_models: bool = True,
    depth_estimator_fn=None,
) -> dict:
    """
    Строит двухслойное представление рендера для 3D без чёрных дыр/разрывов:
      - `fg_mask`: маска передней мебели (SAM 2.1 Tiny по зонам/рельефу);
      - `fg_rgba`: вырезанный слой мебели на прозрачном фоне (для чёткого силуэта в 3D);
      - `clean_bg`: комната с удалённой мебелью и непрерывным полом/стенами (Big-LaMa);
      - `clean_bg_depth`: сглаженная карта глубины фоновой коробки;
      - `has_layers`: True, если найдена передняя мебель для разделения слоёв.
    """
    w, h = pil_img.size
    fg_boxes = _extract_foreground_boxes_from_zones_and_depth(
        pil_img=pil_img,
        render_depth=render_depth,
        selectable_zones=selectable_zones,
        view_idx=view_idx,
    )

    fg_mask = None
    used_sam2 = False
    if fg_boxes:
        fg_mask = segment_with_sam2(
            pil_img=pil_img,
            bboxes_norm=fg_boxes,
            allow_model=allow_models,
            max_area_frac=0.58,
        )
        used_sam2 = fg_mask is not None
        if fg_mask is None:
            # Быстрый детерминированный фолбэк (если allow_models=False или веса не загружены)
            m_fb = np.zeros((h, w), dtype=np.uint8)
            for b in fg_boxes:
                x1 = max(0, int(round(b[0] * w)))
                y1 = max(0, int(round(b[1] * h)))
                x2 = min(w, int(round(b[2] * w)))
                y2 = min(h, int(round(b[3] * h)))
                if x2 > x1 + 4 and y2 > y1 + 4:
                    m_fb[y1:y2, x1:x2] = 255
            if int((m_fb > 127).sum()) >= 32:
                fg_mask = Image.fromarray(cv2.GaussianBlur(m_fb, (7, 7), 0), mode="L")

    if fg_mask is None or float((np.asarray(fg_mask) > 127).mean()) < 0.004:
        return {
            "has_layers": False,
            "clean_bg": pil_img.convert("RGB"),
            "clean_bg_depth": render_depth.convert("L") if render_depth is not None else None,
            "fg_rgba": None,
            "fg_mask": Image.new("L", (w, h), 0),
            "fg_object_count": 0,
            "method": "single_layer",
        }

    clean_bg = inpaint_background_lama(
        pil_img=pil_img,
        mask_img=fg_mask,
        dilate_px=16,
        allow_model=allow_models,
    )

    # Используем исходную шкалу глубины сцены, чтобы слой 0 (фон) и слой 1 (мебель) совпадали по Z без окклюзий
    if render_depth is not None:
        base_depth = render_depth.convert("L")
    elif depth_estimator_fn is not None:
        base_depth = depth_estimator_fn(pil_img)
    else:
        base_depth = Image.new("L", (w, h), 128)

    clean_bg_depth = _smooth_erased_depth_regions(base_depth, fg_mask)

    # Чёткий RGBA cutout передней мебели с лёгким 2px anti-aliasing по контуру SAM 2
    alpha_np = cv2.GaussianBlur(np.asarray(fg_mask.convert("L").resize((w, h), Image.Resampling.BILINEAR)), (3, 3), 0)
    rgb_np = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    rgba_np = np.dstack([rgb_np, alpha_np])
    fg_rgba = Image.fromarray(rgba_np, mode="RGBA")

    return {
        "has_layers": True,
        "clean_bg": clean_bg,
        "clean_bg_depth": clean_bg_depth,
        "fg_rgba": fg_rgba,
        "fg_mask": fg_mask,
        "fg_object_count": len(fg_boxes),
        "method": "sam2_lama" if used_sam2 else "cv_fallback",
    }
