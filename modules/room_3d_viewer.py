"""
Интерактивный локальный 3D-тур внутри сгенерированного помещения на WebGL / Three.js.
Работает полностью автономно (встраивает локальный assets/three.min.js без внешних CDN).

Позволяет:
  - оказаться ВНУТРИ помещения (режим от 1-го лица: осмотр на 360° мышью + ходьба WASD/стрелками),
  - переключиться в режим «🏠 Сверху (3D-план)» для обзора всей планировки,
  - видеть стены, потолок, пол, оконные проёмы (в т.ч. панорамные), дверь и расставленную мебель
    строго по `layout_spec` выбранного варианта дизайна,
  - видеть/включать проекции сгенерированных AI-рендеров (до 3 ракурсов) прямо на стенах.
"""
from __future__ import annotations
import os
import io
import json
import base64
import cv2
import numpy as np
from PIL import Image

THREE_JS_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets", "three.min.js")


def _load_three_js_inline() -> str:
    if os.path.exists(THREE_JS_PATH):
        with open(THREE_JS_PATH, "r", encoding="utf-8") as f:
            return f.read()
    return ""


def _img_to_data_url(pil_img: Image.Image, max_side: int = 640) -> str:
    copy_img = pil_img.convert("RGB")
    copy_img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    copy_img.save(buf, format="JPEG", quality=82)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _encode_depth_grid(
    depth_img: Image.Image | None,
    cols: int = 64,
    rows: int = 48,
) -> list[int]:
    """Кодирует карту глубины в плоскую сетку значений [0..255] размером cols*rows для 2.5D-меша."""
    if depth_img is None:
        return [128] * (cols * rows)
    gray = depth_img.convert("L").resize((cols, rows), Image.Resampling.BILINEAR)
    raw = gray.get_flattened_data() if hasattr(gray, "get_flattened_data") else gray.getdata()
    return [int(v) for v in raw]


def _level_tile_illumination(patch_rgb: np.ndarray) -> np.ndarray:
    """Мягко выравнивает перекос освещённости по краям патча, чтобы 2x2-тайл не давал шахматного стыка."""
    if patch_rgb.size == 0 or min(patch_rgb.shape[:2]) < 16:
        return patch_rgb
    f_arr = patch_rgb.astype(np.float32)
    blur = cv2.GaussianBlur(f_arr, (0, 0), sigmaX=max(12.0, patch_rgb.shape[1] * 0.25))
    mean_col = f_arr.mean(axis=(0, 1), keepdims=True)
    leveled = f_arr - (blur - mean_col) * 0.55
    return np.clip(leveled, 0, 255).astype(np.uint8)


def _rgb_to_hex(rgb_arr: np.ndarray) -> str:
    med = np.median(rgb_arr.reshape(-1, 3), axis=0).astype(np.uint8)
    return f"#{int(med[0]):02x}{int(med[1]):02x}{int(med[2]):02x}"


def _make_seamless_tile_data_url(
    patch_rgb: np.ndarray,
    size: int = 256,
    level_luma: bool = True,
    soft_matte: bool = False,
) -> str:
    """Создаёт бесшовный тайл (или мягкую матовую штукатурку/потолок без резких зеркальных полос)."""
    ph, pw = patch_rgb.shape[:2]
    if ph < 8 or pw < 8:
        tile = np.full((size, size, 3), 210, dtype=np.uint8)
    elif soft_matte:
        med = np.median(patch_rgb.reshape(-1, 3), axis=0).astype(np.float32)
        src = _level_tile_illumination(patch_rgb).astype(np.float32) if level_luma else patch_rgb.astype(np.float32)
        small = cv2.resize(src, (size // 2, size // 2), interpolation=cv2.INTER_AREA)
        mir = np.concatenate([small, np.fliplr(small)], axis=1)
        mir = np.concatenate([mir, np.flipud(mir)], axis=0).astype(np.float32)
        blurred = cv2.GaussianBlur(mir, (0, 0), sigmaX=max(8.0, size * 0.08))
        # Оставляем живую микрофактуру без узорного калейдоскопа по краям тайла
        tile_f = med[None, None, :] + (blurred - blurred.mean(axis=(0, 1), keepdims=True)) * 0.25
        tile = np.clip(tile_f, 0, 255).astype(np.uint8)
    else:
        src = _level_tile_illumination(patch_rgb) if level_luma else patch_rgb
        base = cv2.resize(src, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
        # Тороидальный cross-fade (без 2x2-зеркалирования): сохраняет прямое направление досок паркета
        sx = size // 2
        sy = size // 2
        shifted_x = np.roll(base, sx, axis=1)
        wx = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(size, dtype=np.float32) / size))[None, :, None]
        tile_x = base * wx + shifted_x * (1.0 - wx)
        shifted_y = np.roll(tile_x, sy, axis=0)
        wy = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(size, dtype=np.float32) / size))[:, None, None]
        tile = np.clip(tile_x * wy + shifted_y * (1.0 - wy), 0, 255).astype(np.uint8)
    return _img_to_data_url(Image.fromarray(tile), max_side=size)


def _extract_furniture_patch_texture(pil_img: Image.Image, bbox_norm: list[float]) -> str | None:
    """Вырезает бесшовную текстуру обивки/дерева из центра найденного на дизайне объекта."""
    if pil_img is None or not isinstance(bbox_norm, (list, tuple)) or len(bbox_norm) != 4:
        return None
    try:
        arr = np.array(pil_img.convert("RGB"))
        h, w = arr.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in bbox_norm]
        bw = max(0.02, x2 - x1)
        bh = max(0.02, y2 - y1)
        # Берём внутренние 56% бокса, чтобы не захватывать стену или пол по краям предмета
        cx1 = max(0, int((x1 + bw * 0.22) * w))
        cx2 = min(w, int((x2 - bw * 0.22) * w))
        cy1 = max(0, int((y1 + bh * 0.22) * h))
        cy2 = min(h, int((y2 - bh * 0.22) * h))
        if (cx2 - cx1) < 16 or (cy2 - cy1) < 16:
            cx1, cx2 = max(0, int(x1 * w)), min(w, int(x2 * w))
            cy1, cy2 = max(0, int(y1 * h)), min(h, int(y2 * h))
        patch = arr[cy1:cy2, cx1:cx2]
        if patch.size == 0 or min(patch.shape[:2]) < 10:
            return None
        return _make_seamless_tile_data_url(patch, size=128, level_luma=True, soft_matte=True)
    except Exception:
        return None


def _make_sky_exterior_data_url() -> str:
    """Создаёт чистый светлый дневной фон неба для окна, если на кадре не пойман уличный пейзаж."""
    h, w = 128, 128
    grad = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        t = y / max(1, h - 1)
        r = int(round(196 + t * 42))
        g = int(round(224 + t * 24))
        b = int(round(248 + t * 6))
        grad[y, :, :] = (min(255, r), min(255, g), min(255, b))
    return _img_to_data_url(Image.fromarray(grad), max_side=256)


def _extract_room_textures(
    views_list: list[dict],
    selectable_zones: list[dict] | None = None,
    clean_bg_image: Image.Image | None = None,
) -> dict:
    """Извлекает реальные текстуры пола, стен и экстерьера с AI-рендеров (или чистого LaMa-фона) для 3D-комнаты WxLxH."""
    if not views_list:
        return {}
    bg_source = clean_bg_image
    if bg_source is None:
        first_clean = (views_list[0].get("layered_3d") or {}).get("clean_bg") if isinstance(views_list[0], dict) else None
        bg_source = first_clean or views_list[0]["image"]

    has_clean_bg = clean_bg_image is not None or (
        isinstance(views_list[0], dict) and (views_list[0].get("layered_3d") or {}).get("clean_bg") is not None
    )
    try:
        from modules.scene_layering import extract_clean_textures_from_bg
        cand_sources = []
        if clean_bg_image is not None:
            cand_sources.append(clean_bg_image)
        for v in views_list[:12]:
            if isinstance(v, dict):
                lbg = (v.get("layered_3d") or {}).get("clean_bg")
                im_v = lbg or v.get("image")
                if im_v is not None:
                    cand_sources.append(im_v)

        best_floor, best_wall = None, None
        best_score = -1e9
        for src_im in (cand_sources or [bg_source]):
            fp, wp = extract_clean_textures_from_bg(src_im.convert("RGB"))
            f32 = fp.astype(np.float32) if fp.size else np.zeros((4, 4, 3), dtype=np.float32)
            chroma = float(np.std(f32.mean(axis=(0, 1))))
            luma = float(f32.mean())
            sc = chroma * 1.5 + (14.0 if 72.0 <= luma <= 215.0 else -20.0)
            if sc > best_score:
                best_score = sc
                best_floor, best_wall = fp, wp
        floor_patch, wall_patch = best_floor, best_wall
        tex_source = "lama_clean_bg" if has_clean_bg else "smart_flat_patch"
    except Exception:
        arr = np.array(bg_source.convert("RGB"))
        h, w = arr.shape[:2]
        floor_patch = arr[int(h * 0.76):int(h * 0.96), int(w * 0.25):int(w * 0.75)]
        wall_patch = arr[int(h * 0.20):int(h * 0.55), int(w * 0.20):int(w * 0.52)]
        tex_source = "raw_render"

    bg_rgb = bg_source.convert("RGB")
    arr_bg = np.array(bg_rgb)
    bh, bw = arr_bg.shape[:2]
    try:
        from modules.scene_layering import _pick_flattest_patch
        # Предпочитаем светлый гладкий потолок/молдинг в верхней зоне (не тёмную деревянную панель)
        roi_top = arr_bg[:max(24, int(bh * 0.25)), int(bw * 0.08):int(bw * 0.92)]
        gray_t = cv2.cvtColor(roi_top, cv2.COLOR_RGB2GRAY) if roi_top.size else np.full((16, 16), 235, dtype=np.uint8)
        bright_mask = gray_t >= np.percentile(gray_t, 70)
        if bright_mask.sum() >= 64:
            bright_pixels = roi_top[bright_mask].reshape(-1, 1, 3)
            ceiling_patch = cv2.resize(bright_pixels, (64, 64), interpolation=cv2.INTER_AREA)
        else:
            ceiling_patch = _pick_flattest_patch(arr_bg, 0.01, 0.14, 0.10, 0.90, patch_w=96, patch_h=48)
    except Exception:
        ceiling_patch = arr_bg[int(bh * 0.01):max(8, int(bh * 0.13)), int(bw * 0.25):int(bw * 0.75)]
    if ceiling_patch.size == 0:
        ceiling_patch = np.full((32, 32, 3), 238, dtype=np.uint8)
    else:
        c32 = ceiling_patch.astype(np.float32)
        c_luma = float(c32.mean())
        c_sat = float((c32.max(axis=2) - c32.min(axis=2)).mean())
        # Не допускаем окрашивания потолка от коричневых/тёмных штор или акцентных стен в верхней четверти кадра
        if c_luma < 185.0 or c_sat > 24.0:
            ceiling_patch = np.full((32, 32, 3), 238, dtype=np.uint8)

    if floor_patch.size:
        fp32 = floor_patch.astype(np.float32)
        fp_luma = float(fp32.mean())
        fp_sat = float((fp32.max(axis=2) - fp32.min(axis=2)).mean())
        fp_invalid_white = (fp_luma > 205.0 and fp_sat < 22.0)
    else:
        fp_invalid_white = True

    if wall_patch.size and float(wall_patch.astype(np.float32).mean()) < 120.0:
        wall_patch = np.clip(wall_patch.astype(np.float32) * 0.35 + np.array([224.0, 217.0, 206.0]) * 0.65, 0, 255).astype(np.uint8)

    textures = {
        "floor_tex_url": None if fp_invalid_white else _make_seamless_tile_data_url(floor_patch, size=256, level_luma=True, soft_matte=False),
        "wall_tex_url": _make_seamless_tile_data_url(wall_patch, size=256, level_luma=True, soft_matte=True),
        "ceiling_tex_url": _make_seamless_tile_data_url(ceiling_patch, size=192, level_luma=True, soft_matte=True),
        "floor_hex": "#c6a47e" if fp_invalid_white else (_rgb_to_hex(floor_patch) if floor_patch.size else "#c2a886"),
        "wall_hex": _rgb_to_hex(wall_patch) if wall_patch.size else "#dfd7cb",
        "ceiling_hex": _rgb_to_hex(ceiling_patch),
        "source": tex_source,
    }

    # Если есть найденная зона экстерьера на одном из ракурсов — проверяем, что это действительно светлое окно/улица,
    # а не светлая дверь или внутренняя стена, иначе ставим чистый дневной градиент за окном
    ext_found = False
    for z in (selectable_zones or []):
        if z.get("is_exterior") and isinstance(z.get("bbox_norm"), list) and len(z["bbox_norm"]) == 4:
            v_i = int(z.get("view_idx", 0))
            if 0 <= v_i < len(views_list):
                v_arr = np.array(views_list[v_i]["image"].convert("RGB"))
                vh, vw = v_arr.shape[:2]
                b = z["bbox_norm"]
                x1, y1 = max(0, int(b[0] * vw)), max(0, int(b[1] * vh))
                x2, y2 = min(vw, int(b[2] * vw)), min(vh, int(b[3] * vh))
                if (x2 - x1) >= 24 and (y2 - y1) >= 24:
                    crop_rgb = v_arr[y1:y2, x1:x2]
                    c32 = crop_rgb.astype(np.float32)
                    luma = float(c32.mean())
                    mr, mg, mb = float(c32[:, :, 0].mean()), float(c32[:, :, 1].mean()), float(c32[:, :, 2].mean())
                    is_flat_white_wall = (abs(mr - mb) < 12.0 and abs(mg - mr) < 12.0 and float(c32.std()) < 26.0)
                    has_sky_tint = (mb > mr + 6.0 and luma >= 145.0)
                    has_foliage = (mg > mr + 10.0 and mg > mb + 6.0 and luma >= 95.0)
                    if (has_sky_tint or has_foliage) and not is_flat_white_wall:
                        ext_crop = Image.fromarray(crop_rgb)
                        textures["exterior_tex_url"] = _img_to_data_url(ext_crop, max_side=512)
                        ext_found = True
                        break
    if not ext_found:
        textures["exterior_tex_url"] = _make_sky_exterior_data_url()

    return textures


def _try_opencv_stitch(rgb_frames: list[np.ndarray], band_h: int) -> np.ndarray | None:
    """Пытается сшить перекрывающиеся ракурсы через OpenCV Stitcher(PANORAMA)."""
    if len(rgb_frames) < 3:
        return None
    try:
        bgr_small = []
        for rgb in rgb_frames:
            h, w = rgb.shape[:2]
            sc = min(1.0, 480.0 / max(w, h))
            bgr = cv2.cvtColor(
                cv2.resize(rgb, (max(64, int(w * sc)), max(64, int(h * sc))), interpolation=cv2.INTER_AREA),
                cv2.COLOR_RGB2BGR,
            )
            bgr_small.append(bgr)

        stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
        status, pano_bgr = stitcher.stitch(bgr_small)
        if status != cv2.Stitcher_OK or pano_bgr is None:
            return None

        single_w = bgr_small[0].shape[1]
        if pano_bgr.shape[1] < int(single_w * 1.25):
            return None

        # Заполняем чёрные треугольные поля по краям сшивки
        gray = cv2.cvtColor(pano_bgr, cv2.COLOR_BGR2GRAY)
        black_mask = (gray < 6).astype(np.uint8) * 255
        if black_mask.mean() > 0.002:
            black_mask = cv2.dilate(black_mask, np.ones((5, 5), np.uint8), iterations=1)
            pano_bgr = cv2.inpaint(pano_bgr, black_mask, 5, cv2.INPAINT_TELEA)

        pano_rgb = cv2.cvtColor(pano_bgr, cv2.COLOR_BGR2RGB)
        new_w = max(pano_rgb.shape[1], int(round(pano_rgb.shape[1] * (band_h / max(1, pano_rgb.shape[0])))))
        return cv2.resize(pano_rgb, (new_w, band_h), interpolation=cv2.INTER_LANCZOS4)
    except Exception:
        return None


def _fill_ceiling_and_floor(
    wall_strip: np.ndarray,
    pano_w: int = 1536,
    pano_h: int = 768,
    band_top: float = 0.18,
    band_bot: float = 0.82,
) -> np.ndarray:
    """Строит полную equirectangular 2:1 (360x180) текстуру: стены в центре, плавный потолок сверху и пол снизу."""
    y0 = int(round(pano_h * band_top))
    y1 = int(round(pano_h * band_bot))
    band_h = max(32, y1 - y0)

    strip_resized = cv2.resize(wall_strip, (pano_w, band_h), interpolation=cv2.INTER_LANCZOS4)
    canvas = np.zeros((pano_h, pano_w, 3), dtype=np.uint8)
    canvas[y0:y1, :] = strip_resized

    # Верх: потолок (плавный переход от верхней кромки стен к медианному цвету потолка)
    top_edge = strip_resized[:max(4, band_h // 14), :, :].astype(np.float32)
    top_mean_row = top_edge.mean(axis=0, keepdims=True)  # (1, W, 3)
    ceil_col = np.median(top_mean_row, axis=(0, 1))
    if y0 > 0:
        t_vals = np.linspace(1.0, 0.0, y0, dtype=np.float32)[:, None, None]  # 1 у полюса -> 0 у стены
        top_fill = top_mean_row * (1.0 - t_vals * 0.75) + ceil_col[None, None, :] * (t_vals * 0.75)
        top_u8 = np.clip(top_fill, 0, 255).astype(np.uint8)
        canvas[:y0, :] = cv2.GaussianBlur(top_u8, (41, 15), 0)

    # Низ: пол (плавный переход от нижней кромки стен к медианному цвету пола)
    bot_h = pano_h - y1
    if bot_h > 0:
        bot_edge = strip_resized[-max(4, band_h // 12):, :, :].astype(np.float32)
        bot_mean_row = bot_edge.mean(axis=0, keepdims=True)
        floor_col = np.median(bot_mean_row, axis=(0, 1))
        b_vals = np.linspace(0.0, 1.0, bot_h, dtype=np.float32)[:, None, None]
        bot_fill = bot_mean_row * (1.0 - b_vals * 0.70) + floor_col[None, None, :] * (b_vals * 0.70)
        bot_u8 = np.clip(bot_fill, 0, 255).astype(np.uint8)
        canvas[y1:, :] = cv2.GaussianBlur(bot_u8, (35, 13), 0)

    # Лёгкое размытие самих стыков y0 и y1 (4 px)
    for seam_y in (y0, y1):
        ya, yb = max(0, seam_y - 4), min(pano_h, seam_y + 4)
        if yb > ya + 2:
            canvas[ya:yb, :] = cv2.GaussianBlur(canvas[ya:yb, :], (9, 5), 0)

    return canvas


def build_room_panorama(
    views: list[dict] | list[Image.Image],
    pano_w: int = 1536,
    pano_h: int = 768,
    depth_cols: int = 96,
    depth_rows: int = 48,
) -> dict | None:
    """
    Собирает замкнутую 360° equirectangular-панораму комнаты из 1–N сгенерированных ракурсов
    (через OpenCV Stitcher при наличии перекрытий либо через мягкую круговую склейку с заполнением потолка/пола).
    Возвращает словарь с `image_url`, `depth_grid`, `view_uv_bounds`, `method`.
    """
    norm_views: list[dict] = []
    for idx, v in enumerate(views or []):
        img = v.get("image") if isinstance(v, dict) else v
        if img is None:
            continue
        norm_views.append({
            "view_idx": int(v.get("view_idx", idx)) if isinstance(v, dict) else idx,
            "angle_deg": float(v.get("angle_deg", idx * 90.0)) if isinstance(v, dict) else float(idx * 90.0),
            "image": img.convert("RGB"),
            "depth": v.get("depth") if isinstance(v, dict) else None,
        })

    if not norm_views:
        return None

    # Сортируем по углу обзора (если заданы углы с видео/фото)
    norm_views.sort(key=lambda x: (x["angle_deg"], x["view_idx"]))

    band_top, band_bot = 0.18, 0.82
    y0 = int(round(pano_h * band_top))
    y1 = int(round(pano_h * band_bot))
    band_h = max(32, y1 - y0)

    rgb_list = [np.array(nv["image"]) for nv in norm_views]
    depth_list = [
        np.array(nv["depth"].convert("L")) if nv["depth"] is not None else np.full((nv["image"].height, nv["image"].width), 128, dtype=np.uint8)
        for nv in norm_views
    ]

    view_uv_bounds: list[dict] = []
    method = "circular_blend"
    wall_strip = None
    depth_strip = np.full((band_h, pano_w), 128, dtype=np.uint8)

    # 1) Пробуем честную сшивку OpenCV Stitcher при 3+ ракурсах
    stitched = _try_opencv_stitch(rgb_list, band_h=band_h)
    if stitched is not None:
        method = "opencv_stitcher"
        sw = stitched.shape[1]
        # Если сшивка не замкнула 360° полностью, делаем плавный круговой мост по краям
        wall_strip = cv2.resize(stitched, (pano_w, band_h), interpolation=cv2.INTER_LANCZOS4)
        seam_w = min(48, pano_w // 12)
        left_part = wall_strip[:, :seam_w].astype(np.float32)
        right_part = wall_strip[:, -seam_w:].astype(np.float32)
        alpha = np.linspace(0.0, 1.0, seam_w, dtype=np.float32)[None, :, None]
        blended_seam = left_part * alpha + right_part * (1.0 - alpha)
        wall_strip[:, :seam_w] = np.clip(blended_seam * 0.5 + left_part * 0.5, 0, 255).astype(np.uint8)
        wall_strip[:, -seam_w:] = np.clip(blended_seam * 0.5 + right_part * 0.5, 0, 255).astype(np.uint8)

        # Определяем положение каждого ракурса внутри сшитой ленты
        strip_gray = cv2.cvtColor(cv2.resize(wall_strip, (256, 64)), cv2.COLOR_RGB2GRAY)
        n_v = len(norm_views)
        slot_w = 1.0 / n_v
        for i, nv in enumerate(norm_views):
            t_w = max(24, int(round(256 / max(2, n_v))))
            tpl = cv2.cvtColor(cv2.resize(rgb_list[i], (t_w, 64)), cv2.COLOR_RGB2GRAY)
            try:
                res = cv2.matchTemplate(strip_gray, tpl, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                if max_val > 0.25:
                    u_s = max(0.0, min(1.0 - t_w / 256.0, max_loc[0] / 256.0))
                    u_e = min(1.0, u_s + t_w / 256.0)
                else:
                    u_s, u_e = i * slot_w, (i + 1) * slot_w
            except Exception:
                u_s, u_e = i * slot_w, (i + 1) * slot_w
            view_uv_bounds.append({
                "view_idx": nv["view_idx"],
                "u_start": round(u_s, 4),
                "u_end": round(u_e, 4),
                "v_start": band_top,
                "v_end": band_bot,
            })
            x_a = int(round(u_s * pano_w))
            x_b = max(x_a + 4, int(round(u_e * pano_w)))
            depth_strip[:, x_a:x_b] = cv2.resize(depth_list[i], (x_b - x_a, band_h), interpolation=cv2.INTER_LINEAR)

    # 2) Одиночный ракурс: центральный чёткий сектор + мягкое зеркальное продолжение (без чёрных пустот!)
    elif len(norm_views) == 1:
        method = "single_view_360"
        u_start, u_end = 0.22, 0.78
        x_a = int(round(pano_w * u_start))
        x_b = int(round(pano_w * u_end))
        center_w = x_b - x_a
        main_resized = cv2.resize(rgb_list[0], (center_w, band_h), interpolation=cv2.INTER_LANCZOS4)

        wall_strip = np.zeros((band_h, pano_w, 3), dtype=np.uint8)
        wall_strip[:, x_a:x_b] = main_resized

        # Заполняем левый и правый бока зеркально + мягким размытием в интерьерный тон
        left_w = x_a
        right_w = pano_w - x_b
        if left_w > 0:
            mir_left = np.fliplr(main_resized[:, :min(center_w, left_w)])
            mir_left = cv2.resize(mir_left, (left_w, band_h), interpolation=cv2.INTER_LINEAR)
            wall_strip[:, :x_a] = cv2.GaussianBlur(mir_left, (29, 15), 0)
        if right_w > 0:
            mir_right = np.fliplr(main_resized[:, -min(center_w, right_w):])
            mir_right = cv2.resize(mir_right, (right_w, band_h), interpolation=cv2.INTER_LINEAR)
            wall_strip[:, x_b:] = cv2.GaussianBlur(mir_right, (29, 15), 0)

        # Замыкаем тыльную границу u=0 / u=1 плавным блендом
        back_seam = min(64, left_w // 2, right_w // 2)
        if back_seam > 4:
            lp = wall_strip[:, :back_seam].astype(np.float32)
            rp = wall_strip[:, -back_seam:].astype(np.float32)
            avg_back = (lp + rp) * 0.5
            alpha = np.linspace(0.0, 1.0, back_seam, dtype=np.float32)[None, :, None]
            wall_strip[:, :back_seam] = np.clip(avg_back * (1.0 - alpha) + lp * alpha, 0, 255).astype(np.uint8)
            wall_strip[:, -back_seam:] = np.clip(rp * (1.0 - alpha) + avg_back * alpha, 0, 255).astype(np.uint8)

        d_main = cv2.resize(depth_list[0], (center_w, band_h), interpolation=cv2.INTER_LINEAR)
        depth_strip[:, x_a:x_b] = d_main
        if left_w > 0:
            depth_strip[:, :x_a] = cv2.resize(np.fliplr(d_main), (left_w, band_h))
        if right_w > 0:
            depth_strip[:, x_b:] = cv2.resize(np.fliplr(d_main), (right_w, band_h))

        view_uv_bounds.append({
            "view_idx": norm_views[0]["view_idx"],
            "u_start": u_start,
            "u_end": u_end,
            "v_start": band_top,
            "v_end": band_bot,
        })

    # 3) Несколько ракурсов (2–N): круговая склейка с выравниванием яркости и мягким нахлёстом
    else:
        n_v = len(norm_views)
        overlap_px = min(48, max(16, pano_w // (n_v * 6)))
        total_with_overlaps = pano_w + n_v * overlap_px
        tile_w = max(64, total_with_overlaps // n_v)

        tiles_rgb = []
        tiles_d = []
        ref_luma = float(cv2.cvtColor(rgb_list[0], cv2.COLOR_RGB2GRAY).mean())
        for i in range(n_v):
            t_rgb = cv2.resize(rgb_list[i], (tile_w, band_h), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
            cur_luma = max(20.0, float(cv2.cvtColor(t_rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY).mean()))
            gain = max(0.84, min(1.18, ref_luma / cur_luma))
            t_rgb = np.clip(t_rgb * gain, 0, 255)
            tiles_rgb.append(t_rgb)
            tiles_d.append(cv2.resize(depth_list[i], (tile_w, band_h), interpolation=cv2.INTER_LINEAR).astype(np.float32))

        acc_rgb = np.zeros((band_h, pano_w, 3), dtype=np.float32)
        acc_d = np.zeros((band_h, pano_w), dtype=np.float32)
        acc_w = np.zeros((band_h, pano_w, 1), dtype=np.float32)

        step_x = pano_w / float(n_v)
        # 1D-вес (трапеция с плавными краями длиной overlap_px)
        w1d = np.ones(tile_w, dtype=np.float32)
        ramp = np.linspace(0.05, 1.0, overlap_px, dtype=np.float32)
        w1d[:overlap_px] = ramp
        w1d[-overlap_px:] = ramp[::-1]
        w2d = w1d[None, :, None]

        for i in range(n_v):
            start_x = int(round(i * step_x))
            xs = (np.arange(tile_w) + start_x) % pano_w
            acc_rgb[:, xs, :] += tiles_rgb[i] * w2d
            acc_d[:, xs] += tiles_d[i] * w1d[None, :]
            acc_w[:, xs, :] += w2d

            u_s = round((start_x % pano_w) / float(pano_w), 4)
            u_e = round(min(1.0, ((start_x % pano_w) + step_x) / float(pano_w)), 4)
            if u_e <= u_s:
                u_e = 1.0
            view_uv_bounds.append({
                "view_idx": norm_views[i]["view_idx"],
                "u_start": u_s,
                "u_end": u_e,
                "v_start": band_top,
                "v_end": band_bot,
            })

        acc_w = np.maximum(acc_w, 1e-4)
        wall_strip = np.clip(acc_rgb / acc_w, 0, 255).astype(np.uint8)
        depth_strip = np.clip(acc_d / acc_w[:, :, 0], 0, 255).astype(np.uint8)

    full_pano = _fill_ceiling_and_floor(
        wall_strip, pano_w=pano_w, pano_h=pano_h, band_top=band_top, band_bot=band_bot
    )

    # Полная сферическая карта глубины (с мягким сглаживанием, без острых разрывов)
    full_depth = np.full((pano_h, pano_w), 140, dtype=np.uint8)
    full_depth[y0:y1, :] = cv2.GaussianBlur(depth_strip, (21, 15), 0)
    full_depth = cv2.GaussianBlur(full_depth, (15, 15), 0)
    depth_small = cv2.resize(full_depth, (depth_cols, depth_rows), interpolation=cv2.INTER_AREA)

    return {
        "image_url": _img_to_data_url(Image.fromarray(full_pano), max_side=pano_w),
        "width": pano_w,
        "height": pano_h,
        "band_top": band_top,
        "band_bot": band_bot,
        "depth_cols": depth_cols,
        "depth_rows": depth_rows,
        "depth_grid": [int(v) for v in depth_small.flatten()],
        "view_uv_bounds": view_uv_bounds,
        "method": method,
    }


def build_viewer_payload(
    layout_spec: dict,
    views: list[dict] | None = None,
    selectable_zones: list[dict] | None = None,
    active_view_idx: int = 0,
    depth_cols: int = 64,
    depth_rows: int = 48,
    clean_bg_image: Image.Image | None = None,
) -> dict:
    """
    Формирует JSON-сериализуемый payload для двустороннего 3D-компонента:
      - spec: габариты, палитра и мебель комнаты
      - views: все выбранные ракурсы с data URL картинки и сеткой глубины
      - panorama: замкнутая 360°-панорама комнаты (без чёрных пустот) + маппинг на view_idx
      - room_textures: текстуры пола, стен и экстерьера с реального AI-рендера
      - selectable_zones: выбираемые объекты мебели, отделки и экстерьера с bbox_norm
      - active_view_idx: индекс активного ракурса
    """
    norm_inputs: list[dict] = []
    encoded_views: list[dict] = []
    for idx, v in enumerate(views or []):
        img = v.get("image") if isinstance(v, dict) else v
        if img is None:
            continue
        depth_img = v.get("depth") if isinstance(v, dict) else None
        v_idx = int(v.get("view_idx", idx)) if isinstance(v, dict) else idx
        ang = float(v.get("angle_deg", idx * 90.0)) if isinstance(v, dict) else float(idx * 90.0)
        w, h = img.size
        norm_inputs.append({"view_idx": v_idx, "image": img, "depth": depth_img, "angle_deg": ang})
        encoded_views.append({
            "view_idx": v_idx,
            "angle_deg": ang,
            "image_url": _img_to_data_url(img, max_side=768),
            "width": int(w),
            "height": int(h),
            "depth_cols": int(depth_cols),
            "depth_rows": int(depth_rows),
            "depth_grid": _encode_depth_grid(depth_img, cols=depth_cols, rows=depth_rows),
        })

    panorama = build_room_panorama(norm_inputs) if norm_inputs else None
    room_textures = (
        _extract_room_textures(norm_inputs, selectable_zones=selectable_zones, clean_bg_image=clean_bg_image)
        if norm_inputs
        else {}
    )

    return {
        "spec": layout_spec or {},
        "views": encoded_views,
        "panorama": panorama,
        "room_textures": room_textures,
        "selectable_zones": selectable_zones or [],
        "active_view_idx": int(active_view_idx),
    }


def render_room_3d_component(
    layout_spec: dict,
    views: list[dict] | None = None,
    selectable_zones: list[dict] | None = None,
    active_view_idx: int = 0,
    height: int = 640,
    key: str = "room_3d_viewer",
) -> dict | None:
    """Собирает payload и монтирует интерактивный двусторонний 3D-компонент."""
    from modules.viewer_component import mount_room_3d_viewer

    payload = build_viewer_payload(
        layout_spec=layout_spec,
        views=views,
        selectable_zones=selectable_zones,
        active_view_idx=active_view_idx,
    )
    return mount_room_3d_viewer(payload=payload, height=height, key=key)


def build_room_3d_html(
    layout_spec: dict,
    views: list[dict] | None = None,
    show_render_projections: bool = True,
) -> str:
    """
    Собирает самодостаточный HTML+JS код интерактивной 3D-комнаты для st.components.v1.html.
    """
    three_js_code = _load_three_js_inline()
    three_script_tag = (
        f"<script>{three_js_code}</script>"
        if three_js_code
        else '<script src="https://cdn.jsdelivr.net/npm/three@0.147.0/build/three.min.js"></script>'
    )

    render_urls = []
    if show_render_projections and views:
        for v in views[:3]:
            img = v.get("image") if isinstance(v, dict) else v
            if img is not None:
                render_urls.append(_img_to_data_url(img))

    payload = json.dumps({
        "spec": layout_spec,
        "renders": render_urls,
    }, ensure_ascii=False)

    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8"/>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', Arial, sans-serif; }}
  body {{ overflow: hidden; background: #0f172a; color: #f8fafc; }}
  #container {{ width: 100vw; height: 100vh; position: relative; cursor: grab; }}
  #container:active {{ cursor: grabbing; }}
  .hud-top {{
    position: absolute; top: 12px; left: 12px; right: 12px;
    display: flex; justify-content: space-between; align-items: center; gap: 10px;
    pointer-events: none; z-index: 10; flex-wrap: wrap;
  }}
  .hud-card {{
    background: rgba(15, 23, 42, 0.80); backdrop-filter: blur(8px);
    border: 1px solid rgba(148, 163, 184, 0.28); border-radius: 10px;
    padding: 8px 12px; pointer-events: auto; display: flex; gap: 8px; align-items: center; flex-wrap: wrap;
  }}
  .hud-title {{ font-size: 13px; font-weight: 700; color: #f8fafc; }}
  .hud-sub {{ font-size: 11px; color: #cbd5e1; }}
  .btn {{
    background: #1e293b; color: #e2e8f0; border: 1px solid #475569;
    border-radius: 7px; padding: 6px 11px; font-size: 12px; font-weight: 600;
    cursor: pointer; transition: 0.15s;
  }}
  .btn:hover {{ background: #334155; border-color: #94a3b8; }}
  .btn.active {{ background: #0284c7; border-color: #38bdf8; color: #fff; }}
  .hud-bottom {{
    position: absolute; bottom: 12px; left: 12px; right: 12px;
    display: flex; justify-content: space-between; align-items: flex-end; pointer-events: none; z-index: 10;
  }}
  .dpad {{
    display: grid; grid-template-columns: repeat(3, 34px); grid-template-rows: repeat(2, 34px);
    gap: 4px; pointer-events: auto; background: rgba(15, 23, 42, 0.72);
    padding: 6px; border-radius: 10px; border: 1px solid rgba(148, 163, 184, 0.25);
  }}
  .dpad button {{
    background: #1e293b; color: #f8fafc; border: 1px solid #475569; border-radius: 6px;
    font-size: 14px; font-weight: bold; cursor: pointer;
  }}
  .dpad button:active {{ background: #0284c7; }}
  .legend {{
    background: rgba(15, 23, 42, 0.75); border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 8px; padding: 7px 11px; font-size: 11px; color: #cbd5e1;
  }}
</style>
</head>
<body>
<div id="container"></div>
<div class="hud-top">
  <div class="hud-card">
    <div>
      <div class="hud-title" id="roomTitle">3D-Просмотр интерьера</div>
      <div class="hud-sub" id="roomSub"></div>
    </div>
  </div>
  <div class="hud-card">
    <button class="btn active" id="btnInside">👁️ Внутри (360°)</button>
    <button class="btn" id="btnOrbit">🏠 Сверху (3D-план)</button>
    <button class="btn active" id="btnPanels">🖼️ Проекции AI-рендеров</button>
    <button class="btn" id="btnReset">🔄 Центр</button>
  </div>
</div>
<div class="hud-bottom">
  <div class="legend">
    <b>Управление:</b> зажмите левую кнопку мыши и вращайте обзор на 360° • колёсико — зум • <b>W/A/S/D</b> или стрелки — перемещение внутри комнаты
  </div>
  <div class="dpad">
    <div></div><button id="mvF">▲</button><div></div>
    <button id="mvL">◀</button><button id="mvB">▼</button><button id="mvR">▶</button>
  </div>
</div>

{three_script_tag}
<script>
(function() {{
  const DATA = {payload};
  const spec = DATA.spec;
  const renders = DATA.renders || [];

  const W = Math.max(1.5, Number(spec.width_m || 2.4));
  const L = Math.max(1.5, Number(spec.length_m || 4.5));
  const H = Number(spec.height_m || 2.7);

  document.getElementById('roomTitle').textContent = `${{spec.style}} • ${{spec.room_type}}`;
  document.getElementById('roomSub').textContent = `${{W.toFixed(2)}} × ${{L.toFixed(2)}} × ${{H.toFixed(2)}} м (${{spec.area_m2}} м²) • Бюджет: ${{spec.total_str || '—'}}`;

  const container = document.getElementById('container');
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0f172a);

  const camera = new THREE.PerspectiveCamera(68, container.clientWidth / container.clientHeight, 0.05, 50);
  const renderer = new THREE.WebGLRenderer({{ antialias: true }});
  renderer.setSize(container.clientWidth, container.clientHeight);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.shadowMap.enabled = true;
  container.appendChild(renderer.domElement);

  // Освещение
  scene.add(new THREE.AmbientLight(0xffffff, 0.65));
  const ceilingLight1 = new THREE.PointLight(0xfff5e4, 0.75, 14);
  ceilingLight1.position.set(0, H - 0.25, -L * 0.22);
  ceilingLight1.castShadow = true;
  scene.add(ceilingLight1);

  const ceilingLight2 = new THREE.PointLight(0xfff5e4, 0.55, 12);
  ceilingLight2.position.set(0, H - 0.25, L * 0.22);
  scene.add(ceilingLight2);

  const sunLight = new THREE.DirectionalLight(0xeef6ff, 0.55);
  sunLight.position.set(3, 4, 2);
  scene.add(sunLight);

  // Процедурная текстура пола
  function makeFloorTexture(hex) {{
    const c = document.createElement('canvas');
    c.width = 512; c.height = 512;
    const ctx = c.getContext('2d');
    ctx.fillStyle = hex || '#D5B08C';
    ctx.fillRect(0, 0, 512, 512);
    ctx.strokeStyle = 'rgba(0,0,0,0.12)';
    ctx.lineWidth = 2;
    for (let y = 0; y < 512; y += 64) {{
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(512, y); ctx.stroke();
      const off = (y / 64) % 2 === 0 ? 0 : 128;
      for (let x = off; x < 512; x += 256) {{
        ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x, y + 64); ctx.stroke();
      }}
    }}
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = THREE.RepeatWrapping; tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(Math.max(1, W / 1.4), Math.max(1, L / 1.4));
    return tex;
  }}

  const floorMat = new THREE.MeshStandardMaterial({{ map: makeFloorTexture(spec.floor_hex), roughness: 0.65 }});
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(W, L), floorMat);
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  scene.add(floor);

  // Потолок (скрывается в режиме "Сверху")
  const ceilingMat = new THREE.MeshStandardMaterial({{ color: 0xf8fafc, roughness: 0.9, side: THREE.DoubleSide }});
  const ceiling = new THREE.Mesh(new THREE.PlaneGeometry(W, L), ceilingMat);
  ceiling.rotation.x = Math.PI / 2;
  ceiling.position.y = H;
  scene.add(ceiling);

  // Светильники на потолке
  [ -L * 0.22, L * 0.22 ].forEach(lz => {{
    const lamp = new THREE.Mesh(
      new THREE.CylinderGeometry(0.14, 0.14, 0.04, 24),
      new THREE.MeshBasicMaterial({{ color: 0xfff8dc }})
    );
    lamp.position.set(0, H - 0.02, lz);
    ceiling.add(new THREE.Object3D());
    scene.add(lamp);
  }});

  // Вспомогательная функция постройки стены с опциональным окном или дверью
  const wallMat = new THREE.MeshStandardMaterial({{ color: spec.wall_hex || '#F4F4F0', roughness: 0.85, side: THREE.DoubleSide }});
  const trimMat = new THREE.MeshStandardMaterial({{ color: 0xffffff, roughness: 0.5 }});
  const frameMat = new THREE.MeshStandardMaterial({{ color: 0x334155, roughness: 0.4 }});
  const glassMat = new THREE.MeshPhysicalMaterial({{ color: 0xbfe6ff, transparent: true, opacity: 0.35, roughness: 0.1 }});

  function buildWall(sideName) {{
    const isHorizontal = (sideName === 'Сверху' || sideName === 'Снизу');
    const wallLen = isHorizontal ? W : L;
    const grp = new THREE.Group();

    const isWin = (spec.window_wall === sideName);
    const isDoor = (spec.door_wall === sideName);

    if (isWin) {{
      const winRatio = spec.panoramic_window ? 0.82 : 0.55;
      const winW = wallLen * winRatio;
      const sideW = (wallLen - winW) / 2;
      const sillH = 0.82;
      const topH = 0.38;
      const winH = H - sillH - topH;

      // Подоконная часть
      const bottomWall = new THREE.Mesh(new THREE.BoxGeometry(wallLen, sillH, 0.12), wallMat);
      bottomWall.position.set(0, sillH / 2, 0);
      grp.add(bottomWall);
      // Перемычка сверху
      const topWall = new THREE.Mesh(new THREE.BoxGeometry(wallLen, topH, 0.12), wallMat);
      topWall.position.set(0, H - topH / 2, 0);
      grp.add(topWall);
      // Боковые простенки
      if (sideW > 0.03) {{
        [-1, 1].forEach(dir => {{
          const sw = new THREE.Mesh(new THREE.BoxGeometry(sideW, winH, 0.12), wallMat);
          sw.position.set(dir * (winW / 2 + sideW / 2), sillH + winH / 2, 0);
          grp.add(sw);
        }});
      }}
      // Стеклопакет и рама + светлое небо снаружи
      const sky = new THREE.Mesh(new THREE.PlaneGeometry(winW, winH), new THREE.MeshBasicMaterial({{ color: 0xdbeafe, side: THREE.DoubleSide }}));
      sky.position.set(0, sillH + winH / 2, -0.06);
      grp.add(sky);
      const glass = new THREE.Mesh(new THREE.PlaneGeometry(winW, winH), glassMat);
      glass.position.set(0, sillH + winH / 2, 0.01);
      grp.add(glass);
      // Подоконник
      const sill = new THREE.Mesh(new THREE.BoxGeometry(winW + 0.08, 0.04, 0.22), trimMat);
      sill.position.set(0, sillH + 0.02, 0.04);
      grp.add(sill);
      // Вертикальные импосты окна
      const panes = spec.panoramic_window ? 3 : 2;
      for (let p = 0; p <= panes; p++) {{
        const imp = new THREE.Mesh(new THREE.BoxGeometry(0.045, winH, 0.08), trimMat);
        imp.position.set(-winW / 2 + (winW / panes) * p, sillH + winH / 2, 0.02);
        grp.add(imp);
      }}
    }} else if (isDoor) {{
      const doorW = 0.85;
      const doorH = 2.08;
      const sideW = Math.max(0.05, (wallLen - doorW) / 2);
      const topWall = new THREE.Mesh(new THREE.BoxGeometry(wallLen, H - doorH, 0.12), wallMat);
      topWall.position.set(0, doorH + (H - doorH) / 2, 0);
      grp.add(topWall);
      [-1, 1].forEach(dir => {{
        const sw = new THREE.Mesh(new THREE.BoxGeometry(sideW, doorH, 0.12), wallMat);
        sw.position.set(dir * (doorW / 2 + sideW / 2), doorH / 2, 0);
        grp.add(sw);
      }});
      const doorLeaf = new THREE.Mesh(new THREE.BoxGeometry(doorW - 0.04, doorH - 0.03, 0.05), frameMat);
      doorLeaf.position.set(0, doorH / 2, 0.02);
      grp.add(doorLeaf);
    }} else {{
      const fullWall = new THREE.Mesh(new THREE.BoxGeometry(wallLen, H, 0.12), wallMat);
      fullWall.position.set(0, H / 2, 0);
      grp.add(fullWall);
    }}

    // Плинтус
    const baseboard = new THREE.Mesh(new THREE.BoxGeometry(wallLen, 0.08, 0.14), trimMat);
    baseboard.position.set(0, 0.04, 0);
    grp.add(baseboard);

    if (sideName === 'Сверху') {{ grp.position.set(0, 0, -L / 2); }}
    else if (sideName === 'Снизу') {{ grp.position.set(0, 0, L / 2); grp.rotation.y = Math.PI; }}
    else if (sideName === 'Слева') {{ grp.position.set(-W / 2, 0, 0); grp.rotation.y = Math.PI / 2; }}
    else {{ grp.position.set(W / 2, 0, 0); grp.rotation.y = -Math.PI / 2; }}

    scene.add(grp);
  }}

  ['Сверху', 'Снизу', 'Слева', 'Справа'].forEach(buildWall);

  // Построение 3D-мебели строго по координатам layout_spec
  function addFurnitureItem(item) {{
    const cx = (item.x_m + item.w_m / 2) - W / 2;
    const cz = (item.y_m + item.l_m / 2) - L / 2;
    const fw = item.w_m;
    const fd = item.l_m;
    const kind = item.kind || 'rect';
    const col = item.color || spec.accent_hex || '#64748B';
    const mainMat = new THREE.MeshStandardMaterial({{ color: col, roughness: 0.72 }});
    const darkMat = new THREE.MeshStandardMaterial({{ color: 0x1e293b, roughness: 0.5 }});
    const woodMat = new THREE.MeshStandardMaterial({{ color: spec.floor_hex || '#C89F74', roughness: 0.55 }});
    const lightMat = new THREE.MeshStandardMaterial({{ color: 0xf1f5f9, roughness: 0.65 }});

    const g = new THREE.Group();
    g.position.set(cx, 0, cz);

    if (kind === 'rug') {{
      const rug = new THREE.Mesh(new THREE.BoxGeometry(fw, 0.015, fd), mainMat);
      rug.position.y = 0.01;
      g.add(rug);
    }} else if (kind === 'sofa') {{
      const base = new THREE.Mesh(new THREE.BoxGeometry(fw, 0.42, fd), mainMat);
      base.position.y = 0.22;
      g.add(base);
      if (fw >= fd) {{
        const back = new THREE.Mesh(new THREE.BoxGeometry(fw, 0.42, fd * 0.22), mainMat);
        back.position.set(0, 0.58, -fd * 0.39);
        g.add(back);
        [-1, 1].forEach(d => {{
          const arm = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.28, fd), mainMat);
          arm.position.set(d * (fw / 2 - 0.07), 0.48, 0);
          g.add(arm);
        }});
      }} else {{
        const back = new THREE.Mesh(new THREE.BoxGeometry(fw * 0.22, 0.42, fd), mainMat);
        back.position.set(-fw * 0.39, 0.58, 0);
        g.add(back);
      }}
    }} else if (kind === 'armchair') {{
      const seat = new THREE.Mesh(new THREE.BoxGeometry(fw, 0.42, fd), mainMat);
      seat.position.y = 0.22;
      g.add(seat);
      const back = new THREE.Mesh(new THREE.BoxGeometry(fw, 0.40, fd * 0.22), mainMat);
      back.position.set(0, 0.55, -fd * 0.38);
      g.add(back);
    }} else if (kind === 'pouf') {{
      const r = Math.min(fw, fd) * 0.48;
      const pouf = new THREE.Mesh(new THREE.CylinderGeometry(r, r * 1.04, 0.38, 28), mainMat);
      pouf.position.y = 0.19;
      g.add(pouf);
    }} else if (kind === 'coffee_table' || kind === 'dining_table' || kind === 'desk') {{
      const th = kind === 'coffee_table' ? 0.46 : 0.75;
      const top = new THREE.Mesh(new THREE.BoxGeometry(fw, 0.05, fd), woodMat);
      top.position.y = th;
      g.add(top);
      [[-1,-1],[1,-1],[-1,1],[1,1]].forEach(([sx, sz]) => {{
        const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.02, th, 10), darkMat);
        leg.position.set(sx * (fw / 2 - 0.06), th / 2, sz * (fd / 2 - 0.06));
        g.add(leg);
      }});
    }} else if (kind === 'cabinet' || kind === 'bookshelf' || kind === 'tv_console' || kind === 'kitchen' || kind === 'vanity') {{
      const ch = kind === 'cabinet' ? 2.20 : (kind === 'bookshelf' ? 1.95 : (kind === 'tv_console' ? 0.52 : 0.88));
      const box = new THREE.Mesh(new THREE.BoxGeometry(fw, ch, fd), mainMat);
      box.position.y = ch / 2;
      g.add(box);
      if (kind === 'tv_console') {{
        const tv = new THREE.Mesh(new THREE.BoxGeometry(fw * 0.72, 0.62, 0.05), darkMat);
        tv.position.set(0, ch + 0.42, 0);
        g.add(tv);
      }}
    }} else if (kind === 'bed') {{
      const frame = new THREE.Mesh(new THREE.BoxGeometry(fw, 0.35, fd), mainMat);
      frame.position.y = 0.20;
      g.add(frame);
      const matt = new THREE.Mesh(new THREE.BoxGeometry(fw * 0.94, 0.18, fd * 0.92), lightMat);
      matt.position.y = 0.44;
      g.add(matt);
      const head = new THREE.Mesh(new THREE.BoxGeometry(fw, 0.95, 0.10), mainMat);
      head.position.set(0, 0.55, -fd / 2 + 0.05);
      g.add(head);
    }} else if (kind === 'plant') {{
      const pot = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.12, 0.34, 16), darkMat);
      pot.position.y = 0.17;
      g.add(pot);
      const foliage = new THREE.Mesh(new THREE.DodecahedronGeometry(0.28, 1), new THREE.MeshStandardMaterial({{ color: 0x15803d, roughness: 0.8 }}));
      foliage.position.y = 0.58;
      g.add(foliage);
    }} else if (kind === 'lamp') {{
      const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.02, 1.55, 10), darkMat);
      pole.position.y = 0.78;
      g.add(pole);
      const shade = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.22, 0.28, 18), new THREE.MeshBasicMaterial({{ color: 0xfef3c7 }}));
      shade.position.y = 1.60;
      g.add(shade);
    }} else {{
      const box = new THREE.Mesh(new THREE.BoxGeometry(fw, 0.70, fd), mainMat);
      box.position.y = 0.35;
      g.add(box);
    }}

    scene.add(g);
  }}

  (spec.items || []).forEach(addFurnitureItem);

  // Проекционные панели сгенерированных AI-рендеров (показывают реальные рендеры всех ракурсов в 3D-пространстве)
  const panelsGroup = new THREE.Group();
  const panelSpots = [
    {{ x: 0, y: 1.48, z: -L / 2 + 0.09, ry: 0 }},
    {{ x: 0, y: 1.48, z: L / 2 - 0.09, ry: Math.PI }},
    {{ x: -W / 2 + 0.09, y: 1.48, z: 0, ry: Math.PI / 2 }},
  ];
  renders.forEach((dataUrl, idx) => {{
    if (idx >= panelSpots.length) return;
    const spot = panelSpots[idx];
    const tex = new THREE.TextureLoader().load(dataUrl);
    const pw = Math.min(1.45, (idx < 2 ? W : L) * 0.55);
    const ph = pw * 0.72;
    const frame = new THREE.Mesh(
      new THREE.BoxGeometry(pw + 0.06, ph + 0.06, 0.025),
      new THREE.MeshStandardMaterial({{ color: 0x0f172a, roughness: 0.4 }})
    );
    const pic = new THREE.Mesh(
      new THREE.PlaneGeometry(pw, ph),
      new THREE.MeshBasicMaterial({{ map: tex }})
    );
    pic.position.z = 0.015;
    frame.add(pic);
    frame.position.set(spot.x, spot.y, spot.z);
    frame.rotation.y = spot.ry;
    panelsGroup.add(frame);
  }});
  scene.add(panelsGroup);

  // Состояние камеры: 'inside' (от 1-го лица на уровне глаз 1.6м) или 'orbit' (сверху)
  let viewMode = 'inside';
  let posX = 0, posY = 1.60, posZ = L * 0.25;
  let yaw = 0, pitch = -0.08;
  let orbitTheta = 0.65, orbitPhi = 0.82, orbitDist = Math.max(W, L) * 1.45;

  function applyCamera() {{
    if (viewMode === 'inside') {{
      ceiling.visible = true;
      camera.position.set(posX, posY, posZ);
      const lookX = posX + Math.sin(yaw) * Math.cos(pitch);
      const lookY = posY + Math.sin(pitch);
      const lookZ = posZ - Math.cos(yaw) * Math.cos(pitch);
      camera.lookAt(lookX, lookY, lookZ);
    }} else {{
      ceiling.visible = false;
      camera.position.set(
        orbitDist * Math.sin(orbitPhi) * Math.sin(orbitTheta),
        orbitDist * Math.cos(orbitPhi),
        orbitDist * Math.sin(orbitPhi) * Math.cos(orbitTheta)
      );
      camera.lookAt(0, 0.6, 0);
    }}
  }}

  function moveInside(forward, strafe) {{
    if (viewMode !== 'inside') return;
    const step = 0.22;
    const nx = posX + (Math.sin(yaw) * forward + Math.cos(yaw) * strafe) * step;
    const nz = posZ + (-Math.cos(yaw) * forward + Math.sin(yaw) * strafe) * step;
    const pad = 0.28;
    posX = Math.max(-W / 2 + pad, Math.min(W / 2 - pad, nx));
    posZ = Math.max(-L / 2 + pad, Math.min(L / 2 - pad, nz));
  }}

  // Мышь и тач для 360°-осмотра
  let dragging = false, lastX = 0, lastY = 0;
  renderer.domElement.addEventListener('pointerdown', (e) => {{
    dragging = true; lastX = e.clientX; lastY = e.clientY;
  }});
  window.addEventListener('pointerup', () => {{ dragging = false; }});
  window.addEventListener('pointermove', (e) => {{
    if (!dragging) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX; lastY = e.clientY;
    if (viewMode === 'inside') {{
      yaw += dx * 0.006;
      pitch = Math.max(-1.2, Math.min(1.2, pitch + dy * 0.005));
    }} else {{
      orbitTheta -= dx * 0.008;
      orbitPhi = Math.max(0.2, Math.min(1.42, orbitPhi - dy * 0.006));
    }}
  }});

  renderer.domElement.addEventListener('wheel', (e) => {{
    e.preventDefault();
    if (viewMode === 'inside') {{
      camera.fov = Math.max(38, Math.min(95, camera.fov + e.deltaY * 0.03));
      camera.updateProjectionMatrix();
    }} else {{
      orbitDist = Math.max(2.0, Math.min(14.0, orbitDist + e.deltaY * 0.005));
    }}
  }}, {{ passive: false }});

  const keys = {{}};
  window.addEventListener('keydown', (e) => {{ keys[e.code] = true; }});
  window.addEventListener('keyup', (e) => {{ keys[e.code] = false; }});

  document.getElementById('mvF').onclick = () => moveInside(1, 0);
  document.getElementById('mvB').onclick = () => moveInside(-1, 0);
  document.getElementById('mvL').onclick = () => moveInside(0, -1);
  document.getElementById('mvR').onclick = () => moveInside(0, 1);

  document.getElementById('btnInside').onclick = () => {{
    viewMode = 'inside';
    document.getElementById('btnInside').classList.add('active');
    document.getElementById('btnOrbit').classList.remove('active');
  }};
  document.getElementById('btnOrbit').onclick = () => {{
    viewMode = 'orbit';
    document.getElementById('btnOrbit').classList.add('active');
    document.getElementById('btnInside').classList.remove('active');
  }};
  document.getElementById('btnPanels').onclick = (e) => {{
    panelsGroup.visible = !panelsGroup.visible;
    e.target.classList.toggle('active', panelsGroup.visible);
  }};
  document.getElementById('btnReset').onclick = () => {{
    posX = 0; posY = 1.60; posZ = L * 0.25; yaw = 0; pitch = -0.08;
    camera.fov = 68; camera.updateProjectionMatrix();
  }};

  window.addEventListener('resize', () => {{
    camera.aspect = container.clientWidth / container.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(container.clientWidth, container.clientHeight);
  }});

  function animate() {{
    requestAnimationFrame(animate);
    if (keys['KeyW'] || keys['ArrowUp']) moveInside(0.18, 0);
    if (keys['KeyS'] || keys['ArrowDown']) moveInside(-0.18, 0);
    if (keys['KeyA'] || keys['ArrowLeft']) moveInside(0, -0.18);
    if (keys['KeyD'] || keys['ArrowRight']) moveInside(0, 0.18);
    applyCamera();
    renderer.render(scene, camera);
  }}
  animate();
}})();
</script>
</body>
</html>
"""
