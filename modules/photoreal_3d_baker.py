"""
Последовательное 360° AI-запекание фотореалистичной 3D-сцены из технической расстановки:
  - декодирование 16-битных карт мировых расстояний (createWorldDistanceDepthMaterial),
  - точная 3D-перепроекция уже сгенерированных кадров в следующую камеру с Z-тестом окклюзий
    и формированием маски невидимых зон (warped_rgb, unseen_mask) для последовательного ControlNet Inpaint,
  - запекание 6 фотореалистичных UV-текстур коробки комнаты (floor, ceiling, wall_north/south/west/east)
    для быстрого и бесшовного отображения в WebGL (Windows + Android).
"""
from __future__ import annotations

import base64
import io
import math
from typing import Any

import cv2
import numpy as np
from PIL import Image


MAX_WORLD_DEPTH_RANGE_M = 24.0


def decode_world_depth_16bit(
    data_url_or_pil: str | Image.Image | np.ndarray | None,
    size: tuple[int, int] | None = None,
    max_range: float = MAX_WORLD_DEPTH_RANGE_M,
) -> np.ndarray | None:
    """
    Декодирует RG-закодированную 16-битную карту мировых расстояний (в метрах)
    из WebGL-шейдера createWorldDistanceDepthMaterial.
    """
    if data_url_or_pil is None:
        return None
    try:
        if isinstance(data_url_or_pil, np.ndarray):
            arr = data_url_or_pil
        elif isinstance(data_url_or_pil, Image.Image):
            arr = np.asarray(data_url_or_pil.convert("RGB"), dtype=np.uint8)
        else:
            raw = str(data_url_or_pil)
            b64 = raw.split(",", 1)[-1]
            im = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
            arr = np.asarray(im, dtype=np.uint8)

        if arr.ndim == 2:
            dist_m = (arr.astype(np.float32) / 255.0) * float(max_range)
        else:
            r = arr[..., 0].astype(np.float32)
            g = arr[..., 1].astype(np.float32)
            dist_m = ((r / 255.0) + (g / (255.0 * 255.0))) * float(max_range)

        if size is not None:
            tw, th = int(size[0]), int(size[1])
            if dist_m.shape[1] != tw or dist_m.shape[0] != th:
                dist_m = cv2.resize(dist_m, (tw, th), interpolation=cv2.INTER_NEAREST)
        return dist_m.astype(np.float32)
    except Exception:
        return None


def _camera_basis(pose: dict[str, Any] | None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Возвращает (cam_pos, fwd, right, up, fov_deg) в мировых координатах Three.js."""
    p = pose or {}
    cam = np.array([
        float(p.get("x_m", 1.5)),
        float(p.get("y_m", 1.45)),
        float(p.get("z_m", 3.4)),
    ], dtype=np.float32)
    yaw_rad = math.radians(float(p.get("yaw_deg", 0.0)))
    pitch_rad = math.radians(float(p.get("pitch_deg", -4.0)))
    fov_deg = float(p.get("fov_deg", p.get("fov_v_deg", 66.0)) or 66.0)

    fwd = np.array([
        math.cos(pitch_rad) * math.sin(yaw_rad),
        math.sin(pitch_rad),
        -math.cos(pitch_rad) * math.cos(yaw_rad),
    ], dtype=np.float32)
    fwd /= max(1e-6, float(np.linalg.norm(fwd)))
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(fwd, world_up)
    r_norm = float(np.linalg.norm(right))
    if r_norm < 1e-4:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        right /= r_norm
    up = np.cross(right, fwd)
    up /= max(1e-6, float(np.linalg.norm(up)))
    return cam, fwd, right, up, fov_deg


def warp_views_to_target_camera(
    source_views: list[dict[str, Any]],
    target_pose: dict[str, Any],
    target_world_depth: np.ndarray,
    target_preview: Image.Image | None = None,
    depth_tol_m: float = 0.085,
) -> tuple[Image.Image, Image.Image, float]:
    """
    Перепроецирует уже сгенерированные AI-кадры (source_views) в целевую камеру target_pose
    по точной 16-битной глубине сцены.
    Возвращает:
      - warped_rgb: PIL.Image (где видимые ранее зоны перенесены пиксель-в-пиксель, а слепые заполнены мягкой базой),
      - unseen_mask: PIL.Image L (0 = уже отрисовано и заблокировано, 255 = нужно дорисовать inpaint),
      - unseen_ratio: доля пикселей, которые нужно дорисовать [0..1].
    """
    th, tw = int(target_world_depth.shape[0]), int(target_world_depth.shape[1])
    cam_t, fwd_t, right_t, up_t, fov_t = _camera_basis(target_pose)
    aspect_t = tw / max(1.0, float(th))
    tan_y_t = math.tan(math.radians(fov_t * 0.5))
    tan_x_t = tan_y_t * aspect_t

    px = (np.arange(tw, dtype=np.float32) + 0.5) / float(tw)
    py = (np.arange(th, dtype=np.float32) + 0.5) / float(th)
    ndc_x = px[None, :] * 2.0 - 1.0
    ndc_y = 1.0 - py[:, None] * 2.0

    dirs_t = (
        fwd_t[None, None, :]
        + (ndc_x[:, :, None] * tan_x_t) * right_t[None, None, :]
        + (ndc_y[:, :, None] * tan_y_t) * up_t[None, None, :]
    )
    dirs_t /= np.maximum(1e-6, np.linalg.norm(dirs_t, axis=-1, keepdims=True))

    valid_t = (target_world_depth > 0.10) & (target_world_depth < (MAX_WORLD_DEPTH_RANGE_M - 1.0))
    p_world = cam_t[None, None, :] + dirs_t * target_world_depth[:, :, None]

    best_rgb = np.zeros((th, tw, 3), dtype=np.uint8)
    best_score = np.zeros((th, tw), dtype=np.float32)

    erode_k = np.ones((3, 3), dtype=np.float32)
    for src_idx, sv in enumerate(source_views):
        src_img = sv.get("image")
        src_depth = sv.get("world_depth")
        src_pose = sv.get("camera_pose")
        if src_img is None or src_depth is None or src_pose is None:
            continue

        sh, sw = int(src_depth.shape[0]), int(src_depth.shape[1])
        src_rgb = np.asarray(src_img.convert("RGB"), dtype=np.uint8)
        if src_rgb.shape[0] != sh or src_rgb.shape[1] != sw:
            src_rgb = cv2.resize(src_rgb, (sw, sh), interpolation=cv2.INTER_LINEAR)

        src_min_d = cv2.erode(src_depth.astype(np.float32), erode_k, iterations=1)
        cam_s, fwd_s, right_s, up_s, fov_s = _camera_basis(src_pose)
        aspect_s = sw / max(1.0, float(sh))
        tan_y_s = math.tan(math.radians(fov_s * 0.5))
        tan_x_s = tan_y_s * aspect_s

        rel = p_world - cam_s[None, None, :]
        z_cam = np.sum(rel * fwd_s[None, None, :], axis=-1)
        x_cam = np.sum(rel * right_s[None, None, :], axis=-1)
        y_cam = np.sum(rel * up_s[None, None, :], axis=-1)

        in_front = valid_t & (z_cam > 0.12)
        safe_z = np.where(in_front, z_cam, 1.0)
        u_norm = (x_cam / (safe_z * tan_x_s)) * 0.5 + 0.5
        v_norm = 0.5 - (y_cam / (safe_z * tan_y_s)) * 0.5

        border = np.minimum(np.minimum(u_norm, 1.0 - u_norm), np.minimum(v_norm, 1.0 - v_norm))
        inside = in_front & (border > 0.012)

        px_s = np.clip(u_norm * float(sw) - 0.5, 0.0, float(max(0, sw - 1))).astype(np.float32)
        py_s = np.clip(v_norm * float(sh) - 0.5, 0.0, float(max(0, sh - 1))).astype(np.float32)
        px_i = np.clip(np.rint(px_s).astype(np.int32), 0, max(0, sw - 1))
        py_i = np.clip(np.rint(py_s).astype(np.int32), 0, max(0, sh - 1))

        dist_actual = np.linalg.norm(rel, axis=-1)
        src_d_min = src_min_d[py_i, px_i]
        src_d_cen = src_depth[py_i, px_i]

        depth_ok = (
            inside
            & (src_d_cen > 0.10)
            & (src_d_cen < (MAX_WORLD_DEPTH_RANGE_M - 1.0))
            & ((dist_actual - src_d_min) <= float(depth_tol_m))
        )

        # Предпочитаем кадр 0 (эталон) и пиксели ближе к центру объектива исходной камеры
        prio_bonus = 1.18 if src_idx == 0 else max(0.85, 1.05 - src_idx * 0.03)
        score = np.where(
            depth_ok,
            prio_bonus * np.clip(border * 4.0, 0.05, 1.0) / (1.0 + 0.12 * dist_actual),
            0.0,
        ).astype(np.float32)

        better = score > best_score
        if np.any(better):
            remapped = cv2.remap(src_rgb, px_s, py_s, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            best_rgb[better] = remapped[better]
            best_score[better] = score[better]

    seen_u8 = (best_score > 0.0).astype(np.uint8) * 255
    # Убираем 1px изоляты у острых краёв, чтобы не заносить швы и ложные границы
    if np.any(seen_u8):
        seen_u8 = cv2.erode(seen_u8, np.ones((3, 3), dtype=np.uint8), iterations=1)
    unseen_u8 = np.where(seen_u8 > 127, 0, 255).astype(np.uint8)
    unseen_ratio = float((unseen_u8 > 127).mean())

    warped_arr = best_rgb.copy()
    if unseen_ratio > 0.001:
        if np.any(seen_u8 > 127):
            # Мягко протягиваем освещение и палитру уже готовых кадров в пустую область (в уменьшенном разрешении для скорости)
            small_w, small_h = max(32, tw // 4), max(32, th // 4)
            rgb_sm = cv2.resize(warped_arr, (small_w, small_h), interpolation=cv2.INTER_AREA)
            mask_sm = cv2.resize(unseen_u8, (small_w, small_h), interpolation=cv2.INTER_NEAREST)
            filled_sm = cv2.inpaint(rgb_sm, mask_sm, 7, cv2.INPAINT_TELEA)
            filled_full = cv2.resize(filled_sm, (tw, th), interpolation=cv2.INTER_LINEAR)
            if target_preview is not None:
                prev_np = np.asarray(target_preview.convert("RGB").resize((tw, th), Image.Resampling.BILINEAR), dtype=np.float32)
                # Чуть приглушаем цвета технического превью, сохраняя палитру уже готовых кадров
                base_fill = np.clip(filled_full.astype(np.float32) * 0.78 + prev_np * 0.22, 0, 255).astype(np.uint8)
            else:
                base_fill = filled_full
            unseen_bool = unseen_u8 > 127
            warped_arr[unseen_bool] = base_fill[unseen_bool]
        elif target_preview is not None:
            warped_arr = np.asarray(target_preview.convert("RGB").resize((tw, th), Image.Resampling.BILINEAR), dtype=np.uint8)

    return Image.fromarray(warped_arr), Image.fromarray(unseen_u8, mode="L"), unseen_ratio


def _fill_floor_holes_with_clean_patch(
    plane_arr: np.ndarray,
    seen: np.ndarray,
    hole_mask: np.ndarray,
    prefer_mask: np.ndarray | None = None,
) -> np.ndarray | None:
    """
    Заполняет скрытые под мебелью зоны пола чётким зеркально-бесшовным тайлом
    из чистого видимого участка паркета/покрытия с подгонкой локального освещения
    и мягкой контактной тенью (AO), вместо мыльного размытия TELEA.
    """
    S = int(plane_arr.shape[0])
    seen_f = seen.astype(np.float32)
    med_col = np.median(plane_arr[seen], axis=0).astype(np.float32)

    search_seen = seen
    if prefer_mask is not None and int(prefer_mask.sum()) >= (max(48, S // 8) ** 2):
        search_seen = seen & prefer_mask

    best_patch = None
    best_patch_seen = None
    best_score = 1e12
    for pool_mask in ((search_seen, seen) if search_seen is not seen else (seen,)):
        pool_f = pool_mask.astype(np.float32)
        for cand_ps in (max(64, S // 8), 48, 32):
            if cand_ps >= S:
                continue
            cov = cv2.boxFilter(pool_f, -1, (cand_ps, cand_ps), normalize=True, borderType=cv2.BORDER_CONSTANT)
            half = cand_ps // 2
            step = max(8, cand_ps // 4)
            for cy in range(half, S - half, step):
                for cx in range(half, S - half, step):
                    if float(cov[cy, cx]) < 0.999:
                        continue
                    y0, x0 = cy - half, cx - half
                    ps_mask = seen[y0:y0 + cand_ps, x0:x0 + cand_ps]
                    if not bool(np.all(ps_mask)):
                        continue
                    p = plane_arr[y0:y0 + cand_ps, x0:x0 + cand_ps]
                    p_f = p.astype(np.float32)
                    p_mean = p_f.mean(axis=(0, 1))
                    p_std = float(p_f.std())
                    p_min = float(p_f.min())
                    color_dist = float(np.linalg.norm(p_mean - med_col))
                    dark_pen = 60.0 if p_min < 20.0 else 0.0
                    # Избегаем чёрно-белого ковра, чёрных провалов или абсолютно плоского участка
                    sc = color_dist + max(0.0, p_std - 28.0) * 1.6 + (8.0 if p_std < 3.0 else 0.0) + dark_pen
                    if sc < best_score:
                        best_score = sc
                        best_patch = p.copy()
                        best_patch_seen = ps_mask.copy()
            if best_patch is not None:
                break
        if best_patch is not None:
            break

    # Запасной проход: если 100%-видимого квадрата не нашлось, берём >=0.95 и заменяем ~seen на медиану
    if best_patch is None:
        seen_f_fb = seen.astype(np.float32)
        for cand_ps in (48, 32):
            if cand_ps >= S:
                continue
            cov = cv2.boxFilter(seen_f_fb, -1, (cand_ps, cand_ps), normalize=True, borderType=cv2.BORDER_CONSTANT)
            half = cand_ps // 2
            step = max(8, cand_ps // 4)
            for cy in range(half, S - half, step):
                for cx in range(half, S - half, step):
                    if float(cov[cy, cx]) < 0.95:
                        continue
                    y0, x0 = cy - half, cx - half
                    ps_mask = seen[y0:y0 + cand_ps, x0:x0 + cand_ps]
                    p = plane_arr[y0:y0 + cand_ps, x0:x0 + cand_ps].copy()
                    p[~ps_mask] = med_col.astype(np.uint8)
                    p_f = p.astype(np.float32)
                    sc = float(np.linalg.norm(p_f.mean(axis=(0, 1)) - med_col)) + (60.0 if float(p_f.min()) < 20.0 else 0.0)
                    if sc < best_score:
                        best_score = sc
                        best_patch = p
                        best_patch_seen = np.ones_like(ps_mask, dtype=bool)
            if best_patch is not None:
                break

    if best_patch is None:
        return None
    if best_patch_seen is not None and not bool(np.all(best_patch_seen)):
        best_patch[~best_patch_seen] = med_col.astype(np.uint8)

    # Бесшовный зеркальный 2x2 тайл
    top_row = np.concatenate([best_patch, np.fliplr(best_patch)], axis=1)
    bot_row = np.concatenate([np.flipud(best_patch), np.flipud(np.fliplr(best_patch))], axis=1)
    tile = np.concatenate([top_row, bot_row], axis=0)
    th, tw = tile.shape[:2]
    reps_y = (S + th - 1) // th
    reps_x = (S + tw - 1) // tw
    tiled = np.tile(tile, (reps_y, reps_x, 1))[:S, :S, :].astype(np.float32)

    # Плавная карта освещения комнаты (из TELEA + сильного blur), без потери фактуры досок
    sm_s = max(96, S // 8)
    plane_prefill = np.where(seen[:, :, None], plane_arr, med_col[None, None, :].astype(np.uint8))
    rgb_sm = cv2.resize(plane_prefill, (sm_s, sm_s), interpolation=cv2.INTER_AREA)
    mask_sm = cv2.resize(hole_mask, (sm_s, sm_s), interpolation=cv2.INTER_NEAREST)
    mask_sm = cv2.dilate(mask_sm, np.ones((3, 3), dtype=np.uint8), iterations=1)
    lf_sm = cv2.inpaint(rgb_sm, mask_sm, 11, cv2.INPAINT_TELEA)
    lf_sm = cv2.GaussianBlur(lf_sm, (21, 21), 0)
    light_field = cv2.resize(lf_sm, (S, S), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    patch_mean = np.maximum(18.0, best_patch.astype(np.float32).mean(axis=(0, 1)))[None, None, :]
    gain = np.clip(light_field / patch_mean, 0.75, 1.32)
    relight = np.clip(tiled * gain, 0.0, 255.0)

    # Мягкое контактное затенение (AO) в глубине под мебелью
    dist_in = cv2.distanceTransform((hole_mask > 127).astype(np.uint8), cv2.DIST_L2, 5)
    ao = (1.0 - 0.14 * np.clip(dist_in / 14.0, 0.0, 1.0))[:, :, None].astype(np.float32)
    filled_floor = np.clip(relight * ao, 0.0, 255.0)

    k_sz = max(7, (S // 128) | 1)
    dil_mask = cv2.dilate(hole_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
    soft_blur = cv2.GaussianBlur(dil_mask, (k_sz, k_sz), 0).astype(np.float32) / 255.0
    alpha = np.maximum(np.where(hole_mask > 127, 1.0, 0.0).astype(np.float32), soft_blur)[:, :, None]
    out = np.clip(plane_arr.astype(np.float32) * (1.0 - alpha) + filled_floor * alpha, 0.0, 255.0).astype(np.uint8)
    return out


def bake_room_shell_uv_textures(
    rendered_views: list[dict[str, Any]],
    width_m: float,
    length_m: float,
    height_m: float,
    tex_size: int = 1024,
    depth_tol_m: float = 0.095,
) -> dict[str, Image.Image]:
    """
    Запекает 6 бесшовных фотореалистичных текстур (floor, ceiling, wall_north, wall_south, wall_west, wall_east)
    прямо с согласованных AI-рендеров комнаты с проверкой видимости и отсечением мебели по Z-буферу.
    Координаты UV полностью совпадают с Three.js PlaneGeometry в buildSolid3DRoomScene.
    """
    W = max(1.2, float(width_m))
    L = max(1.2, float(length_m))
    H = max(1.8, float(height_m))
    S = int(max(256, tex_size))

    valid_sources: list[dict[str, Any]] = []
    for src_idx, sv in enumerate(rendered_views or []):
        img = sv.get("image")
        depth = sv.get("world_depth")
        pose = sv.get("camera_pose")
        if img is None or depth is None or pose is None:
            continue
        sh, sw = int(depth.shape[0]), int(depth.shape[1])
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        if rgb.shape[0] != sh or rgb.shape[1] != sw:
            rgb = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_LINEAR)
        depth_f = depth.astype(np.float32)
        erode_sz = 9 if min(sw, sh) >= 256 else 3
        erode_k = np.ones((erode_sz, erode_sz), dtype=np.float32)
        valid_sources.append({
            "idx": src_idx,
            "rgb": rgb,
            "depth": depth_f,
            "depth_min": cv2.erode(depth_f, erode_k, iterations=1),
            "basis": _camera_basis(pose),
            "sw": sw,
            "sh": sh,
        })

    if not valid_sources:
        return {}

    u = (np.arange(S, dtype=np.float32) + 0.5) / float(S)
    v = (np.arange(S, dtype=np.float32) + 0.5) / float(S)
    uu, vv = np.meshgrid(u, v)

    plane_specs = [
        (
            "floor",
            np.stack([uu * W, np.zeros_like(uu), vv * L], axis=-1),
            np.array([0.0, 1.0, 0.0], dtype=np.float32),
            (204, 174, 134),
        ),
        (
            "ceiling",
            np.stack([uu * W, np.full_like(uu, H), (1.0 - vv) * L], axis=-1),
            np.array([0.0, -1.0, 0.0], dtype=np.float32),
            (238, 238, 236),
        ),
        (
            "wall_north",
            np.stack([uu * W, (1.0 - vv) * H, np.zeros_like(uu)], axis=-1),
            np.array([0.0, 0.0, 1.0], dtype=np.float32),
            (226, 222, 214),
        ),
        (
            "wall_south",
            np.stack([(1.0 - uu) * W, (1.0 - vv) * H, np.full_like(uu, L)], axis=-1),
            np.array([0.0, 0.0, -1.0], dtype=np.float32),
            (226, 222, 214),
        ),
        (
            "wall_west",
            np.stack([np.zeros_like(uu), (1.0 - vv) * H, (1.0 - uu) * L], axis=-1),
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
            (226, 222, 214),
        ),
        (
            "wall_east",
            np.stack([np.full_like(uu, W), (1.0 - vv) * H, uu * L], axis=-1),
            np.array([-1.0, 0.0, 0.0], dtype=np.float32),
            (226, 222, 214),
        ),
    ]

    baked: dict[str, Image.Image] = {}
    for name, p_world, norm_vec, fallback_col in plane_specs:
        acc_rgb = np.zeros((S, S, 3), dtype=np.float32)
        acc_w = np.zeros((S, S), dtype=np.float32)
        floor_v1_mask = np.zeros((S, S), dtype=bool) if name == "floor" else None
        ref_floor_med: np.ndarray | None = None

        for src in valid_sources:
            cam_s, fwd_s, right_s, up_s, fov_s = src["basis"]
            sw, sh = src["sw"], src["sh"]
            aspect_s = sw / max(1.0, float(sh))
            tan_y_s = math.tan(math.radians(fov_s * 0.5))
            tan_x_s = tan_y_s * aspect_s

            to_cam = cam_s[None, None, :] - p_world
            dist_actual = np.linalg.norm(to_cam, axis=-1)
            facing = np.sum((to_cam / np.maximum(1e-5, dist_actual[:, :, None])) * norm_vec[None, None, :], axis=-1)
            rel = -to_cam
            z_cam = np.sum(rel * fwd_s[None, None, :], axis=-1)
            x_cam = np.sum(rel * right_s[None, None, :], axis=-1)
            y_cam = np.sum(rel * up_s[None, None, :], axis=-1)

            in_front = (facing > 0.14) & (z_cam > 0.12)
            safe_z = np.where(in_front, z_cam, 1.0)
            u_norm = (x_cam / (safe_z * tan_x_s)) * 0.5 + 0.5
            v_norm = 0.5 - (y_cam / (safe_z * tan_y_s)) * 0.5
            border = np.minimum(np.minimum(u_norm, 1.0 - u_norm), np.minimum(v_norm, 1.0 - v_norm))
            inside = in_front & (border > 0.01)

            px_s = np.clip(u_norm * float(sw) - 0.5, 0.0, float(max(0, sw - 1))).astype(np.float32)
            py_s = np.clip(v_norm * float(sh) - 0.5, 0.0, float(max(0, sh - 1))).astype(np.float32)
            px_i = np.clip(np.rint(px_s).astype(np.int32), 0, max(0, sw - 1))
            py_i = np.clip(np.rint(py_s).astype(np.int32), 0, max(0, sh - 1))

            src_d_min = src["depth_min"][py_i, px_i]
            src_d_cen = src["depth"][py_i, px_i]

            visible = (
                inside
                & (src_d_cen > 0.10)
                & (src_d_cen < (MAX_WORLD_DEPTH_RANGE_M - 1.0))
                & ((dist_actual - src_d_min) <= float(depth_tol_m))
            )

            raw_score = np.where(
                visible,
                (facing ** 2) * np.clip(border * 4.0, 0.05, 1.0) / (1.0 + 0.15 * dist_actual),
                0.0,
            ).astype(np.float32)
            if name == "floor" and src["idx"] == 0:
                raw_score *= 1.85
            # Winner-Takes-Most вес: сохраняет резкость фактуры дерева/стен без размытия перекрытий
            sharp_w = np.power(raw_score, 4.0)
            if np.any(sharp_w > 1e-9):
                sampled = cv2.remap(src["rgb"], px_s, py_s, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
                if name == "floor":
                    vis_cnt = int(visible.sum())
                    if src["idx"] == 0 and vis_cnt >= 200:
                        ref_floor_med = np.maximum(16.0, np.median(sampled[visible], axis=0).astype(np.float32))
                        if floor_v1_mask is not None:
                            floor_v1_mask |= visible
                    elif src["idx"] > 0 and ref_floor_med is not None and vis_cnt >= 200:
                        cur_med = np.maximum(16.0, np.median(sampled[visible], axis=0).astype(np.float32))
                        fl_gain = np.clip(ref_floor_med / cur_med, 0.78, 1.28)[None, None, :]
                        sampled = np.clip(sampled * fl_gain, 0.0, 255.0)
                acc_rgb += sampled * sharp_w[:, :, None]
                acc_w += sharp_w

        seen = acc_w > 1e-9
        plane_arr = np.zeros((S, S, 3), dtype=np.uint8)
        if np.any(seen):
            plane_arr[seen] = np.clip(acc_rgb[seen] / acc_w[seen, None], 0.0, 255.0).astype(np.uint8)
            hole_mask = np.where(seen, 0, 255).astype(np.uint8)

            if name == "ceiling":
                # Идеально ровный матовый потолок без «выреза-звезды» вокруг люстры
                vals = plane_arr[seen].astype(np.float32)
                luma = vals.mean(axis=1)
                lo_q, hi_q = np.percentile(luma, [15, 85]) if vals.shape[0] >= 32 else (float(luma.min()), float(luma.max()))
                core_vals = vals[(luma >= lo_q) & (luma <= hi_q)]
                ceil_med = np.median(core_vals if core_vals.shape[0] >= 16 else vals, axis=0).astype(np.float32)
                prefill = np.where(seen[:, :, None], plane_arr.astype(np.float32), ceil_med[None, None, :]).astype(np.uint8)
                lf_sm = cv2.resize(prefill, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
                lf_sm = cv2.GaussianBlur(lf_sm, (19, 19), 0)
                lf_sm = np.clip(lf_sm, ceil_med[None, None, :] - 5.0, ceil_med[None, None, :] + 5.0)
                ceil_full = cv2.resize(lf_sm, (S, S), interpolation=cv2.INTER_LINEAR)
                # Деликатный угловой AO у примыкания к стенам
                edge_d = np.minimum(np.minimum(uu, 1.0 - uu), np.minimum(vv, 1.0 - vv))
                edge_ao = (1.0 - 0.025 * (1.0 - np.clip(edge_d / 0.08, 0.0, 1.0)))[:, :, None].astype(np.float32)
                plane_arr = np.clip(ceil_full * edge_ao, 0.0, 255.0).astype(np.uint8)
            elif np.any(hole_mask):
                if name.startswith("wall_"):
                    # Отсекаем пограничные коричневые/тёмные «призраки» мебели у дыр в нижней части стены перед TELEA
                    upper_seen = seen[: max(1, S // 2), :]
                    wall_med = np.median(plane_arr[: max(1, S // 2), :][upper_seen], axis=0).astype(np.float32) if np.any(upper_seen) else np.median(plane_arr[seen], axis=0).astype(np.float32)
                    band = cv2.dilate(hole_mask, np.ones((15, 15), dtype=np.uint8), iterations=1) > 0
                    diff = np.linalg.norm(plane_arr.astype(np.float32) - wall_med[None, None, :], axis=-1)
                    y_idx = np.arange(S)[:, None]
                    ghost = band & seen & (y_idx >= int(S * 0.42)) & (diff > 48.0)
                    if np.any(ghost):
                        seen = seen & (~ghost)
                        hole_mask = np.where(seen, 0, 255).astype(np.uint8)
                    hole_mask = cv2.dilate(hole_mask, np.ones((5, 5), dtype=np.uint8), iterations=1)

                patched_floor = (
                    _fill_floor_holes_with_clean_patch(plane_arr, seen, hole_mask, prefer_mask=floor_v1_mask)
                    if name == "floor"
                    else None
                )
                if patched_floor is not None:
                    plane_arr = patched_floor
                else:
                    # Перед даунскейлом заполняем дыры медианой, чтобы INTER_AREA не заносила чёрные нули (0,0,0) в кромку шва
                    sm_s = max(128, S // 4)
                    med_col = np.median(plane_arr[seen], axis=0).astype(np.uint8) if np.any(seen) else np.array(fallback_col, dtype=np.uint8)
                    plane_prefill = np.where(seen[:, :, None], plane_arr, med_col[None, None, :])
                    rgb_sm = cv2.resize(plane_prefill, (sm_s, sm_s), interpolation=cv2.INTER_AREA)
                    mask_sm = cv2.resize(hole_mask, (sm_s, sm_s), interpolation=cv2.INTER_NEAREST)
                    mask_sm = cv2.dilate(mask_sm, np.ones((3, 3), dtype=np.uint8), iterations=1)
                    inp_sm = cv2.inpaint(rgb_sm, mask_sm, 15, cv2.INPAINT_TELEA)
                    inp_full = cv2.resize(inp_sm, (S, S), interpolation=cv2.INTER_LINEAR)
                    if name == "floor":
                        inp_full = np.clip(inp_full.astype(np.float32) * 0.88, 0.0, 255.0).astype(np.uint8)
                    k_sz = max(15, (S // 32) | 1)
                    dil_mask = cv2.dilate(hole_mask, np.ones((5, 5), dtype=np.uint8), iterations=1)
                    soft_blur = cv2.GaussianBlur(dil_mask, (k_sz, k_sz), 0).astype(np.float32) / 255.0
                    alpha = np.maximum(np.where(hole_mask > 127, 1.0, 0.0).astype(np.float32), soft_blur)[:, :, None]
                    plane_arr = np.clip(
                        plane_arr.astype(np.float32) * (1.0 - alpha) + inp_full.astype(np.float32) * alpha,
                        0.0,
                        255.0,
                    ).astype(np.uint8)
        else:
            plane_arr[:, :, :] = np.array(fallback_col, dtype=np.uint8)

        baked[name] = Image.fromarray(plane_arr)

    return baked


_CUBEMAP_FACE_BASIS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]] = {
    # (fwd, right, up) в правой системе координат Three.js; везде right = fwd x up
    "nz": ((0.0, 0.0, -1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    "pz": ((0.0, 0.0, 1.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    "px": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "nx": ((-1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
    "py": ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "ny": ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
}


def cubemap_to_equirectangular(
    faces: dict[str, Image.Image | np.ndarray],
    out_w: int = 1024,
    out_h: int = 512,
    is_depth: bool = False,
) -> Image.Image | np.ndarray:
    """
    Перепроецирует 6 квадратных граней кубмапа (fov=90°) в единую бесшовную
    equirectangular-панораму 2:1 (0°/360° идеально непрерывны по горизонтали).
    """
    arr_faces: dict[str, np.ndarray] = {}
    for fk, val in faces.items():
        if fk not in _CUBEMAP_FACE_BASIS or val is None:
            continue
        if isinstance(val, Image.Image):
            arr_faces[fk] = np.asarray(val.convert("RGB"), dtype=np.uint8)
        else:
            arr_faces[fk] = np.asarray(val, dtype=np.float32 if is_depth else np.uint8)

    if len(arr_faces) < 6:
        raise ValueError(f"Для equirectangular требуется 6 граней куба, получено: {sorted(arr_faces.keys())}")

    u = (np.arange(out_w, dtype=np.float32) + 0.5) / float(out_w)
    v = (np.arange(out_h, dtype=np.float32) + 0.5) / float(out_h)
    uu, vv = np.meshgrid(u, v)

    lon = (uu - 0.5) * (2.0 * math.pi)
    lat = (0.5 - vv) * math.pi
    cos_lat = np.cos(lat)
    dx = cos_lat * np.sin(lon)
    dy = np.sin(lat)
    dz = -cos_lat * np.cos(lon)

    ax, ay, az = np.abs(dx), np.abs(dy), np.abs(dz)
    is_x = (ax >= ay) & (ax >= az)
    is_y = (ay > ax) & (ay >= az)
    is_z = ~(is_x | is_y)

    face_masks = {
        "px": is_x & (dx >= 0),
        "nx": is_x & (dx < 0),
        "py": is_y & (dy >= 0),
        "ny": is_y & (dy < 0),
        "pz": is_z & (dz >= 0),
        "nz": is_z & (dz < 0),
    }

    if is_depth:
        out = np.zeros((out_h, out_w), dtype=np.float32)
    else:
        out = np.zeros((out_h, out_w, 3), dtype=np.uint8)

    for fk, mask in face_masks.items():
        if not np.any(mask):
            continue
        f_arr = arr_faces[fk]
        fh, fw = f_arr.shape[:2]
        fwd, right, up = _CUBEMAP_FACE_BASIS[fk]

        # NDC [-1, +1] -> пиксели грани [0, fw-1] (2D карта избегает лимита SHRT_MAX у OpenCV)
        z_c_2d = np.maximum(1e-6, dx * fwd[0] + dy * fwd[1] + dz * fwd[2])
        x_c_2d = dx * right[0] + dy * right[1] + dz * right[2]
        y_c_2d = dx * up[0] + dy * up[1] + dz * up[2]
        fu = ((x_c_2d / z_c_2d) * 0.5 + 0.5) * float(fw) - 0.5
        fv = (0.5 - (y_c_2d / z_c_2d) * 0.5) * float(fh) - 0.5
        map_x = np.clip(np.where(mask, fu, 0.0), 0.0, float(max(0, fw - 1))).astype(np.float32)
        map_y = np.clip(np.where(mask, fv, 0.0), 0.0, float(max(0, fh - 1))).astype(np.float32)

        sampled = cv2.remap(
            f_arr,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        out[mask] = sampled[mask]

    if is_depth:
        return out
    return Image.fromarray(out, mode="RGB")


def _hex_to_rgb_safe(hex_val: str | None, fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    if not hex_val or not isinstance(hex_val, str):
        return fallback
    s = hex_val.strip().lstrip("#")
    if len(s) == 6:
        try:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
        except Exception:
            pass
    return fallback


def render_analytic_cubemap_from_layout(
    layout_3d: dict[str, Any],
    eye_pos: tuple[float, float, float] | None = None,
    face_size: int = 384,
) -> tuple[dict[str, Image.Image], dict[str, np.ndarray]]:
    """
    Аналитический raycast 6 граней куба из точки внутри комнаты (fallback, когда
    фронтенд не передал WebGL-кубмап, либо для headless/API-тестов).
    """
    W = max(1.5, float(layout_3d.get("width_m", 3.2)))
    L = max(1.5, float(layout_3d.get("length_m", 4.2)))
    H = max(2.0, float(layout_3d.get("height_m", 2.7)))
    rt = layout_3d.get("room_textures") or {}
    wall_col = _hex_to_rgb_safe(rt.get("wall_hex"), (224, 220, 212))
    floor_col = _hex_to_rgb_safe(rt.get("floor_hex"), (184, 152, 114))
    ceil_col = _hex_to_rgb_safe(rt.get("ceiling_hex"), (242, 240, 236))

    if eye_pos is None:
        cam = np.array([W * 0.5, min(H - 0.35, 1.45), L * 0.5], dtype=np.float32)
    else:
        cam = np.array([
            max(0.25, min(W - 0.25, float(eye_pos[0]))),
            max(0.45, min(H - 0.30, float(eye_pos[1]))),
            max(0.25, min(L - 0.25, float(eye_pos[2]))),
        ], dtype=np.float32)

    palette = {
        "sofa": (196, 184, 168),
        "sofa_corner": (196, 184, 168),
        "armchair": (182, 165, 145),
        "bed": (214, 206, 196),
        "coffee_table": (164, 128, 92),
        "dining_table": (158, 124, 88),
        "desk": (170, 138, 104),
        "chair": (154, 130, 106),
        "wardrobe": (210, 202, 190),
        "dresser": (182, 148, 112),
        "nightstand": (176, 144, 110),
        "pouf": (188, 122, 82),
        "rug": (198, 190, 176),
        "plant": (86, 134, 76),
        "curtains": (222, 218, 210),
        "door": (132, 92, 62),
        "floor_lamp": (210, 195, 155),
        "lamp": (210, 195, 155),
        "chandelier": (220, 206, 162),
    }

    # Предрасчёт AABB предметов
    item_boxes = []
    for it in layout_3d.get("items") or []:
        kind = str(it.get("kind", "item"))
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
            y0 = max(0.0, H - eh)
        if kind == "rug":
            eh = max(0.015, eh)
        bmin = np.array([x0, y0, z0], dtype=np.float32)
        bmax = np.array([x0 + max(0.04, ew), y0 + max(0.02, eh), z0 + max(0.04, ed)], dtype=np.float32)
        item_boxes.append((bmin, bmax, palette.get(kind, (170, 170, 176))))

    win_wall = str(layout_3d.get("window_wall", "Сверху (Север)")).lower()
    panoramic = bool(layout_3d.get("panoramic_window", True))
    win_y0 = 0.08 if panoramic else 0.85
    win_y1 = min(H - 0.15, 2.35)
    win_def = None
    if "север" in win_wall:
        win_def = (2, 0.0, 0, W * 0.18, W * 0.82)
    elif "юг" in win_wall:
        win_def = (2, L, 0, W * 0.18, W * 0.82)
    elif "запад" in win_wall:
        win_def = (0, 0.0, 2, L * 0.18, L * 0.82)
    elif "восток" in win_wall:
        win_def = (0, W, 2, L * 0.18, L * 0.82)

    S = int(max(128, face_size))
    px = ((np.arange(S, dtype=np.float32) + 0.5) / S) * 2.0 - 1.0
    py = 1.0 - ((np.arange(S, dtype=np.float32) + 0.5) / S) * 2.0
    ndc_x, ndc_y = np.meshgrid(px, py)

    planes = (
        (0, 0.0, tuple(max(0, c - 8) for c in wall_col)),
        (0, W, tuple(max(0, c - 14) for c in wall_col)),
        (1, 0.0, floor_col),
        (1, H, ceil_col),
        (2, 0.0, wall_col),
        (2, L, tuple(max(0, c - 10) for c in wall_col)),
    )

    preview_faces: dict[str, Image.Image] = {}
    depth_faces: dict[str, np.ndarray] = {}
    for fk, (fwd_t, right_t, up_t) in _CUBEMAP_FACE_BASIS.items():
        fwd = np.array(fwd_t, dtype=np.float32)
        right = np.array(right_t, dtype=np.float32)
        up = np.array(up_t, dtype=np.float32)
        dirs = (
            fwd[None, None, :]
            + ndc_x[:, :, None] * right[None, None, :]
            + ndc_y[:, :, None] * up[None, None, :]
        )
        dirs /= np.maximum(1e-6, np.linalg.norm(dirs, axis=-1, keepdims=True))

        t_best = np.full((S, S), 24.0, dtype=np.float32)
        rgb = np.full((S, S, 3), 215, dtype=np.uint8)
        for ax, val, col in planes:
            d_ax = dirs[..., ax]
            safe_d = np.where(np.abs(d_ax) > 1e-5, d_ax, 1.0)
            t = np.where(np.abs(d_ax) > 1e-5, (val - cam[ax]) / safe_d, 1e9)
            pt = cam[None, None, :] + dirs * t[:, :, None]
            inside = (
                (t > 0.05)
                & (t < t_best)
                & (pt[..., 0] >= -1e-3)
                & (pt[..., 0] <= W + 1e-3)
                & (pt[..., 1] >= -1e-3)
                & (pt[..., 1] <= H + 1e-3)
                & (pt[..., 2] >= -1e-3)
                & (pt[..., 2] <= L + 1e-3)
            )
            t_best = np.where(inside, t, t_best)
            for c_i in range(3):
                rgb[..., c_i] = np.where(inside, col[c_i], rgb[..., c_i])

        if win_def is not None:
            ax, val, s_ax, s0, s1 = win_def
            d_ax = dirs[..., ax]
            safe_d = np.where(np.abs(d_ax) > 1e-5, d_ax, 1.0)
            t = np.where(np.abs(d_ax) > 1e-5, (val - cam[ax]) / safe_d, 1e9)
            pt = cam[None, None, :] + dirs * t[:, :, None]
            hit_w = (t > 0.05) & (t <= t_best + 0.02) & (pt[..., s_ax] >= s0) & (pt[..., s_ax] <= s1) & (pt[..., 1] >= win_y0) & (pt[..., 1] <= win_y1)
            for c_i, v_c in enumerate((214, 234, 250)):
                rgb[..., c_i] = np.where(hit_w, v_c, rgb[..., c_i])

        safe_dirs = np.where(np.abs(dirs) > 1e-5, dirs, 1.0)
        inv_d = np.where(np.abs(dirs) > 1e-5, 1.0 / safe_dirs, 1e6)
        for bmin, bmax, col in item_boxes:
            t1 = (bmin - cam) * inv_d
            t2 = (bmax - cam) * inv_d
            tmin = np.max(np.minimum(t1, t2), axis=-1)
            tmax = np.min(np.maximum(t1, t2), axis=-1)
            hit = (tmax >= np.maximum(tmin, 0.0)) & (tmin > 0.05) & (tmin < t_best)
            t_best = np.where(hit, tmin, t_best)
            p_hit = cam[None, None, :] + dirs * tmin[:, :, None]
            is_top = np.abs(p_hit[..., 1] - bmax[1]) < 0.015
            for c_i in range(3):
                shade = np.where(is_top, min(255, col[c_i] + 18), col[c_i])
                rgb[..., c_i] = np.where(hit, shade, rgb[..., c_i])

        preview_faces[fk] = Image.fromarray(rgb, mode="RGB")
        depth_faces[fk] = t_best

    return preview_faces, depth_faces


def build_equirectangular_control_maps(
    preview_faces: dict[str, Image.Image],
    world_depth_faces: dict[str, np.ndarray],
    out_w: int = 1024,
    out_h: int = 512,
) -> tuple[Image.Image, Image.Image, Image.Image]:
    """
    Собирает единую бесшовную тройку ControlNet-карт (eq_preview, eq_depth, eq_edges)
    с круговым вычислением Canny на стыке 0°/360°.
    """
    eq_preview = cubemap_to_equirectangular(preview_faces, out_w=out_w, out_h=out_h, is_depth=False)
    eq_wdepth = cubemap_to_equirectangular(world_depth_faces, out_w=out_w, out_h=out_h, is_depth=True)

    valid = (eq_wdepth > 0.10) & (eq_wdepth < (MAX_WORLD_DEPTH_RANGE_M - 1.0))
    d_max = float(np.percentile(eq_wdepth[valid], 98)) if np.any(valid) else 6.0
    d_max = max(2.0, min(14.0, d_max))
    d_clip = np.clip(eq_wdepth, 0.25, d_max)
    d_norm = (1.0 - (d_clip - 0.25) / max(1e-4, d_max - 0.25)) * 255.0
    d_u8 = np.clip(d_norm, 0.0, 255.0).astype(np.uint8)
    eq_depth = Image.fromarray(np.stack([d_u8, d_u8, d_u8], axis=-1), mode="RGB")

    # Круговой сглаженный Canny (GaussianBlur перед детекцией + мягкий антиалиасинг после),
    # чтобы контуры .glb-мебели, окон и дверей сходились на 0°/360° без разрыва и без белых «лесенок».
    gray = cv2.cvtColor(np.asarray(eq_preview, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    pad = min(32, out_w // 8)
    gray_wrap = np.hstack([gray[:, -pad:], gray, gray[:, :pad]])
    gray_blur = cv2.GaussianBlur(gray_wrap, (5, 5), 1.1)
    edges_rgb = cv2.Canny(gray_blur, 48, 130)[:, pad:pad + out_w]
    d_wrap = np.hstack([d_u8[:, -pad:], d_u8, d_u8[:, :pad]])
    d_blur = cv2.GaussianBlur(d_wrap, (5, 5), 1.2)
    edges_depth = cv2.Canny(d_blur, 32, 85)[:, pad:pad + out_w]
    edges_raw = np.maximum(edges_rgb, edges_depth)
    e_wrap = np.hstack([edges_raw[:, -pad:], edges_raw, edges_raw[:, :pad]])
    edges = cv2.GaussianBlur(e_wrap, (3, 3), 0.7)[:, pad:pad + out_w]
    eq_edges = Image.fromarray(np.stack([edges, edges, edges], axis=-1), mode="RGB")

    return eq_preview, eq_depth, eq_edges
