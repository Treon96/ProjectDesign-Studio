"""
Реконструкция метрической 3D-геометрии комнаты и калиброванных поз камер
по нескольким фото или кадрам видео с помощью facebook/VGGT-1B (CVPR 2025).

Для RTX 2080 (8 GB VRAM):
  - используется модель VGGT(enable_track=False) в float16 + autocast,
  - перед загрузкой освобождает VRAM других моделей, после инференса выгружается с GPU,
  - при отсутствии кэша или в тестовом режиме аккуратно возвращает эвристический фолбэк.
"""
from __future__ import annotations

import base64
import gc
import math
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from dotenv import load_dotenv

from modules.model_cache import resolve_hf_cache_dir

ENV_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
load_dotenv(ENV_PATH, override=True)

CACHE_DIR = resolve_hf_cache_dir()

VGGT_REPO_ID = "facebook/VGGT-1B"

_VGGT_CACHE: dict[str, Any] = {
    "model": None,
    "failed": False,
    "error": "",
}


def _find_vggt_checkpoint() -> Path | None:
    """Ищет локально скачанный файл весов VGGT-1B (model.safetensors или model.pt) в HF_HOME."""
    hub_root = Path(os.getenv("HF_HOME", CACHE_DIR)) / "hub" / "models--facebook--VGGT-1B" / "snapshots"
    if not hub_root.is_dir():
        return None
    for snap in sorted(hub_root.iterdir(), reverse=True):
        if not snap.is_dir():
            continue
        st_path = snap / "model.safetensors"
        pt_path = snap / "model.pt"
        if st_path.is_file() and st_path.stat().st_size > 100_000_000:
            return st_path
        if pt_path.is_file() and pt_path.stat().st_size > 100_000_000:
            return pt_path
    return None


def is_vggt_cached() -> bool:
    """Проверяет, скачаны ли веса facebook/VGGT-1B на диск."""
    return _find_vggt_checkpoint() is not None


def unload_vggt() -> None:
    """Выгружает модель VGGT с GPU и очищает кэш VRAM."""
    model = _VGGT_CACHE.get("model")
    if model is not None:
        try:
            model.to("cpu")
        except Exception:
            pass
    _VGGT_CACHE["model"] = None
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _load_vggt_model(device: str = "cuda"):
    """Лениво загружает VGGT-1B (без track_head) для экономии VRAM на 8 GB GPU."""
    if _VGGT_CACHE["model"] is not None:
        return _VGGT_CACHE["model"]
    if _VGGT_CACHE["failed"]:
        return None

    ckpt_path = _find_vggt_checkpoint()
    if ckpt_path is None:
        return None

    try:
        import torch
        from vggt.models.vggt import VGGT

        # Освобождаем память SD/SAM/TripoSR перед загрузкой VGGT
        try:
            from modules.local_render_engine import unload_sd_pipelines
            unload_sd_pipelines()
        except Exception:
            pass
        try:
            from modules.object_3d_gen import unload_triposr
            unload_triposr()
        except Exception:
            pass

        model = VGGT(
            img_size=518,
            patch_size=14,
            embed_dim=1024,
            enable_camera=True,
            enable_point=True,
            enable_depth=True,
            enable_track=False,
        )

        if ckpt_path.suffix == ".safetensors":
            from safetensors.torch import load_file
            state = load_file(str(ckpt_path), device="cpu")
        else:
            state = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)

        # Отбрасываем веса track_head, так как они не нужны для реконструкции геометрии
        filtered_state = {k: v for k, v in state.items() if not k.startswith("track_head.")}
        model.load_state_dict(filtered_state, strict=False)
        model.eval()
        if device == "cuda" and torch.cuda.is_available():
            model = model.to(dtype=torch.float16, device="cuda")
        elif os.getenv("PROJECTDESIGN_ALLOW_VGGT_CPU", "0") == "1":
            model = model.to(dtype=torch.float32, device="cpu")
        else:
            # Не допускаем тихого падения на CPU float32 (>3 мин расчёта на 1B-трансформере)
            _VGGT_CACHE["error"] = "VGGT skipped on CPU (CUDA unavailable or low VRAM); using fast CV fallback"
            return None

        _VGGT_CACHE["model"] = model
        return model
    except Exception as exc:
        _VGGT_CACHE["failed"] = True
        _VGGT_CACHE["error"] = str(exc)
        return None


def _preprocess_pils_for_vggt(
    images: list[Image.Image],
    target_long_side: int = 518,
    return_crop_boxes: bool = False,
):
    """
    Приводит произвольный список PIL-фотографий (включая вертикальные и разные соотношения сторон)
    к единому батчу [S, 3, H, W] в диапазоне [0, 1] с размерами, кратными 14.
    """
    import torch

    if not images:
        raise ValueError("Передан пустой список изображений для VGGT")

    # Адаптивное разрешение батча под 8 GB VRAM: до 5 кадров = 518px, 6..7 = 448px, >=8 = 336px
    cnt = len(images)
    if cnt <= 5:
        long_side = int(target_long_side)
    elif cnt <= 7:
        long_side = min(int(target_long_side), 448)
    else:
        long_side = min(int(target_long_side), 336)

    aspects = [im.size[0] / max(1.0, float(im.size[1])) for im in images]
    med_aspect = float(np.median(aspects))
    if med_aspect >= 1.0:
        tgt_w = long_side
        tgt_h = max(140, int(round((tgt_w / med_aspect) / 14.0)) * 14)
    else:
        tgt_h = long_side
        tgt_w = max(140, int(round((tgt_h * med_aspect) / 14.0)) * 14)
    tgt_w = max(140, (tgt_w // 14) * 14)
    tgt_h = max(140, (tgt_h // 14) * 14)

    tensors = []
    crop_boxes: list[tuple[int, int, int, int]] = []
    for im in images:
        rgb = im.convert("RGB")
        iw, ih = rgb.size
        scale = min(tgt_w / max(1, iw), tgt_h / max(1, ih))
        nw = max(16, int(round(iw * scale)))
        nh = max(16, int(round(ih * scale)))
        resized = rgb.resize((nw, nh), Image.Resampling.BICUBIC)

        canvas = Image.new("RGB", (tgt_w, tgt_h), (24, 24, 28))
        ox = (tgt_w - nw) // 2
        oy = (tgt_h - nh) // 2
        canvas.paste(resized, (ox, oy))
        crop_boxes.append((ox, oy, ox + nw, oy + nh))

        arr = np.asarray(canvas, dtype=np.float32) / 255.0
        tensors.append(torch.from_numpy(arr).permute(2, 0, 1))

    batch = torch.stack(tensors, dim=0)
    if return_crop_boxes:
        return batch, crop_boxes
    return batch


def _normalize_vec(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n < 1e-6:
        return fallback.copy()
    return v / n


def _estimate_floor_up_vector(
    world_points: np.ndarray,
    world_conf: np.ndarray,
    rough_up: np.ndarray,
) -> np.ndarray:
    """Уточняет вертикаль комнаты по нижним точкам кадра (пол), не отклоняясь более чем на 30° от rough_up."""
    try:
        s_cnt, h_p, w_p, _ = world_points.shape
        bot_pts = world_points[:, int(h_p * 0.70):, :, :].reshape(-1, 3)
        bot_conf = world_conf[:, int(h_p * 0.70):, :].reshape(-1)
        valid = np.isfinite(bot_pts).all(axis=1) & (bot_conf > float(np.percentile(bot_conf, 35)))
        pts = bot_pts[valid]
        if len(pts) < 40:
            return rough_up

        # Берём нижний слой (пол) по проекции на rough_up
        heights = pts @ rough_up
        low_thresh = float(np.percentile(heights, 28))
        floor_pts = pts[heights <= low_thresh]
        if len(floor_pts) < 25:
            return rough_up

        centered = floor_pts - floor_pts.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        normal = _normalize_vec(vt[-1], rough_up)
        if float(np.dot(normal, rough_up)) < 0.0:
            normal = -normal
        # Защита от слишком наклонного шума (например, наклонный диван вместо пола)
        if float(np.dot(normal, rough_up)) < math.cos(math.radians(28.0)):
            return rough_up
        return normal
    except Exception:
        return rough_up


def encode_vggt_mesh_view(
    pts_grid: np.ndarray,
    conf_grid: np.ndarray,
    bounds: list[float],
) -> dict[str, Any]:
    """Кодирует плотную 3D-сетку точек VGGT [rows, cols, 3] в компактный little-endian uint16+uint8 base64."""
    rows, cols = int(pts_grid.shape[0]), int(pts_grid.shape[1])
    b_min = np.array(bounds[:3], dtype=np.float32)
    b_max = np.array(bounds[3:6], dtype=np.float32)
    span = np.maximum(1e-4, b_max - b_min)
    pts_safe = np.nan_to_num(pts_grid.astype(np.float32), nan=0.0, posinf=float(b_max[0]), neginf=float(b_min[0]))
    norm = np.clip((pts_safe - b_min[None, None, :]) / span[None, None, :], 0.0, 1.0)
    q_u16 = np.round(norm * 65535.0).astype("<u2")
    conf_u8 = np.clip(np.nan_to_num(conf_grid, nan=0.0) / 3.0 * 255.0, 0.0, 255.0).astype(np.uint8)
    return {
        "vggt_points_b64": base64.b64encode(q_u16.tobytes()).decode("ascii"),
        "vggt_conf_b64": base64.b64encode(conf_u8.tobytes()).decode("ascii"),
        "vggt_mesh_cols": cols,
        "vggt_mesh_rows": rows,
        "vggt_bounds": [round(float(v), 4) for v in bounds],
    }


def align_vggt_world_to_room(
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
    world_points: np.ndarray,
    world_conf: np.ndarray,
    depth_maps: np.ndarray,
    user_dims: dict[str, Any] | None = None,
    image_sizes: list[tuple[int, int]] | None = None,
    vggt_hw: tuple[int, int] | None = None,
    auto_dims: bool = True,
    crop_boxes: list[tuple[int, int, int, int]] | None = None,
    mesh_cols: int = 128,
    mesh_rows: int = 96,
    anchor_view_idx: int = 0,
    build_full_depths: bool = True,
) -> dict[str, Any]:
    """
    Преобразует сырые предсказания VGGT (`extrinsics`, `intrinsics`, `world_points`, `depth`)
    в метрическую систему координат Three.js комнаты `[0..W, 0..H, 0..L]`.
    """
    spec = user_dims or {}
    user_w = max(2.0, min(12.0, float(spec.get("width_m", 3.2))))
    user_l = max(2.0, min(12.0, float(spec.get("length_m", 4.4))))
    user_h = max(2.1, min(4.8, float(spec.get("height_m", 2.7))))

    ext = np.asarray(extrinsics, dtype=np.float64)
    intr = np.asarray(intrinsics, dtype=np.float64)
    pts = np.asarray(world_points, dtype=np.float64)
    conf = np.asarray(world_conf, dtype=np.float64)
    dep = np.asarray(depth_maps, dtype=np.float64)
    if dep.ndim == 4:
        dep = dep[..., 0]

    s_cnt, h_p, w_p = pts.shape[0], pts.shape[1], pts.shape[2]
    if vggt_hw is not None:
        vh, vw = int(vggt_hw[0]), int(vggt_hw[1])
    else:
        vh, vw = h_p, w_p

    cam_centers = []
    cam_fwds = []
    cam_ups = []
    fov_vs = []
    fov_hs = []

    for i in range(s_cnt):
        R = ext[i, :3, :3]
        t = ext[i, :3, 3]
        c_pos = -(R.T @ t)
        fwd = _normalize_vec(R[2, :], np.array([0.0, 0.0, 1.0]))
        up = _normalize_vec(-R[1, :], np.array([0.0, -1.0, 0.0]))
        cam_centers.append(c_pos)
        cam_fwds.append(fwd)
        cam_ups.append(up)

        fy = max(1e-3, float(intr[i, 1, 1]))
        fx = max(1e-3, float(intr[i, 0, 0]))
        fov_v = math.degrees(2.0 * math.atan((vh * 0.5) / fy))
        fov_h = math.degrees(2.0 * math.atan((vw * 0.5) / fx))
        fov_vs.append(float(np.clip(fov_v, 36.0, 86.0)))
        fov_hs.append(float(np.clip(fov_h, 30.0, 108.0)))

    cam_centers_arr = np.stack(cam_centers, axis=0)
    rough_up = _normalize_vec(np.mean(cam_ups, axis=0), np.array([0.0, 1.0, 0.0]))
    axis_y = _estimate_floor_up_vector(pts, conf, rough_up)

    # Ось -Z совпадает с горизонтальным направлением опорной камеры (yaw_anchor ~ 0°)
    a_idx = max(0, min(s_cnt - 1, int(anchor_view_idx or 0)))
    fwd0_horiz = cam_fwds[a_idx] - np.dot(cam_fwds[a_idx], axis_y) * axis_y
    fwd0_horiz = _normalize_vec(fwd0_horiz, np.array([0.0, 0.0, -1.0]))
    axis_z = -fwd0_horiz
    axis_x = _normalize_vec(np.cross(axis_y, axis_z), np.array([1.0, 0.0, 0.0]))
    axis_z = _normalize_vec(np.cross(axis_x, axis_y), axis_z)

    # Матрица поворота из VGGT world в Three.js базис (строки = axis_x, axis_y, axis_z)
    R_align = np.stack([axis_x, axis_y, axis_z], axis=0)

    flat_pts = pts.reshape(-1, 3)
    flat_conf = conf.reshape(-1)
    valid_mask = np.isfinite(flat_pts).all(axis=1) & (flat_conf > float(np.percentile(flat_conf, 30)))
    sel_pts = flat_pts[valid_mask]
    if len(sel_pts) < 32:
        sel_pts = flat_pts[np.isfinite(flat_pts).all(axis=1)]

    aligned_pts = (sel_pts @ R_align.T) if len(sel_pts) > 0 else np.zeros((1, 3), dtype=np.float64)
    aligned_cams = cam_centers_arr @ R_align.T
    aligned_fwds = np.stack(cam_fwds, axis=0) @ R_align.T

    # Определяем робастные габариты облака точек и камер для масштаба в метры
    all_x = np.concatenate([aligned_pts[:, 0], aligned_cams[:, 0]])
    all_y = np.concatenate([aligned_pts[:, 1], aligned_cams[:, 1]])
    all_z = np.concatenate([aligned_pts[:, 2], aligned_cams[:, 2]])

    x_lo, x_hi = np.percentile(all_x, [4, 96])
    y_lo, y_hi = np.percentile(all_y, [2, 98])
    z_lo, z_hi = np.percentile(all_z, [4, 96])

    raw_w = max(0.05, float(x_hi - x_lo))
    raw_h = max(0.05, float(y_hi - y_lo))
    raw_l = max(0.05, float(z_hi - z_lo))
    raw_diag = max(0.1, math.hypot(raw_w, raw_l))
    user_diag = math.hypot(user_w, user_l)

    if auto_dims:
        # Оцениваем естественный метрический масштаб по вертикали (стандартный потолок ~2.7м + уровень глаз ~1.45м)
        scale_ceil = 2.70 / raw_h
        cam_above_floor_raw = float(np.median(aligned_cams[:, 1] - y_lo))
        if 0.22 * raw_h <= cam_above_floor_raw <= 0.82 * raw_h:
            scale_eye = 1.45 / cam_above_floor_raw
            scale = float(np.clip(0.55 * scale_ceil + 0.45 * scale_eye, scale_ceil * 0.72, scale_ceil * 1.32))
        else:
            scale = float(scale_ceil)

        room_w = float(np.clip(raw_w * scale, 2.0, 10.5))
        room_l = float(np.clip(raw_l * scale, 2.0, 10.5))
        room_h = float(np.clip(raw_h * scale, 2.35, 3.60))

        # Защита от сжатия комнаты в «кладовку» 2.0x2.0 м на 1 фото или узких вертикальных кадрах
        cam_span_xz = float(
            np.hypot(
                float(aligned_cams[:, 0].max() - aligned_cams[:, 0].min()),
                float(aligned_cams[:, 2].max() - aligned_cams[:, 2].min()),
            )
        ) if s_cnt > 1 else 0.0
        yaw_spread = 0.0
        if s_cnt > 1:
            yaws_rad = np.arctan2(aligned_fwds[:, 0], -aligned_fwds[:, 2])
            cos_mean = float(np.mean(np.cos(yaws_rad)))
            sin_mean = float(np.mean(np.sin(yaws_rad)))
            yaw_spread = 1.0 - math.hypot(cos_mean, sin_mean)

        if s_cnt == 1:
            # На одном вертикальном фото VGGT видит лишь узкий конус ~55°, а глубина за спиной не видна
            portrait_factor = 1.18 if (fov_vs and fov_hs and fov_vs[0] > fov_hs[0]) else 1.0
            room_w = max(room_w, round(min(3.2, max(2.35, room_w * 1.16 * portrait_factor)), 2))
            room_l = max(room_l, round(min(3.8, max(2.65, room_l * 1.24)), 2))
        elif (cam_span_xz < 0.55 and yaw_spread > 0.15) or (room_w <= 2.15 and room_l <= 2.15):
            # Панорамная съёмка с одной точки / узкие вертикальные кадры часто сжимают глубину стен
            room_w = max(room_w, round(min(3.4, max(2.45, room_w * 1.18)), 2))
            room_l = max(room_l, round(min(3.8, max(2.60, room_l * 1.22)), 2))

        # Защита от слишком узкой колбасы при съёмке одной стены (мало ракурсов)
        max_side = max(room_w, room_l)
        if min(room_w, room_l) < max_side * 0.42:
            min_ok = max(2.2, round(max_side * 0.58, 2))
            if room_w < room_l:
                room_w = min_ok
            else:
                room_l = min_ok
    else:
        scale_diag = user_diag / raw_diag
        scale_h = user_h / raw_h
        # Ручной режим: опираемся на заданные пользователем габариты
        scale = float(np.clip(0.72 * scale_diag + 0.28 * scale_h, scale_diag * 0.65, scale_diag * 1.45))
        room_w = float(np.clip(raw_w * scale, max(2.2, user_w * 0.75), min(11.0, user_w * 1.45)))
        room_l = float(np.clip(raw_l * scale, max(2.2, user_l * 0.75), min(11.0, user_l * 1.45)))
        room_h = float(np.clip(raw_h * scale, max(2.25, user_h * 0.85), min(4.2, user_h * 1.25)))
        if max(room_w, room_l) / max(0.5, min(room_w, room_l)) > 3.2:
            room_w = 0.5 * room_w + 0.5 * user_w
            room_l = 0.5 * room_l + 0.5 * user_l

    cam_scaled = (aligned_cams - np.array([x_lo, y_lo, z_lo])) * scale
    # Центрируем горизонтальное положение камер внутри [0..room_w] x [0..room_l]
    pts_mid_x = 0.5 * raw_w * scale
    pts_mid_z = 0.5 * raw_l * scale
    shift_x = room_w * 0.5 - pts_mid_x
    shift_z = room_l * 0.5 - pts_mid_z

    camera_poses: list[dict[str, float]] = []
    for i in range(s_cnt):
        cx = float(np.clip(cam_scaled[i, 0] + shift_x, 0.22, max(0.45, room_w - 0.22)))
        cy = float(np.clip(cam_scaled[i, 1], 0.55, max(1.10, room_h - 0.22)))
        cz = float(np.clip(cam_scaled[i, 2] + shift_z, 0.22, max(0.45, room_l - 0.22)))

        fx, fy, fz = aligned_fwds[i]
        pitch_deg = math.degrees(math.asin(float(np.clip(fy, -0.96, 0.96))))
        yaw_deg = math.degrees(math.atan2(float(fx), float(-fz)))

        camera_poses.append({
            "x_m": round(cx, 3),
            "y_m": round(cy, 3),
            "z_m": round(cz, 3),
            "yaw_deg": round(yaw_deg, 2),
            "pitch_deg": round(pitch_deg, 2),
            "fov_deg": round(fov_vs[i], 2),
        })

    aligned_depth_images: list[Image.Image] = []
    vggt_meshes: list[dict[str, Any]] = []
    if build_full_depths:
        valid_dep = dep[np.isfinite(dep) & (dep > 1e-4)]
        if len(valid_dep) > 16:
            d_near = float(np.percentile(valid_dep, 3))
            d_far = float(np.percentile(valid_dep, 97))
            if d_far <= d_near + 1e-4:
                d_far = d_near + 1.0
        else:
            d_near, d_far = 0.5, 5.0
    else:
        d_near, d_far = 0.5, 5.0

    bounds = [-0.45, -0.25, -0.45, room_w + 0.45, room_h + 0.35, room_l + 0.45]
    pts_room_all = (pts.reshape(-1, 3) @ R_align.T - np.array([x_lo, y_lo, z_lo])) * scale + np.array([shift_x, 0.0, shift_z])
    pts_room_all = pts_room_all.reshape(s_cnt, h_p, w_p, 3).astype(np.float32)

    for i in range(s_cnt):
        x0_c, y0_c, x1_c, y1_c = (0, 0, w_p, h_p)
        if crop_boxes and i < len(crop_boxes):
            cb = crop_boxes[i]
            x0_c = max(0, min(w_p - 4, int(round(cb[0] * w_p / max(1, vw)))))
            y0_c = max(0, min(h_p - 4, int(round(cb[1] * h_p / max(1, vh)))))
            x1_c = max(x0_c + 4, min(w_p, int(round(cb[2] * w_p / max(1, vw)))))
            y1_c = max(y0_c + 4, min(h_p, int(round(cb[3] * h_p / max(1, vh)))))

        if build_full_depths:
            dep_crop = dep[i, y0_c:y1_c, x0_c:x1_c]
            d_i = np.clip(dep_crop, d_near, d_far)
            norm_far = (d_i - d_near) / max(1e-4, d_far - d_near)
            disp_u8 = np.clip((1.0 - norm_far) * 235.0 + 12.0, 8.0, 248.0).astype(np.uint8)
            d_pil = Image.fromarray(disp_u8, mode="L")
            if image_sizes and i < len(image_sizes):
                tw, th = image_sizes[i]
                if d_pil.size != (tw, th):
                    d_pil = d_pil.resize((tw, th), Image.Resampling.BILINEAR)
            aligned_depth_images.append(d_pil)

        pts_crop = pts_room_all[i, y0_c:y1_c, x0_c:x1_c, :]
        conf_crop = conf[i, y0_c:y1_c, x0_c:x1_c].astype(np.float32)
        pts_grid = cv2.resize(pts_crop, (mesh_cols, mesh_rows), interpolation=cv2.INTER_LINEAR)
        conf_grid = cv2.resize(conf_crop, (mesh_cols, mesh_rows), interpolation=cv2.INTER_AREA)
        vggt_meshes.append(encode_vggt_mesh_view(pts_grid, conf_grid, bounds))

    mean_conf = float(np.clip(np.mean(conf) / 3.0, 0.0, 1.0)) if conf.size else 0.5
    baseline_m = float(np.max(np.linalg.norm(cam_scaled - cam_scaled[0:1], axis=1))) if s_cnt > 1 else 0.0

    # Оценка непрямоугольного контура комнаты по 3D-облаку VGGT (при слабом отличии — rect)
    room_shape = "rect"
    room_polygon = [[0.0, 0.0], [round(room_w, 2), 0.0], [round(room_w, 2), round(room_l, 2)], [0.0, round(room_l, 2)]]
    try:
        from modules.room_geometry import extract_room_polygon_from_pointcloud
        pts_flat = pts_room_all.reshape(-1, 3)
        conf_flat = conf.reshape(-1) if conf.size == pts_flat.shape[0] else None
        if conf_flat is not None and pts_flat.shape[0] > 400:
            c_thr = float(np.percentile(conf_flat, 35))
            pts_flat = pts_flat[conf_flat >= c_thr]
        room_shape, room_polygon = extract_room_polygon_from_pointcloud(
            pts_flat,
            width_m=round(room_w, 2),
            length_m=round(room_l, 2),
            height_m=round(room_h, 2),
        )
    except Exception:
        pass

    return {
        "source": "vggt_1b",
        "room_dims": {
            "width_m": round(room_w, 2),
            "length_m": round(room_l, 2),
            "height_m": round(room_h, 2),
            "room_shape": room_shape,
            "room_polygon": room_polygon,
        },
        "room_shape": room_shape,
        "room_polygon": room_polygon,
        "camera_poses": camera_poses,
        "depth_images": aligned_depth_images,
        "vggt_meshes": vggt_meshes,
        "confidence": round(mean_conf, 3),
        "baseline_m": round(baseline_m, 3),
    }


def _fallback_multiview_geometry(
    images: list[Image.Image],
    user_dims: dict[str, Any] | None = None,
    angle_hints: list[float] | None = None,
) -> dict[str, Any]:
    """Быстрый детерминированный фолбэк для тестов/офлайн-режима без весов VGGT."""
    spec = user_dims or {}
    w_m = max(2.0, float(spec.get("width_m", 3.2)))
    l_m = max(2.0, float(spec.get("length_m", 4.4)))
    h_m = max(2.1, float(spec.get("height_m", 2.7)))
    eye_y = min(h_m - 0.30, 1.48)
    n = max(1, len(images))
    poses: list[dict[str, float]] = []

    for i in range(n):
        im = images[i] if i < len(images) else None
        aspect = (im.size[0] / max(1.0, float(im.size[1]))) if im is not None else 1.33
        fov_v = 66.0 if aspect < 0.92 else 58.0
        if angle_hints and i < len(angle_hints) and angle_hints[i] is not None:
            yaw = float(angle_hints[i])
        elif n == 1:
            yaw = 0.0
        else:
            step = max(35.0, min(90.0, 360.0 / n))
            yaw = (i - (n - 1) * 0.5) * step if n <= 3 else i * (360.0 / n)

        rad = math.radians(yaw)
        # Размещаем виртуальные камеры ближе к противоположным точкам обзора комнаты
        cx = float(np.clip(w_m * 0.5 - math.sin(rad) * w_m * 0.22, 0.25, w_m - 0.25))
        cz = float(np.clip(l_m * 0.5 + math.cos(rad) * l_m * 0.28, 0.25, l_m - 0.25))
        poses.append({
            "x_m": round(cx, 3),
            "y_m": round(eye_y, 3),
            "z_m": round(cz, 3),
            "yaw_deg": round(yaw, 2),
            "pitch_deg": -4.0,
            "fov_deg": fov_v,
        })

    return {
        "source": "heuristic_fallback",
        "room_dims": {"width_m": round(w_m, 2), "length_m": round(l_m, 2), "height_m": round(h_m, 2)},
        "camera_poses": poses,
        "depth_images": [],
        "confidence": 0.35,
        "baseline_m": 0.0,
    }


def reconstruct_multiview_geometry(
    images: list[Image.Image],
    user_dims: dict[str, Any] | None = None,
    angle_hints: list[float] | None = None,
    allow_model: bool = True,
    unload_after: bool = True,
    auto_dims: bool = True,
    anchor_view_idx: int = 0,
    build_full_depths: bool = True,
    max_model_views: int = 8,
) -> dict[str, Any]:
    """
    Выполняет 3D-реконструкцию поз камер, габаритов комнаты и согласованной глубины
    по 1..N фотографиям или кадрам видео через facebook/VGGT-1B (в fp16 на GPU).
    При >8 кадрах (например, 12 кадров видео) выбирает до 8 опорных кадров для защиты 8 GB VRAM от свопинга.
    """
    if not images:
        return _fallback_multiview_geometry([], user_dims=user_dims, angle_hints=angle_hints)

    if allow_model and is_vggt_cached():
        try:
            import time
            import torch
            from vggt.utils.pose_enc import pose_encoding_to_extri_intri

            t0 = time.perf_counter()
            n_total = len(images)
            # Для быстрой оценки размеров (build_full_depths=False) берём до 4 опорных кадров 252px без depth_head -> укладывается в 8 GB VRAM без свопа
            eff_max_views = max(2, int(max_model_views))
            target_side = 518
            if not build_full_depths:
                eff_max_views = min(eff_max_views, 4)
                target_side = 252

            if n_total > eff_max_views:
                sel_indices = sorted(set(int(round(i * (n_total - 1) / (eff_max_views - 1))) for i in range(eff_max_views)))
                # Обязательно включаем опорный ракурс в выборку VGGT
                eff_anchor = max(0, min(n_total - 1, int(anchor_view_idx or 0)))
                if eff_anchor not in sel_indices:
                    sel_indices[0] = eff_anchor
                    sel_indices = sorted(set(sel_indices))
                sub_images = [images[i] for i in sel_indices]
                sub_anchor = sel_indices.index(eff_anchor)
            else:
                sel_indices = list(range(n_total))
                sub_images = list(images)
                sub_anchor = max(0, min(n_total - 1, int(anchor_view_idx or 0)))

            device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cuda":
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            t_load_s = time.perf_counter()
            model = _load_vggt_model(device=device)
            load_elapsed = time.perf_counter() - t_load_s
            if model is not None:
                batch, crop_boxes = _preprocess_pils_for_vggt(sub_images, target_long_side=target_side, return_crop_boxes=True)
                vh, vw = int(batch.shape[-2]), int(batch.shape[-1])
                use_half = device == "cuda"
                inp = batch.unsqueeze(0).to(device=device, dtype=(torch.float16 if use_half else torch.float32))

                t_fwd_s = time.perf_counter()
                with torch.inference_mode():
                    if use_half:
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            tokens, patch_start_idx = model.aggregator(inp)
                            pose_enc_list = model.camera_head(tokens)
                            depth_t = model.depth_head(tokens, images=inp, patch_start_idx=patch_start_idx)[0] if build_full_depths else None
                            pts3d_t, pts3d_conf_t = model.point_head(tokens, images=inp, patch_start_idx=patch_start_idx)
                    else:
                        tokens, patch_start_idx = model.aggregator(inp)
                        pose_enc_list = model.camera_head(tokens)
                        depth_t = model.depth_head(tokens, images=inp, patch_start_idx=patch_start_idx)[0] if build_full_depths else None
                        pts3d_t, pts3d_conf_t = model.point_head(tokens, images=inp, patch_start_idx=patch_start_idx)
                    extri, intri = pose_encoding_to_extri_intri(pose_enc_list[-1].float(), (vh, vw))
                if device == "cuda":
                    try:
                        torch.cuda.synchronize()
                    except Exception:
                        pass
                fwd_elapsed = time.perf_counter() - t_fwd_s

                ext_np = extri.squeeze(0).detach().float().cpu().numpy()
                int_np = intri.squeeze(0).detach().float().cpu().numpy()
                pts_np = pts3d_t.squeeze(0).detach().float().cpu().numpy()
                conf_np = pts3d_conf_t.squeeze(0).detach().float().cpu().numpy()
                dep_np = (
                    depth_t.squeeze(0).detach().float().cpu().numpy()
                    if depth_t is not None
                    else np.zeros((len(sub_images), vh, vw), dtype=np.float32)
                )

                if unload_after:
                    unload_vggt()

                t_align_s = time.perf_counter()
                aligned_sub = align_vggt_world_to_room(
                    extrinsics=ext_np,
                    intrinsics=int_np,
                    world_points=pts_np,
                    world_conf=conf_np,
                    depth_maps=dep_np,
                    user_dims=user_dims,
                    image_sizes=[im.size for im in sub_images],
                    vggt_hw=(vh, vw),
                    auto_dims=auto_dims,
                    crop_boxes=crop_boxes,
                    anchor_view_idx=sub_anchor,
                    build_full_depths=build_full_depths,
                )
                align_elapsed = time.perf_counter() - t_align_s
                aligned_sub["timings"] = {
                    "total_s": round(time.perf_counter() - t0, 3),
                    "load_s": round(load_elapsed, 3),
                    "forward_s": round(fwd_elapsed, 3),
                    "align_s": round(align_elapsed, 3),
                    "device": device,
                    "views_used": len(sub_images),
                    "res_hw": [vh, vw],
                }
                if len(sel_indices) == n_total:
                    return aligned_sub

                # Разворачиваем позы и данные на все n_total кадров через ближайшего калиброванного соседа
                sub_poses = aligned_sub.get("camera_poses") or []
                sub_depths = aligned_sub.get("depth_images") or []
                sub_meshes = aligned_sub.get("vggt_meshes") or []
                full_poses, full_depths, full_meshes = [], [], []
                for orig_i in range(n_total):
                    nearest_k = min(range(len(sel_indices)), key=lambda k: abs(sel_indices[k] - orig_i))
                    if sub_poses:
                        full_poses.append(dict(sub_poses[nearest_k]))
                    if sub_depths:
                        full_depths.append(sub_depths[nearest_k])
                    if sub_meshes:
                        full_meshes.append(dict(sub_meshes[nearest_k]))
                aligned_sub["camera_poses"] = full_poses
                aligned_sub["depth_images"] = full_depths
                aligned_sub["vggt_meshes"] = full_meshes
                return aligned_sub
        except Exception as exc:
            _VGGT_CACHE["error"] = str(exc)
            if unload_after:
                unload_vggt()

    return _fallback_multiview_geometry(images, user_dims=user_dims, angle_hints=angle_hints)
