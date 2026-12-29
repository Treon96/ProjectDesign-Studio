"""
Построение объёмной 3D-сцены непосредственно из сгенерированных AI-дизайнов:
  - оценка плотной карты глубины (Depth-Anything или быстрый детерминированный fallback) по ГОТОВОМУ рендеру,
  - передача высокодетальной сетки глубины в base64-uint8 (128x96) и калиброванных параметров камеры
    для обратной 3D-проекции (Unprojection) с отсечением резких скачков границ объектов в WebGL/Three.js.
"""
from __future__ import annotations

import base64
import math
from typing import Any

import cv2
import numpy as np
from PIL import Image


def _effective_footprint_half_extents(obj: dict[str, Any]) -> tuple[float, float]:
    w = max(0.2, float(obj.get("w_m", 0.7) or 0.7))
    d = max(0.2, float(obj.get("d_m", 0.6) or 0.6))
    rad = math.radians(float(obj.get("rot_deg", 0.0) or 0.0))
    c, s = abs(math.cos(rad)), abs(math.sin(rad))
    return 0.5 * (w * c + d * s), 0.5 * (w * s + d * c)


def _is_duplicate_solid_object(cand: dict[str, Any], existing: list[dict[str, Any]]) -> bool:
    """
    Кросс-ракурсная 3D-дедупликация: объединяет дубли одной мебели с разных фото
    по 3D AABB-пересечению и схожести габаритов (в т.ч. при близких категориях),
    сохраняя стоящие рядом разноразмерные предметы (журнальный столик перед диваном).
    """
    cx = float(cand.get("x_m", 0.0) or 0.0)
    cy = float(cand.get("y_m", 0.0) or 0.0)
    cz0 = float(cand.get("z_base_m", 0.0) or 0.0)
    ch = max(0.2, float(cand.get("h_m", 0.75) or 0.75))
    cz1 = cz0 + ch
    chw, chd = _effective_footprint_half_extents(cand)
    c_area = max(0.04, (2.0 * chw) * (2.0 * chd))
    c_vol = c_area * ch
    cat = str(cand.get("category", "")).strip().lower()
    c_view = cand.get("view_idx")

    for ex in existing:
        ex_x = float(ex.get("x_m", 0.0) or 0.0)
        ex_y = float(ex.get("y_m", 0.0) or 0.0)
        ex_z0 = float(ex.get("z_base_m", 0.0) or 0.0)
        ex_h = max(0.2, float(ex.get("h_m", 0.75) or 0.75))
        ex_z1 = ex_z0 + ex_h
        ex_hw, ex_hd = _effective_footprint_half_extents(ex)
        ex_area = max(0.04, (2.0 * ex_hw) * (2.0 * ex_hd))
        ex_vol = ex_area * ex_h

        same_cat = bool(cat) and str(ex.get("category", "")).strip().lower() == cat
        same_view = (c_view is not None) and (ex.get("view_idx") == c_view)
        if same_view and not same_cat:
            continue

        ov_z = max(0.0, min(cz1, ex_z1) - max(cz0, ex_z0))
        if ov_z <= 0.15 * min(ch, ex_h):
            continue

        ov_x = max(0.0, min(cx + chw, ex_x + ex_hw) - max(cx - chw, ex_x - ex_hw))
        ov_y = max(0.0, min(cy + chd, ex_y + ex_hd) - max(cy - chd, ex_y - ex_hd))
        overlap_ratio = (ov_x * ov_y) / min(c_area, ex_area)
        dist_xy = math.hypot(cx - ex_x, cy - ex_y)

        if same_cat and dist_xy < 0.85:
            return True

        similar_scale = (min(ch, ex_h) / max(ch, ex_h) >= 0.60) and (min(c_vol, ex_vol) / max(c_vol, ex_vol) >= 0.35)
        if not same_view and similar_scale and (overlap_ratio >= 0.38 or dist_xy < 0.55):
            return True
    return False


def _fallback_perspective_depth(pil_img: Image.Image) -> Image.Image:
    """
    Быстрый локальный фолбэк оценки глубины (255 = близко, 0 = далеко),
    если Depth-Anything недоступен офлайн или отключён в тестах.
    """
    rgb = np.array(pil_img.convert("RGB"), dtype=np.float32)
    h, w = rgb.shape[:2]
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]

    # Перспектива комнаты: потолок (верх) и боковые края ближе, центр-горизонт (стена/окно) дальше, пол (низ) ближе
    horiz_depth = 0.25 + 0.55 * (1.0 - np.abs(xs) ** 1.3)
    vert_near = np.where(ys > 0.55, (ys - 0.55) / 0.45, np.where(ys < 0.22, (0.22 - ys) / 0.22 * 0.45, 0.0))
    base_far = horiz_depth * (1.0 - vert_near * 0.65)
    base_disparity = np.clip((1.0 - base_far) * 210.0 + 25.0, 10.0, 245.0)

    # Небольшой локальный контраст для выделения передних предметов
    gray = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    edges = cv2.Sobel(gray, cv2.CV_32F, 1, 1, ksize=3)
    relief = np.clip(base_disparity + np.clip(np.abs(edges) * 0.08, 0.0, 20.0), 8.0, 250.0)
    smooth = cv2.GaussianBlur(relief.astype(np.uint8), (9, 9), 0)
    return Image.fromarray(smooth, mode="L")


def estimate_rendered_depth(pil_img: Image.Image, allow_model: bool = True) -> Image.Image:
    """
    Вычисляет карту глубины именно для СГЕНЕРИРОВАННОГО дизайн-рендера (а не старого фото).
    Конвенция: 255 = ближе всего к камере, 0 = дальше всего.
    """
    if allow_model:
        try:
            from modules.local_render_engine import _get_raw_depth_map

            depth_rgb = _get_raw_depth_map(pil_img)
            return depth_rgb.convert("L")
        except Exception:
            pass
    return _fallback_perspective_depth(pil_img)


def encode_depth_uint8_b64(depth_img: Image.Image, cols: int = 128, rows: int = 96) -> str:
    """Кодирует карту глубины в компактный base64 массив uint8 размером cols * rows."""
    gray = depth_img.convert("L").resize((cols, rows), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.uint8)
    # Edge-preserving сглаживание: сохраняет чёткие силуэты мебели и стен без ступенчатого шума
    arr_smooth = cv2.bilateralFilter(arr, d=5, sigmaColor=24, sigmaSpace=24)
    return base64.b64encode(arr_smooth.tobytes()).decode("ascii")


def _rgba_pil_to_png_data_url(pil_rgba: Image.Image, max_side: int = 896) -> str:
    """Кодирует RGBA-слой передней мебели в PNG data URL с сохранением прозрачности."""
    import io

    im = pil_rgba.convert("RGBA")
    w, h = im.size
    if max(w, h) > max_side:
        sc = max_side / float(max(w, h))
        im = im.resize((max(32, int(round(w * sc))), max(32, int(round(h * sc)))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_volumetric_3d_payload(
    layout_spec: dict[str, Any],
    views: list[dict[str, Any]],
    selectable_zones: list[dict[str, Any]] | None = None,
    active_view_idx: int = 0,
    cols: int = 128,
    rows: int = 96,
    allow_depth_model: bool = True,
    allow_layers: bool | None = None,
    is_layout_render: bool = False,
    allow_solid_3d: bool | None = None,
    use_triposr: bool = False,
    source_images: list[Image.Image] | None = None,
    auto_dims: bool = False,
) -> dict[str, Any]:
    """
    Собирает расширенный 3D payload для твёрдотельной 3D-сцены (Projective Solid 3D / TripoSR GLB),
    VGGT-калибровки многоракурсной геометрии и двухслойного разделения SAM 2 + Big-LaMa.
    """
    from modules.object_3d_gen import build_solid_3d_objects_for_view
    from modules.room_3d_viewer import _img_to_data_url, build_viewer_payload
    from modules.scene_layering import build_layered_room_assets
    from modules.vggt_reconstructor import reconstruct_multiview_geometry

    use_layers = False if is_layout_render else bool(allow_depth_model if allow_layers is None else allow_layers)
    use_solid_3d = bool(allow_depth_model if allow_solid_3d is None else allow_solid_3d) or bool(is_layout_render)
    spec = dict(layout_spec or {})
    w_m = float(spec.get("width_m", 3.0))
    l_m = float(spec.get("length_m", 4.0))
    h_m = float(spec.get("height_m", 2.7))

    # Block 3: Восстановление реальных 3D-поз камер и метрических габаритов через VGGT-1B
    vggt_meta: dict[str, Any] = {"source": "none", "confidence": 0.0, "baseline_m": 0.0}
    valid_view_dicts = [v for v in (views or []) if isinstance(v, dict) and v.get("image") is not None]
    is_photo_or_video_multiview = (
        not is_layout_render
        and bool(valid_view_dicts)
        and not all(v.get("source_type") == "circular_layout" or v.get("is_layout_render") for v in valid_view_dicts)
    )
    if is_photo_or_video_multiview:
        already_vggt = all(v.get("vggt_calibrated") and isinstance(v.get("camera_pose"), dict) for v in valid_view_dicts)
        has_all_meshes = all(v.get("vggt_points_b64") for v in valid_view_dicts)
        if already_vggt and (has_all_meshes or not allow_depth_model):
            cached_meta = valid_view_dicts[0].get("vggt_meta") or {}
            vggt_meta = {
                "source": str(cached_meta.get("source", "vggt_1b")),
                "confidence": float(cached_meta.get("confidence", 0.5)),
                "baseline_m": float(cached_meta.get("baseline_m", 0.0)),
            }
            if isinstance(cached_meta.get("room_dims"), dict):
                w_m = float(cached_meta["room_dims"].get("width_m", w_m))
                l_m = float(cached_meta["room_dims"].get("length_m", l_m))
                h_m = float(cached_meta["room_dims"].get("height_m", h_m))
                spec["width_m"], spec["length_m"], spec["height_m"] = w_m, l_m, h_m
        elif not all(isinstance(v.get("camera_pose"), dict) for v in valid_view_dicts) or (allow_depth_model and not has_all_meshes):
            use_src = (
                source_images is not None
                and len(source_images) == len(valid_view_dicts)
                and len(source_images) >= 2
            )
            recon_imgs = list(source_images) if use_src else [v["image"] for v in valid_view_dicts]
            angle_hints = [v.get("angle_deg") for v in valid_view_dicts]
            geom = reconstruct_multiview_geometry(
                images=recon_imgs,
                user_dims={"width_m": w_m, "length_m": l_m, "height_m": h_m},
                angle_hints=angle_hints,
                allow_model=bool(allow_depth_model),
                auto_dims=bool(auto_dims),
            )
            vggt_meta = {
                "source": str(geom.get("source", "heuristic_fallback")),
                "confidence": float(geom.get("confidence", 0.35)),
                "baseline_m": float(geom.get("baseline_m", 0.0)),
            }
            cal_dims = geom.get("room_dims")
            if geom.get("source") == "vggt_1b" and float(geom.get("confidence", 0.0)) >= 0.20 and isinstance(cal_dims, dict):
                w_m = float(cal_dims.get("width_m", w_m))
                l_m = float(cal_dims.get("length_m", l_m))
                h_m = float(cal_dims.get("height_m", h_m))
                spec["width_m"], spec["length_m"], spec["height_m"] = w_m, l_m, h_m
            vggt_meta["room_dims"] = {"width_m": w_m, "length_m": l_m, "height_m": h_m}

            cal_poses = geom.get("camera_poses") or []
            cal_depths = geom.get("depth_images") or []
            cal_meshes = geom.get("vggt_meshes") or []
            for vi, vd in enumerate(valid_view_dicts):
                if vi < len(cal_poses):
                    pose = cal_poses[vi]
                    vd["camera_pose"] = dict(pose)
                    if geom.get("source") == "vggt_1b" or vd.get("fov_v_deg") is None:
                        vd["fov_v_deg"] = float(pose.get("fov_deg", 58.0))
                    vd["angle_deg"] = float(pose.get("yaw_deg", vd.get("angle_deg", 0.0)))
                    vd["vggt_calibrated"] = (geom.get("source") == "vggt_1b")
                    vd["vggt_meta"] = dict(vggt_meta)
                if not use_src and vi < len(cal_depths) and vd.get("render_depth") is None:
                    vd["render_depth"] = cal_depths[vi]
                if vi < len(cal_meshes) and isinstance(cal_meshes[vi], dict):
                    vd.update(cal_meshes[vi])

    room_diag = max(3.2, math.hypot(w_m, l_m))

    n_views = max(1, len(views or []))
    prepared_depths: list[Image.Image] = []
    prepared_layers: list[dict[str, Any] | None] = []
    first_clean_bg: Image.Image | None = None

    # При длинных сериях (>6 ракурсов) строим двухслойный SAM2+LaMa фон только для 6 опорных ракурсов,
    # которые реально используются проекционным 3D-шейдером.
    layer_target_indices: set[int] = set(range(len(views or [])))
    if use_layers and len(views or []) > 6:
        layer_target_indices = {int(round(k * (len(views) - 1) / 5)) for k in range(6)}

    for idx, v in enumerate(views or []):
        img = v.get("image") if isinstance(v, dict) else v
        if img is None:
            prepared_depths.append(Image.new("L", (64, 64), 128))
            prepared_layers.append(None)
            continue

        # Берём кэшированную глубину (или готовую карту глубины ControlNet для расстановки, чтобы не гонять лишний Depth-Anything)
        render_depth = v.get("render_depth") if isinstance(v, dict) else None
        if render_depth is None and is_layout_render and isinstance(v, dict):
            render_depth = v.get("depth")
        if render_depth is None:
            render_depth = estimate_rendered_depth(img, allow_model=allow_depth_model)
            if isinstance(v, dict):
                v["render_depth"] = render_depth
        prepared_depths.append(render_depth)

        v_idx = int(v.get("view_idx", idx)) if isinstance(v, dict) else idx
        run_layer_here = use_layers and (idx in layer_target_indices)
        layered = v.get("layered_3d") if (use_layers and isinstance(v, dict)) else None
        if run_layer_here and layered is None:
            layered = build_layered_room_assets(
                pil_img=img,
                render_depth=render_depth,
                selectable_zones=selectable_zones,
                view_idx=v_idx,
                allow_models=bool(allow_depth_model),
                depth_estimator_fn=lambda bg_im: estimate_rendered_depth(bg_im, allow_model=allow_depth_model),
            )
            if isinstance(v, dict):
                v["layered_3d"] = layered

        if first_clean_bg is None and isinstance(layered, dict) and layered.get("clean_bg") is not None:
            first_clean_bg = layered["clean_bg"]
        prepared_layers.append(layered)

    base_payload = build_viewer_payload(
        layout_spec=spec,
        views=views,
        selectable_zones=selectable_zones,
        active_view_idx=active_view_idx,
        clean_bg_image=first_clean_bg,
    )

    volumetric_views: list[dict[str, Any]] = []
    any_layered = False
    any_camera_pose = False
    all_solid_objects: list[dict[str, Any]] = []

    for idx, v in enumerate(views or []):
        img = v.get("image") if isinstance(v, dict) else v
        if img is None:
            continue

        render_depth = prepared_depths[idx]
        layered = prepared_layers[idx]
        cam_pose = v.get("camera_pose") if isinstance(v, dict) else None

        iw, ih = img.size
        aspect = iw / max(1.0, float(ih))
        # Вертикальные фото смартфона имеют более узкий горизонтальный охват (~46°),
        # поэтому ставим их плотным стыком без огромных провалов между стенами.
        custom_fov = v.get("fov_v_deg") if isinstance(v, dict) else None
        fov_v_deg = float(custom_fov) if custom_fov is not None else (66.0 if aspect < 0.92 else 58.0)
        fov_h_deg = math.degrees(2.0 * math.atan(math.tan(math.radians(fov_v_deg * 0.5)) * aspect))

        v_idx = int(v.get("view_idx", idx)) if isinstance(v, dict) else idx
        raw_ang = v.get("angle_deg") if isinstance(v, dict) else None
        has_real_angle = (
            isinstance(v, dict)
            and v.get("source_type") in ("video_frame", "circular_layout")
            and raw_ang is not None
        )
        if has_real_angle:
            yaw_deg = float(raw_ang)
        elif n_views <= 1:
            yaw_deg = 0.0
        else:
            step_deg = max(30.0, min(360.0 / n_views, fov_h_deg * 0.88))
            total_span = step_deg * (n_views - 1)
            if n_views >= 4 and total_span >= 240.0:
                yaw_deg = idx * (360.0 / n_views)
            else:
                yaw_deg = (idx - (n_views - 1) * 0.5) * step_deg

        has_layers = bool(isinstance(layered, dict) and layered.get("has_layers") and layered.get("fg_rgba") is not None)
        vv_item: dict[str, Any] = {
            "view_idx": v_idx,
            "image_url": _img_to_data_url(img, max_side=896),
            "width": int(iw),
            "height": int(ih),
            "aspect": round(aspect, 4),
            "cols": int(cols),
            "rows": int(rows),
            "depth_b64": encode_depth_uint8_b64(render_depth, cols=cols, rows=rows),
            "yaw_deg": round(yaw_deg, 2),
            "fov_deg": fov_v_deg,
            "fov_h_deg": round(fov_h_deg, 1),
            "z_near": 0.65,
            "z_far": round(max(3.6, room_diag * 1.15), 2),
            "cut_threshold": 0.65,
            "has_layers": has_layers,
            "layer_method": layered.get("method", "single_layer") if isinstance(layered, dict) else "single_layer",
        }
        if isinstance(cam_pose, dict) and cam_pose:
            vv_item["camera_pose"] = dict(cam_pose)
            any_camera_pose = True
        if isinstance(v, dict) and v.get("vggt_points_b64"):
            for k_mesh in ("vggt_points_b64", "vggt_conf_b64", "vggt_mesh_cols", "vggt_mesh_rows", "vggt_bounds"):
                if k_mesh in v:
                    vv_item[k_mesh] = v[k_mesh]
        if use_solid_3d and not is_layout_render:
            req_mode = "triposr" if use_triposr else "catalog"
            cached_objs = v.get("objects_3d") if (isinstance(v, dict) and v.get("objects_3d_mode") == req_mode) else None
            if cached_objs is None:
                cached_objs = build_solid_3d_objects_for_view(
                    pil_img=img,
                    render_depth=render_depth,
                    selectable_zones=selectable_zones,
                    layout_spec=spec,
                    view_idx=v_idx,
                    camera_pose=cam_pose if isinstance(cam_pose, dict) else None,
                    allow_model=bool(allow_depth_model),
                    use_triposr=bool(use_triposr),
                    max_objects=5,
                )
                if isinstance(v, dict):
                    v["objects_3d"] = cached_objs
                    v["objects_3d_mode"] = req_mode

            # 3D-дедупликация между ракурсами (убираем дубли одной и той же мебели по геометрии AABB и дистанции)
            deduped_for_view: list[dict[str, Any]] = []
            for cand in cached_objs or []:
                if not _is_duplicate_solid_object(cand, all_solid_objects):
                    deduped_for_view.append(cand)
                    all_solid_objects.append(cand)
            vv_item["solid_objects"] = deduped_for_view
        if has_layers and layered is not None:
            any_layered = True
            bg_img = layered["clean_bg"]
            bg_depth = layered.get("clean_bg_depth") or render_depth
            fg_mask_grid = (
                layered["fg_mask"]
                .convert("L")
                .resize((cols, rows), Image.Resampling.BILINEAR)
            )
            vv_item["bg_image_url"] = _img_to_data_url(bg_img, max_side=896)
            vv_item["bg_depth_b64"] = encode_depth_uint8_b64(bg_depth, cols=cols, rows=rows)
            vv_item["fg_image_url"] = _rgba_pil_to_png_data_url(layered["fg_rgba"], max_side=896)
            vv_item["fg_mask_b64"] = base64.b64encode(np.asarray(fg_mask_grid, dtype=np.uint8).tobytes()).decode("ascii")
            vv_item["fg_object_count"] = int(layered.get("fg_object_count", 0))

        volumetric_views.append(vv_item)

    base_payload["volumetric_views"] = volumetric_views
    base_payload["room_dims"] = {
        "width_m": w_m,
        "length_m": l_m,
        "height_m": h_m,
    }
    from modules.object_3d_gen import is_triposr_cached, reconcile_solid_objects_with_room

    if not is_layout_render and all_solid_objects:
        reconcile_solid_objects_with_room(volumetric_views, spec)

    vggt_mesh_views = sum(1 for vv in volumetric_views if vv.get("vggt_points_b64"))
    triposr_count = sum(1 for obj in all_solid_objects if obj.get("mesh_source") == "triposr")
    solid_enabled = bool(is_layout_render or any_camera_pose or all_solid_objects or use_solid_3d or vggt_mesh_views > 0)
    base_payload["solid_3d"] = {
        "enabled": solid_enabled,
        "mode": "projective_layout"
        if is_layout_render
        else ("vggt_dense_3d" if vggt_mesh_views > 0 else ("photo_solid_glb" if all_solid_objects else "projective_room")),
        "is_layout_render": bool(is_layout_render),
        "object_count": len(all_solid_objects),
        "triposr_requested": bool(use_triposr),
        "triposr_cached": bool(is_triposr_cached()),
        "triposr_count": int(triposr_count),
        "views_with_pose": sum(1 for vv in volumetric_views if vv.get("camera_pose")),
        "vggt_mesh_views": vggt_mesh_views,
        "vggt_source": vggt_meta.get("source", "none"),
        "vggt_confidence": float(vggt_meta.get("confidence", 0.0)),
        "vggt_baseline_m": float(vggt_meta.get("baseline_m", 0.0)),
    }
    base_payload["renderer_mode"] = "volumetric_layered_v2" if any_layered else "volumetric_mesh_v1"
    return base_payload


def build_technical_scene_3d_payload(
    technical_layout: dict[str, Any],
    design_views: list[dict[str, Any]] | None = None,
    selectable_zones: list[dict[str, Any]] | None = None,
    active_view_idx: int = 0,
    use_triposr: bool = False,
) -> dict[str, Any]:
    """
    Строит финальную 3D-сцену строго из полной замкнутой «технической сцены» (`technical_layout`),
    где уже отсутствуют слепые пятна, коллизии мебели и обрывные ракурсы от VGGT/фото.
    """
    from modules.object_3d_gen import is_triposr_cached
    from modules.room_3d_viewer import _extract_room_textures, build_viewer_payload

    tech = dict(technical_layout or {})
    w_m = max(1.6, float(tech.get("width_m", 3.0)))
    l_m = max(1.6, float(tech.get("length_m", 4.0)))
    h_m = max(2.1, float(tech.get("height_m", 2.7)))
    win_wall = str(tech.get("window_wall", "Сверху (Север)"))
    door_wall = str(tech.get("door_wall", "Снизу (Юг)"))
    panoramic_win = bool(tech.get("panoramic_window", True))

    spec = {
        "width_m": round(w_m, 2),
        "length_m": round(l_m, 2),
        "height_m": round(h_m, 2),
        "window_wall": win_wall,
        "door_wall": door_wall,
        "panoramic": panoramic_win,
        "panoramic_window": panoramic_win,
        "wall_hex": "#e8e4dc",
        "floor_hex": "#b8966e",
        "accent_hex": "#64748b",
        "detail_hex": "#334155",
    }
    tech_rt = tech.get("room_textures") if isinstance(tech.get("room_textures"), dict) else None
    if tech_rt:
        spec["wall_hex"] = tech_rt.get("wall_hex") or spec["wall_hex"]
        spec["floor_hex"] = tech_rt.get("floor_hex") or spec["floor_hex"]

    base_payload = build_viewer_payload(
        layout_spec=spec,
        views=design_views or [],
        selectable_zones=selectable_zones or [],
        active_view_idx=active_view_idx,
    )
    if tech_rt and not base_payload.get("room_textures"):
        base_payload["room_textures"] = tech_rt
    elif design_views and not base_payload.get("room_textures"):
        norm_v = [
            {"view_idx": int(v.get("view_idx", i)) if isinstance(v, dict) else i, "image": v.get("image") if isinstance(v, dict) else v}
            for i, v in enumerate(design_views)
            if (v.get("image") if isinstance(v, dict) else v) is not None
        ]
        if norm_v:
            base_payload["room_textures"] = _extract_room_textures(norm_v, selectable_zones=selectable_zones)

    # 4 безопасные обзорные камеры строго ВНУТРИ замкнутой технической коробки (исключает вылет за стены)
    mx = min(0.45, w_m * 0.22)
    mz = min(0.45, l_m * 0.22)
    eye_y = round(min(1.50, max(1.05, h_m * 0.56)), 3)
    interior_rig = [
        {"view_idx": 0, "angle_deg": 0.0, "x_m": round(w_m * 0.5, 3), "y_m": eye_y, "z_m": round(max(mz + 0.3, l_m - mz), 3), "yaw_deg": 0.0, "pitch_deg": -8.0, "fov_deg": 66.0},
        {"view_idx": 1, "angle_deg": 90.0, "x_m": round(mx, 3), "y_m": eye_y, "z_m": round(l_m * 0.5, 3), "yaw_deg": 90.0, "pitch_deg": -8.0, "fov_deg": 66.0},
        {"view_idx": 2, "angle_deg": 180.0, "x_m": round(w_m * 0.5, 3), "y_m": eye_y, "z_m": round(mz, 3), "yaw_deg": 180.0, "pitch_deg": -8.0, "fov_deg": 66.0},
        {"view_idx": 3, "angle_deg": -90.0, "x_m": round(max(mx + 0.3, w_m - mx), 3), "y_m": eye_y, "z_m": round(l_m * 0.5, 3), "yaw_deg": -90.0, "pitch_deg": -8.0, "fov_deg": 66.0},
    ]

    encoded_views = list(base_payload.get("views") or [])
    volumetric_views: list[dict[str, Any]] = []
    for k, pose in enumerate(interior_rig):
        ref_v = encoded_views[k] if k < len(encoded_views) else (encoded_views[0] if encoded_views else None)
        volumetric_views.append({
            "view_idx": k,
            "angle_deg": pose["angle_deg"],
            "source_type": "technical_scene",
            "image_url": (ref_v or {}).get("image_url", ""),
            "bg_image_url": "",
            "fg_rgba_url": "",
            "width": int((ref_v or {}).get("width", 512)),
            "height": int((ref_v or {}).get("height", 512)),
            "has_layers": False,
            "layer_source": "technical_scene",
            "camera_pose": pose,
            "fov_v_deg": float(pose["fov_deg"]),
            "vggt_calibrated": False,
            "solid_objects": [],
        })

    non_door_cnt = len([it for it in (tech.get("items") or []) if str(it.get("kind", "")) != "door"])
    base_payload["spec"] = spec
    base_payload["room_dims"] = {"width_m": round(w_m, 2), "length_m": round(l_m, 2), "height_m": round(h_m, 2)}
    base_payload["texture_mode"] = str(tech.get("texture_mode", "design") or "design")
    base_payload["tech_textures"] = tech.get("tech_textures") or {
        "floor_hex": "#b8966e",
        "wall_hex": "#e2e8f0",
        "ceiling_hex": "#f1f5f9",
    }
    base_payload["volumetric_views"] = volumetric_views
    base_payload["solid_3d"] = {
        "enabled": True,
        "mode": "technical_scene_3d",
        "is_layout_render": False,
        "is_technical_scene": True,
        "object_count": non_door_cnt,
        "triposr_requested": bool(use_triposr),
        "triposr_cached": bool(is_triposr_cached()),
        "triposr_count": 0,
        "views_with_pose": len(volumetric_views),
        "vggt_mesh_views": 0,
        "vggt_source": "technical_scene",
        "vggt_confidence": 1.0,
        "vggt_baseline_m": round(max(w_m, l_m), 2),
    }
    base_payload["renderer_mode"] = "volumetric_mesh_v1"
    return base_payload
