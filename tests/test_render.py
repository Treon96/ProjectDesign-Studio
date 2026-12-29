import os
import cv2
import numpy as np
from PIL import Image
import pytest
from modules.local_render_engine import (
    design_room_from_photo,
    generate_free_render,
    generate_design_variants,
    get_gpu_status,
    inpaint_consistent_layout_view,
    is_sdxl_cached,
    unload_all_models,
)
from modules.ai_architect import build_style_prompt


def _assert_valid_render_image(img: Image.Image, min_w: int = 256, min_h: int = 256) -> None:
    """Проверяет, что рендер — невырожденное RGB-изображение без NaN/чёрного/белого экрана."""
    assert isinstance(img, Image.Image)
    assert img.size[0] >= min_w and img.size[1] >= min_h, f"Неожиданный размер: {img.size}"
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    assert np.isfinite(arr).all(), "Обнаружены NaN/Inf пиксели"
    mean_v = float(arr.mean())
    std_v = float(arr.std())
    assert 5.0 < mean_v < 252.0, f"Вырожденная яркость: mean={mean_v:.2f}"
    assert std_v > 5.0, f"Вырожденный контраст (однотонный кадр): std={std_v:.2f}"


def _synth_room_raycast_slow(
    pose: dict,
    width_m: float = 4.0,
    length_m: float = 4.0,
    height_m: float = 2.8,
    w_px: int = 384,
    h_px: int = 256,
    box_occluder=None,
):
    """Аналитический raycast комнаты [0..W]x[0..H]x[0..L] -> (rgb_pil, depth_pil, edges_pil, world_depth_np)."""
    from modules.photoreal_3d_baker import _camera_basis

    cam, fwd, right, up, fov = _camera_basis(pose)
    aspect = w_px / float(h_px)
    tan_y = np.tan(np.deg2rad(fov * 0.5))
    tan_x = tan_y * aspect
    px = ((np.arange(w_px, dtype=np.float32) + 0.5) / w_px) * 2.0 - 1.0
    py = 1.0 - ((np.arange(h_px, dtype=np.float32) + 0.5) / h_px) * 2.0
    ndc_x, ndc_y = np.meshgrid(px, py)
    dirs = (
        fwd[None, None, :]
        + (ndc_x[:, :, None] * tan_x) * right[None, None, :]
        + (ndc_y[:, :, None] * tan_y) * up[None, None, :]
    )
    dirs /= np.maximum(1e-6, np.linalg.norm(dirs, axis=-1, keepdims=True))

    t_best = np.full((h_px, w_px), 24.0, dtype=np.float32)
    rgb = np.full((h_px, w_px, 3), 215, dtype=np.uint8)
    planes = [
        (0, 0.0, (205, 198, 190)),
        (0, width_m, (185, 195, 208)),
        (1, 0.0, (175, 148, 112)),
        (1, height_m, (242, 240, 236)),
        (2, 0.0, (212, 206, 198)),
        (2, length_m, (192, 198, 190)),
    ]
    for ax, val, col in planes:
        d_ax = dirs[..., ax]
        safe_d = np.where(np.abs(d_ax) > 1e-5, d_ax, 1.0)
        t = np.where(np.abs(d_ax) > 1e-5, (val - cam[ax]) / safe_d, 1e9)
        pt = cam[None, None, :] + dirs * t[:, :, None]
        inside = (
            (t > 0.08)
            & (t < t_best)
            & (pt[..., 0] >= -1e-3)
            & (pt[..., 0] <= width_m + 1e-3)
            & (pt[..., 1] >= -1e-3)
            & (pt[..., 1] <= height_m + 1e-3)
            & (pt[..., 2] >= -1e-3)
            & (pt[..., 2] <= length_m + 1e-3)
        )
        t_best = np.where(inside, t, t_best)
        for c_i in range(3):
            rgb[..., c_i] = np.where(inside, col[c_i], rgb[..., c_i])

    if box_occluder is not None:
        bmin, bmax, bcol = box_occluder
        inv_d = np.where(np.abs(dirs) > 1e-5, 1.0 / np.where(np.abs(dirs) > 1e-5, dirs, 1.0), 1e6)
        t1 = (np.array(bmin, dtype=np.float32) - cam) * inv_d
        t2 = (np.array(bmax, dtype=np.float32) - cam) * inv_d
        tmin = np.max(np.minimum(t1, t2), axis=-1)
        tmax = np.min(np.maximum(t1, t2), axis=-1)
        hit = (tmax >= np.maximum(tmin, 0.0)) & (tmin > 0.1) & (tmin < t_best)
        t_best = np.where(hit, tmin, t_best)
        for c_i in range(3):
            rgb[..., c_i] = np.where(hit, bcol[c_i], rgb[..., c_i])

    d_vis = np.clip(t_best, 0.2, 8.0)
    d_norm = (1.0 - (d_vis - d_vis.min()) / max(1e-4, float(d_vis.max() - d_vis.min()))) * 255.0
    d_u8 = d_norm.astype(np.uint8)
    depth_pil = Image.fromarray(np.stack([d_u8, d_u8, d_u8], axis=-1), mode="RGB")

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 24, 72)
    edges_pil = Image.fromarray(np.stack([edges, edges, edges], axis=-1), mode="RGB")
    return Image.fromarray(rgb, mode="RGB"), depth_pil, edges_pil, t_best


def test_build_style_prompt_includes_furniture():
    prompt, negative = build_style_prompt(
        style="Джапанди (Japandi)",
        room_type="Лоджия / Балкон / Веранда",
        area=10.8,
        wishes="место для двух котиков, спрятать мини-холодильник",
        mode="full_design",
    )
    assert "japandi" in prompt.lower()
    assert "furnished" in prompt.lower()
    assert "cat" in prompt.lower() or "pet-friendly" in prompt.lower()
    assert "mini fridge" in prompt.lower()
    assert "empty room" in negative.lower()


@pytest.mark.slow
def test_generate_free_render_returns_image():
    """Реальный smoke-тест txt2img (SD 1.5) с очисткой VRAM после завершения."""
    try:
        img = generate_free_render(
            style="Скандинавский (Scandi)",
            room="Гостиная",
            area=12.5,
            angle="front",
            engine="sd15",
        )
        _assert_valid_render_image(img, min_w=512, min_h=512)
    finally:
        unload_all_models(include_aux=True)


@pytest.mark.slow
def test_generate_design_variants_from_photo():
    """Реальный мультиракурсный тест generate_design_variants (SD 1.5) с progress_cb и проверкой структуры."""
    sample_photo = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "photo_2026-11-24_16-16-22.jpg",
    )
    if os.path.exists(sample_photo):
        src = Image.open(sample_photo).convert("RGB")
    else:
        pose = {"x_m": 2.0, "y_m": 1.4, "z_m": 3.4, "yaw_deg": 0.0, "pitch_deg": -4.0, "fov_deg": 66.0}
        occluder = ([1.4, 0.0, 1.3], [2.5, 0.85, 2.0], (165, 148, 128))
        src, _d, _e, _wd = _synth_room_raycast_slow(pose, box_occluder=occluder)

    views_in = [src, src.transpose(Image.Transpose.FLIP_LEFT_RIGHT)]
    progress_calls = []

    def _on_progress(done, total, msg):
        progress_calls.append((done, total, msg))

    try:
        variants = generate_design_variants(
            source_image=views_in,
            styles=["Скандинавский (Scandi)"],
            room_type="✨ Авто (определить по фото и тексту)",
            area=12.0,
            wishes="уютный скандинавский интерьер, светлое дерево",
            seed=101,
            steps=8,
            engine="sd15",
            progress_cb=_on_progress,
        )
        assert len(variants) == 1
        v = variants[0]
        assert v["engine"] == "sd15"
        assert len(v["views"]) == 2
        assert str(v.get("prompt_en") or "").strip()
        assert str(v.get("negative_en") or "").strip()
        for view in v["views"]:
            _assert_valid_render_image(view["image"], min_w=512, min_h=320)
            assert isinstance(view["depth"], Image.Image)
            assert isinstance(view["arch_lines"], Image.Image)
        assert progress_calls, "progress_cb не вызывался"
        assert progress_calls[-1][0] == progress_calls[-1][1]
    finally:
        unload_all_models(include_aux=True)


@pytest.mark.slow
def test_slow_360_sequential_layout_inpaint_and_uv_baker_sd15():
    """Реальный 360° пайплайн: SD1.5 база -> Z-warping -> ControlNet Inpaint -> UV-запекание 6 плоскостей."""
    from modules.photoreal_3d_baker import (
        bake_room_shell_uv_textures,
        warp_views_to_target_camera,
    )

    pose0 = {"x_m": 2.0, "y_m": 1.4, "z_m": 3.4, "yaw_deg": 0.0, "pitch_deg": -4.0, "fov_deg": 66.0}
    pose1 = {"x_m": 1.4, "y_m": 1.4, "z_m": 3.1, "yaw_deg": 50.0, "pitch_deg": -4.0, "fov_deg": 66.0}
    occluder = ([1.5, 0.0, 1.4], [2.4, 0.9, 2.0], (160, 145, 130))

    rgb0, depth0, edges0, wd0 = _synth_room_raycast_slow(pose0, box_occluder=occluder)
    _rgb1, depth1, edges1, wd1 = _synth_room_raycast_slow(pose1, box_occluder=occluder)

    prompt_en = "scandinavian living room interior, warm oak floor, white matte walls, soft daylight, photorealistic"
    negative_en = "blurry, distorted geometry, watermark, wall-mounted television"

    try:
        img0, _d0, _e0 = design_room_from_photo(
            source_image=rgb0,
            prompt_en=prompt_en,
            negative_en=negative_en,
            soft_depth_map=depth0,
            arch_lines_map=edges0,
            is_layout_render=True,
            engine="sd15",
            steps=8,
            seed=77,
        )
        _assert_valid_render_image(img0, min_w=512, min_h=320)

        warped_rgb, unseen_mask, unseen_ratio = warp_views_to_target_camera(
            source_views=[{"image": img0, "world_depth": wd0, "camera_pose": pose0}],
            target_pose=pose1,
            target_world_depth=wd1,
        )
        assert 0.05 < unseen_ratio < 0.90, f"Неожиданная доля unseen_ratio={unseen_ratio:.3f}"

        img1, _d1, _e1 = inpaint_consistent_layout_view(
            warped_image=warped_rgb,
            unseen_mask=unseen_mask,
            prompt_en=prompt_en,
            negative_en=negative_en,
            soft_depth_map=depth1,
            arch_lines_map=edges1,
            style_ref_image=img0,
            engine="sd15",
            steps=8,
            seed=77,
        )
        assert img1.size == warped_rgb.size
        _assert_valid_render_image(img1, min_w=384, min_h=256)

        # Проверяем сохранение уже отрисованных пикселей в ядре видимой зоны
        mask_np = np.asarray(unseen_mask.convert("L"), dtype=np.uint8)
        seen_core = cv2.erode((mask_np == 0).astype(np.uint8), np.ones((9, 9), dtype=np.uint8), iterations=1) > 0
        if int(seen_core.sum()) > 100:
            warped_arr = np.asarray(warped_rgb.convert("RGB"), dtype=np.float32)
            img1_cmp = img1.convert("RGB").resize(warped_rgb.size, Image.Resampling.BILINEAR)
            img1_arr = np.asarray(img1_cmp, dtype=np.float32)
            mae = float(np.abs(img1_arr[seen_core] - warped_arr[seen_core]).mean())
            assert mae <= 28.0, f"Слишком сильное отклонение в видимой зоне после инпейнта: MAE={mae:.2f}"

        baked = bake_room_shell_uv_textures(
            rendered_views=[
                {"image": img0, "world_depth": wd0, "camera_pose": pose0},
                {"image": img1, "world_depth": wd1, "camera_pose": pose1},
            ],
            width_m=4.0,
            length_m=4.0,
            height_m=2.8,
            tex_size=256,
        )
        assert set(baked.keys()) == {"floor", "ceiling", "wall_north", "wall_south", "wall_west", "wall_east"}
        for name, plane_im in baked.items():
            assert plane_im.size == (256, 256), f"{name}: неверный размер {plane_im.size}"
            p_mean = float(np.asarray(plane_im.convert("RGB"), dtype=np.float32).mean())
            assert p_mean > 15.0, f"{name}: вырожденная тёмная текстура mean={p_mean:.2f}"
    finally:
        unload_all_models(include_aux=True)


@pytest.mark.slow
def test_slow_sdxl_design_and_inpaint_pipeline():
    """Реальный SDXL ControlNet Union ProMax + IP-Adapter + Inpaint на RTX (если веса SDXL в кэше)."""
    if not get_gpu_status().get("cuda"):
        pytest.skip("CUDA недоступна для SDXL slow-теста")
    if not is_sdxl_cached():
        pytest.skip("Веса SDXL не найдены в локальном кэше Hugging Face")

    from modules.photoreal_3d_baker import warp_views_to_target_camera

    pose0 = {"x_m": 2.0, "y_m": 1.4, "z_m": 3.4, "yaw_deg": 0.0, "pitch_deg": -4.0, "fov_deg": 66.0}
    pose1 = {"x_m": 1.4, "y_m": 1.4, "z_m": 3.1, "yaw_deg": 50.0, "pitch_deg": -4.0, "fov_deg": 66.0}
    occluder = ([1.5, 0.0, 1.4], [2.4, 0.9, 2.0], (160, 145, 130))

    rgb0, depth0, edges0, wd0 = _synth_room_raycast_slow(pose0, w_px=512, h_px=336, box_occluder=occluder)
    _rgb1, depth1, edges1, wd1 = _synth_room_raycast_slow(pose1, w_px=512, h_px=336, box_occluder=occluder)

    prompt_en = "scandinavian living room interior, warm oak floor, white matte walls, soft natural daylight"
    negative_en = "blurry, distorted geometry, watermark, wall-mounted television"

    unload_all_models(include_aux=True)
    try:
        img0, _d0, _e0 = design_room_from_photo(
            source_image=rgb0,
            prompt_en=prompt_en,
            negative_en=negative_en,
            soft_depth_map=depth0,
            arch_lines_map=edges0,
            is_layout_render=True,
            engine="sdxl",
            steps=8,
            seed=123,
        )
        _assert_valid_render_image(img0, min_w=768, min_h=512)

        warped_rgb, unseen_mask, unseen_ratio = warp_views_to_target_camera(
            source_views=[{"image": img0, "world_depth": wd0, "camera_pose": pose0}],
            target_pose=pose1,
            target_world_depth=wd1,
        )
        assert 0.05 < unseen_ratio < 0.95

        img1, _d1, _e1 = inpaint_consistent_layout_view(
            warped_image=warped_rgb,
            unseen_mask=unseen_mask,
            prompt_en=prompt_en,
            negative_en=negative_en,
            soft_depth_map=depth1,
            arch_lines_map=edges1,
            style_ref_image=img0,
            engine="sdxl",
            steps=8,
            seed=123,
        )
        assert img1.size == warped_rgb.size
        _assert_valid_render_image(img1, min_w=512, min_h=320)
    finally:
        unload_all_models(include_aux=True)


@pytest.mark.slow
def test_slow_owlvit_detector_on_real_room_photo():
    """Реальный прогон OWL-ViT детектора мебели на тестовом фото комнаты."""
    from modules.render_inspector import detect_objects_in_images

    sample_photo = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "photo_2026-11-24_16-16-22.jpg",
    )
    if not os.path.exists(sample_photo):
        pytest.skip("Тестовое фото комнаты не найдено")

    src = Image.open(sample_photo).convert("RGB")
    try:
        dets, detector_used = detect_objects_in_images([src], room_type="Гостиная", use_detector=True)
        assert detector_used is True
        assert isinstance(dets, list)
        assert not any(d.get("kind") == "bathtub" for d in dets)
        assert sum(1 for d in dets if d.get("kind") == "pouf") <= 1
    finally:
        unload_all_models(include_aux=True)

import py_compile
import inspect

def test_app_py_compiles():
    """Проверяет, что app.py не содержит синтаксических ошибок."""
    import os
    app_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "app.py")
    # Если есть синтаксическая ошибка, выбросит исключение PyCompileError
    py_compile.compile(app_path, doraise=True)

def test_design_room_from_photo_returns_three_items(monkeypatch):
    """Проверяет, что функция реально возвращает кортеж из 3 элементов (предотвращает регрессию в app.py)."""
    from types import SimpleNamespace
    import modules.local_render_engine as engine

    sig = inspect.signature(engine.design_room_from_photo)
    assert sig.return_annotation is not inspect.Signature.empty
    assert "tuple" in str(sig.return_annotation).lower()

    class _DummyScheduler:
        _step_index = 0

    class _DummyPipe:
        scheduler = _DummyScheduler()

        def __call__(self, **kwargs):
            return SimpleNamespace(images=[Image.new("RGB", (64, 64), (120, 120, 120))])

    monkeypatch.setattr(engine, "_load_design_pipeline", lambda: _DummyPipe())
    monkeypatch.setattr(engine, "_get_raw_depth_map", lambda img: Image.new("RGB", img.size, (80, 80, 80)))

    res = engine.design_room_from_photo(
        source_image=Image.new("RGB", (128, 128), (100, 100, 100)),
        prompt_en="modern interior",
        negative_en="blurry",
        steps=2,
    )
    assert isinstance(res, tuple)
    assert len(res) == 3
    assert all(isinstance(item, Image.Image) for item in res)


def test_inspect_variant_renders_returns_selectable_zones_and_estimate(monkeypatch):
    """Проверяет инспекцию ракурсов: bbox_norm, зоны экстерьера, смету с ИТОГО и layout_spec."""
    from PIL import ImageDraw
    import modules.render_inspector as ri

    monkeypatch.setattr(ri, "_get_detector", lambda: None)

    img1 = Image.new("RGB", (240, 240), (45, 50, 55))
    draw = ImageDraw.Draw(img1)
    # Рисуем светлый оконный проём (экстерьер) в верхней части кадра
    draw.rectangle([40, 25, 190, 130], fill=(245, 248, 255))
    img2 = Image.new("RGB", (240, 240), (60, 65, 70))

    res = ri.inspect_variant_renders(
        views=[img1, img2],
        style="Джапанди (Japandi)",
        room_type="Лоджия / Балкон / Веранда",
        budget_tier="Комфорт",
        width_m=2.0,
        length_m=4.5,
        window_wall="Справа",
        door_wall="Слева",
    )

    assert any(r.get("is_total") and "ИТОГО" in r["item"] for r in res["estimate_rows"])
    assert res["layout_spec"]["items"], "layout_spec должен содержать элементы мебели"
    assert all("id" in item for item in res["layout_spec"]["items"])

    ext_zones = [z for z in res["selectable_zones"] if z.get("is_exterior")]
    assert ext_zones, "Должна обнаруживаться хотя бы одна зона окна/экстерьера"
    bbox = ext_zones[0]["bbox_norm"]
    assert len(bbox) == 4
    assert all(0.0 <= coord <= 1.0 for coord in bbox)
    assert bbox[0] < bbox[2] and bbox[1] < bbox[3]


def test_detect_objects_preserves_bbox_norm_and_excludes_surfaces_from_estimate(monkeypatch):
    """Проверяет сохранение bbox_norm из детектора и исключение поверхностей/экстерьера из сметы."""
    import modules.render_inspector as ri

    def _fake_detector(rgb, candidate_labels, threshold=0.11):
        return [
            {
                "label": "sofa",
                "score": 0.91,
                "box": {"xmin": 20, "ymin": 100, "xmax": 180, "ymax": 220},
            },
            {
                "label": "window view landscape exterior",
                "score": 0.88,
                "box": {"xmin": 40, "ymin": 10, "xmax": 160, "ymax": 90},
            },
        ]

    monkeypatch.setattr(ri, "_get_detector", lambda: _fake_detector)
    img = Image.new("RGB", (200, 240), (100, 100, 100))

    items, used = ri.detect_objects_in_images([img], room_type="Гостиная")
    assert used is True
    assert len(items) == 2

    sofa = next(i for i in items if i["kind"] == "sofa")
    assert sofa["view_idx"] == 0
    assert sofa["bbox_norm"] == [0.1, 0.4167, 0.9, 0.9167]
    assert sofa["include_in_estimate"] is True

    rows, _ = ri.build_variant_estimate(
        detected_items=items,
        style="Скандинавский (Scandi)",
        room_type="Гостиная",
        budget_tier="Комфорт",
        width_m=4.0,
        length_m=5.0,
        detector_used=True,
    )
    assert any("Диван" in r["item"] for r in rows)
    assert not any("Вид из окна" in r["item"] for r in rows)


def test_variant_floorplan_from_inspector(monkeypatch):
    """Проверяет связку inspect_variant_renders -> generate_variant_floorplan (валидный PNG)."""
    import modules.render_inspector as ri
    from modules.floorplan_generator import generate_variant_floorplan

    monkeypatch.setattr(ri, "_get_detector", lambda: None)
    img = Image.new("RGB", (240, 240), (80, 85, 90))

    res = ri.inspect_variant_renders(
        views=[img],
        style="Скандинавский (Scandi)",
        room_type="Гостиная",
        budget_tier="Комфорт",
        width_m=3.6,
        length_m=4.8,
        window_wall="Сверху",
        door_wall="Снизу",
    )
    png_bytes = generate_variant_floorplan(res["layout_spec"])
    assert isinstance(png_bytes, bytes)
    assert png_bytes.startswith(b"\x89PNG")
    assert len(png_bytes) > 1000


def test_viewer_component_files_and_import():
    """Проверяет наличие ассетов двустороннего 3D-компонента и корректность его импорта."""
    root = os.path.dirname(os.path.dirname(__file__))
    comp_dir = os.path.join(root, "modules", "viewer_component")
    assert os.path.isfile(os.path.join(comp_dir, "index.html"))
    assert os.path.isfile(os.path.join(comp_dir, "three.min.js"))

    from modules.viewer_component import mount_room_3d_viewer
    assert callable(mount_room_3d_viewer)


def test_room_3d_payload_and_depth_grid(monkeypatch):
    """Проверяет build_viewer_payload: depth_grid 64x48, data URL ракурсов и JSON-сериализацию."""
    import json
    import modules.render_inspector as ri
    from modules.room_3d_viewer import build_viewer_payload

    monkeypatch.setattr(ri, "_get_detector", lambda: None)

    img1 = Image.new("RGB", (256, 192), (120, 130, 140))
    depth1 = Image.new("RGB", (256, 192), (200, 200, 200))
    img2 = Image.new("RGB", (256, 192), (90, 95, 100))

    inspection = ri.inspect_variant_renders(
        views=[img1, img2],
        style="Джапанди (Japandi)",
        room_type="Лоджия / Балкон / Веранда",
        budget_tier="Комфорт",
        width_m=2.0,
        length_m=4.5,
        window_wall="Справа",
        door_wall="Слева",
    )

    payload = build_viewer_payload(
        layout_spec=inspection["layout_spec"],
        views=[
            {"view_idx": 0, "image": img1, "depth": depth1},
            {"view_idx": 1, "image": img2, "depth": None},
        ],
        selectable_zones=inspection["selectable_zones"],
        active_view_idx=0,
    )

    assert len(payload["views"]) == 2
    v0, v1 = payload["views"]
    assert v0["image_url"].startswith("data:image/jpeg;base64,")
    assert len(v0["depth_grid"]) == 64 * 48
    assert all(val == 200 for val in v0["depth_grid"])
    assert len(v1["depth_grid"]) == 64 * 48
    assert all(val == 128 for val in v1["depth_grid"])
    assert payload["selectable_zones"] == inspection["selectable_zones"]

    serialized = json.dumps(payload, ensure_ascii=False)
    assert "exterior_view" in serialized or "floor" in serialized


def test_viewer_html_contains_raycaster_and_selection_bridge():
    """Проверяет наличие 3D Raycaster, подсветки и отправки выбора в Streamlit в index.html."""
    html_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "modules",
        "viewer_component",
        "index.html",
    )
    with open(html_path, "r", encoding="utf-8") as f:
        html = f.read()

    for token in (
        "THREE.Raycaster",
        "THREE.BoxHelper",
        "THREE.ACESFilmicToneMapping",
        "buildPanoramaSphere",
        "mapPanoUvToView",
        "matchSelectableZone",
        "sendSelectionToStreamlit",
        "streamlit:setComponentValue",
        "exterior_view",
        "skipRaycast",
    ):
        assert token in html, f"В index.html отсутствует {token}"


def test_build_object_mask_bbox_and_uv():
    """Проверяет построение маски по bbox_norm и по точке uv + depth_map через GrabCut."""
    from PIL import ImageDraw
    from modules.local_render_engine import build_object_mask

    img = Image.new("RGB", (200, 160), (40, 45, 50))
    draw = ImageDraw.Draw(img)
    draw.rectangle([70, 50, 130, 110], fill=(210, 180, 120))
    depth = Image.new("L", (200, 160), 40)
    d_draw = ImageDraw.Draw(depth)
    d_draw.rectangle([70, 50, 130, 110], fill=220)

    mask_bbox = build_object_mask(img, bbox_norm=[0.2, 0.2, 0.6, 0.6], expand_px=8)
    assert mask_bbox.mode == "L"
    assert mask_bbox.size == img.size
    assert mask_bbox.getpixel((80, 64)) > 200
    assert mask_bbox.getpixel((5, 5)) < 10

    mask_uv = build_object_mask(img, uv=(0.5, 0.5), depth_map=depth)
    assert mask_uv.mode == "L"
    assert mask_uv.size == img.size
    assert mask_uv.getpixel((100, 80)) > 150
    assert mask_uv.getpixel((5, 5)) < 20


def test_regenerate_object_in_view_preserves_background(monkeypatch):
    """Проверяет inpainting-обвязку: фон вне маски не трогается, Canny внутри маски очищен."""
    from types import SimpleNamespace
    import numpy as np
    import modules.local_render_engine as engine

    captured = {}

    class _DummyScheduler:
        _step_index = 5

    class _DummyInpaintPipe:
        scheduler = _DummyScheduler()

        def __call__(self, **kwargs):
            captured["canny"] = np.array(kwargs["control_image"][1])
            captured["step_index_at_call"] = self.scheduler._step_index
            w, h = kwargs["width"], kwargs["height"]
            return SimpleNamespace(images=[Image.new("RGB", (w, h), (10, 200, 30))])

    monkeypatch.setattr(engine, "_load_inpaint_pipeline", lambda: _DummyInpaintPipe())
    monkeypatch.setattr(engine, "_get_raw_depth_map", lambda im: Image.new("RGB", im.size, (111, 111, 111)))

    src = Image.new("RGB", (256, 256), (90, 80, 70))
    mask = engine.build_object_mask(src, bbox_norm=[0.25, 0.25, 0.75, 0.75], expand_px=6)
    canny_full = Image.new("RGB", (256, 256), (255, 255, 255))

    updated_img, updated_depth = engine.regenerate_object_in_view(
        source_image=src,
        mask_image=mask,
        prompt_en="green velvet armchair",
        depth_map=Image.new("RGB", (256, 256), (120, 120, 120)),
        canny_map=canny_full,
        steps=4,
    )

    assert captured["step_index_at_call"] is None
    # В центре маски Canny должен быть занулён, а снаружи сохранён
    ch, cw = captured["canny"].shape[:2]
    assert int(captured["canny"][ch // 2, cw // 2].max()) == 0
    assert int(captured["canny"][10, 10].max()) == 255
    assert updated_img.size == src.size
    assert updated_depth.size == src.size
    # В центре маски цвет из генерации, в углу (0, 0) сохранён исходный фон
    assert updated_img.getpixel((128, 128)) == (10, 200, 30)
    assert updated_img.getpixel((5, 5)) == (90, 80, 70)


def test_app_contains_3d_editor_tab_and_prompt_builder():
    """Проверяет наличие вкладки 3D-рендера, вызова перегенерации и промпт-переводчика в app.py."""
    app_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "app.py")
    with open(app_path, "r", encoding="utf-8") as f:
        src = f.read()

    for token in (
        "render_room_3d_component",
        "build_object_mask",
        "regenerate_object_in_view",
        "_build_object_edit_prompt",
        "3D-Рендер и редактор объектов",
    ):
        assert token in src, f"В app.py отсутствует {token}"


def test_pdf_generator_multi_views_and_estimate(monkeypatch):
    """Проверяет сборку PDF с несколькими ракурсами ПОСЛЕ, 2D-чертежом и сметой ИТОГО."""
    import modules.render_inspector as ri
    from modules.floorplan_generator import generate_variant_floorplan
    from modules.pdf_generator import generate_project_pdf

    monkeypatch.setattr(ri, "_get_detector", lambda: None)

    v1 = Image.new("RGB", (240, 180), (140, 150, 160))
    v2 = Image.new("RGB", (240, 180), (120, 130, 145))
    before = Image.new("RGB", (240, 180), (90, 80, 70))

    inspection = ri.inspect_variant_renders(
        views=[v1, v2],
        style="Джапанди (Japandi)",
        room_type="Лоджия / Балкон / Веранда",
        budget_tier="Комфорт",
        width_m=2.0,
        length_m=4.5,
        window_wall="Справа",
        door_wall="Слева",
    )
    fp_bytes = generate_variant_floorplan(inspection["layout_spec"])

    pdf_bytes = generate_project_pdf(
        project_data={
            "room": "Лоджия / Балкон / Веранда",
            "width_m": 2.0,
            "length_m": 4.5,
            "area": 9.0,
            "style": "Джапанди (Japandi)",
            "budget": "Комфорт",
            "light": "Умеренное освещение",
            "wishes": "место для котиков",
        },
        plan_data={
            "photo_diagnosis": "Тестовый диагноз",
            "zoning_plan": ["Зона отдыха у окна"],
            "colors": [{"name": "Лён", "hex": "#EDE6DA", "role": "Стены (60%)"}],
            "materials": "Микроцемент и дуб",
            "furniture": [],
            "lighting": ["Общий свет 3500K"],
            "source": "Тест",
        },
        floorplan_png=fp_bytes,
        before_img=before,
        after_img=v1,
        after_views=[{"image": v1}, {"image": v2}],
        estimate_rows=inspection["estimate_rows"],
    )
    assert isinstance(pdf_bytes, bytes)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 5000


def test_run_app_spec_includes_3d_assets():
    """Проверяет, что PyInstaller spec включает assets и modules/viewer_component."""
    spec_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "run_app.spec")
    with open(spec_path, "r", encoding="utf-8") as f:
        content = f.read()
    assert "('assets', 'assets')" in content
    assert "('modules/viewer_component', 'modules/viewer_component')" in content


def test_regenerate_object_crop_passes_none_padding_mask_crop(monkeypatch):
    """Проверяет обход бага diffusers: padding_mask_crop=None в пайплайн при наличии локального кропа."""
    from types import SimpleNamespace
    import modules.local_render_engine as engine

    seen = {}

    class _DummyScheduler:
        _step_index = 3

    class _DummyInpaintPipe:
        scheduler = _DummyScheduler()

        def __call__(self, **kwargs):
            seen["padding_mask_crop"] = kwargs.get("padding_mask_crop", "MISSING")
            seen["control_is_list"] = isinstance(kwargs.get("control_image"), list)
            w, h = kwargs["width"], kwargs["height"]
            return SimpleNamespace(images=[Image.new("RGB", (w, h), (15, 160, 220))])

    monkeypatch.setattr(engine, "_load_inpaint_pipeline", lambda: _DummyInpaintPipe())
    monkeypatch.setattr(engine, "_get_raw_depth_map", lambda im: Image.new("RGB", im.size, (100, 100, 100)))

    src = Image.new("RGB", (400, 400), (60, 60, 60))
    mask = engine.build_object_mask(src, bbox_norm=[0.35, 0.35, 0.55, 0.55], expand_px=6)
    updated_img, _ = engine.regenerate_object_in_view(
        source_image=src,
        mask_image=mask,
        prompt_en="wooden wardrobe",
        depth_map=Image.new("RGB", (400, 400), (90, 90, 90)),
        canny_map=Image.new("RGB", (400, 400), (0, 0, 0)),
        padding_mask_crop=32,
        steps=4,
    )
    assert seen["padding_mask_crop"] is None
    assert seen["control_is_list"] is True
    assert updated_img.size == (400, 400)
    assert updated_img.getpixel((180, 180)) == (15, 160, 220)
    assert updated_img.getpixel((10, 10)) == (60, 60, 60)


def test_generate_design_variants_supports_more_than_three_views(monkeypatch):
    """Проверяет снятие лимита [:3]: движок обрабатывает 5 выбранных ракурсов."""
    from types import SimpleNamespace
    import modules.local_render_engine as engine

    class _DummyScheduler:
        _step_index = None

    class _DummyDesignPipe:
        scheduler = _DummyScheduler()

        def __call__(self, **kwargs):
            return SimpleNamespace(images=[Image.new("RGB", (kwargs["width"], kwargs["height"]), (130, 130, 130))])

    monkeypatch.setattr(engine, "_load_design_pipeline", lambda: _DummyDesignPipe())
    monkeypatch.setattr(engine, "_get_raw_depth_map", lambda img: Image.new("RGB", img.size, (90, 90, 90)))

    photos = [Image.new("RGB", (256, 256), (50 + i * 20, 80, 90)) for i in range(5)]
    variants = engine.generate_design_variants(
        source_image=photos,
        styles=["Скандинавский (Scandi)"],
        room_type="Гостиная",
        steps=4,
    )
    assert len(variants) == 1
    assert len(variants[0]["views"]) == 5


def test_video_keyframe_extractor_and_guide_svg(tmp_path):
    """Проверяет нарезку ключевых кадров из видео и генерацию схемы-памятки."""
    import cv2
    import numpy as np
    from modules.video_processor import extract_keyframes_from_video, build_shooting_guide_svg

    vid_path = os.path.join(str(tmp_path), "room_tour.avi")
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(vid_path, fourcc, 10.0, (160, 120))
    for i in range(16):
        frame = np.full((120, 160, 3), 50, dtype=np.uint8)
        cv2.rectangle(frame, (10 + i * 6, 30), (45 + i * 6, 90), (220, 180, 90), -1)
        writer.write(frame)
    writer.release()

    res = extract_keyframes_from_video(vid_path, target_frames=4)
    assert res["success"] is True
    assert len(res["frames"]) == 4
    assert len(res["frame_angles"]) == 4
    assert res["duration_sec"] > 0

    svg = build_shooting_guide_svg()
    assert "<svg" in svg
    assert "15–25 сек" in svg
    assert "25–30%" in svg


def test_saved_seeds_roundtrip(tmp_path):
    """Проверяет сохранение, чтение и удаление Seed без запуска генерации."""
    import json
    seeds_file = str(tmp_path / "seeds.json")

    def _load():
        if not os.path.exists(seeds_file):
            return []
        with open(seeds_file, "r", encoding="utf-8") as f:
            return json.load(f)

    # Проверяем логику напрямую на модуле app через регулярное чтение функций
    import importlib
    app_mod = importlib.import_module("app")
    saved = app_mod.save_seed_entry(777123, "Уютная лоджия", path=seeds_file)
    assert any(s["seed"] == 777123 for s in saved)
    loaded = app_mod.load_saved_seeds(path=seeds_file)
    assert loaded[0]["note"] == "Уютная лоджия"
    after_del = app_mod.delete_seed_entry(777123, path=seeds_file)
    assert not any(s["seed"] == 777123 for s in after_del)
    assert _load() == []


def test_build_room_panorama_single_and_multi_views():
    """Проверяет сшивку 360°-панорамы для 1 фото и для серии из 4 ракурсов без пустых зон."""
    import base64
    import io
    import numpy as np
    from modules.room_3d_viewer import build_room_panorama, build_viewer_payload

    img1 = Image.new("RGB", (240, 180), (180, 165, 150))
    d1 = Image.new("L", (240, 180), 150)

    pano_1 = build_room_panorama([{"view_idx": 0, "image": img1, "depth": d1}])
    assert pano_1 is not None
    assert pano_1["method"] == "single_view_360"
    assert len(pano_1["depth_grid"]) == 96 * 48
    assert len(pano_1["view_uv_bounds"]) == 1

    # Проверяем, что потолок и пол заполнены, а не чёрные нули
    b64 = pano_1["image_url"].split(",", 1)[1]
    decoded = np.array(Image.open(io.BytesIO(base64.b64decode(b64))))
    assert decoded[:30, :, :].mean() > 20.0
    assert decoded[-30:, :, :].mean() > 20.0

    # Проверяем круговую сшивку 4 ракурсов и извлечение текстур комнаты
    multi_views = [
        {"view_idx": i, "angle_deg": i * 90.0, "image": Image.new("RGB", (240, 180), (100 + i * 25, 130, 140)), "depth": d1}
        for i in range(4)
    ]
    payload = build_viewer_payload(
        layout_spec={"width_m": 2.4, "length_m": 4.5, "items": []},
        views=multi_views,
        selectable_zones=[],
    )
    assert payload["panorama"] is not None
    assert len(payload["panorama"]["view_uv_bounds"]) == 4
    assert "floor_tex_url" in payload["room_textures"]
    assert "wall_tex_url" in payload["room_textures"]


def test_viewer_html_resets_stuck_keys_and_uses_deltatime():
    """Проверяет защиту от залипания клавиш (blur/visibilitychange/pointercancel) и delta-time движение."""
    html_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "modules",
        "viewer_component",
        "index.html",
    )
    with open(html_path, "r", encoding="utf-8") as f:
        html = f.read()

    for token in (
        "clearKeys",
        "visibilitychange",
        "pointercancel",
        "MOVE_CODES",
        "lastFrameTs",
        "ctrlKey || e.metaKey || e.altKey",
    ):
        assert token in html, f"Отсутствует защита камеры: {token}"


def test_mask_preview_draws_cyan_contour():
    """Проверяет, что _make_mask_preview рисует контур маски и сохраняет размер кадра."""
    import importlib
    from modules.local_render_engine import build_object_mask

    app_mod = importlib.import_module("app")
    img = Image.new("RGB", (160, 160), (40, 40, 40))
    mask = build_object_mask(img, bbox_norm=[0.25, 0.25, 0.75, 0.75], expand_px=0)
    out = app_mod._make_mask_preview(img, mask)
    assert out.size == img.size
    # На границе маски должен быть яркий бирюзовый контур (B > R)
    border_px = out.getpixel((40, 80))
    assert border_px[2] > border_px[0]
    assert out.getpixel((5, 5)) == (40, 40, 40)


def test_expanded_styles_and_custom_no_style_prompt():
    """Проверяет расширение каталога стилей (16+), режим «Без стиля» и сметные коэффициенты."""
    from modules.ai_architect import STYLE_DEFINITIONS, build_style_prompt, build_object_edit_prompt
    from modules.render_inspector import STYLE_PRICE_MULTIPLIER, STYLE_FINISH_DESCRIPTION

    assert len(STYLE_DEFINITIONS) >= 16
    assert "✨ Без стиля (своё описание)" in STYLE_DEFINITIONS
    for style_key in STYLE_DEFINITIONS:
        assert style_key in STYLE_PRICE_MULTIPLIER, f"Нет коэффициента цены для {style_key}"
        assert style_key in STYLE_FINISH_DESCRIPTION, f"Нет описания отделки для {style_key}"

    p_en, n_en = build_style_prompt(
        style="✨ Без стиля (своё описание)",
        room_type="Гостиная",
        custom_prompt="изумрудный бархатный диван, мрамор и латунь",
    )
    assert "emerald green" in p_en
    assert "velvet" in p_en
    assert "marble" in p_en
    assert "brushed brass" in p_en
    assert n_en

    obj_p, obj_n = build_object_edit_prompt("красивый сосновый лес", "Арт-деко", is_exterior=True)
    assert "forest" in obj_p
    assert obj_n


def test_sdxl_controlnet_union_dual_prompts_and_seam_harmonizer(monkeypatch):
    """Проверяет Stage 2: SDXL dual prompts, ControlNet Union ProMax [1,3,4], offload/unload и шов Inpaint."""
    from types import SimpleNamespace
    from modules.ai_architect import build_sdxl_dual_prompts
    import modules.local_render_engine as engine

    p1, p2, n1, n2 = build_sdxl_dual_prompts(
        prompt_en="scandinavian living room",
        negative_en="blurry",
        light_type="Много солнечного света",
        is_layout_render=True,
    )
    assert "scandinavian living room" in p1
    assert "human-scale" in p2.lower()
    assert "sunlight" in p2.lower()
    assert "clay model" in n2.lower()

    seen = {}

    class StableDiffusionXLControlNetUnionPipeline:
        scheduler = SimpleNamespace(_step_index=2)

        def __call__(self, **kwargs):
            seen["design_kwargs"] = kwargs
            return SimpleNamespace(images=[Image.new("RGB", (kwargs["width"], kwargs["height"]), (140, 150, 160))])

    class StableDiffusionXLControlNetUnionInpaintPipeline:
        scheduler = SimpleNamespace(_step_index=1)

        def __call__(self, **kwargs):
            seen["inpaint_kwargs"] = kwargs
            w, h = kwargs["width"], kwargs["height"]
            return SimpleNamespace(images=[Image.new("RGB", (w, h), (95, 165, 130))])

    monkeypatch.setattr(engine, "_load_design_pipeline", lambda eng="sdxl": StableDiffusionXLControlNetUnionPipeline())
    monkeypatch.setattr(engine, "_load_inpaint_pipeline", lambda eng="sdxl": StableDiffusionXLControlNetUnionInpaintPipeline())
    monkeypatch.setattr(engine, "_activate_sdxl_offload", lambda pipe, force_sequential=False: None)
    monkeypatch.setattr(engine, "_get_raw_depth_map", lambda img: Image.new("RGB", img.size, (110, 110, 110)))

    src_layout = Image.new("RGB", (600, 400), (130, 130, 130))
    depth_map = Image.new("RGB", (600, 400), (140, 140, 140))
    lines_map = Image.new("RGB", (600, 400), (255, 255, 255))
    norm_map = Image.new("RGB", (600, 400), (128, 128, 255))

    out_img, d_used, l_used = engine.design_room_from_photo(
        source_image=src_layout,
        prompt_en="modern scandinavian living room",
        negative_en="blurry",
        geometry_flex=0.62,
        guidance_end=0.65,
        steps=20,
        soft_depth_map=depth_map,
        arch_lines_map=lines_map,
        normal_map=norm_map,
        engine="sdxl",
        light_type="Много солнечного света",
        is_layout_render=True,
    )
    dk = seen["design_kwargs"]
    assert max(out_img.size) == 1024
    assert out_img.size[0] % 16 == 0 and out_img.size[1] % 16 == 0
    assert dk["control_mode"] == [1, 3, 4]
    assert len(dk["control_image"]) == 3
    assert len(dk["controlnet_conditioning_scale"]) == 3
    assert len(dk["control_guidance_start"]) == 3 and len(dk["control_guidance_end"]) == 3
    assert dk["prompt_2"] and dk["negative_prompt_2"]

    mask = engine.build_object_mask(out_img, bbox_norm=[0.3, 0.3, 0.7, 0.7], expand_px=8)
    edited_img, _ = engine.regenerate_object_in_view(
        source_image=out_img,
        mask_image=mask,
        prompt_en="green armchair",
        depth_map=d_used,
        canny_map=l_used,
        steps=10,
        engine="sdxl",
    )
    ik = seen["inpaint_kwargs"]
    assert ik["control_mode"] == [7]
    assert len(ik["control_image"]) == 1
    assert len(ik["controlnet_conditioning_scale"]) == 1
    assert len(ik["control_guidance_start"]) == 1 and len(ik["control_guidance_end"]) == 1
    assert edited_img.size == out_img.size

    # Проверка безопасной выгрузки кэша пайплайнов без удаления depth_pipe
    engine._PIPELINE_CACHE["sdxl_design_cn"] = object()
    engine._PIPELINE_CACHE["depth_pipe"] = "keep_cpu_depth"
    engine.unload_sd_pipelines("sdxl")
    assert engine._PIPELINE_CACHE["sdxl_design_cn"] is None
    assert engine._PIPELINE_CACHE["depth_pipe"] == "keep_cpu_depth"
    engine._PIPELINE_CACHE["depth_pipe"] = None


def test_scene_layering_and_sam2_lama_fallbacks(monkeypatch):
    """Проверяет двухслойное разделение SAM2+LaMa (с быстрым CV/TELEA fallback), дыроколом и точечный клик."""
    import cv2
    import numpy as np
    import modules.scene_layering as sl
    import modules.local_render_engine as engine

    # 1. Дырки внутри перфорированной маски заполняются без искажения внешних границ
    noisy = np.zeros((120, 120), dtype=np.uint8)
    noisy[25:95, 25:95] = 255
    noisy[52:56, 52:56] = 0  # небольшая перфорация внутри предмета
    cleaned = sl._clean_sam_mask(noisy)
    assert cleaned[54, 54] == 255
    assert cleaned[5, 5] == 0

    # 2. Быстрое двухслойное разделение (allow_models=False -> cv_fallback + TELEA, без загрузки 345 МБ весов)
    img_np = np.full((240, 320, 3), 230, dtype=np.uint8)
    img_np[160:, :] = [190, 155, 110]  # пол
    img_np[90:200, 110:210] = [45, 95, 65]  # передний предмет
    pil_img = Image.fromarray(img_np, mode="RGB")

    depth_np = np.full((240, 320), 80, dtype=np.uint8)
    depth_np[90:200, 110:210] = 220  # предмет заметно ближе к камере
    depth_img = Image.fromarray(depth_np, mode="L")

    zones = [{"view_idx": 0, "bbox_norm": [0.34, 0.37, 0.66, 0.84], "is_exterior": False, "is_surface": False}]
    layered = sl.build_layered_room_assets(
        pil_img=pil_img,
        render_depth=depth_img,
        selectable_zones=zones,
        view_idx=0,
        allow_models=False,
    )
    assert layered["has_layers"] is True
    assert layered["fg_rgba"].mode == "RGBA"
    assert layered["clean_bg"].size == pil_img.size
    assert layered["fg_object_count"] == 1
    assert layered["fg_rgba"].getpixel((10, 10))[3] == 0
    assert layered["fg_rgba"].getpixel((160, 150))[3] > 200

    fl, wl = sl.extract_clean_textures_from_bg(layered["clean_bg"])
    assert fl.shape[0] > 10 and wl.shape[1] > 10

    # 3. Точечный клик в build_object_mask использует segment_with_sam2 при крупном кадре
    called_sam = {"point_uv": None}

    def fake_sam2(pil_img, bboxes_norm=None, point_uv=None, allow_model=True, max_area_frac=0.58):
        called_sam["point_uv"] = point_uv
        m = Image.new("L", pil_img.size, 0)
        arr = np.zeros((pil_img.size[1], pil_img.size[0]), dtype=np.uint8)
        cv2.circle(arr, (pil_img.size[0] // 2, pil_img.size[1] // 2), 40, 255, -1)
        return Image.fromarray(arr, mode="L")

    monkeypatch.setattr(sl, "segment_with_sam2", fake_sam2)
    big_img = pil_img.resize((512, 384))
    sam_mask = engine.build_object_mask(big_img, uv=[0.5, 0.5], allow_sam=True, expand_px=6)
    assert called_sam["point_uv"] == [0.5, 0.5]
    assert sam_mask.getpixel((256, 192)) == 255
    assert sam_mask.getpixel((10, 10)) == 0
    assert isinstance(engine.get_gpu_status().get("sam2_lama_cached"), bool)


def test_sdxl_geometry_retention_and_redesign_no_nameerror(monkeypatch):
    """Проверяет усиленное удержание геометрии SDXL (Depth+LSD+Canny) и фикс NameError в redesign_room_local."""
    from types import SimpleNamespace
    import cv2
    import numpy as np
    import modules.local_render_engine as engine

    seen = {}

    class StableDiffusionXLControlNetUnionPipeline:
        scheduler = SimpleNamespace(_step_index=0)
        def __call__(self, **kwargs):
            seen["design"] = kwargs
            return SimpleNamespace(images=[Image.new("RGB", (kwargs["width"], kwargs["height"]), (150, 150, 150))])

    class StableDiffusionXLControlNetUnionImg2ImgPipeline:
        scheduler = SimpleNamespace(_step_index=0)
        def set_ip_adapter_scale(self, s):
            seen["ip_scale"] = s
        def __call__(self, **kwargs):
            seen["redesign"] = kwargs
            w, h = kwargs["image"].size
            return SimpleNamespace(images=[Image.new("RGB", (w, h), (160, 155, 145))])

    monkeypatch.setattr(engine, "_load_design_pipeline", lambda eng="sdxl": StableDiffusionXLControlNetUnionPipeline())
    monkeypatch.setattr(engine, "_load_pipelines", lambda eng="sdxl": (StableDiffusionXLControlNetUnionImg2ImgPipeline(), None))
    monkeypatch.setattr(engine, "_activate_sdxl_offload", lambda pipe, force_sequential=False: None)
    monkeypatch.setattr(engine, "_ensure_sdxl_ip_adapter", lambda pipe: True)
    monkeypatch.setattr(engine, "_get_raw_depth_map", lambda img: Image.new("RGB", img.size, (120, 120, 120)))

    # 1. _compute_architectural_lines включает структурные контуры окна/дивана, даже если сегмент не прямой длинный
    room_arr = np.full((640, 896, 3), 210, dtype=np.uint8)
    cv2.rectangle(room_arr, (180, 110), (700, 380), (95, 110, 125), 4)
    cv2.ellipse(room_arr, (450, 500), (140, 55), 0, 0, 360, (70, 55, 45), -1)
    room_im = Image.fromarray(room_arr)
    lines_im = engine._compute_architectural_lines(room_im)
    assert float(np.asarray(lines_im).mean()) > 1.0

    # 2. design_room_from_photo (SDXL по фото) передаёт усиленные веса и длительный guidance_end
    engine.design_room_from_photo(
        source_image=room_im,
        prompt_en="modern cozy living room",
        negative_en="blurry",
        geometry_flex=0.50,
        guidance_end=0.50,
        steps=10,
        engine="sdxl",
        is_layout_render=False,
    )
    dk = seen["design"]
    assert dk["controlnet_conditioning_scale"][0] >= 0.65
    assert dk["controlnet_conditioning_scale"][1] >= 0.55
    assert dk["control_guidance_end"][0] >= 0.72

    # 3. redesign_room_local (SDXL) отрабатывает без NameError, держит strength <= 0.78 и style_ref_image
    out_r, _dm, _cm = engine.redesign_room_local(
        source_image=room_im,
        prompt_en="scandinavian living room",
        negative_en="blurry",
        strength=0.88,
        geometry_scale=0.80,
        steps=10,
        engine="sdxl",
        style_ref_image=room_im,
        ip_adapter_scale=0.45,
    )
    rk = seen["redesign"]
    assert rk["control_mode"] == [1, 3]
    assert rk["strength"] <= 0.82
    assert rk["controlnet_conditioning_scale"][0] >= 0.75
    assert seen.get("ip_scale") == 0.45
    assert "ip_adapter_image" in rk
    assert out_r.size == (1024, 736)


def test_stage1_unload_all_models_resets_caches_and_sdxl_seq_flag(monkeypatch):
    """Этап 1: проверяет полный сброс кэшей (SD1.5/SDXL/Depth/SAM2/LaMa/OWL-ViT) и сброс sdxl_force_seq."""
    import modules.local_render_engine as engine
    import modules.render_inspector as inspector
    import modules.scene_layering as layering

    moved_cpu = []

    class _MockMod:
        def __init__(self, name):
            self.name = name

        def to(self, dev):
            moved_cpu.append((self.name, dev))
            return self

    class _MockPipe:
        def __init__(self, name):
            self.name = name
            self.unet = _MockMod(f"{name}.unet")
            self.controlnet = [_MockMod(f"{name}.cn0"), _MockMod(f"{name}.cn1")]
            self.vae = _MockMod(f"{name}.vae")
            self.text_encoder = _MockMod(f"{name}.te")
            self.hooks_removed = False

        def remove_all_hooks(self):
            self.hooks_removed = True

        def to(self, dev):
            moved_cpu.append((self.name, dev))
            return self

    sd15_pipe = _MockPipe("sd15")
    engine._PIPELINE_CACHE["img2img_cn"] = sd15_pipe
    engine._PIPELINE_CACHE["controlnet"] = sd15_pipe.controlnet
    engine._PIPELINE_CACHE["sdxl_force_seq"] = True
    engine._PIPELINE_CACHE["sdxl_offload_ready"] = True
    engine._PIPELINE_CACHE["sdxl_ip_adapter_loaded"] = True
    engine._PIPELINE_CACHE["active_engine"] = "sd15"
    engine._PIPELINE_CACHE["depth_pipe"] = _MockMod("depth")

    layering._LAYER_CACHE["sam2_proc"] = object()
    layering._LAYER_CACHE["sam2_model"] = _MockMod("sam2")
    layering._LAYER_CACHE["lama_model"] = _MockMod("lama")
    inspector._DETECTOR_CACHE["owlvit"] = object()

    engine.unload_sd_pipelines("sd15")
    assert sd15_pipe.hooks_removed is True
    assert engine._PIPELINE_CACHE["img2img_cn"] is None
    assert engine._PIPELINE_CACHE["controlnet"] is None
    assert ("sd15.cn0", "cpu") in moved_cpu
    assert ("sd15.cn1", "cpu") in moved_cpu
    assert engine._PIPELINE_CACHE["depth_pipe"] is not None  # aux сохранён при локальном switch

    res = engine.unload_all_models(include_aux=True)
    assert res["unloaded"] is True
    assert engine._PIPELINE_CACHE["sdxl_force_seq"] is False
    assert engine._PIPELINE_CACHE["sdxl_offload_ready"] is False
    assert engine._PIPELINE_CACHE["sdxl_ip_adapter_loaded"] is False
    assert engine._PIPELINE_CACHE["depth_pipe"] is None
    assert layering._LAYER_CACHE["sam2_model"] is None
    assert layering._LAYER_CACHE["sam2_proc"] is None
    assert layering._LAYER_CACHE["lama_model"] is None
    assert inspector._DETECTOR_CACHE["owlvit"] is None


def test_stage1_ip_adapter_strips_all_component_hooks_before_rearm(monkeypatch):
    """Этап 1: _ensure_sdxl_ip_adapter снимает хуки со всех подмодулей до повторного _activate_sdxl_offload."""
    import modules.local_render_engine as engine

    stripped = []
    activated = []

    class _DummySDXL:
        unet = object()
        controlnet = object()
        text_encoder = object()
        text_encoder_2 = object()
        vae = object()
        image_encoder = object()

        def load_ip_adapter(self, *args, **kwargs):
            return None

    monkeypatch.setattr(engine, "_strip_module_hooks", lambda m: stripped.append(id(m)))
    monkeypatch.setattr(engine, "_wrap_image_encoder_on_demand", lambda ie: None)
    monkeypatch.setattr(engine, "_activate_sdxl_offload", lambda pipe, force_sequential=False: activated.append(pipe))
    engine._PIPELINE_CACHE["sdxl_ip_adapter_loaded"] = False

    pipe = _DummySDXL()
    ok = engine._ensure_sdxl_ip_adapter(pipe)
    assert ok is True
    for comp in (pipe.unet, pipe.controlnet, pipe.text_encoder, pipe.text_encoder_2, pipe.vae, pipe.image_encoder):
        assert id(comp) in stripped
    assert len(activated) == 1
    engine._PIPELINE_CACHE["sdxl_ip_adapter_loaded"] = False


def test_stage2_step_level_cancellation_aborts_diffusers_loop(monkeypatch):
    """Этап 2: проверяет прерывание генерации прямо внутри callback_on_step_end на границе шага."""
    from types import SimpleNamespace
    import modules.local_render_engine as engine

    steps_executed = []
    cancel_state = {"stopped": False}

    class _StepDummyPipe:
        scheduler = SimpleNamespace(_step_index=0)

        def __call__(self, **kwargs):
            cb = kwargs.get("callback_on_step_end")
            assert callable(cb)
            for s in range(kwargs.get("num_inference_steps", 6)):
                steps_executed.append(s)
                if s == 1:
                    cancel_state["stopped"] = True
                cb(self, s, 900 - s * 100, {})
            return SimpleNamespace(images=[Image.new("RGB", (kwargs["width"], kwargs["height"]), (100, 100, 100))])

    monkeypatch.setattr(engine, "_load_design_pipeline", lambda eng="sdxl": _StepDummyPipe())
    monkeypatch.setattr(engine, "_activate_sdxl_offload", lambda pipe, force_sequential=False: None)
    monkeypatch.setattr(engine, "_get_raw_depth_map", lambda img: Image.new("RGB", img.size, (128, 128, 128)))

    src = Image.new("RGB", (320, 240), (190, 190, 190))
    with pytest.raises(engine.GenerationCancelledError):
        engine.design_room_from_photo(
            source_image=src,
            prompt_en="modern kitchen",
            negative_en="blurry",
            steps=8,
            engine="sdxl",
            cancel_check=lambda: cancel_state["stopped"],
        )

    assert steps_executed == [0, 1]


def test_stage4_sd15_ip_adapter_sdxl_turbo_and_tiled_hires(monkeypatch):
    """Этап 4: проверяет sdxl_turbo, выбор модели SDXL, кэш IP-Adapter/LoRA и тайловый Hires 1.5x."""
    from types import SimpleNamespace
    import modules.local_render_engine as engine

    assert engine.normalize_engine_name("sdxl_turbo") == "sdxl_turbo"
    assert engine.resolve_sdxl_model_id("juggernaut") == "RunDiffusion/Juggernaut-XL-v9"
    assert engine.resolve_sdxl_model_id("realvis") == "SG161222/RealVisXL_V4.0"
    assert engine.is_sd15_ip_adapter_cached() is True
    assert engine.is_sdxl_turbo_cached() is True

    gpu = engine.get_gpu_status()
    assert gpu.get("sd15_ip_adapter_cached") is True
    assert gpu.get("sdxl_turbo_cached") is True
    assert isinstance(gpu.get("available_sdxl_models"), dict)
    assert "realvis" in gpu["available_sdxl_models"] and "juggernaut" in gpu["available_sdxl_models"]

    # Проверяем тайловый Hires 1.5x с mock-пайплайном (без GPU)
    calls = {"n": 0}

    class _DummyImg2Img:
        scheduler = SimpleNamespace(_step_index=None)

        def __call__(self, **kwargs):
            calls["n"] += 1
            im = kwargs["image"]
            return SimpleNamespace(images=[im])

    monkeypatch.setattr(engine, "_load_pipelines", lambda eng="sdxl", sdxl_model=None: (_DummyImg2Img(), None))
    monkeypatch.setattr(engine, "_activate_sdxl_offload", lambda pipe, force_sequential=False: None)
    monkeypatch.setattr(engine, "_is_sdxl_pipe_obj", lambda *a, **kw: True)
    monkeypatch.setattr(engine, "_ensure_sdxl_ip_adapter", lambda pipe: False)

    src = Image.new("RGB", (640, 448), (180, 170, 155))
    dep = Image.new("RGB", (640, 448), (128, 128, 128))
    edg = Image.new("RGB", (640, 448), (0, 0, 0))
    out = engine.upscale_render_hires_tiled(
        image=src,
        soft_depth_map=dep,
        arch_lines_map=edg,
        prompt_en="scandinavian living room",
        negative_en="blurry",
        engine="sdxl_turbo",
        sdxl_model="realvis",
        scale=1.5,
        steps=6,
    )
    assert out.size == (960, 672)
    assert calls["n"] >= 2


def test_stage5_upscale_panorama_360_and_smoothed_edges(monkeypatch):
    """Проверяет сглаженный антиалиасинг eq_edges и бесшовный 2D-тайловый апскейл 360°-панорамы."""
    from types import SimpleNamespace
    import numpy as np
    import modules.local_render_engine as engine
    from modules.photoreal_3d_baker import build_equirectangular_control_maps, render_analytic_cubemap_from_layout

    # 1. build_equirectangular_control_maps даёт мягкие сглаженные контуры (есть промежуточные полутона, не только 0/255)
    layout = {"width_m": 3.2, "length_m": 4.2, "height_m": 2.7, "window_wall": "Сверху (Север)", "items": [
        {"kind": "door", "x_m": 1.2, "y_m": 4.06, "w_m": 0.9, "d_m": 0.14, "h_m": 2.1},
    ]}
    p_faces, d_faces = render_analytic_cubemap_from_layout(layout, face_size=256)
    _eq_p, _eq_d, eq_e = build_equirectangular_control_maps(p_faces, d_faces, out_w=768, out_h=384)
    e_arr = np.asarray(eq_e.convert("L"), dtype=np.uint8)
    assert np.any((e_arr > 0) & (e_arr < 255)), "eq_edges должны быть сглажены от лесенок (антиалиасинг)"

    # 2. upscale_panorama_360_tiled обходит по кругу 2D тайлы и возвращает 2560x1280
    calls = {"n": 0}

    class _DummyImg2Img:
        scheduler = SimpleNamespace(_step_index=None)

        def __call__(self, **kwargs):
            calls["n"] += 1
            return SimpleNamespace(images=[kwargs["image"]])

    monkeypatch.setattr(engine, "_load_pipelines", lambda eng="sd15", sdxl_model=None: (_DummyImg2Img(), None))
    monkeypatch.setattr(engine, "_is_sdxl_pipe_obj", lambda *a, **kw: False)

    src_pano = Image.new("RGB", (1536, 768), (210, 200, 185))
    up = engine.upscale_panorama_360_tiled(
        pano_image=src_pano,
        target_w=2560,
        target_h=1280,
        engine="sd15",
        steps=6,
    )
    assert up.size == (2560, 1280)
    assert calls["n"] >= 10


def test_stage6_sdxl_vae_tiling_and_step_cb(monkeypatch):
    """Этап 6: проверяет включение VAE tiling для SDXL и передачу живого шага в step_cb."""
    from types import SimpleNamespace
    import modules.local_render_engine as engine

    tiled = {"called": False}

    class _MockVae:
        def enable_tiling(self):
            tiled["called"] = True

    class _MockPipe:
        vae = _MockVae()

    engine._apply_mem_saving(_MockPipe(), is_sdxl=True)
    assert tiled["called"] is True

    seen_steps = []

    class _StepPipe:
        scheduler = SimpleNamespace(_step_index=None)

        def __call__(self, **kwargs):
            cb = kwargs.get("callback_on_step_end")
            assert callable(cb)
            for s in range(kwargs["num_inference_steps"]):
                cb(self, s, 900 - s * 100, {})
            return SimpleNamespace(images=[Image.new("RGB", (kwargs["width"], kwargs["height"]), (120, 120, 120))])

    monkeypatch.setattr(engine, "_activate_sdxl_offload", lambda *a, **kw: None)
    engine._run_pipe_safe(
        _StepPipe(),
        {"width": 256, "height": 256, "num_inference_steps": 4},
        seed=42,
        is_sdxl=True,
        step_cb=lambda cur, tot: seen_steps.append((cur, tot)),
    )
    assert seen_steps == [(1, 4), (2, 4), (3, 4), (4, 4)]


def test_sd15_apply_mem_saving_skips_attention_slicing_with_sdpa(monkeypatch):
    """При доступном PyTorch SDPA не включаем SlicedAttnProcessor на SD 1.5, но оставляем VAE slicing/tiling."""
    import modules.local_render_engine as engine

    calls = {"attn_slice": 0, "vae_slice": 0, "vae_tile": 0}

    class _MockPipe:
        def enable_attention_slicing(self, *a, **kw):
            calls["attn_slice"] += 1

        def enable_vae_slicing(self):
            calls["vae_slice"] += 1

        def enable_vae_tiling(self):
            calls["vae_tile"] += 1

    monkeypatch.setattr(engine, "_has_torch_sdpa", lambda: True)
    engine._apply_mem_saving(_MockPipe(), is_sdxl=False)
    assert calls["attn_slice"] == 0
    assert calls["vae_slice"] == 1
    assert calls["vae_tile"] == 1


def test_sd15_ip_adapter_preserves_sdpa_and_syncs_secondary_pipes(monkeypatch):
    """_ensure_sd15_ip_adapter ставит AttnProcessor2_0 на UNet и ControlNet и копирует ссылки во все SD 1.5 пайплайны."""
    from types import SimpleNamespace
    import modules.local_render_engine as engine

    events = {"disable_slice": 0, "default_proc": 0, "unet_procs": [], "cn_procs": []}
    ie_sentinel = object()
    fe_sentinel = object()

    class _MockCN:
        def __init__(self, name):
            self.name = name

        def set_attn_processor(self, proc):
            events["cn_procs"].append((self.name, type(proc).__name__))

    class _MockUNet:
        attn_processors = {}

        def set_default_attn_processor(self):
            events["default_proc"] += 1

        def set_attn_processor(self, proc):
            events["unet_procs"].append(type(proc).__name__)

        def parameters(self):
            return []

    class _MockDesignPipe:
        unet = _MockUNet()
        controlnet = SimpleNamespace(nets=[_MockCN("depth"), _MockCN("canny")])
        image_encoder = None
        feature_extractor = None

        def disable_attention_slicing(self):
            events["disable_slice"] += 1

        def load_ip_adapter(self, *a, **kw):
            self.image_encoder = ie_sentinel
            self.feature_extractor = fe_sentinel

    design_p = _MockDesignPipe()
    img2img_p = SimpleNamespace(image_encoder=None, feature_extractor=None)
    inpaint_p = SimpleNamespace(image_encoder=None, feature_extractor=None)
    txt2img_p = SimpleNamespace(image_encoder=None, feature_extractor=None)

    monkeypatch.setattr(engine, "_has_torch_sdpa", lambda: True)
    monkeypatch.setattr(engine, "_wrap_image_encoder_on_demand", lambda ie: None)
    monkeypatch.setattr(engine, "is_sd15_ip_adapter_cached", lambda: True)
    monkeypatch.setitem(engine._PIPELINE_CACHE, "sd15_ip_adapter_loaded", False)
    monkeypatch.setitem(engine._PIPELINE_CACHE, "sd15_ip_adapter_failed", False)
    monkeypatch.setitem(engine._PIPELINE_CACHE, "design_cn", design_p)
    monkeypatch.setitem(engine._PIPELINE_CACHE, "img2img_cn", img2img_p)
    monkeypatch.setitem(engine._PIPELINE_CACHE, "inpaint_cn", inpaint_p)
    monkeypatch.setitem(engine._PIPELINE_CACHE, "txt2img", txt2img_p)

    ok = engine._ensure_sd15_ip_adapter(design_p)
    assert ok is True
    assert events["disable_slice"] == 0
    assert events["default_proc"] == 0
    assert events["unet_procs"] == ["AttnProcessor2_0"]
    assert events["cn_procs"] == [("depth", "AttnProcessor2_0"), ("canny", "AttnProcessor2_0")]
    assert img2img_p.image_encoder is ie_sentinel
    assert img2img_p.feature_extractor is fe_sentinel
    assert inpaint_p.image_encoder is ie_sentinel
    assert inpaint_p.feature_extractor is fe_sentinel
    assert txt2img_p.image_encoder is ie_sentinel
    assert txt2img_p.feature_extractor is fe_sentinel


def test_run_pipe_safe_syncs_sd15_ip_adapter_for_secondary_pipe(monkeypatch):
    """_run_pipe_safe досинхронизирует image_encoder/feature_extractor на вторичный SD 1.5 пайплайн без ip_adapter_image."""
    from types import SimpleNamespace
    import modules.local_render_engine as engine

    ie_sentinel = object()
    fe_sentinel = object()
    design_p = SimpleNamespace(image_encoder=ie_sentinel, feature_extractor=fe_sentinel)

    class _SecondaryPipe:
        scheduler = SimpleNamespace(_step_index=None)
        image_encoder = None
        feature_extractor = None

        def set_ip_adapter_scale(self, scale):
            self.last_scale = scale

        def __call__(self, **kwargs):
            assert self.image_encoder is ie_sentinel
            assert self.feature_extractor is fe_sentinel
            assert "ip_adapter_image" in kwargs
            return SimpleNamespace(images=[Image.new("RGB", (64, 64), (100, 100, 100))])

    sec_p = _SecondaryPipe()
    monkeypatch.setitem(engine._PIPELINE_CACHE, "sd15_ip_adapter_loaded", True)
    monkeypatch.setitem(engine._PIPELINE_CACHE, "design_cn", design_p)
    monkeypatch.setitem(engine._PIPELINE_CACHE, "img2img_cn", sec_p)

    engine._run_pipe_safe(sec_p, {"width": 64, "height": 64, "num_inference_steps": 1}, seed=7, is_sdxl=False)
    assert sec_p.last_scale == 0.0









