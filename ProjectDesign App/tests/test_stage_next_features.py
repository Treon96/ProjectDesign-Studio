"""Автотесты для этапов 1–6: SD 1.5 default, 4 снимка, оптика, мульти-каталоги, сложная геометрия, PDF/чертёж/смета и export-to-disk."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

APP_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = APP_DIR.parent
for p in (str(APP_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend import main as app_main  # noqa: E402
from backend.layout_renderer import describe_layout_furniture_en  # noqa: E402
from modules.floorplan_generator import generate_variant_floorplan  # noqa: E402
from modules.local_render_engine import DEFAULT_SD_ENGINE  # noqa: E402
from modules.pdf_generator import _resolve_human_room_name, _sanitize_printable_text, generate_project_pdf  # noqa: E402
from modules.room_geometry import (  # noqa: E402
    build_room_polygon,
    clamp_aabb_to_polygon,
    extract_room_polygon_from_pointcloud,
    polygon_area_m2,
)


def _img(color=(180, 175, 165), size=(320, 240)) -> Image.Image:
    return Image.new("RGB", size, color)


def test_default_engine_is_sd15():
    assert DEFAULT_SD_ENGINE == "sd15"
    client = TestClient(app_main.app)
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["default_engine"] == "sd15"


def test_prompts_negatives_strict_consistency_optics_and_4_corners(monkeypatch):
    layout = {
        "width_m": 3.4,
        "length_m": 4.4,
        "height_m": 2.7,
        "window_wall": "Сверху (Север)",
        "door_wall": "Снизу (Юг)",
        "panoramic_window": False,
        "items": [
            {"id": "d1", "kind": "dresser", "label": "Комод", "x_m": 0.2, "y_m": 1.2, "w_m": 1.0, "d_m": 0.45, "h_m": 0.86, "rot_deg": 0},
            {"id": "c1", "kind": "curtains", "label": "Шторы", "x_m": 0.8, "y_m": 0.05, "w_m": 1.8, "d_m": 0.16, "h_m": 2.3, "rot_deg": 0},
            {"id": "b1", "kind": "bed", "label": "Кровать", "x_m": 1.2, "y_m": 2.0, "w_m": 1.6, "d_m": 2.0, "h_m": 0.9, "rot_deg": 0},
        ],
    }
    desc = describe_layout_furniture_en(layout, topdown=False, camera_pose={"x_m": 1.7, "y_m": 1.45, "z_m": 4.0, "yaw_deg": 0.0, "pitch_deg": -2.0, "fov_deg": 70.0})
    assert "dresser" in desc
    assert "curtains" in desc
    assert "window" in desc and "glass" in desc

    calls = []

    def _fake_design(**kwargs):
        calls.append(kwargs)
        return _img((210, 200, 190)), kwargs.get("soft_depth_map") or _img((120, 120, 120)), kwargs.get("arch_lines_map") or _img((0, 0, 0))

    monkeypatch.setattr(app_main, "design_room_from_photo", _fake_design)
    monkeypatch.setattr(app_main, "inspect_variant_renders", lambda **kw: {"estimate_rows": [], "layout_spec": None})

    client = TestClient(app_main.app)
    sid = client.post("/api/sessions", json={}).json()["session_id"]

    # 4 независимых снимка по углам
    payload = {
        "layout_3d": layout,
        "camera_pose": {"x_m": 0.6, "y_m": 1.45, "z_m": 3.8, "yaw_deg": 20.0, "pitch_deg": 0.0, "fov_deg": 66.0},
        "styles": ["Скандинавский (Scandi)"],
        "room_type": "Спальня",
        "batch_independent_views": True,
        "strict_consistency": True,
        "optics": {"focal_mm": 24, "fov_deg": 66, "aperture": "f/8", "verticals_lock": True},
        "extra_views": [
            {"angle_deg": 110.0, "fov_v_deg": 66.0, "camera_pose": {"x_m": 2.8, "y_m": 1.45, "z_m": 3.8, "yaw_deg": 330.0, "pitch_deg": 0.0, "fov_deg": 66.0}},
            {"angle_deg": 200.0, "fov_v_deg": 66.0, "camera_pose": {"x_m": 2.8, "y_m": 1.45, "z_m": 0.6, "yaw_deg": 210.0, "pitch_deg": 0.0, "fov_deg": 66.0}},
            {"angle_deg": 290.0, "fov_v_deg": 66.0, "camera_pose": {"x_m": 0.6, "y_m": 1.45, "z_m": 0.6, "yaw_deg": 140.0, "pitch_deg": 0.0, "fov_deg": 66.0}},
        ],
    }
    resp = client.post(f"/api/sessions/{sid}/render-from-layout", json=payload)
    assert resp.status_code == 200, resp.text
    assert len(calls) == 4
    neg0 = calls[0]["negative_en"].lower()
    assert "mirror" in neg0
    assert "wooden slats" in neg0
    assert "fabric dresser" in neg0
    assert "24mm" in calls[0]["prompt_en"].lower()
    assert "tilt-shift" in calls[0]["prompt_en"].lower()
    assert calls[1].get("strict_style_lock") is True

    g_shots = resp.json()["layout_gallery"]["Скандинавский (Scandi)"]
    assert len(g_shots) == 4
    assert [s["label"] for s in g_shots] == ["Угол 1", "Угол 2", "Угол 3", "Угол 4"]


def test_multi_catalogs_single_delete_and_upscale_all(monkeypatch):
    assert app_main.infer_custom_catalog_name("✨ Без стиля", "бетон и кирпич в стиле лофт") == "Лофт"
    assert app_main.infer_custom_catalog_name("✨ Без стиля", "абстрактная идея") == "Кастомный каталог"
    assert app_main.infer_custom_catalog_name("Скандинавский (Scandi)", "") == "Скандинавский"

    client = TestClient(app_main.app)
    sid = client.post("/api/sessions", json={}).json()["session_id"]

    # Создаём каталог и добавляем 2 кадра вручную
    r_cat = client.post(f"/api/sessions/{sid}/catalogs", json={"name": "", "style": "✨ Без стиля", "custom_prompt": "японский ваби-саби джапанди"})
    assert r_cat.status_code == 200
    cid = r_cat.json()["catalog"]["id"]
    assert r_cat.json()["catalog"]["name"] == "Джапанди"

    r_ren = client.patch(f"/api/sessions/{sid}/catalogs/{cid}", json={"name": "Спальня Вариант Б"})
    assert r_ren.status_code == 200
    assert r_ren.json()["catalog"]["name"] == "Спальня Вариант Б"

    sess = app_main.store.get_session(sid)
    st_key = r_cat.json()["catalog"]["style"]
    sess.setdefault("layout_gallery", {})[st_key] = [
        {"id": "s1", "index": 1, "label": "Ракурс 1", "image": _img((120, 130, 140)), "image_url": "/x1.png", "is_hires": False, "include_in_pdf": True},
        {"id": "s2", "index": 2, "label": "Ракурс 2", "image": _img((150, 140, 130)), "image_url": "/x2.png", "is_hires": True, "include_in_pdf": True},
        {"id": "s3", "index": 3, "label": "Ракурс 3", "image": _img((170, 160, 150)), "image_url": "/x3.png", "is_hires": False, "include_in_pdf": True},
    ]

    # Удаление ОДНОГО кадра не очищает галерею
    r_del1 = client.delete(f"/api/sessions/{sid}/layout-gallery/s1", params={"style": st_key})
    assert r_del1.status_code == 200
    rem_ids = [s["id"] for s in r_del1.json()["layout_gallery"][st_key]]
    assert rem_ids == ["s2", "s3"]

    # Апскейл всего каталога пропускает уже is_hires=True (s2) и улучшает s3
    up_calls = []

    def _fake_up(**kw):
        up_calls.append(kw)
        return _img((200, 200, 200), size=(480, 360))

    monkeypatch.setattr(app_main, "upscale_render_hires_tiled", _fake_up)
    r_up = client.post(f"/api/sessions/{sid}/layout-gallery/upscale-all", json={"catalog_id": cid, "engine": "sd15", "scale": 1.5})
    assert r_up.status_code == 200
    assert r_up.json()["upscaled_count"] == 1
    assert r_up.json()["skipped_count"] == 1
    assert len(up_calls) == 1

    # Удаление каталога
    r_cat_del = client.delete(f"/api/sessions/{sid}/catalogs/{cid}")
    assert r_cat_del.status_code == 200
    assert r_cat_del.json()["deleted"] is True


def test_room_geometry_and_clamped_rotated_floorplan():
    for shape in ("rect", "l_shape", "niche", "bay", "rounded"):
        poly = build_room_polygon(shape, 4.0, 5.0)
        assert len(poly) >= 4
        assert polygon_area_m2(poly) > 5.0

    l_poly = build_room_polygon("l_shape", 4.0, 5.0, {"cut_w_m": 1.5, "cut_l_m": 2.0, "corner": "ne"})
    assert abs(polygon_area_m2(l_poly) - (20.0 - 3.0)) < 0.1

    # Клампинг возвращает координаты строго внутрь полигона
    nx, nz = clamp_aabb_to_polygon(10.0, 10.0, 1.0, 0.5, l_poly)
    assert 0.0 <= nx <= 3.0 and 0.0 <= nz <= 4.5

    # Синтетическое Г-образное облако точек
    rng = np.random.default_rng(7)
    a = rng.uniform([0.0, 0.8, 0.0], [2.2, 2.0, 5.0], size=(600, 3))
    b = rng.uniform([0.0, 0.8, 2.5], [4.0, 2.0, 5.0], size=(600, 3))
    shape_est, poly_est = extract_room_polygon_from_pointcloud(np.vstack([a, b]), width_m=4.0, length_m=5.0, height_m=2.7)
    assert shape_est != "rect"
    assert len(poly_est) >= 5

    # 2D-чертёж с повёрнутым шкафом и сложным контуром не падает и рисует PNG
    fp_bytes = generate_variant_floorplan({
        "room_type": "✨ Авто (определить по фото и тексту)",
        "width_m": 4.0,
        "length_m": 5.0,
        "room_shape": "l_shape",
        "room_polygon": l_poly,
        "items": [
            {"kind": "cabinet", "label": "Шкаф", "x_m": 9.0, "y_m": 9.0, "w_m": 1.8, "d_m": 0.6, "rot_deg": 90.0},
            {"kind": "bed", "label": "Кровать", "x_m": 0.5, "y_m": 2.5, "w_m": 1.6, "d_m": 2.0, "rot_deg": 0.0},
        ],
    })
    assert fp_bytes.startswith(b"\x89PNG")


def test_pdf_sanitization_paired_views_live_estimate_and_export_to_disk(tmp_path: Path):
    assert "✨" not in _sanitize_printable_text("✨ Авто ★ тест ⭐")
    assert "★" not in _sanitize_printable_text("★ Эталон")
    assert _resolve_human_room_name("✨ Авто (определить по фото и тексту)", estimate_rows=[{"item": "Кровать двуспальная"}]) == "Спальня"

    pdf_bytes = generate_project_pdf(
        project_data={"room": "✨ Авто (определить по фото и тексту)", "width_m": 3.4, "length_m": 4.2, "area": 14.3, "style": "Сканди"},
        plan_data={"photo_diagnosis": "Уютная спальня", "colors": [{"name": "Белый", "hex": "#FFFFFF", "role": "Стены"}]},
        after_views=[
            {"view_idx": 0, "before": _img((90, 90, 90)), "image": _img((210, 200, 190))},
            {"view_idx": 1, "before": _img((80, 90, 100)), "image": _img((200, 210, 220))},
        ],
        layout_shots=[
            {"id": "a", "label": "★ Ракурс 1", "image": _img((220, 210, 200)), "is_reference": True},
            {"id": "b", "label": "Ракурс 2", "image": _img((200, 215, 225)), "is_reference": False},
        ],
        estimate_rows=[
            {"item": "Кровать двуспальная", "size": "160×205 см", "source_tag": "3D-расстановка", "price": "48 000 ₽"},
            {"item": "ИТОГО ПО ПРОЕКТУ", "size": "14.3 м²", "source_tag": "Живая техсцена", "price": "120 000 ₽", "is_total": True},
        ],
        layout_mode="cards",
    )
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 5000

    # Живая смета и export-to-disk
    client = TestClient(app_main.app)
    sid = client.post("/api/sessions", json={}).json()["session_id"]
    sess = app_main.store.get_session(sid)
    sess["layout_3d"] = {
        "width_m": 3.5,
        "length_m": 4.0,
        "height_m": 2.7,
        "items": [{"id": "b1", "kind": "bed", "label": "Кровать", "w_m": 1.6, "d_m": 2.0, "h_m": 0.9, "x_m": 0.5, "y_m": 0.5}],
    }
    est_rows = app_main._build_estimate_rows_from_layout_3d(sess)
    assert any(r.get("item") == "Кровать" for r in est_rows)
    assert any(r.get("is_total") for r in est_rows)

    r_exp = client.post(f"/api/sessions/{sid}/export-to-disk", json={"kind": "csv", "target_dir": str(tmp_path)})
    assert r_exp.status_code == 200, r_exp.text
    out_fp = Path(r_exp.json()["path"])
    assert out_fp.is_file()
    assert "Кровать" in out_fp.read_text(encoding="utf-8-sig")

    r_info = client.get("/api/export-info")
    assert r_info.status_code == 200
    assert "Project_Results" in r_info.json()["default_root"]
    assert os.path.isdir(r_info.json()["default_root"])
