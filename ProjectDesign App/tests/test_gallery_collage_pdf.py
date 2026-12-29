"""
Модульные тесты каталога ракурсов расстановки, генератора коллажей,
выбираемого PDF-альбома и раздела экспериментальных 3D-функций.
"""
import os
import sys
import time

from fastapi.testclient import TestClient
from PIL import Image

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(APP_DIR)
for _p in (APP_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backend import main as backend_main  # noqa: E402
from modules.collage_builder import build_layout_collage  # noqa: E402
from modules.floorplan_generator import generate_variant_floorplan  # noqa: E402
from modules.pdf_generator import generate_project_pdf  # noqa: E402


def _seed_session_with_gallery(client: TestClient, count: int = 3) -> tuple[str, list[str]]:
    sid = client.post("/api/sessions", json={"room_type": "Гостиная", "width_m": 3.5, "length_m": 4.8}).json()["session_id"]
    sess = backend_main.store.get_session(sid)
    assert sess is not None
    style = "Скандинавский (Scandi)"
    sess["active_variant_style"] = style
    sess["layout_3d"] = {
        "width_m": 3.5,
        "length_m": 4.8,
        "height_m": 2.7,
        "window_wall": "Сверху (Север)",
        "door_wall": "Снизу (Юг)",
        "items": [{"kind": "sofa", "x_m": 1.7, "y_m": 2.4, "w_m": 2.0, "d_m": 0.9, "h_m": 0.85, "rotation_deg": 0}],
    }
    colors = [(210, 195, 180), (140, 165, 185), (175, 190, 160), (200, 170, 150)]
    g_list = []
    ids = []
    for i in range(count):
        im = Image.new("RGB", (640, 480), colors[i % len(colors)])
        fn = f"layout_shot_test_{i + 1}.png"
        url = backend_main.store.save_pil_image(sid, fn, im)
        shot_id = f"shot_test_{i + 1}"
        ids.append(shot_id)
        g_list.append({
            "id": shot_id,
            "index": i + 1,
            "label": f"Ракурс {i + 1}",
            "note": "",
            "include_in_pdf": True,
            "style": style,
            "filename": fn,
            "image": im,
            "image_url": url,
            "preview_url": "",
            "camera_pose": {"x_m": 1.2, "y_m": 1.45, "z_m": 3.8, "yaw_deg": i * 35.0, "pitch_deg": -5.0, "fov_deg": 66.0},
            "seed": 42 + i,
            "engine": "sdxl_turbo",
            "sdxl_model": "realvis",
            "is_hires": False,
            "ts": time.strftime("%H:%M:%S"),
        })
    sess["layout_gallery"] = {style: g_list}
    sess["layout_gallery_ref"] = {style: ids[0]}
    sess["layout_variants"] = {
        style: {
            "style": style,
            "image": g_list[0]["image"],
            "views": [{"view_idx": 0, "image": g_list[0]["image"], "image_url": g_list[0]["image_url"]}],
            "inspection": {"estimate_rows": [{"item": "Диван", "size": "2.0×0.9 м", "source_tag": "Каталог", "price": "45 000 ₽"}]},
        }
    }
    return sid, ids


def test_collage_builder_templates_and_floorplan():
    shots = [
        {"image": Image.new("RGB", (640, 480), (180 + i * 15, 160, 145)), "label": f"Ракурс {i + 1}", "note": "Светлый дуб", "is_reference": i == 0}
        for i in range(4)
    ]
    fp_png = generate_variant_floorplan({"width_m": 3.5, "length_m": 4.8, "window_wall": "Сверху (Север)", "door_wall": "Снизу (Юг)", "items": []})
    palette = [
        {"name": "Лён", "hex": "#EDE6DA", "role": "Стены"},
        {"name": "Дуб", "hex": "#C6A47E", "role": "Пол"},
        {"name": "Шалфей", "hex": "#8FA395", "role": "Акцент"},
        {"name": "Графит", "hex": "#334155", "role": "Детали"},
    ]
    for tmpl in ("auto", "hero", "grid_2x2", "grid_3x2", "presentation"):
        res = build_layout_collage(
            shots=shots,
            template=tmpl,
            theme="light" if tmpl != "hero" else "dark",
            title="Гостиная Scandi",
            subtitle="3.5 × 4.8 м",
            floorplan_png=fp_png if tmpl == "presentation" else None,
            palette_colors=palette if tmpl == "presentation" else None,
            show_labels=True,
            canvas_width=1600,
        )
        assert isinstance(res, Image.Image)
        assert res.width == 1600
        assert res.height >= 600


def test_gallery_patch_reorder_collage_and_custom_pdf():
    client = TestClient(backend_main.app)
    sid, ids = _seed_session_with_gallery(client, count=3)

    # PATCH label, note, include_in_pdf
    r_patch = client.patch(
        f"/api/sessions/{sid}/layout-gallery/{ids[1]}",
        json={"label": "Вид на окно", "note": "Дневной свет 5200K", "include_in_pdf": False},
    )
    assert r_patch.status_code == 200
    g_shots = next(iter(r_patch.json()["layout_gallery"].values()))
    s1 = next(s for s in g_shots if s["id"] == ids[1])
    assert s1["label"] == "Вид на окно"
    assert s1["note"] == "Дневной свет 5200K"
    assert s1["include_in_pdf"] is False

    # Reorder
    new_order = [ids[2], ids[0], ids[1]]
    r_ord = client.post(f"/api/sessions/{sid}/layout-gallery/reorder", json={"shot_ids": new_order})
    assert r_ord.status_code == 200
    g_ord = next(iter(r_ord.json()["layout_gallery"].values()))
    assert [s["id"] for s in g_ord] == new_order

    # Build collage & delete collage
    r_col = client.post(
        f"/api/sessions/{sid}/layout-gallery/collage",
        json={"shot_ids": [ids[0], ids[2]], "template": "presentation", "title": "Тестовый коллаж", "include_floorplan": True, "include_palette": True},
    )
    assert r_col.status_code == 200
    col_id = r_col.json()["collage"]["id"]
    assert r_col.json()["collage"]["image_url"].startswith("/api/media/")

    # Custom POST PDF with selected shots + collage + cover
    r_pdf = client.post(
        f"/api/sessions/{sid}/pdf",
        json={
            "project_title": "Альбом Гостиной",
            "client_note": "Финальная концепция",
            "selected_gallery_shot_ids": [ids[2], ids[0]],
            "cover_shot_id": ids[0],
            "include_photo_redesign": False,
            "include_collage": True,
            "collage_id": col_id,
            "include_floorplan": True,
            "include_estimate": True,
        },
    )
    assert r_pdf.status_code == 200
    assert r_pdf.headers["content-type"] == "application/pdf"
    assert r_pdf.content.startswith(b"%PDF")
    assert len(r_pdf.content) > 6000

    # Legacy GET PDF still works
    r_get_pdf = client.get(f"/api/sessions/{sid}/pdf")
    assert r_get_pdf.status_code == 200
    assert r_get_pdf.content.startswith(b"%PDF")

    # Download ZIP includes collages/
    r_zip = client.get(f"/api/sessions/{sid}/download-design")
    assert r_zip.status_code == 200
    import io, zipfile
    with zipfile.ZipFile(io.BytesIO(r_zip.content)) as zf:
        names = zf.namelist()
        assert any(n.startswith("collages/") for n in names)
        assert any(n.startswith("renders_gallery/") for n in names)
        assert any(n.endswith(".pdf") for n in names)

    # Delete collage
    r_del = client.delete(f"/api/sessions/{sid}/layout-gallery/collage/{col_id}")
    assert r_del.status_code == 200
    assert r_del.json()["layout_collages"] == []


def test_pdf_generator_structured_multipage():
    im = Image.new("RGB", (640, 480), (190, 175, 160))
    col_im = Image.new("RGB", (1200, 700), (220, 215, 205))
    pdf = generate_project_pdf(
        project_data={"room": "Спальня", "width_m": 3.2, "length_m": 4.1, "height_m": 2.8, "area": 13.12, "style": "Джапанди", "budget": "Комфорт", "light": "Тёплый"},
        plan_data={"photo_diagnosis": "Светлая спальня", "zoning_plan": ["Зона сна"], "colors": [{"name": "Песок", "hex": "#E2D5C2", "role": "Стены"}], "materials": "Штукатурка и дуб", "lighting": ["Бра у кровати"]},
        layout_shots=[{"image": im, "label": "Вид от двери", "note": "Утренний свет", "is_reference": True}, {"image": im, "label": "Вид на шкаф", "note": ""}],
        collage_img=col_im,
        include_photo_redesign=False,
        project_title="Спальня • Джапанди",
        client_note="Спокойный интерьер",
    )
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 6000


def test_index_html_experimental_3d_section_and_legacy_contracts():
    idx_path = os.path.join(APP_DIR, "frontend", "index.html")
    with open(idx_path, "r", encoding="utf-8") as f:
        html = f.read()

    for token in (
        "experimental-3d-box",
        "toggle-experimental-3d",
        "btn-save-project-disk",
        "btn-open-projects-modal",
        "projects-modal",
        "collage-modal",
        "pdf-builder-card",
        "pdf-shots-picker",
        "layout-catalog-card",
        "layout-catalog-grid",
        # Legacy IDs must remain preserved
        "btn-mode-volumetric",
        "btn-mode-pano360",
        "btn-render-from-layout-full3d",
        "btn-render-from-layout-360",
        "btn-layout-open-3d",
        "layout-variants-gallery",
        "layout-variants-grid",
        "btn-export-project",
        "import-project-input",
        "vol-use-triposr",
        "vol-proj-overlay-toggle",
    ):
        assert token in html, f"В index.html отсутствует {token}"
