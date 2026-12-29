"""FastAPI API и структурные тесты Шага 1 для ProjectDesign App (без загрузки весов SD)."""
import io
import os
import sys
import tempfile
import pytest
from PIL import Image
from fastapi.testclient import TestClient

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(APP_DIR)

for _p in (APP_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import backend.main as backend_main  # noqa: E402


def _make_png_bytes(color=(180, 160, 140), size=(320, 240)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_folder_separation_exists():
    """Проверяет разделение папок на backend, frontend, windows и android."""
    expected_paths = [
        os.path.join(APP_DIR, "backend", "main.py"),
        os.path.join(APP_DIR, "backend", "schemas.py"),
        os.path.join(APP_DIR, "backend", "session_store.py"),
        os.path.join(APP_DIR, "frontend", "index.html"),
        os.path.join(APP_DIR, "frontend", "styles.css"),
        os.path.join(APP_DIR, "frontend", "app.js"),
        os.path.join(APP_DIR, "frontend", "assets", "three.min.js"),
        os.path.join(APP_DIR, "windows", "run_desktop.py"),
        os.path.join(APP_DIR, "windows", "build_windows.bat"),
        os.path.join(APP_DIR, "android", "capacitor.config.json"),
        os.path.join(APP_DIR, "android", "package.json"),
    ]
    for p in expected_paths:
        assert os.path.isfile(p), f"Не найден обязательный файл структуры: {p}"


def test_health_styles_and_guide():
    """Проверяет /api/health, расширенный каталог из 16 стилей с «Без стиля» и /api/guide."""
    client = TestClient(backend_main.app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    health = r_health.json()
    assert health["status"] == "ok"
    assert health["styles_count"] >= 16

    r_styles = client.get("/api/styles")
    assert r_styles.status_code == 200
    st_data = r_styles.json()
    assert len(st_data["styles"]) >= 16
    assert any(s["is_no_style"] for s in st_data["styles"])
    assert "без стиля" in st_data["no_style_hint"].lower()

    r_guide = client.get("/api/guide")
    assert r_guide.status_code == 200
    guide = r_guide.json()
    assert "<svg" in guide["svg"]
    assert "15–25" in guide["video_tips"]["duration"]


def test_seed_endpoints_do_not_trigger_render(tmp_path, monkeypatch):
    """Проверяет независимую генерацию/сохранение/удаление Seed без рендера."""
    seed_file = str(tmp_path / "test_seeds.json")
    monkeypatch.setattr(backend_main, "load_saved_seeds", lambda: __import__("backend.session_store", fromlist=["load_saved_seeds"]).load_saved_seeds(seed_file))
    monkeypatch.setattr(backend_main, "save_seed_entry", lambda s, n="": __import__("backend.session_store", fromlist=["save_seed_entry"]).save_seed_entry(s, n, seed_file))
    monkeypatch.setattr(backend_main, "delete_seed_entry", lambda s: __import__("backend.session_store", fromlist=["delete_seed_entry"]).delete_seed_entry(s, seed_file))

    client = TestClient(backend_main.app)

    r_rand = client.post("/api/seeds/random")
    assert r_rand.status_code == 200
    rnd_seed = r_rand.json()["seed"]
    assert isinstance(rnd_seed, int) and rnd_seed >= 100

    r_save = client.post("/api/seeds/save", json={"seed": rnd_seed, "note": "Тест свет"})
    assert r_save.status_code == 200
    assert any(item["seed"] == rnd_seed for item in r_save.json()["seeds"])

    r_list = client.get("/api/seeds")
    assert r_list.status_code == 200
    assert len(r_list.json()["seeds"]) == 1

    r_del = client.delete(f"/api/seeds/{rnd_seed}")
    assert r_del.status_code == 200
    assert r_del.json()["seeds"] == []


def test_full_api_pipeline_mocked_sd(tmp_path, monkeypatch):
    """Тестирует фото -> выборочную генерацию -> выбор стиля -> 3D payload -> перегенерацию объекта -> Undo -> чертёж/PDF."""
    test_store = backend_main.SessionStore(media_root=str(tmp_path / "media"))
    monkeypatch.setattr(backend_main, "store", test_store)

    def _fake_generate_design_variants(source_image, styles, room_type, **kwargs):
        src_list = source_image if isinstance(source_image, list) else ([source_image] if source_image else [])
        out = []
        for idx, st in enumerate(styles):
            views = []
            for v_i, src in enumerate(src_list):
                views.append({
                    "view_idx": v_i,
                    "before": src,
                    "image": Image.new("RGB", src.size, (120 + idx * 20, 140, 170)),
                    "depth": Image.new("L", src.size, 128),
                    "arch_lines": Image.new("RGB", src.size, (200, 200, 200)),
                    "canny": None,
                    "seed": int(kwargs.get("seed", 42)) + v_i,
                    "elapsed": 0.1,
                })
            out.append({
                "style": st,
                "prompt_en": f"mock prompt for {st}: {kwargs.get('custom_prompt', '')}",
                "negative_en": "blurry",
                "image": views[0]["image"] if views else Image.new("RGB", (320, 240), (130, 150, 160)),
                "before": views[0]["before"] if views else None,
                "views": views,
                "elapsed": 0.2,
            })
        return out

    def _fake_regenerate_object_in_view(source_image, mask_image, prompt_en, **kwargs):
        return Image.new("RGB", source_image.size, (40, 190, 95)), mask_image

    monkeypatch.setattr(backend_main, "generate_design_variants", _fake_generate_design_variants)
    monkeypatch.setattr(backend_main, "regenerate_object_in_view", _fake_regenerate_object_in_view)

    client = TestClient(backend_main.app)

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "ProjectDesign App" in r_root.text

    # 1. Создаём сессию, тестируем видео-фреймы и загрузку 3 фото
    r_sess = client.post("/api/sessions", json={"room_type": "Гостиная", "width_m": 3.5, "length_m": 5.0})
    assert r_sess.status_code == 200
    sid = r_sess.json()["session_id"]

    monkeypatch.setattr(
        backend_main,
        "extract_keyframes_from_video",
        lambda path, target_frames=6: {
            "success": True,
            "frames": [Image.new("RGB", (320, 240), (150, 150, 150)), Image.new("RGB", (320, 240), (170, 160, 150))],
            "angles_deg": [0, 90],
            "sharpness_scores": [120.0, 115.0],
            "duration_sec": 4.0,
            "fps": 30.0,
            "total_frames": 120,
        },
    )
    r_vid = client.post(
        f"/api/sessions/{sid}/media/video",
        files={"file": ("room.mp4", b"fake-video-bytes", "video/mp4")},
    )
    assert r_vid.status_code == 200
    assert len(r_vid.json()["source_media"]) == 2

    files = [
        ("files", ("p1.png", _make_png_bytes((200, 180, 160)), "image/png")),
        ("files", ("p2.png", _make_png_bytes((190, 170, 150)), "image/png")),
        ("files", ("p3.png", _make_png_bytes((180, 160, 140)), "image/png")),
    ]
    r_up = client.post(f"/api/sessions/{sid}/media/photos", files=files)
    assert r_up.status_code == 200
    up_data = r_up.json()
    assert len(up_data["source_media"]) == 3
    assert up_data["multi_view_3d_ready"] is True

    monkeypatch.setattr(
        backend_main,
        "analyze_and_plan_room",
        lambda **kwargs: {
            "summary": "Тестовый план",
            "source": "mock",
            "room_shell_en": "bright living room",
            "colors": [],
            "furniture": [],
        },
    )
    r_an = client.post(
        f"/api/sessions/{sid}/analyze",
        json={"room_type": "Гостиная", "width_m": 3.5, "length_m": 5.0, "selected_view_indices": [0, 1]},
    )
    assert r_an.status_code == 200
    assert r_an.json()["plan"]["summary"] == "Тестовый план"

    # 2. Выборочная генерация (только ракурсы 0 и 2) в 2 стилях (вкл. Без стиля)
    r_gen = client.post(
        f"/api/sessions/{sid}/generate",
        json={
            "styles": ["✨ Без стиля (своё описание)", "Арт-деко"],
            "room_type": "Гостиная",
            "width_m": 3.5,
            "length_m": 5.0,
            "selected_view_indices": [0, 2],
            "custom_prompt": "изумрудный бархатный диван и латунь",
            "seed": 777,
            "use_detector": False,
        },
    )
    assert r_gen.status_code == 200
    gen_data = r_gen.json()
    assert gen_data["active_variant_style"] == "✨ Без стиля (своё описание)"
    assert len(gen_data["variants"]["Арт-деко"]["views"]) == 2
    insp_art = gen_data["variants"]["Арт-деко"]["inspection_summary"]
    assert len(insp_art["estimate_rows"]) >= 3
    assert insp_art["total_str"].endswith("₽")
    ver_after_gen = gen_data["regen_version"]

    # 3. Переключение активного стиля для 3D и отчётов
    r_sw = client.post(f"/api/sessions/{sid}/active-variant", json={"style": "Арт-деко"})
    assert r_sw.status_code == 200
    assert r_sw.json()["active_variant_style"] == "Арт-деко"

    # 4. 3D payload (с отключением тяжёлой нейросетевой оценки глубины для быстрого юнит-теста)
    r_3d = client.get(f"/api/sessions/{sid}/3d-payload?view_idx=0&allow_depth_model=false")
    assert r_3d.status_code == 200
    p3d = r_3d.json()
    assert p3d["active_variant_style"] == "Арт-деко"
    assert len(p3d["views"]) == 2
    assert len(p3d["volumetric_views"]) == 4
    assert p3d["solid_3d"]["mode"] == "technical_scene_3d"
    assert "panorama" in p3d

    # 5. Точечная перегенерация объекта по рамке + проверка отдачи файла + Undo
    r_reg = client.post(
        f"/api/sessions/{sid}/regenerate-object",
        json={
            "view_idx": 0,
            "bbox_norm": [0.2, 0.3, 0.6, 0.7],
            "prompt": "зелёное кресло",
            "use_detector": False,
        },
    )
    assert r_reg.status_code == 200
    reg_data = r_reg.json()
    assert reg_data["regen_version"] > ver_after_gen
    assert reg_data["undo_count"] == 1
    assert client.get(reg_data["after_url"]).status_code == 200
    assert client.get(reg_data["before_url"]).status_code == 200

    r_undo = client.post(f"/api/sessions/{sid}/undo")
    assert r_undo.status_code == 200
    assert r_undo.json()["undo_count"] == 0

    # 6. План и PDF
    r_fp = client.get(f"/api/sessions/{sid}/floorplan")
    assert r_fp.status_code == 200
    assert r_fp.content.startswith(b"\x89PNG")

    r_pdf = client.get(f"/api/sessions/{sid}/pdf")
    assert r_pdf.status_code == 200
    assert r_pdf.content.startswith(b"%PDF")


def test_step2_frontend_serving_and_controls():
    """Проверяет выдачу фронтенда (HTML/CSS/JS/Three.js) и наличие всех ключевых контролов Шага 2."""
    client = TestClient(backend_main.app)

    r_html = client.get("/")
    assert r_html.status_code == 200
    html = r_html.text

    r_css = client.get("/styles.css")
    assert r_css.status_code == 200
    assert "--zoom-card-min" in r_css.text

    r_js = client.get("/app.js")
    assert r_js.status_code == 200
    js = r_js.text

    r_three = client.get("/assets/three.min.js")
    assert r_three.status_code == 200

    for html_token in (
        "zoom-controls",
        "mask-canvas",
        "btn-random-seed",
        "btn-quick-no-style",
        "active-variant-bar",
        "views-selection-bar",
        "regen-result-panel",
        "api-base-input",
    ):
        assert html_token in html, f"В index.html отсутствует контрол Шага 2: {html_token}"

    for js_token in (
        "initMaskCanvasEvents",
        "pointerdown",
        "drawnBboxNorm",
        "setZoomLevel",
        "selectActiveVariant",
        "generateRandomSeedOnly",
    ):
        assert js_token in js, f"В app.js отсутствует логика Шага 2: {js_token}"


def test_step3_volumetric_3d_depth_and_layout_renderer(tmp_path, monkeypatch):
    """Тестирует объёмную 3D-сцену из сгенерированного дизайна и рендер по 3D-расстановке."""
    import base64
    import numpy as np
    from backend.layout_renderer import FURNITURE_CATALOG, build_initial_layout_3d, render_layout_control_maps
    from backend.volumetric_3d import build_volumetric_3d_payload

    # 1. Объёмная 3D-геометрия с закодированной сеткой 128x96 (12288 байт)
    gen_img = Image.new("RGB", (512, 384), (165, 150, 130))
    payload = build_volumetric_3d_payload(
        layout_spec={"width_m": 3.2, "length_m": 4.4, "height_m": 2.7},
        views=[{"view_idx": 0, "image": gen_img}],
        selectable_zones=[],
        allow_depth_model=False,
    )
    assert payload["renderer_mode"] == "volumetric_mesh_v1"
    assert len(payload["volumetric_views"]) == 1
    vv = payload["volumetric_views"][0]
    depth_raw = base64.b64decode(vv["depth_b64"])
    assert len(depth_raw) == vv["cols"] * vv["rows"]

    # 2. Каталог и 3D raycast для ControlNet (Depth + контуры мебели и окна)
    assert len(FURNITURE_CATALOG) >= 12
    l3d = build_initial_layout_3d(None, {"width_m": 3.4, "length_m": 4.6, "ceiling_h": 2.7})
    l3d["items"].append({
        "id": "custom_armchair",
        "kind": "armchair",
        "label": "Новое кресло",
        "x_m": 2.1,
        "y_m": 1.8,
        "w_m": 0.9,
        "d_m": 0.9,
        "h_m": 0.85,
        "rot_deg": 35.0,
        "color": "#38bdf8",
    })
    prev_img, depth_img, lines_img = render_layout_control_maps(
        layout_3d=l3d,
        camera_pose={"x_m": 1.7, "y_m": 1.45, "z_m": 4.2, "yaw_deg": 0.0, "pitch_deg": -5.0, "fov_deg": 66.0},
        width_px=384,
        height_px=256,
    )
    assert prev_img.size == (384, 256)
    assert depth_img.size == (384, 256)
    assert lines_img.size == (384, 256)
    d_arr = np.asarray(depth_img.convert("L"))
    l_arr = np.asarray(lines_img.convert("L"))
    assert int(d_arr.max()) > int(d_arr.min()) + 25
    assert int((l_arr > 200).sum()) > 100

    # 3. API-флоу: /layout-catalog -> /layout-3d -> /layout-preview-maps -> /render-from-layout -> /3d-payload
    test_store = backend_main.SessionStore(media_root=str(tmp_path / "media_s3"))
    monkeypatch.setattr(backend_main, "store", test_store)
    captured_maps = {}

    def _fake_design_from_photo(source_image, prompt_en, negative_en, soft_depth_map=None, arch_lines_map=None, **kwargs):
        captured_maps["has_depth"] = soft_depth_map is not None
        captured_maps["has_lines"] = arch_lines_map is not None
        out = Image.new("RGB", source_image.size, (85, 165, 195))
        return out, soft_depth_map, arch_lines_map

    monkeypatch.setattr(backend_main, "design_room_from_photo", _fake_design_from_photo)

    client = TestClient(backend_main.app)
    r_cat = client.get("/api/layout-catalog")
    assert r_cat.status_code == 200
    assert len(r_cat.json()["items"]) >= 12

    sid = client.post("/api/sessions", json={"room_type": "Гостиная", "width_m": 3.4, "length_m": 4.6}).json()["session_id"]

    r_get_l = client.get(f"/api/sessions/{sid}/layout-3d")
    assert r_get_l.status_code == 200
    assert len(r_get_l.json()["layout_3d"]["items"]) >= 1

    r_save_l = client.post(f"/api/sessions/{sid}/layout-3d", json={"layout_3d": l3d})
    assert r_save_l.status_code == 200
    assert r_save_l.json()["saved"] is True

    req_body = {
        "layout_3d": l3d,
        "camera_pose": {"x_m": 1.7, "y_m": 1.45, "z_m": 4.2, "yaw_deg": 0.0, "pitch_deg": -5.0, "fov_deg": 66.0},
        "styles": ["Скандинавский (Scandi)"],
        "room_type": "Гостиная",
        "seed": 123,
        "use_detector": False,
    }
    r_pm = client.post(f"/api/sessions/{sid}/layout-preview-maps", json=req_body)
    assert r_pm.status_code == 200
    assert r_pm.json()["depth_url"].startswith("data:image/jpeg;base64,")

    r_ren = client.post(f"/api/sessions/{sid}/render-from-layout", json=req_body)
    assert r_ren.status_code == 200
    ren_data = r_ren.json()
    assert captured_maps["has_depth"] is True and captured_maps["has_lines"] is True
    assert ren_data["active_variant_style"] == "Скандинавский (Scandi)"
    assert client.get(ren_data["depth_url"]).status_code == 200

    r_3d_after = client.get(f"/api/sessions/{sid}/3d-payload?allow_depth_model=false")
    assert r_3d_after.status_code == 200
    p3d_after = r_3d_after.json()
    assert len(p3d_after["volumetric_views"]) == 1
    assert len(p3d_after["layout_3d"]["items"]) == len(l3d["items"])


def test_step3_frontend_scene3d_serving_and_features():
    """Проверяет выдачу /scene3d.js и наличие ключевых элементов объёмной 3D-сцены и конструктора."""
    client = TestClient(backend_main.app)
    r_s3 = client.get("/scene3d.js")
    assert r_s3.status_code == 200
    s3_js = r_s3.text

    for token in (
        "buildVolumetricScene",
        "cutThresh",
        "ensureConstructorScene",
        "TransformControls",
        "floorPlane",
        "clearKeys",
        "visibilitychange",
        "render-from-layout",
    ):
        assert token in s3_js or token in client.get("/app.js").text, f"Отсутствует логика Шага 3: {token}"

    r_html = client.get("/").text
    for h_tok in (
        "scene3d-mode-bar",
        "constructor-panel",
        "layout-palette",
        "btn-render-from-layout",
        "hud-move-pad",
        "scene3d.js",
        'id="tab-scene3d"',
    ):
        assert h_tok in r_html, f"Отсутствует HTML-элемент Шага 3: {h_tok}"

    # Регрессионная проверка: каждая кнопка data-tab="X" обязана иметь панель id="tab-X"
    import re
    tab_names = re.findall(r'data-tab="([^"]+)"', r_html)
    assert len(tab_names) == 5
    for tname in tab_names:
        assert f'id="tab-{tname}"' in r_html, f"Несоответствие data-tab='{tname}' и id панно вкладки!"


def test_step4_windows_android_packaging_and_network_api():
    """Проверяет артефакты сборки Windows/Android, PWA-манифест и маршруты /api/network-info."""
    import json
    from windows import run_desktop

    client = TestClient(backend_main.app)
    r_net = client.get("/api/network-info")
    assert r_net.status_code == 200
    net = r_net.json()
    assert "port" in net and "urls" in net and "lan_ips" in net

    r_man = client.get("/manifest.json")
    assert r_man.status_code == 200
    assert r_man.json()["display"] == "standalone"

    assert client.get("/assets/icon.svg").status_code == 200
    assert "photo-camera-input" in client.get("/").text

    # Проверка лаунчера Windows
    app_dir, repo_root = run_desktop.resolve_paths()
    assert os.path.isdir(app_dir) and os.path.isdir(repo_root)
    port = run_desktop.find_free_port("127.0.0.1", preferred=8765)
    assert isinstance(port, int) and port > 0

    # Проверка файлов Windows/Android сборки и валидности JSON-конфигов
    packaging_files = [
        os.path.join(APP_DIR, "windows", "ProjectDesignApp.spec"),
        os.path.join(APP_DIR, "windows", "installer.iss"),
        os.path.join(APP_DIR, "windows", "build_windows.bat"),
        os.path.join(APP_DIR, "windows", "Запустить приложение (Windows).bat"),
        os.path.join(APP_DIR, "windows", "Запустить сервер для Android (Wi-Fi LAN).bat"),
        os.path.join(APP_DIR, "android", "build_android.bat"),
        os.path.join(APP_DIR, "frontend", "manifest.json"),
        os.path.join(APP_DIR, "frontend", "assets", "icon.svg"),
    ]
    for fpath in packaging_files:
        assert os.path.isfile(fpath), f"Отсутствует файл сборки Шага 4: {fpath}"

    with open(os.path.join(APP_DIR, "android", "capacitor.config.json"), "r", encoding="utf-8") as f:
        cap_cfg = json.load(f)
    assert cap_cfg["webDir"] == "../frontend"
    assert cap_cfg["server"]["cleartext"] is True

    with open(os.path.join(APP_DIR, "android", "package.json"), "r", encoding="utf-8") as f:
        pkg_cfg = json.load(f)
    assert "@capacitor/android" in pkg_cfg["devDependencies"]


def test_fixes_overhead_pose_vertical_3d_spacing_and_ui_features(tmp_path, monkeypatch):
    """Регрессионный тест 4 исправлений: камера Сверху (без 422), вертикальные 3D фото без разрывов,
    удаление/ПКМ/растягивание границ в конструкторе и перегенерация прямо в 3D."""
    from backend.volumetric_3d import build_volumetric_3d_payload

    # 1. Три вертикальных фото (aspect < 1) должны ложиться плотным сектором без огромных дыр и cut_threshold >= 0.5
    portrait_views = [
        {"view_idx": i, "angle_deg": i * 90.0, "image": Image.new("RGB", (480, 720), (140, 130, 120))}
        for i in range(3)
    ]
    p3 = build_volumetric_3d_payload(
        layout_spec={"width_m": 2.4, "length_m": 4.5, "height_m": 2.7},
        views=portrait_views,
        selectable_zones=[],
        allow_depth_model=False,
    )
    yaws = [vv["yaw_deg"] for vv in p3["volumetric_views"]]
    assert max(yaws) - min(yaws) < 120.0
    assert all(vv["cut_threshold"] >= 0.5 for vv in p3["volumetric_views"])

    # 2. Камера «Сверху» (y_m=7.48, pitch=-60.5, yaw=420) больше не должна вызывать ошибку 422
    test_store = backend_main.SessionStore(media_root=str(tmp_path / "media_fix"))
    monkeypatch.setattr(backend_main, "store", test_store)
    monkeypatch.setattr(
        backend_main,
        "design_room_from_photo",
        lambda source_image, prompt_en, negative_en, soft_depth_map=None, arch_lines_map=None, **kw: (
            Image.new("RGB", source_image.size, (110, 175, 145)),
            soft_depth_map,
            arch_lines_map,
        ),
    )

    client = TestClient(backend_main.app)
    sid = client.post("/api/sessions", json={"room_type": "Гостиная", "width_m": 3.0, "length_m": 4.5}).json()["session_id"]
    l3d = client.get(f"/api/sessions/{sid}/layout-3d").json()["layout_3d"]
    r_overhead = client.post(
        f"/api/sessions/{sid}/render-from-layout",
        json={
            "layout_3d": l3d,
            "camera_pose": {"x_m": 1.5, "y_m": 7.48, "z_m": 3.24, "yaw_deg": 420.0, "pitch_deg": -60.5, "fov_deg": 64.0},
            "styles": ["Скандинавский (Scandi)"],
            "room_type": "Гостиная",
            "use_detector": False,
        },
    )
    assert r_overhead.status_code == 200

    # 3. Проверяем наличие перегенерации прямо в 3D, ПКМ без контекстного меню, удаления и ресайза границ
    html = client.get("/").text
    s3 = client.get("/scene3d.js").text
    app_js = client.get("/app.js").text
    for tok in ("volumetric-editor-panel", "btn-vol-run-regen", "vol-rect-overlay", "constructor-items-list"):
        assert tok in html, f"Не найден HTML-элемент: {tok}"
    for js_tok in ("contextmenu", "updateRoomShellGeometry", "edgeHandles", "deleteItemById", "selectVolumetricScreenRect"):
        assert js_tok in s3, f"Не найдена логика в scene3d.js: {js_tok}"
    assert "runVolumetricObjectRegen" in app_js and "Array.isArray(errData.detail)" in app_js


def test_global_stage1_glb_library_cad_controls_and_captures(tmp_path, monkeypatch):
    """Тест Этапа 1: 15 .glb-моделей мебели, OrbitControls/TransformControls/GLTFLoader и захват Depth+Normal карт."""
    import base64
    from backend.glb_library import ensure_glb_models_exist

    paths = ensure_glb_models_exist()
    assert len(paths) == 15
    for p in paths:
        with open(p, "rb") as f:
            assert f.read(4) == b"glTF", f"Невалидный GLB-заголовок: {p}"

    client = TestClient(backend_main.app)
    for asset_js in ("OrbitControls.js", "TransformControls.js", "GLTFLoader.js"):
        assert client.get(f"/assets/{asset_js}").status_code == 200
    for kind in ("sofa", "kitchen", "bed", "chair", "armchair", "plant"):
        r_glb = client.get(f"/models/{kind}.glb")
        assert r_glb.status_code == 200
        assert r_glb.content[:4] == b"glTF"

    s3 = client.get("/scene3d.js").text
    for tok in (
        "THREE.OrbitControls",
        "THREE.TransformControls",
        "THREE.GLTFLoader",
        "pickOverlappingItemIds",
        "applyXRayVisuals",
        "findFreeSpawnSpot",
        "captureControlMapsForAI",
    ):
        assert tok in s3, f"Отсутствует CAD-функционал Этапа 1: {tok}"

    # Проверка захвата карт напрямую с WebGL (capture_depth_b64 + capture_normal_b64)
    test_store = backend_main.SessionStore(media_root=str(tmp_path / "media_glb"))
    monkeypatch.setattr(backend_main, "store", test_store)
    sid = client.post("/api/sessions", json={"room_type": "Гостиная"}).json()["session_id"]
    l3d = client.get(f"/api/sessions/{sid}/layout-3d").json()["layout_3d"]

    buf_d = io.BytesIO()
    Image.new("RGB", (192, 128), (180, 180, 180)).save(buf_d, format="PNG")
    buf_n = io.BytesIO()
    Image.new("RGB", (192, 128), (128, 220, 140)).save(buf_n, format="PNG")

    r_prev = client.post(
        f"/api/sessions/{sid}/layout-preview-maps",
        json={
            "layout_3d": l3d,
            "camera_pose": {"x_m": 1.5, "y_m": 1.4, "z_m": 3.5, "yaw_deg": 0, "pitch_deg": -5, "fov_deg": 64},
            "capture_preview_b64": "data:image/png;base64," + base64.b64encode(buf_d.getvalue()).decode("ascii"),
            "capture_depth_b64": "data:image/png;base64," + base64.b64encode(buf_d.getvalue()).decode("ascii"),
            "capture_normal_b64": "data:image/png;base64," + base64.b64encode(buf_n.getvalue()).decode("ascii"),
        },
    )
    assert r_prev.status_code == 200
    assert r_prev.json()["depth_url"].startswith("data:image/jpeg;base64,")


def test_global_stage2_sdxl_engine_api_and_frontend_toggle(tmp_path, monkeypatch):
    """Тест Этапа 2: переключатель SDXL/SD1.5 в UI/API, /api/health, передача normal_map в render-from-layout."""
    import base64

    client = TestClient(backend_main.app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    hdata = r_health.json()
    assert hdata["default_engine"] in ("sdxl", "sd15")
    assert set(hdata["supported_engines"]) == {"sdxl", "sd15"}
    assert "sdxl_cached" in hdata["gpu"] and "sdxl_model" in hdata["gpu"]

    html = client.get("/").text
    app_js = client.get("/app.js").text
    s3_js = client.get("/scene3d.js").text
    assert 'name="sd-engine"' in html and "sd-engine-hint" in html
    assert "getSelectedEngine" in app_js
    assert "isSdxl ? 1024 : 768" in s3_js

    test_store = backend_main.SessionStore(media_root=str(tmp_path / "media_s2"))
    monkeypatch.setattr(backend_main, "store", test_store)
    captured_calls = {}

    def _fake_design_room(source_image, prompt_en, negative_en, **kw):
        captured_calls["layout_kw"] = kw
        captured_calls["layout_size"] = source_image.size
        return (
            Image.new("RGB", source_image.size, (150, 145, 138)),
            kw.get("soft_depth_map") or Image.new("RGB", source_image.size, (128, 128, 128)),
            kw.get("arch_lines_map") or Image.new("RGB", source_image.size, (200, 200, 200)),
        )

    def _fake_regen(source_image, mask_image, prompt_en, **kw):
        captured_calls["regen_kw"] = kw
        return Image.new("RGB", source_image.size, (90, 170, 120)), mask_image

    monkeypatch.setattr(backend_main, "design_room_from_photo", _fake_design_room)
    monkeypatch.setattr(backend_main, "regenerate_object_in_view", _fake_regen)

    sid = client.post("/api/sessions", json={"room_type": "Гостиная"}).json()["session_id"]
    l3d = client.get(f"/api/sessions/{sid}/layout-3d").json()["layout_3d"]

    buf_d = io.BytesIO()
    Image.new("RGB", (256, 176), (170, 170, 170)).save(buf_d, format="PNG")
    buf_n = io.BytesIO()
    Image.new("RGB", (256, 176), (128, 210, 150)).save(buf_n, format="PNG")

    r_ren = client.post(
        f"/api/sessions/{sid}/render-from-layout",
        json={
            "layout_3d": l3d,
            "styles": ["Скандинавский (Scandi)"],
            "room_type": "Гостиная",
            "engine": "sdxl",
            "use_detector": False,
            "capture_preview_b64": "data:image/png;base64," + base64.b64encode(buf_d.getvalue()).decode("ascii"),
            "capture_depth_b64": "data:image/png;base64," + base64.b64encode(buf_d.getvalue()).decode("ascii"),
            "capture_normal_b64": "data:image/png;base64," + base64.b64encode(buf_n.getvalue()).decode("ascii"),
        },
    )
    assert r_ren.status_code == 200
    assert captured_calls["layout_size"] == (1024, 688)
    assert captured_calls["layout_kw"]["engine"] == "sdxl"
    assert captured_calls["layout_kw"]["is_layout_render"] is True
    assert captured_calls["layout_kw"]["normal_map"] is not None

    r_reg = client.post(
        f"/api/sessions/{sid}/regenerate-object",
        json={"view_idx": 0, "bbox_norm": [0.2, 0.2, 0.6, 0.6], "prompt": "кресло", "engine": "sd15", "use_detector": False},
    )
    assert r_reg.status_code == 200
    assert captured_calls["regen_kw"]["engine"] == "sd15"


def test_global_stage3_layered_3d_lama_erase_and_pbr_textures(tmp_path):
    """Этап 3: Двухслойный 3D payload (SAM2+LaMa), мгновенное удаление объекта без SD и кэш слоёв."""
    import base64
    import numpy as np
    from backend.session_store import SessionStore
    from backend import main as app_main
    from backend.volumetric_3d import build_volumetric_3d_payload

    app_main.store = SessionStore(tmp_path)
    client = TestClient(app_main.app)

    # 1. Прямая проверка volumetric_layered_v2 + чистых PBR-текстур
    img_arr = np.full((240, 320, 3), 225, dtype=np.uint8)
    img_arr[165:, :] = [180, 145, 100]
    img_arr[90:200, 110:210] = [50, 90, 60]
    pil_view = Image.fromarray(img_arr, mode="RGB")

    layout_spec = {"width_m": 3.0, "length_m": 4.0, "height_m": 2.7, "items": []}
    zones = [{"view_idx": 0, "bbox_norm": [0.34, 0.37, 0.66, 0.84], "is_exterior": False, "is_surface": False}]
    layered_payload = build_volumetric_3d_payload(
        layout_spec=layout_spec,
        views=[{"view_idx": 0, "image": pil_view, "angle_deg": 0.0}],
        selectable_zones=zones,
        cols=64,
        rows=48,
        allow_depth_model=False,
        allow_layers=True,
    )
    assert layered_payload["renderer_mode"] == "volumetric_layered_v2"
    vv0 = layered_payload["volumetric_views"][0]
    assert vv0["has_layers"] is True
    assert vv0["bg_image_url"].startswith("data:image/")
    assert vv0["fg_image_url"].startswith("data:image/png;base64,")
    assert len(base64.b64decode(vv0["bg_depth_b64"])) == 64 * 48
    assert len(base64.b64decode(vv0["fg_mask_b64"])) == 64 * 48
    assert layered_payload["room_textures"]["source"] == "lama_clean_bg"

    # 2. Мгновенное удаление action='erase' в API не вызывает SDXL, сбрасывает layered_3d и откатывается Undo
    sid = client.post("/api/sessions").json()["session_id"]
    sess = app_main.store.get_session(sid)
    view_dict = {
        "view_idx": 0,
        "angle_deg": 0.0,
        "image": pil_view,
        "depth": Image.new("L", pil_view.size, 128),
        "layered_3d": {"has_layers": True},
        "filename": "design_0.png",
    }
    app_main.store.save_pil_image(sid, "design_0.png", pil_view)
    sess["active_variant_style"] = "Лофт"
    sess["variants"]["Лофт"] = {
        "image": pil_view,
        "views": [view_dict],
        "inspection": {"layout_spec": layout_spec, "selectable_zones": zones},
    }

    r_erase = client.post(
        f"/api/sessions/{sid}/regenerate-object",
        json={
            "view_idx": 0,
            "bbox_norm": [0.34, 0.37, 0.66, 0.84],
            "action": "erase",
            "use_detector": False,
        },
    )
    assert r_erase.status_code == 200
    assert "LaMa" in r_erase.json()["prompt_en"]
    assert "layered_3d" not in view_dict
    assert r_erase.json()["undo_count"] == 1

    # Помещаем новый cached layered_3d и убеждаемся, что /undo также его инвалидирует
    view_dict["layered_3d"] = {"has_layers": True}
    r_undo = client.post(f"/api/sessions/{sid}/undo")
    assert r_undo.status_code == 200
    assert "layered_3d" not in view_dict
    assert r_undo.json()["undo_count"] == 0


def test_global_stage4_packaging_and_frozen_paths(tmp_path, monkeypatch):
    """Этап 4: Spec PyInstaller (метаданные/scene_layering), пути Program Files (%LocalAppData%) и Android Capacitor sync."""
    from backend import session_store

    spec_path = os.path.join(APP_DIR, "windows", "ProjectDesignApp.spec")
    with open(spec_path, "r", encoding="utf-8") as f:
        spec_txt = f.read()
    for token in ("modules.scene_layering", "backend.glb_library", "copy_metadata", "collect_submodules"):
        assert token in spec_txt, f"В ProjectDesignApp.spec отсутствует {token}"

    fake_local = str(tmp_path / "LocalApp")
    monkeypatch.setenv("LOCALAPPDATA", fake_local)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    resolved = session_store._resolve_writable_data_root()
    assert resolved == os.path.join(fake_local, "ProjectDesignApp")
    assert os.path.isdir(resolved)

    manifest_path = os.path.join(APP_DIR, "android", "android", "app", "src", "main", "AndroidManifest.xml")
    assert os.path.isfile(manifest_path), "Нативный Android-проект Capacitor не инициализирован"
    with open(manifest_path, "r", encoding="utf-8") as f:
        mf = f.read()
    assert 'usesCleartextTraffic="true"' in mf
    assert "android.permission.CAMERA" in mf
    assert "android.permission.INTERNET" in mf

    synced_glb = os.path.join(APP_DIR, "android", "android", "app", "src", "main", "assets", "public", "models", "sofa.glb")
    assert os.path.isfile(synced_glb), "3D-модель sofa.glb не синхронизирована в assets/public"


def test_layout_render_furniture_prompt_and_auto_camera():
    """Проверяет исправление расстановки->рендер: точный промпт по мебели, автовыбор глазной камеры и динамический depth."""
    from backend.layout_renderer import describe_layout_furniture_en
    from modules.ai_architect import build_style_prompt

    layout = {
        "width_m": 2.4,
        "length_m": 4.5,
        "height_m": 2.7,
        "panoramic_window": True,
        "items": [
            {"kind": "sofa"},
            {"kind": "rug"},
            {"kind": "coffee_table"},
            {"kind": "cabinet"},
            {"kind": "armchair"},
            {"kind": "armchair"},
        ],
    }
    desc = describe_layout_furniture_en(layout, topdown=False)
    assert "2.4x4.5m room" in desc
    assert "sofa" in desc and "two lounge armchairs" in desc and "tall floor-to-ceiling wardrobe" in desc
    assert "panoramic window" in desc

    desc_td = describe_layout_furniture_en(layout, topdown=True)
    assert "top-down overhead cutaway" in desc_td

    p_en, _ = build_style_prompt(
        style="Классический уют",
        room_type="Лоджия / Балкон / Веранда",
        area=10.8,
        mode="full_design",
        furniture_override_en=desc,
    )
    assert "two lounge armchairs" in p_en
    assert "rattan lounge chair" not in p_en

    client = TestClient(backend_main.app)
    s3 = client.get("/scene3d.js").text
    html = client.get("/").text
    app_js = client.get("/app.js").text
    for tok in ("computeCaptureDepthRange", "_pickBestInteriorCameraSpot", "captureForLayoutRender"):
        assert tok in s3, f"Отсутствует метод {tok} в scene3d.js"
    assert "layout-topdown-render" in html and "layout-render-result" in html
    assert "btn-layout-open-3d" in app_js and "data.result_url" in app_js


def test_hybrid_3d_enclosure_and_circular_layout_render(tmp_path, monkeypatch):
    """Проверяет гибридную замкнутую 3D-комнату (потолок/пол/стены, коллизии) и круговой 4-сторонний рендер."""
    import numpy as np
    from backend.volumetric_3d import build_volumetric_3d_payload
    from modules.scene_layering import _pick_flattest_patch

    # 1. _pick_flattest_patch находит ровную стену, обходя контрастный шов/дверцу
    arr = np.full((200, 240, 3), 215, dtype=np.uint8)
    arr[:, :100] = 60  # левая тёмная область + резкая граница по x=100
    arr[:, 96:104] = 20
    flat = _pick_flattest_patch(arr, 0.1, 0.5, 0.05, 0.95, patch_w=48, patch_h=48)
    assert float(flat.std()) < 15.0

    # 2. Payload кругового 4-стороннего макета сохраняет 0/90/180/270 углы и ceiling_tex_url
    circ_views = [
        {"view_idx": i, "angle_deg": float(i * 90), "fov_v_deg": 68.0, "source_type": "circular_layout", "image": Image.fromarray(arr)}
        for i in range(4)
    ]
    p3d = build_volumetric_3d_payload(
        layout_spec={"width_m": 2.4, "length_m": 4.5, "height_m": 2.7},
        views=circ_views,
        allow_depth_model=False,
    )
    assert [vv["yaw_deg"] for vv in p3d["volumetric_views"]] == [0.0, 90.0, 180.0, 270.0]
    assert all(vv["fov_deg"] == 68.0 for vv in p3d["volumetric_views"])
    rt = p3d["room_textures"]
    assert rt.get("ceiling_tex_url", "").startswith("data:image/")
    assert rt.get("wall_hex") and rt.get("floor_hex") and rt.get("ceiling_hex")

    # 3. API /render-from-layout с extra_views рендерит 4 круговые стены без дублирования
    test_store = backend_main.SessionStore(media_root=str(tmp_path / "circ_media"))
    monkeypatch.setattr(backend_main, "store", test_store)
    monkeypatch.setattr(
        backend_main,
        "design_room_from_photo",
        lambda source_image, prompt_en, negative_en, soft_depth_map=None, arch_lines_map=None, **kw: (
            Image.new("RGB", source_image.size, (160, 150, 140)),
            soft_depth_map,
            arch_lines_map,
        ),
    )

    client = TestClient(backend_main.app)
    sid = client.post("/api/sessions").json()["session_id"]
    l3d = client.get(f"/api/sessions/{sid}/layout-3d").json()["layout_3d"]
    r_circ = client.post(
        f"/api/sessions/{sid}/render-from-layout",
        json={
            "layout_3d": l3d,
            "styles": ["Скандинавский (Scandi)"],
            "use_detector": False,
            "extra_views": [
                {"angle_deg": 90.0, "fov_v_deg": 68.0},
                {"angle_deg": 180.0, "fov_v_deg": 68.0},
                {"angle_deg": 270.0, "fov_v_deg": 68.0},
            ],
        },
    )
    assert r_circ.status_code == 200
    v_meta = r_circ.json()["session"]["layout_variants"]["Скандинавский (Scandi)"]
    assert len(v_meta["views"]) == 4

    s3 = client.get("/scene3d.js").text
    html = client.get("/").text
    for tok in ("_buildHybridRoomEnclosure", "_getFeatherAlphaTexture", "volBounds", "captureCircular360ForLayout"):
        assert tok in s3
    assert "btn-render-from-layout-360" in html


def test_solid_3d_projective_and_triposr_glb_pipeline(tmp_path, monkeypatch):
    """Проверяет твёрдую 3D-сцену: генерацию .glb мебели (TripoSR fallback), camera_pose и проекционный шейдер."""
    import io
    import base64
    import trimesh
    from modules.object_3d_gen import build_parametric_furniture_glb, build_solid_3d_objects_for_view
    from backend.volumetric_3d import build_volumetric_3d_payload

    # 1. Детерминированные многодетальные .glb модели мебели
    for cat in ("sofa", "table", "chair", "bed", "lamp", "plant"):
        glb_bytes = build_parametric_furniture_glb(cat, 1.2, 0.85, 0.8, "#c8b8a6")
        assert glb_bytes[:4] == b"glTF"
        loaded = trimesh.load(io.BytesIO(glb_bytes), file_type="glb")
        bounds = loaded.bounds
        assert abs(float(bounds[0][1])) < 0.02, f"{cat} должна опираться на пол y=0"

    # 2. Извлечение и расстановка 3D-объектов в фото-режиме (surface zones исключаются)
    img = Image.new("RGB", (640, 480), (210, 200, 185))
    depth = Image.new("L", (640, 480), 135)
    zones = [
        {"id": "z_sofa", "label": "Диван мягкий", "view_idx": 0, "bbox_norm": [0.22, 0.45, 0.72, 0.88]},
        {"id": "z_table", "label": "Журнальный столик", "view_idx": 0, "bbox_norm": [0.38, 0.62, 0.62, 0.86]},
        {"id": "z_wall", "label": "Стена справа", "view_idx": 0, "bbox_norm": [0.0, 0.0, 0.25, 0.90]},
        {"id": "z_win", "label": "Окно", "view_idx": 0, "bbox_norm": [0.3, 0.1, 0.7, 0.4], "is_exterior": True},
    ]
    spec = {"width_m": 3.2, "length_m": 4.4, "height_m": 2.7}
    objs = build_solid_3d_objects_for_view(
        pil_img=img,
        render_depth=depth,
        selectable_zones=zones,
        layout_spec=spec,
        view_idx=0,
        allow_model=False,
        max_objects=5,
    )
    assert len(objs) == 2
    assert {o["category"] for o in objs} == {"sofa", "coffee_table"}
    for o in objs:
        assert o["glb_data_url"].startswith("data:model/gltf-binary;base64,")
        raw = base64.b64decode(o["glb_data_url"].split(",", 1)[1])
        assert raw[:4] == b"glTF"
        assert 0.2 <= o["x_m"] <= spec["width_m"] - 0.2
        assert 0.2 <= o["y_m"] <= spec["length_m"] - 0.2

    # 3. Payload с photo_solid_glb и projective_layout
    p_photo = build_volumetric_3d_payload(
        layout_spec=spec,
        views=[{"view_idx": 0, "image": img, "depth": depth}],
        selectable_zones=zones,
        allow_depth_model=False,
        allow_solid_3d=True,
    )
    assert p_photo["renderer_mode"] == "volumetric_mesh_v1"
    assert p_photo["solid_3d"]["enabled"] is True
    assert p_photo["solid_3d"]["mode"] == "photo_solid_glb"
    assert p_photo["solid_3d"]["object_count"] == 2
    assert len(p_photo["volumetric_views"][0]["solid_objects"]) == 2

    # 4. API /render-from-layout сохраняет точный camera_pose для проекционного 3D
    test_store = backend_main.SessionStore(media_root=str(tmp_path / "solid_media"))
    monkeypatch.setattr(backend_main, "store", test_store)
    monkeypatch.setattr(
        backend_main,
        "design_room_from_photo",
        lambda source_image, prompt_en, negative_en, soft_depth_map=None, arch_lines_map=None, **kw: (
            Image.new("RGB", source_image.size, (185, 172, 155)),
            soft_depth_map,
            arch_lines_map,
        ),
    )
    client = TestClient(backend_main.app)
    sid = client.post("/api/sessions").json()["session_id"]
    l3d = client.get(f"/api/sessions/{sid}/layout-3d").json()["layout_3d"]
    pose0 = {"x_m": 1.9, "y_m": 1.45, "z_m": 3.7, "yaw_deg": 22.0, "pitch_deg": -6.0, "fov_deg": 60.0}
    pose1 = {"x_m": 1.5, "y_m": 1.44, "z_m": 2.2, "yaw_deg": 90.0, "pitch_deg": -3.0, "fov_deg": 68.0}
    r_ren = client.post(
        f"/api/sessions/{sid}/render-from-layout",
        json={
            "layout_3d": l3d,
            "camera_pose": pose0,
            "styles": ["Скандинавский (Scandi)"],
            "use_detector": False,
            "extra_views": [{"angle_deg": 90.0, "fov_v_deg": 68.0, "camera_pose": pose1}],
        },
    )
    assert r_ren.status_code == 200
    r_3d = client.get(f"/api/sessions/{sid}/3d-payload?allow_depth_model=false")
    assert r_3d.status_code == 200
    p3 = r_3d.json()
    assert p3["solid_3d"]["mode"] == "projective_layout"
    assert p3["solid_3d"]["is_layout_render"] is True
    assert p3["volumetric_views"][0]["camera_pose"]["x_m"] == 1.9
    assert p3["volumetric_views"][1]["camera_pose"]["yaw_deg"] == 90.0

    s3 = client.get("/scene3d.js").text
    for tok in ("buildSolid3DRoomScene", "createProjectiveSolidMaterial", "createWorldDistanceDepthMaterial", "loadGlbFromUrl"):
        assert tok in s3


def test_block1_door_snap_circular_orbit_and_catalog_photo_dedup():
    """Проверяет door.glb, дедупликацию каталожных .glb по фото, режим камеры и фикс кругового захвата."""
    import trimesh
    from pathlib import Path
    from backend.layout_renderer import FURNITURE_CATALOG, build_initial_layout_3d
    from backend.volumetric_3d import build_volumetric_3d_payload

    door_path = Path(__file__).resolve().parent.parent / "frontend" / "models" / "door.glb"
    assert door_path.is_file()
    door_mesh = trimesh.load(str(door_path))
    assert abs(float(door_mesh.bounds[0][1])) < 0.02

    assert any(entry["kind"] == "door" for entry in FURNITURE_CATALOG)
    l3d = build_initial_layout_3d(None, {"width_m": 3.0, "length_m": 4.2, "ceiling_h": 2.7, "door_wall": "Запад (Слева)"})
    doors = [it for it in l3d["items"] if it["kind"] == "door"]
    assert len(doors) == 1
    assert doors[0]["x_m"] == 0.0 and doors[0]["rot_deg"] == 90.0

    # Дедупликация одинаковых предметов across 2 ракурсов + catalog_glb по умолчанию (use_triposr=False)
    img = Image.new("RGB", (640, 480), (205, 195, 180))
    depth = Image.new("L", (640, 480), 140)
    zones = [
        {"id": "s0", "label": "Диван прямой", "view_idx": 0, "bbox_norm": [0.25, 0.45, 0.72, 0.85]},
        {"id": "s1", "label": "Диван прямой", "view_idx": 1, "bbox_norm": [0.25, 0.45, 0.72, 0.85]},
    ]
    p_cat = build_volumetric_3d_payload(
        layout_spec={"width_m": 3.0, "length_m": 4.2, "height_m": 2.7},
        views=[
            {"view_idx": 0, "image": img, "depth": depth, "camera_pose": {"x_m": 1.5, "y_m": 1.45, "z_m": 3.6, "yaw_deg": 0.0, "pitch_deg": -4.0, "fov_deg": 58.0}},
            {"view_idx": 1, "image": img, "depth": depth, "camera_pose": {"x_m": 1.5, "y_m": 1.45, "z_m": 3.6, "yaw_deg": 4.0, "pitch_deg": -4.0, "fov_deg": 58.0}},
        ],
        selectable_zones=zones,
        allow_depth_model=False,
        allow_solid_3d=True,
        use_triposr=False,
    )
    assert p_cat["solid_3d"]["object_count"] == 1
    obj0 = p_cat["volumetric_views"][0]["solid_objects"][0]
    assert obj0["mesh_source"] == "catalog_glb"
    assert obj0["catalog_kind"] == "sofa"

    client = TestClient(backend_main.app)
    s3 = client.get("/scene3d.js").text
    html = client.get("/").text
    app_js = client.get("/app.js").text
    for tok in ("_withFrozenOrbit", "_snapDoorItemToWall", "_getEffectiveHalfExtents"):
        assert tok in s3
    assert "layout-cam-mode" in html and "vol-use-triposr" in html
    assert "use_triposr=" in app_js and "camera_mode:" in app_js


def test_block2_expanded_33_glb_catalog_and_ip_adapter_pipeline(tmp_path, monkeypatch):
    """Проверяет 33 детальные .glb-модели (включая plant с accent_foliage), защиту акцентов и IP-Adapter стиль между ракурсами."""
    import trimesh
    from pathlib import Path
    from backend.layout_renderer import FURNITURE_CATALOG
    from modules import local_render_engine as lre

    models_dir = Path(__file__).resolve().parent.parent / "frontend" / "models"
    assert len(FURNITURE_CATALOG) >= 33
    for entry in FURNITURE_CATALOG:
        p = models_dir / f"{entry['kind']}.glb"
        assert p.is_file(), f"Отсутствует модель {p}"

    plant_sc = trimesh.load(str(models_dir / "plant.glb"))
    assert "accent_foliage" in plant_sc.geometry, "plant.glb должен разделять крону accent_foliage и горшок body"
    assert "body" in plant_sc.geometry

    # Проверяем передачу style_ref_image для View 1..N в generate_design_variants (и 0-й ракурс без него)
    seen_refs = []

    def fake_design(source_image, prompt_en, negative_en, seed=42, soft_depth_map=None, arch_lines_map=None, style_ref_image=None, **kw):
        seen_refs.append((seed, style_ref_image is not None))
        col = (200, 180, 150) if style_ref_image is None else (195, 175, 145)
        return Image.new("RGB", source_image.size, col), soft_depth_map, arch_lines_map

    monkeypatch.setattr(lre, "design_room_from_photo", fake_design)
    monkeypatch.setattr(lre, "_compute_structural_depth_map", lambda im: Image.new("RGB", im.size, (128, 128, 128)))
    monkeypatch.setattr(lre, "_compute_architectural_lines", lambda im: Image.new("RGB", im.size, (0, 0, 0)))

    imgs = [Image.new("RGB", (512, 384), (100 + i * 20, 100, 100)) for i in range(3)]
    res = lre.generate_design_variants(
        source_image=imgs,
        styles=["Прованс (French Country)"],
        room_type="Гостиная",
        engine="sdxl",
    )
    assert len(res) == 1 and len(res[0]["views"]) == 3
    assert seen_refs[0][1] is False
    assert seen_refs[1][1] is True and seen_refs[2][1] is True

    # Проверяем также API /render-from-layout круговой 360° (View 0 без ref, Views 1..2 с style_ref_image от View 0)
    api_refs = []
    test_store = backend_main.SessionStore(media_root=str(tmp_path / "ip_media"))
    monkeypatch.setattr(backend_main, "store", test_store)
    monkeypatch.setattr(
        backend_main,
        "design_room_from_photo",
        lambda source_image, prompt_en, negative_en, soft_depth_map=None, arch_lines_map=None, style_ref_image=None, **kw: (
            api_refs.append(style_ref_image is not None) or Image.new("RGB", source_image.size, (190, 175, 155)),
            soft_depth_map,
            arch_lines_map,
        ),
    )
    client = TestClient(backend_main.app)
    sid = client.post("/api/sessions").json()["session_id"]
    l3d = client.get(f"/api/sessions/{sid}/layout-3d").json()["layout_3d"]
    r_360 = client.post(
        f"/api/sessions/{sid}/render-from-layout",
        json={
            "layout_3d": l3d,
            "styles": ["Скандинавский (Scandi)"],
            "use_detector": False,
            "extra_views": [{"angle_deg": 90.0}, {"angle_deg": 180.0}],
        },
    )
    assert r_360.status_code == 200
    assert api_refs == [False, True, True]
    assert lre.is_ip_adapter_cached() in (True, False)
    s3 = client.get("/scene3d.js").text
    assert "sampleItemMaterialFromProj" in s3 and "accent_" in s3


def test_block3_vggt_alignment_fallback_and_6view_projector(monkeypatch, tmp_path):
    """Блок 3: каноническая 3D-калибровка VGGT (позы камер, метрический масштаб, глубина), фолбэк и 6 проекторов."""
    import numpy as np
    from PIL import Image
    from fastapi.testclient import TestClient
    from backend import main as backend_main
    from backend.volumetric_3d import build_volumetric_3d_payload
    from modules.vggt_reconstructor import align_vggt_world_to_room, reconstruct_multiview_geometry

    # 1. Прямая математическая проверка align_vggt_world_to_room на двух ортогональных камерах
    # Камера 0 смотрит вдоль +Z мира, камера 1 повернута на +90° вправо (смотрит вдоль +X)
    r0 = np.eye(3, dtype=np.float64)
    # R_cam1_from_world: world(+X) -> cam_fwd(+Z), world(+Z) -> cam_left(-X)
    r1 = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    c0 = np.array([0.0, 0.0, -1.5], dtype=np.float64)
    c1 = np.array([-1.2, 0.0, 0.0], dtype=np.float64)
    ext = np.stack([
        np.hstack([r0, (-r0 @ c0)[:, None]]),
        np.hstack([r1, (-r1 @ c1)[:, None]]),
    ], axis=0)
    k = np.array([[200.0, 0.0, 112.0], [0.0, 200.0, 84.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    intr = np.stack([k, k], axis=0)

    # Генерируем синтетическое 3D-облако комнаты (3.6 x 4.8 x 2.7 в условном масштабе)
    xs, ys, zs = np.meshgrid(np.linspace(-1.8, 1.8, 12), np.linspace(-1.5, 1.2, 10), np.linspace(-2.4, 2.4, 12))
    box_pts = np.stack([xs.ravel(), -ys.ravel(), zs.ravel()], axis=1)[:168 * 112]
    # Перенесём в [S, H=24, W=28, 3]
    grid_x, grid_y = np.meshgrid(np.linspace(-1.8, 1.8, 28), np.linspace(-1.2, 1.5, 24))
    pts = np.zeros((2, 24, 28, 3), dtype=np.float64)
    pts[0, :, :, 0] = grid_x
    pts[0, :, :, 1] = grid_y
    pts[0, :, :, 2] = 2.2
    pts[1, :, :, 0] = 1.6
    pts[1, :, :, 1] = grid_y
    pts[1, :, :, 2] = grid_x
    conf = np.ones((2, 24, 28), dtype=np.float64) * 2.5
    dep = np.stack([np.full((24, 28), 2.5), np.full((24, 28), 3.5)], axis=0)

    aligned = align_vggt_world_to_room(
        extrinsics=ext,
        intrinsics=intr,
        world_points=pts,
        world_conf=conf,
        depth_maps=dep,
        user_dims={"width_m": 3.6, "length_m": 4.8, "height_m": 2.7},
        image_sizes=[(640, 480), (640, 480)],
        vggt_hw=(168, 224),
    )
    assert aligned["source"] == "vggt_1b"
    assert len(aligned["camera_poses"]) == 2
    assert abs(aligned["camera_poses"][0]["yaw_deg"]) < 10.0
    assert 75.0 <= aligned["camera_poses"][1]["yaw_deg"] <= 105.0
    assert aligned["depth_images"][0].size == (640, 480)
    # Ракурс 0 ближе (dep=2.5) -> значение disparity выше (ярче), чем у ракурса 1 (dep=3.5)
    assert np.mean(aligned["depth_images"][0]) > np.mean(aligned["depth_images"][1])

    # 2. Фолбэк reconstruct_multiview_geometry при allow_model=False
    src_imgs = [Image.new("RGB", (480, 360), (140 + i * 25, 130, 120)) for i in range(6)]
    fb = reconstruct_multiview_geometry(src_imgs, user_dims={"width_m": 3.2, "length_m": 4.4, "height_m": 2.7}, allow_model=False)
    assert fb["source"] == "heuristic_fallback"
    assert len(fb["camera_poses"]) == 6

    views_in = [{"view_idx": i, "image": im} for i, im in enumerate(src_imgs)]
    payload = build_volumetric_3d_payload(
        layout_spec={"width_m": 3.2, "length_m": 4.4, "height_m": 2.7},
        views=views_in,
        allow_depth_model=False,
        source_images=src_imgs,
    )
    assert len(payload["volumetric_views"]) == 6
    assert all(isinstance(vv.get("camera_pose"), dict) for vv in payload["volumetric_views"])
    assert payload["solid_3d"]["views_with_pose"] == 6

    # 3. API + Frontend проверки (6 проекторов в scene3d.js, статус VGGT в app.js)
    test_store = backend_main.SessionStore(media_root=str(tmp_path / "b3_media"))
    monkeypatch.setattr(backend_main, "store", test_store)
    client = TestClient(backend_main.app)
    s3 = client.get("/scene3d.js").text
    assert "uActive5" in s3 and "maxProj" in s3
    ap = client.get("/app.js").text
    assert "vggt_source" in ap


def test_stage1_auto_dims_estimation_and_optional_room_type(monkeypatch, tmp_path):
    """Этап 1: авто-габариты из медиа без зажатия 2.4м, универсальный OWL-ViT и опциональный «Тип помещения»."""
    import io
    import numpy as np
    from PIL import Image
    from fastapi.testclient import TestClient
    from backend import main as backend_main
    from modules.ai_architect import DEFAULT_ROOM_TYPE, build_style_prompt
    from modules import render_inspector as ri
    from modules.vggt_reconstructor import align_vggt_world_to_room

    # 1. VGGT auto_dims=True не зажимает широкую комнату в старый дефолт 2.4 x 1.45 = 3.48 м
    r0 = np.eye(3, dtype=np.float64)
    c0 = np.array([0.0, 0.0, -2.0], dtype=np.float64)
    c1 = np.array([1.0, 0.0, -2.0], dtype=np.float64)
    ext = np.stack([np.hstack([r0, (-r0 @ c0)[:, None]]), np.hstack([r0, (-r0 @ c1)[:, None]])], axis=0)
    k = np.array([[200.0, 0.0, 112.0], [0.0, 200.0, 84.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    intr = np.stack([k, k], axis=0)
    gx, gy = np.meshgrid(np.linspace(-2.5, 2.5, 28), np.linspace(-1.45, 1.25, 24))
    pts = np.zeros((2, 24, 28, 3), dtype=np.float64)
    pts[0, :, :, 0], pts[0, :, :, 1], pts[0, :, :, 2] = gx, gy, 2.5
    pts[1, :, :, 0], pts[1, :, :, 1], pts[1, :, :, 2] = gx, gy, -2.5
    conf = np.ones((2, 24, 28), dtype=np.float64) * 3.0
    dep = np.full((2, 24, 28), 3.0, dtype=np.float64)

    aligned = align_vggt_world_to_room(
        extrinsics=ext,
        intrinsics=intr,
        world_points=pts,
        world_conf=conf,
        depth_maps=dep,
        user_dims={"width_m": 2.4, "length_m": 4.5, "height_m": 2.7},
        auto_dims=True,
    )
    assert aligned["room_dims"]["width_m"] >= 4.2

    # 2. «✨ Авто» тип помещения не навязывает балконную мебель в промпте и использует универсальный детектор
    p_auto, _ = build_style_prompt(style="Скандинавский (Scandi)", room_type=DEFAULT_ROOM_TYPE, mode="full_design")
    assert "balcony" not in p_auto.lower()

    seen_queries = {}

    def fake_detector(img, candidate_labels, threshold=0.11):
        seen_queries["labels"] = candidate_labels
        return []

    monkeypatch.setattr(ri, "_get_detector", lambda: fake_detector)
    ri.detect_objects_in_images([Image.new("RGB", (200, 150), (180, 180, 180))], room_type=DEFAULT_ROOM_TYPE, use_detector=True)
    assert "bed" in seen_queries["labels"] and "kitchen cabinet" in seen_queries["labels"] and "sofa" in seen_queries["labels"]

    # Смета учитывает переданную высоту потолка (не константу 2.7)
    rows_low, tot_low = ri.build_variant_estimate([], "Скандинавский (Scandi)", DEFAULT_ROOM_TYPE, "Стандарт", 4.0, 5.0, False, height_m=2.5)
    rows_high, tot_high = ri.build_variant_estimate([], "Скандинавский (Scandi)", DEFAULT_ROOM_TYPE, "Стандарт", 4.0, 5.0, False, height_m=3.6)
    assert tot_high > tot_low
    assert rows_low[0]["size"] != rows_high[0]["size"]

    # 3. API /estimate-dimensions и UI элементы авто-габаритов + дефолтный тип помещения
    test_store = backend_main.SessionStore(media_root=str(tmp_path / "st1_media"))
    monkeypatch.setattr(backend_main, "store", test_store)
    client = TestClient(backend_main.app)
    sid = client.post("/api/sessions").json()["session_id"]

    buf = io.BytesIO()
    Image.new("RGB", (320, 240), (200, 190, 180)).save(buf, format="PNG")
    buf.seek(0)
    assert client.post(f"/api/sessions/{sid}/media/photos", files=[("files", ("p1.png", buf, "image/png"))]).status_code == 200

    est_res = client.post(f"/api/sessions/{sid}/estimate-dimensions", json={"use_model": False})
    assert est_res.status_code == 200
    assert "room_dims" in est_res.json()

    html = client.get("/").text
    assert "auto-dims-toggle" in html and "btn-estimate-dims" in html and "✨ Авто (определить по фото и тексту)" in html
    ap = client.get("/app.js").text
    assert "estimate-dimensions" in ap and "syncRoomDimsFromConfig" in ap


def test_stage2_photo_3d_catalog_dedup_and_projective_material():
    """Проверяет Stage 2: каталожное сопоставление, клампы, кросс-категорийную 3D-дедупликацию и проекционные материалы в scene3d.js."""
    import math
    import backend.volumetric_3d as v3d
    import modules.object_3d_gen as o3d

    # 1. Новые категории маппятся на реальные catalog_kind, а не выпадают в серые коробки
    assert o3d._CATALOG_KIND_BY_CATEGORY.get("bookshelf") == "bookshelf"
    assert o3d._CATALOG_KIND_BY_CATEGORY.get("pouf") == "pouf"
    assert o3d._CATALOG_KIND_BY_CATEGORY.get("desk") == "desk"
    assert o3d._CATALOG_KIND_BY_CATEGORY.get("wardrobe_sliding") == "wardrobe_sliding"
    assert o3d._CATALOG_KIND_BY_CATEGORY.get("kitchen_island") == "kitchen_island"
    assert o3d._CATALOG_KIND_BY_CATEGORY.get("arc_lamp") == "arc_lamp"
    assert o3d._CATALOG_KIND_BY_CATEGORY.get("chandelier") == "chandelier"

    assert o3d._infer_category("Книжный стеллаж") == "bookshelf"
    assert o3d._infer_category("Мягкий пуфик") == "pouf"
    assert o3d._infer_category("Письменный стол") == "desk"
    assert o3d._infer_category("Шкаф-купе") == "wardrobe_sliding"

    # 2. Шторы / картины / душевые / ковры / зеркала / ТВ исключены из тяжёлых 3D-коробок
    for label in ("curtains", "Шторы у окна", "wall painting", "area rug", "glass shower", "mirror", "television"):
        assert o3d._is_surface_or_exterior({"label": label, "id": "z1"}) is True

    # 3. Клампы габаритов и безопасная дистанция от линзы камеры (>= 0.90м)
    depth_near = Image.new("L", (160, 120), 250)  # максимально близко к камере
    placed = o3d._place_object_in_room(
        bbox_norm=[0.25, 0.20, 0.75, 0.92],
        depth_img=depth_near,
        layout_spec={"width_m": 4.2, "length_m": 5.2, "height_m": 2.7},
        camera_pose={"cam_pos": [2.1, 1.45, 0.7], "yaw_deg": 0.0, "pitch_deg": 0.0, "fov_deg": 68.0},
        category="cabinet",
        img_aspect=1.33,
    )
    assert placed["d_m"] <= 0.66
    cam_dist_xz = math.hypot(placed["x_m"] - 2.1, placed["y_m"] - 0.7)
    assert cam_dist_xz >= 0.85

    # 4. Неизвестные категории ("furniture") не порождают серых заглушек при use_triposr=False
    img = Image.new("RGB", (320, 240), (190, 180, 170))
    zones = [
        {"id": "z_unk", "label": "декор абстракция", "bbox_norm": [0.3, 0.3, 0.6, 0.7], "view_idx": 0},
        {"id": "z_sofa", "label": "диван", "bbox_norm": [0.15, 0.45, 0.70, 0.88], "view_idx": 0},
    ]
    objs = o3d.build_solid_3d_objects_for_view(
        pil_img=img,
        render_depth=Image.new("L", (320, 240), 140),
        selectable_zones=zones,
        layout_spec={"width_m": 3.8, "length_m": 4.6, "height_m": 2.7},
        view_idx=0,
        allow_model=False,
        use_triposr=False,
    )
    assert len(objs) == 1
    assert objs[0]["category"] == "sofa"
    assert objs[0]["catalog_kind"] == "sofa"

    # 5. Кросс-ракурсная AABB 3D-дедупликация объединяет overlap сопоставимых объектов даже при разных категориях
    existing = [
        {"category": "cabinet", "view_idx": 0, "x_m": 2.0, "y_m": 2.5, "z_base_m": 0.0, "w_m": 1.2, "d_m": 0.55, "h_m": 2.1, "rot_deg": 0.0}
    ]
    dup_bookshelf = {"category": "bookshelf", "view_idx": 1, "x_m": 2.15, "y_m": 2.58, "z_base_m": 0.0, "w_m": 1.0, "d_m": 0.42, "h_m": 2.0, "rot_deg": 0.0}
    far_chair = {"category": "armchair", "view_idx": 1, "x_m": 0.8, "y_m": 1.0, "z_base_m": 0.0, "w_m": 0.8, "d_m": 0.8, "h_m": 0.85, "rot_deg": 0.0}
    assert v3d._is_duplicate_solid_object(dup_bookshelf, existing) is True
    assert v3d._is_duplicate_solid_object(far_chair, existing) is False

    # 6. Фронтенд применяет проекционный материал к photoFurnitureGroups через общий хелпер
    client = TestClient(backend_main.app)
    s3d = client.get("/scene3d.js").text
    assert "applyProjectiveGroupMaterial" in s3d
    assert "photoFurnitureGroups" in s3d


def test_stage3_layout_single_shader_cushion_rug_and_wall_fix():
    """Проверяет Stage 3: устранение белых пятен на ковре/подушках, перетемнённых стен и z-fighting ковра."""
    client = TestClient(backend_main.app)
    s3d = client.get("/scene3d.js").text

    # 1. Разделение visMask и веса w в шейдере (скользящие горизонтальные подушки/ковёр не белеют при 1 ракурсе)
    assert "void accumProj(" in s3d
    assert "maxVis = max(maxVis, visMask);" in s3d
    assert "float blend = clamp(maxVis * uProjStrength, 0.0, 1.0);" in s3d

    # 2. Стены и пол не перемножают текстуру и hex дважды
    assert 'baseColor: ud.baseTex ? "#ffffff" : ud.baseColor' in s3d

    # 3. accent_cushion и ковёр (rug) наследуют текстуру/цвет рендера вместо белого vertex color
    assert "const isCushionOrRug = partName.includes(\"cushion\") || itemKind === \"rug\";" in s3d
    assert "const isAccent = partName.startsWith(\"accent_\") && !isCushionOrRug;" in s3d
    assert "&& !isCushionOrRug" in s3d

    # 4. Лёгкий подъём ковра от z-fighting с полом
    assert 'item.kind === "rug" ? 0.004' in s3d


def test_stage4_circular_360_camera_rig_harmonization_and_blend(tmp_path, monkeypatch):
    """Проверяет Stage 4: диагональные чистые камеры 360°, гармонизацию цвета ракурсов и многокамерный блендинг."""
    import numpy as np

    # 1. Цвето-световая гармонизация круговых кадров к базовому ракурсу 0
    ref = Image.new("RGB", (128, 96), (170, 140, 110))
    cold_dark = Image.new("RGB", (128, 96), (80, 95, 130))
    harm = backend_main._harmonize_circular_view_lighting(cold_dark, ref)
    arr_in = np.array(cold_dark, dtype=np.float32)
    arr_out = np.array(harm, dtype=np.float32)
    assert arr_out[..., 0].mean() > arr_in[..., 0].mean() + 15.0  # сблизилась по теплу и яркости к ref

    # 2. Круговой render-from-layout держит единый сид, ip_adapter_scale=0.58 и консистентность промпта
    seen_calls = []

    def fake_design(source_image, prompt_en, negative_en, seed, **kw):
        seen_calls.append({"seed": seed, "prompt": prompt_en, "ip": kw.get("ip_adapter_scale"), "size": source_image.size})
        col = (170, 145, 120) if len(seen_calls) == 1 else (90, 110, 145)
        out = Image.new("RGB", source_image.size, col)
        return out, Image.new("L", source_image.size, 128), Image.new("L", source_image.size, 0)

    monkeypatch.setattr(backend_main, "design_room_from_photo", fake_design)
    test_store = backend_main.SessionStore(media_root=str(tmp_path / "st4_media"))
    monkeypatch.setattr(backend_main, "store", test_store)
    client = TestClient(backend_main.app)
    sid = client.post("/api/sessions").json()["session_id"]

    res = client.post(
        f"/api/sessions/{sid}/render-from-layout",
        json={
            "layout_3d": {"width_m": 3.2, "length_m": 4.4, "height_m": 2.7, "window_wall": "Сверху (Север)", "door_wall": "Снизу (Юг)", "items": []},
            "camera_pose": {"x_m": 0.45, "y_m": 1.44, "z_m": 3.9, "yaw_deg": -25, "pitch_deg": -5, "fov_deg": 68},
            "extra_views": [
                {"angle_deg": 35, "fov_v_deg": 68, "camera_pose": {"x_m": 2.7, "y_m": 1.44, "z_m": 3.9, "yaw_deg": 25, "pitch_deg": -5, "fov_deg": 68}},
                {"angle_deg": 145, "fov_v_deg": 68, "camera_pose": {"x_m": 2.7, "y_m": 1.44, "z_m": 0.5, "yaw_deg": 145, "pitch_deg": -5, "fov_deg": 68}},
            ],
            "styles": ["Mid-Century Modern"],
            "engine": "sd15",
            "seed": 777,
        },
    )
    assert res.status_code == 200
    assert len(seen_calls) == 3
    assert all(c["seed"] == 777 for c in seen_calls)
    assert seen_calls[1]["ip"] == 0.32 and seen_calls[2]["ip"] == 0.32
    assert seen_calls[0]["size"] == (768, 512)
    assert "consistent room" in seen_calls[0]["prompt"]

    # 3. scene3d.js: диагональные приугловые камеры 360° + плавный бленд nearFade/depthFade
    s3d = client.get("/scene3d.js").text
    assert "isInsideFurniture" in s3d
    assert "rayClearance" in s3d
    assert "nearFade" in s3d and "depthFade" in s3d


def test_stageA_pbr_layout_scene_no_ghost_projection_and_flat_patch_picker():
    """Проверяет Этап А: чистая PBR-сцена расстановки (PMREM, bump, контактные тени, окно/плинтус) и выбор чистой стены без пересветов."""
    import numpy as np
    from modules.scene_layering import extract_clean_textures_from_bg

    # 1. Экстрактор фона избегает пересвеченного окна (250) и выбирает матовую тёплую стену (~150,120,90)
    img = Image.new("RGB", (320, 240), (155, 118, 86))
    arr = np.array(img, dtype=np.uint8)
    arr[25:120, 40:180] = (248, 248, 246)  # яркое окно в ROI стены
    arr[165:235, 60:260] = (176, 138, 98)  # пол
    floor_p, wall_p = extract_clean_textures_from_bg(Image.fromarray(arr))
    assert float(wall_p.mean()) < 220.0
    assert abs(float(floor_p[..., 0].mean()) - 176.0) < 12.0

    # 2. Фронтенд в режиме расстановки использует студийное PBR-освещение и разделяет стену/мебель без проекционных призраков
    client = TestClient(backend_main.app)
    s3d = client.get("/scene3d.js").text
    assert "_getInteriorStudioEnvMap" in s3d
    assert "_addArchitecturalPlinthAndWindow" in s3d
    assert "_sampleCleanPbrItemAppearance" in s3d
    assert "_addGroundContactShadow" in s3d
    assert "_ensureBoxUvs" in s3d
    assert "ACESFilmicToneMapping" in s3d


def test_stageB_vggt_dense_3d_and_ru_kind_zones(monkeypatch):
    """Проверяет Этап Б: фикс ru/kind/query в object_3d_gen, плотную геометрию VGGT (uint16 b64) и триангуляцию во фронтенде."""
    import base64
    import numpy as np
    import modules.object_3d_gen as o3d
    import modules.vggt_reconstructor as vr
    import backend.volumetric_3d as v3d

    # 1. Реальные зоны от render_inspector (ключи ru/kind/query БЕЗ ключа label) корректно строят объекты (фикс Скриншота 1)
    img = Image.new("RGB", (400, 300), (195, 180, 165))
    depth = Image.new("L", (400, 300), 140)
    inspector_zones = [
        {"id": "armchair_0", "query": "armchair", "kind": "armchair", "ru": "Кресло", "view_idx": 0, "bbox_norm": [0.15, 0.45, 0.45, 0.85]},
        {"id": "dresser_1", "query": "dresser", "kind": "dresser", "ru": "Комод", "view_idx": 0, "bbox_norm": [0.55, 0.40, 0.88, 0.86]},
        {"id": "rug_2", "query": "area rug", "kind": "rug", "ru": "Ковёр", "view_idx": 0, "bbox_norm": [0.20, 0.70, 0.80, 0.95]},
    ]
    objs = o3d.build_solid_3d_objects_for_view(
        pil_img=img,
        render_depth=depth,
        selectable_zones=inspector_zones,
        layout_spec={"width_m": 3.4, "length_m": 4.4, "height_m": 2.7},
        view_idx=0,
        allow_model=False,
        use_triposr=False,
    )
    assert len(objs) == 2
    assert {o["category"] for o in objs} == {"armchair", "dresser"}

    # 2. align_vggt_world_to_room экспортирует плотную 3D-сетку vggt_meshes в общих координатах комнаты
    ext = np.array([
        [[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 1.4], [0.0, 0.0, 1.0, 2.0], [0.0, 0.0, 0.0, 1.0]],
        [[0.0, 0.0, -1.0, 1.0], [0.0, -1.0, 0.0, 1.4], [1.0, 0.0, 0.0, 2.0], [0.0, 0.0, 0.0, 1.0]],
    ], dtype=np.float64)
    intr = np.broadcast_to(np.array([[380.0, 0.0, 259.0], [0.0, 380.0, 194.0], [0.0, 0.0, 1.0]]), (2, 3, 3)).copy()
    xs = np.linspace(-1.4, 1.4, 24)
    ys = np.linspace(-0.8, 1.9, 18)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.zeros((2, 18, 24, 3), dtype=np.float32)
    pts[0, ..., 0], pts[0, ..., 1], pts[0, ..., 2] = gx, gy, 1.8
    pts[1, ..., 0], pts[1, ..., 1], pts[1, ..., 2] = 1.6, gy, gx
    conf = np.full((2, 18, 24), 2.5, dtype=np.float32)
    dep = np.full((2, 18, 24), 2.4, dtype=np.float32)

    aligned = vr.align_vggt_world_to_room(ext, intr, pts, conf, dep, user_dims={"width_m": 3.4, "length_m": 4.4, "height_m": 2.7}, mesh_cols=32, mesh_rows=24)
    assert len(aligned["vggt_meshes"]) == 2
    m0 = aligned["vggt_meshes"][0]
    raw_u16 = np.frombuffer(base64.b64decode(m0["vggt_points_b64"]), dtype="<u2").reshape(24, 32, 3)
    assert raw_u16.shape == (24, 32, 3)
    assert len(base64.b64decode(m0["vggt_conf_b64"])) == 24 * 32

    # 3. volumetric_3d включает mode="vggt_dense_3d" при наличии плотной сетки VGGT
    monkeypatch.setattr("modules.vggt_reconstructor.reconstruct_multiview_geometry", lambda **kw: aligned)
    payload = v3d.build_volumetric_3d_payload(
        layout_spec={"width_m": 3.4, "length_m": 4.4, "height_m": 2.7},
        views=[{"view_idx": 0, "image": img}, {"view_idx": 1, "image": img}],
        selectable_zones=inspector_zones,
        allow_depth_model=False,
        allow_solid_3d=True,
    )
    assert payload["solid_3d"]["mode"] == "vggt_dense_3d"
    assert payload["solid_3d"]["vggt_mesh_views"] == 2
    assert payload["solid_3d"]["object_count"] >= 1

    # 4. Фронтенд содержит декодер и построитель плотной VGGT-сетки
    client = TestClient(backend_main.app)
    s3d = client.get("/scene3d.js").text
    ap = client.get("/app.js").text
    assert "decodeUint16B64" in s3d and "_buildDenseVggtViewMesh" in s3d
    assert "vggt_dense_3d" in ap and "Плотная 3D-геометрия VGGT" in ap


def test_stageC_triposr_fg_grabcut_island_and_taubin_cleanup():
    """Проверяет Этап В: очистку фоновых островков, GrabCut при отсутствии маски и удаление летающих огрызков/Таубин-сглаживание меша TripoSR."""
    import numpy as np
    import trimesh
    import modules.object_3d_gen as o3d

    # 1. Изолированный предмет без внешней маски отделяется от яркого фона (GrabCut / island filter)
    scene_im = Image.new("RGB", (240, 200), (235, 232, 226))
    arr = np.array(scene_im, dtype=np.uint8)
    arr[55:155, 70:170] = (92, 62, 38)  # тёмный деревянный предмет в центре
    fg_out = o3d._prepare_triposr_foreground(Image.fromarray(arr), None, [0.22, 0.20, 0.78, 0.85])
    assert fg_out is not None
    assert fg_out.mode == "RGB"

    # Фильтрация мелких фоновых островков при переданной маске
    noisy_mask = Image.new("L", (240, 200), 0)
    m_arr = np.array(noisy_mask, dtype=np.uint8)
    m_arr[60:150, 75:165] = 255  # основной предмет (8100 px)
    m_arr[10:15, 10:15] = 255    # мелкий оторванный кусок вне bbox (25 px)
    fg_masked = o3d._prepare_triposr_foreground(Image.fromarray(arr), Image.fromarray(m_arr), [0.25, 0.25, 0.75, 0.80])
    assert fg_masked is not None

    # 2. Удаление оторванных летающих треугольников + сглаживание Таубина + посадка на пол y=0
    main_box = trimesh.creation.icosphere(subdivisions=2, radius=0.45)
    tiny_scrap = trimesh.creation.box(extents=[0.04, 0.04, 0.04])
    tiny_scrap.apply_translation([2.5, 2.5, 2.5])  # летающий огрызок далеко от предмета
    dirty_mesh = trimesh.util.concatenate([main_box, tiny_scrap])

    cleaned = o3d._clean_and_smooth_triposr_mesh(dirty_mesh, target_w_m=0.85, target_h_m=0.80, target_d_m=0.85, taubin_iters=4)
    assert cleaned is not None
    assert len(cleaned.faces) == len(main_box.faces)  # огрызок удалён до масштабирования
    assert abs(float(cleaned.bounds[0][1])) < 0.02     # точно стоит на полу y=0
    assert float(cleaned.bounds[1][1]) < 0.90          # масштаб не испорчен летающим огрызком


def test_stage2_stop_endpoint_cancels_active_generation_and_unloads_models(tmp_path, monkeypatch):
    """Этап 2: проверяет /api/sessions/{sid}/stop во время активной генерации (499 + unload_all_models) и UI-кнопки."""
    import threading
    import time

    test_store = backend_main.SessionStore(media_root=str(tmp_path / "media_stop"))
    monkeypatch.setattr(backend_main, "store", test_store)

    unload_calls = []
    monkeypatch.setattr(
        backend_main,
        "unload_all_models",
        lambda include_aux=True: unload_calls.append(include_aux) or {"unloaded": True, "gpu": {"cuda": True, "free_gb": 7.6, "total_gb": 8.0}},
    )

    started_ev = threading.Event()
    gen_resp_holder = {}

    def _slow_cancellable_generate(source_image, styles, room_type, cancel_check=None, **kwargs):
        started_ev.set()
        for _ in range(100):
            if cancel_check is not None and cancel_check():
                raise backend_main.GenerationCancelledError("Остановлено в тесте")
            time.sleep(0.02)
        raise AssertionError("cancel_check не сработал")

    monkeypatch.setattr(backend_main, "generate_design_variants", _slow_cancellable_generate)

    client = TestClient(backend_main.app)
    sid = client.post("/api/sessions", json={}).json()["session_id"]

    # 1. Холостой /stop работает как очистка памяти без падений
    idle_stop = client.post(f"/api/sessions/{sid}/stop", json={"unload": True})
    assert idle_stop.status_code == 200
    assert idle_stop.json()["was_running"] is False
    assert idle_stop.json()["unloaded"] is True
    assert len(unload_calls) == 1

    # 2. Активная генерация прерывается через /stop, возвращает 499 и выгружает модели после выхода потока
    def _worker():
        gen_resp_holder["resp"] = client.post(
            f"/api/sessions/{sid}/generate",
            json={"styles": ["Скандинавский (Scandi)"], "use_uploaded_photos": False},
        )

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    assert started_ev.wait(timeout=3.0)

    stop_res = client.post(f"/api/sessions/{sid}/stop", json={"unload": True})
    th.join(timeout=5.0)

    assert stop_res.status_code == 200
    s_data = stop_res.json()
    assert s_data["stopped"] is True
    assert s_data["was_running"] is True
    assert s_data["finished_cleanly"] is True
    assert s_data["unloaded"] is True
    assert len(unload_calls) == 2
    assert gen_resp_holder["resp"].status_code == 499

    # 3. Проверяем наличие кнопок Стоп и AbortController во фронтенде
    html = client.get("/").text
    js = client.get("/app.js").text
    assert "btn-topbar-stop" in html and "btn-stop-sidebar" in html and "btn-stop-main" in html
    assert "stopOrUnloadGeneration" in js and "AbortController" in js


def test_stage3_dual_3d_scenes_preserved_and_switchable(tmp_path, monkeypatch):
    """Этап 3: проверяет раздельное хранение 3D из дизайна и 3D из расстановки и свободное переключение между ними."""
    test_store = backend_main.SessionStore(media_root=str(tmp_path / "media_dual3d"))
    monkeypatch.setattr(backend_main, "store", test_store)

    photo_design_img = Image.new("RGB", (320, 240), (210, 185, 150))
    layout_design_img = Image.new("RGB", (320, 240), (75, 115, 145))

    def _fake_generate(source_image, styles, room_type, **kwargs):
        return [{
            "style": styles[0],
            "image": photo_design_img,
            "before": source_image[0] if source_image else None,
            "prompt_en": "photo design scandi",
            "negative_en": "blurry",
            "elapsed": 0.2,
            "views": [{"view_idx": 0, "image": photo_design_img, "before": source_image[0] if source_image else None, "seed": 42}],
        }]

    def _fake_design_room_from_photo(**kwargs):
        sz = kwargs["source_image"].size
        return layout_design_img.resize(sz), Image.new("RGB", sz, (120, 120, 120)), Image.new("RGB", sz, (20, 20, 20))

    monkeypatch.setattr(backend_main, "generate_design_variants", _fake_generate)
    monkeypatch.setattr(backend_main, "design_room_from_photo", _fake_design_room_from_photo)
    monkeypatch.setattr(
        backend_main,
        "inspect_variant_renders",
        lambda **kwargs: {
            "detector_used": False,
            "detected_items": [],
            "exterior_zones": [],
            "selectable_zones": [],
            "total_rub": 120000,
            "total_str": "120 000 ₽",
            "estimate_rows": [],
            "layout_spec": {
                "width_m": 3.4,
                "length_m": 4.4,
                "height_m": 2.7,
                "window_wall": "Сверху (Север)",
                "door_wall": "Снизу (Юг)",
                "furniture": [],
            },
        },
    )

    client = TestClient(backend_main.app)
    sid = client.post("/api/sessions", json={}).json()["session_id"]

    # Загружаем фото и генерируем дизайн по фото
    up = client.post(
        f"/api/sessions/{sid}/media/photos",
        files=[("files", ("room.png", _make_png_bytes((200, 195, 190)), "image/png"))],
    )
    assert up.status_code == 200

    gen = client.post(
        f"/api/sessions/{sid}/generate",
        json={"styles": ["Скандинавский (Scandi)"], "use_detector": False, "auto_dims": False},
    )
    assert gen.status_code == 200
    g_data = gen.json()
    assert g_data["has_photo_3d"] is True
    assert g_data["has_layout_3d"] is False
    photo_url_before = g_data["variants"]["Скандинавский (Scandi)"]["image_url"]

    # Генерируем 3D-рендер по расстановке в том же стиле — вариант дизайна по фото НЕ должен затереться!
    l_req = {
        "layout_3d": {
            "width_m": 3.4,
            "length_m": 4.4,
            "height_m": 2.7,
            "window_wall": "Сверху (Север)",
            "door_wall": "Снизу (Юг)",
            "items": [],
        },
        "styles": ["Скандинавский (Scandi)"],
        "use_detector": False,
    }
    r_lay = client.post(f"/api/sessions/{sid}/render-from-layout", json=l_req)
    assert r_lay.status_code == 200
    l_data = r_lay.json()
    assert l_data["session"]["has_photo_3d"] is True
    assert l_data["session"]["has_layout_3d"] is True
    assert l_data["session"]["variants"]["Скандинавский (Scandi)"]["image_url"].split("?")[0] == photo_url_before.split("?")[0]
    assert "Скандинавский (Scandi)" in l_data["session"]["layout_variants"]

    # Свободно загружаем обе 3D-сцены через query-параметр scene_source
    p_layout = client.get(f"/api/sessions/{sid}/3d-payload?allow_depth_model=false&scene_source=layout")
    assert p_layout.status_code == 200
    pl_l = p_layout.json()
    assert pl_l["scene_source"] == "layout"
    assert pl_l["has_photo_3d"] is True
    assert pl_l["has_layout_3d"] is True

    p_photo = client.get(f"/api/sessions/{sid}/3d-payload?allow_depth_model=false&scene_source=photo")
    assert p_photo.status_code == 200
    pl_p = p_photo.json()
    assert pl_p["scene_source"] == "photo"
    assert pl_p["views"][0]["image_url"].startswith("data:image/")
    assert pl_p["views"][0]["image_url"] != pl_l["views"][0]["image_url"]

    # Перегенерация объекта в layout 3D не портит photo 3D
    monkeypatch.setattr(
        backend_main,
        "regenerate_object_in_view",
        lambda **kwargs: (Image.new("RGB", (320, 240), (30, 180, 90)), Image.new("RGB", (320, 240), (90, 90, 90))),
    )
    reg_l = client.post(
        f"/api/sessions/{sid}/regenerate-object",
        json={
            "style": "Скандинавский (Scandi)",
            "view_idx": 0,
            "prompt": "green velvet chair",
            "bbox_norm": [0.2, 0.2, 0.5, 0.5],
            "use_detector": False,
            "scene_source": "layout",
        },
    )
    assert reg_l.status_code == 200
    assert reg_l.json()["scene_source"] == "layout"
    p_photo_after = client.get(f"/api/sessions/{sid}/3d-payload?allow_depth_model=false&scene_source=photo").json()
    p_layout_after = client.get(f"/api/sessions/{sid}/3d-payload?allow_depth_model=false&scene_source=layout").json()
    assert p_photo_after["views"][0]["image_url"] == pl_p["views"][0]["image_url"]
    assert p_layout_after["views"][0]["image_url"] != pl_l["views"][0]["image_url"]

    # UI содержит кнопки переключения источников 3D-сцены
    html = client.get("/").text
    js = client.get("/app.js").text
    assert "btn-3d-src-photo" in html and "btn-3d-src-layout" in html
    assert "scene_source=" in js and "update3DSourceButtons" in js


def test_layout_3d_visual_parity_shader_and_no_phantom_window(monkeypatch):
    """Проверяет 1-в-1 визуальное соответствие 3D расстановки: точная проекция, отсечение призраков, без зебры/калейдоскопа/ложного окна."""
    import numpy as np
    from modules.scene_layering import extract_clean_textures_from_bg
    from modules.room_3d_viewer import _make_seamless_tile_data_url

    # 1. Экстрактор избегает глубокой тени угла (<48), выбирая реальную освещённую стену
    arr = np.full((240, 320, 3), 118, dtype=np.uint8)
    arr[25:125, 10:110] = (18, 12, 10)  # очень тёмный теневой угол
    arr[165:235, 60:260] = (140, 102, 72)
    _fl, wall_p = extract_clean_textures_from_bg(Image.fromarray(arr))
    assert float(wall_p.mean()) > 65.0

    # 2. Тороидальный тайл паркета не даёт 2x2-зеркального калейдоскопа (сохраняет единый Data URL формата JPEG)
    plank = np.zeros((64, 64, 3), dtype=np.uint8)
    plank[:, :32] = (145, 105, 70)
    plank[:, 32:] = (128, 92, 62)
    tile_url = _make_seamless_tile_data_url(plank, size=128, level_luma=False, soft_matte=False)
    assert tile_url.startswith("data:image/jpeg;base64,")

    # 3. Шейдер и сцена 3D расстановки используют 2048px буфер глубины, 4-соседнюю фильтрацию краёв и условное окно
    client = TestClient(backend_main.app)
    s3d = client.get("/scene3d.js").text
    for tok in (
        "decodeDepthDist",
        "uTexelStep",
        "uDepthEps",
        "depthRes = isLayoutRender ? 2048 : 1024",
        "showWindow = Boolean(extTex)",
        "out.patchTex = null",
    ):
        assert tok in s3d


def test_studio_polish_download_bundle_pdf_escape_cleanup_and_3d_hud(tmp_path, monkeypatch):
    """Проверяет пакетное скачивание дизайна (.zip), экранирование PDF, TTL-очистку runtime_media и Studio UX."""
    import io
    import time
    import zipfile
    from modules.pdf_generator import generate_project_pdf

    # 1. PDF генератор безопасно экранирует <, >, & в пользовательских полях
    pdf_bytes = generate_project_pdf(
        project_data={
            "room": "Лоджия <Юг & Солнце>",
            "width_m": 3.0,
            "length_m": 4.0,
            "area": 12.0,
            "style": "Лофт & Сканди <Custom>",
            "budget": "Стандарт & Оптимум",
            "light": "Яркий <День>",
            "wishes": "Котик & стол <120см>",
        },
        plan_data={
            "photo_diagnosis": "Стены > 2.5м & свет",
            "zoning_plan": ["Зона <отдыха> & чтение"],
            "colors": [{"name": "Дуб & Лён", "hex": "#C8A988", "role": "Пол <основной>"}],
            "materials": "Дуб & матовая краска <RAL>",
            "lighting": ["Тёплый свет <3000K> & бра"],
            "source": "Test & Architect",
        },
        after_img=Image.new("RGB", (240, 180), (190, 165, 130)),
    )
    assert pdf_bytes[:4] == b"%PDF"

    # 2. TTL-очистка удаляет старые папки и не трогает свежие/активные сессии
    media_root = tmp_path / "rt_media"
    test_store = backend_main.SessionStore(media_root=str(media_root))
    active_sess = test_store.create_session()
    stale_dir = media_root / "old_expired_sid"
    stale_dir.mkdir(parents=True, exist_ok=True)
    old_ts = time.time() - 72 * 3600
    os.utime(stale_dir, (old_ts, old_ts))
    removed = test_store.cleanup_old_sessions(max_age_hours=48.0)
    assert removed >= 1
    assert not stale_dir.exists()
    assert os.path.isdir(active_sess["media_dir"])

    # 3. /download-design возвращает валидный ZIP с рендером, планировкой, сметой CSV и PDF
    monkeypatch.setattr(backend_main, "store", test_store)
    active_sess["variants"]["Лофт"] = {
        "style": "Лофт",
        "image": Image.new("RGB", (240, 180), (160, 140, 120)),
        "before": Image.new("RGB", (240, 180), (120, 120, 120)),
        "views": [{"view_idx": 0, "image": Image.new("RGB", (240, 180), (160, 140, 120)), "seed": 42}],
        "inspection": {
            "layout_spec": {"width_m": 3.0, "length_m": 4.0, "height_m": 2.7, "window_wall": "Сверху (Север)", "door_wall": "Снизу (Юг)", "furniture": []},
            "estimate_rows": [{"item": "Диван", "size": "2.0x0.9", "source_tag": "Каталог", "price": "50 000 ₽", "is_total": False}],
        },
    }
    active_sess["active_variant_style"] = "Лофт"

    client = TestClient(backend_main.app)
    r_zip = client.get(f"/api/sessions/{active_sess['session_id']}/download-design")
    assert r_zip.status_code == 200
    assert "application/zip" in r_zip.headers.get("content-type", "")
    with zipfile.ZipFile(io.BytesIO(r_zip.content), "r") as zf:
        names = zf.namelist()
        assert any(n.startswith("renders/") and n.endswith(".png") for n in names)
        assert any(n.startswith("floorplan_") and n.endswith(".png") for n in names)
        assert any(n.startswith("estimate_") and n.endswith(".csv") for n in names)
        assert any(n.startswith("design_project_") and n.endswith(".pdf") for n in names)

    # 4. Проверка UI-обновлений (кнопки Скачать, шторка ДО/ПОСЛЕ, HUD/линейка/Undo, единый .btn-danger)
    html = client.get("/").text
    css = client.get("/styles.css").text
    js = client.get("/app.js").text
    s3d = client.get("/scene3d.js").text
    assert css.count(".btn-danger {") == 1
    for tok in ("btn-download-design-zip", "lightbox-split-btn", "lightbox-download-btn", "btn-export-csv", "btn-export-project", "scene3d-hud-float", "scene3d-ruler-pill", "palette-cats"):
        assert tok in html
    for tok in ("downloadFileClean", "downloadReadyDesignZip", "exportEstimateCsv", "exportProjectJson", "applyLightboxSplit"):
        assert tok in js
    for tok in ("undoLayoutStep", "duplicateSelectedItem", "applyRoomPreset", "syncRoomFromConfig", "updateWallDistanceRuler"):
        assert tok in s3d


def test_auto_dims_walls_and_visible_busy_overlays(tmp_path, monkeypatch):
    """Проверяет автоопределение окна/двери, dims_ready блокировку, TripoSR-диагностику и оверлеи прогресса."""
    import modules.render_inspector as ri
    from PIL import Image, ImageDraw
    from fastapi.testclient import TestClient
    import backend.main as backend_main
    from backend.session_store import SessionStore

    # 1. Изображение: яркое окно слева + тёмная прямоугольная дверь справа
    pil = Image.new("RGB", (240, 240), (140, 138, 132))
    draw = ImageDraw.Draw(pil)
    draw.rectangle([10, 40, 82, 145], fill=(250, 250, 250))
    draw.rectangle([175, 45, 222, 232], fill=(42, 32, 24), outline=(18, 14, 10), width=3)

    walls = ri.infer_window_and_door_walls_from_media(
        source_images=[pil],
        requested_window_wall="✨ Авто (по съёмке)",
        requested_door_wall="✨ Авто (по съёмке)",
    )
    assert walls["window_detected"] is True
    assert walls["window_wall"] == "Слева (Запад)"
    assert walls["door_detected"] is True
    assert walls["door_wall"] == "Справа (Восток)"

    # Без двери на кадре door_detected=False и не падает
    pil_no_door = Image.new("RGB", (240, 240), (140, 138, 132))
    ImageDraw.Draw(pil_no_door).rectangle([85, 35, 155, 135], fill=(250, 250, 250))
    walls_nodoor = ri.infer_window_and_door_walls_from_media([pil_no_door], "✨ Авто (по съёмке)", "✨ Авто (по съёмке)")
    assert walls_nodoor["window_wall"] == "Сверху (Север)"
    assert walls_nodoor["door_detected"] is False
    assert walls_nodoor["door_source"] == "unseen_default"

    # 2. API: сессия, загрузка фото сбрасывает dims_ready, estimate-dimensions открывает dims_ready + wall_info
    store = SessionStore(media_root=str(tmp_path / "m"))
    monkeypatch.setattr(backend_main, "store", store)
    client = TestClient(backend_main.app)

    sess = client.post("/api/sessions", json={}).json()
    sid = sess["session_id"]
    assert sess["config"]["window_wall"] == "✨ Авто (по съёмке)"

    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    buf.seek(0)
    up = client.post(f"/api/sessions/{sid}/media/photos", files=[("files", ("room.png", buf.getvalue(), "image/png"))])
    assert up.status_code == 200
    assert up.json()["config"]["dims_ready"] is False

    est = client.post(f"/api/sessions/{sid}/estimate-dimensions", json={"use_model": False})
    assert est.status_code == 200
    est_data = est.json()
    assert est_data["session"]["config"]["dims_ready"] is True
    assert est_data["wall_info"]["window_wall"] == "Слева (Запад)"

    # 3. Проверка 3d-payload диагностики TripoSR + UI элементов
    sess_obj = store.get_session(sid)
    sess_obj["variants"]["Сканди"] = {
        "style": "Сканди",
        "image": pil,
        "views": [{"view_idx": 0, "image": pil, "seed": 42}],
        "inspection": {"layout_spec": {"width_m": 3.2, "length_m": 4.2, "height_m": 2.7, "window_wall": "Слева (Запад)", "door_wall": "Справа (Восток)", "furniture": []}},
    }
    sess_obj["active_variant_style"] = "Сканди"
    p3d = client.get(f"/api/sessions/{sid}/3d-payload?allow_depth_model=false&use_triposr=true").json()
    assert p3d["solid_3d"]["triposr_requested"] is True
    assert "triposr_count" in p3d["solid_3d"] and "triposr_cached" in p3d["solid_3d"]

    html = client.get("/").text
    js = client.get("/app.js").text
    assert "workspace-progress-bar" in html and "scene3d-busy-overlay" in html and "editor-busy-overlay" in html
    assert "walls-auto-note" in html and "✨ Авто (по съёмке)" in html
    assert "estimateRoomDimensions(true)" in js and "updateRoomInputsLockState" in js
    assert "triposr_requested" in js and "isTripoToggle" in js


def test_portrait_exif_video_rotation_multiphoto_and_guided_camera(tmp_path, monkeypatch):
    """Проверяет EXIF-поворот портретного фото, поворот кадра видео, VGGT адаптацию >8 фото и Guided Camera UI."""
    from PIL import Image
    from fastapi.testclient import TestClient
    import numpy as np
    import backend.main as backend_main
    from backend.session_store import SessionStore
    import modules.video_processor as vp
    import modules.vggt_reconstructor as vggt

    # 1. EXIF Orientation = 6 (90 deg CW): 160x100 landscape raw -> 100x160 portrait after upload
    raw_img = Image.new("RGB", (160, 100), (180, 175, 170))
    exif = raw_img.getexif()
    exif[0x0112] = 6
    buf = io.BytesIO()
    raw_img.save(buf, format="JPEG", exif=exif.tobytes())
    buf.seek(0)

    store = SessionStore(media_root=str(tmp_path / "m2"))
    monkeypatch.setattr(backend_main, "store", store)
    client = TestClient(backend_main.app)
    sid = client.post("/api/sessions", json={}).json()["session_id"]

    up = client.post(
        f"/api/sessions/{sid}/media/photos",
        files=[("files", ("portrait_exif.jpg", buf.getvalue(), "image/jpeg"))],
    )
    assert up.status_code == 200
    m0 = up.json()["source_media"][0]
    assert m0["width"] == 100 and m0["height"] == 160

    # 2. Rotation metadata fallback for vertical video
    arr = np.zeros((100, 160, 3), dtype=np.uint8)
    rot90 = vp._rotate_bgr_by_meta(arr, 90.0)
    assert rot90.shape[:2] == (160, 100)

    # 3. VGGT adaptive resize for >8 photos (fits 8GB VRAM)
    pils_10 = [Image.new("RGB", (300, 480), (140, 140, 140)) for _ in range(10)]
    batch10, _ = vggt._preprocess_pils_for_vggt(pils_10, target_long_side=518, return_crop_boxes=True)
    assert batch10.shape[0] == 10
    assert max(batch10.shape[-2], batch10.shape[-1]) <= 392

    # 4. Guided Camera & extended frame counts in HTML/JS + guide tips
    guide = client.get("/api/guide").json()
    assert "15–25" in guide["video_tips"]["duration"]
    html = client.get("/").text
    js = client.get("/app.js").text
    for tok in ("camera-guide-modal", "btn-open-guided-camera", "btn-open-guided-video", "cam-orient-portrait", "guided-cam-ghost", 'value="12"'):
        assert tok in html
    for tok in ("openGuidedCamera", "captureGuidedPhoto", "toggleGuidedVideo", "commitGuidedCapture"):
        assert tok in js


def test_smart_photo_ordering_and_fast_vggt_flags(tmp_path, monkeypatch):
    """Проверяет автоупорядочивание перемешанных фото (EXIF + визуальное перекрытие) и build_full_depths=False."""
    from PIL import Image, ImageDraw
    from fastapi.testclient import TestClient
    import backend.main as backend_main
    from backend.session_store import SessionStore
    import modules.vggt_reconstructor as vr

    # 1. Перемешанный порядок с EXIF DateTimeOriginal должен восстановиться хронологически
    im_late = Image.new("RGB", (120, 90), (40, 80, 140))
    ex_late = im_late.getexif()
    ex_late[0x9003] = "2026:12:16 12:00:10"
    b_late = io.BytesIO()
    im_late.save(b_late, format="JPEG", exif=ex_late.tobytes())

    im_early = Image.new("RGB", (120, 90), (220, 200, 180))
    ex_early = im_early.getexif()
    ex_early[0x9003] = "2026:12:16 12:00:01"
    b_early = io.BytesIO()
    im_early.save(b_early, format="JPEG", exif=ex_early.tobytes())

    im_mid = Image.new("RGB", (120, 90), (140, 140, 130))
    ex_mid = im_mid.getexif()
    ex_mid[0x9003] = "2026:12:16 12:00:05"
    b_mid = io.BytesIO()
    im_mid.save(b_mid, format="JPEG", exif=ex_mid.tobytes())

    store = SessionStore(media_root=str(tmp_path / "ord_m"))
    monkeypatch.setattr(backend_main, "store", store)
    client = TestClient(backend_main.app)
    sid = client.post("/api/sessions", json={}).json()["session_id"]

    up = client.post(
        f"/api/sessions/{sid}/media/photos",
        files=[
            ("files", ("z_late.jpg", b_late.getvalue(), "image/jpeg")),
            ("files", ("a_early.jpg", b_early.getvalue(), "image/jpeg")),
            ("files", ("m_mid.jpg", b_mid.getvalue(), "image/jpeg")),
        ],
    )
    assert up.status_code == 200
    sess_obj = store.get_session(sid)
    # 1-й кадр должен стать самым ярким/ранним (im_early, ~200+ RGB)
    assert sess_obj["source_media"][0]["pil"].getpixel((10, 10))[0] > 190
    assert sess_obj["source_media"][2]["pil"].getpixel((10, 10))[2] > 110

    # 2. Визуальная цепочка без EXIF не падает и ставит самый яркий кадр первым
    p_dark = Image.new("RGB", (120, 90), (30, 30, 40))
    p_bright = Image.new("RGB", (120, 90), (235, 235, 240))
    p_mid = Image.new("RGB", (120, 90), (130, 130, 130))
    ordered = backend_main._sort_media_items_smart([
        {"orig_idx": 0, "exif_ts": "", "pil": p_dark, "cv_info": {"brightness_value": 32}},
        {"orig_idx": 1, "exif_ts": "", "pil": p_mid, "cv_info": {"brightness_value": 130}},
        {"orig_idx": 2, "exif_ts": "", "pil": p_bright, "cv_info": {"brightness_value": 236}},
    ])
    assert ordered[0]["orig_idx"] == 2

    # 3. build_full_depths=False пропускает тяжёлый ресайз, сохраняя позы и меши
    import numpy as np

    r0 = np.eye(3, dtype=np.float64)
    c0 = np.array([0.0, 0.0, -1.5], dtype=np.float64)
    ext = np.stack([np.hstack([r0, (-r0 @ c0)[:, None]]), np.hstack([r0, (-r0 @ c0)[:, None]])], axis=0)
    k = np.array([[200.0, 0.0, 112.0], [0.0, 200.0, 84.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pts = np.ones((2, 24, 28, 3), dtype=np.float64)
    conf = np.ones((2, 24, 28), dtype=np.float64) * 2.0
    dep = np.full((2, 24, 28), 2.5, dtype=np.float64)
    fast_al = vr.align_vggt_world_to_room(
        extrinsics=ext, intrinsics=np.stack([k, k], axis=0), world_points=pts, world_conf=conf,
        depth_maps=dep, image_sizes=[(1920, 2560), (1920, 2560)], vggt_hw=(168, 224), build_full_depths=False,
    )
    assert fast_al["depth_images"] == []
    assert len(fast_al["vggt_meshes"]) == 2
    assert len(fast_al["camera_poses"]) == 2


def test_offline_local_files_only_owlvit_cap_and_solid_photo_3d(monkeypatch):
    """Проверяет offline-first local_files_only для SAM2/SD, лимит 5 кадров для OWL-ViT и цельную 3D-коробку в scene3d.js."""
    import inspect
    import numpy as np
    from PIL import Image
    from fastapi.testclient import TestClient
    import backend.main as backend_main
    import modules.scene_layering as sl
    import modules.render_inspector as ri
    import modules.local_render_engine as lre

    # 1. local_files_only=True присутствует в SAM2/LaMa и local_render_engine
    sam_src = inspect.getsource(sl._get_sam2)
    lama_src = inspect.getsource(sl._get_lama)
    assert "local_files_only=True" in sam_src
    assert "local_files_only=True" in lama_src
    assert "local_files_only" in inspect.getsource(lre._get_raw_depth_map)

    # 2. OWL-ViT на 12 ракурсах сканирует до 8 репрезентативных кадров (для полноты сцены без полного 12-кадрового перегруза)
    call_count = {"n": 0}

    def fake_det(rgb, candidate_labels=None, threshold=0.1):
        call_count["n"] += 1
        return []

    monkeypatch.setattr(ri, "_get_detector", lambda: fake_det)
    imgs12 = [Image.new("RGB", (800, 600), (140, 140, 140)) for _ in range(12)]
    ri.detect_objects_in_images(imgs12, room_type="Гостиная", use_detector=True)
    assert call_count["n"] == 8

    # 3. Цвето-тональная гармонизация SD 1.5 сближает оттенки соседнего ракурса к опорному
    ref = Image.new("RGB", (96, 96), (210, 185, 155))
    cold = Image.new("RGB", (96, 96), (90, 110, 150))
    harm = lre._harmonize_sd15_view_to_ref(cold, ref, strength=0.45)
    assert float(np.array(harm)[..., 0].mean()) > float(np.array(cold)[..., 0].mean()) + 20.0

    # 4. scene3d.js использует твёрдую 3D-коробку + .glb (useDensePatchOverlay = false)
    client = TestClient(backend_main.app)
    s3d = client.get("/scene3d.js").text
    assert "const useDensePatchOverlay = false;" in s3d
    assert "viewsWithGlb" in s3d


def test_solid_3d_pouf_disambiguation_window_exclusion_and_reconcile():
    """Проверяет защиту от подмены пуфа кроватью, исключение светлой мебели на полу из окна и PBR-переключатель."""
    import numpy as np
    from PIL import Image, ImageDraw
    from fastapi.testclient import TestClient
    import backend.main as backend_main
    from modules import render_inspector as ri
    from modules.object_3d_gen import build_parametric_furniture_glb, reconcile_solid_objects_with_room
    from modules.vggt_reconstructor import align_vggt_world_to_room

    # 1. Светлый пуф внизу кадра не перебивает реальное левое окно
    pil = Image.new("RGB", (240, 240), (145, 142, 138))
    draw = ImageDraw.Draw(pil)
    draw.rectangle([0, 20, 42, 130], fill=(250, 250, 250))
    draw.rectangle([75, 148, 185, 239], fill=(246, 242, 236))
    walls = ri.infer_window_and_door_walls_from_media([pil], "✨ Авто (по съёмке)", "✨ Авто (по съёмке)")
    assert walls["window_wall"] == "Слева (Запад)"

    # 2. Разрешение конфликта bed vs beanbag chair на переднем плане
    orig_get_det = ri._get_detector
    try:
        def fake_det(_rgb, candidate_labels=None, threshold=0.11):
            return [
                {"label": "bed", "score": 0.115, "box": {"xmin": 80, "ymin": 150, "xmax": 220, "ymax": 295}},
                {"label": "beanbag chair", "score": 0.088, "box": {"xmin": 82, "ymin": 152, "xmax": 218, "ymax": 294}},
            ]

        ri._get_detector = lambda: fake_det
        fake_img = Image.new("RGB", (300, 300), (200, 195, 188))
        dets, used = ri.detect_objects_in_images([fake_img], room_type="Гостиная", use_detector=True)
        assert used is True
        assert dets and dets[0]["kind"] == "pouf"
    finally:
        ri._get_detector = orig_get_det

    # 3. Параметрический GLB пуфа и выравнивание объектов в комнате без наложений
    pouf_glb = build_parametric_furniture_glb("pouf", 0.90, 0.48, 0.90, "#efe4d8")
    assert pouf_glb[:4] == b"glTF"

    lspec = {
        "width_m": 2.6,
        "length_m": 3.2,
        "height_m": 2.7,
        "window_wall": "Слева (Запад)",
        "door_wall": "Справа (Восток)",
        "items": [
            {"id": "p0", "kind": "pouf", "x_m": 0.85, "y_m": 1.35, "w_m": 0.85, "d_m": 0.85, "h_m": 0.48, "rot_deg": 0.0},
            {"id": "c0", "kind": "cabinet", "x_m": 0.25, "y_m": 0.10, "w_m": 0.80, "d_m": 0.45, "h_m": 1.85, "rot_deg": 0.0},
        ],
    }
    views = [{
        "view_idx": 0,
        "solid_objects": [
            {"id": "s0", "category": "pouf", "x_m": 1.3, "y_m": 1.5, "w_m": 0.9, "d_m": 0.85, "h_m": 0.48, "rot_deg": 0.0},
            {"id": "s1", "category": "cabinet", "x_m": 1.3, "y_m": 1.5, "w_m": 0.8, "d_m": 0.45, "h_m": 1.85, "rot_deg": 0.0},
        ],
    }]
    reconcile_solid_objects_with_room(views, lspec)
    s0, s1 = views[0]["solid_objects"]
    assert abs(s0["x_m"] - s1["x_m"]) + abs(s0["y_m"] - s1["y_m"]) > 0.6

    # 4. Однофото VGGT не схлопывается в 2.0x2.0 м
    r0 = np.eye(3, dtype=np.float64)
    c0 = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    ext = np.hstack([r0, (-r0 @ c0)[:, None]])[None, ...]
    intr = np.array([[[220.0, 0.0, 84.0], [0.0, 220.0, 112.0], [0.0, 0.0, 1.0]]], dtype=np.float64)
    gx, gy = np.meshgrid(np.linspace(-0.7, 0.7, 20), np.linspace(-1.2, 1.2, 24))
    pts = np.zeros((1, 24, 20, 3), dtype=np.float64)
    pts[0, :, :, 0], pts[0, :, :, 1], pts[0, :, :, 2] = gx, gy, 0.8
    conf = np.ones((1, 24, 20), dtype=np.float64) * 3.0
    dep = np.full((1, 24, 20), 1.8, dtype=np.float64)
    al = align_vggt_world_to_room(ext, intr, pts, conf, dep, user_dims={"width_m": 2.4, "length_m": 3.0, "height_m": 2.7}, image_sizes=[(360, 480)], auto_dims=True)
    assert al["room_dims"]["width_m"] >= 2.3 and al["room_dims"]["length_m"] >= 2.6

    # 5. UI и scene3d.js содержат переключатель проекции фото и чистую PBR-ветку
    client = TestClient(backend_main.app)
    html = client.get("/").text
    s3d = client.get("/scene3d.js").text
    assert "vol-proj-overlay-toggle" in html
    assert "vol-proj-overlay-toggle" in s3d and "arch_door_0" in s3d


def test_design_to_technical_scene_to_3d_pipeline(tmp_path, monkeypatch):
    """Проверяет новый пайплайн: Сгенерированный дизайн -> Техническая сцена (без слепых пятен) -> Финальная 3D-сцена."""
    import io
    from PIL import Image
    from fastapi.testclient import TestClient
    import backend.main as backend_main
    from backend.session_store import SessionStore
    from modules import render_inspector as ri

    # 1. Тёмный кресло-мешок в нижней части кадра не превращается в кровать даже при небольшом отклике
    orig_get_det = ri._get_detector
    try:
        def fake_det_dark(_rgb, candidate_labels=None, threshold=0.11):
            return [
                {"label": "bed", "score": 0.112, "box": {"xmin": 65, "ymin": 155, "xmax": 225, "ymax": 296}},
                {"label": "beanbag chair", "score": 0.058, "box": {"xmin": 68, "ymin": 156, "xmax": 222, "ymax": 295}},
            ]

        ri._get_detector = lambda: fake_det_dark
        dets, used = ri.detect_objects_in_images([Image.new("RGB", (300, 300), (40, 40, 42))], room_type="Гостиная", use_detector=True)
        assert used is True
        assert dets and dets[0]["kind"] == "pouf"
    finally:
        ri._get_detector = orig_get_det

    # 2. Полный API цикл: upload (>1280px сжимается) -> generate -> auto layout_3d -> technical-scene -> 3d-payload
    test_store = SessionStore(media_root=str(tmp_path / "tech_media"))
    monkeypatch.setattr(backend_main, "store", test_store)
    monkeypatch.setattr(
        backend_main,
        "generate_design_variants",
        lambda **kwargs: [{
            "style": "Скандинавский (Scandi)",
            "image": Image.new("RGB", (360, 480), (210, 190, 165)),
            "before": Image.new("RGB", (360, 480), (140, 130, 120)),
            "views": [
                {"view_idx": 0, "angle_deg": 0.0, "image": Image.new("RGB", (360, 480), (210, 190, 165)), "seed": 42},
                {"view_idx": 1, "angle_deg": 90.0, "image": Image.new("RGB", (360, 480), (200, 185, 160)), "seed": 45},
            ],
            "prompt_en": "scandi room",
            "negative_en": "blurry",
            "elapsed": 0.1,
        }],
    )
    client = TestClient(backend_main.app)
    sid = client.post("/api/sessions", json={"room_type": "Гостиная", "width_m": 2.4, "length_m": 3.4}).json()["session_id"]

    buf = io.BytesIO()
    Image.new("RGB", (1920, 2560), (170, 155, 140)).save(buf, format="JPEG")
    up = client.post(f"/api/sessions/{sid}/media/photos", files=[("files", ("big.jpg", buf.getvalue(), "image/jpeg"))])
    assert up.status_code == 200
    assert up.json()["source_media"][0]["height"] == 1280

    gen = client.post(f"/api/sessions/{sid}/generate", json={"styles": ["Скандинавский (Scandi)"], "use_detector": False})
    assert gen.status_code == 200

    # Техническая сцена автоматически собрана без слепых пятен (дверь + люстра/объекты)
    l3d = client.get(f"/api/sessions/{sid}/layout-3d").json()["layout_3d"]
    assert l3d.get("source") == "technical_from_design"
    assert l3d.get("blind_spots_filled") is True
    assert any(it["kind"] == "door" for it in l3d["items"])
    assert any(it["kind"] == "chandelier" for it in l3d["items"])

    # Финальная 3D-сцена строится строго из техсцены
    p3d = client.get(f"/api/sessions/{sid}/3d-payload?scene_source=photo&allow_depth_model=false").json()
    assert p3d["solid_3d"]["mode"] == "technical_scene_3d"
    assert p3d["solid_3d"]["is_technical_scene"] is True
    assert p3d["solid_3d"]["vggt_source"] == "technical_scene"
    assert len(p3d["volumetric_views"]) == 4

    reb = client.post(f"/api/sessions/{sid}/technical-scene-from-design")
    assert reb.status_code == 200
    assert reb.json()["layout_3d"]["technical_ready"] is True

    html = client.get("/").text
    js = client.get("/app.js").text
    s3d = client.get("/scene3d.js").text
    assert "btn-rebuild-tech-scene" in html
    assert "syncLayoutFromServer" not in js and "ensureLayoutLoaded" in js
    assert "isTechnicalScene" in s3d and "technical_scene_3d" in s3d


def test_unified_technical_scene_textures_ceiling_elevation_and_workflow():
    """Проверяет единую техсцену: >8 объектов + декор стен, 2 режима текстур, высоту потолка/люстры и блокировку 3D-рендера до запуска."""
    from backend.layout_renderer import build_technical_scene_from_design, render_layout_control_maps
    from modules.render_inspector import build_variant_layout_spec
    from modules.room_3d_viewer import _extract_furniture_patch_texture, _extract_room_textures

    # 1. Экстракт патч-текстур мебели и дневного окна (не копируем тёмно-коричневую дверь в окно)
    pil_design = Image.new("RGB", (320, 240), (218, 212, 202))
    patch_url = _extract_furniture_patch_texture(pil_design, [0.2, 0.3, 0.7, 0.8])
    assert patch_url is not None and patch_url.startswith("data:image/jpeg;base64,")

    dark_fake_ext = Image.new("RGB", (320, 240), (70, 50, 35))
    rt = _extract_room_textures(
        [{"view_idx": 0, "image": dark_fake_ext}],
        selectable_zones=[{"is_exterior": True, "view_idx": 0, "bbox_norm": [0.1, 0.1, 0.5, 0.6]}],
    )
    assert rt.get("exterior_tex_url", "").startswith("data:image/jpeg;base64,")

    # 2. >8 объектов + настенный/оконный декор сохраняются в layout_spec с elevation_m
    detected = [
        {"id": "sofa_1", "kind": "sofa", "ru": "Диван", "dims_m": (2.0, 0.9), "place_2d": True, "zone": "wall", "view_idx": 0, "bbox_norm": [0.1, 0.4, 0.6, 0.9]},
        {"id": "table_1", "kind": "coffee_table", "ru": "Столик", "dims_m": (0.8, 0.5), "place_2d": True, "zone": "center", "view_idx": 0, "bbox_norm": [0.2, 0.5, 0.5, 0.8]},
        {"id": "desk_1", "kind": "desk", "ru": "Стол", "dims_m": (1.2, 0.6), "place_2d": True, "zone": "wall", "view_idx": 0, "bbox_norm": [0.5, 0.4, 0.9, 0.8]},
        {"id": "chair_1", "kind": "chair", "ru": "Стул", "dims_m": (0.55, 0.55), "place_2d": True, "zone": "center", "view_idx": 0, "bbox_norm": [0.6, 0.5, 0.8, 0.8]},
        {"id": "curt_1", "kind": "curtains", "ru": "Шторы", "dims_m": (1.8, 0.15), "place_2d": False, "zone": "window", "view_idx": 0, "bbox_norm": [0.1, 0.05, 0.4, 0.8]},
        {"id": "art_1", "kind": "art", "ru": "Картина", "dims_m": (0.8, 0.05), "place_2d": False, "zone": "wall", "view_idx": 0, "bbox_norm": [0.3, 0.15, 0.6, 0.4]},
    ]
    spec = build_variant_layout_spec(
        detected_items=detected,
        style="Скандинавский (Scandi)",
        room_type="Гостиная",
        width_m=4.2,
        length_m=4.8,
        window_wall="Сверху (Север)",
        door_wall="Снизу (Юг)",
        total_rub=150000,
        height_m=2.85,
    )
    kinds_spec = {it["kind"] for it in spec["items"]}
    assert "curtains" in kinds_spec and "wall_art" in kinds_spec
    art_it = next(it for it in spec["items"] if it["kind"] == "wall_art")
    assert art_it["elevation_m"] >= 1.0

    # 3. build_technical_scene_from_design выставляет texture_url, room_textures, tech_textures и elevation_m на люстру
    tech = build_technical_scene_from_design(
        layout_spec=spec,
        config={"width_m": 4.2, "length_m": 4.8, "ceiling_h": 2.85},
        design_views=[{"view_idx": 0, "image": pil_design}],
        selectable_zones=detected,
    )
    assert tech["texture_mode"] == "design"
    assert isinstance(tech.get("tech_textures"), dict) and tech["tech_textures"].get("wall_hex")
    chand = next(it for it in tech["items"] if it["kind"] == "chandelier")
    assert chand["elevation_m"] >= 2.1
    sofa_it = next(it for it in tech["items"] if it["kind"] == "sofa")
    assert sofa_it.get("texture_url", "").startswith("data:image/jpeg;base64,")

    # 4. ControlNet depth-карта учитывает высоту подвеса люстры под потолком
    pose = {"x_m": 2.1, "y_m": 1.35, "z_m": 4.4, "yaw_deg": 0.0, "pitch_deg": 12.0, "fov_deg": 68.0}
    _p1, depth_with_ch, _l1 = render_layout_control_maps(tech, pose, width_px=320, height_px=240)
    tech_no_ch = {**tech, "items": [it for it in tech["items"] if it["kind"] != "chandelier"]}
    _p2, depth_no_ch, _l2 = render_layout_control_maps(tech_no_ch, pose, width_px=320, height_px=240)
    import numpy as np
    diff = float(np.abs(np.array(depth_with_ch, dtype=np.float32) - np.array(depth_no_ch, dtype=np.float32)).mean())
    assert diff > 0.2

    # 5. API + UI контракты единой активной техсцены, 2 режимов текстур, высоты потолка и отсутствия креста 0x38bdf8
    client = TestClient(backend_main.app)
    html = client.get("/").text
    s3d = client.get("/scene3d.js").text
    assert 'data-3d-mode="constructor"' in html
    assert 'id="btn-mode-volumetric"' in html and "disabled" in html
    assert "tex-mode-bar" in html and "btn-tex-design" in html and "btn-tex-tech" in html
    assert "constructor-ceiling-h" in html and "constructor-ceiling-range" in html
    assert "0x38bdf8, 0x243044" not in s3d
    assert "setTextureMode" in s3d and "insp-elev" in s3d and "btn-snap-ceiling" in s3d


def test_ops_journal_zip_fast_vggt_curtain_extents_hq_models_and_styled_pbr():
    """Проверяет журнал операций + ZIP-экспорт, быстрый VGGT (<=4 кадр., без depth_head), поворот штор и /hq-models."""
    import io
    import inspect
    import zipfile
    from fastapi.testclient import TestClient
    import backend.main as backend_main
    import modules.vggt_reconstructor as vr

    # 1. Быстрый путь VGGT при build_full_depths=False ограничивает кадры <= 4 и пропускает depth_head
    vggt_src = inspect.getsource(vr.reconstruct_multiview_geometry)
    assert "eff_max_views = min(eff_max_views, 4)" in vggt_src
    assert "if build_full_depths else None" in vggt_src

    client = TestClient(backend_main.app)
    sid = client.post("/api/sessions", json={"room_type": "Гостиная"}).json()["session_id"]

    # 2. Журнал операций: клиентские записи + фильтрация + ZIP-экспорт + очистка
    c_res = client.post(
        f"/api/sessions/{sid}/logs/client",
        json={"stage": "ui_test", "message": "Тестовая ошибка UI", "level": "error", "duration_s": 0.42},
    )
    assert c_res.status_code == 200
    logs_res = client.get(f"/api/sessions/{sid}/logs?level=error")
    assert logs_res.status_code == 200
    entries = logs_res.json()["entries"]
    assert any(e["stage"] == "ui_test" and e["level"] == "error" for e in entries)

    z_res = client.get(f"/api/sessions/{sid}/logs/export.zip")
    assert z_res.status_code == 200
    with zipfile.ZipFile(io.BytesIO(z_res.content), "r") as zf:
        names = set(zf.namelist())
        assert {"operations.log", "operations_journal.json", "session_summary.json", "system_env.txt"}.issubset(names)

    del_res = client.delete(f"/api/sessions/{sid}/logs")
    assert del_res.status_code == 200

    # 3. /hq-models/{kind}.glb всегда отдаёт валидный glTF Binary (HQ из assets_hq или фолбэк из /models)
    hq_curt = client.get("/hq-models/curtains.glb")
    assert hq_curt.status_code == 200
    assert hq_curt.content[:4] == b"glTF"

    # 4. Фронтенд: универсальный _getEffectiveHalfExtents (не только для door), Styled Albedo + кнопка «Обновить 3D-рендер»
    html = client.get("/").text
    js = client.get("/app.js").text
    s3d = client.get("/scene3d.js").text
    assert "btn-open-logs" in html and "logs-modal" in html and "btn-logs-export-zip" in html
    assert "btn-back-to-tech-scene" in html and "reRenderFromCurrentLayout" in js
    assert 'if (item.kind !== "door")' not in s3d
    assert "_getStyledAlbedoTex" in s3d and "/hq-models/" in s3d and "isHqTexMesh" in s3d


def test_dynamic_lights_clean_layout_pbr_and_volumetric_editing():
    """Проверяет динамические источники света, чистый PBR в isLayoutRender, удаление GothicCabinet и полное редактирование в готовом 3D."""
    import numpy as np
    from fastapi.testclient import TestClient
    import backend.main as backend_main
    from backend.hq_assets_sync import CURATED_MODEL_CANDIDATES
    from modules.room_3d_viewer import _extract_room_textures

    assert "cabinet" not in CURATED_MODEL_CANDIDATES

    # Белая матовая внутренняя стена не должна перетягиваться в текстуру окна (включается дневной градиент неба)
    white_wall = Image.new("RGB", (240, 240), (242, 242, 240))
    rt = _extract_room_textures(
        [{"view_idx": 0, "image": white_wall}],
        selectable_zones=[{"is_exterior": True, "view_idx": 0, "bbox_norm": [0.1, 0.1, 0.8, 0.8]}],
    )
    assert rt.get("exterior_tex_url", "").startswith("data:image/jpeg;base64,")

    client = TestClient(backend_main.app)
    cat_kinds = {c["kind"] for c in client.get("/api/layout-catalog").json()["items"]}
    assert "light_spot" in cat_kinds
    spot_glb = client.get("/hq-models/light_spot.glb")
    assert spot_glb.status_code == 200 and spot_glb.content[:4] == b"glTF"

    # Проверка сохранения параметров динамического света на предмете в layout-3d
    sid = client.post("/api/sessions", json={"room_type": "Гостиная"}).json()["session_id"]
    save_res = client.post(
        f"/api/sessions/{sid}/layout-3d",
        json={
            "layout_3d": {
                "width_m": 3.5,
                "length_m": 4.2,
                "height_m": 2.7,
                "items": [{
                    "id": "spot_1",
                    "kind": "light_spot",
                    "label": "Спот",
                    "x_m": 1.2,
                    "y_m": 1.4,
                    "elevation_m": 2.45,
                    "w_m": 0.28,
                    "d_m": 0.28,
                    "h_m": 0.24,
                    "light_enabled": True,
                    "light_intensity": 2.1,
                    "light_color": "#ffd9a0",
                }],
            }
        },
    )
    assert save_res.status_code == 200
    saved_item = save_res.json()["layout_3d"]["items"][0]
    assert saved_item["light_enabled"] is True
    assert abs(saved_item["light_intensity"] - 2.1) < 1e-3
    assert saved_item["light_color"] == "#ffd9a0"

    html = client.get("/").text
    s3d = client.get("/scene3d.js").text
    assert "vol-dock-tabs" in html and "btn-vol-dock-edit" in html and "btn-vol-dock-ai" in html
    assert "scene-brightness-range" in html
    assert "if (!usePhotoProjOverlay)" in s3d
    assert "_attachFixtureLightToGroup" in s3d and "setVolDockMode" in s3d and "setSceneBrightness" in s3d
    assert "insp-light-on" in s3d and "insp-light-int" in s3d and "insp-light-col" in s3d


def test_optional_dims_progress_eta_angle_layout_hq_textures_and_fullscreen_3d(tmp_path, monkeypatch):
    """Проверяет: auto_dims=False по умолчанию, /progress + кэш оценки, привязку к angle_deg + авторасширение, HQ текстуры и полноэкранный 3D."""
    from fastapi.testclient import TestClient
    import backend.main as backend_main
    from backend.session_store import SessionStore
    import modules.render_inspector as ri

    test_store = SessionStore(media_root=str(tmp_path / "opt_media"))
    monkeypatch.setattr(backend_main, "store", test_store)
    client = TestClient(backend_main.app)

    # 1. Новая сессия стартует с auto_dims=False и открытыми для правки габаритами + /progress доступен
    sess = client.post("/api/sessions", json={}).json()
    sid = sess["session_id"]
    assert sess["config"]["auto_dims"] is False
    assert sess["config"]["dims_ready"] is True

    prog = client.get(f"/api/sessions/{sid}/progress").json()
    assert prog["active"] is False and prog["percent"] == 0

    # 2. Вторая оценка тех же фото возвращает кэшированный результат мгновенно
    pil = Image.new("RGB", (240, 240), (140, 140, 140))
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    up = client.post(f"/api/sessions/{sid}/media/photos", files=[("files", ("r.png", buf.getvalue(), "image/png"))])
    assert up.status_code == 200
    est1 = client.post(f"/api/sessions/{sid}/estimate-dimensions", json={"use_model": False})
    assert est1.status_code == 200
    est2 = client.post(f"/api/sessions/{sid}/estimate-dimensions", json={"use_model": False})
    assert est2.status_code == 200
    assert est2.json().get("cached") is True

    # 3. Расстановка по angle_deg + автоматическое расширение произвольной площади под всю мебель без выбрасывания
    dense_items = []
    for i in range(6):
        dense_items.append({
            "id": f"sofa_{i}",
            "kind": "sofa",
            "ru": f"Диван {i}",
            "dims_m": (1.8, 0.9),
            "zone": "wall",
            "place_2d": True,
            "score": 0.9 - i * 0.05,
            "view_idx": i % 4,
            "cx_rel": 0.5,
        })
    dense_items.append({
        "id": "desk_obs",
        "kind": "desk",
        "ru": "Рабочий стол",
        "dims_m": (1.3, 0.65),
        "zone": "wall",
        "place_2d": True,
        "score": 0.95,
        "view_idx": 1,
        "cx_rel": 0.5,
    })
    spec = ri.build_variant_layout_spec(
        detected_items=dense_items,
        style="Скандинавский (Scandi)",
        room_type="Гостиная",
        width_m=2.4,
        length_m=2.5,
        window_wall="Сверху",
        door_wall="Снизу",
        total_rub=100000,
        view_angles={0: 0.0, 1: 90.0, 2: 180.0, 3: 270.0},
        allow_area_expand=True,
    )
    assert spec["auto_expanded"] is True
    assert spec["width_m"] > 2.4 and spec["length_m"] > 2.5
    placed_ids = {it["id"] for it in spec["items"]}
    assert len(placed_ids) == 7
    desk_it = next(it for it in spec["items"] if it["id"] == "desk_obs")
    assert desk_it["x_m"] > spec["width_m"] * 0.5

    # 4. HQ PBR текстуры передаются в layout-3d + UI содержит прогресс, ETA, ResizeObserver, оси, наружные размеры, fullscreen и Del/Backspace
    l3d = client.get(f"/api/sessions/{sid}/layout-3d").json()["layout_3d"]
    assert isinstance(l3d.get("hq_textures"), dict)
    assert "plaster_wall" in l3d["hq_textures"]

    html = client.get("/").text
    app_js = client.get("/app.js").text
    s3d = client.get("/scene3d.js").text
    css = client.get("/styles.css").text
    assert 'id="auto-dims-toggle" type="checkbox"' in html and 'id="auto-dims-toggle" type="checkbox" checked' not in html
    assert "workspace-progress-fill" in html and "generate-eta-hint" in html
    assert "btn-3d-fullscreen" in html and "btn-3d-toggle-dock" in html
    assert "startProgressPolling" in app_js and "updateGenerateEtaHint" in app_js
    assert "ResizeObserver" in s3d and "_createDimBadgeSprite" in s3d and "По центру" in s3d
    assert 'e.key === "Delete" || e.key === "Backspace"' in s3d
    assert "body.scene3d-fullscreen" in css


def test_decoupled_view_picker_fullscreen_metric_glbs_and_pbr_guards(tmp_path, monkeypatch):
    """Проверяет этапы 1-4: отвязка OWL-ViT от генерации, выбор ракурсов, стены/лимит media, фуллскрин-студия, метрические GLB и PBR-фильтры."""
    import numpy as np
    import trimesh
    from backend.session_store import SessionStore
    import backend.hq_assets_sync as hq_sync
    from modules import render_inspector as ri
    from modules.room_3d_viewer import _extract_room_textures

    # 1. Отвязка OWL-ViT от /generate + выборочное наполнение техсцены + режим пустой комнаты
    test_store = SessionStore(media_root=str(tmp_path / "decoupled_media"))
    monkeypatch.setattr(backend_main, "store", test_store)
    det_calls = {"count": 0}
    orig_inspect = backend_main.inspect_variant_renders

    def _spy_inspect(*args, **kwargs):
        if kwargs.get("use_detector", True):
            det_calls["count"] += 1
        return orig_inspect(*args, **kwargs)

    monkeypatch.setattr(backend_main, "inspect_variant_renders", _spy_inspect)
    monkeypatch.setattr(
        backend_main,
        "generate_design_variants",
        lambda **kwargs: [{
            "style": "Скандинавский (Scandi)",
            "image": Image.new("RGB", (320, 420), (208, 192, 170)),
            "before": Image.new("RGB", (320, 420), (145, 138, 128)),
            "views": [
                {"view_idx": 0, "angle_deg": 0.0, "image": Image.new("RGB", (320, 420), (208, 192, 170)), "seed": 42},
                {"view_idx": 1, "angle_deg": 180.0, "image": Image.new("RGB", (320, 420), (198, 185, 165)), "seed": 45},
            ],
            "prompt_en": "scandi room",
            "negative_en": "blurry",
            "elapsed": 0.1,
        }],
    )

    client = TestClient(backend_main.app)
    sid = client.post("/api/sessions", json={"room_type": "Спальня", "width_m": 2.8, "length_m": 3.6}).json()["session_id"]
    up = client.post(f"/api/sessions/{sid}/media/photos", files=[("files", ("v0.png", _make_png_bytes(), "image/png"))])
    assert up.status_code == 200

    gen = client.post(f"/api/sessions/{sid}/generate", json={"styles": ["Скандинавский (Scandi)"], "use_detector": True})
    assert gen.status_code == 200
    assert det_calls["count"] == 0
    gen_sess = gen.json()
    gen_var = gen_sess["variants"]["Скандинавский (Scandi)"]
    assert gen_var["tech_scene_built"] is False
    assert gen_var["tech_scene_view_indices"] == []

    reb_sel = client.post(
        f"/api/sessions/{sid}/technical-scene-from-design",
        json={"selected_view_indices": [0], "use_detector": False, "empty_room": False},
    )
    assert reb_sel.status_code == 200
    reb_data = reb_sel.json()
    assert reb_data["tech_scene_built"] is True
    assert reb_data["selected_view_indices"] == [0]

    reb_empty = client.post(
        f"/api/sessions/{sid}/technical-scene-from-design",
        json={"selected_view_indices": [0, 1], "empty_room": True},
    )
    assert reb_empty.status_code == 200
    empty_kinds = {it["kind"] for it in reb_empty.json()["layout_3d"]["items"]}
    assert empty_kinds <= {"door", "chandelier"}
    assert "door" in empty_kinds

    # 2. Полные названия стен для dropdown и ограничение max_keep в runtime_media
    spec = ri.build_variant_layout_spec(
        detected_items=[],
        style="Скандинавский (Scandi)",
        room_type="Гостиная",
        width_m=3.2,
        length_m=4.2,
        window_wall="Сверху",
        door_wall="Снизу",
        total_rub=0,
    )
    assert spec["window_wall"] == "Сверху (Север)"
    assert spec["door_wall"] == "Снизу (Юг)"

    import time
    now_ts = time.time()
    cap_root = tmp_path / "cap_media"
    cap_root.mkdir()
    for idx in range(4):
        d = cap_root / f"sess_{idx}"
        d.mkdir()
        os.utime(d, (now_ts - 60 + idx * 10, now_ts - 60 + idx * 10))
    SessionStore(media_root=str(cap_root)).cleanup_old_sessions(max_age_hours=9999.0, max_keep=2)
    remaining_dirs = [p for p in cap_root.iterdir() if p.is_dir()]
    assert len(remaining_dirs) == 2

    # 3. Защита _extract_room_textures от белой простыни на полу
    white_arr = np.full((240, 240, 3), 242, dtype=np.uint8)
    rt_white = _extract_room_textures([{"image": Image.fromarray(white_arr)}])
    assert rt_white["floor_tex_url"] is None
    assert rt_white["floor_hex"] == "#c6a47e"

    # 4. Метрические размеры GLB и отсутствие барочных Poly Haven моделей в CURATED_MODEL_CANDIDATES
    for forbidden in ("sofa", "armchair", "chair", "dresser", "chandelier", "pouf", "coffee_table", "nightstand", "tv_console"):
        assert forbidden not in hq_sync.CURATED_MODEL_CANDIDATES

    models_dir = os.path.join(APP_DIR, "frontend", "models")
    chair_scene = trimesh.load(os.path.join(models_dir, "chair.glb"), force="scene")
    dresser_scene = trimesh.load(os.path.join(models_dir, "dresser.glb"), force="scene")
    chair_h = float(chair_scene.extents[1])
    dresser_h = float(dresser_scene.extents[1])
    assert 0.65 <= chair_h < 1.0
    assert 0.65 <= dresser_h < 1.1

    # 5. Фронтенд-маркеры полноэкранной 3D-студии, выбора ракурсов, depthTest и мягкого PBR
    html = client.get("/").text
    app_js = client.get("/app.js").text
    s3d = client.get("/scene3d.js").text
    css = client.get("/styles.css").text
    for marker in ("tech-scene-builder-modal", "btn-exit-3d-studio", "btn-3d-build-from-views", "btn-3d-toggle-dock"):
        assert marker in html
    assert "toggleFullscreen3D(true)" in app_js and "openTechSceneBuilderModal" in app_js
    assert "depthTest: true" in s3d and "_softTintHex" in s3d
    assert "body.scene3d-fullscreen #scene3d-side-dock" in css


def test_photoreal_3d_baker_inpaint_capture_and_default_overlay(tmp_path, monkeypatch):
    """Проверяет последовательный 360° инпейнтинг, 16-bit depth reprojection, UV-запекание 6 стен, фиксы детектора/потолка и Фотореал-3D по умолчанию."""
    import base64
    import numpy as np
    from modules import render_inspector as ri
    from modules.room_3d_viewer import _extract_room_textures
    from modules.photoreal_3d_baker import (
        _camera_basis,
        bake_room_shell_uv_textures,
        decode_world_depth_16bit,
        warp_views_to_target_camera,
    )
    from backend.session_store import SessionStore

    def _encode_16bit_world_depth_b64(dist_m: np.ndarray, max_range: float = 24.0) -> str:
        d = np.clip(dist_m / max_range, 0.0, 0.9999)
        scaled = d * 255.0
        hi = np.floor(scaled).astype(np.uint8)
        lo = np.rint((scaled - hi) * 255.0).astype(np.uint8)
        rgb = np.stack([hi, lo, np.zeros_like(hi)], axis=-1)
        b = io.BytesIO()
        Image.fromarray(rgb).save(b, format="PNG")
        return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode("ascii")

    def _synth_room_raycast(pose: dict, w_px: int = 96, h_px: int = 64, box_occluder=None):
        """Аналитически рендерит простую коробку 4x4x3м (северная стена красная, восточная синяя, optional бокс)."""
        W, L, H = 4.0, 4.0, 3.0
        cam, fwd, right, up, fov = _camera_basis(pose)
        aspect = w_px / float(h_px)
        tan_y = np.tan(np.deg2rad(fov * 0.5))
        tan_x = tan_y * aspect
        px = ((np.arange(w_px, dtype=np.float32) + 0.5) / w_px) * 2.0 - 1.0
        py = 1.0 - ((np.arange(h_px, dtype=np.float32) + 0.5) / h_px) * 2.0
        ndc_x, ndc_y = np.meshgrid(px, py)
        dirs = fwd[None, None, :] + (ndc_x[:, :, None] * tan_x) * right[None, None, :] + (ndc_y[:, :, None] * tan_y) * up[None, None, :]
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
        dx, dy, dz = dirs[..., 0], dirs[..., 1], dirs[..., 2]

        t_best = np.full((h_px, w_px), 24.0, dtype=np.float32)
        rgb = np.full((h_px, w_px, 3), 215, dtype=np.uint8)
        planes = [
            (0, 0.0, (200, 190, 180)),
            (0, W,   (70, 130, 220)),
            (1, 0.0, (190, 160, 120)),
            (1, H,   (240, 240, 238)),
            (2, 0.0, (210, 80, 70)),
            (2, L,   (175, 195, 175)),
        ]
        for ax, val, col in planes:
            d_ax = dirs[..., ax]
            t = np.where(np.abs(d_ax) > 1e-5, (val - cam[ax]) / np.where(np.abs(d_ax) > 1e-5, d_ax, 1.0), 1e9)
            pt = cam[None, None, :] + dirs * t[:, :, None]
            inside = (t > 0.08) & (t < t_best) & (pt[..., 0] >= -1e-3) & (pt[..., 0] <= W + 1e-3) & (pt[..., 1] >= -1e-3) & (pt[..., 1] <= H + 1e-3) & (pt[..., 2] >= -1e-3) & (pt[..., 2] <= L + 1e-3)
            t_best = np.where(inside, t, t_best)
            for c_i in range(3):
                rgb[..., c_i] = np.where(inside, col[c_i], rgb[..., c_i])
        if box_occluder is not None:
            bmin, bmax, bcol = box_occluder
            inv_d = np.where(np.abs(dirs) > 1e-5, 1.0 / dirs, 1e6)
            t1 = (np.array(bmin) - cam) * inv_d
            t2 = (np.array(bmax) - cam) * inv_d
            tmin = np.max(np.minimum(t1, t2), axis=-1)
            tmax = np.min(np.maximum(t1, t2), axis=-1)
            hit = (tmax >= np.maximum(tmin, 0.0)) & (tmin > 0.1) & (tmin < t_best)
            t_best = np.where(hit, tmin, t_best)
            for c_i in range(3):
                rgb[..., c_i] = np.where(hit, bcol[c_i], rgb[..., c_i])
        return Image.fromarray(rgb), t_best

    # 1. Точность 16-bit depth roundtrip < 0.01м
    depth_in = np.linspace(0.5, 8.5, 96 * 64, dtype=np.float32).reshape(64, 96)
    b64_d = _encode_16bit_world_depth_b64(depth_in)
    depth_out = decode_world_depth_16bit(b64_d, size=(96, 64))
    assert float(np.max(np.abs(depth_in - depth_out))) < 0.01

    # 2. Перепроекция (warping) между 2 камерами + Z-буфер окклюзии + запекание 6 UV-текстур
    pose0 = {"x_m": 2.0, "y_m": 1.4, "z_m": 3.4, "yaw_deg": 0.0, "pitch_deg": 0.0, "fov_deg": 65.0}
    pose1 = {"x_m": 1.2, "y_m": 1.4, "z_m": 3.0, "yaw_deg": 52.0, "pitch_deg": 0.0, "fov_deg": 65.0}
    occluder = ([1.7, 0.0, 1.5], [2.3, 1.2, 2.0], (40, 170, 75))
    img0, wd0 = _synth_room_raycast(pose0, box_occluder=occluder)
    img1, wd1 = _synth_room_raycast(pose1, box_occluder=occluder)

    warped_rgb, unseen_mask, unseen_ratio = warp_views_to_target_camera(
        source_views=[{"image": img0, "world_depth": wd0, "camera_pose": pose0}],
        target_pose=pose1,
        target_world_depth=wd1,
    )
    assert 0.10 < unseen_ratio < 0.85
    mask_np = np.asarray(unseen_mask, dtype=np.uint8)
    # Северная красная стена попала в оба кадра (unseen == 0), крайняя правая восточная не видна с pose0 (unseen == 255)
    assert (mask_np == 0).sum() > 200 and (mask_np == 255).sum() > 200

    baked = bake_room_shell_uv_textures(
        rendered_views=[
            {"image": img0, "world_depth": wd0, "camera_pose": pose0},
            {"image": img1, "world_depth": wd1, "camera_pose": pose1},
        ],
        width_m=4.0,
        length_m=4.0,
        height_m=3.0,
        tex_size=256,
    )
    assert set(baked.keys()) == {"floor", "ceiling", "wall_north", "wall_south", "wall_west", "wall_east"}
    for im in baked.values():
        assert im.size == (256, 256)

    # 2b. Плавное запекание потолка без яркого белого выреза в центре при сероватом свете
    ceil_seen_rgb = np.array(img0, dtype=np.uint8)
    # _synth_room_raycast даёт потолку (240, 240, 238), заменим его в img0/img1 на тёпло-серый (202, 201, 198)
    img0_grey = Image.fromarray(np.where(ceil_seen_rgb[..., :1] > 235, np.array([202, 201, 198], dtype=np.uint8), ceil_seen_rgb))
    img1_grey = Image.fromarray(np.where(np.array(img1, dtype=np.uint8)[..., :1] > 235, np.array([202, 201, 198], dtype=np.uint8), np.array(img1, dtype=np.uint8)))
    baked_grey = bake_room_shell_uv_textures(
        rendered_views=[
            {"image": img0_grey, "world_depth": wd0, "camera_pose": pose0},
            {"image": img1_grey, "world_depth": wd1, "camera_pose": pose1},
        ],
        width_m=4.0,
        length_m=4.0,
        height_m=3.0,
        tex_size=256,
    )
    ceil_arr = np.asarray(baked_grey["ceiling"], dtype=np.float32)
    assert float(ceil_arr.max() - ceil_arr.min()) < 16.0

    # 3. Запрет ложной ванны вне ванной комнаты, отсев мелких горшков на подоконнике, конверсия nightstand->dresser без кровати и защита потолка
    orig_det = ri._get_detector
    try:
        ri._get_detector = lambda: (
            lambda _rgb, candidate_labels=None, threshold=0.11: [
                {"label": "bathtub", "score": 0.42, "box": {"xmin": 20, "ymin": 140, "xmax": 180, "ymax": 260}},
                {"label": "sofa", "score": 0.25, "box": {"xmin": 20, "ymin": 140, "xmax": 180, "ymax": 260}},
                {"label": "potted plant", "score": 0.19, "box": {"xmin": 50, "ymin": 90, "xmax": 90, "ymax": 165}},
                {"label": "nightstand", "score": 0.18, "box": {"xmin": 210, "ymin": 170, "xmax": 285, "ymax": 270}},
            ]
        )
        dets_living, _ = ri.detect_objects_in_images([Image.new("RGB", (300, 300), (200, 195, 185))], room_type="✨ Авто (определить по фото и тексту)", use_detector=True)
        assert not any(d["kind"] == "bathtub" for d in dets_living)
        assert not any(d["kind"] == "plant" for d in dets_living)
        assert any(d["kind"] == "dresser" and d["zone"] == "wall" for d in dets_living)
        assert not any(d["kind"] == "nightstand" for d in dets_living)
        dets_bath, _ = ri.detect_objects_in_images([Image.new("RGB", (300, 300), (200, 195, 185))], room_type="Ванная комната", use_detector=True)
        assert any(d["kind"] == "bathtub" for d in dets_bath)
    finally:
        ri._get_detector = orig_det

    brown_top_arr = np.full((240, 240, 3), 236, dtype=np.uint8)
    brown_top_arr[:70, :, :] = np.array([155, 110, 82], dtype=np.uint8)  # коричневые шторы в верхней трети
    rt_ceil = _extract_room_textures([{"image": Image.fromarray(brown_top_arr)}])
    assert rt_ceil["ceiling_hex"].lower() in ("#eeeeee", "#eaeaea", "#f0f0f0") or rt_ceil["ceiling_hex"].lower().startswith("#e")

    # 4. Последовательный 360° инпейнтинг в /render-from-layout + анти-ТВ negative_en + baked_planes в /3d-payload
    test_store = SessionStore(media_root=str(tmp_path / "baker_media"))
    monkeypatch.setattr(backend_main, "store", test_store)
    calls = {"base": 0, "inpaint": 0, "neg": ""}

    def _fake_design(**kwargs):
        calls["base"] += 1
        calls["neg"] = str(kwargs.get("negative_en") or "")
        return Image.new("RGB", (768, 512), (212, 194, 172)), Image.new("RGB", (768, 512), (128, 128, 128)), Image.new("RGB", (768, 512), (255, 255, 255))

    def _fake_inpaint(**kwargs):
        calls["inpaint"] += 1
        return Image.new("RGB", (768, 512), (210, 192, 170)), Image.new("RGB", (768, 512), (128, 128, 128)), Image.new("RGB", (768, 512), (255, 255, 255))

    monkeypatch.setattr(backend_main, "design_room_from_photo", _fake_design)
    monkeypatch.setattr(backend_main, "inpaint_consistent_layout_view", _fake_inpaint)

    client = TestClient(backend_main.app)
    sid = client.post("/api/sessions", json={"room_type": "Гостиная", "width_m": 4.0, "length_m": 4.0}).json()["session_id"]
    p0_b64 = _encode_16bit_world_depth_b64(wd0)
    p1_b64 = _encode_16bit_world_depth_b64(wd1)
    r_360 = client.post(
        f"/api/sessions/{sid}/render-from-layout",
        json={
            "layout_3d": {"width_m": 4.0, "length_m": 4.0, "height_m": 3.0, "items": []},
            "camera_pose": pose0,
            "styles": ["Скандинавский (Scandi)"],
            "engine": "sd15",
            "capture_preview_b64": p0_b64,
            "capture_depth_b64": p0_b64,
            "capture_world_depth_b64": p0_b64,
            "extra_views": [{
                "angle_deg": 52.0,
                "fov_v_deg": 65.0,
                "camera_pose": pose1,
                "capture_preview_b64": p1_b64,
                "capture_depth_b64": p1_b64,
                "capture_world_depth_b64": p1_b64,
            }],
        },
    )
    assert r_360.status_code == 200
    assert calls["base"] == 1 and calls["inpaint"] == 1
    assert "wall-mounted television" in calls["neg"]

    p3d = client.get(f"/api/sessions/{sid}/3d-payload?scene_source=layout&allow_depth_model=false").json()
    assert p3d["solid_3d"].get("has_baked_photoreal") is True
    assert set((p3d["room_textures"].get("baked_planes") or {}).keys()) == {"floor", "ceiling", "wall_north", "wall_south", "wall_west", "wall_east"}

    # 5. Фронтенд: capture из любого режима, capture_world_depth_b64, uMinFacing, скрытие ковра при baked и Фотореал по умолчанию
    html = client.get("/").text
    s3d = client.get("/scene3d.js").text
    assert "btn-vol-upgrade-360" in html and "vol-stale-render-pill" in html and "Фотореал-3D" in html
    assert "360° тур" in html and "SDXL + IP-Adapter" in html
    assert 'this.mode !== "constructor"' not in s3d
    assert "capture_world_depth_b64" in s3d and "baked_planes" in s3d and "pow(w, 5.0)" in s3d
    assert "uMinFacing" in s3d and "hasBakedPlanes" in s3d and "isRugItem && hasBakedPlanes" in s3d
    assert "isSingleViewProj" in s3d and "_getSubtleMatteTex" in s3d
    assert "_userToggledPhotoProj" in s3d

    # 6. Резкий патч-тайлинг пола без TELEA-мыла, контекстные промпты 360° и дедуп pouf / промоушен desk
    from modules.photoreal_3d_baker import _fill_floor_holes_with_clean_patch

    S_fl = 256
    yy, xx = np.meshgrid(np.arange(S_fl), np.arange(S_fl), indexing="ij")
    wood_grain = (188 + 16 * np.sin(yy * 0.45) + 8 * np.sin(xx * 0.25)).clip(0, 255).astype(np.uint8)
    floor_arr = np.stack([wood_grain, (wood_grain * 0.85).astype(np.uint8), (wood_grain * 0.65).astype(np.uint8)], axis=-1)
    seen_fl = np.ones((S_fl, S_fl), dtype=bool)
    seen_fl[96:168, 96:168] = False
    floor_arr[~seen_fl] = 0
    hole_fl = np.where(seen_fl, 0, 255).astype(np.uint8)
    filled_fl = _fill_floor_holes_with_clean_patch(floor_arr, seen_fl, hole_fl)
    assert filled_fl is not None
    # Внутри дыры сохранена фактура досок (std > 6), а не размазанная плоская каша
    assert float(filled_fl[105:155, 105:155, 0].std()) > 6.0

    vp_away, vn_away = backend_main._build_view_contextual_prompts(
        base_prompt="scandinavian room, white curtains, large window, area rug, oak floor",
        base_neg="blurry",
        camera_pose={"yaw_deg": 180.0},
        layout_dict={"window_wall": "Сверху (Север)", "door_wall": "Снизу (Юг)"},
        is_followup_360=True,
        user_wishes="",
    )
    assert "curtains" not in vp_away.lower() and "area rug" not in vp_away.lower()
    assert "extra window" in vn_away and "patterned rug" in vn_away

    _vp_win, vn_win = backend_main._build_view_contextual_prompts(
        base_prompt="scandinavian room, curtains, window",
        base_neg="blurry",
        camera_pose={"yaw_deg": 0.0},
        layout_dict={"window_wall": "Сверху (Север)", "door_wall": "Снизу (Юг)"},
        is_followup_360=False,
        user_wishes="",
    )
    assert "door on window wall" in vn_win

    orig_det2 = ri._get_detector
    try:
        ri._get_detector = lambda: (
            lambda _rgb, candidate_labels=None, threshold=0.11: [
                {"label": "ottoman pouf", "score": 0.32, "box": {"xmin": 20, "ymin": 170, "xmax": 95, "ymax": 255}},
                {"label": "knitted pouf", "score": 0.24, "box": {"xmin": 110, "ymin": 175, "xmax": 185, "ymax": 260}},
                {"label": "coffee table", "score": 0.29, "box": {"xmin": 190, "ymin": 160, "xmax": 270, "ymax": 245}},
                {"label": "chair", "score": 0.28, "box": {"xmin": 220, "ymin": 140, "xmax": 295, "ymax": 265}},
            ]
        )
        dets_fix, _ = ri.detect_objects_in_images([Image.new("RGB", (300, 300), (200, 195, 185))], room_type="Гостиная", use_detector=True)
        assert sum(1 for d in dets_fix if d["kind"] == "pouf") == 1
        assert any(d["kind"] == "desk" and d["zone"] == "window_or_wall" for d in dets_fix)
    finally:
        ri._get_detector = orig_det2


def test_frustum_clip_safe_prompts_clean_uv_baker_and_rig_sync():
    """Проверяет frustum-фильтрацию промпта, лимит CLIP, чистое запекание стен/потолка/пола и синхронизацию angle_deg."""
    import numpy as np
    from backend.layout_renderer import describe_layout_furniture_en, filter_visible_layout_items
    from modules.ai_architect import build_style_prompt
    from modules.photoreal_3d_baker import _camera_basis, bake_room_shell_uv_textures

    layout = {
        "width_m": 4.0,
        "length_m": 4.0,
        "height_m": 2.8,
        "window_wall": "Сверху (Север)",
        "door_wall": "Снизу (Юг)",
        "panoramic_window": True,
        "items": [
            {"kind": "sofa", "x_m": 1.0, "y_m": 0.4, "w_m": 2.0, "d_m": 0.9, "h_m": 0.85, "rot_deg": 0.0},
            {"kind": "coffee_table", "x_m": 1.5, "y_m": 1.5, "w_m": 1.0, "d_m": 0.6, "h_m": 0.45, "rot_deg": 0.0},
            {"kind": "door", "x_m": 1.5, "y_m": 3.9, "w_m": 0.9, "d_m": 0.1, "h_m": 2.05, "rot_deg": 0.0},
            {"kind": "dresser", "x_m": 0.2, "y_m": 0.4, "w_m": 0.9, "d_m": 0.45, "h_m": 0.9, "rot_deg": 0.0},
            {"kind": "armchair", "x_m": 2.8, "y_m": 1.8, "w_m": 0.8, "d_m": 0.8, "h_m": 0.85, "rot_deg": 0.0},
            {"kind": "pouf", "x_m": 2.0, "y_m": 2.3, "w_m": 0.5, "d_m": 0.5, "h_m": 0.42, "rot_deg": 0.0},
            {"kind": "curtains", "x_m": 1.2, "y_m": 0.05, "w_m": 1.6, "d_m": 0.15, "h_m": 2.5, "rot_deg": 0.0},
        ],
    }

    # 1. Камера смотрит строго на север (окно/диван), дверь позади на юге -> дверь исключается из промпта
    pose_north = {"x_m": 2.0, "y_m": 1.45, "z_m": 3.4, "yaw_deg": 0.0, "pitch_deg": -4.0, "fov_deg": 66.0}
    vis, win_vis, door_vis = filter_visible_layout_items(layout, pose_north, max_items=5)
    assert win_vis is True and door_vis is False
    assert all(it["kind"] != "door" for it in vis)

    furn_en = describe_layout_furniture_en(layout, camera_pose=pose_north, max_items=5)
    assert "door" not in furn_en.lower()
    assert "sofa" in furn_en.lower()

    prompt_en, neg_en = build_style_prompt(
        style="Скандинавский (Scandi)",
        room_type="✨ Авто (определить по фото и тексту)",
        area=16.0,
        mode="full_design",
        furniture_override_en=furn_en,
    )
    vp, vn = backend_main._build_view_contextual_prompts(
        base_prompt=f"{prompt_en}, consistent room, same walls floor lighting",
        base_neg=f"{neg_en}, wall-mounted television",
        camera_pose=pose_north,
        layout_dict=layout,
        is_followup_360=False,
    )
    import re as _re
    assert not _re.search(r"\bdoors?\b", vp.lower())
    assert len(vp.split()) <= 48
    assert "consistent room" in vp.lower()
    assert "door on window wall" in vn.lower()
    assert "wall-mounted television" in vn.lower()

    # 1b. _fill_floor_holes_with_clean_patch никогда не переносит невидимые чёрные (0,0,0) углы в зеркальный тайл
    from modules.photoreal_3d_baker import _fill_floor_holes_with_clean_patch
    S_fl = 256
    fl_rgb = np.full((S_fl, S_fl, 3), [172, 128, 84], dtype=np.uint8)
    fl_seen = np.ones((S_fl, S_fl), dtype=bool)
    # Ставим несколько мелких чёрных дыр, имитирующих углы маски
    fl_seen[20:26, 20:26] = False
    fl_seen[100:160, 100:160] = False
    fl_rgb[~fl_seen] = 0
    fl_hole = np.where(fl_seen, 0, 255).astype(np.uint8)
    fl_filled = _fill_floor_holes_with_clean_patch(fl_rgb, fl_seen, fl_hole)
    assert fl_filled is not None
    assert float(fl_filled.min()) > 20.0

    # 2. Чистое запекание: белый потолок без перепадов + отсечение коричневого «призрака» мебели у дыры на стене
    W, L, H = 4.0, 4.0, 2.8
    w_px, h_px = 320, 224
    cam, fwd, right, up, fov = _camera_basis(pose_north)
    tan_y = np.tan(np.deg2rad(fov * 0.5))
    tan_x = tan_y * (w_px / float(h_px))
    px = ((np.arange(w_px, dtype=np.float32) + 0.5) / w_px) * 2.0 - 1.0
    py = 1.0 - ((np.arange(h_px, dtype=np.float32) + 0.5) / h_px) * 2.0
    ndc_x, ndc_y = np.meshgrid(px, py)
    dirs = fwd[None, None, :] + (ndc_x[:, :, None] * tan_x) * right[None, None, :] + (ndc_y[:, :, None] * tan_y) * up[None, None, :]
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    t_best = np.full((h_px, w_px), 24.0, dtype=np.float32)
    rgb = np.full((h_px, w_px, 3), 232, dtype=np.uint8)
    for ax, val, col in ((0, 0.0, (226, 224, 220)), (0, W, (226, 224, 220)), (1, 0.0, (175, 130, 88)), (1, H, (238, 238, 235)), (2, 0.0, (230, 228, 225)), (2, L, (226, 224, 220))):
        d_ax = dirs[..., ax]
        safe_d = np.where(np.abs(d_ax) > 1e-5, d_ax, 1.0)
        t = np.where(np.abs(d_ax) > 1e-5, (val - cam[ax]) / safe_d, 1e9)
        pt = cam[None, None, :] + dirs * t[:, :, None]
        inside = (t > 0.08) & (t < t_best) & (pt[..., 0] >= -1e-3) & (pt[..., 0] <= W + 1e-3) & (pt[..., 1] >= -1e-3) & (pt[..., 1] <= H + 1e-3) & (pt[..., 2] >= -1e-3) & (pt[..., 2] <= L + 1e-3)
        t_best = np.where(inside, t, t_best)
        for c_i in range(3):
            rgb[..., c_i] = np.where(inside, col[c_i], rgb[..., c_i])
    # Окклюдер-диван + намеренная коричневая каёмка (имитация SD-размытия за контур мебели)
    bmin = np.array([1.2, 0.0, 1.0], dtype=np.float32)
    bmax = np.array([2.8, 1.1, 1.6], dtype=np.float32)
    safe_d = np.where(np.abs(dirs) > 1e-5, dirs, 1.0)
    inv_d = np.where(np.abs(dirs) > 1e-5, 1.0 / safe_d, 1e6)
    t1, t2 = (bmin - cam) * inv_d, (bmax - cam) * inv_d
    tmin, tmax = np.max(np.minimum(t1, t2), axis=-1), np.min(np.maximum(t1, t2), axis=-1)
    hit = (tmax >= np.maximum(tmin, 0.0)) & (tmin > 0.1) & (tmin < t_best)
    t_best = np.where(hit, tmin, t_best)
    for c_i, v in enumerate((110, 68, 36)):
        rgb[..., c_i] = np.where(hit, v, rgb[..., c_i])

    # Тёмное пятно «люстры» на потолке не должно создавать рваную звезду
    rgb[:25, w_px // 2 - 20 : w_px // 2 + 20, :] = 120

    baked = bake_room_shell_uv_textures(
        rendered_views=[{"image": Image.fromarray(rgb), "world_depth": t_best, "camera_pose": pose_north}],
        width_m=W,
        length_m=L,
        height_m=H,
        tex_size=256,
    )
    ceil_arr = np.asarray(baked["ceiling"], dtype=np.float32)
    assert float(ceil_arr.max() - ceil_arr.min()) < 22.0
    wn_arr = np.asarray(baked["wall_north"], dtype=np.float32)
    # В нижней центральной зоне северной стены (за диваном) залито светлой стеной, а не тёмным коричневым диваном
    assert float(wn_arr[175:230, 95:165].mean()) > 195.0

    # 3. scene3d.js: синхронизированный angle_deg и повышенный порог угла для 360°-мебели
    client = TestClient(backend_main.app)
    s3d = client.get("/scene3d.js").text
    assert "realAngleDeg" in s3d and "angle_deg: realAngleDeg" in s3d
    assert "isSingleViewProj ? 0.06 : 0.24" in s3d


def test_variant3_clean_pbr_and_seamless_360_panorama_pipeline(tmp_path, monkeypatch):
    """Вариант 3: чистый PBR по умолчанию, бесшовный cubemap->equirectangular, circular padding Conv2d и /render-360-panorama."""
    import numpy as np
    import torch
    import torch.nn as nn
    from modules.local_render_engine import _horizontal_circular_conv2d
    from modules.photoreal_3d_baker import (
        build_equirectangular_control_maps,
        cubemap_to_equirectangular,
        render_analytic_cubemap_from_layout,
    )

    layout = {
        "width_m": 4.0,
        "length_m": 4.0,
        "height_m": 2.7,
        "window_wall": "Сверху (Север)",
        "door_wall": "Снизу (Юг)",
        "panoramic_window": True,
        "items": [
            {"kind": "sofa", "x_m": 1.0, "y_m": 0.4, "w_m": 2.0, "d_m": 0.9, "h_m": 0.85, "rot_deg": 0.0},
            {"kind": "coffee_table", "x_m": 1.5, "y_m": 1.5, "w_m": 1.0, "d_m": 0.6, "h_m": 0.45, "rot_deg": 0.0},
            {"kind": "dresser", "x_m": 0.15, "y_m": 1.8, "w_m": 0.9, "d_m": 0.45, "h_m": 0.9, "rot_deg": 90.0},
            {"kind": "door", "x_m": 1.55, "y_m": 3.9, "w_m": 0.9, "d_m": 0.1, "h_m": 2.05, "rot_deg": 0.0},
            {"kind": "chandelier", "x_m": 1.75, "y_m": 1.75, "w_m": 0.5, "d_m": 0.5, "h_m": 0.35, "rot_deg": 0.0},
        ],
    }

    # 1. Аналитический кубмап -> equirectangular 2:1, непрерывность шва 0°/360°
    p_faces, d_faces = render_analytic_cubemap_from_layout(layout, eye_pos=(2.0, 1.45, 2.0), face_size=256)
    assert set(p_faces.keys()) == {"px", "nx", "py", "ny", "pz", "nz"}
    eq_prev, eq_dep, eq_edges = build_equirectangular_control_maps(p_faces, d_faces, out_w=512, out_h=256)
    assert eq_prev.size == (512, 256) and eq_dep.size == (512, 256) and eq_edges.size == (512, 256)
    prev_arr = np.asarray(eq_prev, dtype=np.float32)
    dep_arr = np.asarray(eq_dep, dtype=np.float32)
    assert float(np.abs(prev_arr[:, 0] - prev_arr[:, -1]).mean()) < 3.0
    assert float(np.abs(dep_arr[:, 0] - dep_arr[:, -1]).mean()) < 3.0

    # 2. _horizontal_circular_conv2d реально делает circular padding и восстанавливает оригинал в finally
    conv = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)
    with torch.no_grad():
        conv.weight.zero_()
        conv.weight[0, 0, 1, 0] = 1.0  # берёт соседа слева
    orig_fwd = conv._conv_forward
    x_test = torch.zeros(1, 1, 8, 16)
    x_test[:, :, :, -1] = 10.0  # сигнал на правом крае должен перетечь на левый край!
    with _horizontal_circular_conv2d(conv):
        y_circ = conv(x_test)
    assert float(y_circ[0, 0, 4, 0].item()) == 10.0
    assert "_conv_forward" not in conv.__dict__
    y_norm = conv(x_test)
    assert float(y_norm[0, 0, 4, 0].item()) == 0.0

    # 3. API /render-360-panorama + поле panorama_360_url в /3d-payload
    test_store = backend_main.SessionStore(media_root=str(tmp_path / "pano_media"))
    monkeypatch.setattr(backend_main, "store", test_store)
    monkeypatch.setattr(
        backend_main,
        "generate_equirectangular_360_panorama",
        lambda **kw: (
            Image.new("RGB", (1024, 512), (204, 192, 176)),
            kw["eq_depth"].resize((1024, 512)),
            kw["eq_edges"].resize((1024, 512)),
        ),
    )
    client = TestClient(backend_main.app)
    sid = client.post("/api/sessions", json={}).json()["session_id"]
    r_pano = client.post(
        f"/api/sessions/{sid}/render-360-panorama",
        json={
            "layout_3d": layout,
            "camera_pose": {"x_m": 2.0, "y_m": 1.45, "z_m": 2.0, "yaw_deg": 0.0, "pitch_deg": 0.0, "fov_deg": 72.0},
            "styles": ["Скандинавский (Scandi)"],
            "engine": "sd15",
            "steps": 12,
        },
    )
    assert r_pano.status_code == 200, r_pano.text
    p_data = r_pano.json()
    assert p_data["status"] == "ok"
    assert p_data["panorama_360_url"]
    assert client.get(p_data["panorama_360_url"]).status_code == 200

    r_3d = client.get(f"/api/sessions/{sid}/3d-payload?scene_source=layout&allow_depth_model=false")
    assert r_3d.status_code == 200
    assert r_3d.json().get("panorama_360_url") == p_data["panorama_360_url"]

    # 4. Фронтенд: чистый PBR по умолчанию + сферический просмотрщик 360° + кнопка скачивания
    html = client.get("/").text
    s3d = client.get("/scene3d.js").text
    app_js = client.get("/app.js").text
    assert "btn-mode-pano360" in html and "btn-download-pano360" in html
    assert "projToggle.checked = false;" in s3d
    assert "captureCubemapFor360" in s3d and "buildPanorama360Scene" in s3d and "SphereGeometry" in s3d
    assert "render360Panorama" in app_js and "onRender360Panorama" in app_js


@pytest.mark.slow
def test_slow_api_render_from_layout_360_real_sd15():
    """Реальный E2E тест /api/sessions/{sid}/render-from-layout (360° SD 1.5 + warp + inpaint + 6-plane UV bake)."""
    import base64
    import numpy as np
    from modules.local_render_engine import unload_all_models
    from modules.photoreal_3d_baker import _camera_basis

    def _to_png_b64(im: Image.Image) -> str:
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    def _encode_16bit_world_depth_b64(dist_m: np.ndarray, max_range: float = 24.0) -> str:
        d = np.clip(dist_m / max_range, 0.0, 0.9999)
        scaled = d * 255.0
        hi = np.floor(scaled).astype(np.uint8)
        lo = np.rint((scaled - hi) * 255.0).astype(np.uint8)
        rgb = np.stack([hi, lo, np.zeros_like(hi)], axis=-1)
        return _to_png_b64(Image.fromarray(rgb, mode="RGB"))

    def _synth_capture(pose: dict, w_px: int = 384, h_px: int = 256):
        W, L, H = 4.0, 4.0, 2.8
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
            (0, W, (185, 195, 208)),
            (1, 0.0, (175, 148, 112)),
            (1, H, (242, 240, 236)),
            (2, 0.0, (212, 206, 198)),
            (2, L, (192, 198, 190)),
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
                & (pt[..., 0] <= W + 1e-3)
                & (pt[..., 1] >= -1e-3)
                & (pt[..., 1] <= H + 1e-3)
                & (pt[..., 2] >= -1e-3)
                & (pt[..., 2] <= L + 1e-3)
            )
            t_best = np.where(inside, t, t_best)
            for c_i in range(3):
                rgb[..., c_i] = np.where(inside, col[c_i], rgb[..., c_i])

        bmin = np.array([1.5, 0.0, 1.4], dtype=np.float32)
        bmax = np.array([2.4, 0.9, 2.0], dtype=np.float32)
        safe_dirs = np.where(np.abs(dirs) > 1e-5, dirs, 1.0)
        inv_d = np.where(np.abs(dirs) > 1e-5, 1.0 / safe_dirs, 1e6)
        t1 = (bmin - cam) * inv_d
        t2 = (bmax - cam) * inv_d
        tmin = np.max(np.minimum(t1, t2), axis=-1)
        tmax = np.min(np.maximum(t1, t2), axis=-1)
        hit = (tmax >= np.maximum(tmin, 0.0)) & (tmin > 0.1) & (tmin < t_best)
        t_best = np.where(hit, tmin, t_best)
        for c_i, val in enumerate((160, 145, 130)):
            rgb[..., c_i] = np.where(hit, val, rgb[..., c_i])

        d_vis = np.clip(t_best, 0.2, 8.0)
        d_norm = (1.0 - (d_vis - d_vis.min()) / max(1e-4, float(d_vis.max() - d_vis.min()))) * 255.0
        d_u8 = d_norm.astype(np.uint8)
        depth_pil = Image.fromarray(np.stack([d_u8, d_u8, d_u8], axis=-1), mode="RGB")
        return _to_png_b64(Image.fromarray(rgb, mode="RGB")), _to_png_b64(depth_pil), _encode_16bit_world_depth_b64(t_best)

    pose0 = {"x_m": 2.0, "y_m": 1.4, "z_m": 3.4, "yaw_deg": 0.0, "pitch_deg": -4.0, "fov_deg": 66.0}
    pose1 = {"x_m": 1.4, "y_m": 1.4, "z_m": 3.1, "yaw_deg": 50.0, "pitch_deg": -4.0, "fov_deg": 66.0}
    p0_rgb, p0_d, p0_wd = _synth_capture(pose0)
    p1_rgb, p1_d, p1_wd = _synth_capture(pose1)

    try:
        client = TestClient(backend_main.app)
        r_sess = client.post("/api/sessions", json={})
        assert r_sess.status_code == 200
        sid = r_sess.json()["session_id"]

        r_360 = client.post(
            f"/api/sessions/{sid}/render-from-layout",
            json={
                "layout_3d": {"width_m": 4.0, "length_m": 4.0, "height_m": 2.8, "items": []},
                "camera_pose": pose0,
                "styles": ["Скандинавский (Scandi)"],
                "engine": "sd15",
                "steps": 8,
                "seed": 77,
                "capture_preview_b64": p0_rgb,
                "capture_depth_b64": p0_d,
                "capture_world_depth_b64": p0_wd,
                "extra_views": [{
                    "angle_deg": 50.0,
                    "fov_v_deg": 66.0,
                    "camera_pose": pose1,
                    "capture_preview_b64": p1_rgb,
                    "capture_depth_b64": p1_d,
                    "capture_world_depth_b64": p1_wd,
                }],
            },
        )
        assert r_360.status_code == 200, r_360.text
        ren = r_360.json()
        views = ren.get("views") or ren.get("session", {}).get("layout_variants", {}).get("Скандинавский (Scandi)", {}).get("views") or []
        assert len(views) >= 2
        for v in views[:2]:
            img_url = v.get("image_url") or v.get("url")
            assert img_url
            r_img = client.get(img_url)
            assert r_img.status_code == 200
            im = Image.open(io.BytesIO(r_img.content)).convert("RGB")
            arr = np.asarray(im, dtype=np.float32)
            assert float(arr.std()) > 5.0

        r_p3d = client.get(f"/api/sessions/{sid}/3d-payload?scene_source=layout&allow_depth_model=false")
        assert r_p3d.status_code == 200
        p3d = r_p3d.json()
        assert p3d["solid_3d"].get("has_baked_photoreal") is True
        baked_planes = p3d["room_textures"].get("baked_planes") or {}
        expected_planes = {"floor", "ceiling", "wall_north", "wall_south", "wall_west", "wall_east"}
        assert set(baked_planes.keys()) == expected_planes
        for plane_name, plane_url in baked_planes.items():
            r_pl = client.get(plane_url)
            assert r_pl.status_code == 200, f"{plane_name}: HTTP {r_pl.status_code}"
            pim = Image.open(io.BytesIO(r_pl.content)).convert("RGB")
            assert pim.size[0] > 0 and pim.size[1] > 0
    finally:
        unload_all_models(include_aux=True)


def test_stages_1_to_4_cubemap_decode_gallery_and_resize_contracts(monkeypatch):
    """Проверяет Этапы 1–4: декодирование реального base64-кубмапа без fallback, без двойного ?v=, галерею ракурсов и UI ресайза/Undo."""
    import base64
    import io
    import numpy as np
    from fastapi.testclient import TestClient
    import backend.main as backend_main

    client = TestClient(backend_main.app)
    sid = client.post("/api/sessions", json={"room_type": "Гостиная"}).json()["session_id"]

    # 1. Этап 1: передача реальных 6 граней base64 PNG -> cubemap_source == "webgl_glb", fallback НЕ вызывается
    def _png_b64(color):
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), color).save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    def _depth_b64():
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        arr[..., 0] = 40
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    fallback_called = {"n": 0}
    real_fallback = backend_main.render_analytic_cubemap_from_layout

    def _spy_fallback(*args, **kwargs):
        fallback_called["n"] += 1
        return real_fallback(*args, **kwargs)

    seen_refs = []

    def _fake_pano(eq_preview, eq_depth, eq_edges, **kwargs):
        seen_refs.append(kwargs.get("style_ref_image"))
        return Image.new("RGB", (1536, 768), (220, 212, 198)), eq_depth, eq_edges

    monkeypatch.setattr(backend_main, "render_analytic_cubemap_from_layout", _spy_fallback)
    monkeypatch.setattr(backend_main, "generate_equirectangular_360_panorama", _fake_pano)

    # 2. Этап 3: 2 последовательных 1-ракурсных рендера -> галерея ракурсов, 2-й рендер получает 1-й как style_ref_image
    seen_design_refs = []

    def _fake_design_from_photo(source_image, **kwargs):
        seen_design_refs.append(kwargs.get("style_ref_image"))
        col = (240, 232, 218) if len(seen_design_refs) == 1 else (235, 226, 212)
        return Image.new("RGB", (512, 344), col), source_image, source_image

    monkeypatch.setattr(backend_main, "design_room_from_photo", _fake_design_from_photo)
    monkeypatch.setattr(backend_main, "inspect_variant_renders", lambda **kw: {
        "layout_spec": {"width_m": 3.5, "length_m": 4.2, "height_m": 2.7, "window_wall": "Сверху (Север)", "door_wall": "Снизу (Юг)", "items": []},
        "detected_items": [],
        "exterior_zones": [],
        "selectable_zones": [],
        "estimate_rows": [],
    })

    layout_body = {"width_m": 3.5, "length_m": 4.2, "height_m": 2.7, "items": []}
    r1 = client.post(f"/api/sessions/{sid}/render-from-layout", json={
        "layout_3d": layout_body, "styles": ["Скандинавский (Scandi)"], "engine": "sd15", "steps": 6, "seed": 42, "use_detector": False,
    })
    assert r1.status_code == 200, r1.text
    r2 = client.post(f"/api/sessions/{sid}/render-from-layout", json={
        "layout_3d": layout_body, "styles": ["Скандинавский (Scandi)"], "engine": "sd15", "steps": 6, "seed": 42, "use_detector": False,
    })
    assert r2.status_code == 200, r2.text
    assert len(seen_design_refs) == 2 and seen_design_refs[1] is not None
    shots = r2.json()["layout_gallery"]["Скандинавский (Scandi)"]
    assert len(shots) == 2
    shot_id = shots[0]["id"]

    # Теперь запускаем 360°-панораму с реальными 6 base64-гранями
    faces_rgb = {fk: _png_b64((200, 195, 185)) for fk in ("px", "nx", "py", "ny", "pz", "nz")}
    faces_dep = {fk: _depth_b64() for fk in ("px", "nx", "py", "ny", "pz", "nz")}
    rp = client.post(f"/api/sessions/{sid}/render-360-panorama", json={
        "layout_3d": layout_body,
        "styles": ["Скандинавский (Scandi)"],
        "engine": "sd15",
        "steps": 6,
        "seed": 42,
        "cubemap_preview_b64": faces_rgb,
        "cubemap_world_depth_b64": faces_dep,
    })
    assert rp.status_code == 200, rp.text
    pdata = rp.json()
    assert pdata["cubemap_source"] == "webgl_glb"
    assert fallback_called["n"] == 0
    assert pdata["ref_source"] == "layout_render"
    assert seen_refs and seen_refs[0] is not None
    assert pdata["panorama_360_url"].count("?v=") == 1

    r_p3d = client.get(f"/api/sessions/{sid}/3d-payload?scene_source=layout&allow_depth_model=false")
    assert r_p3d.status_code == 200
    assert r_p3d.json()["panorama_360_url"].count("?v=") == 1

    # Удаление одного ракурса и очистка галереи
    rd = client.delete(f"/api/sessions/{sid}/layout-gallery/{shot_id}")
    assert rd.status_code == 200
    assert len(rd.json()["layout_gallery"]["Скандинавский (Scandi)"]) == 1
    rc = client.delete(f"/api/sessions/{sid}/layout-gallery")
    assert rc.status_code == 200
    assert rc.json()["layout_gallery"] == {}

    # 3. Этап 2 & 4 UI/JS контракты
    html = client.get("/").text
    s3d = client.get("/scene3d.js").text
    assert 'id="constructor-width-m"' in html and 'id="constructor-length-m"' in html and 'id="constructor-area-badge"' in html
    assert 'id="layout-gallery-strip"' in html and 'id="btn-gallery-jump-cam"' in html
    assert "computeResizedRoomState(" in s3d and "_pickBest360CenterSpot(" in s3d and "_getItemBaseY(" in s3d


def test_stage4_consistency_reference_warp3d_upscale_and_ui(monkeypatch):
    """Этап 4: проверяет ⭐ Эталон галереи, consistency_mode=warp_3d, Hires 1.5x апскейл, sdxl_turbo/sdxl_model и UI-элементы."""
    import base64
    import io
    import numpy as np
    from fastapi.testclient import TestClient
    import backend.main as backend_main

    client = TestClient(backend_main.app)
    sid = client.post("/api/sessions", json={"room_type": "Гостиная"}).json()["session_id"]

    seen_design_calls = []

    def _fake_design_from_photo(source_image, **kwargs):
        seen_design_calls.append({
            "engine": kwargs.get("engine"),
            "sdxl_model": kwargs.get("sdxl_model"),
            "has_ref": kwargs.get("style_ref_image") is not None,
            "prompt": kwargs.get("prompt_en", ""),
        })
        idx = len(seen_design_calls)
        col = (230, 215, 195) if idx == 1 else (195, 210, 225)
        return Image.new("RGB", (512, 344), col), source_image, source_image

    def _fake_inpaint(warped_image, unseen_mask, prompt_en, **kwargs):
        return (
            Image.new("RGB", warped_image.size, (205, 195, 180)),
            kwargs.get("soft_depth_map") or warped_image,
            kwargs.get("arch_lines_map") or warped_image,
        )

    def _fake_upscale(**kwargs):
        im = kwargs["image"]
        return im.resize((int(im.size[0] * 1.5), int(im.size[1] * 1.5)), Image.Resampling.LANCZOS)

    monkeypatch.setattr(backend_main, "design_room_from_photo", _fake_design_from_photo)
    monkeypatch.setattr(backend_main, "inpaint_consistent_layout_view", _fake_inpaint)
    monkeypatch.setattr(backend_main, "upscale_render_hires_tiled", _fake_upscale)
    monkeypatch.setattr(backend_main, "inspect_variant_renders", lambda **kw: {
        "layout_spec": {"width_m": 3.5, "length_m": 4.2, "height_m": 2.7, "window_wall": "Сверху (Север)", "door_wall": "Снизу (Юг)", "items": []},
        "detected_items": [],
        "exterior_zones": [],
        "selectable_zones": [],
        "estimate_rows": [],
    })

    def _png_b64(col):
        b = io.BytesIO()
        Image.new("RGB", (256, 176), col).save(b, format="PNG")
        return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode("ascii")

    def _wd_b64():
        arr = np.zeros((176, 256, 3), dtype=np.uint8)
        arr[..., 0] = 32
        b = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(b, format="PNG")
        return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode("ascii")

    layout_body = {"width_m": 3.5, "length_m": 4.2, "height_m": 2.7, "items": []}
    pose0 = {"x_m": 1.75, "y_m": 1.45, "z_m": 3.5, "yaw_deg": 0.0, "pitch_deg": -4.0, "fov_deg": 65.0}
    pose1 = {"x_m": 1.40, "y_m": 1.45, "z_m": 3.2, "yaw_deg": 35.0, "pitch_deg": -4.0, "fov_deg": 65.0}

    r1 = client.post(f"/api/sessions/{sid}/render-from-layout", json={
        "layout_3d": layout_body,
        "styles": ["Скандинавский (Scandi)"],
        "engine": "sdxl_turbo",
        "sdxl_model": "juggernaut",
        "steps": 8,
        "seed": 123,
        "use_detector": False,
        "camera_pose": pose0,
        "capture_preview_b64": _png_b64((200, 190, 180)),
        "capture_depth_b64": _png_b64((130, 130, 130)),
        "capture_world_depth_b64": _wd_b64(),
    })
    assert r1.status_code == 200, r1.text
    assert seen_design_calls[0]["engine"] == "sdxl_turbo"
    assert seen_design_calls[0]["sdxl_model"] == "juggernaut"

    r2 = client.post(f"/api/sessions/{sid}/render-from-layout", json={
        "layout_3d": layout_body,
        "styles": ["Скандинавский (Scandi)"],
        "engine": "sdxl_turbo",
        "sdxl_model": "realvis",
        "consistency_mode": "warp_3d",
        "steps": 8,
        "seed": 123,
        "use_detector": False,
        "camera_pose": pose1,
        "capture_preview_b64": _png_b64((190, 185, 175)),
        "capture_depth_b64": _png_b64((125, 125, 125)),
        "capture_world_depth_b64": _wd_b64(),
    })
    assert r2.status_code == 200, r2.text
    shots = r2.json()["layout_gallery"]["Скандинавский (Scandi)"]
    assert len(shots) == 2

    # Назначаем 2-й кадр эталоном ⭐
    rr = client.post(f"/api/sessions/{sid}/layout-gallery/{shots[1]['id']}/set-reference", params={"style": "Скандинавский (Scandi)"})
    assert rr.status_code == 200, rr.text
    updated_shots = rr.json()["layout_gallery"]["Скандинавский (Scandi)"]
    assert updated_shots[1]["is_reference"] is True
    assert updated_shots[0]["is_reference"] is False

    # Hires 1.5x апскейл
    ru = client.post(f"/api/sessions/{sid}/layout-gallery/{shots[1]['id']}/upscale", json={
        "style": "Скандинавский (Scandi)",
        "engine": "sdxl_turbo",
        "sdxl_model": "realvis",
        "scale": 1.5,
    })
    assert ru.status_code == 200, ru.text
    orig_w = updated_shots[1]["image_size"][0]
    assert ru.json()["size"][0] == int(orig_w * 1.5)

    # Проверяем UI маркеры (360° тур и 3D-сцена сохранены!)
    html = client.get("/").text
    app_js = client.get("/app.js").text
    for tok in ("sdxl_turbo", "sdxl-model-select", "layout-consistency-mode", "btn-gallery-set-ref", "btn-gallery-upscale", "btn-render-from-layout-360", "btn-mode-pano360"):
        assert tok in html, f"Missing UI id/token: {tok}"
    assert "getSelectedSdxlModel" in app_js and "layout-consistency-mode" in app_js and "consistency_mode:" in app_js


def test_stage5_upscale_3d_scene_endpoint_and_ui_switchers(monkeypatch):
    """Проверяет POST /upscale-3d-scene (panorama360 + volumetric), описания SDXL и переключатель моделей во вкладке 3D."""
    from fastapi.testclient import TestClient
    import backend.main as backend_main

    client = TestClient(backend_main.app)
    sid = client.post("/api/sessions", json={"room_type": "Гостиная"}).json()["session_id"]
    sess = backend_main.store.get_session(sid)

    monkeypatch.setattr(
        backend_main,
        "upscale_panorama_360_tiled",
        lambda **kw: Image.new("RGB", (kw.get("target_w", 2560), kw.get("target_h", 1280)), (215, 208, 198)),
    )
    monkeypatch.setattr(
        backend_main,
        "upscale_render_hires_tiled",
        lambda **kw: Image.new("RGB", (1536, 1024), (205, 198, 188)),
    )

    # 1. Апскейл 360°-панорамы
    sess["panorama_360_image"] = Image.new("RGB", (1536, 768), (200, 195, 188))
    sess["panorama_360_url"] = f"/api/media/{sid}/pano_360_0.png"
    r_pano = client.post(f"/api/sessions/{sid}/upscale-3d-scene", json={
        "mode": "panorama360",
        "engine": "sdxl_turbo",
        "sdxl_model": "realvis",
        "scale": 1.5,
    })
    assert r_pano.status_code == 200, r_pano.text
    assert r_pano.json()["mode"] == "panorama360"
    assert r_pano.json()["size"] == [2560, 1280]

    # 2. Апскейл объёмной 3D-сцены (volumetric)
    sess["layout_variants"] = {
        "Скандинавский (Scandi)": {
            "style": "Скандинавский (Scandi)",
            "image": Image.new("RGB", (1024, 688), (190, 185, 175)),
            "prompt_en": "scandi living room",
            "negative_en": "blurry",
            "views": [{"view_idx": 0, "image": Image.new("RGB", (1024, 688), (190, 185, 175)), "seed": 42}],
        }
    }
    r_vol = client.post(f"/api/sessions/{sid}/upscale-3d-scene", json={
        "mode": "volumetric",
        "style": "Скандинавский (Scandi)",
        "engine": "sd15",
        "scale": 1.5,
    })
    assert r_vol.status_code == 200, r_vol.text
    assert r_vol.json()["mode"] == "volumetric"
    assert r_vol.json()["size"] == [1536, 1024]

    # 3. Проверяем все новые UI ID и синхронизацию во фронтенде
    html = client.get("/").text
    app_js = client.get("/app.js").text
    for tok in (
        "sdxl-model-desc",
        "scene3d-active-engine",
        "scene3d-engine-select",
        "scene3d-sdxl-model-select",
        "scene3d-sdxl-model-desc",
        "btn-render-from-layout-full3d",
        "btn-upscale-3d-scene",
    ):
        assert tok in html, f"Missing UI id: {tok}"
    assert "syncEngineUiAcrossTabs" in app_js and "SDXL_MODEL_DESCRIPTIONS" in app_js and "upscaleCurrent3DScene" in app_js


def test_stage6_live_vram_progress_and_quiet_access_filter():
    """Этап 6: проверяет gpu_free_gb/gpu_total_gb в /progress и фильтр спама GET .../progress."""
    import logging
    from fastapi.testclient import TestClient
    import backend.main as backend_main

    client = TestClient(backend_main.app)
    sid = client.post("/api/sessions", json={"room_type": "Гостиная"}).json()["session_id"]
    pr = client.get(f"/api/sessions/{sid}/progress")
    assert pr.status_code == 200
    data = pr.json()
    assert "gpu_free_gb" in data and "gpu_total_gb" in data and "warm_sdxl_turbo" in data

    flt = backend_main._QuietProgressAccessFilter()
    rec_prog = logging.LogRecord("uvicorn.access", logging.INFO, "", 0, '127.0.0.1 - "GET /api/sessions/abc/progress HTTP/1.1" 200', (), None)
    rec_gen = logging.LogRecord("uvicorn.access", logging.INFO, "", 0, '127.0.0.1 - "POST /api/sessions/abc/generate HTTP/1.1" 200', (), None)
    assert flt.filter(rec_prog) is False
    assert flt.filter(rec_gen) is True




























