"""Автотесты этапов 1–5: 2D-чертёж 2× с реальной дверью, взаимоисключающий PDF, % палитры/материалов,
выбор стиля в техсцене и контроль расхождения по промпту, Тихая студия (D-02), A-06 и A-07."""
from __future__ import annotations

import io
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(APP_DIR)
for _p in (APP_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import backend.main as main_mod  # noqa: E402
from modules.ai_architect import STYLE_DEFINITIONS  # noqa: E402
from modules.floorplan_generator import generate_variant_floorplan  # noqa: E402
from modules.pdf_generator import _normalize_palette_shares, generate_project_pdf  # noqa: E402


def _make_img(color=(210, 200, 190), size=(320, 240)) -> Image.Image:
    return Image.new("RGB", size, color)


def test_floorplan_hires_and_explicit_door_position():
    # Дверь стоит на ПРАВОЙ стене вверху, а не в шаблонном нижнем левом углу
    layout = {
        "room_type": "Спальня",
        "width_m": 3.2,
        "length_m": 4.2,
        "window_wall": "Сверху (Север)",
        "door_wall": "Снизу (Юг)",
        "items": [
            {"id": "d1", "kind": "door", "label": "Дверь", "x_m": 3.06, "y_m": 0.65, "w_m": 0.9, "d_m": 0.14, "h_m": 2.1},
            {"id": "c1", "kind": "armchair", "label": "Кресло", "x_m": 0.2, "y_m": 3.1, "w_m": 0.78, "d_m": 0.8, "h_m": 0.82},
        ],
    }
    png = generate_variant_floorplan(layout)
    im = Image.open(io.BytesIO(png)).convert("RGB")
    assert im.size == (2300, 1560), f"Ожидали 2× Hi-Res 2300x1560, получили {im.size}"
    arr = np.array(im)
    # Ищем красное полотно двери (#DC2626 -> R>190, G<60, B<60)
    red_mask = (arr[:, :, 0] > 190) & (arr[:, :, 1] < 65) & (arr[:, :, 2] < 65)
    ys, xs = np.where(red_mask)
    assert len(xs) > 50, "Красное полотно двери не найдено на чертеже"
    # Дверь должна находиться в ПРАВОЙ верхней половине комнаты (а не в нижнем левом углу у кресла!)
    assert float(xs.mean()) > im.width * 0.5, f"Дверь оказалась слева (mean_x={xs.mean():.1f})"
    assert float(ys.mean()) < im.height * 0.5, f"Дверь оказалась снизу (mean_y={ys.mean():.1f})"


def test_style_definitions_sum_to_100_and_pdf_palette_normalization():
    assert len(STYLE_DEFINITIONS) >= 16
    for name, st_def in STYLE_DEFINITIONS.items():
        cols = st_def.get("colors") or []
        assert cols, f"Нет цветов у стиля {name}"
        shares = [int(c.get("share_pct", 0)) for c in cols]
        assert sum(shares) == 100, f"Сумма share_pct для {name} = {sum(shares)}, ожидалось 100"

    # Неполная палитра также должна нормализоваться ровно до 100%
    norm = _normalize_palette_shares([
        {"name": "Белый", "hex": "#FFFFFF", "role": "Стены (60%)"},
        {"name": "Дуб", "hex": "#D5B08C", "role": "Пол (30%)"},
        {"name": "Графит", "hex": "#222222", "role": "Детали"},
    ])
    assert sum(c["share_pct"] for c in norm) == 100


def test_pdf_mutually_exclusive_collage_vs_cards(monkeypatch):
    import modules.pdf_generator as pdf_mod

    captured_texts: list[str] = []
    orig_paragraph = pdf_mod.Paragraph

    def _spy_paragraph(text, style, *args, **kwargs):
        captured_texts.append(str(text))
        return orig_paragraph(text, style, *args, **kwargs)

    monkeypatch.setattr(pdf_mod, "Paragraph", _spy_paragraph)

    shots = [
        {"id": "s1", "label": "Угол 1", "image": _make_img((230, 225, 215)), "is_reference": True},
        {"id": "s2", "label": "Угол 2", "image": _make_img((215, 220, 225)), "is_reference": False},
    ]
    col_im = _make_img((245, 244, 240), size=(800, 600))
    fp_png = generate_variant_floorplan({"width_m": 3.2, "length_m": 4.2, "items": []})
    proj = {"room": "Спальня", "width_m": 3.2, "length_m": 4.2, "height_m": 2.7, "style": "Скандинавский (Scandi)", "budget": "Стандарт", "light": "Умеренное освещение"}
    plan = {"colors": STYLE_DEFINITIONS["Скандинавский (Scandi)"]["colors"], "materials": STYLE_DEFINITIONS["Скандинавский (Scandi)"]["materials"], "photo_diagnosis": "Тест", "zoning_plan": ["Зона отдыха"], "lighting": ["Споты"]}

    # 1. Режим по умолчанию collage_only: коллаж есть, раздела 3D-карточек НЕТ
    captured_texts.clear()
    pdf_col = generate_project_pdf(project_data=proj, plan_data=plan, floorplan_png=fp_png, layout_shots=shots, collage_img=col_im)
    txt_col = "\n".join(captured_texts)
    assert pdf_col.startswith(b"%PDF") and len(pdf_col) > 6000
    assert "СВОДНЫЙ КОЛЛАЖ ПРОЕКТА" in txt_col
    assert "ВИЗУАЛИЗАЦИИ ПО 3D-РАССТАНОВКЕ" not in txt_col
    assert "55%" in txt_col and "30%" in txt_col and "10%" in txt_col and "5%" in txt_col
    assert "Категория / Поверхность" in txt_col

    # 2. Режим cards: карточки есть, коллажа НЕТ
    captured_texts.clear()
    pdf_cards = generate_project_pdf(project_data=proj, plan_data=plan, floorplan_png=fp_png, layout_shots=shots, collage_img=col_im, layout_mode="cards")
    txt_cards = "\n".join(captured_texts)
    assert pdf_cards.startswith(b"%PDF")
    assert "ВИЗУАЛИЗАЦИИ ПО 3D-РАССТАНОВКЕ" in txt_cards
    assert "СВОДНЫЙ КОЛЛАЖ ПРОЕКТА" not in txt_cards

    # 3. Legacy "both" теперь тоже взаимоисключающий (приоритет коллажа)
    captured_texts.clear()
    pdf_both = generate_project_pdf(project_data=proj, plan_data=plan, floorplan_png=fp_png, layout_shots=shots, collage_img=col_im, layout_mode="both")
    txt_both = "\n".join(captured_texts)
    assert pdf_both.startswith(b"%PDF")
    assert "СВОДНЫЙ КОЛЛАЖ ПРОЕКТА" in txt_both
    assert "ВИЗУАЛИЗАЦИИ ПО 3D-РАССТАНОВКЕ" not in txt_both


def test_style_mismatch_detection_and_clean_routing():
    ref = {
        "id": "r1",
        "style": "Скандинавский (Scandi)",
        "gen_style": "Скандинавский (Scandi)",
        "prompt_en": "scandinavian interior design, matte warm white walls, light natural oak floor",
        "custom_prompt": "",
        "style_fingerprint": main_mod._build_style_fingerprint(
            "Скандинавский (Scandi)",
            "scandinavian interior design, matte warm white walls, light natural oak floor",
        ),
    }
    assert main_mod._detect_style_mismatch(ref, "Скандинавский (Scandi)", "scandinavian interior design, white walls") is None
    mm = main_mod._detect_style_mismatch(ref, "Современный Лофт (Soft Loft)", "modern soft loft interior design, concrete wall, brick")
    assert mm is not None and mm["mismatch"] is True
    assert "Скандинавский" in mm["reason"] and "Лофт" in mm["reason"]

    # Расхождение по промпту даже в режиме «Без стиля»
    ref_custom = {
        "id": "r2",
        "style": "✨ Без стиля (своё описание)",
        "gen_style": "✨ Без стиля (своё описание)",
        "prompt_en": "industrial loft concrete brick dark steel",
        "custom_prompt": "тёмный лофт с бетоном и кирпичом",
    }
    mm_custom = main_mod._detect_style_mismatch(
        ref_custom,
        "✨ Без стиля (своё описание)",
        "french provence pastel lavender cream linen",
        "светлый прованс с лавандой",
    )
    assert mm_custom is not None and mm_custom["mismatch"] is True


def test_a06_pdf_options_saved_without_export_and_a07_csv_sanitization(tmp_path: Path, monkeypatch):
    client = TestClient(main_mod.app)
    r_sess = client.post("/api/sessions", json={"room_type": "Спальня", "width_m": 3.2, "length_m": 4.2})
    assert r_sess.status_code == 200
    sid = r_sess.json()["session_id"]

    # Создаём вариант и живую смету с формулами для проверки A-07
    sess = main_mod.store.get_session(sid)
    sess["layout_3d"] = {
        "width_m": 3.2,
        "length_m": 4.2,
        "height_m": 2.7,
        "window_wall": "Сверху (Север)",
        "door_wall": "Снизу (Юг)",
        "items": [{"id": "d1", "kind": "door", "label": "Дверь", "x_m": 3.06, "y_m": 0.65, "w_m": 0.9, "d_m": 0.14, "h_m": 2.1}],
    }
    sess["variants"]["Скандинавский (Scandi)"] = {
        "style": "Скандинавский (Scandi)",
        "image": _make_img((230, 225, 215)),
        "before": _make_img((180, 180, 180)),
        "views": [{"view_idx": 0, "image": _make_img((230, 225, 215)), "filename": "v0.png"}],
        "inspection": {"estimate_rows": []},
    }
    sess["active_variant_style"] = "Скандинавский (Scandi)"

    # A-06: сохраняем pdf_options через save-project БЕЗ вызова экспорта PDF
    monkeypatch.setattr(main_mod.store, "projects_root", str(tmp_path / "saved"))
    r_save = client.post(
        f"/api/sessions/{sid}/save-project",
        json={
            "title": "Тест PDF Options",
            "pdf_options": {
                "project_title": "Проект Без Экспорта",
                "designer_name": "Анна Тест",
                "layout_mode": "cards",
                "collage_template": "hero",
                "include_diagnosis": False,
                "include_palette": True,
                "include_floorplan": False,
            },
        },
    )
    assert r_save.status_code == 200
    pid = r_save.json()["project"]["project_id"]

    r_load = client.post(f"/api/projects/{pid}/load")
    assert r_load.status_code == 200
    po = r_load.json()["pdf_options"]
    assert po["project_title"] == "Проект Без Экспорта"
    assert po["designer_name"] == "Анна Тест"
    assert po["layout_mode"] == "cards"
    assert po["include_collage"] is False
    assert po["collage_template"] == "hero"
    assert po["include_diagnosis"] is False
    assert po["include_floorplan"] is False

    # A-06: отдельный PUT /pdf-options
    r_put = client.put(f"/api/sessions/{sid}/pdf-options", json={"layout_mode": "collage_only", "project_title": "Обновлённый"})
    assert r_put.status_code == 200
    assert r_put.json()["pdf_options"]["include_collage"] is True

    # Проверка A-07: CSV-экспорт нейтрализует формулы в обоих маршрутах
    assert main_mod._sanitize_csv_cell("-cmd") == "'-cmd"
    assert main_mod._sanitize_csv_cell("—") == "—"

    r_est = client.put(
        f"/api/sessions/{sid}/estimate",
        json={
            "rows": [
                {"item": "=HYPERLINK(\"http://evil\",\"Click\")", "size": "+1+2", "price_text": "1000", "note": "@SUM(A1:A2)", "url": "-cmd"},
                {"item": "-2+3", "size": "—", "price_text": "500", "note": "обычная строка", "url": "https://ozon.ru/item"},
            ]
        },
    )
    assert r_est.status_code == 200

    out_dir = tmp_path / "exports"
    r_exp = client.post(f"/api/sessions/{sid}/export-to-disk", json={"kind": "csv", "target_dir": str(out_dir)})
    assert r_exp.status_code == 200
    csv_txt = Path(r_exp.json()["path"]).read_text(encoding="utf-8-sig")
    assert "'=HYPERLINK" in csv_txt
    assert "'+1+2" in csv_txt
    assert "'@SUM(A1:A2)" in csv_txt
    assert "'-2+3" in csv_txt
    assert "https://ozon.ru/item" in csv_txt

    r_zip = client.get(f"/api/sessions/{sid}/download-design")
    assert r_zip.status_code == 200
    with zipfile.ZipFile(io.BytesIO(r_zip.content)) as zf:
        csv_name = next(n for n in zf.namelist() if n.endswith(".csv"))
        zip_csv = zf.read(csv_name).decode("utf-8-sig")
        assert "'=HYPERLINK" in zip_csv
        assert "'@SUM(A1:A2)" in zip_csv

    # GET /floorplan теперь возвращает живой Hi-Res 2300x1560 из layout_3d
    r_fp = client.get(f"/api/sessions/{sid}/floorplan")
    assert r_fp.status_code == 200
    assert Image.open(io.BytesIO(r_fp.content)).size == (2300, 1560)


def test_quiet_studio_tokens_and_html_contracts():
    css = (Path(APP_DIR) / "frontend" / "styles.css").read_text(encoding="utf-8")
    html = (Path(APP_DIR) / "frontend" / "index.html").read_text(encoding="utf-8")
    for tok in ("#F5F4F0", "#4F7662", "#27312D", "--zoom-card-min", ".style-mismatch-banner", ".palette-share-bar"):
        assert tok in css, f"В styles.css отсутствует токен Тихой студии: {tok}"
    for dom_id in (
        "btn-save-project-disk",
        "btn-open-projects-modal",
        "btn-open-logs",
        "btn-topbar-stop",
        "gpu-badge",
        "scene3d-style-select",
        "scene3d-custom-prompt",
        "scene3d-style-mismatch-warn",
        "btn-style-mismatch-new-cat",
        "btn-style-mismatch-unlock-ref",
        "pdf-layout-mode",
    ):
        assert f'id="{dom_id}"' in html, f"В index.html отсутствует id={dom_id}"
    assert "rgba(15,23,42" not in html, "В index.html остались тёмные inline-стили rgba(15,23,42)"


def test_dual_theme_motion_css_and_uikit_contracts():
    client = TestClient(main_mod.app)

    r_motion = client.get("/motion.css")
    assert r_motion.status_code == 200
    assert "text/css" in r_motion.headers.get("content-type", "")
    for cls in (".tab-indicator", ".as-drawer", ".cmdk-dialog", ".ui-ctx-menu", ".style-picker-popover"):
        assert cls in r_motion.text, f"В motion.css отсутствует класс {cls}"

    r_uikit = client.get("/ui-kit.js")
    assert r_uikit.status_code == 200
    assert "javascript" in r_uikit.headers.get("content-type", "")
    for sym in ("window.UIKit", "positionFloating", "initCommandPalette", "showContextMenu", "initStyleSwatchPicker"):
        assert sym in r_uikit.text, f"В ui-kit.js отсутствует {sym}"

    css = (Path(APP_DIR) / "frontend" / "styles.css").read_text(encoding="utf-8")
    for dark_tok in ("#131618", "#6F9E86", "#E7E5DF", ':root[data-theme="dark"]'):
        assert dark_tok in css, f"В styles.css отсутствует тёмный токен {dark_tok}"
    for light_tok in ('[data-theme="light"]', "#F5F4F0", "#4F7662", "#27312D"):
        assert light_tok in css, f"В styles.css отсутствует светлый токен {light_tok}"

    html = (Path(APP_DIR) / "frontend" / "index.html").read_text(encoding="utf-8")
    for token in (
        'href="motion.css"',
        'src="ui-kit.js"',
        'id="btn-theme-toggle"',
        'id="btn-command-palette"',
        'id="command-palette-modal"',
        'id="studio-context-menu"',
        'id="btn-scene3d-style-picker"',
        'id="dock-section-tabs"',
    ):
        assert token in html, f"В index.html отсутствует {token}"
    assert "rgba(14,165,233,0.10)" not in html, "В index.html остался старый голубой inline-стиль"
    for shell_tok in ("app-rail", "data-accent-pick", "passport-strip", "btn-header-cmdk", "reports-grid"):
        assert shell_tok in html, f"В index.html отсутствует элемент Architectural Dark Glass: {shell_tok}"
    assert "initAccent" in r_uikit.text, "В ui-kit.js отсутствует initAccent"
    assert ".hidden {\n  display: none !important;\n}" in r_motion.text or ".hidden" in r_motion.text


def test_block1_to_3_catalog_54_brush_mask_and_no_empty_buttons():
    import base64
    import re
    import backend.layout_renderer as lr

    assert len(lr.FURNITURE_CATALOG) >= 52, f"Ожидалось >=52 позиций каталога, получено {len(lr.FURNITURE_CATALOG)}"
    models_dir = Path(APP_DIR) / "frontend" / "models"
    missing_glb = [tpl["kind"] for tpl in lr.FURNITURE_CATALOG if not (models_dir / f"{tpl['kind']}.glb").is_file()]
    assert not missing_glb, f"Отсутствуют .glb модели для: {missing_glb}"

    # Проверка декодирования бинарной PNG-маски кисти (Tab 3)
    mask_img = Image.new("RGB", (64, 48), (0, 0, 0))
    for y in range(12, 32):
        for x in range(16, 44):
            mask_img.putpixel((x, y), (255, 255, 255))
    buf = io.BytesIO()
    mask_img.save(buf, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    decoded = main_mod._decode_binary_mask_data_url(data_url, (128, 96), expand_px=0)
    assert decoded is not None
    assert decoded.mode == "L"
    assert decoded.size == (128, 96)
    bbox = decoded.getbbox()
    assert bbox is not None and bbox[2] > bbox[0] and bbox[3] > bbox[1]

    # Проверка отсутствия случайно опустошённых <button ...></button>
    ignored_ids = {"btn-scene3d-style-picker", "btn-cam-shutter"}
    empty_btn_re = re.compile(r"<button\b([^>]*)>\s*</button>", re.IGNORECASE)
    id_re = re.compile(r'id="([^"]+)"')
    for fname in ("index.html", "app.js", "scene3d.js"):
        src = (Path(APP_DIR) / "frontend" / fname).read_text(encoding="utf-8")
        bad = []
        for m in empty_btn_re.finditer(src):
            attrs = m.group(1)
            idm = id_re.search(attrs)
            if idm and idm.group(1) in ignored_ids:
                continue
            bad.append(m.group(0))
        assert not bad, f"В {fname} найдены пустые кнопки: {bad}"


def test_stage1_to_3_negative_anchor_pdf_no_blank_collage_clean_and_ba_controls():
    from modules.collage_builder import build_layout_collage

    # 1. Ядро негативного промпта никогда не обрезается хвостом anti-тегов
    long_neg = (
        "old floral wallpaper, low quality, cartoon, anime, blurry, "
        + ", ".join([f"wall-mounted television variant {i}, extra mirror frame {i}, fabric dresser {i}" for i in range(12)])
    )
    trimmed = main_mod._trim_phrases_keep_tail(long_neg, max_words=62)
    for kw in ("low quality", "blurry", "cartoon", "sketch", "3d render", "wireframe"):
        assert kw in trimmed.lower(), f"Потерян обязательный негативный якорь '{kw}' в: {trimmed}"
    assert len(trimmed.split()) <= 68

    # 2. _resolve_effective_room_type синхронизирует Авто -> layout_3d["room_type"]
    fake_sess = {
        "config": {"room_type": "✨ Авто (определить по фото и тексту)"},
        "layout_3d": {"room_type": "Спальня"},
        "plan": {"room_type": "Ванная комната"},
    }
    assert main_mod._resolve_effective_room_type(fake_sess) == "Спальня"

    # 3. PDF не создаёт пустую страницу после коллажа
    im = _make_img((210, 200, 190), (640, 480))
    collage = build_layout_collage(
        shots=[{"image": im, "label": "Угол 1", "note": "Тест", "is_reference": True}],
        title="✨ Спальня • Сканди",
        subtitle="✨ Авто (определить по фото и тексту) • 3.4 × 4.2 м",
    )
    assert collage.size[0] >= 1200

    fp_png = generate_variant_floorplan({
        "room_type": "Спальня", "width_m": 3.4, "length_m": 4.2, "height_m": 2.7,
        "window_wall": "Слева (Запад)", "door_wall": "Справа (Восток)", "panoramic_window": True,
        "total_str": "117 200 ₽",
        "items": [{"kind": "bed", "label": "Кровать", "x_m": 1.0, "y_m": 0.4, "w_m": 1.6, "d_m": 2.0, "h_m": 1.0}],
    })
    pdf_bytes = generate_project_pdf(
        project_data={"room": "Спальня", "width_m": 3.4, "length_m": 4.2, "height_m": 2.7, "area": 14.3, "style": "Скандинавский (Scandi)", "budget": "Стандарт", "light": "Умеренное"},
        plan_data={"colors": [{"name": "Белый", "hex": "#F7F7F5", "role": "Стены 55%"}, {"name": "Дуб", "hex": "#D5B08C", "role": "Пол 30%"}, {"name": "Шалфей", "hex": "#8FA086", "role": "Текстиль 10%"}, {"name": "Графит", "hex": "#343A40", "role": "Акцент 5%"}], "materials": "Краска, дуб"},
        floorplan_png=fp_png,
        before_img=im,
        after_img=im,
        after_views=[{"view_idx": 0, "before": im, "image": im}],
        collage_img=collage,
        layout_shots=[{"id": "s1", "image": im, "label": "Угол 1", "is_reference": True}],
        layout_mode="collage_only",
        include_photo_redesign=True,
    )
    assert len(pdf_bytes) > 5000
    assert pdf_bytes.count(b"/Type /Page\n") + pdf_bytes.count(b"/Type /Page ") <= 5

    # 4. В UI есть явная кнопка «Удалить кадр» и inline ДО/ПОСЛЕ на обоих типах карточек
    html = (Path(APP_DIR) / "frontend" / "index.html").read_text(encoding="utf-8")
    app_js = (Path(APP_DIR) / "frontend" / "app.js").read_text(encoding="utf-8")
    assert 'id="btn-gallery-delete-shot"' in html and "Удалить кадр" in html
    assert "Очистить всё" in html
    assert "toggleInlineBeforeAfter(" in app_js
    assert app_js.count("toggleInlineBeforeAfter(") >= 3  # def + renderVariantsSection + renderLayoutCatalog
    assert "data-ba-float" in app_js


def test_desktop_launcher_quickedit_safe_log_and_pythonw(tmp_path):
    import importlib.util

    win_dir = Path(APP_DIR) / "windows"
    spec = importlib.util.spec_from_file_location("run_desktop_test", str(win_dir / "run_desktop.py"))
    assert spec is not None and spec.loader is not None
    rd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rd)

    # _disable_windows_console_quick_edit не должен падать ни в одном окружении
    rd._disable_windows_console_quick_edit()

    # _SafeLogStream корректно пишет UTF-8 (включая ₽, •, ✨) и не является tty
    log_file = tmp_path / "safe.log"
    stream = rd._SafeLogStream(str(log_file))
    assert stream.isatty() is False
    n = stream.write("Тест: 107 400 ₽ • ракурс 1/8 ✨\n")
    assert n > 0
    stream.flush()
    stream._fh.close()
    saved = log_file.read_text(encoding="utf-8")
    assert "107 400 ₽" in saved and "ракурс 1/8" in saved

    # WebView2 постоянное хранилище создаётся и не None
    wv_dir = Path(rd.resolve_webview_data_dir())
    assert wv_dir.is_dir()

    # .bat лаунчер должен запускать pythonw.exe без чёрного окна cmd.exe
    bat_txt = (win_dir / "Запустить приложение (Windows).bat").read_text(encoding="utf-8")
    assert "pythonw.exe" in bat_txt
    assert 'start ""' in bat_txt
    assert "TQDM_DISABLE" in (win_dir / "run_desktop.py").read_text(encoding="utf-8")


def test_portable_hf_cache_dir_fallback(monkeypatch, tmp_path):
    from modules import model_cache
    monkeypatch.setenv("PROJECTDESIGN_MODEL_CONFIG", str(tmp_path / "model_profiles.json"))

    # 1. Явная переменная HF_HOME имеет приоритет
    custom_dir = tmp_path / "custom_hf"
    monkeypatch.setenv("HF_HOME", str(custom_dir))
    assert model_cache.resolve_hf_cache_dir() == str(custom_dir)
    assert custom_dir.is_dir()

    # 2. Если HF_HOME не задана, а D:\AI_Models\huggingface отсутствует -> fallback в %LOCALAPPDATA%
    fake_local = tmp_path / "local_appdata"
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(fake_local))
    orig_isdir = model_cache.os.path.isdir
    monkeypatch.setattr(model_cache.os.path, "isdir", lambda p: False if p == model_cache.LEGACY_HF_CACHE_DIR else orig_isdir(p))
    resolved_fb = model_cache.resolve_hf_cache_dir()
    expected_fb = str(fake_local / "ProjectDesignApp" / "models_cache")
    assert resolved_fb == expected_fb
    assert Path(resolved_fb).is_dir()

    # 3. Если HF_HOME не задана, а D:\AI_Models\huggingface существует -> переиспользуется он
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setattr(model_cache.os.path, "isdir", lambda p: True if p == model_cache.LEGACY_HF_CACHE_DIR else orig_isdir(p))
    assert model_cache.resolve_hf_cache_dir() == model_cache.LEGACY_HF_CACHE_DIR
