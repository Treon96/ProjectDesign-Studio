"""Автотесты углублённого редактирования PDF и сметы: ручные цены (число/текст), свои пункты, ссылки http/https и защита, переопределения разделов PDF, сохранение на диск."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

APP_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = APP_DIR.parent
for p in (str(APP_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend import main as app_main  # noqa: E402
from modules.pdf_generator import generate_project_pdf  # noqa: E402


def _img(color=(190, 185, 175), size=(320, 240)) -> Image.Image:
    return Image.new("RGB", size, color)


def test_estimate_url_normalization_and_price_parsing():
    assert app_main._normalize_product_url("ozon.ru/product/sofa-123?from=share&utm=1") == "https://ozon.ru/product/sofa-123?from=share&utm=1"
    assert app_main._normalize_product_url("https://www.ikea.com/ru/item/1") == "https://www.ikea.com/ru/item/1"
    assert app_main._normalize_product_url("javascript:alert(1)") == ""
    assert app_main._normalize_product_url("data:text/html,<script>") == ""
    assert app_main._normalize_product_url("file:///C:/Windows/win.ini") == ""

    assert app_main._parse_price_number(None, "45 000 ₽") == 45000.0
    assert app_main._parse_price_number(None, "12\u00a0500.50 руб.") == 12500.5
    assert app_main._parse_price_number(None, "по запросу") is None
    assert app_main._extract_url_domain_label("https://www.wildberries.ru/catalog/1/detail.aspx") == "wildberries.ru"


def test_custom_estimate_crud_reset_and_pdf_hyperlinks(tmp_path: Path):
    client = TestClient(app_main.app)
    sid = client.post("/api/sessions", json={}).json()["session_id"]
    sess = app_main.store.get_session(sid)
    sess["variants"] = {
        "Сканди": {
            "style": "Сканди",
            "image": _img(),
            "before": _img((120, 120, 120)),
            "views": [{"view_idx": 0, "image": _img(), "before": _img((120, 120, 120))}],
            "inspection": {"estimate_rows": [], "layout_spec": None},
        }
    }
    sess["active_variant_style"] = "Сканди"
    sess["layout_3d"] = {
        "width_m": 3.5,
        "length_m": 4.2,
        "height_m": 2.7,
        "items": [{"id": "bed_0", "kind": "bed", "label": "Кровать", "w_m": 1.6, "d_m": 2.0, "h_m": 0.9, "x_m": 0.4, "y_m": 0.4}],
    }

    # Сохраняем пользовательскую смету с числом, текстом «по запросу», скрытой позицией и ссылками
    r_put = client.put(
        f"/api/sessions/{sid}/estimate",
        json={
            "rows": [
                {
                    "id": "r1",
                    "item": "Диван угловой",
                    "size": "240×160 см",
                    "price_num": 55000,
                    "price_text": "55 000 ₽",
                    "url": "https://ozon.ru/product/divan-77?color=beige&size=l",
                    "note": "Артикул OZ-77",
                    "included": True,
                },
                {
                    "id": "r2",
                    "item": "Шторы под заказ",
                    "size": "280 см",
                    "price_text": "по запросу",
                    "url": "wb.ru/catalog/999/detail.aspx",
                    "note": "Лён натуральный",
                    "included": True,
                },
                {
                    "id": "r3",
                    "item": "Исключённый декор",
                    "price_text": "99 000 ₽",
                    "url": "javascript:alert(1)",
                    "included": False,
                },
            ]
        },
    )
    assert r_put.status_code == 200, r_put.text
    data_put = r_put.json()
    assert data_put["custom_estimate_active"] is True
    live_rows = data_put["live_estimate_rows"]
    # Исключённая строка не попадает в итоговый экспорт, сумма только от r1 (55000)
    assert len(live_rows) == 3  # 2 включённых + 1 ИТОГО
    assert live_rows[1]["url"] == "https://wb.ru/catalog/999/detail.aspx"
    tot = live_rows[-1]
    assert tot["is_total"] is True
    assert tot["cost"] == 55000.0

    # Генерация PDF с расширенными переопределениями и кликабельными ссылками
    r_pdf = client.post(
        f"/api/sessions/{sid}/pdf",
        json={
            "project_title": "Авторский проект спальни",
            "designer_name": "Иван Иванов",
            "room_name_override": "Мастер-спальня",
            "style_override": "Тёплый минимализм",
            "diagnosis_override": "Перенесена рабочая зона к окну.",
            "materials_override": "Дуб натуральный, матовая краска Tikkurila.",
            "zoning_override": ["Зона сна у северной стены", "Зона хранения слева"],
            "lighting_override": ["Тёплые бра 2700K"],
            "include_diagnosis": True,
            "include_palette": True,
            "include_estimate": True,
        },
    )
    assert r_pdf.status_code == 200
    pdf_bytes = r_pdf.content
    assert pdf_bytes.startswith(b"%PDF")
    assert b"https://ozon.ru/product/divan-77?color=beige&size=l" in pdf_bytes
    assert b"https://wb.ru/catalog/999/detail.aspx" in pdf_bytes

    # Экспорт CSV содержит колонку Ссылка и Комментарий + экранированный пользовательский пункт
    r_csv = client.post(f"/api/sessions/{sid}/export-to-disk", json={"kind": "csv", "target_dir": str(tmp_path)})
    assert r_csv.status_code == 200
    csv_txt = Path(r_csv.json()["path"]).read_text(encoding="utf-8-sig")
    assert "Ссылка;Комментарий" in csv_txt
    assert "https://ozon.ru/product/divan-77?color=beige&size=l" in csv_txt
    assert "Артикул OZ-77" in csv_txt
    assert "Исключённый декор" not in csv_txt

    # Персистентность на диск (save -> load)
    r_save = client.post(f"/api/sessions/{sid}/save-project", json={"title": "Тест сметы"})
    assert r_save.status_code == 200
    pid = r_save.json()["project"]["project_id"]
    r_load = client.post(f"/api/projects/{pid}/load")
    assert r_load.status_code == 200
    loaded = r_load.json()
    assert loaded["custom_estimate_active"] is True
    assert len(loaded["custom_estimate_rows"]) == 3
    assert loaded["pdf_options"]["designer_name"] == "Иван Иванов"

    # Сброс к авторасчёту по техсцене
    r_reset = client.put(f"/api/sessions/{sid}/estimate", json={"reset_to_auto": True})
    assert r_reset.status_code == 200
    assert r_reset.json()["custom_estimate_active"] is False
    assert any(r.get("item") == "Кровать" for r in r_reset.json()["live_estimate_rows"])

    # Очистка тестового saved_project
    client.delete(f"/api/projects/{pid}")


def test_pdf_section_toggles_hide_diagnosis_and_palette():
    pdf_bytes = generate_project_pdf(
        project_data={"room": "Гостиная", "width_m": 4.0, "length_m": 5.0, "area": 20.0, "style": "Лофт"},
        plan_data={"photo_diagnosis": "Скрытая диагностика", "colors": [{"name": "Серый", "hex": "#64748B", "role": "База"}]},
        estimate_rows=[
            {"item": "Стол", "size": "140×80 см", "source_tag": "Вручную", "price": "25 000 ₽", "url": "https://example.com/table"},
            {"item": "ИТОГО", "size": "1 поз.", "source_tag": "Пользовательская смета", "price": "25 000 ₽", "is_total": True},
        ],
        designer_name="Дизайн Бюро",
        include_diagnosis=False,
        include_palette=False,
    )
    assert pdf_bytes.startswith(b"%PDF")
    assert b"https://example.com/table" in pdf_bytes
