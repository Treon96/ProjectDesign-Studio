"""
Генератор полноценного многостраничного PDF-буклета дизайн-проекта.
Исправления и возможности:
  - Очистка эмодзи/спецсимволов (никаких □ в Windows Arial) и подмена «Авто (определить по фото...)» на реальное имя комнаты.
  - Взаимоисключающие режимы `layout_mode`: "collage_only" (по умолчанию, без дублирования раздела 3D-карточек) | "cards".
  - Пропорциональная цветовая шкала (ровно 100%) и таблица соотношения отделочных материалов в %.
  - Чёткий lossless PNG для 2D-чертежа высокого разрешения (без JPEG-мыла).
  - В разделе «ДО / ПОСЛЕ» сопоставляется КАЖДЫЙ исходный кадр со своей генерацией попарно (2 пары на страницу).
"""
from datetime import datetime
import io
import os
import re
from html import escape as _html_escape
from PIL import Image as PILImage
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    Image as RLImage,
    HRFlowable,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

FONT_NAME = "Helvetica"
FONT_BOLD = "Helvetica-Bold"

try:
    if os.path.exists("C:/Windows/Fonts/arial.ttf"):
        pdfmetrics.registerFont(TTFont("ArialRus", "C:/Windows/Fonts/arial.ttf"))
        FONT_NAME = "ArialRus"
    if os.path.exists("C:/Windows/Fonts/arialbd.ttf"):
        pdfmetrics.registerFont(TTFont("ArialRus-Bold", "C:/Windows/Fonts/arialbd.ttf"))
        FONT_BOLD = "ArialRus-Bold"
except Exception:
    pass


def _sanitize_printable_text(text: str) -> str:
    """Убирает эмодзи/пиктограммы, которые рендерятся как □ в шрифте Arial."""
    txt = str(text or "")
    replacements = {
        "✨": "", "★": "*", "⭐": "*", "🛋️": "", "🛋": "", "📐": "",
        "📷": "", "📸": "", "🎨": "", "💎": "", "⚡": "", "🚀": "",
        "🧩": "", "📄": "", "💾": "", "🗂️": "", "🗂": "", "📁": "",
        "⬇️": "", "⬇": "", "🔄": "", "🔍": "", "🧪": "", "🏠": "",
        "🚪": "", "🧱": "", "💡": "", "📏": "", "💰": "", "⚠️": "!",
        "⚠": "!", "✅": "", "☐": "", "☑": "", "↩️": "", "↩": "",
        "🗑️": "", "🗑": "", "👁️": "", "👁": "",
    }
    for k, v in replacements.items():
        txt = txt.replace(k, v)
    out = []
    for ch in txt:
        cp = ord(ch)
        if cp >= 0x1F000 or (0x2600 <= cp <= 0x27BF and cp not in (0x00D7,)) or (0x2B00 <= cp <= 0x2BFF) or (0xFE00 <= cp <= 0xFE0F):
            continue
        out.append(ch)
    cleaned = "".join(out)
    while "  " in cleaned:
        cleaned = cleaned.replace("  ", " ")
    return cleaned.strip()


def _resolve_human_room_name(raw_room: str, plan_data: dict | None = None, estimate_rows: list[dict] | None = None) -> str:
    cleaned = _sanitize_printable_text(raw_room)
    low = cleaned.lower()
    if cleaned and not low.startswith("авто") and "определить по фото" not in low:
        return cleaned
    diag = _sanitize_printable_text((plan_data or {}).get("photo_diagnosis") or "").lower()
    for word, ru in (
        ("спальн", "Спальня"),
        ("гостин", "Гостиная"),
        ("кухн", "Кухня"),
        ("ванн", "Ванная комната"),
        ("кабинет", "Кабинет"),
        ("офис", "Кабинет"),
        ("детск", "Детская комната"),
        ("прихож", "Прихожая"),
        ("коридор", "Прихожая"),
        ("лоджи", "Лоджия"),
        ("балкон", "Лоджия / Балкон"),
    ):
        if word in diag:
            return ru
    est_txt = " ".join(str(r.get("item", "")).lower() for r in (estimate_rows or []))
    if "кроват" in est_txt:
        return "Спальня"
    if "ванн" in est_txt or "унитаз" in est_txt or "раковин" in est_txt:
        return "Ванная комната"
    if "кухн" in est_txt or "холодильн" in est_txt:
        return "Кухня"
    if "диван" in est_txt or "тв-" in est_txt:
        return "Гостиная"
    return "Жилое помещение"


def _pil_to_rl_image(pil_img: PILImage.Image, max_w: float, max_h: float, quality: int = 90, fmt: str = "JPEG") -> RLImage:
    """Конвертирует PIL-изображение в ReportLab Image с сохранением пропорций (JPEG или lossless PNG)."""
    img_rgb = pil_img.convert("RGB")
    iw, ih = img_rgb.size
    ratio = min(max_w / max(1, iw), max_h / max(1, ih))
    buf = io.BytesIO()
    if str(fmt).upper() == "PNG":
        img_rgb.save(buf, format="PNG", compress_level=6)
    else:
        img_rgb.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return RLImage(buf, width=iw * ratio, height=ih * ratio)


def _is_dark_hex(hex_col: str) -> bool:
    s = str(hex_col or "").strip().lstrip("#")
    if len(s) != 6:
        return False
    try:
        r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
        return (0.299 * r + 0.587 * g + 0.114 * b) < 132.0
    except Exception:
        return False


def _normalize_palette_shares(colors_list: list[dict]) -> list[dict]:
    """Гарантирует явный целый share_pct для каждого цвета палитры с суммой ровно 100%."""
    if not colors_list:
        return []
    raw_items = []
    parsed_vals: list[float | None] = []
    for c in colors_list:
        role_txt = _sanitize_printable_text(c.get("role", c.get("desc", "")))
        sp = c.get("share_pct")
        val: float | None = None
        if sp is not None:
            try:
                val = max(0.0, float(sp))
            except Exception:
                val = None
        if val is None:
            m = re.search(r"(\d+(?:[.,]\d+)?)\s*%", role_txt)
            if m:
                val = float(m.group(1).replace(",", "."))
        clean_role = re.sub(r"\s*\(\s*\d+(?:[.,]\d+)?\s*%\s*\)", "", role_txt).strip(" ,;:-")
        parsed_vals.append(val)
        raw_items.append({**c, "role_clean": clean_role})

    n = len(raw_items)
    known_sum = sum(v for v in parsed_vals if v is not None)
    missing_idx = [i for i, v in enumerate(parsed_vals) if v is None]
    if missing_idx:
        if known_sum >= 98.0:
            # Даём последнему/неуказанным цветам по 5% за счёт самого крупного
            for i in missing_idx:
                parsed_vals[i] = 5.0
        else:
            rem = max(0.0, 100.0 - known_sum)
            share_each = rem / len(missing_idx)
            for i in missing_idx:
                parsed_vals[i] = share_each

    total = sum(v or 0.0 for v in parsed_vals)
    if total <= 0:
        ints = [100 // n] * n
        ints[0] += 100 - sum(ints)
    else:
        exact = [(max(1.0, v or 0.0) / total) * 100.0 for v in parsed_vals]
        ints = [max(1, int(round(x))) for x in exact]
        diff = 100 - sum(ints)
        if diff != 0:
            max_i = max(range(n), key=lambda k: ints[k])
            ints[max_i] = max(1, ints[max_i] + diff)

    out = []
    for item, pct in zip(raw_items, ints):
        out.append({**item, "share_pct": int(pct)})
    return out


def generate_project_pdf(
    project_data: dict,
    plan_data: dict,
    floorplan_png: bytes | None = None,
    before_img: PILImage.Image | None = None,
    after_img: PILImage.Image | None = None,
    after_views: list | None = None,
    estimate_rows: list[dict] | None = None,
    layout_shots: list[dict] | None = None,
    cover_img: PILImage.Image | None = None,
    collage_img: PILImage.Image | None = None,
    include_photo_redesign: bool = True,
    project_title: str = "",
    client_note: str = "",
    layout_mode: str = "collage_only",
    designer_name: str = "",
    include_diagnosis: bool = True,
    include_palette: bool = True,
) -> bytes:
    """Создаёт структурированный многостраничный PDF-буклет без дублирования и □-артефактов."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=34,
        leftMargin=34,
        topMargin=32,
        bottomMargin=38,
    )

    page_w, _page_h = A4
    usable_w = page_w - 68

    kicker_style = ParagraphStyle("Kicker", fontName=FONT_BOLD, fontSize=8.5, leading=11, textColor=colors.HexColor("#0284C7"), spaceAfter=4)
    title_style = ParagraphStyle("Title", fontName=FONT_BOLD, fontSize=20, leading=24, textColor=colors.HexColor("#0F172A"), spaceAfter=6)
    h2_style = ParagraphStyle("H2", fontName=FONT_BOLD, fontSize=12.5, leading=16, textColor=colors.HexColor("#0369A1"), spaceBefore=10, spaceAfter=6)
    shot_title_style = ParagraphStyle("ShotTitle", fontName=FONT_BOLD, fontSize=10.5, leading=13, textColor=colors.HexColor("#0F172A"), spaceAfter=2)
    body_style = ParagraphStyle("Body", fontName=FONT_NAME, fontSize=9.5, leading=13, textColor=colors.HexColor("#1E293B"))
    small_style = ParagraphStyle("Small", fontName=FONT_NAME, fontSize=8.5, leading=11, textColor=colors.HexColor("#475569"))

    human_room = _resolve_human_room_name(str(project_data.get("room", "")), plan_data=plan_data, estimate_rows=estimate_rows)
    disp_title = _sanitize_printable_text(project_title) or f"ДИЗАЙН-ПРОЕКТ: {human_room.upper()}"
    safe_designer = _sanitize_printable_text(designer_name)
    safe_footer_title = _sanitize_printable_text(project_title or human_room)[:48] or "Дизайн-проект"
    footer_left = f"ProjectDesign Studio • {safe_designer} • {safe_footer_title}" if safe_designer else f"ProjectDesign Studio • {safe_footer_title}"

    def _draw_footer(canvas, doc_obj):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
        canvas.setLineWidth(0.6)
        canvas.line(34, 28, page_w - 34, 28)
        canvas.setFont(FONT_NAME, 7.8)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawString(34, 16, footer_left)
        canvas.drawRightString(page_w - 34, 16, f"Стр. {doc_obj.page}")
        canvas.restoreState()

    width_m = float(project_data.get("width_m", 3.0) or 3.0)
    length_m = float(project_data.get("length_m", 4.0) or 4.0)
    height_m = project_data.get("height_m")
    area_m2 = project_data.get("area", round(width_m * length_m, 2))
    room_name = _html_escape(human_room)
    style_name = _html_escape(_sanitize_printable_text(project_data.get("style", "")))
    budget_name = _html_escape(_sanitize_printable_text(project_data.get("budget", "")))
    light_name = _html_escape(_sanitize_printable_text(project_data.get("light", "")))

    dims_txt = f"{width_m:.2f} × {length_m:.2f} м"
    if height_m:
        try:
            dims_txt += f" (H = {float(height_m):.2f} м)"
        except Exception:
            pass

    clean_layout_shots = [
        s for s in (layout_shots or [])
        if isinstance(s, dict) and s.get("image") is not None
    ]
    eff_mode = str(layout_mode or "collage_only").strip().lower()
    if eff_mode == "cards":
        show_collage = False
        show_cards = bool(clean_layout_shots)
    else:
        # Взаимоисключающий режим: приоритет всегда у сводного коллажа (без раздела 3D-карточек)
        eff_mode = "collage_only"
        show_collage = collage_img is not None
        show_cards = False
    use_structured_pages = bool(clean_layout_shots or collage_img is not None or cover_img is not None)

    story = []
    sec_num = 1

    # --- 1. Титульный лист / Паспорт проекта (БЕЗ дублирования палитры!) ---
    story.append(Paragraph("АЛЬБОМ ВИЗУАЛИЗАЦИИ И ПЛАНИРОВКИ", kicker_style))
    story.append(Paragraph(_html_escape(disp_title), title_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#0284C7"), spaceAfter=10))

    meta_rows = [
        [
            Paragraph(f"<b>Помещение:</b> {room_name}", body_style),
            Paragraph(f"<b>Стиль:</b> {style_name}", body_style),
        ],
        [
            Paragraph(f"<b>Габариты:</b> {_html_escape(dims_txt)} • <b>{_html_escape(str(area_m2))} м²</b>", body_style),
            Paragraph(f"<b>Сегмент:</b> {budget_name}", body_style),
        ],
        [
            Paragraph(f"<b>Освещение:</b> {light_name}", body_style),
            Paragraph(f"<b>Дата:</b> {datetime.now().strftime('%d.%m.%Y')}", body_style),
        ],
    ]
    if safe_designer:
        meta_rows.append([
            Paragraph(f"<b>Автор / дизайнер:</b> {_html_escape(safe_designer)}", body_style),
            Paragraph("", body_style),
        ])
    meta_tbl = Table(meta_rows, colWidths=[usable_w * 0.54, usable_w * 0.46])
    meta_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
        ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#CBD5E1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#E2E8F0")),
        ("PADDING", (0, 0), (-1, -1), 7),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(meta_tbl)

    if client_note or project_data.get("wishes"):
        story.append(Spacer(1, 8))
        note_val = _sanitize_printable_text(client_note or "")
        wish_val = _sanitize_printable_text(project_data.get("wishes") or "")
        if note_val:
            story.append(Paragraph(f"<b>Комментарий по проекту:</b> {_html_escape(note_val)}", body_style))
        if wish_val and wish_val != note_val:
            story.append(Paragraph(f"<b>Пожелания:</b> {_html_escape(wish_val)}", small_style))

    # Обложка
    hero_cover = cover_img
    cover_shot_id = None
    if hero_cover is None and use_structured_pages:
        ref_shot = next((s for s in clean_layout_shots if s.get("is_reference")), None)
        if ref_shot is not None:
            hero_cover = ref_shot.get("image")
            cover_shot_id = ref_shot.get("id")
        elif clean_layout_shots:
            hero_cover = clean_layout_shots[0].get("image")
            cover_shot_id = clean_layout_shots[0].get("id")
        elif after_img is not None:
            hero_cover = after_img

    if hero_cover is not None and use_structured_pages:
        story.append(Spacer(1, 14))
        story.append(_pil_to_rl_image(hero_cover, usable_w, 460, quality=92))
        story.append(Spacer(1, 6))
        story.append(Paragraph(f"<i>Главный ракурс проекта • {style_name}</i>", small_style))

    if use_structured_pages:
        story.append(PageBreak())
    else:
        story.append(Spacer(1, 8))

    # --- 2. Сводный коллаж (показывается только при layout_mode = "collage_only" или "both") ---
    if show_collage:
        story.append(Paragraph(f"{sec_num}. СВОДНЫЙ КОЛЛАЖ ПРОЕКТА", h2_style))
        sec_num += 1
        story.append(Spacer(1, 4))
        story.append(_pil_to_rl_image(collage_img, usable_w, 650, quality=91))
        story.append(Spacer(1, 6))
        story.append(Paragraph("Единый обзор выбранных ракурсов из каталога 3D-расстановки.", small_style))
        story.append(PageBreak())

    # --- 3. Выбранные ракурсы по 3D-расстановке (карточки без дублирования обложки, если кадров > 1) ---
    if show_cards:
        shots_for_cards = list(clean_layout_shots)
        if cover_shot_id is not None and len(shots_for_cards) > 1 and eff_mode == "cards":
            shots_for_cards = [s for s in shots_for_cards if s.get("id") != cover_shot_id] or shots_for_cards

        story.append(Paragraph(f"{sec_num}. ВИЗУАЛИЗАЦИИ ПО 3D-РАССТАНОВКЕ ({len(shots_for_cards)} шт.)", h2_style))
        sec_num += 1
        story.append(Paragraph("Ракурсы сгенерированы по единой технической 3D-сцене помещения.", small_style))
        story.append(Spacer(1, 8))

        for idx, sh in enumerate(shots_for_cards):
            lbl = _sanitize_printable_text(sh.get("label") or f"Ракурс {idx + 1}")
            if sh.get("is_reference"):
                lbl = f"{lbl} (эталон стиля)"
            note_txt = _sanitize_printable_text(sh.get("note") or "")
            block = [Paragraph(f"{idx + 1}. {_html_escape(lbl)}", shot_title_style)]
            if note_txt:
                block.append(Paragraph(_html_escape(note_txt), small_style))
            block.append(Spacer(1, 4))
            block.append(_pil_to_rl_image(sh["image"], usable_w - 8, 285, quality=92))
            block.append(Spacer(1, 12))
            story.append(KeepTogether(block))
            if (idx + 1) % 2 == 0 and idx + 1 < len(shots_for_cards):
                story.append(PageBreak())

    # --- 4. Парное сравнение ДО и ПОСЛЕ (КАЖДОЕ исходное фото со своей генерацией!) ---
    paired_views: list[tuple[PILImage.Image | None, PILImage.Image | None, int]] = []
    if after_views:
        for i, v in enumerate(after_views, start=1):
            if isinstance(v, dict):
                v_after = v.get("image")
                v_before = v.get("before")
                if v_before is None and i == 1:
                    v_before = before_img
                if v_after is not None or v_before is not None:
                    paired_views.append((v_before, v_after, int(v.get("view_idx", i - 1)) + 1))
            elif v is not None:
                paired_views.append((before_img if i == 1 else None, v, i))
    elif before_img is not None or after_img is not None:
        paired_views.append((before_img, after_img, 1))

    if include_photo_redesign and paired_views:
        if story and not isinstance(story[-1], PageBreak):
            story.append(PageBreak())
        story.append(Paragraph(f"{sec_num}. ВИЗУАЛИЗАЦИЯ ПРОЕКТА: ДО И ПОСЛЕ ({len(paired_views)} ракурс.)", h2_style))
        sec_num += 1
        half_w = usable_w / 2.0
        for p_idx, (b_im, a_im, v_num) in enumerate(paired_views):
            if b_im is not None and a_im is not None:
                t_imgs = Table(
                    [
                        [
                            Paragraph(f"<b>ДО (Исходный кадр {v_num})</b>", small_style),
                            Paragraph(f"<b>ПОСЛЕ (AI-дизайн, кадр {v_num})</b>", small_style),
                        ],
                        [
                            _pil_to_rl_image(b_im, half_w - 14, 240, quality=89),
                            _pil_to_rl_image(a_im, half_w - 14, 240, quality=90),
                        ],
                    ],
                    colWidths=[half_w, half_w],
                )
                t_imgs.setStyle(TableStyle([
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F8FAFC")),
                    ("PADDING", (0, 0), (-1, -1), 6),
                ]))
                story.append(KeepTogether([t_imgs, Spacer(1, 12)]))
            else:
                single = a_im if a_im is not None else b_im
                tag = f"ПОСЛЕ (кадр {v_num})" if a_im is not None else f"ДО (кадр {v_num})"
                story.append(KeepTogether([
                    Paragraph(f"<b>{tag}</b>", small_style),
                    Spacer(1, 3),
                    _pil_to_rl_image(single, min(460, usable_w), 240, quality=90),
                    Spacer(1, 12),
                ]))
            if (p_idx + 1) % 2 == 0 and p_idx + 1 < len(paired_views):
                story.append(PageBreak())

    # --- 5. Анализ, зонирование, единая палитра и 2D-план ---
    if include_diagnosis:
        story.append(Spacer(1, 8))
        story.append(Paragraph(f"{sec_num}. ДИАГНОСТИКА ПОМЕЩЕНИЯ И ЗОНИРОВАНИЕ", h2_style))
        sec_num += 1
        diag = _sanitize_printable_text((plan_data or {}).get("photo_diagnosis", ""))
        if diag:
            story.append(Paragraph(_html_escape(diag), body_style))
            story.append(Spacer(1, 4))
        for note in (plan_data or {}).get("zoning_plan", []):
            story.append(Paragraph(f"• {_html_escape(_sanitize_printable_text(note))}", body_style))
        if project_data.get("wishes") and not use_structured_pages:
            story.append(Spacer(1, 4))
            story.append(Paragraph(f"<b>Особые пожелания:</b> {_html_escape(_sanitize_printable_text(project_data['wishes']))}", body_style))

    colors_list = (plan_data or {}).get("colors", [])[:4]
    if include_palette:
        pal_block = [Paragraph(f"{sec_num}. ЦВЕТОВАЯ КАРТА И МАТЕРИАЛЫ", h2_style)]
        sec_num += 1
        if colors_list:
            pal_block.extend(_build_palette_table(colors_list, usable_w, small_style))
            pal_block.append(Spacer(1, 8))
        pal_block.append(_build_materials_share_table(project_data, plan_data, usable_w, body_style, small_style))
        materials_txt = _sanitize_printable_text((plan_data or {}).get("materials", ""))
        if materials_txt:
            pal_block.append(Spacer(1, 5))
            pal_block.append(Paragraph(f"<b>Описание отделки и материалов:</b> {_html_escape(materials_txt)}", body_style))
        story.append(KeepTogether(pal_block))

    if floorplan_png:
        story.append(Spacer(1, 8))
        fp_block = [Paragraph(f"{sec_num}. АРХИТЕКТУРНО-ПЛАНИРОВОЧНЫЙ 2D-ЧЕРТЁЖ", h2_style)]
        sec_num += 1
        fp_pil = PILImage.open(io.BytesIO(floorplan_png))
        fp_block.append(_pil_to_rl_image(fp_pil, usable_w - 4, 430, fmt="PNG"))
        fp_block.append(Spacer(1, 6))
        story.append(KeepTogether(fp_block))

    # --- 6. Смета и спецификация мебели ---
    if estimate_rows is not None or (plan_data or {}).get("furniture"):
        story.append(Paragraph(f"{sec_num}. СПЕЦИФИКАЦИЯ МЕБЕЛИ, СМЕТА И СЦЕНАРИИ СВЕТА", h2_style))
        sec_num += 1
        if estimate_rows:
            furn_rows = [[
                Paragraph("<b>Позиция / Работа</b>", body_style),
                Paragraph("<b>Габариты / Объём</b>", body_style),
                Paragraph("<b>Источник / Ссылка</b>", body_style),
                Paragraph("<b>Цена</b>", body_style),
            ]]
            ft_styles = [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 5),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
            for r_idx, row in enumerate(estimate_rows, start=1):
                is_tot = bool(row.get("is_total"))
                item_txt = _html_escape(_sanitize_printable_text(row.get("item", "")))
                note_raw = _sanitize_printable_text(row.get("note", ""))
                size_txt = _html_escape(_sanitize_printable_text(row.get("size", "—")))
                src_txt = _html_escape(_sanitize_printable_text(row.get("source_tag", "")))
                price_txt = _html_escape(_sanitize_printable_text(row.get("price", "—")))
                raw_url = str(row.get("url") or "").strip()
                valid_url = raw_url if raw_url.lower().startswith(("http://", "https://")) else ""
                url_lbl = _sanitize_printable_text(row.get("url_label") or "") or "Открыть товар"
                if is_tot:
                    ft_styles.append(("BACKGROUND", (0, r_idx), (-1, r_idx), colors.HexColor("#ECFDF5")))
                    furn_rows.append([
                        Paragraph(f"<b>{item_txt}</b>", body_style),
                        Paragraph(f"<b>{size_txt}</b>", body_style),
                        Paragraph(f"<b>{src_txt}</b>", small_style),
                        Paragraph(f"<b>{price_txt}</b>", body_style),
                    ])
                else:
                    col1_html = item_txt
                    if note_raw:
                        col1_html += f'<br/><font size="7.8" color="#475569">{_html_escape(note_raw)}</font>'
                    if valid_url:
                        safe_href = _html_escape(valid_url, quote=True)
                        link_html = f'<a href="{safe_href}" color="#0284C7"><u>{_html_escape(url_lbl)}</u></a>'
                        col3_html = f"{link_html}<br/><font size=\"7.5\" color=\"#64748B\">{src_txt}</font>" if (src_txt and src_txt != url_lbl) else link_html
                    else:
                        col3_html = src_txt
                    furn_rows.append([
                        Paragraph(col1_html, body_style),
                        Paragraph(size_txt, body_style),
                        Paragraph(col3_html, small_style),
                        Paragraph(f"<b>{price_txt}</b>", body_style),
                    ])
            ft = Table(furn_rows, colWidths=[215, 88, 124, usable_w - 427], repeatRows=1)
            ft.setStyle(TableStyle(ft_styles))
            story.append(ft)
        elif (plan_data or {}).get("furniture"):
            furn_rows = [[
                Paragraph("<b>Предмет интерьера</b>", body_style),
                Paragraph("<b>Габариты</b>", body_style),
                Paragraph("<b>Ориентир цены</b>", body_style),
            ]]
            for f_item in (plan_data or {}).get("furniture", []):
                furn_rows.append([
                    Paragraph(_html_escape(_sanitize_printable_text(f_item.get("item", ""))), body_style),
                    Paragraph(_html_escape(_sanitize_printable_text(f_item.get("size", "—"))), body_style),
                    Paragraph(f"<b>{_html_escape(_sanitize_printable_text(f_item.get('price', '—')))}</b>", body_style),
                ])
            ft = Table(furn_rows, colWidths=[290, 110, usable_w - 400], repeatRows=1)
            ft.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 6),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]))
            story.append(ft)

        story.append(Spacer(1, 6))
        for l_note in (plan_data or {}).get("lighting", []):
            story.append(Paragraph(f"• {_html_escape(_sanitize_printable_text(l_note))}", small_style))

    story.append(Spacer(1, 12))
    story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#E2E8F0"), spaceAfter=6))
    story.append(Paragraph(f"Источник анализа: {_html_escape(_sanitize_printable_text((plan_data or {}).get('source', 'AI Architect 4.0')))}", small_style))

    doc.build(story, onFirstPage=_draw_footer, onLaterPages=_draw_footer)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes


def _build_palette_table(colors_list: list[dict], usable_w: float, small_style) -> list:
    """Строит пропорциональную 100%-шкалу цветов и карточки оттенков с явными долями в %."""
    norm = _normalize_palette_shares(colors_list)
    n = max(1, len(norm))
    col_w = usable_w / n

    # 1. Пропорциональная полоса 100%
    bar_widths = [max(34.0, usable_w * (c["share_pct"] / 100.0)) for c in norm]
    w_scale = usable_w / max(1.0, sum(bar_widths))
    bar_widths = [bw * w_scale for bw in bar_widths]
    bar_cells = []
    bar_styles = [
        ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#CBD5E1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#FFFFFF")),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
    ]
    for idx, c in enumerate(norm):
        hx = str(c.get("hex", "#CCCCCC"))
        txt_col = "#FFFFFF" if _is_dark_hex(hx) else "#0F172A"
        lbl = f"{c['share_pct']}%"
        bar_cells.append(Paragraph(f'<font color="{txt_col}" size="8.0"><b>{lbl}</b></font>', small_style))
        try:
            bar_styles.append(("BACKGROUND", (idx, 0), (idx, 0), colors.HexColor(hx)))
        except Exception:
            pass
    bar_tbl = Table([bar_cells], colWidths=bar_widths, rowHeights=[22])
    bar_tbl.setStyle(TableStyle(bar_styles))

    # 2. Детальные карточки цветов
    swatch_row = ["" for _ in norm]
    label_row = [
        Paragraph(
            f"<b>{_html_escape(_sanitize_printable_text(c.get('name', '')))} — {c['share_pct']}%</b><br/>"
            f"{_html_escape(_sanitize_printable_text(c.get('hex', '')))}<br/>"
            f"<i>{_html_escape(c.get('role_clean', ''))}</i>",
            small_style,
        )
        for c in norm
    ]
    ct = Table([swatch_row, label_row], colWidths=[col_w] * n, rowHeights=[20, None])
    t_style = [
        ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#CBD5E1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]
    for idx, c in enumerate(norm):
        hx = str(c.get("hex", "#CCCCCC"))
        try:
            t_style.append(("BACKGROUND", (idx, 0), (idx, 0), colors.HexColor(hx)))
        except Exception:
            pass
    ct.setStyle(TableStyle(t_style))
    return [bar_tbl, Spacer(1, 5), ct]


def _build_materials_share_table(project_data: dict, plan_data: dict, usable_w: float, body_style, small_style) -> Table:
    """Строит таблицу соотношения отделочных материалов в % (по площадям помещения, сумма = 100%)."""
    w_m = max(1.0, float((project_data or {}).get("width_m", 3.2) or 3.2))
    l_m = max(1.0, float((project_data or {}).get("length_m", 4.2) or 4.2))
    h_m = max(2.0, float((project_data or {}).get("height_m", 2.7) or 2.7))
    floor_m2 = w_m * l_m
    ceil_m2 = floor_m2
    wall_m2 = max(4.0, 2.0 * (w_m + l_m) * h_m * 0.86)  # вычет проёмов ~14%

    # Переводим физические поверхности в доли интерьера (78% отделка поверхностей + 15% мебель/текстиль + 7% акценты/фурнитура)
    surf_sum = wall_m2 + ceil_m2 + floor_m2
    pct_walls = int(round(78.0 * wall_m2 / surf_sum))
    pct_ceil = int(round(78.0 * ceil_m2 / surf_sum))
    pct_floor = int(round(78.0 * floor_m2 / surf_sum))
    pct_textile = 15
    pct_accents = max(1, 100 - (pct_walls + pct_ceil + pct_floor + pct_textile))

    mat_desc = _sanitize_printable_text((plan_data or {}).get("materials", ""))
    parts = [p.strip() for p in re.split(r"[,;]+", mat_desc) if p.strip()]
    def _pick(idx: int, fb: str) -> str:
        return parts[idx] if idx < len(parts) else fb

    rows = [
        [
            Paragraph("<b>Категория / Поверхность</b>", body_style),
            Paragraph("<b>Доля</b>", body_style),
            Paragraph("<b>Материал / Отделка</b>", body_style),
        ],
        [Paragraph("Стены", small_style), Paragraph(f"<b>{pct_walls}%</b>", small_style), Paragraph(_html_escape(_pick(0, "Базовая отделка стен (краска / штукатурка)")), small_style)],
        [Paragraph("Пол", small_style), Paragraph(f"<b>{pct_floor}%</b>", small_style), Paragraph(_html_escape(_pick(1, "Напольное покрытие (доска / кварцвинил / керамогранит)")), small_style)],
        [Paragraph("Потолок", small_style), Paragraph(f"<b>{pct_ceil}%</b>", small_style), Paragraph("Матовый окрашенный / натяжной потолок", small_style)],
        [Paragraph("Текстиль и фасады", small_style), Paragraph(f"<b>{pct_textile}%</b>", small_style), Paragraph(_html_escape(_pick(2, "Шторы, обивка, ковры и мебельные фасады")), small_style)],
        [Paragraph("Фурнитура и акценты", small_style), Paragraph(f"<b>{pct_accents}%</b>", small_style), Paragraph(_html_escape(_pick(3, "Светильники, металл, ручки и декор")), small_style)],
    ]
    tbl = Table(rows, colWidths=[142, 54, usable_w - 196])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("PADDING", (0, 0), (-1, -1), 5),
        ("ALIGN", (1, 0), (1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    return tbl
