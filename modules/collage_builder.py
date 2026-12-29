"""
Генератор презентационных коллажей высокого разрешения (Pillow)
из выбранных ракурсов каталога 3D-расстановки.
"""
from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps


_THEMES = {
    "light": {
        "bg": (248, 250, 252),
        "card": (255, 255, 255),
        "border": (203, 213, 225),
        "text": (15, 23, 42),
        "muted": (71, 85, 105),
        "accent": (2, 132, 199),
        "badge_bg": (15, 23, 42),
        "badge_fg": (248, 250, 252),
    },
    "dark": {
        "bg": (15, 23, 42),
        "card": (30, 41, 59),
        "border": (51, 65, 85),
        "text": (241, 245, 249),
        "muted": (148, 163, 184),
        "accent": (56, 189, 248),
        "badge_bg": (2, 132, 199),
        "badge_fg": (255, 255, 255),
    },
}


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Подбирает кириллический шрифт (Windows Arial / Linux DejaVu) с безопасным фолбэком."""
    candidates: list[Path] = []
    if bold:
        candidates.extend([
            Path("C:/Windows/Fonts/arialbd.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ])
    else:
        candidates.extend([
            Path("C:/Windows/Fonts/arial.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        ])
    for fp in candidates:
        try:
            if fp.is_file():
                return ImageFont.truetype(str(fp), size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def _fit_cover(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Заполняет прямоугольник без искажения пропорций (аккуратный center-crop)."""
    tw = max(16, int(target_w))
    th = max(16, int(target_h))
    return ImageOps.fit(img.convert("RGB"), (tw, th), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))


def _fit_contain(img: Image.Image, target_w: int, target_h: int, bg=(255, 255, 255)) -> Image.Image:
    """Вписывает изображение целиком без обрезки (для 2D-чертежа планировки)."""
    tw = max(16, int(target_w))
    th = max(16, int(target_h))
    canvas = Image.new("RGB", (tw, th), bg)
    rgb = img.convert("RGB")
    iw, ih = rgb.size
    if iw <= 0 or ih <= 0:
        return canvas
    scale = min((tw - 16) / iw, (th - 16) / ih)
    nw = max(1, int(round(iw * scale)))
    nh = max(1, int(round(ih * scale)))
    resized = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas.paste(resized, ((tw - nw) // 2, (th - nh) // 2))
    return canvas


def _truncate_text(draw: ImageDraw.ImageDraw, text: str, font, max_w: int) -> str:
    txt = str(text or "").strip()
    if not txt:
        return ""
    if draw.textlength(txt, font=font) <= max_w:
        return txt
    while len(txt) > 3 and draw.textlength(txt + "…", font=font) > max_w:
        txt = txt[:-1]
    return txt.rstrip() + "…"


def _sanitize_printable_text(text: str) -> str:
    """Убирает эмодзи и спецсимволы, превращающиеся в □ в Windows Arial."""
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
        if cp >= 0x2600 and cp not in (0x2013, 0x2014, 0x2022, 0x2026, 0x2116, 0x00AB, 0x00BB, 0x00B2, 0x00D7, 0x20BD):
            # Убираем пиктограммы/эмодзи, оставляя кириллицу, латиницу, типографику и ₽/×/²/№
            if cp >= 0x1F000 or (0x2600 <= cp <= 0x27BF) or (0x2B00 <= cp <= 0x2BFF) or (0xFE00 <= cp <= 0xFE0F):
                continue
        out.append(ch)
    cleaned = "".join(out)
    while "  " in cleaned:
        cleaned = cleaned.replace("  ", " ")
    return cleaned.strip()


def _draw_shot_tile(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    shot: dict[str, Any],
    box: tuple[int, int, int, int],
    palette: dict[str, tuple[int, int, int]],
    show_labels: bool,
    font_label,
    font_note,
    is_floorplan: bool = False,
) -> None:
    x0, y0, x1, y1 = box
    w = max(32, x1 - x0)
    h = max(32, y1 - y0)
    draw.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=palette["card"], outline=palette["border"], width=2)

    img_pad = 10
    cap_h = 0
    if show_labels:
        cap_h = 56 if str(shot.get("note") or "").strip() else 36
    img_w = max(16, w - img_pad * 2)
    img_h = max(16, h - img_pad * 2 - cap_h)

    src_img = shot.get("image")
    if isinstance(src_img, Image.Image):
        if is_floorplan:
            fitted = _fit_contain(src_img, img_w, img_h, bg=(255, 255, 255))
        else:
            fitted = _fit_cover(src_img, img_w, img_h)
        canvas.paste(fitted, (x0 + img_pad, y0 + img_pad))
        draw.rectangle([x0 + img_pad, y0 + img_pad, x0 + img_pad + img_w, y0 + img_pad + img_h], outline=palette["border"], width=1)

    if show_labels:
        tx = x0 + img_pad + 2
        ty = y0 + img_pad + img_h + 8
        label = _sanitize_printable_text(shot.get("label") or "Ракурс")
        if shot.get("is_reference"):
            label = f"{label} (эталон)"
        label_fit = _truncate_text(draw, label, font_label, img_w - 4)
        draw.text((tx, ty), label_fit, fill=palette["text"], font=font_label)
        note = _sanitize_printable_text(shot.get("note") or "")
        if note:
            note_fit = _truncate_text(draw, note, font_note, img_w - 4)
            draw.text((tx, ty + 24), note_fit, fill=palette["muted"], font=font_note)


def _grid_dims(n: int, template: str) -> tuple[int, int]:
    if n <= 1:
        return 1, 1
    t = str(template or "auto").strip().lower()
    if t == "grid_2x2":
        cols = 2
        rows = max(1, int(math.ceil(n / cols)))
        return cols, rows
    if t == "grid_3x2":
        cols = 3 if n >= 3 else 2
        rows = max(1, int(math.ceil(n / cols)))
        return cols, rows
    if n == 2:
        return 2, 1
    if n <= 4:
        return 2, 2
    if n <= 6:
        return 3, 2
    if n <= 9:
        return 3, 3
    cols = 4
    rows = int(math.ceil(n / cols))
    return cols, rows


def build_layout_collage(
    shots: list[dict[str, Any]],
    template: str = "auto",
    theme: str = "light",
    title: str = "",
    subtitle: str = "",
    floorplan_png: bytes | None = None,
    palette_colors: list[dict[str, Any]] | None = None,
    show_labels: bool = True,
    canvas_width: int = 2400,
) -> Image.Image:
    """
    Собирает аккуратный презентационный коллаж высокого разрешения из ракурсов каталога.

    Поддерживаемые шаблоны:
      - "auto" — автоматическая сетка (1×1, 2×1, 2×2, 3×2, 3×3)
      - "grid_2x2" — сетка 2 колонки
      - "grid_3x2" — сетка 3 колонки
      - "hero" — 1 крупный эталонный кадр слева + дополнительные ракурсы справа
      - "presentation" — презентационный лист: шапка, главный + доп. ракурсы, 2D-план, палитра
    """
    valid_shots = [s for s in (shots or []) if isinstance(s, dict) and isinstance(s.get("image"), Image.Image)]
    if not valid_shots:
        raise ValueError("Не передано ни одного изображения для сборки коллажа")

    tmpl = str(template or "auto").strip().lower()
    if tmpl not in ("auto", "grid_2x2", "grid_3x2", "hero", "presentation"):
        tmpl = "auto"
    pal = _THEMES.get(str(theme or "light").strip().lower(), _THEMES["light"])

    cw = max(1200, min(3600, int(canvas_width)))
    pad = 44
    gap = 24
    inner_w = cw - pad * 2

    font_title = _load_font(44, bold=True)
    font_sub = _load_font(24, bold=False)
    font_label = _load_font(21, bold=True)
    font_note = _load_font(17, bold=False)
    font_hex = _load_font(18, bold=True)

    title = _sanitize_printable_text(title)
    subtitle = _sanitize_printable_text(subtitle)
    header_h = 0
    if title or subtitle or tmpl == "presentation":
        header_h = 104 if subtitle else 72

    palette_h = 0
    clean_colors = (palette_colors or [])[:4] if tmpl == "presentation" else []
    if clean_colors:
        palette_h = 116

    # Подготовка опционального 2D-плана (только для presentation)
    fp_shot: dict[str, Any] | None = None
    if tmpl == "presentation" and floorplan_png:
        try:
            fp_img = Image.open(io.BytesIO(floorplan_png)).convert("RGB")
            fp_shot = {"image": fp_img, "label": "2D-планировка", "note": "", "is_reference": False}
        except Exception:
            fp_shot = None

    cap_extra = 52 if show_labels else 0

    if tmpl == "hero" and len(valid_shots) >= 2:
        sec_shots = valid_shots[1:]
        hero_w = int(round(inner_w * 0.60)) - gap // 2
        side_w = inner_w - hero_w - gap
        content_h = max(920, int(round(hero_w * 0.72)) + cap_extra)
        if len(sec_shots) >= 4:
            content_h = max(content_h, 1180)
        ch = pad * 2 + header_h + content_h
        canvas = Image.new("RGB", (cw, ch), pal["bg"])
        draw = ImageDraw.Draw(canvas)
        y_top = _draw_header(draw, pad, inner_w, header_h, title, subtitle, pal, font_title, font_sub)
        _draw_shot_tile(canvas, draw, valid_shots[0], (pad, y_top, pad + hero_w, y_top + content_h), pal, show_labels, font_label, font_note)

        # Правая колонка: до 3 в ряд по вертикали, если больше — 2 колонки
        sx0 = pad + hero_w + gap
        if len(sec_shots) <= 3:
            n_r = len(sec_shots)
            rh = (content_h - gap * (n_r - 1)) // n_r
            for i, sh in enumerate(sec_shots):
                ry0 = y_top + i * (rh + gap)
                ry1 = (y_top + content_h) if i == n_r - 1 else (ry0 + rh)
                _draw_shot_tile(canvas, draw, sh, (sx0, ry0, sx0 + side_w, ry1), pal, show_labels, font_label, font_note)
        else:
            scols = 2
            srows = int(math.ceil(len(sec_shots) / scols))
            sw = (side_w - gap) // 2
            rh = (content_h - gap * (srows - 1)) // srows
            for i, sh in enumerate(sec_shots):
                r, c = divmod(i, scols)
                tx0 = sx0 + c * (sw + gap)
                tx1 = (sx0 + side_w) if c == scols - 1 else (tx0 + sw)
                ty0 = y_top + r * (rh + gap)
                ty1 = (y_top + content_h) if r == srows - 1 else (ty0 + rh)
                _draw_shot_tile(canvas, draw, sh, (tx0, ty0, tx1, ty1), pal, show_labels, font_label, font_note)
        return canvas

    if tmpl == "presentation":
        hero = valid_shots[0]
        extras = valid_shots[1:]
        if fp_shot is not None:
            extras = extras + [fp_shot]
        top_h = 840
        bottom_rows = 0
        bottom_h = 0
        if extras:
            bcols = min(3, max(1, len(extras)))
            bottom_rows = int(math.ceil(len(extras) / bcols))
            bw = (inner_w - gap * (bcols - 1)) // bcols
            bh = min(460, max(320, int(round(bw * 0.66)) + cap_extra))
            bottom_h = bottom_rows * bh + gap * (bottom_rows - 1) + gap
        else:
            bcols, bw, bh = 1, inner_w, 0

        ch = pad * 2 + header_h + top_h + bottom_h + (palette_h + gap if clean_colors else 0)
        canvas = Image.new("RGB", (cw, ch), pal["bg"])
        draw = ImageDraw.Draw(canvas)
        y_top = _draw_header(draw, pad, inner_w, header_h, title or "ДИЗАЙН-ПРОЕКТ ИНТЕРЬЕРА", subtitle, pal, font_title, font_sub)

        _draw_shot_tile(canvas, draw, hero, (pad, y_top, pad + inner_w, y_top + top_h), pal, show_labels, font_label, font_note)
        cur_y = y_top + top_h + gap

        if extras:
            for i, sh in enumerate(extras):
                r, c = divmod(i, bcols)
                tx0 = pad + c * (bw + gap)
                tx1 = (pad + inner_w) if c == bcols - 1 else (tx0 + bw)
                ty0 = cur_y + r * (bh + gap)
                ty1 = ty0 + bh
                _draw_shot_tile(
                    canvas, draw, sh, (tx0, ty0, tx1, ty1), pal, show_labels, font_label, font_note,
                    is_floorplan=(sh is fp_shot),
                )
            cur_y += bottom_rows * bh + gap * (bottom_rows - 1) + gap

        if clean_colors:
            _draw_palette_strip(draw, pad, cur_y, inner_w, palette_h, clean_colors, pal, font_hex, font_note)
        return canvas

    # Стандартная ровная сетка (auto / grid_2x2 / grid_3x2)
    cols, rows = _grid_dims(len(valid_shots), tmpl)
    tile_w = (inner_w - gap * (cols - 1)) // cols
    tile_h = max(360, int(round(tile_w * 0.68)) + cap_extra)
    content_h = rows * tile_h + gap * (rows - 1)
    ch = pad * 2 + header_h + content_h

    canvas = Image.new("RGB", (cw, ch), pal["bg"])
    draw = ImageDraw.Draw(canvas)
    y_top = _draw_header(draw, pad, inner_w, header_h, title, subtitle, pal, font_title, font_sub)

    for i, sh in enumerate(valid_shots):
        r, c = divmod(i, cols)
        # Если в последнем ряду меньше элементов, растягиваем красиво по центру
        row_start = r * cols
        items_in_row = min(cols, len(valid_shots) - row_start)
        row_w = items_in_row * tile_w + gap * (items_in_row - 1)
        offset_x = (inner_w - row_w) // 2
        tx0 = pad + offset_x + c * (tile_w + gap)
        tx1 = tx0 + tile_w
        ty0 = y_top + r * (tile_h + gap)
        ty1 = ty0 + tile_h
        _draw_shot_tile(canvas, draw, sh, (tx0, ty0, tx1, ty1), pal, show_labels, font_label, font_note)

    return canvas


def _draw_header(draw, pad: int, inner_w: int, header_h: int, title: str, subtitle: str, pal, font_title, font_sub) -> int:
    if header_h <= 0:
        return pad
    if title:
        draw.text((pad, pad - 4), _truncate_text(draw, _sanitize_printable_text(title), font_title, inner_w), fill=pal["text"], font=font_title)
    if subtitle:
        draw.text((pad, pad + 50), _truncate_text(draw, _sanitize_printable_text(subtitle), font_sub, inner_w), fill=pal["muted"], font=font_sub)
    line_y = pad + header_h - 14
    draw.line([(pad, line_y), (pad + inner_w, line_y)], fill=pal["accent"], width=3)
    return pad + header_h


def _draw_palette_strip(draw, x0: int, y0: int, width: int, height: int, colors_list: list[dict[str, Any]], pal, font_hex, font_note) -> None:
    draw.rounded_rectangle([x0, y0, x0 + width, y0 + height], radius=12, fill=pal["card"], outline=pal["border"], width=2)
    n = len(colors_list)
    sw_gap = 18
    sw_pad = 16
    sw_w = (width - sw_pad * 2 - sw_gap * (n - 1)) // n
    for i, c in enumerate(colors_list):
        sx0 = x0 + sw_pad + i * (sw_w + sw_gap)
        sx1 = sx0 + sw_w
        hx = str(c.get("hex") or "#CBD5E1").strip()
        try:
            rgb = tuple(int(hx.lstrip("#")[j:j + 2], 16) for j in (0, 2, 4))
        except Exception:
            rgb = (203, 213, 225)
        draw.rounded_rectangle([sx0, y0 + 14, sx1, y0 + 62], radius=8, fill=rgb, outline=pal["border"], width=1)
        name = _truncate_text(draw, str(c.get("name") or hx), font_hex, sw_w)
        role = _truncate_text(draw, f"{hx} • {str(c.get('role') or '')}".strip(" •"), font_note, sw_w)
        draw.text((sx0, y0 + 68), name, fill=pal["text"], font=font_hex)
        draw.text((sx0, y0 + 91), role, fill=pal["muted"], font=font_note)
