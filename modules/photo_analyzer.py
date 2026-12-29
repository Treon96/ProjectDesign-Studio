"""
Базовый CV-анализатор фотографий помещений (яркость, палитра, разрешение).
Работает быстро и локально как дополнение к Vision-анализу ИИ.
"""
from PIL import Image, ImageStat


def analyze_room_photo(uploaded_file) -> dict:
    """
    Анализирует изображение (UploadedFile или путь к файлу).
    Возвращает метрики освещённости, доминирующие цвета и базовый тип отделки.
    """
    try:
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        image = Image.open(uploaded_file).convert("RGB")
        width, height = image.size

        stat = ImageStat.Stat(image.convert("L"))
        avg_brightness = stat.mean[0]

        if avg_brightness < 85:
            light_eval = "Низкая освещённость (помещение затемнено)"
            light_badge = "warning"
            light_tip = "Рекомендуются светлые матовые стены с высоким LRV (>75%), тёплые зеркала и многоуровневый свет."
        elif avg_brightness > 165:
            light_eval = "Высокая освещённость (много естественного света)"
            light_badge = "success"
            light_tip = "Хороший дневной свет: можно смело использовать тёплые древесные фактуры и контрастные акценты."
        else:
            light_eval = "Умеренная освещённость (сбалансированный дневной свет)"
            light_badge = "info"
            light_tip = "Универсальный уровень света: подойдут спокойные натуральные оттенки и зональное освещение 2700–3500K."

        small_img = image.resize((150, 150))
        quantized = small_img.quantize(colors=4)
        palette = quantized.getpalette()[:12]

        dominant_colors = []
        total_saturation = 0.0
        for i in range(0, len(palette), 3):
            r, g, b = palette[i], palette[i + 1], palette[i + 2]
            hex_code = f"#{r:02x}{g:02x}{b:02x}".upper()
            max_c, min_c = max(r, g, b), min(r, g, b)
            total_saturation += (max_c - min_c) / (max_c + 0.001)
            dominant_colors.append({"hex": hex_code, "rgb": (r, g, b)})

        avg_saturation = total_saturation / max(len(dominant_colors), 1)
        if avg_saturation < 0.14 and (85 < avg_brightness < 165):
            stage_eval = "Черновая отделка / нейтральная база (бетон или white box)"
            stage_tip = "Чистая основа для отделки с нуля и свободной разводки электрики."
        else:
            stage_eval = "Помещение с текущей отделкой / мебелью (требуется редизайн)"
            stage_tip = "В комнате есть обои, напольное покрытие или мебель — локальный ИИ перерисует их с сохранением геометрии окон и стен."

        return {
            "success": True,
            "width": width,
            "height": height,
            "brightness_value": round(avg_brightness, 1),
            "light_eval": light_eval,
            "light_badge": light_badge,
            "light_tip": light_tip,
            "dominant_colors": dominant_colors,
            "stage_eval": stage_eval,
            "stage_tip": stage_tip,
        }
    except Exception as e:
        return {"success": False, "error": str(e)}
