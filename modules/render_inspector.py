"""
Интеллектуальный локальный инспектор сгенерированных дизайн-вариантов:
  1. Определяет реальные предметы интерьера и декора на сгенерированных ракурсах
     с помощью Zero-Shot детектора google/owlvit-base-patch32 (локально на CPU, кэш на D:).
  2. Анализирует геометрию исходных 1–3 фотографий (оценка протяжённости остекления и света).
  3. Строит индивидуальную смету для каждого варианта (отделка по площади + обнаруженные
     на картинках предметы мебели) с обязательной строкой «ИТОГО».
  4. Строит индивидуальную 2D-раскладку объектов (`layout_spec`) под реальную геометрию
     и стиль выбранного варианта для CAD-чертежа и 3D-сцены.
"""
from __future__ import annotations
import gc
import os
import math
import cv2
import numpy as np
from PIL import Image
from dotenv import load_dotenv

from modules.ai_architect import STYLE_DEFINITIONS, is_auto_room_type
from modules.model_cache import resolve_hf_cache_dir

ENV_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
load_dotenv(ENV_PATH, override=True)

CACHE_DIR = resolve_hf_cache_dir()

_DETECTOR_CACHE = {"owlvit": None, "failed": False, "error": ""}


# Каталог распознаваемых предметов интерьера с габаритами и вилкой цен (руб.)
INTERIOR_CATALOG: dict[str, dict] = {
    "sofa": {
        "kind": "sofa",
        "ru": "Диван мягкий",
        "dims_m": (2.0, 0.90),
        "prices": {"eco": 36000, "mid": 88000, "prem": 225000},
        "max_count": 1,
        "place_2d": True,
        "zone": "wall",
    },
    "armchair": {
        "kind": "armchair",
        "ru": "Кресло для отдыха",
        "dims_m": (0.78, 0.80),
        "prices": {"eco": 14500, "mid": 38000, "prem": 92000},
        "max_count": 2,
        "place_2d": True,
        "zone": "window_or_corner",
    },
    "ottoman pouf": {
        "kind": "pouf",
        "ru": "Мягкий пуф / банкетка",
        "dims_m": (0.62, 0.62),
        "prices": {"eco": 6500, "mid": 16500, "prem": 42000},
        "max_count": 1,
        "place_2d": True,
        "zone": "center",
    },
    "beanbag chair": {
        "kind": "pouf",
        "ru": "Кресло-мешок / большой мягкий пуф",
        "dims_m": (0.85, 0.85),
        "prices": {"eco": 7500, "mid": 18500, "prem": 46000},
        "max_count": 1,
        "place_2d": True,
        "zone": "center",
    },
    "knitted pouf": {
        "kind": "pouf",
        "ru": "Вязаный пуф / мягкая оттоманка",
        "dims_m": (0.65, 0.65),
        "prices": {"eco": 7000, "mid": 17500, "prem": 44000},
        "max_count": 1,
        "place_2d": True,
        "zone": "center",
    },
    "coffee table": {
        "kind": "coffee_table",
        "ru": "Журнальный / кофейный столик",
        "dims_m": (0.85, 0.55),
        "prices": {"eco": 6000, "mid": 16000, "prem": 44000},
        "max_count": 1,
        "place_2d": True,
        "zone": "center",
    },
    "dining table": {
        "kind": "dining_table",
        "ru": "Обеденный стол",
        "dims_m": (1.35, 0.85),
        "prices": {"eco": 16000, "mid": 42000, "prem": 115000},
        "max_count": 1,
        "place_2d": True,
        "zone": "center",
    },
    "desk": {
        "kind": "desk",
        "ru": "Рабочий / письменный стол",
        "dims_m": (1.20, 0.60),
        "prices": {"eco": 11000, "mid": 32000, "prem": 85000},
        "max_count": 1,
        "place_2d": True,
        "zone": "window_or_wall",
    },
    "chair": {
        "kind": "chair",
        "ru": "Стул дизайнерский",
        "dims_m": (0.48, 0.50),
        "prices": {"eco": 4500, "mid": 12000, "prem": 32000},
        "max_count": 4,
        "place_2d": True,
        "zone": "near_table",
    },
    "wardrobe cabinet": {
        "kind": "cabinet",
        "ru": "Встроенный шкаф / пенал",
        "dims_m": (1.20, 0.58),
        "prices": {"eco": 28000, "mid": 78000, "prem": 195000},
        "max_count": 1,
        "place_2d": True,
        "zone": "wall",
    },
    "bookshelf": {
        "kind": "bookshelf",
        "ru": "Стеллаж / система хранения",
        "dims_m": (0.90, 0.36),
        "prices": {"eco": 14000, "mid": 39000, "prem": 98000},
        "max_count": 1,
        "place_2d": True,
        "zone": "wall",
    },
    "chest of drawers": {
        "kind": "dresser",
        "ru": "Комод / тумба для хранения",
        "dims_m": (1.00, 0.46),
        "prices": {"eco": 14000, "mid": 36000, "prem": 92000},
        "max_count": 1,
        "place_2d": True,
        "zone": "wall",
    },
    "tv console": {
        "kind": "tv_console",
        "ru": "ТВ-консоль / тумба",
        "dims_m": (1.50, 0.42),
        "prices": {"eco": 12000, "mid": 34000, "prem": 89000},
        "max_count": 1,
        "place_2d": True,
        "zone": "wall",
    },
    "television": {
        "kind": "tv",
        "ru": "Телевизор (панель Smart TV)",
        "dims_m": (1.25, 0.10),
        "prices": {"eco": 32000, "mid": 65000, "prem": 145000},
        "max_count": 1,
        "place_2d": False,
        "zone": "wall",
    },
    "bed": {
        "kind": "bed",
        "ru": "Кровать с мягким изголовьем",
        "dims_m": (1.60, 2.05),
        "prices": {"eco": 36000, "mid": 88000, "prem": 230000},
        "max_count": 1,
        "place_2d": True,
        "zone": "wall",
    },
    "nightstand": {
        "kind": "nightstand",
        "ru": "Прикроватная тумба",
        "dims_m": (0.46, 0.40),
        "prices": {"eco": 5500, "mid": 14500, "prem": 38000},
        "max_count": 2,
        "place_2d": True,
        "zone": "near_bed",
    },
    "kitchen cabinet": {
        "kind": "kitchen",
        "ru": "Кухонный гарнитур с техникой",
        "dims_m": (2.60, 0.62),
        "prices": {"eco": 95000, "mid": 245000, "prem": 620000},
        "max_count": 1,
        "place_2d": True,
        "zone": "wall",
    },
    "bathroom vanity sink": {
        "kind": "vanity",
        "ru": "Тумба с раковиной и смесителем",
        "dims_m": (0.85, 0.48),
        "prices": {"eco": 18000, "mid": 46000, "prem": 115000},
        "max_count": 1,
        "place_2d": True,
        "zone": "wall",
    },
    "glass shower": {
        "kind": "shower",
        "ru": "Душевая перегородка и система",
        "dims_m": (1.00, 0.90),
        "prices": {"eco": 24000, "mid": 62000, "prem": 155000},
        "max_count": 1,
        "place_2d": True,
        "zone": "corner",
    },
    "bathtub": {
        "kind": "bathtub",
        "ru": "Ванна со смесителем",
        "dims_m": (1.70, 0.75),
        "prices": {"eco": 22000, "mid": 58000, "prem": 165000},
        "max_count": 1,
        "place_2d": True,
        "zone": "wall",
    },
    "area rug": {
        "kind": "rug",
        "ru": "Ковёр интерьерный",
        "dims_m": (1.80, 1.30),
        "prices": {"eco": 5500, "mid": 16000, "prem": 48000},
        "max_count": 1,
        "place_2d": True,
        "zone": "center",
    },
    "floor lamp": {
        "kind": "lamp",
        "ru": "Торшер / напольный светильник",
        "dims_m": (0.40, 0.40),
        "prices": {"eco": 4500, "mid": 13500, "prem": 36000},
        "max_count": 1,
        "place_2d": True,
        "zone": "corner",
    },
    "pendant ceiling lamp": {
        "kind": "pendant",
        "ru": "Подвесной светильник / люстра",
        "dims_m": (0.45, 0.45),
        "prices": {"eco": 6500, "mid": 18500, "prem": 48000},
        "max_count": 2,
        "place_2d": False,
        "zone": "ceiling",
    },
    "curtains": {
        "kind": "curtains",
        "ru": "Шторы и карниз на окно",
        "dims_m": (1.80, 0.15),
        "prices": {"eco": 7500, "mid": 21000, "prem": 52000},
        "max_count": 1,
        "place_2d": False,
        "zone": "window",
    },
    "potted plant": {
        "kind": "plant",
        "ru": "Крупное растение в кашпо",
        "dims_m": (0.45, 0.45),
        "prices": {"eco": 3500, "mid": 9500, "prem": 24000},
        "max_count": 1,
        "place_2d": True,
        "zone": "window_or_corner",
    },
    "wall painting": {
        "kind": "art",
        "ru": "Картина / настенный декор",
        "dims_m": (0.80, 0.05),
        "prices": {"eco": 3000, "mid": 9000, "prem": 28000},
        "max_count": 2,
        "place_2d": False,
        "zone": "wall",
    },
    "wall mirror": {
        "kind": "mirror",
        "ru": "Зеркало с подсветкой",
        "dims_m": (0.75, 0.08),
        "prices": {"eco": 6500, "mid": 17500, "prem": 45000},
        "max_count": 1,
        "place_2d": False,
        "zone": "wall",
    },
    "window view landscape exterior": {
        "kind": "exterior_view",
        "ru": "Вид из окна / экстерьер",
        "dims_m": (1.80, 0.20),
        "prices": {"eco": 0, "mid": 0, "prem": 0},
        "max_count": 1,
        "place_2d": False,
        "zone": "window",
        "include_in_estimate": False,
        "is_exterior": True,
    },
    "window frame": {
        "kind": "window",
        "ru": "Оконный блок / остекление",
        "dims_m": (1.80, 0.20),
        "prices": {"eco": 0, "mid": 0, "prem": 0},
        "max_count": 1,
        "place_2d": False,
        "zone": "window",
        "include_in_estimate": False,
        "is_exterior": True,
    },
    "interior wall": {
        "kind": "wall",
        "ru": "Отделка стен",
        "dims_m": (2.00, 0.10),
        "prices": {"eco": 0, "mid": 0, "prem": 0},
        "max_count": 1,
        "place_2d": False,
        "zone": "wall",
        "include_in_estimate": False,
        "is_exterior": False,
    },
    "room floor": {
        "kind": "floor",
        "ru": "Напольное покрытие",
        "dims_m": (2.00, 2.00),
        "prices": {"eco": 0, "mid": 0, "prem": 0},
        "max_count": 1,
        "place_2d": False,
        "zone": "center",
        "include_in_estimate": False,
        "is_exterior": False,
    },
    "room ceiling": {
        "kind": "ceiling",
        "ru": "Потолок",
        "dims_m": (2.00, 2.00),
        "prices": {"eco": 0, "mid": 0, "prem": 0},
        "max_count": 1,
        "place_2d": False,
        "zone": "ceiling",
        "include_in_estimate": False,
        "is_exterior": False,
    },
}

UNIVERSAL_DETECTION_QUERIES = [
    "sofa", "armchair", "ottoman pouf", "beanbag chair", "knitted pouf",
    "coffee table", "dining table", "desk", "chair",
    "wardrobe cabinet", "bookshelf", "chest of drawers", "tv console", "television", "bed", "nightstand",
    "kitchen cabinet",
    "area rug", "floor lamp", "pendant ceiling lamp", "curtains", "potted plant",
    "wall painting", "wall mirror",
]

# Релевантные запросы детектора под каждый тип помещения (исключает ложные срабатывания)
ROOM_DETECTION_QUERIES = {
    "Лоджия / Балкон / Веранда": [
        "sofa", "armchair", "ottoman pouf", "beanbag chair", "knitted pouf", "coffee table", "desk", "chair",
        "wardrobe cabinet", "bookshelf", "chest of drawers", "area rug", "floor lamp", "pendant ceiling lamp",
        "curtains", "potted plant", "wall painting",
    ],
    "Гостиная": [
        "sofa", "armchair", "ottoman pouf", "beanbag chair", "knitted pouf", "coffee table", "tv console", "television",
        "wardrobe cabinet", "bookshelf", "chest of drawers", "area rug", "floor lamp", "pendant ceiling lamp",
        "curtains", "potted plant", "wall painting",
    ],
    "Спальня": [
        "bed", "nightstand", "armchair", "ottoman pouf", "beanbag chair", "knitted pouf", "wardrobe cabinet", "chest of drawers", "desk",
        "area rug", "floor lamp", "pendant ceiling lamp", "curtains", "potted plant",
        "wall painting", "wall mirror",
    ],
    "Кухня-гостиная (европланировка)": [
        "kitchen cabinet", "dining table", "chair", "sofa", "coffee table", "tv console",
        "television", "area rug", "pendant ceiling lamp", "curtains", "potted plant", "wall painting",
    ],
    "Кабинет / Домашний офис": [
        "desk", "chair", "armchair", "sofa", "ottoman pouf", "bookshelf", "wardrobe cabinet", "chest of drawers",
        "coffee table", "area rug", "floor lamp", "pendant ceiling lamp", "curtains",
        "potted plant", "wall painting",
    ],
    "Детская комната": [
        "bed", "desk", "chair", "ottoman pouf", "beanbag chair", "wardrobe cabinet", "bookshelf", "armchair",
        "area rug", "floor lamp", "pendant ceiling lamp", "curtains", "potted plant", "wall painting",
    ],
    "Прихожая / Коридор": [
        "wardrobe cabinet", "chest of drawers", "ottoman pouf", "knitted pouf", "wall mirror", "tv console", "chair",
        "area rug", "pendant ceiling lamp", "potted plant", "wall painting",
    ],
    "Ванная комната": [
        "bathroom vanity sink", "glass shower", "bathtub", "wall mirror",
        "wardrobe cabinet", "pendant ceiling lamp", "potted plant",
    ],
}

STYLE_PRICE_MULTIPLIER = {
    "✨ Без стиля (своё описание)": 1.05,
    "Скандинавский (Scandi)": 1.00,
    "Джапанди (Japandi)": 1.12,
    "Современный минимализм": 1.18,
    "Современный Лофт (Soft Loft)": 1.08,
    "Неоклассика": 1.22,
    "Контемпорари (Современный)": 1.10,
    "Хай-тек (Hi-Tech)": 1.25,
    "Эко / Биофильный": 1.14,
    "Mid-Century Modern": 1.16,
    "Прованс": 1.10,
    "Средиземноморский": 1.12,
    "Арт-деко": 1.32,
    "Бохо-шик": 1.04,
    "Японский дзен": 1.18,
    "Классический уют": 1.15,
}

STYLE_FINISH_DESCRIPTION = {
    "✨ Без стиля (своё описание)": ("Отделка стен по индивидуальному заданию", "Напольное покрытие по вашему описанию"),
    "Скандинавский (Scandi)": ("Покраска стен матовая + подготовка", "Инженерная доска / кварцвинил светлый дуб"),
    "Джапанди (Japandi)": ("Декоративная штукатурка микроцемент + подготовка", "Паркет / травертин тёплого тона"),
    "Современный минимализм": ("Покраска стен под теневой профиль", "Крупноформатный керамогранит / доска"),
    "Современный Лофт (Soft Loft)": ("Архитектурный микробетон / панели и покраска", "Массив / состаренный дуб"),
    "Неоклассика": ("Покраска стен + тонкие полиуретановые молдинги", "Паркет «французская ёлка»"),
    "Контемпорари (Современный)": ("Матовая покраска + шпонированные панели", "Широкоформатная инженерная доска"),
    "Хай-тек (Hi-Tech)": ("Гладкие панели и скрытые LED-профили", "Крупноформатный керамогранит / наливной пол"),
    "Эко / Биофильный": ("Известковая дышащая штукатурка + рейки", "Массив ясеня/дуба под маслом"),
    "Mid-Century Modern": ("Тёплая матовая покраска + панели шпон ореха", "Паркет ёлочка / тиковое дерево"),
    "Прованс": ("Фактурная пастельная штукатурка", "Выбеленная доска или матовая плитка"),
    "Средиземноморский": ("Белёная известковая штукатурка", "Терракотовая или каменная плитка"),
    "Арт-деко": ("Матовая краска + геометрические латунные профили", "Мраморный керамогранит / тёмный паркет"),
    "Бохо-шик": ("Тёплая фактурная штукатурка / покраска", "Светлая доска + тканые килимы"),
    "Японский дзен": ("Натуральная отделка + раздвижные экраны сёдзи", "Кедровая доска / натуральные циновки"),
    "Классический уют": ("Классические панели буазери под покраску", "Паркетная доска тёплый дуб"),
}


def format_rub(amount: int) -> str:
    """Форматирует сумму в рублях: 125400 -> '125 400 ₽'."""
    val = int(round(amount / 100.0) * 100) if amount >= 1000 else int(amount)
    return f"{val:,}".replace(",", " ") + " ₽"


def _budget_tier_key(budget_tier: str) -> str:
    low = (budget_tier or "").lower()
    if "эконом" in low:
        return "eco"
    if "премиум" in low:
        return "prem"
    return "mid"


def _get_detector():
    """Лениво загружает Zero-Shot Object Detector OWL-ViT на CPU полностью офлайн при наличии кэша."""
    if _DETECTOR_CACHE["owlvit"] is not None:
        return _DETECTOR_CACHE["owlvit"]
    if _DETECTOR_CACHE["failed"]:
        return None
    try:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, pipeline as hf_pipeline

        model_id = "google/owlvit-base-patch32"
        try:
            proc = AutoProcessor.from_pretrained(model_id, local_files_only=True)
            mdl = AutoModelForZeroShotObjectDetection.from_pretrained(model_id, local_files_only=True)
        except Exception:
            proc = AutoProcessor.from_pretrained(model_id)
            mdl = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
        det = hf_pipeline(
            task="zero-shot-object-detection",
            model=mdl,
            tokenizer=proc.tokenizer,
            image_processor=proc.image_processor,
            device="cpu",
        )
        _DETECTOR_CACHE["owlvit"] = det
        return det
    except Exception as e:
        _DETECTOR_CACHE["failed"] = True
        _DETECTOR_CACHE["error"] = str(e)
        return None


def unload_detector(reset_failed: bool = False) -> None:
    """Выгружает кэшированный OWL-ViT детектор из памяти."""
    _DETECTOR_CACHE["owlvit"] = None
    _DETECTOR_CACHE["error"] = ""
    if reset_failed:
        _DETECTOR_CACHE["failed"] = False
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _box_iou(a: dict, b: dict) -> float:
    ax1, ay1, ax2, ay2 = a["xmin"], a["ymin"], a["xmax"], a["ymax"]
    bx1, by1, bx2, by2 = b["xmin"], b["ymin"], b["xmax"], b["ymax"]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter + 1e-6)


def detect_objects_in_images(
    images: list[Image.Image],
    room_type: str,
    threshold: float = 0.11,
    use_detector: bool = True,
) -> tuple[list[dict], bool]:
    """
    Распознаёт реальные объекты интерьера на списке сгенерированных ракурсов.
    Возвращает (список обнаруженных предметов с координатами bbox_norm и количеством, использовался_ли_AI_детектор).
    """
    if not use_detector or not images:
        return [], False
    queries = UNIVERSAL_DETECTION_QUERIES if is_auto_room_type(room_type) else ROOM_DETECTION_QUERIES.get(room_type, UNIVERSAL_DETECTION_QUERIES)
    detector = _get_detector()
    if detector is None:
        return [], False

    per_label_detections: dict[str, list[dict]] = {}

    valid_indices = [i for i, im in enumerate(images) if im is not None]
    if len(valid_indices) > 8:
        # При длинной серии фото/видео (9–12 кадров) запускаем детектор OWL-ViT на 8 равномерных ракурсах для полноты сцены
        scan_indices = set(valid_indices[int(round(k * (len(valid_indices) - 1) / 7))] for k in range(8))
    else:
        scan_indices = set(valid_indices)

    for v_idx in valid_indices:
        if v_idx not in scan_indices:
            continue
        pil_img = images[v_idx]
        rgb = pil_img.convert("RGB")
        if max(rgb.size) > 576:
            scale = 576.0 / max(rgb.size)
            rgb = rgb.resize((max(64, int(round(rgb.size[0] * scale))), max(64, int(round(rgb.size[1] * scale)))), Image.Resampling.BILINEAR)
        w, h = rgb.size
        detect_thr = min(float(threshold), 0.054)
        try:
            preds = detector(rgb, candidate_labels=queries, threshold=detect_thr)
        except Exception:
            continue

        # Разрешение конфликта «bed» vs «пуф / кресло-мешок» до NMS, чтобы пуф не превращался в кровать
        pouf_labels = {"ottoman pouf", "beanbag chair", "knitted pouf"}
        seat_labels = pouf_labels | {"armchair", "sofa"}
        raw_valid = []
        for p in preds:
            box = p["box"]
            bw_rel = (box["xmax"] - box["xmin"]) / max(1, w)
            bh_rel = (box["ymax"] - box["ymin"]) / max(1, h)
            area_rel = bw_rel * bh_rel
            sc = float(p["score"])
            lbl = p["label"]
            if area_rel < 0.008 or area_rel > 0.90:
                continue
            if lbl == "potted plant" and (area_rel < 0.032 or (box["ymax"] / max(1, h)) < 0.72):
                # Отсекаем мелкие горшки на подоконниках/столах, чтобы они не превращались в 1.4м напольные пальмы
                continue
            if lbl == "nightstand" and (area_rel < 0.022 or sc < 0.13):
                continue
            # Для угловых шкафов, цветов, пуфов и кресел учитываем пониженный порог без потери точности
            boost_labels = {"bookshelf", "potted plant", "armchair"} | pouf_labels
            if lbl in boost_labels:
                min_pouf_thr = 0.052 if (lbl in pouf_labels and bh_rel <= 0.56 and bw_rel <= 0.68) else min(float(threshold), 0.070)
                if sc < min_pouf_thr:
                    continue
            elif lbl in ("desk", "chest of drawers"):
                if sc < min(float(threshold), 0.082):
                    continue
            elif lbl == "wardrobe cabinet":
                is_tall_corner = (bh_rel / max(0.05, bw_rel)) >= 2.0 and bh_rel >= 0.30
                if sc < (0.054 if is_tall_corner else 0.082):
                    continue
            elif lbl in ("bathtub", "glass shower", "bathroom vanity sink"):
                r_low = (room_type or "").lower()
                if ("ванн" not in r_low and "сануз" not in r_low and "bath" not in r_low) or sc < max(float(threshold), 0.16):
                    continue
            elif sc < float(threshold):
                continue
            raw_valid.append((p, area_rel, box))

        resolved_preds = []
        for idx_p, (p, area_rel, box) in enumerate(raw_valid):
            lbl = p["label"]
            sc = float(p["score"])
            bw_rel = (box["xmax"] - box["xmin"]) / max(1, w)
            bh_rel = (box["ymax"] - box["ymin"]) / max(1, h)
            cy_rel_p = ((box["ymin"] + box["ymax"]) / 2.0) / max(1, h)
            looks_pouf = (bw_rel <= 0.68 and cy_rel_p >= 0.54 and bh_rel <= 0.56)
            if lbl in ("bed", "sofa"):
                best_alt = None
                has_pouf_cand = False
                for idx_q, (q, _, qbox) in enumerate(raw_valid):
                    if idx_q == idx_p or q["label"] not in seat_labels:
                        continue
                    iou = _box_iou(box, qbox)
                    if iou >= 0.40:
                        qsc = float(q["score"])
                        is_p = q["label"] in pouf_labels
                        margin = 0.055 if not (is_p and looks_pouf) else 0.068
                        if qsc >= sc - margin:
                            if is_p:
                                has_pouf_cand = True
                            # Приоритет мягкому пуфу над абстрактным «bed/sofa» на переднем плане (в т.ч. тёмному бинбэгу)
                            if best_alt is None or (is_p and best_alt["label"] not in pouf_labels and looks_pouf) or (is_p == (best_alt["label"] in pouf_labels) and qsc > float(best_alt["score"])):
                                best_alt = q
                if best_alt is not None and (has_pouf_cand or float(best_alt["score"]) >= sc - 0.025):
                    p = dict(best_alt, box=box, score=max(float(best_alt["score"]), sc - 0.01))
            elif lbl == "armchair" and looks_pouf and cy_rel_p >= 0.58 and sc <= 0.135:
                # Если бескаркасный низкий пуф близок по отклику к креслу без жёстких подлокотников — уточняем как пуф
                best_pouf = None
                for idx_q, (q, _, qbox) in enumerate(raw_valid):
                    if idx_q == idx_p or q["label"] not in pouf_labels:
                        continue
                    if _box_iou(box, qbox) >= 0.48 and float(q["score"]) >= 0.054 and float(q["score"]) >= sc - 0.055:
                        if best_pouf is None or float(q["score"]) > float(best_pouf["score"]):
                            best_pouf = q
                if best_pouf is not None:
                    p = dict(best_pouf, box=box, score=max(float(best_pouf["score"]), sc - 0.005))
            resolved_preds.append(p)

        # Сортируем по убыванию уверенности и применяем NMS внутри кадра
        preds_sorted = sorted(resolved_preds, key=lambda x: x["score"], reverse=True)
        kept_in_frame = []
        for p in preds_sorted:
            box = p["box"]
            bw_rel = (box["xmax"] - box["xmin"]) / max(1, w)
            bh_rel = (box["ymax"] - box["ymin"]) / max(1, h)
            area_rel = bw_rel * bh_rel
            min_a = 0.0032 if p["label"] == "nightstand" else 0.008
            if area_rel < min_a or area_rel > 0.90:
                continue
            # Проверка дублей с уже принятым боксом того же или сильно пересекающегося класса
            dup = False
            for kp in kept_in_frame:
                iou = _box_iou(box, kp["box"])
                same_kind = INTERIOR_CATALOG.get(p["label"], {}).get("kind") == INTERIOR_CATALOG.get(kp["label"], {}).get("kind")
                if iou > (0.36 if same_kind else 0.50):
                    dup = True
                    break
            if dup:
                continue
            kept_in_frame.append(p)

            label = p["label"]
            cx_rel = ((box["xmin"] + box["xmax"]) / 2.0) / max(1, w)
            cy_rel = ((box["ymin"] + box["ymax"]) / 2.0) / max(1, h)
            bbox_norm = [
                round(max(0.0, min(1.0, float(box["xmin"]) / max(1, w))), 4),
                round(max(0.0, min(1.0, float(box["ymin"]) / max(1, h))), 4),
                round(max(0.0, min(1.0, float(box["xmax"]) / max(1, w))), 4),
                round(max(0.0, min(1.0, float(box["ymax"]) / max(1, h))), 4),
            ]
            per_label_detections.setdefault(label, []).append({
                "label": label,
                "score": round(float(p["score"]), 3),
                "view_idx": v_idx,
                "cx_rel": round(cx_rel, 3),
                "cy_rel": round(cy_rel, 3),
                "area_rel": round(area_rel, 3),
                "bbox_norm": bbox_norm,
            })

    # Агрегируем по всей комнате (с учётом max_count и повторений на разных ракурсах)
    aggregated = []
    for label, dets in per_label_detections.items():
        cat = INTERIOR_CATALOG.get(label)
        if not cat:
            continue
        dets_sorted = sorted(dets, key=lambda d: d["score"], reverse=True)
        # Если предмет на нескольких ракурсах, считаем разумное количество (не выше max_count)
        # и берём среднюю/лучшую позицию для 2D-раскладки.
        best_per_view = {}
        for d in dets_sorted:
            best_per_view.setdefault(d["view_idx"], []).append(d)
        max_in_single_view = max(len(v) for v in best_per_view.values())
        count = min(cat["max_count"], max(1, max_in_single_view))

        for i in range(count):
            rep = dets_sorted[min(i, len(dets_sorted) - 1)]
            aggregated.append({
                "id": f"{cat['kind']}_{len(aggregated)}",
                "query": label,
                "kind": cat["kind"],
                "ru": cat["ru"],
                "dims_m": cat["dims_m"],
                "prices": cat["prices"],
                "place_2d": cat["place_2d"],
                "zone": cat["zone"],
                "include_in_estimate": bool(cat.get("include_in_estimate", True)),
                "is_exterior": bool(cat.get("is_exterior", False)),
                "score": rep["score"],
                "view_idx": int(rep["view_idx"]),
                "cx_rel": rep["cx_rel"],
                "cy_rel": rep["cy_rel"],
                "area_rel": rep["area_rel"],
                "bbox_norm": rep["bbox_norm"],
                "view_indices": sorted(best_per_view.keys()),
            })

    # Без кровати прикроватные тумбы не должны дублироваться в центре — конвертируем максимум 1 в пристенный комод
    has_bed = any(it["kind"] == "bed" for it in aggregated)
    if not has_bed and any(it["kind"] == "nightstand" for it in aggregated):
        has_dresser = any(it["kind"] == "dresser" for it in aggregated)
        filtered_agg = []
        converted_ns = False
        for it in aggregated:
            if it["kind"] != "nightstand":
                filtered_agg.append(it)
            elif not has_dresser and not converted_ns:
                converted_ns = True
                it = dict(it)
                it["kind"] = "dresser"
                it["ru"] = "Комод / тумба"
                it["dims_m"] = (0.95, 0.45)
                it["zone"] = "wall"
                filtered_agg.append(it)
        aggregated = filtered_agg

    # Единый лимит kind == "pouf" (не допускаем 2 одинаковых пуфа из разных синонимов ottoman/beanbag/knitted)
    pouf_cands = [it for it in aggregated if it["kind"] == "pouf"]
    if len(pouf_cands) > 1:
        best_pouf = max(pouf_cands, key=lambda x: float(x.get("score", 0.0)))
        aggregated = [it for it in aggregated if it["kind"] != "pouf" or it is best_pouf]

    # Если письменного/обеденного стола нет, а журнальный столик стоит рядом со стулом в одном ракурсе — считаем это рабочим столом у стены/окна
    has_desk_or_dining = any(it["kind"] in ("desk", "dining_table") for it in aggregated)
    if not has_desk_or_dining:
        chairs_agg = [it for it in aggregated if it["kind"] == "chair"]
        for it in aggregated:
            if it["kind"] != "coffee_table":
                continue
            if any(
                int(ch.get("view_idx", -1)) == int(it.get("view_idx", -2))
                and abs(float(it.get("cx_rel", 0.5)) - float(ch.get("cx_rel", 0.5))) <= 0.38
                for ch in chairs_agg
            ):
                it["kind"] = "desk"
                it["ru"] = "Рабочий / письменный стол"
                it["dims_m"] = (1.20, 0.60)
                it["zone"] = "window_or_wall"
                break

    aggregated.sort(key=lambda x: x["score"], reverse=True)
    return aggregated, True


def detect_exterior_zones_cv(images: list[Image.Image]) -> list[dict]:
    """
    Быстрый локальный CV-поиск выбираемых зон на каждом ракурсе (без скачивания моделей):
      - окно / вид за окном (экстерьер) по ярким зонам в верхней/средней части кадра;
      - базовые архитектурные поверхности (стены, пол, потолок) для выбора и перегенерации.
    """
    zones: list[dict] = []
    if not images:
        return zones

    ext_cat = INTERIOR_CATALOG["window view landscape exterior"]
    wall_cat = INTERIOR_CATALOG["interior wall"]
    floor_cat = INTERIOR_CATALOG["room floor"]
    ceil_cat = INTERIOR_CATALOG["room ceiling"]

    for v_idx, pil_img in enumerate(images):
        if pil_img is None:
            continue
        gray = np.array(pil_img.convert("L").resize((240, 240)))
        kernel = np.ones((5, 5), np.uint8)
        total_px = 240.0 * 240.0

        def _scan_bright_contours(thresh_val: int):
            mask = (gray > thresh_val).astype(np.uint8) * 255
            closed_m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            cnts, _ = cv2.findContours(closed_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cand_box = None
            cand_area = 0.0
            cand_score = -1.0
            for cnt in cnts:
                x, y, bw, bh = cv2.boundingRect(cnt)
                b_area = float(bw * bh) / total_px
                y1_n = y / 240.0
                y2_n = (y + bh) / 240.0
                x1_n = x / 240.0
                x2_n = (x + bw) / 240.0
                cy = (y1_n + y2_n) * 0.5
                touches_side = (x1_n <= 0.025 or x2_n >= 0.975)
                min_a = 0.015 if (touches_side and bh >= 36) else 0.035
                # Исключаем светлую мебель/пол внизу кадра (например, светлый пуф/плед у пола), чтобы он не считался окном
                if y1_n > 0.48 or (cy > 0.65 and y2_n > 0.92):
                    continue
                if not (min_a <= b_area <= 0.68 and cy < 0.72):
                    continue
                patch = gray[y : y + bh, x : x + bw]
                mean_luma = float(patch.mean()) if patch.size else 0.0
                # Настоящее окно (стекло/дневной свет) ярче освещённой матовой стены (~210-228)
                score = b_area * (1.8 if mean_luma >= 238.0 else 0.75) * (1.35 if y1_n < 0.35 else 0.85)
                if score > cand_score:
                    cand_score = score
                    cand_area = b_area
                    cand_box = [
                        round(x / 240.0, 4),
                        round(y / 240.0, 4),
                        round((x + bw) / 240.0, 4),
                        round((y + bh) / 240.0, 4),
                    ]
            return cand_box, cand_area

        best_box, best_area = _scan_bright_contours(232)
        if best_box is None:
            best_box, best_area = _scan_bright_contours(205)

        if best_box is not None:
            zones.append({
                "id": f"exterior_view_v{v_idx}",
                "query": "window view landscape exterior",
                "kind": ext_cat["kind"],
                "ru": ext_cat["ru"],
                "view_idx": v_idx,
                "bbox_norm": best_box,
                "cx_rel": round((best_box[0] + best_box[2]) / 2.0, 3),
                "cy_rel": round((best_box[1] + best_box[3]) / 2.0, 3),
                "area_rel": round(best_area, 3),
                "score": 0.85,
                "is_exterior": True,
                "include_in_estimate": False,
            })

        surface_specs = [
            ("interior wall", wall_cat, [0.08, 0.14, 0.92, 0.66], 0.70),
            ("room floor", floor_cat, [0.08, 0.68, 0.92, 0.98], 0.70),
            ("room ceiling", ceil_cat, [0.08, 0.02, 0.92, 0.16], 0.65),
        ]
        for query_key, cat_info, bbox, score in surface_specs:
            zones.append({
                "id": f"{cat_info['kind']}_v{v_idx}",
                "query": query_key,
                "kind": cat_info["kind"],
                "ru": cat_info["ru"],
                "view_idx": v_idx,
                "bbox_norm": bbox,
                "cx_rel": round((bbox[0] + bbox[2]) / 2.0, 3),
                "cy_rel": round((bbox[1] + bbox[3]) / 2.0, 3),
                "area_rel": round((bbox[2] - bbox[0]) * (bbox[3] - bbox[1]), 3),
                "score": score,
                "is_exterior": False,
                "include_in_estimate": False,
            })

    return zones


AUTO_WALL_KEY = "✨ Авто (по съёмке)"


def is_auto_wall_value(val: str | None) -> bool:
    txt = str(val or "").strip().lower()
    return (not txt) or ("авто" in txt) or (txt == "auto")


def _map_angle_to_wall(deg: float) -> str:
    """Переводит угол направления взгляда в комнате (0° = вперёд/Север) в ближайшую стену."""
    norm = ((float(deg) + 180.0) % 360.0) - 180.0
    if -45.0 <= norm <= 45.0:
        return "Сверху (Север)"
    if 45.0 < norm < 135.0:
        return "Справа (Восток)"
    if -135.0 < norm < -45.0:
        return "Слева (Запад)"
    return "Снизу (Юг)"


def _detect_door_box_cv(pil_img: Image.Image) -> tuple[list[float] | None, float]:
    """
    Быстрый OpenCV-поиск вертикального дверного полотна на кадре (вертикальные края + пропорции).
    Возвращает (bbox_norm | None, score).
    """
    if pil_img is None:
        return None, 0.0
    rgb = np.array(pil_img.convert("RGB").resize((240, 240)))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 55, 145)
    vert = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((15, 3), np.uint8))
    contours, _ = cv2.findContours(vert, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_box = None
    best_score = 0.0
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bh < 95 or bw < 24 or bw > 135:
            continue
        aspect = bh / max(1.0, float(bw))
        bottom_norm = (y + bh) / 240.0
        top_norm = y / 240.0
        # Дверь — высокий вертикальный прямоугольник, доходящий близко к нижней трети кадра
        if 1.6 <= aspect <= 4.4 and bottom_norm >= 0.68 and top_norm <= 0.35:
            patch = gray[y : y + bh, x : x + bw]
            mean_luma = float(patch.mean())
            if mean_luma > 205.0:
                continue  # слишком ярко — похоже на окно, а не на дверь
            score = min(0.95, 0.45 + 0.15 * aspect + (0.15 if bottom_norm > 0.85 else 0.0))
            if score > best_score:
                best_score = score
                best_box = [round(x / 240.0, 4), round(y / 240.0, 4), round((x + bw) / 240.0, 4), round((y + bh) / 240.0, 4)]
    return best_box, best_score


def infer_window_and_door_walls_from_media(
    source_images: list[Image.Image] | None,
    requested_window_wall: str | None = None,
    requested_door_wall: str | None = None,
    camera_poses: list[dict] | None = None,
    angle_hints: list[float] | None = None,
    use_detector: bool = False,
) -> dict:
    """
    Автоматически оценивает сторону окна и входной двери по загруженным кадрам
    (контуры ярких окон + вертикальные дверные проёмы + позы камер VGGT / углы обзора).
    Если пользователь указал конкретную стену вручную — уважает его выбор.
    """
    win_auto = is_auto_wall_value(requested_window_wall)
    door_auto = is_auto_wall_value(requested_door_wall)

    win_wall = "Сверху (Север)" if win_auto else str(requested_window_wall)
    door_wall = "Снизу (Юг)" if door_auto else str(requested_door_wall)
    win_detected = not win_auto
    door_detected = not door_auto
    win_source = "manual" if not win_auto else "fallback"
    door_source = "manual" if not door_auto else "unseen_default"

    imgs = [im for im in (source_images or []) if im is not None]
    if not imgs:
        return {
            "window_wall": win_wall,
            "door_wall": door_wall,
            "window_detected": win_detected,
            "door_detected": door_detected,
            "window_source": win_source,
            "door_source": door_source,
            "window_auto_requested": win_auto,
            "door_auto_requested": door_auto,
        }

    def _view_yaw(idx: int) -> float:
        if camera_poses and idx < len(camera_poses) and isinstance(camera_poses[idx], dict):
            if camera_poses[idx].get("yaw_deg") is not None:
                return float(camera_poses[idx]["yaw_deg"])
        if angle_hints and idx < len(angle_hints) and angle_hints[idx] is not None:
            return float(angle_hints[idx])
        if len(imgs) <= 1:
            return 0.0
        step = 90.0 if len(imgs) <= 4 else (360.0 / max(1, len(imgs)))
        return float(idx) * step

    if win_auto:
        ext_zones = detect_exterior_zones_cv(imgs)
        win_candidates = [z for z in ext_zones if z.get("is_exterior")]
        if win_candidates:
            best_win = max(win_candidates, key=lambda z: float(z.get("area_rel", 0.0)))
            v_idx = int(best_win.get("view_idx", 0))
            cx = float(best_win.get("cx_rel", 0.5))
            rel_deg = (cx - 0.5) * 155.0
            win_wall = _map_angle_to_wall(_view_yaw(v_idx) + rel_deg)
            win_detected = True
            win_source = "cv_auto"

    if door_auto:
        best_door_score = 0.0
        best_door_deg = None
        for idx, im in enumerate(imgs):
            d_box, d_score = _detect_door_box_cv(im)
            if d_box is not None and d_score > best_door_score:
                best_door_score = d_score
                cx = 0.5 * (d_box[0] + d_box[2])
                best_door_deg = _view_yaw(idx) + (cx - 0.5) * 190.0
        if use_detector and best_door_deg is None and _DETECTOR_CACHE.get("owlvit") is not None:
            try:
                if len(imgs) > 4:
                    sample_idxs = sorted({int(round(k * (len(imgs) - 1) / 3.0)) for k in range(4)})
                    sample_imgs = [imgs[i] for i in sample_idxs]
                else:
                    sample_idxs = list(range(len(imgs)))
                    sample_imgs = imgs
                det_items, used = detect_objects_in_images(sample_imgs, room_type="Комната", use_detector=True)
                if used:
                    doors = [it for it in det_items if "door" in str(it.get("kind", "")).lower()]
                    if doors:
                        best_d = max(doors, key=lambda d: float(d.get("score", 0.0)))
                        local_idx = int(best_d.get("view_idx", 0))
                        idx = sample_idxs[local_idx] if 0 <= local_idx < len(sample_idxs) else 0
                        cx = float(best_d.get("cx_rel", 0.5))
                        best_door_deg = _view_yaw(idx) + (cx - 0.5) * 70.0
            except Exception:
                pass
        if best_door_deg is not None:
            candidate_wall = _map_angle_to_wall(best_door_deg)
            if candidate_wall != win_wall or not win_detected:
                door_wall = candidate_wall
                door_detected = True
                door_source = "cv_auto"
        if not door_detected:
            # Стандартная позиция двери при съёмке от входа — противоположная окну (за камерой)
            opposite = {
                "Сверху (Север)": "Снизу (Юг)",
                "Снизу (Юг)": "Сверху (Север)",
                "Слева (Запад)": "Справа (Восток)",
                "Справа (Восток)": "Слева (Запад)",
            }
            door_wall = opposite.get(win_wall, "Снизу (Юг)")
            door_source = "unseen_default"

    return {
        "window_wall": win_wall,
        "door_wall": door_wall,
        "window_detected": win_detected,
        "door_detected": door_detected,
        "window_source": win_source,
        "door_source": door_source,
        "window_auto_requested": win_auto,
        "door_auto_requested": door_auto,
    }


def analyze_room_geometry_from_photos(
    source_images: list[Image.Image] | None,
    window_wall: str,
    door_wall: str,
    room_type: str,
) -> dict:
    """
    Оценивает геометрию по 1–N исходным фото (яркие оконные зоны, контрасты перегородок, стороны окна/двери).
    """
    win_views = 0
    bright_sides = []
    if source_images:
        for img in source_images:
            if img is None:
                continue
            small = np.array(img.convert("L").resize((120, 120)))
            bright_mask = small > 210
            bright_ratio = float(bright_mask.mean())
            if bright_ratio > 0.04:
                win_views += 1
                ys, xs = np.where(bright_mask)
                mean_x = float(xs.mean()) / 120.0
                bright_sides.append("Слева" if mean_x < 0.42 else ("Справа" if mean_x > 0.58 else "Центр"))

    wall_info = infer_window_and_door_walls_from_media(
        source_images=source_images,
        requested_window_wall=window_wall,
        requested_door_wall=door_wall,
    )
    panoramic_window = (win_views >= 2) or (not is_auto_room_type(room_type) and ("Лоджия" in room_type or "Балкон" in room_type))
    return {
        "views_count": len(source_images) if source_images else 0,
        "window_views_detected": win_views,
        "bright_sides": bright_sides,
        "panoramic_window": panoramic_window,
        "window_wall": wall_info["window_wall"],
        "door_wall": wall_info["door_wall"],
        "window_detected": wall_info["window_detected"],
        "door_detected": wall_info["door_detected"],
    }


def build_variant_estimate(
    detected_items: list[dict],
    style: str,
    room_type: str,
    budget_tier: str,
    width_m: float,
    length_m: float,
    detector_used: bool,
    height_m: float = 2.7,
) -> tuple[list[dict], int]:
    """
    Формирует детальную смету именно под данный вариант генерации:
      - Отделочные работы и материалы (строго по площади/периметру и стилю)
      - Предметы мебели и декора, реально найденные на рендерах варианта
      - Итоговая строка «ИТОГО»
    Возвращает (список_строк_сметы, сумма_руб).
    """
    area = max(1.5, round(float(width_m) * float(length_m), 1))
    perimeter = 2.0 * (float(width_m) + float(length_m))
    h_val = max(2.0, min(5.5, float(height_m)))
    wall_area = round(perimeter * h_val * 0.78, 1)

    tier = _budget_tier_key(budget_tier)
    tier_mult = {"eco": 1.0, "mid": 1.75, "prem": 3.1}[tier]
    style_mult = STYLE_PRICE_MULTIPLIER.get(style, 1.05)

    wall_desc, floor_desc = STYLE_FINISH_DESCRIPTION.get(
        style, ("Покраска стен матовая", "Ламинат / паркетная доска")
    )

    wall_cost = int(wall_area * 1450 * tier_mult * style_mult)
    floor_cost = int(area * 2800 * tier_mult * style_mult)
    ceiling_elec_cost = int(area * 2200 * tier_mult + 12000 * tier_mult)

    rows = [
        {
            "item": f"Отделка стен: {wall_desc}",
            "size": f"~{wall_area} м²",
            "price": format_rub(wall_cost),
            "amount_rub": wall_cost,
            "source_tag": "Расчёт по габаритам",
            "is_total": False,
        },
        {
            "item": f"Напольное покрытие: {floor_desc}",
            "size": f"{area} м²",
            "price": format_rub(floor_cost),
            "amount_rub": floor_cost,
            "source_tag": "Расчёт по площади",
            "is_total": False,
        },
        {
            "item": "Потолок, плинтусы и базовая электрика / свет",
            "size": f"{area} м²",
            "price": format_rub(ceiling_elec_cost),
            "amount_rub": ceiling_elec_cost,
            "source_tag": "Расчёт по площади",
            "is_total": False,
        },
    ]

    # Группируем одинаковые найденные предметы (исключая поверхности/экстерьер, уже учтённые в отделке)
    grouped: dict[str, dict] = {}
    for det in detected_items:
        if not det.get("include_in_estimate", True):
            continue
        q = det["query"]
        if q not in grouped:
            grouped[q] = {"det": det, "count": 1, "views": set(det.get("view_indices", []))}
        else:
            grouped[q]["count"] += 1
            grouped[q]["views"].update(det.get("view_indices", []))

    # Резервный набор, если детектор не смог найти ни одного крупного предмета
    if not grouped:
        fallback_keys = {
            "Лоджия / Балкон / Веранда": ["armchair", "coffee table", "wardrobe cabinet", "potted plant", "curtains"],
            "Ванная комната": ["bathroom vanity sink", "glass shower", "wall mirror", "pendant ceiling lamp"],
            "Спальня": ["bed", "nightstand", "wardrobe cabinet", "area rug", "curtains"],
            "Кухня-гостиная (европланировка)": ["kitchen cabinet", "dining table", "sofa", "pendant ceiling lamp"],
            "Кабинет / Домашний офис": ["desk", "chair", "bookshelf", "floor lamp"],
            "Детская комната": ["bed", "desk", "wardrobe cabinet", "area rug"],
            "Прихожая / Коридор": ["wardrobe cabinet", "ottoman pouf", "wall mirror", "pendant ceiling lamp"],
            "Гостиная": ["sofa", "coffee table", "tv console", "area rug", "floor lamp"],
        }.get(room_type, ["sofa", "coffee table", "wardrobe cabinet"])
        for fk in fallback_keys:
            cat = INTERIOR_CATALOG[fk]
            grouped[fk] = {
                "det": {
                    "query": fk,
                    "kind": cat["kind"],
                    "ru": cat["ru"],
                    "dims_m": cat["dims_m"],
                    "prices": cat["prices"],
                    "place_2d": cat["place_2d"],
                    "zone": cat["zone"],
                    "score": 0.5,
                    "cx_rel": 0.5,
                    "cy_rel": 0.5,
                    "view_indices": [0],
                },
                "count": 1,
                "views": {0},
            }

    for q, info in grouped.items():
        det = info["det"]
        cnt = info["count"]
        unit_price = int(det["prices"][tier] * style_mult)
        line_cost = unit_price * cnt
        w_d, l_d = det["dims_m"]
        dim_str = f"{int(w_d * 100)}×{int(l_d * 100)} см"
        if cnt > 1:
            dim_str += f" × {cnt} шт."
        name = f"{det['ru']}" + (f" ({cnt} шт.)" if cnt > 1 else "")
        views_txt = ", ".join(str(v + 1) for v in sorted(info["views"]))
        src_tag = f"На рендере (ракурс {views_txt})" if detector_used else "Проектный набор"
        rows.append({
            "item": name,
            "size": dim_str,
            "price": format_rub(line_cost),
            "amount_rub": line_cost,
            "source_tag": src_tag,
            "is_total": False,
        })

    total_rub = sum(r["amount_rub"] for r in rows)
    rows.append({
        "item": "ИТОГО по варианту (ремонт + мебель)",
        "size": f"{area} м²",
        "price": format_rub(total_rub),
        "amount_rub": total_rub,
        "source_tag": style,
        "is_total": True,
    })
    return rows, total_rub


def _full_wall_name(wall_name: str | None) -> str:
    low = str(wall_name or "").lower()
    if "север" in low or "сверх" in low:
        return "Сверху (Север)"
    if "восток" in low or "справ" in low:
        return "Справа (Восток)"
    if "запад" in low or "слев" in low:
        return "Слева (Запад)"
    return "Снизу (Юг)"


def _short_wall_name(wall_name: str | None) -> str:
    low = str(wall_name or "").lower()
    if "север" in low or "сверх" in low:
        return "Сверху"
    if "восток" in low or "справ" in low:
        return "Справа"
    if "запад" in low or "слев" in low:
        return "Слева"
    return "Снизу"


def build_variant_layout_spec(
    detected_items: list[dict],
    style: str,
    room_type: str,
    width_m: float,
    length_m: float,
    window_wall: str,
    door_wall: str,
    total_rub: int,
    panoramic_window: bool = False,
    height_m: float = 2.7,
    view_angles: dict[int, float] | None = None,
    allow_area_expand: bool = True,
) -> dict:
    """
    Строит точную 2D/3D расстановку мебели (`layout_spec`) в метрах:
      - учитывает углы камер (`view_angles` + `cx_rel`) для привязки мебели к нужным стенам;
      - при нехватке произвольной площади автоматически расширяет техсцену, чтобы влезла вся мебелировка.
    """
    base_W = round(max(1.4, float(width_m)), 2)
    base_L = round(max(1.4, float(length_m)), 2)
    win_short = _short_wall_name(window_wall)
    door_short = _short_wall_name(door_wall)

    style_def = STYLE_DEFINITIONS.get(style, STYLE_DEFINITIONS["Скандинавский (Scandi)"])
    colors_list = style_def.get("colors", [])
    wall_hex = colors_list[0]["hex"] if len(colors_list) > 0 else "#F4F4F0"
    floor_hex = colors_list[1]["hex"] if len(colors_list) > 1 else "#D5B08C"
    accent_hex = colors_list[2]["hex"] if len(colors_list) > 2 else "#64748B"
    detail_hex = colors_list[3]["hex"] if len(colors_list) > 3 else "#334155"

    # Отбираем предметы, подлежащие размещению на 2D-плане пола
    placeable = [d for d in detected_items if d.get("place_2d")]
    if not placeable:
        fallback_kinds = ["sofa", "coffee table", "wardrobe cabinet", "potted plant"]
        for fk in fallback_kinds:
            cat = INTERIOR_CATALOG[fk]
            placeable.append({
                "query": fk,
                "kind": cat["kind"],
                "ru": cat["ru"],
                "dims_m": cat["dims_m"],
                "zone": cat["zone"],
                "cx_rel": 0.5,
                "cy_rel": 0.5,
                "view_idx": 0,
            })

    rugs = [p for p in placeable if p["kind"] == "rug"]
    solids = [p for p in placeable if p["kind"] != "rug"]

    # Сортируем: сначала крупные у стен (кровать, стол, шкаф, диван), потом кресла/стулья/пуфы/декор
    zone_priority = {"wall": 0, "window_or_wall": 1, "corner": 2, "window_or_corner": 3, "center": 4, "near_table": 5, "near_bed": 5}
    solids.sort(key=lambda x: (zone_priority.get(x.get("zone", "center"), 4), -float(x.get("score", 0.0))))

    if base_W * base_L <= 16.0 and any(s["kind"] == "sofa" for s in solids):
        dedup_solids = []
        arm_kept = 0
        for s in solids:
            if s["kind"] == "armchair":
                if arm_kept >= 1:
                    continue
                arm_kept += 1
            dedup_solids.append(s)
        solids = dedup_solids

    n_views_est = max(1, max((int(d.get("view_idx", 0) or 0) for d in detected_items), default=0) + 1)

    def _observed_wall_and_frac(item: dict) -> tuple[str, float]:
        v_i = int(item.get("view_idx", 0) or 0)
        cx_hint = float(item.get("cx_rel", 0.5) or 0.5)
        if view_angles and v_i in view_angles:
            yaw = float(view_angles[v_i])
        elif view_angles:
            yaw = float(v_i) * (360.0 / max(1, len(view_angles)))
        else:
            yaw = float(v_i) * (360.0 / n_views_est)
        world_deg = (yaw + (cx_hint - 0.5) * 68.0) % 360.0
        obs_full = _map_angle_to_wall(world_deg)
        obs_short = _short_wall_name(obs_full)
        frac = max(0.16, min(0.84, cx_hint))
        if obs_short in ("Снизу", "Слева"):
            frac = 1.0 - frac
        return obs_short, frac

    all_walls = ["Сверху", "Справа", "Снизу", "Слева"]
    wall_rot_map = {"Сверху": 0.0, "Справа": -90.0, "Снизу": 180.0, "Слева": 90.0}

    def _try_place_all(W_cur: float, L_cur: float) -> tuple[list[dict], int]:
        occupied: list[tuple[float, float, float, float]] = []
        door_clearance = 0.85
        if door_short == "Снизу":
            occupied.append((max(0.15, W_cur * 0.5 - 0.5), L_cur - door_clearance, min(W_cur - 0.1, W_cur * 0.5 + 0.5), L_cur))
        elif door_short == "Сверху":
            occupied.append((max(0.15, W_cur * 0.5 - 0.5), 0.0, min(W_cur - 0.1, W_cur * 0.5 + 0.5), door_clearance))
        elif door_short == "Слева":
            occupied.append((0.0, max(0.15, L_cur * 0.5 - 0.5), door_clearance, min(L_cur - 0.1, L_cur * 0.5 + 0.5)))
        else:
            occupied.append((W_cur - door_clearance, max(0.15, L_cur * 0.5 - 0.5), W_cur, min(L_cur - 0.1, L_cur * 0.5 + 0.5)))

        def _overlaps(x1: float, y1: float, x2: float, y2: float, pad: float = 0.06) -> bool:
            if x1 < 0.04 or y1 < 0.04 or x2 > W_cur - 0.04 or y2 > L_cur - 0.04:
                return True
            for ox1, oy1, ox2, oy2 in occupied:
                if not (x2 + pad <= ox1 or x1 - pad >= ox2 or y2 + pad <= oy1 or y1 - pad >= oy2):
                    return True
            return False

        def _fit_dims(raw_w: float, raw_d: float, kind: str) -> tuple[float, float]:
            max_w = max(0.42, W_cur * 0.72)
            max_d = max(0.42, L_cur * 0.68)
            iw = min(float(raw_w), max_w)
            id_ = min(float(raw_d), max_d)
            if kind in ("sofa", "cabinet", "kitchen", "tv_console") and L_cur > W_cur * 1.25 and win_short in ("Справа", "Слева"):
                return round(min(float(raw_d), W_cur * 0.45), 2), round(min(float(raw_w), L_cur * 0.48), 2)
            return round(iw, 2), round(id_, 2)

        placed_now: list[dict] = []
        dropped = 0
        wall_walls = [w_side for w_side in all_walls if w_side != win_short]

        for idx, item in enumerate(solids[:24]):
            kind = item["kind"]
            iw, id_ = _fit_dims(item["dims_m"][0], item["dims_m"][1], kind)
            obs_wall, along_frac = _observed_wall_and_frac(item)
            cx_hint = float(item.get("cx_rel", 0.5) or 0.5)
            margin = 0.08
            candidates: list[tuple[float, float, float, float, float]] = []

            if item.get("zone") in ("wall", "window_or_wall"):
                pref_walls: list[str] = []
                if obs_wall and (obs_wall != win_short or item.get("zone") == "window_or_wall"):
                    pref_walls.append(obs_wall)
                if item.get("zone") == "window_or_wall" and win_short not in pref_walls:
                    pref_walls.append(win_short)
                for ws in wall_walls:
                    if ws != door_short and ws not in pref_walls:
                        pref_walls.append(ws)
                for ws in wall_walls:
                    if ws not in pref_walls:
                        pref_walls.append(ws)

                fracs_main = [along_frac, 0.25, 0.50, 0.75] if cx_hint <= 0.5 else [along_frac, 0.75, 0.50, 0.25]
                for w_side in pref_walls:
                    rot_w = wall_rot_map.get(w_side, 0.0)
                    # Учитываем поворот для узких длинных объектов вдоль боковых стен
                    eff_w, eff_d = (id_, iw) if w_side in ("Слева", "Справа") else (iw, id_)
                    if w_side == "Слева":
                        for frac in fracs_main:
                            candidates.append((margin, max(margin, min(L_cur - eff_d - margin, L_cur * frac - eff_d / 2)), rot_w, eff_w, eff_d))
                    elif w_side == "Справа":
                        for frac in fracs_main:
                            candidates.append((W_cur - eff_w - margin, max(margin, min(L_cur - eff_d - margin, L_cur * frac - eff_d / 2)), rot_w, eff_w, eff_d))
                    elif w_side == "Сверху":
                        for frac in fracs_main:
                            candidates.append((max(margin, min(W_cur - eff_w - margin, W_cur * frac - eff_w / 2)), margin, rot_w, eff_w, eff_d))
                    elif w_side == "Снизу":
                        for frac in fracs_main:
                            candidates.append((max(margin, min(W_cur - eff_w - margin, W_cur * frac - eff_w / 2)), L_cur - eff_d - margin, rot_w, eff_w, eff_d))

            elif item.get("zone") in ("corner", "window_or_corner"):
                if obs_wall == "Сверху":
                    candidates.extend([(0.14, 0.14, 0.0, iw, id_), (W_cur - iw - 0.14, 0.14, 0.0, iw, id_)])
                elif obs_wall == "Снизу":
                    candidates.extend([(0.14, L_cur - id_ - 0.14, 180.0, iw, id_), (W_cur - iw - 0.14, L_cur - id_ - 0.14, 180.0, iw, id_)])
                elif obs_wall == "Справа":
                    candidates.extend([(W_cur - id_ - 0.14, 0.14, -90.0, id_, iw), (W_cur - id_ - 0.14, L_cur - iw - 0.14, -90.0, id_, iw)])
                else:
                    candidates.extend([(0.14, 0.14, 90.0, id_, iw), (0.14, L_cur - iw - 0.14, 90.0, id_, iw)])
                candidates.extend([
                    (0.14, 0.14, 0.0, iw, id_), (W_cur - iw - 0.14, 0.14, 0.0, iw, id_),
                    (0.14, L_cur - id_ - 0.14, 0.0, iw, id_), (W_cur - iw - 0.14, L_cur - id_ - 0.14, 0.0, iw, id_),
                ])

            elif item.get("zone") in ("near_table", "near_bed"):
                anchors = [p for p in placed_now if p["kind"] in ("desk", "dining_table", "coffee_table", "bed")]
                for anc in anchors:
                    ax, ay, aw_p, al_p = anc["x_m"], anc["y_m"], anc["w_m"], anc["l_m"]
                    candidates.extend([
                        (ax + (aw_p - iw) * 0.5, ay + al_p + 0.08, 180.0, iw, id_),
                        (ax + (aw_p - iw) * 0.5, ay - id_ - 0.08, 0.0, iw, id_),
                        (ax + aw_p + 0.08, ay + (al_p - iw) * 0.5, -90.0, id_, iw),
                        (ax - id_ - 0.08, ay + (al_p - iw) * 0.5, 90.0, id_, iw),
                    ])
                for fy in [0.45, 0.30, 0.62, 0.20, 0.78]:
                    for fx in ([along_frac, 0.35, 0.65] if cx_hint < 0.5 else [along_frac, 0.65, 0.35]):
                        candidates.append((max(0.14, min(W_cur - iw - 0.14, W_cur * fx - iw / 2)), max(0.14, min(L_cur - id_ - 0.14, L_cur * fy - id_ / 2)), 0.0, iw, id_))

            else:
                for fy in [0.45, 0.30, 0.65, 0.22, 0.78]:
                    for fx in ([along_frac, 0.45, 0.62, 0.32] if cx_hint >= 0.45 else [along_frac, 0.35, 0.55, 0.72]):
                        candidates.append((max(0.14, min(W_cur - iw - 0.14, W_cur * fx - iw / 2)), max(0.14, min(L_cur - id_ - 0.14, L_cur * fy - id_ / 2)), 0.0, iw, id_))

            # Плотная сетка запасных кандидатов, чтобы гарантированно найти свободное место
            for gy in np.linspace(0.10, max(0.14, L_cur - id_ - 0.10), 9):
                for gx in np.linspace(0.10, max(0.14, W_cur - iw - 0.10), 9):
                    candidates.append((float(gx), float(gy), 0.0, iw, id_))

            chosen = None
            for cx, cy, crot, ew, ed in candidates:
                if not _overlaps(cx, cy, cx + ew, cy + ed):
                    chosen = (round(cx, 2), round(cy, 2), round(float(crot), 1), ew, ed)
                    break

            if chosen is not None:
                px, py, prot, ew, ed = chosen
                occupied.append((px, py, px + ew, py + ed))
                placed_now.append({
                    "id": item.get("id", f"{kind}_{idx}"),
                    "kind": kind,
                    "label": item["ru"],
                    "x_m": px,
                    "y_m": py,
                    "w_m": iw,
                    "l_m": id_,
                    "rot_deg": prot,
                    "view_idx": item.get("view_idx", 0),
                    "bbox_norm": item.get("bbox_norm"),
                    "is_exterior": bool(item.get("is_exterior", False)),
                    "color": accent_hex if kind in ("sofa", "armchair", "pouf", "bed") else (detail_hex if kind in ("cabinet", "bookshelf", "tv_console") else "#F8FAFC"),
                    "shape": "circle" if kind in ("pouf", "plant", "lamp") else ("round_rect" if kind == "coffee_table" else "rect"),
                })
            else:
                dropped += 1

        return placed_now, dropped

    W, L = base_W, base_L
    placed_items, dropped_cnt = _try_place_all(W, L)
    auto_expanded = False
    if allow_area_expand and dropped_cnt > 0:
        for _step in range(18):
            if dropped_cnt == 0 or (W >= 12.0 and L >= 12.0):
                break
            W = round(min(12.0, W + 0.50), 2)
            L = round(min(12.0, L + 0.50), 2)
            placed_items, dropped_cnt = _try_place_all(W, L)
            auto_expanded = True

    wall_walls = [w_side for w_side in all_walls if w_side != win_short]

    # Добавляем настенные и оконные элементы (шторы, картины, зеркала, люстру) с высотой установки (elevation_m)
    wall_extras = [d for d in detected_items if not d.get("place_2d") and d.get("kind") in ("curtains", "art", "mirror", "pendant")]
    for ex_idx, ex in enumerate(wall_extras):
        ekind = ex.get("kind", "")
        dims = ex.get("dims_m", (0.8, 0.1))
        if ekind == "curtains" and not any(it.get("kind") == "curtains" for it in placed_items):
            cw = round(min(float(dims[0]), max(0.8, (W if win_short in ("Сверху", "Снизу") else L) * 0.72)), 2)
            cd = 0.18
            ch = round(min(2.40, max(1.6, float(height_m) - 0.14)), 2)
            c_elev = round(max(0.0, float(height_m) - ch - 0.04), 2)
            if win_short == "Сверху":
                cx, cy, crot = round((W - cw) * 0.5, 2), 0.02, 0.0
            elif win_short == "Снизу":
                cx, cy, crot = round((W - cw) * 0.5, 2), round(max(0.0, L - cd - 0.02), 2), 0.0
            elif win_short == "Слева":
                cx, cy, crot = 0.02, round((L - cd) * 0.5, 2), 90.0
            else:
                cx, cy, crot = round(max(0.0, W - cd - 0.02), 2), round((L - cd) * 0.5, 2), 90.0
            placed_items.append({
                "id": ex.get("id", f"curtains_{ex_idx}"),
                "kind": "curtains",
                "label": ex.get("ru", "Шторы и карниз на окно"),
                "x_m": cx,
                "y_m": cy,
                "elevation_m": c_elev,
                "w_m": cw,
                "l_m": cd,
                "h_m": ch,
                "rot_deg": crot,
                "view_idx": ex.get("view_idx", 0),
                "bbox_norm": ex.get("bbox_norm"),
                "is_exterior": False,
                "color": "#d6cfc2",
                "shape": "rect",
            })
        elif ekind in ("art", "mirror"):
            out_kind = "wall_art" if ekind == "art" else "mirror"
            if any(it.get("kind") == out_kind for it in placed_items):
                continue
            aw = round(min(float(dims[0]), max(0.45, min(W, L) * 0.45)), 2)
            ad = 0.08 if out_kind == "wall_art" else 0.12
            ah = 0.65 if out_kind == "wall_art" else round(min(1.68, max(0.9, float(height_m) * 0.62)), 2)
            a_elev = 1.35 if out_kind == "wall_art" else 0.08
            pref_wall = next((s for s in wall_walls if s != door_short), wall_walls[0] if wall_walls else "Слева")
            if pref_wall == "Сверху":
                ax, ay, arot = round((W - aw) * 0.5, 2), 0.02, 0.0
            elif pref_wall == "Снизу":
                ax, ay, arot = round((W - aw) * 0.5, 2), round(max(0.0, L - ad - 0.02), 2), 180.0
            elif pref_wall == "Справа":
                ax, ay, arot = round(max(0.0, W - aw * 0.5 - ad * 0.5 - 0.02), 2), round((L - ad) * 0.5, 2), -90.0
            else:
                ax, ay, arot = round(max(0.0, -aw * 0.5 + ad * 0.5 + 0.06), 2), round((L - ad) * 0.5, 2), 90.0
            placed_items.append({
                "id": ex.get("id", f"{out_kind}_{ex_idx}"),
                "kind": out_kind,
                "label": ex.get("ru", "Картина / настенный декор"),
                "x_m": max(0.02, ax),
                "y_m": max(0.02, ay),
                "elevation_m": a_elev,
                "w_m": aw,
                "l_m": ad,
                "h_m": ah,
                "rot_deg": arot,
                "view_idx": ex.get("view_idx", 0),
                "bbox_norm": ex.get("bbox_norm"),
                "is_exterior": False,
                "color": detail_hex if out_kind == "wall_art" else "#b4c6d4",
                "shape": "rect",
            })

    # Добавляем ковёр под центральную группу (без блокировки)
    for rg in rugs[:1]:
        rw = round(min(rg["dims_m"][0], W * 0.68), 2)
        rl = round(min(rg["dims_m"][1], L * 0.46), 2)
        rx = round((W - rw) / 2.0, 2)
        ry = round((L - rl) / 2.0, 2)
        placed_items.insert(0, {
            "id": rg.get("id", "rug_0"),
            "kind": "rug",
            "label": rg["ru"],
            "x_m": rx,
            "y_m": ry,
            "w_m": rw,
            "l_m": rl,
            "view_idx": rg.get("view_idx", 0),
            "bbox_norm": rg.get("bbox_norm"),
            "is_exterior": False,
            "color": accent_hex,
            "shape": "rug",
        })

    return {
        "style": style,
        "room_type": room_type,
        "width_m": W,
        "length_m": L,
        "height_m": round(max(2.0, min(5.5, float(height_m))), 2),
        "area_m2": round(W * L, 1),
        "auto_expanded": auto_expanded,
        "window_wall": _full_wall_name(win_short),
        "door_wall": _full_wall_name(door_short),
        "panoramic_window": panoramic_window,
        "wall_hex": wall_hex,
        "floor_hex": floor_hex,
        "accent_hex": accent_hex,
        "detail_hex": detail_hex,
        "total_rub": total_rub,
        "total_str": format_rub(total_rub),
        "items": placed_items,
    }


def inspect_variant_renders(
    views: list[dict] | list[Image.Image],
    style: str,
    room_type: str,
    budget_tier: str,
    width_m: float,
    length_m: float,
    window_wall: str,
    door_wall: str,
    source_images: list[Image.Image] | None = None,
    panoramic_window_override: bool | None = None,
    use_detector: bool = True,
    height_m: float = 2.7,
) -> dict:
    """
    Полный аудит сгенерированного варианта дизайна:
      1. Находит реальные объекты на всех ракурсах генерации (с bbox_norm);
      2. Определяет зоны окна/экстерьера и поверхностей для интерактивного выбора;
      3. Оценивает геометрию по исходным фото;
      4. Считает смету со строкой «ИТОГО»;
      5. Собирает `layout_spec` для индивидуальной 2D-схемы и 3D-тура.
    """
    render_pils = [
        (v["image"] if isinstance(v, dict) else v)
        for v in views
        if (v.get("image") if isinstance(v, dict) else v) is not None
    ]
    detected_items, detector_used = detect_objects_in_images(
        render_pils,
        room_type=room_type,
        use_detector=use_detector,
    )
    exterior_zones = detect_exterior_zones_cv(render_pils)
    geom = analyze_room_geometry_from_photos(source_images, window_wall, door_wall, room_type)
    is_panoramic = (
        panoramic_window_override
        if panoramic_window_override is not None
        else geom["panoramic_window"]
    )

    estimate_rows, total_rub = build_variant_estimate(
        detected_items=detected_items,
        style=style,
        room_type=room_type,
        budget_tier=budget_tier,
        width_m=width_m,
        length_m=length_m,
        detector_used=detector_used,
        height_m=height_m,
    )
    view_angles_map: dict[int, float] = {}
    for pos, v in enumerate(views):
        if isinstance(v, dict):
            vi = int(v.get("view_idx", pos))
            cp = v.get("camera_pose")
            if isinstance(cp, dict) and cp.get("yaw_deg") is not None:
                view_angles_map[vi] = float(cp["yaw_deg"])
            elif v.get("angle_deg") is not None:
                view_angles_map[vi] = float(v["angle_deg"])
            else:
                view_angles_map[vi] = float(pos) * (360.0 / max(1, len(views)))

    layout_spec = build_variant_layout_spec(
        detected_items=detected_items,
        style=style,
        room_type=room_type,
        width_m=width_m,
        length_m=length_m,
        window_wall=geom.get("window_wall", window_wall),
        door_wall=geom.get("door_wall", door_wall),
        total_rub=total_rub,
        panoramic_window=is_panoramic,
        height_m=height_m,
        view_angles=view_angles_map or None,
        allow_area_expand=True,
    )

    selectable_zones = list(detected_items) + exterior_zones

    return {
        "detected_items": detected_items,
        "exterior_zones": exterior_zones,
        "selectable_zones": selectable_zones,
        "detector_used": detector_used,
        "geometry": geom,
        "estimate_rows": estimate_rows,
        "total_rub": total_rub,
        "total_str": format_rub(total_rub),
        "layout_spec": layout_spec,
    }
