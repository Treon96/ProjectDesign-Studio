"""
Модуль интеллектуального анализа интерьера и архитектурного планирования.
Использует облачный Gemini Vision/LLM (при наличии доступа) и полную базу сценариев для всех 8 типов помещений.
"""
import os
import json
import re
from PIL import Image
from dotenv import load_dotenv

ENV_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
load_dotenv(ENV_PATH, override=True)

# Базовые стили и их визуальные ключевые слова для локального AI-рендера
STYLE_DEFINITIONS = {
    "✨ Без стиля (своё описание)": {
        "is_custom_no_style": True,
        "prompt_en": "custom tailored interior design, cohesive materials, thoughtful architecture, balanced lighting",
        "negative_en": "cluttered, messy, distorted window, crooked lines, blurry, low quality, cartoon, anime",
        "desc": "Свободный режим: нейросеть не навязывает готовый стиль, а воплощает вашу идею из поля «Особые пожелания / свой промпт» ниже.",
        "colors": [
            {"name": "Базовый светлый", "hex": "#F4F2EE", "share_pct": 60, "role": "База (по вашему описанию)"},
            {"name": "Природный тон", "hex": "#C2A88C", "share_pct": 30, "role": "Акцентные поверхности"},
            {"name": "Графит", "hex": "#2E3338", "share_pct": 10, "role": "Детали и фурнитура"},
        ],
        "materials": "Определяются вашим текстовым описанием (можно указать любые цвета, фактуры, породы дерева, камень и освещение)."
    },
    "Скандинавский (Scandi)": {
        "prompt_en": "scandinavian interior design, matte warm white walls, light natural oak chevron parquet floor, cozy textiles, minimalist nordic furniture, black metal accents, indoor plants, soft daylight",
        "negative_en": "old floral wallpaper, cluttered, messy, distorted window, crooked lines, dark, low quality, cartoon, anime",
        "desc": "Светлое функциональное пространство с акцентом на натуральное дерево (дуб/ясень), матовые белые или светло-серые стены, тактильный текстиль и обилие воздуха.",
        "colors": [
            {"name": "Белый матовый", "hex": "#F7F7F5", "share_pct": 55, "role": "Стены и потолок"},
            {"name": "Светлый дуб", "hex": "#D5B08C", "share_pct": 30, "role": "Пол и дерево"},
            {"name": "Шалфейный", "hex": "#8FA086", "share_pct": 10, "role": "Текстиль/акцент"},
            {"name": "Мягкий графит", "hex": "#343A40", "share_pct": 5, "role": "Светильники и детали"}
        ],
        "materials": "Моющаяся матовая краска (Tikkurila/Dulux), инженерная доска/кварцвинил под светлый дуб, лён и рогожка (либо антивандальный велюр), матовая чёрная фурнитура."
    },
    "Джапанди (Japandi)": {
        "prompt_en": "japandi wabi-sabi interior design, warm beige microcement plaster walls, natural walnut wood slats, low profile linen furniture, organic ceramic decor, warm diffused architectural lighting",
        "negative_en": "floral wallpaper, bright neon, cluttered, ornate baroque, messy, distorted geometry, low resolution",
        "desc": "Спокойный синтез японского минимализма (ваби-саби) и скандинавского уюта: тёплые песчаные и глиняные оттенки, натуральный орех, чистые поверхности и тактильные фактуры.",
        "colors": [
            {"name": "Тёплый лён", "hex": "#EDE6DA", "share_pct": 55, "role": "Стены / декоративная штукатурка"},
            {"name": "Тёмный орех", "hex": "#5C4332", "share_pct": 30, "role": "Рейки, мебель, пол"},
            {"name": "Терракота / глина", "hex": "#B87356", "share_pct": 10, "role": "Декор и текстиль"},
            {"name": "Тёплый камень", "hex": "#8B8A84", "share_pct": 5, "role": "Керамогранит и камень"}
        ],
        "materials": "Декоративная штукатурка под микроцемент, шпон ореха, рейки, светлый травертин/керамогранит, букле и хлопок, светильники из рисовой бумаги."
    },
    "Современный минимализм": {
        "prompt_en": "modern luxury minimalist interior design, smooth alabaster walls, hidden shadow-gap baseboards, architectural linear LED track lighting, smoked walnut accents, sleek contemporary furniture",
        "negative_en": "floral wallpaper, patterned tiles, clutter, busy textures, ornate molding, distorted walls, blurry",
        "desc": "Чистая архитектура линий без визуального шума: скрытые системы хранения до потолка, линейный архитектурный свет, матовые монохромные плоскости и премиальные текстуры.",
        "colors": [
            {"name": "Алебастровый белый", "hex": "#F2F3F5", "share_pct": 55, "role": "Монолитные стены"},
            {"name": "Дымчатый серый", "hex": "#AEB2B7", "share_pct": 30, "role": "Пол и фасады"},
            {"name": "Шоколадный орех", "hex": "#4B3B31", "share_pct": 10, "role": "Акцентная панель"},
            {"name": "Чёрный мат", "hex": "#1B1D20", "share_pct": 5, "role": "Трековый свет и профили"}
        ],
        "materials": "Покраска стен под яйцо (теневой профиль вместо плинтусов), крупноформатный керамогранит или однополосная доска, шпон ореха, трековые магнитные светильники."
    },
    "Современный Лофт (Soft Loft)": {
        "prompt_en": "modern soft loft interior design, warm architectural concrete texture, black slim steel frame accents, rich warm wood tones, cognac leather and soft boucle upholstery, warm Edison pendant lights",
        "negative_en": "old floral wallpaper, granny style, cheap plastic, cluttered, distorted geometry, blurry, cartoonish",
        "desc": "Мягкий городской лофт без грубой индустриальности: сочетание фактурного бетона или деликатного кирпича с тёплым деревом, тонким чёрным металлом и уютным тёплым светом.",
        "colors": [
            {"name": "Архитектурный бетон", "hex": "#8A8E91", "share_pct": 55, "role": "Базовые стены"},
            {"name": "Тёплое дерево", "hex": "#8C5A38", "share_pct": 30, "role": "Пол и столешницы"},
            {"name": "Винтажный терракот", "hex": "#9E4F39", "share_pct": 10, "role": "Акцентные детали"},
            {"name": "Чёрный металл", "hex": "#222426", "share_pct": 5, "role": "Каркасы, рамы, споты"}
        ],
        "materials": "Микробетон/декоративная штукатурка, состаренный дуб, матовый чёрный металл (порошковая покраска), кожа или износостойкий микровелюр."
    },
    "Неоклассика": {
        "prompt_en": "modern neoclassical interior design, elegant painted walls with subtle thin moldings, light oak herringbone parquet floor, brass brushed metal details, velvet upholstery, balanced architectural lighting",
        "negative_en": "heavy baroque gold, old floral wallpaper, cheap linoleum, cluttered, distorted perspective, low quality",
        "desc": "Современная лёгкая классика: аккуратные тонкие молдинги, симметрия, светлый паркет «французская ёлка», матовая латунь и мягкий бархатистый текстиль.",
        "colors": [
            {"name": "Слоновая кость", "hex": "#F4EFE6", "share_pct": 55, "role": "Стены с молдингами"},
            {"name": "Французский серый", "hex": "#BFC4C6", "share_pct": 30, "role": "Фасады и текстиль"},
            {"name": "Матовая латунь", "hex": "#C4A059", "share_pct": 10, "role": "Свет и фурнитура"},
            {"name": "Глубокий шалфей", "hex": "#2D4F44", "share_pct": 5, "role": "Акцентная обивка"}
        ],
        "materials": "Полиуретановые молдинги (Orac/Европласт) под покраску, паркетная доска или кварцвинил «ёлочка», матовая латунь, бархат/антивандальный велюр."
    },
    "Контемпорари (Современный)": {
        "prompt_en": "contemporary interior design, smooth matte neutral walls, wide plank oak flooring, streamlined modular sofa, warm wood accents, recessed linear lighting, curated artwork",
        "negative_en": "ornate vintage, cluttered, heavy drapes, distorted geometry, low quality, blurry",
        "desc": "Актуальный городской комфорт: лаконичные формы, функциональная мягкая мебель, нейтральная тёплая палитра и продуманные сценарии освещения.",
        "colors": [
            {"name": "Тёплый белый", "hex": "#F5F3EE", "share_pct": 60, "role": "Стены и потолок"},
            {"name": "Дымчатый дуб", "hex": "#A98F75", "share_pct": 30, "role": "Пол и панели"},
            {"name": "Тёплая бронза", "hex": "#8B6F52", "share_pct": 10, "role": "Светильники и акценты"},
        ],
        "materials": "Краска Tikkurila/Little Greene, инженерная доска, шпонированные панели, текстиль букле и микровелюр, трековый свет."
    },
    "Хай-тек (Hi-Tech)": {
        "prompt_en": "high-tech futuristic interior design, glossy architectural panels, integrated LED strip lighting, monochrome charcoal and white palette, tempered glass, brushed chrome metal",
        "negative_en": "rustic wood, floral wallpaper, vintage ornate, cluttered, crooked lines, low quality",
        "desc": "Технологичный футуризм: чистая геометрия, скрытые LED-линии, стекло, матовый металл, монохромная гамма и максимум свободного пространства.",
        "colors": [
            {"name": "Холодный белый", "hex": "#F1F5F9", "share_pct": 60, "role": "Основные плоскости"},
            {"name": "Титан / графит", "hex": "#2A3038", "share_pct": 30, "role": "Панели и техника"},
            {"name": "Холодный LED-акцент", "hex": "#38BDF8", "share_pct": 10, "role": "Световые линии"},
        ],
        "materials": "Крупноформатный керамогранит, закалённое тонированное стекло, анодированный алюминий, скрытые треки и умный свет."
    },
    "Эко / Биофильный": {
        "prompt_en": "biophilic eco organic interior design, natural timber walls, abundant lush indoor plants, limewash plaster, stone textures, rattan and linen furniture, abundant natural sunlight",
        "negative_en": "plastic glossy surfaces, neon lights, synthetic dark cave, cluttered, deformed geometry, low quality",
        "desc": "Единение с природой: натуральное необработанное дерево, известковая штукатурка, камень, ротанг, льняной текстиль и живая зелень.",
        "colors": [
            {"name": "Известковый песок", "hex": "#EAE4D7", "share_pct": 60, "role": "Стены"},
            {"name": "Натуральный ясень", "hex": "#C8A984", "share_pct": 25, "role": "Дерево и мебель"},
            {"name": "Ботанический зелёный", "hex": "#4E6E52", "share_pct": 15, "role": "Растения и текстиль"},
        ],
        "materials": "Известковая штукатурка, массив ясеня/дуба под маслом, травертин, ротанг, небелёный лён, живые растения."
    },
    "Mid-Century Modern": {
        "prompt_en": "mid-century modern 1960s interior design, rich teak and walnut wood credenza, tapered wooden legs, mustard and olive accents, geometric rug, brass sputnik chandelier, warm daylight",
        "negative_en": "modern minimalist white box, cheap plastic, baroque ornate, cluttered, blurry, low quality",
        "desc": "Ретро-модерн середины XX века: тёплый орех и тик, мебель на тонких конусных ножках, горчичные и оливковые акценты, винтажный свет.",
        "colors": [
            {"name": "Тёплый крем", "hex": "#F3ECE0", "share_pct": 55, "role": "Стены"},
            {"name": "Тёплый тик / орех", "hex": "#7D4E2D", "share_pct": 30, "role": "Корпусная мебель и пол"},
            {"name": "Горчично-оливковый", "hex": "#C7923E", "share_pct": 15, "role": "Кресла и декор"},
        ],
        "materials": "Шпон ореха и тика, паркет, фактурная шерсть/букле, латунь и матовое молочное стекло."
    },
    "Прованс": {
        "prompt_en": "french provence country interior design, soft lavender and cream plaster walls, whitewashed distressed oak wood furniture, linen floral subtle cushions, ceramic decor, soft sunlit window",
        "negative_en": "industrial dark concrete, cyberpunk neon, black glossy chrome, messy, deformed geometry, low quality",
        "desc": "Уютный юг Франции: выбеленное дерево, пастельные пудровые и лавандовые оттенки, лёгкий льняной текстиль, керамика и солнечная атмосфера.",
        "colors": [
            {"name": "Молочный крем", "hex": "#F7F2E9", "share_pct": 60, "role": "Стены и мебель"},
            {"name": "Пыльная лаванда", "hex": "#A89BB9", "share_pct": 25, "role": "Текстиль и детали"},
            {"name": "Выбеленный дуб", "hex": "#CBB89D", "share_pct": 15, "role": "Пол и столешницы"},
        ],
        "materials": "Фактурная штукатурка, состаренный выбеленный массив, кованые ручки, натуральный лён и хлопок."
    },
    "Средиземноморский": {
        "prompt_en": "mediterranean coastal interior design, arched whitewashed plaster walls, terracotta tile accents, natural oak beams, woven textiles, azure ceramic vases, bright coastal sunlight",
        "negative_en": "dark gothic, cyberpunk, industrial cold metal, cluttered, distorted geometry, low quality",
        "desc": "Курортная лёгкость: светлая фактурная штукатурка, мягкие арки, терракота и песочные оттенки, ротанг и лазурные акценты.",
        "colors": [
            {"name": "Белёная известь", "hex": "#F8F6F1", "share_pct": 65, "role": "Стены"},
            {"name": "Тёплая терракота", "hex": "#C56E4B", "share_pct": 20, "role": "Декор и плитка"},
            {"name": "Морская лазурь", "hex": "#3B7A9E", "share_pct": 15, "role": "Текстиль и керамика"},
        ],
        "materials": "Известковая штукатурка, терракотовая или каменная плитка, светлое дерево, плетение, лён."
    },
    "Арт-деко": {
        "prompt_en": "art deco luxury interior design, geometric wall inlays, emerald velvet curved sofa, marble fireplace, brushed gold brass accents, fluted glass sconces, dramatic warm architectural lighting",
        "negative_en": "cheap rustic plastic, messy student dorm, dull flat gray, crooked lines, low quality",
        "desc": "Элегантная геометрия и статусный глянец: бархат глубоких оттенков, мрамор с выразительным рисунком, латунь и рифлёное стекло.",
        "colors": [
            {"name": "Жемчужно-графитовый", "hex": "#353942", "share_pct": 50, "role": "Стены и контраст"},
            {"name": "Изумрудный велюр", "hex": "#1D5B4C", "share_pct": 30, "role": "Мягкая мебель"},
            {"name": "Полированная латунь", "hex": "#D4AF37", "share_pct": 20, "role": "Геометрия и свет"},
        ],
        "materials": "Мрамор/крупноформатный керамогранит, латунные вставки, рифлёное стекло, бархат и тёмный тонированный шпон."
    },
    "Бохо-шик": {
        "prompt_en": "boho chic cozy interior design, warm textured plaster walls, macrame wall art, layered patterned kilim rug, rattan armchair, abundant indoor plants, warm amber ambient light",
        "negative_en": "sterile hospital white, cold office hi-tech, messy trash, distorted window, low quality",
        "desc": "Творческая свобода и тепло: плетёный декор, многослойный текстиль и ковры, натуральное дерево, керамика ручной работы и много растений.",
        "colors": [
            {"name": "Тёплый песок", "hex": "#EFE5D6", "share_pct": 55, "role": "Стены и база"},
            {"name": "Терракота и охра", "hex": "#C86D44", "share_pct": 25, "role": "Ковёр и подушки"},
            {"name": "Оливковая зелень", "hex": "#6E8259", "share_pct": 20, "role": "Растения и акценты"},
        ],
        "materials": "Натуральное дерево, джут, ротанг, макраме, тканые килимы, матовая керамика и хлопок."
    },
    "Японский дзен": {
        "prompt_en": "japanese zen traditional modern interior design, shoji sliding paper screens, tatami mat accents, low cedar wood furniture, minimalist ikebana, tranquil soft diffused daylight",
        "negative_en": "heavy baroque gold, bright neon clutter, bulky western sofa, crooked lines, low quality",
        "desc": "Философия тишины: раздвижные перегородки сёдзи, низкая деревянная мебель, натуральный кедр и спокойный рассеянный свет.",
        "colors": [
            {"name": "Рисовая бумага", "hex": "#F4EFE4", "share_pct": 60, "role": "Стены и экраны"},
            {"name": "Светлый кедр / бамбук", "hex": "#B58E63", "share_pct": 30, "role": "Деревянный каркас"},
            {"name": "Угольный суми", "hex": "#2F2E2B", "share_pct": 10, "role": "Графичные акценты"},
        ],
        "materials": "Светлый кедр/хиноки, матовое стекло или рисовая бумага, натуральные циновки, льняной и хлопковый текстиль."
    },
    "Классический уют": {
        "prompt_en": "warm classic timeless interior design, cream panelled wainscoting walls, rich oak parquet floor, tufted linen sofa, warm table lamps, draped curtains, inviting daylight",
        "negative_en": "cold hi-tech metal, neon cyberpunk, empty concrete box, deformed geometry, low quality",
        "desc": "Вневременная домашняя классика: тёплые деревянные полы, мягкий классический текстиль, портьеры, тёплый абажурный свет и уют.",
        "colors": [
            {"name": "Сливочный беж", "hex": "#F1E9DA", "share_pct": 60, "role": "Стены и молдинги"},
            {"name": "Тёплый дуб", "hex": "#8D6748", "share_pct": 30, "role": "Пол и мебель"},
            {"name": "Шалфейно-золотистый", "hex": "#9C8A5B", "share_pct": 10, "role": "Шторы и детали"},
        ],
        "materials": "Классические панели буазери, паркетная доска, плотные портьерные ткани, тёплое стекло и латунь."
    }
}

DEFAULT_ROOM_TYPE = "✨ Авто (определить по фото и тексту)"


def is_auto_room_type(room_type: str | None) -> bool:
    """Проверяет, включён ли авто-режим типа помещения (без навязывания шаблонной мебели)."""
    rt = str(room_type or "").strip().lower()
    return (not rt) or ("авто" in rt)


# Компактные наборы мебели и ремонта (укладываются в лимит 77 токенов CLIP вместе со стилем)
ROOM_FURNITURE_PROMPTS = {
    "Лоджия / Балкон / Веранда": "fully renovated furnished lounge balcony, armchair, coffee table, tall cabinet, plants, bright window",
    "Ванная комната": "fully renovated modern bathroom, floating vanity sink, LED mirror, glass shower, porcelain tiles",
    "Кабинет / Домашний офис": "fully renovated home office, wooden desk, ergonomic chair, bookcase, accent armchair, bright window",
    "Прихожая / Коридор": "fully renovated modern hallway, built-in wardrobe, upholstered bench, backlit mirror, console",
    "Детская комната": "fully renovated kids bedroom, bed with pillows, study desk, toy storage cabinet, soft rug, window",
    "Спальня": "fully renovated modern bedroom, upholstered double bed, nightstands, lamps, wardrobe, rug, curtains",
    "Кухня-гостиная (европланировка)": "fully renovated open kitchen living room, modern cabinetry, dining table, sofa, pendant lights",
    "Гостиная": "fully renovated furnished living room, modern sofa, coffee table, rug, TV console, floor lamp, window",
}

_WISH_KEYWORD_MAP = [
    (["холодильник", "мини-холодильник", "бар"], "built-in mini fridge cabinet"),
    (["кот", "кошк", "питом", "животн"], "pet-friendly sofa, cat bed"),
    (["диван", "кресл", "лежак", "отдых"], "lounge armchair with cushions"),
    (["шкаф", "хранен", "стеллаж", "полк"], "built-in storage wardrobe"),
    (["стол", "рабоч", "компьютер"], "wooden desk or table"),
    (["растен", "цвет", "зелен"], "potted plants"),
    (["свет", "подсвет", "бра", "люстр"], "warm LED lighting"),
    (["штор", "жалюз", "тюль"], "modern curtains"),
    (["ковер", "ковёр"], "textured area rug"),
    (["зеркал"], "backlit mirror"),
]

_RU_EN_PROMPT_TERMS = [
    (["панорамн", "окно в пол", "большие окна"], "panoramic floor-to-ceiling windows"),
    (["тепл", "уютн"], "warm cozy lighting"),
    (["холодн", "строг"], "cool crisp lighting"),
    (["белый", "белая", "белые", "белых", "белом", "молочн", "светл"], "bright white light tones"),
    (["черн", "чёрн", "темн", "графит", "антрацит"], "charcoal black dark accents"),
    (["серый", "серая", "серые", "серых", "сером"], "soft gray tones"),
    (["бежев", "песоч", "кремов", "слонов"], "warm beige cream tones"),
    (["изумруд"], "emerald green"),
    (["зелен", "шалфей", "оливк"], "sage green olive accents"),
    (["син", "голуб", "лазур"], "deep navy azure blue"),
    (["терракот", "кирпичн", "рыж"], "warm terracotta"),
    (["розов", "пудр"], "dusty blush pink"),
    (["дерев", "дуб", "ясен", "массив"], "natural oak wood"),
    (["орех", "темное дерево"], "rich walnut wood"),
    (["мрамор"], "natural marble"),
    (["бетон", "микроцемент"], "architectural microcement concrete"),
    (["кирпич"], "exposed brick wall"),
    (["камен", "травертин", "сланец"], "natural travertine stone"),
    (["бархат", "велюр"], "soft velvet upholstery"),
    (["лен", "льн", "хлопок", "букле"], "natural linen boucle fabric"),
    (["кож"], "cognac leather"),
    (["латун", "золот"], "brushed brass gold accents"),
    (["хром", "металл", "стал"], "brushed steel metal details"),
    (["стекл", "витраж"], "tempered glass partitions"),
    (["камин"], "modern built-in fireplace"),
    (["аквариум"], "built-in illuminated aquarium"),
    (["рейк"], "vertical wood wall slats"),
    (["паркет", "ёлочк", "елочк"], "oak herringbone parquet floor"),
    (["плитк", "керамогранит"], "large format porcelain tiles"),
    (["штукатурк"], "textured limewash plaster walls"),
    (["диван"], "modern comfortable sofa"),
    (["кресл"], "accent lounge armchair"),
    (["кроват"], "upholstered modern bed"),
    (["кухн", "остров"], "sleek modern kitchen island"),
    (["шкаф", "гардероб", "стеллаж"], "built-in floor-to-ceiling wardrobe"),
    (["стол", "рабоч"], "minimalist wooden desk"),
    (["люстр", "подвес"], "designer pendant chandelier"),
    (["подсвет", "led", "лед"], "hidden warm LED strip lighting"),
    (["растен", "фикус", "монстер"], "lush potted indoor plants"),
    (["штор", "тюль"], "flowing blackout curtains"),
    (["ковр", "ковер", "ковёр"], "textured area rug"),
    (["зеркал"], "backlit architectural mirror"),
    (["сканди"], "scandinavian aesthetic"),
    (["лофт"], "soft loft industrial aesthetic"),
    (["минимализм"], "minimalist clean aesthetic"),
    (["классик", "неоклассик"], "modern classic aesthetic"),
    (["прованс"], "french provence aesthetic"),
    (["арт-деко", "ардеко"], "art deco glamour aesthetic"),
    (["япон", "дзен", "джапанди"], "japandi zen aesthetic"),
    (["эко", "природ"], "biophilic eco aesthetic"),
    (["хай-тек", "хайтек", "футур"], "high-tech futuristic aesthetic"),
]


def translate_custom_prompt_ru_to_en(text: str) -> str:
    """Переводит произвольный промпт (RU/EN) для режима «Без стиля» и кастомных описаний."""
    if not text or not text.strip():
        return ""
    raw = text.strip()
    low = raw.lower()
    tags = []
    for triggers, en_tag in _RU_EN_PROMPT_TERMS:
        if any(t in low for t in triggers):
            if en_tag not in tags:
                tags.append(en_tag)
    en_chunks = re.findall(r"[A-Za-z][A-Za-z0-9\s,\-]{2,}", raw)
    for chunk in en_chunks:
        cleaned = chunk.strip(" ,.")
        if cleaned and cleaned.lower() not in [t.lower() for t in tags]:
            tags.append(cleaned)
    if not tags:
        return "custom tailored interior design, cohesive lighting and materials"
    return ", ".join(tags[:10])


def _translate_wishes_keywords(wishes: str) -> str:
    """Преобразует частые русскоязычные пожелания в компактные английские теги."""
    if not wishes or not wishes.strip():
        return ""
    low = wishes.lower()
    matched = []
    for triggers, en_tag in _WISH_KEYWORD_MAP:
        if any(t in low for t in triggers):
            matched.append(en_tag)
    extra_en = translate_custom_prompt_ru_to_en(wishes)
    if matched and extra_en:
        combined = matched[:3] + [t.strip() for t in extra_en.split(",") if t.strip() not in matched]
        return ", ".join(combined[:6])
    if matched:
        return ", ".join(matched[:4])
    return extra_en


def _trim_prompt_for_clip(prompt: str, max_words: int = 54) -> str:
    """Аккуратно укладывает промпт в лимит 77 токенов CLIP по границам фраз-запятых."""
    chunks = [c.strip() for c in str(prompt or "").split(",") if c.strip()]
    kept: list[str] = []
    used = 0
    for ch in chunks:
        wc = len(ch.split())
        if used + wc <= max_words or not kept:
            kept.append(ch)
            used += wc
        else:
            break
    return ", ".join(kept)


def build_style_prompt(
    style: str,
    room_type: str,
    area: float = 15.0,
    wishes: str = "",
    mode: str = "full_design",
    room_shell_en: str = "",
    custom_prompt: str = "",
    furniture_override_en: str = "",
) -> tuple[str, str]:
    """
    Собирает компактные (<=75 токенов) (prompt_en, negative_en) для заданного стиля и комнаты.
    mode='full_design' добавляет полный набор мебели и отделки с нуля;
    mode='redesign' работает в режиме мягкого обновления текущей комнаты.
    Поддерживает режим «✨ Без стиля (своё описание)» и произвольный пользовательский промпт.
    """
    style_info = STYLE_DEFINITIONS.get(style, STYLE_DEFINITIONS["Скандинавский (Scandi)"])
    is_auto_rt = is_auto_room_type(room_type)
    if is_auto_rt and float(area) < 10.5:
        furniture_en = "tastefully renovated compact room interior with ergonomic proportional seating, smart storage, matching room architecture"
    elif is_auto_rt:
        furniture_en = "tastefully renovated and furnished room interior matching room architecture"
    else:
        furniture_en = ROOM_FURNITURE_PROMPTS.get(room_type, ROOM_FURNITURE_PROMPTS["Гостиная"])
    custom_text = custom_prompt.strip() if custom_prompt and custom_prompt.strip() else ""
    wishes_en = _translate_wishes_keywords(wishes)
    custom_en = translate_custom_prompt_ru_to_en(custom_text) if custom_text else ""

    parts = []
    is_no_style = bool(style_info.get("is_custom_no_style"))
    has_override = bool(furniture_override_en and furniture_override_en.strip())

    if has_override:
        # При рендере по расстановке: сначала ядро стиля/отделки/света, потом видимая мебель, потом пожелания — чтобы CLIP не отрезал стиль и 360°-связность
        if is_no_style and (custom_en or wishes_en):
            parts.append(custom_en or wishes_en)
        else:
            parts.append(style_info["prompt_en"])
            if custom_en:
                parts.append(custom_en)
        parts.append(furniture_override_en.strip())
        if wishes_en and not (is_no_style and not custom_en):
            parts.append(wishes_en)
        parts.append("photorealistic interior, 8k")
        prompt_en = _trim_prompt_for_clip(", ".join(p for p in parts if p), max_words=42)
    else:
        if mode == "full_design":
            parts.append(furniture_en)
        else:
            room_desc = "residential room interior" if is_auto_rt else f"{room_type.lower()} interior"
            parts.append(f"{room_desc}, {area:.1f} sqm")

        if is_no_style and (custom_en or wishes_en):
            parts.append(custom_en or wishes_en)
        else:
            parts.append(style_info["prompt_en"])
            if custom_en:
                parts.append(custom_en)

        if room_shell_en and room_shell_en.strip():
            parts.append(room_shell_en.strip())
        if wishes_en and not (is_no_style and not custom_en):
            parts.append(wishes_en)

        parts.append("photorealistic interior photography, 8k")
        prompt_en = _trim_prompt_for_clip(", ".join(p for p in parts if p), max_words=58)

    base_neg = style_info.get("negative_en", "")
    if mode == "full_design":
        extra_neg = "empty room, unfurnished, bare concrete, unfinished, old furniture, clutter, deformed window, blurry"
    else:
        extra_neg = "cluttered, distorted window, low quality, blurry"
    negative_en = f"{base_neg}, {extra_neg}" if base_neg else extra_neg
    return prompt_en, negative_en


# Базовые типовые спецификации по всем 8 типам комнат (используются для fallback или без API)
ROOM_FURNITURE_FALLBACK = {
    "Лоджия / Балкон / Веранда": [
        {"item": "Компактное мягкое кресло-шезлонг или встроенная скамья с ящиками", "size": "120×70 см", "eco": "18 000 ₽", "mid": "42 000 ₽", "prem": "95 000 ₽"},
        {"item": "Узкий консольный/кофейный столик у панорамного окна", "size": "90×50 см", "eco": "6 500 ₽", "mid": "16 000 ₽", "prem": "38 000 ₽"},
        {"item": "Компактный шкаф-пенал или тумба-бар (маскировка мини-холодильника)", "size": "60×60×140 см", "eco": "14 000 ₽", "mid": "35 000 ₽", "prem": "85 000 ₽"},
        {"item": "Рулонные шторы блэкаут / деревянные жалюзи на остекление", "size": "По проёму", "eco": "8 000 ₽", "mid": "22 000 ₽", "prem": "55 000 ₽"},
        {"item": "Комплект декоративных настенных бра и тёплой LED-подсветки", "size": "2-3 точки", "eco": "5 500 ₽", "mid": "15 000 ₽", "prem": "42 000 ₽"},
    ],
    "Ванная комната": [
        {"item": "Подвесная тумба с накладной/литой раковиной (влагостойкая)", "size": "80×48 см", "eco": "18 000 ₽", "mid": "45 000 ₽", "prem": "115 000 ₽"},
        {"item": "Душевая перегородка (закалённое стекло 8 мм) или акриловая/литая ванна", "size": "170×75 см", "eco": "24 000 ₽", "mid": "65 000 ₽", "prem": "165 000 ₽"},
        {"item": "Инсталляция с безободковым подвесным унитазом", "size": "52×36 см", "eco": "22 000 ₽", "mid": "48 000 ₽", "prem": "110 000 ₽"},
        {"item": "Зеркало с контурной LED-подсветкой и антизапотеванием", "size": "80×90 см", "eco": "7 500 ₽", "mid": "19 000 ₽", "prem": "48 000 ₽"},
        {"item": "Электрический полотенцесушитель скрытого подключения", "size": "50×90 см", "eco": "8 000 ₽", "mid": "20 000 ₽", "prem": "52 000 ₽"},
    ],
    "Кабинет / Домашний офис": [
        {"item": "Рабочий стол со скрытым кабель-каналом (массив/ЛДСП)", "size": "140×70 см", "eco": "12 000 ₽", "mid": "34 000 ₽", "prem": "90 000 ₽"},
        {"item": "Эргономичное компьютерное кресло с поддержкой поясницы", "size": "65×65 см", "eco": "16 000 ₽", "mid": "45 000 ₽", "prem": "125 000 ₽"},
        {"item": "Встроенный стеллаж для документов, техники и книг", "size": "160×38×250 см", "eco": "22 000 ₽", "mid": "65 000 ₽", "prem": "160 000 ₽"},
        {"item": "Настольная лампа с высоким индексом цветопередачи (CRI>90)", "size": "45 см", "eco": "4 000 ₽", "mid": "12 000 ₽", "prem": "35 000 ₽"},
    ],
    "Прихожая / Коридор": [
        {"item": "Встроенный шкаф для верхней одежды до потолка с нишей-пуфом", "size": "160×60×260 см", "eco": "38 000 ₽", "mid": "95 000 ₽", "prem": "230 000 ₽"},
        {"item": "Подвесная консоль для ключей и мелочей", "size": "90×30 см", "eco": "6 000 ₽", "mid": "18 000 ₽", "prem": "48 000 ₽"},
        {"item": "Ростовое зеркало с мягкой закарнизной подсветкой", "size": "70×190 см", "eco": "7 000 ₽", "mid": "20 000 ₽", "prem": "55 000 ₽"},
        {"item": "Обувница с банкеткой в износостойкой ткани", "size": "90×38 см", "eco": "8 500 ₽", "mid": "22 000 ₽", "prem": "52 000 ₽"},
    ],
    "Детская комната": [
        {"item": "Кровать-тахта со съёмным бортиком и выдвижными ящиками", "size": "90×200 см", "eco": "22 000 ₽", "mid": "52 000 ₽", "prem": "130 000 ₽"},
        {"item": "Растущий письменный стол и эргономичный стул у окна", "size": "120×65 см", "eco": "15 000 ₽", "mid": "38 000 ₽", "prem": "85 000 ₽"},
        {"item": "Шкаф + система открытых/закрытых секций для игрушек", "size": "150×55×230 см", "eco": "28 000 ₽", "mid": "70 000 ₽", "prem": "175 000 ₽"},
        {"item": "Безворсовый гипоаллергенный ковёр для игровой зоны", "size": "160×230 см", "eco": "6 500 ₽", "mid": "18 000 ₽", "prem": "45 000 ₽"},
    ],
    "Спальня": [
        {"item": "Двуспальная кровать с мягким изголовьем и подъёмным механизмом", "size": "180×200 см", "eco": "38 000 ₽", "mid": "92 000 ₽", "prem": "240 000 ₽"},
        {"item": "Комплект из 2 прикроватных тумб + настенные бра для чтения", "size": "45×40 см", "eco": "12 000 ₽", "mid": "32 000 ₽", "prem": "85 000 ₽"},
        {"item": "Встроенный гардеробный шкаф до потолка", "size": "220×60×265 см", "eco": "55 000 ₽", "mid": "135 000 ₽", "prem": "340 000 ₽"},
        {"item": "Плотные шторы блэкаут + лёгкий тюль на скрытом карнизе", "size": "По стене", "eco": "14 000 ₽", "mid": "38 000 ₽", "prem": "95 000 ₽"},
    ],
    "Кухня-гостиная (европланировка)": [
        {"item": "Угловой или прямой кухонный гарнитур со встроенной техникой", "size": "320×60 см", "eco": "110 000 ₽", "mid": "280 000 ₽", "prem": "750 000 ₽"},
        {"item": "Раскладной обеденный стол + 4 стула в практичной обивке", "size": "140×85 см", "eco": "28 000 ₽", "mid": "72 000 ₽", "prem": "190 000 ₽"},
        {"item": "Раскладной диван с моющейся тканью (антикоготь/EasyClean)", "size": "230×100 см", "eco": "45 000 ₽", "mid": "115 000 ₽", "prem": "290 000 ₽"},
        {"item": "Подвесная ТВ-консоль с закрытым хранением", "size": "180×40 см", "eco": "14 000 ₽", "mid": "38 000 ₽", "prem": "105 000 ₽"},
    ],
    "Гостиная": [
        {"item": "Диван в износостойкой ткани на высоких опорах (удобно для уборки)", "size": "240×100 см", "eco": "42 000 ₽", "mid": "105 000 ₽", "prem": "280 000 ₽"},
        {"item": "Комплект журнальных столиков-трансформеров", "size": "Ø 75 + 50 см", "eco": "9 000 ₽", "mid": "24 000 ₽", "prem": "65 000 ₽"},
        {"item": "ТВ-зона: реечная панель + подвесная консоль", "size": "200×40 см", "eco": "18 000 ₽", "mid": "48 000 ₽", "prem": "135 000 ₽"},
        {"item": "Торшер + трековая система с зонированным светом", "size": "Комплект", "eco": "14 000 ₽", "mid": "38 000 ₽", "prem": "98 000 ₽"},
    ]
}


def _extract_json_block(text: str) -> dict | None:
    """Извлекает JSON из ответа LLM даже при наличии markdown-обёртки."""
    if not text:
        return None
    cleaned = text.strip()
    match = re.search(r"\{[\s\S]*\}", cleaned)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except Exception:
        return None


def _build_fallback_plan(
    room_type: str,
    width_m: float,
    length_m: float,
    style: str,
    budget_tier: str,
    light_type: str,
    wishes: str,
    cv_summary: dict | None = None
) -> dict:
    """Формирует структурированный резервный план без обращения к облачному LLM."""
    area = round(width_m * length_m, 1)
    style_info = STYLE_DEFINITIONS.get(style, STYLE_DEFINITIONS["Скандинавский (Scandi)"])
    items_raw = ROOM_FURNITURE_FALLBACK.get("Гостиная" if is_auto_room_type(room_type) else room_type, ROOM_FURNITURE_FALLBACK["Гостиная"])

    tier_key = "mid"
    if "Эконом" in budget_tier:
        tier_key = "eco"
    elif "Премиум" in budget_tier:
        tier_key = "prem"

    furniture_list = [
        {"item": f["item"], "size": f["size"], "price": f[tier_key]}
        for f in items_raw
    ]

    # Учёт индивидуальных пожеланий в тексте и промпте
    wishes_clean = wishes.strip() if wishes else ""
    has_pets = any(w in wishes_clean.lower() for w in ["кот", "кошк", "собак", "питом"])

    materials_text = style_info["materials"]
    if has_pets:
        materials_text += " Обивка мягкой мебели — строго износостойкий флок или велюр категории «антикоготь» (от 80 000 циклов по Мартиндейлу) вместо рогожки."

    room_label = "Помещение (авто-определение)" if is_auto_room_type(room_type) else f"Помещение «{room_type}»"
    diag_text = (
        f"{room_label} габаритами {width_m:.1f} × {length_m:.1f} м (площадь {area} м²). "
    )
    if cv_summary and cv_summary.get("success"):
        diag_text += f"По фото: {cv_summary['light_eval'].lower()}, {cv_summary['stage_eval'].lower()}."
    else:
        diag_text += f"Условия освещённости: {light_type.lower()}."

    zoning_notes = [
        f"Основные проходы шириной не менее 75–85 см для свободного перемещения при габаритах {width_m:.1f}×{length_m:.1f} м.",
        f"Учёт освещения ({light_type}): светлые матовые потолки с коэффициентом отражения >80% и отсутствие громоздких штор у окна."
    ]
    if wishes_clean:
        zoning_notes.append(f"Индивидуальное пожелание учтено: {wishes_clean}.")

    prompt_en, negative_en = build_style_prompt(
        style=style,
        room_type=room_type,
        area=area,
        wishes=wishes_clean,
        mode="full_design",
    )

    return {
        "source": "Локальный архитектурный движок",
        "photo_diagnosis": diag_text,
        "zoning_plan": zoning_notes,
        "colors": style_info["colors"],
        "materials": materials_text,
        "furniture": furniture_list,
        "lighting": [
            "Общий равномерный свет (встраиваемые матовые споты или трек, 3500–4000K).",
            "Функциональный зональный свет над столом / рабочей зоной (подвес или направленное бра, 3000K).",
            "Вечерний уютный сценарий (закарнизная LED-лента и локальные торшеры, 2700K)."
        ],
        "room_shell_en": "",
        "prompt_en": prompt_en,
        "negative_en": negative_en,
    }


def analyze_and_plan_room(
    images: list[Image.Image] | None,
    room_type: str,
    width_m: float,
    length_m: float,
    style: str,
    budget_tier: str,
    light_type: str,
    wishes: str,
    cv_summary: dict | None = None
) -> dict:
    """
    Запускает реальный Vision + LLM анализ комнаты через Gemini API.
    Если квота или сеть недоступны, возвращает детальный локальный план для данного типа комнаты.
    """
    load_dotenv(ENV_PATH, override=True)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    area = round(width_m * length_m, 1)
    style_info = STYLE_DEFINITIONS.get(style, STYLE_DEFINITIONS["Скандинавский (Scandi)"])

    if not api_key:
        return _build_fallback_plan(room_type, width_m, length_m, style, budget_tier, light_type, wishes, cv_summary)

    try:
        from google import genai
        client = genai.Client(api_key=api_key)

        system_prompt = f"""Ты опытный архитектор и дизайнер интерьеров. Проанализируй вводные данные и приложенные фотографии комнаты (если есть) и верни СТРОГО валидный JSON на русском языке (кроме поля prompt_en и negative_en — они на английском для диффузионной нейросети).

Вводные данные:
- Тип помещения: {room_type}
- Габариты: {width_m:.1f} м × {length_m:.1f} м (площадь {area} м²)
- Выбранный стиль: {style}
- Бюджет: {budget_tier}
- Освещение: {light_type}
- Особые пожелания пользователя: {wishes if wishes else 'не указаны'}

Обязательная структура JSON (без лишнего текста до или после JSON):
{{
  "photo_diagnosis": "Подробный разбор того, что реально видно на фото (планировка, окна, перегородки, текущие обои/пол, существующая мебель, питомцы, сильные/слабые стороны) или вводных параметров (3-4 предложения).",
  "zoning_plan": [
    "Конкретная рекомендация 1 по зонированию и эргономике с учётом пожеланий",
    "Конкретная рекомендация 2",
    "Конкретная рекомендация 3"
  ],
  "colors": [
    {{"name": "Название", "hex": "#XXXXXX", "role": "Где применять (60%)"}},
    {{"name": "Название", "hex": "#XXXXXX", "role": "Где применять (30%)"}},
    {{"name": "Название", "hex": "#XXXXXX", "role": "Акцент (10%)"}},
    {{"name": "Название", "hex": "#XXXXXX", "role": "Фурнитура и детали"}}
  ],
  "materials": "Конкретные рекомендации по отделке стен, пола, потолка и текстиля (если на фото есть животные или особая зона вроде лоджии/ванной — обязательно учти антивандальные/влагостойкие материалы).",
  "furniture": [
    {{"item": "Предмет строго для {room_type}", "size": "Д×Ш см", "price": "XX XXX ₽"}},
    {{"item": "Предмет 2", "size": "Д×Ш см", "price": "XX XXX ₽"}},
    {{"item": "Предмет 3", "size": "Д×Ш см", "price": "XX XXX ₽"}},
    {{"item": "Предмет 4", "size": "Д×Ш см", "price": "XX XXX ₽"}},
    {{"item": "Предмет 5", "size": "Д×Ш см", "price": "XX XXX ₽"}}
  ],
  "lighting": [
    "Сценарий 1 (общий свет)",
    "Сценарий 2 (функциональный свет)",
    "Сценарий 3 (вечерний уютный свет)"
  ],
  "room_shell_en": "Concise English description of ONLY the architectural shell (walls, ceiling, window side, door opening) WITHOUT mentioning old furniture, clutter, or old wallpaper, e.g. 'narrow room with large window on right wall and door frame on left'",
  "prompt_en": "Detailed English prompt for Stable Diffusion ControlNet interior design FROM SCRATCH in {style} style for a {room_type}: describe completely renovated finished walls, new flooring, full set of brand new furniture, lighting, curtains and decor fitting this room architecture, 8k photorealistic architectural photography",
  "negative_en": "empty room, bare concrete, unfinished renovation, old furniture, old floral wallpaper, cluttered, distorted window, crooked lines, low quality, cartoon, blurry"
}}"""

        contents = []
        if images:
            for pil_img in images[:3]:
                thumb = pil_img.copy()
                thumb.thumbnail((768, 768))
                contents.append(thumb)
        contents.append(system_prompt)

        candidate_models = ["gemini-3.6-flash", "gemini-3.5-flash", "gemini-3.8-flash", "gemma-4-26b-a4b-it"]
        for model_name in candidate_models:
            try:
                resp = client.models.generate_content(model=model_name, contents=contents)
                parsed = _extract_json_block(resp.text)
                if parsed and "furniture" in parsed and "colors" in parsed and len(parsed["colors"]) >= 4:
                    parsed["source"] = f"AI-архитектор ({model_name} Vision)"
                    if "negative_en" not in parsed:
                        _, default_neg = build_style_prompt(style, room_type, area, wishes, mode="full_design")
                        parsed["negative_en"] = default_neg
                    if "room_shell_en" not in parsed:
                        parsed["room_shell_en"] = ""
                    return parsed
            except Exception:
                continue
    except Exception:
        pass

    return _build_fallback_plan(room_type, width_m, length_m, style, budget_tier, light_type, wishes, cv_summary)


OBJECT_EDIT_RU_EN = [
    (["шкаф", "пенал", "гардероб"], "modern built-in wooden wardrobe cabinet"),
    (["диван", "софа", "тахта"], "modern upholstered sofa with soft cushions"),
    (["кресл", "шезлонг"], "cozy designer lounge armchair"),
    (["стол", "столик", "журнальн"], "minimalist wooden coffee table"),
    (["стул"], "modern ergonomic dining chair"),
    (["кровать"], "modern upholstered double bed with pillows"),
    (["ковер", "ковёр"], "soft textured woven area rug"),
    (["растен", "цвет", "дерев", "пальм"], "lush potted indoor plant in ceramic planter"),
    (["лампа", "торшер", "бра", "люстр", "свет"], "warm modern architectural lighting fixture"),
    (["штор", "тюль", "жалюз"], "minimalist linen curtains"),
    (["зеркал"], "backlit frameless wall mirror"),
    (["холодильник", "бар"], "sleek integrated cabinet concealing mini bar"),
    (["стен", "обои", "штукатур", "краск"], "smooth freshly painted matte plaster wall"),
    (["пол", "паркет", "ламинат", "плитк"], "natural light oak herringbone parquet floor"),
    (["потолок"], "clean matte white ceiling with recessed LED spots"),
    (["лес", "сосн", "парк", "зелен"], "sunny lush green pine forest and clear blue sky outside"),
    (["мор", "пляж", "океан", "озер"], "calm turquoise sea coast and sunny sky outside"),
    (["город", "мегаполис", "небоскреб", "улиц"], "modern city skyline in warm golden hour sunlight"),
    (["вечер", "ноч", "закат", "огн"], "warm sunset sky and glowing evening city lights outside"),
    (["гор", "снег", "альп"], "scenic mountain peaks and clear daylight sky outside"),
    (["сад", "террас"], "blooming sunny garden courtyard view outside"),
]

INTERIOR_EDIT_PRESETS = {
    "— Выберите быстрый шаблон —": "",
    "🪵 Встроенный деревянный шкаф": "встроенный деревянный шкаф-пенал под стиль комнаты",
    "🛋️ Мягкое велюровое кресло (антикоготь)": "уютное мягкое кресло в велюре",
    "🪴 Крупное растение в кашпо": "крупное зелёное растение в керамическом кашпо",
    "🎨 Светлая матовая штукатурка стен": "ровные стены в светлой матовой штукатурке",
    "🪵 Светлый дубовый паркет": "пол из светлого натурального дуба",
    "💡 Тёплый дизайнерский торшер": "стильный напольный торшер с тёплым светом",
}

EXTERIOR_EDIT_PRESETS = {
    "— Выберите шаблон экстерьера —": "",
    "🌲 Солнечный хвойный лес": "солнечный зелёный лес и голубое небо за окном",
    "🌅 Тёплый закат над городом": "закат и панорама современного города за окном",
    "🌊 Морское побережье": "солнечное морское побережье и ясное небо за окном",
    "⛰️ Горный пейзаж": "живописные горы и ясный дневной свет за окном",
    "🌸 Цветущий сад": "зелёный цветущий сад за окном",
}


def build_object_edit_prompt(
    user_text: str,
    style: str,
    is_exterior: bool = False,
    fallback_label: str = "",
) -> tuple[str, str]:
    """Собирает компактный английский prompt_en и negative_en для точечной перегенерации объекта/экстерьера."""
    raw = (user_text or "").strip()
    low = raw.lower()
    matched = []
    for triggers, en_frag in OBJECT_EDIT_RU_EN:
        if any(t in low for t in triggers):
            matched.append(en_frag)

    en_ascii = " ".join(re.findall(r"[a-zA-Z0-9][a-zA-Z0-9\s,\-]*", raw)).strip()
    parts = []
    if matched:
        parts.extend(matched[:3])
    if en_ascii and len(en_ascii) >= 3:
        parts.append(en_ascii[:100])
    if not parts:
        parts.append(
            "scenic sunny landscape view through window"
            if is_exterior
            else f"modern designer {fallback_label or 'interior furniture'}"
        )

    style_def = STYLE_DEFINITIONS.get(style, STYLE_DEFINITIONS["Скандинавский (Scandi)"])
    if is_exterior:
        parts.append("photorealistic outdoor scenery seen through window, natural daylight, 8k")
        neg = "indoor wall, curtains blocking view, blurry, low quality, artifacts, deformed frame"
    else:
        parts.append(style_def["prompt_en"])
        parts.append("photorealistic interior photography, seamless lighting, 8k")
        neg = style_def.get("negative_en", "") + ", seam, floating object, blurry, artifacts"

    return ", ".join(p for p in parts if p), neg


LIGHT_TYPE_PROMPTS = {
    "Много солнечного света": "bright natural sunlight streaming through window, airy shadows, crisp daylight",
    "Тёмное помещение (мало окон)": "bright layered architectural LED lighting, warm sconces, balanced exposure",
    "Умеренное освещение": "soft balanced natural daylight and warm ambient interior lighting",
    "Вечерний тёплый сценарий": "cozy evening warm 3000K indirect LED cove lighting and soft floor lamps",
}


def build_sdxl_dual_prompts(
    prompt_en: str,
    negative_en: str = "",
    light_type: str = "",
    is_layout_render: bool = False,
    is_object_edit: bool = False,
) -> tuple[str, str, str, str]:
    """
    Формирует парные промпты для двух текстовых энкодеров SDXL (CLIP-ViT-L + OpenCLIP-ViT-bigG):
      - `prompt_1`: предметно-стилевое ядро (комната, мебель, материалы).
      - `prompt_2`: фотографическая композиция, натуральный человеческий масштаб, свет и PBR-текстуры.
      - `neg_1`, `neg_2`: анти-CGI / анти-гигантизм / анти-шов фильтры.
    """
    p1 = (prompt_en or "modern photorealistic interior design").strip()
    # Переносим общие фото-теги в OpenCLIP (prompt_2), чтобы предметно-стилевое ядро поместилось в лимит 77 токенов CLIP-1
    p1 = re.sub(r",?\s*photorealistic interior photography,\s*8k\b", "", p1, flags=re.IGNORECASE).strip(" ,")
    light_cue = LIGHT_TYPE_PROMPTS.get(light_type, "soft natural daylight and warm ambient lighting")

    if is_object_edit:
        p2 = (
            f"seamless realistic inpainting match to surrounding room lighting, {light_cue}, "
            "accurate perspective, natural contact shadows, realistic materials, high resolution interior photograph"
        )
        n2 = (
            "visible seam, hard edge, mismatched lighting, pasted sticker, floating object, "
            "giant oversized scale, plastic texture, 3d render, cgi, lowres, blurry"
        )
    elif is_layout_render:
        p2 = (
            f"Architectural Digest interior design photography transformed into a real furnished room, {light_cue}, "
            "true human-scale furniture proportions, standard 2.7m ceiling height, 28mm wide architectural lens, "
            "straight vertical wall lines, authentic wood grain, bouclé and linen fabrics, soft contact shadows, global illumination"
        )
        n2 = (
            "untextured clay model, grey 3d blocks, wireframe, blender viewport, sketchup, cad screenshot, "
            "miniature diorama, dollhouse, plastic toy, giant oversized furniture, ceiling collision, distorted perspective, lowres"
        )
    else:
        p2 = (
            f"editorial architectural interior photography, {light_cue}, "
            "true-to-life furniture scale, straight vertical lines, 28mm full-frame architectural lens, "
            "authentic oak wood, stone, woven textiles, soft realistic contact shadows, filmic dynamic range, crisp textures"
        )
        n2 = (
            "cgi render, plastic furniture, doll house, miniature, oversized giant furniture, "
            "warped walls, bent window frames, extra limbs, watermark, text, blurry, overexposed"
        )

    n1 = (negative_en or "low quality, blurry, distorted geometry, artifacts").strip()
    return p1, p2, n1, n2
