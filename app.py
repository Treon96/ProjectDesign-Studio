"""
AI Interior Designer 4.0 (Локальный RTX 2080 Image-to-Image + Gemini Vision)
Полноценный дизайн-ассистент: реальный Vision-анализ фотографий, локальный редизайн комнаты
с сохранением геометрии (ControlNet Depth + Canny), масштабный 2D-чертёж и PDF-буклет.
"""
import os
import io
import glob
import json
import time
import random
from PIL import Image
import streamlit as st
from dotenv import load_dotenv

ENV_PATH = os.path.join(os.path.dirname(__file__), ".env")
load_dotenv(ENV_PATH, override=True)
os.environ["HF_HOME"] = os.getenv("HF_HOME", r"D:\AI_Models\huggingface")

from modules.photo_analyzer import analyze_room_photo
from modules.ai_architect import analyze_and_plan_room, STYLE_DEFINITIONS, build_style_prompt
from modules.floorplan_generator import generate_floorplan_image, generate_variant_floorplan
from modules.pdf_generator import generate_project_pdf
from modules.render_inspector import inspect_variant_renders
from modules.room_3d_viewer import render_room_3d_component
from modules.video_processor import extract_keyframes_from_video, build_shooting_guide_svg
from modules.local_render_engine import (
    get_gpu_status,
    redesign_room_local,
    design_room_from_photo,
    generate_design_variants,
    generate_interior_txt2img_local,
    _load_pipelines,
    generate_free_render,
    build_object_mask,
    regenerate_object_in_view,
)

st.set_page_config(
    page_title="AI Interior Designer 4.0 | Дизайн по фото",
    page_icon="🛋️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .color-box {
        display: inline-block;
        width: 100%;
        height: 58px;
        border-radius: 8px;
        margin-bottom: 4px;
        border: 1px solid rgba(0,0,0,0.08);
        box-shadow: 0 2px 4px rgba(0,0,0,0.08);
    }
    .color-label { font-size: 0.85rem; font-weight: 600; text-align: center; margin-top: 2px; }
    .color-sub { font-size: 0.75rem; color: #555; text-align: center; }
    .status-pill {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 6px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Загрузка локальных моделей (epiCRealism + ControlNet Depth & Canny) в видеопамять...")
def cached_load_local_models():
    return _load_pipelines()


def find_workspace_photos() -> list[str]:
    """Находит загруженные пользователем фотографии комнаты в папке проекта."""
    base_dir = os.path.dirname(__file__)
    exts = ("*.jpg", "*.jpeg", "*.png", "*.webp")
    found = []
    for ext in exts:
        found.extend(glob.glob(os.path.join(base_dir, ext)))
    return sorted([os.path.basename(p) for p in found])


def find_workspace_videos() -> list[str]:
    """Находит видеофайлы обзора комнаты в папке проекта."""
    base_dir = os.path.dirname(__file__)
    exts = ("*.mp4", "*.mov", "*.avi", "*.webm", "*.mkv")
    found = []
    for ext in exts:
        found.extend(glob.glob(os.path.join(base_dir, ext)))
    return sorted([os.path.basename(p) for p in found])


_SAVED_SEEDS_FILE = os.path.join(os.path.dirname(__file__), "saved_seeds.json")


def load_saved_seeds(path: str = _SAVED_SEEDS_FILE) -> list[dict]:
    """Загружает список сохранённых Seed из локального JSON-файла."""
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_seed_entry(seed_val: int, note: str = "", path: str = _SAVED_SEEDS_FILE) -> list[dict]:
    """Сохраняет Seed с подписью на диск (без дублей)."""
    seeds = [s for s in load_saved_seeds(path) if int(s.get("seed", -1)) != int(seed_val)]
    seeds.insert(0, {"seed": int(seed_val), "note": (note or "").strip() or f"Seed #{int(seed_val)}"})
    with open(path, "w", encoding="utf-8") as f:
        json.dump(seeds[:30], f, ensure_ascii=False, indent=2)
    return seeds[:30]


def delete_seed_entry(seed_val: int, path: str = _SAVED_SEEDS_FILE) -> list[dict]:
    """Удаляет Seed из сохранённых."""
    seeds = [s for s in load_saved_seeds(path) if int(s.get("seed", -1)) != int(seed_val)]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(seeds, f, ensure_ascii=False, indent=2)
    return seeds


def _sync_seed_widgets(val: int):
    val_int = int(val)
    st.session_state["seed"] = val_int
    st.session_state["sidebar_seed_input"] = val_int
    st.session_state["tab_seed_input"] = val_int


def _on_sidebar_seed_change():
    _sync_seed_widgets(st.session_state.get("sidebar_seed_input", st.session_state["seed"]))


def _on_tab_seed_change():
    _sync_seed_widgets(st.session_state.get("tab_seed_input", st.session_state["seed"]))


def _randomize_seed_cb():
    """Генерирует новый случайный Seed без запуска рендера."""
    _sync_seed_widgets(random.randint(100, 999999))


def _apply_seed_cb(seed_val: int):
    _sync_seed_widgets(int(seed_val))


def _render_shooting_guide_content():
    """Выводит наглядную схему и памятку съёмки фото и видео."""
    st.html(build_shooting_guide_svg())
    st.markdown(
        """
**🎥 Как эффективно снять видео-обзор (рекомендуется для лучшего 3D):**
- **Длительность:** **10–15 сек** для полного круга 360° (или **6–8 сек** для одной стороны). Видео длиннее 25 сек не улучшает сшивку, но дольше обрабатывается.
- **Траектория:** встаньте ближе к центру, держите телефон двумя руками на высоте **~1.4–1.5 м** в **альбомном (горизонтальном)** положении и плавно повернитесь по часовой стрелке без рывков и ходьбы.
- **Объектив:** включите широкий угол **`0.5x / 0.6x`** (захватывает пол и потолок целиком) или `1x`; **не меняйте зум** во время записи.
- **Свет и фокус:** включите ровный свет; перед поворотом зажмите экран на стене средней яркости (`AE/AF Lock`), чтобы яркость не скакала у окна.
- **Дистанция:** не подносите камеру ближе **0.8–1 м** к дверным косякам, шторам и стульям.

**📷 Если удобнее снимать серию фото:**
- **Идеал — 4–6 фото по кругу** (шаг **60–90°**, нахлёст краёв соседних фото **20–30%**), один зум, одна высота, ровный свет. Либо загрузите готовую **«Панораму»** со смартфона.
        """
    )


def pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def _run_and_store_inspection(
    rk: str,
    entry: dict,
    style_name: str,
    data: dict,
    source_images: list[Image.Image] | None,
) -> dict:
    """Аудирует сгенерированные ракурсы (объекты, экстерьер, смета, 2D/3D layout) и сохраняет в сессию."""
    views = entry.get("views") or [{"view_idx": 0, "image": entry["image"]}]
    inspection = inspect_variant_renders(
        views=views,
        style=style_name,
        room_type=data["room"],
        budget_tier=data["budget"],
        width_m=data["width_m"],
        length_m=data["length_m"],
        window_wall=data["window_wall"],
        door_wall=data["door_wall"],
        source_images=source_images or None,
    )
    st.session_state["inspection_results"][rk] = inspection
    return inspection


_OBJECT_EDIT_RU_EN = [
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

_INTERIOR_EDIT_PRESETS = {
    "— Выберите быстрый шаблон —": "",
    "🪵 Встроенный деревянный шкаф": "встроенный деревянный шкаф-пенал под стиль комнаты",
    "🛋️ Мягкое велюровое кресло (антикоготь)": "уютное мягкое кресло в велюре",
    "🪴 Крупное растение в кашпо": "крупное зелёное растение в керамическом кашпо",
    "🎨 Светлая матовая штукатурка стен": "ровные стены в светлой матовой штукатурке",
    "🪵 Светлый дубовый паркет": "пол из светлого натурального дуба",
    "💡 Тёплый дизайнерский торшер": "стильный напольный торшер с тёплым светом",
}

_EXTERIOR_EDIT_PRESETS = {
    "— Выберите шаблон экстерьера —": "",
    "🌲 Солнечный хвойный лес": "солнечный зелёный лес и голубое небо за окном",
    "🌅 Тёплый закат над городом": "закат и панорама современного города за окном",
    "🌊 Морское побережье": "солнечное морское побережье и ясное небо за окном",
    "⛰️ Горный пейзаж": "живописные горы и ясный дневной свет за окном",
    "🌸 Цветущий сад": "зелёный цветущий сад за окном",
}


def _build_object_edit_prompt(
    user_text: str,
    style: str,
    is_exterior: bool = False,
    fallback_label: str = "",
) -> tuple[str, str]:
    """Собирает компактный английский prompt_en и negative_en для перегенерации выбранного объекта/экстерьера."""
    import re
    raw = (user_text or "").strip()
    low = raw.lower()
    matched = []
    for triggers, en_frag in _OBJECT_EDIT_RU_EN:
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


def _make_mask_preview(image: Image.Image, mask: Image.Image) -> Image.Image:
    """Накладывает бирюзовый оверлей и чёткий контур вокруг области перегенерации."""
    import cv2
    import numpy as np

    base = image.convert("RGBA")
    m = mask.convert("L").resize(base.size, Image.Resampling.BILINEAR)
    overlay = Image.new("RGBA", base.size, (14, 165, 233, 115))
    empty = Image.new("RGBA", base.size, (0, 0, 0, 0))
    tinted = Image.composite(overlay, empty, m)
    rgb = np.array(Image.alpha_composite(base, tinted).convert("RGB"))

    m_bin = (np.array(m) > 96).astype(np.uint8) * 255
    contours, _ = cv2.findContours(m_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(rgb, contours, -1, (34, 211, 238), 3)
    return Image.fromarray(rgb)


# ----------------- ИНИЦИАЛИЗАЦИЯ СОСТОЯНИЯ -----------------
for key, default in [
    ("seed", 42),
    ("plan_data", None),
    ("project_data", None),
    ("render_results", {}),
    ("variant_results", {}),
    ("inspection_results", {}),
    ("selected_3d_object", None),
    ("render_history", {}),
    ("active_3d_view_idx", 0),
    ("video_cache", {}),
    ("last_object_diff", {}),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ----------------- БОКОВАЯ ПАНЕЛЬ -----------------

with st.sidebar:
    # Автозапуск (добавлен ранее) - убираем дублирующий вариант, оставляем только здесь
    auto_run = st.checkbox("Запуск без подтверждения", value=False, key="auto_run_cb", help="Если включено, после задания параметров будет сразу запущена генерация без нажатия кнопки.")
    st.session_state["auto_run"] = auto_run
    if os.getenv("AGY_AUTO_RUN") == "1":
        st.session_state["auto_run"] = True

    gpu_info = get_gpu_status()
    if gpu_info["cuda"]:
        st.markdown(
            f'<div class="status-pill" style="background:#DCFCE7; color:#166534;">'
            f'🟢 {gpu_info["name"]} ({gpu_info["free_gb"]} / {gpu_info["total_gb"]} ГБ VRAM)'
            f'</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="status-pill" style="background:#FEF3C7; color:#92400E;">'
            f'🟡 GPU не активен ({gpu_info["name"]})'
            f'</div>',
            unsafe_allow_html=True
        )

    has_gemini_key = bool(os.getenv("GEMINI_API_KEY", "").strip())
    if has_gemini_key:
        st.markdown(
            '<div class="status-pill" style="background:#E0F2FE; color:#0369A1;">'
            '🔵 Gemini Vision (анализ фото) подключён'
            '</div>',
            unsafe_allow_html=True
        )

    st.markdown("---")
    st.subheader("📸 Фото или видео комнаты")
    workspace_photos = find_workspace_photos()
    workspace_videos = find_workspace_videos()

    source_options = [
        "1 фото (один ракурс)",
        "Несколько фото (выборочно)",
        "🎥 Видео-обзор комнаты",
        "Без фото (генерация с нуля)",
    ]
    default_src_idx = 1 if len(workspace_photos) > 1 else (0 if workspace_photos else 1)
    photo_source = st.radio(
        "Режим входных данных:",
        source_options,
        index=default_src_idx,
        key="input_mode_radio",
    )

    candidate_views: list[tuple[str, Image.Image, float]] = []

    if photo_source == "1 фото (один ракурс)":
        sub_src = st.radio(
            "Откуда взять фото:",
            (["Из папки проекта"] if workspace_photos else []) + ["Загрузить файл"],
            index=0,
            horizontal=True,
            key="single_photo_src_radio",
        )
        if sub_src == "Из папки проекта" and workspace_photos:
            chosen_name = st.selectbox("Выберите 1 фото:", workspace_photos, key="single_ws_photo")
            try:
                img = Image.open(os.path.join(os.path.dirname(__file__), chosen_name)).convert("RGB")
                candidate_views.append((chosen_name, img, 0.0))
            except Exception as e:
                st.error(f"Не удалось открыть {chosen_name}: {e}")
        else:
            uf = st.file_uploader("Загрузите 1 фото комнаты:", type=["jpg", "jpeg", "png", "webp"], key="single_file_up")
            if uf is not None:
                uf.seek(0)
                candidate_views.append((uf.name, Image.open(uf).convert("RGB"), 0.0))

    elif photo_source == "Несколько фото (выборочно)":
        sub_src = st.radio(
            "Откуда взять серию фото:",
            (["Из папки проекта"] if workspace_photos else []) + ["Загрузить файлы (любое кол-во)"],
            index=0,
            horizontal=True,
            key="multi_photo_src_radio",
        )
        if sub_src == "Из папки проекта" and workspace_photos:
            for idx, fname in enumerate(workspace_photos):
                try:
                    img = Image.open(os.path.join(os.path.dirname(__file__), fname)).convert("RGB")
                    ang = round(idx * (360.0 / max(1, len(workspace_photos))), 1)
                    candidate_views.append((fname, img, ang))
                except Exception as e:
                    st.error(f"Не удалось открыть {fname}: {e}")
        else:
            uploaded_files = st.file_uploader(
                "Загрузите любое количество фото (в идеале 4–6 по кругу):",
                type=["jpg", "jpeg", "png", "webp"],
                accept_multiple_files=True,
                key="multi_files_up",
            )
            if uploaded_files:
                for idx, uf in enumerate(uploaded_files):
                    uf.seek(0)
                    ang = round(idx * (360.0 / max(1, len(uploaded_files))), 1)
                    candidate_views.append((uf.name, Image.open(uf).convert("RGB"), ang))

    elif photo_source == "🎥 Видео-обзор комнаты":
        target_kf = st.slider(
            "Сколько ключевых ракурсов извлечь:",
            min_value=4,
            max_value=12,
            value=6,
            step=1,
            key="video_kf_slider",
            help="4–8 кадров оптимально для кругового видео 10–15 сек."
        )
        vid_sub = st.radio(
            "Источник видео:",
            (["Из папки проекта"] if workspace_videos else []) + ["Загрузить видео (MP4/MOV/AVI)"],
            index=0,
            horizontal=True,
            key="video_src_radio",
        )
        vid_obj = None
        vid_cache_key = None
        if vid_sub == "Из папки проекта" and workspace_videos:
            v_name = st.selectbox("Выберите видео:", workspace_videos, key="ws_video_select")
            v_path = os.path.join(os.path.dirname(__file__), v_name)
            vid_obj = v_path
            vid_cache_key = (v_name, os.path.getsize(v_path) if os.path.exists(v_path) else 0, target_kf)
        else:
            up_vid = st.file_uploader(
                "Загрузите видео-обзор комнаты (10–15 сек):",
                type=["mp4", "mov", "avi", "webm", "mkv"],
                key="video_file_up",
            )
            if up_vid is not None:
                vid_obj = up_vid
                vid_cache_key = (up_vid.name, getattr(up_vid, "size", 0), target_kf)

        if vid_obj is not None and vid_cache_key is not None:
            if vid_cache_key not in st.session_state["video_cache"]:
                with st.spinner("🎞️ Извлекаю самые резкие ракурсы из видео..."):
                    st.session_state["video_cache"][vid_cache_key] = extract_keyframes_from_video(
                        vid_obj, target_frames=target_kf
                    )
            v_res = st.session_state["video_cache"][vid_cache_key]
            if v_res.get("success"):
                st.caption(f"⏱️ Видео {v_res['duration_sec']} сек • извлечено {len(v_res['frames'])} чётких кадров")
                for idx, (kf_img, kf_ang) in enumerate(zip(v_res["frames"], v_res["frame_angles"])):
                    candidate_views.append((f"Кадр {idx + 1} (~{int(kf_ang)}°)", kf_img, float(kf_ang)))
            else:
                st.error(f"Ошибка чтения видео: {v_res.get('error', 'неизвестно')}")

    # Выборочная фильтрация ракурсов чекбоксами
    active_pil_images: list[Image.Image] = []
    active_frame_angles: list[float] = []
    selected_view_names: list[str] = []

    if len(candidate_views) == 1:
        active_pil_images = [candidate_views[0][1]]
        active_frame_angles = [candidate_views[0][2]]
        selected_view_names = [candidate_views[0][0]]
    elif len(candidate_views) > 1:
        st.caption(f"Выберите ракурсы для генерации и 3D (доступно: {len(candidate_views)}):")
        for idx, (v_name, v_img, v_ang) in enumerate(candidate_views):
            c_chk, c_th = st.columns([2.4, 1.0])
            with c_chk:
                use_view = st.checkbox(
                    f"#{idx + 1}: {v_name}",
                    value=True,
                    key=f"use_view_{photo_source}_{idx}_{v_name}",
                )
            with c_th:
                st.image(v_img, width=58)
            if use_view:
                active_pil_images.append(v_img)
                active_frame_angles.append(v_ang)
                selected_view_names.append(v_name)

    selected_photo_label = (
        selected_view_names[0]
        if selected_view_names
        else ("Без фото" if photo_source == "Без фото (генерация с нуля)" else "Не выбрано")
    )

    if active_pil_images:
        st.image(
            active_pil_images[0],
            caption=f"Выбрано ракурсов: {len(active_pil_images)} (основной: {selected_photo_label})",
            width="stretch",
        )
    elif candidate_views:
        st.warning("Отметьте хотя бы один ракурс галочкой выше.")

    with st.expander("📸 Памятка: как снять фото или видео для 3D", expanded=False):
        _render_shooting_guide_content()

    st.markdown("---")
    st.subheader("🏠 Характеристики помещения")
    room_types = [
        "Лоджия / Балкон / Веранда",
        "Гостиная",
        "Спальня",
        "Кухня-гостиная (европланировка)",
        "Кабинет / Домашний офис",
        "Детская комната",
        "Прихожая / Коридор",
        "Ванная комната",
    ]
    room_type = st.selectbox("Тип помещения:", room_types)

    dim_c1, dim_c2 = st.columns(2)
    with dim_c1:
        width_m = st.number_input("Ширина (м):", min_value=1.2, max_value=15.0, value=2.4, step=0.2)
    with dim_c2:
        length_m = st.number_input("Длина (м):", min_value=1.2, max_value=15.0, value=4.5, step=0.2)
    area = round(width_m * length_m, 1)
    st.caption(f"Расчётная площадь: **{area} м²**")

    wall_c1, wall_c2 = st.columns(2)
    with wall_c1:
        window_wall = st.selectbox("Окно на стене:", ["Сверху", "Справа", "Слева", "Снизу"], index=1)
    with wall_c2:
        door_wall = st.selectbox("Дверь на стене:", ["Снизу", "Слева", "Справа", "Сверху"], index=1)

    style_choice = st.selectbox("Стиль интерьера:", list(STYLE_DEFINITIONS.keys()))
    budget_tier = st.radio(
        "Ценовой сегмент:",
        [
            "Эконом (ИКЕА, Hoff, Леруа)",
            "Комфорт (Dantone, Divan.ru, на заказ)",
            "Премиум (Индивидуальный столярный проект)",
        ],
        index=1
    )
    light_type = st.select_slider(
        "Естественное освещение:",
        options=["Северная сторона (мало света)", "Умеренное освещение", "Южная сторона (яркое солнце)"],
        value="Умеренное освещение"
    )

    special_wishes = st.text_area(
        "💡 Особые пожелания:",
        placeholder="Например: зона отдыха у окна, место для двух котиков (ткань антикоготь), спрятать мини-холодильник в шкаф, убрать старые обои."
    )

    design_mode = st.radio(
        "Режим AI-генерации по фото:",
        [
            "✨ Дизайн с нуля (ремонт и новая мебель)",
            "🎨 Бережный редизайн (сохранить расстановку)",
        ],
        index=0,
        key="design_mode_radio",
        help=(
            "«Дизайн с нуля» берёт с фото только стены, потолок и окно, игнорируя старую мебель или отсутствие ремонта, "
            "и полностью дорисовывает новую обстановку. «Бережный редизайн» обновляет отделку поверх текущей расстановки."
        ),
    )

    with st.expander("🎛️ Настройки локальной нейросети (RTX 2080)"):
        if "с нуля" in design_mode:
            geometry_flex = st.slider(
                "Привязка к архитектуре коробки:",
                min_value=0.30,
                max_value=0.75,
                value=0.50,
                step=0.05,
                key="geometry_flex_slider",
                help="Насколько строго удерживать форму стен и окна. 0.45–0.55 оптимально для появления новой мебели."
            )
            guidance_end = st.slider(
                "Момент свободы для новой мебели:",
                min_value=0.30,
                max_value=0.70,
                value=0.45,
                step=0.05,
                key="guidance_end_slider",
                help="Доля шагов, на которой работает карта глубины (меньше = больше новой мебели и декора поверх пустых стен)."
            )
            strength = 0.84
            geometry_scale = 0.75
        else:
            strength = st.slider(
                "Сила переделки (Strength):",
                min_value=0.55,
                max_value=0.95,
                value=0.84,
                step=0.02,
                key="strength_slider",
                help="0.75–0.88 оптимально: полностью заменяет обои, пол и мебель, сохраняя свет и объём."
            )
            geometry_scale = st.slider(
                "Жёсткость геометрии (ControlNet):",
                min_value=0.35,
                max_value=1.00,
                value=0.75,
                step=0.05,
                key="geometry_scale_slider",
                help="Насколько строго сохранять линии окон, перегородки, потолка и расстановки."
            )
            geometry_flex = 0.50
            guidance_end = 0.45
        num_steps = st.slider("Качество (шаги деноизинга):", min_value=18, max_value=36, value=26, step=2, key="num_steps_slider")

    with st.expander("🎲 Seed (ручной ввод и сохранённые)", expanded=False):
        sc1, sc2 = st.columns([1.4, 1.0])
        with sc1:
            st.number_input(
                "Текущий Seed:",
                min_value=1,
                max_value=99999999,
                value=int(st.session_state["seed"]),
                step=1,
                key="sidebar_seed_input",
                on_change=_on_sidebar_seed_change,
            )
        with sc2:
            st.write("")
            st.button("🎲 Случайный", on_click=_randomize_seed_cb, width="stretch", key="sb_rand_seed_btn")

        seed_note = st.text_input("Заметка для сохранения:", placeholder="напр. Джапанди удачный свет", key="sb_seed_note")
        if st.button("💾 Сохранить текущий Seed", width="stretch", key="sb_save_seed_btn"):
            save_seed_entry(st.session_state["seed"], seed_note)
            st.success(f"Seed {st.session_state['seed']} сохранён!")

        saved_list = load_saved_seeds()
        if saved_list:
            labels_map = {f"{s['seed']} — {s.get('note', '')}": int(s["seed"]) for s in saved_list}
            picked_saved = st.selectbox("Сохранённые Seed:", list(labels_map.keys()), key="sb_saved_seed_select")
            b_ap, b_dl = st.columns(2)
            with b_ap:
                st.button(
                    "✅ Применить",
                    on_click=_apply_seed_cb,
                    args=(labels_map[picked_saved],),
                    width="stretch",
                    key="sb_apply_seed_btn",
                )
            with b_dl:
                if st.button("🗑️ Удалить", width="stretch", key="sb_del_seed_btn"):
                    delete_seed_entry(labels_map[picked_saved])
                    st.rerun()

    # Кнопка построения плана
    if st.session_state.get("auto_run"):
        build_plan_btn = True
    else:
        build_plan_btn = st.button("✨ Спроектировать и подготовить рендер", type="primary", width="stretch")


# ----------------- ЛОГИКА ФОРМИРОВАНИЯ ПРОЕКТА -----------------
if build_plan_btn:
    with st.spinner("🧠 ИИ-архитектор анализирует фотографии, геометрию и составляет смету..."):
        cv_summary = analyze_room_photo(
            os.path.join(os.path.dirname(__file__), selected_photo_label)
            if (selected_photo_label in workspace_photos and active_pil_images)
            else None
        )
        if not cv_summary.get("success") and active_pil_images:
            buf_tmp = io.BytesIO()
            active_pil_images[0].save(buf_tmp, format="JPEG")
            cv_summary = analyze_room_photo(buf_tmp)

        plan_data = analyze_and_plan_room(
            images=active_pil_images if active_pil_images else None,
            room_type=room_type,
            width_m=width_m,
            length_m=length_m,
            style=style_choice,
            budget_tier=budget_tier,
            light_type=light_type,
            wishes=special_wishes,
            cv_summary=cv_summary,
        )
        st.session_state["project_data"] = {
            "room": room_type,
            "width_m": width_m,
            "length_m": length_m,
            "area": area,
            "window_wall": window_wall,
            "door_wall": door_wall,
            "style": style_choice,
            "budget": budget_tier,
            "light": light_type,
            "wishes": special_wishes,
            "photo_label": selected_photo_label,
            "design_mode": design_mode,
            "frame_angles": active_frame_angles,
            "views_count": len(active_pil_images),
        }
        st.session_state["plan_data"] = plan_data
        st.session_state["cv_summary"] = cv_summary


# ----------------- ОСНОВНАЯ ОБЛАСТЬ -----------------
st.title("🛋️ AI Дизайнер и Архитектор интерьеров 4.0")

if st.session_state["project_data"] is None:
    st.info(
        "👈 Слева выберите **1 фото**, **серию фото** или **видео-обзор комнаты**, отметьте нужные ракурсы "
        "и нажмите **«✨ Спроектировать и подготовить рендер»**."
    )
    with st.expander("📸 Как правильно снять комнату (фото или видео) для чёткого 3D", expanded=True):
        _render_shooting_guide_content()
    if active_pil_images:
        st.markdown(f"**Выбранные ракурсы ({len(active_pil_images)} шт.):**")
        cols_preview = st.columns(min(4, len(active_pil_images)))
        for idx, p_img in enumerate(active_pil_images):
            with cols_preview[idx % min(4, len(active_pil_images))]:
                lbl = selected_view_names[idx] if idx < len(selected_view_names) else f"Ракурс #{idx + 1}"
                st.image(p_img, caption=f"#{idx + 1}: {lbl}", width="stretch")
else:
    data = st.session_state["project_data"]
    plan = st.session_state["plan_data"]
    cv_summary = st.session_state.get("cv_summary", {})

    render_key = f"{data['photo_label']}_{data['room']}_{data['style']}_{st.session_state['seed']}"
    current_render_entry = st.session_state["render_results"].get(render_key)
    after_pil = current_render_entry["image"] if current_render_entry else None
    before_pil = active_pil_images[0] if active_pil_images else None

    active_inspection = st.session_state["inspection_results"].get(render_key)
    if current_render_entry is not None and active_inspection is None:
        active_inspection = _run_and_store_inspection(
            render_key,
            current_render_entry,
            data["style"],
            data,
            active_pil_images,
        )

    # Готовим 2D-чертёж сразу, чтобы встроить его и во вкладку, и в PDF
    if active_inspection and active_inspection.get("layout_spec"):
        floorplan_bytes = generate_variant_floorplan(active_inspection["layout_spec"])
    else:
        floorplan_bytes = generate_floorplan_image(
            room_type=data["room"],
            width_m=data["width_m"],
            length_m=data["length_m"],
            window_wall=data["window_wall"],
            door_wall=data["door_wall"],
        )

    top_c1, top_c2 = st.columns([3, 1])
    with top_c1:
        st.success(
            f"✅ Проект: **{data['room']} ({data['width_m']}×{data['length_m']} м, {data['area']} м²)** | "
            f"Стиль: **{data['style']}** | Источник: **{plan.get('source', 'AI Architect')}**"
        )
    with top_c2:
        try:
            pdf_bytes = generate_project_pdf(
                project_data=data,
                plan_data=plan,
                floorplan_png=floorplan_bytes,
                before_img=before_pil,
                after_img=after_pil,
                after_views=current_render_entry.get("views") if current_render_entry else None,
                estimate_rows=active_inspection.get("estimate_rows") if active_inspection else None,
            )
            st.download_button(
                label="📥 Скачать проект (PDF)",
                data=pdf_bytes,
                file_name=f"Design_Project_{data['room'].split('/')[0].strip()}_{data['area']}sqm.pdf",
                mime="application/pdf",
                width="stretch"
            )
        except Exception as e:
            st.error(f"Ошибка сборки PDF: {e}")

    tab_render, tab_3d, tab_analysis, tab_plan, tab_spec, tab_prompt = st.tabs([
        "🎨 AI-Редизайн по фото (RTX 2080)",
        "🌐 3D-Рендер и редактор объектов",
        "🔍 ИИ-анализ и зонирование",
        "📐 2D-Чертёж (1:50)",
        "🛋️ Палитра, материалы и смета",
        "📋 Промпты и ручной режим",
    ])

    # 1. ЛОКАЛЬНАЯ ГЕНЕРАЦИЯ ДИЗАЙН-ПРОЕКТА (С НУЛЯ ИЛИ РЕНДЕР В СТИЛЯХ)
    with tab_render:
        is_full_design = "с нуля" in data.get("design_mode", design_mode)
        st.subheader(
            "✨ Дизайн-проекты с нуля по геометрии комнаты (ремонт + новая мебель)"
            if is_full_design
            else "🎨 Бережный локальный редизайн текущей обстановки (RTX 2080)"
        )

        all_styles = list(STYLE_DEFINITIONS.keys())
        default_multi = [data["style"]] + [s for s in all_styles if s != data["style"]][:2]
        selected_styles = st.multiselect(
            "Стили для подборки нескольких вариантов дизайна:",
            options=all_styles,
            default=default_multi,
            key="multi_styles_select",
            help="Выберите 2–5 стилей, чтобы нейросеть предложила разные концепции ремонта и мебели для вашей комнаты."
        )

        missing_required_photos = (photo_source != "Без фото (генерация с нуля)") and (len(active_pil_images) == 0)
        ctrl_c1, ctrl_c2, ctrl_c3, ctrl_c4 = st.columns([2.0, 2.0, 1.1, 1.1])
        with ctrl_c1:
            run_variants_btn = st.button(
                f"🎨 Предложить {len(selected_styles)} стиля ({max(1, len(active_pil_images))} ракурс.)",
                type="primary" if is_full_design else "secondary",
                disabled=(len(selected_styles) == 0 or missing_required_photos),
                width="stretch",
                key="run_variants_btn"
            )
        with ctrl_c2:
            single_lbl = (
                f"⚡ Выбранный стиль ({len(active_pil_images)} ракурс.)"
                if active_pil_images
                else "⚡ Сгенерировать без фото"
            )
            run_local_btn = st.button(
                single_lbl,
                type="secondary" if is_full_design else "primary",
                disabled=missing_required_photos,
                width="stretch",
                key="run_single_btn"
            )
        with ctrl_c3:
            st.number_input(
                "Seed:",
                min_value=1,
                max_value=99999999,
                value=int(st.session_state["seed"]),
                step=1,
                key="tab_seed_input",
                on_change=_on_tab_seed_change,
                label_visibility="collapsed",
            )
        with ctrl_c4:
            st.button(
                "🎲 Новый Seed",
                on_click=_randomize_seed_cb,
                width="stretch",
                key="reroll_seed_btn",
                help="Генерирует случайный Seed без запуска рендера. Сохранить и выбрать избранные можно в блоке Seed в боковой панели.",
            )

        # Промпт можно подправить прямо перед одиночной генерацией
        edited_prompt = st.text_area(
            "Промпт для выбранного стиля (автоматически составлен под вашу комнату и мебель):",
            value=plan.get("prompt_en", ""),
            height=72,
            key=f"edited_prompt_area_{data['style']}"
        )

        variant_key = f"{data['photo_label']}_{data['room']}_{len(active_pil_images)}_{st.session_state['seed']}"

        if run_variants_btn and selected_styles:
            try:
                cached_load_local_models()
                progress_bar = st.progress(0, text="Подготовка архитектуры комнаты (Depth)...")

                def _on_progress(idx: int, total: int, label: str):
                    pct = int(idx / max(total, 1) * 100)
                    if idx < total:
                        progress_bar.progress(pct, text=f"✨ Создаю дизайн-вариант {idx + 1}/{total}: {label}...")
                    else:
                        progress_bar.progress(100, text="Готово!")

                variants = generate_design_variants(
                    source_image=active_pil_images if active_pil_images else None,
                    styles=selected_styles,
                    room_type=data["room"],
                    area=data["area"],
                    wishes=data.get("wishes", ""),
                    room_shell_en=plan.get("room_shell_en", ""),
                    seed=st.session_state["seed"],
                    geometry_flex=geometry_flex,
                    guidance_end=guidance_end,
                    steps=num_steps,
                    progress_cb=_on_progress,
                    mode="full_design" if is_full_design else "redesign",
                    strength=strength,
                    geometry_scale=geometry_scale,
                )

                # Привязываем оценочные углы съёмки к ракурсам для 3D-сшивки
                for v_var in variants:
                    for v_i, v_item in enumerate(v_var.get("views", [])):
                        if v_i < len(active_frame_angles):
                            v_item["angle_deg"] = active_frame_angles[v_i]

                st.session_state["variant_results"][variant_key] = variants

                # Если есть результаты, делаем первый активным для PDF и инспектируем его
                if variants and render_key not in st.session_state["render_results"]:
                    first_v = variants[0]
                    if data["style"] not in selected_styles:
                        st.session_state["project_data"]["style"] = first_v["style"]
                    first_rk = f"{data['photo_label']}_{data['room']}_{first_v['style']}_{st.session_state['seed']}"
                    st.session_state["render_results"][first_rk] = {
                        "image": first_v["image"],
                        "depth": first_v["depth"],
                        "canny": first_v.get("canny"),
                        "arch_lines": first_v.get("arch_lines"),
                        "views": first_v.get("views", []),
                        "elapsed": first_v["elapsed"],
                        "mode": "full_design" if is_full_design else "redesign",
                    }
                    _run_and_store_inspection(
                        first_rk,
                        st.session_state["render_results"][first_rk],
                        first_v["style"],
                        st.session_state["project_data"],
                        active_pil_images,
                    )
                st.rerun()
            except Exception as e:
                st.error(f"Ошибка генерации вариантов: {e}")

        if run_local_btn:
            t0 = time.time()
            try:
                cached_load_local_models()
                rendered_views = []
                if active_pil_images:
                    pbar_s = st.progress(0, text="Подготовка рендера выбранных ракурсов...")
                    total_v = len(active_pil_images)
                    for v_idx, src_v in enumerate(active_pil_images):
                        pbar_s.progress(int(v_idx / total_v * 100), text=f"⚡ Рендер ракурса {v_idx + 1}/{total_v}...")
                        v_seed = int(st.session_state["seed"]) + v_idx * 3
                        t_v = time.time()
                        if is_full_design:
                            v_img, v_depth, v_lines = design_room_from_photo(
                                source_image=src_v,
                                prompt_en=edited_prompt,
                                negative_en=plan.get("negative_en", ""),
                                seed=v_seed,
                                geometry_flex=geometry_flex,
                                guidance_end=guidance_end,
                                steps=num_steps,
                            )
                            v_canny = None
                        else:
                            v_img, v_depth, v_canny = redesign_room_local(
                                source_image=src_v,
                                prompt_en=edited_prompt,
                                negative_en=plan.get("negative_en", ""),
                                seed=v_seed,
                                strength=strength,
                                geometry_scale=geometry_scale,
                                steps=num_steps,
                            )
                            v_lines = None

                        ang_deg = active_frame_angles[v_idx] if v_idx < len(active_frame_angles) else round(v_idx * (360.0 / total_v), 1)
                        rendered_views.append({
                            "view_idx": v_idx,
                            "angle_deg": ang_deg,
                            "before": src_v,
                            "image": v_img,
                            "depth": v_depth,
                            "arch_lines": v_lines,
                            "canny": v_canny,
                            "seed": v_seed,
                            "elapsed": round(time.time() - t_v, 1),
                        })
                    pbar_s.progress(100, text="Готово!")
                    out_img = rendered_views[0]["image"]
                    depth_map = rendered_views[0]["depth"]
                    canny_map = rendered_views[0]["canny"]
                    arch_lines = rendered_views[0]["arch_lines"]
                else:
                    with st.spinner("⚡ Нейросеть epiCRealism создаёт интерьер на RTX 2080..."):
                        out_img = generate_interior_txt2img_local(
                            prompt_en=edited_prompt,
                            negative_en=plan.get("negative_en", ""),
                            seed=st.session_state["seed"],
                            steps=num_steps,
                        )
                    depth_map, canny_map, arch_lines = None, None, None
                    rendered_views = [{
                        "view_idx": 0,
                        "angle_deg": 0.0,
                        "before": None,
                        "image": out_img,
                        "depth": None,
                        "arch_lines": None,
                        "canny": None,
                        "seed": st.session_state["seed"],
                        "elapsed": round(time.time() - t0, 1),
                    }]

                elapsed = round(time.time() - t0, 1)
                st.session_state["render_results"][render_key] = {
                    "image": out_img,
                    "depth": depth_map,
                    "canny": canny_map,
                    "arch_lines": arch_lines,
                    "views": rendered_views,
                    "elapsed": elapsed,
                    "mode": "full_design" if is_full_design else "redesign",
                }
                _run_and_store_inspection(
                    render_key,
                    st.session_state["render_results"][render_key],
                    data["style"],
                    data,
                    active_pil_images,
                )
                st.rerun()
            except Exception as e:
                st.error(f"Ошибка локальной генерации: {e}")

        # --- ОТОБРАЖЕНИЕ ГАЛЕРЕИ ВАРИАНТОВ В РАЗНЫХ СТИЛЯХ ---
        variants_list = st.session_state["variant_results"].get(variant_key)
        if variants_list:
            st.markdown("### 🖼️ Предложенные варианты дизайна (с новым ремонтом и мебелью)")
            gallery_items = ([("🚪 ДО (Ваше фото)", before_pil, None)] if before_pil is not None else []) + [
                (v["style"], v["image"], v) for v in variants_list
            ]
            cols_per_row = min(3, len(gallery_items))
            for row_start in range(0, len(gallery_items), cols_per_row):
                row_cols = st.columns(cols_per_row)
                for col_idx, (title, img_obj, v_meta) in enumerate(gallery_items[row_start:row_start + cols_per_row]):
                    with row_cols[col_idx]:
                        st.markdown(f"**{title}**")
                        st.image(img_obj, width="stretch")
                        if v_meta is not None:
                            st.caption(f"⏱️ {v_meta['elapsed']} сек • Seed: `{v_meta['seed']}`")
                            
                            # --- ДОБАВЛЕНО ДЛЯ ШАГА 3: Превью остальных ракурсов ---
                            if "views" in v_meta and len(v_meta["views"]) > 1:
                                with st.expander("👁️ Посмотреть остальные ракурсы"):
                                    for v_idx, view_data in enumerate(v_meta["views"]):
                                        st.image(view_data["image"], caption=f"Ракурс {v_idx + 1}", width="stretch")
                            # -----------------------------------------------------------

                            b1, b2 = st.columns(2)
                            with b1:
                                if st.button("✅ В PDF-отчёт", key=f"pick_{v_meta['style']}_{v_meta['seed']}", width="stretch"):
                                    chosen_style = v_meta["style"]
                                    st.session_state["project_data"]["style"] = chosen_style
                                    s_def = STYLE_DEFINITIONS.get(chosen_style)
                                    if s_def:
                                        st.session_state["plan_data"]["colors"] = s_def["colors"]
                                        st.session_state["plan_data"]["materials"] = s_def["materials"]
                                        st.session_state["plan_data"]["prompt_en"] = v_meta["prompt"]
                                        st.session_state["plan_data"]["negative_en"] = v_meta["negative"]
                                    new_rk = f"{data['photo_label']}_{data['room']}_{chosen_style}_{st.session_state['seed']}"
                                    
                                    # --- ИЗМЕНЕНО ДЛЯ ШАГА 3: Сохраняем views ---
                                    st.session_state["render_results"][new_rk] = {
                                        "image": v_meta["image"],
                                        "depth": v_meta["depth"],
                                        "canny": v_meta.get("canny"),
                                        "arch_lines": v_meta.get("arch_lines"),
                                        "views": v_meta.get("views", []),
                                        "elapsed": v_meta["elapsed"],
                                        "mode": "full_design" if is_full_design else "redesign",
                                    }
                                    if new_rk not in st.session_state["inspection_results"]:
                                        _run_and_store_inspection(
                                            new_rk,
                                            st.session_state["render_results"][new_rk],
                                            chosen_style,
                                            st.session_state["project_data"],
                                            active_pil_images,
                                        )
                                    st.rerun()
                            with b2:
                                st.download_button(
                                    label="💾 PNG",
                                    data=pil_to_png_bytes(v_meta["image"]),
                                    file_name=f"AI_Design_{v_meta['style']}_{v_meta['seed']}.png",
                                    mime="image/png",
                                    key=f"dl_{v_meta['style']}_{v_meta['seed']}",
                                    width="stretch",
                                )
            if variants_list[0].get("depth") is not None:
                with st.expander("🔬 Архитектурная карта глубины (только стены, потолок и окно — без старой мебели)"):
                    st.image(variants_list[0]["depth"], caption="Сглаженная карта 3D-геометрии комнаты", width=420)
            st.markdown("---")

        # --- ОТОБРАЖЕНИЕ АКТИВНОГО ОДИНОЧНОГО РЕНДЕРА / ВЫБРАННОГО ВАРИАНТА ---
        entry = st.session_state["render_results"].get(render_key)
        if entry:
            st.success(f"⚡ Активный рендер для PDF выполнен за **{entry['elapsed']} сек** (Стиль: **{data['style']}**, Seed: `{st.session_state['seed']}`).")
            if before_pil is not None:
                c_b, c_a = st.columns(2)
                with c_b:
                    st.markdown("#### 🚪 ДО (Ваша фотография)")
                    st.image(before_pil, width="stretch")
                with c_a:
                    st.markdown(f"#### ✨ ПОСЛЕ ({data['style']})")
                    st.image(entry["image"], width="stretch")
            else:
                st.image(entry["image"], caption=f"Сгенерированный интерьер ({data['style']})", width="stretch")

            st.download_button(
                label="💾 Скачать активный рендер в PNG",
                data=pil_to_png_bytes(entry["image"]),
                file_name=f"AI_Design_{data['style']}_{st.session_state['seed']}.png",
                mime="image/png",
                key="dl_active_png",
            )

            if entry.get("depth") is not None and entry.get("canny") is not None:
                with st.expander("🔬 Посмотреть карты геометрии (Depth + Контуры), по которым ControlNet удерживал стены и окна"):
                    gm1, gm2 = st.columns(2)
                    with gm1:
                        st.image(entry["depth"], caption="Карта глубины 3D (Depth-Anything-V2)", width="stretch")
                    with gm2:
                        st.image(entry["canny"], caption="Контуры архитектуры (Soft Canny)", width="stretch")
            elif entry.get("depth") is not None:
                with st.expander("🔬 Сглаженная карта архитектуры (по которой ИИ строил новый интерьер)"):
                    st.image(entry["depth"], caption="Сглаженная 3D Depth-карта (без старой мебели)", width=420)
        elif not variants_list:
            if before_pil is not None:
                c_b, c_a = st.columns(2)
                with c_b:
                    st.markdown("#### 🚪 ДО (Ваша фотография)")
                    st.image(before_pil, width="stretch")
                with c_a:
                    st.markdown("#### ✨ ПОСЛЕ (Ожидает генерации)")
                    st.info("Нажмите **«🎨 Предложить варианты дизайна»** или **«⚡ Только выбранный стиль»** выше — ИИ предложит новый ремонт и расстановку мебели для вашей комнаты.")
            else:
                st.info("Нажмите **«🎨 Предложить варианты дизайна»** или **«⚡ Сгенерировать без фото»** выше.")

    # 2. ИНТЕРАКТИВНЫЙ 3D-РЕНДЕР И ТОЧЕЧНАЯ ПЕРЕГЕНЕРАЦИЯ ОБЪЕКТОВ
    with tab_3d:
        st.subheader("🌐 Интерактивный 3D-рендер помещения и редактор объектов")
        st.caption(
            "Осматривайтесь на 360° (зажатая мышь), двигайтесь W/A/S/D, переключайте ракурсы "
            "и кликайте по объектам или экстерьеру за окном для точечной перегенерации."
        )

        if current_render_entry is None:
            st.info(
                "Сначала сгенерируйте дизайн-проект во вкладке **«🎨 AI-Редизайн по фото»** — после этого здесь "
                "появится замкнутая 360°-сцена со сгенерированным дизайном и редактором объектов. "
                "Пока показан предпросмотр по загруженным фото и габаритам."
            )
            preview_views = (
                [
                    {
                        "view_idx": idx,
                        "angle_deg": active_frame_angles[idx] if idx < len(active_frame_angles) else idx * 90.0,
                        "image": img,
                        "depth": None,
                    }
                    for idx, img in enumerate(active_pil_images)
                ]
                if active_pil_images
                else []
            )
            preview_spec = inspect_variant_renders(
                views=preview_views,
                style=data["style"],
                room_type=data["room"],
                budget_tier=data["budget"],
                width_m=data["width_m"],
                length_m=data["length_m"],
                window_wall=data["window_wall"],
                door_wall=data["door_wall"],
                source_images=active_pil_images or None,
                use_detector=False,
            )
            render_room_3d_component(
                layout_spec=preview_spec["layout_spec"],
                views=preview_views,
                selectable_zones=preview_spec["selectable_zones"],
                active_view_idx=0,
                height=560,
                key=f"viewer3d_preview_{data['room']}_{data['style']}_{len(preview_views)}",
            )
        else:
            views_list = current_render_entry.get("views") or [
                {
                    "view_idx": 0,
                    "image": current_render_entry["image"],
                    "depth": current_render_entry.get("depth"),
                }
            ]
            layout_spec_3d = (active_inspection or {}).get("layout_spec") or {
                "style": data["style"],
                "room_type": data["room"],
                "width_m": data["width_m"],
                "length_m": data["length_m"],
                "area_m2": data["area"],
                "window_wall": data["window_wall"],
                "door_wall": data["door_wall"],
                "items": [],
            }
            selectable_zones_3d = (active_inspection or {}).get("selectable_zones", [])

            picked_3d = render_room_3d_component(
                layout_spec=layout_spec_3d,
                views=views_list,
                selectable_zones=selectable_zones_3d,
                active_view_idx=st.session_state.get("active_3d_view_idx", 0),
                height=580,
                key=f"viewer3d_{render_key}",
            )

            if isinstance(picked_3d, dict) and picked_3d.get("kind"):
                prev_sel = st.session_state.get("selected_3d_object") or {}
                if picked_3d.get("click_ts") != prev_sel.get("click_ts"):
                    st.session_state["selected_3d_object"] = picked_3d
                    st.session_state["active_3d_view_idx"] = int(picked_3d.get("view_idx", 0))

            st.markdown("---")
            st.markdown("### 🎯 Редактор выбранного объекта или экстерьера")

            zone_options = []
            for z in selectable_zones_3d:
                z_view = int(z.get("view_idx", 0)) + 1
                z_tag = "🌳 Экстерьер" if z.get("is_exterior") else "🛋️ Интерьер"
                z_lbl = f"[{z_tag} • Ракурс {z_view}] {z.get('ru', z.get('kind', 'Объект'))}"
                zone_options.append((z_lbl, z))

            top_ed1, top_ed2, top_ed3 = st.columns([2.4, 0.9, 1.3])
            with top_ed1:
                chosen_manual_lbl = st.selectbox(
                    "Выбрать объект/зону из списка (или кликом по 3D):",
                    options=["— Использовать клик из 3D —"] + [o[0] for o in zone_options],
                    key=f"manual_zone_select_{render_key}",
                )
            with top_ed2:
                st.write("")
                st.write("")
                if st.button("📌 Выбрать", key=f"apply_manual_zone_{render_key}", width="stretch"):
                    for z_lbl, z_obj in zone_options:
                        if z_lbl == chosen_manual_lbl:
                            st.session_state["selected_3d_object"] = {
                                "id": z_obj.get("id", z_obj.get("kind")),
                                "kind": z_obj.get("kind"),
                                "label": z_obj.get("ru", z_obj.get("kind")),
                                "view_idx": int(z_obj.get("view_idx", 0)),
                                "uv": [z_obj.get("cx_rel", 0.5), z_obj.get("cy_rel", 0.5)],
                                "bbox_norm": z_obj.get("bbox_norm"),
                                "is_exterior": bool(z_obj.get("is_exterior", False)),
                                "click_ts": int(time.time() * 1000),
                            }
                            st.session_state["active_3d_view_idx"] = int(z_obj.get("view_idx", 0))
                            st.rerun()
            with top_ed3:
                mask_mode = st.radio(
                    "Способ выделения:",
                    ["🎯 Авто / клик в 3D", "📐 Ручная рамка"],
                    horizontal=True,
                    key=f"mask_mode_{render_key}",
                )

            cur_sel = st.session_state.get("selected_3d_object")
            is_manual_box = "Ручная" in mask_mode

            if not cur_sel and not is_manual_box:
                st.info("Кликните по объекту/окну на 3D-сцене выше, выберите из списка или переключитесь на **«📐 Ручная рамка»**.")
            else:
                if cur_sel:
                    default_v_idx = max(0, min(len(views_list) - 1, int(cur_sel.get("view_idx", 0))))
                else:
                    default_v_idx = max(0, min(len(views_list) - 1, int(st.session_state.get("active_3d_view_idx", 0))))

                ed_c1, ed_c2 = st.columns([1.05, 1.35])
                with ed_c1:
                    if is_manual_box and len(views_list) > 1:
                        target_v_idx = st.selectbox(
                            "Ракурс для рамки:",
                            options=list(range(len(views_list))),
                            index=default_v_idx,
                            format_func=lambda idx: f"Ракурс {idx + 1}",
                            key=f"manual_box_view_{render_key}",
                        )
                    else:
                        target_v_idx = default_v_idx

                    target_view = views_list[target_v_idx]
                    target_img = target_view["image"]
                    target_depth = target_view.get("depth")
                    is_ext = bool(cur_sel.get("is_exterior", False)) if cur_sel else False

                    if is_manual_box:
                        init_b = (cur_sel.get("bbox_norm") if cur_sel and cur_sel.get("bbox_norm") else [0.25, 0.25, 0.70, 0.70])
                        bx1 = int(round(init_b[0] * 100))
                        by1 = int(round(init_b[1] * 100))
                        bw_init = max(10, int(round((init_b[2] - init_b[0]) * 100)))
                        bh_init = max(10, int(round((init_b[3] - init_b[1]) * 100)))

                        mb1, mb2 = st.columns(2)
                        with mb1:
                            rx_pct = st.slider("Левый край (%)", 0, 85, min(85, bx1), key=f"mb_x_{render_key}")
                            rw_pct = st.slider("Ширина (%)", 8, 100 - rx_pct, min(100 - rx_pct, bw_init), key=f"mb_w_{render_key}")
                        with mb2:
                            ry_pct = st.slider("Верхний край (%)", 0, 85, min(85, by1), key=f"mb_y_{render_key}")
                            rh_pct = st.slider("Высота (%)", 8, 100 - ry_pct, min(100 - ry_pct, bh_init), key=f"mb_h_{render_key}")

                        active_bbox = [
                            round(rx_pct / 100.0, 4),
                            round(ry_pct / 100.0, 4),
                            round(min(1.0, (rx_pct + rw_pct) / 100.0), 4),
                            round(min(1.0, (ry_pct + rh_pct) / 100.0), 4),
                        ]
                        active_uv = None
                        sel_label = "Ручная область"
                        is_ext = st.checkbox("🌳 Это окно / вид за окном (экстерьер)", value=is_ext, key=f"mb_ext_{render_key}")
                    else:
                        badge = "🌳 Экстерьер / окно" if is_ext else "🛋️ Интерьер / отделка"
                        sel_label = cur_sel.get("label", "Объект")
                        st.success(f"**Выбрано:** {sel_label} ({badge}, Ракурс {target_v_idx + 1})")
                        mask_radius = st.slider(
                            "Размер области при точечном клике:",
                            min_value=0.08,
                            max_value=0.28,
                            value=0.14,
                            step=0.02,
                            key=f"mask_radius_{render_key}",
                        )
                        active_bbox = cur_sel.get("bbox_norm")
                        active_uv = cur_sel.get("uv")

                    preview_mask = build_object_mask(
                        image=target_img,
                        bbox_norm=active_bbox,
                        uv=active_uv,
                        depth_map=target_depth,
                        radius_ratio=mask_radius if not is_manual_box else 0.14,
                    )
                    st.image(
                        _make_mask_preview(target_img, preview_mask),
                        caption="Зона перегенерации (бирюзовый контур)",
                        width=420,
                    )

                with ed_c2:
                    presets = _EXTERIOR_EDIT_PRESETS if is_ext else _INTERIOR_EDIT_PRESETS
                    preset_choice = st.selectbox(
                        "Быстрый шаблон замены:",
                        options=list(presets.keys()),
                        key=f"preset_edit_{render_key}_{is_ext}",
                    )
                    default_edit_txt = presets.get(preset_choice, "")
                    sel_id_tag = cur_sel.get("id", "manual") if cur_sel else "manual"
                    user_edit_desc = st.text_area(
                        "Что сделать с выбранным объектом / экстерьером:",
                        value=default_edit_txt,
                        placeholder=(
                            "Например: солнечный хвойный лес и голубое небо за окном"
                            if is_ext
                            else "Например: встроенный деревянный шкаф-пенал или мягкое велюровое кресло"
                        ),
                        height=84,
                        key=f"edit_obj_text_{render_key}_{sel_id_tag}_{preset_choice}",
                    )
                    edit_strength = st.slider(
                        "Степень перерисовки объекта:",
                        min_value=0.65,
                        max_value=0.98,
                        value=0.88,
                        step=0.02,
                        key=f"edit_obj_strength_{render_key}",
                    )

                    b_regen, b_undo = st.columns(2)
                    with b_regen:
                        regen_obj_btn = st.button(
                            "✨ Перегенерировать выбранное",
                            type="primary",
                            width="stretch",
                            key=f"btn_regen_obj_{render_key}",
                        )
                    with b_undo:
                        hist_list = st.session_state["render_history"].get(render_key, [])
                        undo_obj_btn = st.button(
                            f"↩️ Отменить ({len(hist_list)})",
                            disabled=len(hist_list) == 0,
                            width="stretch",
                            key=f"btn_undo_obj_{render_key}",
                        )

                    diff_entry = st.session_state["last_object_diff"].get(render_key)
                    if diff_entry and int(diff_entry.get("view_idx", -1)) == target_v_idx:
                        st.markdown("**Последняя перегенерация (ДО → ПОСЛЕ):**")
                        dc1, dc2 = st.columns(2)
                        with dc1:
                            st.image(diff_entry["before"], caption="ДО", width=210)
                        with dc2:
                            st.image(diff_entry["after"], caption=f"ПОСЛЕ ({diff_entry.get('label', '')})", width=210)

                    if undo_obj_btn and hist_list:
                        snap = hist_list.pop()
                        current_render_entry["image"] = snap["image"]
                        current_render_entry["depth"] = snap["depth"]
                        current_render_entry["views"] = snap["views"]
                        st.session_state["last_object_diff"].pop(render_key, None)
                        _run_and_store_inspection(
                            render_key,
                            current_render_entry,
                            data["style"],
                            data,
                            active_pil_images,
                        )
                        st.rerun()

                    if regen_obj_btn:
                        try:
                            cached_load_local_models()
                            with st.spinner("🎨 Перегенерация выбранного объекта на RTX 2080..."):
                                hist_bucket = st.session_state["render_history"].setdefault(render_key, [])
                                snapshot = {
                                    "image": current_render_entry["image"].copy(),
                                    "depth": current_render_entry["depth"].copy() if current_render_entry.get("depth") is not None else None,
                                    "views": [dict(v, image=v["image"].copy(), depth=v["depth"].copy() if v.get("depth") is not None else None) for v in views_list],
                                }

                                obj_prompt, obj_neg = _build_object_edit_prompt(
                                    user_text=user_edit_desc,
                                    style=data["style"],
                                    is_exterior=is_ext,
                                    fallback_label=sel_label,
                                )
                                obj_seed = int(st.session_state["seed"]) + (len(hist_bucket) + 1) * 13
                                updated_img, updated_depth = regenerate_object_in_view(
                                    source_image=target_img,
                                    mask_image=preview_mask,
                                    prompt_en=obj_prompt,
                                    negative_en=obj_neg,
                                    depth_map=target_depth,
                                    canny_map=target_view.get("canny") or target_view.get("arch_lines"),
                                    strength=edit_strength,
                                    seed=obj_seed,
                                    steps=max(20, num_steps - 2),
                                    is_exterior=is_ext,
                                )

                                hist_bucket.append(snapshot)
                                st.session_state["last_object_diff"][render_key] = {
                                    "before": target_img.copy(),
                                    "after": updated_img.copy(),
                                    "label": sel_label,
                                    "view_idx": target_v_idx,
                                }
                                new_views = list(views_list)
                                updated_view_entry = dict(target_view)
                                updated_view_entry["image"] = updated_img
                                updated_view_entry["depth"] = updated_depth
                                new_views[target_v_idx] = updated_view_entry

                                current_render_entry["views"] = new_views
                                if target_v_idx == 0:
                                    current_render_entry["image"] = updated_img
                                    current_render_entry["depth"] = updated_depth

                                _run_and_store_inspection(
                                    render_key,
                                    current_render_entry,
                                    data["style"],
                                    data,
                                    active_pil_images,
                                )
                            st.rerun()
                        except Exception as e:
                            st.error(f"Ошибка перегенерации объекта: {e}")

    # 3. АНАЛИЗ ПОМЕЩЕНИЯ И ЗОНИРОВАНИЕ
    with tab_analysis:
        st.subheader("🔍 Архитектурная диагностика и план зонирования")
        st.info(plan.get("photo_diagnosis", ""))

        col_z, col_l = st.columns(2)
        with col_z:
            st.markdown("#### 🧭 Рекомендации по зонированию:")
            for z_item in plan.get("zoning_plan", []):
                st.markdown(f"- {z_item}")
        with col_l:
            st.markdown("#### 💡 3 сценария освещения:")
            for l_item in plan.get("lighting", []):
                st.markdown(f"- {l_item}")

        if cv_summary and cv_summary.get("success"):
            st.markdown("---")
            st.markdown(f"**Техническая оценка света по фото:** {cv_summary['light_eval']} (средняя яркость `{cv_summary['brightness_value']}/255`)")
            p_cols = st.columns(4)
            for idx, dc in enumerate(cv_summary.get("dominant_colors", [])):
                with p_cols[idx]:
                    st.markdown(
                        f'<div class="color-box" style="background-color:{dc["hex"]};"></div>'
                        f'<div class="color-sub">Исходный тон {dc["hex"]}</div>',
                        unsafe_allow_html=True
                    )

    # 3. 2D-ЧЕРТЁЖ
    with tab_plan:
        st.subheader("📐 Масштабный 2D-чертёж (Лист АР-01)")
        st.caption(
            f"Реальные пропорции: {data['width_m']} × {data['length_m']} м ({data['area']} м²) • "
            f"Окно: {data['window_wall']} • Дверь: {data['door_wall']}"
        )
        st.image(floorplan_bytes, width="stretch")
        st.download_button(
            label="💾 Скачать 2D-чертёж (PNG)",
            data=floorplan_bytes,
            file_name=f"Floorplan_{data['room'].split('/')[0].strip()}_{data['width_m']}x{data['length_m']}.png",
            mime="image/png",
        )

    # 4. ПАЛИТРА, МАТЕРИАЛЫ И СМЕТА
    with tab_spec:
        st.subheader(f"🎨 Цветовая схема (60 / 30 / 10): {data['style']}")
        pal_cols = st.columns(4)
        for idx, c_info in enumerate(plan.get("colors", [])[:4]):
            with pal_cols[idx]:
                st.markdown(
                    f'<div class="color-box" style="background-color:{c_info["hex"]};"></div>'
                    f'<div class="color-label">{c_info["name"]}</div>'
                    f'<div class="color-sub">{c_info["hex"]} • {c_info.get("role", "")}</div>',
                    unsafe_allow_html=True
                )

        st.markdown("---")
        st.markdown(f"**Отделочные материалы и ткани:** {plan.get('materials', '')}")
        st.markdown("---")
        st.subheader(f"🛋️ Спецификация мебели и смета для: {data['room']}")
        if active_inspection and active_inspection.get("estimate_rows"):
            est_rows = active_inspection["estimate_rows"]
            st.metric("💰 ИТОГО по выбранному варианту (ремонт + мебель)", active_inspection.get("total_str", "—"))
            est_table = [
                {
                    "Позиция": r.get("item", ""),
                    "Размер / объём": r.get("size", "—"),
                    "Ориентировочная цена": r.get("price", "—"),
                    "Источник": r.get("source_tag", ""),
                }
                for r in est_rows
            ]
            st.table(est_table)
        else:
            furn_table = [
                {
                    "Предмет интерьера": f.get("item", ""),
                    "Габариты": f.get("size", "—"),
                    "Ориентировочная цена": f.get("price", "—"),
                }
                for f in plan.get("furniture", [])
            ]
            st.table(furn_table)

    # 5. ПРОМПТЫ ДЛЯ ОБЛАЧНОГО РУЧНОГО РЕЖИМА
    with tab_prompt:
        st.subheader("📋 Промпт для альтернативного облачного рендера (Gemini PRO / Flux)")
        st.write("Если захотите сравнить локальный рендер на RTX 2080 с облачной моделью на **gemini.google.com**:")
        st.code(plan.get("prompt_en", ""), language="markdown")
        st.write("Негативный промпт (что исключить):")
        st.code(plan.get("negative_en", ""), language="markdown")
        st.link_button("🚀 Открыть gemini.google.com", "https://gemini.google.com")

st.markdown("---")
st.caption("AI Interior Designer 4.0 • Local RTX 2080 ControlNet + Gemini Vision")
