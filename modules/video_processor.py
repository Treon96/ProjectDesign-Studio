"""
Модуль обработки видео-обзора комнаты и генерации схематичной памятки съёмки.
Извлекает самые резкие ключевые кадры с оценкой угла поворота (оптический поток)
без установки тяжёлых внешних зависимостей (только OpenCV + Pillow + NumPy).
"""
from __future__ import annotations
import os
import tempfile
import cv2
import numpy as np
from PIL import Image


def _frame_sharpness(bgr_frame: np.ndarray) -> float:
    """Оценивает резкость кадра по дисперсии лапласиана."""
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (240, 180), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(small, cv2.CV_64F).var())


def _estimate_horizontal_shift(prev_bgr: np.ndarray, curr_bgr: np.ndarray) -> float:
    """Оценивает относительный горизонтальный сдвиг камеры между двумя кадрами."""
    g1 = cv2.resize(cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY), (96, 72), interpolation=cv2.INTER_AREA)
    g2 = cv2.resize(cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY), (96, 72), interpolation=cv2.INTER_AREA)
    flow = cv2.calcOpticalFlowFarneback(g1, g2, None, 0.5, 2, 11, 2, 5, 1.1, 0)
    dx = float(np.median(flow[..., 0]))
    return abs(dx) / 96.0


def _rotate_bgr_by_meta(bgr: np.ndarray, meta_deg: float) -> np.ndarray:
    """Поворачивает кадр видео, если контейнер хранит rotation metadata, а OpenCV не применил её сам."""
    deg = int(round(float(meta_deg or 0.0))) % 360
    if deg == 90:
        return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(bgr, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return bgr


def extract_keyframes_from_video(
    video_source,
    target_frames: int = 6,
    sample_limit: int = 120,
) -> dict:
    """
    Извлекает до `target_frames` самых резких ключевых кадров из видео-обзора (MP4/MOV/AVI/WEBM).
    Возвращает словарь с `frames` (list[PIL.Image]), `frame_angles`, `sharpness_scores`, `duration_sec`.
    """
    tmp_path = None
    try:
        if isinstance(video_source, (str, os.PathLike)):
            video_path = str(video_source)
        else:
            if hasattr(video_source, "seek"):
                video_source.seek(0)
            raw_bytes = video_source.read()
            if not raw_bytes:
                return {"success": False, "error": "Пустой видеофайл."}
            suffix = os.path.splitext(getattr(video_source, "name", "video.mp4"))[1] or ".mp4"
            fd, tmp_path = tempfile.mkstemp(suffix=suffix)
            with os.fdopen(fd, "wb") as tmp_f:
                tmp_f.write(raw_bytes)
            video_path = tmp_path

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return {"success": False, "error": "Не удалось открыть видеофайл (проверьте кодек MP4/MOV/AVI)."}

        auto_orient_ok = False
        try:
            prop_auto = getattr(cv2, "CAP_PROP_ORIENTATION_AUTO", None)
            if prop_auto is not None:
                auto_orient_ok = bool(cap.set(prop_auto, 1))
        except Exception:
            auto_orient_ok = False
        meta_rot_deg = 0.0
        if not auto_orient_ok:
            try:
                prop_meta = getattr(cv2, "CAP_PROP_ORIENTATION_META", None)
                if prop_meta is not None:
                    meta_rot_deg = float(cap.get(prop_meta) or 0.0)
            except Exception:
                meta_rot_deg = 0.0

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 0.1:
            fps = 25.0

        # Если контейнер не отдал total_frames, читаем последовательно с запасом (хватает и на 20–25+ сек)
        candidates: list[tuple[int, np.ndarray, float]] = []
        if total_frames > 0:
            n_samples = min(total_frames, max(target_frames * 5, sample_limit))
            indices = np.unique(np.linspace(0, max(0, total_frames - 1), n_samples, dtype=int))
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = cap.read()
                if ok and frame is not None:
                    if meta_rot_deg:
                        frame = _rotate_bgr_by_meta(frame, meta_rot_deg)
                    candidates.append((int(idx), frame, _frame_sharpness(frame)))
        else:
            idx = 0
            while len(candidates) < sample_limit:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if idx % 3 == 0:
                    if meta_rot_deg:
                        frame = _rotate_bgr_by_meta(frame, meta_rot_deg)
                    candidates.append((idx, frame, _frame_sharpness(frame)))
                idx += 1
            total_frames = max(idx, len(candidates))

        cap.release()

        if not candidates:
            return {"success": False, "error": "В видео не обнаружено читаемых кадров."}

        k = max(1, min(int(target_frames), len(candidates)))
        # Разбиваем временную шкалу на k сегментов и в каждом выбираем самый резкий кадр
        buckets = np.array_split(np.arange(len(candidates)), k)
        chosen = []
        for b in buckets:
            if len(b) == 0:
                continue
            best_pos = max(b, key=lambda pos: candidates[int(pos)][2])
            chosen.append(candidates[int(best_pos)])

        pil_frames: list[Image.Image] = []
        sharpness_scores: list[float] = []
        shifts: list[float] = [0.0]

        for i, (_, bgr, sharp) in enumerate(chosen):
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pil_frames.append(Image.fromarray(rgb))
            sharpness_scores.append(round(sharp, 1))
            if i > 0:
                shifts.append(max(0.05, _estimate_horizontal_shift(chosen[i - 1][1], bgr)))

        # Оцениваем относительные углы поворота в [0..360) пропорционально сдвигу/порядку
        total_shift = sum(shifts[1:])
        angles = [0.0]
        if total_shift > 1e-4 and len(pil_frames) > 1:
            span = 360.0 * (len(pil_frames) - 1) / len(pil_frames)
            acc = 0.0
            for s in shifts[1:]:
                acc += (s / total_shift) * span
                angles.append(round(acc, 1))
        else:
            step_deg = 360.0 / max(1, len(pil_frames))
            angles = [round(i * step_deg, 1) for i in range(len(pil_frames))]

        duration_sec = round(total_frames / fps, 1) if total_frames > 0 else 0.0
        return {
            "success": True,
            "frames": pil_frames,
            "frame_angles": angles,
            "sharpness_scores": sharpness_scores,
            "duration_sec": duration_sec,
            "fps": round(fps, 1),
            "total_frames": total_frames,
        }
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def build_shooting_guide_svg() -> str:
    """Возвращает наглядную SVG-схему правильной съёмки фото (по кругу) и видео (360° обзор)."""
    return """
<svg viewBox="0 0 740 245" width="100%" xmlns="http://www.w3.org/2000/svg" style="border-radius:10px;background:#0f172a;border:1px solid #334155;">
  <!-- Левая схема: Серия фото -->
  <rect x="10" y="10" width="350" height="225" rx="8" fill="#1e293b" stroke="#334155"/>
  <text x="185" y="32" fill="#f8fafc" font-size="13" font-weight="bold" text-anchor="middle" font-family="Segoe UI, Arial">📷 Фото по кругу (6–10 шт., нахлёст 25–30%)</text>

  <!-- Контур комнаты слева -->
  <rect x="55" y="48" width="260" height="150" rx="4" fill="#0f172a" stroke="#64748b" stroke-width="2"/>
  <line x1="145" y1="48" x2="225" y2="48" stroke="#38bdf8" stroke-width="5"/>
  <text x="185" y="64" fill="#7dd3fc" font-size="10" text-anchor="middle" font-family="Segoe UI, Arial">Окно</text>

  <!-- Сектора обзора с перекрытием -->
  <path d="M185,123 L120,52 L205,52 Z" fill="rgba(56,189,248,0.22)" stroke="#38bdf8" stroke-width="1"/>
  <path d="M185,123 L185,52 L295,95 Z" fill="rgba(16,185,129,0.22)" stroke="#34d399" stroke-width="1"/>
  <path d="M185,123 L295,85 L295,180 Z" fill="rgba(250,204,21,0.18)" stroke="#facc15" stroke-width="1"/>
  <path d="M185,123 L245,195 L130,195 Z" fill="rgba(168,85,247,0.20)" stroke="#c084fc" stroke-width="1"/>
  <path d="M185,123 L75,165 L75,80 Z" fill="rgba(244,114,182,0.18)" stroke="#f472b6" stroke-width="1"/>

  <!-- Точка съёмки в центре -->
  <circle cx="185" cy="123" r="11" fill="#0284c7" stroke="#e0f2fe" stroke-width="2"/>
  <text x="185" y="127" fill="#ffffff" font-size="11" font-weight="bold" text-anchor="middle" font-family="Segoe UI, Arial">🧍</text>
  <text x="185" y="216" fill="#cbd5e1" font-size="10.5" text-anchor="middle" font-family="Segoe UI, Arial">В малых комнатах можно вертикально 0.5x (8–10 фото, шаг 40°)</text>

  <!-- Правая схема: Видео 360 -->
  <rect x="380" y="10" width="350" height="225" rx="8" fill="#1e293b" stroke="#334155"/>
  <text x="555" y="32" fill="#f8fafc" font-size="13" font-weight="bold" text-anchor="middle" font-family="Segoe UI, Arial">🎥 Видео-обзор (15–25 сек, плавно 360°)</text>

  <!-- Контур комнаты справа -->
  <rect x="425" y="48" width="260" height="150" rx="4" fill="#0f172a" stroke="#64748b" stroke-width="2"/>
  <line x1="515" y1="48" x2="595" y2="48" stroke="#38bdf8" stroke-width="5"/>
  <text x="555" y="64" fill="#7dd3fc" font-size="10" text-anchor="middle" font-family="Segoe UI, Arial">Окно (AE/AF Lock)</text>

  <!-- Круговая траектория 360 -->
  <circle cx="555" cy="123" r="46" fill="none" stroke="#34d399" stroke-width="3" stroke-dasharray="7 4"/>
  <polygon points="598,108 606,120 591,119" fill="#34d399"/>
  <circle cx="555" cy="123" r="12" fill="#059669" stroke="#d1fae5" stroke-width="2"/>
  <text x="555" y="127" fill="#ffffff" font-size="11" font-weight="bold" text-anchor="middle" font-family="Segoe UI, Arial">📱</text>

  <!-- Зона дистанции от стен -->
  <text x="495" y="126" fill="#94a3b8" font-size="9.5" text-anchor="end" font-family="Segoe UI, Arial">≥ 0.8 м</text>
  <text x="555" y="186" fill="#a7f3d0" font-size="10" text-anchor="middle" font-family="Segoe UI, Arial">Поворот на месте по часовой стрелке • Горизонтально или Вертикально</text>
  <text x="555" y="216" fill="#cbd5e1" font-size="10.5" text-anchor="middle" font-family="Segoe UI, Arial">Широкий угол 0.5x • Без рывков • Ровный свет</text>
</svg>
""".strip()
