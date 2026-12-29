"""Портативное определение каталога кэша моделей Hugging Face (HF_HOME).

Приоритет выбора:
1. Явная переменная окружения `HF_HOME` (если задана и доступна для создания/записи).
2. Существующая локальная папка `D:\\AI_Models\\huggingface` (сохраняет уже скачанные веса на текущем ПК).
3. Переносимый путь в профиле пользователя:
   - Windows: `%LOCALAPPDATA%\\ProjectDesignApp\\models_cache`
   - Linux/macOS: `~/.cache/huggingface`
"""
from __future__ import annotations

import os

LEGACY_HF_CACHE_DIR = r"D:\AI_Models\huggingface"


def resolve_hf_cache_dir() -> str:
    """Возвращает существующий/созданный каталог кэша HF и выставляет `HF_HOME`."""
    candidates: list[str] = []

    env_val = os.getenv("HF_HOME", "").strip()
    if env_val:
        candidates.append(env_val)

    if os.name == "nt" and os.path.isdir(LEGACY_HF_CACHE_DIR):
        candidates.append(LEGACY_HF_CACHE_DIR)

    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        candidates.append(os.path.join(local_app, "ProjectDesignApp", "models_cache"))
    else:
        candidates.append(os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))

    chosen = candidates[-1]
    for path in candidates:
        try:
            os.makedirs(path, exist_ok=True)
            chosen = path
            break
        except OSError:
            continue

    os.environ["HF_HOME"] = chosen
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    return chosen
