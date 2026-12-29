"""Портативное и изменяемое пользователем управление каталогом кэша моделей Hugging Face (HF_HOME).

Приоритет выбора:
1. Папка, явно выбранная пользователем через UI (хранится в `model_profiles.json`), если `HF_HOME` не задан
   внешним окружением поверх последнего применённого значения.
2. Явная переменная окружения `HF_HOME` (если задана и доступна для создания/записи).
3. Существующая локальная папка `D:\\AI_Models\\huggingface` (сохраняет уже скачанные веса на текущем ПК).
4. Переносимый путь в профиле пользователя:
   - Windows: `%LOCALAPPDATA%\\ProjectDesignApp\\models_cache`
   - Linux/macOS: `~/.cache/huggingface`
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import threading

LEGACY_HF_CACHE_DIR = r"D:\AI_Models\huggingface"
_LOCK = threading.Lock()
_LAST_RESOLVED_DIR: str | None = None


def resolve_model_config_path() -> str:
    """Путь к локальному JSON-файлу настроек моделей/профилей (вне Git)."""
    env_cfg = os.getenv("PROJECTDESIGN_MODEL_CONFIG", "").strip()
    if env_cfg:
        parent = os.path.dirname(os.path.abspath(env_cfg))
        os.makedirs(parent, exist_ok=True)
        return os.path.abspath(env_cfg)

    if getattr(sys, "frozen", False):
        local_app = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        cfg_dir = os.path.join(local_app, "ProjectDesignApp")
        os.makedirs(cfg_dir, exist_ok=True)
        return os.path.join(cfg_dir, "model_profiles.json")

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    app_saved = os.path.join(repo_root, "ProjectDesign App", "saved_projects")
    try:
        os.makedirs(app_saved, exist_ok=True)
        return os.path.join(app_saved, "_model_profiles.json")
    except OSError:
        fallback_dir = os.path.join(os.path.expanduser("~"), ".projectdesign")
        os.makedirs(fallback_dir, exist_ok=True)
        return os.path.join(fallback_dir, "model_profiles.json")


def _read_saved_cache_dir() -> str:
    cfg_path = resolve_model_config_path()
    if not os.path.isfile(cfg_path):
        return ""
    try:
        with open(cfg_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        val = str((data or {}).get("cache_dir") or "").strip()
        return val
    except Exception:
        return ""


def _default_portable_dir() -> str:
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        return os.path.join(local_app, "ProjectDesignApp", "models_cache")
    return os.path.join(os.path.expanduser("~"), ".cache", "huggingface")


def _apply_env_and_modules(chosen: str) -> None:
    global _LAST_RESOLVED_DIR
    _LAST_RESOLVED_DIR = chosen
    hub_dir = os.path.join(chosen, "hub")
    os.environ["HF_HOME"] = chosen
    os.environ["HUGGINGFACE_HUB_CACHE"] = hub_dir
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    hf_const = sys.modules.get("huggingface_hub.constants")
    if hf_const is not None:
        try:
            hf_const.HF_HOME = chosen
            hf_const.HF_HUB_CACHE = hub_dir
        except Exception:
            pass

    for mod_name in (
        "modules.local_render_engine",
        "modules.object_3d_gen",
        "modules.render_inspector",
        "modules.scene_layering",
        "modules.vggt_reconstructor",
    ):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "CACHE_DIR"):
            try:
                setattr(mod, "CACHE_DIR", chosen)
            except Exception:
                pass


def resolve_hf_cache_dir() -> str:
    """Возвращает существующий/созданный каталог кэша HF и выставляет `HF_HOME`."""
    candidates: list[str] = []
    env_val = os.getenv("HF_HOME", "").strip()
    saved_val = _read_saved_cache_dir()

    # Если пользователь задал папку через UI, используем её, когда HF_HOME не переопределён снаружи
    if saved_val and (not env_val or env_val == _LAST_RESOLVED_DIR):
        candidates.append(saved_val)
    if env_val:
        candidates.append(env_val)
    if os.name == "nt" and os.path.isdir(LEGACY_HF_CACHE_DIR):
        candidates.append(LEGACY_HF_CACHE_DIR)
    candidates.append(_default_portable_dir())

    chosen = candidates[-1]
    for path in candidates:
        try:
            os.makedirs(path, exist_ok=True)
            chosen = path
            break
        except OSError:
            continue

    _apply_env_and_modules(chosen)
    return chosen


def get_cache_dir_info() -> dict:
    """Возвращает текущий путь кэша моделей, подпапку hub и свободное место на диске."""
    cur = resolve_hf_cache_dir()
    saved_val = _read_saved_cache_dir()
    free_gb = 0.0
    total_gb = 0.0
    try:
        usage = shutil.disk_usage(cur)
        free_gb = round(usage.free / (1024.0 ** 3), 1)
        total_gb = round(usage.total / (1024.0 ** 3), 1)
    except Exception:
        pass
    return {
        "cache_dir": cur,
        "hub_dir": os.path.join(cur, "hub"),
        "free_gb": free_gb,
        "total_gb": total_gb,
        "is_custom": bool(saved_val and os.path.normcase(os.path.abspath(saved_val)) == os.path.normcase(os.path.abspath(cur))),
        "config_path": resolve_model_config_path(),
    }


def set_hf_cache_dir(new_dir: str) -> dict:
    """Проверяет запись в `new_dir`, сохраняет выбор пользователя и сразу переключает `HF_HOME`."""
    raw = str(new_dir or "").strip()
    if not raw:
        raise ValueError("Путь к папке моделей не может быть пустым")
    target = os.path.abspath(os.path.expanduser(raw))

    try:
        os.makedirs(target, exist_ok=True)
        probe = os.path.join(target, ".pd_write_probe")
        with open(probe, "w", encoding="utf-8") as fh:
            fh.write("ok")
        os.remove(probe)
    except OSError as exc:
        raise ValueError(f"Нет доступа для записи в папку '{target}': {exc}") from exc

    cfg_path = resolve_model_config_path()
    with _LOCK:
        data: dict = {}
        if os.path.isfile(cfg_path):
            try:
                with open(cfg_path, "r", encoding="utf-8") as fh:
                    loaded = json.load(fh)
                if isinstance(loaded, dict):
                    data = loaded
            except Exception:
                data = {}
        data["cache_dir"] = target
        tmp_path = cfg_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
        os.replace(tmp_path, cfg_path)

    _apply_env_and_modules(target)
    return get_cache_dir_info()
