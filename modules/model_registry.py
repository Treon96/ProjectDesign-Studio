"""Реестр моделей, автопоиск установленных весов, профили (локальные и API) и менеджер загрузки пресетов.

API-ключи хранятся только локально в JSON-конфиге (`resolve_model_config_path()`),
никогда не возвращаются в открытом виде на фронтенд и не пишутся в логи.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from typing import Any

from modules.model_cache import (
    get_cache_dir_info,
    resolve_hf_cache_dir,
    resolve_model_config_path,
)

_STORE_LOCK = threading.Lock()

BUILTIN_MODELS: list[dict[str, Any]] = [
    {
        "id": "builtin:sd15:epicrealism",
        "name": "SD 1.5 — epiCRealism (по умолчанию)",
        "engine": "sd15",
        "model_ref": "emilianJR/epiCRealism",
        "description": "Основная рекомендуемая модель для 8 ГБ VRAM (до 768 px, + IP-Adapter Plus).",
        "experimental": False,
    },
    {
        "id": "builtin:sdxl_turbo:realvis",
        "name": "SDXL Турбо — RealVisXL V4.0 (8 шаг.)",
        "engine": "sdxl_turbo",
        "model_ref": "realvis",
        "description": "Быстрый SDXL до 1024 px с естественным светом (экспериментальный).",
        "experimental": True,
    },
    {
        "id": "builtin:sdxl:realvis",
        "name": "SDXL Pro HD — RealVisXL V4.0 (24 шаг.)",
        "engine": "sdxl",
        "model_ref": "realvis",
        "description": "Максимальный фотореализм, чистые матовые стены (экспериментальный).",
        "experimental": True,
    },
    {
        "id": "builtin:sdxl:juggernaut",
        "name": "SDXL Pro HD — Juggernaut-XL v9 (24 шаг.)",
        "engine": "sdxl",
        "model_ref": "juggernaut",
        "description": "Выразительный контраст и богатые фактуры (экспериментальный).",
        "experimental": True,
    },
]

# Заготовленные наборы для скачивания в один клик (в выбранную папку HF_HOME)
DOWNLOAD_PRESETS: dict[str, dict[str, Any]] = {
    "sd15_core": {
        "id": "sd15_core",
        "title": "Базовый набор SD 1.5 (рекомендуется)",
        "description": "epiCRealism + ControlNet Depth/Canny + VAE + Depth-Anything-V2 + IP-Adapter Plus SD 1.5.",
        "approx_gb": 7.5,
        "recommended": True,
        "items": [
            {"repo_id": "emilianJR/epiCRealism", "type": "snapshot", "label": "epiCRealism (SD 1.5)"},
            {"repo_id": "lllyasviel/control_v11f1p_sd15_depth", "type": "snapshot", "label": "ControlNet Depth"},
            {"repo_id": "lllyasviel/control_v11p_sd15_canny", "type": "snapshot", "label": "ControlNet Canny"},
            {"repo_id": "stabilityai/sd-vae-ft-mse", "type": "snapshot", "label": "SD VAE ft-mse"},
            {"repo_id": "depth-anything/Depth-Anything-V2-Small-hf", "type": "snapshot", "label": "Depth-Anything-V2"},
            {
                "repo_id": "h94/IP-Adapter",
                "type": "snapshot",
                "label": "IP-Adapter Plus SD 1.5",
                "allow_patterns": ["models/ip-adapter-plus_sd15.safetensors", "models/image_encoder/*"],
            },
        ],
    },
    "editor_aux": {
        "id": "editor_aux",
        "title": "Редактор объектов (LaMa + OWL-ViT)",
        "description": "Удаление лишних предметов кистью (Big-LaMa) и автоопределение мебели на фото (OWL-ViT).",
        "approx_gb": 1.2,
        "recommended": False,
        "items": [
            {"repo_id": "fashn-ai/LaMa", "type": "file", "filename": "big-lama.pt", "label": "Big-LaMa"},
            {"repo_id": "google/owlvit-base-patch32", "type": "snapshot", "label": "OWL-ViT"},
        ],
    },
    "sdxl_pro": {
        "id": "sdxl_pro",
        "title": "Экспериментальный SDXL (Pro HD)",
        "description": "RealVisXL V4.0 + SDXL VAE fix + ControlNet Union ProMax (для 8+ ГБ VRAM).",
        "approx_gb": 12.0,
        "recommended": False,
        "items": [
            {"repo_id": "SG161222/RealVisXL_V4.0", "type": "snapshot", "label": "RealVisXL V4.0"},
            {"repo_id": "madebyollin/sdxl-vae-fp16-fix", "type": "snapshot", "label": "SDXL VAE fp16-fix"},
            {"repo_id": "xinsir/controlnet-union-sdxl-1.0", "type": "snapshot", "label": "ControlNet Union ProMax"},
        ],
    },
}

_AUX_REPO_TOKENS = (
    "controlnet",
    "control_v11",
    "sd-vae",
    "vae-fp16",
    "ip-adapter",
    "owlvit",
    "depth-anything",
    "sam2",
    "lama",
    "vggt",
    "triposr",
    "lightning",
)

_ENV_KEY_BY_PROVIDER = {
    "openai_compatible": ("PROJECTDESIGN_API_KEY", "OPENAI_API_KEY"),
    "fal": ("PROJECTDESIGN_FAL_KEY", "FAL_KEY"),
    "replicate": ("PROJECTDESIGN_REPLICATE_TOKEN", "REPLICATE_API_TOKEN"),
    "a1111": ("PROJECTDESIGN_A1111_KEY",),
    "custom_http": ("PROJECTDESIGN_CUSTOM_API_KEY", "PROJECTDESIGN_API_KEY"),
}


def mask_api_key(key: str | None) -> str:
    """Маскирует API-ключ для безопасного отображения в UI и ответах API."""
    raw = str(key or "").strip()
    if not raw:
        return ""
    if len(raw) < 10:
        return "***"
    return f"{raw[:3]}...{raw[-4:]}"


def _empty_store() -> dict[str, Any]:
    return {
        "cache_dir": "",
        "active_profile_id": "",
        "scan_dirs": [],
        "profiles": [],
    }


def load_model_store() -> dict[str, Any]:
    cfg_path = resolve_model_config_path()
    with _STORE_LOCK:
        if not os.path.isfile(cfg_path):
            return _empty_store()
        try:
            with open(cfg_path, "r", encoding="utf-8") as fh:
                loaded = json.load(fh)
            if not isinstance(loaded, dict):
                return _empty_store()
            base = _empty_store()
            base.update(loaded)
            if not isinstance(base.get("profiles"), list):
                base["profiles"] = []
            if not isinstance(base.get("scan_dirs"), list):
                base["scan_dirs"] = []
            return base
        except Exception:
            return _empty_store()


def save_model_store(store: dict[str, Any]) -> None:
    cfg_path = resolve_model_config_path()
    with _STORE_LOCK:
        tmp_path = cfg_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(store, fh, ensure_ascii=False, indent=2)
        os.replace(tmp_path, cfg_path)


def _is_hf_item_cached(hub_dir: str, item: dict[str, Any]) -> bool:
    repo_dir = os.path.join(hub_dir, f"models--{item['repo_id'].replace('/', '--')}")
    if not os.path.isdir(repo_dir):
        return False
    if item.get("type") == "file":
        fn = item.get("filename", "")
        for _r, _d, files in os.walk(repo_dir):
            if fn in files:
                return True
        return False
    if item.get("allow_patterns"):
        has_ip = False
        has_enc = False
        for root, _d, files in os.walk(repo_dir):
            if "ip-adapter-plus_sd15.safetensors" in files:
                has_ip = True
            if "model.safetensors" in files and "image_encoder" in root:
                has_enc = True
        return has_ip and has_enc
    for _r, _d, files in os.walk(repo_dir):
        if any(f.endswith((".safetensors", ".bin", ".pt")) for f in files):
            return True
    return False


def get_preset_statuses(cache_dir: str | None = None) -> list[dict[str, Any]]:
    base_dir = cache_dir or resolve_hf_cache_dir()
    hub_dir = os.path.join(base_dir, "hub")
    out: list[dict[str, Any]] = []
    for preset in DOWNLOAD_PRESETS.values():
        items_status = []
        cached_count = 0
        for it in preset["items"]:
            ok = _is_hf_item_cached(hub_dir, it)
            if ok:
                cached_count += 1
            items_status.append({
                "label": it["label"],
                "repo_id": it["repo_id"],
                "cached": ok,
            })
        out.append({
            "id": preset["id"],
            "title": preset["title"],
            "description": preset["description"],
            "approx_gb": preset["approx_gb"],
            "recommended": preset["recommended"],
            "cached_count": cached_count,
            "total_count": len(items_status),
            "installed": cached_count == len(items_status),
            "items": items_status,
        })
    return out


def _detect_arch_from_model_index(index_path: str) -> str:
    try:
        with open(index_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        cls_name = str(data.get("_class_name") or "").lower()
        if "xl" in cls_name or "text_encoder_2" in data:
            return "sdxl"
    except Exception:
        pass
    return "sd15"


def _detect_arch_from_file(path: str) -> str:
    low = os.path.basename(path).lower()
    if any(tok in low for tok in ("sdxl", "xl", "juggernaut", "realvis", "pony", "flux")):
        return "sdxl"
    try:
        size_gb = os.path.getsize(path) / (1024.0 ** 3)
        if size_gb >= 4.2:
            return "sdxl"
    except OSError:
        pass
    return "sd15"


def _dir_size_mb(folder: str) -> float:
    total = 0
    try:
        for root, _dirs, files in os.walk(folder):
            for fn in files:
                try:
                    total += os.path.getsize(os.path.join(root, fn))
                except OSError:
                    pass
    except OSError:
        pass
    return round(total / (1024.0 ** 2), 1)


def _has_model_weights(folder: str) -> bool:
    """Проверяет, есть ли внутри папки хотя бы один непустой файл весов модели."""
    try:
        for _root, _dirs, files in os.walk(folder, followlinks=True):
            for fn in files:
                if not fn.lower().endswith((".safetensors", ".bin", ".pt", ".ckpt")):
                    continue
                full_p = os.path.join(_root, fn)
                try:
                    if os.path.getsize(full_p) > 0:
                        return True
                except OSError:
                    continue
    except OSError:
        pass
    return False


def discover_local_models(cache_dir: str | None = None, extra_dirs: list[str] | None = None) -> list[dict[str, Any]]:
    """Сканирует кэш HF и пользовательские папки на установленные Diffusers/.safetensors/.ckpt модели."""
    base_dir = cache_dir or resolve_hf_cache_dir()
    hub_dir = os.path.join(base_dir, "hub")
    store = load_model_store()
    found: list[dict[str, Any]] = []
    seen_refs: set[str] = set()

    # 1. Сканируем HF_HOME/hub/models--*
    if os.path.isdir(hub_dir):
        for entry in sorted(os.listdir(hub_dir)):
            if not entry.startswith("models--"):
                continue
            repo_id = entry[len("models--"):].replace("--", "/", 1)
            low_repo = repo_id.lower()
            if any(tok in low_repo for tok in _AUX_REPO_TOKENS):
                continue
            snaps_dir = os.path.join(hub_dir, entry, "snapshots")
            if not os.path.isdir(snaps_dir):
                continue
            for snap_name in sorted(os.listdir(snaps_dir)):
                snap_path = os.path.join(snaps_dir, snap_name)
                idx_file = os.path.join(snap_path, "model_index.json")
                if os.path.isfile(idx_file):
                    if repo_id in seen_refs:
                        break
                    seen_refs.add(repo_id)
                    arch = _detect_arch_from_model_index(idx_file)
                    has_weights = _has_model_weights(snap_path)
                    size_mb = _dir_size_mb(os.path.join(hub_dir, entry))
                    found.append({
                        "id": f"hf:{repo_id}",
                        "name": repo_id.split("/")[-1],
                        "source_type": "hf_cache",
                        "path_or_repo": repo_id,
                        "engine_arch": arch,
                        "size_mb": size_mb,
                        "cached": has_weights,
                        "incomplete": not has_weights,
                    })
                    break

    # 2. Сканируем пользовательские папки (глубина до 2)
    dirs_to_scan: list[str] = []
    for d in list(store.get("scan_dirs") or []) + list(extra_dirs or []):
        d_clean = str(d or "").strip()
        if d_clean and os.path.isdir(d_clean):
            abs_d = os.path.abspath(d_clean)
            if abs_d not in dirs_to_scan:
                dirs_to_scan.append(abs_d)

    for root_dir in dirs_to_scan:
        root_depth = root_dir.rstrip(os.sep).count(os.sep)
        for cur_root, subdirs, files in os.walk(root_dir):
            cur_depth = cur_root.rstrip(os.sep).count(os.sep) - root_depth
            if cur_depth > 2:
                subdirs[:] = []
                continue
            if "model_index.json" in files:
                abs_folder = os.path.abspath(cur_root)
                norm_key = os.path.normcase(abs_folder)
                if norm_key not in seen_refs:
                    seen_refs.add(norm_key)
                    has_weights = _has_model_weights(abs_folder)
                    found.append({
                        "id": f"dir:{abs_folder}",
                        "name": os.path.basename(abs_folder),
                        "source_type": "diffusers_dir",
                        "path_or_repo": abs_folder,
                        "engine_arch": _detect_arch_from_model_index(os.path.join(abs_folder, "model_index.json")),
                        "size_mb": _dir_size_mb(abs_folder),
                        "cached": has_weights,
                        "incomplete": not has_weights,
                    })
                subdirs[:] = []
                continue
            for fn in sorted(files):
                if not fn.lower().endswith((".safetensors", ".ckpt")):
                    continue
                full_p = os.path.abspath(os.path.join(cur_root, fn))
                try:
                    size_mb = round(os.path.getsize(full_p) / (1024.0 ** 2), 1)
                except OSError:
                    continue
                # Игнорируем мелкие LoRA/ControlNet/VAE при сканировании общих папок
                if size_mb < 50.0:
                    continue
                norm_key = os.path.normcase(full_p)
                if norm_key in seen_refs:
                    continue
                seen_refs.add(norm_key)
                found.append({
                    "id": f"file:{full_p}",
                    "name": os.path.splitext(fn)[0],
                    "source_type": "single_file",
                    "path_or_repo": full_p,
                    "engine_arch": _detect_arch_from_file(full_p),
                    "size_mb": size_mb,
                    "cached": True,
                    "incomplete": False,
                })
    found.sort(key=lambda m: (1 if m.get("incomplete") else 0, str(m.get("name") or "").lower()))
    return found


def add_scan_dir(folder: str) -> list[str]:
    clean = os.path.abspath(str(folder or "").strip())
    if not os.path.isdir(clean):
        raise ValueError(f"Папка не найдена: {clean}")
    store = load_model_store()
    dirs = [os.path.abspath(d) for d in store.get("scan_dirs") or [] if d]
    if not any(os.path.normcase(d) == os.path.normcase(clean) for d in dirs):
        dirs.append(clean)
        store["scan_dirs"] = dirs
        save_model_store(store)
    return dirs


def _public_profile(p: dict[str, Any]) -> dict[str, Any]:
    out = dict(p)
    raw_key = str(out.pop("api_key", "") or "")
    out["has_api_key"] = bool(raw_key)
    out["api_key_masked"] = mask_api_key(raw_key)
    return out


def upsert_profile(payload: dict[str, Any]) -> dict[str, Any]:
    store = load_model_store()
    profiles: list[dict[str, Any]] = list(store.get("profiles") or [])
    pid = str(payload.get("id") or "").strip() or f"prof_{uuid.uuid4().hex[:10]}"
    existing_idx = next((i for i, p in enumerate(profiles) if p.get("id") == pid), None)
    existing = profiles[existing_idx] if existing_idx is not None else {}

    kind = str(payload.get("kind") or existing.get("kind") or "local").strip().lower()
    if kind not in ("local", "api"):
        raise ValueError("Поле kind должно быть 'local' или 'api'")

    name = str(payload.get("name") or existing.get("name") or "").strip()
    if not name:
        raise ValueError("Укажите название профиля модели")

    entry: dict[str, Any] = {
        "id": pid,
        "name": name[:80],
        "kind": kind,
        "engine_arch": str(payload.get("engine_arch") or existing.get("engine_arch") or "sd15").strip().lower(),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if entry["engine_arch"] not in ("sd15", "sdxl", "sdxl_turbo"):
        entry["engine_arch"] = "sd15"

    if kind == "local":
        model_path = str(payload.get("model_path") or existing.get("model_path") or "").strip()
        if not model_path:
            raise ValueError("Укажите путь к файлу/папке модели или Hugging Face repo_id")
        entry["model_path"] = model_path
        entry["source_type"] = str(payload.get("source_type") or (
            "single_file" if model_path.lower().endswith((".safetensors", ".ckpt"))
            else ("diffusers_dir" if os.path.isdir(model_path) else "hf_repo")
        ))
    else:
        provider = str(payload.get("provider") or existing.get("provider") or "openai_compatible").strip().lower()
        if provider not in ("openai_compatible", "fal", "replicate", "a1111", "custom_http"):
            raise ValueError(f"Неизвестный API-провайдер: {provider}")
        base_url = str(payload.get("base_url") or existing.get("base_url") or "").strip()
        model_name = str(payload.get("model_name") or existing.get("model_name") or "").strip()
        raw_key = payload.get("api_key")
        if raw_key is not None and str(raw_key).strip() != "":
            api_key = str(raw_key).strip()
        else:
            api_key = str(existing.get("api_key") or "")
        entry.update({
            "provider": provider,
            "base_url": base_url,
            "model_name": model_name,
            "api_key": api_key,
        })

    if existing_idx is not None:
        profiles[existing_idx] = entry
    else:
        profiles.append(entry)
    store["profiles"] = profiles
    if payload.get("set_active"):
        store["active_profile_id"] = pid
    save_model_store(store)
    return _public_profile(entry)


def delete_profile(profile_id: str) -> bool:
    store = load_model_store()
    profiles = list(store.get("profiles") or [])
    new_profiles = [p for p in profiles if p.get("id") != profile_id]
    if len(new_profiles) == len(profiles):
        return False
    store["profiles"] = new_profiles
    if store.get("active_profile_id") == profile_id:
        store["active_profile_id"] = ""
    save_model_store(store)
    return True


def set_active_profile(profile_id: str | None) -> str:
    pid = str(profile_id or "").strip()
    store = load_model_store()
    if pid:
        found = any(p.get("id") == pid for p in (store.get("profiles") or []))
        if not found and not pid.startswith("builtin:"):
            raise ValueError(f"Профиль модели не найден: {pid}")
    store["active_profile_id"] = pid
    save_model_store(store)
    return pid


def _env_fallback_api_key(provider: str) -> str:
    for env_name in _ENV_KEY_BY_PROVIDER.get(provider, ()):
        val = os.getenv(env_name, "").strip()
        if val:
            return val
    return ""


def resolve_model_execution_spec(
    profile_id: str | None = None,
    custom_model_path: str | None = None,
    engine: str = "sd15",
    sdxl_model: str = "realvis",
    api_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Возвращает внутреннее описание запуска модели (включая API-ключ для backend-выполнения)."""
    if isinstance(api_override, dict) and api_override.get("provider"):
        prov = str(api_override.get("provider")).strip().lower()
        key = str(api_override.get("api_key") or "").strip() or _env_fallback_api_key(prov)
        return {
            "kind": "api",
            "profile_id": "",
            "label": f"API • {api_override.get('model_name') or prov}",
            "api_config": {
                "provider": prov,
                "base_url": str(api_override.get("base_url") or "").strip(),
                "model_name": str(api_override.get("model_name") or "").strip(),
                "api_key": key,
            },
        }

    store = load_model_store()
    eff_pid = str(profile_id if profile_id is not None else store.get("active_profile_id") or "").strip()
    if custom_model_path and str(custom_model_path).strip():
        cp = str(custom_model_path).strip()
        return {
            "kind": "local",
            "profile_id": eff_pid,
            "engine": engine,
            "custom_model_path": cp,
            "sdxl_model": cp if engine in ("sdxl", "sdxl_turbo") else sdxl_model,
            "label": f"Локально • {os.path.basename(cp)}",
        }

    if eff_pid and not eff_pid.startswith("builtin:"):
        prof = next((p for p in (store.get("profiles") or []) if p.get("id") == eff_pid), None)
        if prof is not None:
            if prof.get("kind") == "api":
                prov = str(prof.get("provider") or "openai_compatible")
                key = str(prof.get("api_key") or "").strip() or _env_fallback_api_key(prov)
                return {
                    "kind": "api",
                    "profile_id": eff_pid,
                    "label": f"API • {prof.get('name') or prof.get('model_name') or prov}",
                    "api_config": {
                        "provider": prov,
                        "base_url": str(prof.get("base_url") or "").strip(),
                        "model_name": str(prof.get("model_name") or "").strip(),
                        "api_key": key,
                    },
                }
            mpath = str(prof.get("model_path") or "").strip()
            arch = str(prof.get("engine_arch") or engine or "sd15")
            return {
                "kind": "local",
                "profile_id": eff_pid,
                "engine": arch,
                "custom_model_path": mpath,
                "sdxl_model": mpath if arch in ("sdxl", "sdxl_turbo") else sdxl_model,
                "label": f"Локально • {prof.get('name')}",
            }

    return {
        "kind": "local",
        "profile_id": eff_pid,
        "engine": engine,
        "custom_model_path": None,
        "sdxl_model": sdxl_model,
        "label": "SD 1.5 • epiCRealism" if engine == "sd15" else f"{engine.upper()} • {sdxl_model}",
    }


class ModelDownloadManager:
    """Фоновый менеджер загрузки заготовленных пресетов моделей с отменой и статусом."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._status: dict[str, Any] = {
            "active": False,
            "preset_id": "",
            "phase": "Готов к загрузке",
            "done": 0,
            "total": 0,
            "percent": 0,
            "error": "",
            "finished_ok": False,
        }

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._status)

    def cancel(self) -> dict[str, Any]:
        self._cancel_event.set()
        with self._lock:
            if self._status["active"]:
                self._status["phase"] = "Остановка загрузки..."
            return dict(self._status)

    def start_download(self, preset_id: str) -> dict[str, Any]:
        preset = DOWNLOAD_PRESETS.get(preset_id)
        if preset is None:
            raise ValueError(f"Неизвестный набор моделей: {preset_id}")

        with self._lock:
            if self._status["active"] and self._thread is not None and self._thread.is_alive():
                raise RuntimeError("Загрузка моделей уже выполняется")
            self._cancel_event.clear()
            items = list(preset["items"])
            self._status = {
                "active": True,
                "preset_id": preset_id,
                "phase": f"Подготовка загрузки «{preset['title']}»...",
                "done": 0,
                "total": len(items),
                "percent": 2,
                "error": "",
                "finished_ok": False,
            }

        def _worker() -> None:
            try:
                from huggingface_hub import hf_hub_download, snapshot_download

                cache_root = resolve_hf_cache_dir()
                hub_dir = os.path.join(cache_root, "hub")
                os.makedirs(hub_dir, exist_ok=True)
                total = len(items)

                for idx, it in enumerate(items):
                    if self._cancel_event.is_set():
                        raise InterruptedError("Загрузка отменена пользователем")
                    with self._lock:
                        self._status["phase"] = f"Скачивание ({idx + 1}/{total}): {it['label']}"
                        self._status["done"] = idx
                        self._status["percent"] = max(4, int(100 * idx / max(1, total)))
                    if it.get("type") == "file":
                        hf_hub_download(
                            repo_id=it["repo_id"],
                            filename=it["filename"],
                            cache_dir=hub_dir,
                        )
                    else:
                        kw: dict[str, Any] = {"cache_dir": hub_dir}
                        if it.get("allow_patterns"):
                            kw["allow_patterns"] = it["allow_patterns"]
                        snapshot_download(repo_id=it["repo_id"], **kw)

                with self._lock:
                    self._status = {
                        "active": False,
                        "preset_id": preset_id,
                        "phase": "Загрузка завершена",
                        "done": total,
                        "total": total,
                        "percent": 100,
                        "error": "",
                        "finished_ok": True,
                    }
            except InterruptedError as exc:
                with self._lock:
                    self._status.update({
                        "active": False,
                        "phase": str(exc),
                        "error": "",
                        "finished_ok": False,
                    })
            except Exception as exc:
                with self._lock:
                    self._status.update({
                        "active": False,
                        "phase": "Ошибка загрузки",
                        "error": str(exc)[:300],
                        "finished_ok": False,
                    })

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()
        return self.get_status()


DOWNLOAD_MANAGER = ModelDownloadManager()


def get_public_catalog(cache_dir: str | None = None) -> dict[str, Any]:
    """Полный безопасный каталог моделей для фронтенда (все API-ключи замаскированы)."""
    cache_info = get_cache_dir_info()
    eff_cache = cache_dir or cache_info["cache_dir"]
    store = load_model_store()
    presets = get_preset_statuses(eff_cache)
    discovered = discover_local_models(eff_cache)
    pub_profiles = [_public_profile(p) for p in (store.get("profiles") or [])]

    sd15_preset = next((p for p in presets if p["id"] == "sd15_core"), None)
    sd15_installed = bool(sd15_preset and sd15_preset["installed"])
    has_complete_discovered = any(not m.get("incomplete") for m in discovered)
    needs_setup = (not sd15_installed) and (not pub_profiles) and (not has_complete_discovered)

    active_pid = str(store.get("active_profile_id") or "")
    if active_pid and not active_pid.startswith("builtin:"):
        if not any(p["id"] == active_pid for p in pub_profiles):
            active_pid = ""

    return {
        "cache_dir_info": cache_info,
        "builtins": BUILTIN_MODELS,
        "discovered_local": discovered,
        "profiles": pub_profiles,
        "active_profile_id": active_pid,
        "presets": presets,
        "needs_setup": needs_setup,
        "download_status": DOWNLOAD_MANAGER.get_status(),
        "scan_dirs": list(store.get("scan_dirs") or []),
    }
