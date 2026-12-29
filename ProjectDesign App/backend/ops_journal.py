"""
Сквозной журнал операций (backend + client) и экспорт диагностических архивов (.zip).
Позволяет пользователю видеть все шаги, длительность этапов (VGGT, SDXL, OWL-ViT),
состояние GPU/CPU и одним нажатием выгружать логи вместо скриншотов терминала.
"""
from __future__ import annotations

import datetime as dt
import io
import json
import os
import platform
import threading
import zipfile
from collections import deque
from typing import Any

_LOCK = threading.Lock()
_GLOBAL_LOGS: deque[dict[str, Any]] = deque(maxlen=600)
_SESSION_LOGS: dict[str, deque[dict[str, Any]]] = {}
_SEQ = 0


def _now_iso() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def record_op(
    session_id: str | None,
    stage: str,
    message: str,
    level: str = "info",
    source: str = "backend",
    duration_s: float | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Добавляет запись в кольцевой журнал операций сессии и глобальный журнал."""
    global _SEQ
    lvl = str(level or "info").lower()
    if lvl not in ("info", "warn", "error"):
        lvl = "info"
    with _LOCK:
        _SEQ += 1
        entry: dict[str, Any] = {
            "id": _SEQ,
            "ts": _now_iso(),
            "session_id": session_id or "global",
            "level": lvl,
            "source": str(source or "backend"),
            "stage": str(stage or "system"),
            "message": str(message or "")[:1200],
            "duration_s": round(float(duration_s), 3) if duration_s is not None else None,
            "details": details or {},
        }
        _GLOBAL_LOGS.append(entry)
        if session_id:
            buf = _SESSION_LOGS.get(session_id)
            if buf is None:
                buf = deque(maxlen=400)
                _SESSION_LOGS[session_id] = buf
            buf.append(entry)
        return entry


def get_ops(session_id: str | None, limit: int = 250, level: str | None = None) -> list[dict[str, Any]]:
    """Возвращает последние записи журнала (фильтрует по сессии и уровню при необходимости)."""
    lim = max(1, min(600, int(limit or 250)))
    lvl_filter = str(level).lower() if level and str(level).lower() in ("info", "warn", "error") else None
    with _LOCK:
        if session_id and session_id in _SESSION_LOGS:
            items = list(_SESSION_LOGS[session_id])
        else:
            items = [e for e in _GLOBAL_LOGS if not session_id or e.get("session_id") in (session_id, "global")]
    if lvl_filter:
        items = [e for e in items if e.get("level") == lvl_filter]
    return items[-lim:]


def clear_ops(session_id: str | None) -> int:
    """Очищает журнал операций выбранной сессии."""
    with _LOCK:
        if session_id and session_id in _SESSION_LOGS:
            n = len(_SESSION_LOGS[session_id])
            _SESSION_LOGS[session_id].clear()
            return n
        n = len(_GLOBAL_LOGS)
        _GLOBAL_LOGS.clear()
        return n


def _collect_env_text() -> str:
    lines = [
        f"Generated: {_now_iso()}",
        f"Platform: {platform.platform()}",
        f"Python: {platform.python_version()}",
    ]
    try:
        import torch

        lines.append(f"PyTorch: {torch.__version__}")
        cuda_ok = torch.cuda.is_available()
        lines.append(f"CUDA available: {cuda_ok}")
        if cuda_ok:
            name = torch.cuda.get_device_name(0)
            free_b, total_b = torch.cuda.mem_get_info(0)
            lines.append(
                f"GPU: {name} | Free VRAM: {free_b / (1024 ** 3):.2f} GB / Total: {total_b / (1024 ** 3):.2f} GB"
            )
    except Exception as exc:
        lines.append(f"PyTorch info error: {exc}")
    return "\n".join(lines) + "\n"


def build_logs_zip(
    session_id: str,
    session_dict: dict[str, Any] | None,
    logs_dir: str,
) -> tuple[bytes, str, str]:
    """Упаковывает журнал операций и системную сводку в ZIP-архив и сохраняет копию на диск."""
    os.makedirs(logs_dir, exist_ok=True)
    entries = get_ops(session_id, limit=500)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"projectdesign_logs_{session_id}_{stamp}.zip"
    saved_path = os.path.join(logs_dir, fname)

    readable_lines = []
    for e in entries:
        dur = f" ({e['duration_s']}s)" if e.get("duration_s") is not None else ""
        det = f" | {json.dumps(e['details'], ensure_ascii=False)}" if e.get("details") else ""
        readable_lines.append(
            f"[{e['ts']}] [{e['level'].upper():5}] [{e['source']}/{e['stage']}]{dur} {e['message']}{det}"
        )

    summary: dict[str, Any] = {
        "session_id": session_id,
        "exported_at": _now_iso(),
        "entries_count": len(entries),
        "error_count": sum(1 for e in entries if e.get("level") == "error"),
    }
    if isinstance(session_dict, dict):
        summary["config"] = session_dict.get("config") or {}
        summary["active_variant_style"] = session_dict.get("active_variant_style")
        summary["source_media_count"] = len(session_dict.get("source_media") or [])
        summary["variants"] = list((session_dict.get("variants") or {}).keys())
        summary["layout_variants"] = list((session_dict.get("layout_variants") or {}).keys())

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("operations.log", ("\n".join(readable_lines) + "\n").encode("utf-8"))
        zf.writestr("operations_journal.json", json.dumps(entries, ensure_ascii=False, indent=2).encode("utf-8"))
        zf.writestr("session_summary.json", json.dumps(summary, ensure_ascii=False, indent=2).encode("utf-8"))
        zf.writestr("system_env.txt", _collect_env_text().encode("utf-8"))

    raw_bytes = buf.getvalue()
    with open(saved_path, "wb") as fh:
        fh.write(raw_bytes)
    return raw_bytes, fname, saved_path
