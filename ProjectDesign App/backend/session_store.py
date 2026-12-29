"""Менеджер сессий, сохранённых сидов и локальных медиафайлов для ProjectDesign App."""
import json
import os
import re
import shutil
import sys
import threading
import time
import uuid
from typing import Any
from PIL import Image

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(APP_DIR)


def _resolve_writable_data_root() -> str:
    """В собранном .exe (Program Files) хранит сессии и сиды в %LocalAppData%\\ProjectDesignApp."""
    if getattr(sys, "frozen", False):
        local_app = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        root = os.path.join(local_app, "ProjectDesignApp")
        os.makedirs(root, exist_ok=True)
        return root
    return REPO_ROOT


if getattr(sys, "frozen", False):
    _DATA_ROOT = _resolve_writable_data_root()
    MEDIA_ROOT = os.path.join(_DATA_ROOT, "runtime_media")
    SAVED_PROJECTS_ROOT = os.path.join(_DATA_ROOT, "saved_projects")
    SAVED_SEEDS_FILE = os.path.join(_DATA_ROOT, "saved_seeds.json")
else:
    MEDIA_ROOT = os.path.join(APP_DIR, "runtime_media")
    SAVED_PROJECTS_ROOT = os.path.join(APP_DIR, "saved_projects")
    SAVED_SEEDS_FILE = os.path.join(REPO_ROOT, "saved_seeds.json")


def load_saved_seeds(path: str = SAVED_SEEDS_FILE) -> list[dict]:
    """Загружает сохранённые сиды проекта с диска."""
    try:
        if not os.path.isfile(path):
            return []
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_seed_entry(seed_val: int, note: str = "", path: str = SAVED_SEEDS_FILE) -> list[dict]:
    """Сохраняет Seed с заметкой на диск (без дубликатов)."""
    seeds = [s for s in load_saved_seeds(path) if int(s.get("seed", -1)) != int(seed_val)]
    seeds.insert(0, {"seed": int(seed_val), "note": (note or "").strip() or f"Seed #{int(seed_val)}"})
    with open(path, "w", encoding="utf-8") as f:
        json.dump(seeds[:30], f, ensure_ascii=False, indent=2)
    return seeds[:30]


def delete_seed_entry(seed_val: int, path: str = SAVED_SEEDS_FILE) -> list[dict]:
    """Удаляет Seed из списка сохранённых."""
    seeds = [s for s in load_saved_seeds(path) if int(s.get("seed", -1)) != int(seed_val)]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(seeds, f, ensure_ascii=False, indent=2)
    return seeds


class SessionStore:
    """Потокобезопасное хранилище активных дизайнерских сессий."""

    def __init__(self, media_root: str = MEDIA_ROOT, projects_root: str = SAVED_PROJECTS_ROOT):
        self._lock = threading.Lock()
        self._sessions: dict[str, dict[str, Any]] = {}
        self.media_root = os.path.abspath(media_root)
        self.projects_root = os.path.abspath(projects_root)
        os.makedirs(self.media_root, exist_ok=True)
        os.makedirs(self.projects_root, exist_ok=True)

    def create_session(self, initial_config: dict[str, Any] | None = None) -> dict[str, Any]:
        sid = uuid.uuid4().hex[:12]
        session_dir = os.path.join(self.media_root, sid)
        os.makedirs(session_dir, exist_ok=True)
        session = {
            "session_id": sid,
            "created_at": time.time(),
            "media_dir": session_dir,
            "config": dict(initial_config or {}),
            "source_media": [],
            "cv_summary": None,
            "plan": None,
            "variants": {},
            "layout_variants": {},
            "active_variant_style": None,
            "active_3d_source": "photo",
            "layout_3d": None,
            "regen_version": 1,
            "undo_stack": [],
        }
        with self._lock:
            self._sessions[sid] = session
        return session

    def get_session(self, sid: str) -> dict[str, Any] | None:
        with self._lock:
            return self._sessions.get(sid)

    def save_pil_image(self, sid: str, filename: str, image: Image.Image) -> str:
        """Сохраняет PIL.Image в каталог сессии и возвращает URL для API."""
        session = self.get_session(sid)
        if session is None:
            raise KeyError(f"Session not found: {sid}")
        safe_name = os.path.basename(filename)
        out_path = os.path.join(session["media_dir"], safe_name)
        ext = os.path.splitext(safe_name)[1].lower()
        rgb = image.convert("RGB")
        if ext in (".jpg", ".jpeg"):
            rgb.save(out_path, format="JPEG", quality=95)
        else:
            rgb.save(out_path, format="PNG", compress_level=1)
        ver = session.get("regen_version", 1)
        return f"/api/media/{sid}/{safe_name}?v={ver}"

    def resolve_media_path(self, sid: str, filename: str) -> str | None:
        """Безопасно проверяет путь к файлу сессии без возможности directory traversal."""
        session = self.get_session(sid)
        if session is None:
            return None
        base_dir = os.path.realpath(session["media_dir"])
        target = os.path.realpath(os.path.join(base_dir, filename))
        if not target.startswith(base_dir + os.sep):
            return None
        if not os.path.isfile(target):
            return None
        return target

    def cleanup_old_sessions(self, max_age_hours: float = 48.0, max_keep: int = 15) -> int:
        """Удаляет устаревшие или лишние каталоги runtime_media (кроме активных сессий)."""
        if not os.path.isdir(self.media_root):
            return 0
        cutoff = time.time() - max(1.0, float(max_age_hours)) * 3600.0
        with self._lock:
            active_ids = set(self._sessions.keys())
        removed = 0
        try:
            candidates = []
            for name in os.listdir(self.media_root):
                if name in active_ids:
                    continue
                full = os.path.join(self.media_root, name)
                if not os.path.isdir(full):
                    continue
                try:
                    mtime = os.path.getmtime(full)
                    candidates.append((mtime, full))
                except Exception:
                    pass
            candidates.sort(key=lambda x: x[0], reverse=True)
            for idx, (mtime, full) in enumerate(candidates):
                if mtime < cutoff or (max_keep > 0 and idx >= max_keep):
                    try:
                        shutil.rmtree(full, ignore_errors=True)
                        removed += 1
                    except Exception:
                        pass
        except Exception:
            pass
        return removed

    def _resolve_project_dir(self, project_id: str, projects_root: str | None = None) -> str | None:
        """Безопасно проверяет путь к сохранённому проекту без directory traversal."""
        pid = str(project_id or "").strip()
        if not pid or not re.fullmatch(r"[A-Za-z0-9_-]{3,80}", pid):
            return None
        root = os.path.realpath(projects_root or self.projects_root)
        target = os.path.realpath(os.path.join(root, pid))
        if not target.startswith(root + os.sep):
            return None
        return target

    @staticmethod
    def _filename_from_url(url: str | None) -> str:
        if not url:
            return ""
        clean = str(url).split("?", 1)[0]
        return os.path.basename(clean)

    @staticmethod
    def _copy_if_exists(src_dir: str, dst_dir: str, filename: str) -> bool:
        if not filename:
            return False
        safe = os.path.basename(filename)
        src = os.path.join(src_dir, safe)
        if os.path.isfile(src):
            os.makedirs(dst_dir, exist_ok=True)
            dst = os.path.join(dst_dir, safe)
            if os.path.realpath(src) != os.path.realpath(dst):
                shutil.copy2(src, dst)
            return True
        return False

    @staticmethod
    def _load_pil(media_dir: str, filename: str) -> Image.Image | None:
        if not filename:
            return None
        fp = os.path.join(media_dir, os.path.basename(filename))
        if not os.path.isfile(fp):
            return None
        try:
            with Image.open(fp) as im:
                return im.convert("RGB")
        except Exception:
            return None

    @staticmethod
    def _save_pil_copy(dst_dir: str, filename: str, image: Any) -> str:
        if image is None or not hasattr(image, "convert"):
            return ""
        safe = os.path.basename(filename)
        os.makedirs(dst_dir, exist_ok=True)
        out = os.path.join(dst_dir, safe)
        rgb = image.convert("RGB")
        ext = os.path.splitext(safe)[1].lower()
        if ext in (".jpg", ".jpeg"):
            rgb.save(out, format="JPEG", quality=95)
        else:
            rgb.save(out, format="PNG", compress_level=1)
        return safe

    def _serialize_variant_map_for_disk(self, var_map: dict[str, Any], src_dir: str, dst_media: str, prefix: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for s_idx, (st_name, entry) in enumerate((var_map or {}).items()):
            if not isinstance(entry, dict):
                continue
            views_meta = []
            for v_i, v in enumerate(entry.get("views") or []):
                if not isinstance(v, dict):
                    continue
                img_fn = self._filename_from_url(v.get("image_url")) or f"{prefix}_{s_idx}_v{v_i}.png"
                if not self._copy_if_exists(src_dir, dst_media, img_fn) and v.get("image") is not None:
                    img_fn = self._save_pil_copy(dst_media, img_fn, v.get("image"))
                bef_fn = self._filename_from_url(v.get("before_url")) or ""
                if bef_fn:
                    self._copy_if_exists(src_dir, dst_media, bef_fn)
                elif v.get("before") is not None:
                    bef_fn = self._save_pil_copy(dst_media, f"{prefix}_{s_idx}_before_{v_i}.png", v.get("before"))
                views_meta.append({
                    "view_idx": int(v.get("view_idx", v_i)),
                    "filename": img_fn,
                    "before_filename": bef_fn,
                    "prompt_en": v.get("prompt_en"),
                    "negative_en": v.get("negative_en"),
                    "seed": v.get("seed"),
                    "camera_pose": v.get("camera_pose"),
                })

            main_fn = self._filename_from_url(entry.get("image_url")) or (views_meta[0]["filename"] if views_meta else f"{prefix}_{s_idx}_main.png")
            if not self._copy_if_exists(src_dir, dst_media, main_fn) and entry.get("image") is not None:
                main_fn = self._save_pil_copy(dst_media, main_fn, entry.get("image"))
            before_fn = self._filename_from_url(entry.get("before_url")) or (views_meta[0]["before_filename"] if views_meta else "")
            if before_fn:
                self._copy_if_exists(src_dir, dst_media, before_fn)
            elif entry.get("before") is not None:
                before_fn = self._save_pil_copy(dst_media, f"{prefix}_{s_idx}_before.png", entry.get("before"))

            baked_meta = {}
            for pk, purl in (entry.get("baked_planes") or {}).items():
                pfn = self._filename_from_url(purl)
                if pfn and self._copy_if_exists(src_dir, dst_media, pfn):
                    baked_meta[pk] = pfn

            out[st_name] = {
                "style": st_name,
                "filename": main_fn,
                "before_filename": before_fn,
                "prompt_en": entry.get("prompt_en"),
                "negative_en": entry.get("negative_en"),
                "elapsed": float(entry.get("elapsed") or 0.0),
                "inspection": entry.get("inspection"),
                "layout_3d_rendered": bool(entry.get("layout_3d_rendered")),
                "baked_planes": baked_meta,
                "views": views_meta,
            }
        return out

    def save_project_to_disk(self, sid: str, title: str = "", projects_root: str | None = None) -> dict[str, Any]:
        """Явно сохраняет проект (конфиг, техсцену, варианты, каталог ракурсов, коллажи) на диск."""
        session = self.get_session(sid)
        if session is None:
            raise KeyError(f"Session not found: {sid}")

        root = os.path.abspath(projects_root or self.projects_root)
        os.makedirs(root, exist_ok=True)
        existing_pid = session.get("saved_project_id")
        if existing_pid and re.fullmatch(r"[A-Za-z0-9_-]{3,80}", str(existing_pid)):
            pid = str(existing_pid)
        else:
            pid = f"proj_{time.strftime('%Y%m%d_%H%M%S')}_{sid[:6]}"

        proj_dir = self._resolve_project_dir(pid, projects_root=root)
        if proj_dir is None:
            raise ValueError("Некорректный идентификатор проекта")
        dst_media = os.path.join(proj_dir, "media")
        os.makedirs(dst_media, exist_ok=True)
        src_media_dir = session["media_dir"]

        cfg = dict(session.get("config") or {})
        clean_title = (
            str(title or "").strip()
            or str(session.get("saved_project_title") or "").strip()
            or f"{cfg.get('room_type', 'Интерьер')} • {session.get('active_variant_style') or 'Черновик'}"
        )[:120]

        src_meta = []
        for idx, m in enumerate(session.get("source_media") or []):
            fn = str(m.get("filename") or f"source_photo_{idx}.png")
            if not self._copy_if_exists(src_media_dir, dst_media, fn) and m.get("pil") is not None:
                fn = self._save_pil_copy(dst_media, fn, m.get("pil"))
            src_meta.append({
                "idx": int(m.get("idx", idx)),
                "filename": fn,
                "source_type": m.get("source_type", "photo"),
                "width": m.get("width"),
                "height": m.get("height"),
                "sharpness": m.get("sharpness"),
                "angle_hint": m.get("angle_hint"),
                "cv_info": m.get("cv_info"),
            })

        variants_meta = self._serialize_variant_map_for_disk(session.get("variants") or {}, src_media_dir, dst_media, "var")
        layout_variants_meta = self._serialize_variant_map_for_disk(session.get("layout_variants") or {}, src_media_dir, dst_media, "lvar")

        gallery_meta: dict[str, list[dict[str, Any]]] = {}
        gallery_count = 0
        for st_name, shots in (session.get("layout_gallery") or {}).items():
            g_out = []
            for sh_i, sh in enumerate(shots or []):
                fn = str(sh.get("filename") or self._filename_from_url(sh.get("image_url")) or f"shot_{sh_i}.png")
                if not self._copy_if_exists(src_media_dir, dst_media, fn) and sh.get("image") is not None:
                    fn = self._save_pil_copy(dst_media, fn, sh.get("image"))
                prev_fn = str(sh.get("preview_filename") or self._filename_from_url(sh.get("preview_url")) or "")
                if prev_fn:
                    self._copy_if_exists(src_media_dir, dst_media, prev_fn)
                g_out.append({
                    "id": sh.get("id"),
                    "index": int(sh.get("index", sh_i + 1)),
                    "label": sh.get("label") or f"Ракурс {sh_i + 1}",
                    "note": sh.get("note") or "",
                    "include_in_pdf": bool(sh.get("include_in_pdf", True)),
                    "style": st_name,
                    "filename": fn,
                    "preview_filename": prev_fn,
                    "camera_pose": sh.get("camera_pose"),
                    "seed": sh.get("seed"),
                    "ts": sh.get("ts"),
                    "engine": sh.get("engine"),
                    "sdxl_model": sh.get("sdxl_model"),
                    "is_hires": bool(sh.get("is_hires", False)),
                    "prompt_en": sh.get("prompt_en"),
                    "negative_en": sh.get("negative_en"),
                    "custom_prompt": sh.get("custom_prompt") or "",
                    "gen_style": sh.get("gen_style") or st_name,
                    "style_fingerprint": sh.get("style_fingerprint"),
                })
                gallery_count += 1
            gallery_meta[st_name] = g_out

        collages_meta = []
        for c_i, col in enumerate(session.get("layout_collages") or []):
            cfn = str(col.get("filename") or self._filename_from_url(col.get("image_url")) or f"collage_{c_i}.png")
            if not self._copy_if_exists(src_media_dir, dst_media, cfn) and col.get("image") is not None:
                cfn = self._save_pil_copy(dst_media, cfn, col.get("image"))
            collages_meta.append({
                "id": col.get("id"),
                "label": col.get("label") or f"Коллаж {c_i + 1}",
                "template": col.get("template") or "auto",
                "theme": col.get("theme") or "light",
                "filename": cfn,
                "shot_ids": list(col.get("shot_ids") or []),
                "ts": col.get("ts"),
                "size": col.get("size"),
            })

        saved_at = time.strftime("%Y-%m-%d %H:%M:%S")
        meta = {
            "project_id": pid,
            "title": clean_title,
            "saved_at": saved_at,
            "source_sid": sid,
            "config": cfg,
            "cv_summary": session.get("cv_summary"),
            "plan": session.get("plan"),
            "layout_3d": session.get("layout_3d"),
            "active_variant_style": session.get("active_variant_style"),
            "active_3d_source": session.get("active_3d_source", "photo"),
            "layout_gallery_ref": dict(session.get("layout_gallery_ref") or {}),
            "catalogs": {
                cid: {
                    "id": c.get("id", cid),
                    "name": c.get("name", "Каталог"),
                    "style": c.get("style", ""),
                    "reference_shot_id": c.get("reference_shot_id"),
                    "shot_ids": list(c.get("shot_ids") or []),
                }
                for cid, c in (session.get("catalogs") or {}).items()
                if isinstance(c, dict)
            },
            "active_catalog_id": session.get("active_catalog_id"),
            "custom_estimate_rows": session.get("custom_estimate_rows"),
            "pdf_options": dict(session.get("pdf_options") or {}),
            "source_media": src_meta,
            "variants": variants_meta,
            "layout_variants": layout_variants_meta,
            "layout_gallery": gallery_meta,
            "layout_collages": collages_meta,
        }
        meta_path = os.path.join(proj_dir, "project_meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        session["saved_project_id"] = pid
        session["saved_project_title"] = clean_title
        session["last_saved_at"] = saved_at

        w_m = float(cfg.get("width_m", 3.0) or 3.0)
        l_m = float(cfg.get("length_m", 4.0) or 4.0)
        return {
            "project_id": pid,
            "title": clean_title,
            "saved_at": saved_at,
            "room_type": cfg.get("room_type", ""),
            "style": session.get("active_variant_style") or "",
            "area": round(w_m * l_m, 2),
            "gallery_count": gallery_count,
            "views_count": sum(len(v.get("views") or []) for v in variants_meta.values()),
            "collages_count": len(collages_meta),
        }

    def list_saved_projects(self, projects_root: str | None = None) -> list[dict[str, Any]]:
        """Возвращает список проектов, явно сохранённых на диск."""
        root = os.path.abspath(projects_root or self.projects_root)
        if not os.path.isdir(root):
            return []
        items: list[dict[str, Any]] = []
        for name in os.listdir(root):
            meta_path = os.path.join(root, name, "project_meta.json")
            if not os.path.isfile(meta_path):
                continue
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                cfg = meta.get("config") or {}
                w_m = float(cfg.get("width_m", 3.0) or 3.0)
                l_m = float(cfg.get("length_m", 4.0) or 4.0)
                g_map = meta.get("layout_gallery") or {}
                v_map = meta.get("variants") or {}
                items.append({
                    "project_id": meta.get("project_id") or name,
                    "title": meta.get("title") or name,
                    "saved_at": meta.get("saved_at") or "",
                    "room_type": cfg.get("room_type", ""),
                    "style": meta.get("active_variant_style") or "",
                    "area": round(w_m * l_m, 2),
                    "gallery_count": sum(len(v or []) for v in g_map.values()),
                    "views_count": sum(len((v or {}).get("views") or []) for v in v_map.values()),
                    "collages_count": len(meta.get("layout_collages") or []),
                })
            except Exception:
                continue
        items.sort(key=lambda x: str(x.get("saved_at") or ""), reverse=True)
        return items

    def _restore_variant_map_from_disk(self, var_meta: dict[str, Any], media_dir: str, sid: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for st_name, entry in (var_meta or {}).items():
            if not isinstance(entry, dict):
                continue
            main_fn = str(entry.get("filename") or "")
            main_img = self._load_pil(media_dir, main_fn)
            bef_fn = str(entry.get("before_filename") or "")
            bef_img = self._load_pil(media_dir, bef_fn) if bef_fn else None
            views = []
            for v in entry.get("views") or []:
                vfn = str(v.get("filename") or "")
                vimg = self._load_pil(media_dir, vfn)
                if vimg is None:
                    continue
                vbfn = str(v.get("before_filename") or "")
                vbimg = self._load_pil(media_dir, vbfn) if vbfn else None
                views.append({
                    "view_idx": int(v.get("view_idx", len(views))),
                    "image": vimg,
                    "image_url": f"/api/media/{sid}/{vfn}?v=1",
                    "before": vbimg,
                    "before_url": f"/api/media/{sid}/{vbfn}?v=1" if vbfn and vbimg is not None else None,
                    "prompt_en": v.get("prompt_en"),
                    "negative_en": v.get("negative_en"),
                    "seed": v.get("seed"),
                    "camera_pose": v.get("camera_pose"),
                })
            if main_img is None and views:
                main_img = views[0]["image"]
            if main_img is None:
                continue
            baked_urls = {}
            for pk, pfn in (entry.get("baked_planes") or {}).items():
                if os.path.isfile(os.path.join(media_dir, os.path.basename(str(pfn)))):
                    baked_urls[pk] = f"/api/media/{sid}/{os.path.basename(str(pfn))}?v=1"
            out[st_name] = {
                "style": st_name,
                "image": main_img,
                "image_url": f"/api/media/{sid}/{main_fn}?v=1" if main_fn else (views[0]["image_url"] if views else ""),
                "before": bef_img,
                "before_url": f"/api/media/{sid}/{bef_fn}?v=1" if bef_fn and bef_img is not None else None,
                "prompt_en": entry.get("prompt_en"),
                "negative_en": entry.get("negative_en"),
                "elapsed": float(entry.get("elapsed") or 0.0),
                "views": views,
                "inspection": entry.get("inspection"),
                "layout_3d_rendered": bool(entry.get("layout_3d_rendered")),
                "baked_planes": baked_urls,
            }
        return out

    def load_project_from_disk(self, project_id: str, projects_root: str | None = None) -> dict[str, Any] | None:
        """Загружает сохранённый проект с диска в новую активную сессию."""
        proj_dir = self._resolve_project_dir(project_id, projects_root=projects_root)
        if proj_dir is None:
            return None
        meta_path = os.path.join(proj_dir, "project_meta.json")
        if not os.path.isfile(meta_path):
            return None
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        session = self.create_session(initial_config=meta.get("config") or {})
        sid = session["session_id"]
        dst_media = session["media_dir"]
        src_media = os.path.join(proj_dir, "media")
        if os.path.isdir(src_media):
            for fn in os.listdir(src_media):
                sfp = os.path.join(src_media, fn)
                if os.path.isfile(sfp):
                    shutil.copy2(sfp, os.path.join(dst_media, fn))

        restored_media = []
        for idx, m in enumerate(meta.get("source_media") or []):
            fn = str(m.get("filename") or "")
            pil = self._load_pil(dst_media, fn)
            if pil is None:
                continue
            restored_media.append({
                "idx": int(m.get("idx", idx)),
                "filename": fn,
                "source_type": m.get("source_type", "photo"),
                "width": m.get("width") or pil.size[0],
                "height": m.get("height") or pil.size[1],
                "sharpness": m.get("sharpness"),
                "angle_hint": m.get("angle_hint"),
                "pil": pil,
                "cv_info": m.get("cv_info"),
            })

        session["source_media"] = restored_media
        session["cv_summary"] = meta.get("cv_summary")
        session["plan"] = meta.get("plan")
        session["layout_3d"] = meta.get("layout_3d")
        session["variants"] = self._restore_variant_map_from_disk(meta.get("variants") or {}, dst_media, sid)
        session["layout_variants"] = self._restore_variant_map_from_disk(meta.get("layout_variants") or {}, dst_media, sid)
        session["active_variant_style"] = meta.get("active_variant_style")
        session["active_3d_source"] = meta.get("active_3d_source", "photo")
        session["layout_gallery_ref"] = dict(meta.get("layout_gallery_ref") or {})
        session["catalogs"] = dict(meta.get("catalogs") or {})
        session["active_catalog_id"] = meta.get("active_catalog_id")
        session["custom_estimate_rows"] = meta.get("custom_estimate_rows")
        session["pdf_options"] = dict(meta.get("pdf_options") or {})

        restored_gallery: dict[str, list[dict[str, Any]]] = {}
        for st_name, shots in (meta.get("layout_gallery") or {}).items():
            g_list = []
            for sh in shots or []:
                fn = str(sh.get("filename") or "")
                img = self._load_pil(dst_media, fn)
                if img is None:
                    continue
                pfn = str(sh.get("preview_filename") or "")
                has_prev = bool(pfn and os.path.isfile(os.path.join(dst_media, os.path.basename(pfn))))
                g_list.append({
                    "id": sh.get("id"),
                    "index": int(sh.get("index", len(g_list) + 1)),
                    "label": sh.get("label") or f"Ракурс {len(g_list) + 1}",
                    "note": sh.get("note") or "",
                    "include_in_pdf": bool(sh.get("include_in_pdf", True)),
                    "style": st_name,
                    "filename": fn,
                    "preview_filename": pfn if has_prev else "",
                    "image": img,
                    "image_url": f"/api/media/{sid}/{fn}?v=1",
                    "preview_url": f"/api/media/{sid}/{pfn}?v=1" if has_prev else "",
                    "camera_pose": sh.get("camera_pose"),
                    "seed": sh.get("seed"),
                    "ts": sh.get("ts"),
                    "engine": sh.get("engine"),
                    "sdxl_model": sh.get("sdxl_model"),
                    "is_hires": bool(sh.get("is_hires", False)),
                    "prompt_en": sh.get("prompt_en"),
                    "negative_en": sh.get("negative_en"),
                    "custom_prompt": sh.get("custom_prompt") or "",
                    "gen_style": sh.get("gen_style") or st_name,
                    "style_fingerprint": sh.get("style_fingerprint"),
                })
            if g_list:
                restored_gallery[st_name] = g_list
        session["layout_gallery"] = restored_gallery

        restored_collages = []
        for col in meta.get("layout_collages") or []:
            cfn = str(col.get("filename") or "")
            cimg = self._load_pil(dst_media, cfn)
            if cimg is None:
                continue
            restored_collages.append({
                "id": col.get("id"),
                "label": col.get("label") or "Коллаж",
                "template": col.get("template") or "auto",
                "theme": col.get("theme") or "light",
                "filename": cfn,
                "image": cimg,
                "image_url": f"/api/media/{sid}/{cfn}?v=1",
                "shot_ids": list(col.get("shot_ids") or []),
                "ts": col.get("ts"),
                "size": list(cimg.size),
            })
        session["layout_collages"] = restored_collages

        session["saved_project_id"] = meta.get("project_id") or project_id
        session["saved_project_title"] = meta.get("title") or project_id
        session["last_saved_at"] = meta.get("saved_at") or ""
        return session

    def delete_saved_project(self, project_id: str, projects_root: str | None = None) -> bool:
        """Удаляет сохранённый проект с диска."""
        proj_dir = self._resolve_project_dir(project_id, projects_root=projects_root)
        if proj_dir is None or not os.path.isdir(proj_dir):
            return False
        shutil.rmtree(proj_dir, ignore_errors=False)
        return True
