"""
Загрузчик открытых CC0 high-detail 3D-моделей (.glb) и 1K PBR-текстур (diffuse, normal, roughness)
через публичный Poly Haven API (https://api.polyhaven.com).

Кэширует ассеты в `ProjectDesign App/assets_hq/` (НЕ внутри frontend/), чтобы не раздувать APK
и отдавать HQ-модели и текстуры как Windows-окнам, так и Android-клиенту по HTTP с фолбэком на /models.
"""
from __future__ import annotations

import concurrent.futures
import json
import mimetypes
import struct
import time
import requests
from pathlib import Path
from typing import Any

USER_AGENT = "ProjectDesignStudio/1.0 (CC0 Local Interior Planner)"
API_BASE = "https://api.polyhaven.com"

BASE_DIR = Path(__file__).resolve().parent.parent
HQ_DIR = BASE_DIR / "assets_hq"
HQ_MODELS_DIR = HQ_DIR / "models"
HQ_TEXTURES_DIR = HQ_DIR / "textures"
MANIFEST_PATH = HQ_DIR / "manifest.json"

# Курируемые пары (нейтральные современные CC0-модели с адекватными пропорциями; викторианские/битые удалены)
CURATED_MODEL_CANDIDATES: dict[str, tuple[str, ...]] = {
    "round_table": ("coffee_table_round_01", "CoffeeTable_01"),
    "dining_table": ("dining_table", "WoodenTable_02", "WoodenTable_01"),
    "desk": ("metal_office_desk", "SchoolDesk_01", "WoodenTable_03"),
    "bookshelf": ("Shelf_01",),
    "plant": ("potted_plant_02", "potted_plant_04", "monstera_deliciosa_potted_mid", "fern_02"),
}

# Целевые категории 1K PBR-текстур (.jpg diffuse + nor_gl + rough)
TEXTURE_PRESETS: dict[str, tuple[str, ...]] = {
    "wood_oak_floor": ("wood_floor_deck", "laminate_floor_02", "wood_floor", "oak_veneer_01"),
    "plaster_wall": ("plastered_wall", "rough_plasterbrick_05", "beige_wall_001", "plaster"),
    "fabric_boucle": ("fabric_pattern_07", "linen_cloth", "fabric_pattern_05", "fabric"),
    "wood_furniture": ("fine_grained_wood", "oak_veneer_01", "plywood"),
}

_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": USER_AGENT})


def _http_bytes(url: str, timeout: float = 12.0, retries: int = 3) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = _SESSION.get(url, timeout=timeout)
            resp.raise_for_status()
            return resp.content
        except Exception as exc:
            last_err = exc
            time.sleep(0.35 * (attempt + 1))
    raise RuntimeError(f"Download failed for {url}: {last_err}")


def _http_json(url: str, timeout: float = 12.0) -> Any:
    return json.loads(_http_bytes(url, timeout=timeout).decode("utf-8"))


def _pack_gltf_bundle_to_glb(gltf_dict: dict[str, Any], bin_data: bytes, image_blobs: dict[str, bytes]) -> bytes:
    """Упаковывает скачанный Poly Haven 1K .gltf + .bin + textures/*.jpg в единый self-contained .glb."""
    gltf = json.loads(json.dumps(gltf_dict))
    buf_chunks = [bytearray(bin_data)]
    cur_offset = len(bin_data)
    pad = (4 - (cur_offset % 4)) % 4
    if pad:
        buf_chunks.append(bytearray(pad))
        cur_offset += pad

    buffer_views = list(gltf.get("bufferViews") or [])
    for img in gltf.get("images") or []:
        uri = img.get("uri")
        if not uri or uri not in image_blobs:
            continue
        raw_img = image_blobs[uri]
        bv_idx = len(buffer_views)
        mime, _ = mimetypes.guess_type(uri)
        buffer_views.append({
            "buffer": 0,
            "byteOffset": cur_offset,
            "byteLength": len(raw_img),
        })
        buf_chunks.append(bytearray(raw_img))
        cur_offset += len(raw_img)
        img_pad = (4 - (cur_offset % 4)) % 4
        if img_pad:
            buf_chunks.append(bytearray(img_pad))
            cur_offset += img_pad
        img.pop("uri", None)
        img["bufferView"] = bv_idx
        img["mimeType"] = mime or ("image/png" if uri.lower().endswith(".png") else "image/jpeg")

    gltf["bufferViews"] = buffer_views
    if gltf.get("buffers"):
        gltf["buffers"][0].pop("uri", None)
        gltf["buffers"][0]["byteLength"] = cur_offset
    else:
        gltf["buffers"] = [{"byteLength": cur_offset}]

    json_bytes = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    json_pad = (4 - (len(json_bytes) % 4)) % 4
    if json_pad:
        json_bytes += b" " * json_pad

    all_bin = b"".join(bytes(c) for c in buf_chunks)
    total_len = 12 + 8 + len(json_bytes) + 8 + len(all_bin)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    json_chunk = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    bin_chunk = struct.pack("<II", len(all_bin), 0x004E4942) + all_bin
    return header + json_chunk + bin_chunk


def sync_hq_cc0_assets(max_models: int = 16, max_textures: int = 4) -> dict[str, Any]:
    """Скачивает локально CC0-модели (.glb) и 1K PBR-текстуры с Poly Haven в assets_hq/."""
    HQ_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    HQ_TEXTURES_DIR.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {"models": {}, "textures": {}, "errors": []}

    try:
        all_models = _http_json(f"{API_BASE}/assets?t=models")
    except Exception as exc:
        report["errors"].append(f"models index error: {exc}")
        all_models = {}

    if isinstance(all_models, dict) and all_models:
        downloaded = 0
        for kind, candidates in CURATED_MODEL_CANDIDATES.items():
            if downloaded >= max_models:
                break
            out_glb = HQ_MODELS_DIR / f"{kind}.glb"
            if out_glb.is_file() and out_glb.stat().st_size > 2048:
                report["models"][kind] = {"status": "cached", "bytes": out_glb.stat().st_size}
                continue
            aid = next((c for c in candidates if c in all_models), None)
            if not aid:
                # Поиск по подстроке для plant / chandelier
                aid = next((k for k in all_models.keys() if any(c.split("_")[0] in k.lower() for c in candidates)), None)
            if not aid:
                continue
            try:
                files = _http_json(f"{API_BASE}/files/{aid}")
                g_entry = (files.get("gltf") or {}).get("1k", {}).get("gltf")
                if not isinstance(g_entry, dict) or not g_entry.get("url"):
                    continue
                gltf_json = _http_json(g_entry["url"], timeout=15.0)
                bin_bytes = b""
                img_blobs: dict[str, bytes] = {}
                for inc_rel, inc_meta in (g_entry.get("include") or {}).items():
                    inc_url = inc_meta.get("url") if isinstance(inc_meta, dict) else None
                    if not inc_url:
                        continue
                    blob = _http_bytes(inc_url, timeout=20.0)
                    if inc_rel.lower().endswith(".bin"):
                        bin_bytes = blob
                    else:
                        img_blobs[inc_rel] = blob
                glb_bytes = _pack_gltf_bundle_to_glb(gltf_json, bin_bytes, img_blobs)
                out_glb.write_bytes(glb_bytes)
                downloaded += 1
                report["models"][kind] = {"status": "downloaded", "asset_id": aid, "bytes": len(glb_bytes)}
            except Exception as exc:
                report["errors"].append(f"model {kind}/{aid}: {exc}")

    try:
        all_tex = _http_json(f"{API_BASE}/assets?t=textures")
    except Exception as exc:
        report["errors"].append(f"textures index error: {exc}")
        all_tex = {}

    if isinstance(all_tex, dict) and all_tex:
        t_cnt = 0
        for tkey, candidates in TEXTURE_PRESETS.items():
            if t_cnt >= max_textures:
                break
            t_dir = HQ_TEXTURES_DIR / tkey
            diff_file = t_dir / "diff.jpg"
            norm_file = t_dir / "nor.jpg"
            rough_file = t_dir / "rough.jpg"
            if diff_file.is_file() and diff_file.stat().st_size > 2048:
                report["textures"][tkey] = {"status": "cached"}
                t_cnt += 1
                continue
            aid = next((c for c in candidates if c in all_tex), None)
            if not aid:
                aid = next((k for k in all_tex.keys() if any(c in k.lower() for c in candidates)), None)
            if not aid:
                continue
            try:
                files = _http_json(f"{API_BASE}/files/{aid}")
                got_any = False
                for map_key, out_p in (("Diffuse", diff_file), ("nor_gl", norm_file), ("Rough", rough_file)):
                    fmt = ((files.get(map_key) or {}).get("1k") or {}).get("jpg")
                    if isinstance(fmt, dict) and fmt.get("url"):
                        out_p.parent.mkdir(parents=True, exist_ok=True)
                        out_p.write_bytes(_http_bytes(fmt["url"], timeout=20.0))
                        got_any = True
                if got_any:
                    t_cnt += 1
                    report["textures"][tkey] = {"status": "downloaded", "asset_id": aid}
            except Exception as exc:
                report["errors"].append(f"tex {tkey}/{aid}: {exc}")

    MANIFEST_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def get_hq_library_summary() -> dict[str, Any]:
    """Возвращает быструю сводку доступных локальных HQ CC0-моделей и PBR-текстур (без сети)."""
    models = sorted(p.stem for p in HQ_MODELS_DIR.glob("*.glb")) if HQ_MODELS_DIR.is_dir() else []
    textures: dict[str, dict[str, str]] = {}
    if HQ_TEXTURES_DIR.is_dir():
        for d in sorted(HQ_TEXTURES_DIR.iterdir()):
            if not d.is_dir():
                continue
            maps = {}
            for name in ("diff", "nor", "rough"):
                cand = next((d / f"{name}.{ext}" for ext in ("jpg", "png") if (d / f"{name}.{ext}").is_file()), None)
                if cand is not None:
                    maps[name] = f"/hq-textures/{d.name}/{cand.name}"
            if maps:
                textures[d.name] = maps
    return {"hq_models": models, "hq_textures": textures}


if __name__ == "__main__":
    res = sync_hq_cc0_assets(max_models=16, max_textures=4)
    print(json.dumps(res, ensure_ascii=False, indent=2))
