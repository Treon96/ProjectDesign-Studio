"""Подключение внешних и локальных HTTP API для генерации дизайна и 3D-рендера.

Поддерживаемые провайдеры:
  - `openai_compatible`: OpenAI / OpenRouter / совместимые шлюзы (`/images/edits`, `/images/generations`)
  - `fal`: fal.ai (FLUX Kontext и др., `Authorization: Key ...`)
  - `replicate`: Replicate Predictions API (`/v1/models/{id}/predictions`)
  - `a1111`: локальный Automatic1111 / Forge WebUI (`/sdapi/v1/img2img`, `/sdapi/v1/txt2img`)
  - `custom_http`: произвольный HTTP JSON-эндпоинт

API-ключи никогда не попадают в логи, исключения или возвращаемые структуры.
"""
from __future__ import annotations

import base64
import io
import time
from typing import Any
from urllib.parse import urlparse

import requests
from PIL import Image


def _sanitize_error(msg: str, api_key: str = "") -> str:
    txt = str(msg or "")
    if api_key and len(api_key) >= 4:
        txt = txt.replace(api_key, "***")
    return txt[:400]


def _validate_http_url(url: str) -> str:
    clean = str(url or "").strip().rstrip("/")
    parsed = urlparse(clean)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Некорректный URL (ожидается http:// или https://): {clean}")
    return clean


def _pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def _pil_to_b64(img: Image.Image | None) -> str | None:
    if img is None:
        return None
    return base64.b64encode(_pil_to_png_bytes(img)).decode("ascii")


def _decode_b64_image(raw: str) -> Image.Image:
    s = str(raw or "").strip()
    if "," in s and s.lower().startswith("data:image"):
        s = s.split(",", 1)[1]
    data = base64.b64decode(s)
    return Image.open(io.BytesIO(data)).convert("RGB")


def _extract_image_from_json(payload: Any, timeout: float = 30.0) -> Image.Image:
    if not isinstance(payload, dict):
        raise RuntimeError("API вернул неожиданный формат ответа (не JSON-объект)")

    # OpenAI: {"data": [{"b64_json": ...} | {"url": ...}]}
    data_list = payload.get("data")
    if isinstance(data_list, list) and data_list:
        first = data_list[0] or {}
        if first.get("b64_json"):
            return _decode_b64_image(first["b64_json"])
        if first.get("url"):
            r = requests.get(first["url"], timeout=timeout)
            r.raise_for_status()
            return Image.open(io.BytesIO(r.content)).convert("RGB")

    # A1111 / fal / Replicate / Custom JSON
    images_list = payload.get("images")
    if isinstance(images_list, list) and images_list:
        item = images_list[0]
        if isinstance(item, str):
            if item.startswith(("http://", "https://")):
                r = requests.get(item, timeout=timeout)
                r.raise_for_status()
                return Image.open(io.BytesIO(r.content)).convert("RGB")
            return _decode_b64_image(item)
        if isinstance(item, dict) and item.get("url"):
            r = requests.get(item["url"], timeout=timeout)
            r.raise_for_status()
            return Image.open(io.BytesIO(r.content)).convert("RGB")

    for b64_key in ("image_b64", "b64_json", "image"):
        val = payload.get(b64_key)
        if isinstance(val, str) and val and not val.startswith(("http://", "https://")):
            return _decode_b64_image(val)

    for url_key in ("image_url", "url", "output"):
        val = payload.get(url_key)
        if isinstance(val, list) and val:
            val = val[0]
        if isinstance(val, str) and val.startswith(("http://", "https://")):
            r = requests.get(val, timeout=timeout)
            r.raise_for_status()
            return Image.open(io.BytesIO(r.content)).convert("RGB")

    raise RuntimeError("В ответе API не найдено изображение (ожидается b64_json, image_b64, images[] или url)")


def _check_cancel(cancel_check) -> None:
    if callable(cancel_check) and cancel_check():
        from modules.local_render_engine import GenerationCancelledError

        raise GenerationCancelledError("Генерация остановлена пользователем")


def test_api_connection(api_cfg: dict[str, Any]) -> dict[str, Any]:
    """Лёгкая проверка доступности API без платной генерации изображений."""
    provider = str(api_cfg.get("provider") or "openai_compatible").strip().lower()
    api_key = str(api_cfg.get("api_key") or "").strip()
    raw_url = str(api_cfg.get("base_url") or "").strip()

    defaults = {
        "openai_compatible": "https://api.openai.com/v1",
        "fal": "https://fal.run/fal-ai/flux-pro/kontext",
        "replicate": "https://api.replicate.com/v1",
        "a1111": "http://127.0.0.1:7860",
    }
    try:
        base_url = _validate_http_url(raw_url or defaults.get(provider, ""))
    except ValueError as exc:
        return {"ok": False, "status_code": None, "message": str(exc)}

    try:
        if provider == "a1111":
            headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
            r = requests.get(f"{base_url}/sdapi/v1/sd-models", headers=headers, timeout=8)
            ok = r.status_code == 200
            extra = ""
            if ok:
                try:
                    cnt = len(r.json())
                    extra = f" (найдено моделей: {cnt})"
                except Exception:
                    pass
            return {
                "ok": ok,
                "status_code": r.status_code,
                "message": f"A1111/Forge доступен{extra}" if ok else f"HTTP {r.status_code}",
            }

        if provider == "openai_compatible":
            headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
            r = requests.get(f"{base_url}/models", headers=headers, timeout=8)
            ok = r.status_code == 200
            return {
                "ok": ok,
                "status_code": r.status_code,
                "message": "Соединение успешно" if ok else f"HTTP {r.status_code}: проверьте URL и API-ключ",
            }

        if provider == "replicate":
            headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
            r = requests.get(f"{base_url}/account", headers=headers, timeout=8)
            ok = r.status_code == 200
            return {
                "ok": ok,
                "status_code": r.status_code,
                "message": "Replicate доступен" if ok else f"HTTP {r.status_code}: проверьте API-токен",
            }

        if provider == "fal":
            headers = {"Authorization": f"Key {api_key}"} if api_key else {}
            r = requests.options(base_url, headers=headers, timeout=8)
            ok = r.status_code in (200, 204, 405)
            return {
                "ok": ok,
                "status_code": r.status_code,
                "message": "Endpoint fal.ai отвечает" if ok else f"HTTP {r.status_code}",
            }

        # custom_http
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        r = requests.options(base_url, headers=headers, timeout=8)
        ok = r.status_code in (200, 204, 404, 405)
        return {
            "ok": ok,
            "status_code": r.status_code,
            "message": f"Сервер отвечает (HTTP {r.status_code})" if ok else f"HTTP {r.status_code}",
        }
    except Exception as exc:
        return {
            "ok": False,
            "status_code": None,
            "message": _sanitize_error(f"Нет связи: {exc}", api_key),
        }


def render_view_via_api(
    source_image: Image.Image | None,
    prompt_en: str,
    negative_en: str,
    api_cfg: dict[str, Any],
    width: int = 768,
    height: int = 512,
    steps: int = 24,
    guidance_scale: float = 7.5,
    seed: int = 42,
    depth_map: Image.Image | None = None,
    lines_map: Image.Image | None = None,
    cancel_check=None,
    timeout: float = 120.0,
) -> Image.Image:
    """Выполняет генерацию одного кадра через выбранный внешний или локальный HTTP API."""
    _check_cancel(cancel_check)
    provider = str(api_cfg.get("provider") or "openai_compatible").strip().lower()
    api_key = str(api_cfg.get("api_key") or "").strip()
    model_name = str(api_cfg.get("model_name") or "").strip()
    raw_url = str(api_cfg.get("base_url") or "").strip()

    try:
        if provider == "openai_compatible":
            base_url = _validate_http_url(raw_url or "https://api.openai.com/v1")
            model = model_name or "gpt-image-1"
            headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
            if source_image is not None:
                files = {"image": ("room.png", _pil_to_png_bytes(source_image), "image/png")}
                data = {"model": model, "prompt": prompt_en, "n": "1"}
                r = requests.post(f"{base_url}/images/edits", headers=headers, data=data, files=files, timeout=timeout)
            else:
                size_str = "1024x1024"
                r = requests.post(
                    f"{base_url}/images/generations",
                    headers=headers,
                    json={"model": model, "prompt": prompt_en, "n": 1, "size": size_str},
                    timeout=timeout,
                )
            if r.status_code >= 400:
                raise RuntimeError(f"OpenAI API HTTP {r.status_code}: {r.text[:240]}")
            return _extract_image_from_json(r.json(), timeout=timeout)

        if provider == "fal":
            endpoint = _validate_http_url(raw_url or "https://fal.run/fal-ai/flux-pro/kontext")
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Key {api_key}"
            body: dict[str, Any] = {
                "prompt": prompt_en,
                "seed": int(seed),
            }
            if source_image is not None:
                body["image_url"] = f"data:image/png;base64,{_pil_to_b64(source_image)}"
            if model_name:
                body["model"] = model_name
            r = requests.post(endpoint, headers=headers, json=body, timeout=timeout)
            if r.status_code >= 400:
                raise RuntimeError(f"fal.ai HTTP {r.status_code}: {r.text[:240]}")
            return _extract_image_from_json(r.json(), timeout=timeout)

        if provider == "replicate":
            base_url = _validate_http_url(raw_url or "https://api.replicate.com/v1")
            model = model_name or "black-forest-labs/flux-kontext-pro"
            headers = {"Content-Type": "application/json", "Prefer": "wait"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            inp: dict[str, Any] = {"prompt": prompt_en, "seed": int(seed)}
            if source_image is not None:
                inp["input_image"] = f"data:image/png;base64,{_pil_to_b64(source_image)}"
            r = requests.post(f"{base_url}/models/{model}/predictions", headers=headers, json={"input": inp}, timeout=timeout)
            if r.status_code >= 400:
                raise RuntimeError(f"Replicate HTTP {r.status_code}: {r.text[:240]}")
            payload = r.json()
            poll_url = (payload.get("urls") or {}).get("get")
            deadline = time.time() + timeout
            while payload.get("status") in ("starting", "processing") and poll_url and time.time() < deadline:
                _check_cancel(cancel_check)
                time.sleep(1.5)
                pr = requests.get(poll_url, headers=headers, timeout=20)
                pr.raise_for_status()
                payload = pr.json()
            if payload.get("status") == "failed":
                raise RuntimeError(f"Replicate failed: {payload.get('error')}")
            return _extract_image_from_json(payload, timeout=timeout)

        if provider == "a1111":
            base_url = _validate_http_url(raw_url or "http://127.0.0.1:7860")
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            body = {
                "prompt": prompt_en,
                "negative_prompt": negative_en,
                "width": int(width),
                "height": int(height),
                "steps": int(steps),
                "cfg_scale": float(guidance_scale),
                "seed": int(seed),
            }
            if model_name:
                body["override_settings"] = {"sd_model_checkpoint": model_name}
            if source_image is not None:
                body["init_images"] = [_pil_to_b64(source_image)]
                body["denoising_strength"] = 0.72
                url = f"{base_url}/sdapi/v1/img2img"
            else:
                url = f"{base_url}/sdapi/v1/txt2img"
            r = requests.post(url, headers=headers, json=body, timeout=timeout)
            if r.status_code >= 400:
                raise RuntimeError(f"A1111/Forge HTTP {r.status_code}: {r.text[:240]}")
            return _extract_image_from_json(r.json(), timeout=timeout)

        # custom_http
        endpoint = _validate_http_url(raw_url)
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        body = {
            "prompt": prompt_en,
            "negative_prompt": negative_en,
            "model": model_name,
            "image_b64": _pil_to_b64(source_image),
            "depth_b64": _pil_to_b64(depth_map),
            "lines_b64": _pil_to_b64(lines_map),
            "width": int(width),
            "height": int(height),
            "steps": int(steps),
            "guidance_scale": float(guidance_scale),
            "seed": int(seed),
        }
        r = requests.post(endpoint, headers=headers, json=body, timeout=timeout)
        if r.status_code >= 400:
            raise RuntimeError(f"Custom API HTTP {r.status_code}: {r.text[:240]}")
        ctype = str(r.headers.get("content-type") or "").lower()
        if ctype.startswith("image/"):
            return Image.open(io.BytesIO(r.content)).convert("RGB")
        return _extract_image_from_json(r.json(), timeout=timeout)

    except Exception as exc:
        if type(exc).__name__ == "GenerationCancelledError":
            raise
        raise RuntimeError(_sanitize_error(str(exc), api_key)) from None


def generate_design_variants_via_api(
    source_image: Image.Image | list[Image.Image] | None,
    styles: list[str],
    room_type: str,
    api_cfg: dict[str, Any],
    area: float = 15.0,
    wishes: str = "",
    room_shell_en: str = "",
    seed: int = 42,
    steps: int = 24,
    guidance_scale: float = 7.5,
    mode: str = "full_design",
    progress_cb=None,
    custom_prompt: str = "",
    cancel_check=None,
) -> list[dict]:
    """Аналог generate_design_variants(), выполняющий рендер через внешний HTTP API."""
    from modules.ai_architect import build_style_prompt

    if isinstance(source_image, list):
        src_list = [img for img in source_image if img is not None]
    elif source_image is not None:
        src_list = [source_image]
    else:
        src_list = []

    results: list[dict] = []
    total_jobs = len(styles) * max(1, len(src_list))
    done_jobs = 0

    for idx, style_key in enumerate(styles):
        _check_cancel(cancel_check)
        style_seed = int(seed) + idx * 17
        prompt_en, negative_en = build_style_prompt(
            style=style_key,
            room_type=room_type,
            area=area,
            wishes=wishes,
            mode=mode,
            room_shell_en=room_shell_en,
            custom_prompt=custom_prompt,
        )
        t_style = time.time()
        views: list[dict] = []
        if src_list:
            for v_idx, src in enumerate(src_list):
                _check_cancel(cancel_check)
                if progress_cb is not None:
                    progress_cb(done_jobs, total_jobs, f"API: {style_key} (ракурс {v_idx + 1}/{len(src_list)})")
                t_v = time.time()
                w, h = src.size
                out_img = render_view_via_api(
                    source_image=src,
                    prompt_en=prompt_en,
                    negative_en=negative_en,
                    api_cfg=api_cfg,
                    width=w,
                    height=h,
                    steps=steps,
                    guidance_scale=guidance_scale,
                    seed=style_seed + v_idx * 3,
                    cancel_check=cancel_check,
                )
                views.append({
                    "view_idx": v_idx,
                    "before": src,
                    "image": out_img,
                    "depth": None,
                    "arch_lines": None,
                    "canny": None,
                    "seed": style_seed + v_idx * 3,
                    "elapsed": round(time.time() - t_v, 1),
                })
                done_jobs += 1
        else:
            if progress_cb is not None:
                progress_cb(done_jobs, total_jobs, f"API: {style_key}")
            t_v = time.time()
            out_img = render_view_via_api(
                source_image=None,
                prompt_en=prompt_en,
                negative_en=negative_en,
                api_cfg=api_cfg,
                width=768,
                height=512,
                steps=steps,
                guidance_scale=guidance_scale,
                seed=style_seed,
                cancel_check=cancel_check,
            )
            views.append({
                "view_idx": 0,
                "before": None,
                "image": out_img,
                "depth": None,
                "arch_lines": None,
                "canny": None,
                "seed": style_seed,
                "elapsed": round(time.time() - t_v, 1),
            })
            done_jobs += 1

        results.append({
            "style": style_key,
            "image": views[0]["image"],
            "depth": None,
            "arch_lines": None,
            "views": views,
            "seed": style_seed,
            "elapsed": round(time.time() - t_style, 1),
            "prompt": prompt_en,
            "prompt_en": prompt_en,
            "negative": negative_en,
            "negative_en": negative_en,
        })
    return results
