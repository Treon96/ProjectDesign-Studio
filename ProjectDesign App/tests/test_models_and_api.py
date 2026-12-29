"""Юнит- и API-тесты v2.2.0: изменяемая папка моделей, автопоиск, профили, внешние API и маршрутизация."""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from PIL import Image

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(APP_DIR)
for _p in (APP_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import backend.main as backend_main  # noqa: E402
from modules import external_api_engine, model_cache, model_registry  # noqa: E402


def _img_b64(color=(120, 160, 200), size=(64, 48)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _png_bytes(color=(180, 140, 110), size=(96, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def isolated_model_cfg(tmp_path, monkeypatch):
    """Изолирует конфиг моделей, чтобы тесты не трогали пользовательский _model_profiles.json."""
    cfg_file = tmp_path / "model_profiles.json"
    monkeypatch.setenv("PROJECTDESIGN_MODEL_CONFIG", str(cfg_file))
    cache_dir = tmp_path / "hf_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HF_HOME", str(cache_dir))
    monkeypatch.setattr(model_cache, "_LAST_RESOLVED_DIR", None)
    return {"cfg_file": cfg_file, "cache_dir": cache_dir}


def test_model_cache_mutable_persistent_and_validation(isolated_model_cfg, tmp_path, monkeypatch):
    new_dir = tmp_path / "custom_models_root"
    info = model_cache.set_hf_cache_dir(str(new_dir))
    assert os.path.normcase(info["cache_dir"]) == os.path.normcase(str(new_dir))
    assert info["is_custom"] is True
    assert info["total_gb"] > 0
    assert os.environ["HF_HOME"] == str(new_dir)
    assert os.environ["HUGGINGFACE_HUB_CACHE"] == os.path.join(str(new_dir), "hub")

    # Проверяем персистентность после "перезапуска" (сброс env HF_HOME)
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setattr(model_cache, "_LAST_RESOLVED_DIR", None)
    resolved = model_cache.resolve_hf_cache_dir()
    assert os.path.normcase(resolved) == os.path.normcase(str(new_dir))

    # Пустой путь и путь, указывающий на обычный файл, должны отклоняться
    with pytest.raises(ValueError):
        model_cache.set_hf_cache_dir("   ")
    blocker = tmp_path / "not_a_dir.txt"
    blocker.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError):
        model_cache.set_hf_cache_dir(str(blocker))


def test_discover_local_models_hf_diffusers_and_single_file(isolated_model_cfg, tmp_path):
    cache_dir = isolated_model_cfg["cache_dir"]
    hub_dir = cache_dir / "hub"

    # Валидный SD 1.5 репозиторий в кэше HF
    snap_sd15 = hub_dir / "models--emilianJR--epiCRealism" / "snapshots" / "abc123"
    snap_sd15.mkdir(parents=True)
    (snap_sd15 / "model_index.json").write_text(
        json.dumps({"_class_name": "StableDiffusionPipeline"}), encoding="utf-8"
    )
    (snap_sd15 / "unet_dummy.safetensors").write_bytes(b"weights")
    # Неполный stub в кэше HF (без весов)
    snap_stub = hub_dir / "models--TestOrg--EmptyStub" / "snapshots" / "s1"
    snap_stub.mkdir(parents=True)
    (snap_stub / "model_index.json").write_text(
        json.dumps({"_class_name": "StableDiffusionXLPipeline"}), encoding="utf-8"
    )
    # Вспомогательный репозиторий (должен игнорироваться)
    snap_aux = hub_dir / "models--lllyasviel--control_v11f1p_sd15_depth" / "snapshots" / "def456"
    snap_aux.mkdir(parents=True)
    (snap_aux / "model_index.json").write_text(
        json.dumps({"_class_name": "ControlNetModel"}), encoding="utf-8"
    )

    # Пользовательская папка с Diffusers-моделью, крупным .safetensors (>=50 MB) и мелкой LoRA (<50 MB)
    extra_dir = tmp_path / "my_weights"
    diff_dir = extra_dir / "local_sdxl_folder"
    diff_dir.mkdir(parents=True)
    (diff_dir / "model_index.json").write_text(
        json.dumps({"_class_name": "StableDiffusionXLPipeline", "text_encoder_2": ["t", "t"]}),
        encoding="utf-8",
    )
    (diff_dir / "model.safetensors").write_bytes(b"weights")
    big_file = extra_dir / "custom_epic.safetensors"
    with open(big_file, "wb") as fh:
        fh.seek(52 * 1024 * 1024 - 1)
        fh.write(b"\0")
    small_lora = extra_dir / "tiny_lora.safetensors"
    small_lora.write_bytes(b"small")

    found = model_registry.discover_local_models(str(cache_dir), extra_dirs=[str(extra_dir)])
    ids = {m["id"] for m in found}
    assert "hf:emilianJR/epiCRealism" in ids
    assert "hf:TestOrg/EmptyStub" in ids
    assert not any("control_v11f1p" in m["id"] for m in found)
    assert f"dir:{os.path.abspath(str(diff_dir))}" in ids
    assert f"file:{os.path.abspath(str(big_file))}" in ids
    assert not any("tiny_lora" in m["id"] for m in found)

    by_id = {m["id"]: m for m in found}
    assert by_id["hf:emilianJR/epiCRealism"]["engine_arch"] == "sd15"
    assert by_id["hf:emilianJR/epiCRealism"]["incomplete"] is False
    assert by_id["hf:emilianJR/epiCRealism"]["cached"] is True
    assert by_id["hf:TestOrg/EmptyStub"]["incomplete"] is True
    assert by_id["hf:TestOrg/EmptyStub"]["cached"] is False
    assert found[-1]["id"] == "hf:TestOrg/EmptyStub"
    assert by_id[f"dir:{os.path.abspath(str(diff_dir))}"]["engine_arch"] == "sdxl"
    assert by_id[f"dir:{os.path.abspath(str(diff_dir))}"]["incomplete"] is False
    assert by_id[f"file:{os.path.abspath(str(big_file))}"]["size_mb"] >= 50.0

    # Один только неполный кэш (без весов) не должен подавлять мастер первичной настройки
    stub_only_cache = tmp_path / "stub_only_hf"
    ss = stub_only_cache / "hub" / "models--TestOrg--OnlyStub" / "snapshots" / "s1"
    ss.mkdir(parents=True)
    (ss / "model_index.json").write_text(json.dumps({"_class_name": "StableDiffusionPipeline"}), encoding="utf-8")
    cat_stub = model_registry.get_public_catalog(str(stub_only_cache))
    assert cat_stub["needs_setup"] is True


def test_profiles_masking_key_preservation_and_needs_setup(isolated_model_cfg):
    # В пустом кэше без профилей и локальных моделей нужен мастер первичной настройки
    cat0 = model_registry.get_public_catalog(str(isolated_model_cfg["cache_dir"]))
    assert cat0["needs_setup"] is True
    assert len(cat0["presets"]) == 3

    assert model_registry.mask_api_key("") == ""
    assert model_registry.mask_api_key("short") == "***"
    assert model_registry.mask_api_key("sk-1234567890abcd") == "sk-...abcd"

    # Создание API-профиля
    prof = model_registry.upsert_profile({
        "name": "My OpenAI",
        "kind": "api",
        "provider": "openai_compatible",
        "base_url": "https://api.example.com/v1",
        "model_name": "gpt-image-1",
        "api_key": "sk-secret-key-9876",
        "set_active": True,
    })
    assert "api_key" not in prof
    assert prof["has_api_key"] is True
    assert prof["api_key_masked"] == "sk-...9876"

    # Обновление с пустым api_key сохраняет прежний ключ
    prof2 = model_registry.upsert_profile({
        "id": prof["id"],
        "name": "My OpenAI Renamed",
        "kind": "api",
        "provider": "openai_compatible",
        "base_url": "https://api.example.com/v1",
        "model_name": "gpt-image-1",
        "api_key": "",
    })
    assert prof2["name"] == "My OpenAI Renamed"
    assert prof2["api_key_masked"] == "sk-...9876"
    spec = model_registry.resolve_model_execution_spec(profile_id=prof["id"])
    assert spec["kind"] == "api"
    assert spec["api_config"]["api_key"] == "sk-secret-key-9876"

    # После добавления профиля мастер первичной настройки больше не нужен
    cat1 = model_registry.get_public_catalog(str(isolated_model_cfg["cache_dir"]))
    assert cat1["needs_setup"] is False
    assert cat1["active_profile_id"] == prof["id"]

    # Сброс активного профиля и удаление
    assert model_registry.set_active_profile("") == ""
    assert model_registry.delete_profile(prof["id"]) is True
    assert model_registry.delete_profile(prof["id"]) is False


def test_resolve_model_execution_spec_variants(isolated_model_cfg, monkeypatch):
    # Встроенный SD 1.5 по умолчанию
    s_builtin = model_registry.resolve_model_execution_spec(profile_id="", engine="sd15")
    assert s_builtin["kind"] == "local"
    assert s_builtin["custom_model_path"] is None

    # Явный custom_model_path перекрывает профиль
    s_custom = model_registry.resolve_model_execution_spec(custom_model_path=r"C:\models\my.safetensors", engine="sdxl")
    assert s_custom["kind"] == "local"
    assert s_custom["custom_model_path"] == r"C:\models\my.safetensors"
    assert s_custom["sdxl_model"] == r"C:\models\my.safetensors"

    # Fallback API-ключа из переменной окружения
    monkeypatch.setenv("FAL_KEY", "fal-env-secret-4321")
    prof = model_registry.upsert_profile({
        "name": "Fal Env",
        "kind": "api",
        "provider": "fal",
        "base_url": "https://fal.run/fal-ai/flux-pro/kontext",
        "api_key": "",
    })
    s_env = model_registry.resolve_model_execution_spec(profile_id=prof["id"])
    assert s_env["kind"] == "api"
    assert s_env["api_config"]["api_key"] == "fal-env-secret-4321"


@pytest.mark.parametrize(
    "provider,base_url,json_payload",
    [
        ("openai_compatible", "https://api.example.com/v1", {"data": [{"b64_json": _img_b64((10, 20, 30))}]}),
        ("fal", "https://fal.run/fal-ai/flux-pro/kontext", {"images": [_img_b64((40, 50, 60))]}),
        ("replicate", "https://api.replicate.com/v1", {"status": "succeeded", "output": [_img_b64((70, 80, 90))]}),
        ("a1111", "http://127.0.0.1:7860", {"images": [_img_b64((100, 110, 120))]}),
        ("custom_http", "http://127.0.0.1:9001/render", {"image_b64": _img_b64((130, 140, 150))}),
    ],
)
def test_external_api_adapters_mocked(provider, base_url, json_payload, monkeypatch):
    # Для replicate имитируем URL-выдачу (в адаптере output должен быть URL)
    if provider == "replicate":
        json_payload = {"status": "succeeded", "output": ["https://cdn.example.com/out.png"]}

    fake_post = MagicMock()
    fake_post.status_code = 200
    fake_post.headers = {"content-type": "application/json"}
    fake_post.json.return_value = json_payload
    fake_post.text = "ok"

    fake_get = MagicMock()
    fake_get.status_code = 200
    fake_get.content = _png_bytes((70, 80, 90))
    fake_get.raise_for_status = lambda: None

    monkeypatch.setattr(external_api_engine.requests, "post", MagicMock(return_value=fake_post))
    monkeypatch.setattr(external_api_engine.requests, "get", MagicMock(return_value=fake_get))

    out = external_api_engine.render_view_via_api(
        source_image=Image.new("RGB", (64, 48), (200, 200, 200)),
        prompt_en="scandinavian living room",
        negative_en="blurry",
        api_cfg={"provider": provider, "base_url": base_url, "model_name": "m1", "api_key": "secret-key-xyz"},
        width=64,
        height=48,
        steps=4,
    )
    assert isinstance(out, Image.Image)
    assert external_api_engine.requests.post.called


def test_external_api_error_sanitization_and_connection_test(monkeypatch):
    assert "secret12345" not in external_api_engine._sanitize_error(
        "Auth failed with token secret12345!", "secret12345"
    )
    assert "***" in external_api_engine._sanitize_error(
        "Auth failed with token secret12345!", "secret12345"
    )

    def _boom(*args, **kwargs):
        raise RuntimeError("failed bearer sk-very-secret-9999")

    monkeypatch.setattr(external_api_engine.requests, "get", _boom)
    res = external_api_engine.test_api_connection({
        "provider": "openai_compatible",
        "base_url": "https://api.example.com/v1",
        "api_key": "sk-very-secret-9999",
    })
    assert res["ok"] is False
    assert "sk-very-secret-9999" not in res["message"]

    # Невалидный URL отклоняется до сетевого вызова
    bad = external_api_engine.test_api_connection({
        "provider": "custom_http",
        "base_url": "ftp://invalid",
    })
    assert bad["ok"] is False


def test_download_manager_mocked_start_and_cancel(isolated_model_cfg, monkeypatch):
    import huggingface_hub

    called = []

    def _fake_snapshot(repo_id, **kwargs):
        called.append(("snapshot", repo_id, kwargs.get("cache_dir")))
        return "ok"

    def _fake_file(repo_id, filename, **kwargs):
        called.append(("file", repo_id, filename, kwargs.get("cache_dir")))
        return "ok"

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_file)

    mgr = model_registry.ModelDownloadManager()
    st0 = mgr.start_download("editor_aux")
    assert st0["preset_id"] == "editor_aux"
    deadline = time.time() + 5.0
    while mgr.get_status()["active"] and time.time() < deadline:
        time.sleep(0.05)
    st_end = mgr.get_status()
    assert st_end["finished_ok"] is True
    assert st_end["percent"] == 100
    assert len(called) == 2
    assert all(str(isolated_model_cfg["cache_dir"]) in str(c[-1]) for c in called)

    # Неизвестный пресет отклоняется
    with pytest.raises(ValueError):
        mgr.start_download("non_existent_preset")


def test_fastapi_models_endpoints_and_api_routing(isolated_model_cfg, tmp_path, monkeypatch):
    test_store = backend_main.SessionStore(media_root=str(tmp_path / "media"))
    monkeypatch.setattr(backend_main, "store", test_store)
    client = TestClient(backend_main.app)

    # /api/models/catalog
    r_cat = client.get("/api/models/catalog")
    assert r_cat.status_code == 200
    assert "cache_dir_info" in r_cat.json()
    assert len(r_cat.json()["presets"]) == 3

    # /api/models/cache-dir (loopback TestClient разрешён)
    alt_dir = tmp_path / "alt_hf_dir"
    r_dir = client.post("/api/models/cache-dir", json={"cache_dir": str(alt_dir)})
    assert r_dir.status_code == 200
    assert os.path.normcase(r_dir.json()["cache_dir_info"]["cache_dir"]) == os.path.normcase(str(alt_dir))

    # /api/models/profiles (ключ маскируется)
    r_prof = client.post("/api/models/profiles", json={
        "name": "Test Remote API",
        "kind": "api",
        "provider": "openai_compatible",
        "base_url": "https://api.example.com/v1",
        "model_name": "gpt-image-1",
        "api_key": "sk-test-api-5555",
        "set_active": True,
    })
    assert r_prof.status_code == 200
    prof = r_prof.json()["profile"]
    assert "api_key" not in prof
    assert prof["api_key_masked"] == "sk-...5555"
    pid = prof["id"]

    # /api/models/test (local valid/invalid + API mocked)
    fake_file = tmp_path / "demo_model.safetensors"
    fake_file.write_bytes(b"12345")
    r_tloc = client.post("/api/models/test", json={"kind": "local", "model_path": str(fake_file)})
    assert r_tloc.status_code == 200 and r_tloc.json()["ok"] is True

    r_tbad = client.post("/api/models/test", json={"kind": "local", "model_path": str(tmp_path / "missing.safetensors")})
    assert r_tbad.status_code == 200 and r_tbad.json()["ok"] is False

    monkeypatch.setattr(
        backend_main,
        "test_api_connection",
        lambda cfg: {"ok": True, "status_code": 200, "message": "mock ok", "has_key": bool(cfg.get("api_key"))},
    )
    r_tapi = client.post("/api/models/test", json={"kind": "api", "profile_id": pid, "provider": "openai_compatible"})
    assert r_tapi.status_code == 200 and r_tapi.json()["ok"] is True and r_tapi.json()["has_key"] is True

    # Маршрутизация /api/sessions/{sid}/generate -> generate_design_variants_via_api
    r_sess = client.post("/api/sessions")
    assert r_sess.status_code == 200
    sid = r_sess.json()["session_id"]

    gen_calls = []

    def _mock_gen_api(**kwargs):
        gen_calls.append(kwargs)
        img = Image.new("RGB", (64, 48), (111, 122, 133))
        return [{
            "style": kwargs["styles"][0],
            "image": img,
            "depth": None,
            "arch_lines": None,
            "views": [{"view_idx": 0, "before": None, "image": img, "depth": None, "arch_lines": None, "canny": None, "seed": 42, "elapsed": 0.1}],
            "seed": 42,
            "elapsed": 0.1,
            "prompt": "mock",
            "prompt_en": "mock",
            "negative": "",
            "negative_en": "",
        }]

    monkeypatch.setattr(backend_main, "generate_design_variants_via_api", _mock_gen_api)
    r_gen = client.post(f"/api/sessions/{sid}/generate", json={
        "styles": ["scandi"],
        "room_type": "Гостиная",
        "width_m": 4.0,
        "length_m": 5.0,
        "ceiling_h": 2.7,
        "use_detector": False,
        "auto_dims": False,
        "model_profile_id": pid,
    })
    assert r_gen.status_code == 200, r_gen.text
    assert len(gen_calls) == 1
    assert gen_calls[0]["api_cfg"]["api_key"] == "sk-test-api-5555"

    # Маршрутизация /api/sessions/{sid}/render-from-layout -> render_view_via_api
    render_calls = []

    def _mock_render_api(**kwargs):
        render_calls.append(kwargs)
        return Image.new("RGB", (kwargs["width"], kwargs["height"]), (200, 180, 150))

    monkeypatch.setattr(backend_main, "render_view_via_api", _mock_render_api)
    r_lay = client.post(f"/api/sessions/{sid}/render-from-layout", json={
        "layout_3d": {"width_m": 4.0, "length_m": 5.0, "height_m": 2.7, "items": []},
        "styles": ["Скандинавский (Scandi)"],
        "room_type": "Гостиная",
        "steps": 6,
        "use_detector": False,
        "strict_consistency": False,
        "model_profile_id": pid,
    })
    assert r_lay.status_code == 200, r_lay.text
    assert len(render_calls) == 1
    assert render_calls[0]["api_cfg"]["api_key"] == "sk-test-api-5555"

    # Смена активного профиля и удаление
    assert client.post("/api/models/active", json={"profile_id": ""}).status_code == 200
    assert client.delete(f"/api/models/profiles/{pid}").status_code == 200
    assert client.delete(f"/api/models/profiles/{pid}").status_code == 404
