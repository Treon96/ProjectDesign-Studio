"""
Модульные тесты явного сохранения/загрузки проектов на диск (A-03)
и потоковых лимитов/валидации загрузок фото и видео (A-02).
"""
import io
import os
import sys

from fastapi.testclient import TestClient
from PIL import Image

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(APP_DIR)
for _p in (APP_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backend import main as backend_main  # noqa: E402
from backend.session_store import SessionStore  # noqa: E402


def _make_png_bytes(color=(120, 140, 160), size=(64, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_disk_project_save_list_load_delete_and_traversal_guard(tmp_path, monkeypatch):
    iso_store = SessionStore(
        media_root=str(tmp_path / "runtime_media"),
        projects_root=str(tmp_path / "saved_projects"),
    )
    monkeypatch.setattr(backend_main, "store", iso_store)
    client = TestClient(backend_main.app)

    sid = client.post("/api/sessions", json={"room_type": "Спальня", "width_m": 3.4, "length_m": 4.2}).json()["session_id"]
    sess = iso_store.get_session(sid)
    assert sess is not None

    img = Image.new("RGB", (320, 240), (195, 180, 165))
    shot_url = iso_store.save_pil_image(sid, "shot_1.png", img)
    col_url = iso_store.save_pil_image(sid, "collage_1.png", img)
    sess["active_variant_style"] = "Минимализм"
    sess["layout_3d"] = {"width_m": 3.4, "length_m": 4.2, "height_m": 2.75, "items": [{"kind": "bed", "x_m": 1.6, "y_m": 2.0, "w_m": 1.6, "d_m": 2.0, "h_m": 0.9}]}
    sess["layout_gallery"] = {
        "Минимализм": [{
            "id": "s1",
            "index": 1,
            "label": "Утро у окна",
            "note": "Мягкий свет",
            "include_in_pdf": True,
            "style": "Минимализм",
            "filename": "shot_1.png",
            "image": img,
            "image_url": shot_url,
            "camera_pose": {"x_m": 1.0, "y_m": 1.4, "z_m": 3.5, "yaw_deg": 0.0, "pitch_deg": -5.0, "fov_deg": 66.0},
            "seed": 77,
            "engine": "sd15",
            "is_hires": True,
            "ts": "12:00:00",
        }]
    }
    sess["layout_gallery_ref"] = {"Минимализм": "s1"}
    sess["layout_collages"] = [{
        "id": "c1",
        "label": "Общий коллаж",
        "template": "auto",
        "theme": "light",
        "filename": "collage_1.png",
        "image": img,
        "image_url": col_url,
        "shot_ids": ["s1"],
        "ts": "12:01:00",
        "size": [320, 240],
    }]

    # Save
    r_save = client.post(f"/api/sessions/{sid}/save-project", json={"title": "Мой проект спальни"})
    assert r_save.status_code == 200
    pid = r_save.json()["project"]["project_id"]
    assert r_save.json()["project"]["title"] == "Мой проект спальни"
    assert r_save.json()["project"]["gallery_count"] == 1
    assert r_save.json()["project"]["collages_count"] == 1

    # List
    r_list = client.get("/api/projects")
    assert r_list.status_code == 200
    assert any(p["project_id"] == pid for p in r_list.json()["projects"])

    # Load into fresh session
    r_load = client.post(f"/api/projects/{pid}/load")
    assert r_load.status_code == 200
    loaded = r_load.json()
    assert loaded["session_id"] != sid
    assert loaded["saved_project_id"] == pid
    assert loaded["saved_project_title"] == "Мой проект спальни"
    g_loaded = loaded["layout_gallery"]["Минимализм"]
    assert len(g_loaded) == 1
    assert g_loaded[0]["label"] == "Утро у окна"
    assert g_loaded[0]["note"] == "Мягкий свет"
    assert g_loaded[0]["is_hires"] is True
    assert len(loaded["layout_collages"]) == 1

    # Path traversal blocked
    assert iso_store.load_project_from_disk("../runtime_media") is None
    assert iso_store.delete_saved_project("../runtime_media") is False

    # Delete
    r_del = client.delete(f"/api/projects/{pid}")
    assert r_del.status_code == 200
    assert not any(p["project_id"] == pid for p in r_del.json()["projects"])


def test_upload_validation_and_streaming_limits(monkeypatch):
    client = TestClient(backend_main.app)
    sid = client.post("/api/sessions", json={"room_type": "Гостиная"}).json()["session_id"]

    # 1. Too many photos (> MAX_PHOTO_COUNT)
    monkeypatch.setattr(backend_main, "MAX_PHOTO_COUNT", 3)
    png = _make_png_bytes()
    too_many = [("files", (f"p{i}.png", png, "image/png")) for i in range(4)]
    r_many = client.post(f"/api/sessions/{sid}/media/photos", files=too_many)
    assert r_many.status_code == 400

    # 2. Disallowed photo extension
    r_bad_img = client.post(f"/api/sessions/{sid}/media/photos", files=[("files", ("evil.exe", b"MZ1234", "application/octet-stream"))])
    assert r_bad_img.status_code == 400

    # 3. Oversized photo -> 413
    monkeypatch.setattr(backend_main, "MAX_PHOTO_BYTES", 100)
    big_png = _make_png_bytes(size=(256, 256))
    assert len(big_png) > 100
    r_big_img = client.post(f"/api/sessions/{sid}/media/photos", files=[("files", ("big.png", big_png, "image/png"))])
    assert r_big_img.status_code == 413

    # 4. Disallowed video extension -> 400
    r_bad_vid = client.post(f"/api/sessions/{sid}/media/video", files={"file": ("clip.txt", b"hello", "text/plain")})
    assert r_bad_vid.status_code == 400

    # 5. Oversized video stream -> 413
    monkeypatch.setattr(backend_main, "MAX_VIDEO_BYTES", 1024)
    r_big_vid = client.post(f"/api/sessions/{sid}/media/video", files={"file": ("clip.mp4", b"\x00" * 2048, "video/mp4")})
    assert r_big_vid.status_code == 413
