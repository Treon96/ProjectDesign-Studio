# -*- mode: python ; coding: utf-8 -*-
import os
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules, copy_metadata

SPEC_DIR = os.path.dirname(os.path.abspath(SPEC))
APP_DIR = os.path.dirname(SPEC_DIR)
REPO_ROOT = os.path.dirname(APP_DIR)

datas = [
    (os.path.join(APP_DIR, "frontend"), os.path.join("ProjectDesign App", "frontend")),
    (os.path.join(APP_DIR, "backend"), os.path.join("ProjectDesign App", "backend")),
    (os.path.join(SPEC_DIR, "app_icon.ico"), os.path.join("ProjectDesign App", "windows")),
    (os.path.join(REPO_ROOT, "modules"), "modules"),
    (os.path.join(REPO_ROOT, "assets"), "assets"),
]
# ВАЖНО: файл .env намеренно НЕ упаковывается внутрь .exe, чтобы не допустить утечки API-ключей!

for pkg_name in (
    "torch",
    "torchvision",
    "diffusers",
    "transformers",
    "accelerate",
    "huggingface_hub",
    "safetensors",
    "tokenizers",
    "timm",
    "fastapi",
    "starlette",
    "pydantic",
    "uvicorn",
    "reportlab",
    "Pillow",
    "numpy",
    "requests",
    "tqdm",
    "packaging",
    "regex",
    "filelock",
    "pyyaml",
    "typing_extensions",
    "pywebview",
):
    try:
        datas += copy_metadata(pkg_name)
    except Exception:
        pass

for data_pkg in ("transformers", "diffusers", "timm", "reportlab", "webview"):
    try:
        datas += collect_data_files(data_pkg)
    except Exception:
        pass

hiddenimports = [
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "fastapi",
    "starlette",
    "pydantic",
    "multipart",
    "cv2",
    "PIL",
    "reportlab",
    "tkinter",
    "tkinter.filedialog",
    "webview",
    "webview.platforms.edgechromium",
    "webview.platforms.winforms",
    "clr",
    "pythonnet",
    "modules.ai_architect",
    "modules.model_cache",
    "modules.model_registry",
    "modules.external_api_engine",
    "modules.local_render_engine",
    "modules.render_inspector",
    "modules.room_3d_viewer",
    "modules.scene_layering",
    "modules.floorplan_generator",
    "modules.pdf_generator",
    "modules.collage_builder",
    "modules.photoreal_3d_baker",
    "modules.room_geometry",
    "modules.photo_analyzer",
    "modules.video_processor",
    "modules.vggt_reconstructor",
    "modules.object_3d_gen",
    "backend.main",
    "backend.schemas",
    "backend.session_store",
    "backend.volumetric_3d",
    "backend.layout_renderer",
    "backend.furniture_catalog_builder",
    "backend.glb_library",
]

for sub_pkg in (
    "modules",
    "backend",
    "webview",
    "vggt",
    "transformers.models.sam2",
    "transformers.models.depth_anything",
    "transformers.models.owlvit",
    "transformers.models.clip",
    "diffusers.hooks",
    "diffusers.schedulers",
):
    try:
        hiddenimports += collect_submodules(sub_pkg)
    except Exception:
        pass

hiddenimports = list(dict.fromkeys(hiddenimports))
icon_file = os.path.join(SPEC_DIR, "app_icon.ico")

binaries = []
for bin_pkg in ("torchvision", "PIL"):
    try:
        binaries += collect_dynamic_libs(bin_pkg)
    except Exception:
        pass

# Дополнительно гарантируем копирование всех .pyd/.dll прямо в корень torchvision/
# (на случай если хук PyInstaller пропустит _C_stable.pyd / image_stable.pyd).
try:
    import torchvision as _tv
    _tv_dir = os.path.dirname(_tv.__file__)
    for _fn in os.listdir(_tv_dir):
        if _fn.lower().endswith((".pyd", ".dll")):
            _src = os.path.join(_tv_dir, _fn)
            if os.path.isfile(_src):
                binaries.append((_src, "torchvision"))
except Exception:
    pass
binaries = list(dict.fromkeys(binaries))

a = Analysis(
    [os.path.join(SPEC_DIR, "run_desktop.py")],
    pathex=[APP_DIR, REPO_ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "streamlit",
        "pytest",
        "pyarrow",
        "pandas",
        "matplotlib",
        "IPython",
        "jupyter",
        "notebook",
        "scipy.tests",
        "numpy.tests",
    ],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ProjectDesignApp",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=icon_file if os.path.isfile(icon_file) else None,
    version=os.path.join(SPEC_DIR, "version_info.txt") if os.path.isfile(os.path.join(SPEC_DIR, "version_info.txt")) else None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="ProjectDesignApp",
)
