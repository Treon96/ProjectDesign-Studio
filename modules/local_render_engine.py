"""
Локальный GPU-движок генерации и редизайна интерьеров (NVIDIA RTX 2080 8GB CUDA).

Поддерживает два движка рендера:
  1. `"sdxl"` (по умолчанию, качество Pro):
     SG161222/RealVisXL_V4.0 (FP16) + madebyollin/sdxl-vae-fp16-fix + xinsir/controlnet-union-sdxl-1.0 ProMax
     (Depth mode=1, Canny/MLSD mode=3, Normal mode=4) в одном 2.4 ГБ ControlNet без дублирования VRAM.
     Управление 8 GB VRAM через enable_model_cpu_offload() + attention/VAE slicing/tiling + sequential offload fallback.
  2. `"sd15"` (быстрый классический):
     emilianJR/epiCRealism + Dual ControlNet v1.1 (Depth + Canny) + sd-vae-ft-mse (до 768 px).

Режимы:
  - «Дизайн с нуля (ремонт и новая мебель)» по фото или по 3D-расстановке .glb (Depth + Edges [+ Normal]).
  - «Бережный редизайн (сохранить текущую расстановку)» Img2Img + ControlNet.
  - Бесшовная перегенерация выбранного объекта / экстерьера (ControlNet Union Inpaint + LAB-выравнивание шва).
"""
from __future__ import annotations

from contextlib import contextmanager
import functools
import gc
import inspect
import json
import os
import time
import cv2
import numpy as np
from PIL import Image
from dotenv import load_dotenv

from modules.ai_architect import STYLE_DEFINITIONS, build_sdxl_dual_prompts, build_style_prompt
from modules.model_cache import resolve_hf_cache_dir

ENV_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
load_dotenv(ENV_PATH, override=True)

CACHE_DIR = resolve_hf_cache_dir()


def _is_hf_cached(repo_id: str) -> bool:
    """Проверяет без обращения к сети, скачан ли репозиторий в локальный HF_HOME/hub."""
    hub_dir = os.path.join(CACHE_DIR, "hub")
    return os.path.isdir(os.path.join(hub_dir, f"models--{repo_id.replace('/', '--')}"))


def _local_kw(repo_id: str) -> dict:
    return {"local_files_only": True} if _is_hf_cached(repo_id) else {}


def normalize_engine_name(engine: str | None) -> str:
    """Нормализует имя диффузионного движка в 'sdxl', 'sdxl_turbo' или 'sd15'."""
    val = str(engine or "").strip().lower()
    if val in ("sd15", "sd1.5", "fast", "legacy", "epicrealism"):
        return "sd15"
    if val in ("sdxl_turbo", "turbo", "lightning", "sdxl_fast"):
        return "sdxl_turbo"
    return "sdxl"


DEFAULT_SD_ENGINE = normalize_engine_name(os.getenv("PROJECTDESIGN_DEFAULT_ENGINE", "sd15"))
SDXL_MODEL_CHOICES: dict[str, str] = {
    "realvis": "SG161222/RealVisXL_V4.0",
    "juggernaut": "RunDiffusion/Juggernaut-XL-v9",
}
SDXL_BASE_MODEL = os.getenv("PROJECTDESIGN_SDXL_MODEL", "SG161222/RealVisXL_V4.0")
SDXL_VAE_MODEL = os.getenv("PROJECTDESIGN_SDXL_VAE", "madebyollin/sdxl-vae-fp16-fix")
SDXL_CN_UNION_MODEL = os.getenv("PROJECTDESIGN_SDXL_CONTROLNET", "xinsir/controlnet-union-sdxl-1.0")
SDXL_TURBO_LORA_REPO = "ByteDance/SDXL-Lightning"
SDXL_TURBO_LORA_FILE = "sdxl_lightning_8step_lora.safetensors"


SD15_BASE_MODEL = os.getenv("PROJECTDESIGN_SD15_MODEL", "emilianJR/epiCRealism")


def _is_single_weight_file(ref: str | None) -> bool:
    raw = str(ref or "").strip()
    return bool(raw and os.path.isfile(raw) and raw.lower().endswith((".safetensors", ".ckpt")))


def resolve_sd15_model_id(name: str | None = None) -> str:
    """Преобразует пустое значение, путь к .safetensors/.ckpt, локальную папку или HF repo_id в ссылку SD 1.5."""
    raw = str(name or "").strip()
    if not raw or raw.lower() in ("default", "epicrealism", "sd15"):
        return SD15_BASE_MODEL
    if os.path.exists(raw) or "/" in raw or "\\" in raw:
        return raw
    return SD15_BASE_MODEL


def resolve_sdxl_model_id(name: str | None = None) -> str:
    """Преобразует ключ ('realvis' / 'juggernaut'), путь к .safetensors/.ckpt, локальную папку или HF repo_id в модель SDXL."""
    raw = str(name or "").strip()
    if not raw:
        return SDXL_BASE_MODEL
    if os.path.exists(raw):
        return raw
    low = raw.lower()
    if low in SDXL_MODEL_CHOICES:
        return SDXL_MODEL_CHOICES[low]
    if "juggernaut" in low and "/" not in raw and "\\" not in raw:
        return SDXL_MODEL_CHOICES["juggernaut"]
    if "realvis" in low and "/" not in raw and "\\" not in raw:
        return SDXL_MODEL_CHOICES["realvis"]
    if "/" in raw or "\\" in raw:
        return raw
    return SDXL_BASE_MODEL

# Маппинг режимов xinsir/controlnet-union-sdxl-1.0 (ProMax, num_control_type=8)
CN_UNION_DEPTH = 1
CN_UNION_SOFTEDGE = 2
CN_UNION_CANNY = 3
CN_UNION_NORMAL = 4
CN_UNION_TILE = 6
CN_UNION_INPAINT = 7

_PIPELINE_CACHE = {
    # SD 1.5
    "img2img_cn": None,
    "design_cn": None,
    "inpaint_cn": None,
    "txt2img": None,
    "controlnet": None,
    # SDXL + ControlNet Union ProMax
    "sdxl_design_cn": None,
    "sdxl_img2img_cn": None,
    "sdxl_txt2img": None,
    "sdxl_inpaint_cn": None,
    "sdxl_controlnet": None,
    # Служебное состояние кэша
    "depth_pipe": None,
    "active_engine": None,      # "sd15" | "sdxl" | "sdxl_turbo" | None
    "_hooked_pipe": None,
    "sdxl_offload_ready": False,
    "sdxl_ip_adapter_loaded": False,
    "sdxl_ip_adapter_failed": False,
    "sd15_ip_adapter_loaded": False,
    "sd15_ip_adapter_failed": False,
    "sdxl_turbo_fused": False,
    "sdxl_loaded_model": None,
    "sd15_loaded_model": None,
    "sdxl_force_seq": False,
    "mode": None,
}


def is_sd15_ip_adapter_cached() -> bool:
    """Проверяет без обращения к сети, скачаны ли веса IP-Adapter Plus SD 1.5 + CLIP ViT-H в HF_HOME."""
    hub_dir = os.path.join(CACHE_DIR, "hub")
    ip_dir = os.path.join(hub_dir, "models--h94--IP-Adapter")
    if not os.path.isdir(ip_dir):
        return False
    has_ip = False
    has_enc = False
    for root, _dirs, files in os.walk(ip_dir):
        for fn in files:
            if fn == "ip-adapter-plus_sd15.safetensors":
                has_ip = True
            if fn == "model.safetensors" and "image_encoder" in root:
                has_enc = True
    return has_ip and has_enc


def is_sdxl_turbo_cached() -> bool:
    """Проверяет без обращения к сети, скачан ли SDXL-Lightning 8-step LoRA в HF_HOME."""
    hub_dir = os.path.join(CACHE_DIR, "hub")
    lora_dir = os.path.join(hub_dir, f"models--{SDXL_TURBO_LORA_REPO.replace('/', '--')}")
    if not os.path.isdir(lora_dir):
        return False
    for _root, _dirs, files in os.walk(lora_dir):
        if SDXL_TURBO_LORA_FILE in files:
            return True
    return False


def is_ip_adapter_cached() -> bool:
    """Проверяет без обращения к сети, скачаны ли веса IP-Adapter Plus SDXL + CLIP ViT-H в HF_HOME."""
    hub_dir = os.path.join(CACHE_DIR, "hub")
    ip_dir = os.path.join(hub_dir, "models--h94--IP-Adapter")
    if not os.path.isdir(ip_dir):
        return False
    has_ip = False
    has_enc = False
    for root, _dirs, files in os.walk(ip_dir):
        for fn in files:
            if fn.endswith(".safetensors") and "ip-adapter" in fn:
                has_ip = True
            if fn == "model.safetensors" and "image_encoder" in root:
                has_enc = True
    return has_ip and has_enc


def is_sdxl_cached() -> bool:
    """Проверяет без обращения к сети, скачаны ли основные веса SDXL + ProMax в HF_HOME."""
    hub_dir = os.path.join(CACHE_DIR, "hub")
    if not os.path.isdir(hub_dir):
        return False
    needed_prefixes = [
        f"models--{SDXL_BASE_MODEL.replace('/', '--')}",
        f"models--{SDXL_CN_UNION_MODEL.replace('/', '--')}",
    ]
    for folder in needed_prefixes:
        f_path = os.path.join(hub_dir, folder)
        if not os.path.isdir(f_path):
            return False
        has_safetensors = False
        for _root, _dirs, files in os.walk(f_path):
            if any(fn.endswith(".safetensors") for fn in files):
                has_safetensors = True
                break
        if not has_safetensors:
            return False
    return True


def is_sd_engine_warm(engine: str | None = None) -> bool:
    """Проверяет, прогрет ли уже выбранный диффузионный движок (SDXL, SDXL Turbo или SD 1.5) в кэше памяти."""
    eng = normalize_engine_name(engine or _PIPELINE_CACHE.get("active_engine") or DEFAULT_SD_ENGINE)
    if _PIPELINE_CACHE.get("active_engine") != eng:
        return False
    if eng in ("sdxl", "sdxl_turbo"):
        return any(_PIPELINE_CACHE.get(k) is not None for k in ("sdxl_design_cn", "sdxl_img2img_cn", "sdxl_txt2img"))
    return any(_PIPELINE_CACHE.get(k) is not None for k in ("design_cn", "img2img_cn", "txt2img"))


def get_gpu_status() -> dict:
    """Возвращает реальную информацию о CUDA, VRAM и активном/кэшированном AI-движке."""
    try:
        from modules.scene_layering import is_sam2_lama_cached
        sam2_lama_ok = bool(is_sam2_lama_cached())
    except Exception:
        sam2_lama_ok = False

    base_meta = {
        "active_engine": _PIPELINE_CACHE.get("active_engine"),
        "default_engine": DEFAULT_SD_ENGINE,
        "sdxl_cached": is_sdxl_cached(),
        "sdxl_turbo_cached": is_sdxl_turbo_cached(),
        "sdxl_model": SDXL_BASE_MODEL,
        "available_sdxl_models": {k: {"repo": v, "cached": _is_hf_cached(v)} for k, v in SDXL_MODEL_CHOICES.items()},
        "ip_adapter_cached": is_ip_adapter_cached(),
        "sd15_ip_adapter_cached": is_sd15_ip_adapter_cached(),
        "sam2_lama_cached": sam2_lama_ok,
        "mode": _PIPELINE_CACHE.get("mode"),
    }
    try:
        import torch

        if not torch.cuda.is_available():
            return {"cuda": False, "name": "CPU (CUDA недоступна)", "total_gb": 0.0, "free_gb": 0.0, **base_meta}
        free_b, total_b = torch.cuda.mem_get_info(0)
        return {
            "cuda": True,
            "name": torch.cuda.get_device_name(0),
            "total_gb": round(total_b / (1024 ** 3), 2),
            "free_gb": round(free_b / (1024 ** 3), 2),
            **base_meta,
        }
    except Exception as e:
        return {"cuda": False, "name": f"Ошибка проверки PyTorch: {e}", "total_gb": 0.0, "free_gb": 0.0, **base_meta}


def _safe_move_to_cpu(mod) -> None:
    """Безопасно переносит nn.Module или список модулей на CPU перед освобождением ссылок."""
    if mod is None:
        return
    if isinstance(mod, (list, tuple)):
        for item in mod:
            _safe_move_to_cpu(item)
        return
    try:
        if hasattr(mod, "to"):
            mod.to("cpu")
    except Exception:
        pass


def unload_sd_pipelines(target: str | None = None, include_aux: bool = False) -> None:
    """Выгружает кэшированные пайплайны (SD1.5, SDXL или оба) и полностью освобождает CUDA VRAM/RAM."""
    sd15_keys = ("img2img_cn", "design_cn", "inpaint_cn", "txt2img", "controlnet")
    sdxl_keys = ("sdxl_design_cn", "sdxl_img2img_cn", "sdxl_inpaint_cn", "sdxl_txt2img", "sdxl_controlnet")

    if target == "sd15":
        keys_to_clear = sd15_keys
    elif target == "sdxl":
        keys_to_clear = sdxl_keys
    else:
        keys_to_clear = sd15_keys + sdxl_keys

    hooked = _PIPELINE_CACHE.get("_hooked_pipe")
    for k in keys_to_clear:
        pipe = _PIPELINE_CACHE.get(k)
        if pipe is not None:
            if hasattr(pipe, "remove_all_hooks"):
                try:
                    pipe.remove_all_hooks()
                except Exception:
                    pass
            for attr in ("unet", "controlnet", "vae", "text_encoder", "text_encoder_2", "image_encoder"):
                comp = getattr(pipe, attr, None)
                if comp is not None:
                    _strip_module_hooks(comp)
                    _safe_move_to_cpu(comp)
            _strip_module_hooks(pipe)
            if pipe is hooked:
                _PIPELINE_CACHE["_hooked_pipe"] = None
        _PIPELINE_CACHE[k] = None

    if include_aux:
        _safe_move_to_cpu(_PIPELINE_CACHE.get("depth_pipe"))
        _PIPELINE_CACHE["depth_pipe"] = None

    if target in (None, "sd15"):
        _PIPELINE_CACHE["sd15_ip_adapter_loaded"] = False
        _PIPELINE_CACHE["sd15_ip_adapter_failed"] = False
        _PIPELINE_CACHE["sd15_loaded_model"] = None
    if target in (None, "sdxl", "sdxl_turbo"):
        _PIPELINE_CACHE["sdxl_offload_ready"] = False
        _PIPELINE_CACHE["sdxl_ip_adapter_loaded"] = False
        _PIPELINE_CACHE["sdxl_ip_adapter_failed"] = False
        _PIPELINE_CACHE["sdxl_turbo_fused"] = False
        _PIPELINE_CACHE["sdxl_loaded_model"] = None
        _PIPELINE_CACHE["sdxl_force_seq"] = False
        if target is None or _PIPELINE_CACHE.get("active_engine") in ("sdxl", "sdxl_turbo"):
            _PIPELINE_CACHE["_hooked_pipe"] = None
    if target is None or _PIPELINE_CACHE.get("active_engine") == target or (target == "sdxl" and _PIPELINE_CACHE.get("active_engine") == "sdxl_turbo"):
        _PIPELINE_CACHE["active_engine"] = None
        _PIPELINE_CACHE["mode"] = None

    gc.collect()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass


def unload_all_models(include_aux: bool = True) -> dict:
    """Полностью выгружает все диффузионные и вспомогательные модели (SD1.5, SDXL, VGGT, TripoSR, SAM2, LaMa, OWL-ViT)."""
    unload_sd_pipelines(target=None, include_aux=include_aux)

    try:
        from modules.vggt_reconstructor import unload_vggt
        unload_vggt()
    except Exception:
        pass

    try:
        from modules.object_3d_gen import unload_triposr
        unload_triposr()
    except Exception:
        pass

    try:
        from modules.scene_layering import unload_layering_models
        unload_layering_models()
    except Exception:
        pass

    if include_aux:
        try:
            from modules.render_inspector import unload_detector
            unload_detector()
        except Exception:
            pass

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass

    return {"unloaded": True, "gpu": get_gpu_status()}


def _resize_for_sd(pil_img: Image.Image, max_side: int = 768, mult: int = 8) -> Image.Image:
    """Пропорционально масштабирует изображение под кратность `mult` (8 для SD1.5, 16 для SDXL)."""
    w, h = pil_img.size
    scale = max_side / max(1, max(w, h))
    min_dim = max(256, mult * 16)
    new_w = max(min_dim, int(round((w * scale) / mult) * mult))
    new_h = max(min_dim, int(round((h * scale) / mult) * mult))
    return pil_img.convert("RGB").resize((new_w, new_h), Image.Resampling.LANCZOS)


def _get_raw_depth_map(pil_img: Image.Image) -> Image.Image:
    """Строит карту глубины (Depth-Anything-V2-Small на CPU, строго из локального кэша если скачана)."""
    if _PIPELINE_CACHE["depth_pipe"] is None:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation, pipeline as hf_pipeline

        model_id = "depth-anything/Depth-Anything-V2-Small-hf"
        try:
            proc = AutoImageProcessor.from_pretrained(model_id, local_files_only=True)
            mdl = AutoModelForDepthEstimation.from_pretrained(model_id, local_files_only=True)
        except Exception:
            if _is_hf_cached(model_id):
                raise
            proc = AutoImageProcessor.from_pretrained(model_id)
            mdl = AutoModelForDepthEstimation.from_pretrained(model_id)
        _PIPELINE_CACHE["depth_pipe"] = hf_pipeline(
            task="depth-estimation",
            model=mdl,
            image_processor=proc,
            device="cpu",
        )
    depth_out = _PIPELINE_CACHE["depth_pipe"](pil_img)["depth"]
    return depth_out.convert("RGB")


def _compute_structural_depth_map(pil_img: Image.Image, blur_ratio: float = 0.012) -> Image.Image:
    """Строит структурную карту глубины (удерживает стены/проёмы и общие контуры мебели без «каши»)."""
    raw_depth = _get_raw_depth_map(pil_img)
    np_depth = np.array(raw_depth)
    k = max(5, min(15, int(max(pil_img.size) * blur_ratio)))
    if k % 2 == 0:
        k += 1
    soft = cv2.GaussianBlur(np_depth, (k, k), 0)
    return Image.fromarray(soft)


def _compute_architectural_lines(pil_img: Image.Image, min_len_ratio: float = 0.10) -> Image.Image:
    """
    Выделяет длинные прямые линии архитектуры (стены, окна, двери) через LSD
    и структурные контуры крупной мебели через очищенный Canny (толщина адаптирована под SDXL 1024px).
    """
    rgb = np.array(pil_img.convert("RGB"))
    h, w = rgb.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    lsd = cv2.createLineSegmentDetector(0)
    lines = lsd.detect(gray)[0]

    edge_mask = np.zeros((h, w), dtype=np.uint8)
    min_len = min(w, h) * min_len_ratio
    thick = 3 if max(w, h) >= 900 else 2

    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            seg_len = float(np.hypot(x2 - x1, y2 - y1))
            if seg_len >= min_len:
                cv2.line(edge_mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, thick)

    # Добавляем структурные границы окон, проёмов и предметов интерьера (отсекая мелкий шум)
    smooth = cv2.bilateralFilter(gray, d=5, sigmaColor=35, sigmaSpace=35)
    canny = cv2.Canny(smooth, 70, 165)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(canny, connectivity=8)
    min_comp_area = max(14, int(min(w, h) * 0.025))
    filtered_canny = np.zeros((h, w), dtype=np.uint8)
    if num_labels > 1:
        areas = stats[:, cv2.CC_STAT_AREA]
        keep = np.zeros(num_labels, dtype=bool)
        keep[1:] = areas[1:] >= min_comp_area
        filtered_canny[keep[labels]] = 190
    if max(w, h) >= 900:
        filtered_canny = cv2.dilate(filtered_canny, np.ones((2, 2), np.uint8), iterations=1)

    combined = np.maximum(edge_mask, filtered_canny)
    canvas = np.stack([combined, combined, combined], axis=-1)
    return Image.fromarray(canvas)


def _compute_geometry_maps(pil_img: Image.Image) -> tuple[Image.Image, Image.Image]:
    """Строит карту глубины (Depth) и карту контуров (Canny) для режима бережного редизайна."""
    depth_rgb = _get_raw_depth_map(pil_img)
    np_img = np.array(pil_img.convert("RGB"))
    h, w = np_img.shape[:2]
    gray = cv2.cvtColor(np_img, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 60, 155)
    if max(w, h) >= 900:
        edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)
    canny_rgb = Image.fromarray(cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB))
    return depth_rgb, canny_rgb


def _has_torch_sdpa() -> bool:
    """Проверяет доступность flash/SDPA-внимания PyTorch 2.x (O(N) по памяти вместо O(N²))."""
    try:
        import torch.nn.functional as F

        return hasattr(F, "scaled_dot_product_attention")
    except Exception:
        return False


def _apply_mem_saving(pipe, is_sdxl: bool = False) -> None:
    if (
        not is_sdxl
        and not _has_torch_sdpa()
        and not _PIPELINE_CACHE.get("sd15_ip_adapter_loaded")
        and hasattr(pipe, "enable_attention_slicing")
    ):
        try:
            pipe.enable_attention_slicing("auto")
        except Exception:
            pipe.enable_attention_slicing()
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    elif hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()
    if hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()
    elif hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()


def _wrap_vae_on_demand(vae_mod) -> None:
    """Переносит компактный 319 MB VAE на CUDA строго на время encode/decode (~0.6с вместо group-swap)."""
    if getattr(vae_mod, "_pd_vae_wrapped", False):
        return
    import functools
    import torch

    cuda_dev = torch.device("cuda")
    cpu_dev = torch.device("cpu")
    for meth_name in ("decode", "encode"):
        if not hasattr(vae_mod, meth_name):
            continue
        orig = getattr(vae_mod, meth_name)

        @functools.wraps(orig)
        def _wrapped(*args, __orig=orig, **kwargs):
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            vae_mod.to(cuda_dev)
            try:
                res = __orig(*args, **kwargs)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                return res
            finally:
                vae_mod.to(cpu_dev)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        setattr(vae_mod, meth_name, _wrapped)
    vae_mod._pd_vae_wrapped = True


def _strip_module_hooks(mod) -> None:
    """Безопасно снимает хуки accelerate/diffusers с модуля, списков модулей и всех подмодулей."""
    if mod is None:
        return
    if isinstance(mod, (list, tuple)):
        for item in mod:
            _strip_module_hooks(item)
        return
    try:
        from accelerate.hooks import remove_hook_from_module
        remove_hook_from_module(mod, recurse=True)
    except Exception:
        pass
    try:
        if hasattr(mod, "modules"):
            for sub in mod.modules():
                reg = getattr(sub, "_diffusers_hook", None)
                if reg is not None and getattr(reg, "hooks", None):
                    for hk in list(reg.hooks.keys()):
                        reg.remove_hook(hk)
    except Exception:
        pass


def _wrap_image_encoder_on_demand(image_encoder) -> None:
    """Переносит CLIP image_encoder на CUDA только при запасе VRAM >= 2.2 GB, иначе считает на CPU float32."""
    import torch

    if image_encoder is None or getattr(image_encoder, "_pd_ie_wrapped", False):
        return
    image_encoder.to(dtype=torch.float16, device="cpu")
    orig_fwd = image_encoder.forward

    def _move_tensors(obj, device, dtype=None):
        if torch.is_tensor(obj):
            if dtype is not None and obj.is_floating_point():
                return obj.to(device=device, dtype=dtype)
            return obj.to(device=device)
        if isinstance(obj, tuple):
            return tuple(_move_tensors(x, device, dtype) for x in obj)
        if isinstance(obj, list):
            return [_move_tensors(x, device, dtype) for x in obj]
        if isinstance(obj, dict):
            cls = type(obj)
            converted = {k: _move_tensors(v, device, dtype) for k, v in obj.items()}
            try:
                return cls(**converted)
            except Exception:
                return converted
        return obj

    def _detect_target_device(args, kwargs):
        for v in list(args) + list(kwargs.values()):
            if torch.is_tensor(v):
                return v.device
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _run_on_cpu_fp32(args, kwargs, out_device):
        args_cpu = _move_tensors(args, "cpu", torch.float32)
        kwargs_cpu = _move_tensors(kwargs, "cpu", torch.float32)
        image_encoder.to(dtype=torch.float32, device="cpu")
        out = orig_fwd(*args_cpu, **kwargs_cpu)
        return _move_tensors(out, out_device, torch.float16)

    @functools.wraps(orig_fwd)
    def _wrapped(*args, **kwargs):
        out_device = _detect_target_device(args, kwargs)
        has_cuda = torch.cuda.is_available()
        free_gb = 0.0
        if has_cuda:
            torch.cuda.empty_cache()
            try:
                free_b, _ = torch.cuda.mem_get_info(0)
                free_gb = float(free_b) / (1024.0 ** 3)
            except Exception:
                free_gb = 0.0

        with torch.inference_mode():
            if has_cuda and free_gb >= 2.2:
                try:
                    image_encoder.to(dtype=torch.float16, device="cuda")
                    args_c = [a.to("cuda") if torch.is_tensor(a) else a for a in args]
                    kwargs_c = {k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in kwargs.items()}
                    return orig_fwd(*args_c, **kwargs_c)
                except torch.cuda.OutOfMemoryError:
                    image_encoder.to(dtype=torch.float16, device="cpu")
                    torch.cuda.empty_cache()
                    return _run_on_cpu_fp32(args, kwargs, out_device)
                finally:
                    image_encoder.to(dtype=torch.float16, device="cpu")
                    torch.cuda.empty_cache()
            else:
                try:
                    return _run_on_cpu_fp32(args, kwargs, out_device)
                finally:
                    image_encoder.to(dtype=torch.float16, device="cpu")
                    if has_cuda:
                        torch.cuda.empty_cache()

    image_encoder.forward = _wrapped
    image_encoder._pd_ie_wrapped = True


def _set_sdpa_attn_processors(pipe) -> None:
    """Устанавливает AttnProcessor2_0 на UNet (если ещё нет IP-Adapter) и на все ControlNet."""
    from diffusers.models.attention_processor import AttnProcessor2_0

    unet = getattr(pipe, "unet", None)
    if unet is not None and hasattr(unet, "set_attn_processor"):
        procs = getattr(unet, "attn_processors", None) or {}
        has_ipa = any("IPAdapter" in type(p).__name__ for p in procs.values())
        if not has_ipa:
            unet.set_attn_processor(AttnProcessor2_0())

    cn = getattr(pipe, "controlnet", None)
    cn_list = []
    if cn is not None:
        if hasattr(cn, "nets"):
            cn_list.extend(list(cn.nets))
        elif isinstance(cn, (list, tuple)):
            cn_list.extend(list(cn))
        else:
            cn_list.append(cn)
    for mod in cn_list:
        if mod is not None and hasattr(mod, "set_attn_processor"):
            mod.set_attn_processor(AttnProcessor2_0())


def _sync_ip_adapter_refs(pipe, cache_keys: tuple[str, ...]) -> None:
    """Копирует ссылки на image_encoder и feature_extractor на все закэшированные пайплайны с общим UNet."""
    ie = getattr(pipe, "image_encoder", None)
    fe = getattr(pipe, "feature_extractor", None)
    for k in cache_keys:
        dst = _PIPELINE_CACHE.get(k)
        if dst is not None and dst is not pipe:
            if ie is not None and getattr(dst, "image_encoder", None) is None:
                dst.image_encoder = ie
            if fe is not None and getattr(dst, "feature_extractor", None) is None:
                dst.feature_extractor = fe


def _ensure_sd15_ip_adapter(pipe) -> bool:
    """Лениво подключает IP-Adapter Plus SD 1.5 (с сохранением SDPA AttnProcessor2_0 и безопасным image_encoder)."""
    sd15_keys = ("design_cn", "img2img_cn", "inpaint_cn", "txt2img")
    if _PIPELINE_CACHE.get("sd15_ip_adapter_loaded"):
        for src_p in (_PIPELINE_CACHE.get(k) for k in sd15_keys):
            if src_p is not None and src_p is not pipe:
                if getattr(pipe, "image_encoder", None) is None and getattr(src_p, "image_encoder", None) is not None:
                    pipe.image_encoder = src_p.image_encoder
                if getattr(pipe, "feature_extractor", None) is None and getattr(src_p, "feature_extractor", None) is not None:
                    pipe.feature_extractor = src_p.feature_extractor
        _sync_ip_adapter_refs(pipe, sd15_keys)
        return True
    if _PIPELINE_CACHE.get("sd15_ip_adapter_failed"):
        return False
    if not hasattr(pipe, "load_ip_adapter"):
        return False
    try:
        import torch

        if _has_torch_sdpa():
            # Сохраняем O(N) SDPA AttnProcessor2_0 на UNet и ControlNet (не вызываем set_default_attn_processor -> O(N²)!)
            _set_sdpa_attn_processors(pipe)
        else:
            # Фолбэк для старых сборок PyTorch без SDPA: снимаем SlicedAttnProcessor, иначе diffusers падает без slice_size
            if hasattr(pipe, "disable_attention_slicing"):
                try:
                    pipe.disable_attention_slicing()
                except Exception:
                    pass
            if getattr(pipe, "unet", None) is not None and hasattr(pipe.unet, "set_default_attn_processor"):
                try:
                    pipe.unet.set_default_attn_processor()
                except Exception:
                    pass

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        local_flag = {"local_files_only": True} if is_sd15_ip_adapter_cached() else {}
        pipe.load_ip_adapter(
            "h94/IP-Adapter",
            subfolder="models",
            weight_name="ip-adapter-plus_sd15.safetensors",
            image_encoder_folder="models/image_encoder",
            torch_dtype=torch.float16,
            **local_flag,
        )
        if getattr(pipe, "image_encoder", None) is not None:
            _wrap_image_encoder_on_demand(pipe.image_encoder)
        _sync_ip_adapter_refs(pipe, sd15_keys)
        if _PIPELINE_CACHE.get("mode") == "cuda_direct" and torch.cuda.is_available():
            unet = getattr(pipe, "unet", None)
            needs_cuda = False
            if unet is not None:
                try:
                    needs_cuda = any(p.device.type != "cuda" for p in unet.parameters())
                except Exception:
                    needs_cuda = True
            if needs_cuda:
                try:
                    unet.to("cuda", dtype=torch.float16)
                except Exception:
                    for attr in ("unet", "controlnet", "vae", "text_encoder"):
                        _strip_module_hooks(getattr(pipe, attr, None))
                    if hasattr(pipe, "enable_model_cpu_offload"):
                        pipe.enable_model_cpu_offload()
                        _PIPELINE_CACHE["mode"] = "cuda_offload"
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _PIPELINE_CACHE["sd15_ip_adapter_loaded"] = True
        return True
    except Exception as exc:
        _PIPELINE_CACHE["sd15_ip_adapter_failed"] = True
        print(f"[IP-Adapter] Не удалось загрузить IP-Adapter SD 1.5 (работаем без него): {exc}")
        return False


def _ensure_sdxl_ip_adapter(pipe) -> bool:
    """Лениво подключает IP-Adapter Plus SDXL для единого 360°-стиля без перерасхода VRAM."""
    sdxl_keys = ("sdxl_design_cn", "sdxl_img2img_cn", "sdxl_inpaint_cn", "sdxl_txt2img")
    if _PIPELINE_CACHE.get("sdxl_ip_adapter_loaded"):
        for src_p in (_PIPELINE_CACHE.get(k) for k in sdxl_keys):
            if src_p is not None and src_p is not pipe:
                if getattr(pipe, "image_encoder", None) is None and getattr(src_p, "image_encoder", None) is not None:
                    pipe.image_encoder = src_p.image_encoder
                if getattr(pipe, "feature_extractor", None) is None and getattr(src_p, "feature_extractor", None) is not None:
                    pipe.feature_extractor = src_p.feature_extractor
        _sync_ip_adapter_refs(pipe, sdxl_keys)
        return True
    if _PIPELINE_CACHE.get("sdxl_ip_adapter_failed"):
        return False
    if not hasattr(pipe, "load_ip_adapter"):
        return False
    t_ipa = time.time()
    try:
        import torch

        for attr in ("unet", "controlnet", "text_encoder", "text_encoder_2", "vae", "image_encoder"):
            comp = getattr(pipe, attr, None)
            if comp is not None:
                _strip_module_hooks(comp)
                _safe_move_to_cpu(comp)
        _PIPELINE_CACHE["sdxl_offload_ready"] = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        pipe.load_ip_adapter(
            "h94/IP-Adapter",
            subfolder="sdxl_models",
            weight_name="ip-adapter-plus_sdxl_vit-h.safetensors",
            image_encoder_folder="models/image_encoder",
            torch_dtype=torch.float16,
            **_local_kw("h94/IP-Adapter"),
        )
        if getattr(pipe, "image_encoder", None) is not None:
            _wrap_image_encoder_on_demand(pipe.image_encoder)
        _sync_ip_adapter_refs(pipe, sdxl_keys)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        _activate_sdxl_offload(pipe)
        _PIPELINE_CACHE["sdxl_ip_adapter_loaded"] = True
        print(f"[IP-Adapter] SDXL loaded in {time.time() - t_ipa:.2f}s", flush=True)
        return True
    except Exception as exc:
        _PIPELINE_CACHE["sdxl_ip_adapter_failed"] = True
        print(f"[IP-Adapter] Не удалось загрузить IP-Adapter SDXL (работаем без него): {exc}", flush=True)
        _activate_sdxl_offload(pipe)
        return False


def _activate_sdxl_offload(pipe, force_sequential: bool = False) -> None:
    """Активирует оптимальный block-level offload (~4 GB peak VRAM, 0.6s VAE, без pinned-RAM bloat)."""
    try:
        import torch
    except Exception:
        return
    if not torch.cuda.is_available():
        _PIPELINE_CACHE["mode"] = "cpu"
        return

    use_seq = bool(force_sequential or _PIPELINE_CACHE.get("sdxl_force_seq"))
    if use_seq:
        prev_hooked = _PIPELINE_CACHE.get("_hooked_pipe")
        if prev_hooked is pipe and _PIPELINE_CACHE.get("mode") == "cuda_seq_offload":
            return
        for attr in ("unet", "controlnet", "vae", "text_encoder", "text_encoder_2", "image_encoder"):
            comp = getattr(pipe, attr, None)
            if comp is not None:
                _strip_module_hooks(comp)
                _safe_move_to_cpu(comp)
        _PIPELINE_CACHE["sdxl_offload_ready"] = False
        if hasattr(pipe, "enable_sequential_cpu_offload"):
            print("[SDXL] Переключение на sequential_cpu_offload (экономия VRAM)", flush=True)
            pipe.enable_sequential_cpu_offload()
            _PIPELINE_CACHE["mode"] = "cuda_seq_offload"
            _PIPELINE_CACHE["_hooked_pipe"] = pipe
        return

    if _PIPELINE_CACHE.get("sdxl_offload_ready"):
        return

    cuda_dev = torch.device("cuda")
    cpu_dev = torch.device("cpu")
    try:
        from diffusers.hooks import apply_group_offloading

        total_vram_gb = float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 3)
        if total_vram_gb <= 9.0:
            unet_blocks = 1 if _PIPELINE_CACHE.get("sdxl_ip_adapter_loaded") else 2
            group_cfg = (
                ("unet", unet_blocks),
                ("controlnet", 1),
                ("text_encoder", 12),
                ("text_encoder_2", 16),
            )
            use_non_blocking = False
        else:
            group_cfg = (
                ("unet", 4),
                ("controlnet", 4),
                ("text_encoder", 24),
                ("text_encoder_2", 32),
            )
            use_non_blocking = True

        for attr, n_blocks in group_cfg:
            comp = getattr(pipe, attr, None)
            if comp is not None:
                _strip_module_hooks(comp)
                apply_group_offloading(
                    comp,
                    onload_device=cuda_dev,
                    offload_device=cpu_dev,
                    offload_type="block_level",
                    num_blocks_per_group=n_blocks,
                    non_blocking=use_non_blocking,
                    use_stream=False,
                )
        if getattr(pipe, "vae", None) is not None:
            _wrap_vae_on_demand(pipe.vae)
        _PIPELINE_CACHE["sdxl_offload_ready"] = True
        _PIPELINE_CACHE["mode"] = "cuda_group_offload"
    except Exception:
        if hasattr(pipe, "enable_model_cpu_offload"):
            pipe.enable_model_cpu_offload()
            _PIPELINE_CACHE["mode"] = "cuda_offload"
            _PIPELINE_CACHE["_hooked_pipe"] = pipe


def _load_base_components_from_single_file(path: str, is_sdxl: bool, torch_dtype):
    """Загружает базовые веса из локального .safetensors/.ckpt файла для последующей сборки ControlNet-пайплайна."""
    from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline

    if is_sdxl:
        base_pipe = StableDiffusionXLPipeline.from_single_file(
            path,
            torch_dtype=torch_dtype,
            use_safetensors=path.lower().endswith(".safetensors"),
            local_files_only=True,
        )
        return (
            base_pipe.unet,
            base_pipe.text_encoder,
            base_pipe.tokenizer,
            base_pipe.text_encoder_2,
            base_pipe.tokenizer_2,
            base_pipe.vae,
        )
    base_pipe = StableDiffusionPipeline.from_single_file(
        path,
        torch_dtype=torch_dtype,
        use_safetensors=path.lower().endswith(".safetensors"),
        local_files_only=True,
        safety_checker=None,
        requires_safety_checker=False,
    )
    return (
        base_pipe.unet,
        base_pipe.text_encoder,
        base_pipe.tokenizer,
        None,
        None,
        base_pipe.vae,
    )


def _load_sd15_pipelines(sd15_model: str | None = None):
    """Собирает SD 1.5 пайплайны (epiCRealism или пользовательский чекпоинт + ControlNet Depth/Canny) на общих весах."""
    cache = _PIPELINE_CACHE
    model_id = resolve_sd15_model_id(sd15_model)
    if cache.get("active_engine") in ("sdxl", "sdxl_turbo") or cache.get("sdxl_design_cn") is not None:
        unload_sd_pipelines("sdxl")
    if cache.get("img2img_cn") is not None and cache.get("sd15_loaded_model") not in (None, model_id):
        unload_sd_pipelines("sd15")
    try:
        from modules.vggt_reconstructor import unload_vggt
        from modules.object_3d_gen import unload_triposr
        unload_vggt()
        unload_triposr()
    except Exception:
        pass

    import torch
    from diffusers import (
        AutoencoderKL,
        ControlNetModel,
        DPMSolverMultistepScheduler,
        StableDiffusionControlNetImg2ImgPipeline,
        StableDiffusionControlNetInpaintPipeline,
        StableDiffusionControlNetPipeline,
        StableDiffusionPipeline,
    )

    controlnets = cache.get("controlnet")
    if controlnets is None:
        cn_depth = ControlNetModel.from_pretrained(
            "lllyasviel/control_v11f1p_sd15_depth",
            torch_dtype=torch.float16,
            variant="fp16",
            **_local_kw("lllyasviel/control_v11f1p_sd15_depth"),
        )
        cn_canny = ControlNetModel.from_pretrained(
            "lllyasviel/control_v11p_sd15_canny",
            torch_dtype=torch.float16,
            variant="fp16",
            **_local_kw("lllyasviel/control_v11p_sd15_canny"),
        )
        controlnets = [cn_depth, cn_canny]
        cache["controlnet"] = controlnets

    img2img_pipe = cache.get("img2img_cn")
    if img2img_pipe is None:
        vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=torch.float16, **_local_kw("stabilityai/sd-vae-ft-mse"))
        if _is_single_weight_file(model_id):
            unet, text_enc, tok, _, _, _ = _load_base_components_from_single_file(model_id, is_sdxl=False, torch_dtype=torch.float16)
            img2img_pipe = StableDiffusionControlNetImg2ImgPipeline(
                vae=vae,
                text_encoder=text_enc,
                tokenizer=tok,
                unet=unet,
                controlnet=controlnets,
                scheduler=DPMSolverMultistepScheduler.from_pretrained(
                    SD15_BASE_MODEL, subfolder="scheduler", **_local_kw(SD15_BASE_MODEL)
                ),
                safety_checker=None,
                feature_extractor=None,
                requires_safety_checker=False,
            )
        else:
            fp_kw = {"local_files_only": True} if os.path.isdir(model_id) else _local_kw(model_id)
            img2img_pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
                model_id,
                controlnet=controlnets,
                vae=vae,
                torch_dtype=torch.float16,
                safety_checker=None,
                requires_safety_checker=False,
                **fp_kw,
            )
        img2img_pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            img2img_pipe.scheduler.config,
            use_karras_sigmas=True,
        )
        cache["img2img_cn"] = img2img_pipe
        cache["sd15_loaded_model"] = model_id

    _apply_mem_saving(img2img_pipe)
    if os.environ.get("TQDM_DISABLE") == "1" and hasattr(img2img_pipe, "set_progress_bar_config"):
        img2img_pipe.set_progress_bar_config(disable=True)

    if cache.get("active_engine") != "sd15" or not cache.get("mode"):
        gpu = get_gpu_status()
        if gpu["cuda"] and gpu["free_gb"] >= 4.8:
            img2img_pipe.to("cuda")
            cache["mode"] = "cuda_direct"
        elif gpu["cuda"]:
            img2img_pipe.enable_model_cpu_offload()
            cache["mode"] = "cuda_offload"
        else:
            cache["mode"] = "cpu"
        cache["active_engine"] = "sd15"

    design_cn_pipe = cache.get("design_cn")
    if design_cn_pipe is None:
        design_cn_pipe = StableDiffusionControlNetPipeline(
            vae=img2img_pipe.vae,
            text_encoder=img2img_pipe.text_encoder,
            tokenizer=img2img_pipe.tokenizer,
            unet=img2img_pipe.unet,
            controlnet=controlnets,
            scheduler=DPMSolverMultistepScheduler.from_config(img2img_pipe.scheduler.config, use_karras_sigmas=True),
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
        )
        cache["design_cn"] = design_cn_pipe
    _apply_mem_saving(design_cn_pipe)
    if os.environ.get("TQDM_DISABLE") == "1" and hasattr(design_cn_pipe, "set_progress_bar_config"):
        design_cn_pipe.set_progress_bar_config(disable=True)

    txt2img_pipe = cache.get("txt2img")
    if txt2img_pipe is None:
        txt2img_pipe = StableDiffusionPipeline(
            vae=img2img_pipe.vae,
            text_encoder=img2img_pipe.text_encoder,
            tokenizer=img2img_pipe.tokenizer,
            unet=img2img_pipe.unet,
            scheduler=DPMSolverMultistepScheduler.from_config(img2img_pipe.scheduler.config, use_karras_sigmas=True),
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
        )
        cache["txt2img"] = txt2img_pipe
    _apply_mem_saving(txt2img_pipe)
    if os.environ.get("TQDM_DISABLE") == "1" and hasattr(txt2img_pipe, "set_progress_bar_config"):
        txt2img_pipe.set_progress_bar_config(disable=True)

    inpaint_cn_pipe = cache.get("inpaint_cn")
    if inpaint_cn_pipe is None:
        inpaint_cn_pipe = StableDiffusionControlNetInpaintPipeline(
            vae=img2img_pipe.vae,
            text_encoder=img2img_pipe.text_encoder,
            tokenizer=img2img_pipe.tokenizer,
            unet=img2img_pipe.unet,
            controlnet=controlnets,
            scheduler=DPMSolverMultistepScheduler.from_config(img2img_pipe.scheduler.config, use_karras_sigmas=True),
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
        )
        cache["inpaint_cn"] = inpaint_cn_pipe
    _apply_mem_saving(inpaint_cn_pipe)
    if os.environ.get("TQDM_DISABLE") == "1" and hasattr(inpaint_cn_pipe, "set_progress_bar_config"):
        inpaint_cn_pipe.set_progress_bar_config(disable=True)

    return img2img_pipe, txt2img_pipe


def _load_controlnet_union_promax(torch_dtype):
    """Загружает xinsir/controlnet-union-sdxl-1.0 (версия ProMax с num_control_type=8)."""
    from diffusers import ControlNetUnionModel

    try:
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        t_cn = time.time()
        cfg_path = hf_hub_download(SDXL_CN_UNION_MODEL, "config_promax.json", **_local_kw(SDXL_CN_UNION_MODEL))
        w_path = hf_hub_download(SDXL_CN_UNION_MODEL, "diffusion_pytorch_model_promax.safetensors", **_local_kw(SDXL_CN_UNION_MODEL))
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        cn = ControlNetUnionModel.from_config(cfg)
        state_dict = load_file(w_path, device="cpu")
        try:
            cn.load_state_dict(state_dict, strict=True, assign=True)
        except TypeError:
            cn.load_state_dict(state_dict, strict=True)
        cn = cn.to(dtype=torch_dtype)
        cn.eval()
        print(f"[SDXL] ControlNet Union ProMax loaded in {time.time() - t_cn:.2f}s", flush=True)
        return cn
    except Exception:
        return ControlNetUnionModel.from_pretrained(SDXL_CN_UNION_MODEL, torch_dtype=torch_dtype, **_local_kw(SDXL_CN_UNION_MODEL))


def _load_sdxl_pipelines(turbo: bool = False, sdxl_model: str | None = None):
    """Собирает 4 SDXL + ControlNet Union ProMax пайплайна (RealVisXL / Juggernaut-XL, опц. 8-step Lightning LoRA)."""
    cache = _PIPELINE_CACHE
    model_id = resolve_sdxl_model_id(sdxl_model)
    if cache.get("active_engine") == "sd15" or cache.get("img2img_cn") is not None or cache.get("controlnet") is not None:
        unload_sd_pipelines("sd15", include_aux=True)
    if cache.get("sdxl_design_cn") is not None and (
        cache.get("sdxl_loaded_model") != model_id or bool(cache.get("sdxl_turbo_fused")) != bool(turbo)
    ):
        unload_sd_pipelines("sdxl")
    try:
        from modules.vggt_reconstructor import unload_vggt
        from modules.object_3d_gen import unload_triposr
        from modules.scene_layering import unload_layering_models
        unload_vggt()
        unload_triposr()
        unload_layering_models()
    except Exception:
        pass
    gc.collect()
    try:
        import torch as _t_clr
        if _t_clr.cuda.is_available():
            _t_clr.cuda.synchronize()
            _t_clr.cuda.empty_cache()
    except Exception:
        pass

    import torch
    from diffusers import (
        AutoencoderKL,
        DPMSolverMultistepScheduler,
        EulerDiscreteScheduler,
        StableDiffusionXLControlNetUnionImg2ImgPipeline,
        StableDiffusionXLControlNetUnionInpaintPipeline,
        StableDiffusionXLControlNetUnionPipeline,
        StableDiffusionXLPipeline,
    )

    cn_union = cache.get("sdxl_controlnet")
    if cn_union is None:
        cn_union = _load_controlnet_union_promax(torch.float16)
        cache["sdxl_controlnet"] = cn_union

    design_pipe = cache.get("sdxl_design_cn")
    if design_pipe is None:
        vae = AutoencoderKL.from_pretrained(SDXL_VAE_MODEL, torch_dtype=torch.float16, **_local_kw(SDXL_VAE_MODEL))
        if _is_single_weight_file(model_id):
            unet, te1, tok1, te2, tok2, _ = _load_base_components_from_single_file(model_id, is_sdxl=True, torch_dtype=torch.float16)
            design_pipe = StableDiffusionXLControlNetUnionPipeline(
                vae=vae,
                text_encoder=te1,
                text_encoder_2=te2,
                tokenizer=tok1,
                tokenizer_2=tok2,
                unet=unet,
                controlnet=cn_union,
                scheduler=DPMSolverMultistepScheduler.from_config(
                    {"beta_start": 0.00085, "beta_end": 0.012, "beta_schedule": "scaled_linear", "num_train_timesteps": 1000},
                    use_karras_sigmas=True,
                ),
                add_watermarker=False,
            )
        else:
            xl_kw = {"local_files_only": True} if os.path.isdir(model_id) else _local_kw(model_id)
            design_pipe = StableDiffusionXLControlNetUnionPipeline.from_pretrained(
                model_id,
                controlnet=cn_union,
                vae=vae,
                torch_dtype=torch.float16,
                variant="fp16",
                use_safetensors=True,
                add_watermarker=False,
                **xl_kw,
            )
        if turbo:
            try:
                from huggingface_hub import hf_hub_download

                t_fuse = time.time()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                lora_kw = {"local_files_only": True} if is_sdxl_turbo_cached() else {}
                lora_path = hf_hub_download(SDXL_TURBO_LORA_REPO, SDXL_TURBO_LORA_FILE, **lora_kw)
                design_pipe.load_lora_weights(lora_path)
                fused_dev = "cpu"
                if torch.cuda.is_available():
                    try:
                        design_pipe.unet.to("cuda", dtype=torch.float16)
                        design_pipe.fuse_lora()
                        design_pipe.unload_lora_weights()
                        fused_dev = "cuda"
                    except torch.cuda.OutOfMemoryError:
                        print("[SDXL Turbo] CUDA OOM при fuse_lora — выполняем слияние на CPU...", flush=True)
                        design_pipe.unet.to("cpu")
                        torch.cuda.empty_cache()
                        design_pipe.fuse_lora()
                        design_pipe.unload_lora_weights()
                        fused_dev = "cpu-oom-fallback"
                    finally:
                        design_pipe.unet.to("cpu")
                        gc.collect()
                        torch.cuda.synchronize()
                        torch.cuda.empty_cache()
                else:
                    design_pipe.fuse_lora()
                    design_pipe.unload_lora_weights()
                print(f"[SDXL Turbo] LoRA fused in {time.time() - t_fuse:.2f}s ({fused_dev})", flush=True)
                design_pipe.scheduler = EulerDiscreteScheduler.from_config(
                    design_pipe.scheduler.config,
                    timestep_spacing="trailing",
                    prediction_type="epsilon",
                )
                cache["sdxl_turbo_fused"] = True
            except Exception as exc:
                print(f"[SDXL Turbo] Не удалось подключить Lightning 8-step LoRA (продолжаем как обычный SDXL): {exc}", flush=True)
                design_pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                    design_pipe.scheduler.config,
                    use_karras_sigmas=True,
                )
                cache["sdxl_turbo_fused"] = False
        else:
            design_pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                design_pipe.scheduler.config,
                use_karras_sigmas=True,
            )
            cache["sdxl_turbo_fused"] = False
        cache["sdxl_design_cn"] = design_pipe
        cache["sdxl_loaded_model"] = model_id
    _apply_mem_saving(design_pipe, is_sdxl=True)

    def _mk_sched():
        if cache.get("sdxl_turbo_fused"):
            return EulerDiscreteScheduler.from_config(
                design_pipe.scheduler.config,
                timestep_spacing="trailing",
                prediction_type="epsilon",
            )
        return DPMSolverMultistepScheduler.from_config(design_pipe.scheduler.config, use_karras_sigmas=True)

    img2img_pipe = cache.get("sdxl_img2img_cn")
    if img2img_pipe is None:
        img2img_pipe = StableDiffusionXLControlNetUnionImg2ImgPipeline(
            vae=design_pipe.vae,
            text_encoder=design_pipe.text_encoder,
            text_encoder_2=design_pipe.text_encoder_2,
            tokenizer=design_pipe.tokenizer,
            tokenizer_2=design_pipe.tokenizer_2,
            unet=design_pipe.unet,
            controlnet=cn_union,
            scheduler=_mk_sched(),
            add_watermarker=False,
        )
        cache["sdxl_img2img_cn"] = img2img_pipe
    _apply_mem_saving(img2img_pipe, is_sdxl=True)

    txt2img_pipe = cache.get("sdxl_txt2img")
    if txt2img_pipe is None:
        txt2img_pipe = StableDiffusionXLPipeline(
            vae=design_pipe.vae,
            text_encoder=design_pipe.text_encoder,
            text_encoder_2=design_pipe.text_encoder_2,
            tokenizer=design_pipe.tokenizer,
            tokenizer_2=design_pipe.tokenizer_2,
            unet=design_pipe.unet,
            scheduler=_mk_sched(),
            add_watermarker=False,
        )
        cache["sdxl_txt2img"] = txt2img_pipe
    _apply_mem_saving(txt2img_pipe, is_sdxl=True)

    inpaint_pipe = cache.get("sdxl_inpaint_cn")
    if inpaint_pipe is None:
        inpaint_pipe = StableDiffusionXLControlNetUnionInpaintPipeline(
            vae=design_pipe.vae,
            text_encoder=design_pipe.text_encoder,
            text_encoder_2=design_pipe.text_encoder_2,
            tokenizer=design_pipe.tokenizer,
            tokenizer_2=design_pipe.tokenizer_2,
            unet=design_pipe.unet,
            controlnet=cn_union,
            scheduler=_mk_sched(),
            add_watermarker=False,
        )
        cache["sdxl_inpaint_cn"] = inpaint_pipe
    _apply_mem_saving(inpaint_pipe, is_sdxl=True)

    cache["active_engine"] = "sdxl_turbo" if cache.get("sdxl_turbo_fused") else "sdxl"
    return img2img_pipe, txt2img_pipe


def _load_pipelines(engine: str = DEFAULT_SD_ENGINE, sdxl_model: str | None = None, custom_model_path: str | None = None):
    """Загружает стек пайплайнов выбранного движка ('sdxl', 'sdxl_turbo' или 'sd15') и возвращает (img2img_cn, txt2img)."""
    eng = normalize_engine_name(engine)
    if eng == "sd15":
        return _load_sd15_pipelines(sd15_model=custom_model_path)
    return _load_sdxl_pipelines(turbo=(eng == "sdxl_turbo"), sdxl_model=custom_model_path or sdxl_model)


def _load_design_pipeline(engine: str = DEFAULT_SD_ENGINE, sdxl_model: str | None = None, custom_model_path: str | None = None):
    """Возвращает Txt2Img ControlNet пайплайн для выбранного движка ('sdxl', 'sdxl_turbo' или 'sd15')."""
    eng = normalize_engine_name(engine)
    if eng == "sd15":
        want_sd15 = resolve_sd15_model_id(custom_model_path)
        if (
            _PIPELINE_CACHE["design_cn"] is None
            or _PIPELINE_CACHE.get("active_engine") != "sd15"
            or _PIPELINE_CACHE.get("sd15_loaded_model") not in (None, want_sd15)
        ):
            _load_pipelines("sd15", custom_model_path=custom_model_path)
        return _PIPELINE_CACHE["design_cn"]
    want_turbo = eng == "sdxl_turbo"
    want_model = resolve_sdxl_model_id(custom_model_path or sdxl_model)
    if (
        _PIPELINE_CACHE["sdxl_design_cn"] is None
        or _PIPELINE_CACHE.get("active_engine") not in ("sdxl", "sdxl_turbo")
        or bool(_PIPELINE_CACHE.get("sdxl_turbo_fused")) != want_turbo
        or _PIPELINE_CACHE.get("sdxl_loaded_model") != want_model
    ):
        _load_pipelines(eng, sdxl_model=sdxl_model, custom_model_path=custom_model_path)
    return _PIPELINE_CACHE["sdxl_design_cn"]


def _load_inpaint_pipeline(engine: str = DEFAULT_SD_ENGINE, sdxl_model: str | None = None, custom_model_path: str | None = None):
    """Возвращает ControlNet Inpaint пайплайн для выбранного движка ('sdxl', 'sdxl_turbo' или 'sd15')."""
    eng = normalize_engine_name(engine)
    if eng == "sd15":
        want_sd15 = resolve_sd15_model_id(custom_model_path)
        if (
            _PIPELINE_CACHE["inpaint_cn"] is None
            or _PIPELINE_CACHE.get("active_engine") != "sd15"
            or _PIPELINE_CACHE.get("sd15_loaded_model") not in (None, want_sd15)
        ):
            _load_pipelines("sd15", custom_model_path=custom_model_path)
        return _PIPELINE_CACHE["inpaint_cn"]
    want_turbo = eng == "sdxl_turbo"
    want_model = resolve_sdxl_model_id(custom_model_path or sdxl_model)
    if (
        _PIPELINE_CACHE["sdxl_inpaint_cn"] is None
        or _PIPELINE_CACHE.get("active_engine") not in ("sdxl", "sdxl_turbo")
        or bool(_PIPELINE_CACHE.get("sdxl_turbo_fused")) != want_turbo
        or _PIPELINE_CACHE.get("sdxl_loaded_model") != want_model
    ):
        _load_pipelines(eng, sdxl_model=sdxl_model, custom_model_path=custom_model_path)
    return _PIPELINE_CACHE["sdxl_inpaint_cn"]


def _invoke_loader(loader_fn, engine: str, sdxl_model: str | None = None, custom_model_path: str | None = None):
    """Безопасно вызывает реальный loader(engine, sdxl_model, custom_model_path), loader(engine) или тестовый mock."""
    try:
        sig = inspect.signature(loader_fn)
        params = [p for p in sig.parameters.values() if p.kind != inspect.Parameter.VAR_KEYWORD]
        p_names = {p.name for p in params}
        if len(params) == 0:
            return loader_fn()
        kw = {}
        if "sdxl_model" in p_names and sdxl_model is not None:
            kw["sdxl_model"] = sdxl_model
        if "custom_model_path" in p_names and custom_model_path is not None:
            kw["custom_model_path"] = custom_model_path
        return loader_fn(engine, **kw)
    except TypeError:
        try:
            return loader_fn(engine)
        except TypeError:
            return loader_fn()


def _is_sdxl_pipe_obj(pipe, engine: str) -> bool:
    """Определяет, передавать ли аргументы SDXL Union (с поддержкой тестовых _DummyPipe)."""
    cls_name = type(pipe).__name__
    if "XL" in cls_name or "Union" in cls_name:
        return True
    if cls_name.startswith("_Dummy") or "StableDiffusionControlNet" in cls_name or cls_name == "StableDiffusionPipeline":
        return False
    return normalize_engine_name(engine) in ("sdxl", "sdxl_turbo")


class GenerationCancelledError(RuntimeError):
    """Исключение кооперативной отмены генерации пользователем на границе шага/этапа."""


def _check_cancelled(cancel_check) -> None:
    if cancel_check is not None and cancel_check():
        raise GenerationCancelledError("Генерация остановлена пользователем")


def _supports_step_callback(pipe) -> bool:
    """Проверяет, поддерживает ли пайплайн callback_on_step_end (включая **kwargs у тестовых заглушек)."""
    try:
        sig = inspect.signature(pipe.__call__)
        return "callback_on_step_end" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except Exception:
        return False


def _run_pipe_safe(pipe, call_kwargs: dict, seed: int, is_sdxl: bool, cancel_check=None, step_cb=None):
    """Запускает diffusers pipeline с поддержкой отмены по шагам, защитой от IndexError планировщика и OOM 8 GB VRAM."""
    import torch

    _check_cancelled(cancel_check)

    if is_sdxl:
        try:
            from modules.vggt_reconstructor import unload_vggt
            from modules.object_3d_gen import unload_triposr
            unload_vggt()
            unload_triposr()
        except Exception:
            pass
        _activate_sdxl_offload(pipe, force_sequential=False)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if _PIPELINE_CACHE.get("sdxl_ip_adapter_loaded") and "ip_adapter_image" not in call_kwargs:
            _ensure_sdxl_ip_adapter(pipe)
            if hasattr(pipe, "set_ip_adapter_scale"):
                pipe.set_ip_adapter_scale(0.0)
            call_kwargs = {**call_kwargs, "ip_adapter_image": Image.new("RGB", (224, 224), (128, 128, 128))}

    if not is_sdxl and _PIPELINE_CACHE.get("sd15_ip_adapter_loaded") and "ip_adapter_image" not in call_kwargs:
        _ensure_sd15_ip_adapter(pipe)
        if hasattr(pipe, "set_ip_adapter_scale"):
            pipe.set_ip_adapter_scale(0.0)
        call_kwargs = {**call_kwargs, "ip_adapter_image": Image.new("RGB", (224, 224), (128, 128, 128))}

    if (cancel_check is not None or step_cb is not None) and _supports_step_callback(pipe):
        prev_cb = call_kwargs.get("callback_on_step_end")
        total_steps = int(call_kwargs.get("num_inference_steps", 0) or 0)

        def _step_cancel_cb(p, step_idx, timestep, callback_kwargs):
            _check_cancelled(cancel_check)
            if callable(step_cb):
                try:
                    step_cb(int(step_idx) + 1, total_steps)
                except Exception:
                    pass
            if callable(prev_cb):
                res = prev_cb(p, step_idx, timestep, callback_kwargs)
                if res is not None:
                    callback_kwargs = res
            return callback_kwargs

        call_kwargs = {**call_kwargs, "callback_on_step_end": _step_cancel_cb}

    if hasattr(pipe, "scheduler") and hasattr(pipe.scheduler, "_step_index"):
        pipe.scheduler._step_index = None

    use_cuda_gen = (
        torch.cuda.is_available()
        and not is_sdxl
        and _PIPELINE_CACHE.get("mode") == "cuda_direct"
    )
    generator = torch.Generator(device="cuda" if use_cuda_gen else "cpu").manual_seed(int(seed))

    try:
        return pipe(**call_kwargs, generator=generator)
    except GenerationCancelledError:
        raise
    except torch.cuda.OutOfMemoryError:
        _check_cancelled(cancel_check)
        print("[GPU OOM] Переполнение VRAM — очищаем кэш и переключаемся на sequential_cpu_offload...", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        if is_sdxl and hasattr(pipe, "enable_sequential_cpu_offload"):
            _PIPELINE_CACHE["sdxl_force_seq"] = True
            _activate_sdxl_offload(pipe, force_sequential=True)
        elif hasattr(pipe, "enable_model_cpu_offload"):
            for attr in ("unet", "controlnet", "vae", "text_encoder"):
                _strip_module_hooks(getattr(pipe, attr, None))
            pipe.enable_model_cpu_offload()
            _PIPELINE_CACHE["mode"] = "cuda_offload"

        if hasattr(pipe, "scheduler") and hasattr(pipe.scheduler, "_step_index"):
            pipe.scheduler._step_index = None
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        return pipe(**call_kwargs, generator=generator)


def design_room_from_photo(
    source_image: Image.Image,
    prompt_en: str,
    negative_en: str,
    seed: int = 42,
    geometry_flex: float = 0.50,
    guidance_end: float = 0.50,
    steps: int = 26,
    guidance_scale: float = 8.0,
    soft_depth_map: Image.Image | None = None,
    arch_lines_map: Image.Image | None = None,
    normal_map: Image.Image | None = None,
    engine: str = DEFAULT_SD_ENGINE,
    sdxl_model: str | None = None,
    custom_model_path: str | None = None,
    light_type: str = "",
    is_layout_render: bool = False,
    style_ref_image: Image.Image | None = None,
    ip_adapter_scale: float = 0.45,
    strict_style_lock: bool = False,
    max_side_override: int | None = None,
    step_cb=None,
    cancel_check=None,
) -> tuple[Image.Image, Image.Image, Image.Image]:
    """
    Генерирует ПОЛНОСТЬЮ НОВЫЙ ремонт и мебель с нуля по геометрии комнаты с фото
    или 3D-сцены конструктора (.glb -> Depth + Edges + Normal).
    Возвращает (designed_image, soft_depth_map, arch_lines_map).
    """
    _check_cancelled(cancel_check)
    import math
    eng = normalize_engine_name(engine)
    is_xl_eng = eng in ("sdxl", "sdxl_turbo")
    target_max = int(max_side_override) if max_side_override else (1024 if is_xl_eng else 768)
    target_mult = 16 if is_xl_eng else 8

    prepared = _resize_for_sd(source_image, max_side=target_max, mult=target_mult)
    w, h = prepared.size

    if soft_depth_map is None:
        soft_depth_map = _compute_structural_depth_map(prepared)
    else:
        soft_depth_map = soft_depth_map.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)

    if arch_lines_map is None:
        arch_lines_map = _compute_architectural_lines(prepared)
    else:
        arch_lines_map = arch_lines_map.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)

    _check_cancelled(cancel_check)
    design_pipe = _invoke_loader(_load_design_pipeline, eng, sdxl_model=sdxl_model, custom_model_path=custom_model_path)
    is_sdxl = _is_sdxl_pipe_obj(design_pipe, eng)

    if is_layout_render:
        # Сбалансированный ControlNet для техсцены: держим геометрию без пунктира/скетча от Canny
        if is_sdxl:
            depth_scale = round(min(0.84, max(0.62, float(geometry_flex) * 1.15)), 2)
            lines_scale = round(min(0.56, max(0.36, float(geometry_flex) * 0.78)), 2)
            depth_end = round(min(0.84, max(0.68, float(guidance_end) + 0.08)), 2)
            lines_end = round(min(0.76, max(0.58, float(guidance_end) + 0.04)), 2)
        else:
            depth_scale = round(min(0.76, max(0.58, float(geometry_flex) * 1.05)), 2)
            lines_scale = round(min(0.48, max(0.30, float(geometry_flex) * 0.65)), 2)
            depth_end = round(min(0.82, max(0.68, float(guidance_end) + 0.08)), 2)
            lines_end = round(min(0.70, max(0.56, float(guidance_end))), 2)
    elif is_sdxl:
        # В ControlNetUnionModel с 2+ условиями scale ослабляет только входной condition перед sample,
        # поэтому усиливаем масштаб и глубину шагов, чтобы SDXL держал геометрию комнаты не хуже SD 1.5
        depth_scale = round(min(0.95, max(0.45, float(geometry_flex) * 1.38)), 2)
        lines_scale = round(min(0.88, max(0.38, float(geometry_flex) * 1.18)), 2)
        depth_end = round(min(0.90, max(0.62, float(guidance_end) + 0.24)), 2)
        lines_end = round(min(0.94, depth_end + 0.14), 2)
    else:
        # Усиливаем удержание геометрии стен и мебели для SD 1.5, чтобы не перестраивал комнату на каждом углу
        depth_scale = round(min(0.95, max(0.70, float(geometry_flex) * 1.25)), 2)
        lines_scale = round(min(0.85, max(0.52, float(geometry_flex) * 0.95)), 2)
        depth_end = round(min(0.90, max(0.76, float(guidance_end) + 0.14)), 2)
        lines_end = round(min(0.94, depth_end + 0.10), 2)

    if is_sdxl:
        p1, p2, n1, n2 = build_sdxl_dual_prompts(
            prompt_en=prompt_en,
            negative_en=negative_en,
            light_type=light_type,
            is_layout_render=is_layout_render,
        )
        ctrl_imgs = [soft_depth_map, arch_lines_map]
        ctrl_modes = [CN_UNION_DEPTH, CN_UNION_CANNY]
        ctrl_scales = [depth_scale, lines_scale]
        ctrl_starts = [0.0, 0.0]
        ctrl_ends = [depth_end, lines_end]

        if normal_map is not None:
            norm_rgb = normal_map.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
            ctrl_imgs.append(norm_rgb)
            ctrl_modes.append(CN_UNION_NORMAL)
            normal_scale = round(min(0.75, max(0.38, depth_scale * 0.85)), 2) if is_layout_render else round(min(0.62, max(0.25, depth_scale * 0.70)), 2)
            ctrl_scales.append(normal_scale)
            ctrl_starts.append(0.0)
            ctrl_ends.append(round(min(0.88 if is_layout_render else 0.82, depth_end + 0.10), 2))

        is_turbo = eng == "sdxl_turbo" and bool(_PIPELINE_CACHE.get("sdxl_turbo_fused"))
        eff_steps = (8 if int(steps) >= 12 else max(4, int(steps))) if is_turbo else int(steps)
        sdxl_cfg = (
            round(max(1.5, min(2.8, float(guidance_scale) if float(guidance_scale) <= 3.5 else 2.0)), 2)
            if is_turbo
            else round(max(4.5, min(7.0, float(guidance_scale))), 2)
        )
        call_kwargs = dict(
            prompt=p1,
            prompt_2=p2,
            negative_prompt=n1,
            negative_prompt_2=n2,
            control_image=ctrl_imgs,
            control_mode=ctrl_modes,
            width=w,
            height=h,
            controlnet_conditioning_scale=ctrl_scales,
            control_guidance_start=ctrl_starts,
            control_guidance_end=ctrl_ends,
            num_inference_steps=eff_steps,
            guidance_scale=sdxl_cfg,
        )
        if style_ref_image is not None and _ensure_sdxl_ip_adapter(design_pipe):
            eff_xl_ip = round(min(0.68, max(0.45, float(ip_adapter_scale))), 2) if strict_style_lock else float(ip_adapter_scale)
            if hasattr(design_pipe, "set_ip_adapter_scale"):
                design_pipe.set_ip_adapter_scale(eff_xl_ip)
            call_kwargs["ip_adapter_image"] = style_ref_image.convert("RGB")
        elif _PIPELINE_CACHE.get("sdxl_ip_adapter_loaded") and hasattr(design_pipe, "set_ip_adapter_scale"):
            design_pipe.set_ip_adapter_scale(0.0)
            call_kwargs["ip_adapter_image"] = prepared
    else:
        sd15_cfg = (
            round(max(5.0, min(6.8, float(guidance_scale))), 2)
            if is_layout_render
            else float(guidance_scale)
        )
        call_kwargs = dict(
            prompt=prompt_en,
            negative_prompt=negative_en,
            image=[soft_depth_map, arch_lines_map],
            width=w,
            height=h,
            controlnet_conditioning_scale=[depth_scale, lines_scale],
            control_guidance_start=[0.0, 0.0],
            control_guidance_end=[depth_end, lines_end],
            num_inference_steps=int(steps),
            guidance_scale=sd15_cfg,
        )
        if style_ref_image is not None and _ensure_sd15_ip_adapter(design_pipe):
            if strict_style_lock:
                sd15_ip_scale = round(min(0.36, max(0.22, float(ip_adapter_scale))), 2)
            else:
                sd15_ip_scale = round(min(0.28, max(0.18, float(ip_adapter_scale) * 0.72)), 2)
            if hasattr(design_pipe, "set_ip_adapter_scale"):
                design_pipe.set_ip_adapter_scale(sd15_ip_scale)
            call_kwargs["ip_adapter_image"] = style_ref_image.convert("RGB")
        elif _PIPELINE_CACHE.get("sd15_ip_adapter_loaded") and hasattr(design_pipe, "set_ip_adapter_scale"):
            design_pipe.set_ip_adapter_scale(0.0)
            call_kwargs["ip_adapter_image"] = prepared

    out = _run_pipe_safe(design_pipe, call_kwargs, seed=seed, is_sdxl=is_sdxl, cancel_check=cancel_check, step_cb=step_cb)
    return out.images[0], soft_depth_map, arch_lines_map


def _harmonize_sd15_view_to_ref(pil_img: Image.Image, ref_img: Image.Image | None, strength: float = 0.35) -> Image.Image:
    """Мягко выравнивает тональность и цветовую температуру ракурса SD 1.5 к 1-му опорному кадру."""
    if pil_img is None or ref_img is None:
        return pil_img
    try:
        src_lab = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2LAB).astype(np.float32)
        ref_lab = cv2.cvtColor(np.array(ref_img.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)), cv2.COLOR_RGB2LAB).astype(np.float32)
        out_lab = src_lab.copy()
        for ch in range(3):
            s_mean, s_std = float(src_lab[..., ch].mean()), max(4.0, float(src_lab[..., ch].std()))
            r_mean, r_std = float(ref_lab[..., ch].mean()), max(4.0, float(ref_lab[..., ch].std()))
            shifted = (src_lab[..., ch] - s_mean) * (r_std / s_std) + r_mean
            out_lab[..., ch] = (1.0 - strength) * src_lab[..., ch] + strength * shifted
        out_u8 = np.clip(out_lab, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(cv2.cvtColor(out_u8, cv2.COLOR_LAB2RGB))
    except Exception:
        return pil_img


def generate_design_variants(
    source_image: Image.Image | list[Image.Image] | None,
    styles: list[str],
    room_type: str,
    area: float = 15.0,
    wishes: str = "",
    room_shell_en: str = "",
    seed: int = 42,
    geometry_flex: float = 0.50,
    guidance_end: float = 0.50,
    steps: int = 26,
    guidance_scale: float = 8.0,
    mode: str = "full_design",
    strength: float = 0.84,
    geometry_scale: float = 0.75,
    progress_cb=None,
    custom_prompt: str = "",
    engine: str = DEFAULT_SD_ENGINE,
    sdxl_model: str | None = None,
    custom_model_path: str | None = None,
    light_type: str = "",
    cancel_check=None,
) -> list[dict]:
    """
    Генерирует серию стилевых дизайн-проектов (для 1–N ракурсов или по тексту)
    с поддержкой движков 'sdxl' (RealVisXL/Juggernaut-XL), 'sdxl_turbo' (8 шагов) и 'sd15' (epiCRealism + IP-Adapter).
    """
    eng = normalize_engine_name(engine)
    is_xl_eng = eng in ("sdxl", "sdxl_turbo")
    if isinstance(source_image, list):
        src_list = [img for img in source_image if img is not None]
    elif source_image is not None:
        src_list = [source_image]
    else:
        src_list = []

    is_low_vram = False
    try:
        import torch as _t_vram
        if _t_vram.cuda.is_available():
            is_low_vram = (float(_t_vram.cuda.get_device_properties(0).total_memory) / (1024.0 ** 3)) <= 8.5
    except Exception:
        pass
    target_max = (896 if (is_low_vram and len(src_list) >= 2) else 1024) if is_xl_eng else 768
    target_mult = 16 if is_xl_eng else 8

    precomputed = []
    for src in src_list:
        _check_cancelled(cancel_check)
        prep = _resize_for_sd(src, max_side=target_max, mult=target_mult)
        if mode == "full_design":
            s_depth = _compute_structural_depth_map(prep)
            a_lines = _compute_architectural_lines(prep)
            precomputed.append((src, s_depth, a_lines))
        else:
            d_map, c_map = _compute_geometry_maps(prep)
            precomputed.append((src, d_map, c_map))

    results = []
    total_jobs = len(styles) * max(1, len(precomputed))
    done_jobs = 0

    # Для серии из 2+ фото на SDXL загружаем пайплайн + IP-Adapter один раз до 1-го кадра,
    # чтобы не перестраивать offload-хуки между ракурсами 1 и 2.
    if is_xl_eng and len(precomputed) >= 2:
        try:
            if progress_cb is not None:
                progress_cb(0, total_jobs, "Загрузка SDXL + IP-Adapter...")
            if mode == "full_design":
                _pre_pipe = _invoke_loader(_load_design_pipeline, eng, sdxl_model=sdxl_model, custom_model_path=custom_model_path)
            else:
                _pre_pipe, _ = _invoke_loader(_load_pipelines, eng, sdxl_model=sdxl_model, custom_model_path=custom_model_path)
            if _pre_pipe is not None and hasattr(_pre_pipe, "load_ip_adapter"):
                _ensure_sdxl_ip_adapter(_pre_pipe)
        except Exception:
            pass

    for idx, style_key in enumerate(styles):
        _check_cancelled(cancel_check)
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

        views = []
        t_style_start = time.time()

        if precomputed:
            if not is_sd_engine_warm(eng) and progress_cb is not None:
                progress_cb(done_jobs, total_jobs, f"Загрузка {eng.upper()} в GPU...")
                # Сразу загружаем пайплайн, чтобы статус «Загрузка ... в GPU...» не перезатёрся мгновенно
                try:
                    if mode == "full_design":
                        _invoke_loader(_load_design_pipeline, eng, sdxl_model=sdxl_model, custom_model_path=custom_model_path)
                    else:
                        _invoke_loader(_load_pipelines, eng, sdxl_model=sdxl_model, custom_model_path=custom_model_path)
                except Exception:
                    pass
            first_ref_img = None
            for v_idx, (src_img, map_a, map_b) in enumerate(precomputed):
                _check_cancelled(cancel_check)
                if progress_cb is not None:
                    progress_cb(
                        done_jobs,
                        total_jobs,
                        f"{style_key} (ракурс {v_idx + 1}/{len(precomputed)})",
                    )
                t_v = time.time()
                view_seed = style_seed + v_idx * 3

                def _mk_step_cb(_dj=done_jobs, _sk=style_key, _vi=v_idx, _nv=len(precomputed)):
                    if progress_cb is None:
                        return None
                    def _cb(s_cur: int, s_tot: int):
                        progress_cb(_dj, total_jobs, f"{_sk} (ракурс {_vi + 1}/{_nv} • шаг {s_cur}/{s_tot})")
                    return _cb

                if mode == "full_design":
                    extra_style_kw = {"style_ref_image": first_ref_img, "ip_adapter_scale": 0.45} if first_ref_img is not None else {}
                    out_img, depth_used, lines_used = design_room_from_photo(
                        source_image=src_img,
                        prompt_en=(
                            f"{prompt_en}, unified color palette, matching materials across all room angles"
                            if len(precomputed) >= 2
                            else prompt_en
                        ),
                        negative_en=negative_en,
                        seed=view_seed,
                        geometry_flex=geometry_flex,
                        guidance_end=guidance_end,
                        steps=steps,
                        guidance_scale=guidance_scale,
                        soft_depth_map=map_a,
                        arch_lines_map=map_b,
                        engine=eng,
                        sdxl_model=sdxl_model,
                        custom_model_path=custom_model_path,
                        light_type=light_type,
                        max_side_override=target_max if is_xl_eng else None,
                        step_cb=_mk_step_cb(),
                        cancel_check=cancel_check,
                        **extra_style_kw,
                    )
                    if eng == "sd15" and first_ref_img is not None:
                        lab_str = 0.22 if _PIPELINE_CACHE.get("sd15_ip_adapter_loaded") else 0.38
                        out_img = _harmonize_sd15_view_to_ref(out_img, first_ref_img, strength=lab_str)
                    if first_ref_img is None:
                        first_ref_img = out_img
                    views.append({
                        "view_idx": v_idx,
                        "before": src_img,
                        "image": out_img,
                        "depth": depth_used,
                        "arch_lines": lines_used,
                        "canny": None,
                        "seed": view_seed,
                        "elapsed": round(time.time() - t_v, 1),
                    })
                else:
                    extra_style_kw = {"style_ref_image": first_ref_img, "ip_adapter_scale": 0.45} if first_ref_img is not None else {}
                    out_img, d_map, c_map = redesign_room_local(
                        source_image=src_img,
                        prompt_en=prompt_en,
                        negative_en=negative_en,
                        seed=view_seed,
                        strength=strength,
                        geometry_scale=geometry_scale,
                        steps=steps,
                        guidance_scale=guidance_scale,
                        precomputed_maps=(map_a, map_b),
                        engine=eng,
                        sdxl_model=sdxl_model,
                        custom_model_path=custom_model_path,
                        light_type=light_type,
                        max_side_override=target_max if is_xl_eng else None,
                        step_cb=_mk_step_cb(),
                        cancel_check=cancel_check,
                        **extra_style_kw,
                    )
                    if first_ref_img is None:
                        first_ref_img = out_img
                    views.append({
                        "view_idx": v_idx,
                        "before": src_img,
                        "image": out_img,
                        "depth": d_map,
                        "arch_lines": None,
                        "canny": c_map,
                        "seed": view_seed,
                        "elapsed": round(time.time() - t_v, 1),
                    })
                done_jobs += 1
                gc.collect()
                try:
                    import torch as _t_clr
                    if _t_clr.cuda.is_available():
                        _t_clr.cuda.empty_cache()
                except Exception:
                    pass
        else:
            if progress_cb is not None:
                progress_cb(done_jobs, total_jobs, style_key)
            t_v = time.time()
            out_img = generate_interior_txt2img_local(
                prompt_en=prompt_en,
                negative_en=negative_en,
                seed=style_seed,
                width=1024 if eng == "sdxl" else 768,
                height=688 if eng == "sdxl" else 512,
                steps=steps,
                guidance_scale=guidance_scale,
                engine=eng,
                custom_model_path=custom_model_path,
                light_type=light_type,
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
            "depth": views[0]["depth"],
            "arch_lines": views[0].get("arch_lines"),
            "views": views,
            "seed": style_seed,
            "elapsed": round(time.time() - t_style_start, 1),
            "prompt": prompt_en,
            "prompt_en": prompt_en,
            "negative": negative_en,
            "negative_en": negative_en,
            "engine": eng,
        })

    if progress_cb is not None:
        progress_cb(total_jobs, total_jobs, "Готово")

    return results


def redesign_room_local(
    source_image: Image.Image,
    prompt_en: str,
    negative_en: str,
    seed: int = 42,
    strength: float = 0.84,
    geometry_scale: float = 0.75,
    steps: int = 26,
    guidance_scale: float = 7.5,
    precomputed_maps=None,
    engine: str = DEFAULT_SD_ENGINE,
    sdxl_model: str | None = None,
    custom_model_path: str | None = None,
    light_type: str = "",
    style_ref_image: Image.Image | None = None,
    ip_adapter_scale: float = 0.45,
    max_side_override: int | None = None,
    step_cb=None,
    cancel_check=None,
) -> tuple[Image.Image, Image.Image, Image.Image]:
    """
    Выполняет бережный локальный Img2Img + ControlNet редизайн комнаты
    (сохраняя окна, стены и существующую расстановку мебели).
    """
    _check_cancelled(cancel_check)
    import math
    eng = normalize_engine_name(engine)
    is_xl_eng = eng in ("sdxl", "sdxl_turbo")
    target_max = int(max_side_override) if max_side_override else (1024 if is_xl_eng else 768)
    target_mult = 16 if is_xl_eng else 8
    prepared_img = _resize_for_sd(source_image, max_side=target_max, mult=target_mult)
    w, h = prepared_img.size

    if precomputed_maps is not None:
        depth_map, canny_map = precomputed_maps
        depth_map = depth_map.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
        canny_map = canny_map.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
    else:
        depth_map, canny_map = _compute_geometry_maps(prepared_img)

    img2img_pipe, _ = _invoke_loader(_load_pipelines, eng, sdxl_model=sdxl_model, custom_model_path=custom_model_path)
    is_sdxl = _is_sdxl_pipe_obj(img2img_pipe, eng)

    if is_sdxl:
        depth_weight = round(min(0.90, max(0.48, float(geometry_scale) * 0.98)), 2)
        canny_weight = round(min(0.78, max(0.40, float(geometry_scale) * 0.78)), 2)
        eff_strength = round(min(float(strength), 0.82), 2)
        p1, p2, n1, n2 = build_sdxl_dual_prompts(
            prompt_en=prompt_en,
            negative_en=negative_en,
            light_type=light_type,
        )
        is_turbo = eng == "sdxl_turbo" and bool(_PIPELINE_CACHE.get("sdxl_turbo_fused"))
        eff_steps = (8 if int(steps) >= 12 else max(4, int(steps))) if is_turbo else int(steps)
        sdxl_cfg = (
            round(max(1.5, min(2.8, float(guidance_scale) if float(guidance_scale) <= 3.5 else 2.0)), 2)
            if is_turbo
            else round(max(4.5, min(7.0, float(guidance_scale))), 2)
        )
        call_kwargs = dict(
            prompt=p1,
            prompt_2=p2,
            negative_prompt=n1,
            negative_prompt_2=n2,
            image=prepared_img,
            control_image=[depth_map, canny_map],
            control_mode=[CN_UNION_DEPTH, CN_UNION_CANNY],
            strength=eff_strength,
            controlnet_conditioning_scale=[depth_weight, canny_weight],
            control_guidance_start=[0.0, 0.0],
            control_guidance_end=[0.92, 0.92],
            num_inference_steps=eff_steps,
            guidance_scale=sdxl_cfg,
        )
        if style_ref_image is not None and _ensure_sdxl_ip_adapter(img2img_pipe):
            if hasattr(img2img_pipe, "set_ip_adapter_scale"):
                img2img_pipe.set_ip_adapter_scale(float(ip_adapter_scale))
            call_kwargs["ip_adapter_image"] = style_ref_image.convert("RGB")
        elif _PIPELINE_CACHE.get("sdxl_ip_adapter_loaded") and hasattr(img2img_pipe, "set_ip_adapter_scale"):
            img2img_pipe.set_ip_adapter_scale(0.0)
            call_kwargs["ip_adapter_image"] = prepared_img
    else:
        depth_weight = round(geometry_scale * 0.85, 2)
        canny_weight = round(geometry_scale * 0.48, 2)
        call_kwargs = dict(
            prompt=prompt_en,
            negative_prompt=negative_en,
            image=prepared_img,
            control_image=[depth_map, canny_map],
            strength=float(strength),
            controlnet_conditioning_scale=[depth_weight, canny_weight],
            control_guidance_end=0.90,
            num_inference_steps=int(steps),
            guidance_scale=float(guidance_scale),
        )
        if style_ref_image is not None and _ensure_sd15_ip_adapter(img2img_pipe):
            sd15_ip_scale = round(min(0.42, max(0.20, float(ip_adapter_scale) * 0.72)), 2)
            if hasattr(img2img_pipe, "set_ip_adapter_scale"):
                img2img_pipe.set_ip_adapter_scale(sd15_ip_scale)
            call_kwargs["ip_adapter_image"] = style_ref_image.convert("RGB")
        elif _PIPELINE_CACHE.get("sd15_ip_adapter_loaded") and hasattr(img2img_pipe, "set_ip_adapter_scale"):
            img2img_pipe.set_ip_adapter_scale(0.0)
            call_kwargs["ip_adapter_image"] = prepared_img

    out = _run_pipe_safe(img2img_pipe, call_kwargs, seed=seed, is_sdxl=is_sdxl, cancel_check=cancel_check, step_cb=step_cb)
    return out.images[0], depth_map, canny_map


def generate_interior_txt2img_local(
    prompt_en: str,
    negative_en: str,
    seed: int = 42,
    width: int = 768,
    height: int = 512,
    steps: int = 25,
    guidance_scale: float = 7.5,
    engine: str = DEFAULT_SD_ENGINE,
    custom_model_path: str | None = None,
    light_type: str = "",
    cancel_check=None,
) -> Image.Image:
    """Локальная генерация интерьера с нуля (без входного фото)."""
    _check_cancelled(cancel_check)
    import math
    eng = normalize_engine_name(engine)
    _, txt2img_pipe = _invoke_loader(_load_pipelines, eng, custom_model_path=custom_model_path)
    is_sdxl = _is_sdxl_pipe_obj(txt2img_pipe, eng)

    if is_sdxl:
        p1, p2, n1, n2 = build_sdxl_dual_prompts(
            prompt_en=prompt_en,
            negative_en=negative_en,
            light_type=light_type,
        )
        w = max(768, int(round(width / 16) * 16))
        h = max(512, int(round(height / 16) * 16))
        if w == 768 and h == 512:
            w, h = 1024, 688
        call_kwargs = dict(
            prompt=p1,
            prompt_2=p2,
            negative_prompt=n1,
            negative_prompt_2=n2,
            width=w,
            height=h,
            num_inference_steps=int(steps),
            guidance_scale=round(max(4.5, min(7.0, float(guidance_scale))), 2),
        )
    else:
        call_kwargs = dict(
            prompt=prompt_en,
            negative_prompt=negative_en,
            width=int(width),
            height=int(height),
            num_inference_steps=int(steps),
            guidance_scale=float(guidance_scale),
        )

    out = _run_pipe_safe(txt2img_pipe, call_kwargs, seed=seed, is_sdxl=is_sdxl, cancel_check=cancel_check)
    return out.images[0]


def generate_free_render(
    style: str,
    room: str,
    area: float,
    angle: str,
    wishes: str = "",
    room_shell_en: str = "",
    engine: str = DEFAULT_SD_ENGINE,
):
    """Совместимая обёртка: рендерит интерьер с нуля без входного фото."""
    prompt, negative = build_style_prompt(
        style=style,
        room_type=room,
        area=area,
        mode="full_design",
        wishes=wishes,
        room_shell_en=room_shell_en,
    )
    return generate_interior_txt2img_local(prompt, negative, seed=42, engine=engine)


def build_object_mask(
    image: Image.Image,
    bbox_norm: list[float] | tuple[float, ...] | None = None,
    uv: list[float] | tuple[float, float] | None = None,
    depth_map: Image.Image | None = None,
    expand_px: int = 12,
    radius_ratio: float = 0.14,
    allow_sam: bool = True,
) -> Image.Image:
    """
    Строит мягкую маску (PIL 'L', 255 = область перегенерации, 0 = фон)
    по bbox_norm=[x1, y1, x2, y2] или по точке клика uv=[u, v] (через SAM 2.1 Tiny либо GrabCut + depth_map).
    """
    w, h = image.size
    mask_np = np.zeros((h, w), dtype=np.uint8)

    if bbox_norm is not None and len(bbox_norm) == 4:
        x1 = max(0, int(round(float(bbox_norm[0]) * w)) - expand_px)
        y1 = max(0, int(round(float(bbox_norm[1]) * h)) - expand_px)
        x2 = min(w, int(round(float(bbox_norm[2]) * w)) + expand_px)
        y2 = min(h, int(round(float(bbox_norm[3]) * h)) + expand_px)
        if x2 <= x1 + 4:
            x2 = min(w, x1 + 16)
        if y2 <= y1 + 4:
            y2 = min(h, y1 + 16)
        mask_np[y1:y2, x1:x2] = 255
    elif uv is not None and len(uv) >= 2:
        sam_mask = None
        if allow_sam and max(w, h) >= 256:
            try:
                from modules.scene_layering import segment_with_sam2
                sam_mask = segment_with_sam2(
                    pil_img=image,
                    point_uv=uv,
                    allow_model=True,
                )
            except Exception:
                sam_mask = None

        if sam_mask is not None:
            sam_u8 = np.asarray(sam_mask.convert("L").resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8)
            sam_bin = ((sam_u8 > 127).astype(np.uint8) * 255)
            if expand_px > 0:
                k_sz = max(3, int(expand_px) // 2 * 2 + 1)
                sam_bin = cv2.dilate(sam_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz)), iterations=1)
            mask_np = sam_bin
        else:
            u = max(0.0, min(1.0, float(uv[0])))
            v = max(0.0, min(1.0, float(uv[1])))
            scale = min(1.0, 256.0 / max(w, h))
            sw = max(32, int(round(w * scale)))
            sh = max(32, int(round(h * scale)))
            small_rgb = np.array(image.convert("RGB").resize((sw, sh), Image.Resampling.BILINEAR))

            cx = max(1, min(sw - 2, int(round(u * sw))))
            cy = max(1, min(sh - 2, int(round(v * sh))))
            rx = max(16, int(round(sw * radius_ratio)))
            ry = max(16, int(round(sh * radius_ratio)))
            x1, y1 = max(0, cx - rx), max(0, cy - ry)
            x2, y2 = min(sw, cx + rx), min(sh, cy + ry)

            gc_mask = np.full((sh, sw), cv2.GC_BGD, dtype=np.uint8)
            gc_mask[y1:y2, x1:x2] = cv2.GC_PR_FGD

            if depth_map is not None:
                small_depth = np.array(depth_map.convert("L").resize((sw, sh), Image.Resampling.BILINEAR))
                center_d = int(small_depth[cy, cx])
                far_diff = np.abs(small_depth.astype(np.int16) - center_d) > 55
                gc_mask[far_diff] = cv2.GC_PR_BGD

            core_r = max(4, min(rx, ry) // 3)
            cv2.circle(gc_mask, (cx, cy), core_r, int(cv2.GC_FGD), -1)

            small_mask = np.zeros((sh, sw), dtype=np.uint8)
            try:
                bgd_model = np.zeros((1, 65), np.float64)
                fgd_model = np.zeros((1, 65), np.float64)
                cv2.grabCut(small_rgb, gc_mask, (x1, y1, max(4, x2 - x1), max(4, y2 - y1)), bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
                fg_bin = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
                area_frac = float((fg_bin > 0).mean())
                if 0.003 <= area_frac <= 0.85:
                    small_mask = fg_bin
            except Exception:
                small_mask = np.zeros((sh, sw), dtype=np.uint8)

            if (small_mask > 0).sum() < 16:
                cv2.ellipse(small_mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)

            mask_np = cv2.resize(small_mask, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        x1, y1, x2, y2 = int(w * 0.25), int(h * 0.25), int(w * 0.75), int(h * 0.75)
        mask_np[y1:y2, x1:x2] = 255

    blur_k = max(5, (expand_px // 2) * 2 + 1)
    soft_np = cv2.GaussianBlur(mask_np, (blur_k, blur_k), 0)
    erode_k = np.ones((max(3, blur_k // 2), max(3, blur_k // 2)), np.uint8)
    core_np = cv2.erode(mask_np, erode_k, iterations=1)
    merged_np = np.maximum(soft_np, core_np)
    return Image.fromarray(merged_np, mode="L")


def _harmonize_inpaint_seam(
    generated_rgb: Image.Image,
    source_rgb: Image.Image,
    soft_mask_np: np.ndarray,
) -> Image.Image:
    """
    Бесшовный композитинг Inpaint-объекта:
      1. Выравнивает тон (L*a*b* баланс света/тепла) только на переходной юбке границы (t_norm < 0.85),
         оставляя ядро нового объекта 100% ярким и нетронутым.
      2. Применяет косинусное затухание distance-transform строго внутри маски.
    """
    w, h = source_rgb.size
    mask_bin_u8 = np.where(soft_mask_np > 64, 1, 0).astype(np.uint8)
    if int(mask_bin_u8.sum()) == 0:
        return Image.composite(generated_rgb, source_rgb, Image.fromarray(soft_mask_np, mode="L"))

    dist_in = cv2.distanceTransform(mask_bin_u8, cv2.DIST_L2, 5)
    feather_w = min(28.0, max(12.0, min(w, h) * 0.028))
    t_norm = np.clip(dist_in / feather_w, 0.0, 1.0)
    alpha = (0.5 - 0.5 * np.cos(np.pi * t_norm))[:, :, None].astype(np.float32)

    gen_u8 = np.asarray(generated_rgb, dtype=np.uint8)
    src_u8 = np.asarray(source_rgb, dtype=np.uint8)

    # Коррекция цветового/светового баланса только в переходной зоне вокруг шва при наличии пространственного контраста
    src_luma_std = float(np.std(src_u8.astype(np.float32).mean(axis=2)))
    gen_luma_std = float(np.std(gen_u8.astype(np.float32).mean(axis=2)))
    if src_luma_std > 2.5 and gen_luma_std > 2.5:
        ring_out = cv2.dilate(mask_bin_u8, np.ones((15, 15), np.uint8), iterations=1) - mask_bin_u8
        ring_in = (mask_bin_u8 > 0) & (dist_in <= max(8.0, feather_w * 0.7))
        if int(ring_out.sum()) >= 32 and int(ring_in.sum()) >= 32:
            src_lab = cv2.cvtColor(src_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
            gen_lab = cv2.cvtColor(gen_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
            delta_lab = src_lab[ring_out > 0].mean(axis=0) - gen_lab[ring_in].mean(axis=0)
            delta_lab = np.clip(delta_lab, -14.0, 14.0)
            skirt_weight = np.clip((0.85 - t_norm) / 0.85, 0.0, 1.0) * (mask_bin_u8 > 0) * 0.65
            adj_lab = np.clip(gen_lab + delta_lab[None, None, :] * skirt_weight[:, :, None], 0.0, 255.0).astype(np.uint8)
            adj_rgb = cv2.cvtColor(adj_lab, cv2.COLOR_LAB2RGB)
            skirt_mask = (skirt_weight > 0.01)[:, :, None]
            gen_u8 = np.where(skirt_mask, adj_rgb, gen_u8)

    gen_f = gen_u8.astype(np.float32)
    src_f = src_u8.astype(np.float32)
    blended = np.clip(gen_f * alpha + src_f * (1.0 - alpha), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(blended, mode="RGB")


def regenerate_object_in_view(
    source_image: Image.Image,
    mask_image: Image.Image,
    prompt_en: str,
    negative_en: str = "",
    depth_map: Image.Image | None = None,
    canny_map: Image.Image | None = None,
    strength: float = 0.88,
    control_scale: float = 0.65,
    seed: int = 42,
    steps: int = 24,
    guidance_scale: float = 7.8,
    padding_mask_crop: int | None = 32,
    is_exterior: bool = False,
    engine: str = DEFAULT_SD_ENGINE,
    sdxl_model: str | None = None,
    custom_model_path: str | None = None,
    light_type: str = "",
    cancel_check=None,
) -> tuple[Image.Image, Image.Image]:
    """
    Точечно перегенерирует выбранный объект интерьера или экстерьера на ракурсе
    (SDXL ControlNet Union Inpaint или SD 1.5 Dual ControlNet Inpaint) с LAB-сглаживанием шва.
    Возвращает (updated_image, updated_depth).
    """
    _check_cancelled(cancel_check)
    import math
    eng = normalize_engine_name(engine)
    is_xl_eng = eng in ("sdxl", "sdxl_turbo")
    target_max = 1024 if is_xl_eng else 768
    target_mult = 16 if is_xl_eng else 8

    orig_size = source_image.size
    prepared_img = _resize_for_sd(source_image, max_side=target_max, mult=target_mult)
    w, h = prepared_img.size

    soft_mask = mask_image.convert("L").resize((w, h), Image.Resampling.BILINEAR)
    mask_np = np.array(soft_mask)
    mask_bin = mask_np > 110

    if depth_map is None or canny_map is None:
        comp_depth, comp_canny = _compute_geometry_maps(prepared_img)
        if depth_map is None:
            depth_map = comp_depth
        if canny_map is None:
            canny_map = comp_canny

    depth_ctrl = depth_map.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
    canny_ctrl = canny_map.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)

    canny_np = np.array(canny_ctrl)
    canny_np[mask_bin] = 0
    canny_ctrl = Image.fromarray(canny_np)

    if is_exterior or strength >= 0.80:
        d_np = np.array(depth_ctrl)
        # Освобождаем область маски от старого рельефа (плоская стена/окно не мешают новому объекту)
        d_np[mask_bin] = 0
        depth_ctrl = Image.fromarray(d_np)

    inpaint_pipe = _invoke_loader(_load_inpaint_pipeline, eng, sdxl_model=sdxl_model, custom_model_path=custom_model_path)
    is_sdxl = _is_sdxl_pipe_obj(inpaint_pipe, eng)

    if is_sdxl:
        scales = [
            round(control_scale * (0.35 if is_exterior else 0.42), 2),
            round(control_scale * (0.28 if is_exterior else 0.35), 2),
        ]
    elif is_exterior:
        scales = [round(control_scale * 0.55, 2), round(control_scale * 0.40, 2)]
    else:
        scales = [round(control_scale * 0.75, 2), round(control_scale * 0.45, 2)]

    hard_mask = Image.fromarray(np.where(mask_np > 96, 255, 0).astype(np.uint8), mode="L")

    crop_box = None
    ys, xs = np.where(mask_np > 96)
    if padding_mask_crop and len(xs) > 0:
        pad = max(64, int(padding_mask_crop) * 3)
        cx1 = max(0, int(xs.min()) - pad)
        cy1 = max(0, int(ys.min()) - pad)
        cx2 = min(w, int(xs.max()) + 1 + pad)
        cy2 = min(h, int(ys.max()) + 1 + pad)

        min_dim = min(w, h, 384 if is_sdxl else 256)
        if (cx2 - cx1) < min_dim:
            half = (min_dim - (cx2 - cx1)) // 2
            cx1 = max(0, cx1 - half)
            cx2 = min(w, cx1 + min_dim)
            cx1 = max(0, cx2 - min_dim)
        if (cy2 - cy1) < min_dim:
            half = (min_dim - (cy2 - cy1)) // 2
            cy1 = max(0, cy1 - half)
            cy2 = min(h, cy1 + min_dim)
            cy1 = max(0, cy2 - min_dim)

        area_frac = ((cx2 - cx1) * (cy2 - cy1)) / float(max(1, w * h))
        if area_frac < 0.55 and (cx2 - cx1) >= 64 and (cy2 - cy1) >= 64:
            crop_box = (cx1, cy1, cx2, cy2)

    if crop_box is not None:
        in_img = _resize_for_sd(prepared_img.crop(crop_box), max_side=target_max, mult=target_mult)
        rw, rh = in_img.size
        in_mask = hard_mask.crop(crop_box).resize((rw, rh), Image.Resampling.NEAREST)
        in_depth = depth_ctrl.crop(crop_box).resize((rw, rh), Image.Resampling.BILINEAR)
        in_canny = canny_ctrl.crop(crop_box).resize((rw, rh), Image.Resampling.BILINEAR)
    else:
        in_img, rw, rh = prepared_img, w, h
        in_mask, in_depth, in_canny = hard_mask, depth_ctrl, canny_ctrl

    base_neg = negative_en or "distorted, blurry, low quality, artifacts, seam"
    if is_sdxl:
        p1, p2, n1, n2 = build_sdxl_dual_prompts(
            prompt_en=prompt_en,
            negative_en=base_neg,
            light_type=light_type,
            is_object_edit=True,
        )
        # Xinsir ControlNet Union ProMax Inpaint (mode=7): передаём RGB с занулённой областью маски (0),
        # чтобы модель органично вписывала новый предмет/фон в свет и перспективу окружения без «прямоугольника».
        in_masked_np = np.array(in_img.convert("RGB"))
        in_mask_np = np.array(in_mask.convert("L")) > 0
        in_masked_np[in_mask_np] = 0
        in_masked_ctrl = Image.fromarray(in_masked_np)

        eff_strength = min(0.99, max(float(strength), 0.98)) if float(strength) >= 0.85 else float(strength)
        inpaint_scale = round(min(1.0, max(0.55, float(control_scale) * (1.15 if is_exterior else 1.35))), 2)
        call_kwargs = dict(
            prompt=p1,
            prompt_2=p2,
            negative_prompt=n1,
            negative_prompt_2=n2,
            image=in_img,
            mask_image=in_mask,
            control_image=[in_masked_ctrl],
            control_mode=[CN_UNION_INPAINT],
            width=rw,
            height=rh,
            strength=eff_strength,
            controlnet_conditioning_scale=[inpaint_scale],
            control_guidance_start=[0.0],
            control_guidance_end=[0.90],
            num_inference_steps=int(steps),
            guidance_scale=round(max(4.5, min(7.0, float(guidance_scale))), 2),
            padding_mask_crop=None,
        )
    else:
        call_kwargs = dict(
            prompt=prompt_en,
            negative_prompt=base_neg,
            image=in_img,
            mask_image=in_mask,
            control_image=[in_depth, in_canny],
            width=rw,
            height=rh,
            strength=float(strength),
            controlnet_conditioning_scale=scales,
            control_guidance_end=0.80,
            num_inference_steps=int(steps),
            guidance_scale=float(guidance_scale),
            padding_mask_crop=None,
        )

    out = _run_pipe_safe(inpaint_pipe, call_kwargs, seed=seed, is_sdxl=is_sdxl, cancel_check=cancel_check)

    if crop_box is not None:
        cw, ch = crop_box[2] - crop_box[0], crop_box[3] - crop_box[1]
        patch = out.images[0].convert("RGB").resize((cw, ch), Image.Resampling.LANCZOS)
        generated = prepared_img.copy()
        generated.paste(patch, (crop_box[0], crop_box[1]))
    else:
        generated = out.images[0].convert("RGB").resize((w, h), Image.Resampling.LANCZOS)

    _check_cancelled(cancel_check)
    composited = _harmonize_inpaint_seam(generated, prepared_img, mask_np)
    updated_depth = _get_raw_depth_map(composited)

    if orig_size != (w, h):
        composited = composited.resize(orig_size, Image.Resampling.LANCZOS)
        updated_depth = updated_depth.resize(orig_size, Image.Resampling.BILINEAR)

    return composited, updated_depth


def inpaint_consistent_layout_view(
    warped_image: Image.Image,
    unseen_mask: Image.Image,
    prompt_en: str,
    negative_en: str,
    soft_depth_map: Image.Image | None = None,
    arch_lines_map: Image.Image | None = None,
    normal_map: Image.Image | None = None,
    style_ref_image: Image.Image | None = None,
    seed: int = 42,
    geometry_flex: float = 0.62,
    guidance_end: float = 0.65,
    steps: int = 24,
    guidance_scale: float = 7.5,
    engine: str = DEFAULT_SD_ENGINE,
    sdxl_model: str | None = None,
    custom_model_path: str | None = None,
    light_type: str = "",
    ip_adapter_scale: float = 0.52,
    cancel_check=None,
) -> tuple[Image.Image, Image.Image, Image.Image]:
    """
    Последовательный ControlNet Inpainting для 360°-ракурсов по технической расстановке:
      - сохраняет уже отрисованные пиксели из предыдущих ракурсов (warped_image вне unseen_mask),
      - дорисовывает только невидимые ранее области (unseen_mask == 255) строго по 3D Depth/Edges/Normal,
      - выравнивает тон шва через _harmonize_inpaint_seam.
    Возвращает (composited_image, soft_depth_map, arch_lines_map).
    """
    _check_cancelled(cancel_check)
    import math
    eng = normalize_engine_name(engine)
    is_xl_eng = eng in ("sdxl", "sdxl_turbo")
    target_max = 1024 if is_xl_eng else 768
    target_mult = 16 if is_xl_eng else 8

    orig_size = warped_image.size
    prepared_img = _resize_for_sd(warped_image, max_side=target_max, mult=target_mult)
    w, h = prepared_img.size

    mask_raw = unseen_mask.convert("L").resize((w, h), Image.Resampling.NEAREST)
    mask_np = np.where(np.asarray(mask_raw, dtype=np.uint8) > 127, 255, 0).astype(np.uint8)
    # Небольшая дилатация (5px), чтобы перекрыть граничные полупиксели перед гармонизацией шва
    mask_np = cv2.dilate(mask_np, np.ones((5, 5), dtype=np.uint8), iterations=1)
    mask_pil = Image.fromarray(mask_np, mode="L")

    if soft_depth_map is None:
        soft_depth_map = _compute_structural_depth_map(prepared_img)
    else:
        soft_depth_map = soft_depth_map.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)

    if arch_lines_map is None:
        arch_lines_map = _compute_architectural_lines(prepared_img)
    else:
        arch_lines_map = arch_lines_map.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)

    inpaint_pipe = _invoke_loader(_load_inpaint_pipeline, eng, sdxl_model=sdxl_model, custom_model_path=custom_model_path)
    is_sdxl = _is_sdxl_pipe_obj(inpaint_pipe, eng)

    depth_scale = round(min(0.90, max(0.65, float(geometry_flex) * 1.22)), 2)
    lines_scale = round(min(0.82, max(0.52, float(geometry_flex) * 1.12)), 2)
    depth_end = round(min(0.90, max(0.68, float(guidance_end) + 0.12)), 2)
    lines_end = round(min(0.94, depth_end + 0.12), 2)

    if is_sdxl:
        p1, p2, n1, n2 = build_sdxl_dual_prompts(
            prompt_en=prompt_en,
            negative_en=negative_en,
            light_type=light_type,
            is_layout_render=True,
        )
        in_masked_np = np.array(prepared_img.convert("RGB"))
        in_masked_np[mask_np > 0] = 0
        in_masked_ctrl = Image.fromarray(in_masked_np)

        ctrl_imgs = [soft_depth_map, arch_lines_map, in_masked_ctrl]
        ctrl_modes = [CN_UNION_DEPTH, CN_UNION_CANNY, CN_UNION_INPAINT]
        ctrl_scales = [depth_scale, lines_scale, 0.72]
        ctrl_starts = [0.0, 0.0, 0.0]
        ctrl_ends = [depth_end, lines_end, 0.88]

        if normal_map is not None:
            norm_rgb = normal_map.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
            ctrl_imgs.append(norm_rgb)
            ctrl_modes.append(CN_UNION_NORMAL)
            ctrl_scales.append(round(min(0.72, max(0.36, depth_scale * 0.80)), 2))
            ctrl_starts.append(0.0)
            ctrl_ends.append(round(min(0.88, depth_end + 0.08), 2))

        is_turbo = eng == "sdxl_turbo" and bool(_PIPELINE_CACHE.get("sdxl_turbo_fused"))
        eff_steps = (8 if int(steps) >= 10 else max(4, int(steps))) if is_turbo else int(steps)
        sdxl_cfg = (
            round(max(1.5, min(2.8, float(guidance_scale) if float(guidance_scale) <= 3.5 else 2.0)), 2)
            if is_turbo
            else round(max(4.5, min(7.0, float(guidance_scale))), 2)
        )
        call_kwargs = dict(
            prompt=p1,
            prompt_2=p2,
            negative_prompt=n1,
            negative_prompt_2=n2,
            image=prepared_img,
            mask_image=mask_pil,
            control_image=ctrl_imgs,
            control_mode=ctrl_modes,
            width=w,
            height=h,
            strength=0.96,
            controlnet_conditioning_scale=ctrl_scales,
            control_guidance_start=ctrl_starts,
            control_guidance_end=ctrl_ends,
            num_inference_steps=eff_steps,
            guidance_scale=sdxl_cfg,
            padding_mask_crop=None,
        )
        if style_ref_image is not None and _ensure_sdxl_ip_adapter(inpaint_pipe):
            if hasattr(inpaint_pipe, "set_ip_adapter_scale"):
                inpaint_pipe.set_ip_adapter_scale(float(ip_adapter_scale))
            call_kwargs["ip_adapter_image"] = style_ref_image.convert("RGB")
        elif _PIPELINE_CACHE.get("sdxl_ip_adapter_loaded") and hasattr(inpaint_pipe, "set_ip_adapter_scale"):
            inpaint_pipe.set_ip_adapter_scale(0.0)
            call_kwargs["ip_adapter_image"] = prepared_img
    else:
        call_kwargs = dict(
            prompt=prompt_en,
            negative_prompt=negative_en,
            image=prepared_img,
            mask_image=mask_pil,
            control_image=[soft_depth_map, arch_lines_map],
            width=w,
            height=h,
            strength=0.96,
            controlnet_conditioning_scale=[depth_scale, lines_scale],
            control_guidance_end=0.88,
            num_inference_steps=int(steps),
            guidance_scale=float(guidance_scale),
            padding_mask_crop=None,
        )
        if style_ref_image is not None and _ensure_sd15_ip_adapter(inpaint_pipe):
            sd15_ip_scale = round(min(0.36, max(0.18, float(ip_adapter_scale) * 0.65)), 2)
            if hasattr(inpaint_pipe, "set_ip_adapter_scale"):
                inpaint_pipe.set_ip_adapter_scale(sd15_ip_scale)
            call_kwargs["ip_adapter_image"] = style_ref_image.convert("RGB")
        elif _PIPELINE_CACHE.get("sd15_ip_adapter_loaded") and hasattr(inpaint_pipe, "set_ip_adapter_scale"):
            inpaint_pipe.set_ip_adapter_scale(0.0)
            call_kwargs["ip_adapter_image"] = prepared_img

    out = _run_pipe_safe(inpaint_pipe, call_kwargs, seed=seed, is_sdxl=is_sdxl, cancel_check=cancel_check)
    generated = out.images[0].convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    if not is_sdxl and style_ref_image is not None:
        lab_str = 0.22 if _PIPELINE_CACHE.get("sd15_ip_adapter_loaded") else 0.45
        generated = _harmonize_sd15_view_to_ref(generated, style_ref_image, strength=lab_str)

    composited = _harmonize_inpaint_seam(generated, prepared_img, mask_np)
    if orig_size != (w, h):
        composited = composited.resize(orig_size, Image.Resampling.LANCZOS)
        soft_depth_map = soft_depth_map.resize(orig_size, Image.Resampling.BILINEAR)
        arch_lines_map = arch_lines_map.resize(orig_size, Image.Resampling.BILINEAR)

    return composited, soft_depth_map, arch_lines_map


@contextmanager
def _horizontal_circular_conv2d(pipe_or_modules):
    """
    Временно включает горизонтальный circular padding (0° <-> 360°) и вертикальный replicate padding
    во всех Conv2d-слоях unet, vae и controlnet, гарантированно восстанавливая оригиналы в finally.
    """
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except Exception:
        yield
        return

    roots = []
    if isinstance(pipe_or_modules, nn.Module):
        roots.append(pipe_or_modules)
    elif isinstance(pipe_or_modules, (list, tuple)):
        for m in pipe_or_modules:
            if isinstance(m, nn.Module):
                roots.append(m)
    else:
        for attr in ("unet", "vae", "controlnet"):
            comp = getattr(pipe_or_modules, attr, None)
            if isinstance(comp, nn.Module):
                roots.append(comp)
            elif isinstance(comp, (list, tuple)):
                for item in comp:
                    if isinstance(item, nn.Module):
                        roots.append(item)

    patched: list[tuple[nn.Conv2d, object]] = []
    seen_ids: set[int] = set()
    try:
        for root in roots:
            for mod in root.modules():
                if not isinstance(mod, nn.Conv2d) or id(mod) in seen_ids:
                    continue
                seen_ids.add(id(mod))
                pad = mod.padding
                if isinstance(pad, int):
                    py, px = pad, pad
                elif isinstance(pad, (tuple, list)) and len(pad) == 2:
                    py, px = int(pad[0]), int(pad[1])
                else:
                    continue
                if px == 0 and py == 0:
                    continue

                had_own = "_conv_forward" in mod.__dict__
                orig_fwd = mod.__dict__.get("_conv_forward")

                def _make_circ_fwd(m, _px, _py):
                    def _circ_conv_forward(input_t, weight, bias):
                        x = input_t
                        if _px > 0:
                            h_mode = "circular" if x.shape[-1] > _px else "replicate"
                            x = F.pad(x, (_px, _px, 0, 0), mode=h_mode)
                        if _py > 0:
                            v_mode = "replicate" if x.shape[-2] > 0 else "constant"
                            x = F.pad(x, (0, 0, _py, _py), mode=v_mode)
                        return F.conv2d(x, weight, bias, m.stride, (0, 0), m.dilation, m.groups)

                    return _circ_conv_forward

                mod._conv_forward = _make_circ_fwd(mod, px, py)
                patched.append((mod, had_own, orig_fwd))
        yield
    finally:
        for mod, had_own, orig_fwd in patched:
            if had_own:
                mod._conv_forward = orig_fwd
            else:
                mod.__dict__.pop("_conv_forward", None)


def _compact_pano_prompt(prompt_en: str, max_words: int = 40) -> str:
    prefix = "360 equirectangular panorama interior"
    has_ceiling = "ceiling" in str(prompt_en or "").lower()
    tail = "" if has_ceiling else "smooth white ceiling"
    tail_words = len(tail.split()) if tail else 0
    budget = max(12, max_words - tail_words)
    chunks = [c.strip() for c in str(prompt_en or "").split(",") if c.strip()]
    kept = [prefix]
    used = len(prefix.split())
    for ch in chunks:
        low = ch.lower()
        if "equirectangular" in low or "360" in low:
            continue
        wc = len(ch.split())
        if used + wc <= budget:
            kept.append(ch)
            used += wc
        else:
            break
    if tail:
        kept.append(tail)
    return ", ".join(kept)


def generate_equirectangular_360_panorama(
    eq_preview: Image.Image,
    eq_depth: Image.Image,
    eq_edges: Image.Image,
    prompt_en: str,
    negative_en: str,
    seed: int = 42,
    steps: int = 24,
    guidance_scale: float = 7.5,
    engine: str = DEFAULT_SD_ENGINE,
    sdxl_model: str | None = None,
    custom_model_path: str | None = None,
    light_type: str = "",
    style_ref_image: Image.Image | None = None,
    ip_adapter_scale: float = 0.52,
    hires_pass: bool = True,
    cancel_check=None,
) -> tuple[Image.Image, Image.Image, Image.Image]:
    """
    Генерирует единую бесшовную 360° equirectangular-панораму комнаты (2:1):
      1) базовый проход (1024×512 SD1.5 / 1344×672 SDXL) с горизонтальным circular padding;
      2) гармонизация палитры к эталонному 1-ракурсному рендеру (IP-Adapter на SDXL И SD1.5);
      3) быстрый тайловый Hires-проход (1536×768 на <=9GB VRAM / 2048×1024 на >9GB);
      4) 180°-сдвиговое залечивание шва 0°↔360° с сохранением полного Hires-разрешения вне полосы шва.
    """
    _check_cancelled(cancel_check)
    import math
    eng = normalize_engine_name(engine)
    is_xl_eng = eng in ("sdxl", "sdxl_turbo")
    target_w, target_h = (1344, 672) if is_xl_eng else (1024, 512)

    prep_prev = eq_preview.convert("RGB").resize((target_w, target_h), Image.Resampling.BILINEAR)
    prep_depth = eq_depth.convert("RGB").resize((target_w, target_h), Image.Resampling.BILINEAR)
    prep_edges = eq_edges.convert("RGB").resize((target_w, target_h), Image.Resampling.BILINEAR)

    pano_prompt = _compact_pano_prompt(prompt_en, max_words=38)
    pano_neg_tail = "visible seam, split screen, border, collage, fisheye circle, wall-mounted television"
    neg_chunks = [c.strip() for c in f"{negative_en}, {pano_neg_tail}".split(",") if c.strip()]
    pano_neg = ", ".join(neg_chunks[-24:])

    _check_cancelled(cancel_check)
    design_pipe = _invoke_loader(_load_design_pipeline, eng, sdxl_model=sdxl_model, custom_model_path=custom_model_path)
    is_sdxl = _is_sdxl_pipe_obj(design_pipe, eng)

    if is_sdxl:
        p1, p2, n1, n2 = build_sdxl_dual_prompts(
            prompt_en=pano_prompt,
            negative_en=pano_neg,
            light_type=light_type,
            is_layout_render=True,
        )
        is_turbo = eng == "sdxl_turbo" and bool(_PIPELINE_CACHE.get("sdxl_turbo_fused"))
        eff_steps = (8 if int(steps) >= 12 else max(4, int(steps))) if is_turbo else int(steps)
        sdxl_cfg = (
            round(max(1.5, min(2.8, float(guidance_scale) if float(guidance_scale) <= 3.5 else 2.0)), 2)
            if is_turbo
            else round(max(4.5, min(7.0, float(guidance_scale))), 2)
        )
        call_kwargs = dict(
            prompt=p1,
            prompt_2=p2,
            negative_prompt=n1,
            negative_prompt_2=n2,
            control_image=[prep_depth, prep_edges],
            control_mode=[CN_UNION_DEPTH, CN_UNION_CANNY],
            width=target_w,
            height=target_h,
            controlnet_conditioning_scale=[0.85, 0.38],
            control_guidance_start=[0.0, 0.0],
            control_guidance_end=[0.82, 0.72],
            num_inference_steps=eff_steps,
            guidance_scale=sdxl_cfg,
        )
        if style_ref_image is not None and _ensure_sdxl_ip_adapter(design_pipe):
            eff_xl_ip = round(min(0.68, max(0.45, float(ip_adapter_scale))), 2) if strict_style_lock else float(ip_adapter_scale)
            if hasattr(design_pipe, "set_ip_adapter_scale"):
                design_pipe.set_ip_adapter_scale(eff_xl_ip)
            call_kwargs["ip_adapter_image"] = style_ref_image.convert("RGB")
        elif _PIPELINE_CACHE.get("sdxl_ip_adapter_loaded") and hasattr(design_pipe, "set_ip_adapter_scale"):
            design_pipe.set_ip_adapter_scale(0.0)
            call_kwargs["ip_adapter_image"] = prep_prev
    else:
        call_kwargs = dict(
            prompt=pano_prompt,
            negative_prompt=pano_neg,
            image=[prep_depth, prep_edges],
            width=target_w,
            height=target_h,
            controlnet_conditioning_scale=[0.86, 0.38],
            control_guidance_end=[0.82, 0.72],
            num_inference_steps=int(steps),
            guidance_scale=float(guidance_scale),
        )
        if style_ref_image is not None and _ensure_sd15_ip_adapter(design_pipe):
            if strict_style_lock:
                sd15_ip_scale = round(min(0.60, max(0.36, float(ip_adapter_scale))), 2)
            else:
                sd15_ip_scale = round(min(0.42, max(0.20, float(ip_adapter_scale) * 0.72)), 2)
            if hasattr(design_pipe, "set_ip_adapter_scale"):
                design_pipe.set_ip_adapter_scale(sd15_ip_scale)
            call_kwargs["ip_adapter_image"] = style_ref_image.convert("RGB")
        elif _PIPELINE_CACHE.get("sd15_ip_adapter_loaded") and hasattr(design_pipe, "set_ip_adapter_scale"):
            design_pipe.set_ip_adapter_scale(0.0)
            call_kwargs["ip_adapter_image"] = prep_prev

    with _horizontal_circular_conv2d(design_pipe):
        out = _run_pipe_safe(design_pipe, call_kwargs, seed=seed, is_sdxl=is_sdxl, cancel_check=cancel_check)

    pano_rgb = out.images[0].convert("RGB").resize((target_w, target_h), Image.Resampling.LANCZOS)

    # Привязка палитры и освещения к эталонному 1-ракурсному рендеру на SD 1.5 (мягче при активном IP-Adapter)
    if not is_sdxl and style_ref_image is not None:
        lab_str = 0.22 if _PIPELINE_CACHE.get("sd15_ip_adapter_loaded") else 0.55
        pano_rgb = _harmonize_sd15_view_to_ref(pano_rgb, style_ref_image, strength=lab_str)

    # Hires 2nd pass: круговой горизонтальный тайлинг (640×768, stride=512, overlap=128),
    # чтобы на 8GB VRAM (RTX 2080) не было WDDM-свопа и вся панорама 1536×768 / 2048×1024 доренеривалась за ~8-12с.
    final_w, final_h = target_w, target_h
    used_depth, used_edges = prep_depth, prep_edges
    if hires_pass:
        try:
            _check_cancelled(cancel_check)
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            gpu_info = get_gpu_status()
            vram_gb = float(gpu_info.get("vram_total_gb") or 8.0)
            hires_w, hires_h = (2048, 1024) if vram_gb > 9.5 else (1536, 768)
            hires_init_np = np.asarray(pano_rgb.resize((hires_w, hires_h), Image.Resampling.LANCZOS), dtype=np.uint8)
            hires_depth_pil = eq_depth.convert("RGB").resize((hires_w, hires_h), Image.Resampling.BILINEAR)
            hires_edges_pil = eq_edges.convert("RGB").resize((hires_w, hires_h), Image.Resampling.BILINEAR)
            hires_depth_np = np.asarray(hires_depth_pil, dtype=np.uint8)
            hires_edges_np = np.asarray(hires_edges_pil, dtype=np.uint8)

            img2img_pipe, _ = _invoke_loader(_load_pipelines, eng, sdxl_model=sdxl_model, custom_model_path=custom_model_path)
            if (
                not is_sdxl
                and not _has_torch_sdpa()
                and not _PIPELINE_CACHE.get("sd15_ip_adapter_loaded")
                and hasattr(img2img_pipe, "enable_attention_slicing")
            ):
                try:
                    img2img_pipe.enable_attention_slicing("max")
                except Exception:
                    pass
            if hasattr(img2img_pipe, "vae") and hasattr(img2img_pipe.vae, "enable_tiling"):
                try:
                    img2img_pipe.vae.enable_tiling()
                except Exception:
                    pass

            hires_steps = max(10, min(12, int(steps) // 2 + 2))
            stride = 512
            overlap = 128
            tile_w = stride + overlap
            n_tiles = max(1, hires_w // stride)

            # Плавное raised-cosine окно по горизонтали (1.0 в центре, затухание на overlap с обоих краёв)
            w_1d = np.ones((tile_w,), dtype=np.float32)
            t_ramp = np.linspace(0.0, 1.0, overlap, dtype=np.float32)
            ramp_in = 0.5 * (1.0 - np.cos(np.pi * t_ramp))
            w_1d[:overlap] = ramp_in
            w_1d[-overlap:] = ramp_in[::-1]
            w_1d = np.maximum(w_1d, 1e-4)

            acc_rgb = np.zeros((hires_h, hires_w, 3), dtype=np.float32)
            acc_w = np.zeros((hires_h, hires_w, 1), dtype=np.float32)

            p1, p2, n1, n2 = (None, None, None, None)
            if is_sdxl:
                p1, p2, n1, n2 = build_sdxl_dual_prompts(
                    prompt_en=pano_prompt,
                    negative_en=pano_neg,
                    light_type=light_type,
                    is_layout_render=True,
                )

            for t_idx in range(n_tiles):
                _check_cancelled(cancel_check)
                x0 = t_idx * stride
                cols = (np.arange(x0, x0 + tile_w) % hires_w)
                t_init = Image.fromarray(np.take(hires_init_np, cols, axis=1), mode="RGB")
                t_dep = Image.fromarray(np.take(hires_depth_np, cols, axis=1), mode="RGB")
                t_edg = Image.fromarray(np.take(hires_edges_np, cols, axis=1), mode="RGB")

                if is_sdxl:
                    tile_kw = dict(
                        prompt=p1,
                        prompt_2=p2,
                        negative_prompt=n1,
                        negative_prompt_2=n2,
                        image=t_init,
                        control_image=[t_dep, t_edg],
                        control_mode=[CN_UNION_DEPTH, CN_UNION_CANNY],
                        width=tile_w,
                        height=hires_h,
                        strength=0.34,
                        controlnet_conditioning_scale=[0.72, 0.34],
                        control_guidance_start=[0.0, 0.0],
                        control_guidance_end=[0.80, 0.72],
                        num_inference_steps=hires_steps,
                        guidance_scale=round(max(4.5, min(6.8, float(guidance_scale))), 2),
                    )
                    if style_ref_image is not None and _ensure_sdxl_ip_adapter(img2img_pipe):
                        if hasattr(img2img_pipe, "set_ip_adapter_scale"):
                            img2img_pipe.set_ip_adapter_scale(float(ip_adapter_scale))
                        tile_kw["ip_adapter_image"] = style_ref_image.convert("RGB")
                    elif _PIPELINE_CACHE.get("sdxl_ip_adapter_loaded") and hasattr(img2img_pipe, "set_ip_adapter_scale"):
                        img2img_pipe.set_ip_adapter_scale(0.0)
                        tile_kw["ip_adapter_image"] = t_init
                else:
                    tile_kw = dict(
                        prompt=pano_prompt,
                        negative_prompt=pano_neg,
                        image=t_init,
                        control_image=[t_dep, t_edg],
                        strength=0.34,
                        controlnet_conditioning_scale=[0.72, 0.34],
                        control_guidance_end=[0.80, 0.72],
                        num_inference_steps=hires_steps,
                        guidance_scale=float(guidance_scale),
                    )
                    if style_ref_image is not None and _ensure_sd15_ip_adapter(img2img_pipe):
                        sd15_ip_scale = round(min(0.42, max(0.20, float(ip_adapter_scale) * 0.72)), 2)
                        if hasattr(img2img_pipe, "set_ip_adapter_scale"):
                            img2img_pipe.set_ip_adapter_scale(sd15_ip_scale * 0.85)
                        tile_kw["ip_adapter_image"] = style_ref_image.convert("RGB")
                    elif _PIPELINE_CACHE.get("sd15_ip_adapter_loaded") and hasattr(img2img_pipe, "set_ip_adapter_scale"):
                        img2img_pipe.set_ip_adapter_scale(0.0)
                        tile_kw["ip_adapter_image"] = t_init

                t_out = _run_pipe_safe(img2img_pipe, tile_kw, seed=int(seed) + 3 + t_idx, is_sdxl=is_sdxl, cancel_check=cancel_check)
                t_arr = np.asarray(t_out.images[0].convert("RGB").resize((tile_w, hires_h), Image.Resampling.LANCZOS), dtype=np.float32)
                w_col = w_1d[None, :, None]
                for local_x, global_x in enumerate(cols):
                    acc_rgb[:, global_x, :] += t_arr[:, local_x, :] * w_col[:, local_x, :]
                    acc_w[:, global_x, :] += w_col[:, local_x, :]

            blended_hires = np.clip(acc_rgb / np.maximum(acc_w, 1e-4), 0, 255).astype(np.uint8)
            pano_rgb = Image.fromarray(blended_hires, mode="RGB")
            if not is_sdxl and style_ref_image is not None:
                lab_str = 0.18 if _PIPELINE_CACHE.get("sd15_ip_adapter_loaded") else 0.38
                pano_rgb = _harmonize_sd15_view_to_ref(pano_rgb, style_ref_image, strength=lab_str)
            final_w, final_h = hires_w, hires_h
            used_depth, used_edges = hires_depth_pil, hires_edges_pil
        except GenerationCancelledError:
            raise
        except Exception as exc:
            print(f"[Pano360] Hires-проход пропущен (используется базовый {target_w}×{target_h}): {exc}")

    # 180°-сдвиговое залечивание шва (0°↔360°): вклеиваем ТОЛЬКО полосу шва с мягким пером,
    # чтобы вся остальная Hires-панорама сохраняла 100% исходную резкость (без даунскейла)!
    try:
        _check_cancelled(cancel_check)
        shift = final_w // 2
        half_band = max(36, final_w // 28)
        roll_rgb_np = np.roll(np.asarray(pano_rgb, dtype=np.uint8), shift, axis=1)
        roll_dep_np = np.roll(np.asarray(used_depth, dtype=np.uint8), shift, axis=1)
        roll_edg_np = np.roll(np.asarray(used_edges, dtype=np.uint8), shift, axis=1)
        roll_rgb = Image.fromarray(roll_rgb_np, mode="RGB")
        roll_dep = Image.fromarray(roll_dep_np, mode="RGB")
        roll_edg = Image.fromarray(roll_edg_np, mode="RGB")

        x0 = max(0, shift - half_band)
        x1 = min(final_w, shift + half_band)
        mask_arr = np.zeros((final_h, final_w), dtype=np.uint8)
        mask_arr[:, x0:x1] = 255
        seam_mask = Image.fromarray(mask_arr, mode="L")

        # Залечиваем ТОЛЬКО узкую полосу (кроп 512px по центру вокруг шва), чтобы не переполнять 8 GB VRAM
        # и сохранять 100% скорости и резкости Hires-панорамы
        strip_w = min(final_w, 512)
        strip_w = max(256, (strip_w // 16) * 16)
        sx0 = max(0, min(final_w - strip_w, shift - strip_w // 2))
        sx1 = sx0 + strip_w
        local_x0 = max(0, (shift - half_band) - sx0)
        local_x1 = min(strip_w, (shift + half_band) - sx0)

        crop_rgb = Image.fromarray(roll_rgb_np[:, sx0:sx1], mode="RGB")
        crop_dep = Image.fromarray(roll_dep_np[:, sx0:sx1], mode="RGB")
        crop_edg = Image.fromarray(roll_edg_np[:, sx0:sx1], mode="RGB")
        crop_mask_arr = np.zeros((final_h, strip_w), dtype=np.uint8)
        crop_mask_arr[:, local_x0:local_x1] = 255
        crop_mask = Image.fromarray(crop_mask_arr, mode="L")

        healed_crop, _hd, _he = inpaint_consistent_layout_view(
            warped_image=crop_rgb,
            unseen_mask=crop_mask,
            prompt_en=pano_prompt,
            negative_en=pano_neg,
            soft_depth_map=crop_dep,
            arch_lines_map=crop_edg,
            style_ref_image=style_ref_image if style_ref_image is not None else pano_rgb,
            seed=int(seed) + 7,
            geometry_flex=0.72,
            guidance_end=0.75,
            steps=max(8, min(12, int(steps) // 2)),
            guidance_scale=float(guidance_scale),
            engine=eng,
            sdxl_model=sdxl_model,
            light_type=light_type,
            ip_adapter_scale=float(ip_adapter_scale),
            cancel_check=cancel_check,
        )
        healed_crop_np = np.asarray(healed_crop.convert("RGB").resize((strip_w, final_h), Image.Resampling.LANCZOS), dtype=np.float32)
        base_np = roll_rgb_np.astype(np.float32)
        healed_full = base_np.copy()
        healed_full[:, sx0:sx1] = healed_crop_np
        # Плавное горизонтальное перо (только внутри [x0-f_pad .. x1+f_pad])
        feather = np.zeros((final_w,), dtype=np.float32)
        f_pad = min(20, max(8, half_band // 2))
        fx0 = max(sx0, x0 - f_pad)
        fx1 = min(sx1, x1 + f_pad)
        feather[x0:x1] = 1.0
        if x0 > fx0:
            feather[fx0:x0] = np.linspace(0.0, 1.0, x0 - fx0, dtype=np.float32)
        if fx1 > x1:
            feather[x1:fx1] = np.linspace(1.0, 0.0, fx1 - x1, dtype=np.float32)
        alpha = feather[None, :, None]
        blended = np.clip(healed_full * alpha + base_np * (1.0 - alpha), 0, 255).astype(np.uint8)
        pano_rgb = Image.fromarray(np.roll(blended, -shift, axis=1), mode="RGB")
    except GenerationCancelledError:
        raise
    except Exception as exc:
        print(f"[Pano360] Rolled seam inpaint пропущен: {exc}")

    return pano_rgb, used_depth, used_edges


def upscale_render_hires_tiled(
    image: Image.Image,
    prompt_en: str = "photorealistic interior design, crisp architectural details, natural lighting",
    negative_en: str = "blurry, lowres, artifacts, deformed furniture, cartoon",
    scale: float = 1.5,
    strength: float = 0.28,
    steps: int = 10,
    guidance_scale: float = 6.5,
    seed: int = 42,
    engine: str = DEFAULT_SD_ENGINE,
    sdxl_model: str | None = None,
    custom_model_path: str | None = None,
    soft_depth_map: Image.Image | None = None,
    arch_lines_map: Image.Image | None = None,
    light_type: str = "",
    cancel_check=None,
) -> Image.Image:
    """
    Быстрый тайловый ControlNet Hires-апскейл одного фото (1.5× Lanczos -> перекрывающиеся тайлы 640×640
    с 2D raised-cosine окном), безопасный для 8 GB VRAM.
    """
    _check_cancelled(cancel_check)
    import math
    eng = normalize_engine_name(engine)
    src_rgb = image.convert("RGB")
    ow, oh = src_rgb.size
    eff_scale = max(1.15, min(2.0, float(scale)))
    tw = max(640, (int(round(ow * eff_scale)) // 16) * 16)
    th = max(480, (int(round(oh * eff_scale)) // 16) * 16)

    up_pil = src_rgb.resize((tw, th), Image.Resampling.LANCZOS)
    if soft_depth_map is None:
        dep_pil = _compute_structural_depth_map(src_rgb).resize((tw, th), Image.Resampling.BILINEAR)
    else:
        dep_pil = soft_depth_map.convert("RGB").resize((tw, th), Image.Resampling.BILINEAR)
    if arch_lines_map is None:
        edg_pil = _compute_architectural_lines(src_rgb).resize((tw, th), Image.Resampling.BILINEAR)
    else:
        edg_pil = arch_lines_map.convert("RGB").resize((tw, th), Image.Resampling.BILINEAR)

    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    img2img_pipe, _ = _invoke_loader(_load_pipelines, eng, sdxl_model=sdxl_model, custom_model_path=custom_model_path)
    is_sdxl = _is_sdxl_pipe_obj(img2img_pipe, eng)
    if hasattr(img2img_pipe, "vae") and hasattr(img2img_pipe.vae, "enable_tiling"):
        try:
            img2img_pipe.vae.enable_tiling()
        except Exception:
            pass

    tile_s = 640
    overlap = 128
    stride = tile_s - overlap

    def _tile_starts(total: int) -> list[int]:
        if total <= tile_s:
            return [0]
        starts = list(range(0, total - tile_s, stride))
        if starts[-1] != total - tile_s:
            starts.append(total - tile_s)
        return starts

    xs = _tile_starts(tw)
    ys = _tile_starts(th)

    up_np = np.asarray(up_pil, dtype=np.uint8)
    dep_np = np.asarray(dep_pil, dtype=np.uint8)
    edg_np = np.asarray(edg_pil, dtype=np.uint8)
    acc_rgb = np.zeros((th, tw, 3), dtype=np.float32)
    acc_w = np.zeros((th, tw, 1), dtype=np.float32)

    is_turbo = is_sdxl and eng == "sdxl_turbo" and bool(_PIPELINE_CACHE.get("sdxl_turbo_fused"))
    eff_steps = max(5, min(8, int(steps))) if is_turbo else int(steps)
    sdxl_cfg = (
        round(max(1.5, min(2.8, float(guidance_scale) if float(guidance_scale) <= 3.5 else 2.0)), 2)
        if is_turbo
        else round(max(4.5, min(7.0, float(guidance_scale))), 2)
    )
    p1 = p2 = n1 = n2 = None
    if is_sdxl:
        p1, p2, n1, n2 = build_sdxl_dual_prompts(
            prompt_en=prompt_en,
            negative_en=negative_en,
            light_type=light_type,
            is_layout_render=True,
        )

    def _win1d(size: int, fade_l: bool, fade_r: bool) -> np.ndarray:
        w = np.ones((size,), dtype=np.float32)
        pad = min(overlap, size // 3)
        if pad > 1:
            ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, pad, dtype=np.float32)))
            if fade_l:
                w[:pad] = ramp
            if fade_r:
                w[-pad:] = ramp[::-1]
        return np.maximum(w, 1e-4)

    for yi, y0 in enumerate(ys):
        y1 = min(th, y0 + tile_s)
        cur_h = ((y1 - y0) // 16) * 16 if is_sdxl else ((y1 - y0) // 8) * 8
        y1 = y0 + max(64, cur_h)
        wy = _win1d(y1 - y0, fade_l=(yi > 0), fade_r=(yi < len(ys) - 1))
        for xi, x0 in enumerate(xs):
            _check_cancelled(cancel_check)
            x1 = min(tw, x0 + tile_s)
            cur_w = ((x1 - x0) // 16) * 16 if is_sdxl else ((x1 - x0) // 8) * 8
            x1 = x0 + max(64, cur_w)
            wx = _win1d(x1 - x0, fade_l=(xi > 0), fade_r=(xi < len(xs) - 1))

            t_img = Image.fromarray(up_np[y0:y1, x0:x1], mode="RGB")
            t_dep = Image.fromarray(dep_np[y0:y1, x0:x1], mode="RGB")
            t_edg = Image.fromarray(edg_np[y0:y1, x0:x1], mode="RGB")

            if is_sdxl:
                kw = dict(
                    prompt=p1,
                    prompt_2=p2,
                    negative_prompt=n1,
                    negative_prompt_2=n2,
                    image=t_img,
                    control_image=[t_dep, t_edg],
                    control_mode=[CN_UNION_DEPTH, CN_UNION_CANNY],
                    width=x1 - x0,
                    height=y1 - y0,
                    strength=float(strength),
                    controlnet_conditioning_scale=[0.65, 0.45],
                    control_guidance_start=[0.0, 0.0],
                    control_guidance_end=[0.82, 0.80],
                    num_inference_steps=eff_steps,
                    guidance_scale=sdxl_cfg,
                )
            else:
                kw = dict(
                    prompt=prompt_en,
                    negative_prompt=negative_en,
                    image=t_img,
                    control_image=[t_dep, t_edg],
                    strength=float(strength),
                    controlnet_conditioning_scale=[0.65, 0.45],
                    control_guidance_end=0.82,
                    num_inference_steps=eff_steps,
                    guidance_scale=float(guidance_scale),
                )
            out = _run_pipe_safe(img2img_pipe, kw, seed=int(seed) + yi * 7 + xi, is_sdxl=is_sdxl, cancel_check=cancel_check)
            t_arr = np.asarray(out.images[0].convert("RGB").resize((x1 - x0, y1 - y0), Image.Resampling.LANCZOS), dtype=np.float32)
            w2d = (wy[:, None] * wx[None, :])[:, :, None]
            acc_rgb[y0:y1, x0:x1, :] += t_arr * w2d
            acc_w[y0:y1, x0:x1, :] += w2d

    res = np.clip(acc_rgb / np.maximum(acc_w, 1e-4), 0, 255).astype(np.uint8)
    return Image.fromarray(res, mode="RGB")


def upscale_panorama_360_tiled(
    pano_image: Image.Image,
    prompt_en: str = "photorealistic interior design, crisp smooth plaster walls, natural wood floor, architectural lighting, clean edges",
    negative_en: str = "blurry, lowres, jagged edges, aliasing, pixelated, artifacts, deformed furniture, visible seam",
    target_w: int = 2560,
    target_h: int = 1280,
    strength: float = 0.24,
    steps: int = 8,
    guidance_scale: float = 6.5,
    seed: int = 42,
    engine: str = DEFAULT_SD_ENGINE,
    sdxl_model: str | None = None,
    custom_model_path: str | None = None,
    eq_depth: Image.Image | None = None,
    eq_edges: Image.Image | None = None,
    light_type: str = "",
    cancel_check=None,
) -> Image.Image:
    """
    Бесшовный 2D-тайловый Hires-апскейл 360°-панорамы (по умолчанию до 2560×1280)
    с круговой обёрткой по горизонтали (0°↔360°) и сглаженным антиалиасинг-Canny для устранения мыла и «лесенок».
    """
    _check_cancelled(cancel_check)
    import math
    eng = normalize_engine_name(engine)
    tw = max(1024, (int(target_w) // 16) * 16)
    th = max(512, (int(target_h) // 16) * 16)

    src_rgb = pano_image.convert("RGB")
    up_pil = src_rgb.resize((tw, th), Image.Resampling.LANCZOS)
    if eq_depth is None:
        dep_pil = _compute_structural_depth_map(src_rgb).resize((tw, th), Image.Resampling.BILINEAR)
    else:
        dep_pil = eq_depth.convert("RGB").resize((tw, th), Image.Resampling.BILINEAR)

    # Строим/сглаживаем круговой Canny, чтобы убрать 1px «лесенки» при апскейле
    if eq_edges is None:
        gray = cv2.cvtColor(np.asarray(up_pil, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
        pad = 24
        gray_w = np.hstack([gray[:, -pad:], gray, gray[:, :pad]])
        gray_b = cv2.GaussianBlur(gray_w, (5, 5), 1.15)
        e_raw = cv2.Canny(gray_b, 48, 130)[:, pad:pad + tw]
        e_smooth = cv2.GaussianBlur(e_raw, (3, 3), 0.7)
        edg_np = np.stack([e_smooth, e_smooth, e_smooth], axis=-1)
    else:
        e_res = np.asarray(eq_edges.convert("L").resize((tw, th), Image.Resampling.BILINEAR), dtype=np.uint8)
        pad = 16
        e_wrap = np.hstack([e_res[:, -pad:], e_res, e_res[:, :pad]])
        e_smooth = cv2.GaussianBlur(e_wrap, (3, 3), 0.8)[:, pad:pad + tw]
        edg_np = np.stack([e_smooth, e_smooth, e_smooth], axis=-1)

    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    img2img_pipe, _ = _invoke_loader(_load_pipelines, eng, sdxl_model=sdxl_model, custom_model_path=custom_model_path)
    is_sdxl = _is_sdxl_pipe_obj(img2img_pipe, eng)
    if hasattr(img2img_pipe, "vae") and hasattr(img2img_pipe.vae, "enable_tiling"):
        try:
            img2img_pipe.vae.enable_tiling()
        except Exception:
            pass

    up_np = np.asarray(up_pil, dtype=np.uint8)
    dep_np = np.asarray(dep_pil, dtype=np.uint8)

    tile_w = min(tw, 640)
    tile_h = min(th, 640)
    stride_x = 512 if tw > tile_w else tw
    stride_y = 512 if th > tile_h else th

    n_tx = max(1, int(math.ceil(tw / float(stride_x))))
    ys = []
    y_cur = 0
    while y_cur + tile_h < th:
        ys.append(y_cur)
        y_cur += stride_y
    ys.append(max(0, th - tile_h))
    ys = sorted(set(ys))

    def _cos_win(length: int, fade_l: bool, fade_r: bool, pad: int = 128) -> np.ndarray:
        w = np.ones((length,), dtype=np.float32)
        p = min(pad, max(8, length // 4))
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, p, dtype=np.float32))
        if fade_l:
            w[:p] = ramp
        if fade_r:
            w[-p:] = ramp[::-1]
        return np.maximum(w, 1e-4)

    wx = _cos_win(tile_w, fade_l=(n_tx > 1), fade_r=(n_tx > 1), pad=min(128, max(16, tile_w - stride_x)))

    acc_rgb = np.zeros((th, tw, 3), dtype=np.float32)
    acc_w = np.zeros((th, tw, 1), dtype=np.float32)

    is_turbo = eng == "sdxl_turbo" and bool(_PIPELINE_CACHE.get("sdxl_turbo_fused"))
    eff_steps = 6 if is_turbo else (10 if is_sdxl else max(6, int(steps)))
    sdxl_cfg = 2.0 if is_turbo else round(max(4.5, min(6.8, float(guidance_scale))), 2)
    if is_sdxl:
        p1, p2, n1, n2 = build_sdxl_dual_prompts(
            prompt_en=prompt_en,
            negative_en=negative_en,
            light_type=light_type,
            is_layout_render=True,
        )

    for yi, y0 in enumerate(ys):
        y1 = y0 + tile_h
        wy = _cos_win(tile_h, fade_l=(yi > 0), fade_r=(yi < len(ys) - 1), pad=min(128, max(16, tile_h - stride_y)))
        for xi in range(n_tx):
            _check_cancelled(cancel_check)
            x0 = xi * stride_x
            cols = (np.arange(x0, x0 + tile_w) % tw)

            t_img = Image.fromarray(np.take(up_np[y0:y1], cols, axis=1), mode="RGB")
            t_dep = Image.fromarray(np.take(dep_np[y0:y1], cols, axis=1), mode="RGB")
            t_edg = Image.fromarray(np.take(edg_np[y0:y1], cols, axis=1), mode="RGB")

            if is_sdxl:
                kw = dict(
                    prompt=p1,
                    prompt_2=p2,
                    negative_prompt=n1,
                    negative_prompt_2=n2,
                    image=t_img,
                    control_image=[t_dep, t_edg],
                    control_mode=[CN_UNION_DEPTH, CN_UNION_CANNY],
                    width=tile_w,
                    height=tile_h,
                    strength=float(strength),
                    controlnet_conditioning_scale=[0.62, 0.30],
                    control_guidance_start=[0.0, 0.0],
                    control_guidance_end=[0.78, 0.68],
                    num_inference_steps=eff_steps,
                    guidance_scale=sdxl_cfg,
                )
            else:
                kw = dict(
                    prompt=prompt_en,
                    negative_prompt=negative_en,
                    image=t_img,
                    control_image=[t_dep, t_edg],
                    strength=float(strength),
                    controlnet_conditioning_scale=[0.62, 0.30],
                    control_guidance_end=[0.78, 0.68],
                    num_inference_steps=eff_steps,
                    guidance_scale=float(guidance_scale),
                )
            out = _run_pipe_safe(img2img_pipe, kw, seed=int(seed) + yi * 13 + xi, is_sdxl=is_sdxl, cancel_check=cancel_check)
            t_arr = np.asarray(out.images[0].convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS), dtype=np.float32)
            w2d = (wy[:, None] * wx[None, :])[:, :, None]
            for local_x, global_x in enumerate(cols):
                acc_rgb[y0:y1, global_x, :] += t_arr[:, local_x, :] * w2d[:, local_x, :]
                acc_w[y0:y1, global_x, :] += w2d[:, local_x, :]

    res = np.clip(acc_rgb / np.maximum(acc_w, 1e-4), 0, 255).astype(np.uint8)
    return Image.fromarray(res, mode="RGB")
