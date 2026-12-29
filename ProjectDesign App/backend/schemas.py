"""Pydantic-схемы запросов и ответов FastAPI для ProjectDesign App."""
from typing import Any, Optional
from pydantic import BaseModel, Field


class SeedSaveRequest(BaseModel):
    seed: int = Field(..., ge=0, le=2_147_483_647)
    note: str = Field(default="", max_length=120)


class CreateSessionRequest(BaseModel):
    room_type: str = Field(default="✨ Авто (определить по фото и тексту)")
    width_m: float = Field(default=3.2, ge=1.0, le=30.0)
    length_m: float = Field(default=4.2, ge=1.0, le=30.0)
    ceiling_h: float = Field(default=2.7, ge=2.0, le=6.0)
    auto_dims: bool = Field(default=False)
    budget_tier: str = Field(default="Стандарт (цена/качество)")
    light_type: str = Field(default="Умеренное освещение")
    window_wall: str = Field(default="✨ Авто (по съёмке)")
    door_wall: str = Field(default="✨ Авто (по съёмке)")
    seed: int = Field(default=42, ge=0, le=2_147_483_647)


class EstimateDimensionsRequest(BaseModel):
    selected_view_indices: Optional[list[int]] = None
    width_m: float = Field(default=3.2, ge=1.0, le=30.0)
    length_m: float = Field(default=4.2, ge=1.0, le=30.0)
    ceiling_h: float = Field(default=2.7, ge=2.0, le=6.0)
    window_wall: Optional[str] = None
    door_wall: Optional[str] = None
    use_model: bool = Field(default=True)


class AnalyzeRequest(BaseModel):
    room_type: str = Field(default="✨ Авто (определить по фото и тексту)")
    width_m: float = Field(default=3.2, ge=1.0, le=30.0)
    length_m: float = Field(default=4.2, ge=1.0, le=30.0)
    style: str = Field(default="Скандинавский (Scandi)")
    budget_tier: str = Field(default="Стандарт (цена/качество)")
    light_type: str = Field(default="Умеренное освещение")
    wishes: str = Field(default="", max_length=600)
    selected_view_indices: Optional[list[int]] = None


class GenerateRequest(BaseModel):
    styles: list[str] = Field(default_factory=lambda: ["Скандинавский (Scandi)"])
    room_type: str = Field(default="✨ Авто (определить по фото и тексту)")
    width_m: float = Field(default=3.2, ge=1.0, le=30.0)
    length_m: float = Field(default=4.2, ge=1.0, le=30.0)
    ceiling_h: float = Field(default=2.7, ge=2.0, le=6.0)
    auto_dims: bool = Field(default=False)
    budget_tier: str = Field(default="Стандарт (цена/качество)")
    light_type: str = Field(default="Умеренное освещение")
    wishes: str = Field(default="", max_length=600)
    custom_prompt: str = Field(default="", max_length=600)
    mode: str = Field(default="full_design")
    use_uploaded_photos: bool = Field(default=True)
    selected_view_indices: Optional[list[int]] = None
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    geometry_flex: float = Field(default=0.62, ge=0.0, le=1.0)
    guidance_end: float = Field(default=0.68, ge=0.1, le=1.0)
    steps: int = Field(default=26, ge=4, le=60)
    guidance_scale: float = Field(default=8.0, ge=1.0, le=20.0)
    strength: float = Field(default=0.76, ge=0.1, le=1.0)
    geometry_scale: float = Field(default=0.85, ge=0.0, le=1.5)
    window_wall: str = Field(default="✨ Авто (по съёмке)")
    door_wall: str = Field(default="✨ Авто (по съёмке)")
    use_detector: bool = Field(default=True)
    engine: str = Field(default="sd15")
    sdxl_model: str = Field(default="realvis")
    model_profile_id: Optional[str] = None
    custom_model_path: Optional[str] = None


class SelectVariantRequest(BaseModel):
    style: str = Field(..., min_length=1)


class RebuildTechSceneRequest(BaseModel):
    selected_view_indices: Optional[list[int]] = None
    use_detector: bool = Field(default=True)
    empty_room: bool = Field(default=False)
    style: Optional[str] = None


class RegenerateObjectRequest(BaseModel):
    style: Optional[str] = None
    view_idx: int = Field(default=0, ge=0)
    prompt: str = Field(default="", max_length=500)
    bbox_norm: Optional[list[float]] = None
    uv: Optional[list[float]] = None
    mask_data_url: Optional[str] = None
    expand_px: int = Field(default=12, ge=0, le=64)
    radius_ratio: float = Field(default=0.14, ge=0.04, le=0.45)
    strength: float = Field(default=0.88, ge=0.2, le=1.0)
    control_scale: float = Field(default=0.65, ge=0.0, le=1.5)
    steps: int = Field(default=24, ge=4, le=60)
    guidance_scale: float = Field(default=7.8, ge=1.0, le=20.0)
    seed: Optional[int] = Field(default=None, ge=0, le=2_147_483_647)
    is_exterior: bool = Field(default=False)
    fallback_label: str = Field(default="")
    use_detector: bool = Field(default=True)
    engine: str = Field(default="sd15")
    action: str = Field(default="regenerate")  # regenerate | erase
    scene_source: str = Field(default="auto")  # auto | photo | layout
    model_profile_id: Optional[str] = None
    custom_model_path: Optional[str] = None


class FurnitureItemSchema(BaseModel):
    id: str = Field(default="item_0")
    kind: str = Field(default="armchair")
    label: str = Field(default="Объект")
    x_m: float = Field(default=0.5, ge=-5.0, le=50.0)
    y_m: float = Field(default=0.5, ge=-5.0, le=50.0)
    elevation_m: float = Field(default=0.0, ge=0.0, le=6.0)
    w_m: float = Field(default=0.8, ge=0.04, le=20.0)
    d_m: float = Field(default=0.8, ge=0.04, le=20.0)
    h_m: float = Field(default=0.85, ge=0.01, le=8.0)
    rot_deg: float = Field(default=0.0, ge=-3600.0, le=3600.0)
    color: str = Field(default="#64748b")
    texture_url: Optional[str] = None
    light_enabled: bool = Field(default=True)
    light_intensity: float = Field(default=1.0, ge=0.0, le=5.0)
    light_color: str = Field(default="#ffe8c2")


class Layout3DSchema(BaseModel):
    width_m: float = Field(default=3.0, ge=1.0, le=30.0)
    length_m: float = Field(default=4.0, ge=1.0, le=30.0)
    height_m: float = Field(default=2.7, ge=2.0, le=6.0)
    window_wall: str = Field(default="Сверху (Север)")
    door_wall: str = Field(default="Снизу (Юг)")
    panoramic_window: bool = Field(default=True)
    texture_mode: str = Field(default="design")
    room_textures: Optional[dict[str, Any]] = None
    room_shape: str = Field(default="rect")
    room_polygon: Optional[list[list[float]]] = None
    shape_params: Optional[dict[str, Any]] = None
    items: list[FurnitureItemSchema] = Field(default_factory=list)


class SaveLayoutRequest(BaseModel):
    layout_3d: Layout3DSchema


class CameraPoseSchema(BaseModel):
    x_m: float = Field(default=1.5, ge=-20.0, le=50.0)
    y_m: float = Field(default=1.45, ge=0.2, le=30.0)
    z_m: float = Field(default=3.6, ge=-20.0, le=50.0)
    yaw_deg: float = Field(default=0.0, ge=-3600.0, le=3600.0)
    pitch_deg: float = Field(default=-4.0, ge=-89.0, le=89.0)
    fov_deg: float = Field(default=66.0, ge=30.0, le=110.0)


class LayoutExtraCaptureSchema(BaseModel):
    angle_deg: float = Field(default=0.0, ge=-3600.0, le=3600.0)
    fov_v_deg: float = Field(default=68.0, ge=35.0, le=105.0)
    camera_pose: Optional[CameraPoseSchema] = None
    capture_preview_b64: Optional[str] = None
    capture_depth_b64: Optional[str] = None
    capture_normal_b64: Optional[str] = None
    capture_world_depth_b64: Optional[str] = None


class RenderFromLayoutRequest(BaseModel):
    layout_3d: Layout3DSchema
    camera_pose: CameraPoseSchema = Field(default_factory=CameraPoseSchema)
    styles: list[str] = Field(default_factory=lambda: ["Скандинавский (Scandi)"])
    room_type: str = Field(default="✨ Авто (определить по фото и тексту)")
    budget_tier: str = Field(default="Стандарт (цена/качество)")
    light_type: str = Field(default="Умеренное освещение")
    wishes: str = Field(default="", max_length=600)
    custom_prompt: str = Field(default="", max_length=600)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    geometry_flex: float = Field(default=0.62, ge=0.0, le=1.0)
    guidance_end: float = Field(default=0.65, ge=0.1, le=1.0)
    steps: int = Field(default=26, ge=4, le=60)
    guidance_scale: float = Field(default=8.0, ge=1.0, le=20.0)
    use_detector: bool = Field(default=True)
    engine: str = Field(default="sd15")
    sdxl_model: str = Field(default="realvis")
    model_profile_id: Optional[str] = None
    custom_model_path: Optional[str] = None
    consistency_mode: str = Field(default="style")  # style | warp_3d
    capture_preview_b64: Optional[str] = None
    capture_depth_b64: Optional[str] = None
    capture_normal_b64: Optional[str] = None
    capture_world_depth_b64: Optional[str] = None
    topdown_view: bool = Field(default=False)
    camera_mode: str = Field(default="optimal")
    append_to_gallery: bool = Field(default=True)
    strict_consistency: bool = Field(default=True)
    reference_shot_id: Optional[str] = None
    catalog_id: Optional[str] = None
    batch_independent_views: bool = Field(default=False)
    optics: Optional[dict[str, Any]] = None
    extra_views: Optional[list[LayoutExtraCaptureSchema]] = None


class Render360PanoramaRequest(BaseModel):
    layout_3d: Layout3DSchema
    camera_pose: CameraPoseSchema = Field(default_factory=CameraPoseSchema)
    styles: list[str] = Field(default_factory=lambda: ["Скандинавский (Scandi)"])
    room_type: str = Field(default="✨ Авто (определить по фото и тексту)")
    light_type: str = Field(default="Умеренное освещение")
    wishes: str = Field(default="", max_length=600)
    custom_prompt: str = Field(default="", max_length=600)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    steps: int = Field(default=24, ge=4, le=60)
    guidance_scale: float = Field(default=7.5, ge=1.0, le=20.0)
    engine: str = Field(default="sd15")
    sdxl_model: str = Field(default="realvis")
    model_profile_id: Optional[str] = None
    custom_model_path: Optional[str] = None
    cubemap_preview_b64: Optional[dict[str, str]] = None
    cubemap_world_depth_b64: Optional[dict[str, str]] = None


class GalleryUpscaleRequest(BaseModel):
    style: Optional[str] = None
    catalog_id: Optional[str] = None
    engine: str = Field(default="sd15")
    sdxl_model: str = Field(default="realvis")
    model_profile_id: Optional[str] = None
    custom_model_path: Optional[str] = None
    scale: float = Field(default=1.5, ge=1.15, le=2.0)


class CatalogUpscaleAllRequest(BaseModel):
    style: Optional[str] = None
    catalog_id: Optional[str] = None
    engine: str = Field(default="sd15")
    sdxl_model: str = Field(default="realvis")
    model_profile_id: Optional[str] = None
    custom_model_path: Optional[str] = None
    scale: float = Field(default=1.5, ge=1.15, le=2.0)
    force_all: bool = Field(default=False)


class CreateCatalogRequest(BaseModel):
    name: str = Field(default="", max_length=80)
    style: str = Field(default="")
    custom_prompt: str = Field(default="", max_length=600)
    wishes: str = Field(default="", max_length=600)


class UpdateCatalogRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)


class Upscale3DSceneRequest(BaseModel):
    mode: str = Field(default="auto")  # auto | panorama360 | volumetric
    style: Optional[str] = None
    engine: str = Field(default="sd15")
    sdxl_model: str = Field(default="realvis")
    model_profile_id: Optional[str] = None
    custom_model_path: Optional[str] = None
    scale: float = Field(default=1.5, ge=1.2, le=2.0)


class StopGenerationRequest(BaseModel):
    unload: bool = Field(default=True)


class ClientLogEntryRequest(BaseModel):
    stage: str = Field(default="client")
    message: str = Field(default="")
    level: str = Field(default="info")
    duration_s: Optional[float] = None
    details: Optional[dict[str, Any]] = None


class UpdateGalleryShotRequest(BaseModel):
    style: Optional[str] = None
    label: Optional[str] = Field(default=None, max_length=120)
    note: Optional[str] = Field(default=None, max_length=400)
    include_in_pdf: Optional[bool] = None


class ReorderGalleryRequest(BaseModel):
    style: Optional[str] = None
    shot_ids: list[str] = Field(default_factory=list)


class CreateCollageRequest(BaseModel):
    style: Optional[str] = None
    shot_ids: list[str] = Field(default_factory=list)
    template: str = Field(default="auto")
    theme: str = Field(default="light")
    title: str = Field(default="", max_length=120)
    include_floorplan: bool = Field(default=False)
    include_palette: bool = Field(default=True)
    show_labels: bool = Field(default=True)


class EstimateItemSchema(BaseModel):
    id: str = Field(default="", max_length=80)
    item: str = Field(..., min_length=1, max_length=200)
    size: str = Field(default="—", max_length=120)
    price_num: Optional[float] = Field(default=None, ge=0.0, le=1_000_000_000.0)
    price_text: str = Field(default="", max_length=80)
    url: str = Field(default="", max_length=500)
    url_label: str = Field(default="", max_length=80)
    note: str = Field(default="", max_length=300)
    source_tag: str = Field(default="Вручную", max_length=80)
    included: bool = Field(default=True)


class UpdateEstimateRequest(BaseModel):
    rows: list[EstimateItemSchema] = Field(default_factory=list)
    reset_to_auto: bool = Field(default=False)


class ExportPdfRequest(BaseModel):
    style: Optional[str] = None
    project_title: str = Field(default="", max_length=140)
    client_note: str = Field(default="", max_length=800)
    room_name_override: str = Field(default="", max_length=100)
    style_override: str = Field(default="", max_length=100)
    designer_name: str = Field(default="", max_length=100)
    diagnosis_override: Optional[str] = Field(default=None, max_length=2000)
    materials_override: Optional[str] = Field(default=None, max_length=2000)
    zoning_override: Optional[list[str]] = None
    lighting_override: Optional[list[str]] = None
    include_diagnosis: bool = Field(default=True)
    include_palette: bool = Field(default=True)
    custom_estimate_rows: Optional[list[EstimateItemSchema]] = None
    selected_gallery_shot_ids: Optional[list[str]] = None
    cover_shot_id: Optional[str] = None
    include_photo_redesign: bool = Field(default=True)
    include_collage: bool = Field(default=True)
    layout_mode: str = Field(default="collage_only")  # collage_only | cards (mutually exclusive)
    catalog_id: Optional[str] = None
    collage_id: Optional[str] = None
    collage_template: str = Field(default="auto")
    include_floorplan: bool = Field(default=True)
    include_estimate: bool = Field(default=True)


class UpdatePdfOptionsRequest(BaseModel):
    project_title: str = Field(default="", max_length=140)
    client_note: str = Field(default="", max_length=800)
    room_name_override: str = Field(default="", max_length=100)
    style_override: str = Field(default="", max_length=100)
    designer_name: str = Field(default="", max_length=100)
    diagnosis_override: Optional[str] = Field(default=None, max_length=2000)
    materials_override: Optional[str] = Field(default=None, max_length=2000)
    zoning_override: Optional[list[str]] = None
    lighting_override: Optional[list[str]] = None
    include_diagnosis: bool = Field(default=True)
    include_palette: bool = Field(default=True)
    include_photo_redesign: bool = Field(default=True)
    include_collage: bool = Field(default=True)
    include_floorplan: bool = Field(default=True)
    include_estimate: bool = Field(default=True)
    layout_mode: str = Field(default="collage_only")
    collage_template: str = Field(default="auto")
    cover_shot_id: Optional[str] = None


class SaveProjectDiskRequest(BaseModel):
    title: str = Field(default="", max_length=120)
    pdf_options: Optional[dict[str, Any]] = None


class SetCacheDirRequest(BaseModel):
    cache_dir: str = Field(..., min_length=1, max_length=500)


class ScanModelsRequest(BaseModel):
    folder: str = Field(..., min_length=1, max_length=500)


class SaveModelProfileRequest(BaseModel):
    id: Optional[str] = Field(default=None, max_length=80)
    name: str = Field(..., min_length=1, max_length=80)
    kind: str = Field(default="local")  # local | api
    engine_arch: str = Field(default="sd15")
    model_path: str = Field(default="", max_length=600)
    source_type: str = Field(default="")
    provider: str = Field(default="openai_compatible")
    base_url: str = Field(default="", max_length=500)
    model_name: str = Field(default="", max_length=200)
    api_key: Optional[str] = Field(default=None, max_length=500)
    set_active: bool = Field(default=True)


class SetActiveModelRequest(BaseModel):
    profile_id: str = Field(default="", max_length=120)


class TestModelRequest(BaseModel):
    kind: str = Field(default="api")  # local | api
    model_path: str = Field(default="", max_length=600)
    provider: str = Field(default="openai_compatible")
    base_url: str = Field(default="", max_length=500)
    model_name: str = Field(default="", max_length=200)
    api_key: Optional[str] = Field(default=None, max_length=500)
    profile_id: Optional[str] = Field(default=None, max_length=80)


class DownloadPresetRequest(BaseModel):
    preset_id: str = Field(..., min_length=1, max_length=60)
