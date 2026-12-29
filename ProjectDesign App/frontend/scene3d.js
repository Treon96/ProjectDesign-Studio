/**
 * ProjectDesign App — Stage 1 Pro 3D Engine (CAD Constructor + GLB Library + Volumetric 3D)
 *   - Режим 1 («Объёмная 3D-сцена»): обратная 3D-проекция рендеров + Shift+рамка / клик для правки в 3D
 *   - Режим 2 («Конструктор .glb»): OrbitControls (ПКМ орбита, Колесо зум к цели, СКМ панорама),
 *     TransformControls гизмо, плавный ресайз стен на месте без пересоздания WebGL,
 *     перебор перекрытых объектов повторным кликом и съёмка Depth+Normal с реальных .glb-моделей.
 */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function decodeUint8B64(b64) {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i += 1) {
      out[i] = bin.charCodeAt(i);
    }
    return out;
  }

  function decodeUint16B64(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i += 1) {
      bytes[i] = bin.charCodeAt(i);
    }
    return new Uint16Array(bytes.buffer);
  }

  function createLinearDepthMaterial(zNear = 0.4, zFar = 7.5) {
    return new THREE.ShaderMaterial({
      uniforms: {
        uNear: { value: zNear },
        uFar: { value: zFar },
      },
      vertexShader: `
        varying float vViewDist;
        void main() {
          vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
          vViewDist = -mvPos.z;
          gl_Position = projectionMatrix * mvPos;
        }
      `,
      fragmentShader: `
        uniform float uNear;
        uniform float uFar;
        varying float vViewDist;
        void main() {
          float norm = clamp((vViewDist - uNear) / max(0.1, uFar - uNear), 0.0, 0.96);
          float bright = clamp(pow(1.0 - norm, 0.92), 0.04, 1.0);
          gl_FragColor = vec4(bright, bright, bright, 1.0);
        }
      `,
      side: THREE.DoubleSide,
    });
  }

  function createWorldDistanceDepthMaterial(camPosVec3, maxRange = 24.0) {
    return new THREE.ShaderMaterial({
      uniforms: {
        uRefCamPos: { value: camPosVec3.clone() },
        uMaxRange: { value: maxRange },
      },
      vertexShader: `
        varying vec3 vWorldPos;
        void main() {
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vWorldPos = wp.xyz;
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: `
        uniform vec3 uRefCamPos;
        uniform float uMaxRange;
        varying vec3 vWorldPos;
        void main() {
          float d = clamp(length(vWorldPos - uRefCamPos) / max(0.5, uMaxRange), 0.0, 0.9999);
          float scaled = d * 255.0;
          float hi = floor(scaled) / 255.0;
          float lo = fract(scaled);
          gl_FragColor = vec4(hi, lo, 0.0, 1.0);
        }
      `,
      side: THREE.FrontSide,
    });
  }

  let _DUMMY_1X1_TEX = null;
  function createDummy1x1Tex() {
    if (_DUMMY_1X1_TEX) return _DUMMY_1X1_TEX;
    const data = new Uint8Array([255, 255, 255, 255]);
    const t = new THREE.DataTexture(data, 1, 1, THREE.RGBAFormat);
    t.needsUpdate = true;
    _DUMMY_1X1_TEX = t;
    return t;
  }

  function createProjectiveSolidMaterial(projEntries, baseOpts = {}) {
    const entries = projEntries || [];
    const fallbackTex = createDummy1x1Tex();
    const u = {
      uBaseColor: { value: new THREE.Color(baseOpts.baseColor || "#d4d0c8") },
      uBaseTex: { value: baseOpts.baseTex || fallbackTex },
      uHasBaseTex: { value: baseOpts.baseTex ? 1.0 : 0.0 },
      uUseWorldUv: { value: baseOpts.useWorldUv ? 1.0 : 0.0 },
      uUvRepeat: { value: baseOpts.uvRepeat || new THREE.Vector2(1, 1) },
      uProjStrength: { value: baseOpts.projStrength != null ? baseOpts.projStrength : 1.0 },
      uMaxRange: { value: 24.0 },
      uDepthEps: { value: baseOpts.depthEps != null ? baseOpts.depthEps : 0.24 },
      uTexelStep: { value: baseOpts.texelStep != null ? baseOpts.texelStep : (1.0 / 1024.0) },
      uMinFacing: { value: baseOpts.minFacing != null ? baseOpts.minFacing : 0.02 },
      uMaxFacing: { value: baseOpts.maxFacing != null ? baseOpts.maxFacing : 0.18 },
      uBorderMin: { value: baseOpts.borderMin != null ? baseOpts.borderMin : 0.002 },
      uBorderMax: { value: baseOpts.borderMax != null ? baseOpts.borderMax : 0.035 },
    };
    const identityMat = new THREE.Matrix4();
    const zeroVec = new THREE.Vector3();
    for (let i = 0; i < 6; i += 1) {
      const e = entries[i];
      u[`uActive${i}`] = { value: e ? 1.0 : 0.0 };
      u[`uColMap${i}`] = { value: e ? e.colorTex : fallbackTex };
      u[`uDepMap${i}`] = { value: e ? e.depthTex : fallbackTex };
      u[`uProjMat${i}`] = { value: e ? e.projMat.clone() : identityMat.clone() };
      u[`uCamPos${i}`] = { value: e ? e.camPos.clone() : zeroVec.clone() };
    }

    return new THREE.ShaderMaterial({
      uniforms: u,
      vertexColors: Boolean(baseOpts.vertexColors),
      side: baseOpts.side != null ? baseOpts.side : THREE.FrontSide,
      vertexShader: `
        varying vec3 vWorldPos;
        varying vec3 vWorldNormal;
        varying vec2 vUv;
        varying vec3 vVtxCol;
        void main() {
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vWorldPos = wp.xyz;
          vWorldNormal = normalize(mat3(modelMatrix) * normal);
          vUv = uv;
          #ifdef USE_COLOR_ALPHA
            vVtxCol = color.rgb;
          #elif defined(USE_COLOR)
            vVtxCol = color;
          #else
            vVtxCol = vec3(1.0);
          #endif
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: `
        uniform vec3 uBaseColor;
        uniform sampler2D uBaseTex;
        uniform float uHasBaseTex;
        uniform float uUseWorldUv;
        uniform vec2 uUvRepeat;
        uniform float uProjStrength;
        uniform float uMaxRange;
        uniform float uDepthEps;
        uniform float uTexelStep;
        uniform float uMinFacing;
        uniform float uMaxFacing;
        uniform float uBorderMin;
        uniform float uBorderMax;

        uniform float uActive0; uniform sampler2D uColMap0; uniform sampler2D uDepMap0; uniform mat4 uProjMat0; uniform vec3 uCamPos0;
        uniform float uActive1; uniform sampler2D uColMap1; uniform sampler2D uDepMap1; uniform mat4 uProjMat1; uniform vec3 uCamPos1;
        uniform float uActive2; uniform sampler2D uColMap2; uniform sampler2D uDepMap2; uniform mat4 uProjMat2; uniform vec3 uCamPos2;
        uniform float uActive3; uniform sampler2D uColMap3; uniform sampler2D uDepMap3; uniform mat4 uProjMat3; uniform vec3 uCamPos3;
        uniform float uActive4; uniform sampler2D uColMap4; uniform sampler2D uDepMap4; uniform mat4 uProjMat4; uniform vec3 uCamPos4;
        uniform float uActive5; uniform sampler2D uColMap5; uniform sampler2D uDepMap5; uniform mat4 uProjMat5; uniform vec3 uCamPos5;

        varying vec3 vWorldPos;
        varying vec3 vWorldNormal;
        varying vec2 vUv;
        varying vec3 vVtxCol;

        float decodeDepthDist(sampler2D depMap, vec2 uv) {
          vec2 ds = texture2D(depMap, clamp(uv, vec2(0.001), vec2(0.999))).rg;
          return (ds.r + ds.g / 255.0) * uMaxRange;
        }

        void accumProj(
          float isActive, sampler2D colMap, sampler2D depMap, mat4 pMat, vec3 cPos,
          vec3 wPos, vec3 wNorm, inout vec4 acc, inout float maxVis
        ) {
          if (isActive < 0.5) return;
          vec4 clip = pMat * vec4(wPos, 1.0);
          if (clip.w <= 0.08) return;
          vec2 puv = (clip.xy / clip.w) * 0.5 + 0.5;
          if (puv.x <= 0.002 || puv.x >= 0.998 || puv.y <= 0.002 || puv.y >= 0.998) return;
          vec3 toCam = normalize(cPos - wPos);
          float facing = dot(wNorm, toCam);
          if (facing <= 0.0) return;

          float dStep = uTexelStep * 1.5;
          float dC = decodeDepthDist(depMap, puv);
          float dL = decodeDepthDist(depMap, puv - vec2(dStep, 0.0));
          float dR = decodeDepthDist(depMap, puv + vec2(dStep, 0.0));
          float dD = decodeDepthDist(depMap, puv - vec2(0.0, dStep));
          float dU = decodeDepthDist(depMap, puv + vec2(0.0, dStep));
          float minD = min(dC, min(min(dL, dR), min(dD, dU)));

          float fragDist = length(wPos - cPos);
          float depthDiff = fragDist - minD;
          float effTol = uDepthEps + 0.045 * (1.0 - clamp(facing, 0.0, 1.0));
          if (minD > 0.12 && depthDiff > effTol) return;
          float depthFade = minD > 0.12 ? (1.0 - smoothstep(effTol * 0.45, effTol, depthDiff)) : 1.0;

          float border = min(min(puv.x, 1.0 - puv.x), min(puv.y, 1.0 - puv.y));
          float borderFade = smoothstep(uBorderMin, uBorderMax, border);
          float facingMask = smoothstep(uMinFacing, uMaxFacing, facing);
          float visMask = borderFade * facingMask * depthFade;
          float nearFade = smoothstep(0.10, 0.35, fragDist);
          float distWeight = 1.0 / (1.0 + 0.04 * fragDist);
          float facingPow = pow(facingMask, 1.25);
          float w = max(0.005, borderFade * facingPow * depthFade * nearFade * distWeight);
          float wSharp = pow(w, 5.0);
          vec3 pCol = texture2D(colMap, puv).rgb;
          acc += vec4(pCol * wSharp, wSharp);
          maxVis = max(maxVis, visMask);
        }

        void main() {
          vec3 n = normalize(vWorldNormal);
          vec2 triUv = (abs(n.y) > 0.65) ? vWorldPos.xz : ((abs(n.x) > 0.65) ? vWorldPos.zy : vWorldPos.xy);
          vec2 effUv = (uUseWorldUv > 0.5 ? triUv : vUv) * uUvRepeat;
          vec3 texBase = uHasBaseTex > 0.5 ? texture2D(uBaseTex, effUv).rgb : vec3(1.0);
          float hemi = uHasBaseTex > 0.5
            ? (0.90 + 0.08 * clamp(n.y * 0.5 + 0.5, 0.0, 1.0))
            : (0.78 + 0.18 * clamp(n.y * 0.5 + 0.5, 0.0, 1.0));
          float sun = max(dot(n, normalize(vec3(0.42, 0.86, 0.34))), 0.0) * (uHasBaseTex > 0.5 ? 0.06 : 0.10);
          vec3 baseLit = clamp(uBaseColor * vVtxCol * texBase * (hemi + sun), 0.0, 1.0);

          vec4 acc = vec4(0.0);
          float maxVis = 0.0;
          accumProj(uActive0, uColMap0, uDepMap0, uProjMat0, uCamPos0, vWorldPos, n, acc, maxVis);
          accumProj(uActive1, uColMap1, uDepMap1, uProjMat1, uCamPos1, vWorldPos, n, acc, maxVis);
          accumProj(uActive2, uColMap2, uDepMap2, uProjMat2, uCamPos2, vWorldPos, n, acc, maxVis);
          accumProj(uActive3, uColMap3, uDepMap3, uProjMat3, uCamPos3, vWorldPos, n, acc, maxVis);
          accumProj(uActive4, uColMap4, uDepMap4, uProjMat4, uCamPos4, vWorldPos, n, acc, maxVis);
          accumProj(uActive5, uColMap5, uDepMap5, uProjMat5, uCamPos5, vWorldPos, n, acc, maxVis);

          if (acc.a > 1e-8) {
            vec3 projCol = acc.rgb / acc.a;
            float blend = clamp(maxVis * uProjStrength, 0.0, 1.0);
            gl_FragColor = vec4(mix(baseLit, projCol, blend), 1.0);
          } else {
            gl_FragColor = vec4(baseLit, 1.0);
          }
        }
      `,
    });
  }

  class Scene3DManager {
    constructor() {
      this.mode = "constructor";
      this.activeEngineMode = null;
      this.renderUnlocked = false;
      this.payload = null;
      this.layout3d = null;
      this.catalog = [];
      this.activeViewIdx = 0;
      this.selectedItemId = null;
      this.gizmoMode = "translate";
      this.xrayEnabled = false;
      this.textureMode = "design";
      this.pbrMaterialsEnabled = true;
      this.volDockMode = "edit";
      this.sceneBrightness = 1.0;
      this._userToggledPhotoProj = false;
      this._dynamicRoomLights = [];
      this._texCache = new Map();
      this._linearTexCache = new Map();
      this._hostResizeObserver = null;
      this._lastHostW = 0;
      this._lastHostH = 0;
      this.isFullscreen = false;
      this.dockCollapsed = false;

      this.volSelection = null;
      this.volRectStart = null;
      this.callbacks = {};
      this.apiBaseProvider = null;

      this.renderer = null;
      this.scene = null;
      this.camera = null;
      this.orbit = null;
      this.gizmo = null;
      this.animId = null;
      this.lastFrameTs = null;

      // Volumetric camera state
      this.camPos = new THREE.Vector3(0, 0.0, 0.04);
      this.yaw = 0;
      this.pitch = -0.02;
      this.volFov = 58;
      this.volBounds = { minX: -2.2, maxX: 2.2, minY: -0.75, maxY: 0.95, minZ: -2.6, maxZ: 2.6 };
      this._featherAlphaTex = null;

      this.activeKeys = new Set();
      this.activePadDirs = new Set();
      this.volumetricMeshes = [];
      this.volDepthTargets = [];
      this.projCameras = [];
      this.volSelectionBoxHelper = null;
      this.glbUrlCache = new Map();
      this._bumpCache = new Map();
      this._contactShadowTex = null;
      this._studioEnvRT = null;
      this._volBuildSeq = 0;

      // Constructor persistent objects (updated in-place without recreating WebGL!)
      this.roomShellGroup = null;
      this.renderWallsGroup = null;
      this.furnitureRootGroup = null;
      this.furnitureGroups = [];
      this._dynamicRoomLights = [];
      this.edgeHandles = [];
      this.selectionBoxHelper = null;
      this.glbTemplates = new Map();
      this.glbLoading = new Set();
      this.gltfLoader = window.THREE?.GLTFLoader ? new THREE.GLTFLoader() : null;

      this.draggingItem = null;
      this.resizingEdge = null;
      this.resizeDragState = null;
      this.dragOffset = new THREE.Vector3();
      this.isOrbitingVol = false;
      this.pointerDownPos = { x: 0, y: 0 };
      this.prevPointer = { x: 0, y: 0 };
      this.lastPickState = { x: -999, y: -999, ts: 0, ids: [], cycleIdx: 0 };
      this.floorPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
      this.raycaster = new THREE.Raycaster();
      this.raycaster.params.Line.threshold = 0.01;
      this.eventsBound = false;
      this.layoutHistory = [];
      this.wallSnapEnabled = true;
      this.paletteCategory = "all";
      this.paletteSearch = "";
    }

    init(callbacks = {}) {
      this.callbacks = callbacks;
      if (callbacks.resolveAssetUrl) {
        this.apiBaseProvider = callbacks.resolveAssetUrl;
      }
      if (!this.eventsBound) {
        this.bindUiEvents();
        this.eventsBound = true;
      }
    }

    resolveModelUrl(kind) {
      const rel = `/hq-models/${kind}.glb`;
      return this.apiBaseProvider ? this.apiBaseProvider(rel) : rel;
    }

    setCatalog(items) {
      this.catalog = Array.isArray(items) ? items : [];
      this.renderPalette();
    }

    _getItemCategory(kind) {
      const map = {
        sofa: ["living"],
        sofa_corner: ["living"],
        armchair: ["living", "bedroom"],
        coffee_table: ["living"],
        round_table: ["living", "kitchen"],
        dining_table: ["kitchen", "living"],
        desk: ["living", "bedroom"],
        chair: ["kitchen", "living"],
        office_chair: ["living"],
        bed: ["bedroom"],
        nightstand: ["bedroom", "storage"],
        dresser: ["bedroom", "storage"],
        cabinet: ["storage", "bedroom"],
        wardrobe_sliding: ["storage", "bedroom"],
        bookshelf: ["storage", "living"],
        tv_console: ["living", "storage"],
        kitchen: ["kitchen"],
        kitchen_island: ["kitchen"],
        fridge: ["kitchen"],
        washer: ["bath", "kitchen"],
        bathtub: ["bath"],
        vanity: ["bath"],
        toilet: ["bath"],
        plant: ["decor", "living"],
        lamp: ["decor", "living"],
        arc_lamp: ["decor", "living"],
        chandelier: ["decor"],
        light_spot: ["decor", "living"],
        mirror: ["decor", "bedroom", "bath"],
        wall_art: ["decor"],
        curtains: ["decor"],
        pouf: ["living", "bedroom"],
        rug: ["living", "bedroom", "decor"],
        door: ["storage", "decor"],
        shoe_rack: ["hallway", "storage"],
        hallway_bench: ["hallway", "living"],
        coat_rack: ["hallway", "storage"],
        corner_wardrobe: ["storage", "bedroom"],
        vitrine: ["storage", "living"],
        wall_shelf: ["storage", "decor"],
        vanity_table: ["bedroom"],
        single_bed: ["bedroom"],
        crib: ["bedroom"],
        bar_stool: ["kitchen"],
        dishwasher: ["kitchen"],
        oven_tower: ["kitchen"],
        dining_bench: ["kitchen", "living"],
        shower_cabin: ["bath"],
        wall_tv: ["living", "bedroom"],
        fireplace: ["living"],
        wall_sconce: ["decor", "living"],
        track_light: ["decor", "living"],
        ac_unit: ["decor", "living"],
        radiator: ["decor", "living"],
      };
      return map[String(kind || "")] || ["living"];
    }

    renderPalette() {
      const host = $("layout-palette");
      if (!host) return;
      host.innerHTML = "";
      const q = (this.paletteSearch || "").trim().toLowerCase();
      const cat = this.paletteCategory || "all";
      const filtered = (this.catalog || []).filter((tpl) => {
        if (cat !== "all" && !this._getItemCategory(tpl.kind).includes(cat)) return false;
        if (q && !String(tpl.label || "").toLowerCase().includes(q) && !String(tpl.kind || "").toLowerCase().includes(q)) {
          return false;
        }
        return true;
      });
      if (!filtered.length) {
        host.innerHTML = `<span style="font-size:12px; color:var(--text-muted);">Ничего не найдено по фильтру</span>`;
        return;
      }

      const makeTile = (tpl) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "palette-item-tile";
        const w = Number(tpl.w_m || 0).toFixed(1).replace(/\.0$/, "");
        const d = Number(tpl.d_m || 0).toFixed(1).replace(/\.0$/, "");
        btn.title = `${tpl.label} (${tpl.w_m}×${tpl.d_m}×${tpl.h_m} м)`;
        btn.innerHTML = `<span class="palette-item-name">${escapeHtml(tpl.label)}</span><span class="palette-item-dim">${w}×${d} м</span>`;
        btn.addEventListener("click", () => this.addFurnitureFromTemplate(tpl));
        return btn;
      };

      if (cat === "all" && !q) {
        const groupDefs = [
          ["living", "Гостиная"],
          ["bedroom", "Спальня"],
          ["kitchen", "Кухня"],
          ["bath", "Ванная"],
          ["hallway", "Прихожая"],
          ["storage", "Хранение"],
          ["decor", "Свет и декор"],
        ];
        const placed = new Set();
        for (const [gKey, gTitle] of groupDefs) {
          const items = filtered.filter((tpl) => {
            if (placed.has(tpl.kind)) return false;
            return (this._getItemCategory(tpl.kind)[0] || "living") === gKey;
          });
          if (!items.length) continue;
          items.forEach((tpl) => placed.add(tpl.kind));
          const hdr = document.createElement("div");
          hdr.className = "palette-group-title";
          hdr.textContent = `${gTitle} (${items.length})`;
          host.appendChild(hdr);
          const grid = document.createElement("div");
          grid.className = "palette-grid-2";
          items.forEach((tpl) => grid.appendChild(makeTile(tpl)));
          host.appendChild(grid);
        }
        const rest = filtered.filter((tpl) => !placed.has(tpl.kind));
        if (rest.length) {
          const grid = document.createElement("div");
          grid.className = "palette-grid-2";
          rest.forEach((tpl) => grid.appendChild(makeTile(tpl)));
          host.appendChild(grid);
        }
      } else {
        const grid = document.createElement("div");
        grid.className = "palette-grid-2";
        filtered.forEach((tpl) => grid.appendChild(makeTile(tpl)));
        host.appendChild(grid);
      }
    }

    setMode(modeName) {
      let target =
        modeName === "constructor"
          ? "constructor"
          : (modeName === "panorama360" ? "panorama360" : "volumetric");
      if (target === "volumetric" && !this.renderUnlocked && !this.payload) {
        target = "constructor";
      }
      if (target === "panorama360" && !this.panorama360Url && !this.payload?.panorama_360_url) {
        target = this.payload ? "volumetric" : "constructor";
      }
      this.mode = target;
      document.querySelectorAll("#scene3d-mode-bar .seg-btn").forEach((b) => {
        b.classList.toggle("active", b.getAttribute("data-3d-mode") === this.mode);
      });
      $("volumetric-toolbar")?.classList.toggle("hidden", this.mode !== "volumetric");
      $("vol-dock-tabs")?.classList.toggle("hidden", this.mode !== "volumetric");
      $("btn-load-3d")?.classList.toggle("hidden", this.mode !== "volumetric");
      $("btn-back-to-tech-scene")?.classList.toggle("hidden", this.mode === "constructor");
      if (this.mode === "volumetric") {
        this.setVolDockMode(this.volDockMode || "edit", false);
      } else if (this.mode === "panorama360") {
        $("volumetric-editor-panel")?.classList.add("hidden");
        $("constructor-panel")?.classList.remove("hidden");
      } else {
        $("volumetric-editor-panel")?.classList.add("hidden");
        $("constructor-panel")?.classList.remove("hidden");
      }
      $("scene3d-main-grid")?.classList.add("with-side");
      $("scene3d-main-grid")?.classList.toggle("with-constructor", true);
      const isCons = this.mode === "constructor" || (this.mode === "volumetric" && this.volDockMode === "edit");
      $("btn-hud-snap")?.classList.toggle("hidden", !isCons);
      $("btn-hud-undo")?.classList.toggle("hidden", !isCons);
      $("btn-hud-dup")?.classList.toggle("hidden", !isCons);
      const canUpscale =
        (this.mode === "panorama360" && Boolean(this.panorama360Url || this.payload?.panorama_360_url)) ||
        (this.mode === "volumetric" && Boolean(this.renderUnlocked));
      $("btn-upscale-3d-scene")?.classList.toggle("hidden", !canUpscale);
      this.updateHudActionStates();
      this.updateWallDistanceRuler(isCons ? this.getSelectedItem() : null);
      this.syncVolRectOverlayVisibility(false);
      this.callbacks.onModeChanged?.(this.mode);
      requestAnimationFrame(() => this.resizeRendererToHost());

      if (this.mode === "panorama360") {
        const pUrl = this.panorama360Url || this.payload?.panorama_360_url || "";
        if (pUrl) this.buildPanorama360Scene(pUrl);
      } else if (this.mode === "volumetric") {
        if (this.payload) this.buildVolumetricScene();
      } else {
        if (!this.layout3d && this.callbacks.onNeedLayout) {
          this.callbacks.onNeedLayout();
        } else if (this.layout3d) {
          this.ensureConstructorScene();
        }
      }
    }

    setVolDockMode(subMode = "edit") {
      this.volDockMode = subMode === "ai" ? "ai" : "edit";
      document.querySelectorAll("#vol-dock-tabs .seg-btn").forEach((b) => {
        b.classList.toggle("active", b.getAttribute("data-vol-dock") === this.volDockMode);
      });
      if (this.mode === "volumetric") {
        const showEdit = this.volDockMode === "edit";
        $("constructor-panel")?.classList.toggle("hidden", !showEdit);
        $("volumetric-editor-panel")?.classList.toggle("hidden", showEdit);
        $("btn-hud-snap")?.classList.toggle("hidden", !showEdit);
        $("btn-hud-undo")?.classList.toggle("hidden", !showEdit);
        $("btn-hud-dup")?.classList.toggle("hidden", !showEdit);
        if (showEdit) {
          this.renderItemInspector();
          this.renderConstructorItemsList();
        }
      }
    }

    setRenderUnlocked(unlocked) {
      this.renderUnlocked = Boolean(unlocked);
      const btn = $("btn-mode-volumetric");
      if (btn) {
        btn.disabled = !this.renderUnlocked;
        btn.title = this.renderUnlocked
          ? "Открыть готовый AI 3D-рендер сцены"
          : "Сначала запустите 3D-рендер по этой сцене";
      }
    }

    syncVolRectOverlayVisibility(shiftHeld = false) {
      const ov = $("vol-rect-overlay");
      if (!ov) return;
      const boxOn = Boolean($("vol-box-select-toggle")?.checked || shiftHeld);
      const show = this.mode === "volumetric" && boxOn && this.volumetricMeshes.length > 0;
      ov.classList.toggle("hidden", !show);
      if (show) {
        const host = $("scene3d-canvas-host");
        if (host && (ov.width !== host.clientWidth || ov.height !== host.clientHeight)) {
          ov.width = Math.max(100, host.clientWidth || 640);
          ov.height = Math.max(100, host.clientHeight || 540);
        }
      }
    }

    setPayload(payload, preferredMode = null) {
      this.payload = payload;
      if (payload) {
        this.setRenderUnlocked(true);
      }
      if (payload?.layout_3d && !this.layout3d) {
        this.layout3d = JSON.parse(JSON.stringify(payload.layout_3d));
      } else if (payload?.layout_3d && preferredMode === "constructor") {
        this.layout3d = JSON.parse(JSON.stringify(payload.layout_3d));
      }
      this.activeViewIdx = Number(payload?.active_view_idx || 0);
      const isLayoutR = Boolean(payload?.solid_3d?.is_layout_render);
      const projToggle = $("vol-proj-overlay-toggle");
      if (projToggle && !this._userToggledPhotoProj) {
        // Вариант 3: по умолчанию всегда открывается чистая PBR 3D-прогулка без грязной 6-камерной проекции
        projToggle.checked = false;
      }
      const panoUrl = payload?.panorama_360_url || "";
      this.panorama360Url = panoUrl;
      const panoBtn = $("btn-mode-pano360");
      if (panoBtn) {
        panoBtn.classList.toggle("hidden", !panoUrl);
        panoBtn.disabled = !panoUrl;
      }
      const panoDl = $("btn-download-pano360");
      if (panoDl) {
        panoDl.classList.toggle("hidden", !panoUrl);
        if (panoUrl) {
          const effPanoUrl =
            this.apiBaseProvider && !String(panoUrl).startsWith("data:") && !String(panoUrl).startsWith("http")
              ? this.apiBaseProvider(String(panoUrl))
              : String(panoUrl);
          panoDl.href = effPanoUrl;
        }
      }
      $("btn-vol-upgrade-360")?.classList.toggle("hidden", !(isLayoutR && (payload?.volumetric_views || []).length <= 1));
      $("vol-stale-render-pill")?.classList.add("hidden");
      if (preferredMode) {
        this.mode = preferredMode;
      }
      this.setMode(this.mode);
      requestAnimationFrame(() => this.resizeRendererToHost());
    }

    resizeRendererToHost() {
      const host = $("scene3d-canvas-host");
      if (!this.renderer || !this.camera || !host) return;
      const w = host.clientWidth || 0;
      const h = host.clientHeight || 0;
      if (w < 60 || h < 60) return;
      if (Math.abs(w - this._lastHostW) <= 1 && Math.abs(h - this._lastHostH) <= 1) return;
      this._lastHostW = w;
      this._lastHostH = h;
      this.camera.aspect = w / Math.max(1, h);
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(w, h, false);
      const ov = $("vol-rect-overlay");
      if (ov && !ov.classList.contains("hidden")) {
        ov.width = Math.max(100, w);
        ov.height = Math.max(100, h);
      }
    }

    toggleFullscreen3D(forceState = null) {
      this.isFullscreen = forceState != null ? Boolean(forceState) : !this.isFullscreen;
      document.body.classList.toggle("scene3d-fullscreen", this.isFullscreen);
      [$("btn-3d-fullscreen"), $("btn-hud-fullscreen")].forEach((btn) => {
        if (!btn) return;
        btn.classList.toggle("btn-primary", this.isFullscreen);
        if (btn.id === "btn-3d-fullscreen") {
          btn.textContent = this.isFullscreen ? "Оконный режим" : "На весь экран";
        } else {
          btn.textContent = this.isFullscreen ? "Выйти" : "Экран";
        }
      });
      requestAnimationFrame(() => this.resizeRendererToHost());
    }

    toggleSideDock(forceState = null) {
      this.dockCollapsed = forceState != null ? Boolean(forceState) : !this.dockCollapsed;
      $("scene3d-main-grid")?.classList.toggle("dock-collapsed", this.dockCollapsed);
      document.body.classList.toggle("scene3d-dock-open", !this.dockCollapsed);
      const btn = $("btn-3d-toggle-dock");
      if (btn) {
        btn.classList.toggle("btn-primary", !this.dockCollapsed);
        btn.textContent = this.dockCollapsed ? "Инструменты и мебель" : "Скрыть панель";
      }
      requestAnimationFrame(() => this.resizeRendererToHost());
    }

    _syncRoomDimInputs(wVal, lVal, hVal) {
      const cw = Math.max(1.2, Math.min(18.0, Number(wVal ?? this.layout3d?.width_m) || 3.2));
      const cl = Math.max(1.2, Math.min(18.0, Number(lVal ?? this.layout3d?.length_m) || 4.2));
      const ch = Math.max(2.0, Math.min(5.0, Number(hVal ?? this.layout3d?.height_m) || 2.7));
      if ($("constructor-width-m") && document.activeElement !== $("constructor-width-m")) {
        $("constructor-width-m").value = cw.toFixed(1);
      }
      if ($("constructor-length-m") && document.activeElement !== $("constructor-length-m")) {
        $("constructor-length-m").value = cl.toFixed(1);
      }
      if ($("constructor-area-badge")) {
        $("constructor-area-badge").textContent = `${(cw * cl).toFixed(1)} м²`;
      }
      if ($("width-m") && document.activeElement !== $("width-m")) {
        $("width-m").value = cw.toFixed(1);
      }
      if ($("length-m") && document.activeElement !== $("length-m")) {
        $("length-m").value = cl.toFixed(1);
      }
      if ($("area-display")) {
        $("area-display").textContent = `${(cw * cl).toFixed(1)} м²`;
      }
      this._syncCeilingInputs(ch);
    }

    _syncCeilingInputs(hVal) {
      const clamped = Math.max(2.0, Math.min(5.0, Number(hVal) || 2.7));
      const str = clamped.toFixed(2).replace(/\.00$/, "");
      if ($("constructor-ceiling-h") && document.activeElement !== $("constructor-ceiling-h")) {
        $("constructor-ceiling-h").value = clamped.toFixed(2);
      }
      if ($("constructor-ceiling-range") && document.activeElement !== $("constructor-ceiling-range")) {
        $("constructor-ceiling-range").value = clamped.toFixed(2);
      }
      if ($("ceiling-h") && document.activeElement !== $("ceiling-h")) {
        $("ceiling-h").value = str;
      }
    }

    setLayout(layout3d) {
      this.layout3d = JSON.parse(JSON.stringify(layout3d));
      if (this.layout3d.texture_mode) {
        this.textureMode = this.layout3d.texture_mode === "technical" ? "technical" : "design";
        this.pbrMaterialsEnabled = this.textureMode === "design";
        document.querySelectorAll("#tex-mode-bar .seg-btn").forEach((b) => {
          b.classList.toggle("active", b.getAttribute("data-tex-mode") === this.textureMode);
        });
      }
      if ($("constructor-room-shape")) {
        $("constructor-room-shape").value = this.layout3d.room_shape || "rect";
      }
      this._syncRoomDimInputs(
        Number(this.layout3d.width_m || 3.2),
        Number(this.layout3d.length_m || 4.2),
        Number(this.layout3d.height_m || 2.7)
      );
      if ($("constructor-area-badge")) {
        const area = this.computePolygonArea(this._getEffectiveRoomPolygon());
        $("constructor-area-badge").textContent = `${area.toFixed(1)} м²`;
      }
      if (!this.selectedItemId && this.layout3d.items?.length) {
        this.selectedItemId = this.layout3d.items[0].id;
      }
      if (this.mode === "constructor") {
        this.ensureConstructorScene(true);
      }
    }

    computePolygonArea(poly) {
      if (!Array.isArray(poly) || poly.length < 3) return 0;
      let s = 0;
      for (let i = 0; i < poly.length; i += 1) {
        const [x1, z1] = poly[i];
        const [x2, z2] = poly[(i + 1) % poly.length];
        s += Number(x1) * Number(z2) - Number(x2) * Number(z1);
      }
      return Math.abs(s) * 0.5;
    }

    buildPresetPolygon(shape, W, L) {
      const w = Math.max(1.2, Number(W || 3.2));
      const l = Math.max(1.2, Number(L || 4.2));
      const sh = String(shape || "rect").toLowerCase();
      if (sh === "l_shape") {
        const cw = Math.max(0.35, Math.min(w * 0.65, w * 0.38));
        const cl = Math.max(0.35, Math.min(l * 0.65, l * 0.36));
        return [[0, 0], [w - cw, 0], [w - cw, cl], [w, cl], [w, l], [0, l]].map(([x, z]) => [Number(x.toFixed(3)), Number(z.toFixed(3))]);
      }
      if (sh === "niche") {
        const nw = Math.max(0.4, Math.min(w * 0.6, w * 0.38));
        const nd = Math.max(0.25, Math.min(1.8, Math.min(0.75, l * 0.2)));
        const x0 = (w - nw) * 0.5;
        const x1 = x0 + nw;
        const sz = l / (l + nd);
        return [[0, nd], [x0, nd], [x0, 0], [x1, 0], [x1, nd], [w, nd], [w, l + nd], [0, l + nd]]
          .map(([x, z]) => [Number(x.toFixed(3)), Number((z * sz).toFixed(3))]);
      }
      if (sh === "bay") {
        const bw = Math.max(0.6, Math.min(w * 0.78, w * 0.58));
        const bd = Math.max(0.25, Math.min(1.6, Math.min(0.85, l * 0.22)));
        const x0 = (w - bw) * 0.5;
        const x1 = x0 + bw;
        const inL = Math.max(0.8, l - bd);
        const bev = bw * 0.18;
        return [[0, bd], [x0, bd], [x0 + bev, 0], [x1 - bev, 0], [x1, bd], [w, bd], [w, inL + bd], [0, inL + bd]]
          .map(([x, z]) => [Number(x.toFixed(3)), Number(z.toFixed(3))]);
      }
      if (sh === "rounded") {
        const r = Math.max(0.35, Math.min(w * 0.45, l * 0.42, Math.min(w, l) * 0.32));
        const segs = 6;
        const pts = [[0, l], [w, l], [w, r]];
        for (let i = 1; i <= segs; i += 1) {
          const ang = -(Math.PI * 0.5) * (i / segs);
          pts.push([w - r + r * Math.cos(ang), r + r * Math.sin(ang)]);
        }
        for (let i = 0; i <= segs; i += 1) {
          const ang = -Math.PI * 0.5 - (Math.PI * 0.5) * (i / segs);
          pts.push([r + r * Math.cos(ang), r + r * Math.sin(ang)]);
        }
        return pts.map(([x, z]) => [Number(x.toFixed(3)), Number(z.toFixed(3))]);
      }
      return [[0, 0], [Number(w.toFixed(3)), 0], [Number(w.toFixed(3)), Number(l.toFixed(3))], [0, Number(l.toFixed(3))]];
    }

    setRoomShape(shape, customPolygon = null, recordHistory = true) {
      if (!this.layout3d) return;
      if (recordHistory) this.pushLayoutSnapshot();
      const W = Number(this.layout3d.width_m || 3.2);
      const L = Number(this.layout3d.length_m || 4.2);
      const sh = String(shape || "rect").toLowerCase();
      let poly = null;
      if (sh === "custom" && Array.isArray(customPolygon) && customPolygon.length >= 3) {
        poly = customPolygon.map((p) => [Number(Number(p[0]).toFixed(3)), Number(Number(p[1]).toFixed(3))]);
      } else {
        poly = this.buildPresetPolygon(sh, W, L);
      }
      this.layout3d.room_shape = sh;
      this.layout3d.room_polygon = poly;
      let minX = Infinity, minZ = Infinity, maxX = -Infinity, maxZ = -Infinity;
      for (const [px, pz] of poly) {
        if (px < minX) minX = px;
        if (pz < minZ) minZ = pz;
        if (px > maxX) maxX = px;
        if (pz > maxZ) maxZ = pz;
      }
      if (isFinite(minX) && maxX - minX >= 0.8 && maxZ - minZ >= 0.8) {
        this.layout3d.width_m = Number(Math.max(1.2, Math.min(18.0, maxX - minX)).toFixed(2));
        this.layout3d.length_m = Number(Math.max(1.2, Math.min(18.0, maxZ - minZ)).toFixed(2));
        if (Math.abs(minX) > 0.005 || Math.abs(minZ) > 0.005) {
          this.layout3d.room_polygon = poly.map(([px, pz]) => [Number((px - minX).toFixed(3)), Number((pz - minZ).toFixed(3))]);
        }
      }
      const nW = Number(this.layout3d.width_m);
      const nL = Number(this.layout3d.length_m);
      for (const it of this.layout3d.items || []) {
        const { hw, hd } = this._getEffectiveHalfExtents(it);
        it.x_m = Number(Math.max(0.0, Math.min(Math.max(0.0, nW - hw * 2), Number(it.x_m || 0))).toFixed(2));
        it.y_m = Number(Math.max(0.0, Math.min(Math.max(0.0, nL - hd * 2), Number(it.y_m || 0))).toFixed(2));
      }
      if ($("constructor-room-shape")) $("constructor-room-shape").value = sh;
      this._syncRoomDimInputs(nW, nL, Number(this.layout3d.height_m || 2.7));
      if ($("constructor-area-badge")) {
        $("constructor-area-badge").textContent = `${this.computePolygonArea(this.layout3d.room_polygon).toFixed(1)} м²`;
      }
      this.callbacks.onLayoutDimsChanged?.(nW, nL, Number(this.layout3d.height_m || 2.7));
      if (this.activeEngineMode === "constructor") {
        this.updateRoomShellGeometry();
        this.syncFurnitureMeshes();
      }
    }

    applyCameraPose(pose) {
      if (!pose || !this.camera) return;
      if (this.mode === "volumetric" || this.mode === "panorama360") {
        this.setMode("constructor");
      }
      const x = Number(pose.x_m ?? 1.5);
      const y = Number(pose.y_m ?? 1.45);
      const z = Number(pose.z_m ?? 3.4);
      const yawR = ((Number(pose.yaw_deg ?? 0)) * Math.PI) / 180.0;
      const pitchR = ((Number(pose.pitch_deg ?? -4)) * Math.PI) / 180.0;
      const fov = Math.max(35, Math.min(95, Number(pose.fov_deg ?? 64)));
      const fwd = new THREE.Vector3(
        Math.cos(pitchR) * Math.sin(yawR),
        Math.sin(pitchR),
        -Math.cos(pitchR) * Math.cos(yawR)
      );
      this.camera.position.set(x, y, z);
      this.camera.fov = fov;
      this.camera.updateProjectionMatrix();
      if (this.orbit) {
        this.orbit.target.set(x + fwd.x * 2.2, y + fwd.y * 2.2, z + fwd.z * 2.2);
        this.orbit.update();
      } else {
        this.camera.lookAt(x + fwd.x * 2.2, y + fwd.y * 2.2, z + fwd.z * 2.2);
      }
    }

    getLayout() {
      return this.layout3d;
    }

    getCameraPose() {
      if (!this.camera) {
        return { x_m: 1.5, y_m: 1.45, z_m: 3.4, yaw_deg: 0, pitch_deg: -4, fov_deg: 64 };
      }
      const pos = this.camera.position;
      const dir = new THREE.Vector3();
      this.camera.getWorldDirection(dir);
      const yawDeg = (Math.atan2(dir.x, -dir.z) * 180) / Math.PI;
      const pitchDeg = (Math.asin(Math.max(-0.99, Math.min(0.99, dir.y))) * 180) / Math.PI;
      return {
        x_m: Number(pos.x.toFixed(3)),
        y_m: Number(Math.max(0.25, Math.min(29.0, pos.y)).toFixed(3)),
        z_m: Number(pos.z.toFixed(3)),
        yaw_deg: Number(yawDeg.toFixed(2)),
        pitch_deg: Number(Math.max(-85, Math.min(85, pitchDeg)).toFixed(2)),
        fov_deg: Number(Math.max(30, Math.min(105, this.camera.fov || 64))),
      };
    }

    clearKeys() {
      this.activeKeys.clear();
      this.activePadDirs.clear();
      this.isOrbitingVol = false;
      this.draggingItem = null;
      this.resizingEdge = null;
      if (this.orbit) this.orbit.enabled = true;
    }

    dispose() {
      if (this._hostResizeObserver) {
        try {
          this._hostResizeObserver.disconnect();
        } catch (_) {}
        this._hostResizeObserver = null;
      }
      this._lastHostW = 0;
      this._lastHostH = 0;
      if (this.animId) {
        cancelAnimationFrame(this.animId);
        this.animId = null;
      }
      this.clearKeys();
      if (this.gizmo) {
        this.gizmo.detach();
        this.gizmo.dispose?.();
        this.gizmo = null;
      }
      if (this.orbit) {
        this.orbit.dispose?.();
        this.orbit = null;
      }
      this.volumetricMeshes = [];
      for (const rt of this.volDepthTargets || []) {
        try {
          rt.dispose();
        } catch (_) {}
      }
      this.volDepthTargets = [];
      this.projCameras = [];
      this.volSelectionBoxHelper = null;
      this.furnitureGroups = [];
      this._dynamicRoomLights = [];
      this.edgeHandles = [];
      this.selectionBoxHelper = null;
      this.roomShellGroup = null;
      this.renderWallsGroup = null;
      this.furnitureRootGroup = null;
      this.activeEngineMode = null;
      if (this._studioEnvRT) {
        try {
          this._studioEnvRT.dispose();
        } catch (_) {}
        this._studioEnvRT = null;
      }
      if (this.renderer) {
        this.renderer.dispose();
        this.renderer = null;
      }
      this.scene = null;
      this.camera = null;
    }

    createRendererHost() {
      const host = $("scene3d-canvas-host");
      if (!host || !window.THREE) return null;
      this.dispose();
      host.innerHTML = "";

      const w = Math.max(320, host.clientWidth || 720);
      const h = Math.max(280, host.clientHeight || 540);
      const renderer = new THREE.WebGLRenderer({ antialias: true });
      renderer.setSize(w, h);
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.toneMapping = THREE.NoToneMapping;
      renderer.toneMappingExposure = 1.0;
      host.appendChild(renderer.domElement);

      const scene = new THREE.Scene();
      const camera = new THREE.PerspectiveCamera(64, w / h, 0.08, 120);

      this.renderer = renderer;
      this.scene = scene;
      this.camera = camera;
      this._lastHostW = w;
      this._lastHostH = h;
      this.lastFrameTs = null;
      if (typeof ResizeObserver !== "undefined") {
        this._hostResizeObserver = new ResizeObserver(() => {
          this.resizeRendererToHost();
        });
        this._hostResizeObserver.observe(host);
      }
      this.bindCanvasInteraction(renderer.domElement);
      this.startLoop();
      requestAnimationFrame(() => this.resizeRendererToHost());
      return { renderer, scene, camera, w, h };
    }

    _getCachedLinearTexture(url, repeatX = 1, repeatY = 1) {
      if (!url) return null;
      const key = `lin::${url}::${repeatX.toFixed(2)}::${repeatY.toFixed(2)}`;
      if (this._linearTexCache.has(key)) return this._linearTexCache.get(key);
      const tex = new THREE.TextureLoader().load(url);
      if (THREE.NoColorSpace !== undefined) tex.colorSpace = THREE.NoColorSpace;
      tex.wrapS = THREE.RepeatWrapping;
      tex.wrapT = THREE.RepeatWrapping;
      tex.repeat.set(Math.max(1, repeatX), Math.max(1, repeatY));
      this._linearTexCache.set(key, tex);
      return tex;
    }

    _getHqTextureUrls() {
      const hq = this.layout3d?.hq_textures || this.payload?.hq_textures || {};
      return {
        plaster: hq.plaster_wall || {
          diff: "/hq-textures/plaster_wall/diff.jpg",
          nor: "/hq-textures/plaster_wall/nor.jpg",
          rough: "/hq-textures/plaster_wall/rough.jpg",
        },
        woodFurniture: hq.wood_furniture || {
          diff: "/hq-textures/wood_furniture/diff.jpg",
          nor: "/hq-textures/wood_furniture/nor.jpg",
          rough: "/hq-textures/wood_furniture/rough.jpg",
        },
        woodFloor: hq.wood_oak_floor || {
          diff: "/hq-textures/wood_oak_floor/diff.jpg",
        },
        fabricBoucle: hq.fabric_boucle || {
          nor: "/hq-textures/fabric_boucle/nor.jpg",
          rough: "/hq-textures/fabric_boucle/rough.jpg",
        },
      };
    }

    _createDimBadgeSprite(text, bgColor = "rgba(15, 23, 42, 0.88)", borderColor = "#38bdf8") {
      const cvs = document.createElement("canvas");
      cvs.width = 384;
      cvs.height = 88;
      const ctx = cvs.getContext("2d");
      ctx.clearRect(0, 0, cvs.width, cvs.height);
      ctx.fillStyle = bgColor;
      ctx.strokeStyle = borderColor;
      ctx.lineWidth = 4;
      if (ctx.roundRect) {
        ctx.beginPath();
        ctx.roundRect(6, 6, cvs.width - 12, cvs.height - 12, 16);
        ctx.fill();
        ctx.stroke();
      } else {
        ctx.fillRect(6, 6, cvs.width - 12, cvs.height - 12);
        ctx.strokeRect(6, 6, cvs.width - 12, cvs.height - 12);
      }
      ctx.fillStyle = "#f8fafc";
      ctx.font = "700 28px system-ui, -apple-system, Segoe UI, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(String(text), cvs.width / 2, cvs.height / 2 + 1);
      const tex = new THREE.CanvasTexture(cvs);
      if (THREE.SRGBColorSpace !== undefined) tex.colorSpace = THREE.SRGBColorSpace;
      const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: true, depthWrite: false });
      const sp = new THREE.Sprite(mat);
      sp.scale.set(0.76, 0.17, 1);
      sp.renderOrder = 8;
      sp.userData = { skipRaycast: true, hideForCapture: true };
      return sp;
    }

    // ====================================================================
    // РЕЖИМ 1: ОБЪЁМНАЯ 3D-СЦЕНА ИЗ СГЕНЕРИРОВАННЫХ ДИЗАЙН-РЕНДЕРОВ
    // ====================================================================
    _getCachedTexture(url, repeatX = 1, repeatY = 1) {
      if (!url) return null;
      const key = `${url}::${repeatX.toFixed(2)}::${repeatY.toFixed(2)}`;
      if (this._texCache.has(key)) return this._texCache.get(key);
      const tex = new THREE.TextureLoader().load(url);
      tex.colorSpace = THREE.SRGBColorSpace || tex.colorSpace;
      tex.wrapS = THREE.RepeatWrapping;
      tex.wrapT = THREE.RepeatWrapping;
      tex.repeat.set(Math.max(1, repeatX), Math.max(1, repeatY));
      this._texCache.set(key, tex);
      return tex;
    }

    setTextureMode(modeName) {
      this.textureMode = modeName === "technical" ? "technical" : "design";
      this.pbrMaterialsEnabled = this.textureMode === "design";
      if (this.layout3d) {
        this.layout3d.texture_mode = this.textureMode;
      }
      document.querySelectorAll("#tex-mode-bar .seg-btn").forEach((b) => {
        b.classList.toggle("active", b.getAttribute("data-tex-mode") === this.textureMode);
      });
      if ($("btn-pbr-mode")) {
        $("btn-pbr-mode").classList.toggle("btn-primary", this.pbrMaterialsEnabled);
      }
      if (this.activeEngineMode === "constructor") {
        this.updateRoomShellGeometry();
        this.syncFurnitureMeshes();
      } else if (this.activeEngineMode === "volumetric" && this.payload) {
        this.buildSolid3DRoomScene(true);
      }
    }

    setSceneBrightness(val) {
      const mult = Math.max(0.25, Math.min(2.2, Number(val) || 1.0));
      this.sceneBrightness = mult;
      if ($("scene-brightness-val")) $("scene-brightness-val").textContent = `${mult.toFixed(2).replace(/0$/, "")}x`;
      if (this.renderer) {
        this.renderer.toneMappingExposure = 0.96 * mult;
      }
      for (const entry of this._dynamicRoomLights || []) {
        if (entry?.light) {
          const item = (this.layout3d?.items || []).find((it) => it.id === entry.itemId);
          const itemOn = item ? item.light_enabled !== false : true;
          const itemInt = item ? Number(item.light_intensity ?? 1.15) : entry.baseIntensity;
          entry.light.intensity = itemOn ? itemInt * mult : 0;
        }
      }
    }

    setPbrMaterials(enabled) {
      this.setTextureMode(enabled ? "design" : "technical");
    }

    _buildVolumetricMesh(imageUrl, depthBytes, vv, depthMult, opts = {}) {
      const cols = vv.cols || 128;
      const rows = vv.rows || 96;
      const fovY = ((vv.fov_deg || 60) * Math.PI) / 180;
      const tanHalfY = Math.tan(fovY * 0.5);
      const tanHalfX = tanHalfY * (vv.aspect || 1.4);
      const zNear = vv.z_near || 0.65;
      const zFar = (vv.z_far || 4.8) * depthMult;
      const cutThresh = opts.cutThresh != null ? opts.cutThresh : (vv.cut_threshold || 0.65);
      const disableCuts = Boolean(opts.disableCuts);
      const depthOffset = Number(opts.depthOffsetMeters || 0);
      const fgMaskBytes = opts.fgMaskBytes || null;

      const positions = new Float32Array(cols * rows * 3);
      const uvs = new Float32Array(cols * rows * 2);
      const zArr = new Float32Array(cols * rows);

      for (let r = 0; r < rows; r += 1) {
        const vNorm = r / (rows - 1);
        for (let c = 0; c < cols; c += 1) {
          const uNorm = c / (cols - 1);
          const idx = r * cols + c;
          const dNorm = depthBytes[idx] / 255.0;
          const zCam = Math.max(0.28, zNear + (zFar - zNear) * Math.pow(1.0 - dNorm, 1.35) - depthOffset);
          zArr[idx] = zCam;

          positions[idx * 3] = (uNorm - 0.5) * 2.0 * tanHalfX * zCam;
          positions[idx * 3 + 1] = (0.5 - vNorm) * 2.0 * tanHalfY * zCam;
          positions[idx * 3 + 2] = -zCam;
          uvs[idx * 2] = uNorm;
          uvs[idx * 2 + 1] = 1.0 - vNorm;
        }
      }

      const indices = [];
      for (let r = 0; r < rows - 1; r += 1) {
        for (let c = 0; c < cols - 1; c += 1) {
          const a = r * cols + c;
          const b = a + 1;
          const dIdx = (r + 1) * cols + c;
          const eIdx = dIdx + 1;

          if (fgMaskBytes) {
            const maxAlpha = Math.max(fgMaskBytes[a], fgMaskBytes[b], fgMaskBytes[dIdx], fgMaskBytes[eIdx]);
            if (maxAlpha < 18) continue;
          }

          const za = zArr[a];
          const zb = zArr[b];
          const zd = zArr[dIdx];
          const ze = zArr[eIdx];

          const min1 = Math.min(za, zb, zd);
          if (disableCuts || (Math.max(za, zb, zd) - min1) / Math.max(0.1, min1) <= cutThresh) {
            indices.push(a, dIdx, b);
          }
          const min2 = Math.min(zb, zd, ze);
          if (disableCuts || (Math.max(zb, zd, ze) - min2) / Math.max(0.1, min2) <= cutThresh) {
            indices.push(b, dIdx, eIdx);
          }
        }
      }

      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      geo.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
      geo.setIndex(indices);
      geo.computeVertexNormals();

      const tex = new THREE.TextureLoader().load(imageUrl);
      tex.colorSpace = THREE.SRGBColorSpace || tex.colorSpace;
      const matOpts = { map: tex, side: THREE.DoubleSide };
      if (opts.alphaMap) {
        matOpts.alphaMap = opts.alphaMap;
        matOpts.transparent = true;
        matOpts.alphaTest = 0.02;
        matOpts.depthWrite = true;
      } else if (opts.transparent) {
        matOpts.transparent = true;
        matOpts.alphaTest = opts.alphaTest != null ? opts.alphaTest : 0.14;
        matOpts.depthWrite = true;
      }
      const mesh = new THREE.Mesh(geo, new THREE.MeshBasicMaterial(matOpts));
      mesh.rotation.y = -((vv.yaw_deg || 0) * Math.PI) / 180.0;
      mesh.position.set(0, 0, 0);
      mesh.userData = { viewIdx: vv.view_idx, aspect: vv.aspect, isForeground: Boolean(opts.isForeground) };
      return mesh;
    }

    _getFeatherAlphaTexture() {
      if (this._featherAlphaTex) return this._featherAlphaTex;
      const sz = 256;
      const cvs = document.createElement("canvas");
      cvs.width = sz;
      cvs.height = sz;
      const c2 = cvs.getContext("2d");
      const img = c2.createImageData(sz, sz);
      const data = img.data;
      const smooth = (t) => {
        const x = Math.max(0, Math.min(1, t));
        return x * x * (3 - 2 * x);
      };
      for (let y = 0; y < sz; y += 1) {
        const vn = y / (sz - 1);
        const vy = smooth(Math.min(vn / 0.055, (1 - vn) / 0.055));
        for (let x = 0; x < sz; x += 1) {
          const un = x / (sz - 1);
          const vx = smooth(Math.min(un / 0.055, (1 - un) / 0.055));
          const a = Math.round(vx * vy * 255);
          const p = (y * sz + x) * 4;
          data[p] = a;
          data[p + 1] = a;
          data[p + 2] = a;
          data[p + 3] = 255;
        }
      }
      c2.putImageData(img, 0, 0);
      const tex = new THREE.CanvasTexture(cvs);
      tex.needsUpdate = true;
      this._featherAlphaTex = tex;
      return tex;
    }

    _buildHybridRoomEnclosure(scene, dims, depthMult, zFarMax) {
      const W = Math.max(2.6, Number(dims.width_m || 3.0));
      const L = Math.max(3.2, Number(dims.length_m || 4.0));
      const H = Math.max(2.3, Number(dims.height_m || 2.7));
      const envW = Math.max(W * 1.45, zFarMax * 2.25);
      const envL = Math.max(L * 1.45, zFarMax * 2.25);
      // Размещаем пол и потолок замкнутой коробки за пределами вертикального конуса bgMesh, чтобы они не резали стену/мебель
      const vertSpread = Math.max(1.65, zFarMax * 0.44, H * 0.56);
      const yFloor = -vertSpread;
      const yCeil = vertSpread;
      const envH = yCeil - yFloor;
      const yMid = (yFloor + yCeil) * 0.5;

      const rt = this.payload?.room_textures || {};
      const floorHex = rt.floor_hex || "#bfa482";
      const wallHex = rt.wall_hex || "#ded5c8";
      const ceilHex = rt.ceiling_hex || "#eceae4";

      scene.add(new THREE.AmbientLight(0xffffff, 0.92));
      scene.add(new THREE.HemisphereLight(0xfffbeb, 0x94a3b8, 0.42));

      // 1. Пол комнаты из бесшовной текстуры LaMa (равномерный масштаб под метры)
      const floorTex = rt.floor_tex_url
        ? this._getCachedTexture(rt.floor_tex_url, Math.max(2, envW / 1.45), Math.max(2, envL / 1.45))
        : null;
      const floorMat = new THREE.MeshStandardMaterial({
        color: floorTex ? 0xffffff : floorHex,
        map: floorTex || null,
        roughness: 0.78,
        side: THREE.DoubleSide,
      });
      const floorMesh = new THREE.Mesh(new THREE.PlaneGeometry(envW, envL), floorMat);
      floorMesh.rotation.x = -Math.PI / 2;
      floorMesh.position.set(0, yFloor, 0);
      scene.add(floorMesh);

      // 2. Потолок комнаты
      const ceilTex = rt.ceiling_tex_url
        ? this._getCachedTexture(rt.ceiling_tex_url, 3, 3)
        : null;
      const ceilMat = new THREE.MeshStandardMaterial({
        color: ceilTex ? 0xffffff : ceilHex,
        map: ceilTex || null,
        roughness: 0.92,
        side: THREE.DoubleSide,
      });
      const ceilMesh = new THREE.Mesh(new THREE.PlaneGeometry(envW, envL), ceilMat);
      ceilMesh.rotation.x = Math.PI / 2;
      ceilMesh.position.set(0, yCeil, 0);
      scene.add(ceilMesh);

      // 3. 4 замкнутые стены комнаты (отделка с дизайна, чтобы вообще не было пустоты по кругу)
      const wallTex = rt.wall_tex_url ? this._getCachedTexture(rt.wall_tex_url, 4, 1.2) : null;
      const wallMat = new THREE.MeshStandardMaterial({
        color: wallTex ? 0xffffff : wallHex,
        map: wallTex || null,
        roughness: 0.88,
        side: THREE.BackSide,
      });
      const noFace = new THREE.MeshBasicMaterial({ visible: false });
      const roomWalls = new THREE.Mesh(
        new THREE.BoxGeometry(envW, envH, envL),
        [wallMat, wallMat, noFace, noFace, wallMat, wallMat]
      );
      roomWalls.position.set(0, yMid, 0);
      scene.add(roomWalls);

      // 4. Сшитая 360° круговая панорама поверх стен — только при 2+ реальных ракурсах (без зеркального «калейдоскопа» при 1 кадре)
      const nViews = (this.payload?.volumetric_views || []).length;
      if (this.payload.panorama?.image_url && (nViews >= 2 || this.payload.panorama.method === "opencv_stitcher")) {
        const hasFullPano = nViews >= 3 || this.payload.panorama.method === "opencv_stitcher";
        const cylRadius = Math.min(envW, envL) * 0.48;
        const cylGeo = new THREE.CylinderGeometry(cylRadius, cylRadius, envH * 0.98, 56, 1, true);
        cylGeo.scale(-1, 1, 1);
        const pTex = new THREE.TextureLoader().load(this.payload.panorama.image_url);
        pTex.colorSpace = THREE.SRGBColorSpace || pTex.colorSpace;
        const pMat = new THREE.MeshBasicMaterial({
          map: pTex,
          transparent: true,
          opacity: hasFullPano ? 0.88 : 0.35,
          depthWrite: false,
        });
        const cylMesh = new THREE.Mesh(cylGeo, pMat);
        cylMesh.position.set(0, yMid, 0);
        scene.add(cylMesh);
      }

      // Границы коллизии камеры строго внутри комнаты (не даём вылететь за стены!)
      this.volBounds = {
        minX: -Math.max(0.65, envW * 0.34),
        maxX: Math.max(0.65, envW * 0.34),
        minY: yFloor + 0.55,
        maxY: yCeil - 0.35,
        minZ: -Math.max(0.65, envL * 0.34),
        maxZ: Math.max(0.65, envL * 0.34),
      };
    }

    buildVolumetricScene() {
      const volViews = this.payload?.volumetric_views || [];
      if (!volViews.length) {
        this.dispose();
        $("scene3d-canvas-host").innerHTML =
          `<div style="padding:26px; color:var(--text-muted);">Нет сгенерированных рендеров для объёмной 3D-сцены.</div>`;
        return;
      }

      const solidEnabled = this.payload?.solid_3d?.enabled !== false;
      if (solidEnabled) {
        this.buildSolid3DRoomScene();
        return;
      }

      const ctx = this.createRendererHost();
      if (!ctx) return;
      this.activeEngineMode = "volumetric";
      const { scene, camera } = ctx;

      const dims = this.payload.room_dims || { width_m: 3.0, length_m: 4.0, height_m: 2.7 };
      const depthMult = parseFloat($("vol-depth-scale")?.value || "1.15") || 1.15;
      const roomDiag = Math.max(4.0, Math.hypot(dims.width_m, dims.length_m));
      const zFarMax = Math.max(...volViews.map((v) => (v.z_far || roomDiag * 1.15) * depthMult));
      const rt = this.payload?.room_textures || {};
      scene.background = new THREE.Color(rt.wall_hex || "#1e2430");

      this._buildHybridRoomEnclosure(scene, dims, depthMult, zFarMax);

      this.volumetricMeshes = [];
      let initialYaw = 0;
      const featherTex = this._getFeatherAlphaTexture();

      for (const vv of volViews) {
        if (vv.has_layers && vv.bg_image_url && vv.fg_image_url && vv.bg_depth_b64) {
          const bgMesh = this._buildVolumetricMesh(
            vv.bg_image_url,
            decodeUint8B64(vv.bg_depth_b64),
            vv,
            depthMult,
            { disableCuts: true, alphaMap: featherTex, isForeground: false }
          );
          scene.add(bgMesh);
          this.volumetricMeshes.push(bgMesh);

          const fgMaskBytes = vv.fg_mask_b64 ? decodeUint8B64(vv.fg_mask_b64) : null;
          const fgMesh = this._buildVolumetricMesh(
            vv.fg_image_url,
            decodeUint8B64(vv.depth_b64),
            vv,
            depthMult,
            {
              cutThresh: 1.65,
              transparent: true,
              alphaTest: 0.14,
              depthOffsetMeters: 0.025,
              fgMaskBytes,
              isForeground: true,
            }
          );
          scene.add(fgMesh);
          this.volumetricMeshes.push(fgMesh);
        } else {
          const singleMesh = this._buildVolumetricMesh(
            vv.image_url,
            decodeUint8B64(vv.depth_b64),
            vv,
            depthMult,
            { cutThresh: vv.cut_threshold || 0.65, alphaMap: featherTex, isForeground: false }
          );
          scene.add(singleMesh);
          this.volumetricMeshes.push(singleMesh);
        }

        if (vv.view_idx === this.activeViewIdx) {
          initialYaw = (vv.yaw_deg || 0) * (Math.PI / 180.0);
        }
      }

      const singleView = volViews.length === 1;
      const targetFov = singleView ? Math.max(46, Math.min(60, (volViews[0].fov_deg || 58) - 6)) : 60;
      this.camPos.set(0, 0.0, singleView ? 0.04 : 0.12);
      this.yaw = initialYaw;
      this.pitch = -0.02;
      this.volFov = targetFov;
      camera.fov = this.volFov;
      camera.updateProjectionMatrix();
      $("vol-picked-bar")?.classList.add("hidden");
      this.syncVolRectOverlayVisibility(false);
    }

    _setTexSrgb(tex) {
      if (!tex) return tex;
      if ("colorSpace" in tex && THREE.SRGBColorSpace) {
        tex.colorSpace = THREE.SRGBColorSpace;
      } else if ("sRGBEncoding" in THREE) {
        tex.encoding = THREE.sRGBEncoding;
      }
      tex.needsUpdate = true;
      return tex;
    }

    _getProceduralBumpTex(kind = "plaster") {
      if (this._bumpCache.has(kind)) return this._bumpCache.get(kind);
      const cvs = document.createElement("canvas");
      cvs.width = 128;
      cvs.height = 128;
      const ctx = cvs.getContext("2d");
      ctx.fillStyle = "#808080";
      ctx.fillRect(0, 0, 128, 128);
      if (kind === "wood") {
        for (let y = 0; y < 128; y += 2) {
          const v = 114 + Math.round(Math.sin(y * 0.45) * 14 + ((y * 19) % 13));
          ctx.fillStyle = `rgb(${v},${v},${v})`;
          ctx.fillRect(0, y, 128, 2);
        }
        ctx.fillStyle = "rgba(65,65,65,0.42)";
        ctx.fillRect(0, 62, 128, 2);
        ctx.fillRect(62, 0, 2, 128);
      } else if (kind === "fabric") {
        for (let y = 0; y < 128; y += 4) {
          ctx.fillStyle = y % 8 === 0 ? "rgba(255,255,255,0.12)" : "rgba(0,0,0,0.12)";
          ctx.fillRect(0, y, 128, 2);
          ctx.fillRect(y, 0, 2, 128);
        }
      } else {
        for (let i = 0; i < 650; i += 1) {
          const x = (i * 73) % 128;
          const y = (i * 137) % 128;
          const v = 116 + (i % 24);
          ctx.fillStyle = `rgb(${v},${v},${v})`;
          ctx.fillRect(x, y, 2, 2);
        }
      }
      const tex = new THREE.CanvasTexture(cvs);
      tex.wrapS = THREE.RepeatWrapping;
      tex.wrapT = THREE.RepeatWrapping;
      tex.repeat.set(kind === "fabric" ? 5 : 2, kind === "fabric" ? 5 : 2);
      this._bumpCache.set(kind, tex);
      return tex;
    }

    _softTintHex(tintHex, maxLum = 0.84, fallbackHex = "#d8d1c7") {
      const c = new THREE.Color(tintHex || fallbackHex);
      const lum = 0.299 * c.r + 0.587 * c.g + 0.114 * c.b;
      if (lum > maxLum && lum > 1e-4) {
        const s = maxLum / lum;
        c.multiplyScalar(s);
      }
      return `#${c.getHexString()}`;
    }

    _getStyledAlbedoTex(matCategory = "fabric", tintHex = "#e2ddd5") {
      this._styledAlbedoCache = this._styledAlbedoCache || new Map();
      const safeHex = this._softTintHex(tintHex, matCategory === "plaster" ? 0.87 : 0.82);
      const key = `${matCategory}::${safeHex}`;
      if (this._styledAlbedoCache.has(key)) return this._styledAlbedoCache.get(key);
      const cvs = document.createElement("canvas");
      cvs.width = 256;
      cvs.height = 256;
      const ctx = cvs.getContext("2d");
      const baseCol = new THREE.Color(safeHex);
      const r0 = Math.round(baseCol.r * 255);
      const g0 = Math.round(baseCol.g * 255);
      const b0 = Math.round(baseCol.b * 255);
      ctx.fillStyle = `rgb(${r0},${g0},${b0})`;
      ctx.fillRect(0, 0, 256, 256);

      if (matCategory === "wood") {
        // Контрастная скандинавская / дубовая фактура волокон и мягкие дощатые стыки
        for (let y = 0; y < 256; y += 2) {
          const wave = Math.sin(y * 0.21) * 14 + Math.cos(y * 0.07) * 7;
          const d = Math.round(wave + ((y * 17) % 15) - 7);
          ctx.fillStyle = `rgb(${Math.max(0, Math.min(255, r0 + d))},${Math.max(0, Math.min(255, g0 + d - 1))},${Math.max(0, Math.min(255, b0 + d - 4))})`;
          ctx.fillRect(0, y, 256, 2);
        }
        ctx.fillStyle = "rgba(42,30,18,0.20)";
        ctx.fillRect(0, 127, 256, 2);
      } else if (matCategory === "throw") {
        // Фактурный вязаный плед с крупным рубчиком
        for (let y = 0; y < 256; y += 6) {
          const stripe = (y % 12 === 0) ? 14 : -12;
          ctx.fillStyle = `rgb(${Math.max(0, Math.min(255, r0 + stripe))},${Math.max(0, Math.min(255, g0 + stripe))},${Math.max(0, Math.min(255, b0 + stripe))})`;
          ctx.fillRect(0, y, 256, 3);
        }
        for (let x = 0; x < 256; x += 6) {
          ctx.fillStyle = "rgba(255,255,255,0.08)";
          ctx.fillRect(x, 0, 2, 256);
        }
      } else if (matCategory === "fabric") {
        // Чёткое переплетение нитей букле / льна / рогожки (видно на диванах, кровати и пуфах)
        for (let y = 0; y < 256; y += 4) {
          for (let x = 0; x < 256; x += 4) {
            const delta = ((x + y) % 8 === 0) ? 16 : -14;
            ctx.fillStyle = `rgb(${Math.max(0, Math.min(255, r0 + delta))},${Math.max(0, Math.min(255, g0 + delta))},${Math.max(0, Math.min(255, b0 + delta))})`;
            ctx.fillRect(x, y, 3, 3);
          }
        }
      } else {
        // Матовая фактурная декоративная штукатурка
        for (let i = 0; i < 1600; i += 1) {
          const x = (i * 73) % 256;
          const y = (i * 137) % 256;
          const d = (i % 19) - 9;
          ctx.fillStyle = `rgb(${Math.max(0, Math.min(255, r0 + d))},${Math.max(0, Math.min(255, g0 + d))},${Math.max(0, Math.min(255, b0 + d))})`;
          ctx.fillRect(x, y, 3, 3);
        }
      }
      const tex = this._setTexSrgb(new THREE.CanvasTexture(cvs));
      tex.wrapS = THREE.RepeatWrapping;
      tex.wrapT = THREE.RepeatWrapping;
      tex.repeat.set(matCategory === "fabric" || matCategory === "throw" ? 3.5 : 2.2, matCategory === "fabric" || matCategory === "throw" ? 3.5 : 2.2);
      this._styledAlbedoCache.set(key, tex);
      return tex;
    }

    _getSubtleMatteTex(hexColor, isSoft = true) {
      if (!this._subtleMatteCache) this._subtleMatteCache = new Map();
      const baseHex = String(hexColor || "#c8c0b4");
      const key = `${isSoft ? "s" : "w"}::${baseHex.toLowerCase()}`;
      if (this._subtleMatteCache.has(key)) return this._subtleMatteCache.get(key);
      const col = new THREE.Color(baseHex);
      const r0 = Math.round(col.r * 255);
      const g0 = Math.round(col.g * 255);
      const b0 = Math.round(col.b * 255);
      const cvs = document.createElement("canvas");
      cvs.width = 128;
      cvs.height = 128;
      const ctx = cvs.getContext("2d");
      ctx.fillStyle = `rgb(${r0},${g0},${b0})`;
      ctx.fillRect(0, 0, 128, 128);
      if (isSoft) {
        // Мягкая органическая микрофактура ткани без периодической «клеточки»
        let seed = 1337;
        const rnd = () => {
          seed = (seed * 16807) % 2147483647;
          return (seed - 1) / 2147483646;
        };
        const imgD = ctx.getImageData(0, 0, 128, 128);
        const d = imgD.data;
        for (let i = 0; i < d.length; i += 4) {
          const jitter = (rnd() - 0.5) * 6;
          d[i] = Math.max(0, Math.min(255, r0 + jitter));
          d[i + 1] = Math.max(0, Math.min(255, g0 + jitter));
          d[i + 2] = Math.max(0, Math.min(255, b0 + jitter));
        }
        ctx.putImageData(imgD, 0, 0);
      } else {
        for (let i = 0; i < 48; i += 1) {
          const y = (i * 11) % 128;
          const dark = (i % 3 === 0);
          ctx.fillStyle = dark ? "rgba(40,26,14,0.035)" : "rgba(255,245,230,0.03)";
          ctx.fillRect(0, y, 128, 2);
        }
      }
      const tex = new THREE.CanvasTexture(cvs);
      tex.wrapS = THREE.RepeatWrapping;
      tex.wrapT = THREE.RepeatWrapping;
      tex.encoding = THREE.LinearEncoding;
      this._subtleMatteCache.set(key, tex);
      return tex;
    }

    _getContactShadowTex() {
      if (this._contactShadowTex) return this._contactShadowTex;
      const cvs = document.createElement("canvas");
      cvs.width = 128;
      cvs.height = 128;
      const ctx = cvs.getContext("2d");
      const grd = ctx.createRadialGradient(64, 64, 10, 64, 64, 62);
      grd.addColorStop(0.0, "rgba(10,12,18,0.44)");
      grd.addColorStop(0.55, "rgba(10,12,18,0.18)");
      grd.addColorStop(1.0, "rgba(10,12,18,0.0)");
      ctx.fillStyle = grd;
      ctx.fillRect(0, 0, 128, 128);
      const tex = new THREE.CanvasTexture(cvs);
      this._contactShadowTex = tex;
      return tex;
    }

    _getInteriorStudioEnvMap(renderer) {
      if (this._studioEnvRT) return this._studioEnvRT.texture;
      if (!renderer || !THREE.PMREMGenerator) return null;
      try {
        const pmrem = new THREE.PMREMGenerator(renderer);
        const envScene = new THREE.Scene();
        envScene.background = new THREE.Color("#b7aea0");
        const ceil = new THREE.Mesh(
          new THREE.PlaneGeometry(10, 10),
          new THREE.MeshBasicMaterial({ color: 0xfff8eb, side: THREE.DoubleSide })
        );
        ceil.position.y = 4;
        ceil.rotation.x = Math.PI / 2;
        envScene.add(ceil);
        const winPanel = new THREE.Mesh(
          new THREE.PlaneGeometry(6, 4),
          new THREE.MeshBasicMaterial({ color: 0xe6f2ff, side: THREE.DoubleSide })
        );
        winPanel.position.set(0, 1.5, -4);
        envScene.add(winPanel);
        const flr = new THREE.Mesh(
          new THREE.PlaneGeometry(10, 10),
          new THREE.MeshBasicMaterial({ color: 0x876a4b, side: THREE.DoubleSide })
        );
        flr.position.y = -3;
        flr.rotation.x = Math.PI / 2;
        envScene.add(flr);
        this._studioEnvRT = pmrem.fromScene(envScene, 0.04);
        ceil.geometry.dispose(); ceil.material.dispose();
        winPanel.geometry.dispose(); winPanel.material.dispose();
        flr.geometry.dispose(); flr.material.dispose();
        pmrem.dispose();
        return this._studioEnvRT.texture;
      } catch (_) {
        return null;
      }
    }

    _addArchitecturalPlinthAndWindow(scene, roomPlanes, W, L, H, winWall, panoramicWin, extTex, floorHex, showWindow = Boolean(extTex)) {
      // 1. Аккуратный сканди-плинтус (сатин белый) и потолочный карниз по периметру
      const trimMat = new THREE.MeshStandardMaterial({ color: 0xf4f2ee, roughness: 0.52, metalness: 0.02 });
      const pH = 0.072;
      const pD = 0.016;
      const plinthSpecs = [
        [W, pH, pD, W / 2, pH / 2, pD / 2],
        [W, pH, pD, W / 2, pH / 2, L - pD / 2],
        [pD, pH, L, pD / 2, pH / 2, L / 2],
        [pD, pH, L, W - pD / 2, pH / 2, L / 2],
      ];
      for (const [bw, bh, bd, px, py, pz] of plinthSpecs) {
        const pm = new THREE.Mesh(new THREE.BoxGeometry(bw, bh, bd), trimMat);
        pm.position.set(px, py, pz);
        pm.receiveShadow = true;
        pm.userData = { skipRaycast: true };
        scene.add(pm);
      }
      // Потолочный карниз (деликатная теневая кромка сверху)
      const cH = 0.042;
      const cD = 0.032;
      const corniceSpecs = [
        [W, cH, cD, W / 2, H - cH / 2, cD / 2],
        [W, cH, cD, W / 2, H - cH / 2, L - cD / 2],
        [cD, cH, L, cD / 2, H - cH / 2, L / 2],
        [cD, cH, L, W - cD / 2, H - cH / 2, L / 2],
      ];
      for (const [bw, bh, bd, px, py, pz] of corniceSpecs) {
        const cm = new THREE.Mesh(new THREE.BoxGeometry(bw, bh, bd), trimMat);
        cm.position.set(px, py, pz);
        cm.receiveShadow = true;
        cm.userData = { skipRaycast: true };
        scene.add(cm);
      }

      if (!showWindow) {
        return;
      }

      // 2. Архитектурное окно с объёмной рамой, импостом, подоконником и мягким дневным светом
      const winGroup = new THREE.Group();
      const winH = panoramicWin ? H * 0.72 : H * 0.48;
      const winY = panoramicWin ? 0.25 + winH * 0.5 : 0.90 + winH * 0.5;
      const onSide = winWall.includes("запад") || winWall.includes("слев") || winWall.includes("вост") || winWall.includes("прав");
      const winW = (onSide ? L : W) * 0.60;

      let paneTex = extTex || null;
      if (!paneTex) {
        const sc = document.createElement("canvas");
        sc.width = 128;
        sc.height = 128;
        const sctx = sc.getContext("2d");
        const sg = sctx.createLinearGradient(0, 0, 0, 128);
        sg.addColorStop(0.0, "#dbeafe");
        sg.addColorStop(0.55, "#f8fbff");
        sg.addColorStop(1.0, "#eef7f0");
        sctx.fillStyle = sg;
        sctx.fillRect(0, 0, 128, 128);
        paneTex = new THREE.CanvasTexture(sc);
      }
      const paneMat = new THREE.MeshBasicMaterial({
        map: paneTex,
        color: 0xffffff,
      });
      const paneMesh = new THREE.Mesh(new THREE.PlaneGeometry(winW, winH), paneMat);
      paneMesh.position.z = 0.008;
      paneMesh.userData = { skipDepthShadow: true, isWindow: true, roomSurface: "window_pane" };
      winGroup.add(paneMesh);
      roomPlanes.push(paneMesh);

      const frameMat = new THREE.MeshStandardMaterial({ color: 0xf6f5f2, roughness: 0.38, metalness: 0.04 });
      const fThick = 0.052;
      const fDepth = 0.045;
      const topBar = new THREE.Mesh(new THREE.BoxGeometry(winW + fThick * 2, fThick, fDepth), frameMat);
      topBar.position.set(0, winH * 0.5 + fThick * 0.5, 0.022);
      const botBar = new THREE.Mesh(new THREE.BoxGeometry(winW + fThick * 2.4, fThick * 1.15, fDepth * 1.9), frameMat);
      botBar.position.set(0, -winH * 0.5 - fThick * 0.5, 0.036);
      const leftBar = new THREE.Mesh(new THREE.BoxGeometry(fThick, winH, fDepth), frameMat);
      leftBar.position.set(-winW * 0.5 - fThick * 0.5, 0, 0.022);
      const rightBar = new THREE.Mesh(new THREE.BoxGeometry(fThick, winH, fDepth), frameMat);
      rightBar.position.set(winW * 0.5 + fThick * 0.5, 0, 0.022);
      const midBar = new THREE.Mesh(new THREE.BoxGeometry(fThick * 0.65, winH, fDepth * 0.78), frameMat);
      midBar.position.set(0, 0, 0.020);
      const bars = [topBar, botBar, leftBar, rightBar, midBar];
      if (panoramicWin) {
        const transom = new THREE.Mesh(new THREE.BoxGeometry(winW, fThick * 0.55, fDepth * 0.65), frameMat);
        transom.position.set(0, winH * 0.16, 0.018);
        bars.push(transom);
      }
      for (const bar of bars) {
        bar.castShadow = true;
        bar.receiveShadow = true;
        bar.userData = { skipRaycast: true };
        winGroup.add(bar);
      }

      // Мягкий дневной заливной свет из окна внутрь комнаты
      const winDayLight = new THREE.PointLight(0xf2f7ff, 0.42 * this.sceneBrightness, Math.max(6.5, Math.max(W, L) * 1.7), 1.4);
      winDayLight.position.set(0, 0.15, 0.38);
      winDayLight.userData = { skipRaycast: true };
      winGroup.add(winDayLight);

      if (winWall.includes("юг") || winWall.includes("сниз")) {
        winGroup.position.set(W / 2, winY, L - 0.014);
        winGroup.rotation.y = Math.PI;
      } else if (winWall.includes("запад") || winWall.includes("слев")) {
        winGroup.position.set(0.014, winY, L / 2);
        winGroup.rotation.y = Math.PI / 2;
      } else if (winWall.includes("вост") || winWall.includes("прав")) {
        winGroup.position.set(W - 0.014, winY, L / 2);
        winGroup.rotation.y = -Math.PI / 2;
      } else {
        winGroup.position.set(W / 2, winY, 0.014);
      }
      scene.add(winGroup);
    }

    _sampleCleanPbrItemAppearance(grp, fallbackHex, itemKind, projTexs, projCams, allEntries) {
      const out = { hex: fallbackHex, patchTex: null };
      if (!projCams?.length || !projTexs?.length) return out;
      const skipPatchTex = new Set(["plant", "lamp", "arc_lamp", "chandelier"]).has(itemKind);
      try {
        const b3 = new THREE.Box3().setFromObject(grp);
        const center = new THREE.Vector3();
        b3.getCenter(center);
        const bSize = new THREE.Vector3();
        b3.getSize(bSize);

        let bestCand = null;
        let bestScore = -1e9;
        const obstacles = (allEntries || []).filter((e) => e !== grp);

        for (let k = 0; k < projCams.length; k += 1) {
          const img = projTexs[k]?.image;
          const pc = projCams[k];
          if (!img || !pc) continue;
          const ndc = center.clone().project(pc.cam);
          const u = ndc.x * 0.5 + 0.5;
          const v = 1.0 - (ndc.y * 0.5 + 0.5);
          if (ndc.z < -1 || ndc.z > 1 || u <= 0.06 || u >= 0.94 || v <= 0.06 || v >= 0.94) continue;

          // Проверяем, не перекрыт ли этот ракурс другим предметом перед камерой
          const dir = center.clone().sub(pc.cam.position);
          const distToObj = dir.length();
          let occluded = false;
          if (obstacles.length && distToObj > 0.25) {
            this.raycaster.set(pc.cam.position, dir.normalize());
            const hits = this.raycaster.intersectObjects(obstacles, true);
            if (hits.length && hits[0].distance < distToObj - Math.max(bSize.x, bSize.z) * 0.45) {
              occluded = true;
            }
          }
          const edgeDist = Math.min(u, 1 - u, v, 1 - v);
          const score = (occluded ? -100 : 0) + edgeDist * 10 - distToObj * 0.35 + (k === 0 ? 1.5 : 0);
          if (score > bestScore) {
            bestScore = score;
            bestCand = { img, u, v, occluded };
          }
        }

        if (!bestCand || bestCand.occluded) return out;
        const { img, u, v } = bestCand;
        const cvs = document.createElement("canvas");
        cvs.width = 96;
        cvs.height = 96;
        const c2 = cvs.getContext("2d");
        c2.drawImage(img, 0, 0, 96, 96);
        const cx = Math.max(2, Math.min(93, Math.floor(u * 95)));
        const cy = Math.max(2, Math.min(93, Math.floor(v * 95)));
        const block = c2.getImageData(Math.max(0, cx - 4), Math.max(0, cy - 4), Math.min(9, 96 - Math.max(0, cx - 4)), Math.min(9, 96 - Math.max(0, cy - 4))).data;
        const rs = [], gs = [], bs = [];
        const allRs = [], allGs = [], allBs = [];
        for (let i = 0; i < block.length; i += 4) {
          const r = block[i], g = block[i + 1], b = block[i + 2];
          allRs.push(r); allGs.push(g); allBs.push(b);
          const luma = 0.299 * r + 0.587 * g + 0.114 * b;
          if (luma >= 22 && luma <= 242) {
            rs.push(r); gs.push(g); bs.push(b);
          }
        }
        const pickR = rs.length >= 6 ? rs : allRs;
        const pickG = gs.length >= 6 ? gs : allGs;
        const pickB = bs.length >= 6 ? bs : allBs;
        if (pickR.length >= 3) {
          pickR.sort((a, b) => a - b); pickG.sort((a, b) => a - b); pickB.sort((a, b) => a - b);
          const mid = Math.floor(pickR.length * 0.5);
          out.hex = "#" + [pickR[mid], pickG[mid], pickB[mid]].map((x) => x.toString(16).padStart(2, "0")).join("");
        }
        // Не вырезаем 64px-лоскут с ручками/стыками для тайлинга («зебра») — для скрытых граней берётся чистый медианный цвет
        out.patchTex = null;
      } catch (_) {}
      return out;
    }

    _addGroundContactShadow(scene, grp, item) {
      const kind = String(item?.kind || "");
      if (kind === "door" || kind === "chandelier" || kind === "rug") return;
      const fw = Math.max(0.32, Number(item?.w_m || 0.7));
      const fd = Math.max(0.32, Number(item?.d_m || 0.7));
      const sPlane = new THREE.Mesh(
        new THREE.PlaneGeometry(fw * 1.24, fd * 1.24),
        new THREE.MeshBasicMaterial({
          map: this._getContactShadowTex(),
          transparent: true,
          opacity: 0.78,
          depthWrite: false,
        })
      );
      sPlane.rotation.x = -Math.PI / 2;
      sPlane.rotation.z = -((Number(item?.rot_deg || 0)) * Math.PI) / 180.0;
      sPlane.position.set(grp.position.x, 0.002, grp.position.z);
      sPlane.userData = { skipRaycast: true, hideForCapture: true };
      scene.add(sPlane);
    }

    _ensureBoxUvs(mesh) {
      const geo = mesh?.geometry;
      if (!geo || geo.attributes?.uv || !geo.attributes?.position) return;
      const cloned = geo.clone();
      if (!cloned.attributes?.normal) cloned.computeVertexNormals();
      const pos = cloned.attributes.position;
      const norm = cloned.attributes.normal;
      const sc = new THREE.Vector3(1, 1, 1);
      try {
        mesh.getWorldScale(sc);
      } catch (_) {}
      const uvs = new Float32Array(pos.count * 2);
      for (let i = 0; i < pos.count; i += 1) {
        const x = pos.getX(i) * sc.x;
        const y = pos.getY(i) * sc.y;
        const z = pos.getZ(i) * sc.z;
        const ax = Math.abs(norm.getX(i));
        const ay = Math.abs(norm.getY(i));
        const az = Math.abs(norm.getZ(i));
        if (ay >= ax && ay >= az) {
          uvs[i * 2] = x * 1.35;
          uvs[i * 2 + 1] = z * 1.35;
        } else if (ax >= ay && ax >= az) {
          uvs[i * 2] = z * 1.35;
          uvs[i * 2 + 1] = y * 1.35;
        } else {
          uvs[i * 2] = x * 1.35;
          uvs[i * 2 + 1] = y * 1.35;
        }
      }
      cloned.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
      mesh.geometry = cloned;
    }

    _buildDenseVggtViewMesh(vv, colorTex, viewOrder, featherTex) {
      const cols = Math.max(16, Number(vv.vggt_mesh_cols || 128));
      const rows = Math.max(16, Number(vv.vggt_mesh_rows || 96));
      const b = Array.isArray(vv.vggt_bounds) && vv.vggt_bounds.length === 6 ? vv.vggt_bounds : [-0.45, -0.25, -0.45, 3.6, 3.0, 4.9];
      const qPts = decodeUint16B64(vv.vggt_points_b64);
      const confArr = vv.vggt_conf_b64 ? decodeUint8B64(vv.vggt_conf_b64) : null;
      const bx0 = Number(b[0]), by0 = Number(b[1]), bz0 = Number(b[2]);
      const sx = Math.max(1e-4, Number(b[3]) - bx0) / 65535.0;
      const sy = Math.max(1e-4, Number(b[4]) - by0) / 65535.0;
      const sz = Math.max(1e-4, Number(b[5]) - bz0) / 65535.0;

      const total = cols * rows;
      const positions = new Float32Array(total * 3);
      const uvs = new Float32Array(total * 2);
      for (let r = 0; r < rows; r += 1) {
        const vNorm = r / Math.max(1, rows - 1);
        for (let c = 0; c < cols; c += 1) {
          const uNorm = c / Math.max(1, cols - 1);
          const idx = r * cols + c;
          positions[idx * 3] = bx0 + qPts[idx * 3] * sx;
          positions[idx * 3 + 1] = by0 + qPts[idx * 3 + 1] * sy;
          positions[idx * 3 + 2] = bz0 + qPts[idx * 3 + 2] * sz;
          uvs[idx * 2] = uNorm;
          uvs[idx * 2 + 1] = 1.0 - vNorm;
        }
      }

      const pose = vv.camera_pose || { x_m: 1.5, y_m: 1.45, z_m: 3.4 };
      const camX = Number(pose.x_m || 1.5), camY = Number(pose.y_m || 1.45), camZ = Number(pose.z_m || 3.4);
      const distSqCam = (i) => {
        const dx = positions[i * 3] - camX;
        const dy = positions[i * 3 + 1] - camY;
        const dz = positions[i * 3 + 2] - camZ;
        return Math.sqrt(dx * dx + dy * dy + dz * dz);
      };
      const edgeLen = (i, j) => {
        const dx = positions[i * 3] - positions[j * 3];
        const dy = positions[i * 3 + 1] - positions[j * 3 + 1];
        const dz = positions[i * 3 + 2] - positions[j * 3 + 2];
        return Math.sqrt(dx * dx + dy * dy + dz * dz);
      };
      const triOk = (i1, i2, i3) => {
        if (confArr) {
          const minC = Math.min(confArr[i1], confArr[i2], confArr[i3]);
          if (minC < 14) return false;
        }
        const avgD = Math.max(0.55, (distSqCam(i1) + distSqCam(i2) + distSqCam(i3)) / 3.0);
        const maxE = Math.max(edgeLen(i1, i2), edgeLen(i2, i3), edgeLen(i3, i1));
        return maxE / avgD <= 0.145;
      };

      const indices = [];
      for (let r = 0; r < rows - 1; r += 1) {
        for (let c = 0; c < cols - 1; c += 1) {
          const a = r * cols + c;
          const bIdx = a + 1;
          const dIdx = (r + 1) * cols + c;
          const eIdx = dIdx + 1;
          if (triOk(a, dIdx, bIdx)) indices.push(a, dIdx, bIdx);
          if (triOk(bIdx, dIdx, eIdx)) indices.push(bIdx, dIdx, eIdx);
        }
      }

      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      geo.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
      geo.setIndex(indices);
      geo.computeVertexNormals();

      const mat = new THREE.MeshBasicMaterial({
        map: colorTex || null,
        color: colorTex ? 0xffffff : 0xd6d0c4,
        alphaMap: featherTex || null,
        alphaTest: featherTex ? 0.28 : 0.0,
        polygonOffset: true,
        polygonOffsetFactor: viewOrder * 0.4,
        polygonOffsetUnits: viewOrder * 0.8,
        side: THREE.DoubleSide,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.userData = { viewIdx: Number(vv.view_idx || 0), isVggtSurface: true };
      return mesh;
    }

    async buildSolid3DRoomScene(preserveCamera = false) {
      const volViews = this.payload?.volumetric_views || [];
      const savedPose = preserveCamera ? { pos: this.camPos.clone(), yaw: this.yaw, pitch: this.pitch, fov: this.volFov } : null;
      const ctx = this.createRendererHost();
      if (!ctx) return;
      const buildToken = ++this._volBuildSeq;
      this.activeEngineMode = "volumetric";
      const { renderer, scene, camera } = ctx;

      const dims = this.payload?.room_dims || { width_m: 3.0, length_m: 4.0, height_m: 2.7 };
      const W = Math.max(1.8, Number(dims.width_m || 3.0));
      const L = Math.max(1.8, Number(dims.length_m || 4.0));
      const H = Math.max(2.1, Number(dims.height_m || 2.7));
      const rt = this.payload?.room_textures || {};
      const solidMeta = this.payload?.solid_3d || {};
      const isLayoutRender = Boolean(solidMeta.is_layout_render) && Boolean(this.layout3d?.items?.length);
      const isTechnicalScene = Boolean(solidMeta.is_technical_scene || solidMeta.mode === "technical_scene_3d") && Boolean(this.layout3d?.items?.length);
      const useLayoutScene = isLayoutRender || isTechnicalScene;
      const usePhotoProjOverlay = Boolean($("vol-proj-overlay-toggle")?.checked);
      const winWall = String(this.payload?.spec?.window_wall || this.layout3d?.window_wall || "Сверху (Север)").toLowerCase();
      const panoramicWin = Boolean(this.payload?.spec?.panoramic ?? this.layout3d?.panoramic_window ?? true);

      scene.background = new THREE.Color("#0f172a");
      renderer.shadowMap.enabled = true;
      renderer.shadowMap.type = THREE.PCFSoftShadowMap;
      // Чистый PBR сбалансированный интерьерный свет для обеих веток (и фото, и расстановка)
      renderer.toneMapping = usePhotoProjOverlay ? THREE.NoToneMapping : THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = (usePhotoProjOverlay ? 1.0 : 1.06) * this.sceneBrightness;
      const envTex = this._getInteriorStudioEnvMap(renderer);
      if (envTex) scene.environment = envTex;
      scene.add(new THREE.AmbientLight(0xffffff, usePhotoProjOverlay ? 0.65 : 0.42));
      scene.add(new THREE.HemisphereLight(0xfffaf0, 0x64748b, usePhotoProjOverlay ? 0.72 : 0.62));
      const ceilLight = new THREE.PointLight(0xfff7ea, 0.28, Math.max(8, W + L + 3), 1.4);
      ceilLight.position.set(W * 0.5, H - 0.35, L * 0.5);
      scene.add(ceilLight);
      const keyLight = new THREE.DirectionalLight(0xfff5e4, 0.66);
      const kx = winWall.includes("запад") || winWall.includes("слев") ? 0.45 : (winWall.includes("вост") || winWall.includes("прав") ? W - 0.45 : W * 0.55);
      const kz = winWall.includes("юг") || winWall.includes("сниз") ? L - 0.45 : 0.45;
      keyLight.position.set(kx, H - 0.12, kz);
      keyLight.target.position.set(W * 0.5, 0.35, L * 0.5);
      keyLight.castShadow = true;
      keyLight.shadow.mapSize.set(2048, 2048);
      const sLim = Math.max(W, L) * 0.95;
      keyLight.shadow.camera.left = -sLim;
      keyLight.shadow.camera.right = sLim;
      keyLight.shadow.camera.top = sLim;
      keyLight.shadow.camera.bottom = -sLim;
      keyLight.shadow.camera.near = 0.2;
      keyLight.shadow.camera.far = H + Math.hypot(W, L) + 2.0;
      keyLight.shadow.bias = -0.0012;
      keyLight.shadow.normalBias = 0.028;
      scene.add(keyLight);
      scene.add(keyLight.target);
      const fillLight = new THREE.DirectionalLight(0xe0ecff, 0.36);
      fillLight.position.set(W - kx, H * 0.8, L - kz);
      scene.add(fillLight);

      this.volBounds = {
        minX: 0.08,
        maxX: Math.max(0.45, W - 0.08),
        minY: 0.30,
        maxY: Math.max(1.15, H - 0.15),
        minZ: 0.08,
        maxZ: Math.max(0.45, L - 0.08),
      };

      const loadRawTex = (url) =>
        new Promise((resolve) => {
          if (!url) return resolve(null);
          const sUrl = String(url);
          const effUrl =
            this.apiBaseProvider && !sUrl.startsWith("data:") && !sUrl.startsWith("http")
              ? this.apiBaseProvider(sUrl)
              : sUrl;
          const tl = new THREE.TextureLoader();
          if (tl.setCrossOrigin) tl.setCrossOrigin("anonymous");
          tl.load(
            effUrl,
            (tex) => {
              tex.wrapS = THREE.ClampToEdgeWrapping;
              tex.wrapT = THREE.ClampToEdgeWrapping;
              tex.encoding = THREE.LinearEncoding;
              resolve(tex);
            },
            undefined,
            () => resolve(null)
          );
        });

      const loadTiledTex = (url, rx, ry) =>
        new Promise((resolve) => {
          if (!url) return resolve(null);
          const tl = new THREE.TextureLoader();
          tl.load(
            url,
            (tex) => {
              tex.wrapS = THREE.RepeatWrapping;
              tex.wrapT = THREE.RepeatWrapping;
              tex.repeat.set(rx, ry);
              tex.encoding = THREE.LinearEncoding;
              resolve(tex);
            },
            undefined,
            () => resolve(null)
          );
        });

      const maxTex = Number(renderer?.capabilities?.maxTextures || 16);
      const maxProj = maxTex >= 14 ? 6 : 4;
      let viewCandidates = volViews;
      if (volViews.length > maxProj) {
        const sortedByYaw = [...volViews].sort(
          (a, b) => Number(a.camera_pose?.yaw_deg ?? a.yaw_deg ?? 0) - Number(b.camera_pose?.yaw_deg ?? b.yaw_deg ?? 0)
        );
        viewCandidates = Array.from({ length: maxProj }, (_, k) =>
          sortedByYaw[Math.min(sortedByYaw.length - 1, Math.round((k * (sortedByYaw.length - 1)) / Math.max(1, maxProj - 1)))]
        );
      }
      const [floorTex, wallTex, ceilTex, extTex] = await Promise.all([
        loadTiledTex(rt.floor_tex_url, Math.max(1, W / 1.4), Math.max(1, L / 1.4)),
        loadTiledTex(rt.wall_tex_url, Math.max(1, (W + L) / 2.2), 1),
        loadTiledTex(rt.ceiling_tex_url, Math.max(1, W / 1.6), Math.max(1, L / 1.6)),
        loadRawTex(rt.exterior_tex_url),
      ]);

      const photoGlbList = [];
      if (!useLayoutScene) {
        const photoCatalogKinds = new Set();
        if (!usePhotoProjOverlay) {
          photoCatalogKinds.add("door");
        }
        for (const vv of volViews) {
          for (const obj of vv.solid_objects || []) {
            photoGlbList.push(obj);
            if (obj.catalog_kind && obj.mesh_source !== "triposr") {
              photoCatalogKinds.add(obj.catalog_kind);
            }
          }
        }
        await Promise.all([
          ...Array.from(photoCatalogKinds).map((k) => this.ensureGlbTemplateLoaded(k)),
          ...photoGlbList.map((o) =>
            o.catalog_kind && o.mesh_source !== "triposr" && this.glbTemplates.has(o.catalog_kind)
              ? Promise.resolve(null)
              : this.loadGlbFromUrl(o.glb_data_url)
          ),
        ]);
      }

      const viewsWithGlb = new Set(photoGlbList.map((o) => Number(o.view_idx)));
      const projTexturesWall = await Promise.all(
        viewCandidates.map((vv) =>
          loadRawTex(!isLayoutRender && viewsWithGlb.has(Number(vv.view_idx)) && vv.has_layers && vv.bg_image_url ? vv.bg_image_url : vv.image_url)
        )
      );
      const projTexturesFull = await Promise.all(viewCandidates.map((vv) => loadRawTex(vv.image_url)));

      if (buildToken !== this._volBuildSeq || !this.renderer || this.scene !== scene) return;

      if (useLayoutScene) {
        const kinds = [...new Set((this.layout3d.items || []).map((i) => i.kind).filter(Boolean))];
        await Promise.all(kinds.map((k) => this.ensureGlbTemplateLoaded(k)));
      }

      if (buildToken !== this._volBuildSeq || !this.renderer || this.scene !== scene) return;

      const roomPlanes = [];
      const addWallPlane = (name, w, h, pos, rotY, rotX, baseTex, baseColor, uvRep) => {
        const geo = new THREE.PlaneGeometry(w, h);
        const mat = new THREE.MeshBasicMaterial({ color: baseColor });
        const mesh = new THREE.Mesh(geo, mat);
        mesh.position.copy(pos);
        if (rotY) mesh.rotation.y = rotY;
        if (rotX) mesh.rotation.x = rotX;
        mesh.userData = {
          roomSurface: name,
          baseTex,
          baseColor,
          uvRepeat: uvRep || new THREE.Vector2(1, 1),
        };
        scene.add(mesh);
        roomPlanes.push(mesh);
        return mesh;
      };

      addWallPlane("floor", W, L, new THREE.Vector3(W / 2, 0, L / 2), 0, -Math.PI / 2, floorTex, rt.floor_hex || "#c4a77d", new THREE.Vector2(Math.max(1, W / 1.4), Math.max(1, L / 1.4)));
      addWallPlane("ceiling", W, L, new THREE.Vector3(W / 2, H, L / 2), 0, Math.PI / 2, ceilTex, rt.ceiling_hex || "#e2e8f0", new THREE.Vector2(Math.max(1, W / 1.6), Math.max(1, L / 1.6)));
      addWallPlane("wall_north", W, H, new THREE.Vector3(W / 2, H / 2, 0), 0, 0, wallTex, rt.wall_hex || "#d6d0c4", new THREE.Vector2(Math.max(1, W / 2.2), 1));
      addWallPlane("wall_south", W, H, new THREE.Vector3(W / 2, H / 2, L), Math.PI, 0, wallTex, rt.wall_hex || "#d6d0c4", new THREE.Vector2(Math.max(1, W / 2.2), 1));
      addWallPlane("wall_west", L, H, new THREE.Vector3(0, H / 2, L / 2), Math.PI / 2, 0, wallTex, rt.wall_hex || "#d6d0c4", new THREE.Vector2(Math.max(1, L / 2.2), 1));
      addWallPlane("wall_east", L, H, new THREE.Vector3(W, H / 2, L / 2), -Math.PI / 2, 0, wallTex, rt.wall_hex || "#d6d0c4", new THREE.Vector2(Math.max(1, L / 2.2), 1));

      if (!usePhotoProjOverlay) {
        this._addArchitecturalPlinthAndWindow(
          scene,
          roomPlanes,
          W,
          L,
          H,
          winWall,
          panoramicWin,
          extTex,
          rt.floor_hex || "#b8966e",
          true
        );
      } else if (extTex && !(rt.baked_planes && Object.keys(rt.baked_planes).length >= 4)) {
        const winH = panoramicWin ? H * 0.72 : H * 0.48;
        const winY = panoramicWin ? 0.25 + winH * 0.5 : 0.90 + winH * 0.5;
        const winW = (winWall.includes("запад") || winWall.includes("слев") || winWall.includes("вост") || winWall.includes("прав") ? L : W) * 0.62;
        const winMat = new THREE.MeshBasicMaterial({ map: extTex, transparent: true, opacity: 0.42 });
        const winMesh = new THREE.Mesh(new THREE.PlaneGeometry(winW, winH), winMat);
        if (winWall.includes("юг") || winWall.includes("сниз")) {
          winMesh.position.set(W / 2, winY, L - 0.012);
          winMesh.rotation.y = Math.PI;
        } else if (winWall.includes("запад") || winWall.includes("слев")) {
          winMesh.position.set(0.012, winY, L / 2);
          winMesh.rotation.y = Math.PI / 2;
        } else if (winWall.includes("вост") || winWall.includes("прав")) {
          winMesh.position.set(W - 0.012, winY, L / 2);
          winMesh.rotation.y = -Math.PI / 2;
        } else {
          winMesh.position.set(W / 2, winY, 0.012);
        }
        winMesh.userData = { skipDepthShadow: true, isWindow: true };
        scene.add(winMesh);
      }

      this.furnitureRootGroup = new THREE.Group();
      scene.add(this.furnitureRootGroup);
      this.furnitureGroups = [];
      const layoutFurnitureEntries = [];
      const photoFurnitureGroups = [];
      const vggtDenseMeshes = [];
      // Используем цельную твёрдую 3D-коробку + .glb мебель + проекционный PBR-шейдер (без рваных VGGT-лоскутов и дыр)
      const useDensePatchOverlay = false;
      if (useLayoutScene) {
        for (const item of this.layout3d.items || []) {
          const grp = this.createFurnitureMeshGroup(item);
          const itemZoneObj = item.bbox_norm
            ? {
                view_idx: Number(item.view_idx || 0),
                zone_id: item.zone_id || item.id,
                label: item.label || item.kind,
                bbox_norm: item.bbox_norm,
                category: item.kind,
              }
            : null;
          grp.userData = {
            ...(grp.userData || {}),
            itemId: item.id,
            layoutItem: item,
            ...(itemZoneObj ? { solidObj: itemZoneObj, viewIdx: itemZoneObj.view_idx } : {}),
          };
          grp.traverse((ch) => {
            if (ch.isMesh) {
              ch.userData = {
                ...(ch.userData || {}),
                itemId: item.id,
                layoutItem: item,
                ...(itemZoneObj ? { solidObj: itemZoneObj, viewIdx: itemZoneObj.view_idx } : {}),
                origTex: ch.material?.map || null,
                origColor: ch.material?.color ? ch.material.color.getStyle() : (item.color || "#94a3b8"),
                hasVtxColor: Boolean(ch.geometry?.attributes?.color),
              };
            }
          });
          this.furnitureRootGroup.add(grp);
          layoutFurnitureEntries.push(grp);
          this.furnitureGroups.push(grp);
        }
      } else {
        for (const obj of photoGlbList) {
          const grp = new THREE.Group();
          if (useDensePatchOverlay && obj.mesh_source !== "triposr") {
            const hitBox = new THREE.Mesh(
              new THREE.BoxGeometry(Math.max(0.35, obj.w_m || 0.8), Math.max(0.35, obj.h_m || 0.75), Math.max(0.35, obj.d_m || 0.7)),
              new THREE.MeshBasicMaterial({ colorWrite: false, depthWrite: false })
            );
            hitBox.position.y = Math.max(0.35, obj.h_m || 0.75) * 0.5;
            hitBox.userData = { solidObj: obj, viewIdx: obj.view_idx, isVggtHitbox: true };
            grp.add(hitBox);
          } else {
            const catTpl = obj.catalog_kind && obj.mesh_source !== "triposr" ? this.glbTemplates.get(obj.catalog_kind) : null;
            const tpl = catTpl || this.glbUrlCache.get(obj.glb_data_url);
            if (tpl) {
              const clone = tpl.clone(true);
              const uScale = tpl.userData.unitScale || new THREE.Vector3(1, 1, 1);
              clone.scale.set(
                uScale.x * Math.max(0.24, Number(obj.w_m || 0.8)),
                uScale.y * Math.max(0.22, Number(obj.h_m || 0.75)),
                uScale.z * Math.max(0.24, Number(obj.d_m || 0.7))
              );
              clone.traverse((ch) => {
                if (ch.isMesh) {
                  if (ch.geometry && !ch.geometry.attributes?.normal) {
                    ch.geometry.computeVertexNormals();
                  }
                  const partName = (ch.name || ch.parent?.name || "").toLowerCase();
                  const isAccent = partName.startsWith("accent_");
                  const useVc = Boolean(ch.geometry?.attributes?.color) && (obj.mesh_source === "triposr" || isAccent);
                  ch.userData = {
                    ...(ch.userData || {}),
                    solidObj: obj,
                    viewIdx: obj.view_idx,
                    origTex: ch.material?.map || null,
                    origColor: ch.material?.color ? ch.material.color.getStyle() : (obj.sampled_hex || "#b8b0a6"),
                    hasVtxColor: Boolean(ch.geometry?.attributes?.color),
                  };
                  ch.material = new THREE.MeshStandardMaterial({
                    color: useVc ? 0xffffff : new THREE.Color(obj.sampled_hex || "#b8b0a6"),
                    vertexColors: useVc,
                    roughness: obj.mesh_source === "triposr" ? 0.62 : (partName.includes("metal") ? 0.35 : partName.includes("glass") ? 0.15 : 0.78),
                    metalness: partName.includes("metal") ? 0.65 : 0.04,
                    envMapIntensity: obj.mesh_source === "triposr" ? 0.55 : 0.45,
                    side: THREE.DoubleSide,
                  });
                  ch.castShadow = true;
                  ch.receiveShadow = true;
                  ch.userData = {
                    solidObj: obj,
                    viewIdx: obj.view_idx,
                    origColor: useVc ? "#ffffff" : (obj.sampled_hex || "#b8b0a6"),
                    hasVtxColor: Boolean(ch.geometry?.attributes?.color),
                  };
                }
              });
              grp.add(clone);
            } else {
              const body = new THREE.Mesh(
                new THREE.BoxGeometry(obj.w_m || 0.8, obj.h_m || 0.75, obj.d_m || 0.7),
                new THREE.MeshStandardMaterial({ color: new THREE.Color(obj.sampled_hex || "#b8b0a6"), roughness: 0.75 })
              );
              body.position.y = (obj.h_m || 0.75) * 0.5;
              body.castShadow = true;
              body.receiveShadow = true;
              body.userData = {
                solidObj: obj,
                viewIdx: obj.view_idx,
                origColor: obj.sampled_hex || "#b8b0a6",
                hasVtxColor: false,
              };
              grp.add(body);
            }
          }
          grp.position.set(Number(obj.x_m || W * 0.5), Number(obj.z_base_m || 0), Number(obj.y_m || L * 0.5));
          grp.rotation.y = ((Number(obj.rot_deg || 0)) * Math.PI) / 180.0;
          grp.userData = { solidObj: obj, viewIdx: obj.view_idx };
          scene.add(grp);
          photoFurnitureGroups.push(grp);
          if (obj.mesh_source === "triposr") {
            this._addGroundContactShadow(scene, grp, {
              kind: obj.category || "furniture",
              w_m: obj.w_m || 0.8,
              d_m: obj.d_m || 0.7,
              rot_deg: obj.rot_deg || 0,
            });
          }
        }
      }

      scene.updateMatrixWorld(true);

      this.projCameras = [];
      this.volDepthTargets = [];

      if (!usePhotoProjOverlay) {
        // Чистая PBR-ветка с реальными локальными HQ PBR-картами (/hq-textures/) для стен, пола, шкафов и обивки
        const hq = this._getHqTextureUrls();
        const wallDiffUrl = hq.plaster?.diff || null;
        const wallNorUrl = hq.plaster?.nor || null;
        const wallRoughUrl = hq.plaster?.rough || null;
        const woodDiffUrl = hq.woodFurniture?.diff || null;
        const woodNorUrl = hq.woodFurniture?.nor || null;
        const woodRoughUrl = hq.woodFurniture?.rough || null;
        const fabricNorUrl = hq.fabricBoucle?.nor || null;
        const fabricRoughUrl = hq.fabricBoucle?.rough || null;

        const woodBump = this._getProceduralBumpTex("wood");
        const plasterBump = this._getProceduralBumpTex("plaster");
        const fabricBump = this._getProceduralBumpTex("fabric");

        for (const wp of roomPlanes) {
          const ud = wp.userData || {};
          if (ud.isWindow) continue;
          const surfName = String(ud.roomSurface || "");
          wp.material?.dispose?.();
          const isFloor = surfName === "floor";
          const isCeil = surfName === "ceiling";
          const uvRep = ud.uvRepeat || new THREE.Vector2(isFloor ? Math.max(1, W / 1.4) : Math.max(1, (W + L) / 2.2), isFloor ? Math.max(1, L / 1.4) : 1.5);
          const rx = Math.max(1, uvRep.x || 1);
          const ry = Math.max(1, uvRep.y || 1);
          const roomWallTex = isCeil
            ? null
            : (isFloor && hq.woodFloor?.diff
                ? this._getCachedTexture(hq.woodFloor.diff, rx, ry)
                : (!isFloor && wallDiffUrl
                    ? this._getCachedTexture(wallDiffUrl, rx, ry)
                    : (ud.baseTex || this._getStyledAlbedoTex(isFloor ? "wood" : "plaster", ud.baseColor || "#dfd9ce"))));
          const hqNor = isFloor ? this._getCachedLinearTexture(woodNorUrl, rx, ry) : (!isCeil ? this._getCachedLinearTexture(wallNorUrl, rx, ry) : null);
          const hqRough = isFloor ? this._getCachedLinearTexture(woodRoughUrl, rx, ry) : (!isCeil ? this._getCachedLinearTexture(wallRoughUrl, rx, ry) : null);
          const floorTint = rt.floor_hex ? this._softTintHex(rt.floor_hex, 0.72) : "#e7dcc8";
          const baseTint = isFloor
            ? (hq.woodFloor?.diff ? floorTint : (rt.floor_hex || "#d4bc98"))
            : (isCeil ? (rt.ceiling_hex || ud.baseColor || "#f1f3f5") : this._softTintHex(rt.wall_hex || ud.baseColor || "#dfd9ce", 0.88));
          wp.material = new THREE.MeshStandardMaterial({
            map: roomWallTex,
            color: new THREE.Color(baseTint),
            normalMap: hqNor || null,
            normalScale: hqNor ? new THREE.Vector2(isFloor ? 0.65 : 0.85, isFloor ? 0.65 : 0.85) : undefined,
            roughnessMap: hqRough || null,
            bumpMap: hqNor ? null : (isFloor ? woodBump : (isCeil ? null : plasterBump)),
            bumpScale: isFloor ? 0.015 : 0.012,
            roughness: isFloor ? 0.56 : (isCeil ? 0.95 : 0.92),
            metalness: isFloor ? 0.03 : 0.01,
            envMapIntensity: isFloor ? 0.42 : (isCeil ? 0.14 : 0.22),
            side: THREE.FrontSide,
          });
          wp.receiveShadow = true;
        }

        viewCandidates.forEach((vv) => {
          const pose = vv.camera_pose || {
            x_m: W * 0.5,
            y_m: Math.min(H - 0.35, 1.48),
            z_m: L * 0.85,
            yaw_deg: vv.yaw_deg || 0,
            pitch_deg: -4.0,
            fov_deg: vv.fov_deg || 58.0,
          };
          const pCam = new THREE.PerspectiveCamera(
            Number(pose.fov_deg || vv.fov_deg || 58.0),
            Number(vv.aspect || 1.48),
            0.12,
            24.0
          );
          pCam.position.set(Number(pose.x_m), Number(pose.y_m), Number(pose.z_m));
          const yawR = ((Number(pose.yaw_deg || 0)) * Math.PI) / 180.0;
          const pitchR = ((Number(pose.pitch_deg || 0)) * Math.PI) / 180.0;
          pCam.lookAt(
            pCam.position.x + Math.cos(pitchR) * Math.sin(yawR),
            pCam.position.y + Math.sin(pitchR),
            pCam.position.z - Math.cos(pitchR) * Math.cos(yawR)
          );
          pCam.updateMatrixWorld(true);
          const projMat = new THREE.Matrix4().multiplyMatrices(pCam.projectionMatrix, pCam.matrixWorldInverse);
          this.projCameras.push({ viewIdx: Number(vv.view_idx), cam: pCam, projMat, pose });
        });

        const upholsteryKinds = new Set(["sofa", "sofa_corner", "armchair", "pouf", "bed", "rug", "chair", "office_chair", "curtains"]);
        for (const grp of layoutFurnitureEntries) {
          grp.visible = true;
          const it = grp.userData?.layoutItem || {};
          const itemKind = String(it.kind || "");
          const isSoft = upholsteryKinds.has(itemKind);
          const itemMat = isTechnicalScene
            ? { hex: this._softTintHex(it.color || "#c9bfb2", 0.80), patchTex: null }
            : this._sampleCleanPbrItemAppearance(
                grp,
                it.color || "#c9bfb2",
                itemKind,
                projTexturesFull,
                this.projCameras,
                layoutFurnitureEntries
              );
          const baseItemHex = this._softTintHex(itemMat.hex || it.color || "#cfc7ba", 0.80);

          grp.traverse((ch) => {
            if (!ch.isMesh) return;
            const ud = ch.userData || {};
            const partName = (ch.name || ch.parent?.name || "").toLowerCase();
            const isFoliage = partName.includes("foliage");
            const isMetal = partName.includes("metal");
            const isGlass = partName.includes("glass");
            const isScreen = partName.includes("screen");
            const isSoil = partName.includes("soil");
            const isWoodAcc = partName.includes("wood");
            const isThrowAcc = partName.includes("throw");
            const isCushionAcc = partName.includes("cushion");
            const useOrigVc = Boolean(ud.hasVtxColor) && (isFoliage || isSoil || isWoodAcc || isMetal || isGlass || isScreen);

            if (ud.isHqTexMesh && ud.origMap) {
              ch.castShadow = itemKind !== "rug";
              ch.receiveShadow = true;
              return;
            }
            this._ensureBoxUvs(ch);
            ch.material?.dispose?.();
            if (isGlass) {
              ch.material = new THREE.MeshStandardMaterial({
                color: 0xcbe5f0,
                roughness: 0.08,
                metalness: 0.12,
                transparent: true,
                opacity: 0.36,
                envMapIntensity: 0.9,
              });
            } else if (isScreen) {
              ch.material = new THREE.MeshStandardMaterial({
                color: 0x161b24,
                roughness: 0.14,
                metalness: 0.25,
                envMapIntensity: 0.75,
              });
            } else if (isMetal) {
              ch.material = new THREE.MeshStandardMaterial({
                color: useOrigVc ? 0xffffff : 0xb89c6a,
                vertexColors: useOrigVc,
                roughness: 0.26,
                metalness: 0.78,
                envMapIntensity: 0.95,
              });
            } else if (isFoliage) {
              ch.material = new THREE.MeshStandardMaterial({
                color: 0xffffff,
                vertexColors: Boolean(ud.hasVtxColor),
                roughness: 0.58,
                metalness: 0.02,
                envMapIntensity: 0.55,
                side: THREE.DoubleSide,
              });
            } else if (isWoodAcc || isSoil) {
              const wOakTex = isWoodAcc ? (this._getCachedTexture(woodDiffUrl, 1.4, 1.4) || this._getStyledAlbedoTex("wood", "#b9936c")) : null;
              ch.material = new THREE.MeshStandardMaterial({
                map: wOakTex,
                color: isSoil ? new THREE.Color(ud.origColor || "#463426") : new THREE.Color("#c8a882"),
                normalMap: isWoodAcc ? this._getCachedLinearTexture(woodNorUrl, 1.4, 1.4) : null,
                bumpMap: isWoodAcc ? woodBump : null,
                bumpScale: 0.009,
                roughness: isSoil ? 0.95 : 0.52,
                metalness: 0.03,
                envMapIntensity: 0.42,
              });
            } else if (isThrowAcc) {
              const throwHex = itemKind === "rug" ? "#cfc7bc" : (itemKind === "bed" ? "#8b7765" : "#9c9488");
              ch.material = new THREE.MeshStandardMaterial({
                map: this._getStyledAlbedoTex("throw", throwHex),
                color: new THREE.Color("#f0ece4"),
                normalMap: this._getCachedLinearTexture(fabricNorUrl, 2.5, 2.5),
                normalScale: new THREE.Vector2(0.85, 0.85),
                roughnessMap: this._getCachedLinearTexture(fabricRoughUrl, 2.5, 2.5),
                roughness: 0.92,
                metalness: 0.01,
                envMapIntensity: 0.30,
              });
            } else {
              const isCabinetLike = ["cabinet", "wardrobe_sliding", "dresser", "desk", "bookshelf", "kitchen", "kitchen_island", "tv_console", "nightstand", "vanity"].includes(itemKind);
              const partHex = isCushionAcc ? "#d6cfc4" : (isCabinetLike ? this._softTintHex(baseItemHex, 0.78) : baseItemHex);
              const chosenMap = ud.origTex
                || (isCabinetLike ? this._getStyledAlbedoTex("wood", partHex) : this._getStyledAlbedoTex(isSoft ? "fabric" : "wood", partHex));
              const hqNorMap = isSoft ? this._getCachedLinearTexture(fabricNorUrl, 2.4, 2.4) : (isCabinetLike ? this._getCachedLinearTexture(woodNorUrl, 1.8, 1.8) : null);
              const hqRoughMap = isSoft ? this._getCachedLinearTexture(fabricRoughUrl, 2.4, 2.4) : (isCabinetLike ? this._getCachedLinearTexture(woodRoughUrl, 1.8, 1.8) : null);
              ch.material = new THREE.MeshStandardMaterial({
                map: chosenMap,
                color: new THREE.Color(isCabinetLike ? "#e8e2d7" : "#f2eee6"),
                normalMap: hqNorMap || null,
                normalScale: hqNorMap ? new THREE.Vector2(isSoft ? 0.85 : 0.65, isSoft ? 0.85 : 0.65) : undefined,
                roughnessMap: hqRoughMap || null,
                bumpMap: hqNorMap ? null : (isSoft ? fabricBump : woodBump),
                bumpScale: isSoft ? 0.014 : 0.010,
                roughness: itemKind === "plant" ? 0.34 : (isSoft ? 0.90 : (isCabinetLike ? 0.64 : 0.54)),
                metalness: isSoft ? 0.02 : 0.04,
                vertexColors: false,
                emissive: (itemKind === "lamp" || itemKind === "arc_lamp" || itemKind === "chandelier") ? new THREE.Color(0xffe8c2) : new THREE.Color(0x000000),
                emissiveIntensity: (itemKind === "lamp" || itemKind === "arc_lamp" || itemKind === "chandelier") ? 0.16 : 0.0,
                envMapIntensity: isSoft ? 0.34 : 0.48,
              });
            }
            ch.castShadow = itemKind !== "rug";
            ch.receiveShadow = true;
          });
          this._addGroundContactShadow(scene, grp, it);
        }

        // Чистые PBR-материалы и тени контакта для объектов дизайна по фото (без искажённой фото-обклейки)
        for (const grp of photoFurnitureGroups) {
          const obj = grp.userData?.solidObj || {};
          const itemKind = String(obj.catalog_kind || obj.category || "furniture");
          const isSoft = upholsteryKinds.has(itemKind);
          const sampledMat = this._sampleCleanPbrItemAppearance(
            grp,
            obj.sampled_hex || "#b8b0a6",
            itemKind,
            projTexturesFull,
            this.projCameras,
            photoFurnitureGroups
          );
          const activeHex = obj.sampled_hex || sampledMat.hex || "#b8b0a6";
          grp.traverse((ch) => {
            if (!ch.isMesh) return;
            const ud = ch.userData || {};
            const partName = (ch.name || ch.parent?.name || "").toLowerCase();
            const isGlass = partName.includes("glass");
            const isFoliage = partName.includes("foliage") || partName.includes("curtain");
            const isAccent = partName.startsWith("accent_") && !partName.includes("cushion") && itemKind !== "rug";
            if (isGlass) {
              ch.material?.dispose?.();
              ch.material = new THREE.MeshStandardMaterial({
                color: 0xdbeafe,
                roughness: 0.12,
                metalness: 0.08,
                transparent: true,
                opacity: 0.35,
              });
              return;
            }
            if (obj.mesh_source === "triposr" && ud.hasVtxColor) {
              ch.castShadow = true;
              ch.receiveShadow = true;
              return;
            }
            ch.material?.dispose?.();
            const keepOrigTint = isAccent || isFoliage;
            const useVc = Boolean(ud.hasVtxColor) && keepOrigTint;
            ch.material = new THREE.MeshStandardMaterial({
              map: ud.origTex || null,
              color: new THREE.Color(useVc ? "#ffffff" : (keepOrigTint ? (ud.origColor || activeHex) : activeHex)),
              bumpMap: isSoft ? fabricBump : (!isFoliage ? woodBump : null),
              bumpScale: isSoft ? 0.008 : 0.005,
              roughness: isSoft ? 0.88 : (partName.includes("metal") ? 0.35 : 0.60),
              metalness: partName.includes("metal") ? 0.55 : 0.03,
              envMapIntensity: isSoft ? 0.36 : 0.55,
              vertexColors: useVc,
              side: isFoliage ? THREE.DoubleSide : THREE.FrontSide,
            });
            ch.castShadow = itemKind !== "rug";
            ch.receiveShadow = true;
          });
          if (obj.mesh_source !== "triposr") {
            this._addGroundContactShadow(scene, grp, {
              kind: itemKind,
              w_m: obj.w_m || 0.8,
              d_m: obj.d_m || 0.7,
              rot_deg: obj.rot_deg || 0,
            });
          }
        }

        // Если в сцене дизайна по фото ещё нет входной двери — ставим архитектурную 3D-дверь на указанную стену
        if (!isLayoutRender && !usePhotoProjOverlay) {
          const hasDoorObj = photoFurnitureGroups.some(
            (g) => String(g.userData?.solidObj?.catalog_kind || g.userData?.solidObj?.category || "") === "door"
          );
          if (!hasDoorObj && this.glbTemplates.has("door")) {
            const dWall = String(this.payload?.spec?.door_wall || this.layout3d?.door_wall || "Снизу (Юг)").toLowerCase();
            const doorH = Math.min(2.10, Math.max(1.85, H - 0.14));
            let dx = Math.max(0.15, W * 0.5 - 0.45);
            let dy = Math.max(0.0, L - 0.14);
            let drot = 180.0;
            if (dWall.includes("север") || dWall.includes("сверх")) {
              dx = Math.max(0.15, W * 0.5 - 0.45);
              dy = 0.0;
              drot = 0.0;
            } else if (dWall.includes("запад") || dWall.includes("слев")) {
              dx = 0.0;
              dy = Math.max(0.15, L * 0.5 - 0.45);
              drot = 90.0;
            } else if (dWall.includes("вост") || dWall.includes("прав")) {
              dx = Math.max(0.0, W - 0.14);
              dy = Math.max(0.15, L * 0.5 - 0.45);
              drot = -90.0;
            }
            const doorItem = {
              id: "arch_door_0",
              kind: "door",
              label: "Дверь",
              x_m: dx,
              y_m: dy,
              w_m: 0.90,
              d_m: 0.14,
              h_m: doorH,
              rot_deg: drot,
              color: "#8b684c",
            };
            const dGrp = this.createFurnitureMeshGroup(doorItem);
            dGrp.userData = { layoutItem: doorItem, skipRaycast: true };
            scene.add(dGrp);
          }
        }
      } else if (useDensePatchOverlay) {
        // Режим фото/видео с VGGT-1B (Stage B): строим реальную плотную 3D-геометрию каждого ракурса в общих мировых координатах
        const featherTex = this._getFeatherAlphaTexture();
        for (const wp of roomPlanes) {
          const ud = wp.userData || {};
          wp.material?.dispose?.();
          wp.material = new THREE.MeshBasicMaterial({
            map: ud.baseTex || null,
            color: new THREE.Color(ud.baseTex ? "#ffffff" : (ud.baseColor || "#d6d0c4")),
            side: THREE.FrontSide,
          });
          // Слегка отодвигаем и расширяем фоновую оболочку (+0.08м), чтобы углы комнаты оставались герметичными без щелей
          const sn = String(ud.roomSurface || "");
          wp.scale.set(1.06, 1.06, 1.0);
          if (sn === "floor") wp.position.y -= 0.04;
          else if (sn === "ceiling") wp.position.y += 0.04;
          else if (sn === "wall_north") wp.position.z -= 0.04;
          else if (sn === "wall_south") wp.position.z += 0.04;
          else if (sn === "wall_west") wp.position.x -= 0.04;
          else if (sn === "wall_east") wp.position.x += 0.04;
        }

        const fullTexAll = await Promise.all(volViews.map((vv) => loadRawTex(vv.image_url)));
        if (buildToken !== this._volBuildSeq || !this.renderer || this.scene !== scene) return;

        volViews.forEach((vv, k) => {
          const pose = vv.camera_pose || {
            x_m: W * 0.5,
            y_m: Math.min(H - 0.35, 1.48),
            z_m: L * 0.85,
            yaw_deg: vv.yaw_deg || 0,
            pitch_deg: -4.0,
            fov_deg: vv.fov_deg || 58.0,
          };
          const pCam = new THREE.PerspectiveCamera(
            Number(pose.fov_deg || vv.fov_deg || 58.0),
            Number(vv.aspect || 1.48),
            0.12,
            24.0
          );
          pCam.position.set(Number(pose.x_m), Number(pose.y_m), Number(pose.z_m));
          const yawR = ((Number(pose.yaw_deg || 0)) * Math.PI) / 180.0;
          const pitchR = ((Number(pose.pitch_deg || 0)) * Math.PI) / 180.0;
          pCam.lookAt(
            pCam.position.x + Math.cos(pitchR) * Math.sin(yawR),
            pCam.position.y + Math.sin(pitchR),
            pCam.position.z - Math.cos(pitchR) * Math.cos(yawR)
          );
          pCam.updateMatrixWorld(true);
          const projMat = new THREE.Matrix4().multiplyMatrices(pCam.projectionMatrix, pCam.matrixWorldInverse);
          this.projCameras.push({ viewIdx: Number(vv.view_idx), cam: pCam, projMat, pose });

          if (vv.vggt_points_b64) {
            const mesh = this._buildDenseVggtViewMesh(vv, fullTexAll[k], k, featherTex);
            scene.add(mesh);
            vggtDenseMeshes.push(mesh);
          }
        });
      } else {
        const projEntriesWall = [];
        const projEntriesFull = [];

        const hiddenWindowMeshes = [];
        scene.traverse((o) => {
          if (o.userData?.skipDepthShadow) {
            hiddenWindowMeshes.push({ o, vis: o.visible });
            o.visible = false;
          }
        });

        viewCandidates.forEach((vv, k) => {
          const pose = vv.camera_pose || {
            x_m: W * 0.5,
            y_m: Math.min(H - 0.35, 1.48),
            z_m: L * 0.85,
            yaw_deg: vv.yaw_deg || 0,
            pitch_deg: -4.0,
            fov_deg: vv.fov_deg || 58.0,
          };
          const pCam = new THREE.PerspectiveCamera(
            Number(pose.fov_deg || vv.fov_deg || 58.0),
            Number(vv.aspect || 1.48),
            0.12,
            24.0
          );
          pCam.position.set(Number(pose.x_m), Number(pose.y_m), Number(pose.z_m));
          const yawR = ((Number(pose.yaw_deg || 0)) * Math.PI) / 180.0;
          const pitchR = ((Number(pose.pitch_deg || 0)) * Math.PI) / 180.0;
          pCam.lookAt(
            pCam.position.x + Math.cos(pitchR) * Math.sin(yawR),
            pCam.position.y + Math.sin(pitchR),
            pCam.position.z - Math.cos(pitchR) * Math.cos(yawR)
          );
          pCam.updateMatrixWorld(true);
          const projMat = new THREE.Matrix4().multiplyMatrices(pCam.projectionMatrix, pCam.matrixWorldInverse);

          const depthRes = isLayoutRender ? 2048 : 1024;
          const rtDepth = new THREE.WebGLRenderTarget(depthRes, depthRes, {
            minFilter: THREE.NearestFilter,
            magFilter: THREE.NearestFilter,
            generateMipmaps: false,
          });
          const oldOverride = scene.overrideMaterial;
          scene.overrideMaterial = createWorldDistanceDepthMaterial(pCam.position, 24.0);
          const prevTarget = renderer.getRenderTarget();
          const prevBg = scene.background;
          scene.background = new THREE.Color(0xffffff);
          renderer.setRenderTarget(rtDepth);
          renderer.clear();
          renderer.render(scene, pCam);
          renderer.setRenderTarget(prevTarget);
          scene.background = prevBg;
          scene.overrideMaterial.dispose();
          scene.overrideMaterial = oldOverride;

          this.volDepthTargets.push(rtDepth);
          this.projCameras.push({
            viewIdx: Number(vv.view_idx),
            cam: pCam,
            projMat,
            pose,
          });

          const wTex = projTexturesWall[k];
          const fTex = projTexturesFull[k];
          if (wTex) {
            projEntriesWall.push({ colorTex: wTex, depthTex: rtDepth.texture, projMat, camPos: pCam.position.clone() });
          }
          if (fTex) {
            projEntriesFull.push({ colorTex: fTex, depthTex: rtDepth.texture, projMat, camPos: pCam.position.clone() });
          }
        });

        for (const h of hiddenWindowMeshes) h.o.visible = h.vis;

        const bakedUrls = rt.baked_planes || {};
        let bakedTexMap = {};
        if (Object.keys(bakedUrls).length >= 4) {
          const bVer = Number(this.payload?.regen_version || 1);
          const bEntries = await Promise.all(
            Object.entries(bakedUrls).map(async ([kName, u]) => {
              const sU = String(u || "");
              const bustedU =
                sU && !sU.startsWith("data:") && !sU.includes("?") ? `${sU}?v=${bVer}` : sU;
              return [kName, await loadRawTex(bustedU)];
            })
          );
          if (buildToken !== this._volBuildSeq || !this.renderer || this.scene !== scene) return;
          bakedTexMap = Object.fromEntries(bEntries.filter(([, t]) => Boolean(t)));
        }

        const hasBakedPlanes = Object.keys(bakedTexMap).length >= 4;
        const projStr = Math.max(0.0, Math.min(1.0, (parseFloat($("vol-depth-scale")?.value || "1.15") || 1.15) / 1.15));
        const activeWallDepthEps = isLayoutRender ? 0.065 : 0.24;
        const activeDepthEps = isLayoutRender ? 0.052 : 0.24;
        const activeTexelStep = isLayoutRender ? (1.0 / 2048.0) : (1.0 / 1024.0);
        for (const wp of roomPlanes) {
          const ud = wp.userData || {};
          if (ud.isWindow) continue;
          wp.material?.dispose?.();
          const bt = bakedTexMap[ud.roomSurface];
          if (bt) {
            bt.wrapS = THREE.ClampToEdgeWrapping;
            bt.wrapT = THREE.ClampToEdgeWrapping;
            bt.encoding = THREE.LinearEncoding;
            wp.material = new THREE.MeshBasicMaterial({ map: bt, color: 0xffffff, side: THREE.FrontSide });
            wp.receiveShadow = false;
          } else {
            wp.material = createProjectiveSolidMaterial(projEntriesWall, {
              baseTex: ud.baseTex,
              baseColor: ud.baseTex ? "#ffffff" : ud.baseColor,
              uvRepeat: ud.uvRepeat,
              projStrength: projStr,
              depthEps: activeWallDepthEps,
              texelStep: activeTexelStep,
              side: THREE.FrontSide,
            });
            wp.receiveShadow = true;
          }
        }

        const sampleItemMaterialFromProj = (grp, fallbackHex) => {
          const out = { hex: fallbackHex, patchTex: null };
          if (!this.projCameras?.length || !projTexturesFull?.[0]?.image) return out;
          try {
            const b3 = new THREE.Box3().setFromObject(grp);
            const center = new THREE.Vector3();
            b3.getCenter(center);
            for (let k = 0; k < this.projCameras.length; k += 1) {
              const img = projTexturesFull[k]?.image;
              const pc = this.projCameras[k];
              if (!img || !pc) continue;
              const ndc = center.clone().project(pc.cam);
              const u = ndc.x * 0.5 + 0.5;
              const v = 1.0 - (ndc.y * 0.5 + 0.5);
              if (ndc.z >= -1 && ndc.z <= 1 && u > 0.08 && u < 0.92 && v > 0.08 && v < 0.92) {
                const cvs = document.createElement("canvas");
                cvs.width = 96;
                cvs.height = 96;
                const c2 = cvs.getContext("2d");
                c2.drawImage(img, 0, 0, 96, 96);
                const px = c2.getImageData(Math.floor(u * 95), Math.floor(v * 95), 1, 1).data;
                out.hex = "#" + [px[0], px[1], px[2]].map((x) => x.toString(16).padStart(2, "0")).join("");

                const iw = img.naturalWidth || img.width || 512;
                const ih = img.naturalHeight || img.height || 512;
                const sw = Math.max(24, Math.min(84, Math.floor(iw * 0.08)));
                const sh = Math.max(24, Math.min(84, Math.floor(ih * 0.08)));
                const sx = Math.max(0, Math.min(iw - sw, Math.floor(u * iw - sw * 0.5)));
                const sy = Math.max(0, Math.min(ih - sh, Math.floor(v * ih - sh * 0.5)));
                const pCvs = document.createElement("canvas");
                pCvs.width = 64;
                pCvs.height = 64;
                const pCtx = pCvs.getContext("2d");
                pCtx.drawImage(img, sx, sy, sw, sh, 0, 0, 64, 64);
                const pTex = new THREE.CanvasTexture(pCvs);
                pTex.wrapS = THREE.MirroredRepeatWrapping;
                pTex.wrapT = THREE.MirroredRepeatWrapping;
                pTex.encoding = THREE.LinearEncoding;
                out.patchTex = pTex;
                break;
              }
            }
          } catch (_) {}
          return out;
        };

        const applyProjectiveGroupMaterial = (grp, fallbackHex, isTripoMesh = false, itemKind = "") => {
          const itemMat = sampleItemMaterialFromProj(grp, fallbackHex);
          grp.traverse((ch) => {
            if (!ch.isMesh) return;
            const ud = ch.userData || {};
            const partName = (ch.name || ch.parent?.name || "").toLowerCase();
            const isCushionOrRug = partName.includes("cushion") || itemKind === "rug";
            const isAccent = partName.startsWith("accent_") && !isCushionOrRug;
            const isFoliage = partName.includes("foliage") || partName.includes("curtain");
            const hasUvAttr = Boolean(ch.geometry?.attributes?.uv);
            if (isTripoMesh && ud.hasVtxColor) {
              ch.castShadow = true;
              ch.receiveShadow = true;
              return;
            }
            ch.material?.dispose?.();
            ch.material = createProjectiveSolidMaterial(projEntriesFull, {
              baseTex: ud.origTex || (isAccent ? null : itemMat.patchTex),
              baseColor: isAccent
                ? (ud.hasVtxColor ? "#ffffff" : (ud.origColor || fallbackHex))
                : (itemMat.patchTex ? "#ffffff" : itemMat.hex),
              useWorldUv: !ud.origTex && !hasUvAttr,
              uvRepeat: itemMat.patchTex && !isAccent ? new THREE.Vector2(1.4, 1.4) : new THREE.Vector2(1, 1),
              projStrength: projStr,
              vertexColors: Boolean(ud.hasVtxColor) && (isAccent || !itemMat.patchTex) && !isCushionOrRug,
              side: isFoliage ? THREE.DoubleSide : THREE.FrontSide,
            });
            ch.castShadow = true;
            ch.receiveShadow = true;
          });
        };

        const isSingleViewProj = projEntriesFull.length <= 1;
        const upholsteryKindsProj = new Set(["sofa", "sofa_corner", "armchair", "pouf", "bed", "rug", "chair", "office_chair", "curtains"]);
        for (const grp of layoutFurnitureEntries) {
          grp.visible = true;
          const it = grp.userData?.layoutItem || {};
          const itKind = String(it.kind || "");
          const isRugItem = itKind === "rug";
          if (isRugItem && hasBakedPlanes) {
            // Пол и ковёр уже бесшовно запечены в baked_planes["floor"] — не рисуем дублирующий полигон ковра
            grp.visible = false;
            continue;
          }
          grp.visible = true;
          const cleanMat = this._sampleCleanPbrItemAppearance(
            grp,
            it.color || "#b8b0a6",
            itKind,
            projTexturesFull,
            this.projCameras,
            layoutFurnitureEntries
          );
          grp.traverse((ch) => {
            if (!ch.isMesh) return;
            const ud = ch.userData || {};
            const partName = (ch.name || ch.parent?.name || "").toLowerCase();
            const isGlass = partName.includes("glass");
            const isFoliage = partName.includes("foliage") || partName.includes("curtain");
            const isAccent = partName.startsWith("accent_") && !partName.includes("cushion") && !isRugItem;
            if (isGlass) {
              ch.material?.dispose?.();
              ch.material = new THREE.MeshStandardMaterial({
                color: 0xdbeafe,
                roughness: 0.1,
                metalness: 0.1,
                transparent: true,
                opacity: 0.35,
              });
              return;
            }
            ch.material?.dispose?.();
            const itemDepthEps = (isFoliage || isRugItem) ? 0.14 : (isSingleViewProj ? 0.08 : activeDepthEps);
            const itemMinFac = isFoliage ? 0.04 : (isRugItem ? 0.05 : (isSingleViewProj ? 0.06 : 0.24));
            const itemMaxFac = isFoliage ? 0.22 : (isRugItem ? 0.22 : (isSingleViewProj ? 0.24 : 0.52));
            const itemBaseCol = isFoliage
              ? "#2f4b2c"
              : (isRugItem
                  ? (rt.floor_hex || "#c6a47e")
                  : (isAccent ? (ud.origColor || cleanMat.hex) : cleanMat.hex));
            const useMatteTex = !isFoliage && !isRugItem;
            ch.material = createProjectiveSolidMaterial(projEntriesFull, {
              baseTex: useMatteTex ? this._getSubtleMatteTex(itemBaseCol, upholsteryKindsProj.has(itKind)) : null,
              baseColor: useMatteTex ? "#ffffff" : itemBaseCol,
              useWorldUv: useMatteTex,
              uvRepeat: useMatteTex ? new THREE.Vector2(2.2, 2.2) : new THREE.Vector2(1, 1),
              projStrength: projStr,
              depthEps: itemDepthEps,
              texelStep: activeTexelStep,
              minFacing: itemMinFac,
              maxFacing: itemMaxFac,
              borderMin: (isFoliage || isRugItem) ? 0.002 : (isSingleViewProj ? 0.004 : 0.012),
              borderMax: (isFoliage || isRugItem) ? 0.035 : (isSingleViewProj ? 0.032 : 0.05),
              vertexColors: Boolean(ud.hasVtxColor) && isAccent && !isFoliage && !useMatteTex,
              side: isFoliage ? THREE.DoubleSide : THREE.FrontSide,
            });
            ch.castShadow = !isRugItem;
            ch.receiveShadow = true;
          });
          if (!usePhotoProjOverlay) {
            this._addGroundContactShadow(scene, grp, it);
          }
        }

        for (const grp of photoFurnitureGroups) {
          const obj = grp.userData?.solidObj || {};
          applyProjectiveGroupMaterial(
            grp,
            obj.sampled_hex || "#b8b0a6",
            obj.mesh_source === "triposr",
            String(obj.catalog_kind || obj.category || "")
          );
        }
      }

      this.volumetricMeshes = [...roomPlanes, ...vggtDenseMeshes, ...layoutFurnitureEntries, ...photoFurnitureGroups];

      if (useLayoutScene && THREE.TransformControls) {
        const vGizmo = new THREE.TransformControls(camera, renderer.domElement);
        vGizmo.setSize(0.68);
        vGizmo.addEventListener("dragging-changed", (ev) => {
          this._volGizmoDragging = Boolean(ev.value);
          if (ev.value) {
            this.isOrbitingVol = false;
            this.pushLayoutSnapshot();
          }
        });
        vGizmo.addEventListener("objectChange", () => this.onGizmoObjectChanged());
        scene.add(vGizmo);
        this.gizmo = vGizmo;
        if (!this.selectedItemId && this.layout3d?.items?.length) {
          this.selectedItemId = this.layout3d.items[0].id;
        }
        this.updateSelectionHighlightAndGizmo();
      }

      if (savedPose) {
        this.camPos.copy(savedPose.pos);
        this.yaw = savedPose.yaw;
        this.pitch = savedPose.pitch;
        this.volFov = savedPose.fov;
      } else {
        this.focusVolumetricView(this.activeViewIdx);
      }
      camera.fov = this.volFov;
      camera.updateProjectionMatrix();
      $("vol-picked-bar")?.classList.add("hidden");
      this.syncVolRectOverlayVisibility(false);
    }

    focusVolumetricView(viewIdx) {
      this.activeViewIdx = Number(viewIdx);
      const dims = this.payload?.room_dims || { width_m: 3.0, length_m: 4.0, height_m: 2.7 };
      const W = Math.max(1.8, Number(dims.width_m || 3.0));
      const L = Math.max(1.8, Number(dims.length_m || 4.0));
      const H = Math.max(2.1, Number(dims.height_m || 2.7));
      const vv = (this.payload?.volumetric_views || []).find((v) => v.view_idx === this.activeViewIdx);
      if (vv && this.payload?.solid_3d?.enabled !== false) {
        const pose = vv.camera_pose || {
          x_m: W * 0.5,
          y_m: Math.min(H - 0.35, 1.48),
          z_m: L * 0.85,
          yaw_deg: vv.yaw_deg || 0,
          pitch_deg: -4.0,
          fov_deg: vv.fov_deg || 58.0,
        };
        this.camPos.set(Number(pose.x_m), Number(pose.y_m), Number(pose.z_m));
        this.yaw = ((Number(pose.yaw_deg || 0)) * Math.PI) / 180.0;
        this.pitch = ((Number(pose.pitch_deg || -4.0)) * Math.PI) / 180.0;
        this.volFov = Math.max(40, Math.min(82, Number(pose.fov_deg || vv.fov_deg || 58)));
        if (this.camera) {
          this.camera.fov = this.volFov;
          this.camera.updateProjectionMatrix();
        }
      } else if (vv) {
        this.yaw = ((vv.yaw_deg || 0) * Math.PI) / 180.0;
        this.pitch = -0.02;
        this.camPos.set(0, 0.0, (this.payload?.volumetric_views || []).length === 1 ? 0.04 : 0.12);
      }
      document.querySelectorAll("#scene3d-views-bar .btn").forEach((b) => {
        b.classList.toggle("btn-primary", Number(b.dataset.viewIdx) === this.activeViewIdx);
      });
    }

    // ====================================================================
    // РЕЖИМ 2: CAD 3D-КОНСТРУКТОР С ORBIT / TRANSFORM GIZMO И .GLB МОДЕЛЯМИ
    // ====================================================================
    ensureConstructorScene(resetCam = false) {
      if (!this.layout3d) return;
      if (this.activeEngineMode !== "constructor" || !this.renderer || !this.scene) {
        this.initConstructorWorld();
        resetCam = true;
      }
      this.updateRoomShellGeometry();
      this.syncFurnitureMeshes();
      if (resetCam) {
        this.setConstructorCameraPreset("corner");
      }
    }

    initConstructorWorld() {
      const ctx = this.createRendererHost();
      if (!ctx) return;
      this.activeEngineMode = "constructor";
      const { renderer, scene, camera } = ctx;
      scene.background = new THREE.Color(0x0b1220);
      const envTex = this._getInteriorStudioEnvMap(renderer);
      if (envTex) scene.environment = envTex;
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = 0.96;

      scene.add(new THREE.AmbientLight(0xffffff, 0.42));
      scene.add(new THREE.HemisphereLight(0xf8fafc, 0x334155, 0.72));
      const dir = new THREE.DirectionalLight(0xfff7ed, 0.78);
      dir.position.set(5, 9, 6);
      scene.add(dir);
      const fillDir = new THREE.DirectionalLight(0xe0ecff, 0.36);
      fillDir.position.set(-4, 5, -5);
      scene.add(fillDir);

      // Единая ненавязчивая сетка рабочего поля без ярких голубых полос, делящих пространство на 4 квадрата
      const grid = new THREE.GridHelper(36, 72, 0x1b2638, 0x1b2638);
      if (grid.material) {
        grid.material.opacity = 0.42;
        grid.material.transparent = true;
      }
      grid.position.set(0, 0.002, 0);
      grid.userData = { skipRaycast: true, hideForCapture: true };
      scene.add(grid);
      this.constructorGrid = grid;

      this.roomShellGroup = new THREE.Group();
      this.renderWallsGroup = new THREE.Group();
      this.renderWallsGroup.visible = false; // показываем только на мгновение снятия Depth/Normal карт
      this.furnitureRootGroup = new THREE.Group();
      scene.add(this.roomShellGroup);
      scene.add(this.renderWallsGroup);
      scene.add(this.furnitureRootGroup);

      if (THREE.OrbitControls) {
        const orbit = new THREE.OrbitControls(camera, renderer.domElement);
        orbit.enableDamping = true;
        orbit.dampingFactor = 0.08;
        orbit.enableZoom = true;
        orbit.zoomSpeed = 1.15;
        orbit.minDistance = 0.8;
        orbit.maxDistance = 32.0;
        orbit.maxPolarAngle = Math.PI * 0.92;
        orbit.mouseButtons = {
          LEFT: THREE.MOUSE.ROTATE,
          MIDDLE: THREE.MOUSE.PAN,
          RIGHT: null,
        };
        this.orbit = orbit;
      }

      if (THREE.TransformControls) {
        const gizmo = new THREE.TransformControls(camera, renderer.domElement);
        gizmo.setSize(0.75);
        gizmo.addEventListener("dragging-changed", (ev) => {
          if (ev.value) this.pushLayoutSnapshot();
          if (this.orbit) this.orbit.enabled = !ev.value;
        });
        gizmo.addEventListener("objectChange", () => this.onGizmoObjectChanged());
        scene.add(gizmo);
        this.gizmo = gizmo;
        this.applyGizmoMode(this.gizmoMode);
      }

      this.preloadGlbCatalog();
    }

    preloadGlbCatalog() {
      if (!this.gltfLoader) return;
      const kinds = new Set((this.catalog || []).map((c) => c.kind));
      for (const it of this.layout3d?.items || []) kinds.add(it.kind);
      for (const k of kinds) {
        this.loadGlbTemplate(k);
      }
    }

    _normalizeLoadedGlbRoot(root) {
      const box = new THREE.Box3().setFromObject(root);
      const size = new THREE.Vector3();
      const center = new THREE.Vector3();
      box.getSize(size);
      box.getCenter(center);
      const normGroup = new THREE.Group();
      root.position.set(-center.x, -box.min.y, -center.z);
      normGroup.add(root);
      normGroup.userData.unitScale = new THREE.Vector3(
        1.0 / Math.max(1e-4, size.x),
        1.0 / Math.max(1e-4, size.y),
        1.0 / Math.max(1e-4, size.z)
      );
      return normGroup;
    }

    ensureGlbTemplateLoaded(kind) {
      if (!this.gltfLoader || !kind) return Promise.resolve(null);
      if (this.glbTemplates.has(kind)) return Promise.resolve(this.glbTemplates.get(kind));
      return new Promise((resolve) => {
        this.glbLoading.add(kind);
        this.gltfLoader.load(
          this.resolveModelUrl(kind),
          (gltf) => {
            this.glbLoading.delete(kind);
            const root = gltf.scene || gltf.scenes?.[0];
            if (!root) return resolve(null);
            const normGroup = this._normalizeLoadedGlbRoot(root);
            this.glbTemplates.set(kind, normGroup);
            resolve(normGroup);
          },
          undefined,
          () => {
            this.glbLoading.delete(kind);
            resolve(null);
          }
        );
      });
    }

    loadGlbFromUrl(url) {
      if (!this.gltfLoader || !url) return Promise.resolve(null);
      if (this.glbUrlCache.has(url)) return Promise.resolve(this.glbUrlCache.get(url));
      return new Promise((resolve) => {
        this.gltfLoader.load(
          url,
          (gltf) => {
            const root = gltf.scene || gltf.scenes?.[0];
            if (!root) return resolve(null);
            const normGroup = this._normalizeLoadedGlbRoot(root);
            this.glbUrlCache.set(url, normGroup);
            resolve(normGroup);
          },
          undefined,
          () => resolve(null)
        );
      });
    }

    loadGlbTemplate(kind) {
      if (!this.gltfLoader || !kind || this.glbTemplates.has(kind) || this.glbLoading.has(kind)) return;
      this.ensureGlbTemplateLoaded(kind).then((tpl) => {
        if (tpl && this.activeEngineMode === "constructor") {
          this.syncFurnitureMeshes();
        }
      });
    }

    updateRoomShellGeometry() {
      if (!this.roomShellGroup || !this.renderWallsGroup || !this.layout3d) return;

      const clearGroup = (g) => {
        while (g.children.length) {
          const ch = g.children.pop();
          ch.traverse?.((node) => {
            node.geometry?.dispose?.();
            if (Array.isArray(node.material)) {
              node.material.forEach((m) => {
                if (node.isSprite && m?.map) m.map.dispose?.();
                m?.dispose?.();
              });
            } else if (node.material) {
              if (node.isSprite && node.material.map) node.material.map.dispose?.();
              node.material.dispose?.();
            }
          });
        }
      };
      clearGroup(this.roomShellGroup);
      clearGroup(this.renderWallsGroup);
      this.edgeHandles = [];

      const W = Number(this.layout3d.width_m || 3.0);
      const L = Number(this.layout3d.length_m || 4.0);
      const H = Number(this.layout3d.height_m || 2.7);
      const isDesignTex = this.textureMode !== "technical";
      const roomTex = this.layout3d?.room_textures || this.payload?.room_textures || {};
      const techTex = this.layout3d?.tech_textures || this.payload?.tech_textures || {};
      const hq = this._getHqTextureUrls();

      // 1. Пол комнаты [0..W, 0..L] или произвольный полигон (ShapeGeometry + world-space UVs)
      const roomPoly = this._getEffectiveRoomPolygon();
      const isPolyRoom = (String(this.layout3d.room_shape || "rect").toLowerCase() !== "rect") || (roomPoly.length !== 4);
      const flRepX = Math.max(1, W / 1.4);
      const flRepY = Math.max(1, L / 1.4);
      const floorUrl = isDesignTex ? (roomTex.floor_tex_url || hq.woodFloor?.diff || null) : null;
      const floorPbrTex = floorUrl ? this._getCachedTexture(floorUrl, flRepX, flRepY) : null;
      const floorNorTex = isDesignTex ? this._getCachedLinearTexture(hq.woodFurniture?.nor, flRepX, flRepY) : null;
      const floorRoughTex = isDesignTex ? this._getCachedLinearTexture(hq.woodFurniture?.rough, flRepX, flRepY) : null;
      const floorColor = floorPbrTex ? 0xf2eee8 : (isDesignTex && roomTex.floor_hex ? new THREE.Color(roomTex.floor_hex) : new THREE.Color(techTex.floor_hex || "#8c96a4"));
      const floorMat = new THREE.MeshStandardMaterial({
        color: floorColor,
        map: floorPbrTex || null,
        normalMap: floorNorTex || null,
        normalScale: floorNorTex ? new THREE.Vector2(0.38, 0.38) : undefined,
        roughnessMap: floorRoughTex || null,
        roughness: floorPbrTex ? 0.65 : 0.85,
        side: THREE.DoubleSide,
      });
      if (isPolyRoom) {
        const shape = new THREE.Shape();
        shape.moveTo(roomPoly[0][0], -roomPoly[0][1]);
        for (let i = 1; i < roomPoly.length; i += 1) {
          shape.lineTo(roomPoly[i][0], -roomPoly[i][1]);
        }
        shape.closePath();
        const fGeo = new THREE.ShapeGeometry(shape);
        fGeo.rotateX(-Math.PI / 2);
        const uvAttr = fGeo.attributes.position;
        const uvArr = new Float32Array(uvAttr.count * 2);
        for (let i = 0; i < uvAttr.count; i += 1) {
          uvArr[i * 2] = uvAttr.getX(i) / Math.max(0.5, W);
          uvArr[i * 2 + 1] = uvAttr.getZ(i) / Math.max(0.5, L);
        }
        fGeo.setAttribute("uv", new THREE.BufferAttribute(uvArr, 2));
        const floorMesh = new THREE.Mesh(fGeo, floorMat);
        floorMesh.position.y = -0.003;
        floorMesh.userData = { skipRaycast: true };
        this.roomShellGroup.add(floorMesh);
      } else {
        const floorGeo = new THREE.PlaneGeometry(W, L);
        floorGeo.rotateX(-Math.PI / 2);
        const floorMesh = new THREE.Mesh(floorGeo, floorMat);
        floorMesh.position.set(W / 2, -0.003, L / 2);
        floorMesh.userData = { skipRaycast: true };
        this.roomShellGroup.add(floorMesh);
      }

      // Внутренние стены и потолок (BackSide: потолок +Y виден при взгляде изнутри снизу на люстру, но прозрачен сверху)
      const wRepX = Math.max(1, (W + L) / 3.0);
      const wallUrl = isDesignTex ? (roomTex.wall_tex_url || hq.plaster?.diff || null) : null;
      const wallPbrTex = wallUrl ? this._getCachedTexture(wallUrl, wRepX, 1.5) : null;
      const wallNorTex = isDesignTex ? this._getCachedLinearTexture(hq.plaster?.nor, wRepX, 1.5) : null;
      const wallRoughTex = isDesignTex ? this._getCachedLinearTexture(hq.plaster?.rough, wRepX, 1.5) : null;
      const ceilPbrTex = (isDesignTex && roomTex.ceiling_tex_url)
        ? this._getCachedTexture(roomTex.ceiling_tex_url, Math.max(1, W / 1.8), Math.max(1, L / 1.8))
        : null;
      const wallCol = new THREE.Color(isDesignTex ? this._softTintHex(roomTex.wall_hex || "#dfd9ce", 0.85) : (techTex.wall_hex || "#d8e0eb"));
      const ceilCol = ceilPbrTex ? 0xf2f2ef : new THREE.Color(isDesignTex && roomTex.ceiling_hex ? roomTex.ceiling_hex : (techTex.ceiling_hex || "#f1f5f9"));
      const pbrWallMat = new THREE.MeshStandardMaterial({
        color: wallCol,
        map: wallPbrTex || null,
        normalMap: wallNorTex || null,
        normalScale: wallNorTex ? new THREE.Vector2(0.85, 0.85) : undefined,
        roughnessMap: wallRoughTex || null,
        roughness: 0.92,
        side: THREE.BackSide,
      });
      const pbrCeilMat = new THREE.MeshStandardMaterial({
        color: ceilCol,
        map: ceilPbrTex || null,
        roughness: 0.92,
        side: THREE.BackSide,
      });
      const noFaceMat = new THREE.MeshBasicMaterial({ visible: false });
      if (isPolyRoom) {
        // Полигональные стены по каждому сегменту + плоский потолок (Front/Double для надёжного обзора)
        const cShape = new THREE.Shape();
        cShape.moveTo(roomPoly[0][0], -roomPoly[0][1]);
        for (let i = 1; i < roomPoly.length; i += 1) cShape.lineTo(roomPoly[i][0], -roomPoly[i][1]);
        cShape.closePath();
        const ceilGeo = new THREE.ShapeGeometry(cShape);
        ceilGeo.rotateX(-Math.PI / 2);
        const ceilVisMat = new THREE.MeshStandardMaterial({ color: ceilCol, map: ceilPbrTex || null, roughness: 0.92, side: THREE.BackSide });
        const ceilVis = new THREE.Mesh(ceilGeo, ceilVisMat);
        ceilVis.position.y = H;
        ceilVis.userData = { skipRaycast: true, hideForCapture: true };
        this.roomShellGroup.add(ceilVis);

        const wallVisMat = new THREE.MeshStandardMaterial({
          color: wallCol,
          map: wallPbrTex || null,
          normalMap: wallNorTex || null,
          roughnessMap: wallRoughTex || null,
          roughness: 0.92,
          side: THREE.FrontSide,
        });
        const edgePts = [];
        for (let i = 0; i < roomPoly.length; i += 1) {
          const a = roomPoly[i];
          const b = roomPoly[(i + 1) % roomPoly.length];
          const dx = b[0] - a[0];
          const dz = b[1] - a[1];
          const len = Math.hypot(dx, dz);
          if (len < 0.04) continue;
          const wGeo = new THREE.PlaneGeometry(len, H);
          const wMesh = new THREE.Mesh(wGeo, wallVisMat);
          wMesh.position.set((a[0] + b[0]) * 0.5, H * 0.5, (a[1] + b[1]) * 0.5);
          // Ориентируем нормаль внутрь комнаты (CCW в XZ -> поворот Math.atan2)
          wMesh.rotation.y = Math.atan2(-dz, dx) + Math.PI;
          wMesh.material.side = THREE.DoubleSide;
          wMesh.userData = { skipRaycast: true, hideForCapture: true };
          this.roomShellGroup.add(wMesh);
          edgePts.push(new THREE.Vector3(a[0], 0, a[1]), new THREE.Vector3(b[0], 0, b[1]));
          edgePts.push(new THREE.Vector3(a[0], H, a[1]), new THREE.Vector3(b[0], H, b[1]));
          edgePts.push(new THREE.Vector3(a[0], 0, a[1]), new THREE.Vector3(a[0], H, a[1]));
        }
        const wireGeo = new THREE.BufferGeometry().setFromPoints(edgePts);
        const wireSegs = new THREE.LineSegments(wireGeo, new THREE.LineBasicMaterial({ color: 0x64748b }));
        wireSegs.userData = { skipRaycast: true, hideForCapture: true };
        this.roomShellGroup.add(wireSegs);
      } else {
        const pbrWallBox = new THREE.Mesh(
          new THREE.BoxGeometry(W, H, L),
          [pbrWallMat, pbrWallMat, pbrCeilMat, noFaceMat, pbrWallMat, pbrWallMat]
        );
        pbrWallBox.position.set(W / 2, H / 2, L / 2);
        pbrWallBox.userData = { skipRaycast: true, hideForCapture: true };
        this.roomShellGroup.add(pbrWallBox);

        // 2. Каркас стен (не перехватывает лучи выбора!)
        const roomBoxWire = new THREE.LineSegments(
          new THREE.EdgesGeometry(new THREE.BoxGeometry(W, H, L)),
          new THREE.LineBasicMaterial({ color: 0x64748b })
        );
        roomBoxWire.position.set(W / 2, H / 2, L / 2);
        roomBoxWire.userData = { skipRaycast: true, hideForCapture: true };
        this.roomShellGroup.add(roomBoxWire);
      }

      // 3. Маркеры окна и двери (если в объектах есть явная дверь .glb — старую плоскую заглушку не дублируем)
      const hasExplicitDoor = (this.layout3d.items || []).some((it) => it.kind === "door");
      this.addWallMarker(this.roomShellGroup, this.layout3d.window_wall, W, L, H, true, Boolean(this.layout3d.panoramic_window));
      if (!hasExplicitDoor) {
        this.addWallMarker(this.roomShellGroup, this.layout3d.door_wall, W, L, H, false, false);
      }

      // 4. Ручки расширения границ (4 рёберные полосы + 4 угловые ручки, удобные сверху и сбоку!)
      const edgeMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8 });
      const cornerMat = new THREE.MeshBasicMaterial({ color: 0x0ea5e9 });
      const edgeSpecs = [
        { edge: "left", w: 0.22, d: Math.max(0.6, L * 0.72), x: 0.0, z: L / 2, cur: "ew-resize" },
        { edge: "right", w: 0.22, d: Math.max(0.6, L * 0.72), x: W, z: L / 2, cur: "ew-resize" },
        { edge: "back", w: Math.max(0.6, W * 0.72), d: 0.22, x: W / 2, z: 0.0, cur: "ns-resize" },
        { edge: "front", w: Math.max(0.6, W * 0.72), d: 0.22, x: W / 2, z: L, cur: "ns-resize" },
      ];
      for (const hs of edgeSpecs) {
        const bar = new THREE.Mesh(new THREE.BoxGeometry(hs.w, 0.08, hs.d), edgeMat);
        bar.position.set(hs.x, 0.04, hs.z);
        bar.userData = { resizeEdge: hs.edge, cursor: hs.cur, hideForCapture: true };
        this.roomShellGroup.add(bar);
        this.edgeHandles.push(bar);
      }

      const cornerSpecs = [
        { edge: "corner-nw", x: 0, z: 0, cur: "nwse-resize" },
        { edge: "corner-ne", x: W, z: 0, cur: "nesw-resize" },
        { edge: "corner-sw", x: 0, z: L, cur: "nesw-resize" },
        { edge: "corner-se", x: W, z: L, cur: "nwse-resize" },
      ];
      for (const cs of cornerSpecs) {
        const corner = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.14, 0.28), cornerMat);
        corner.position.set(cs.x, 0.07, cs.z);
        corner.userData = { resizeEdge: cs.edge, cursor: cs.cur, hideForCapture: true };
        this.roomShellGroup.add(corner);
        this.edgeHandles.push(corner);
      }

      // 5. Непрозрачная коробка комнаты для мгновенного захвата Depth+Normal+Design preview карт для ControlNet
      const capWallMat = (isDesignTex && (roomTex.wall_tex_url || hq.plaster?.diff))
        ? new THREE.MeshStandardMaterial({
            color: wallCol,
            map: wallPbrTex,
            normalMap: wallNorTex || null,
            roughnessMap: wallRoughTex || null,
            roughness: 0.90,
            side: THREE.BackSide,
          })
        : new THREE.MeshStandardMaterial({ color: new THREE.Color(isDesignTex && roomTex.wall_hex ? roomTex.wall_hex : "#e2dcd2"), roughness: 0.9, side: THREE.BackSide });
      const capCeilMat = (isDesignTex && roomTex.ceiling_tex_url)
        ? new THREE.MeshStandardMaterial({ color: 0xf6f6f4, map: this._getCachedTexture(roomTex.ceiling_tex_url, Math.max(1, W / 1.8), Math.max(1, L / 1.8)), roughness: 0.92, side: THREE.BackSide })
        : new THREE.MeshStandardMaterial({ color: new THREE.Color(isDesignTex && roomTex.ceiling_hex ? roomTex.ceiling_hex : "#f1f5f9"), roughness: 0.92, side: THREE.BackSide });
      if (isPolyRoom) {
        const cShape2 = new THREE.Shape();
        cShape2.moveTo(roomPoly[0][0], -roomPoly[0][1]);
        for (let i = 1; i < roomPoly.length; i += 1) cShape2.lineTo(roomPoly[i][0], -roomPoly[i][1]);
        cShape2.closePath();
        const capCeilGeo = new THREE.ShapeGeometry(cShape2);
        capCeilGeo.rotateX(-Math.PI / 2);
        const capCeilMesh = new THREE.Mesh(capCeilGeo, new THREE.MeshStandardMaterial({ color: capCeilMat.color, map: capCeilMat.map || null, roughness: 0.92, side: THREE.DoubleSide }));
        capCeilMesh.position.y = H;
        this.renderWallsGroup.add(capCeilMesh);

        const capPolyWallMat = new THREE.MeshStandardMaterial({ color: capWallMat.color, map: capWallMat.map || null, roughness: 0.90, side: THREE.DoubleSide });
        for (let i = 0; i < roomPoly.length; i += 1) {
          const a = roomPoly[i];
          const b = roomPoly[(i + 1) % roomPoly.length];
          const dx = b[0] - a[0];
          const dz = b[1] - a[1];
          const len = Math.hypot(dx, dz);
          if (len < 0.04) continue;
          const wm = new THREE.Mesh(new THREE.PlaneGeometry(len, H), capPolyWallMat);
          wm.position.set((a[0] + b[0]) * 0.5, H * 0.5, (a[1] + b[1]) * 0.5);
          wm.rotation.y = Math.atan2(-dz, dx) + Math.PI;
          this.renderWallsGroup.add(wm);
        }
      } else {
        const roomInteriorBox = new THREE.Mesh(
          new THREE.BoxGeometry(W, H, L),
          // Нижняя грань -Y (индекс 3) скрыта, чтобы пол с реальной текстурой был виден на захватах ControlNet!
          [capWallMat, capWallMat, capCeilMat, noFaceMat, capWallMat, capWallMat]
        );
        roomInteriorBox.position.set(W / 2, H / 2, L / 2);
        this.renderWallsGroup.add(roomInteriorBox);
      }
      this.addWallMarker(this.renderWallsGroup, this.layout3d.window_wall, W, L, H, true, Boolean(this.layout3d.panoramic_window), true);
      if (!hasExplicitDoor) {
        this.addWallMarker(this.renderWallsGroup, this.layout3d.door_wall, W, L, H, false, false, true);
      }

      // 6. Центральные осевые линии комнаты (пол X=W/2, Z=L/2 + перекрестие на потолке для люстры)
      const axisMat = new THREE.LineDashedMaterial({ color: 0x38bdf8, dashSize: 0.14, gapSize: 0.08, transparent: true, opacity: 0.62 });
      const axisXGeo = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(W / 2, 0.005, 0),
        new THREE.Vector3(W / 2, 0.005, L),
      ]);
      const axisXLine = new THREE.Line(axisXGeo, axisMat);
      axisXLine.computeLineDistances();
      axisXLine.userData = { skipRaycast: true, hideForCapture: true };
      this.roomShellGroup.add(axisXLine);

      const axisZGeo = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(0, 0.005, L / 2),
        new THREE.Vector3(W, 0.005, L / 2),
      ]);
      const axisZLine = new THREE.Line(axisZGeo, axisMat);
      axisZLine.computeLineDistances();
      axisZLine.userData = { skipRaycast: true, hideForCapture: true };
      this.roomShellGroup.add(axisZLine);

      const ceilCrossMat = new THREE.LineBasicMaterial({ color: 0xfbbf24, transparent: true, opacity: 0.72 });
      const ceilCrossGeo = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(W / 2 - 0.25, H - 0.01, L / 2),
        new THREE.Vector3(W / 2 + 0.25, H - 0.01, L / 2),
        new THREE.Vector3(W / 2, H - 0.01, L / 2 - 0.25),
        new THREE.Vector3(W / 2, H - 0.01, L / 2 + 0.25),
      ]);
      const ceilCross = new THREE.LineSegments(ceilCrossGeo, ceilCrossMat);
      ceilCross.userData = { skipRaycast: true, hideForCapture: true };
      this.roomShellGroup.add(ceilCross);

      // 7. Внешние размерные линии и подписи снаружи стен (Ширина / Длина / Высота — depthTest: true, не просвечивают сквозь мебель)
      const extOff = 0.56;
      const tick = 0.14;
      const dimLineMat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.85 });
      const dimPts = [
        // Ширина снаружи южной стены (Z = L + extOff)
        new THREE.Vector3(0, 0.02, L + extOff), new THREE.Vector3(W, 0.02, L + extOff),
        new THREE.Vector3(0, 0.02, L + extOff - tick), new THREE.Vector3(0, 0.02, L + extOff + tick),
        new THREE.Vector3(W, 0.02, L + extOff - tick), new THREE.Vector3(W, 0.02, L + extOff + tick),
        // Длина снаружи западной стены (X = -extOff)
        new THREE.Vector3(-extOff, 0.02, 0), new THREE.Vector3(-extOff, 0.02, L),
        new THREE.Vector3(-extOff - tick, 0.02, 0), new THREE.Vector3(-extOff + tick, 0.02, 0),
        new THREE.Vector3(-extOff - tick, 0.02, L), new THREE.Vector3(-extOff + tick, 0.02, L),
        // Высота вертикально снаружи юго-восточного угла
        new THREE.Vector3(W + extOff, 0, L + extOff), new THREE.Vector3(W + extOff, H, L + extOff),
        new THREE.Vector3(W + extOff - tick, 0.02, L + extOff), new THREE.Vector3(W + extOff + tick, 0.02, L + extOff),
        new THREE.Vector3(W + extOff - tick, H, L + extOff), new THREE.Vector3(W + extOff + tick, H, L + extOff),
      ];
      const dimGeo = new THREE.BufferGeometry().setFromPoints(dimPts);
      const dimLines = new THREE.LineSegments(dimGeo, dimLineMat);
      dimLines.userData = { skipRaycast: true, hideForCapture: true };
      this.roomShellGroup.add(dimLines);

      const spWidth = this._createDimBadgeSprite(`Ширина: ${W.toFixed(2)} м`);
      spWidth.position.set(W / 2, 0.10, L + extOff + 0.18);
      this.roomShellGroup.add(spWidth);

      const spLen = this._createDimBadgeSprite(`Длина: ${L.toFixed(2)} м`);
      spLen.position.set(-extOff - 0.18, 0.10, L / 2);
      this.roomShellGroup.add(spLen);

      const spHeight = this._createDimBadgeSprite(`Высота: ${H.toFixed(2)} м`, "rgba(15, 23, 42, 0.88)", "#fbbf24");
      spHeight.position.set(W + extOff + 0.24, H * 0.5, L + extOff);
      this.roomShellGroup.add(spHeight);
    }

    addWallMarker(group, wallName, W, L, H, isWindow, panoramic, solidForCapture = false) {
      const low = (wallName || "").toLowerCase();
      const isDesignTex = this.textureMode !== "technical";
      const roomTex = this.layout3d?.room_textures || this.payload?.room_textures || {};
      const extTexUrl = isDesignTex ? roomTex.exterior_tex_url : null;
      const extMap = (isWindow && !solidForCapture && extTexUrl) ? this._getCachedTexture(extTexUrl, 1, 1) : null;

      const hBar = isWindow ? (panoramic ? H * 0.72 : H * 0.48) : 2.1;
      const yCenter = isWindow ? (panoramic ? 0.25 + hBar / 2 : 0.9 + hBar / 2) : 1.05;
      const onSide = low.includes("запад") || low.includes("слев") || low.includes("вост") || low.includes("прав");
      const spanLen = (onSide ? L : W) * (isWindow ? 0.66 : 0.3);

      let obj;
      if (isWindow) {
        // Углублённая 3D-рама окна с градиентным дневным небом и контрастными импостами,
        // чтобы ControlNet Depth + Canny всегда распознавали окно, а не плоскую белую стену или рейки!
        const wGrp = new THREE.Group();
        let paneTex = extMap;
        if (!paneTex) {
          const cv = document.createElement("canvas");
          cv.width = 256;
          cv.height = 256;
          const ctx = cv.getContext("2d");
          const grad = ctx.createLinearGradient(0, 0, 0, 256);
          grad.addColorStop(0, "#60a5fa");
          grad.addColorStop(0.55, "#bae6fd");
          grad.addColorStop(1, "#e0f2fe");
          ctx.fillStyle = grad;
          ctx.fillRect(0, 0, 256, 256);
          ctx.fillStyle = "rgba(255,255,255,0.42)";
          ctx.beginPath();
          ctx.ellipse(78, 72, 46, 18, 0, 0, Math.PI * 2);
          ctx.fill();
          paneTex = new THREE.CanvasTexture(cv);
        }
        const paneMat = new THREE.MeshBasicMaterial({
          color: extMap ? 0xffffff : 0xdbeafe,
          map: paneTex,
          transparent: !solidForCapture && !extMap,
          opacity: solidForCapture ? 1.0 : (extMap ? 0.96 : 0.78),
          side: THREE.DoubleSide,
        });
        const pane = new THREE.Mesh(new THREE.PlaneGeometry(spanLen, hBar), paneMat);
        pane.position.z = 0.012;
        pane.userData = { skipRaycast: true };
        wGrp.add(pane);

        const frameMat = new THREE.MeshStandardMaterial({
          color: solidForCapture ? 0xe2e8f0 : 0xf1f5f9,
          roughness: 0.42,
          metalness: 0.06,
        });
        const mullionMat = new THREE.MeshStandardMaterial({
          color: 0x475569,
          roughness: 0.45,
          metalness: 0.12,
        });
        const fT = 0.065;
        const fD = 0.12;
        const topF = new THREE.Mesh(new THREE.BoxGeometry(spanLen + fT * 2, fT, fD), frameMat);
        topF.position.set(0, hBar * 0.5 + fT * 0.5, fD * 0.5);
        const sillF = new THREE.Mesh(new THREE.BoxGeometry(spanLen + fT * 2.8, fT * 1.15, 0.14), frameMat);
        sillF.position.set(0, -hBar * 0.5 - fT * 0.5, 0.07);
        const leftF = new THREE.Mesh(new THREE.BoxGeometry(fT, hBar, fD), frameMat);
        leftF.position.set(-spanLen * 0.5 - fT * 0.5, 0, fD * 0.5);
        const rightF = new THREE.Mesh(new THREE.BoxGeometry(fT, hBar, fD), frameMat);
        rightF.position.set(spanLen * 0.5 + fT * 0.5, 0, fD * 0.5);
        const midF = new THREE.Mesh(new THREE.BoxGeometry(fT * 0.62, hBar, 0.065), mullionMat);
        midF.position.set(0, 0, 0.036);
        const bars = [topF, sillF, leftF, rightF, midF];
        if (panoramic) {
          const transF = new THREE.Mesh(new THREE.BoxGeometry(spanLen, fT * 0.55, 0.062), mullionMat);
          transF.position.set(0, hBar * 0.16, 0.036);
          bars.push(transF);
        }
        for (const b of bars) {
          b.userData = { skipRaycast: true };
          wGrp.add(b);
        }
        obj = wGrp;
      } else {
        // Объёмная 3D-дверь с наличником, филёнками и выступающей ручкой (не плоский прямоугольник, чтобы SD не делал зеркало!)
        const dGrp = new THREE.Group();
        const casingMat = new THREE.MeshStandardMaterial({ color: 0x5c4033, roughness: 0.68 });
        const leafMat = new THREE.MeshStandardMaterial({
          color: solidForCapture ? 0x8b684c : 0xb08968,
          roughness: 0.62,
          transparent: !solidForCapture,
          opacity: solidForCapture ? 1.0 : 0.85,
        });
        const panelMat = new THREE.MeshStandardMaterial({ color: 0x9c7858, roughness: 0.65 });
        const handleMat = new THREE.MeshStandardMaterial({ color: 0xd4af37, roughness: 0.28, metalness: 0.78 });
        const cW = 0.075;
        const leaf = new THREE.Mesh(new THREE.BoxGeometry(spanLen, hBar, 0.055), leafMat);
        leaf.position.set(0, 0, 0.03);
        const jL = new THREE.Mesh(new THREE.BoxGeometry(cW, hBar + cW, 0.095), casingMat);
        jL.position.set(-spanLen * 0.5 - cW * 0.35, 0, 0.045);
        const jR = new THREE.Mesh(new THREE.BoxGeometry(cW, hBar + cW, 0.095), casingMat);
        jR.position.set(spanLen * 0.5 + cW * 0.35, 0, 0.045);
        const jT = new THREE.Mesh(new THREE.BoxGeometry(spanLen + cW * 1.4, cW, 0.095), casingMat);
        jT.position.set(0, hBar * 0.5 + cW * 0.3, 0.045);
        const panTop = new THREE.Mesh(new THREE.BoxGeometry(spanLen * 0.72, hBar * 0.36, 0.025), panelMat);
        panTop.position.set(0, hBar * 0.19, 0.062);
        const panBot = new THREE.Mesh(new THREE.BoxGeometry(spanLen * 0.72, hBar * 0.28, 0.025), panelMat);
        panBot.position.set(0, -hBar * 0.22, 0.062);
        const plate = new THREE.Mesh(new THREE.BoxGeometry(0.045, 0.14, 0.018), casingMat);
        plate.position.set(spanLen * 0.35, -0.05, 0.065);
        const lever = new THREE.Mesh(new THREE.BoxGeometry(0.13, 0.028, 0.048), handleMat);
        lever.position.set(spanLen * 0.30, -0.03, 0.088);
        for (const p of [leaf, jL, jR, jT, panTop, panBot, plate, lever]) {
          p.userData = { skipRaycast: true };
          dGrp.add(p);
        }
        obj = dGrp;
      }

      if (low.includes("север") || low.includes("сверх")) {
        obj.position.set(W / 2, yCenter, 0.016);
      } else if (low.includes("юг") || low.includes("сниз")) {
        obj.position.set(W / 2, yCenter, L - 0.016);
        obj.rotation.y = Math.PI;
      } else if (low.includes("запад") || low.includes("слев")) {
        obj.rotation.y = Math.PI / 2;
        obj.position.set(0.016, yCenter, L / 2);
      } else {
        obj.rotation.y = -Math.PI / 2;
        obj.position.set(W - 0.016, yCenter, L / 2);
      }
      obj.userData = { skipRaycast: true };
      group.add(obj);
    }

    syncFurnitureMeshes() {
      if (!this.furnitureRootGroup || !this.layout3d) return;

      if (this.gizmo) this.gizmo.detach();
      while (this.furnitureRootGroup.children.length) {
        this.furnitureRootGroup.remove(this.furnitureRootGroup.children[0]);
      }
      const prevIds = new Set(this.furnitureGroups.map((g) => g.userData?.itemId));
      this.furnitureGroups = [];
      this._dynamicRoomLights = [];

      for (const item of this.layout3d.items || []) {
        const grp = this.createFurnitureMeshGroup(item);
        if (this.activeEngineMode === "volumetric") {
          grp.userData.layoutItem = item;
          grp.traverse((ch) => {
            if (ch.isMesh) {
              ch.castShadow = item.kind !== "rug";
              ch.receiveShadow = true;
              ch.userData.layoutItem = item;
            }
          });
        }
        this.furnitureRootGroup.add(grp);
        this.furnitureGroups.push(grp);
      }
      if (this.activeEngineMode === "volumetric" && Array.isArray(this.volumetricMeshes)) {
        this.volumetricMeshes = this.volumetricMeshes.filter((m) => !prevIds.has(m.userData?.itemId));
        this.volumetricMeshes.push(...this.furnitureGroups);
      }

      this.applyXRayVisuals();
      this.updateSelectionHighlightAndGizmo();
      this.renderItemInspector();
      this.renderConstructorItemsList();
      this.updateHudActionStates();
      this.updateWallDistanceRuler(this.getSelectedItem());
    }

    _getEffectiveRoomPolygon() {
      const W = Number(this.layout3d?.width_m || 3.2);
      const L = Number(this.layout3d?.length_m || 4.2);
      const rawPoly = this.layout3d?.room_polygon;
      if (Array.isArray(rawPoly) && rawPoly.length >= 3) {
        return rawPoly.map((p) => [Number(p[0] || 0), Number(p[1] || 0)]);
      }
      return [[0, 0], [W, 0], [W, L], [0, L]];
    }

    pushLayoutSnapshot() {
      if (!this.layout3d) return;
      const snap = {
        width_m: Number(this.layout3d.width_m || 3.2),
        length_m: Number(this.layout3d.length_m || 4.2),
        height_m: Number(this.layout3d.height_m || 2.7),
        room_shape: this.layout3d.room_shape || "rect",
        room_polygon: this.layout3d.room_polygon ? JSON.parse(JSON.stringify(this.layout3d.room_polygon)) : null,
        window_wall: this.layout3d.window_wall,
        door_wall: this.layout3d.door_wall,
        items: JSON.parse(JSON.stringify(this.layout3d.items || [])),
        selectedItemId: this.selectedItemId,
      };
      this.layoutHistory.push(snap);
      if (this.layoutHistory.length > 30) this.layoutHistory.shift();
      this.updateHudActionStates();
    }

    undoLayoutStep() {
      if (!this.layout3d || !this.layoutHistory.length) return;
      const prev = this.layoutHistory.pop();
      if (prev.width_m != null) this.layout3d.width_m = Math.max(1.2, Math.min(18.0, Number(prev.width_m)));
      if (prev.length_m != null) this.layout3d.length_m = Math.max(1.2, Math.min(18.0, Number(prev.length_m)));
      if (prev.height_m != null) this.layout3d.height_m = Math.max(2.0, Math.min(5.0, Number(prev.height_m)));
      if (prev.room_shape) this.layout3d.room_shape = prev.room_shape;
      this.layout3d.room_polygon = prev.room_polygon ? JSON.parse(JSON.stringify(prev.room_polygon)) : null;
      if ($("constructor-room-shape") && this.layout3d.room_shape) {
        $("constructor-room-shape").value = this.layout3d.room_shape;
      }
      if (prev.window_wall) this.layout3d.window_wall = prev.window_wall;
      if (prev.door_wall) this.layout3d.door_wall = prev.door_wall;
      this.layout3d.items = prev.items || [];
      this.selectedItemId = prev.selectedItemId || this.layout3d.items[0]?.id || null;

      const W = Number(this.layout3d.width_m || 3.2);
      const L = Number(this.layout3d.length_m || 4.2);
      const H = Number(this.layout3d.height_m || 2.7);
      this._syncRoomDimInputs(W, L, H);
      this.callbacks.onLayoutDimsChanged?.(W, L, H);
      if (this.payload?.room_dims) {
        this.payload.room_dims.width_m = W;
        this.payload.room_dims.length_m = L;
        this.payload.room_dims.height_m = H;
      }
      if (this.activeEngineMode === "constructor") {
        this.updateRoomShellGeometry();
        this.syncFurnitureMeshes();
      } else if (this.activeEngineMode === "volumetric" && this.payload) {
        this.buildSolid3DRoomScene(true);
      } else {
        this.updateRoomShellGeometry();
        this.syncFurnitureMeshes();
      }
      this.updateHudActionStates();
    }

    duplicateSelectedItem() {
      if (!this.layout3d) return;
      const src = this.getSelectedItem();
      if (!src) return;
      this.pushLayoutSnapshot();
      const copy = JSON.parse(JSON.stringify(src));
      const newId = `${src.kind || "item"}_${Date.now().toString(36)}`;
      copy.id = newId;
      const W = Number(this.layout3d.width_m || 3.0);
      const L = Number(this.layout3d.length_m || 4.0);
      copy.x_m = Number(Math.max(0.02, Math.min(Math.max(0.02, W - copy.w_m - 0.02), Number(src.x_m || 0) + 0.25)).toFixed(2));
      copy.y_m = Number(Math.max(0.02, Math.min(Math.max(0.02, L - copy.d_m - 0.02), Number(src.y_m || 0) + 0.25)).toFixed(2));
      if (copy.kind === "door") {
        this._snapDoorItemToWall(copy, copy.x_m + copy.w_m * 0.5, copy.y_m + copy.d_m * 0.5);
      }
      this.layout3d.items.push(copy);
      this.selectedItemId = newId;
      if (copy.kind === "door") this.updateRoomShellGeometry();
      this.syncFurnitureMeshes();
    }

    updateHudActionStates() {
      const snapBtn = $("btn-hud-snap");
      const undoBtn = $("btn-hud-undo");
      const dupBtn = $("btn-hud-dup");
      if (snapBtn) {
        snapBtn.classList.toggle("btn-primary", this.wallSnapEnabled);
        snapBtn.textContent = this.wallSnapEnabled ? "Магнит: ВКЛ" : "Магнит: ВЫКЛ";
      }
      if (undoBtn) {
        undoBtn.disabled = !this.layoutHistory.length;
        undoBtn.textContent = this.layoutHistory.length ? `↩Отменить (${this.layoutHistory.length})` : "↩Отменить";
      }
      if (dupBtn) {
        dupBtn.disabled = !this.getSelectedItem();
      }
    }

    updateWallDistanceRuler(item) {
      const pill = $("scene3d-ruler-pill");
      if (!pill) return;
      const inEditDock = this.mode === "constructor" || (this.mode === "volumetric" && this.volDockMode === "edit");
      if (!inEditDock || !item || !this.layout3d) {
        pill.classList.add("hidden");
        return;
      }
      const W = Number(this.layout3d.width_m || 3.0);
      const L = Number(this.layout3d.length_m || 4.0);
      const { hw, hd } = this._getEffectiveHalfExtents(item);
      const cx = Number(item.x_m || 0) + hw;
      const cz = Number(item.y_m || 0) + hd;
      const dLeft = Math.max(0, cx - hw).toFixed(2);
      const dRight = Math.max(0, W - (cx + hw)).toFixed(2);
      const dBack = Math.max(0, cz - hd).toFixed(2);
      const dFront = Math.max(0, L - (cz + hd)).toFixed(2);
      const cX = Math.abs(cx - W * 0.5) <= 0.04;
      const cZ = Math.abs(cz - L * 0.5) <= 0.04;
      const centerTag = (cX && cZ) ? " • ⊕ По центру" : (cX ? " • ⊕ Ось X" : (cZ ? " • ⊕ Ось Z" : ""));
      pill.textContent = `${item.label}: ← ${dLeft}м • → ${dRight}м • ↑ ${dBack}м • ↓ ${dFront}м${centerTag}`;
      pill.classList.remove("hidden");
    }

    _isLightKind(kind) {
      return ["chandelier", "lamp", "arc_lamp", "light_spot", "wall_sconce", "track_light"].includes(String(kind || ""));
    }

    _isWallOrCeilingKind(kind) {
      return ["chandelier", "light_spot", "wall_art", "mirror", "curtains", "wall_shelf", "wall_tv", "wall_sconce", "track_light", "ac_unit", "radiator"].includes(String(kind || ""));
    }

    _attachFixtureLightToGroup(grp, item) {
      if (!this._isLightKind(item?.kind)) return;
      const fh = Number(item.h_m || 0.6);
      const isOn = item.light_enabled !== false;
      const baseInt = Number(item.light_intensity != null ? item.light_intensity : (["chandelier", "light_spot"].includes(item.kind) ? 1.25 : 0.95));
      const colHex = item.light_color || "#ffe8c2";
      const pt = new THREE.PointLight(new THREE.Color(colHex), isOn ? baseInt * this.sceneBrightness : 0, 10.5, 1.35);
      const ly = ["lamp", "arc_lamp"].includes(item.kind) ? fh * 0.86 : Math.max(0.05, fh * 0.25);
      pt.position.set(0, ly, 0);
      pt.userData = { skipRaycast: true, hideForCapture: false };
      grp.add(pt);
      grp.userData.dynamicLight = pt;
      this._dynamicRoomLights = this._dynamicRoomLights || [];
      this._dynamicRoomLights.push({ itemId: item.id, light: pt, baseIntensity: baseInt });

      // Лёгкое свечение плафона в цвет выбранной лампы
      grp.traverse((ch) => {
        if (ch.isMesh && ch.material) {
          const pn = (ch.name || ch.parent?.name || "").toLowerCase();
          if (pn.includes("cushion") || item.kind === "light_spot" || item.kind === "lamp" || item.kind === "arc_lamp") {
            ch.material.emissive = new THREE.Color(colHex);
            ch.material.emissiveIntensity = isOn ? Math.min(0.85, 0.22 * baseInt) : 0.0;
          }
        }
      });
    }

    syncRoomFromConfig(cfg, recordHistory = true) {
      if (!this.layout3d || !cfg) return;
      const nextW = cfg.width_m != null ? Math.max(1.2, Math.min(18.0, Number(cfg.width_m))) : Number(this.layout3d.width_m || 3.2);
      const nextL = cfg.length_m != null ? Math.max(1.2, Math.min(18.0, Number(cfg.length_m))) : Number(this.layout3d.length_m || 4.2);
      const nextH = cfg.height_m != null ? Math.max(2.0, Math.min(5.0, Number(cfg.height_m))) : Number(this.layout3d.height_m || 2.7);
      const changed =
        Math.abs(nextW - Number(this.layout3d.width_m || 3.2)) > 0.005 ||
        Math.abs(nextL - Number(this.layout3d.length_m || 4.2)) > 0.005 ||
        Math.abs(nextH - Number(this.layout3d.height_m || 2.7)) > 0.005 ||
        (cfg.window_wall && cfg.window_wall !== this.layout3d.window_wall) ||
        (cfg.door_wall && cfg.door_wall !== this.layout3d.door_wall);
      if (recordHistory && changed) {
        this.pushLayoutSnapshot();
      }
      if (cfg.width_m != null) this.layout3d.width_m = nextW;
      if (cfg.length_m != null) this.layout3d.length_m = nextL;
      if (cfg.height_m != null) this.layout3d.height_m = nextH;
      if (cfg.window_wall) this.layout3d.window_wall = cfg.window_wall;
      if (cfg.door_wall) this.layout3d.door_wall = cfg.door_wall;
      const W = Number(this.layout3d.width_m);
      const L = Number(this.layout3d.length_m);
      const H = Number(this.layout3d.height_m || 2.7);
      this._syncRoomDimInputs(W, L, H);
      for (const it of this.layout3d.items || []) {
        const { hw, hd } = this._getEffectiveHalfExtents(it);
        const effW = hw * 2.0;
        const effD = hd * 2.0;
        it.x_m = Number(Math.max(0.0, Math.min(Math.max(0, W - effW), Number(it.x_m || 0))).toFixed(2));
        it.y_m = Number(Math.max(0.0, Math.min(Math.max(0, L - effD), Number(it.y_m || 0))).toFixed(2));
        const fh = Number(it.h_m || 0.5);
        if (it.kind === "chandelier" || it.kind === "light_spot") {
          it.elevation_m = Number(Math.max(0.2, H - fh).toFixed(2));
        } else if (this._isWallOrCeilingKind(it.kind)) {
          it.elevation_m = Number(Math.max(0.0, Math.min(Math.max(0.0, H - fh), Number(it.elevation_m || 0))).toFixed(2));
        }
      }
      if (this.activeEngineMode === "constructor") {
        this.updateRoomShellGeometry();
        this.syncFurnitureMeshes();
      } else if (this.activeEngineMode === "volumetric" && this.payload) {
        if (this.payload.room_dims) {
          this.payload.room_dims.width_m = W;
          this.payload.room_dims.length_m = L;
          this.payload.room_dims.height_m = H;
        }
        this.buildSolid3DRoomScene(true);
      }
    }

    applyRoomPreset(presetName) {
      if (!this.layout3d) return;
      this.pushLayoutSnapshot();
      const W = Number(this.layout3d.width_m || 3.4);
      const L = Number(this.layout3d.length_m || 4.4);
      const catByKind = {};
      for (const c of this.catalog || []) catByKind[c.kind] = c;
      const mk = (kind, x, y, rot = 0) => {
        const tpl = catByKind[kind] || { label: kind, w_m: 0.9, d_m: 0.8, h_m: 0.85, color: "#64748b" };
        const fw = Math.min(tpl.w_m, Math.max(0.4, W - 0.15));
        const fd = Math.min(tpl.d_m, Math.max(0.4, L - 0.15));
        return {
          id: `${kind}_${Math.random().toString(36).slice(2, 8)}`,
          kind,
          label: tpl.label,
          w_m: Number(fw.toFixed(2)),
          d_m: Number(fd.toFixed(2)),
          h_m: tpl.h_m,
          x_m: Number(Math.max(0.02, Math.min(Math.max(0.02, W - fw - 0.02), x)).toFixed(2)),
          y_m: Number(Math.max(0.02, Math.min(Math.max(0.02, L - fd - 0.02), y)).toFixed(2)),
          rot_deg: rot,
          color: tpl.color || "#64748b",
        };
      };

      let items = [];
      if (presetName === "bedroom") {
        items = [
          mk("bed", (W - 1.8) * 0.5, 0.08, 0),
          mk("nightstand", Math.max(0.05, (W - 1.8) * 0.5 - 0.56), 0.10, 0),
          mk("nightstand", Math.min(W - 0.55, (W + 1.8) * 0.5 + 0.06), 0.10, 0),
          mk("cabinet", W - 0.62, Math.max(0.4, L * 0.55), 270),
          mk("rug", (W - 2.0) * 0.5, 0.85, 0),
          mk("lamp", 0.12, 0.12, 0),
        ];
      } else if (presetName === "kitchen") {
        items = [
          mk("kitchen", 0.04, 0.04, 0),
          mk("fridge", Math.min(W - 0.9, 2.35), 0.04, 0),
          mk("dining_table", (W - 1.4) * 0.5, L * 0.52, 0),
          mk("chair", (W - 1.4) * 0.5 - 0.60, L * 0.55, 90),
          mk("chair", (W + 1.4) * 0.5 + 0.06, L * 0.55, 270),
        ];
      } else if (presetName === "studio") {
        items = [
          mk("sofa", 0.08, L * 0.45, 90),
          mk("coffee_table", 1.15, L * 0.52, 0),
          mk("tv_console", W - 0.50, L * 0.45, 270),
          mk("kitchen", 0.06, 0.04, 0),
          mk("plant", W - 0.62, 0.15, 0),
          mk("rug", (W - 1.8) * 0.5, L * 0.42, 0),
        ];
      } else {
        items = [
          mk("sofa", (W - 2.1) * 0.5, 0.15, 0),
          mk("coffee_table", (W - 0.9) * 0.5, 1.35, 0),
          mk("armchair", 0.14, 1.35, 90),
          mk("tv_console", (W - 1.6) * 0.5, Math.max(0.2, L - 0.52), 180),
          mk("rug", (W - 2.0) * 0.5, 0.85, 0),
          mk("plant", W - 0.65, 0.16, 0),
        ];
      }
      this.layout3d.items = items;
      this.selectedItemId = items[0]?.id || null;
      this.updateRoomShellGeometry();
      this.syncFurnitureMeshes();
    }

    createFurnitureMeshGroup(item) {
      const fw = Number(item.w_m || 0.8);
      const fd = Number(item.d_m || 0.8);
      const fh = Number(item.h_m || 0.85);
      const g = new THREE.Group();
      g.userData = { itemId: item.id };

      const isDesignTex = this.textureMode !== "technical";
      const hq = this._getHqTextureUrls();
      const softConsKinds = new Set(["sofa", "sofa_corner", "armchair", "pouf", "bed", "rug", "chair", "office_chair", "curtains"]);
      const woodConsKinds = new Set(["cabinet", "wardrobe_sliding", "dresser", "desk", "bookshelf", "kitchen", "kitchen_island", "tv_console", "nightstand", "vanity", "dining_table", "coffee_table", "round_table"]);
      const isSoftItem = softConsKinds.has(item.kind);
      const isWoodItem = woodConsKinds.has(item.kind);
      const safeItemColor = this._softTintHex(item.color || (isWoodItem ? "#d1c5b4" : "#c8c0b4"), 0.80);
      const hqNorMap = isDesignTex
        ? this._getCachedLinearTexture(isSoftItem ? hq.fabricBoucle?.nor : (isWoodItem ? hq.woodFurniture?.nor : null), 2.2, 2.2)
        : null;
      const hqRoughMap = isDesignTex
        ? this._getCachedLinearTexture(isSoftItem ? hq.fabricBoucle?.rough : (isWoodItem ? hq.woodFurniture?.rough : null), 2.2, 2.2)
        : null;
      const styledTex = isDesignTex && !["door", "chandelier", "plant", "mirror"].includes(item.kind)
        ? this._getStyledAlbedoTex(isWoodItem ? "wood" : "fabric", safeItemColor)
        : null;
      const cushionTex = isDesignTex ? this._getStyledAlbedoTex("fabric", "#d6cfc4") : null;
      const throwTex = isDesignTex ? this._getStyledAlbedoTex("throw", item.kind === "bed" ? "#8b7765" : "#7d9082") : null;
      const oakAccTex = isDesignTex ? (this._getCachedTexture(hq.woodFloor?.diff, 1.4, 1.4) || this._getStyledAlbedoTex("wood", "#b89068")) : null;
      const bumpMap = (isDesignTex && !hqNorMap) ? this._getProceduralBumpTex(isSoftItem ? "fabric" : "wood") : null;
      const tpl = this.glbTemplates.get(item.kind);
      if (tpl) {
        const clone = tpl.clone(true);
        const uScale = tpl.userData.unitScale || new THREE.Vector3(1, 1, 1);
        clone.scale.set(uScale.x * fw, uScale.y * fh, uScale.z * fd);
        g.add(clone);
        clone.updateMatrixWorld(true);
        clone.traverse((child) => {
          if (child.isMesh) {
            this._ensureBoxUvs(child);
            const pname = (child.name || child.parent?.name || "").toLowerCase();
            const keepPart = pname.includes("metal") || pname.includes("glass") || pname.includes("foliage") || pname.includes("soil") || pname.includes("screen");
            const hasRealHqTex = Boolean(child.material?.map);
            child.material = child.material.clone();
            if (!hasRealHqTex && !keepPart && item.kind !== "door" && item.kind !== "chandelier" && item.kind !== "plant") {
              if (pname.includes("throw") && throwTex) {
                if (item.kind === "rug") {
                  child.material.map = this._getStyledAlbedoTex("fabric", "#cfc7bc");
                } else {
                  child.material.map = throwTex;
                }
                child.material.normalMap = this._getCachedLinearTexture(hq.fabricBoucle?.nor, 2.4, 2.4) || null;
                child.material.normalScale = new THREE.Vector2(0.85, 0.85);
                child.material.color.setHex(0xf2eee6);
                child.material.roughness = 0.92;
                child.material.vertexColors = false;
                child.material.needsUpdate = true;
              } else if (pname.includes("wood") && oakAccTex) {
                child.material.map = oakAccTex;
                child.material.normalMap = this._getCachedLinearTexture(hq.woodFurniture?.nor, 1.4, 1.4) || null;
                child.material.color.setHex(0xc8a882);
                child.material.roughness = 0.56;
                child.material.vertexColors = false;
                child.material.needsUpdate = true;
              } else if (styledTex) {
                child.material.map = pname.includes("cushion") && cushionTex ? cushionTex : styledTex;
                if (hqNorMap) {
                  child.material.normalMap = hqNorMap;
                  child.material.normalScale = new THREE.Vector2(isSoftItem ? 0.82 : 0.65, isSoftItem ? 0.82 : 0.65);
                } else {
                  child.material.bumpMap = bumpMap;
                  child.material.bumpScale = isSoftItem ? 0.013 : 0.009;
                }
                if (hqRoughMap) {
                  child.material.roughnessMap = hqRoughMap;
                }
                child.material.color.setHex(isWoodItem ? 0xebe4d8 : 0xf2eee6);
                child.material.roughness = isSoftItem ? 0.88 : 0.65;
                child.material.vertexColors = false;
                child.material.needsUpdate = true;
              } else if (safeItemColor) {
                child.material.color = new THREE.Color(safeItemColor);
                child.material.vertexColors = false;
                child.material.needsUpdate = true;
              }
            }
            child.userData = {
              ...(child.userData || {}),
              itemId: item.id,
              isHqTexMesh: hasRealHqTex,
              origMap: hasRealHqTex ? child.material.map : null,
              origNormal: child.material.normalMap || null,
              origRough: child.material.roughnessMap || null,
            };
          }
        });
      } else {
        this.loadGlbTemplate(item.kind);
        const fallbackMat = new THREE.MeshStandardMaterial({
          color: styledTex ? new THREE.Color(isWoodItem ? 0xeae4da : 0xf0ede8) : new THREE.Color(item.color || "#64748b"),
          map: styledTex || null,
          normalMap: hqNorMap || null,
          roughnessMap: hqRoughMap || null,
          bumpMap: bumpMap || null,
          roughness: 0.72,
        });
        const body = new THREE.Mesh(new THREE.BoxGeometry(fw, fh, fd), fallbackMat);
        body.position.y = fh / 2;
        body.userData = { itemId: item.id };
        g.add(body);
      }

      // Ставим центр с учётом повёрнутых габаритов, потолка (люстра/спот) и настенной высоты (elevation_m)
      const { hw, hd } = this._getEffectiveHalfExtents(item);
      const roomH = Number(this.layout3d?.height_m || 2.7);
      let elevY = Number(item.elevation_m != null ? item.elevation_m : 0);
      if (item.kind === "chandelier" || item.kind === "light_spot") {
        if (item.elevation_m == null || elevY <= 0.01) {
          elevY = Math.max(0.2, roomH - fh);
          item.elevation_m = Number(elevY.toFixed(2));
        } else {
          elevY = Math.max(0.2, Math.min(Math.max(0.2, roomH - fh), elevY));
        }
      } else if (item.kind === "rug") {
        elevY = 0.004;
      } else {
        elevY = Math.max(0.0, Math.min(Math.max(0.0, roomH - fh), elevY));
      }
      g.position.set(Number(item.x_m || 0) + hw, elevY, Number(item.y_m || 0) + hd);
      g.rotation.y = ((Number(item.rot_deg || 0)) * Math.PI) / 180.0;
      this._attachFixtureLightToGroup(g, item);
      return g;
    }

    _getEffectiveHalfExtents(item) {
      const fw = Number(item.w_m || 0.8);
      const fd = Number(item.d_m || 0.8);
      const deg = Number(item.rot_deg || 0);
      if (Math.abs(deg) < 0.01) {
        return { hw: 0.5 * fw, hd: 0.5 * fd };
      }
      const rad = (deg * Math.PI) / 180.0;
      const c = Math.abs(Math.cos(rad));
      const s = Math.abs(Math.sin(rad));
      return {
        hw: 0.5 * (fw * c + fd * s),
        hd: 0.5 * (fw * s + fd * c),
      };
    }

    _snapDoorItemToWall(item, cx, cz) {
      if (!this.layout3d || item.kind !== "door") return null;
      const W = Number(this.layout3d.width_m || 3.0);
      const L = Number(this.layout3d.length_m || 4.0);
      const fw = Number(item.w_m || 0.90);
      const fd = Number(item.d_m || 0.14);
      const curX = cx != null ? cx : Number(item.x_m || 0) + this._getEffectiveHalfExtents(item).hw;
      const curZ = cz != null ? cz : Number(item.y_m || 0) + this._getEffectiveHalfExtents(item).hd;
      const dNorth = curZ;
      const dSouth = Math.max(0, L - curZ);
      const dWest = curX;
      const dEast = Math.max(0, W - curX);
      const minDist = Math.min(dNorth, dSouth, dWest, dEast);

      let outCx = curX;
      let outCz = curZ;
      if (minDist === dNorth || minDist === dSouth) {
        item.rot_deg = 0;
        const margin = Math.min(W * 0.45, fw * 0.5);
        outCx = Math.max(margin, Math.min(W - margin, curX));
        outCz = minDist === dNorth ? fd * 0.5 : Math.max(fd * 0.5, L - fd * 0.5);
      } else {
        item.rot_deg = 90;
        const margin = Math.min(L * 0.45, fw * 0.5);
        outCz = Math.max(margin, Math.min(L - margin, curZ));
        outCx = minDist === dWest ? fd * 0.5 : Math.max(fd * 0.5, W - fd * 0.5);
      }
      const { hw, hd } = this._getEffectiveHalfExtents(item);
      item.x_m = Number(Math.max(0, outCx - hw).toFixed(2));
      item.y_m = Number(Math.max(0, outCz - hd).toFixed(2));
      return { cx: outCx, cz: outCz };
    }

    applyXRayVisuals() {
      for (const grp of this.furnitureGroups) {
        const isSel = grp.userData.itemId === this.selectedItemId;
        grp.traverse((child) => {
          if (child.isMesh && child.material) {
            if (this.xrayEnabled && !isSel) {
              child.material.transparent = true;
              child.material.opacity = 0.34;
              child.material.depthWrite = false;
            } else {
              child.material.transparent = false;
              child.material.opacity = 1.0;
              child.material.depthWrite = true;
            }
            child.material.needsUpdate = true;
          }
        });
      }
    }

    updateSelectionHighlightAndGizmo() {
      if (this.selectionBoxHelper && this.scene) {
        this.scene.remove(this.selectionBoxHelper);
        this.selectionBoxHelper = null;
      }
      const grp = this.furnitureGroups.find((g) => g.userData.itemId === this.selectedItemId) || null;
      if (grp && this.scene) {
        this.selectionBoxHelper = new THREE.BoxHelper(grp, 0x38bdf8);
        this.selectionBoxHelper.userData = { skipRaycast: true, hideForCapture: true };
        this.scene.add(this.selectionBoxHelper);
      }
      if (this.gizmo) {
        if (grp) {
          this.gizmo.attach(grp);
          this.applyGizmoMode(this.gizmoMode);
        } else {
          this.gizmo.detach();
        }
      }
      this.applyXRayVisuals();
    }

    applyGizmoMode(mode) {
      this.gizmoMode = mode === "rotate" ? "rotate" : "translate";
      document.querySelectorAll("#gizmo-mode-bar .seg-btn").forEach((b) => {
        b.classList.toggle("active", b.getAttribute("data-gizmo") === this.gizmoMode);
      });
      if (!this.gizmo) return;
      this.gizmo.setMode(this.gizmoMode);
      const selItem = this.getSelectedItem();
      if (this.gizmoMode === "translate") {
        this.gizmo.showX = true;
        this.gizmo.showY = this._isWallOrCeilingKind(selItem?.kind);
        this.gizmo.showZ = true;
      } else {
        this.gizmo.showX = false;
        this.gizmo.showY = true;
        this.gizmo.showZ = false;
      }
    }

    onGizmoObjectChanged() {
      if (!this.gizmo?.object || !this.layout3d) return;
      const grp = this.gizmo.object;
      const item = (this.layout3d.items || []).find((x) => x.id === grp.userData.itemId);
      if (!item) return;

      const W = Number(this.layout3d.width_m || 3.0);
      const L = Number(this.layout3d.length_m || 4.0);
      const H = Number(this.layout3d.height_m || 2.7);
      const fh = Number(item.h_m || 0.5);

      if (item.kind === "door") {
        grp.position.y = 0;
        item.elevation_m = 0;
        const snapped = this._snapDoorItemToWall(item, grp.position.x, grp.position.z);
        if (snapped) {
          grp.position.x = snapped.cx;
          grp.position.z = snapped.cz;
          grp.rotation.y = ((Number(item.rot_deg || 0)) * Math.PI) / 180.0;
        }
      } else {
        if (item.kind === "chandelier" || item.kind === "light_spot") {
          grp.position.y = Math.max(0.25, Math.min(Math.max(0.25, H - fh), grp.position.y));
          item.elevation_m = Number(grp.position.y.toFixed(2));
        } else if (this._isWallOrCeilingKind(item.kind)) {
          grp.position.y = Math.max(0.0, Math.min(Math.max(0.0, H - fh), grp.position.y));
          item.elevation_m = Number(grp.position.y.toFixed(2));
        } else {
          grp.position.y = item.kind === "rug" ? 0.004 : 0;
          item.elevation_m = 0;
        }

        item.rot_deg = Number((((grp.rotation.y * 180) / Math.PI) % 360).toFixed(1));
        const { hw, hd } = this._getEffectiveHalfExtents(item);
        let nx = Math.max(hw, Math.min(Math.max(hw, W - hw), grp.position.x));
        let nz = Math.max(hd, Math.min(Math.max(hd, L - hd), grp.position.z));
        if (this.wallSnapEnabled && !["rug", "chandelier", "light_spot"].includes(item.kind)) {
          const isWallDec = ["wall_art", "mirror", "curtains"].includes(item.kind);
          const snapThresh = isWallDec ? 0.35 : 0.14;
          const wallGap = isWallDec ? 0.015 : 0.02;
          if (nx - hw <= snapThresh) nx = hw + wallGap;
          else if (W - (nx + hw) <= snapThresh) nx = Math.max(hw, W - hw - wallGap);
          if (nz - hd <= snapThresh) nz = hd + wallGap;
          else if (L - (nz + hd) <= snapThresh) nz = Math.max(hd, L - hd - wallGap);
        }
        // Мягкое прилипание к центральным осевым линиям комнаты (особенно удобно для люстр/светильников)
        if (this.wallSnapEnabled) {
          const centerThresh = ["chandelier", "light_spot", "rug"].includes(item.kind) ? 0.16 : 0.10;
          if (Math.abs(nx - W * 0.5) <= centerThresh) nx = W * 0.5;
          if (Math.abs(nz - L * 0.5) <= centerThresh) nz = L * 0.5;
        }
        grp.position.x = nx;
        grp.position.z = nz;
        item.x_m = Number((grp.position.x - hw).toFixed(2));
        item.y_m = Number((grp.position.z - hd).toFixed(2));
      }

      this.updateWallDistanceRuler(item);
      if (this.selectionBoxHelper) this.selectionBoxHelper.update();
      if ($("insp-x")) $("insp-x").value = String(item.x_m);
      if ($("insp-y")) $("insp-y").value = String(item.y_m);
      if ($("insp-elev")) $("insp-elev").value = Number(item.elevation_m || 0).toFixed(2);
      if ($("insp-rot")) $("insp-rot").value = String(item.rot_deg);
      if (this.mode === "volumetric" && this.payload?.solid_3d?.is_layout_render) {
        $("vol-stale-render-pill")?.classList.remove("hidden");
      }
    }

    getSelectedItem() {
      if (!this.layout3d?.items) return null;
      return this.layout3d.items.find((it) => it.id === this.selectedItemId) || null;
    }

    findFreeSpawnSpot(fw, fd) {
      const W = Number(this.layout3d?.width_m || 3.0);
      const L = Number(this.layout3d?.length_m || 4.0);
      const existing = (this.layout3d?.items || []).filter((it) => it.kind !== "rug");

      const overlaps = (x, y) => {
        const pad = 0.08;
        return existing.some(
          (it) =>
            x < it.x_m + it.w_m + pad &&
            x + fw + pad > it.x_m &&
            y < it.y_m + it.d_m + pad &&
            y + fd + pad > it.y_m
        );
      };

      const maxX = Math.max(0.05, W - fw - 0.05);
      const maxY = Math.max(0.05, L - fd - 0.05);
      const cx = (W - fw) * 0.5;
      const cy = (L - fd) * 0.5;

      // Спиральный/сетчатый поиск свободного места от центра наружу
      const candidates = [[Math.max(0.05, Math.min(maxX, cx)), Math.max(0.05, Math.min(maxY, cy))]];
      for (let step = 0.25; step <= Math.max(W, L); step += 0.25) {
        for (let dx = -step; dx <= step; dx += 0.25) {
          for (let dy = -step; dy <= step; dy += 0.25) {
            const x = Math.max(0.05, Math.min(maxX, cx + dx));
            const y = Math.max(0.05, Math.min(maxY, cy + dy));
            candidates.push([x, y]);
          }
        }
      }
      for (const [x, y] of candidates) {
        if (!overlaps(x, y)) return [Number(x.toFixed(2)), Number(y.toFixed(2))];
      }
      const offset = (existing.length % 5) * 0.18;
      return [
        Number(Math.max(0.05, Math.min(maxX, 0.1 + offset)).toFixed(2)),
        Number(Math.max(0.05, Math.min(maxY, 0.1 + offset)).toFixed(2)),
      ];
    }

    addFurnitureFromTemplate(tpl) {
      if (!this.layout3d) return;
      this.pushLayoutSnapshot();
      const W = Number(this.layout3d.width_m || 3.0);
      const L = Number(this.layout3d.length_m || 4.0);
      const H = Number(this.layout3d.height_m || 2.7);
      const fw = Math.min(tpl.w_m, Math.max(0.35, W - 0.12));
      const fd = ["door", "wall_art", "mirror", "curtains", "wall_shelf", "wall_tv", "wall_sconce", "ac_unit", "radiator"].includes(tpl.kind)
        ? Number(tpl.d_m || 0.14)
        : Math.min(tpl.d_m, Math.max(0.35, L - 0.12));
      const [sx, sy] = ["rug", "chandelier", "light_spot", "track_light"].includes(tpl.kind)
        ? [Number(Math.max(0.05, (W - fw) / 2).toFixed(2)), Number(Math.max(0.05, (L - fd) / 2).toFixed(2))]
        : tpl.kind === "door"
        ? [Number(Math.max(0, (W - fw) / 2).toFixed(2)), Number(Math.max(0, L - fd).toFixed(2))]
        : ["curtains", "wall_art", "wall_tv", "wall_shelf", "wall_sconce", "ac_unit", "radiator"].includes(tpl.kind)
        ? [Number(Math.max(0.04, (W - fw) / 2).toFixed(2)), 0.02]
        : this.findFreeSpawnSpot(fw, fd);

      const spawnElev = ["chandelier", "light_spot", "track_light"].includes(tpl.kind)
        ? Number(Math.max(0.2, H - Number(tpl.h_m || 0.6)).toFixed(2))
        : tpl.kind === "ac_unit"
        ? Number(Math.max(1.8, H - 0.52).toFixed(2))
        : tpl.kind === "wall_tv"
        ? 1.05
        : tpl.kind === "wall_shelf"
        ? 1.45
        : tpl.kind === "wall_sconce"
        ? 1.55
        : tpl.kind === "radiator"
        ? 0.12
        : tpl.kind === "wall_art"
        ? 1.35
        : tpl.kind === "curtains"
        ? Number(Math.max(0, H - Number(tpl.h_m || 2.4) - 0.04).toFixed(2))
        : 0.0;

      const newId = `${tpl.kind}_${Date.now().toString(36)}`;
      const item = {
        id: newId,
        kind: tpl.kind,
        label: tpl.label,
        w_m: Number(fw.toFixed(2)),
        d_m: Number(fd.toFixed(2)),
        h_m: tpl.h_m,
        x_m: sx,
        y_m: sy,
        elevation_m: spawnElev,
        rot_deg: 0,
        color: tpl.color || "#64748b",
        ...(this._isLightKind(tpl.kind) ? { light_enabled: true, light_intensity: 1.35, light_color: "#ffe8c2" } : {}),
      };
      if (item.kind === "door") {
        this._snapDoorItemToWall(item, sx + fw * 0.5, sy + fd * 0.5);
      }
      this.layout3d.items.push(item);
      if (item.kind === "door") {
        this.updateRoomShellGeometry();
      }
      this.selectedItemId = newId;
      this.syncFurnitureMeshes();
      if (this.mode === "volumetric" && this.payload?.solid_3d?.is_layout_render) {
        $("vol-stale-render-pill")?.classList.remove("hidden");
      }
    }

    deleteItemById(itemId) {
      if (!this.layout3d?.items) return;
      this.pushLayoutSnapshot();
      this.layout3d.items = this.layout3d.items.filter((x) => x.id !== itemId);
      if (this.selectedItemId === itemId) {
        this.selectedItemId = this.layout3d.items[0]?.id || null;
      }
      this.syncFurnitureMeshes();
      if (this.mode === "volumetric" && this.payload?.solid_3d?.is_layout_render) {
        $("vol-stale-render-pill")?.classList.remove("hidden");
      }
    }

    renderConstructorItemsList() {
      const list = $("constructor-items-list");
      const cnt = $("constructor-items-count");
      if (!list || !this.layout3d) return;
      const items = this.layout3d.items || [];
      if (cnt) cnt.textContent = String(items.length);
      list.innerHTML = "";
      if (!items.length) {
        list.innerHTML = `<div style="font-size:12px; color:var(--text-muted);">Нет предметов — добавьте из палитры выше</div>`;
        return;
      }
      for (const it of items) {
        const row = document.createElement("div");
        row.className = "seed-item";
        if (it.id === this.selectedItemId) row.style.borderColor = "var(--accent)";
        row.innerHTML = `
          <div class="seed-item-meta" style="cursor:pointer;" data-pick-item>
            <b>${escapeHtml(it.label)}</b> <span style="color:var(--text-muted);">(${it.w_m}×${it.d_m}м)</span>
          </div>
          <button class="btn btn-sm btn-danger" type="button" data-remove-item title="Удалить предмет" aria-label="Удалить предмет">${window.UIKit?.icon ? window.UIKit.icon("trash") : "×"}</button>
        `;
        row.querySelector("[data-pick-item]").addEventListener("click", () => {
          this.selectedItemId = it.id;
          this.updateSelectionHighlightAndGizmo();
          this.renderItemInspector();
          this.renderConstructorItemsList();
        });
        row.querySelector("[data-remove-item]").addEventListener("click", () => this.deleteItemById(it.id));
        list.appendChild(row);
      }
    }

    renderItemInspector() {
      const host = $("layout-item-inspector");
      if (!host) return;
      const item = this.getSelectedItem();
      if (!item) {
        host.innerHTML = `<div style="font-size:12px; color:var(--text-muted);">Кликните по любому предмету мебели в 3D-комнате или выберите из списка ниже.</div>`;
        return;
      }

      host.innerHTML = `
        <div class="inline-row" style="justify-content:space-between; margin-bottom:8px; flex-wrap:wrap;">
          <b>${escapeHtml(item.label)}</b>
          <div class="inline-row">
            <button id="btn-item-rot-left" class="btn btn-sm" type="button">↺ -45°</button>
            <button id="btn-item-rot-right" class="btn btn-sm" type="button">↻ +45°</button>
            <button id="btn-item-del" class="btn btn-sm btn-danger" type="button">Удалить</button>
          </div>
        </div>
        <div class="form-grid-3">
          <div><label>X (м)</label><input id="insp-x" type="number" step="0.05" value="${item.x_m}" /></div>
          <div><label>Z (м)</label><input id="insp-y" type="number" step="0.05" value="${item.y_m}" /></div>
          <div><label>От пола (м)</label><input id="insp-elev" type="number" min="0" max="5" step="0.05" value="${Number(item.elevation_m || 0).toFixed(2)}" /></div>
          <div><label>Ширина</label><input id="insp-w" type="number" min="0.04" step="0.05" value="${item.w_m}" /></div>
          <div><label>Глубина</label><input id="insp-d" type="number" min="0.04" step="0.05" value="${item.d_m}" /></div>
          <div><label>Высота</label><input id="insp-h" type="number" min="0.02" step="0.05" value="${item.h_m}" /></div>
        </div>
        <div class="inline-row" style="gap:6px; margin-top:6px; align-items:center;">
          <label style="margin:0; font-size:11.5px; color:var(--text-muted);">Поворот°:</label>
          <input id="insp-rot" type="number" step="15" value="${item.rot_deg}" style="width:74px;" />
          ${(item.kind === "chandelier" || item.kind === "light_spot") ? '<button id="btn-snap-ceiling" class="btn btn-sm" type="button">Под потолок</button>' : ""}
        </div>
        ${this._isLightKind(item.kind) ? `
        <div style="margin-top:8px; padding-top:8px; border-top:1px solid rgba(148,163,184,0.2);">
          <div class="inline-row" style="justify-content:space-between; margin-bottom:6px; gap:6px;">
            <label class="radio-pill" style="font-size:12px;">
              <input id="insp-light-on" type="checkbox" ${item.light_enabled !== false ? "checked" : ""} />
              <span>Свет включён</span>
            </label>
            <input id="insp-light-col" type="color" value="${escapeHtml(item.light_color || "#ffe8c2")}" title="Цвет освещения" style="width:36px; height:26px; padding:0; border:none; background:none; cursor:pointer;" />
          </div>
          <div class="inline-row" style="gap:6px; align-items:center; margin-bottom:6px;">
            <label style="margin:0; font-size:11.5px; color:var(--text-muted);">Яркость:</label>
            <input id="insp-light-int" type="range" min="0" max="4" step="0.1" value="${Number(item.light_intensity ?? 1.25)}" style="flex:1;" />
            <span id="insp-light-int-val" style="font-size:11.5px; min-width:30px;">${Number(item.light_intensity ?? 1.25).toFixed(1)}</span>
          </div>
          <div class="inline-row" style="gap:4px; flex-wrap:wrap;">
            <button class="cat-pill" data-kelvin="#ffd9a0" type="button">2700K Тёплый</button>
            <button class="cat-pill" data-kelvin="#fff4e0" type="button">4000K Нейтр.</button>
            <button class="cat-pill" data-kelvin="#dceeff" type="button">6500K Холодн.</button>
          </div>
        </div>` : ""}
      `;

      const applyEdit = () => {
        const H = Number(this.layout3d?.height_m || 2.7);
        const minSpan = ["door", "wall_art", "mirror", "curtains"].includes(item.kind) ? 0.04 : 0.2;
        item.x_m = parseFloat($("insp-x").value) || 0;
        item.y_m = parseFloat($("insp-y").value) || 0;
        item.rot_deg = parseFloat($("insp-rot").value) || 0;
        item.w_m = Math.max(minSpan, parseFloat($("insp-w").value) || item.w_m);
        item.d_m = Math.max(minSpan, parseFloat($("insp-d").value) || item.d_m);
        item.h_m = Math.max(0.02, parseFloat($("insp-h").value) || item.h_m);
        item.elevation_m = Math.max(0, Math.min(Math.max(0, H - item.h_m), parseFloat($("insp-elev")?.value) || 0));
        if (item.kind === "door") {
          this._snapDoorItemToWall(item);
          this.updateRoomShellGeometry();
        }
        this.syncFurnitureMeshes();
      };
      ["insp-x", "insp-y", "insp-elev", "insp-rot", "insp-w", "insp-d", "insp-h"].forEach((id) => {
        $(id)?.addEventListener("change", applyEdit);
      });
      $("btn-snap-ceiling")?.addEventListener("click", () => {
        const H = Number(this.layout3d?.height_m || 2.7);
        item.elevation_m = Number(Math.max(0.2, H - Number(item.h_m || 0.5)).toFixed(2));
        this.syncFurnitureMeshes();
      });
      $("btn-item-rot-left")?.addEventListener("click", () => {
        item.rot_deg = (Number(item.rot_deg || 0) - 45) % 360;
        this.syncFurnitureMeshes();
      });
      $("btn-item-rot-right")?.addEventListener("click", () => {
        item.rot_deg = (Number(item.rot_deg || 0) + 45) % 360;
        this.syncFurnitureMeshes();
      });
      $("btn-item-del")?.addEventListener("click", () => this.deleteItemById(item.id));
      const updateLiveLight = () => {
        const grp = this.furnitureGroups.find((g) => g.userData.itemId === item.id);
        const on = Boolean($("insp-light-on")?.checked);
        const inten = parseFloat($("insp-light-int")?.value ?? "1.2") || 0;
        const colHex = $("insp-light-col")?.value || "#ffe8c2";
        item.light_enabled = on;
        item.light_intensity = inten;
        item.light_color = colHex;
        if ($("insp-light-int-val")) $("insp-light-int-val").textContent = inten.toFixed(1);
        if (grp?.userData?.dynamicLight) {
          grp.userData.dynamicLight.color = new THREE.Color(colHex);
          grp.userData.dynamicLight.intensity = on ? inten * this.sceneBrightness : 0;
        }
        grp?.traverse((ch) => {
          if (ch.isMesh && ch.material?.emissive) {
            const pn = (ch.name || ch.parent?.name || "").toLowerCase();
            if (pn.includes("cushion") || ["light_spot", "lamp", "arc_lamp"].includes(item.kind)) {
              ch.material.emissive = new THREE.Color(colHex);
              ch.material.emissiveIntensity = on ? Math.min(0.85, 0.22 * inten) : 0.0;
            }
          }
        });
      };
      $("insp-light-on")?.addEventListener("change", updateLiveLight);
      $("insp-light-int")?.addEventListener("input", updateLiveLight);
      $("insp-light-col")?.addEventListener("input", updateLiveLight);
      host.querySelectorAll("[data-kelvin]").forEach((kb) => {
        kb.addEventListener("click", () => {
          if ($("insp-light-col")) $("insp-light-col").value = kb.getAttribute("data-kelvin");
          updateLiveLight();
        });
      });
    }

    setConstructorCameraPreset(preset) {
      if (!this.layout3d || !this.camera) return;
      const W = Number(this.layout3d.width_m || 3.0);
      const L = Number(this.layout3d.length_m || 4.0);
      const H = Number(this.layout3d.height_m || 2.7);
      const target = new THREE.Vector3(W / 2, H * 0.35, L / 2);

      if (preset === "overhead") {
        this.camera.position.set(W / 2, Math.max(W, L) * 1.35 + 1.6, L * 0.65);
        target.set(W / 2, 0.2, L / 2);
      } else if (preset === "door") {
        const doorItem = (this.layout3d.items || []).find((it) => it.kind === "door");
        const eyeY = Math.min(H - 0.35, 1.45);
        if (doorItem) {
          const { hw, hd } = this._getEffectiveHalfExtents(doorItem);
          const dcx = Number(doorItem.x_m || 0) + hw;
          const dcz = Number(doorItem.y_m || 0) + hd;
          // Ставим камеру от реальной перетащенной двери внутрь комнаты с небольшим отступом
          const dMin = Math.min(dcz, L - dcz, dcx, W - dcx);
          if (dMin === dcz) this.camera.position.set(dcx, eyeY, Math.min(L - 0.3, dcz + 0.28));
          else if (dMin === L - dcz) this.camera.position.set(dcx, eyeY, Math.max(0.3, dcz - 0.28));
          else if (dMin === dcx) this.camera.position.set(Math.min(W - 0.3, dcx + 0.28), eyeY, dcz);
          else this.camera.position.set(Math.max(0.3, dcx - 0.28), eyeY, dcz);
        } else {
          const doorLow = (this.layout3d.door_wall || "").toLowerCase();
          if (doorLow.includes("север") || doorLow.includes("сверх")) {
            this.camera.position.set(W / 2, eyeY, 0.32);
          } else if (doorLow.includes("запад") || doorLow.includes("слев")) {
            this.camera.position.set(0.32, eyeY, L / 2);
          } else if (doorLow.includes("восток") || doorLow.includes("справ")) {
            this.camera.position.set(W - 0.32, eyeY, L / 2);
          } else {
            this.camera.position.set(W / 2, eyeY, Math.max(0.4, L - 0.32));
          }
        }
      } else {
        this.camera.position.set(Math.max(0.28, W * 0.14), Math.min(H - 0.35, 1.48), Math.max(0.45, L - 0.35));
      }

      if (this.orbit) {
        this.orbit.target.copy(target);
        this.orbit.update();
      } else {
        this.camera.lookAt(target);
      }
    }

    setTopDownCamera() {
      if (this.mode === "constructor") {
        this.setConstructorCameraPreset("overhead");
      } else {
        const dims = this.payload?.room_dims || { width_m: 3.0, length_m: 4.0 };
        this.camPos.set(0, Math.max(dims.width_m, dims.length_m) * 1.15 + 1.2, 0.25);
        this.yaw = 0;
        this.pitch = -1.15;
      }
    }

    resetCamera() {
      if (this.mode === "constructor") {
        this.setConstructorCameraPreset("corner");
      } else {
        this.focusVolumetricView(this.activeViewIdx);
      }
    }

    // ====================================================================
    // СЪЁМКА ТОЧНЫХ DEPTH + NORMAL + PREVIEW КАРТ ИЗ .GLB СЦЕНЫ ДЛЯ AI
    // ====================================================================
    isCameraInsideRoom(margin = 0.05) {
      if (!this.camera || !this.layout3d) return false;
      const W = Number(this.layout3d.width_m || 3.0);
      const L = Number(this.layout3d.length_m || 4.0);
      const H = Number(this.layout3d.height_m || 2.7);
      const p = this.camera.position;
      return p.x > margin && p.x < W - margin && p.z > margin && p.z < L - margin && p.y > 0.2 && p.y < H - margin;
    }

    computeCaptureDepthRange() {
      const W = Number(this.layout3d?.width_m || 3.0);
      const L = Number(this.layout3d?.length_m || 4.0);
      const H = Number(this.layout3d?.height_m || 2.7);
      const cam = this.camera.position;
      const pts = [];
      for (const x of [0, W]) for (const y of [0, H]) for (const z of [0, L]) pts.push(new THREE.Vector3(x, y, z));
      for (const it of this.layout3d?.items || []) {
        const x0 = Number(it.x_m || 0), z0 = Number(it.y_m || 0);
        const x1 = x0 + Number(it.w_m || 0.5), z1 = z0 + Number(it.d_m || 0.5);
        const y1 = Number(it.h_m || 0.8);
        for (const x of [x0, x1]) for (const y of [0, y1]) for (const z of [z0, z1]) pts.push(new THREE.Vector3(x, y, z));
      }
      const dists = pts.map((p) => cam.distanceTo(p));
      const inside = this.isCameraInsideRoom(0.0);
      const near = inside ? 0.2 : Math.max(0.1, Math.min(...dists) * 0.8);
      const far = Math.max(near + 1.0, Math.max(...dists) * 1.03);
      return { near, far };
    }

    /**
     * Выбирает лучшую незаслонённую мебелью точку съёмки на уровне глаз (от двери или из свободного угла),
     * чтобы шкаф или высокий предмет не перекрывал полкадра при автоматическом захвате сверху.
     */
    _pickBestInteriorCameraSpot() {
      const W = Number(this.layout3d?.width_m || 3.0);
      const L = Number(this.layout3d?.length_m || 4.0);
      const H = Number(this.layout3d?.height_m || 2.7);
      const eyeY = Math.min(H - 0.35, 1.48);
      const doorLow = (this.layout3d?.door_wall || "").toLowerCase();

      const doorPos = doorLow.includes("север") || doorLow.includes("сверх")
        ? new THREE.Vector3(W / 2, eyeY, 0.28)
        : doorLow.includes("запад") || doorLow.includes("слев")
        ? new THREE.Vector3(0.28, eyeY, L / 2)
        : doorLow.includes("восток") || doorLow.includes("справ")
        ? new THREE.Vector3(W - 0.28, eyeY, L / 2)
        : new THREE.Vector3(W / 2, eyeY, Math.max(0.35, L - 0.28));

      const candidates = [
        { pos: doorPos, look: new THREE.Vector3(W / 2, 0.85, L / 2) },
        { pos: new THREE.Vector3(Math.max(0.28, W * 0.14), eyeY, Math.max(0.42, L - 0.32)), look: new THREE.Vector3(W * 0.55, 0.85, L * 0.42) },
        { pos: new THREE.Vector3(Math.min(W - 0.28, W * 0.86), eyeY, Math.max(0.42, L - 0.32)), look: new THREE.Vector3(W * 0.45, 0.85, L * 0.42) },
        { pos: new THREE.Vector3(Math.max(0.28, W * 0.14), eyeY, Math.min(L - 0.42, 0.32)), look: new THREE.Vector3(W * 0.55, 0.85, L * 0.58) },
        { pos: new THREE.Vector3(Math.min(W - 0.28, W * 0.86), eyeY, Math.min(L - 0.42, 0.32)), look: new THREE.Vector3(W * 0.45, 0.85, L * 0.58) },
      ];

      const items = this.layout3d?.items || [];
      let best = candidates[0];
      let bestScore = -1e9;

      for (const cand of candidates) {
        let minClearance = 99;
        let visibleCount = 0;
        const dirMain = cand.look.clone().sub(cand.pos).normalize();

        for (const it of items) {
          const ix = Number(it.x_m || 0) + Number(it.w_m || 0.5) * 0.5;
          const iz = Number(it.y_m || 0) + Number(it.d_m || 0.5) * 0.5;
          const ih = Number(it.h_m || 0.8);
          const dx = ix - cand.pos.x;
          const dz = iz - cand.pos.z;
          const distXZ = Math.hypot(dx, dz);
          // Штрафуем, если высокий предмет (шкаф/стеллаж > 1.2м) стоит ближе 1.35м перед камерой
          if (ih > 1.15 && distXZ < 1.35) {
            minClearance = Math.min(minClearance, distXZ);
          }
          // Проверяем, внутри ли угла обзора камеры (~78°)
          const toIt = new THREE.Vector3(dx, Math.min(eyeY, ih * 0.6) - cand.pos.y, dz).normalize();
          if (toIt.dot(dirMain) > 0.38) {
            visibleCount += 1;
          }
        }
        // Дополнительно проверяем центральный луч Three.js на упор в стенку шкафа вплотную (< 1.1м)
        this.raycaster.set(cand.pos, dirMain);
        const hits = this.furnitureGroups.length ? this.raycaster.intersectObjects(this.furnitureGroups, true) : [];
        if (hits.length && hits[0].distance < 1.1) {
          minClearance = Math.min(minClearance, hits[0].distance);
        }

        const blockedPenalty = minClearance < 1.15 ? -100 * (1.15 - minClearance) : 0;
        const score = visibleCount * 10 + blockedPenalty;
        if (score > bestScore) {
          bestScore = score;
          best = cand;
        }
      }
      return best;
    }

    _withFrozenOrbit(fn) {
      const savedPos = this.camera.position.clone();
      const savedQuat = this.camera.quaternion.clone();
      const savedFov = this.camera.fov;
      const savedTarget = this.orbit ? this.orbit.target.clone() : null;
      const savedEnabled = this.orbit ? this.orbit.enabled : true;
      const savedDamping = this.orbit ? this.orbit.enableDamping : true;
      if (this.orbit) {
        this.orbit.enabled = false;
        this.orbit.enableDamping = false;
      }
      try {
        return fn();
      } finally {
        this.camera.fov = savedFov;
        this.camera.position.copy(savedPos);
        this.camera.quaternion.copy(savedQuat);
        this.camera.updateProjectionMatrix();
        if (this.orbit) {
          if (savedTarget) this.orbit.target.copy(savedTarget);
          this.orbit.enabled = savedEnabled;
          this.orbit.enableDamping = savedDamping;
          this.orbit.update();
        }
      }
    }

    getOpticsConfig() {
      const focalMm = Number($("optics-focal-select")?.value || 24);
      const fovDeg = Number($("optics-fov-range")?.value || 66);
      const aperture = String($("optics-aperture-select")?.value || "f/4");
      const heightM = Number($("optics-height-range")?.value || 1.45);
      const verticalsLock = $("optics-verticals-lock") ? Boolean($("optics-verticals-lock").checked) : true;
      return { focal_mm: focalMm, fov_deg: fovDeg, aperture, height_m: heightM, verticals_lock: verticalsLock };
    }

    rotateCameraInPlace(deltaYawRad, deltaPitchRad = 0) {
      if (!this.camera) return;
      const lockHorizon = Boolean($("cam-lock-horizon")?.checked);
      const savedPos = this.camera.position.clone();
      const euler = new THREE.Euler(0, 0, 0, "YXZ");
      euler.setFromQuaternion(this.camera.quaternion, "YXZ");
      euler.y += Number(deltaYawRad || 0);
      if (lockHorizon) {
        euler.x = 0;
      } else {
        euler.x = Math.max(-1.15, Math.min(1.15, euler.x + Number(deltaPitchRad || 0)));
      }
      euler.z = 0;
      this.camera.quaternion.setFromEuler(euler);
      this.camera.position.copy(savedPos);
      if (this.orbit) {
        const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(this.camera.quaternion);
        this.orbit.target.copy(savedPos).addScaledVector(fwd, 2.2);
      }
      this.camera.updateMatrixWorld(true);
    }

    nudgeCameraForCleanCanny() {
      if (!this.camera || !this.layout3d) return false;
      const W = Number(this.layout3d.width_m || 3.2);
      const L = Number(this.layout3d.length_m || 4.2);
      const H = Number(this.layout3d.height_m || 2.7);
      let nudged = false;
      const pad = 0.28;
      const nx = Math.max(pad, Math.min(W - pad, this.camera.position.x));
      const nz = Math.max(pad, Math.min(L - pad, this.camera.position.z));
      const ny = Math.max(0.85, Math.min(H - 0.35, this.camera.position.y));
      if (Math.hypot(nx - this.camera.position.x, ny - this.camera.position.y, nz - this.camera.position.z) > 0.02) {
        this.camera.position.set(nx, ny, nz);
        nudged = true;
      }
      const euler = new THREE.Euler(0, 0, 0, "YXZ");
      euler.setFromQuaternion(this.camera.quaternion, "YXZ");
      const maxPitch = 0.28; // ~16 deg
      if (Math.abs(euler.x) > maxPitch) {
        euler.x = Math.sign(euler.x) * 0.14;
        euler.z = 0;
        this.camera.quaternion.setFromEuler(euler);
        nudged = true;
      }
      if (nudged) this.camera.updateMatrixWorld(true);
      return nudged;
    }

    captureFourCornersForLayout(widthPx, heightPx) {
      if (!this.camera || !this.layout3d) return null;
      const W = Number(this.layout3d.width_m || 3.2);
      const L = Number(this.layout3d.length_m || 4.2);
      const H = Number(this.layout3d.height_m || 2.7);
      const opt = this.getOpticsConfig();
      const eyeY = Math.max(0.7, Math.min(H - 0.35, opt.height_m || 1.45));
      const poly = this._getEffectiveRoomPolygon();
      let cx = 0, cz = 0;
      for (const p of poly) { cx += p[0]; cz += p[1]; }
      cx /= Math.max(1, poly.length);
      cz /= Math.max(1, poly.length);
      const lookCenter = new THREE.Vector3(cx, Math.max(0.75, eyeY - 0.08), cz);

      // Выбираем 4 наиболее удалённых угла (работает и для прямоугольника, и для сложного полигона)
      let corners = [];
      if (poly.length === 4) {
        corners = poly;
      } else {
        const sorted = [...poly].sort((a, b) => Math.hypot(b[0] - cx, b[1] - cz) - Math.hypot(a[0] - cx, a[1] - cz));
        corners = sorted.slice(0, 4);
      }
      const autoCorrect = Boolean($("layout-cam-autocorrect")?.checked);

      return this._withFrozenOrbit(() => {
        this.camera.fov = Math.max(35, Math.min(100, opt.fov_deg || 66));
        this.camera.updateProjectionMatrix();
        const shots = [];
        for (let i = 0; i < Math.min(4, corners.length); i += 1) {
          const [vx, vz] = corners[i];
          const cVec = new THREE.Vector3(vx, eyeY, vz);
          const pos = cVec.clone().lerp(lookCenter, 0.20);
          pos.y = eyeY;
          this.camera.position.copy(pos);
          this.camera.lookAt(lookCenter);
          this.camera.updateMatrixWorld(true);
          if (autoCorrect) this.nudgeCameraForCleanCanny();
          const caps = this.captureControlMapsForAI(widthPx, heightPx) || {};
          const pose = this.getCameraPose();
          shots.push({
            angle_deg: Number((((Number(pose.yaw_deg || 0) % 360) + 360) % 360).toFixed(1)),
            fov_v_deg: Number(this.camera.fov),
            caps,
            pose,
          });
        }
        return {
          primary: shots[0],
          extra_views: shots.slice(1).map((s) => ({
            angle_deg: s.angle_deg,
            fov_v_deg: s.fov_v_deg,
            camera_pose: s.pose,
            ...s.caps,
          })),
        };
      });
    }

    /**
     * Снимает карты Depth/Normal для AI:
     *   - topdown: с текущей верхней позиции камеры;
     *   - camMode === "current": строго с текущей позиции камеры пользователя (с опциональной автокоррекцией для Canny);
     *   - camMode === "optimal": из лучшей незаслонённой точки внутри/у входной стены.
     */
    captureForLayoutRender(widthPx, heightPx) {
      const topdown = Boolean($("layout-topdown-render")?.checked);
      const camMode = document.querySelector('input[name="layout-cam-mode"]:checked')?.value || "optimal";
      const autoCorrect = Boolean($("layout-cam-autocorrect")?.checked) && !topdown;
      const doCapture = () => ({
        caps: this.captureControlMapsForAI(widthPx, heightPx) || {},
        pose: this.getCameraPose(),
      });
      if (topdown || camMode === "current" || this.isCameraInsideRoom()) {
        if (!autoCorrect) {
          const r = doCapture();
          return { ...r, autoCamera: false, autoCorrected: false, topdown, camMode };
        }
        return this._withFrozenOrbit(() => {
          const nudged = this.nudgeCameraForCleanCanny();
          const r = doCapture();
          return { ...r, autoCamera: false, autoCorrected: nudged, topdown, camMode };
        });
      }
      return this._withFrozenOrbit(() => {
        const spot = this._pickBestInteriorCameraSpot();
        this.camera.position.copy(spot.pos);
        this.camera.lookAt(spot.look);
        this.camera.updateMatrixWorld(true);
        const nudged = autoCorrect ? this.nudgeCameraForCleanCanny() : false;
        const r = doCapture();
        return { ...r, autoCamera: true, autoCorrected: nudged, topdown, camMode };
      });
    }

    /**
     * Снимает 4 широкоугольных диагональных кадра из 4 чистых приугловых точек комнаты
     * с автоматическим смещением к центру от мебели и отключённым дэмпингом OrbitControls
     * (ни один кадр не застревает внутри дивана или шкафа и перекрывает все 4 стены/двери).
     */
    captureCircular360ForLayout(widthPx, heightPx) {
      if (!this.camera || !this.layout3d) return null;
      const W = Number(this.layout3d.width_m || 3.0);
      const L = Number(this.layout3d.length_m || 4.0);
      const H = Number(this.layout3d.height_m || 2.7);
      const eyeY = Math.min(H - 0.35, 1.44);
      const m = Math.min(0.42, Math.min(W, L) * 0.16);
      const center = new THREE.Vector3(W * 0.5, eyeY, L * 0.5);

      const isInsideFurniture = (px, pz, pad = 0.34) => {
        for (const it of this.layout3d.items || []) {
          if (it.kind === "rug" || it.kind === "chandelier" || it.kind === "door") continue;
          const { hw, hd } = this._getEffectiveHalfExtents(it);
          const ix = Number(it.x_m || 0) + hw;
          const iz = Number(it.y_m || 0) + hd;
          if (Math.abs(px - ix) < hw + pad && Math.abs(pz - iz) < hd + pad) return true;
        }
        return false;
      };

      const rayClearance = (pos, dir) => {
        this.raycaster.set(pos, dir.clone().normalize());
        const hits = this.furnitureGroups.length ? this.raycaster.intersectObjects(this.furnitureGroups, true) : [];
        return hits.length ? hits[0].distance : 99.0;
      };

      const highY = Math.min(H - 0.35, 1.82);
      const cornerSpecs = [
        { angle_deg: 325, fov: 68, pos: new THREE.Vector3(m, eyeY, Math.max(m + 0.3, L - m)), look: new THREE.Vector3(W * 0.58, eyeY - 0.12, L * 0.36) },
        { angle_deg: 35,  fov: 68, pos: new THREE.Vector3(Math.max(m + 0.3, W - m), eyeY, Math.max(m + 0.3, L - m)), look: new THREE.Vector3(W * 0.42, eyeY - 0.12, L * 0.36) },
        { angle_deg: 145, fov: 68, pos: new THREE.Vector3(Math.max(m + 0.3, W - m), eyeY, m), look: new THREE.Vector3(W * 0.42, eyeY - 0.12, L * 0.64) },
        { angle_deg: 215, fov: 68, pos: new THREE.Vector3(m, eyeY, m), look: new THREE.Vector3(W * 0.58, eyeY - 0.12, L * 0.64) },
        { angle_deg: 180, fov: 74, pos: new THREE.Vector3(W * 0.5, highY, m), look: new THREE.Vector3(W * 0.5, eyeY - 0.08, Math.max(m + 0.3, L - m)) },
        { angle_deg: 0,   fov: 74, pos: new THREE.Vector3(W * 0.5, highY, Math.max(m + 0.3, L - m)), look: new THREE.Vector3(W * 0.5, eyeY - 0.08, m) },
      ];

      return this._withFrozenOrbit(() => {
        const shots = [];

        for (const sp of cornerSpecs) {
          this.camera.fov = Number(sp.fov || 68);
          this.camera.updateProjectionMatrix();
          let chosenPos = sp.pos.clone();
          const baseDir = sp.look.clone().sub(chosenPos);
          if (isInsideFurniture(chosenPos.x, chosenPos.z, 0.34) || rayClearance(chosenPos, baseDir) < 1.05) {
            let bestPos = chosenPos.clone();
            let bestScore = -1e9;
            for (const t of [0.14, 0.28, 0.42, 0.56]) {
              const cand = sp.pos.clone().lerp(center, t);
              const d = sp.look.clone().sub(cand);
              const clr = rayClearance(cand, d);
              const inside = isInsideFurniture(cand.x, cand.z, 0.28);
              const score = (inside ? -100 : 0) + Math.min(2.2, clr);
              if (!inside && clr >= 1.05) {
                bestPos = cand;
                break;
              }
              if (score > bestScore) {
                bestScore = score;
                bestPos = cand;
              }
            }
            chosenPos = bestPos;
          }
          this.camera.position.copy(chosenPos);
          this.camera.lookAt(sp.look);
          this.camera.updateMatrixWorld(true);
          const caps = this.captureControlMapsForAI(widthPx, heightPx) || {};
          const pose = this.getCameraPose();
          const realAngleDeg = Number((((Number(pose.yaw_deg || 0) % 360) + 360) % 360).toFixed(1));
          shots.push({ angle_deg: realAngleDeg, fov_v_deg: Number(sp.fov || 68), caps, pose });
        }

        return {
          primary: shots[0],
          extra_views: shots.slice(1).map((s) => ({
            angle_deg: s.angle_deg,
            fov_v_deg: s.fov_v_deg,
            camera_pose: s.pose,
            ...s.caps,
          })),
        };
      });
    }

    buildPanorama360Scene(panoUrl) {
      const ctx = this.createRendererHost();
      if (!ctx || !panoUrl) return;
      const { renderer, scene, camera } = ctx;
      this.panorama360Url = String(panoUrl);
      this.activeEngineMode = "panorama360";
      this.volBounds = null;

      renderer.toneMapping = THREE.NoToneMapping;
      renderer.toneMappingExposure = 1.0;
      renderer.shadowMap.enabled = false;
      scene.background = new THREE.Color("#0b1220");

      this.camPos.set(0, 0, 0);
      this.yaw = 0.0;
      this.pitch = 0.0;
      this.volFov = 72.0;
      camera.fov = this.volFov;
      camera.position.set(0, 0, 0);
      camera.updateProjectionMatrix();

      const sphereGeo = new THREE.SphereGeometry(18, 64, 40);
      sphereGeo.scale(-1, 1, 1);
      const effUrl =
        this.apiBaseProvider && !this.panorama360Url.startsWith("data:") && !this.panorama360Url.startsWith("http")
          ? this.apiBaseProvider(this.panorama360Url)
          : this.panorama360Url;
      const loader = new THREE.TextureLoader();
      loader.setCrossOrigin("anonymous");
      const tex = loader.load(effUrl, () => {
        if (this.renderer && this.scene === scene && this.camera === camera) {
          this.renderer.render(scene, camera);
        }
      });
      tex.minFilter = THREE.LinearMipmapLinearFilter;
      tex.magFilter = THREE.LinearFilter;
      tex.generateMipmaps = true;
      tex.wrapS = THREE.RepeatWrapping;
      tex.wrapT = THREE.ClampToEdgeWrapping;
      tex.encoding = THREE.LinearEncoding;
      if (renderer.capabilities?.getMaxAnisotropy) {
        tex.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
      }
      const sphereMat = new THREE.MeshBasicMaterial({ map: tex, color: 0xffffff });
      const sphereMesh = new THREE.Mesh(sphereGeo, sphereMat);
      // Совмещаем u=0.5 панорамы (взгляд -Z / север) с нулевым углом yaw камеры
      sphereMesh.rotation.y = Math.PI * 0.5;
      scene.add(sphereMesh);

      const meta = $("scene3d-meta");
      if (meta) {
        meta.textContent = "[360° Фотореал-тур] Бесшовная сфера: зажмите мышь или палец для осмотра на 360°, колесо мыши — зум.";
      }
      const panoBtn = $("btn-mode-pano360");
      if (panoBtn) {
        panoBtn.classList.remove("hidden");
        panoBtn.disabled = false;
      }
      const panoDl = $("btn-download-pano360");
      if (panoDl) {
        panoDl.classList.remove("hidden");
        panoDl.href = effUrl;
      }
      this.bindCanvasInteraction(renderer.domElement);
      renderer.domElement.addEventListener(
        "wheel",
        (ev) => {
          if (this.mode !== "panorama360" || !this.camera) return;
          ev.preventDefault();
          this.volFov = Math.max(38, Math.min(88, this.volFov + ev.deltaY * 0.03));
          this.camera.fov = this.volFov;
          this.camera.updateProjectionMatrix();
        },
        { passive: false }
      );
    }

    _pickBest360CenterSpot() {
      const W = Math.max(1.8, Number(this.layout3d?.width_m || 3.2));
      const L = Math.max(1.8, Number(this.layout3d?.length_m || 4.2));
      const H = Math.max(2.0, Number(this.layout3d?.height_m || 2.7));
      const eyeY = Math.min(H - 0.35, 1.48);
      const wallMargin = Math.min(0.85, Math.min(W, L) * 0.28);

      const hitsTallFurniture = (px, pz, pad = 0.28) => {
        for (const it of this.layout3d?.items || []) {
          const kind = String(it.kind || "");
          if (kind === "rug" || kind === "chandelier" || kind === "light_spot" || kind === "wall_art" || kind === "door") continue;
          const eh = Number(it.h_m || 0.8);
          if (eh < 0.6) continue;
          const { hw, hd } = this._getEffectiveHalfExtents(it);
          const ix = Number(it.x_m || 0) + hw;
          const iz = Number(it.y_m || 0) + hd;
          if (Math.abs(px - ix) < hw + pad && Math.abs(pz - iz) < hd + pad) return true;
        }
        return false;
      };

      const distToWall = (px, pz) => Math.min(px, W - px, pz, L - pz);
      const candidates = [];
      for (const fx of [0.5, 0.42, 0.58, 0.34, 0.66]) {
        for (const fz of [0.5, 0.42, 0.58, 0.34, 0.66]) {
          const px = W * fx;
          const pz = L * fz;
          const dWall = distToWall(px, pz);
          if (dWall < wallMargin * 0.72) continue;
          const blocked = hitsTallFurniture(px, pz, 0.28);
          const dCenter = Math.hypot(px - W * 0.5, pz - L * 0.5);
          const score = (blocked ? -100 : 0) + dWall * 2.0 - dCenter * 1.4;
          candidates.push({ pos: new THREE.Vector3(px, eyeY, pz), score });
        }
      }
      candidates.sort((a, b) => b.score - a.score);
      return candidates.length ? candidates[0].pos : new THREE.Vector3(W * 0.5, eyeY, L * 0.5);
    }

    captureCubemapFor360(faceSize = 512) {
      if (!this.layout3d) return null;
      // Всегда снимаем кубмап именно со сцены конструктора (.glb), а не с текущей сферы/обзора
      if (this.activeEngineMode !== "constructor" || !this.renderer || !this.scene || !this.camera) {
        this.ensureConstructorScene(false);
      }
      if (!this.renderer || !this.scene || !this.camera) {
        return null;
      }
      const eye = this._pickBest360CenterSpot();

      // Точные 6 ортогональных граней Three.js, совпадающие с _CUBEMAP_FACE_BASIS на бэкенде
      const faceSpecs = [
        { key: "px", dir: [1, 0, 0], up: [0, 1, 0] },
        { key: "nx", dir: [-1, 0, 0], up: [0, 1, 0] },
        { key: "py", dir: [0, 1, 0], up: [0, 0, 1] },
        { key: "ny", dir: [0, -1, 0], up: [0, 0, -1] },
        { key: "pz", dir: [0, 0, 1], up: [0, 1, 0] },
        { key: "nz", dir: [0, 0, -1], up: [0, 1, 0] },
      ];

      return this._withFrozenOrbit(() => {
        const dom = this.renderer.domElement;
        const oldCssW = dom.style.width;
        const oldCssH = dom.style.height;
        const oldBg = this.scene.background;
        const oldXray = this.xrayEnabled;
        if (oldXray && this.mode === "constructor") {
          this.xrayEnabled = false;
          this.applyXRayVisuals();
        }
        const hiddenList = [];
        this.scene.traverse((obj) => {
          if (obj.userData?.hideForCapture && obj.visible) {
            obj.visible = false;
            hiddenList.push(obj);
          }
        });
        if (this.renderWallsGroup) this.renderWallsGroup.visible = true;
        if (this.gizmo) this.gizmo.visible = false;

        this.renderer.setSize(faceSize, faceSize, false);
        const cubeCam = new THREE.PerspectiveCamera(90, 1.0, 0.08, 26.0);
        cubeCam.position.copy(eye);

        const previewFaces = {};
        const worldDepthFaces = {};

        for (const fs of faceSpecs) {
          cubeCam.up.set(fs.up[0], fs.up[1], fs.up[2]);
          cubeCam.lookAt(eye.x + fs.dir[0], eye.y + fs.dir[1], eye.z + fs.dir[2]);
          cubeCam.updateMatrixWorld(true);
          this.scene.overrideMaterial = null;
          this.scene.background = oldBg;
          this.renderer.render(this.scene, cubeCam);
          previewFaces[fs.key] = dom.toDataURL("image/png");
        }

        const wdMat = createWorldDistanceDepthMaterial(eye, 24.0);
        this.scene.overrideMaterial = wdMat;
        this.scene.background = new THREE.Color(0xffffff);
        for (const fs of faceSpecs) {
          cubeCam.up.set(fs.up[0], fs.up[1], fs.up[2]);
          cubeCam.lookAt(eye.x + fs.dir[0], eye.y + fs.dir[1], eye.z + fs.dir[2]);
          cubeCam.updateMatrixWorld(true);
          this.renderer.render(this.scene, cubeCam);
          worldDepthFaces[fs.key] = dom.toDataURL("image/png");
        }
        wdMat.dispose();

        this.scene.overrideMaterial = null;
        this.scene.background = oldBg;
        if (this.renderWallsGroup) this.renderWallsGroup.visible = false;
        if (this.gizmo) this.gizmo.visible = true;
        for (const obj of hiddenList) obj.visible = true;
        if (oldXray && this.mode === "constructor") {
          this.xrayEnabled = true;
          this.applyXRayVisuals();
        }
        const host = $("scene3d-canvas-host");
        this.renderer.setSize(host?.clientWidth || 720, host?.clientHeight || 540, false);
        dom.style.width = oldCssW;
        dom.style.height = oldCssH;
        this.renderer.render(this.scene, this.camera);

        return {
          camera_pose: { x_m: Number(eye.x.toFixed(3)), y_m: Number(eye.y.toFixed(3)), z_m: Number(eye.z.toFixed(3)), yaw_deg: 0, pitch_deg: 0, fov_deg: 72 },
          cubemap_preview_b64: previewFaces,
          cubemap_world_depth_b64: worldDepthFaces,
        };
      });
    }

    captureControlMapsForAI(widthPx = 768, heightPx = 512) {
      if (!this.renderer || !this.scene || !this.camera || !this.layout3d) {
        return null;
      }
      const dom = this.renderer.domElement;
      const oldCssW = dom.style.width;
      const oldCssH = dom.style.height;
      const oldAspect = this.camera.aspect;
      const oldXray = this.xrayEnabled;
      const oldBg = this.scene.background ? this.scene.background.clone() : new THREE.Color("#0f172a");

      const hiddenList = [];
      this.scene.traverse((obj) => {
        if ((obj.userData?.hideForCapture || obj === this.selectionBoxHelper || obj === this.volSelectionBoxHelper) && obj.visible) {
          obj.visible = false;
          hiddenList.push(obj);
        }
      });
      if (this.gizmo) this.gizmo.visible = false;
      if (this.renderWallsGroup) this.renderWallsGroup.visible = true;
      if (oldXray && this.mode === "constructor") {
        this.xrayEnabled = false;
        this.applyXRayVisuals();
      }

      this.renderer.setSize(widthPx, heightPx, false);
      this.camera.aspect = widthPx / heightPx;
      this.camera.updateProjectionMatrix();

      // 1. Shaded preview
      this.scene.overrideMaterial = null;
      this.renderer.render(this.scene, this.camera);
      const previewB64 = dom.toDataURL("image/png");

      // 2. ControlNet Linear Depth с ДИНАМИЧЕСКИМ диапазоном near/far (чёрный фон = далеко, без белой молнии на 1px-швах)
      this.scene.background = new THREE.Color(0x000000);
      const depthRange = this.computeCaptureDepthRange();
      const depthMat = createLinearDepthMaterial(depthRange.near, depthRange.far);
      this.scene.overrideMaterial = depthMat;
      this.renderer.render(this.scene, this.camera);
      const depthB64 = dom.toDataURL("image/png");
      depthMat.dispose();

      // 2b. Точная 16-битная карта мировых расстояний для 3D-перепроекции и запекания UV-текстур
      const worldDepthMat = createWorldDistanceDepthMaterial(this.camera.position, 24.0);
      this.scene.overrideMaterial = worldDepthMat;
      this.renderer.render(this.scene, this.camera);
      const worldDepthB64 = dom.toDataURL("image/png");
      worldDepthMat.dispose();

      // 3. Surface Normals (чтение граней подушек, фасадов кухни, ножек и проёмов)
      this.scene.background = oldBg;
      const normMat = new THREE.MeshNormalMaterial({ side: THREE.DoubleSide });
      this.scene.overrideMaterial = normMat;
      this.renderer.render(this.scene, this.camera);
      const normalB64 = dom.toDataURL("image/png");
      normMat.dispose();

      // Восстанавливаем исходный вид мгновенно
      this.scene.overrideMaterial = null;
      if (this.renderWallsGroup) this.renderWallsGroup.visible = false;
      if (this.gizmo) this.gizmo.visible = true;
      for (const obj of hiddenList) obj.visible = true;
      if (oldXray && this.mode === "constructor") {
        this.xrayEnabled = true;
        this.applyXRayVisuals();
      }

      const host = $("scene3d-canvas-host");
      const restoreW = host?.clientWidth || 720;
      const restoreH = host?.clientHeight || 540;
      this.renderer.setSize(restoreW, restoreH, false);
      dom.style.width = oldCssW;
      dom.style.height = oldCssH;
      this.camera.aspect = oldAspect;
      this.camera.updateProjectionMatrix();
      this.renderer.render(this.scene, this.camera);

      return {
        capture_preview_b64: previewB64,
        capture_depth_b64: depthB64,
        capture_normal_b64: normalB64,
        capture_world_depth_b64: worldDepthB64,
      };
    }

    // ====================================================================
    // ОБРАБОТКА ВВОДА (перебор перекрытых объектов, гизмо, плавный ресайз стен)
    // ====================================================================
    getNdcFromEvent(dom, ev) {
      const rect = dom.getBoundingClientRect();
      return new THREE.Vector2(
        ((ev.clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1,
        -((ev.clientY - rect.top) / Math.max(1, rect.height)) * 2 + 1
      );
    }

    pickOverlappingItemIds(dom, ev) {
      const ndc = this.getNdcFromEvent(dom, ev);
      this.raycaster.setFromCamera(ndc, this.camera);
      const rawHits = this.raycaster.intersectObjects(this.furnitureGroups, true);
      const ids = [];
      for (const h of rawHits) {
        if (!h.object?.isMesh || h.object.userData?.skipRaycast) continue;
        let obj = h.object;
        while (obj && !obj.userData?.itemId && obj.parent) obj = obj.parent;
        const id = obj?.userData?.itemId;
        if (id && !ids.includes(id)) ids.push(id);
      }
      return ids;
    }

    _getItemBaseY(item) {
      const roomH = Number(this.layout3d?.height_m || 2.7);
      const fh = Number(item?.h_m || 0.8);
      if (item?.kind === "rug") return 0.004;
      if (item?.kind === "chandelier" || item?.kind === "light_spot") {
        const ey = item?.elevation_m != null ? Number(item.elevation_m) : Math.max(0.2, roomH - fh);
        return Math.max(0.2, Math.min(Math.max(0.2, roomH - fh), ey));
      }
      return Math.max(0.0, Math.min(Math.max(0.0, roomH - fh), Number(item?.elevation_m || 0)));
    }

    computeResizedRoomState(dragState, planeHitX, planeHitZ) {
      const snap1 = (v) => Math.round(v * 10) / 10;
      const clampDim = (v) => Math.max(1.2, Math.min(18.0, v));
      const { edge, startW, startL, startHitX, startHitZ, origItems, wallBindings } = dragState;
      const dx = planeHitX - startHitX;
      const dz = planeHitZ - startHitZ;

      let newW = startW;
      let newL = startL;
      let shiftX = 0;
      let shiftZ = 0;

      if (edge === "right" || edge === "corner-ne" || edge === "corner-se") {
        newW = clampDim(snap1(startW + dx));
      }
      if (edge === "left" || edge === "corner-nw" || edge === "corner-sw") {
        newW = clampDim(snap1(startW - dx));
        shiftX = newW - startW;
      }
      if (edge === "front" || edge === "corner-sw" || edge === "corner-se") {
        newL = clampDim(snap1(startL + dz));
      }
      if (edge === "back" || edge === "corner-nw" || edge === "corner-ne") {
        newL = clampDim(snap1(startL - dz));
        shiftZ = newL - startL;
      }

      const nextItems = (origItems || []).map((orig) => {
        const it = { ...orig };
        const { hw, hd } = this._getEffectiveHalfExtents(it);
        const effW = hw * 2.0;
        const effD = hd * 2.0;
        const bind = (wallBindings && wallBindings[it.id]) || {};

        let nx = Number(orig.x_m || 0) + shiftX;
        let nz = Number(orig.y_m || 0) + shiftZ;
        if (bind.east) {
          nx = newW - effW - bind.eastGap;
        }
        if (bind.south) {
          nz = newL - effD - bind.southGap;
        }

        it.x_m = Number(Math.max(0.0, Math.min(Math.max(0.0, newW - effW), nx)).toFixed(2));
        it.y_m = Number(Math.max(0.0, Math.min(Math.max(0.0, newL - effD), nz)).toFixed(2));
        return it;
      });

      return { width_m: newW, length_m: newL, items: nextItems };
    }

    bindCanvasInteraction(dom) {
      dom.addEventListener("contextmenu", (e) => e.preventDefault());

      dom.addEventListener("pointerdown", (ev) => {
        this.pointerDownPos = { x: ev.clientX, y: ev.clientY };
        this.prevPointer = { x: ev.clientX, y: ev.clientY };

        if (this.mode === "volumetric" || this.mode === "panorama360") {
          if (this.mode === "volumetric" && this.gizmo && (this.gizmo.axis !== null || this._volGizmoDragging)) {
            return;
          }
          dom.setPointerCapture(ev.pointerId);
          this.isOrbitingVol = true;
          return;
        }

        // Constructor mode: ПКМ-drag всегда плавно поворачивает камеру на месте (без дёрганья орбиты)
        if (this.mode === "constructor" && (ev.button === 2 || (ev.buttons & 2))) {
          this._inPlaceDragging = true;
          if (this.orbit) this.orbit.enabled = false;
          try { dom.setPointerCapture(ev.pointerId); } catch (_) {}
          return;
        }
        // Constructor mode: СКМ отдаём OrbitControls (панорама)
        if (ev.button === 1) {
          if (this.orbit) this.orbit.enabled = true;
          return;
        }

        // Если клик уже на ручке гизмо TransformControls — пусть гизмо работает само
        if (this.gizmo && this.gizmo.axis !== null) {
          return;
        }

        if (ev.button === 0) {
          const ndc = this.getNdcFromEvent(dom, ev);
          this.raycaster.setFromCamera(ndc, this.camera);

          // 1. Проверяем перетягивание границ/углов комнаты (с фиксированным базовым снапшотом для плавного ресайза и Ctrl+Z)
          const edgeHits = this.raycaster.intersectObjects(this.edgeHandles, false);
          if (edgeHits.length && edgeHits[0].object.userData?.resizeEdge) {
            const startHit = new THREE.Vector3();
            if (!this.raycaster.ray.intersectPlane(this.floorPlane, startHit)) {
              startHit.copy(edgeHits[0].point);
            }
            const startW = Number(this.layout3d.width_m || 3.2);
            const startL = Number(this.layout3d.length_m || 4.2);
            const wallBindings = {};
            for (const it of this.layout3d.items || []) {
              const isWallKind = ["door", "curtains", "wall_art", "mirror"].includes(String(it.kind || ""));
              if (!isWallKind) continue;
              const { hw, hd } = this._getEffectiveHalfExtents(it);
              const eastGap = Math.max(0.0, startW - (Number(it.x_m || 0) + hw * 2.0));
              const southGap = Math.max(0.0, startL - (Number(it.y_m || 0) + hd * 2.0));
              if (eastGap <= 0.08 || southGap <= 0.08) {
                wallBindings[it.id] = {
                  east: eastGap <= 0.08,
                  eastGap,
                  south: southGap <= 0.08,
                  southGap,
                };
              }
            }
            this.pushLayoutSnapshot();
            this.resizingEdge = edgeHits[0].object.userData.resizeEdge;
            this.resizeDragState = {
              edge: this.resizingEdge,
              startW,
              startL,
              startHitX: startHit.x,
              startHitZ: startHit.z,
              origItems: JSON.parse(JSON.stringify(this.layout3d.items || [])),
              wallBindings,
              didChange: false,
            };
            if (this.orbit) this.orbit.enabled = false;
            dom.setPointerCapture(ev.pointerId);
            return;
          }

          // 2. Проверяем попадание в объекты (с перебором перекрытых объектов!)
          const candIds = this.pickOverlappingItemIds(dom, ev);
          if (candIds.length) {
            const now = Date.now();
            const sameSpot = Math.hypot(ev.clientX - this.lastPickState.x, ev.clientY - this.lastPickState.y) < 12;
            const sameSet = candIds.join("|") === this.lastPickState.ids.join("|");
            let cycleIdx = 0;
            if ((sameSpot && sameSet && now - this.lastPickState.ts < 3500) || (ev.altKey && candIds.length > 1)) {
              cycleIdx = (this.lastPickState.cycleIdx + 1) % candIds.length;
            }
            this.lastPickState = { x: ev.clientX, y: ev.clientY, ts: now, ids: candIds, cycleIdx };
            const chosenId = candIds[cycleIdx];
            this.selectedItemId = chosenId;
            this.updateSelectionHighlightAndGizmo();
            this.renderItemInspector();
            this.renderConstructorItemsList();

            const hint = $("constructor-pick-hint");
            if (hint) {
              const selObj = this.getSelectedItem();
              if (candIds.length > 1) {
                hint.textContent = `Выбрано: ${selObj?.label || chosenId} (${cycleIdx + 1}/${candIds.length} под курсором — клик ещё раз для следующего)`;
                hint.className = "pill accent";
                hint.classList.remove("hidden");
              } else {
                hint.classList.add("hidden");
              }
            }
            if (this.orbit) this.orbit.enabled = true;
          } else if (this._inPlaceCamMode) {
            this._inPlaceDragging = true;
            if (this.orbit) this.orbit.enabled = false;
            try { dom.setPointerCapture(ev.pointerId); } catch (_) {}
          }
        }
      });

      dom.addEventListener("pointermove", (ev) => {
        if (this.mode === "constructor" && this._inPlaceDragging) {
          const dx = ev.clientX - this.prevPointer.x;
          const dy = ev.clientY - this.prevPointer.y;
          this.rotateCameraInPlace(-dx * 0.0045, -dy * 0.0035);
          this.prevPointer = { x: ev.clientX, y: ev.clientY };
          return;
        }
        if (this.mode === "constructor" && this.resizingEdge && this.resizeDragState) {
          const ndc = this.getNdcFromEvent(dom, ev);
          this.raycaster.setFromCamera(ndc, this.camera);
          const planeHit = new THREE.Vector3();
          if (this.raycaster.ray.intersectPlane(this.floorPlane, planeHit)) {
            const prevW = Number(this.layout3d.width_m);
            const prevL = Number(this.layout3d.length_m);
            const res = this.computeResizedRoomState(this.resizeDragState, planeHit.x, planeHit.z);
            if (res.width_m === prevW && res.length_m === prevL) {
              return;
            }
            this.resizeDragState.didChange = true;
            this.layout3d.width_m = res.width_m;
            this.layout3d.length_m = res.length_m;
            this.layout3d.items = res.items;

            this.updateRoomShellGeometry();
            for (const grp of this.furnitureGroups) {
              const it = (this.layout3d.items || []).find((x) => x.id === grp.userData.itemId);
              if (it) {
                const { hw, hd } = this._getEffectiveHalfExtents(it);
                grp.position.set(it.x_m + hw, this._getItemBaseY(it), it.y_m + hd);
              }
            }
            if (this.selectionBoxHelper) this.selectionBoxHelper.update();
            this._syncRoomDimInputs(res.width_m, res.length_m, Number(this.layout3d.height_m || 2.7));
            this.callbacks.onLayoutDimsChanged?.(res.width_m, res.length_m, Number(this.layout3d.height_m || 2.7));
          }
          return;
        }

        if (this.mode === "constructor" && !this.resizingEdge) {
          const ndc = this.getNdcFromEvent(dom, ev);
          this.raycaster.setFromCamera(ndc, this.camera);
          const edgeHover = this.raycaster.intersectObjects(this.edgeHandles, false);
          dom.style.cursor = edgeHover.length ? edgeHover[0].object.userData.cursor || "pointer" : "default";
          return;
        }

        if ((this.mode === "volumetric" || this.mode === "panorama360") && this.isOrbitingVol) {
          const dx = ev.clientX - this.prevPointer.x;
          const dy = ev.clientY - this.prevPointer.y;
          this.yaw += dx * 0.0045;
          this.pitch = Math.max(-1.35, Math.min(1.25, this.pitch + dy * 0.0045));
          this.prevPointer = { x: ev.clientX, y: ev.clientY };
        }
      });

      const stopPtr = (ev) => {
        const moveDist = Math.hypot(ev.clientX - this.pointerDownPos.x, ev.clientY - this.pointerDownPos.y);
        if (this.mode === "volumetric" && this.isOrbitingVol && moveDist < 6 && ev.button === 0) {
          this.handleVolumetricClick(dom, ev);
        }
        this.isOrbitingVol = false;
        this._inPlaceDragging = false;
        if (this.resizingEdge && this.resizeDragState && !this.resizeDragState.didChange) {
          // Если размер не изменился, убираем лишний пустой снапшот из истории Ctrl+Z
          this.layoutHistory.pop();
          this.updateHudActionStates();
        }
        this.resizingEdge = null;
        this.resizeDragState = null;
        if (this.orbit && !(this.gizmo && this.gizmo.dragging)) {
          this.orbit.enabled = true;
        }
        try {
          dom.releasePointerCapture(ev.pointerId);
        } catch (_) {}
      };
      dom.addEventListener("pointerup", stopPtr);
      dom.addEventListener("pointercancel", () => {
        this._inPlaceDragging = false;
        this.clearKeys();
      });

      dom.addEventListener(
        "wheel",
        (ev) => {
          if (this.mode === "volumetric") {
            ev.preventDefault();
            this.volFov = Math.max(30, Math.min(90, this.volFov + (ev.deltaY > 0 ? 3.5 : -3.5)));
            if (this.camera) {
              this.camera.fov = this.volFov;
              this.camera.updateProjectionMatrix();
            }
          }
          // В Конструкторе колесо обрабатывается OrbitControls (плавный зум к центру комнаты!)
        },
        { passive: false }
      );
    }

    _projectWorldPointToView(worldPt) {
      if (!this.projCameras?.length || !worldPt) return null;
      let best = null;
      let bestScore = -1e9;
      for (const pc of this.projCameras) {
        const ndc = worldPt.clone().project(pc.cam);
        const u = ndc.x * 0.5 + 0.5;
        const v = 1.0 - (ndc.y * 0.5 + 0.5);
        if (ndc.z < -1.0 || ndc.z > 1.0 || u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0) continue;
        const distCenter = Math.hypot(u - 0.5, v - 0.5);
        const prefBonus = pc.viewIdx === this.activeViewIdx ? 0.15 : 0.0;
        const score = 1.0 - distCenter + prefBonus;
        if (score > bestScore) {
          bestScore = score;
          best = { viewIdx: pc.viewIdx, u: Number(u.toFixed(3)), v: Number(v.toFixed(3)) };
        }
      }
      return best;
    }

    _highlightVolSolidObject(obj) {
      if (this.volSelectionBoxHelper && this.scene) {
        this.scene.remove(this.volSelectionBoxHelper);
        this.volSelectionBoxHelper = null;
      }
      if (!obj || !this.scene) return;
      let root = obj;
      while (root.parent && root.parent !== this.scene && !root.userData?.solidObj && !root.userData?.layoutItem) {
        root = root.parent;
      }
      if (root.userData?.solidObj || root.userData?.layoutItem) {
        this.volSelectionBoxHelper = new THREE.BoxHelper(root, 0x38bdf8);
        this.volSelectionBoxHelper.userData = { skipRaycast: true };
        this.scene.add(this.volSelectionBoxHelper);
      }
    }

    handleVolumetricClick(dom, ev) {
      if (!this.volumetricMeshes.length) return;
      const ndc = this.getNdcFromEvent(dom, ev);
      this.raycaster.setFromCamera(ndc, this.camera);
      const hits = this.raycaster.intersectObjects(this.volumetricMeshes, true);
      if (!hits.length) return;

      const nearSolid = hits.find((h) => h.object?.userData?.solidObj && Math.abs(h.distance - hits[0].distance) < 0.55);
      const hit = nearSolid || hits[0];
      const ud = hit.object?.userData || {};
      this._highlightVolSolidObject(hit.object);

      if (this.volDockMode === "edit" && this.furnitureGroups?.length) {
        const candIds = this.pickOverlappingItemIds(dom, ev);
        if (candIds.length) {
          this.selectedItemId = candIds[0];
          this.updateSelectionHighlightAndGizmo();
          this.renderItemInspector();
          this.renderConstructorItemsList();
        }
      }

      if (ud.solidObj && Array.isArray(ud.solidObj.bbox_norm)) {
        const b = ud.solidObj.bbox_norm;
        const viewIdx = Number(ud.solidObj.view_idx ?? 0);
        const u = Number(((b[0] + b[2]) * 0.5).toFixed(3));
        const v = Number(((b[1] + b[3]) * 0.5).toFixed(3));
        this.volSelection = { viewIdx, u, v, uv: [u, v], isPoint: false, bboxNorm: b };
        if ($("vol-picked-label")) $("vol-picked-label").textContent = `3D-объект: ${ud.solidObj.label || "Предмет"} (Ракурс ${viewIdx + 1})`;
        $("vol-picked-bar")?.classList.remove("hidden");
        if ($("vol-picked-summary")) {
          $("vol-picked-summary").innerHTML = `Выбран реальный 3D-объект: <b>${escapeHtml(ud.solidObj.label || "Предмет")}</b> (Ракурс ${viewIdx + 1}).`;
        }
        return;
      }

      if (this.projCameras?.length) {
        const proj = this._projectWorldPointToView(hit.point);
        const viewIdx = proj ? proj.viewIdx : this.activeViewIdx;
        const u = proj ? proj.u : 0.5;
        const v = proj ? proj.v : 0.5;
        let bboxNorm = [
          Math.max(0, Number((u - 0.12).toFixed(3))),
          Math.max(0, Number((v - 0.12).toFixed(3))),
          Math.min(1, Number((u + 0.12).toFixed(3))),
          Math.min(1, Number((v + 0.12).toFixed(3))),
        ];
        if (ud.layoutItem) {
          const pc = this.projCameras.find((p) => p.viewIdx === viewIdx) || this.projCameras[0];
          let rootGrp = hit.object;
          while (rootGrp.parent && rootGrp.parent !== this.scene && !rootGrp.userData?.layoutItem) rootGrp = rootGrp.parent;
          const b3 = new THREE.Box3().setFromObject(rootGrp);
          const pts = [
            new THREE.Vector3(b3.min.x, b3.min.y, b3.min.z), new THREE.Vector3(b3.max.x, b3.min.y, b3.min.z),
            new THREE.Vector3(b3.min.x, b3.max.y, b3.min.z), new THREE.Vector3(b3.max.x, b3.max.y, b3.min.z),
            new THREE.Vector3(b3.min.x, b3.min.y, b3.max.z), new THREE.Vector3(b3.max.x, b3.min.y, b3.max.z),
            new THREE.Vector3(b3.min.x, b3.max.y, b3.max.z), new THREE.Vector3(b3.max.x, b3.max.y, b3.max.z),
          ];
          const us = [], vs = [];
          for (const p of pts) {
            const np = p.project(pc.cam);
            us.push(np.x * 0.5 + 0.5);
            vs.push(1.0 - (np.y * 0.5 + 0.5));
          }
          bboxNorm = [
            Math.max(0, Number((Math.min(...us) - 0.02).toFixed(3))),
            Math.max(0, Number((Math.min(...vs) - 0.02).toFixed(3))),
            Math.min(1, Number((Math.max(...us) + 0.02).toFixed(3))),
            Math.min(1, Number((Math.max(...vs) + 0.02).toFixed(3))),
          ];
        }
        this.volSelection = { viewIdx, u, v, uv: [u, v], isPoint: !ud.layoutItem, bboxNorm };
        const objTitle = ud.layoutItem ? `3D-объект: ${ud.layoutItem.label}` : `Точка в 3D: Ракурс ${viewIdx + 1} (u=${u}, v=${v})`;
        if ($("vol-picked-label")) $("vol-picked-label").textContent = objTitle;
        $("vol-picked-bar")?.classList.remove("hidden");
        if ($("vol-picked-summary")) {
          $("vol-picked-summary").innerHTML = `Выбрано в твёрдом 3D: <b>${escapeHtml(ud.layoutItem ? ud.layoutItem.label : `Ракурс ${viewIdx + 1}`)}</b> (${Math.round(u * 100)}%, ${Math.round(v * 100)}%).`;
        }
        return;
      }

      if (!hit.uv) return;
      const u = Number(hit.uv.x.toFixed(3));
      const v = Number((1.0 - hit.uv.y).toFixed(3));
      const viewIdx = Number(ud.viewIdx || 0);
      const half = 0.12;
      this.volSelection = {
        viewIdx,
        u,
        v,
        uv: [u, v],
        isPoint: true,
        bboxNorm: [
          Math.max(0, Number((u - half).toFixed(3))),
          Math.max(0, Number((v - half).toFixed(3))),
          Math.min(1, Number((u + half).toFixed(3))),
          Math.min(1, Number((v + half).toFixed(3))),
        ],
      };

      const lbl = `Точка в 3D: Ракурс ${viewIdx + 1} (u=${u}, v=${v})`;
      if ($("vol-picked-label")) $("vol-picked-label").textContent = lbl;
      $("vol-picked-bar")?.classList.remove("hidden");
      if ($("vol-picked-summary")) {
        $("vol-picked-summary").innerHTML = `Выбрано прямо в 3D: <b>Ракурс ${viewIdx + 1}</b> (точка ${Math.round(u * 100)}%, ${Math.round(v * 100)}%). Введите описание ниже и нажмите перегенерацию.`;
      }
    }

    selectVolumetricScreenRect(x1Px, y1Px, x2Px, y2Px) {
      const dom = this.renderer?.domElement;
      if (!dom || !this.volumetricMeshes.length) return;
      const rect = dom.getBoundingClientRect();
      const rx1 = Math.min(x1Px, x2Px);
      const rx2 = Math.max(x1Px, x2Px);
      const ry1 = Math.min(y1Px, y2Px);
      const ry2 = Math.max(y1Px, y2Px);

      const us = [];
      const vs = [];
      const viewCounts = {};
      for (let ix = 0; ix <= 4; ix += 1) {
        for (let iy = 0; iy <= 4; iy += 1) {
          const cx = rx1 + ((rx2 - rx1) * ix) / 4;
          const cy = ry1 + ((ry2 - ry1) * iy) / 4;
          const ndc = new THREE.Vector2(
            (cx / Math.max(1, rect.width)) * 2 - 1,
            -(cy / Math.max(1, rect.height)) * 2 + 1
          );
          this.raycaster.setFromCamera(ndc, this.camera);
          const hits = this.raycaster.intersectObjects(this.volumetricMeshes, true);
          if (hits.length) {
            if (this.projCameras?.length) {
              const proj = this._projectWorldPointToView(hits[0].point);
              if (proj) {
                us.push(proj.u);
                vs.push(proj.v);
                viewCounts[proj.viewIdx] = (viewCounts[proj.viewIdx] || 0) + 1;
              }
            } else if (hits[0].uv) {
              us.push(hits[0].uv.x);
              vs.push(1.0 - hits[0].uv.y);
              const vi = Number(hits[0].object.userData?.viewIdx || 0);
              viewCounts[vi] = (viewCounts[vi] || 0) + 1;
            }
          }
        }
      }
      if (!us.length) return;
      const bestViewIdx = Number(Object.entries(viewCounts).sort((a, b) => b[1] - a[1])[0][0]);
      const pad = 0.04;
      const bbox = [
        Math.max(0, Number((Math.min(...us) - pad).toFixed(3))),
        Math.max(0, Number((Math.min(...vs) - pad).toFixed(3))),
        Math.min(1, Number((Math.max(...us) + pad).toFixed(3))),
        Math.min(1, Number((Math.max(...vs) + pad).toFixed(3))),
      ];
      this.volSelection = {
        viewIdx: bestViewIdx,
        u: Number(((bbox[0] + bbox[2]) / 2).toFixed(3)),
        v: Number(((bbox[1] + bbox[3]) / 2).toFixed(3)),
        uv: null,
        isPoint: false,
        bboxNorm: bbox,
      };
      if ($("vol-picked-label")) $("vol-picked-label").textContent = `Рамка в 3D: Ракурс ${bestViewIdx + 1}`;
      $("vol-picked-bar")?.classList.remove("hidden");
      if ($("vol-picked-summary")) {
        $("vol-picked-summary").innerHTML = `Выделена 3D-рамка на <b>Ракурс ${bestViewIdx + 1}</b> (${Math.round((bbox[2] - bbox[0]) * 100)}% × ${Math.round((bbox[3] - bbox[1]) * 100)}%).`;
      }
    }

    startLoop() {
      const MOVE_CODES = new Set(["KeyW", "KeyS", "KeyA", "KeyD", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "KeyQ", "KeyE", "Space", "PageUp", "PageDown", "KeyC", "ShiftLeft"]);

      const step = (ts) => {
        this.animId = requestAnimationFrame(step);
        if (!this.renderer || !this.scene || !this.camera) return;

        const dt = this.lastFrameTs ? Math.min(0.05, (ts - this.lastFrameTs) / 1000) : 0.016;
        this.lastFrameTs = ts;

        let fwdInput = 0;
        let strafeInput = 0;
        let vertInput = 0;
        if (this.activeKeys.has("KeyW") || this.activeKeys.has("ArrowUp") || this.activePadDirs.has("forward")) fwdInput += 1;
        if (this.activeKeys.has("KeyS") || this.activeKeys.has("ArrowDown") || this.activePadDirs.has("backward")) fwdInput -= 1;
        if (this.activeKeys.has("KeyD") || this.activeKeys.has("ArrowRight") || this.activePadDirs.has("right")) strafeInput += 1;
        if (this.activeKeys.has("KeyA") || this.activeKeys.has("ArrowLeft") || this.activePadDirs.has("left")) strafeInput -= 1;
        if (this.activeKeys.has("Space") || this.activeKeys.has("PageUp") || this.activePadDirs.has("up")) vertInput += 1;
        if (this.activeKeys.has("KeyC") || this.activeKeys.has("ShiftLeft") || this.activeKeys.has("PageDown") || this.activePadDirs.has("down")) vertInput -= 1;
        if (this.activeKeys.has("KeyE")) {
          this.rotateCameraInPlace(-1.35 * dt, 0);
        }
        if (this.activeKeys.has("KeyQ")) {
          this.rotateCameraInPlace(1.35 * dt, 0);
        }

        if (this.mode === "constructor") {
          if (fwdInput || strafeInput || vertInput) {
            const speed = 2.6 * dt;
            const H = Number(this.layout3d?.height_m || 2.7);
            const fwd = new THREE.Vector3();
            this.camera.getWorldDirection(fwd);
            fwd.y = 0;
            fwd.normalize();
            const right = new THREE.Vector3().crossVectors(fwd, new THREE.Vector3(0, 1, 0)).normalize();
            const delta = new THREE.Vector3()
              .addScaledVector(fwd, fwdInput * speed)
              .addScaledVector(right, strafeInput * speed);
            const oldY = this.camera.position.y;
            const targetY = Math.max(0.30, Math.min(Math.max(4.5, H + 3.0), oldY + vertInput * speed * 0.8));
            delta.y = targetY - oldY;
            this.camera.position.add(delta);
            if (this.orbit) this.orbit.target.add(delta);
          }
          if (!this._inPlaceDragging) this.orbit?.update();
        } else if (this.mode === "panorama360") {
          if (strafeInput) this.yaw += strafeInput * 1.4 * dt;
          if (fwdInput) this.pitch = Math.max(-1.42, Math.min(1.42, this.pitch + fwdInput * 1.1 * dt));
          this.camera.position.set(0, 0, 0);
          const look = new THREE.Vector3(
            Math.cos(this.pitch) * Math.sin(this.yaw),
            Math.sin(this.pitch),
            -Math.cos(this.pitch) * Math.cos(this.yaw)
          );
          this.camera.lookAt(look);
        } else {
          if (fwdInput || strafeInput || vertInput) {
            const speed = 2.1 * dt;
            const fwdVec = new THREE.Vector3(Math.sin(this.yaw), 0, -Math.cos(this.yaw));
            const rightVec = new THREE.Vector3(Math.cos(this.yaw), 0, Math.sin(this.yaw));
            this.camPos.addScaledVector(fwdVec, fwdInput * speed);
            this.camPos.addScaledVector(rightVec, strafeInput * speed);
            this.camPos.y += vertInput * speed * 0.8;
            if (this.volBounds) {
              this.camPos.x = Math.max(this.volBounds.minX, Math.min(this.volBounds.maxX, this.camPos.x));
              this.camPos.y = Math.max(this.volBounds.minY, Math.min(this.volBounds.maxY, this.camPos.y));
              this.camPos.z = Math.max(this.volBounds.minZ, Math.min(this.volBounds.maxZ, this.camPos.z));
            }
          }
          this.camera.position.copy(this.camPos);
          const look = new THREE.Vector3(
            this.camPos.x + Math.cos(this.pitch) * Math.sin(this.yaw),
            this.camPos.y + Math.sin(this.pitch),
            this.camPos.z - Math.cos(this.pitch) * Math.cos(this.yaw)
          );
          this.camera.lookAt(look);
        }

        this.renderer.render(this.scene, this.camera);
      };

      if (!this._kbBound) {
        this._kbBound = true;
        window.addEventListener("keydown", (e) => {
          const el = e.target;
          const tag = (el && el.tagName) || "";
          if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || el?.isContentEditable) return;
          if (e.key === "Escape") {
            const tbModal = $("tech-scene-builder-modal");
            if (tbModal && !tbModal.classList.contains("hidden")) {
              tbModal.classList.add("hidden");
              return;
            }
            if (this.isFullscreen) {
              this.toggleFullscreen3D(false);
              return;
            }
          }
          if (e.key === "Shift") this.syncVolRectOverlayVisibility(true);
          const in3D = !$("tab-scene3d")?.classList.contains("hidden");
          if (in3D && (e.code === "Delete" || e.code === "Backspace" || e.key === "Delete" || e.key === "Backspace") && this.selectedItemId) {
            e.preventDefault();
            this.deleteItemById(this.selectedItemId);
            return;
          }
          const canEdit3D = in3D && (this.mode === "constructor" || (this.mode === "volumetric" && this.volDockMode === "edit"));
          if (canEdit3D) {
            if ((e.ctrlKey || e.metaKey) && e.code === "KeyZ") {
              e.preventDefault();
              this.undoLayoutStep();
              return;
            }
            if ((e.ctrlKey || e.metaKey) && e.code === "KeyD") {
              e.preventDefault();
              this.duplicateSelectedItem();
              return;
            }
            if (e.code === "KeyG") {
              this.applyGizmoMode("translate");
              return;
            }
            if (e.code === "KeyR") {
              this.applyGizmoMode("rotate");
              return;
            }
          }
          if (e.ctrlKey || e.metaKey || e.altKey) return;
          if (MOVE_CODES.has(e.code) && in3D) {
            if (e.code === "Space" || e.code === "PageUp" || e.code === "PageDown") {
              e.preventDefault();
            }
            this.activeKeys.add(e.code);
          }
        });
        window.addEventListener("keyup", (e) => {
          this.activeKeys.delete(e.code);
          if (e.key === "Shift") this.syncVolRectOverlayVisibility(false);
        });
        window.addEventListener("blur", () => {
          this.clearKeys();
          this.syncVolRectOverlayVisibility(false);
        });
        document.addEventListener("visibilitychange", () => {
          if (document.hidden) this.clearKeys();
        });
      }

      this.animId = requestAnimationFrame(step);
    }

    bindUiEvents() {
      document.querySelectorAll("#scene3d-mode-bar .seg-btn").forEach((b) => {
        b.addEventListener("click", () => this.setMode(b.getAttribute("data-3d-mode")));
      });
      document.querySelectorAll("#gizmo-mode-bar .seg-btn").forEach((b) => {
        b.addEventListener("click", () => this.applyGizmoMode(b.getAttribute("data-gizmo")));
      });
      $("btn-xray-mode")?.addEventListener("click", () => {
        this.xrayEnabled = !this.xrayEnabled;
        $("btn-xray-mode").classList.toggle("btn-primary", this.xrayEnabled);
        this.applyXRayVisuals();
      });
      document.querySelectorAll("#tex-mode-bar .seg-btn").forEach((b) => {
        b.addEventListener("click", () => this.setTextureMode(b.getAttribute("data-tex-mode")));
      });
      document.querySelectorAll("#vol-dock-tabs .seg-btn").forEach((b) => {
        b.addEventListener("click", () => this.setVolDockMode(b.getAttribute("data-vol-dock")));
      });
      $("scene-brightness-range")?.addEventListener("input", (e) => this.setSceneBrightness(e.target.value));
      const applyRoomDim = (patch, recHistory = true) => {
        this.syncRoomFromConfig(patch, recHistory);
        const W = Number(this.layout3d?.width_m || 3.2);
        const L = Number(this.layout3d?.length_m || 4.2);
        const H = Number(this.layout3d?.height_m || 2.7);
        this.callbacks.onLayoutDimsChanged?.(W, L, H);
      };
      $("constructor-width-m")?.addEventListener("change", (e) => applyRoomDim({ width_m: parseFloat(e.target.value) || 3.2 }, true));
      $("constructor-length-m")?.addEventListener("change", (e) => applyRoomDim({ length_m: parseFloat(e.target.value) || 4.2 }, true));
      $("constructor-ceiling-range")?.addEventListener("pointerdown", () => {
        if (this.layout3d) this.pushLayoutSnapshot();
      });
      const applyCeilHeight = (val, recHistory = false) => {
        const hVal = Math.max(2.0, Math.min(5.0, parseFloat(val) || 2.7));
        this._syncCeilingInputs(hVal);
        this.syncRoomFromConfig({ height_m: hVal }, recHistory);
      };
      $("constructor-ceiling-range")?.addEventListener("input", (e) => applyCeilHeight(e.target.value, false));
      $("constructor-ceiling-h")?.addEventListener("change", (e) => applyCeilHeight(e.target.value, true));
      $("btn-pbr-mode")?.addEventListener("click", () => {
        this.setPbrMaterials(!this.pbrMaterialsEnabled);
      });

      $("btn-3d-reset-cam")?.addEventListener("click", () => this.resetCamera());
      $("btn-3d-top-view")?.addEventListener("click", () => this.setTopDownCamera());
      $("btn-3d-fullscreen")?.addEventListener("click", () => this.toggleFullscreen3D());
      $("btn-hud-fullscreen")?.addEventListener("click", () => this.toggleFullscreen3D());
      $("btn-3d-toggle-dock")?.addEventListener("click", () => this.toggleSideDock());
      $("btn-hud-reset")?.addEventListener("click", () => this.resetCamera());
      $("btn-hud-top")?.addEventListener("click", () => this.setTopDownCamera());
      $("btn-hud-snap")?.addEventListener("click", () => {
        this.wallSnapEnabled = !this.wallSnapEnabled;
        this.updateHudActionStates();
      });
      $("btn-hud-undo")?.addEventListener("click", () => this.undoLayoutStep());
      $("btn-hud-dup")?.addEventListener("click", () => this.duplicateSelectedItem());

      document.querySelectorAll("#palette-cats .cat-pill").forEach((b) => {
        b.addEventListener("click", () => {
          this.paletteCategory = b.getAttribute("data-cat") || "all";
          document.querySelectorAll("#palette-cats .cat-pill").forEach((el) =>
            el.classList.toggle("active", el === b)
          );
          this.renderPalette();
        });
      });
      $("palette-search")?.addEventListener("input", (e) => {
        this.paletteSearch = e.target.value || "";
        this.renderPalette();
      });
      $("vol-depth-scale")?.addEventListener("input", () => {
        if (this.mode !== "volumetric" || !this.payload) return;
        if (this.payload?.solid_3d?.enabled !== false && this.scene) {
          const projStr = Math.max(0.0, Math.min(1.0, (parseFloat($("vol-depth-scale")?.value || "1.15") || 1.15) / 1.15));
          this.scene.traverse((ch) => {
            if (ch.isMesh && ch.material?.uniforms?.uProjStrength) {
              ch.material.uniforms.uProjStrength.value = projStr;
            }
          });
        } else {
          this.buildVolumetricScene();
        }
      });
      $("vol-box-select-toggle")?.addEventListener("change", () => this.syncVolRectOverlayVisibility(false));
      $("vol-proj-overlay-toggle")?.addEventListener("change", () => {
        this._userToggledPhotoProj = true;
        if (this.mode === "volumetric" && this.payload) {
          this.buildSolid3DRoomScene();
        }
      });
      $("btn-vol-upgrade-360")?.addEventListener("click", () => {
        $("btn-render-from-layout-360")?.click();
      });

      const ov = $("vol-rect-overlay");
      if (ov) {
        ov.addEventListener("pointerdown", (ev) => {
          if (ev.button !== 0) return;
          ov.setPointerCapture(ev.pointerId);
          const rect = ov.getBoundingClientRect();
          this.volRectStart = {
            x: Math.max(0, ev.clientX - rect.left),
            y: Math.max(0, ev.clientY - rect.top),
          };
        });
        ov.addEventListener("pointermove", (ev) => {
          if (!this.volRectStart) return;
          const rect = ov.getBoundingClientRect();
          const cx = Math.max(0, Math.min(rect.width, ev.clientX - rect.left));
          const cy = Math.max(0, Math.min(rect.height, ev.clientY - rect.top));
          const ctx2d = ov.getContext("2d");
          ctx2d.clearRect(0, 0, ov.width, ov.height);
          const x = Math.min(this.volRectStart.x, cx);
          const y = Math.min(this.volRectStart.y, cy);
          const w = Math.abs(cx - this.volRectStart.x);
          const h = Math.abs(cy - this.volRectStart.y);
          ctx2d.fillStyle = "rgba(56, 189, 248, 0.22)";
          ctx2d.fillRect(x, y, w, h);
          ctx2d.strokeStyle = "#38bdf8";
          ctx2d.lineWidth = 2;
          ctx2d.setLineDash([6, 4]);
          ctx2d.strokeRect(x, y, w, h);
        });
        const finishRect = (ev) => {
          if (!this.volRectStart) return;
          const rect = ov.getBoundingClientRect();
          const cx = Math.max(0, Math.min(rect.width, ev.clientX - rect.left));
          const cy = Math.max(0, Math.min(rect.height, ev.clientY - rect.top));
          const st = this.volRectStart;
          this.volRectStart = null;
          ov.getContext("2d").clearRect(0, 0, ov.width, ov.height);
          try {
            ov.releasePointerCapture(ev.pointerId);
          } catch (_) {}
          if (Math.hypot(cx - st.x, cy - st.y) < 8) {
            this.handleVolumetricClick(this.renderer.domElement, ev);
          } else {
            this.selectVolumetricScreenRect(st.x, st.y, cx, cy);
          }
        };
        ov.addEventListener("pointerup", finishRect);
        ov.addEventListener("pointercancel", () => {
          this.volRectStart = null;
          ov.getContext("2d").clearRect(0, 0, ov.width, ov.height);
        });
      }

      $("btn-cam-door")?.addEventListener("click", () => this.setConstructorCameraPreset("door"));
      $("btn-cam-corner")?.addEventListener("click", () => this.setConstructorCameraPreset("corner"));
      $("btn-cam-overhead")?.addEventListener("click", () => this.setConstructorCameraPreset("overhead"));

      $("btn-layout-reset")?.addEventListener("click", () => this.callbacks.onResetLayout?.());
      $("btn-layout-save")?.addEventListener("click", () => this.callbacks.onSaveLayout?.(this.layout3d));
      $("btn-layout-preview-maps")?.addEventListener("click", () => {
        const r = this.captureForLayoutRender(576, 384);
        this.callbacks.onPreviewMaps?.(this.layout3d, r.pose, { ...r.caps, topdown_view: r.topdown }, r.autoCamera);
      });
      $("btn-render-from-layout")?.addEventListener("click", () => {
        const eng = document.querySelector('input[name="sd-engine"]:checked')?.value || "sd15";
        const isSdxl = eng === "sdxl" || eng === "sdxl_turbo";
        const r = this.captureForLayoutRender(isSdxl ? 1024 : 768, isSdxl ? 688 : 512);
        this.callbacks.onRenderFromLayout?.(this.layout3d, r.pose, { ...r.caps, topdown_view: r.topdown, camMode: r.camMode, optics: this.getOpticsConfig() }, r.autoCamera);
      });
      $("btn-render-4-corners")?.addEventListener("click", () => {
        const eng = document.querySelector('input[name="sd-engine"]:checked')?.value || "sd15";
        const isSdxl = eng === "sdxl" || eng === "sdxl_turbo";
        const res4 = this.captureFourCornersForLayout(isSdxl ? 1024 : 768, isSdxl ? 688 : 512);
        if (!res4) return;
        this.callbacks.onRenderFromLayout?.(
          this.layout3d,
          res4.primary.pose,
          { ...res4.primary.caps, topdown_view: false, batch_independent_views: true, extra_views: res4.extra_views, optics: this.getOpticsConfig() },
          true
        );
      });
      $("btn-hud-yaw-left")?.addEventListener("click", () => this.rotateCameraInPlace(0.24, 0));
      $("btn-hud-yaw-right")?.addEventListener("click", () => this.rotateCameraInPlace(-0.24, 0));
      $("btn-cam-inplace-mode")?.addEventListener("click", (ev) => {
        this._inPlaceCamMode = !this._inPlaceCamMode;
        ev.currentTarget.classList.toggle("btn-primary", this._inPlaceCamMode);
        ev.currentTarget.textContent = this._inPlaceCamMode ? "Поворот на месте: ВКЛ" : "Поворот на месте";
      });
      $("optics-focal-select")?.addEventListener("change", (ev) => {
        const map = { "16": 84, "24": 66, "35": 50, "50": 38 };
        const fov = map[String(ev.target.value)] || 66;
        if ($("optics-fov-range")) $("optics-fov-range").value = String(fov);
        if ($("optics-fov-val")) $("optics-fov-val").textContent = `${fov}°`;
        if (this.camera && this.mode === "constructor") {
          this.camera.fov = fov;
          this.camera.updateProjectionMatrix();
        }
      });
      $("optics-fov-range")?.addEventListener("input", (ev) => {
        const fov = Math.max(35, Math.min(100, Number(ev.target.value || 66)));
        if ($("optics-fov-val")) $("optics-fov-val").textContent = `${fov}°`;
        if (this.camera && this.mode === "constructor") {
          this.camera.fov = fov;
          this.camera.updateProjectionMatrix();
        }
      });
      $("optics-height-range")?.addEventListener("input", (ev) => {
        const h = Math.max(0.6, Math.min(2.2, Number(ev.target.value || 1.45)));
        if ($("optics-height-val")) $("optics-height-val").textContent = `${h.toFixed(2)} м`;
        if (this.camera && this.mode === "constructor" && this.isCameraInsideRoom()) {
          const roomH = Number(this.layout3d?.height_m || 2.7);
          this.camera.position.y = Math.min(roomH - 0.25, h);
          this.camera.updateMatrixWorld(true);
        }
      });
      $("btn-render-from-layout-full3d")?.addEventListener("click", () => {
        const eng = document.querySelector('input[name="sd-engine"]:checked')?.value || "sd15";
        const isSdxl = eng === "sdxl" || eng === "sdxl_turbo";
        const res360 = this.captureCircular360ForLayout(isSdxl ? 960 : 768, isSdxl ? 640 : 512);
        if (!res360) return;
        this.callbacks.onRenderFromLayout?.(
          this.layout3d,
          res360.primary.pose,
          { ...res360.primary.caps, topdown_view: false, extra_views: res360.extra_views },
          true
        );
      });
      $("btn-render-from-layout-360")?.addEventListener("click", () => {
        if (this.callbacks.onRender360Panorama) {
          const cube = this.captureCubemapFor360(512);
          this.callbacks.onRender360Panorama(this.layout3d, cube);
          return;
        }
        const eng = document.querySelector('input[name="sd-engine"]:checked')?.value || "sd15";
        const isSdxl = eng === "sdxl" || eng === "sdxl_turbo";
        const res360 = this.captureCircular360ForLayout(isSdxl ? 960 : 768, isSdxl ? 640 : 512);
        if (!res360) return;
        this.callbacks.onRenderFromLayout?.(
          this.layout3d,
          res360.primary.pose,
          { ...res360.primary.caps, topdown_view: false, extra_views: res360.extra_views },
          true
        );
      });

      document.querySelectorAll("#hud-move-pad .hud-pad-btn").forEach((btn) => {
        const dir = btn.dataset.move;
        btn.addEventListener("pointerdown", () => this.activePadDirs.add(dir));
        btn.addEventListener("pointerup", () => this.activePadDirs.delete(dir));
        btn.addEventListener("pointercancel", () => this.activePadDirs.delete(dir));
        btn.addEventListener("pointerleave", () => this.activePadDirs.delete(dir));
      });

      window.addEventListener("resize", () => {
        this._lastHostW = 0;
        this._lastHostH = 0;
        this.resizeRendererToHost();
      });
    }
  }

  window.ProjectDesign3D = new Scene3DManager();
})();
