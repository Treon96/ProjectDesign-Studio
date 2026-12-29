/**
 * ProjectDesign App — Step 2 Shared Web UI Client
 * Работает одинаково в Windows Desktop окне, браузере и Android Capacitor.
 */
(() => {
  "use strict";

  const state = {
    apiBase: (localStorage.getItem("projectdesign_api_base") || "").replace(/\/+$/, ""),
    sessionId: null,
    styles: [],
    noStyleKey: "✨ Без стиля (своё описание)",
    noStyleHint: "",
    interiorPresets: {},
    exteriorPresets: {},
    selectedStyles: new Set(["Скандинавский (Scandi)"]),
    styleFilter: "all",
    mediaMode: "photos",
    droppedVideoFile: null,
    sourceMedia: [],
    selectedViewIndices: new Set(),
    variants: {},
    layoutVariants: {},
    activeVariantStyle: null,
    active3DSource: "photo",
    hasPhoto3D: false,
    hasLayout3D: false,
    layoutGallery: {},
    catalogs: [],
    activeCatalogId: null,
    liveEstimateRows: [],
    customEstimateActive: false,
    customEstimateRows: null,
    pdfOptions: {},
    layoutCollages: [],
    activeGalleryShotId: null,
    savedProjectId: null,
    savedProjectTitle: "",
    lastSavedAt: null,
    isDirty: false,
    pdfCoverShotId: null,
    collageSelectedShotIds: new Set(),
    lastCollage: null,
    experimental3DEnabled: localStorage.getItem("projectdesign_exp_3d") === "1",
    experimentalModelsEnabled: localStorage.getItem("projectdesign_exp_models") === "1",
    modelCatalog: null,
    activeModelProfileId: "",
    mmPollTimer: null,
    exportRootPath: "Project_Results/",
    saveDestPref: "",
    lastSavedDiskPath: "",
    regenVersion: 1,
    undoCount: 0,
    zoomLevel: "m",
    editorViewIdx: 0,
    drawnBboxNorm: null,
    selectedZoneId: null,
    dragStart: null,
    isDraggingMask: false,
    maskTool: "brush",
    brushSize: 34,
    brushMaskCanvas: null,
    hasBrushMask: false,
    plan: null,
    cvSummary: null,
    lightbox: { afterUrl: "", beforeUrl: "", showingBefore: false, splitMode: false, splitPct: 50, caption: "", filename: "design.png" },
    threeState: { renderer: null, scene: null, camera: null, animId: null, mesh: null, keys: new Set() },
    activeJobController: null,
    stopRequested: false,
    stoppingInProgress: false,
    isBusy: false,
    busyStartedAt: 0,
    busyTimerId: null,
    busyScope: "auto",
    dimsReady: true,
    gpuStatus: {},
    progressPollId: null,
    techBuilderSelectedIndices: new Set(),
    techBuilderPromptedStyles: new Set(),
    entered3DStudioOnce: false,
  };

  const $ = (id) => document.getElementById(id);
  let bootstrapPromise = null;

  function apiUrl(path) {
    if (!path) return "";
    if (/^https?:\/\//i.test(path) || path.startsWith("data:")) return path;
    return `${state.apiBase}${path}`;
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function cleanDisplayText(str) {
    return String(str || "").replace(/✨\s*/g, "").trim();
  }

  function iconBtn(name, fallback) {
    return window.UIKit?.icon ? window.UIKit.icon(name) : fallback;
  }

  function logOp(stage, message, level = "info", durationS = null, details = null) {
    const entry = {
      ts: new Date().toTimeString().slice(0, 8),
      source: "client",
      stage: String(stage || "ui"),
      level: String(level || "info"),
      message: String(message || ""),
      duration_s: durationS != null ? Number(durationS.toFixed(2)) : null,
      details: details || null,
    };
    state.opLogs = state.opLogs || [];
    state.opLogs.push(entry);
    if (state.opLogs.length > 200) state.opLogs.shift();
    if (state.sessionId && (level === "error" || level === "warn" || durationS != null)) {
      fetch(apiUrl(`/api/sessions/${state.sessionId}/logs/client`), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          stage: entry.stage,
          message: entry.message,
          level: entry.level,
          duration_s: entry.duration_s,
          details: entry.details,
        }),
      }).catch(() => {});
    }
  }

  function showToast(msg, type = "info") {
    if (type === "error") {
      logOp("toast_error", msg, "error");
    }
    const host = $("toast-container");
    if (!host) return;
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    const iconName = type === "ok" ? "check" : (type === "error" ? "alert-triangle" : "info");
    const icoHtml = window.UIKit?.icon ? `<span class="toast-icon">${window.UIKit.icon(iconName)}</span>` : "";
    el.innerHTML = `${icoHtml}<span class="toast-text">${escapeHtml(msg)}</span><span class="toast-progress" aria-hidden="true"></span>`;
    let dismissed = false;
    const dismiss = () => {
      if (dismissed) return;
      dismissed = true;
      el.classList.add("toast-exit");
      setTimeout(() => el.remove(), 220);
    };
    el.addEventListener("click", dismiss);
    host.appendChild(el);
    setTimeout(dismiss, 4200);
  }

  function formatElapsedSec(ms) {
    const totalSec = Math.max(0, Math.floor(ms / 1000));
    const mins = Math.floor(totalSec / 60);
    const secs = totalSec % 60;
    return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  }

  function updateBusyTimersUI() {
    if (!state.isBusy) return;
    const elapsed = formatElapsedSec(Date.now() - (state.busyStartedAt || Date.now()));
    if ($("workspace-progress-timer")) $("workspace-progress-timer").textContent = elapsed;
    if ($("scene3d-busy-timer")) $("scene3d-busy-timer").textContent = elapsed;
  }

  function formatSecRangeText(minS, maxS) {
    const fmt = (s) => {
      const n = Math.max(1, Math.round(s));
      if (n < 60) return `${n} сек`;
      const m = (n / 60).toFixed(1).replace(/\.0$/, "");
      return `${m} мин`;
    };
    return `${fmt(minS)}–${fmt(maxS)}`;
  }

  function updateGenerateEtaHint() {
    const el = $("generate-eta-hint");
    if (!el) return;
    const eng = getSelectedEngine();
    const usePhotos = state.mediaMode !== "none" && $("use-uploaded-photos")?.checked && state.sourceMedia.length > 0;
    const nViews = usePhotos ? Math.max(1, state.selectedViewIndices.size || state.sourceMedia.length) : 1;
    const nStyles = Math.max(1, state.selectedStyles.size || 1);
    const jobs = nViews * nStyles;
    const isWarm = state.gpuStatus?.active_engine === eng;
    const perMin = eng === "sdxl" ? 55 : (eng === "sdxl_turbo" ? 50 : 11);
    const perMax = eng === "sdxl" ? 95 : (eng === "sdxl_turbo" ? 80 : 20);
    const coldMin = isWarm ? 0 : (eng === "sdxl" ? 55 : (eng === "sdxl_turbo" ? 50 : 30));
    const coldMax = isWarm ? 0 : (eng === "sdxl" ? 110 : (eng === "sdxl_turbo" ? 95 : 75));
    const totalMin = jobs * perMin + coldMin + 6;
    const totalMax = jobs * perMax + coldMax + 14;
    const warmTxt = isWarm ? "модель прогрета" : "первый прогрев модели за сессию";
    const engName = eng === "sdxl" ? "SDXL Pro HD" : (eng === "sdxl_turbo" ? "SDXL Турбо 8 шаг." : "SD 1.5 + IP-Adapter");
    const bigBatchTip = (eng !== "sd15" && nViews >= 5)
      ? `<br><span style="color:#fde047;">Для 5+ фото на 8 GB VRAM быстрее SD 1.5 (~1.5–2 мин), либо выберите 2–4 ключевых ракурса для ${engName}.</span>`
      : "";
    el.innerHTML = `Оценка ожидания (${nViews} рак. × ${nStyles} ст., ${engName}, ${warmTxt}): <b>~${formatSecRangeText(totalMin, totalMax)}</b>${!isWarm ? " • повторные запуски быстрее" : ""}${bigBatchTip}`;
  }

  function stopProgressPolling() {
    if (state.progressPollId) {
      clearInterval(state.progressPollId);
      state.progressPollId = null;
    }
  }

  function applyLiveProgress(prog) {
    if (!prog || !prog.active) return;
    const pct = Math.max(0, Math.min(100, Number(prog.percent || 0)));
    const phase = String(prog.phase || "").trim();
    if (phase && $("workspace-progress-text")) {
      $("workspace-progress-text").textContent = phase;
    }
    if ($("workspace-progress-fill")) {
      $("workspace-progress-fill").style.width = `${pct}%`;
    }
    if ($("workspace-progress-pct")) {
      $("workspace-progress-pct").textContent = `${pct}%`;
    }
    if ($("workspace-progress-eta")) {
      const eMin = Number(prog.eta_min_s || 0);
      const eMax = Number(prog.eta_max_s || 0);
      const elapsedS = prog.started_at ? Math.max(0, (Date.now() / 1000) - Number(prog.started_at)) : 0;
      if (eMax <= 0) {
        $("workspace-progress-eta").textContent = "В процессе...";
      } else if (elapsedS >= eMax) {
        $("workspace-progress-eta").textContent = "Ожидаемо: выполняется (чуть дольше расчётного)...";
      } else {
        const remMin = Math.max(5, eMin - elapsedS);
        const remMax = Math.max(remMin + 5, eMax - elapsedS);
        $("workspace-progress-eta").textContent = `Ожидаемо: ~${formatSecRangeText(remMin, remMax)}`;
      }
    }
    if (prog.gpu_free_gb != null && prog.gpu_total_gb != null) {
      const gBadge = $("gpu-badge");
      if (gBadge) {
        const fGb = Number(prog.gpu_free_gb);
        const tGb = Number(prog.gpu_total_gb);
        const gName = state.gpuStatus?.name || "CUDA GPU";
        gBadge.className = fGb < 0.8 ? "pill warn" : "pill ok";
        gBadge.textContent = `${fGb < 0.8 ? "" : ""} ${gName} • ${tGb.toFixed(1)} GB (своб. ${fGb.toFixed(2)} GB)`;
      }
    }
    if (phase && $("scene3d-busy-sub") && !$("scene3d-busy-overlay")?.classList.contains("hidden")) {
      $("scene3d-busy-sub").textContent = `${phase} (${pct}%)`;
    }
  }

  function startProgressPolling() {
    stopProgressPolling();
    if (!state.sessionId) return;
    if ($("workspace-progress-fill")) $("workspace-progress-fill").style.width = "4%";
    if ($("workspace-progress-pct")) $("workspace-progress-pct").textContent = "4%";
    if ($("workspace-progress-eta")) $("workspace-progress-eta").textContent = "Старт...";
    const pollOnce = async () => {
      if (!state.isBusy || !state.sessionId) {
        stopProgressPolling();
        return;
      }
      try {
        const res = await fetch(apiUrl(`/api/sessions/${state.sessionId}/progress`));
        if (!res.ok) return;
        const prog = await res.json();
        applyLiveProgress(prog);
      } catch (_) {}
    };
    pollOnce();
    state.progressPollId = setInterval(pollOnce, 1200);
  }

  function setBusy(isBusy, message = "", opts = {}) {
    if (!isBusy && state.stoppingInProgress) return;
    state.isBusy = Boolean(isBusy);
    const scope = (opts && opts.scope) || (isBusy ? "auto" : "none");
    state.busyScope = scope;

    const box = $("global-status-box");
    const btns = [
      "btn-generate-sidebar",
      "btn-generate-main",
      "btn-run-regen",
      "btn-run-erase",
      "btn-upload-video",
      "btn-estimate-dims",
      "btn-run-analyze",
      "btn-render-from-layout",
      "btn-render-from-layout-full3d",
      "btn-render-from-layout-360",
      "btn-upscale-3d-scene",
      "btn-preview-layout-maps",
      "btn-vol-run-regen",
      "btn-vol-erase",
      "btn-vol-undo",
      "btn-load-3d",
      "btn-3d-src-photo",
      "btn-3d-src-layout",
      "vol-use-triposr",
    ];
    for (const id of btns) {
      const b = $(id);
      if (b) b.disabled = isBusy;
    }

    const stopSidebar = $("btn-stop-sidebar");
    const stopMain = $("btn-stop-main");
    const stopTop = $("btn-topbar-stop");
    if (stopSidebar) {
      stopSidebar.classList.toggle("hidden", !isBusy);
      stopSidebar.disabled = false;
    }
    if (stopMain) {
      stopMain.classList.toggle("hidden", !isBusy);
      stopMain.disabled = false;
    }
    if (stopTop) {
      stopTop.disabled = false;
      stopTop.className = isBusy ? "btn btn-danger btn-sm" : "btn btn-sm";
      stopTop.textContent = isBusy ? "Стоп" : "Сброс GPU";
    }

    const wsBar = $("workspace-progress-bar");
    const wsText = $("workspace-progress-text");
    const s3dOverlay = $("scene3d-busy-overlay");
    const edOverlay = $("editor-busy-overlay");
    const cleanText = String(message || "").replace(/^\s*/, "").trim() || "Выполнение операции...";

    if (isBusy) {
      state.busyStartedAt = state.busyStartedAt || Date.now();
      if (!state.busyTimerId) {
        state.busyTimerId = setInterval(updateBusyTimersUI, 500);
      }
      if (wsBar && wsText) {
        wsText.textContent = cleanText;
        wsBar.classList.remove("hidden");
      }
      const in3dTab = !$("tab-scene3d")?.classList.contains("hidden");
      const inEdTab = !$("tab-editor")?.classList.contains("hidden");
      if (s3dOverlay) {
        const show3d = scope === "scene3d" || (scope === "auto" && in3dTab);
        s3dOverlay.classList.toggle("hidden", !show3d);
        if (show3d) {
          if ($("scene3d-busy-title")) $("scene3d-busy-title").textContent = cleanText;
          if ($("scene3d-busy-sub")) {
            $("scene3d-busy-sub").textContent = opts.sub || "Подождите, идёт обработка 3D-сцены и моделей";
          }
        }
      }
      if (edOverlay) {
        const showEd = scope === "editor" || (scope === "auto" && inEdTab);
        edOverlay.classList.toggle("hidden", !showEd);
        if (showEd && $("editor-busy-title")) {
          $("editor-busy-title").textContent = cleanText;
        }
      }
      updateBusyTimersUI();
    } else {
      state.busyStartedAt = 0;
      if (state.busyTimerId) {
        clearInterval(state.busyTimerId);
        state.busyTimerId = null;
      }
      wsBar?.classList.add("hidden");
      stopProgressPolling();
      if ($("workspace-progress-fill")) $("workspace-progress-fill").style.width = "0%";
      if ($("workspace-progress-pct")) $("workspace-progress-pct").textContent = "0%";
      s3dOverlay?.classList.add("hidden");
      edOverlay?.classList.add("hidden");
      update3DSourceButtons();
      updateVolUndoBadge();
    }

    if (message) {
      box.textContent = message;
      box.classList.remove("hidden");
    } else if (!isBusy) {
      box.classList.add("hidden");
    }
  }

  function beginJobSignal() {
    state.stopRequested = false;
    state.activeJobController = new AbortController();
    return state.activeJobController.signal;
  }

  function endJobSignal() {
    state.activeJobController = null;
  }

  function isCancelledError(err) {
    return Boolean(state.stopRequested || err?.name === "AbortError" || /остановлен|abort/i.test(String(err?.message || "")));
  }

  const SDXL_MODEL_DESCRIPTIONS = {
    realvis: "RealVisXL V4.0 — максимально чистый фотореализм, естественный дневной свет, аккуратные матовые стены и интерьеры в духе съёмки для журналов.",
    juggernaut: "Juggernaut-XL v9 — более выразительный контраст, тёплая киношная атмосфера, богатые фактуры дерева, ткани и декора (чуть смелее в деталях).",
  };

  function syncEngineUiAcrossTabs(source = "sidebar") {
    let eng = getSelectedEngine();
    let model = $("sdxl-model-select")?.value || "realvis";
    if (source === "scene3d-engine" && $("scene3d-engine-select")) {
      eng = $("scene3d-engine-select").value || "sd15";
      const rad = document.querySelector(`input[name="sd-engine"][value="${eng}"]`);
      if (rad) rad.checked = true;
    } else if (source === "scene3d-model" && $("scene3d-sdxl-model-select")) {
      model = $("scene3d-sdxl-model-select").value || "realvis";
      if ($("sdxl-model-select")) $("sdxl-model-select").value = model;
    }
    if ($("scene3d-engine-select") && $("scene3d-engine-select").value !== eng) {
      $("scene3d-engine-select").value = eng;
    }
    if ($("scene3d-sdxl-model-select") && $("scene3d-sdxl-model-select").value !== model) {
      $("scene3d-sdxl-model-select").value = model;
    }
    const hideModel = eng === "sd15";
    $("sdxl-model-row")?.classList.toggle("hidden", hideModel);
    $("scene3d-sdxl-model-row")?.classList.toggle("hidden", hideModel);
    const modelDesc = hideModel
      ? "epiCRealism (SD 1.5) + IP-Adapter Plus — быстрые эскизы до 768px."
      : (SDXL_MODEL_DESCRIPTIONS[model] || SDXL_MODEL_DESCRIPTIONS.realvis);
    if ($("sdxl-model-desc")) $("sdxl-model-desc").textContent = hideModel ? "" : modelDesc;
    if ($("scene3d-sdxl-model-desc")) $("scene3d-sdxl-model-desc").textContent = modelDesc;
    const badge3d = $("scene3d-active-engine");
    if (badge3d) {
      const mLabel = model === "juggernaut" ? "Juggernaut-XL v9" : "RealVisXL V4.0";
      badge3d.textContent = eng === "sd15"
        ? "SD 1.5 + IP-Adapter (epiCRealism)"
        : (eng === "sdxl_turbo"
            ? `SDXL Турбо 8 шаг. • ${mLabel}`
            : `Pro HD (SDXL) • ${mLabel}`);
    }
    const engHint = $("sd-engine-hint");
    if (engHint) {
      engHint.textContent = eng === "sd15"
        ? "SD 1.5 + IP-Adapter Plus (~10–14 с/кадр, единый стиль между ракурсами)"
        : (eng === "sdxl_turbo"
            ? "SDXL-Lightning 8 шагов + IP-Adapter Plus (~15–22 с/кадр + прогрев, 1024px)"
            : "Фотореализм Pro HD (SDXL 24 шага + IP-Adapter Plus SDXL)");
    }
    updateGenerateEtaHint();
  }

  function updateGpuBadge(gpu) {
    const badge = $("gpu-badge");
    if (!badge || !gpu) return;
    if (gpu.cuda) {
      badge.className = "pill ok";
      const gName = gpu.device_name || gpu.name || "CUDA";
      const gTotal = gpu.vram_total_gb || gpu.total_gb || "?";
      const gFree = gpu.free_gb != null ? ` (своб. ${Number(gpu.free_gb).toFixed(1)} GB)` : "";
      badge.textContent = `${gName} • ${gTotal} GB${gFree}`;
    } else {
      badge.className = "pill warn";
      badge.textContent = "CPU режим (CUDA недоступна)";
    }
    const engHint = $("sd-engine-hint");
    if (engHint) {
      const curEng = getSelectedEngine();
      const modelRow = $("sdxl-model-row");
      if (modelRow) modelRow.classList.toggle("hidden", curEng === "sd15");
      if (curEng === "sd15") {
        engHint.textContent = gpu.sd15_ip_adapter_cached
          ? "SD 1.5 + IP-Adapter Plus готовы (~10–14 с/кадр, единый стиль между ракурсами)"
          : "Быстрый эскиз (SD 1.5): быстрее в 3 раза";
      } else if (curEng === "sdxl_turbo") {
        engHint.textContent = gpu.sdxl_turbo_cached
          ? "SDXL-Lightning (8 шагов) + IP-Adapter Plus готовы (~15–22 с/кадр, 1024px)"
          : "SDXL Турбо (8 шагов): скачает LoRA (~394 МБ) при первом запуске";
      } else {
        engHint.textContent = gpu.sdxl_cached
          ? "Модель Фотореализм Pro готова к работе (IP-Adapter Plus SDXL)"
          : "При первом запуске Фотореализм Pro скачает веса (~9 ГБ)";
      }
    }
  }

  async function stopOrUnloadGeneration() {
    if (!state.sessionId || state.stoppingInProgress) return;
    const wasBusy = Boolean(state.isBusy || state.activeJobController);
    state.stopRequested = true;
    state.stoppingInProgress = true;
    const stopTop = $("btn-topbar-stop");
    const stopSidebar = $("btn-stop-sidebar");
    const stopMain = $("btn-stop-main");
    for (const el of [stopTop, stopSidebar, stopMain]) {
      if (el) el.disabled = true;
    }
    if (stopTop) stopTop.textContent = wasBusy ? "Остановка..." : "Очистка...";

    try {
      state.activeJobController?.abort();
    } catch (_) {}

    const box = $("global-status-box");
    if (box) {
      box.textContent = wasBusy ? "Остановка генерации и выгрузка моделей из GPU/RAM..." : "Очистка кэша моделей из GPU/RAM...";
      box.classList.remove("hidden");
    }

    try {
      const res = await apiFetch(`/api/sessions/${state.sessionId}/stop`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ unload: true }),
      });
      if (res?.gpu) updateGpuBadge(res.gpu);
      const freeTxt = res?.gpu?.cuda && res.gpu.free_gb != null ? ` (свободно VRAM: ${Number(res.gpu.free_gb).toFixed(2)} ГБ)` : "";
      if (wasBusy) {
        showToast(`Генерация остановлена, память моделей очищена${freeTxt}`, "info");
      } else {
        showToast(`Модели выгружены, память GPU/RAM очищена${freeTxt}`, "ok");
      }
    } catch (err) {
      showToast(`Не удалось выполнить сброс памяти: ${err.message}`, "error");
    } finally {
      state.stoppingInProgress = false;
      endJobSignal();
      setBusy(false, "");
    }
  }

  async function apiFetch(path, options = {}) {
    const resp = await fetch(apiUrl(path), options);
    const contentType = resp.headers.get("content-type") || "";
    if (!resp.ok) {
      let detail = `HTTP ${resp.status}`;
      if (contentType.includes("application/json")) {
        const errData = await resp.json().catch(() => null);
        if (errData && errData.detail !== undefined) {
          if (typeof errData.detail === "string") {
            detail = errData.detail;
          } else if (Array.isArray(errData.detail)) {
            detail = errData.detail
              .map((item) => {
                if (typeof item === "string") return item;
                const loc = Array.isArray(item.loc) ? item.loc.slice(-2).join(".") : "";
                return loc ? `${loc}: ${item.msg || JSON.stringify(item)}` : item.msg || JSON.stringify(item);
              })
              .join("; ");
          } else {
            detail = JSON.stringify(errData.detail);
          }
        }
      } else {
        detail = (await resp.text().catch(() => "")) || detail;
      }
      throw new Error(detail);
    }
    if (contentType.includes("application/json")) {
      return resp.json();
    }
    return resp;
  }

  function switchTab(tabName) {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tab === tabName);
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      const isTarget = panel.id === `tab-${tabName}`;
      panel.classList.toggle("hidden", !isTarget);
      if (isTarget) {
        panel.classList.remove("tab-enter");
        void panel.offsetWidth;
        panel.classList.add("tab-enter");
      }
    });
    window.UIKit?.syncTabIndicator?.();
    document.body.classList.remove("sidebar-open");
    if (tabName === "editor") {
      syncMaskCanvasGeometry();
    }
    if (tabName === "scene3d") {
      ensure3DReady();
      requestAnimationFrame(() => window.ProjectDesign3D?.resizeRendererToHost?.());
    } else if (window.ProjectDesign3D) {
      if (window.ProjectDesign3D.isFullscreen) {
        window.ProjectDesign3D.toggleFullscreen3D(false);
      }
      window.ProjectDesign3D.clearKeys();
    }
  }

  async function downloadFileClean(urlOrPath, filename) {
    const fullUrl = apiUrl(urlOrPath);
    if (!fullUrl) return;
    try {
      const resp = await fetch(fullUrl);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const blob = await resp.blob();
      const objUrl = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = objUrl;
      a.download = filename || "design.png";
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(objUrl), 2500);
      showToast(`Сохранено: ${filename || "файл"}`, "ok");
    } catch (_) {
      window.open(fullUrl, "_blank");
    }
  }

  let _pendingSaveAction = null;

  async function ensureExportRootLoaded() {
    if (state.exportRootPath && state.exportRootPath !== "Project_Results/") return state.exportRootPath;
    try {
      const info = await apiFetch("/api/export-info");
      if (info?.default_root) {
        state.exportRootPath = info.default_root;
        if ($("save-dest-root-path")) $("save-dest-root-path").textContent = info.default_root;
      }
    } catch (_) {}
    return state.exportRootPath || "Project_Results/";
  }

  async function executeDiskExport(diskPayload, targetDir = "") {
    if (!state.sessionId || !diskPayload) return false;
    try {
      const resp = await apiFetch(`/api/sessions/${state.sessionId}/export-to-disk`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...diskPayload, target_dir: targetDir || "" }),
      });
      state.lastSavedDiskPath = resp.path || resp.dir || "";
      if ($("save-dest-result")) $("save-dest-result").classList.remove("hidden");
      if ($("save-dest-result-text")) $("save-dest-result-text").textContent = `Сохранено: ${resp.filename || resp.path}`;
      showToast(`Сохранено: ${resp.filename || resp.path}`, "ok");
      return true;
    } catch (err) {
      showToast(`Ошибка сохранения на диск: ${err.message}`, "error");
      return false;
    }
  }

  async function promptSaveDestination({ kind, label, filename, diskPayload, browserDownloadFn }) {
    if (state.saveDestPref === "root" && diskPayload) {
      return executeDiskExport(diskPayload, "");
    }
    if (state.saveDestPref === "browser" && typeof browserDownloadFn === "function") {
      return browserDownloadFn();
    }
    _pendingSaveAction = { kind, label, filename, diskPayload, browserDownloadFn };
    if ($("save-dest-desc")) {
      $("save-dest-desc").textContent = `Файл: ${label || filename || kind}. Выберите место сохранения:`;
    }
    if ($("save-dest-result")) $("save-dest-result").classList.add("hidden");
    await ensureExportRootLoaded();
    $("save-destination-modal")?.classList.remove("hidden");
  }

  function downloadReadyDesignZip() {
    if (!state.sessionId || (!state.activeVariantStyle && !state.hasPhoto3D && !state.hasLayout3D)) {
      showToast("Сначала сгенерируйте хотя бы один дизайн-вариант", "error");
      return;
    }
    const stParam = state.activeVariantStyle ? `&style=${encodeURIComponent(state.activeVariantStyle)}` : "";
    const srcParam = encodeURIComponent(state.active3DSource || "auto");
    const url = `/api/sessions/${state.sessionId}/download-design?scene_source=${srcParam}${stParam}&v=${state.regenVersion}`;
    const fname = `design_project_${state.sessionId}.zip`;
    promptSaveDestination({
      kind: "zip",
      label: "Архив проекта (.zip)",
      filename: fname,
      diskPayload: { kind: "zip", style: state.activeVariantStyle || undefined },
      browserDownloadFn: () => downloadFileClean(url, fname),
    });
  }

  async function exportEstimateCsv() {
    const editable = _getEditableEstimateRows();
    if (state.customEstimateActive || editable.some((r) => r._edited)) {
      await saveCustomEstimateRows(true, false);
    }
    const activeVar = state.activeVariantStyle
      ? (state.variants[state.activeVariantStyle] || state.layoutVariants[state.activeVariantStyle])
      : null;
    const rows = (Array.isArray(state.liveEstimateRows) && state.liveEstimateRows.length)
      ? state.liveEstimateRows
      : (activeVar?.inspection_summary?.estimate_rows || []);
    if (!rows.length) {
      showToast("Сначала добавьте позиции или сгенерируйте вариант со сметой", "error");
      return;
    }
    const lines = ["Позиция;Габариты / Объём;Источник;Стоимость;Ссылка;Комментарий"];
    for (const r of rows) {
      const cols = [
        String(r.item || r.name || "").replace(/;/g, ","),
        String(r.size || r.qty || "—").replace(/;/g, ","),
        String(r.source_tag || "").replace(/;/g, ","),
        String(r.price || r.cost_str || "—").replace(/;/g, ","),
        String(r.url || "").replace(/;/g, ","),
        String(r.note || "").replace(/;/g, ",").replace(/\n/g, " "),
      ];
      lines.push(cols.join(";"));
    }
    const csvBytes = "\ufeff" + lines.join("\n");
    promptSaveDestination({
      kind: "csv",
      label: "Смета проекта (.csv)",
      filename: `smeta_${state.sessionId || "project"}.csv`,
      diskPayload: { kind: "csv" },
      browserDownloadFn: () => {
        const blob = new Blob([csvBytes], { type: "text/csv;charset=utf-8;" });
        const objUrl = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = objUrl;
        a.download = `smeta_${state.sessionId || "project"}.csv`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(objUrl), 2500);
        showToast("Смета выгружена в CSV (Excel)", "ok");
      },
    });
  }

  function exportProjectJson() {
    const cfg = collectRoomConfig();
    const layout = window.ProjectDesign3D?.getLayout() || null;
    const bundle = {
      app: "ProjectDesign Studio",
      version: 1,
      saved_at: new Date().toISOString(),
      config: cfg,
      wishes: $("wishes-input")?.value || "",
      custom_prompt: $("custom-prompt")?.value || "",
      layout_3d: layout,
    };
    const blob = new Blob([JSON.stringify(bundle, null, 2)], { type: "application/json" });
    const objUrl = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = objUrl;
    a.download = `project_${state.sessionId || "room"}.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(objUrl), 2500);
    showToast("Файл проекта (.json) сохранён!", "ok");
  }

  async function importProjectJson(file) {
    if (!file) return;
    try {
      const txt = await file.text();
      const data = JSON.parse(txt);
      const cfg = data.config || {};
      if (cfg.room_type && $("room-type")) $("room-type").value = cfg.room_type;
      if (cfg.budget_tier && $("budget-tier")) $("budget-tier").value = cfg.budget_tier;
      if (cfg.light_type && $("light-type")) $("light-type").value = cfg.light_type;
      if (cfg.window_wall && $("window-wall")) $("window-wall").value = cfg.window_wall;
      if (cfg.door_wall && $("door-wall")) $("door-wall").value = cfg.door_wall;
      if (cfg.seed != null && $("seed-input")) $("seed-input").value = String(cfg.seed);
      if (typeof data.wishes === "string" && $("wishes-input")) $("wishes-input").value = data.wishes;
      if (typeof data.custom_prompt === "string" && $("custom-prompt")) $("custom-prompt").value = data.custom_prompt;
      syncRoomDimsFromConfig(cfg);
      syncSelectPills();

      if (data.layout_3d && state.sessionId) {
        await apiFetch(`/api/sessions/${state.sessionId}/layout-3d`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ layout_3d: data.layout_3d }),
        });
        window.ProjectDesign3D?.setLayout(data.layout_3d);
      }
      $("server-popover")?.classList.add("hidden");
      showToast("Проект успешно загружен!", "ok");
    } catch (err) {
      showToast(`Не удалось открыть файл проекта: ${err.message}`, "error");
    }
  }

  function syncHeaderAndPassport() {
    const rt = $("room-type")?.value || "ProjectDesign Studio";
    const w = parseFloat($("width-m")?.value) || 3.2;
    const l = parseFloat($("length-m")?.value) || 4.2;
    const h = parseFloat($("ceiling-h")?.value) || 2.7;
    const areaTxt = `${(w * l).toFixed(1)} м²`;
    if ($("area-display")) $("area-display").textContent = areaTxt;
    if ($("quick-area-badge")) $("quick-area-badge").textContent = areaTxt;
    if ($("header-area-badge")) $("header-area-badge").textContent = areaTxt;
    if ($("header-room-title")) {
      const cleanRoom = rt.includes("Авто") ? "Новый проект" : rt;
      $("header-room-title").textContent = cleanRoom;
    }
    if ($("quick-room-type") && $("quick-room-type").value !== rt) {
      $("quick-room-type").value = rt;
    }
    if ($("quick-width-m") && document.activeElement !== $("quick-width-m")) {
      $("quick-width-m").value = String(w);
    }
    if ($("quick-length-m") && document.activeElement !== $("quick-length-m")) {
      $("quick-length-m").value = String(l);
    }
    if ($("quick-ceiling-h") && document.activeElement !== $("quick-ceiling-h")) {
      $("quick-ceiling-h").value = String(h);
    }
    const bVal = $("budget-tier")?.value || "";
    const lVal = $("light-type")?.value || "";
    document.querySelectorAll('[data-quick-seg="budget-tier"] .seg-pill-btn').forEach((b) => {
      b.classList.toggle("active", b.dataset.pillVal === bVal);
    });
    document.querySelectorAll('[data-quick-seg="light-type"] .seg-pill-btn').forEach((b) => {
      b.classList.toggle("active", b.dataset.pillVal === lVal);
    });
    if ($("header-style-badge")) {
      const st = $("scene3d-style-select")?.value || state.activeVariantStyle || Array.from(state.selectedStyles || [])[0] || "";
      const eng = document.querySelector('input[name="sd-engine"]:checked')?.value || "sd15";
      const engLabel = eng === "sdxl" ? "SDXL" : (eng === "sdxl_turbo" ? "Turbo" : "SD 1.5");
      $("header-style-badge").textContent = st ? `${st.split(" (")[0]} • ${engLabel}` : engLabel;
    }
    const curMode = document.querySelector('input[name="gen-mode"]:checked')?.value || "full_design";
    document.querySelectorAll("[data-quick-mode]").forEach((b) => {
      b.classList.toggle("active", b.dataset.quickMode === curMode);
    });
    const photoBadge = $("rail-photo-count");
    if (photoBadge) {
      const cnt = state.sourceMedia?.length || 0;
      photoBadge.textContent = String(cnt);
      photoBadge.classList.toggle("hidden", cnt === 0);
    }
  }

  function initPassportStripSync() {
    $("btn-open-passport-drawer")?.addEventListener("click", () => {
      document.body.classList.toggle("sidebar-open");
    });
    $("btn-header-cmdk")?.addEventListener("click", () => {
      window.UIKit?.openCommandPalette?.();
    });
    $("quick-room-type")?.addEventListener("change", (e) => {
      const rt = $("room-type");
      if (rt) {
        rt.value = e.target.value;
        rt.dispatchEvent(new Event("change", { bubbles: true }));
      }
      syncHeaderAndPassport();
    });
    [["quick-width-m", "width-m"], ["quick-length-m", "length-m"], ["quick-ceiling-h", "ceiling-h"]].forEach(([qId, sId]) => {
      $(qId)?.addEventListener("input", (e) => {
        const dst = $(sId);
        if (dst) {
          dst.value = e.target.value;
          dst.dispatchEvent(new Event("input", { bubbles: true }));
        }
        syncHeaderAndPassport();
      });
    });
    ["room-type", "width-m", "length-m", "ceiling-h", "budget-tier", "light-type", "scene3d-style-select"].forEach((id) => {
      $(id)?.addEventListener("change", syncHeaderAndPassport);
      $(id)?.addEventListener("input", syncHeaderAndPassport);
    });
    document.querySelectorAll("[data-quick-seg]").forEach((row) => {
      const targetId = row.dataset.quickSeg;
      row.addEventListener("click", (e) => {
        const btn = e.target.closest(".seg-pill-btn");
        if (!btn) return;
        const sel = $(targetId);
        if (sel) {
          sel.value = btn.dataset.pillVal;
          sel.dispatchEvent(new Event("change", { bubbles: true }));
        }
        syncHeaderAndPassport();
      });
    });
    document.querySelectorAll("[data-quick-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const radio = document.querySelector(`input[name="gen-mode"][value="${btn.dataset.quickMode}"]`);
        if (radio) {
          radio.checked = true;
          radio.dispatchEvent(new Event("change", { bubbles: true }));
        }
        syncHeaderAndPassport();
      });
    });
    document.querySelectorAll('input[name="gen-mode"]').forEach((r) => {
      r.addEventListener("change", syncHeaderAndPassport);
    });
    document.querySelectorAll("[data-prompt-chip]").forEach((chip) => {
      chip.addEventListener("click", () => {
        const ta = $("custom-prompt");
        if (!ta) return;
        const txt = chip.dataset.promptChip || "";
        ta.value = ta.value.trim() ? `${ta.value.trim()}, ${txt}` : txt;
        ta.dispatchEvent(new Event("input", { bubbles: true }));
      });
    });
    syncHeaderAndPassport();
  }

  function updateAreaDisplay() {
    syncHeaderAndPassport();
  }

  function isAutoWall(val) {
    const s = String(val || "").trim().toLowerCase();
    return !s || s.includes("авто") || s === "auto";
  }

  function updateRoomInputsLockState() {
    const autoOn = $("auto-dims-toggle") ? Boolean($("auto-dims-toggle").checked) : false;
    const isTextMode = state.mediaMode === "none";

    ["width-m", "length-m", "ceiling-h"].forEach((id) => {
      const el = $(id);
      if (!el) return;
      el.disabled = false;
      el.title = "Можно редактировать вручную или оценить по съёмке кнопкой «Оценить»";
    });

    const noteEl = $("auto-dims-note");
    if (noteEl && !autoOn && !isTextMode) {
      if (!noteEl.dataset.customNote) {
        noteEl.textContent = "По умолчанию расчёт габаритов отключён (техсцена строится под произвольную площадь). Включите «Авто по съёмке» или нажмите «Оценить» при желании.";
        noteEl.style.color = "var(--text-muted)";
      }
    } else if (noteEl && autoOn && !state.dimsReady && !isTextMode) {
      noteEl.textContent = state.sourceMedia.length
        ? "Включено авто по съёмке: нажмите «Оценить» для расчёта по фото."
        : "Загрузите фото или видео — габариты оценятся по съёмке.";
      noteEl.style.color = "var(--text-muted)";
    } else if (noteEl && isTextMode && !state.dimsReady) {
      noteEl.textContent = "Режим без фото: задайте примерные габариты вручную.";
      noteEl.style.color = "var(--text-muted)";
    }

    const winSel = $("window-wall");
    const doorSel = $("door-wall");
    const wallsNote = $("walls-auto-note");
    if (isTextMode && wallsNote) {
      const winAuto = winSel ? isAutoWall(winSel.value) : false;
      const doorAuto = doorSel ? isAutoWall(doorSel.value) : false;
      winSel?.classList.toggle("field-warn-ring", winAuto);
      doorSel?.classList.toggle("field-warn-ring", doorAuto);
      if (winAuto || doorAuto) {
        wallsNote.textContent = "Без фото выберите стены окна и двери вручную (иначе используются Север/Юг).";
        wallsNote.style.color = "#fbbf24";
      } else {
        wallsNote.textContent = "Стороны окна и двери заданы вручную.";
        wallsNote.style.color = "var(--text-muted)";
      }
    } else {
      winSel?.classList.remove("field-warn-ring");
      doorSel?.classList.remove("field-warn-ring");
    }
  }

  function syncRoomDimsFromConfig(cfg) {
    if (!cfg || typeof cfg !== "object") return;
    if (cfg.width_m != null) $("width-m").value = String(Number(cfg.width_m).toFixed(1));
    if (cfg.length_m != null) $("length-m").value = String(Number(cfg.length_m).toFixed(1));
    if (cfg.ceiling_h != null) $("ceiling-h").value = String(Number(cfg.ceiling_h).toFixed(1));
    if (cfg.window_wall && $("window-wall")) $("window-wall").value = cfg.window_wall;
    if (cfg.door_wall && $("door-wall")) $("door-wall").value = cfg.door_wall;
    if ($("auto-dims-toggle") && typeof cfg.auto_dims === "boolean") {
      $("auto-dims-toggle").checked = cfg.auto_dims;
    }
    if (typeof cfg.dims_ready === "boolean") {
      state.dimsReady = cfg.dims_ready;
    } else if (cfg.dims_estimated_source === "vggt_1b") {
      state.dimsReady = true;
    }

    const noteEl = $("auto-dims-note");
    if (noteEl) {
      if (state.dimsReady && cfg.dims_estimated_source === "vggt_1b") {
        noteEl.textContent = `Определено по съёмке (VGGT): ~${Number(cfg.width_m).toFixed(1)} × ${Number(cfg.length_m).toFixed(1)} × ${Number(cfg.ceiling_h || 2.7).toFixed(1)} м (можно править)`;
        noteEl.style.color = "var(--accent-strong)";
      } else if (state.dimsReady && cfg.dims_estimated_source && cfg.dims_estimated_source !== "manual") {
        noteEl.textContent = `Определено автоматически: ~${Number(cfg.width_m).toFixed(1)} × ${Number(cfg.length_m).toFixed(1)} × ${Number(cfg.ceiling_h || 2.7).toFixed(1)} м (можно править)`;
        noteEl.style.color = "var(--accent-strong)";
      } else if (cfg.auto_dims === false || cfg.dims_estimated_source === "manual") {
        noteEl.textContent = "Габариты в ручном режиме (техсцена автоматически подстроится под мебель).";
        noteEl.style.color = "var(--text-muted)";
      }
    }

    const wallsNote = $("walls-auto-note");
    if (wallsNote && state.mediaMode !== "none") {
      if (cfg.window_wall_source === "cv_auto" || cfg.door_wall_source === "cv_auto" || cfg.door_wall_source === "unseen_default") {
        const winTxt = cfg.window_detected ? `Окно: ${cfg.window_wall}` : `Окно: ${cfg.window_wall} (по умолчанию)`;
        const doorTxt = cfg.door_detected ? `Дверь: ${cfg.door_wall}` : `Дверь не видна в кадре — ${cfg.door_wall} (уточните при необходимости)`;
        wallsNote.textContent = `${winTxt} • ${doorTxt}`;
        wallsNote.style.color = cfg.door_detected ? "var(--accent-strong)" : "var(--warn)";
      } else {
        wallsNote.textContent = "Окно и дверь определятся при анализе съёмки (можно поправить вручную).";
        wallsNote.style.color = "var(--text-muted)";
      }
    }

    updateRoomInputsLockState();
    updateAreaDisplay();
  }

  function getSelectedSdxlModel() {
    return $("sdxl-model-select")?.value || "realvis";
  }

  function getSelectedEngine() {
    const engineRadio = document.querySelector('input[name="sd-engine"]:checked');
    return engineRadio ? engineRadio.value : "sd15";
  }

  function collectRoomConfig() {
    const modeRadio = document.querySelector('input[name="gen-mode"]:checked');
    return {
      room_type: $("room-type").value,
      width_m: parseFloat($("width-m").value) || 3.2,
      length_m: parseFloat($("length-m").value) || 4.2,
      ceiling_h: parseFloat($("ceiling-h").value) || 2.7,
      auto_dims: $("auto-dims-toggle") ? Boolean($("auto-dims-toggle").checked) : false,
      budget_tier: $("budget-tier").value,
      light_type: $("light-type").value,
      window_wall: $("window-wall").value,
      door_wall: $("door-wall").value,
      seed: parseInt($("seed-input").value, 10) || 42,
      mode: modeRadio ? modeRadio.value : "full_design",
      engine: getSelectedEngine(),
      sdxl_model: getSelectedSdxlModel(),
      model_profile_id: state.activeModelProfileId || undefined,
    };
  }

  // ---- Health & Styles & Seeds ----
  async function loadHealth() {
    try {
      const data = await apiFetch("/api/health");
      state.gpuStatus = data.gpu || {};
      updateGpuBadge(state.gpuStatus);
      $("rail-gpu-dot")?.classList.remove("offline");
      updateGenerateEtaHint();
    } catch (err) {
      $("gpu-badge").className = "pill warn";
      $("gpu-badge").textContent = "Нет связи с API";
      $("rail-gpu-dot")?.classList.add("offline");
      showToast(`Ошибка подключения к серверу: ${err.message}`, "error");
    }
  }

  async function loadStylesCatalog() {
    const data = await apiFetch("/api/styles");
    state.styles = data.styles || [];
    state.noStyleKey = data.no_style_key || state.noStyleKey;
    state.noStyleHint = data.no_style_hint || "";
    state.interiorPresets = data.interior_edit_presets || {};
    state.exteriorPresets = data.exterior_edit_presets || {};

    $("no-style-hint-banner").innerHTML = `<b>Подсказка:</b> ${escapeHtml(cleanDisplayText(state.noStyleHint))}`;
    renderStylesGrid();
    populateScene3DStyleSelect();
    populateEditPresets();
  }

  function populateScene3DStyleSelect() {
    const sel = $("scene3d-style-select");
    if (!sel) return;
    const prev = sel.value || state.activeVariantStyle || Array.from(state.selectedStyles)[0] || "Скандинавский (Scandi)";
    sel.innerHTML = "";
    for (const st of state.styles || []) {
      const opt = document.createElement("option");
      opt.value = st.name;
      opt.textContent = st.name;
      if (st.name === prev) opt.selected = true;
      sel.appendChild(opt);
    }
    if (!sel.value && sel.options.length) {
      const scandi = Array.from(sel.options).find((o) => o.value.includes("Scandi") || o.value.includes("Скандинав"));
      sel.value = scandi ? scandi.value : sel.options[0].value;
    }
    window.UIKit?.syncStylePicker?.();
    syncHeaderAndPassport();
    checkTechSceneStyleMismatch();
  }

  const _JS_STYLE_TOKEN_GROUPS = {
    scandi: ["scandinavian", "nordic", "сканди", "light oak"],
    japandi: ["japandi", "wabi-sabi", "джапанди", "walnut", "microcement"],
    minimalism: ["minimalist", "минимализм", "alabaster"],
    loft: ["loft", "лофт", "concrete", "brick", "steel frame"],
    neoclassic: ["neoclassical", "неоклассик", "moldings", "herringbone"],
    hitech: ["high-tech", "хай-тек", "хайтек", "futuristic", "chrome"],
    eco: ["biophilic", "eco", "эко", "биофиль", "rattan", "limewash"],
    midcentury: ["mid-century", "teak", "mustard"],
    provence: ["provence", "прованс", "lavender"],
    mediterranean: ["mediterranean", "средиземномор", "terracotta", "azure"],
    art_deco: ["art deco", "арт-деко", "ардеко", "emerald velvet", "marble"],
    boho: ["boho", "бохо", "macrame", "kilim"],
    zen: ["japanese zen", "дзен", "shoji", "tatami"],
    classic: ["warm classic", "классический", "wainscoting"],
  };

  function _extractJsStyleTokens(text) {
    const low = String(text || "").toLowerCase();
    const out = new Set();
    for (const [k, kws] of Object.entries(_JS_STYLE_TOKEN_GROUPS)) {
      if (kws.some((kw) => low.includes(kw))) out.add(k);
    }
    return out;
  }

  function checkTechSceneStyleMismatch() {
    const banner = $("scene3d-style-mismatch-warn");
    const txtEl = $("scene3d-style-mismatch-text");
    if (!banner || !txtEl) return false;
    const chosenStyle = $("scene3d-style-select")?.value || "";
    const chosenPrompt = $("scene3d-custom-prompt")?.value.trim() || "";
    const strictOn = Boolean($("toggle-strict-consistency")?.checked ?? true);
    const { shots } = getActiveCatalogStyleAndShots();
    if (!shots.length || !strictOn) {
      banner.classList.add("hidden");
      return false;
    }
    const refId = $("strict-ref-shot-select")?.value || "";
    const refShot = shots.find((s) => s.id === refId) || shots.find((s) => s.is_reference) || shots[0];
    if (!refShot) {
      banner.classList.add("hidden");
      return false;
    }
    const refStyle = String(refShot.gen_style || refShot.style || "").trim();
    const refPrompt = String(refShot.prompt_en || "") + " " + String(refShot.custom_prompt || "");
    const refTokens = new Set((refShot.style_fingerprint?.style_tokens || []).filter((t) => t in _JS_STYLE_TOKEN_GROUPS));
    if (!refTokens.size) {
      _extractJsStyleTokens(refStyle + " " + refPrompt).forEach((t) => refTokens.add(t));
    }
    const newTokens = _extractJsStyleTokens(chosenStyle + " " + chosenPrompt);
    const styleDiffers = Boolean(refStyle && chosenStyle && refStyle.toLowerCase() !== chosenStyle.toLowerCase());
    let promptConflict = false;
    if (refTokens.size && newTokens.size) {
      const overlap = Array.from(newTokens).some((t) => refTokens.has(t));
      if (!overlap) promptConflict = true;
    } else if (chosenStyle.toLowerCase().includes("без стиля") && chosenPrompt && chosenPrompt.toLowerCase() !== String(refShot.custom_prompt || "").trim().toLowerCase()) {
      promptConflict = true;
    }

    if (styleDiffers || promptConflict) {
      const reason = styleDiffers
        ? `Эталон каталога создан в стиле «${refStyle}», а сейчас выбран «${chosenStyle}».`
        : `Новый промпт заметно расходится по стилю с эталонным кадром («${refStyle}»).`;
      txtEl.textContent = `${reason} Чтобы старый эталон IP-Adapter не перекрасил новый стиль, создайте отдельный каталог или отключите привязку.`;
      banner.classList.remove("hidden");
      return true;
    }
    banner.classList.add("hidden");
    return false;
  }

  function syncPdfModeUi() {
    const modeSel = $("pdf-layout-mode");
    const chkCol = $("pdf-inc-collage");
    const tmplSel = $("pdf-collage-template");
    const mode = modeSel?.value === "cards" ? "cards" : "collage_only";
    if (modeSel) modeSel.value = mode;
    if (chkCol) chkCol.checked = (mode === "collage_only");
    if (tmplSel) {
      tmplSel.disabled = (mode === "cards");
      tmplSel.parentElement?.style && (tmplSel.parentElement.style.opacity = mode === "cards" ? "0.52" : "1");
    }
  }

  function collectPdfOptionsPayload() {
    const mode = $("pdf-layout-mode")?.value === "cards" ? "cards" : "collage_only";
    const diagVal = $("pdf-edit-diagnosis")?.value.trim() || "";
    const matVal = $("pdf-edit-materials")?.value.trim() || "";
    const zonVal = $("pdf-edit-zoning")?.value.trim() || "";
    const lightVal = $("pdf-edit-lighting")?.value.trim() || "";
    return {
      project_title: $("pdf-project-title")?.value.trim() || "",
      designer_name: $("pdf-designer-name")?.value.trim() || "",
      room_name_override: $("pdf-room-override")?.value.trim() || "",
      client_note: $("pdf-client-note")?.value.trim() || "",
      diagnosis_override: diagVal || null,
      materials_override: matVal || null,
      zoning_override: zonVal ? zonVal.split(/\r?\n/).map((s) => s.trim()).filter(Boolean) : null,
      lighting_override: lightVal ? lightVal.split(/\r?\n/).map((s) => s.trim()).filter(Boolean) : null,
      include_diagnosis: Boolean($("pdf-inc-diagnosis")?.checked ?? true),
      include_palette: Boolean($("pdf-inc-palette")?.checked ?? true),
      include_photo_redesign: Boolean($("pdf-inc-photo-redesign")?.checked ?? true),
      include_collage: mode === "collage_only",
      include_floorplan: Boolean($("pdf-inc-floorplan")?.checked ?? true),
      include_estimate: Boolean($("pdf-inc-estimate")?.checked ?? true),
      layout_mode: mode,
      collage_template: $("pdf-collage-template")?.value || "auto",
      cover_shot_id: state.pdfCoverShotId || null,
    };
  }

  function syncSelectPills() {
    document.querySelectorAll(".seg-pills-row[data-pill-target]").forEach((row) => {
      const sel = $(row.dataset.pillTarget);
      if (!sel) return;
      row.querySelectorAll(".seg-pill-btn").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.pillVal === sel.value);
      });
    });
  }

  function styleMatchesFilter(st, filter) {
    if (!filter || filter === "all" || st.is_no_style) return true;
    const name = String(st.name || "").toLowerCase();
    if (filter === "light") {
      return /(сканд|джапанди|эко|прованс|средизем|дзен|scandi|japandi)/.test(name);
    }
    if (filter === "modern") {
      return /(минимал|лофт|контемпорари|хай-тек|mid-century|loft|tech)/.test(name);
    }
    if (filter === "classic") {
      return /(неоклассик|арт-деко|бохо|классич)/.test(name);
    }
    return true;
  }

  function renderStylesGrid() {
    const grid = $("styles-grid");
    grid.innerHTML = "";
    let _stIdx = 0;
    for (const st of state.styles) {
      if (!styleMatchesFilter(st, state.styleFilter)) continue;
      const card = document.createElement("div");
      const isSelected = state.selectedStyles.has(st.name);
      card.className = `style-card ui-reveal ${st.is_no_style ? "no-style-card" : ""} ${isSelected ? "selected" : ""}`;
      card.style.setProperty("--stagger-i", String(Math.min(_stIdx++, 10)));
      card.title = `${st.name}${st.desc ? " — " + st.desc : ""}`;

      const colors = Array.isArray(st.colors) ? st.colors : [];
      const hexes = colors.map((c) => c.hex).filter(Boolean);
      const stripBg = st.is_no_style
        ? "linear-gradient(125deg, rgba(245,158,11,0.38), rgba(14,165,233,0.22))"
        : hexes.length >= 2
          ? `linear-gradient(125deg, ${hexes.slice(0, 4).join(", ")})`
          : hexes[0] || "linear-gradient(125deg, #1e293b, #334155)";

      const swatches = colors
        .slice(0, 4)
        .map((c) => `<span class="swatch-dot" title="${escapeHtml(c.name)}" style="background:${escapeHtml(c.hex)}"></span>`)
        .join("");

      card.innerHTML = `
        <div class="style-mood-strip" style="background:${escapeHtml(stripBg)};">
          <div class="swatches-row">${swatches}</div>
          <span class="style-check-badge">${isSelected ? "✓" : ""}</span>
        </div>
        <div class="style-card-body">
          <div class="style-card-head">${escapeHtml(String(st.name || "").replace(/^✨\s*/, ""))}</div>
          <div class="style-card-desc">${escapeHtml(st.desc)}</div>
        </div>
      `;

      card.addEventListener("click", () => {
        if (state.selectedStyles.has(st.name)) {
          state.selectedStyles.delete(st.name);
        } else {
          state.selectedStyles.add(st.name);
        }
        renderStylesGrid();
      });
      grid.appendChild(card);
    }

    $("selected-styles-count").textContent = `выбрано: ${state.selectedStyles.size}`;
    updateGenerateEtaHint();
    const promptEl = $("custom-prompt");
    if (state.selectedStyles.has(state.noStyleKey)) {
      promptEl.style.borderColor = "#f59e0b";
    } else {
      promptEl.style.borderColor = "";
    }
  }

  async function refreshSeedsList() {
    const data = await apiFetch("/api/seeds");
    const seeds = data.seeds || [];
    $("saved-seeds-count").textContent = String(seeds.length);
    const list = $("saved-seeds-list");
    list.innerHTML = "";
    if (!seeds.length) {
      list.innerHTML = `<div style="font-size:12px; color:var(--text-muted);">Сохранённых Seed пока нет</div>`;
      return;
    }
    for (const item of seeds) {
      const row = document.createElement("div");
      row.className = "seed-item";
      row.innerHTML = `
        <div class="seed-item-meta" title="${escapeHtml(item.note)}">
          <b>${escapeHtml(item.seed)}</b> — ${escapeHtml(item.note)}
        </div>
        <div class="inline-row">
          <button class="btn btn-sm" data-apply-seed="${item.seed}" type="button">Применить</button>
          <button class="btn btn-sm btn-danger" data-del-seed="${item.seed}" type="button" title="Удалить Seed" aria-label="Удалить Seed">${iconBtn("trash", "×")}</button>
        </div>
      `;
      row.querySelector("[data-apply-seed]").addEventListener("click", () => {
        $("seed-input").value = String(item.seed);
        showToast(`Применён Seed ${item.seed}`, "ok");
      });
      row.querySelector("[data-del-seed]").addEventListener("click", async () => {
        await apiFetch(`/api/seeds/${item.seed}`, { method: "DELETE" });
        await refreshSeedsList();
        showToast(`Seed ${item.seed} удалён`);
      });
      list.appendChild(row);
    }
  }

  async function generateRandomSeedOnly() {
    const data = await apiFetch("/api/seeds/random", { method: "POST" });
    $("seed-input").value = String(data.seed);
    showToast(`Новый случайный Seed: ${data.seed} (генерация не запущена)`, "ok");
  }

  async function saveCurrentSeed() {
    const seedVal = parseInt($("seed-input").value, 10);
    if (Number.isNaN(seedVal) || seedVal < 0) {
      showToast("Введите корректное число Seed", "error");
      return;
    }
    const note = $("seed-note").value.trim();
    await apiFetch("/api/seeds/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ seed: seedVal, note }),
    });
    $("seed-note").value = "";
    await refreshSeedsList();
    showToast(`Seed ${seedVal} сохранён`, "ok");
  }

  function markDirty() {
    state.isDirty = true;
    const dot = $("unsaved-dot");
    if (dot) dot.classList.remove("hidden");
  }

  function clearDirty() {
    state.isDirty = false;
    const dot = $("unsaved-dot");
    if (dot) dot.classList.add("hidden");
  }

  function syncExperimentalModelsVisibility() {
    const on = Boolean(state.experimentalModelsEnabled);
    const chk = $("toggle-experimental-models");
    if (chk) chk.checked = on;
    document.querySelectorAll(".experimental-model-opt").forEach((el) => {
      el.classList.toggle("hidden", !on);
      el.disabled = !on;
    });
    const det = $("experimental-models-sidebar");
    if (det && on) det.open = true;
    if (!on) {
      const cur = getSelectedEngine();
      if (cur === "sdxl" || cur === "sdxl_turbo") {
        const rad = document.querySelector('input[name="sd-engine"][value="sd15"]');
        if (rad) rad.checked = true;
        if ($("scene3d-engine-select")) $("scene3d-engine-select").value = "sd15";
        syncEngineUiAcrossTabs("sidebar");
      }
    }
  }

  function syncExperimental3DVisibility() {
    const on = Boolean(state.experimental3DEnabled);
    const chk = $("toggle-experimental-3d");
    if (chk) chk.checked = on;
    document.querySelectorAll(".experimental-3d-control").forEach((el) => {
      if (el.id === "btn-mode-pano360") {
        const hasPano = Boolean(window.ProjectDesign3D?.panorama360Url);
        el.classList.toggle("hidden", !(on && hasPano));
      } else {
        el.classList.toggle("hidden", !on);
      }
    });
    if (!on && window.ProjectDesign3D && window.ProjectDesign3D.mode !== "constructor") {
      window.ProjectDesign3D.setMode("constructor");
    }
    syncExperimentalModelsVisibility();
  }

  function getActiveCatalogStyleAndShots(styleOverride = null) {
    const gMap = state.layoutGallery || {};
    let activeCat = null;
    if (!styleOverride && state.activeCatalogId && Array.isArray(state.catalogs)) {
      activeCat = state.catalogs.find((c) => c.id === state.activeCatalogId) || null;
    }
    const st = styleOverride
      || (activeCat && activeCat.style ? activeCat.style : "")
      || (state.activeVariantStyle && Array.isArray(gMap[state.activeVariantStyle]) ? state.activeVariantStyle : Object.keys(gMap)[0] || "");
    const shots = (st && Array.isArray(gMap[st])) ? gMap[st] : (styleOverride ? [] : Object.values(gMap).flat());
    return {
      style: st,
      shots,
      catalogId: activeCat?.id || state.activeCatalogId || null,
      catalogName: activeCat?.name || st || "Каталог",
    };
  }

  function renderCatalogSelectors() {
    const cats = Array.isArray(state.catalogs) ? state.catalogs : [];
    const sels = [$("results-catalog-select"), $("scene3d-catalog-select")];
    for (const sel of sels) {
      if (!sel) continue;
      const prev = state.activeCatalogId || sel.value;
      sel.innerHTML = "";
      if (!cats.length) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "Основной каталог (0)";
        sel.appendChild(opt);
      } else {
        for (const c of cats) {
          const opt = document.createElement("option");
          opt.value = c.id;
          opt.textContent = `${cleanDisplayText(c.name)} (${c.shot_count || 0})`;
          if (c.id === prev) opt.selected = true;
          sel.appendChild(opt);
        }
      }
      if (state.activeCatalogId && cats.some((c) => c.id === state.activeCatalogId)) {
        sel.value = state.activeCatalogId;
      }
    }
  }

  async function createNewCatalog() {
    if (!state.sessionId) return;
    const defaultStyle = state.activeVariantStyle || Array.from(state.selectedStyles)[0] || "";
    const customName = window.prompt("Название нового каталога (оставьте пустым для автоподбора по стилю):", "");
    if (customName === null) return;
    try {
      const resp = await apiFetch(`/api/sessions/${state.sessionId}/catalogs`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: customName.trim(),
          style: defaultStyle,
          custom_prompt: $("custom-prompt")?.value.trim() || "",
          wishes: $("wishes-input")?.value.trim() || "",
        }),
      });
      state.catalogs = resp.catalogs || [];
      state.activeCatalogId = resp.active_catalog_id || resp.catalog?.id || null;
      state.layoutGallery = resp.layout_gallery || state.layoutGallery;
      markDirty();
      renderCatalogSelectors();
      renderLayoutGallery();
      renderLayoutCatalog();
      renderPdfShotsPicker();
      updateCatalogCounts();
      showToast(`Создан каталог «${resp.catalog?.name || "Каталог"}»`, "ok");
    } catch (err) {
      showToast(`Ошибка создания каталога: ${err.message}`, "error");
    }
  }

  async function renameActiveCatalog() {
    if (!state.sessionId || !state.activeCatalogId) {
      showToast("Нет активного каталога для переименования", "error");
      return;
    }
    const cur = (state.catalogs || []).find((c) => c.id === state.activeCatalogId);
    const next = window.prompt("Новое название каталога:", cur?.name || "");
    if (!next || !next.trim()) return;
    try {
      const resp = await apiFetch(`/api/sessions/${state.sessionId}/catalogs/${encodeURIComponent(state.activeCatalogId)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: next.trim() }),
      });
      state.catalogs = resp.catalogs || state.catalogs;
      markDirty();
      renderCatalogSelectors();
      showToast(`Каталог переименован в «${next.trim()}»`, "ok");
    } catch (err) {
      showToast(`Ошибка переименования: ${err.message}`, "error");
    }
  }

  async function deleteActiveCatalog() {
    if (!state.sessionId || !state.activeCatalogId) return;
    const cur = (state.catalogs || []).find((c) => c.id === state.activeCatalogId);
    if (!window.confirm(`Удалить каталог «${cur?.name || "Каталог"}» и все его ракурсы?`)) return;
    try {
      const resp = await apiFetch(`/api/sessions/${state.sessionId}/catalogs/${encodeURIComponent(state.activeCatalogId)}`, { method: "DELETE" });
      state.catalogs = resp.catalogs || [];
      state.activeCatalogId = resp.active_catalog_id || null;
      state.layoutGallery = resp.layout_gallery || {};
      state.activeGalleryShotId = null;
      markDirty();
      renderCatalogSelectors();
      renderLayoutGallery();
      renderLayoutCatalog();
      renderPdfShotsPicker();
      updateCatalogCounts();
      showToast("Каталог удалён", "ok");
    } catch (err) {
      showToast(`Ошибка удаления каталога: ${err.message}`, "error");
    }
  }

  async function upscaleAllCatalogShots() {
    if (!state.sessionId || state.isBusy) return;
    const { style: st, shots, catalogId, catalogName } = getActiveCatalogStyleAndShots();
    if (!shots.length) {
      showToast("В каталоге нет ракурсов для апскейла", "error");
      return;
    }
    const cfg = collectRoomConfig();
    setBusy(true, `Hires-апскейл всего каталога «${catalogName}» (${shots.length} кадр.)...`, { scope: "workspace", sub: "Тайловый ControlNet-апскейл без перегрузки VRAM" });
    startProgressPolling();
    try {
      const resp = await apiFetch(`/api/sessions/${state.sessionId}/layout-gallery/upscale-all`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          style: st || undefined,
          catalog_id: catalogId || undefined,
          engine: cfg.engine,
          sdxl_model: cfg.sdxl_model,
          scale: 1.5,
        }),
        signal: beginJobSignal(),
      });
      state.layoutGallery = resp.layout_gallery || state.layoutGallery;
      markDirty();
      renderLayoutGallery(st);
      renderLayoutCatalog(st);
      showToast(`Апскейл каталога завершён: ${resp.upscaled_count || 0} улучшено, ${resp.skipped_count || 0} пропущено`, "ok");
    } catch (err) {
      if (!isCancelledError(err)) showToast(`Ошибка апскейла каталога: ${err.message}`, "error");
    } finally {
      endJobSignal();
      setBusy(false);
    }
  }

  function updateCatalogCounts() {
    const { shots } = getActiveCatalogStyleAndShots();
    const total = shots.length;
    if ($("scene3d-catalog-count")) $("scene3d-catalog-count").textContent = String(total);
    if ($("layout-catalog-count")) $("layout-catalog-count").textContent = String(total);
    const pdfCount = shots.filter((s) => s.include_in_pdf !== false).length;
    if ($("pdf-selected-shots-badge")) $("pdf-selected-shots-badge").textContent = `Ракурсов в PDF: ${pdfCount}`;
    const catRailBadge = $("rail-catalog-count");
    if (catRailBadge) {
      catRailBadge.textContent = String(total);
      catRailBadge.classList.toggle("hidden", total === 0);
    }
  }

  // ---- Sessions & Media ----
  async function createNewSession(skipDirtyPrompt = false) {
    if (!skipDirtyPrompt && state.isDirty && state.sessionId) {
      const saveFirst = window.confirm("Есть несохранённые изменения. Сохранить текущий проект на диск перед созданием нового?");
      if (saveFirst) {
        const saved = await saveCurrentProjectToDisk();
        if (!saved) return;
      }
    }
    state.dimsReady = false;
    state.layoutGallery = {};
    state.layoutCollages = [];
    state.activeGalleryShotId = null;
    state.savedProjectId = null;
    state.savedProjectTitle = "";
    state.lastSavedAt = null;
    state.pdfCoverShotId = null;
    state.lastCollage = null;
    state.customEstimateActive = false;
    state.customEstimateRows = null;
    state.pdfOptions = {};
    ["pdf-project-title", "pdf-designer-name", "pdf-room-override", "pdf-client-note",
     "pdf-edit-diagnosis", "pdf-edit-materials", "pdf-edit-zoning", "pdf-edit-lighting"].forEach((id) => {
      if ($(id)) $(id).value = "";
    });
    const cfg = collectRoomConfig();
    const data = await apiFetch("/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(cfg),
    });
    applySessionState(data, true);
    clearDirty();
    showToast(`Создана новая сессия ${data.session_id}`, "ok");
  }

  function applySessionState(data, resetSelection = false) {
    state.sessionId = data.session_id;
    $("session-badge").textContent = `Сессия: ${data.session_id}`;
    state.sourceMedia = data.source_media || [];
    state.variants = data.variants || {};
    state.layoutVariants = data.layout_variants || {};
    state.layoutGallery = data.layout_gallery || {};
    state.catalogs = data.catalogs || [];
    state.activeCatalogId = data.active_catalog_id || null;
    state.liveEstimateRows = data.live_estimate_rows || [];
    state.customEstimateActive = Boolean(data.custom_estimate_active);
    state.customEstimateRows = Array.isArray(data.custom_estimate_rows) ? data.custom_estimate_rows : null;
    state.pdfOptions = data.pdf_options || {};
    const po = (data.pdf_options && typeof data.pdf_options === "object") ? data.pdf_options : {};
    if (resetSelection) {
      if ($("pdf-project-title")) $("pdf-project-title").value = po.project_title || "";
      if ($("pdf-designer-name")) $("pdf-designer-name").value = po.designer_name || "";
      if ($("pdf-room-override")) $("pdf-room-override").value = po.room_name_override || "";
      if ($("pdf-client-note")) $("pdf-client-note").value = po.client_note || "";
      if ($("pdf-edit-diagnosis")) $("pdf-edit-diagnosis").value = po.diagnosis_override || "";
      if ($("pdf-edit-materials")) $("pdf-edit-materials").value = po.materials_override || "";
      if ($("pdf-edit-zoning")) $("pdf-edit-zoning").value = Array.isArray(po.zoning_override) ? po.zoning_override.join("\n") : "";
      if ($("pdf-edit-lighting")) $("pdf-edit-lighting").value = Array.isArray(po.lighting_override) ? po.lighting_override.join("\n") : "";
      if ($("pdf-inc-diagnosis")) $("pdf-inc-diagnosis").checked = po.include_diagnosis != null ? Boolean(po.include_diagnosis) : true;
      if ($("pdf-inc-palette")) $("pdf-inc-palette").checked = po.include_palette != null ? Boolean(po.include_palette) : true;
      if ($("pdf-inc-photo-redesign")) $("pdf-inc-photo-redesign").checked = po.include_photo_redesign != null ? Boolean(po.include_photo_redesign) : true;
      if ($("pdf-inc-floorplan")) $("pdf-inc-floorplan").checked = po.include_floorplan != null ? Boolean(po.include_floorplan) : true;
      if ($("pdf-inc-estimate")) $("pdf-inc-estimate").checked = po.include_estimate != null ? Boolean(po.include_estimate) : true;
      if ($("pdf-layout-mode")) {
        $("pdf-layout-mode").value = po.layout_mode === "cards" ? "cards" : "collage_only";
      }
      if ($("pdf-collage-template")) {
        $("pdf-collage-template").value = po.collage_template || "auto";
      }
      state.pdfCoverShotId = po.cover_shot_id || null;
      syncPdfModeUi();
    } else if (Object.keys(po).length) {
      if ($("pdf-layout-mode") && po.layout_mode) $("pdf-layout-mode").value = po.layout_mode === "cards" ? "cards" : "collage_only";
      if ($("pdf-collage-template") && po.collage_template) $("pdf-collage-template").value = po.collage_template;
      syncPdfModeUi();
    }
    state.layoutCollages = data.layout_collages || [];
    state.savedProjectId = data.saved_project_id || null;
    state.savedProjectTitle = data.saved_project_title || "";
    state.lastSavedAt = data.last_saved_at || null;
    state.hasPhoto3D = Boolean(data.has_photo_3d ?? Object.keys(state.variants).length);
    state.hasLayout3D = Boolean(data.has_layout_3d ?? Object.keys(state.layoutVariants).length);
    state.activeVariantStyle = data.active_variant_style || null;
    state.active3DSource = data.active_3d_source || (state.hasPhoto3D ? "photo" : state.hasLayout3D ? "layout" : "photo");
    state.regenVersion = data.regen_version || 1;
    state.undoCount = data.undo_count || 0;
    state.plan = data.plan || state.plan;
    state.cvSummary = data.cv_summary || state.cvSummary;
    syncRoomDimsFromConfig(data.config);
    update3DSourceButtons();
    syncExperimental3DVisibility();
    renderCatalogSelectors();
    renderLayoutGallery();
    renderLayoutCatalog();
    renderPdfShotsPicker();
    updateCatalogCounts();

    if (resetSelection) {
      state.selectedViewIndices = new Set(state.sourceMedia.map((m) => m.idx));
      state.drawnBboxNorm = null;
      state.selectedZoneId = null;
      $("regen-result-panel").classList.add("hidden");
    }

    renderViewsGrid();
    renderVariantsSection();
    renderEditorSection();
    renderReportsSection();
    update3DBadge();
    updateVolUndoBadge();
    const buildBtn = $("btn-3d-build-from-views");
    if (buildBtn) {
      const hasVars = Object.keys(state.variants || {}).length > 0;
      buildBtn.classList.toggle("hidden", !hasVars);
    }
  }

  function renderViewsGrid() {
    const bar = $("views-selection-bar");
    const grid = $("views-grid");
    if (!state.sourceMedia.length) {
      bar.classList.add("hidden");
      grid.innerHTML = "";
      syncHeaderAndPassport();
      return;
    }
    bar.classList.remove("hidden");
    grid.innerHTML = "";
    syncHeaderAndPassport();

    for (const m of state.sourceMedia) {
      const checked = state.selectedViewIndices.has(m.idx);
      const card = document.createElement("div");
      card.className = `view-thumb-card ${checked ? "selected" : ""}`;
      const angleLabel = m.angle_hint !== null && m.angle_hint !== undefined ? ` • ~${Math.round(m.angle_hint)}°` : "";
      card.innerHTML = `
        <img src="${escapeHtml(apiUrl(m.url))}" alt="Ракурс ${m.idx + 1}" />
        <div class="view-thumb-foot">
          <label class="inline-row" style="cursor:pointer;">
            <input type="checkbox" ${checked ? "checked" : ""} />
            <span>Ракурс ${m.idx + 1}${angleLabel}</span>
          </label>
          <span style="color:var(--text-muted);">${m.width}×${m.height}</span>
        </div>
      `;
      card.addEventListener("click", (e) => {
        if (e.target.tagName !== "INPUT") {
          if (state.selectedViewIndices.has(m.idx)) state.selectedViewIndices.delete(m.idx);
          else state.selectedViewIndices.add(m.idx);
          renderViewsGrid();
        }
      });
      card.querySelector("input").addEventListener("change", (e) => {
        if (e.target.checked) state.selectedViewIndices.add(m.idx);
        else state.selectedViewIndices.delete(m.idx);
        renderViewsGrid();
      });
      grid.appendChild(card);
    }

    const count = state.selectedViewIndices.size;
    const hint = $("views-hint-badge");
    if (count >= 2) {
      hint.className = "pill ok";
      hint.textContent = `Выбрано ракурсов: ${count} (многоракурсная 3D-сцена доступна)`;
    } else if (count === 1) {
      hint.className = "pill warn";
      hint.textContent = "Выбран 1 ракурс (быстрый редизайн + 2.5D обзор)";
    } else {
      hint.className = "pill";
      hint.textContent = "Ракурсы не выбраны — будет генерация по тексту";
    }
    updateGenerateEtaHint();
  }

  async function estimateRoomDimensions(isAutoTrigger = false) {
    if (!state.sourceMedia.length) {
      if (!isAutoTrigger) showToast("Сначала загрузите фото или видео для оценки габаритов", "error");
      return;
    }
    const cfg = collectRoomConfig();
    const indices = Array.from(state.selectedViewIndices).sort((a, b) => a - b);
    setBusy(
      true,
      isAutoTrigger
        ? "Автоопределение размеров комнаты, окна и двери по съёмке..."
        : "Оценка размеров помещения по фото/видео (VGGT)..."
    );
    startProgressPolling();
    const tStart = performance.now();
    try {
      const res = await apiFetch(`/api/sessions/${state.sessionId}/estimate-dimensions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          selected_view_indices: indices.length ? indices : null,
          width_m: cfg.width_m,
          length_m: cfg.length_m,
          ceiling_h: cfg.ceiling_h,
          window_wall: cfg.window_wall,
          door_wall: cfg.door_wall,
          use_model: $("use-detector")?.checked !== false,
        }),
        signal: beginJobSignal(),
      });
      state.dimsReady = true;
      applySessionState(res.session, false);
      window.ProjectDesign3D?.syncRoomFromConfig({
        width_m: Number(res.room_dims?.width_m || cfg.width_m),
        length_m: Number(res.room_dims?.length_m || cfg.length_m),
        height_m: Number(res.room_dims?.height_m || cfg.ceiling_h),
        window_wall: res.wall_info?.window_wall || $("window-wall")?.value,
        door_wall: res.wall_info?.door_wall || $("door-wall")?.value,
      });
      const rd = res.room_dims || {};
      const doorWarn = res.wall_info && !res.wall_info.door_detected ? " • Дверь не видна (проверьте вручную)" : "";
      const sec = (performance.now() - tStart) / 1000.0;
      logOp("estimate_dims", `Размеры (${res.source || "ok"}): ${rd.width_m}x${rd.length_m}x${rd.height_m}м`, "info", sec);
      showToast(
        `Габариты (${sec.toFixed(1)}с): ~${Number(rd.width_m || cfg.width_m).toFixed(1)} × ${Number(rd.length_m || cfg.length_m).toFixed(1)} × ${Number(rd.height_m || cfg.ceiling_h).toFixed(1)} м${doorWarn}`,
        "ok"
      );
    } catch (err) {
      if (!isCancelledError(err)) {
        logOp("estimate_dims", `Ошибка: ${err.message}`, "error", (performance.now() - tStart) / 1000.0);
        showToast(`Не удалось оценить размеры: ${err.message}`, "error");
      }
    } finally {
      endJobSignal();
      setBusy(false);
    }
  }

  async function uploadSelectedPhotos(files) {
    if (!files || !files.length) return;
    state.dimsReady = false;
    const form = new FormData();
    Array.from(files).forEach((f, idx) => {
      const fname = f.name || `photo_${idx + 1}.jpg`;
      form.append("files", f, fname);
    });
    setBusy(true, `Загрузка и анализ ${files.length} фото...`);
    let uploadedOk = false;
    try {
      const data = await apiFetch(`/api/sessions/${state.sessionId}/media/photos`, {
        method: "POST",
        body: form,
      });
      applySessionState(data, true);
      showToast(`Загружено фотографий: ${data.source_media.length}`, "ok");
      uploadedOk = true;
    } catch (err) {
      showToast(`Ошибка загрузки фото: ${err.message}`, "error");
    } finally {
      if (!uploadedOk || !$("auto-dims-toggle")?.checked) {
        setBusy(false);
      }
    }
    if (uploadedOk && $("auto-dims-toggle")?.checked) {
      await estimateRoomDimensions(true);
    }
  }

  async function uploadVideoReview(overrideFile = null) {
    const file = overrideFile || $("video-upload-input").files?.[0] || state.droppedVideoFile;
    if (!file) {
      showToast("Сначала выберите видеофайл", "error");
      return;
    }
    state.dimsReady = false;
    const targetFrames = parseInt($("video-frames-count").value, 10) || 8;
    const form = new FormData();
    form.append("file", file, file.name || "room_review.webm");
    setBusy(true, "Извлечение самых чётких ключевых кадров из видео...");
    let extractedOk = false;
    try {
      const data = await apiFetch(`/api/sessions/${state.sessionId}/media/video?target_frames=${targetFrames}`, {
        method: "POST",
        body: form,
        signal: beginJobSignal(),
      });
      applySessionState(data, true);
      showToast(`Извлечено кадров: ${data.source_media.length}`, "ok");
      extractedOk = true;
    } catch (err) {
      if (!isCancelledError(err)) showToast(`Ошибка обработки видео: ${err.message}`, "error");
    } finally {
      endJobSignal();
      if (!extractedOk || !$("auto-dims-toggle")?.checked) {
        setBusy(false);
      }
    }
    if (extractedOk && $("auto-dims-toggle")?.checked) {
      await estimateRoomDimensions(true);
    }
  }

  // ---- Design Generation ----
  async function runGeneration() {
    if (!state.selectedStyles.size) {
      showToast("Выберите хотя бы один стиль (или «Без стиля»)", "error");
      return;
    }
    const cfg = collectRoomConfig();
    const usePhotos = state.mediaMode !== "none" && $("use-uploaded-photos").checked && state.sourceMedia.length > 0;
    const selectedIndices = usePhotos ? Array.from(state.selectedViewIndices).sort((a, b) => a - b) : null;
    if (usePhotos && (!selectedIndices || !selectedIndices.length)) {
      showToast("Отметьте хотя бы 1 ракурс или отключите опору на фото", "error");
      return;
    }

    const payload = {
      styles: Array.from(state.selectedStyles),
      room_type: cfg.room_type,
      width_m: cfg.width_m,
      length_m: cfg.length_m,
      ceiling_h: cfg.ceiling_h,
      auto_dims: cfg.auto_dims,
      budget_tier: cfg.budget_tier,
      light_type: cfg.light_type,
      wishes: $("wishes-input").value.trim(),
      custom_prompt: $("custom-prompt").value.trim(),
      mode: cfg.mode,
      use_uploaded_photos: usePhotos,
      selected_view_indices: selectedIndices,
      seed: cfg.seed,
      geometry_flex: parseFloat($("geometry-flex").value) || 0.62,
      guidance_end: parseFloat($("guidance-end").value) || 0.68,
      steps: parseInt($("sd-steps").value, 10) || 26,
      guidance_scale: parseFloat($("guidance-scale").value) || 8.0,
      strength: parseFloat($("redesign-strength").value) || 0.76,
      geometry_scale: parseFloat($("geometry-scale").value) || 0.85,
      window_wall: cfg.window_wall,
      door_wall: cfg.door_wall,
      use_detector: $("use-detector").checked,
      engine: cfg.engine,
      sdxl_model: cfg.sdxl_model,
      model_profile_id: cfg.model_profile_id,
    };

    const engineLabel = cfg.engine === "sdxl" ? "SDXL Pro HD" : (cfg.engine === "sdxl_turbo" ? "SDXL Турбо" : "SD 1.5 + IP-Adapter");
    setBusy(true, `Генерация вариантов [${engineLabel}] (${payload.styles.length} ст.) на сервере...`);
    startProgressPolling();
    try {
      const data = await apiFetch(`/api/sessions/${state.sessionId}/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: beginJobSignal(),
      });
      state.editorViewIdx = 0;
      state.drawnBboxNorm = null;
      state.techBuilderPromptedStyles.clear();
      applySessionState(data, false);
      window.ProjectDesign3D?.setRenderUnlocked(Boolean(state.hasLayout3D));
      showToast("Дизайн-варианты сгенерированы! Перейдите в «3D-студия», чтобы выбрать ракурсы и собрать техсцену.", "ok");
      switchTab("results");
    } catch (err) {
      if (!isCancelledError(err)) showToast(`Ошибка генерации: ${err.message}`, "error");
    } finally {
      endJobSignal();
      setBusy(false);
    }
  }

  async function selectActiveVariant(styleName) {
    try {
      const data = await apiFetch(`/api/sessions/${state.sessionId}/active-variant`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ style: styleName }),
      });
      state.activeVariantStyle = data.active_variant_style;
      state.variants[styleName] = data.variant;
      state.editorViewIdx = 0;
      state.drawnBboxNorm = null;
      if (data.layout_3d) {
        window.ProjectDesign3D?.setLayout(data.layout_3d);
      }
      renderVariantsSection();
      renderEditorSection();
      renderReportsSection();
      update3DBadge();
      showToast(`Активный вариант для 3D/отчётов: ${styleName}`, "ok");
    } catch (err) {
      showToast(`Не удалось переключить стиль: ${err.message}`, "error");
    }
  }

  // ---- Tab 2: Results + Zoom + Lightbox (with Before/After Split & Download) ----
  function setZoomLevel(level) {
    state.zoomLevel = level;
    document.querySelectorAll("#zoom-controls .seg-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.zoom === level);
    });
    const container = $("variants-container");
    if (container) container.className = `zoom-${level}`;
    const layGrid = $("layout-variants-grid");
    if (layGrid) layGrid.className = `variant-views-grid zoom-${level}`;
  }

  function applyLightboxSplit(pct = 50) {
    const clamped = Math.max(2, Math.min(98, Number(pct) || 50));
    state.lightbox.splitPct = clamped;
    const beforeWrap = $("lightbox-before-wrap");
    const divEl = $("lightbox-ba-divider");
    if (beforeWrap) beforeWrap.style.clipPath = `inset(0 ${100 - clamped}% 0 0)`;
    if (divEl) divEl.style.left = `${clamped}%`;
  }

  function updateLightboxViewMode() {
    const lb = state.lightbox;
    const imgEl = $("lightbox-img");
    const beforeWrap = $("lightbox-before-wrap");
    const beforeImg = $("lightbox-before-img");
    const divEl = $("lightbox-ba-divider");
    const tagB = $("lightbox-tag-before");
    const tagA = $("lightbox-tag-after");
    const toggleBtn = $("lightbox-toggle-before");
    const splitBtn = $("lightbox-split-btn");

    const hasBefore = Boolean(lb.beforeUrl);
    toggleBtn?.classList.toggle("hidden", !hasBefore);
    splitBtn?.classList.toggle("hidden", !hasBefore);

    if (lb.splitMode && hasBefore) {
      imgEl.src = lb.afterUrl;
      if (beforeImg) beforeImg.src = lb.beforeUrl;
      beforeWrap?.classList.remove("hidden");
      divEl?.classList.remove("hidden");
      tagB?.classList.remove("hidden");
      tagA?.classList.remove("hidden");
      applyLightboxSplit(lb.splitPct);
      splitBtn?.classList.add("btn-primary");
      if (toggleBtn) toggleBtn.textContent = "Обычный вид";
    } else {
      beforeWrap?.classList.add("hidden");
      divEl?.classList.add("hidden");
      tagB?.classList.add("hidden");
      tagA?.classList.add("hidden");
      splitBtn?.classList.remove("btn-primary");
      imgEl.src = lb.showingBefore && hasBefore ? lb.beforeUrl : lb.afterUrl;
      if (toggleBtn) toggleBtn.textContent = lb.showingBefore ? "Показано: ДО" : "Показано: ПОСЛЕ";
    }
  }

  function openLightbox(afterUrl, beforeUrl, caption, filename = "design_render.png") {
    state.lightbox = {
      afterUrl: apiUrl(afterUrl),
      beforeUrl: beforeUrl ? apiUrl(beforeUrl) : "",
      showingBefore: false,
      splitMode: false,
      splitPct: 50,
      caption,
      filename,
    };
    $("lightbox-caption").textContent = caption;
    $("lightbox-zoom-range").value = "1";
    const stage = $("lightbox-ba-stage");
    if (stage) stage.style.width = "";
    updateLightboxViewMode();
    $("lightbox-modal").classList.remove("hidden");
  }

  function toggleInlineBeforeAfter(wrapEl, beforeUrl, triggerBtns = []) {
    if (!wrapEl || !beforeUrl) return;
    const syncBtns = (active) => {
      for (const b of triggerBtns) {
        if (b) b.classList.toggle("active", active);
      }
    };
    const existing = wrapEl.querySelector(".inline-ba-overlay");
    if (existing) {
      existing.remove();
      syncBtns(false);
      return;
    }
    syncBtns(true);
    const ov = document.createElement("div");
    ov.className = "inline-ba-overlay";
    ov.innerHTML = `
      <div class="inline-ba-before"><img src="${escapeHtml(apiUrl(beforeUrl))}" alt="До" /></div>
      <div class="inline-ba-divider"></div>
      <span class="inline-ba-tag before">ДО</span>
      <span class="inline-ba-tag after">ПОСЛЕ</span>
    `;
    const beforeWrap = ov.querySelector(".inline-ba-before");
    const divider = ov.querySelector(".inline-ba-divider");
    const setSplit = (clientX) => {
      const r = ov.getBoundingClientRect();
      const pct = Math.max(4, Math.min(96, ((clientX - r.left) / Math.max(1, r.width)) * 100));
      beforeWrap.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
      divider.style.left = `${pct}%`;
    };
    let draggingBa = false;
    ov.addEventListener("pointerdown", (ev) => {
      ev.stopPropagation();
      draggingBa = true;
      try { ov.setPointerCapture(ev.pointerId); } catch (_) {}
      setSplit(ev.clientX);
    });
    ov.addEventListener("pointermove", (ev) => {
      if (!draggingBa) return;
      ev.stopPropagation();
      setSplit(ev.clientX);
    });
    const stopBa = (ev) => {
      draggingBa = false;
      try { ov.releasePointerCapture(ev.pointerId); } catch (_) {}
    };
    ov.addEventListener("pointerup", stopBa);
    ov.addEventListener("pointercancel", stopBa);
    wrapEl.appendChild(ov);
  }

  function renderVariantsSection() {
    const activeBar = $("active-variant-bar");
    const container = $("variants-container");
    const styleNames = Object.keys(state.variants);

    if (!styleNames.length) {
      activeBar.innerHTML = `<span class="pill">Варианты ещё не сгенерированы</span>`;
      container.innerHTML = `<div class="card" style="color:var(--text-muted);">Пока нет сгенерированных рендеров. Настройте помещение, выберите стиль на вкладке 1 и нажмите «Создать дизайн».</div>`;
    } else {
      activeBar.innerHTML = "";
      for (const stName of styleNames) {
        const btn = document.createElement("button");
        const isActive = stName === state.activeVariantStyle;
        btn.type = "button";
        btn.className = `btn btn-sm ${isActive ? "btn-success" : ""}`;
        btn.textContent = `${isActive ? "" : ""}${stName}`;
        btn.addEventListener("click", () => selectActiveVariant(stName));
        activeBar.appendChild(btn);
      }

      container.innerHTML = "";
      for (const stName of styleNames) {
        const v = state.variants[stName];
        const isActive = stName === state.activeVariantStyle;
        const card = document.createElement("div");
        card.className = `variant-card ${isActive ? "active-variant" : ""}`;

        const insp = v.inspection_summary || {};
        const estTotal = insp.total_str || (insp.total_estimate ? `${Math.round(insp.total_estimate).toLocaleString("ru-RU")} ₽` : "—");

        const head = document.createElement("div");
        head.className = "results-toolbar";
        head.innerHTML = `
          <div class="inline-row" style="flex-wrap:wrap;">
            <b style="font-size:15px;">${escapeHtml(stName)}</b>
            ${isActive ? `<span class="pill ok">Активен для 3D и PDF</span>` : ""}
            <span class="pill">${escapeHtml(v.elapsed)} сек</span>
            <span class="pill accent">Смета: ${escapeHtml(estTotal)}</span>
          </div>
          <div class="inline-row">
            <button class="btn btn-sm ${isActive ? "btn-success" : ""}" data-select-style type="button">
              ${isActive ? "Выбран для 3D" : "Выбрать для 3D и PDF"}
            </button>
          </div>
        `;
        head.querySelector("[data-select-style]").addEventListener("click", () => selectActiveVariant(stName));
        card.appendChild(head);

        const grid = document.createElement("div");
        grid.className = "variant-views-grid";
        for (const view of v.views || []) {
          const tile = document.createElement("div");
          tile.className = "render-tile";
          const imgSrc = apiUrl(view.image_url);
          const dlName = `${stName.replace(/[^a-zA-Zа-яА-ЯёЁ0-9_-]+/g, "_")}_view${view.view_idx + 1}.png`;
          tile.innerHTML = `
            <div class="render-tile-img-wrap">
              <img src="${escapeHtml(imgSrc)}" alt="${escapeHtml(stName)} — ракурс ${view.view_idx + 1}" />
              ${view.before_url ? '<button class="ba-float-pill" data-ba-float type="button" title="Сравнить ДО / ПОСЛЕ прямо на карточке">ДО / ПОСЛЕ</button>' : ""}
            </div>
            <div class="render-tile-foot">
              <span style="font-size:12px; font-weight:600;">Ракурс ${view.view_idx + 1} (Seed ${escapeHtml(view.seed)})</span>
              <div class="inline-row" style="flex-wrap:wrap;">
                ${view.before_url ? '<button class="btn btn-sm" data-ba-btn type="button" title="Сравнить ДО / ПОСЛЕ прямо на карточке">ДО / ПОСЛЕ</button>' : ""}
                <button class="btn btn-sm" data-zoom-btn type="button" title="Открыть крупно и сравнить ДО/ПОСЛЕ">Экран</button>
                <button class="btn btn-sm" data-dl-btn type="button" title="Скачать изображение в PNG">Скачать</button>
                <button class="btn btn-sm" data-edit-btn type="button">Изменить</button>
              </div>
            </div>
          `;
          const wrapEl = tile.querySelector(".render-tile-img-wrap");
          const imgEl = tile.querySelector("img");
          imgEl.addEventListener("click", () => openLightbox(view.image_url, view.before_url, `${stName} — Ракурс ${view.view_idx + 1}`, dlName));
          const baBtn = tile.querySelector("[data-ba-btn]");
          const baFloat = tile.querySelector("[data-ba-float]");
          if (view.before_url && wrapEl) {
            const onToggleBa = (ev) => {
              ev?.stopPropagation?.();
              toggleInlineBeforeAfter(wrapEl, view.before_url, [baBtn, baFloat]);
            };
            baBtn?.addEventListener("click", onToggleBa);
            baFloat?.addEventListener("click", onToggleBa);
          }
          tile.querySelector("[data-zoom-btn]").addEventListener("click", () =>
            openLightbox(view.image_url, view.before_url, `${stName} — Ракурс ${view.view_idx + 1}`, dlName)
          );
          tile.querySelector("[data-dl-btn]").addEventListener("click", () => downloadFileClean(view.image_url, dlName));
          tile.querySelector("[data-edit-btn]").addEventListener("click", async () => {
            if (state.activeVariantStyle !== stName) {
              await selectActiveVariant(stName);
            }
            state.editorViewIdx = view.view_idx;
            state.drawnBboxNorm = null;
            clearBrushMask();
            renderEditorSection();
            switchTab("editor");
          });
          grid.appendChild(tile);
        }
        card.appendChild(grid);

        const promptInfo = document.createElement("details");
        promptInfo.className = "collapsible";
        promptInfo.style.marginTop = "10px";
        promptInfo.innerHTML = `<summary>Промпт генерации и найденные объекты (${insp.detected_count || 0})</summary><div style="font-size:12px; color:var(--text-muted); margin-top:6px;">${escapeHtml(v.prompt_en)}</div>`;
        card.appendChild(promptInfo);

        container.appendChild(card);
      }
    }

    // Галерея и полноценный каталог готовых визуализаций по 3D-расстановке
    const layWrap = $("layout-variants-gallery");
    const layGrid = $("layout-variants-grid");
    const layNames = Object.keys(state.layoutVariants || {});
    const { shots: catShots } = getActiveCatalogStyleAndShots();
    renderLayoutCatalog();
    if (layWrap && layGrid) {
      if (!layNames.length && !catShots.length && !(state.layoutCollages || []).length) {
        layWrap.classList.add("hidden");
        layGrid.innerHTML = "";
      } else {
        layWrap.classList.remove("hidden");
        layGrid.innerHTML = "";
        for (const lStyle of layNames) {
          const lv = state.layoutVariants[lStyle];
          for (const view of lv.views || []) {
            const tile = document.createElement("div");
            tile.className = "render-tile";
            const dlName = `${lStyle.replace(/[^a-zA-Zа-яА-ЯёЁ0-9_-]+/g, "_")}_layout_view${view.view_idx + 1}.png`;
            tile.innerHTML = `
              <div class="render-tile-img-wrap">
                <img src="${escapeHtml(apiUrl(view.image_url))}" alt="${escapeHtml(lStyle)} — 3D расстановка" />
              </div>
              <div class="render-tile-foot">
                <span style="font-size:12px; font-weight:600;">${escapeHtml(lStyle)} • Ракурс ${view.view_idx + 1}</span>
                <div class="inline-row" style="flex-wrap:wrap;">
                  <button class="btn btn-sm" data-zoom-lay type="button">Экран</button>
                  <button class="btn btn-sm" data-dl-lay type="button">Скачать</button>
                  <button class="btn btn-primary btn-sm" data-open3d-lay type="button">В 3D</button>
                </div>
              </div>
            `;
            tile.querySelector("img").addEventListener("click", () =>
              openLightbox(view.image_url, view.before_url, `По расстановке • ${lStyle} (ракурс ${view.view_idx + 1})`, dlName)
            );
            tile.querySelector("[data-zoom-lay]").addEventListener("click", () =>
              openLightbox(view.image_url, view.before_url, `По расстановке • ${lStyle} (ракурс ${view.view_idx + 1})`, dlName)
            );
            tile.querySelector("[data-dl-lay]").addEventListener("click", () => downloadFileClean(view.image_url, dlName));
            tile.querySelector("[data-open3d-lay]").addEventListener("click", () => {
              switchTab("scene3d");
              load3DPreview(view.view_idx || 0, "layout");
            });
            layGrid.appendChild(tile);
          }
        }
      }
    }
  }

  // ---- Tab 3: Interactive Mouse Mask Canvas & Object Regeneration ----
  function populateEditPresets() {
    const targetRadio = document.querySelector('input[name="edit-target"]:checked');
    const isExt = targetRadio && targetRadio.value === "exterior";
    const dict = isExt ? state.exteriorPresets : state.interiorPresets;
    const sel = $("edit-preset-select");
    sel.innerHTML = "";
    for (const [label, promptVal] of Object.entries(dict)) {
      const opt = document.createElement("option");
      opt.value = promptVal;
      opt.textContent = label;
      sel.appendChild(opt);
    }

    const volRadio = document.querySelector('input[name="vol-edit-target"]:checked');
    const isVolExt = volRadio && volRadio.value === "exterior";
    const volDict = isVolExt ? state.exteriorPresets : state.interiorPresets;
    const volSel = $("vol-edit-preset");
    if (volSel) {
      volSel.innerHTML = "";
      for (const [label, promptVal] of Object.entries(volDict)) {
        const opt = document.createElement("option");
        opt.value = promptVal;
        opt.textContent = label;
        volSel.appendChild(opt);
      }
    }
  }

  function renderEditorSection() {
    const badge = $("editor-active-style-badge");
    const viewSel = $("editor-view-select");
    const baseImg = $("editor-base-img");
    const emptyMsg = $("editor-empty-placeholder");
    const chipsHost = $("detected-zones-chips");
    const undoBtn = $("btn-undo-edit");
    $("undo-count-badge").textContent = String(state.undoCount);
    undoBtn.disabled = state.undoCount <= 0;

    const stName = state.activeVariantStyle;
    const variant = stName ? state.variants[stName] : null;
    if (!variant || !(variant.views || []).length) {
      badge.textContent = "Стиль: не выбран";
      viewSel.innerHTML = "";
      baseImg.classList.add("hidden");
      emptyMsg.classList.remove("hidden");
      chipsHost.innerHTML = "";
      drawMaskOverlay();
      return;
    }

    badge.textContent = `Стиль: ${stName} (v${state.regenVersion})`;
    viewSel.innerHTML = "";
    for (const v of variant.views) {
      const opt = document.createElement("option");
      opt.value = String(v.view_idx);
      opt.textContent = `Ракурс ${v.view_idx + 1}`;
      if (v.view_idx === state.editorViewIdx) opt.selected = true;
      viewSel.appendChild(opt);
    }

    const activeView = variant.views.find((v) => v.view_idx === state.editorViewIdx) || variant.views[0];
    state.editorViewIdx = activeView.view_idx;
    emptyMsg.classList.add("hidden");
    baseImg.classList.remove("hidden");
    baseImg.onload = () => syncMaskCanvasGeometry();
    baseImg.src = apiUrl(activeView.image_url);

    // Зоны авто-детекции
    chipsHost.innerHTML = "";
    const zones = (variant.inspection_summary?.selectable_zones || []).filter(
      (z) => z.view_idx === state.editorViewIdx
    );
    if (!zones.length) {
      chipsHost.innerHTML = `<span style="font-size:12px; color:var(--text-muted);">Наведите рамку мышкой вручную прямо на картинке выше</span>`;
    } else {
      for (const z of zones) {
        const chip = document.createElement("button");
        chip.type = "button";
        const zoneLabel = z.ru || z.label_ru || z.query || "Объект";
        const zoneKey = `${z.view_idx}_${zoneLabel}_${(z.bbox_norm || []).join(",")}`;
        chip.className = `zone-chip ${state.selectedZoneId === zoneKey ? "active" : ""}`;
        chip.textContent = `${z.is_exterior ? "" : ""} ${zoneLabel}`;
        chip.addEventListener("click", () => {
          state.selectedZoneId = zoneKey;
          clearBrushMask();
          if (Array.isArray(z.bbox_norm) && z.bbox_norm.length === 4) {
            state.drawnBboxNorm = z.bbox_norm.map(Number);
          }
          const radioVal = z.is_exterior ? "exterior" : "interior";
          const radioEl = document.querySelector(`input[name="edit-target"][value="${radioVal}"]`);
          if (radioEl) {
            radioEl.checked = true;
            populateEditPresets();
          }
          drawMaskOverlay();
          renderEditorSection();
        });
        chipsHost.appendChild(chip);
      }
    }
    drawMaskOverlay();
  }

  function ensureBrushMaskCanvas(w, h) {
    if (!state.brushMaskCanvas) {
      state.brushMaskCanvas = document.createElement("canvas");
    }
    const mc = state.brushMaskCanvas;
    if (mc.width !== w || mc.height !== h) {
      const prev = document.createElement("canvas");
      prev.width = mc.width || 1;
      prev.height = mc.height || 1;
      if (mc.width > 0 && mc.height > 0 && state.hasBrushMask) {
        prev.getContext("2d").drawImage(mc, 0, 0);
      }
      mc.width = Math.max(1, w);
      mc.height = Math.max(1, h);
      const mctx = mc.getContext("2d");
      mctx.clearRect(0, 0, mc.width, mc.height);
      if (state.hasBrushMask && prev.width > 1 && prev.height > 1) {
        mctx.drawImage(prev, 0, 0, mc.width, mc.height);
      }
    }
    return mc;
  }

  function clearBrushMask() {
    state.hasBrushMask = false;
    if (state.brushMaskCanvas) {
      const mctx = state.brushMaskCanvas.getContext("2d");
      mctx.clearRect(0, 0, state.brushMaskCanvas.width, state.brushMaskCanvas.height);
    }
  }

  function computeBrushMaskPayload() {
    const mc = state.brushMaskCanvas;
    if (!mc || !state.hasBrushMask || !mc.width || !mc.height) return null;
    const w = mc.width;
    const h = mc.height;
    const src = mc.getContext("2d").getImageData(0, 0, w, h).data;
    let minX = w, minY = h, maxX = -1, maxY = -1;
    for (let y = 0; y < h; y++) {
      const rowOff = y * w * 4;
      for (let x = 0; x < w; x++) {
        if (src[rowOff + x * 4 + 3] > 20) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }
    if (maxX < minX || maxY < minY) {
      state.hasBrushMask = false;
      return null;
    }
    const out = document.createElement("canvas");
    out.width = w;
    out.height = h;
    const octx = out.getContext("2d");
    octx.fillStyle = "#000000";
    octx.fillRect(0, 0, w, h);
    const outImg = octx.getImageData(0, 0, w, h);
    const od = outImg.data;
    for (let i = 0; i < src.length; i += 4) {
      if (src[i + 3] > 20) {
        od[i] = 255;
        od[i + 1] = 255;
        od[i + 2] = 255;
        od[i + 3] = 255;
      }
    }
    octx.putImageData(outImg, 0, 0);
    return {
      bbox_norm: [
        Math.max(0, minX / w),
        Math.max(0, minY / h),
        Math.min(1, (maxX + 1) / w),
        Math.min(1, (maxY + 1) / h),
      ],
      mask_data_url: out.toDataURL("image/png"),
    };
  }

  function syncMaskCanvasGeometry() {
    const img = $("editor-base-img");
    const canvas = $("mask-canvas");
    if (!img || !canvas || img.classList.contains("hidden")) return;
    const w = img.clientWidth || 640;
    const h = img.clientHeight || 480;
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    ensureBrushMaskCanvas(w, h);
    drawMaskOverlay();
  }

  function drawMaskOverlay() {
    const canvas = $("mask-canvas");
    const readout = $("mask-bbox-readout");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (state.hasBrushMask && state.brushMaskCanvas && canvas.width && canvas.height) {
      ctx.save();
      ctx.globalAlpha = 0.52;
      ctx.drawImage(state.brushMaskCanvas, 0, 0, canvas.width, canvas.height);
      ctx.restore();
      const bbox = state.drawnBboxNorm;
      if (readout) {
        readout.textContent = bbox && bbox.length === 4
          ? `Кисть: ${Math.round((bbox[2] - bbox[0]) * 100)}% × ${Math.round((bbox[3] - bbox[1]) * 100)}%`
          : "Область выделена кистью";
      }
      return;
    }

    const bbox = state.drawnBboxNorm;
    if (!bbox || bbox.length !== 4 || !canvas.width || !canvas.height) {
      if (readout) readout.textContent = "Область не выбрана";
      return;
    }

    const [x1, y1, x2, y2] = bbox;
    const rx = x1 * canvas.width;
    const ry = y1 * canvas.height;
    const rw = Math.max(4, (x2 - x1) * canvas.width);
    const rh = Math.max(4, (y2 - y1) * canvas.height);

    ctx.fillStyle = "rgba(110, 148, 128, 0.24)";
    ctx.fillRect(rx, ry, rw, rh);

    ctx.strokeStyle = "#8FB8A2";
    ctx.lineWidth = 2.5;
    ctx.setLineDash([7, 4]);
    ctx.strokeRect(rx, ry, rw, rh);
    ctx.setLineDash([]);

    // Угловые маркеры
    ctx.fillStyle = "#ffffff";
    const corners = [
      [rx, ry],
      [rx + rw, ry],
      [rx, ry + rh],
      [rx + rw, ry + rh],
    ];
    for (const [cx, cy] of corners) {
      ctx.fillRect(cx - 4, cy - 4, 8, 8);
    }

    if (readout) readout.textContent = `Рамка: ${Math.round((x2 - x1) * 100)}% × ${Math.round((y2 - y1) * 100)}%`;
  }

  function initMaskCanvasEvents() {
    const canvas = $("mask-canvas");
    const getCoords = (ev) => {
      const rect = canvas.getBoundingClientRect();
      const px = Math.max(0, Math.min(rect.width, ev.clientX - rect.left));
      const py = Math.max(0, Math.min(rect.height, ev.clientY - rect.top));
      const nx = Math.max(0, Math.min(1, px / Math.max(1, rect.width)));
      const ny = Math.max(0, Math.min(1, py / Math.max(1, rect.height)));
      return { px: nx * canvas.width, py: ny * canvas.height, nx, ny };
    };

    const stampBrush = (fromX, fromY, toX, toY, isEraser) => {
      const mc = ensureBrushMaskCanvas(canvas.width || 640, canvas.height || 480);
      const mctx = mc.getContext("2d");
      mctx.save();
      mctx.globalCompositeOperation = isEraser ? "destination-out" : "source-over";
      mctx.lineCap = "round";
      mctx.lineJoin = "round";
      mctx.lineWidth = Math.max(6, Number(state.brushSize || 34));
      mctx.strokeStyle = "#7BA891";
      mctx.fillStyle = "#7BA891";
      if (Math.hypot(toX - fromX, toY - fromY) < 1) {
        mctx.beginPath();
        mctx.arc(toX, toY, mctx.lineWidth * 0.5, 0, Math.PI * 2);
        mctx.fill();
      } else {
        mctx.beginPath();
        mctx.moveTo(fromX, fromY);
        mctx.lineTo(toX, toY);
        mctx.stroke();
      }
      mctx.restore();
      state.hasBrushMask = true;
    };

    let lastBrushPt = null;

    canvas.addEventListener("pointerdown", (ev) => {
      if ($("editor-base-img").classList.contains("hidden")) return;
      syncMaskCanvasGeometry();
      canvas.setPointerCapture(ev.pointerId);
      const { px, py, nx, ny } = getCoords(ev);
      state.isDraggingMask = true;
      state.selectedZoneId = null;

      if (state.maskTool === "rect") {
        clearBrushMask();
        state.dragStart = [nx, ny];
        state.drawnBboxNorm = [nx, ny, Math.min(1, nx + 0.01), Math.min(1, ny + 0.01)];
      } else {
        lastBrushPt = [px, py];
        stampBrush(px, py, px, py, state.maskTool === "eraser");
      }
      drawMaskOverlay();
    });

    canvas.addEventListener("pointermove", (ev) => {
      if (!state.isDraggingMask) return;
      const { px, py, nx, ny } = getCoords(ev);
      if (state.maskTool === "rect") {
        if (!state.dragStart) return;
        const [sx, sy] = state.dragStart;
        state.drawnBboxNorm = [
          Math.min(sx, nx),
          Math.min(sy, ny),
          Math.max(sx, nx),
          Math.max(sy, ny),
        ];
      } else {
        const [lx, ly] = lastBrushPt || [px, py];
        stampBrush(lx, ly, px, py, state.maskTool === "eraser");
        lastBrushPt = [px, py];
      }
      drawMaskOverlay();
    });

    const finishDrag = (ev) => {
      if (!state.isDraggingMask) return;
      state.isDraggingMask = false;
      lastBrushPt = null;
      try {
        canvas.releasePointerCapture(ev.pointerId);
      } catch (_) {}
      if (state.maskTool === "rect") {
        if (state.drawnBboxNorm) {
          const [x1, y1, x2, y2] = state.drawnBboxNorm;
          if (x2 - x1 < 0.03 && y2 - y1 < 0.03) {
            const half = 0.14;
            state.drawnBboxNorm = [
              Math.max(0, x1 - half),
              Math.max(0, y1 - half),
              Math.min(1, x1 + half),
              Math.min(1, y1 + half),
            ];
          }
        }
      } else {
        const payload = computeBrushMaskPayload();
        state.drawnBboxNorm = payload ? payload.bbox_norm : null;
      }
      drawMaskOverlay();
    };

    canvas.addEventListener("pointerup", finishDrag);
    canvas.addEventListener("pointercancel", finishDrag);
    window.addEventListener("resize", syncMaskCanvasGeometry);
  }

  async function runObjectRegeneration(action = "regenerate") {
    const isErase = action === "erase";
    if (!state.activeVariantStyle) {
      showToast("Сначала сгенерируйте или выберите вариант дизайна", "error");
      return;
    }
    const brushPayload = state.hasBrushMask ? computeBrushMaskPayload() : null;
    const bboxToSend = brushPayload ? brushPayload.bbox_norm : state.drawnBboxNorm;
    if (!bboxToSend) {
      showToast("Выделите область кистью или рамкой на изображении (или выберите зону из списка)", "error");
      return;
    }
    const promptText = $("regen-prompt").value.trim();
    if (!isErase && !promptText) {
      showToast("Опишите, что должно появиться внутри выделенной области (или выберите быстрое действие)", "error");
      return;
    }
    const targetRadio = document.querySelector('input[name="edit-target"]:checked');
    const isExt = Boolean(targetRadio && targetRadio.value === "exterior");

    setBusy(true, isErase ? "Мгновенное удаление объекта и достройка фона (LaMa)..." : "Точечная перегенерация выбранного объекта...", { scope: "editor" });
    try {
      const data = await apiFetch(`/api/sessions/${state.sessionId}/regenerate-object`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          style: state.activeVariantStyle,
          view_idx: state.editorViewIdx,
          prompt: promptText,
          bbox_norm: bboxToSend,
          mask_data_url: brushPayload ? brushPayload.mask_data_url : null,
          expand_px: parseInt($("regen-expand").value, 10) || 12,
          strength: parseFloat($("regen-strength").value) || 0.88,
          steps: parseInt($("regen-steps").value, 10) || 24,
          seed: parseInt($("seed-input").value, 10) || 42,
          is_exterior: isExt,
          use_detector: $("use-detector").checked,
          engine: getSelectedEngine(),
          action: isErase ? "erase" : "regenerate",
        }),
        signal: beginJobSignal(),
      });

      state.regenVersion = data.regen_version;
      state.undoCount = data.undo_count;
      state.variants[data.active_variant_style] = data.variant;

      $("regen-result-panel").classList.remove("hidden");
      $("regen-version-badge").textContent = `Версия #${data.regen_version}`;
      $("regen-before-img").src = apiUrl(data.before_url);
      $("regen-mask-img").src = apiUrl(data.mask_url);
      $("regen-after-img").src = apiUrl(data.after_url);
      $("regen-before-img").onclick = () => openLightbox(data.before_url, "", "До точечной правки");
      $("regen-after-img").onclick = () => openLightbox(data.after_url, data.before_url, `После правки (v${data.regen_version})`);

      clearBrushMask();
      state.drawnBboxNorm = null;
      state.selectedZoneId = null;
      renderVariantsSection();
      renderEditorSection();
      renderReportsSection();
      updateVolUndoBadge();
      showToast(`Объект обновлён (версия #${data.regen_version})!`, "ok");
    } catch (err) {
      if (!isCancelledError(err)) showToast(`Ошибка перегенерации: ${err.message}`, "error");
    } finally {
      endJobSignal();
      setBusy(false);
    }
  }

  function updateVolUndoBadge() {
    if ($("vol-undo-count")) $("vol-undo-count").textContent = String(state.undoCount);
    if ($("btn-vol-undo")) $("btn-vol-undo").disabled = state.undoCount <= 0;
  }

  async function runVolumetricObjectRegen(action = "regenerate") {
    const isErase = action === "erase";
    if (!state.activeVariantStyle) {
      showToast("Сначала сгенерируйте вариант дизайна", "error");
      return;
    }
    const sel = window.ProjectDesign3D?.volSelection;
    if (!sel || (!sel.bboxNorm && !sel.uv)) {
      showToast("Сначала кликните по объекту в 3D или выделите область рамкой (Shift+мышь)", "error");
      return;
    }
    const promptText = $("vol-regen-prompt").value.trim();
    if (!isErase && !promptText) {
      showToast("Опишите, что должно появиться на этом месте в 3D", "error");
      return;
    }
    const targetRadio = document.querySelector('input[name="vol-edit-target"]:checked');
    const isExt = Boolean(targetRadio && targetRadio.value === "exterior");
    const usePointSam = Boolean(sel.isPoint && sel.uv && Array.isArray(sel.uv));

    setBusy(
      true,
      isErase
        ? "Выделение через SAM 2 и удаление объекта (LaMa)..."
        : "Точечная перегенерация объекта (SAM 2) и обновление 3D-сцены...",
      { scope: "scene3d", sub: isErase ? "LaMa удаляет объект и обновляет 3D-сцену" : "Диффузионная перерисовка выделенной области и пересборка 3D" }
    );
    try {
      const data = await apiFetch(`/api/sessions/${state.sessionId}/regenerate-object`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          style: state.activeVariantStyle,
          view_idx: sel.viewIdx,
          prompt: promptText,
          bbox_norm: usePointSam ? null : sel.bboxNorm,
          uv: usePointSam ? sel.uv : null,
          expand_px: 14,
          strength: parseFloat($("vol-regen-strength").value) || 0.88,
          steps: 24,
          seed: parseInt($("seed-input").value, 10) || 42,
          is_exterior: isExt,
          use_detector: $("use-detector").checked,
          engine: getSelectedEngine(),
          action: isErase ? "erase" : "regenerate",
          scene_source: state.active3DSource || "auto",
        }),
        signal: beginJobSignal(),
      });
      state.regenVersion = data.regen_version;
      state.undoCount = data.undo_count;
      const targetSrc = data.scene_source || state.active3DSource || "photo";
      if (targetSrc === "layout") {
        state.layoutVariants[data.active_variant_style] = data.variant;
      } else {
        state.variants[data.active_variant_style] = data.variant;
      }
      renderVariantsSection();
      renderEditorSection();
      renderReportsSection();
      updateVolUndoBadge();
      await load3DPreview(sel.viewIdx, targetSrc);
      showToast(isErase ? "Объект бесшовно удалён (LaMa)!" : `Объект в 3D обновлён (версия #${data.regen_version})!`, "ok");
    } catch (err) {
      if (!isCancelledError(err)) showToast(`Ошибка перегенерации в 3D: ${err.message}`, "error");
    } finally {
      endJobSignal();
      setBusy(false);
    }
  }

  async function undoLastRegen() {
    setBusy(true, "Откат предыдущей правки...");
    try {
      const data = await apiFetch(`/api/sessions/${state.sessionId}/undo`, { method: "POST" });
      state.regenVersion = data.regen_version;
      state.undoCount = data.undo_count;
      const undoSrc = data.scene_source || state.active3DSource || "photo";
      if (undoSrc === "layout") {
        state.layoutVariants[data.active_variant_style] = data.variant;
      } else {
        state.variants[data.active_variant_style] = data.variant;
      }
      renderVariantsSection();
      renderEditorSection();
      renderReportsSection();
      updateVolUndoBadge();
      if (!$("tab-scene3d")?.classList.contains("hidden") && window.ProjectDesign3D?.mode === "volumetric") {
        await load3DPreview(data.view_idx || 0, undoSrc);
      }
      showToast("Предыдущий вид восстановлен", "ok");
    } catch (err) {
      showToast(`Ошибка отката: ${err.message}`, "error");
    } finally {
      setBusy(false);
    }
  }

  // ---- Tab 4: Step 3 Volumetric 3D + Interactive Layout Constructor ----
  function update3DSourceButtons() {
    const bar = $("scene3d-source-bar");
    const btnPhoto = $("btn-3d-src-photo");
    const btnLayout = $("btn-3d-src-layout");
    const hasP = Boolean(state.hasPhoto3D || Object.keys(state.variants || {}).length);
    const hasL = Boolean(state.hasLayout3D || Object.keys(state.layoutVariants || {}).length);
    const curSrc = state.active3DSource === "layout" ? "layout" : "photo";
    const isVol = window.ProjectDesign3D?.mode === "volumetric";
    if (bar) {
      bar.classList.toggle("hidden", !(isVol && hasP && hasL));
    }
    window.ProjectDesign3D?.setRenderUnlocked(hasL || Boolean(window.ProjectDesign3D?.payload));
    if (btnPhoto) {
      btnPhoto.classList.toggle("active", curSrc === "photo");
      btnPhoto.disabled = !hasP;
      btnPhoto.title = hasP ? "Показать 3D-сцену, собранную по тех-сцене дизайна" : "Сначала сгенерируйте дизайн на вкладке 1";
    }
    if (btnLayout) {
      btnLayout.classList.toggle("active", curSrc === "layout");
      btnLayout.disabled = !hasL;
      btnLayout.title = hasL ? "Показать 3D-сцену, сгенерированную по 3D-расстановке" : "Сначала нажмите «Запустить 3D-рендер» в конструкторе";
    }
  }

  function renderTechSceneBuilderGrid() {
    const grid = $("tech-builder-views-grid");
    const cnt = $("tb-selected-count");
    if (!grid) return;
    const entry = state.variants?.[state.activeVariantStyle] || null;
    const views = entry?.views || [];
    grid.innerHTML = "";
    if (!views.length) {
      grid.innerHTML = `<div style="font-size:12.5px; color:var(--text-muted);">Нет сгенерированных ракурсов для активного варианта.</div>`;
      if (cnt) cnt.textContent = "Выбрано ракурсов: 0";
      return;
    }
    for (let pos = 0; pos < views.length; pos += 1) {
      const v = views[pos];
      const vIdx = Number(v.view_idx != null ? v.view_idx : pos);
      const isSel = state.techBuilderSelectedIndices.has(vIdx);
      const card = document.createElement("div");
      card.className = `tech-builder-item${isSel ? " selected" : ""}`;
      const rawAng = Number(v.angle_deg != null ? v.angle_deg : ((pos * 360) / Math.max(1, views.length)));
      const normAng = Math.round(((rawAng % 360) + 360) % 360);
      card.innerHTML = `
        <img src="${escapeHtml(apiUrl(v.image_url))}" alt="Ракурс ${vIdx + 1}" />
        <label class="inline-row" style="font-size:12px; cursor:pointer; justify-content:space-between;">
          <span class="inline-row" style="gap:5px;">
            <input type="checkbox" ${isSel ? "checked" : ""} />
            <b>Ракурс ${vIdx + 1}</b>
          </span>
          <span style="color:var(--text-muted);">${normAng}°</span>
        </label>
      `;
      card.addEventListener("click", (e) => {
        if (e.target.tagName !== "INPUT") {
          if (state.techBuilderSelectedIndices.has(vIdx)) state.techBuilderSelectedIndices.delete(vIdx);
          else state.techBuilderSelectedIndices.add(vIdx);
          renderTechSceneBuilderGrid();
        }
      });
      card.querySelector("input").addEventListener("change", (e) => {
        if (e.target.checked) state.techBuilderSelectedIndices.add(vIdx);
        else state.techBuilderSelectedIndices.delete(vIdx);
        renderTechSceneBuilderGrid();
      });
      grid.appendChild(card);
    }
    if (cnt) cnt.textContent = `Выбрано ракурсов: ${state.techBuilderSelectedIndices.size}`;
  }

  function openTechSceneBuilderModal() {
    const entry = state.variants?.[state.activeVariantStyle] || null;
    const views = entry?.views || [];
    if (!views.length) {
      showToast("Сначала сгенерируйте хотя бы один дизайн-вариант", "error");
      return;
    }
    const builtIdxs = Array.isArray(entry.tech_scene_view_indices) && entry.tech_scene_view_indices.length
      ? entry.tech_scene_view_indices
      : views.map((v, pos) => Number(v.view_idx != null ? v.view_idx : pos));
    state.techBuilderSelectedIndices = new Set(builtIdxs);
    renderTechSceneBuilderGrid();
    $("tech-scene-builder-modal")?.classList.remove("hidden");
  }

  function closeTechSceneBuilderModal() {
    $("tech-scene-builder-modal")?.classList.add("hidden");
  }

  async function rebuildTechnicalSceneFromDesign(selectedIndices = null, emptyRoom = false) {
    if (!state.sessionId) return;
    const entry = state.variants?.[state.activeVariantStyle] || null;
    const allIdxs = (entry?.views || []).map((v, pos) => Number(v.view_idx != null ? v.view_idx : pos));
    const chosen = Array.isArray(selectedIndices) ? selectedIndices : allIdxs;
    if (!emptyRoom && chosen.length === 0) {
      showToast("Выберите хотя бы один ракурс дизайна или нажмите «Пустая комната»", "error");
      return;
    }
    closeTechSceneBuilderModal();
    setBusy(
      true,
      emptyRoom
        ? "Создание пустой технической сцены с текстурами дизайна..."
        : `Распознавание мебели (${chosen.length} рак.) и сборка техсцены...`,
      { scope: "scene3d", sub: "Запуск только по выбранным вами ракурсам дизайна" }
    );
    startProgressPolling();
    try {
      const data = await apiFetch(`/api/sessions/${state.sessionId}/technical-scene-from-design`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          selected_view_indices: chosen.length ? chosen : null,
          use_detector: !emptyRoom && $("use-detector")?.checked !== false,
          empty_room: Boolean(emptyRoom),
          style: state.activeVariantStyle || null,
        }),
      });
      if (data.session) {
        applySessionState(data.session, false);
      }
      if (data.layout_3d) {
        window.ProjectDesign3D?.setLayout(data.layout_3d);
      }
      window.ProjectDesign3D?.setMode("constructor");
      showToast(
        emptyRoom
          ? "Создана пустая техсцена с отделкой дизайна — расставьте мебель вручную"
          : `Техсцена собрана по ${chosen.length} ракурсам (объектов: ${data.layout_3d?.items?.length || 0})`,
        "ok"
      );
    } catch (err) {
      showToast(`Не удалось пересобрать техсцену: ${err.message}`, "error");
    } finally {
      setBusy(false);
    }
  }

  function update3DBadge() {
    const srcTag = state.active3DSource === "layout" ? " • 360° из тех-сцены" : state.hasPhoto3D ? " • из тех-сцены дизайна" : "";
    $("scene3d-active-style").textContent = state.activeVariantStyle
      ? `Активный вариант: ${state.activeVariantStyle}${srcTag}`
      : "Активный вариант: не выбран (доступен конструктор)";
    update3DSourceButtons();
  }

  async function loadLayoutCatalog() {
    try {
      const data = await apiFetch("/api/layout-catalog");
      window.ProjectDesign3D?.setCatalog(data.items || []);
    } catch (_) {}
  }

  async function ensureLayoutLoaded(reset = false) {
    if (!state.sessionId && bootstrapPromise) {
      await bootstrapPromise.catch(() => {});
    }
    if (!state.sessionId) return;
    const data = await apiFetch(`/api/sessions/${state.sessionId}/layout-3d${reset ? "?reset=true" : ""}`);
    window.ProjectDesign3D?.setLayout(data.layout_3d);
  }

  async function ensure3DReady() {
    if (!state.sessionId && bootstrapPromise) {
      await bootstrapPromise.catch(() => {});
    }
    if (!state.sessionId) return;
    if (window.ProjectDesign3D) {
      window.ProjectDesign3D.toggleFullscreen3D(true);
      if (!state.entered3DStudioOnce) {
        state.entered3DStudioOnce = true;
        window.ProjectDesign3D.toggleSideDock(true);
      }
    }
    await ensureLayoutLoaded(false).catch(() => {});
    if (state.hasLayout3D && window.ProjectDesign3D?.mode === "volumetric") {
      await load3DPreview(0, "layout");
    } else {
      window.ProjectDesign3D?.setMode("constructor");
      update3DSourceButtons();
    }
    const st = state.activeVariantStyle;
    const activeVar = st ? state.variants?.[st] : null;
    if (activeVar && activeVar.tech_scene_built === false && !state.techBuilderPromptedStyles.has(st)) {
      state.techBuilderPromptedStyles.add(st);
      openTechSceneBuilderModal();
    }
  }

  async function load3DPreview(viewIdx = 0, sceneSource = null, opts = {}) {
    const hasL = Boolean(state.hasLayout3D || Object.keys(state.layoutVariants || {}).length);
    const hasAny = Boolean(hasL || state.hasPhoto3D || state.activeVariantStyle);
    if (!hasAny) {
      showToast("Техническая сцена подготовлена — расставьте объекты и запустите 3D-рендер");
      await ensureLayoutLoaded(false);
      window.ProjectDesign3D?.setMode("constructor");
      return;
    }
    const targetSrc = sceneSource || state.active3DSource || "auto";
    const useTripoChecked = Boolean($("vol-use-triposr")?.checked);
    const busyTitle = opts.isTripoToggle && useTripoChecked
      ? "TripoSR: повторная 3D-генерация формы предметов по фото..."
      : targetSrc === "layout"
        ? "Загрузка 3D-сцены из конструктора расстановки..."
        : (useTripoChecked ? "Построение 3D-сцены с TripoSR-формой предметов..." : "Построение объёмной 3D-сцены из дизайна по фото/видео...");
    const busySub = opts.isTripoToggle && useTripoChecked
      ? "Нейросеть строит индивидуальные 3D-меши (.glb) для объектов сцены"
      : (targetSrc === "layout" ? "Загрузка PBR-отделки и моделей конструктора" : "Пересчёт глубины и 3D-объектов сцены");
    setBusy(true, busyTitle, { scope: "scene3d", sub: busySub });
    try {
      const useTripo = useTripoChecked ? "true" : "false";
      const payload = await apiFetch(
        `/api/sessions/${state.sessionId}/3d-payload?view_idx=${viewIdx}&use_triposr=${useTripo}&scene_source=${encodeURIComponent(targetSrc)}`,
        { signal: beginJobSignal() }
      );
      if (payload.config) syncRoomDimsFromConfig(payload.config);
      if (payload.scene_source) state.active3DSource = payload.scene_source;
      if (typeof payload.has_photo_3d === "boolean") state.hasPhoto3D = payload.has_photo_3d;
      if (typeof payload.has_layout_3d === "boolean") state.hasLayout3D = payload.has_layout_3d;
      if (payload.active_variant_style) state.activeVariantStyle = payload.active_variant_style;
      update3DBadge();
      const viewsBar = $("scene3d-views-bar");
      viewsBar.innerHTML = "";
      for (const vv of payload.volumetric_views || payload.views || []) {
        const b = document.createElement("button");
        b.type = "button";
        b.dataset.viewIdx = String(vv.view_idx);
        b.className = `btn btn-sm ${vv.view_idx === payload.active_view_idx ? "btn-primary" : ""}`;
        b.textContent = `Ракурс ${vv.view_idx + 1}`;
        b.addEventListener("click", () => window.ProjectDesign3D?.focusVolumetricView(vv.view_idx));
        viewsBar.appendChild(b);
      }

      const isLayered = payload.renderer_mode === "volumetric_layered_v2";
      const s3d = payload.solid_3d || {};
      const solidLabel =
        s3d.mode === "technical_scene_3d"
          ? `Чистая PBR 3D-сцена (объектов: ${s3d.object_count || 0})`
          : s3d.mode === "projective_layout"
            ? (s3d.has_baked_photoreal ? "Фотореал 3D-сцена (360° UV-запекание + .glb)" : "Фотореал 3D-сцена (.glb + проекция)")
            : s3d.mode === "vggt_dense_3d"
              ? `Плотная 3D-геометрия VGGT (объектов: ${s3d.object_count || 0})`
              : s3d.mode === "photo_solid_glb"
                ? `Твёрдая 3D-сцена (3D-объекты .glb: ${s3d.object_count || 0})`
                : isLayered
                  ? "Твёрдая 3D-комната (SAM 2 + LaMa)"
                  : "Твёрдая 3D-комната";
      const vggtTag =
        s3d.vggt_source === "vggt_1b"
          ? ` • VGGT-геометрия (${Math.round((s3d.vggt_confidence || 0) * 100)}%)`
          : s3d.vggt_source === "technical_scene"
            ? " • Замкнутая техсцена (0 слепых пятен)"
            : "";
      const tripoTag = s3d.triposr_requested
        ? (s3d.triposr_count > 0 ? ` • TripoSR: ${s3d.triposr_count} меш.` : " • TripoSR: каталог .glb")
        : "";
      const srcBadge = payload.scene_source === "layout" ? "[Фотореал из расстановки]" : "[Из тех-сцены дизайна]";
      $("scene3d-meta").textContent =
        `${srcBadge} ${solidLabel}: ${payload.active_variant_style} • Ракурсов: ${(payload.volumetric_views || []).length}${vggtTag}${tripoTag} • Версия: v${payload.regen_version}`;

      if (opts.isTripoToggle || s3d.triposr_requested) {
        if (payload.scene_source === "layout") {
          if (opts.isTripoToggle) showToast("TripoSR работает только для 3D из дизайна по фото; в расстановке используются чистые .glb каталога");
        } else if (s3d.triposr_requested && s3d.triposr_count > 0) {
          showToast(`TripoSR завершён: реконструировано 3D-объектов: ${s3d.triposr_count}`, "ok");
        } else if (s3d.triposr_requested && !s3d.triposr_cached) {
          showToast("TripoSR: веса stabilityai/TripoSR не найдены локально — использованы каталожные .glb", "error");
        } else if (opts.isTripoToggle && s3d.triposr_requested) {
          showToast("TripoSR: не найдено подходящих объектов для 3D-вырезки — показаны каталожные модели");
        } else if (opts.isTripoToggle && !s3d.triposr_requested) {
          showToast("Возвращены ровные 3D-модели из каталога", "ok");
        }
      }

      window.ProjectDesign3D?.setPayload(payload, "volumetric");
    } catch (err) {
      if (!isCancelledError(err)) showToast(`Ошибка 3D-загрузки: ${err.message}`, "error");
    } finally {
      endJobSignal();
      setBusy(false);
    }
  }

  async function previewLayoutMaps(layout3d, pose, captures = {}, autoCamera = false) {
    if (!layout3d) return;
    const cfg = collectRoomConfig();
    const payload = {
      layout_3d: layout3d,
      camera_pose: pose,
      styles: Array.from(state.selectedStyles).length ? Array.from(state.selectedStyles) : ["Скандинавский (Scandi)"],
      room_type: cfg.room_type,
      budget_tier: cfg.budget_tier,
      light_type: cfg.light_type,
      engine: cfg.engine,
      ...(captures || {}),
    };
    const data = await apiFetch(`/api/sessions/${state.sessionId}/layout-preview-maps`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    $("layout-maps-preview").classList.remove("hidden");
    $("layout-depth-preview-img").src = apiUrl(data.depth_url);
    $("layout-lines-preview-img").src = apiUrl(data.lines_url);
    if (autoCamera) {
      showToast("Камера была сверху — карты сняты изнутри комнаты (ракурс «Из угла»)", "ok");
    }
  }

  function renderLayoutGallery(styleOverride = null) {
    const box = $("layout-gallery-box");
    const strip = $("layout-gallery-strip");
    const cnt = $("layout-gallery-count");
    const jumpBtn = $("btn-gallery-jump-cam");
    const refBtn = $("btn-gallery-set-ref");
    const upBtn = $("btn-gallery-upscale");
    const upAllBtn = $("btn-gallery-upscale-all");
    const delShotBtn = $("btn-gallery-delete-shot");
    const strictBox = $("strict-consistency-box");
    const strictRefSel = $("strict-ref-shot-select");
    if (!box || !strip) return;
    const { style: st, shots } = getActiveCatalogStyleAndShots(styleOverride);
    if (!shots.length) {
      box.classList.add("hidden");
      strip.innerHTML = "";
      if (cnt) cnt.textContent = "0";
      if (jumpBtn) jumpBtn.classList.add("hidden");
      if (refBtn) refBtn.classList.add("hidden");
      if (upBtn) upBtn.classList.add("hidden");
      if (upAllBtn) upAllBtn.classList.add("hidden");
      if (delShotBtn) delShotBtn.classList.add("hidden");
      if (strictBox) strictBox.classList.add("hidden");
      return;
    }
    box.classList.remove("hidden");
    if (strictBox) strictBox.classList.remove("hidden");
    if (strictRefSel) {
      const prevRef = strictRefSel.value;
      strictRefSel.innerHTML = "";
      const refShot = shots.find((s) => s.is_reference) || shots[0];
      for (const s of shots) {
        const opt = document.createElement("option");
        opt.value = s.id;
        opt.textContent = `${s.is_reference ? "" : ""}${s.label || `Ракурс ${s.index}`}`;
        if (prevRef && prevRef === s.id) opt.selected = true;
        strictRefSel.appendChild(opt);
      }
      if (!prevRef || !shots.some((s) => s.id === prevRef)) {
        if (refShot) strictRefSel.value = refShot.id;
      }
    }
    if (cnt) cnt.textContent = String(shots.length);
    if (!state.activeGalleryShotId || !shots.some((s) => s.id === state.activeGalleryShotId)) {
      state.activeGalleryShotId = shots[shots.length - 1].id;
    }
    strip.innerHTML = "";
    for (const sh of shots) {
      const wrap = document.createElement("button");
      wrap.type = "button";
      const refMark = sh.is_reference ? " Эталон" : "";
      wrap.title = `${sh.label || "Ракурс"}${refMark} (${sh.ts || ""}) — клик для просмотра`;
      wrap.className = "gallery-shot-thumb";
      wrap.style.border = sh.id === state.activeGalleryShotId ? "2px solid var(--accent)" : (sh.is_reference ? "2px solid var(--gold)" : "1px solid var(--border)");
      const im = document.createElement("img");
      im.src = apiUrl(sh.image_url);
      im.alt = sh.label || "Ракурс";
      im.style.cssText = "width:100%;height:100%;object-fit:cover;display:block;";
      const lbl = document.createElement("span");
      lbl.className = "gallery-shot-lbl";
      lbl.textContent = `#${sh.index || ""}`;
      wrap.appendChild(im);
      wrap.appendChild(lbl);
      if (sh.is_reference) {
        const star = document.createElement("span");
        star.textContent = "★";
        star.title = "Эталон стиля";
        star.style.cssText = "position:absolute;right:3px;top:2px;font-size:12px;color:#FBBF24;line-height:1;filter:drop-shadow(0 1px 2px rgba(0,0,0,0.9));";
        wrap.appendChild(star);
      }
      const delX = document.createElement("span");
      delX.className = "gallery-shot-del-x";
      delX.textContent = "×";
      delX.title = "Удалить этот кадр";
      delX.addEventListener("click", async (ev) => {
        ev.stopPropagation();
        if (!state.sessionId) return;
        try {
          const qs = st ? `?style=${encodeURIComponent(st)}` : "";
          const resp = await apiFetch(`/api/sessions/${state.sessionId}/layout-gallery/${encodeURIComponent(sh.id)}${qs}`, { method: "DELETE" });
          state.layoutGallery = resp.layout_gallery || state.layoutGallery;
          if (state.activeGalleryShotId === sh.id) state.activeGalleryShotId = null;
          markDirty();
          renderLayoutGallery(st);
          renderLayoutCatalog(st);
          renderPdfShotsPicker();
          updateCatalogCounts();
          showToast(`Ракурс «${sh.label || ""}» удалён`, "ok");
        } catch (err) {
          showToast(`Ошибка удаления ракурса: ${err.message}`, "error");
        }
      });
      wrap.appendChild(delX);
      wrap.addEventListener("click", () => {
        state.activeGalleryShotId = sh.id;
        if ($("layout-render-result-img")) {
          $("layout-render-result-img").src = apiUrl(sh.image_url);
          const openSh = () => openLightbox(sh.image_url, sh.preview_url || "", `${sh.label || "Ракурс"}${refMark} • ${sh.style || st}`);
          $("layout-render-result-img").onclick = openSh;
          if ($("btn-layout-open-lightbox")) $("btn-layout-open-lightbox").onclick = openSh;
        }
        if ($("layout-render-auto-note")) {
          $("layout-render-auto-note").textContent = `${sh.label || "Ракурс"}${refMark} (${sh.ts || ""}) — единый стиль по галерее.`;
        }
        renderLayoutGallery(st);
      });
      strip.appendChild(wrap);
    }
    const selShot = shots.find((s) => s.id === state.activeGalleryShotId);
    if (jumpBtn) {
      jumpBtn.classList.toggle("hidden", !selShot?.camera_pose);
      jumpBtn.onclick = () => {
        if (selShot?.camera_pose) {
          window.ProjectDesign3D?.applyCameraPose?.(selShot.camera_pose);
          showToast(`Камера перемещена к ${selShot.label || "ракурсу"}`, "ok");
        }
      };
    }
    if (refBtn) {
      refBtn.classList.toggle("hidden", !selShot || Boolean(selShot.is_reference));
      refBtn.onclick = async () => {
        if (!state.sessionId || !selShot) return;
        try {
          const qs = st ? `?style=${encodeURIComponent(st)}` : "";
          const resp = await apiFetch(`/api/sessions/${state.sessionId}/layout-gallery/${encodeURIComponent(selShot.id)}/set-reference${qs}`, { method: "POST" });
          state.layoutGallery = resp.layout_gallery || state.layoutGallery;
          renderLayoutGallery(st);
          showToast(`${selShot.label || "Ракурс"} назначен эталоном стиля!`, "ok");
        } catch (err) {
          showToast(`Ошибка назначения эталона: ${err.message}`, "error");
        }
      };
    }
    if (upBtn) {
      upBtn.classList.toggle("hidden", !selShot);
      upBtn.onclick = async () => {
        if (!state.sessionId || !selShot || state.isBusy) return;
        const cfg = collectRoomConfig();
        const upEng = cfg.engine === "sdxl" ? "sdxl" : (cfg.engine === "sd15" ? "sd15" : "sdxl_turbo");
        setBusy(true, `Улучшение детализации ${selShot.label || "кадра"} (Hires 1.5×)...`, { scope: "scene3d", sub: "Тайловый ControlNet-апскейл без перегрузки VRAM" });
        try {
          const resp = await apiFetch(`/api/sessions/${state.sessionId}/layout-gallery/${encodeURIComponent(selShot.id)}/upscale`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ style: st || undefined, engine: upEng, sdxl_model: cfg.sdxl_model, scale: 1.5 }),
            signal: beginJobSignal(),
          });
          state.layoutGallery = resp.layout_gallery || state.layoutGallery;
          if (resp.image_url && $("layout-render-result-img")) {
            $("layout-render-result-img").src = apiUrl(resp.image_url);
          }
          renderLayoutGallery(st);
          showToast(`Hires 1.5× готов (${resp.size?.[0]}×${resp.size?.[1]}, ${resp.elapsed || 0}с)!`, "ok");
        } catch (err) {
          if (!isCancelledError(err)) showToast(`Ошибка Hires-апскейла: ${err.message}`, "error");
        } finally {
          endJobSignal();
          setBusy(false);
        }
      };
    }
    if (upAllBtn) {
      upAllBtn.classList.toggle("hidden", shots.length < 1);
      upAllBtn.onclick = upscaleAllCatalogShots;
    }
    if (delShotBtn) {
      delShotBtn.classList.toggle("hidden", !selShot);
      delShotBtn.onclick = async () => {
        if (!state.sessionId || !selShot) return;
        try {
          const qs = st ? `?style=${encodeURIComponent(st)}` : "";
          const resp = await apiFetch(`/api/sessions/${state.sessionId}/layout-gallery/${encodeURIComponent(selShot.id)}${qs}`, { method: "DELETE" });
          state.layoutGallery = resp.layout_gallery || state.layoutGallery;
          state.activeGalleryShotId = null;
          markDirty();
          renderLayoutGallery(st);
          renderLayoutCatalog(st);
          renderPdfShotsPicker();
          updateCatalogCounts();
          showToast(`Ракурс «${selShot.label || ""}» удалён`, "ok");
        } catch (err) {
          showToast(`Ошибка удаления ракурса: ${err.message}`, "error");
        }
      };
    }
    const clearBtn = $("btn-gallery-clear");
    if (clearBtn) {
      clearBtn.onclick = async () => {
        if (!state.sessionId) return;
        if (!window.confirm("Очистить все ракурсы текущего каталога?")) return;
        try {
          const qs = st ? `?style=${encodeURIComponent(st)}` : "";
          const resp = await apiFetch(`/api/sessions/${state.sessionId}/layout-gallery${qs}`, { method: "DELETE" });
          state.layoutGallery = resp.layout_gallery || {};
          state.activeGalleryShotId = null;
          markDirty();
          renderLayoutGallery(st);
          renderLayoutCatalog(st);
          renderPdfShotsPicker();
          updateCatalogCounts();
          showToast("Галерея ракурсов очищена", "ok");
        } catch (err) {
          showToast(`Ошибка очистки галереи: ${err.message}`, "error");
        }
      };
    }
  }

  async function renderFromLayout(layout3d, pose, captures = {}, autoCamera = false) {
    if (!layout3d) return;
    const cfg = collectRoomConfig();
    const s3dStyle = $("scene3d-style-select")?.value || "";
    const styles = Array.from(state.selectedStyles);
    const chosenStyles = s3dStyle ? [s3dStyle] : (styles.length ? styles : [state.activeVariantStyle || "Скандинавский (Scandi)"]);
    const s3dCustomPrompt = $("scene3d-custom-prompt")?.value.trim() || "";
    const effCustomPrompt = s3dCustomPrompt || $("custom-prompt").value.trim();

    const isBatch4 = Boolean(captures?.batch_independent_views);
    const isCirc = Array.isArray(captures?.extra_views) && captures.extra_views.length > 0 && !isBatch4;
    const consMode = $("layout-consistency-mode")?.value || "style";
    const engineLabel = cfg.engine === "sdxl" ? "SDXL Pro HD" : (cfg.engine === "sdxl_turbo" ? "SDXL Турбо 8 шаг." : "SD 1.5 + IP-Adapter");
    setBusy(
      true,
      isBatch4
        ? `Генерация 4 независимых снимков по углам [${engineLabel}]...`
        : (isCirc
            ? `Последовательный 360°-рендер 6 ракурсов [${engineLabel}] по 3D-расстановке (.glb)...`
            : `Генерация дизайна [${engineLabel}] строго по 3D-расстановке (.glb)...`),
      { scope: "scene3d", sub: "Рендер по картам глубины и контуров из 3D-конструктора" }
    );
    startProgressPolling();
    try {
      const data = await apiFetch(`/api/sessions/${state.sessionId}/render-from-layout`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          layout_3d: layout3d,
          camera_pose: pose,
          styles: chosenStyles,
          room_type: cfg.room_type,
          budget_tier: cfg.budget_tier,
          light_type: cfg.light_type,
          wishes: $("wishes-input").value.trim(),
          custom_prompt: effCustomPrompt,
          seed: cfg.seed,
          geometry_flex: parseFloat($("geometry-flex").value) || 0.62,
          guidance_end: parseFloat($("guidance-end").value) || 0.65,
          steps: parseInt($("sd-steps").value, 10) || 26,
          guidance_scale: parseFloat($("guidance-scale").value) || 8.0,
          use_detector: $("use-detector").checked,
          engine: cfg.engine,
          sdxl_model: cfg.sdxl_model,
          model_profile_id: cfg.model_profile_id,
          consistency_mode: consMode,
          strict_consistency: Boolean($("toggle-strict-consistency")?.checked ?? true),
          reference_shot_id: $("strict-ref-shot-select")?.value || undefined,
          catalog_id: state.activeCatalogId || undefined,
          camera_mode: captures?.camMode || "optimal",
          ...(captures || {}),
        }),
        signal: beginJobSignal(),
      });
      applySessionState(data.session, false);
      $("layout-maps-preview").classList.remove("hidden");
      $("layout-depth-preview-img").src = apiUrl(data.depth_url);
      $("layout-lines-preview-img").src = apiUrl(data.lines_url);

      const layoutSt = data.layout_style || data.active_variant_style;
      const activeVar = data.session?.layout_variants?.[layoutSt] || data.session?.variants?.[data.active_variant_style];
      const resUrl = data.result_url || activeVar?.image_url || "";
      if (resUrl && $("layout-render-result")) {
        $("layout-render-result").classList.remove("hidden");
        $("layout-render-result-img").src = apiUrl(resUrl);
        $("layout-render-auto-note").textContent = captures?.topdown_view
          ? "Снято как вид сверху (план-разрез)."
          : captures?.camMode === "current"
          ? "Снято строго с вашей текущей позиции камеры."
          : (autoCamera
              ? "Снято с оптимального 3D-ракурса внутри комнаты."
              : "Снято с выбранной вами камеры в комнате.");
        const openFull = () => openLightbox(resUrl, data.preview_url || "", `Рендер по расстановке • ${layoutSt}`);
        $("layout-render-result-img").onclick = openFull;
        if ($("btn-layout-open-lightbox")) $("btn-layout-open-lightbox").onclick = openFull;
        if ($("btn-layout-open-3d")) $("btn-layout-open-3d").onclick = () => load3DPreview(0, "layout");
      }

      if (data.layout_gallery) {
        state.layoutGallery = data.layout_gallery;
      }
      renderLayoutGallery(layoutSt);
      renderLayoutCatalog(layoutSt);
      renderPdfShotsPicker();
      updateCatalogCounts();
      checkTechSceneStyleMismatch();
      if (data.style_mismatch_warning?.reason) {
        showToast(`${data.style_mismatch_warning.reason}`, "warn");
      }
      markDirty();
      state.hasLayout3D = true;
      state.active3DSource = "layout";
      state.lastLayoutRenderMode = isCirc ? "full3d" : "single";
      if (window.ProjectDesign3D) {
        window.ProjectDesign3D._userToggledPhotoProj = false;
        window.ProjectDesign3D.setRenderUnlocked(true);
      }
      update3DSourceButtons();
      syncExperimental3DVisibility();
      logOp("render_from_layout", `Готов рендер (${isCirc ? "6 ракурсов 3D" : "1 ракурс"})`, "info");
      if (isCirc || state.experimental3DEnabled) {
        if (isCirc) {
          state.experimental3DEnabled = true;
          localStorage.setItem("projectdesign_exp_3d", "1");
          syncExperimental3DVisibility();
        }
        showToast("Фотореал 3D-сцена по расстановке готова — открываю!", "ok");
        await load3DPreview(0, "layout");
      } else {
        showToast("Ракурс отрендерен и добавлен в Каталог!", "ok");
        window.ProjectDesign3D?.toggleSideDock?.(false);
        const resCard = $("layout-render-result");
        if (resCard) {
          resCard.classList.remove("hidden");
          setTimeout(() => resCard.scrollIntoView({ behavior: "smooth", block: "end" }), 120);
        }
      }
    } catch (err) {
      if (!isCancelledError(err)) showToast(`Ошибка генерации по расстановке: ${err.message}`, "error");
    } finally {
      endJobSignal();
      setBusy(false);
    }
  }

  async function render360Panorama(layout3d, cubeData = null) {
    if (!layout3d) return;
    const cfg = collectRoomConfig();
    const s3dStyle = $("scene3d-style-select")?.value || "";
    const styles = Array.from(state.selectedStyles);
    const chosenStyles = s3dStyle ? [s3dStyle] : (styles.length ? styles : [state.activeVariantStyle || "Скандинавский (Scandi)"]);
    const s3dCustomPrompt = $("scene3d-custom-prompt")?.value.trim() || "";
    const effCustomPrompt = s3dCustomPrompt || $("custom-prompt").value.trim();
    const engineLabel = cfg.engine === "sdxl" ? "SDXL Pro HD" : (cfg.engine === "sdxl_turbo" ? "SDXL Турбо 8 шаг." : "SD 1.5 + IP-Adapter");
    setBusy(
      true,
      `Генерация бесшовной 360°-панорамы [${engineLabel}]...`,
      { scope: "scene3d", sub: "1 проход с круговым circular padding (0 швов на стыке 0°/360°)" }
    );
    startProgressPolling();
    try {
      const data = await apiFetch(`/api/sessions/${state.sessionId}/render-360-panorama`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          layout_3d: layout3d,
          camera_pose: cubeData?.camera_pose || undefined,
          styles: chosenStyles,
          room_type: cfg.room_type,
          light_type: cfg.light_type,
          wishes: $("wishes-input").value.trim(),
          custom_prompt: effCustomPrompt,
          seed: cfg.seed,
          steps: parseInt($("sd-steps").value, 10) || 24,
          guidance_scale: parseFloat($("guidance-scale").value) || 7.5,
          engine: cfg.engine,
          sdxl_model: cfg.sdxl_model,
          cubemap_preview_b64: cubeData?.cubemap_preview_b64 || null,
          cubemap_world_depth_b64: cubeData?.cubemap_world_depth_b64 || null,
        }),
        signal: beginJobSignal(),
      });
      if (data.session) applySessionState(data.session, false);
      const panoUrl = data.panorama_360_url || "";
      if (panoUrl && window.ProjectDesign3D) {
        state.hasLayout3D = true;
        state.active3DSource = "layout";
        state.lastLayoutRenderMode = "360";
        window.ProjectDesign3D.setRenderUnlocked(true);
        window.ProjectDesign3D.panorama360Url = panoUrl;
        state.experimental3DEnabled = true;
        localStorage.setItem("projectdesign_exp_3d", "1");
        syncExperimental3DVisibility();
        const panoBtn = $("btn-mode-pano360");
        if (panoBtn) {
          panoBtn.classList.remove("hidden");
          panoBtn.disabled = false;
        }
        const panoDl = $("btn-download-pano360");
        if (panoDl) {
          panoDl.classList.remove("hidden");
          panoDl.href = apiUrl(panoUrl);
        }
        window.ProjectDesign3D.setMode("panorama360");
      }
      logOp("render_360_panorama", `Бесшовная 360°-панорама готова (${data.elapsed || 0}с)`, "info");
      showToast("Бесшовный 360° фотореал-тур готов!", "ok");
    } catch (err) {
      if (!isCancelledError(err)) showToast(`Ошибка генерации 360°-панорамы: ${err.message}`, "error");
    } finally {
      endJobSignal();
      setBusy(false);
    }
  }

  async function reRenderFromCurrentLayout() {
    if (!window.ProjectDesign3D?.getLayout()) {
      await ensureLayoutLoaded(false).catch(() => {});
    }
    const l3d = window.ProjectDesign3D?.getLayout();
    if (!l3d) {
      return load3DPreview(0, state.active3DSource || "auto");
    }
    const modeBtnId = state.lastLayoutRenderMode === "360"
      ? "btn-render-from-layout-360"
      : (state.lastLayoutRenderMode === "full3d" ? "btn-render-from-layout-full3d" : "btn-render-from-layout");
    $(modeBtnId)?.click();
  }

  async function upscaleCurrent3DScene() {
    if (!state.sessionId || state.isBusy) return;
    const cfg = collectRoomConfig();
    const curMode = window.ProjectDesign3D?.mode === "panorama360" ? "panorama360" : "volumetric";
    const engineLabel = cfg.engine === "sdxl" ? "SDXL Pro HD" : (cfg.engine === "sdxl_turbo" ? "SDXL Турбо" : "SD 1.5");
    setBusy(
      true,
      curMode === "panorama360"
        ? `Апскейл 360°-панорамы [${engineLabel}] до 2560×1280...`
        : `Апскейл 3D-сцены [${engineLabel}] (тайловый Hires 1.5×)...`,
      { scope: "scene3d", sub: "Сглаживание «лесенок» и повышение резкости без перегрузки 8 GB VRAM" }
    );
    startProgressPolling();
    try {
      const resp = await apiFetch(`/api/sessions/${state.sessionId}/upscale-3d-scene`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode: curMode,
          style: state.activeVariantStyle || undefined,
          engine: cfg.engine,
          sdxl_model: cfg.sdxl_model,
          scale: 1.5,
        }),
        signal: beginJobSignal(),
      });
      if (resp.mode === "panorama360" && resp.panorama_360_url && window.ProjectDesign3D) {
        window.ProjectDesign3D.panorama360Url = resp.panorama_360_url;
        const panoDl = $("btn-download-pano360");
        if (panoDl) panoDl.href = apiUrl(resp.panorama_360_url);
        window.ProjectDesign3D.setMode("panorama360");
        showToast(`360°-сфера улучшена (${resp.size?.[0]}×${resp.size?.[1]}, ${resp.elapsed || 0}с)!`, "ok");
      } else {
        if (resp.session) applySessionState(resp.session, false);
        await load3DPreview(0, state.active3DSource || "layout");
        showToast(`3D-сцена улучшена (${resp.views_upscaled || 1} ракурс(ов), ${resp.size?.[0]}×${resp.size?.[1]}, ${resp.elapsed || 0}с)!`, "ok");
      }
      logOp("upscale_3d_scene", `Апскейл ${resp.mode} готов (${resp.size?.[0]}×${resp.size?.[1]})`, "info");
    } catch (err) {
      if (!isCancelledError(err)) showToast(`Ошибка апскейла 3D: ${err.message}`, "error");
    } finally {
      endJobSignal();
      setBusy(false);
    }
  }

  async function refreshLogsModal() {
    if (!state.sessionId) return;
    const onlyErr = Boolean($("logs-only-errors")?.checked);
    const listEl = $("logs-list");
    const gpuEl = $("logs-gpu-summary");
    if (!listEl) return;
    try {
      const qs = onlyErr ? "?level=error&limit=300" : "?limit=300";
      const data = await apiFetch(`/api/sessions/${state.sessionId}/logs${qs}`);
      if (gpuEl && data.gpu) {
        const g = data.gpu;
        gpuEl.textContent = g.cuda_available
          ? `GPU: ${g.device_name || "CUDA"} • Свободно ${g.free_gb} GB / ${g.total_gb} GB • Записей: ${(data.entries || []).length}`
          : `CPU-режим (CUDA недоступна) • Записей: ${(data.entries || []).length}`;
      }
      const entries = (data.entries || []).slice().reverse();
      if (!entries.length) {
        listEl.innerHTML = `<div style="color:var(--text-muted); padding:10px;">Записей пока нет. Выполните загрузку, оценку размеров или генерацию.</div>`;
        return;
      }
      listEl.innerHTML = entries
        .map((e) => {
          const col = e.level === "error" ? "var(--danger)" : e.level === "warn" ? "var(--warn)" : "var(--accent-strong)";
          const dur = e.duration_s != null ? ` <b>(${e.duration_s}с)</b>` : "";
          const det = e.details && Object.keys(e.details).length
            ? `<div style="color:var(--text-muted); font-size:11px; margin-top:2px;">${escapeHtml(JSON.stringify(e.details))}</div>`
            : "";
          return `<div style="padding:5px 8px; border-bottom:1px solid var(--border);">
            <span style="color:var(--text-muted);">[${escapeHtml(e.ts)}]</span>
            <span style="color:${col}; font-weight:600;">[${escapeHtml(e.level.toUpperCase())}]</span>
            <span class="log-stage-tag">[${escapeHtml(e.source)}/${escapeHtml(e.stage)}]</span>${dur}
            <span>${escapeHtml(e.message)}</span>${det}
          </div>`;
        })
        .join("");
    } catch (err) {
      listEl.innerHTML = `<div style="color:var(--danger); padding:10px;">Ошибка загрузки журнала: ${escapeHtml(err.message)}</div>`;
    }
  }

  function openLogsModal() {
    $("logs-modal")?.classList.remove("hidden");
    refreshLogsModal();
  }

  async function clearLogsModal() {
    if (!state.sessionId) return;
    await apiFetch(`/api/sessions/${state.sessionId}/logs`, { method: "DELETE" }).catch(() => {});
    state.opLogs = [];
    await refreshLogsModal();
    showToast("Журнал очищен", "info");
  }

  function exportLogsZip() {
    if (!state.sessionId) return;
    downloadFileClean(`/api/sessions/${state.sessionId}/logs/export.zip`, `projectdesign_logs_${state.sessionId}.zip`);
    showToast("Логи упакованы в ZIP и сохранены в папке logs/", "ok");
  }

  // ---- Tab 5: Analyze, Estimate, Floorplan, PDF ----
  async function runAnalyzeRoom() {
    const cfg = collectRoomConfig();
    const styleName = state.activeVariantStyle || Array.from(state.selectedStyles)[0] || "Скандинавский (Scandi)";
    const indices = state.sourceMedia.length ? Array.from(state.selectedViewIndices) : null;
    setBusy(true, "AI-анализ помещения и подбор материалов...");
    try {
      const data = await apiFetch(`/api/sessions/${state.sessionId}/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          room_type: cfg.room_type,
          width_m: cfg.width_m,
          length_m: cfg.length_m,
          style: styleName,
          budget_tier: cfg.budget_tier,
          light_type: cfg.light_type,
          wishes: $("wishes-input").value.trim(),
          selected_view_indices: indices,
        }),
        signal: beginJobSignal(),
      });
      state.plan = data.plan;
      state.cvSummary = data.cv_summary;
      renderReportsSection();
      showToast("Анализ помещения завершён!", "ok");
    } catch (err) {
      if (!isCancelledError(err)) showToast(`Ошибка анализа: ${err.message}`, "error");
    } finally {
      endJobSignal();
      setBusy(false);
    }
  }

  function _parseJsPriceNum(txt) {
    const clean = String(txt ?? "").replace(/\u00a0/g, " ").replace(/\s+/g, "");
    const m = clean.match(/\d+(?:[.,]\d{1,2})?/);
    if (!m) return null;
    const v = parseFloat(m[0].replace(",", "."));
    return Number.isFinite(v) ? v : null;
  }

  function _formatJsRub(val) {
    const n = Math.round(Number(val || 0));
    return `${n.toLocaleString("ru-RU")} ₽`;
  }

  function _normalizeJsUrl(raw) {
    const val = String(raw || "").trim();
    if (!val) return "";
    const low = val.toLowerCase();
    if (low.startsWith("javascript:") || low.startsWith("data:") || low.startsWith("vbscript:") || low.startsWith("file:")) return "";
    if (low.startsWith("http://") || low.startsWith("https://")) return val;
    if (val.includes("://")) return "";
    if (/^[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}(\/.*)?$/.test(val)) return `https://${val}`;
    return "";
  }

  function _getEditableEstimateRows() {
    if (state.customEstimateActive && Array.isArray(state.customEstimateRows)) {
      return state.customEstimateRows;
    }
    const activeVar = state.activeVariantStyle
      ? (state.variants[state.activeVariantStyle] || state.layoutVariants[state.activeVariantStyle])
      : null;
    const src = (Array.isArray(state.liveEstimateRows) && state.liveEstimateRows.length)
      ? state.liveEstimateRows
      : (activeVar?.inspection_summary?.estimate_rows || []);
    return src
      .filter((r) => !r.is_total)
      .map((r, i) => ({
        id: r.id || `auto_${i}`,
        item: r.item || r.name || "Позиция",
        size: r.size || r.qty || "—",
        price_text: r.price_text || r.price || r.cost_str || "",
        price_num: r.price_num != null ? r.price_num : _parseJsPriceNum(r.price || r.cost_str),
        url: r.url || "",
        url_label: r.url_label || "",
        note: r.note || "",
        source_tag: r.source_tag || "Расчёт",
        included: r.included !== false,
      }));
  }

  function _collectEstimatePayloadRows(rows) {
    return (rows || [])
      .filter((r) => String(r.item || "").trim().length > 0)
      .map((r, i) => {
        const pt = String(r.price_text ?? "").trim();
        const pn = _parseJsPriceNum(pt);
        return {
          id: String(r.id || `est_${i}`),
          item: String(r.item || "").trim(),
          size: String(r.size || "—").trim() || "—",
          price_num: pn,
          price_text: pt,
          url: String(r.url || "").trim(),
          url_label: String(r.url_label || "").trim(),
          note: String(r.note || "").trim(),
          source_tag: String(r.source_tag || "Вручную").trim() || "Вручную",
          included: r.included !== false,
        };
      });
  }

  function updateLiveEstimateTotalPill(rows) {
    const pill = $("estimate-total-pill");
    if (!pill) return;
    const list = rows || _getEditableEstimateRows();
    let total = 0;
    let inc = 0;
    for (const r of list) {
      if (r.included === false) continue;
      inc += 1;
      const pn = r.price_num != null ? Number(r.price_num) : _parseJsPriceNum(r.price_text);
      if (pn != null && Number.isFinite(pn)) total += pn;
    }
    const modeTag = state.customEstimateActive ? "ред." : "авто";
    pill.textContent = `Итого: ${_formatJsRub(total)} (${inc} поз. • ${modeTag})`;
  }

  let _estSaveTimer = null;
  function scheduleEstimateAutosave() {
    if (_estSaveTimer) clearTimeout(_estSaveTimer);
    _estSaveTimer = setTimeout(() => {
      saveCustomEstimateRows(true, false);
    }, 650);
  }

  async function saveCustomEstimateRows(silent = true, resetToAuto = false) {
    if (!state.sessionId) return false;
    try {
      const payload = resetToAuto
        ? { rows: [], reset_to_auto: true }
        : { rows: _collectEstimatePayloadRows(state.customEstimateRows || _getEditableEstimateRows()), reset_to_auto: false };
      const resp = await apiFetch(`/api/sessions/${state.sessionId}/estimate`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      state.customEstimateActive = Boolean(resp.custom_estimate_active);
      state.customEstimateRows = resp.custom_estimate_active ? (resp.custom_estimate_rows || []) : null;
      state.liveEstimateRows = resp.live_estimate_rows || state.liveEstimateRows;
      markDirty();
      updateLiveEstimateTotalPill();
      if (resetToAuto) renderEstimateEditor();
      if (!silent) showToast(resetToAuto ? "Смета сброшена по живой техсцене" : "Смета и ссылки сохранены", "ok");
      return true;
    } catch (err) {
      if (!silent) showToast(`Ошибка сохранения сметы: ${err.message}`, "error");
      return false;
    }
  }

  function renderEstimateEditor() {
    const estBox = $("estimate-result-box");
    if (!estBox) return;
    const rows = _getEditableEstimateRows();
    updateLiveEstimateTotalPill(rows);

    if (!rows.length) {
      estBox.innerHTML = `<div style="font-size:12px; color:var(--text-muted); padding:8px 0;">Позиции сметы появятся после генерации или добавления вручную кнопкой «＋ Добавить позицию».</div>`;
      return;
    }

    const wrap = document.createElement("div");
    wrap.className = "est-editor-wrap";
    const tbl = document.createElement("table");
    tbl.className = "est-editor-table";
    tbl.innerHTML = `
      <thead>
        <tr>
          <th style="width:28px;" title="Включить в смету и PDF">Вкл</th>
          <th>Позиция и комментарий / артикул</th>
          <th style="width:105px;">Габариты / объём</th>
          <th style="width:108px;">Цена</th>
          <th style="width:170px;">Ссылка на товар</th>
          <th style="width:30px;"></th>
        </tr>
      </thead>
      <tbody></tbody>
    `;
    const tbody = tbl.querySelector("tbody");

    const ensureEditableCopy = () => {
      if (!state.customEstimateActive || !Array.isArray(state.customEstimateRows)) {
        state.customEstimateRows = JSON.parse(JSON.stringify(rows));
        state.customEstimateActive = true;
      }
      return state.customEstimateRows;
    };

    rows.forEach((r, idx) => {
      const tr = document.createElement("tr");
      if (r.included === false) tr.className = "is-excluded";
      const safeHref = _normalizeJsUrl(r.url);
      tr.innerHTML = `
        <td style="text-align:center; padding-top:8px;">
          <input type="checkbox" data-est-inc ${r.included !== false ? "checked" : ""} title="Включить в PDF и итоговую смету" />
        </td>
        <td>
          <input class="est-input" type="text" data-est-item value="${escapeHtml(r.item || "")}" placeholder="Название позиции..." maxlength="200" />
          <input class="est-input est-input-sub" type="text" data-est-note value="${escapeHtml(r.note || "")}" placeholder="Артикул, бренд или комментарий (для PDF)..." maxlength="300" />
        </td>
        <td>
          <input class="est-input" type="text" data-est-size value="${escapeHtml(r.size || "—")}" placeholder="160×200 см" maxlength="120" />
        </td>
        <td>
          <input class="est-input" type="text" data-est-price value="${escapeHtml(r.price_text || "")}" placeholder="45 000 ₽ / текст" maxlength="80" />
        </td>
        <td>
          <div class="est-link-cell">
            <input class="est-input" type="url" data-est-url value="${escapeHtml(r.url || "")}" placeholder="https://ozon.ru/..." maxlength="500" />
            <a class="est-link-btn${safeHref ? "" : " disabled"}" data-est-link href="${escapeHtml(safeHref || "#")}" target="_blank" rel="noopener noreferrer" title="Открыть ссылку">↗</a>
          </div>
        </td>
        <td style="padding-top:6px;">
          <button class="btn btn-danger btn-sm" data-est-del type="button" style="padding:2px 6px; font-size:11px;" title="Удалить строку" aria-label="Удалить строку">${iconBtn("trash", "×")}</button>
        </td>
      `;

      const commitField = (updater) => {
        const list = ensureEditableCopy();
        if (list[idx]) updater(list[idx]);
        updateLiveEstimateTotalPill(list);
        scheduleEstimateAutosave();
      };

      tr.querySelector("[data-est-inc]").addEventListener("change", (e) => {
        tr.classList.toggle("is-excluded", !e.target.checked);
        commitField((row) => { row.included = Boolean(e.target.checked); });
      });
      tr.querySelector("[data-est-item]").addEventListener("input", (e) => {
        commitField((row) => { row.item = e.target.value; });
      });
      tr.querySelector("[data-est-note]").addEventListener("input", (e) => {
        commitField((row) => { row.note = e.target.value; });
      });
      tr.querySelector("[data-est-size]").addEventListener("input", (e) => {
        commitField((row) => { row.size = e.target.value; });
      });
      tr.querySelector("[data-est-price]").addEventListener("input", (e) => {
        const v = e.target.value;
        commitField((row) => {
          row.price_text = v;
          row.price_num = _parseJsPriceNum(v);
        });
      });
      const linkBtn = tr.querySelector("[data-est-link]");
      tr.querySelector("[data-est-url]").addEventListener("input", (e) => {
        const u = e.target.value;
        const norm = _normalizeJsUrl(u);
        if (linkBtn) {
          linkBtn.href = norm || "#";
          linkBtn.classList.toggle("disabled", !norm);
        }
        commitField((row) => { row.url = u; });
      });
      tr.querySelector("[data-est-del]").addEventListener("click", () => {
        const list = ensureEditableCopy();
        list.splice(idx, 1);
        renderEstimateEditor();
        scheduleEstimateAutosave();
      });

      tbody.appendChild(tr);
    });

    wrap.appendChild(tbl);
    estBox.innerHTML = "";
    estBox.appendChild(wrap);
  }

  function fillPdfTextOverridesFromPlan(force = false) {
    const p = state.plan || {};
    if ($("pdf-edit-diagnosis") && (force || !$("pdf-edit-diagnosis").value.trim())) {
      if (force) $("pdf-edit-diagnosis").value = p.photo_diagnosis || "";
      else if (p.photo_diagnosis) $("pdf-edit-diagnosis").placeholder = p.photo_diagnosis.slice(0, 140);
    }
    if ($("pdf-edit-materials") && (force || !$("pdf-edit-materials").value.trim())) {
      if (force) $("pdf-edit-materials").value = p.materials || "";
      else if (p.materials) $("pdf-edit-materials").placeholder = p.materials.slice(0, 140);
    }
    if ($("pdf-edit-zoning") && Array.isArray(p.zoning_plan)) {
      if (force) $("pdf-edit-zoning").value = p.zoning_plan.join("\n");
    }
    if ($("pdf-edit-lighting") && Array.isArray(p.lighting)) {
      if (force) $("pdf-edit-lighting").value = p.lighting.join("\n");
    }
  }

  function renderReportsSection() {
    const analyzeBox = $("analyze-result-box");

    if (state.plan) {
      const rawColors = Array.isArray(state.plan.colors) ? state.plan.colors : [];
      const normColors = (() => {
        if (!rawColors.length) return [];
        const parsed = rawColors.map((c) => {
          let pct = c.share_pct != null ? Number(c.share_pct) : NaN;
          if (!Number.isFinite(pct)) {
            const m = String(c.role || "").match(/(\d+(?:[.,]\d+)?)\s*%/);
            pct = m ? parseFloat(m[1].replace(",", ".")) : NaN;
          }
          return { ...c, _pct: Number.isFinite(pct) && pct > 0 ? pct : null };
        });
        const known = parsed.reduce((s, x) => s + (x._pct || 0), 0);
        const missing = parsed.filter((x) => x._pct == null).length;
        if (missing) {
          const fill = known >= 98 ? 5 : Math.max(5, (100 - known) / missing);
          parsed.forEach((x) => { if (x._pct == null) x._pct = fill; });
        }
        const sum = parsed.reduce((s, x) => s + x._pct, 0) || 1;
        const ints = parsed.map((x) => Math.max(1, Math.round((x._pct / sum) * 100)));
        const diff = 100 - ints.reduce((a, b) => a + b, 0);
        if (diff !== 0) {
          const maxI = ints.reduce((bi, v, i, arr) => (v > arr[bi] ? i : bi), 0);
          ints[maxI] = Math.max(1, ints[maxI] + diff);
        }
        return parsed.map((c, i) => ({ ...c, share_pct: ints[i] }));
      })();
      const isDark = (hx) => {
        const s = String(hx || "").replace("#", "");
        if (s.length !== 6) return false;
        const r = parseInt(s.slice(0, 2), 16), g = parseInt(s.slice(2, 4), 16), b = parseInt(s.slice(4, 6), 16);
        return (0.299 * r + 0.587 * g + 0.114 * b) < 132;
      };
      const barHtml = normColors.length
        ? `<div class="palette-share-bar">${normColors.map((c) => `<div class="palette-share-seg" style="width:${c.share_pct}%;background:${escapeHtml(c.hex)};color:${isDark(c.hex) ? "#FFFFFF" : "#27312D"};" title="${escapeHtml(c.name)} — ${c.share_pct}%">${c.share_pct >= 8 ? `${c.share_pct}%` : ""}</div>`).join("")}</div>`
        : "";
      const colorsHtml = normColors
        .map(
          (c) =>
            `<span class="palette-swatch-chip" title="${escapeHtml(c.role || "")}"><span class="palette-swatch-dot" style="background:${escapeHtml(c.hex)}"></span><b>${escapeHtml(c.name)}</b> <span style="color:var(--text-muted);">${c.share_pct}%</span></span>`
        )
        .join("");
      analyzeBox.innerHTML = `
        <div style="color:var(--text); margin-bottom:6px;"><b>Источник:</b> ${escapeHtml(state.plan.source || "AI")}</div>
        <div style="margin-bottom:6px;">${escapeHtml(state.plan.summary || "")}</div>
        ${barHtml}
        <div class="palette-swatch-row" style="margin-bottom:8px;">${colorsHtml}</div>
      `;
    } else {
      analyzeBox.innerHTML = `<div style="color:var(--text-muted);">Нажмите «AI-анализ помещения», чтобы получить рекомендации, или сгенерируйте дизайн.</div>`;
    }

    fillPdfTextOverridesFromPlan(false);
    renderEstimateEditor();
    refreshFloorplanImage();
    renderPdfShotsPicker();
    updateCatalogCounts();
  }

  // ---- Layout Catalog, Collages, Disk Projects & Custom PDF ----
  function renderLayoutCatalog(styleOverride = null) {
    const grid = $("layout-catalog-grid");
    const colSection = $("layout-collages-section");
    const colStrip = $("layout-collages-strip");
    if (!grid) return;
    const { style: st, shots } = getActiveCatalogStyleAndShots(styleOverride);
    updateCatalogCounts();
    grid.innerHTML = "";
    if (!shots.length) {
      grid.innerHTML = `<div style="font-size:12.5px; color:var(--text-muted); grid-column:1/-1;">Пока нет сохранённых ракурсов по 3D-расстановке. Отрендерите первый кадр во вкладке «3D-студия».</div>`;
    } else {
      shots.forEach((sh, idx) => {
        const card = document.createElement("div");
        card.className = `catalog-card ui-reveal${sh.is_reference ? " is-ref" : ""}`;
        card.style.setProperty("--stagger-i", String(Math.min(idx, 10)));
        const engTag = sh.engine === "sdxl" ? "SDXL" : (sh.engine === "sdxl_turbo" ? "Turbo" : (sh.engine === "sd15" ? "SD1.5" : ""));
        const dlName = `${(sh.label || "shot").replace(/[^a-zA-Zа-яА-ЯёЁ0-9_-]+/g, "_")}_${idx + 1}.png`;
        const incPdf = sh.include_in_pdf !== false;
        card.innerHTML = `
          <div class="catalog-card-img-wrap">
            <img src="${escapeHtml(apiUrl(sh.image_url))}" alt="${escapeHtml(sh.label || "Ракурс")}" />
            ${sh.preview_url ? '<button class="ba-float-pill" data-ba-btn type="button" title="Сравнить 3D-техсцену ДО и AI-рендер ПОСЛЕ">ДО / ПОСЛЕ</button>' : ""}
            <div class="catalog-card-badges">
              ${sh.is_reference ? '<span class="pill warn" style="font-size:10.5px; padding:2px 6px;">Эталон</span>' : ""}
              ${sh.is_hires ? '<span class="pill ok" style="font-size:10.5px; padding:2px 6px;">Hires</span>' : ""}
              ${engTag ? `<span class="pill" style="font-size:10.5px; padding:2px 6px;">${escapeHtml(engTag)}</span>` : ""}
            </div>
          </div>
          <div class="catalog-card-body">
            <input type="text" data-cat-label value="${escapeHtml(sh.label || `Ракурс ${idx + 1}`)}" placeholder="Название ракурса" maxlength="120" />
            <input type="text" data-cat-note value="${escapeHtml(sh.note || "")}" placeholder="Подпись для PDF (необязательно)" maxlength="400" />
            <div class="inline-row" style="justify-content:space-between; flex-wrap:wrap; gap:5px;">
              <label class="inline-row" style="font-size:11.5px; cursor:pointer; gap:5px;">
                <input type="checkbox" data-cat-pdf ${incPdf ? "checked" : ""} />
                <span>В PDF</span>
              </label>
              <span style="font-size:10.5px; color:var(--text-muted);">${escapeHtml(sh.ts || "")}</span>
            </div>
            <div class="inline-row" style="flex-wrap:wrap; gap:4px;">
              ${idx > 0 ? '<button class="btn btn-sm" data-cat-move="-1" type="button" title="Сдвинуть левее">◀</button>' : ""}
              ${idx < shots.length - 1 ? '<button class="btn btn-sm" data-cat-move="1" type="button" title="Сдвинуть правее">▶</button>' : ""}
              ${!sh.is_reference ? `<button class="btn btn-sm" data-cat-ref type="button" title="Назначить эталоном стиля" aria-label="Эталон">${iconBtn("star", "★")}</button>` : ""}
              <button class="btn btn-sm" data-cat-hires type="button" title="Улучшить детализацию Hires 1.5×" aria-label="Hires">${iconBtn("sparkles", "HD")}</button>
              ${sh.camera_pose ? `<button class="btn btn-sm" data-cat-cam type="button" title="Вернуть 3D-камеру к этому ракурсу" aria-label="К камере">${iconBtn("compass", "◎")}</button>` : ""}
              <button class="btn btn-sm" data-cat-dl type="button" title="Скачать PNG" aria-label="Скачать">${iconBtn("download", "↓")}</button>
              <button class="btn btn-danger btn-sm" data-cat-del type="button" title="Удалить из каталога" aria-label="Удалить">${iconBtn("trash", "×")}</button>
            </div>
          </div>
        `;
        card.querySelector("img").addEventListener("click", () =>
          openLightbox(sh.image_url, sh.preview_url || "", `${sh.label || "Ракурс"} • ${sh.style || st}`, dlName)
        );
        const catWrap = card.querySelector(".catalog-card-img-wrap");
        const catBaBtn = card.querySelector("[data-ba-btn]");
        if (catBaBtn && sh.preview_url && catWrap) {
          catBaBtn.addEventListener("click", (ev) => {
            ev.stopPropagation();
            toggleInlineBeforeAfter(catWrap, sh.preview_url, [catBaBtn]);
          });
        }
        const saveMeta = async (patch) => {
          if (!state.sessionId) return;
          try {
            const resp = await apiFetch(`/api/sessions/${state.sessionId}/layout-gallery/${encodeURIComponent(sh.id)}`, {
              method: "PATCH",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ style: st || undefined, ...patch }),
            });
            state.layoutGallery = resp.layout_gallery || state.layoutGallery;
            markDirty();
            updateCatalogCounts();
            renderPdfShotsPicker();
          } catch (err) {
            showToast(`Ошибка сохранения: ${err.message}`, "error");
          }
        };
        card.querySelector("[data-cat-label]").addEventListener("change", (e) => saveMeta({ label: e.target.value }));
        card.querySelector("[data-cat-note]").addEventListener("change", (e) => saveMeta({ note: e.target.value }));
        card.querySelector("[data-cat-pdf]").addEventListener("change", (e) => saveMeta({ include_in_pdf: e.target.checked }));
        card.querySelectorAll("[data-cat-move]").forEach((mbtn) => {
          mbtn.addEventListener("click", async () => {
            const delta = parseInt(mbtn.dataset.catMove, 10);
            const targetIdx = idx + delta;
            if (targetIdx < 0 || targetIdx >= shots.length) return;
            const ids = shots.map((x) => x.id);
            const tmp = ids[idx];
            ids[idx] = ids[targetIdx];
            ids[targetIdx] = tmp;
            try {
              const resp = await apiFetch(`/api/sessions/${state.sessionId}/layout-gallery/reorder`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ style: st || undefined, shot_ids: ids }),
              });
              state.layoutGallery = resp.layout_gallery || state.layoutGallery;
              markDirty();
              renderLayoutCatalog(st);
              renderLayoutGallery(st);
              renderPdfShotsPicker();
            } catch (err) {
              showToast(`Ошибка сортировки: ${err.message}`, "error");
            }
          });
        });
        card.querySelector("[data-cat-ref]")?.addEventListener("click", async () => {
          try {
            const qs = st ? `?style=${encodeURIComponent(st)}` : "";
            const resp = await apiFetch(`/api/sessions/${state.sessionId}/layout-gallery/${encodeURIComponent(sh.id)}/set-reference${qs}`, { method: "POST" });
            state.layoutGallery = resp.layout_gallery || state.layoutGallery;
            markDirty();
            renderLayoutCatalog(st);
            renderLayoutGallery(st);
            renderPdfShotsPicker();
            showToast(`«${sh.label || "Ракурс"}» назначен эталоном стиля`, "ok");
          } catch (err) {
            showToast(`Ошибка: ${err.message}`, "error");
          }
        });
        card.querySelector("[data-cat-hires]")?.addEventListener("click", async () => {
          if (state.isBusy) return;
          const cfg = collectRoomConfig();
          const upEng = cfg.engine === "sdxl" ? "sdxl" : (cfg.engine === "sd15" ? "sd15" : "sdxl_turbo");
          setBusy(true, `Улучшение «${sh.label || "кадра"}» (Hires 1.5×)...`, { scope: "workspace", sub: "Тайловый ControlNet-апскейл" });
          try {
            const resp = await apiFetch(`/api/sessions/${state.sessionId}/layout-gallery/${encodeURIComponent(sh.id)}/upscale`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ style: st || undefined, engine: upEng, sdxl_model: cfg.sdxl_model, scale: 1.5 }),
              signal: beginJobSignal(),
            });
            state.layoutGallery = resp.layout_gallery || state.layoutGallery;
            markDirty();
            renderLayoutCatalog(st);
            renderLayoutGallery(st);
            showToast(`Hires 1.5× готов (${resp.size?.[0]}×${resp.size?.[1]})`, "ok");
          } catch (err) {
            if (!isCancelledError(err)) showToast(`Ошибка Hires: ${err.message}`, "error");
          } finally {
            endJobSignal();
            setBusy(false);
          }
        });
        card.querySelector("[data-cat-cam]")?.addEventListener("click", () => {
          switchTab("scene3d");
          setTimeout(() => window.ProjectDesign3D?.applyCameraPose?.(sh.camera_pose), 120);
        });
        card.querySelector("[data-cat-dl]")?.addEventListener("click", () => {
          promptSaveDestination({
            kind: "image",
            label: `${sh.label || "Ракурс"} (.png)`,
            filename: dlName,
            diskPayload: { kind: "image", media_url: sh.image_url },
            browserDownloadFn: () => downloadFileClean(sh.image_url, dlName),
          });
        });
        card.querySelector("[data-cat-del]")?.addEventListener("click", async () => {
          try {
            const qs = st ? `?style=${encodeURIComponent(st)}` : "";
            const resp = await apiFetch(`/api/sessions/${state.sessionId}/layout-gallery/${encodeURIComponent(sh.id)}${qs}`, { method: "DELETE" });
            state.layoutGallery = resp.layout_gallery || state.layoutGallery;
            markDirty();
            renderLayoutCatalog(st);
            renderLayoutGallery(st);
            renderPdfShotsPicker();
            showToast("Ракурс удалён из каталога", "ok");
          } catch (err) {
            showToast(`Ошибка удаления: ${err.message}`, "error");
          }
        });
        card.addEventListener("contextmenu", (ev) => {
          if (!window.UIKit?.showContextMenu) return;
          if (ev.target.closest("input, textarea")) return;
          ev.preventDefault();
          const pdfCb = card.querySelector("[data-cat-pdf]");
          const items = [];
          if (!sh.is_reference) {
            items.push({ label: "Сделать эталоном", icon: "star", action: () => card.querySelector("[data-cat-ref]")?.click() });
          }
          items.push({ label: "Апскейл Hires 1.5×", icon: "sparkles", action: () => card.querySelector("[data-cat-hires]")?.click() });
          items.push({
            label: incPdf ? "Убрать из PDF" : "Включить в PDF",
            icon: "file-text",
            action: () => { if (pdfCb) { pdfCb.checked = !pdfCb.checked; pdfCb.dispatchEvent(new Event("change")); } },
          });
          if (sh.camera_pose) {
            items.push({ label: "К камере", icon: "compass", action: () => card.querySelector("[data-cat-cam]")?.click() });
          }
          items.push({ label: "Скачать PNG", icon: "download", action: () => card.querySelector("[data-cat-dl]")?.click() });
          items.push({ separator: true });
          items.push({ label: "Удалить кадр", icon: "trash", danger: true, action: () => card.querySelector("[data-cat-del]")?.click() });
          window.UIKit.showContextMenu(ev.clientX, ev.clientY, items);
        });
        grid.appendChild(card);
      });
    }

    if (colSection && colStrip) {
      const cols = state.layoutCollages || [];
      colSection.classList.toggle("hidden", !cols.length);
      colStrip.innerHTML = "";
      for (const col of cols) {
        const tile = document.createElement("div");
        tile.className = "catalog-card";
        const cdl = `${(col.label || "collage").replace(/[^a-zA-Zа-яА-ЯёЁ0-9_-]+/g, "_")}.png`;
        tile.innerHTML = `
          <div class="catalog-card-img-wrap" style="height:150px;">
            <img src="${escapeHtml(apiUrl(col.image_url))}" alt="${escapeHtml(col.label || "Коллаж")}" />
          </div>
          <div class="catalog-card-body">
            <div style="font-size:12px; font-weight:700;">${escapeHtml(col.label || "Коллаж")}</div>
            <div class="inline-row" style="justify-content:space-between; font-size:10.8px; color:var(--text-muted);">
              <span>${escapeHtml(col.template || "auto")} • ${col.size ? `${col.size[0]}×${col.size[1]}` : ""}</span>
              <div class="inline-row" style="gap:4px;">
                <button class="btn btn-sm" data-col-dl type="button" title="Скачать коллаж PNG" aria-label="Скачать коллаж">${iconBtn("download", "↓")}</button>
                <button class="btn btn-danger btn-sm" data-col-del type="button" title="Удалить коллаж" aria-label="Удалить коллаж">${iconBtn("trash", "×")}</button>
              </div>
            </div>
          </div>
        `;
        tile.querySelector("img").addEventListener("click", () => openLightbox(col.image_url, "", col.label || "Коллаж", cdl));
        tile.querySelector("[data-col-dl]").addEventListener("click", () => {
          promptSaveDestination({
            kind: "collage",
            label: `${col.label || "Коллаж"} (.png)`,
            filename: cdl,
            diskPayload: { kind: "collage", collage_id: col.id },
            browserDownloadFn: () => downloadFileClean(col.image_url, cdl),
          });
        });
        tile.querySelector("[data-col-del]").addEventListener("click", async () => {
          try {
            const resp = await apiFetch(`/api/sessions/${state.sessionId}/layout-gallery/collage/${encodeURIComponent(col.id)}`, { method: "DELETE" });
            state.layoutCollages = resp.layout_collages || [];
            markDirty();
            renderLayoutCatalog(st);
          } catch (err) {
            showToast(`Ошибка удаления коллажа: ${err.message}`, "error");
          }
        });
        colStrip.appendChild(tile);
      }
    }
  }

  function renderPdfShotsPicker() {
    const host = $("pdf-shots-picker");
    if (!host) return;
    const { style: st, shots } = getActiveCatalogStyleAndShots();
    updateCatalogCounts();
    if (!shots.length) {
      host.innerHTML = `<div style="font-size:12px; color:var(--text-muted); grid-column:1/-1;">Пока нет сохранённых ракурсов по 3D-расстановке. Отрендерите их во вкладке «3D-студия».</div>`;
      return;
    }
    if (!state.pdfCoverShotId || !shots.some((s) => s.id === state.pdfCoverShotId)) {
      const ref = shots.find((s) => s.is_reference) || shots[0];
      state.pdfCoverShotId = ref?.id || null;
    }
    host.innerHTML = "";
    for (const sh of shots) {
      const isSel = sh.include_in_pdf !== false;
      const isCover = sh.id === state.pdfCoverShotId;
      const tile = document.createElement("div");
      tile.className = `pdf-pick-tile${isSel ? " selected" : ""}${isCover ? " is-cover" : ""}`;
      tile.innerHTML = `
        <img src="${escapeHtml(apiUrl(sh.image_url))}" alt="${escapeHtml(sh.label || "Ракурс")}" />
        <div class="pdf-pick-foot">
          <b style="white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">${escapeHtml(sh.label || "Ракурс")}</b>
          <div class="inline-row" style="justify-content:space-between;">
            <label class="inline-row" style="gap:4px; cursor:pointer;">
              <input type="checkbox" data-pdf-chk ${isSel ? "checked" : ""} />
              <span>В PDF</span>
            </label>
            <button class="btn btn-sm" data-pdf-cover type="button" style="padding:1px 5px; font-size:10px;">${isCover ? "Обложка" : "Обложка"}</button>
          </div>
        </div>
      `;
      tile.querySelector("[data-pdf-chk]").addEventListener("change", async (e) => {
        try {
          const resp = await apiFetch(`/api/sessions/${state.sessionId}/layout-gallery/${encodeURIComponent(sh.id)}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ style: st || undefined, include_in_pdf: e.target.checked }),
          });
          state.layoutGallery = resp.layout_gallery || state.layoutGallery;
          markDirty();
          renderPdfShotsPicker();
          renderLayoutCatalog(st);
        } catch (err) {
          showToast(`Ошибка: ${err.message}`, "error");
        }
      });
      tile.querySelector("[data-pdf-cover]").addEventListener("click", () => {
        state.pdfCoverShotId = sh.id;
        renderPdfShotsPicker();
      });
      host.appendChild(tile);
    }
  }

  async function batchSetAllCatalogPdfFlag(flag) {
    const { style: st, shots } = getActiveCatalogStyleAndShots();
    if (!state.sessionId || !shots.length) return;
    for (const sh of shots) {
      if ((sh.include_in_pdf !== false) === flag) continue;
      const resp = await apiFetch(`/api/sessions/${state.sessionId}/layout-gallery/${encodeURIComponent(sh.id)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ style: st || undefined, include_in_pdf: flag }),
      });
      state.layoutGallery = resp.layout_gallery || state.layoutGallery;
    }
    markDirty();
    renderLayoutCatalog(st);
    renderPdfShotsPicker();
    showToast(flag ? "Все ракурсы отмечены для PDF" : "Отметка «В PDF» снята со всех ракурсов", "ok");
  }

  function openCollageModal() {
    const { shots } = getActiveCatalogStyleAndShots();
    if (!shots.length) {
      showToast("Сначала отрендерите хотя бы 1 ракурс по 3D-расстановке", "error");
      return;
    }
    state.collageSelectedShotIds = new Set(shots.filter((s) => s.include_in_pdf !== false).map((s) => s.id));
    if (!state.collageSelectedShotIds.size) {
      state.collageSelectedShotIds = new Set(shots.map((s) => s.id));
    }
    const selHost = $("collage-shots-selector");
    if (selHost) {
      selHost.innerHTML = "";
      for (const sh of shots) {
        const checked = state.collageSelectedShotIds.has(sh.id);
        const tile = document.createElement("label");
        tile.className = `pdf-pick-tile${checked ? " selected" : ""}`;
        tile.style.cursor = "pointer";
        tile.innerHTML = `
          <img src="${escapeHtml(apiUrl(sh.image_url))}" alt="${escapeHtml(sh.label || "Ракурс")}" />
          <div class="pdf-pick-foot">
            <span class="inline-row" style="gap:4px;">
              <input type="checkbox" ${checked ? "checked" : ""} />
              <span style="white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">${escapeHtml(sh.label || "Ракурс")}</span>
            </span>
          </div>
        `;
        tile.querySelector("input").addEventListener("change", (e) => {
          if (e.target.checked) state.collageSelectedShotIds.add(sh.id);
          else state.collageSelectedShotIds.delete(sh.id);
          tile.classList.toggle("selected", e.target.checked);
        });
        selHost.appendChild(tile);
      }
    }
    $("collage-modal")?.classList.remove("hidden");
  }

  async function buildCollageFromModal() {
    if (!state.sessionId) return;
    const { style: st } = getActiveCatalogStyleAndShots();
    const shotIds = Array.from(state.collageSelectedShotIds);
    if (!shotIds.length) {
      showToast("Отметьте хотя бы один ракурс для коллажа", "error");
      return;
    }
    try {
      const resp = await apiFetch(`/api/sessions/${state.sessionId}/layout-gallery/collage`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          style: st || undefined,
          shot_ids: shotIds,
          template: $("collage-template-select")?.value || "auto",
          theme: $("collage-theme-select")?.value || "light",
          title: $("collage-title-input")?.value.trim() || "",
          include_floorplan: Boolean($("collage-inc-floorplan")?.checked),
          include_palette: Boolean($("collage-inc-palette")?.checked),
          show_labels: Boolean($("collage-show-labels")?.checked),
        }),
      });
      state.layoutCollages = resp.layout_collages || state.layoutCollages;
      state.lastCollage = resp.collage;
      markDirty();
      if ($("collage-preview-box") && $("collage-preview-img") && resp.collage?.image_url) {
        $("collage-preview-box").classList.remove("hidden");
        $("collage-preview-img").src = apiUrl(resp.collage.image_url);
        if ($("collage-meta-badge")) {
          $("collage-meta-badge").textContent = `${resp.collage.size?.[0]}×${resp.collage.size?.[1]}`;
        }
      }
      renderLayoutCatalog(st);
      showToast("Коллаж собран и добавлен в каталог!", "ok");
    } catch (err) {
      showToast(`Ошибка сборки коллажа: ${err.message}`, "error");
    }
  }

  async function saveCurrentProjectToDisk(titleOverride = "") {
    if (!state.sessionId) return false;
    if (state.customEstimateActive && Array.isArray(state.customEstimateRows)) {
      await saveCustomEstimateRows(true, false);
    }
    const title = String(titleOverride || $("save-project-title-input")?.value || state.savedProjectTitle || "").trim();
    const pdfOpts = collectPdfOptionsPayload();
    try {
      const resp = await apiFetch(`/api/sessions/${state.sessionId}/save-project`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title, pdf_options: pdfOpts }),
      });
      state.pdfOptions = pdfOpts;
      state.savedProjectId = resp.project?.project_id || state.savedProjectId;
      state.savedProjectTitle = resp.project?.title || title;
      state.lastSavedAt = resp.project?.saved_at || "";
      clearDirty();
      if ($("saved-projects-list")) renderSavedProjectsList(resp.projects || []);
      showToast(`Проект «${state.savedProjectTitle}» сохранён на диск`, "ok");
      return true;
    } catch (err) {
      showToast(`Ошибка сохранения проекта: ${err.message}`, "error");
      return false;
    }
  }

  function renderSavedProjectsList(projects) {
    const list = $("saved-projects-list");
    if (!list) return;
    if (!projects.length) {
      list.innerHTML = `<div style="font-size:12.5px; color:var(--text-muted); padding:10px;">На диске пока нет сохранённых проектов.</div>`;
      return;
    }
    list.innerHTML = "";
    for (const p of projects) {
      const row = document.createElement("div");
      row.className = "saved-project-row";
      row.innerHTML = `
        <div class="saved-project-meta">
          <div class="saved-project-title">${escapeHtml(p.title)}</div>
          <div class="saved-project-sub">${escapeHtml(p.saved_at)} • ${escapeHtml(cleanDisplayText(p.room_type))} (${p.area} м²) • Ракурсов в каталоге: ${p.gallery_count || 0} • Коллажей: ${p.collages_count || 0}</div>
        </div>
        <div class="inline-row" style="gap:6px; flex-shrink:0;">
          <button class="btn btn-primary btn-sm" data-proj-open type="button">Открыть</button>
          <button class="btn btn-danger btn-sm" data-proj-del type="button" title="Удалить проект" aria-label="Удалить проект">${iconBtn("trash", "×")}</button>
        </div>
      `;
      row.querySelector("[data-proj-open]").addEventListener("click", async () => {
        try {
          const sess = await apiFetch(`/api/projects/${encodeURIComponent(p.project_id)}/load`, { method: "POST" });
          applySessionState(sess, true);
          clearDirty();
          $("projects-modal")?.classList.add("hidden");
          showToast(`Проект «${p.title}» загружен`, "ok");
        } catch (err) {
          showToast(`Ошибка загрузки: ${err.message}`, "error");
        }
      });
      row.querySelector("[data-proj-del]").addEventListener("click", async () => {
        if (!window.confirm(`Удалить проект «${p.title}» с диска?`)) return;
        try {
          const resp = await apiFetch(`/api/projects/${encodeURIComponent(p.project_id)}`, { method: "DELETE" });
          renderSavedProjectsList(resp.projects || []);
          showToast("Проект удалён", "ok");
        } catch (err) {
          showToast(`Ошибка удаления: ${err.message}`, "error");
        }
      });
      list.appendChild(row);
    }
  }

  async function openProjectsModal() {
    if ($("save-project-title-input")) {
      $("save-project-title-input").value = state.savedProjectTitle || "";
    }
    $("projects-modal")?.classList.remove("hidden");
    try {
      const resp = await apiFetch("/api/projects");
      renderSavedProjectsList(resp.projects || []);
    } catch (err) {
      showToast(`Ошибка чтения списка проектов: ${err.message}`, "error");
    }
  }

  async function exportCustomPdf() {
    if (!state.sessionId) return;
    if (state.customEstimateActive && Array.isArray(state.customEstimateRows)) {
      await saveCustomEstimateRows(true, false);
    }
    const { style: st, shots, catalogId } = getActiveCatalogStyleAndShots();
    if (!state.activeVariantStyle && !state.hasPhoto3D && !state.hasLayout3D && !shots.length && !state.customEstimateActive) {
      showToast("Сначала сгенерируйте хотя бы один вариант, ракурс или заполните смету", "error");
      return;
    }
    const selectedIds = shots.filter((s) => s.include_in_pdf !== false).map((s) => s.id);
    const pdfOpts = collectPdfOptionsPayload();
    const payload = {
      ...pdfOpts,
      style: st || state.activeVariantStyle || undefined,
      catalog_id: catalogId || undefined,
      project_title: pdfOpts.project_title || state.savedProjectTitle || "",
      custom_estimate_rows: state.customEstimateActive && Array.isArray(state.customEstimateRows)
        ? _collectEstimatePayloadRows(state.customEstimateRows)
        : null,
      selected_gallery_shot_ids: shots.length ? selectedIds : null,
      collage_id: state.lastCollage?.id || undefined,
    };
    const fname = `design_project_${state.sessionId}.pdf`;
    promptSaveDestination({
      kind: "pdf",
      label: "PDF-альбом дизайн-проекта",
      filename: fname,
      diskPayload: { kind: "pdf", pdf_options: payload },
      browserDownloadFn: async () => {
        try {
          const resp = await fetch(apiUrl(`/api/sessions/${state.sessionId}/pdf`), {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          if (!resp.ok) {
            const errData = await resp.json().catch(() => ({}));
            throw new Error(errData.detail || `HTTP ${resp.status}`);
          }
          const blob = await resp.blob();
          const url = URL.createObjectURL(blob);
          const a = document.createElement("a");
          a.href = url;
          a.download = fname;
          document.body.appendChild(a);
          a.click();
          a.remove();
          setTimeout(() => URL.revokeObjectURL(url), 4000);
          showToast("PDF-альбом готов и скачан!", "ok");
        } catch (err) {
          showToast(`Ошибка сборки PDF: ${err.message}`, "error");
        }
      },
    });
  }

  function refreshFloorplanImage() {
    if (!state.sessionId) return;
    const img = $("floorplan-img");
    const empty = $("floorplan-empty");
    if (!state.activeVariantStyle && !state.plan) {
      img.classList.add("hidden");
      empty.classList.remove("hidden");
      return;
    }
    img.src = apiUrl(`/api/sessions/${state.sessionId}/floorplan?v=${state.regenVersion}&t=${Date.now()}`);
    img.classList.remove("hidden");
    empty.classList.add("hidden");
  }

  // ---- Guide Modal ----
  async function openGuideModal() {
    try {
      const data = await apiFetch("/api/guide");
      $("guide-svg-host").innerHTML = data.svg || "";
      const vt = data.video_tips || {};
      const pt = data.photo_tips || {};
      $("guide-tips-host").innerHTML = `
        <div class="hint-banner" style="margin-bottom:8px;">
          <b>Съёмка видео-обзора:</b><br/>
          • Длительность: ${escapeHtml(vt.duration)}<br/>
          • Траектория: ${escapeHtml(vt.trajectory)}<br/>
          • Объектив: ${escapeHtml(vt.lens)}<br/>
          • Свет и фокус: ${escapeHtml(vt.lighting)}<br/>
          • Дистанция: ${escapeHtml(vt.distance)}
        </div>
        <div class="hint-banner" style="margin-bottom:0;">
          <b>Серия фотографий:</b><br/>
          • Рекомендуется: ${escapeHtml(pt.recommended_count)}<br/>
          • Нахлёст краёв: ${escapeHtml(pt.overlap)}<br/>
          • ${escapeHtml(pt.single_photo_note)}
        </div>
      `;
      $("guide-modal").classList.remove("hidden");
    } catch (err) {
      showToast(`Не удалось загрузить памятку: ${err.message}`, "error");
    }
  }

  // ---- Guided Camera 360° (Android & WebRTC Camera Assistant) ----
  const guidedCam = {
    stream: null,
    mode: "photos",       // photos | video
    orient: "portrait",   // portrait (8 shots, ~45°) | landscape (6 shots, ~60°)
    shots: [],            // [{ blob, url, ghostUrl, yaw }]
    recordedVideo: null,  // File/Blob
    recorder: null,
    recChunks: [],
    isRecording: false,
    recStartedAt: 0,
    baseAlpha: null,
    lastAlpha: null,
    yawDeg: 0,
    opticalYawDeg: 0,
    hasGyro: false,
    rollDeg: 0,
    qualityTimer: null,
    prevSmallGray: null,
    lastMotionScore: 0,
    lastLuma: 120,
    gyroHandler: null,
  };

  function guidedTargetCount() {
    return guidedCam.orient === "portrait" ? 8 : 6;
  }

  function guidedStepDeg() {
    return 360 / guidedTargetCount();
  }

  function renderGuidedCamHUD() {
    const isPhoto = guidedCam.mode === "photos";
    $("cam-mode-photos")?.classList.toggle("active", isPhoto);
    $("cam-mode-video")?.classList.toggle("active", !isPhoto);
    $("cam-orient-portrait")?.classList.toggle("active", guidedCam.orient === "portrait");
    $("cam-orient-landscape")?.classList.toggle("active", guidedCam.orient === "landscape");

    const targetCnt = guidedTargetCount();
    const step = guidedStepDeg();
    const sectorsRow = $("cam-sectors-row");
    if (sectorsRow) {
      if (isPhoto) {
        sectorsRow.innerHTML = Array.from({ length: targetCnt }, (_, i) => {
          const isDone = i < guidedCam.shots.length;
          const isNext = i === guidedCam.shots.length;
          return `<span class="cam-sector-dot ${isDone ? "done" : ""} ${isNext ? "target" : ""}" title="Сектор ${i + 1} (${Math.round(i * step)}°)"></span>`;
        }).join("");
      } else {
        const pct = Math.min(100, Math.round((Math.abs(guidedCam.yawDeg) / 360) * 100));
        sectorsRow.innerHTML = `<span style="font-size:11.5px; color:#e2e8f0; padding:0 6px;">Обзор 360°: <b>${pct}%</b> • ${(guidedCam.isRecording ? Math.floor((Date.now() - guidedCam.recStartedAt) / 1000) : 0)}с / ~22с</span>`;
      }
    }

    const yaw = Math.round(guidedCam.yawDeg);
    const yawPill = $("cam-yaw-pill");
    if (yawPill) {
      if (isPhoto) {
        const nextIdx = Math.min(targetCnt, guidedCam.shots.length + 1);
        const targetDeg = Math.round(guidedCam.shots.length * step);
        yawPill.textContent = `Поворот: ${yaw}° (цель ${targetDeg}°) • ${guidedCam.shots.length}/${targetCnt}`;
      } else {
        yawPill.textContent = guidedCam.isRecording ? `Запись: ${yaw}° / 360°` : "Видео 360° • Готов к старту";
      }
    }

    const ghostEl = $("guided-cam-ghost");
    if (ghostEl) {
      const lastShot = isPhoto && guidedCam.shots.length ? guidedCam.shots[guidedCam.shots.length - 1] : null;
      if (lastShot && lastShot.ghostUrl) {
        ghostEl.src = lastShot.ghostUrl;
        ghostEl.classList.remove("hidden");
      } else {
        ghostEl.classList.add("hidden");
      }
    }

    const strip = $("cam-shots-strip");
    if (strip) {
      if (isPhoto && guidedCam.shots.length) {
        strip.innerHTML = guidedCam.shots
          .map((s, idx) => `<img src="${s.url}" alt="Кадр ${idx + 1}" title="Кадр ${idx + 1} (${Math.round(s.yaw)}°)" />`)
          .join("");
      } else if (!isPhoto && guidedCam.recordedVideo) {
        strip.innerHTML = `<span class="pill ok">Видео записано (${(guidedCam.recordedVideo.size / 1024 / 1024).toFixed(1)} МБ) — нажмите «Загрузить»</span>`;
      } else {
        strip.innerHTML = isPhoto
          ? `<span style="font-size:11.5px; color:var(--text-muted);">Совмещайте левый полупрозрачный край с прошлым снимком (~25% нахлёст), шаг ~${Math.round(step)}°</span>`
          : `<span style="font-size:11.5px; color:var(--text-muted);">Держите ${guidedCam.orient === "portrait" ? "вертикально" : "горизонтально"} и плавно сделайте полный круг за 20–25 сек</span>`;
      }
    }

    const undoBtn = $("btn-cam-undo-shot");
    const commitBtn = $("btn-cam-commit");
    const shutterBtn = $("btn-cam-shutter");
    if (undoBtn) undoBtn.disabled = !isPhoto || guidedCam.shots.length === 0 || guidedCam.isRecording;
    if (shutterBtn) shutterBtn.classList.toggle("recording", guidedCam.isRecording);
    if (commitBtn) {
      const readyCount = isPhoto ? guidedCam.shots.length : (guidedCam.recordedVideo ? 1 : 0);
      commitBtn.disabled = readyCount === 0 || guidedCam.isRecording;
      commitBtn.textContent = isPhoto ? `Загрузить (${readyCount})` : (readyCount ? "Извлечь кадры" : "Нет записи");
    }

    const hintPill = $("cam-hint-pill");
    if (hintPill) {
      if (isPhoto) {
        if (guidedCam.shots.length === 0) {
          hintPill.textContent = "Встаньте в центр комнаты и снимите 1-й кадр";
        } else if (guidedCam.shots.length >= targetCnt) {
          hintPill.textContent = "Круг снят! Нажмите «Загрузить» или добавьте ещё углы";
          hintPill.className = "cam-hud-pill ok";
        } else {
          const diff = guidedCam.shots.length * step - guidedCam.yawDeg;
          hintPill.textContent = diff > 10 ? `Поверните вправо на ~${Math.round(diff)}° до края кадра` : "Отлично! Нажмите кнопку спуска";
          hintPill.className = diff <= 10 ? "cam-hud-pill ok" : "cam-hud-pill";
        }
      } else if (guidedCam.isRecording) {
        const elapsedSec = Math.max(0.5, (Date.now() - guidedCam.recStartedAt) / 1000);
        const degPerSec = Math.abs(guidedCam.yawDeg) / elapsedSec;
        if (degPerSec > 24) {
          hintPill.textContent = "Медленнее! При быстром повороте будет смаз";
          hintPill.className = "cam-hud-pill bad";
        } else if (elapsedSec > 2 && degPerSec < 5 && guidedCam.hasGyro) {
          hintPill.textContent = "Плавно поворачивайтесь по кругу (~15°/с)";
          hintPill.className = "cam-hud-pill warn";
        } else {
          hintPill.textContent = "Идеальный плавный темп — продолжайте круг";
          hintPill.className = "cam-hud-pill ok";
        }
      } else {
        hintPill.textContent = "Нажмите красную кнопку и плавно обернитесь 360° за 20–25 сек";
        hintPill.className = "cam-hud-pill";
      }
    }
  }

  function updateGuidedQualityFrame() {
    const video = $("guided-cam-video");
    if (!video || !video.videoWidth || !video.videoHeight) return;

    const cw = 64;
    const ch = 48;
    if (!updateGuidedQualityFrame._cv) {
      updateGuidedQualityFrame._cv = document.createElement("canvas");
      updateGuidedQualityFrame._cv.width = cw;
      updateGuidedQualityFrame._cv.height = ch;
      updateGuidedQualityFrame._ctx = updateGuidedQualityFrame._cv.getContext("2d", { willReadFrequently: true });
    }
    const ctx = updateGuidedQualityFrame._ctx;
    ctx.drawImage(video, 0, 0, cw, ch);
    const data = ctx.getImageData(0, 0, cw, ch).data;

    const gray = new Uint8Array(cw * ch);
    let lumaSum = 0;
    for (let i = 0, p = 0; i < data.length; i += 4, p++) {
      const y = (data[i] * 77 + data[i + 1] * 150 + data[i + 2] * 29) >> 8;
      gray[p] = y;
      lumaSum += y;
    }
    guidedCam.lastLuma = lumaSum / gray.length;

    let diffSum = 0;
    if (guidedCam.prevSmallGray) {
      for (let i = 0; i < gray.length; i++) {
        diffSum += Math.abs(gray[i] - guidedCam.prevSmallGray[i]);
      }
      guidedCam.lastMotionScore = diffSum / gray.length;
      if (!guidedCam.hasGyro && guidedCam.lastMotionScore > 3.5) {
        guidedCam.opticalYawDeg = Math.min(360, guidedCam.opticalYawDeg + Math.min(9, guidedCam.lastMotionScore * 0.42));
        guidedCam.yawDeg = guidedCam.opticalYawDeg;
      }
    }
    guidedCam.prevSmallGray = gray;

    const qPill = $("cam-quality-pill");
    if (qPill) {
      if (guidedCam.lastLuma < 45) {
        qPill.textContent = "Темновато — включите свет";
        qPill.className = "cam-hud-pill warn";
      } else if (guidedCam.lastMotionScore > 18) {
        qPill.textContent = "Смаз — держите телефон плавнее";
        qPill.className = "cam-hud-pill bad";
      } else {
        qPill.textContent = "Свет и резкость: OK";
        qPill.className = "cam-hud-pill ok";
      }
    }

    const levelBar = $("cam-level-bar");
    if (levelBar) {
      const tilt = Math.max(-25, Math.min(25, guidedCam.rollDeg));
      levelBar.style.transform = `translate(-50%, -50%) rotate(${tilt.toFixed(1)}deg)`;
      levelBar.className = `cam-level-guide ${Math.abs(tilt) <= 5 ? "ok" : "warn"}`;
    }

    // Проверка ориентации самого экрана камеры относительно выбранного пресета
    const isPortraitStream = video.videoHeight > video.videoWidth;
    if (guidedCam.orient === "landscape" && isPortraitStream && $("cam-hint-pill")) {
      $("cam-hint-pill").textContent = "Поверните телефон горизонтально или включите «Вертикально»";
      $("cam-hint-pill").className = "cam-hud-pill warn";
    } else {
      renderGuidedCamHUD();
    }
  }

  async function openGuidedCamera(initialMode = "photos") {
    guidedCam.mode = initialMode === "video" ? "video" : "photos";
    guidedCam.shots.forEach((s) => {
      if (s.url) URL.revokeObjectURL(s.url);
      if (s.ghostUrl) URL.revokeObjectURL(s.ghostUrl);
    });
    guidedCam.shots = [];
    guidedCam.recordedVideo = null;
    guidedCam.isRecording = false;
    guidedCam.baseAlpha = null;
    guidedCam.yawDeg = 0;
    guidedCam.opticalYawDeg = 0;
    guidedCam.prevSmallGray = null;

    $("cam-fallback-box")?.classList.add("hidden");
    $("camera-guide-modal")?.classList.remove("hidden");
    renderGuidedCamHUD();

    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("API камеры недоступен в текущем браузере (HTTP или нет поддержки)");
      }
      if (typeof DeviceOrientationEvent !== "undefined" && typeof DeviceOrientationEvent.requestPermission === "function") {
        await DeviceOrientationEvent.requestPermission().catch(() => {});
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: "environment" },
          width: { ideal: 1920 },
          height: { ideal: 1080 },
        },
        audio: false,
      });
      guidedCam.stream = stream;
      const vid = $("guided-cam-video");
      if (vid) {
        vid.srcObject = stream;
        await vid.play().catch(() => {});
      }

      guidedCam.gyroHandler = (ev) => {
        if (ev.alpha != null) {
          guidedCam.hasGyro = true;
          if (guidedCam.baseAlpha === null) guidedCam.baseAlpha = ev.alpha;
          let delta = guidedCam.baseAlpha - ev.alpha;
          if (delta < 0) delta += 360;
          guidedCam.yawDeg = delta % 360;
        }
        if (ev.gamma != null) {
          guidedCam.rollDeg = guidedCam.orient === "portrait" ? ev.gamma : (ev.beta || 0);
        }
      };
      window.addEventListener("deviceorientation", guidedCam.gyroHandler);
      if (guidedCam.qualityTimer) clearInterval(guidedCam.qualityTimer);
      guidedCam.qualityTimer = setInterval(updateGuidedQualityFrame, 240);
    } catch (err) {
      $("cam-fallback-msg").textContent = err.message || "Не удалось открыть встроенную камеру";
      $("cam-fallback-box")?.classList.remove("hidden");
    }
  }

  function closeGuidedCamera() {
    if (guidedCam.isRecording && guidedCam.recorder) {
      try { guidedCam.recorder.stop(); } catch (_) {}
      guidedCam.isRecording = false;
    }
    if (guidedCam.qualityTimer) {
      clearInterval(guidedCam.qualityTimer);
      guidedCam.qualityTimer = null;
    }
    if (guidedCam.gyroHandler) {
      window.removeEventListener("deviceorientation", guidedCam.gyroHandler);
      guidedCam.gyroHandler = null;
    }
    if (guidedCam.stream) {
      guidedCam.stream.getTracks().forEach((t) => t.stop());
      guidedCam.stream = null;
    }
    if ($("guided-cam-video")) $("guided-cam-video").srcObject = null;
    $("camera-guide-modal")?.classList.add("hidden");
  }

  function captureGuidedPhoto() {
    const vid = $("guided-cam-video");
    if (!vid || !vid.videoWidth) return;
    if (guidedCam.lastMotionScore > 22) {
      showToast("Кадр смазан — держите телефон спокойнее и повторите", "error");
      return;
    }
    const vp = $("cam-viewport");
    vp?.classList.add("flash");
    setTimeout(() => vp?.classList.remove("flash"), 140);

    const w = vid.videoWidth;
    const h = vid.videoHeight;
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    const ctx = c.getContext("2d");
    ctx.drawImage(vid, 0, 0, w, h);

    // Сохраняем правые ~25% кадра как полупрозрачный ориентир нахлёста для следующего снимка
    const gw = Math.max(40, Math.round(w * 0.25));
    const gc = document.createElement("canvas");
    gc.width = gw;
    gc.height = h;
    gc.getContext("2d").drawImage(c, w - gw, 0, gw, h, 0, 0, gw, h);

    if (guidedCam.shots.length === 0) {
      guidedCam.baseAlpha = null;
      guidedCam.yawDeg = 0;
      guidedCam.opticalYawDeg = 0;
    }
    const shotYaw = guidedCam.yawDeg;
    c.toBlob(
      (blob) => {
        if (!blob) return;
        gc.toBlob((ghostBlob) => {
          const file = new File([blob], `guided_${guidedCam.shots.length + 1}.jpg`, { type: "image/jpeg" });
          guidedCam.shots.push({
            blob: file,
            url: URL.createObjectURL(blob),
            ghostUrl: ghostBlob ? URL.createObjectURL(ghostBlob) : "",
            yaw: shotYaw,
          });
          renderGuidedCamHUD();
        }, "image/jpeg", 0.72);
      },
      "image/jpeg",
      0.92
    );
  }

  function toggleGuidedVideo() {
    if (!guidedCam.stream) return;
    if (guidedCam.isRecording && guidedCam.recorder) {
      guidedCam.recorder.stop();
      guidedCam.isRecording = false;
      renderGuidedCamHUD();
      return;
    }
    const mime = MediaRecorder.isTypeSupported("video/webm;codecs=vp9")
      ? "video/webm;codecs=vp9"
      : MediaRecorder.isTypeSupported("video/webm")
        ? "video/webm"
        : "";
    guidedCam.recChunks = [];
    guidedCam.recordedVideo = null;
    guidedCam.baseAlpha = null;
    guidedCam.yawDeg = 0;
    guidedCam.opticalYawDeg = 0;
    const rec = mime ? new MediaRecorder(guidedCam.stream, { mimeType: mime }) : new MediaRecorder(guidedCam.stream);
    rec.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) guidedCam.recChunks.push(ev.data);
    };
    rec.onstop = () => {
      const ext = (rec.mimeType || "").includes("mp4") ? "mp4" : "webm";
      const vBlob = new Blob(guidedCam.recChunks, { type: rec.mimeType || "video/webm" });
      guidedCam.recordedVideo = new File([vBlob], `room_360.${ext}`, { type: vBlob.type });
      guidedCam.isRecording = false;
      renderGuidedCamHUD();
    };
    guidedCam.recorder = rec;
    guidedCam.isRecording = true;
    guidedCam.recStartedAt = Date.now();
    rec.start(400);
    renderGuidedCamHUD();
  }

  async function commitGuidedCapture() {
    if (guidedCam.mode === "photos") {
      if (!guidedCam.shots.length) return;
      const files = guidedCam.shots.map((s) => s.blob);
      closeGuidedCamera();
      await uploadSelectedPhotos(files);
    } else if (guidedCam.recordedVideo) {
      const vidFile = guidedCam.recordedVideo;
      closeGuidedCamera();
      document.querySelector('[data-media-mode="video"]')?.click();
      if ($("video-file-name")) $("video-file-name").textContent = vidFile.name;
      await uploadVideoReview(vidFile);
    }
  }

  // ---- Bind Events & Bootstrap ----
  function bindEvents() {
    $("width-m").addEventListener("input", updateAreaDisplay);
    $("length-m").addEventListener("input", updateAreaDisplay);

    $("btn-server-settings").addEventListener("click", async () => {
      $("api-base-input").value = state.apiBase;
      $("server-popover").classList.toggle("hidden");
      if (!$("server-popover").classList.contains("hidden")) {
        try {
          const net = await apiFetch("/api/network-info");
          const urls = net.urls || [];
          $("lan-urls-box").innerHTML = urls.length
            ? `Адреса ПК для Android по Wi-Fi:<br/><b>${urls.map(escapeHtml).join("<br/>")}</b>`
            : "Для подключения Android запустите сервер с --lan";
        } catch (_) {
          $("lan-urls-box").textContent = "";
        }
      }
    });

    $("btn-save-api-base").addEventListener("click", async () => {
      const val = $("api-base-input").value.trim().replace(/\/+$/, "");
      state.apiBase = val;
      localStorage.setItem("projectdesign_api_base", val);
      $("server-popover").classList.add("hidden");
      await bootstrap();
    });

    $("btn-new-session").addEventListener("click", () => createNewSession(false));
    $("btn-save-project-disk")?.addEventListener("click", () => saveCurrentProjectToDisk());
    $("btn-open-projects-modal")?.addEventListener("click", openProjectsModal);
    $("btn-close-projects-modal")?.addEventListener("click", () => $("projects-modal")?.classList.add("hidden"));
    $("projects-modal")?.addEventListener("click", (e) => {
      if (e.target === $("projects-modal")) $("projects-modal")?.classList.add("hidden");
    });
    $("btn-confirm-save-project")?.addEventListener("click", () => saveCurrentProjectToDisk());
    $("btn-catalog-select-all-pdf")?.addEventListener("click", () => batchSetAllCatalogPdfFlag(true));
    $("btn-catalog-select-none-pdf")?.addEventListener("click", () => batchSetAllCatalogPdfFlag(false));
    $("btn-open-collage-modal")?.addEventListener("click", openCollageModal);
    $("btn-close-collage-modal")?.addEventListener("click", () => $("collage-modal")?.classList.add("hidden"));
    $("collage-modal")?.addEventListener("click", (e) => {
      if (e.target === $("collage-modal")) $("collage-modal")?.classList.add("hidden");
    });
    $("btn-run-build-collage")?.addEventListener("click", buildCollageFromModal);
    $("btn-download-collage")?.addEventListener("click", () => {
      if (state.lastCollage?.image_url) {
        const fname = `collage_${state.sessionId}.png`;
        promptSaveDestination({
          kind: "collage",
          label: "Коллаж проекта (.png)",
          filename: fname,
          diskPayload: { kind: "collage", collage_id: state.lastCollage.id },
          browserDownloadFn: () => downloadFileClean(state.lastCollage.image_url, fname),
        });
      }
    });
    $("btn-catalog-upscale-all")?.addEventListener("click", upscaleAllCatalogShots);
    [$("results-catalog-select"), $("scene3d-catalog-select")].forEach((sel) => {
      sel?.addEventListener("change", () => {
        state.activeCatalogId = sel.value || null;
        state.activeGalleryShotId = null;
        renderCatalogSelectors();
        renderLayoutGallery();
        renderLayoutCatalog();
        renderPdfShotsPicker();
        updateCatalogCounts();
        checkTechSceneStyleMismatch();
      });
    });
    [$("btn-results-cat-new"), $("btn-scene3d-cat-new")].forEach((b) => b?.addEventListener("click", createNewCatalog));
    [$("btn-results-cat-rename"), $("btn-scene3d-cat-rename")].forEach((b) => b?.addEventListener("click", renameActiveCatalog));
    [$("btn-results-cat-delete"), $("btn-scene3d-cat-delete")].forEach((b) => b?.addEventListener("click", deleteActiveCatalog));
    $("toggle-experimental-models")?.addEventListener("change", (e) => {
      state.experimentalModelsEnabled = Boolean(e.target.checked);
      localStorage.setItem("projectdesign_exp_models", state.experimentalModelsEnabled ? "1" : "0");
      syncExperimentalModelsVisibility();
    });
    $("pdf-layout-mode")?.addEventListener("change", () => {
      syncPdfModeUi();
      markDirty();
    });
    [
      "pdf-project-title", "pdf-designer-name", "pdf-room-override", "pdf-client-note",
      "pdf-collage-template", "pdf-edit-diagnosis", "pdf-edit-materials",
      "pdf-edit-zoning", "pdf-edit-lighting",
      "pdf-inc-photo-redesign", "pdf-inc-diagnosis", "pdf-inc-palette",
      "pdf-inc-floorplan", "pdf-inc-estimate",
    ].forEach((id) => {
      const el = $(id);
      if (!el) return;
      el.addEventListener("input", () => markDirty());
      el.addEventListener("change", () => markDirty());
    });
    $("scene3d-style-select")?.addEventListener("change", () => checkTechSceneStyleMismatch());
    $("scene3d-custom-prompt")?.addEventListener("input", () => checkTechSceneStyleMismatch());
    $("toggle-strict-consistency")?.addEventListener("change", () => checkTechSceneStyleMismatch());
    $("strict-ref-shot-select")?.addEventListener("change", () => checkTechSceneStyleMismatch());
    $("btn-style-mismatch-new-cat")?.addEventListener("click", async () => {
      const chosenStyle = $("scene3d-style-select")?.value || "";
      const chosenPrompt = $("scene3d-custom-prompt")?.value.trim() || "";
      if (!state.sessionId) return;
      try {
        const resp = await apiFetch(`/api/sessions/${state.sessionId}/catalogs`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            name: chosenStyle.replace("", "").trim() || "Новый каталог",
            style: chosenStyle,
            custom_prompt: chosenPrompt,
          }),
        });
        state.catalogs = resp.catalogs || [];
        state.activeCatalogId = resp.active_catalog_id || state.activeCatalogId;
        state.layoutGallery = resp.layout_gallery || state.layoutGallery;
        state.activeGalleryShotId = null;
        renderCatalogSelectors();
        renderLayoutGallery();
        renderLayoutCatalog();
        renderPdfShotsPicker();
        updateCatalogCounts();
        checkTechSceneStyleMismatch();
        showToast(`Создан отдельный каталог для стиля «${chosenStyle}»`, "ok");
      } catch (err) {
        showToast(`Ошибка создания каталога: ${err.message}`, "error");
      }
    });
    $("btn-style-mismatch-unlock-ref")?.addEventListener("click", () => {
      if ($("toggle-strict-consistency")) $("toggle-strict-consistency").checked = false;
      if ($("strict-ref-shot-select")) $("strict-ref-shot-select").value = "";
      checkTechSceneStyleMismatch();
      showToast("Строгая привязка к старому эталону отключена", "info");
    });
    syncPdfModeUi();
    // --- Save destination modal ---
    $("btn-close-save-dest")?.addEventListener("click", () => $("save-destination-modal")?.classList.add("hidden"));
    $("save-destination-modal")?.addEventListener("click", (e) => {
      if (e.target === $("save-destination-modal")) $("save-destination-modal")?.classList.add("hidden");
    });
    $("btn-save-dest-root")?.addEventListener("click", async () => {
      if (!_pendingSaveAction) return;
      if ($("save-remember-choice")?.checked) state.saveDestPref = "root";
      await executeDiskExport(_pendingSaveAction.diskPayload, "");
    });
    $("btn-save-dest-pick")?.addEventListener("click", async () => {
      if (!_pendingSaveAction) return;
      try {
        const picked = await apiFetch("/api/pick-folder", { method: "POST" });
        if (picked?.cancelled || !picked?.path) return;
        await executeDiskExport(_pendingSaveAction.diskPayload, picked.path);
      } catch (err) {
        showToast(`Выбор папки недоступен: ${err.message}`, "error");
      }
    });
    $("btn-save-dest-browser")?.addEventListener("click", async () => {
      if (!_pendingSaveAction) return;
      if ($("save-remember-choice")?.checked) state.saveDestPref = "browser";
      $("save-destination-modal")?.classList.add("hidden");
      await _pendingSaveAction.browserDownloadFn?.();
    });
    $("btn-save-dest-open-folder")?.addEventListener("click", async () => {
      try {
        await apiFetch("/api/open-folder", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ path: state.lastSavedDiskPath || state.exportRootPath }),
        });
      } catch (err) {
        showToast(`Не удалось открыть папку: ${err.message}`, "error");
      }
    });
    // --- Non-rectangular room shape + 2D polygon editor modal ---
    let _polyPts = [];
    let _polyDragIdx = -1;
    const drawPolygonEditor = () => {
      const cv = $("polygon-editor-canvas");
      if (!cv) return;
      const ctx = cv.getContext("2d");
      const cw = cv.width;
      const ch = cv.height;
      ctx.clearRect(0, 0, cw, ch);
      ctx.fillStyle = "#0f172a";
      ctx.fillRect(0, 0, cw, ch);
      ctx.strokeStyle = "rgba(148,163,184,0.16)";
      ctx.lineWidth = 1;
      for (let x = 0; x < cw; x += 28) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, ch); ctx.stroke(); }
      for (let y = 0; y < ch; y += 28) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(cw, y); ctx.stroke(); }
      if (_polyPts.length < 3) return;
      let maxX = 4, maxZ = 4;
      for (const [x, z] of _polyPts) { if (x > maxX) maxX = x; if (z > maxZ) maxZ = z; }
      const pad = 42;
      const sc = Math.min((cw - pad * 2) / Math.max(1, maxX), (ch - pad * 2) / Math.max(1, maxZ));
      const toPx = ([x, z]) => [pad + x * sc, pad + z * sc];
      ctx.beginPath();
      _polyPts.forEach((p, idx) => {
        const [px, py] = toPx(p);
        if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.fillStyle = "rgba(56,189,248,0.18)";
      ctx.fill();
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2.5;
      ctx.stroke();
      _polyPts.forEach((p, idx) => {
        const [px, py] = toPx(p);
        ctx.beginPath();
        ctx.arc(px, py, 7, 0, Math.PI * 2);
        ctx.fillStyle = idx === _polyDragIdx ? "#fbbf24" : "#e0f2fe";
        ctx.fill();
        ctx.strokeStyle = "#0284c7";
        ctx.lineWidth = 2;
        ctx.stroke();
      });
      const area = window.ProjectDesign3D?.computePolygonArea?.(_polyPts) || 0;
      if ($("polygon-editor-area")) $("polygon-editor-area").textContent = `Площадь: ${area.toFixed(2)} м²`;
      cv._polyScale = sc;
      cv._polyPad = pad;
    };
    const openPolygonEditor = () => {
      const src = window.ProjectDesign3D?._getEffectiveRoomPolygon?.() || [[0, 0], [3.2, 0], [3.2, 4.2], [0, 4.2]];
      _polyPts = src.map((p) => [Number(p[0]), Number(p[1])]);
      $("polygon-editor-modal")?.classList.remove("hidden");
      drawPolygonEditor();
    };
    $("constructor-room-shape")?.addEventListener("change", (e) => {
      const sh = e.target.value;
      if (sh === "custom") {
        openPolygonEditor();
      } else {
        window.ProjectDesign3D?.setRoomShape?.(sh, null, true);
        markDirty();
      }
    });
    $("btn-open-polygon-editor")?.addEventListener("click", openPolygonEditor);
    $("btn-close-polygon-editor")?.addEventListener("click", () => $("polygon-editor-modal")?.classList.add("hidden"));
    $("btn-poly-reset-rect")?.addEventListener("click", () => {
      const w = Number($("constructor-width-m")?.value || 3.2);
      const l = Number($("constructor-length-m")?.value || 4.2);
      _polyPts = [[0, 0], [w, 0], [w, l], [0, l]];
      drawPolygonEditor();
    });
    $("btn-poly-apply")?.addEventListener("click", () => {
      if (_polyPts.length >= 3) {
        window.ProjectDesign3D?.setRoomShape?.("custom", _polyPts, true);
        markDirty();
      }
      $("polygon-editor-modal")?.classList.add("hidden");
    });
    const polyCanvas = $("polygon-editor-canvas");
    if (polyCanvas) {
      const getLocal = (ev) => {
        const r = polyCanvas.getBoundingClientRect();
        return [(ev.clientX - r.left) * (polyCanvas.width / r.width), (ev.clientY - r.top) * (polyCanvas.height / r.height)];
      };
      polyCanvas.addEventListener("contextmenu", (ev) => {
        ev.preventDefault();
        if (_polyPts.length <= 3) return;
        const [mx, my] = getLocal(ev);
        const sc = polyCanvas._polyScale || 60;
        const pad = polyCanvas._polyPad || 42;
        const hit = _polyPts.findIndex(([x, z]) => Math.hypot(pad + x * sc - mx, pad + z * sc - my) <= 12);
        if (hit >= 0) {
          _polyPts.splice(hit, 1);
          drawPolygonEditor();
        }
      });
      polyCanvas.addEventListener("pointerdown", (ev) => {
        if (ev.button !== 0) return;
        const [mx, my] = getLocal(ev);
        const sc = polyCanvas._polyScale || 60;
        const pad = polyCanvas._polyPad || 42;
        const hit = _polyPts.findIndex(([x, z]) => Math.hypot(pad + x * sc - mx, pad + z * sc - my) <= 12);
        if (hit >= 0) {
          _polyDragIdx = hit;
          drawPolygonEditor();
          return;
        }
        // Клик поблизости от стены — вставляем новую точку
        let bestIdx = -1;
        let bestDist = 14;
        for (let i = 0; i < _polyPts.length; i += 1) {
          const a = _polyPts[i];
          const b = _polyPts[(i + 1) % _polyPts.length];
          const ax = pad + a[0] * sc, ay = pad + a[1] * sc;
          const bx = pad + b[0] * sc, by = pad + b[1] * sc;
          const dx = bx - ax, dy = by - ay;
          const len2 = dx * dx + dy * dy;
          if (len2 < 1) continue;
          const t = Math.max(0.05, Math.min(0.95, ((mx - ax) * dx + (my - ay) * dy) / len2));
          const d = Math.hypot(mx - (ax + t * dx), my - (ay + t * dy));
          if (d < bestDist) { bestDist = d; bestIdx = i + 1; }
        }
        if (bestIdx >= 0) {
          _polyPts.splice(bestIdx, 0, [Number(Math.max(0, (mx - pad) / sc).toFixed(2)), Number(Math.max(0, (my - pad) / sc).toFixed(2))]);
          _polyDragIdx = bestIdx;
          drawPolygonEditor();
        }
      });
      polyCanvas.addEventListener("pointermove", (ev) => {
        if (_polyDragIdx < 0) return;
        const [mx, my] = getLocal(ev);
        const sc = polyCanvas._polyScale || 60;
        const pad = polyCanvas._polyPad || 42;
        _polyPts[_polyDragIdx] = [
          Number(Math.max(0, Math.min(18, (mx - pad) / sc)).toFixed(2)),
          Number(Math.max(0, Math.min(18, (my - pad) / sc)).toFixed(2)),
        ];
        drawPolygonEditor();
      });
      window.addEventListener("pointerup", () => { _polyDragIdx = -1; });
    }
    $("btn-goto-pdf-builder")?.addEventListener("click", () => {
      switchTab("reports");
      setTimeout(() => $("pdf-builder-card")?.scrollIntoView({ behavior: "smooth", block: "start" }), 80);
    });
    $("btn-open-layout-catalog")?.addEventListener("click", () => {
      window.ProjectDesign3D?.toggleFullscreen3D(false);
      switchTab("results");
      setTimeout(() => $("layout-catalog-card")?.scrollIntoView({ behavior: "smooth", block: "start" }), 80);
    });
    $("toggle-experimental-3d")?.addEventListener("change", (e) => {
      state.experimental3DEnabled = Boolean(e.target.checked);
      localStorage.setItem("projectdesign_exp_3d", state.experimental3DEnabled ? "1" : "0");
      syncExperimental3DVisibility();
    });
    window.addEventListener("beforeunload", (e) => {
      if (state.isDirty) {
        e.preventDefault();
        e.returnValue = "";
      }
    });
    $("btn-random-seed").addEventListener("click", generateRandomSeedOnly);
    $("btn-save-seed").addEventListener("click", saveCurrentSeed);
    ["width-m", "length-m", "ceiling-h"].forEach((id) => {
      $(id)?.addEventListener("input", () => {
        if ($("auto-dims-toggle")) $("auto-dims-toggle").checked = false;
        if ($("auto-dims-note")) {
          $("auto-dims-note").textContent = "Габариты изменены вручную.";
          $("auto-dims-note").style.color = "var(--text-muted)";
        }
        updateAreaDisplay();
      });
    });
    $("auto-dims-toggle")?.addEventListener("change", async (e) => {
      updateRoomInputsLockState();
      if (e.target.checked && state.sourceMedia.length && !state.dimsReady) {
        await estimateRoomDimensions(true);
      }
    });
    $("btn-estimate-dims")?.addEventListener("click", () => estimateRoomDimensions(false));

    ["window-wall", "door-wall"].forEach((id) => {
      $(id)?.addEventListener("change", () => {
        const wallsNote = $("walls-auto-note");
        if (wallsNote) {
          wallsNote.textContent = "Стороны окна/двери заданы вручную.";
          wallsNote.style.color = "var(--text-muted)";
        }
        updateRoomInputsLockState();
        updateGenerateEtaHint();
      });
    });
    $("use-uploaded-photos")?.addEventListener("change", () => updateGenerateEtaHint());

    document.querySelectorAll('input[name="sd-engine"]').forEach((r) => {
      r.addEventListener("change", () => syncEngineUiAcrossTabs("sidebar"));
    });
    $("sdxl-model-select")?.addEventListener("change", () => syncEngineUiAcrossTabs("sidebar-model"));
    $("scene3d-engine-select")?.addEventListener("change", () => syncEngineUiAcrossTabs("scene3d-engine"));
    $("scene3d-sdxl-model-select")?.addEventListener("change", () => syncEngineUiAcrossTabs("scene3d-model"));
    $("btn-upscale-3d-scene")?.addEventListener("click", () => upscaleCurrent3DScene());

    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    document.querySelectorAll('[data-media-mode]').forEach((btn) => {
      btn.addEventListener("click", () => {
        state.mediaMode = btn.dataset.mediaMode;
        document.querySelectorAll('[data-media-mode]').forEach((b) =>
          b.classList.toggle("active", b.dataset.mediaMode === state.mediaMode)
        );
        $("panel-media-photos").classList.toggle("hidden", state.mediaMode !== "photos");
        $("panel-media-video").classList.toggle("hidden", state.mediaMode !== "video");
        $("panel-media-none").classList.toggle("hidden", state.mediaMode !== "none");
        updateRoomInputsLockState();
        updateGenerateEtaHint();
      });
    });
    $("use-uploaded-photos")?.addEventListener("change", () => updateGenerateEtaHint());

    window.addEventListener("error", (ev) => {
      logOp("js_error", `${ev.message || "Script error"} (${ev.filename || ""}:${ev.lineno || 0})`, "error");
    });
    window.addEventListener("unhandledrejection", (ev) => {
      logOp("promise_rejection", String(ev.reason?.message || ev.reason || "Unhandled promise error"), "error");
    });

    $("photo-upload-input").addEventListener("change", (e) => uploadSelectedPhotos(e.target.files));
    $("photo-camera-input")?.addEventListener("change", (e) => uploadSelectedPhotos(e.target.files));
    $("video-upload-input")?.addEventListener("change", (e) => {
      state.droppedVideoFile = e.target.files?.[0] || null;
      if ($("video-file-name")) {
        $("video-file-name").textContent = state.droppedVideoFile ? state.droppedVideoFile.name : "Файл не выбран";
      }
    });
    $("btn-upload-video").addEventListener("click", () => uploadVideoReview(null));

    // Drag & Drop для зоны загрузки фото/видео
    const bindDropzone = (el, onFiles) => {
      if (!el) return;
      ["dragenter", "dragover"].forEach((ev) =>
        el.addEventListener(ev, (e) => {
          e.preventDefault();
          e.stopPropagation();
          el.classList.add("drag-over");
        })
      );
      ["dragleave", "drop"].forEach((ev) =>
        el.addEventListener(ev, (e) => {
          e.preventDefault();
          e.stopPropagation();
          if (ev === "drop" || !el.contains(e.relatedTarget)) {
            el.classList.remove("drag-over");
          }
        })
      );
      el.addEventListener("drop", (e) => {
        const files = e.dataTransfer?.files;
        if (files && files.length) onFiles(files);
      });
    };
    bindDropzone($("panel-media-photos"), (files) => uploadSelectedPhotos(files));
    bindDropzone($("panel-media-video"), (files) => {
      const f = files[0];
      if (!f) return;
      state.droppedVideoFile = f;
      if ($("video-file-name")) $("video-file-name").textContent = f.name;
      showToast(`Видео «${f.name}» готово — нажмите «Извлечь кадры»`, "ok");
    });

    // Синхронизация сегментированных пилюль левой панели со скрытыми <select>
    document.querySelectorAll(".seg-pills-row[data-pill-target]").forEach((row) => {
      const targetId = row.dataset.pillTarget;
      row.querySelectorAll(".seg-pill-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          const sel = $(targetId);
          if (!sel) return;
          sel.value = btn.dataset.pillVal;
          syncSelectPills();
        });
      });
    });
    syncSelectPills();

    // Фильтр категорий стилей
    document.querySelectorAll("#style-filter-bar [data-style-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.styleFilter = btn.dataset.styleFilter || "all";
        document.querySelectorAll("#style-filter-bar [data-style-filter]").forEach((b) =>
          b.classList.toggle("active", b === btn)
        );
        renderStylesGrid();
      });
    });

    $("btn-select-all-views").addEventListener("click", () => {
      state.selectedViewIndices = new Set(state.sourceMedia.map((m) => m.idx));
      renderViewsGrid();
    });
    $("btn-select-first-view").addEventListener("click", () => {
      state.selectedViewIndices = state.sourceMedia.length ? new Set([state.sourceMedia[0].idx]) : new Set();
      renderViewsGrid();
    });
    $("btn-clear-views").addEventListener("click", () => {
      state.selectedViewIndices.clear();
      renderViewsGrid();
    });

    $("btn-quick-no-style").addEventListener("click", () => {
      state.selectedStyles.clear();
      state.selectedStyles.add(state.noStyleKey);
      renderStylesGrid();
      $("custom-prompt").focus();
      showToast("Включён режим «Без стиля» — опишите вашу идею ниже!");
    });
    $("btn-quick-popular-styles").addEventListener("click", () => {
      state.selectedStyles = new Set(["Скандинавский (Scandi)", "Джапанди (Japandi)", "Современный минимализм"]);
      renderStylesGrid();
    });
    $("btn-clear-styles").addEventListener("click", () => {
      state.selectedStyles.clear();
      renderStylesGrid();
    });

    $("btn-generate-sidebar").addEventListener("click", runGeneration);
    $("btn-generate-main").addEventListener("click", runGeneration);
    $("btn-stop-sidebar")?.addEventListener("click", stopOrUnloadGeneration);
    $("btn-stop-main")?.addEventListener("click", stopOrUnloadGeneration);
    $("btn-topbar-stop")?.addEventListener("click", stopOrUnloadGeneration);
    $("btn-workspace-stop")?.addEventListener("click", stopOrUnloadGeneration);
    $("btn-scene3d-overlay-stop")?.addEventListener("click", stopOrUnloadGeneration);
    $("btn-editor-overlay-stop")?.addEventListener("click", stopOrUnloadGeneration);

    document.querySelectorAll("#zoom-controls .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => setZoomLevel(btn.dataset.zoom));
    });

    $("editor-view-select").addEventListener("change", (e) => {
      state.editorViewIdx = parseInt(e.target.value, 10) || 0;
      state.drawnBboxNorm = null;
      clearBrushMask();
      renderEditorSection();
    });
    $("btn-clear-mask").addEventListener("click", () => {
      state.drawnBboxNorm = null;
      state.selectedZoneId = null;
      clearBrushMask();
      drawMaskOverlay();
      renderEditorSection();
    });
    const setMaskTool = (tool) => {
      state.maskTool = tool;
      $("btn-mask-tool-brush")?.classList.toggle("active", tool === "brush");
      $("btn-mask-tool-eraser")?.classList.toggle("active", tool === "eraser");
      $("btn-mask-tool-rect")?.classList.toggle("active", tool === "rect");
    };
    $("btn-mask-tool-brush")?.addEventListener("click", () => setMaskTool("brush"));
    $("btn-mask-tool-eraser")?.addEventListener("click", () => setMaskTool("eraser"));
    $("btn-mask-tool-rect")?.addEventListener("click", () => setMaskTool("rect"));
    $("mask-brush-size")?.addEventListener("input", (e) => {
      state.brushSize = parseInt(e.target.value, 10) || 34;
      if ($("mask-brush-size-val")) $("mask-brush-size-val").textContent = `${state.brushSize}px`;
    });
    document.querySelectorAll("#quick-edit-chips [data-quick-action]").forEach((chip) => {
      chip.addEventListener("click", () => {
        const act = chip.dataset.quickAction;
        if (act === "erase") {
          const hasMask = state.hasBrushMask || Boolean(state.drawnBboxNorm);
          if (hasMask) {
            runObjectRegeneration("erase");
          } else {
            showToast("Сначала выделите предмет кистью или рамкой на изображении", "info");
          }
          return;
        }
        const promptTxt = chip.dataset.quickPrompt || "";
        if (promptTxt && $("regen-prompt")) {
          $("regen-prompt").value = promptTxt;
          $("regen-prompt").focus();
          showToast("Шаблон подставлен — проверьте выделение и нажмите «Перегенерировать»", "info");
        }
      });
    });
    $("btn-undo-edit").addEventListener("click", undoLastRegen);

    document.querySelectorAll('input[name="edit-target"]').forEach((r) => {
      r.addEventListener("change", populateEditPresets);
    });
    document.querySelectorAll('input[name="vol-edit-target"]').forEach((r) => {
      r.addEventListener("change", populateEditPresets);
    });
    $("edit-preset-select").addEventListener("change", (e) => {
      if (e.target.value) $("regen-prompt").value = e.target.value;
    });
    $("vol-edit-preset")?.addEventListener("change", (e) => {
      if (e.target.value) $("vol-regen-prompt").value = e.target.value;
    });
    $("vol-regen-strength")?.addEventListener("input", (e) => ($("vol-regen-strength-val").textContent = e.target.value));
    $("btn-vol-run-regen")?.addEventListener("click", () => runVolumetricObjectRegen("regenerate"));
    $("btn-vol-erase")?.addEventListener("click", () => runVolumetricObjectRegen("erase"));
    $("btn-vol-undo")?.addEventListener("click", undoLastRegen);
    $("regen-strength").addEventListener("input", (e) => ($("regen-strength-val").textContent = e.target.value));
    $("regen-expand").addEventListener("input", (e) => ($("regen-expand-val").textContent = e.target.value));
    $("regen-steps").addEventListener("input", (e) => ($("regen-steps-val").textContent = e.target.value));
    $("btn-run-regen").addEventListener("click", () => runObjectRegeneration("regenerate"));
    $("btn-run-erase")?.addEventListener("click", () => runObjectRegeneration("erase"));

    $("btn-load-3d").addEventListener("click", reRenderFromCurrentLayout);
    $("btn-back-to-tech-scene")?.addEventListener("click", () => {
      window.ProjectDesign3D?.setMode("constructor");
    });
    $("btn-open-logs")?.addEventListener("click", openLogsModal);
    $("btn-close-logs")?.addEventListener("click", () => $("logs-modal")?.classList.add("hidden"));
    $("logs-modal")?.addEventListener("click", (e) => {
      if (e.target === $("logs-modal")) $("logs-modal")?.classList.add("hidden");
    });
    $("btn-logs-refresh")?.addEventListener("click", refreshLogsModal);
    $("logs-only-errors")?.addEventListener("change", refreshLogsModal);
    $("btn-logs-clear")?.addEventListener("click", clearLogsModal);
    $("btn-logs-export-zip")?.addEventListener("click", exportLogsZip);
    $("btn-rebuild-tech-scene")?.addEventListener("click", openTechSceneBuilderModal);
    $("btn-3d-build-from-views")?.addEventListener("click", openTechSceneBuilderModal);
    $("btn-exit-3d-studio")?.addEventListener("click", () => {
      window.ProjectDesign3D?.toggleFullscreen3D(false);
      switchTab(Object.keys(state.variants || {}).length ? "results" : "setup");
    });
    $("btn-close-tech-builder")?.addEventListener("click", closeTechSceneBuilderModal);
    $("tech-scene-builder-modal")?.addEventListener("click", (e) => {
      if (e.target === $("tech-scene-builder-modal")) closeTechSceneBuilderModal();
    });
    $("btn-tb-select-all")?.addEventListener("click", () => {
      const entry = state.variants?.[state.activeVariantStyle];
      state.techBuilderSelectedIndices = new Set((entry?.views || []).map((v, i) => Number(v.view_idx != null ? v.view_idx : i)));
      renderTechSceneBuilderGrid();
    });
    $("btn-tb-select-none")?.addEventListener("click", () => {
      state.techBuilderSelectedIndices.clear();
      renderTechSceneBuilderGrid();
    });
    $("btn-run-build-tech-scene")?.addEventListener("click", () => {
      rebuildTechnicalSceneFromDesign(Array.from(state.techBuilderSelectedIndices).sort((a, b) => a - b), false);
    });
    $("btn-run-empty-tech-scene")?.addEventListener("click", () => {
      rebuildTechnicalSceneFromDesign(Array.from(state.techBuilderSelectedIndices).sort((a, b) => a - b), true);
    });
    $("btn-3d-src-photo")?.addEventListener("click", () => load3DPreview(0, "photo"));
    $("btn-3d-src-layout")?.addEventListener("click", () => load3DPreview(0, "layout"));
    $("vol-use-triposr")?.addEventListener("change", () => {
      if (state.hasPhoto3D || state.hasLayout3D || state.activeVariantStyle) {
        load3DPreview(window.ProjectDesign3D?.activeViewIdx || 0, state.active3DSource || "auto", { isTripoToggle: true });
      }
    });
    $("btn-run-analyze").addEventListener("click", runAnalyzeRoom);
    $("btn-refresh-floorplan").addEventListener("click", refreshFloorplanImage);
    $("btn-export-csv")?.addEventListener("click", exportEstimateCsv);
    $("btn-download-zip-reports")?.addEventListener("click", downloadReadyDesignZip);
    $("btn-download-design-zip")?.addEventListener("click", downloadReadyDesignZip);
    $("btn-export-project")?.addEventListener("click", exportProjectJson);
    $("import-project-input")?.addEventListener("change", (e) => {
      const f = e.target.files?.[0];
      if (f) importProjectJson(f);
      e.target.value = "";
    });
    $("btn-download-pdf").addEventListener("click", exportCustomPdf);
    $("btn-pdf-reset-texts")?.addEventListener("click", () => {
      fillPdfTextOverridesFromPlan(true);
      showToast("Тексты разделов заполнены из AI-анализа", "ok");
    });
    $("btn-est-add-row")?.addEventListener("click", () => {
      if (!state.customEstimateActive || !Array.isArray(state.customEstimateRows)) {
        state.customEstimateRows = JSON.parse(JSON.stringify(_getEditableEstimateRows()));
        state.customEstimateActive = true;
      }
      state.customEstimateRows.push({
        id: `custom_${Date.now().toString(36)}`,
        item: "",
        size: "—",
        price_text: "",
        price_num: null,
        url: "",
        url_label: "",
        note: "",
        source_tag: "Вручную",
        included: true,
      });
      renderEstimateEditor();
      const inputs = document.querySelectorAll("#estimate-result-box [data-est-item]");
      if (inputs.length) inputs[inputs.length - 1].focus();
      scheduleEstimateAutosave();
    });
    $("btn-est-save")?.addEventListener("click", () => saveCustomEstimateRows(false, false));
    $("btn-est-reset")?.addEventListener("click", () => {
      if (!window.confirm("Сбросить ручные правки и вернуть расчёт сметы по живой техсцене?")) return;
      saveCustomEstimateRows(false, true);
    });

    $("btn-open-guide").addEventListener("click", openGuideModal);
    $("btn-close-guide").addEventListener("click", () => $("guide-modal").classList.add("hidden"));
    $("guide-modal")?.addEventListener("click", (e) => {
      if (e.target === $("guide-modal")) $("guide-modal").classList.add("hidden");
    });

    $("btn-open-guided-camera")?.addEventListener("click", () => openGuidedCamera("photos"));
    $("btn-open-guided-video")?.addEventListener("click", () => openGuidedCamera("video"));
    $("btn-close-guided-cam")?.addEventListener("click", closeGuidedCamera);
    $("cam-mode-photos")?.addEventListener("click", () => {
      if (guidedCam.isRecording) return;
      guidedCam.mode = "photos";
      renderGuidedCamHUD();
    });
    $("cam-mode-video")?.addEventListener("click", () => {
      if (guidedCam.isRecording) return;
      guidedCam.mode = "video";
      renderGuidedCamHUD();
    });
    $("cam-orient-portrait")?.addEventListener("click", () => {
      guidedCam.orient = "portrait";
      renderGuidedCamHUD();
    });
    $("cam-orient-landscape")?.addEventListener("click", () => {
      guidedCam.orient = "landscape";
      renderGuidedCamHUD();
    });
    $("btn-cam-shutter")?.addEventListener("click", () => {
      if (guidedCam.mode === "photos") captureGuidedPhoto();
      else toggleGuidedVideo();
    });
    $("btn-cam-undo-shot")?.addEventListener("click", () => {
      const popped = guidedCam.shots.pop();
      if (popped?.url) URL.revokeObjectURL(popped.url);
      if (popped?.ghostUrl) URL.revokeObjectURL(popped.ghostUrl);
      renderGuidedCamHUD();
    });
    $("btn-cam-commit")?.addEventListener("click", commitGuidedCapture);
    $("photo-camera-fallback-input")?.addEventListener("change", (e) => {
      const files = e.target.files;
      if (files && files.length) {
        closeGuidedCamera();
        uploadSelectedPhotos(files);
      }
    });

    $("btn-close-lightbox").addEventListener("click", () => $("lightbox-modal").classList.add("hidden"));
    $("lightbox-modal")?.addEventListener("click", (e) => {
      if (e.target === $("lightbox-modal")) $("lightbox-modal").classList.add("hidden");
    });
    $("lightbox-toggle-before").addEventListener("click", () => {
      if (!state.lightbox.beforeUrl) return;
      state.lightbox.splitMode = false;
      state.lightbox.showingBefore = !state.lightbox.showingBefore;
      updateLightboxViewMode();
    });
    $("lightbox-split-btn")?.addEventListener("click", () => {
      if (!state.lightbox.beforeUrl) return;
      state.lightbox.splitMode = !state.lightbox.splitMode;
      updateLightboxViewMode();
    });
    $("lightbox-download-btn")?.addEventListener("click", () => {
      const targetUrl = state.lightbox.showingBefore && state.lightbox.beforeUrl ? state.lightbox.beforeUrl : state.lightbox.afterUrl;
      const fname = state.lightbox.filename || "design_render.png";
      promptSaveDestination({
        kind: "image",
        label: fname,
        filename: fname,
        diskPayload: { kind: "image", media_url: targetUrl },
        browserDownloadFn: () => downloadFileClean(targetUrl, fname),
      });
    });
    $("lightbox-zoom-range").addEventListener("input", (e) => {
      const sc = parseFloat(e.target.value) || 1;
      const stage = $("lightbox-ba-stage");
      if (stage) {
        stage.style.width = sc > 1.01 ? `${Math.round(sc * 100)}%` : "";
      }
    });

    // Перетаскивание шторки ДО/ПОСЛЕ в лайтбоксе
    const baDiv = $("lightbox-ba-divider");
    const baStage = $("lightbox-ba-stage");
    if (baDiv && baStage) {
      let draggingSplit = false;
      const moveSplit = (clientX) => {
        const rect = baStage.getBoundingClientRect();
        if (!rect.width) return;
        const pct = ((clientX - rect.left) / rect.width) * 100;
        applyLightboxSplit(pct);
      };
      baDiv.addEventListener("pointerdown", (ev) => {
        draggingSplit = true;
        baDiv.setPointerCapture?.(ev.pointerId);
        moveSplit(ev.clientX);
      });
      window.addEventListener("pointermove", (ev) => {
        if (draggingSplit) moveSplit(ev.clientX);
      });
      window.addEventListener("pointerup", () => {
        draggingSplit = false;
      });
    }

    // Закрытие модалок и выдвижного меню по Esc
    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        $("guide-modal")?.classList.add("hidden");
        $("lightbox-modal")?.classList.add("hidden");
        $("server-popover")?.classList.add("hidden");
        $("projects-modal")?.classList.add("hidden");
        $("logs-modal")?.classList.add("hidden");
        $("collage-modal")?.classList.add("hidden");
        if (!$("camera-guide-modal")?.classList.contains("hidden")) closeGuidedCamera();
        document.body.classList.remove("sidebar-open");
      }
    });

    // Мини-вкладки в доке 3D-студии (Мебель | Камера | Рендер | Всё)
    $("dock-section-tabs")?.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-dock-filter]");
      if (!btn) return;
      const filter = btn.dataset.dockFilter || "all";
      $("dock-section-tabs").querySelectorAll(".dock-mini-tab").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      $("constructor-panel")?.querySelectorAll("[data-dock-group]").forEach((grp) => {
        const match = filter === "all" || grp.dataset.dockGroup === filter;
        grp.classList.toggle("dock-group-hidden", !match);
      });
    });

    // ПКМ-меню для объектов в списке и на 3D-холсте (без конфликта с вращением камеры OrbitControls)
    const show3DItemContextMenu = (x, y) => {
      const p3d = window.ProjectDesign3D;
      const item = p3d?.getSelectedItem?.();
      if (!item || !window.UIKit?.showContextMenu) return;
      window.UIKit.showContextMenu(x, y, [
        {
          label: "Повернуть 90°",
          icon: "rotate-cw",
          action: () => {
            item.rot_deg = (Number(item.rot_deg || 0) + 90) % 360;
            p3d.syncFurnitureMeshes?.();
            p3d.renderItemInspector?.();
          },
        },
        {
          label: "Дублировать",
          icon: "copy",
          shortcut: "Ctrl+D",
          action: () => p3d.duplicateSelectedItem?.(),
        },
        { separator: true },
        {
          label: "Удалить",
          icon: "trash",
          shortcut: "Del",
          danger: true,
          action: () => p3d.deleteItemById?.(item.id),
        },
      ]);
    };

    const canvasHost = $("scene3d-canvas-host");
    if (canvasHost) {
      let downPos = null;
      canvasHost.addEventListener("pointerdown", (ev) => {
        if (ev.button === 2) downPos = { x: ev.clientX, y: ev.clientY };
      }, true);
      canvasHost.addEventListener("contextmenu", (ev) => {
        if (!downPos) return;
        const dist = Math.hypot(ev.clientX - downPos.x, ev.clientY - downPos.y);
        downPos = null;
        if (dist >= 5) return;
        if (!window.ProjectDesign3D?.getSelectedItem?.()) return;
        ev.preventDefault();
        show3DItemContextMenu(ev.clientX, ev.clientY);
      });
    }

    $("constructor-items-list")?.addEventListener("contextmenu", (ev) => {
      const row = ev.target.closest(".seed-item");
      if (!row) return;
      ev.preventDefault();
      row.querySelector("[data-pick-item]")?.click();
      setTimeout(() => show3DItemContextMenu(ev.clientX, ev.clientY), 0);
    });

    // Мобильный выдвижной ящик левой панели
    $("btn-toggle-sidebar")?.addEventListener("click", () => document.body.classList.toggle("sidebar-open"));
    $("btn-close-sidebar")?.addEventListener("click", () => document.body.classList.remove("sidebar-open"));
    $("sidebar-backdrop")?.addEventListener("click", () => document.body.classList.remove("sidebar-open"));

    // Синхронизация размеров, окна и входа между левой панелью и 3D-конструктором
    const syncRoomToConstructor = () => {
      window.ProjectDesign3D?.syncRoomFromConfig({
        width_m: parseFloat($("width-m")?.value) || 3.2,
        length_m: parseFloat($("length-m")?.value) || 4.2,
        height_m: parseFloat($("ceiling-h")?.value) || 2.7,
        window_wall: $("window-wall")?.value,
        door_wall: $("door-wall")?.value,
      });
    };
    ["width-m", "length-m", "ceiling-h", "window-wall", "door-wall"].forEach((id) => {
      $(id)?.addEventListener("change", syncRoomToConstructor);
    });

    document.querySelectorAll("#layout-presets-bar [data-room-preset]").forEach((btn) => {
      btn.addEventListener("click", () => window.ProjectDesign3D?.applyRoomPreset(btn.dataset.roomPreset));
    });

    initMaskCanvasEvents();

    window.ProjectDesign3D?.init({
      resolveAssetUrl: apiUrl,
      onNeedLayout: () => ensureLayoutLoaded(false),
      onModeChanged: () => update3DSourceButtons(),
      onResetLayout: () => ensureLayoutLoaded(true).then(() => showToast("Расстановка сброшена")),
      onSaveLayout: async (l3d) => {
        if (!l3d) return;
        await apiFetch(`/api/sessions/${state.sessionId}/layout-3d`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ layout_3d: l3d }),
        });
        markDirty();
        showToast("Схема расстановки сохранена", "ok");
      },
      onPreviewMaps: previewLayoutMaps,
      onRenderFromLayout: renderFromLayout,
      onRender360Panorama: render360Panorama,
      onLayoutDimsChanged: (w, l, h) => {
        state.dimsReady = true;
        if (w != null && $("width-m")) $("width-m").value = String(Number(w).toFixed(1));
        if (l != null && $("length-m")) $("length-m").value = String(Number(l).toFixed(1));
        if (h != null && $("ceiling-h")) $("ceiling-h").value = String(Number(h).toFixed(2).replace(/\.00$/, ""));
        if (w != null && $("constructor-width-m") && document.activeElement !== $("constructor-width-m")) {
          $("constructor-width-m").value = String(Number(w).toFixed(1));
        }
        if (l != null && $("constructor-length-m") && document.activeElement !== $("constructor-length-m")) {
          $("constructor-length-m").value = String(Number(l).toFixed(1));
        }
        if ($("constructor-area-badge") && w != null && l != null) {
          $("constructor-area-badge").textContent = `${(Number(w) * Number(l)).toFixed(1)} м²`;
        }
        updateRoomInputsLockState();
        updateAreaDisplay();
      },
      onPickPointForEdit: ({ viewIdx, u, v }) => {
        const half = 0.14;
        state.editorViewIdx = viewIdx;
        state.drawnBboxNorm = [
          Math.max(0, Number((u - half).toFixed(3))),
          Math.max(0, Number((v - half).toFixed(3))),
          Math.min(1, Number((u + half).toFixed(3))),
          Math.min(1, Number((v + half).toFixed(3))),
        ];
        renderEditorSection();
        switchTab("editor");
        showToast("Область из 3D перенесена в редактор объекта!", "ok");
      },
    });
  }

  function buildCommandList() {
    const cmds = [
      { group: "Навигация", label: "Комната и стиль", icon: "grid", action: () => switchTab("setup") },
      { group: "Навигация", label: "Варианты и каталог ракурсов", icon: "layers", action: () => switchTab("results") },
      { group: "Навигация", label: "Объекты и ретушь", icon: "edit", action: () => switchTab("editor") },
      { group: "Навигация", label: "3D-студия", icon: "cube", action: () => switchTab("scene3d") },
      { group: "Навигация", label: "Презентация и PDF", icon: "file-text", action: () => switchTab("reports") },
      { group: "Действия", label: "Переключить тему (Тёмная / Светлая)", icon: window.UIKit?.getTheme?.() === "light" ? "moon" : "sun", action: () => window.UIKit?.toggleTheme?.() },
      { group: "Действия", label: "Акцент: Шалфейный изумруд", icon: "palette", action: () => window.UIKit?.setAccent?.("emerald", true) },
      { group: "Действия", label: "Акцент: Тёплый янтарь", icon: "palette", action: () => window.UIKit?.setAccent?.("amber", true) },
      { group: "Действия", label: "Сохранить проект на диск", icon: "save", action: () => saveCurrentProjectToDisk() },
      { group: "Действия", label: "Открыть проекты", icon: "folder", action: () => openProjectsModal() },
      { group: "Действия", label: "Журнал операций", icon: "terminal", action: () => $("btn-open-logs")?.click() },
      { group: "Действия", label: "Собрать коллаж", icon: "grid", action: () => openCollageModal() },
      { group: "Действия", label: "Экспорт PDF-альбома", icon: "download", action: () => $("btn-download-pdf")?.click() },
      { group: "Действия", label: "Новый проект", icon: "plus", action: () => createNewSession(false) },
    ];
    for (const st of state.styles || []) {
      cmds.push({
        group: "Стили (3D-студия)",
        label: st.name,
        keywords: st.desc || "",
        icon: "palette",
        action: () => {
          const sel = $("scene3d-style-select");
          if (sel) {
            sel.value = st.name;
            sel.dispatchEvent(new Event("change", { bubbles: true }));
          }
          switchTab("scene3d");
          showToast(`Стиль в 3D-студии: ${st.name}`, "info");
        },
      });
    }
    document.querySelectorAll("#layout-palette button, #layout-palette .zone-chip").forEach((btn) => {
      const txt = (btn.textContent || "").trim();
      if (!txt) return;
      cmds.push({
        group: "Добавить в 3D",
        label: txt,
        icon: "sofa",
        action: () => {
          switchTab("scene3d");
          setTimeout(() => btn.click(), 60);
        },
      });
    });
    return cmds;
  }

  const MM_API_DEFAULTS = {
    openai_compatible: { url: "https://api.openai.com/v1", model: "gpt-image-1" },
    fal: { url: "https://fal.run/fal-ai/flux-pro/kontext", model: "" },
    replicate: { url: "https://api.replicate.com/v1", model: "black-forest-labs/flux-kontext-pro" },
    a1111: { url: "http://127.0.0.1:7860", model: "" },
    custom_http: { url: "http://127.0.0.1:9000/render", model: "" },
  };

  function getActiveModelDisplayLabel() {
    const cat = state.modelCatalog;
    const pid = state.activeModelProfileId;
    if (cat && pid) {
      const prof = (cat.profiles || []).find((p) => p.id === pid);
      if (prof) {
        return prof.kind === "api" ? `API • ${prof.name}` : `Локально • ${prof.name}`;
      }
    }
    const eng = getSelectedEngine();
    return eng === "sdxl" ? "SDXL Pro HD" : (eng === "sdxl_turbo" ? "SDXL Турбо" : "SD 1.5");
  }

  function updateActiveModelBadges() {
    const lbl = getActiveModelDisplayLabel();
    if ($("header-style-badge")) $("header-style-badge").textContent = lbl;
    if ($("scene3d-active-engine") && state.activeModelProfileId) {
      $("scene3d-active-engine").textContent = lbl;
    }
  }

  function setMmTab(tabName) {
    ["presets", "local", "api"].forEach((t) => {
      $(`mm-tab-${t}`)?.classList.toggle("active", t === tabName);
      $(`mm-pane-${t}`)?.classList.toggle("hidden", t !== tabName);
    });
  }

  function openModelManager(isStartupWizard = false) {
    const modal = $("model-manager-modal");
    if (!modal) return;
    $("mm-startup-banner")?.classList.toggle("hidden", !isStartupWizard);
    $("btn-mm-skip")?.classList.toggle("hidden", !isStartupWizard);
    modal.classList.remove("hidden");
    loadModelsCatalog();
  }

  function closeModelManager(dismissWizard = false) {
    $("model-manager-modal")?.classList.add("hidden");
    if (dismissWizard) localStorage.setItem("projectdesign_model_wizard_dismissed", "1");
    if (state.mmPollTimer) {
      clearInterval(state.mmPollTimer);
      state.mmPollTimer = null;
    }
  }

  function renderDownloadStatus(st) {
    const box = $("mm-dl-progress-box");
    if (!box || !st) return;
    const show = Boolean(st.active || st.error || (st.finished_ok && st.percent === 100));
    box.classList.toggle("hidden", !show);
    if (!show) return;
    $("mm-dl-phase").textContent = st.error ? `Ошибка: ${st.error}` : (st.phase || "Загрузка...");
    $("mm-dl-bar").style.width = `${Math.max(0, Math.min(100, Number(st.percent || 0)))}%`;
    $("btn-mm-dl-cancel")?.classList.toggle("hidden", !st.active);
  }

  function renderModelCatalog(cat) {
    if (!cat) return;
    state.modelCatalog = cat;
    state.activeModelProfileId = cat.active_profile_id || "";
    const ci = cat.cache_dir_info || {};
    if ($("mm-cache-dir-input")) $("mm-cache-dir-input").value = ci.cache_dir || "";
    if ($("mm-cache-free-badge")) {
      $("mm-cache-free-badge").textContent = `Свободно: ${ci.free_gb ?? "?"} ГБ`;
    }
    renderDownloadStatus(cat.download_status);

    // Presets
    const prWrap = $("mm-presets-list");
    if (prWrap) {
      prWrap.innerHTML = "";
      for (const p of cat.presets || []) {
        const card = document.createElement("div");
        card.className = `mm-preset-card${p.installed ? " installed" : ""}`;
        card.innerHTML = `
          <div class="inline-row" style="justify-content:space-between; gap:4px;">
            <span class="mm-preset-title">${escapeHtml(p.title)}</span>
            <span class="pill ${p.installed ? "ok" : ""}" style="font-size:10px; padding:2px 6px;">${p.installed ? "Установлено" : `~${p.approx_gb} ГБ`}</span>
          </div>
          <div class="mm-preset-desc">${escapeHtml(p.description)}</div>
          <div class="mm-preset-footer">
            <span class="mm-row-meta">${p.cached_count}/${p.total_count} компон.</span>
            <button class="btn btn-sm ${p.installed ? "" : "btn-primary"}" data-dl-preset="${escapeHtml(p.id)}" type="button">${p.installed ? "Проверить / догрузить" : "Скачать"}</button>
          </div>`;
        card.querySelector("[data-dl-preset]")?.addEventListener("click", () => startPresetDownload(p.id));
        prWrap.appendChild(card);
      }
    }

    // Discovered local models
    const discWrap = $("mm-discovered-list");
    if (discWrap) {
      discWrap.innerHTML = "";
      const list = cat.discovered_local || [];
      if (!list.length) {
        discWrap.innerHTML = `<div class="mm-row"><span class="mm-row-meta">Пока не найдено базовых моделей в кэше. Скачайте набор выше или укажите свою папку.</span></div>`;
      } else {
        for (const m of list) {
          const isIncomplete = Boolean(m.incomplete || m.cached === false);
          const row = document.createElement("div");
          row.className = "mm-row";
          const statusBadge = isIncomplete
            ? ` <span class="pill" style="font-size:9.8px; padding:1px 6px; color:#f5c56b; border-color:rgba(245,197,107,0.45); background:rgba(245,197,107,0.12);">Неполный кэш (нет весов)</span>`
            : ` <span class="mm-row-meta">${m.size_mb ? `${m.size_mb} МБ` : ""}</span>`;
          const btnLabel = isIncomplete ? "Докачать / выбрать" : "Использовать";
          const btnTitle = isIncomplete ? ' title="Веса ещё не скачаны — догрузятся при первом запуске"' : "";
          row.innerHTML = `
            <div style="min-width:0; flex:1;">
              <div><b>${escapeHtml(m.name)}</b> <span class="pill" style="font-size:9.8px; padding:1px 5px;">${escapeHtml(m.engine_arch.toUpperCase())}</span>${statusBadge}</div>
              <div class="mm-row-meta">${escapeHtml(m.path_or_repo)}</div>
            </div>
            <button class="btn btn-sm" type="button"${btnTitle}>${btnLabel}</button>`;
          row.querySelector("button")?.addEventListener("click", async () => {
            await saveModelProfile({
              name: m.name,
              kind: "local",
              engine_arch: m.engine_arch || "sd15",
              model_path: m.path_or_repo,
              source_type: m.source_type,
              set_active: true,
            });
          });
          discWrap.appendChild(row);
        }
      }
    }

    // Saved profiles
    const profWrap = $("mm-profiles-list");
    if (profWrap) {
      profWrap.innerHTML = "";
      const profs = cat.profiles || [];
      if (!state.activeModelProfileId) {
        const defRow = document.createElement("div");
        defRow.className = "mm-row active";
        defRow.innerHTML = `<div><b>Встроенный SD 1.5 (epiCRealism)</b><div class="mm-row-meta">Используется по умолчанию (стабильно на 8 ГБ VRAM)</div></div><span class="pill ok" style="font-size:10px;">Активно</span>`;
        profWrap.appendChild(defRow);
      }
      if (!profs.length && state.activeModelProfileId) {
        profWrap.innerHTML += `<div class="mm-row"><span class="mm-row-meta">Нет пользовательских профилей</span></div>`;
      }
      for (const p of profs) {
        const isAct = p.id === state.activeModelProfileId;
        const row = document.createElement("div");
        row.className = `mm-row${isAct ? " active" : ""}`;
        const meta = p.kind === "api"
          ? `${p.provider} • ${p.model_name || "default"} • ключ: ${p.has_api_key ? p.api_key_masked : "не задан"}`
          : `${(p.engine_arch || "sd15").toUpperCase()} • ${p.model_path}`;
        row.innerHTML = `
          <div style="min-width:0; flex:1;">
            <div><b>${escapeHtml(p.name)}</b> <span class="pill" style="font-size:9.8px; padding:1px 5px;">${p.kind === "api" ? "API" : "Локально"}</span></div>
            <div class="mm-row-meta">${escapeHtml(meta)}</div>
          </div>
          <div class="inline-row" style="gap:4px;">
            ${isAct ? `<span class="pill ok" style="font-size:10px;">Активно</span>` : `<button class="btn btn-sm" data-act-prof="${escapeHtml(p.id)}" type="button">Выбрать</button>`}
            <button class="btn btn-sm btn-danger" data-del-prof="${escapeHtml(p.id)}" type="button" title="Удалить">×</button>
          </div>`;
        row.querySelector("[data-act-prof]")?.addEventListener("click", () => setActiveModelProfile(p.id));
        row.querySelector("[data-del-prof]")?.addEventListener("click", () => deleteModelProfile(p.id));
        profWrap.appendChild(row);
      }
    }

    updateActiveModelBadges();
    if (cat.download_status?.active && !state.mmPollTimer) {
      startDownloadPolling();
    }
  }

  async function loadModelsCatalog() {
    try {
      const cat = await apiFetch("/api/models/catalog");
      renderModelCatalog(cat);
      return cat;
    } catch (err) {
      showToast(`Не удалось загрузить каталог моделей: ${err.message}`, "error");
      return null;
    }
  }

  function startDownloadPolling() {
    if (state.mmPollTimer) clearInterval(state.mmPollTimer);
    state.mmPollTimer = setInterval(async () => {
      try {
        const resp = await apiFetch("/api/models/download-status");
        renderModelCatalog(resp.catalog);
        if (!resp.download_status?.active) {
          clearInterval(state.mmPollTimer);
          state.mmPollTimer = null;
          if (resp.download_status?.finished_ok) showToast("Загрузка набора моделей завершена!", "ok");
        }
      } catch (_e) { /* retry */ }
    }, 1500);
  }

  async function startPresetDownload(presetId) {
    try {
      const resp = await apiFetch("/api/models/download-preset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ preset_id: presetId }),
      });
      renderDownloadStatus(resp.download_status);
      startDownloadPolling();
    } catch (err) {
      showToast(`Ошибка запуска загрузки: ${err.message}`, "error");
    }
  }

  async function saveModelProfile(payload) {
    try {
      const resp = await apiFetch("/api/models/profiles", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      renderModelCatalog(resp.catalog);
      showToast(`Профиль «${resp.profile.name}» сохранён и выбран`, "ok");
      return resp;
    } catch (err) {
      showToast(`Ошибка сохранения профиля: ${err.message}`, "error");
      return null;
    }
  }

  async function setActiveModelProfile(profileId) {
    try {
      const resp = await apiFetch("/api/models/active", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ profile_id: profileId || "" }),
      });
      renderModelCatalog(resp.catalog);
      showToast(profileId ? "Активная модель переключена" : "Возвращён встроенный SD 1.5 (epiCRealism)", "ok");
    } catch (err) {
      showToast(`Ошибка переключения модели: ${err.message}`, "error");
    }
  }

  async function deleteModelProfile(profileId) {
    try {
      const resp = await apiFetch(`/api/models/profiles/${encodeURIComponent(profileId)}`, { method: "DELETE" });
      renderModelCatalog(resp.catalog);
      showToast("Профиль удалён", "ok");
    } catch (err) {
      showToast(`Ошибка удаления профиля: ${err.message}`, "error");
    }
  }

  function bindModelManagerEvents() {
    $("btn-open-model-manager")?.addEventListener("click", () => openModelManager(false));
    $("btn-sidebar-model-manager")?.addEventListener("click", () => openModelManager(false));
    $("btn-scene3d-model-manager")?.addEventListener("click", () => openModelManager(false));
    $("btn-close-model-manager")?.addEventListener("click", () => closeModelManager(false));
    $("btn-mm-done")?.addEventListener("click", () => closeModelManager(true));
    $("btn-mm-skip")?.addEventListener("click", () => closeModelManager(true));

    document.querySelectorAll(".mm-tab").forEach((btn) => {
      btn.addEventListener("click", () => setMmTab(btn.dataset.mmTab));
    });

    $("btn-mm-pick-cache-dir")?.addEventListener("click", async () => {
      try {
        const res = await apiFetch("/api/pick-folder", { method: "POST" });
        if (!res.cancelled && res.path) $("mm-cache-dir-input").value = res.path;
      } catch (err) { showToast(err.message, "error"); }
    });
    $("btn-mm-apply-cache-dir")?.addEventListener("click", async () => {
      const dir = $("mm-cache-dir-input")?.value.trim();
      if (!dir) return;
      try {
        const resp = await apiFetch("/api/models/cache-dir", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ cache_dir: dir }),
        });
        renderModelCatalog(resp.catalog);
        showToast(`Папка моделей изменена: ${resp.cache_dir_info.cache_dir}`, "ok");
      } catch (err) { showToast(`Не удалось сменить папку: ${err.message}`, "error"); }
    });

    $("btn-mm-pick-scan-dir")?.addEventListener("click", async () => {
      try {
        const res = await apiFetch("/api/pick-folder", { method: "POST" });
        if (!res.cancelled && res.path) $("mm-scan-dir-input").value = res.path;
      } catch (err) { showToast(err.message, "error"); }
    });
    $("btn-mm-scan-dir")?.addEventListener("click", async () => {
      const dir = $("mm-scan-dir-input")?.value.trim();
      if (!dir) return showToast("Укажите папку для сканирования", "error");
      try {
        const resp = await apiFetch("/api/models/scan", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ folder: dir }),
        });
        renderModelCatalog(resp.catalog);
        showToast(`Сканирование завершено: найдено моделей ${resp.discovered_local.length}`, "ok");
      } catch (err) { showToast(`Ошибка сканирования: ${err.message}`, "error"); }
    });

    $("btn-mm-dl-cancel")?.addEventListener("click", async () => {
      try {
        const resp = await apiFetch("/api/models/download-cancel", { method: "POST" });
        renderDownloadStatus(resp.download_status);
      } catch (err) { showToast(err.message, "error"); }
    });

    $("btn-mm-pick-local-file")?.addEventListener("click", async () => {
      try {
        const res = await apiFetch("/api/pick-model-file", { method: "POST" });
        if (!res.cancelled && res.path) {
          $("mm-local-path").value = res.path;
          if (!$("mm-local-name").value.trim()) {
            $("mm-local-name").value = res.path.split(/[\\/]/).pop().replace(/\.(safetensors|ckpt)$/i, "");
          }
        }
      } catch (err) { showToast(err.message, "error"); }
    });
    $("btn-mm-pick-local-dir")?.addEventListener("click", async () => {
      try {
        const res = await apiFetch("/api/pick-folder", { method: "POST" });
        if (!res.cancelled && res.path) {
          $("mm-local-path").value = res.path;
          if (!$("mm-local-name").value.trim()) {
            $("mm-local-name").value = res.path.split(/[\\/]/).pop();
          }
        }
      } catch (err) { showToast(err.message, "error"); }
    });
    $("btn-mm-test-local")?.addEventListener("click", async () => {
      const stEl = $("mm-local-status");
      stEl.className = "mm-inline-status";
      stEl.textContent = "Проверка...";
      try {
        const r = await apiFetch("/api/models/test", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ kind: "local", model_path: $("mm-local-path").value.trim() }),
        });
        stEl.className = `mm-inline-status ${r.ok ? "ok" : "err"}`;
        stEl.textContent = r.message;
      } catch (err) {
        stEl.className = "mm-inline-status err";
        stEl.textContent = err.message;
      }
    });
    $("btn-mm-save-local")?.addEventListener("click", async () => {
      const name = $("mm-local-name").value.trim();
      const model_path = $("mm-local-path").value.trim();
      if (!name || !model_path) return showToast("Заполните название и путь/repo_id модели", "error");
      await saveModelProfile({
        name, kind: "local",
        engine_arch: $("mm-local-arch").value,
        model_path,
        set_active: true,
      });
    });

    $("mm-api-provider")?.addEventListener("change", (e) => {
      const def = MM_API_DEFAULTS[e.target.value] || {};
      if ($("mm-api-url")) $("mm-api-url").value = def.url || "";
      if ($("mm-api-model")) $("mm-api-model").placeholder = def.model || "";
    });
    $("btn-mm-test-api")?.addEventListener("click", async () => {
      const stEl = $("mm-api-status");
      stEl.className = "mm-inline-status";
      stEl.textContent = "Проверка связи...";
      try {
        const r = await apiFetch("/api/models/test", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            kind: "api",
            provider: $("mm-api-provider").value,
            base_url: $("mm-api-url").value.trim(),
            model_name: $("mm-api-model").value.trim(),
            api_key: $("mm-api-key").value.trim(),
          }),
        });
        stEl.className = `mm-inline-status ${r.ok ? "ok" : "err"}`;
        stEl.textContent = r.message;
      } catch (err) {
        stEl.className = "mm-inline-status err";
        stEl.textContent = err.message;
      }
    });
    $("btn-mm-save-api")?.addEventListener("click", async () => {
      const name = $("mm-api-name").value.trim();
      if (!name) return showToast("Введите название API-подключения", "error");
      const saved = await saveModelProfile({
        name, kind: "api",
        provider: $("mm-api-provider").value,
        base_url: $("mm-api-url").value.trim(),
        model_name: $("mm-api-model").value.trim(),
        api_key: $("mm-api-key").value.trim(),
        set_active: true,
      });
      if (saved && $("mm-api-key")) $("mm-api-key").value = "";
    });
    $("btn-mm-use-default")?.addEventListener("click", () => setActiveModelProfile(""));
  }

  async function bootstrap() {
    window.UIKit?.initTheme?.();
    window.UIKit?.initAccent?.();
    window.UIKit?.initTooltips?.();
    window.UIKit?.syncTabIndicator?.();
    window.UIKit?.initCommandPalette?.(buildCommandList);
    window.UIKit?.initStyleSwatchPicker?.(
      $("scene3d-style-select"),
      $("btn-scene3d-style-picker"),
      () => state.styles
    );
    initPassportStripSync();
    syncEngineUiAcrossTabs("init");
    updateRoomInputsLockState();
    updateAreaDisplay();
    await loadHealth();
    await loadStylesCatalog();
    await loadLayoutCatalog();
    await refreshSeedsList();
    await createNewSession();

    const params = new URLSearchParams(window.location.search);
    const qTheme = params.get("theme");
    if (qTheme === "light" || qTheme === "dark") window.UIKit?.setTheme?.(qTheme, false);
    const qAccent = params.get("accent");
    if (qAccent === "emerald" || qAccent === "amber") window.UIKit?.setAccent?.(qAccent, false);
    const qTab = params.get("tab");
    if (qTab && ["setup", "results", "editor", "scene3d", "reports"].includes(qTab)) {
      switchTab(qTab);
    }
    if (params.get("pro") === "1") {
      document.body.classList.add("sidebar-open");
    }
    syncHeaderAndPassport();
    window.UIKit?.syncTabIndicator?.();
    const cat = await loadModelsCatalog();
    if (cat && cat.needs_setup && localStorage.getItem("projectdesign_model_wizard_dismissed") !== "1") {
      openModelManager(true);
    }
  }

  bindEvents();
  bindModelManagerEvents();
  bootstrapPromise = bootstrap();
})();
