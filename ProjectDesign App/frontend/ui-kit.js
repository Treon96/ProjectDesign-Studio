/* ProjectDesign Studio — Offline Interactive UI Kit (Path 1, zero external deps) */
(() => {
  "use strict";

  const THEME_KEY = "projectdesign_theme";
  const ACCENT_KEY = "projectdesign_accent";

  const LUCIDE_PATHS = {
    sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2m-7.07-14.07 1.41 1.41m11.32 11.32 1.41 1.41M2 12h2m16 0h2m-4.93-7.07-1.41 1.41M6.34 17.66l-1.41 1.41"/>',
    moon: '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>',
    search: '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    command: '<path d="M18 3a3 3 0 0 0-3 3v12a3 3 0 0 0 3 3 3 3 0 0 0 3-3 3 3 0 0 0-3-3H6a3 3 0 0 0-3 3 3 3 0 0 0 3 3 3 3 0 0 0 3-3V6a3 3 0 0 0-3-3 3 3 0 0 0-3 3 3 3 0 0 0 3 3h12a3 3 0 0 0 3-3 3 3 0 0 0-3-3z"/>',
    save: '<path d="M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11l5 5v11a2 2 0 0 1-2 2z"/><polyline points="17 21 17 13 7 13 7 21"/><polyline points="7 3 7 8 15 8"/>',
    folder: '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7z"/>',
    plus: '<path d="M12 5v14M5 12h14"/>',
    settings: '<circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33h.01a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51h.01a1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82v.01a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/>',
    sliders: '<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/>',
    sparkles: '<path d="M12 3l1.9 5.8L20 10.7l-5 4 1.8 6-4.8-3.4-4.8 3.4 1.8-6-5-4 6.1-1.9Z"/>',
    camera: '<rect x="3" y="5" width="18" height="14" rx="2"/><circle cx="12" cy="12" r="3"/>',
    cube: '<path d="M12 2 2 7l10 5 10-5-10-5Z"/><path d="m2 17 10 5 10-5"/><path d="m2 12 10 5 10-5"/>',
    layers: '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/>',
    "file-text": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z"/><path d="M14 2v6h6M8 13h8M8 17h5"/>',
    download: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/>',
    trash: '<polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6m5 0V4a1 1 0 0 1 1-1h2a1 1 0 0 1 1 1v2"/>',
    copy: '<rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>',
    "rotate-cw": '<path d="M21 12a9 9 0 1 1-3-6.7L21 8"/><path d="M21 3v5h-5"/>',
    maximize: '<path d="M8 3H5a2 2 0 0 0-2 2v3m18 0V5a2 2 0 0 0-2-2h-3m0 18h3a2 2 0 0 0 2-2v-3M3 16v3a2 2 0 0 0 2 2h3"/>',
    x: '<path d="M18 6 6 18M6 6l12 12"/>',
    check: '<polyline points="20 6 9 17 4 12"/>',
    "chevron-down": '<polyline points="6 9 12 15 18 9"/>',
    "alert-triangle": '<path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
    info: '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/>',
    terminal: '<polyline points="4 17 10 11 4 5"/><line x1="12" y1="19" x2="20" y2="19"/>',
    cpu: '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/>',
    "refresh-cw": '<path d="M21 2v6h-6M3 12a9 9 0 0 1 15-6.7L21 8M3 22v-6h6M21 12a9 9 0 0 1-15 6.7L3 16"/>',
    eye: '<path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="3"/>',
    wand: '<path d="M15 4V2M15 16v-2M8 9h2M20 9h2M17.8 11.8 19 13M17.8 6.2 19 5M3 21l9-9M12.2 6.2 11 5"/>',
    grid: '<rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/>',
    edit: '<path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z"/>',
    "arrow-left": '<path d="m12 19-7-7 7-7M19 12H5"/>',
    compass: '<circle cx="12" cy="12" r="10"/><polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"/>',
    undo: '<path d="M3 7v6h6"/><path d="M21 17a9 9 0 0 0-9-9 9 9 0 0 0-6 2.3L3 13"/>',
    star: '<polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/>',
    sofa: '<path d="M20 9V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v3"/><path d="M2 11v5a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-5a2 2 0 0 0-4 0v2H6v-2a2 2 0 0 0-4 0Z"/>',
    palette: '<circle cx="13.5" cy="6.5" r=".5"/><circle cx="17.5" cy="10.5" r=".5"/><circle cx="8.5" cy="7.5" r=".5"/><circle cx="6.5" cy="12.5" r=".5"/><path d="M12 2C6.5 2 2 6.5 2 12s4.5 10 10 10c.9 0 1.6-.7 1.6-1.6 0-.4-.2-.8-.4-1.1-.3-.3-.4-.7-.4-1.1 0-.9.7-1.6 1.6-1.6H16c3.3 0 6-2.7 6-6 0-5.2-4.5-8.6-10-8.6Z"/>',
  };

  function icon(name, cls = "") {
    const body = LUCIDE_PATHS[name] || LUCIDE_PATHS.info;
    return `<svg class="ico${cls ? " " + cls : ""}" viewBox="0 0 24 24" aria-hidden="true">${body}</svg>`;
  }

  function escHtml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // ---- Smart Viewport-Aware Floating Positioning (Floating UI flip + shift) ----
  function positionFloating(anchorOrPoint, floatingEl, opts = {}) {
    if (!floatingEl) return;
    const pad = opts.padding ?? 10;
    const gap = opts.gap ?? 6;
    const placement = opts.placement || "bottom-start";
    const vw = window.innerWidth;
    const vh = window.innerHeight;

    let rect;
    if (anchorOrPoint && typeof anchorOrPoint.getBoundingClientRect === "function") {
      rect = anchorOrPoint.getBoundingClientRect();
    } else {
      const px = Number(anchorOrPoint?.x ?? 0);
      const py = Number(anchorOrPoint?.y ?? 0);
      rect = { left: px, right: px, top: py, bottom: py, width: 0, height: 0 };
    }

    floatingEl.style.left = "0px";
    floatingEl.style.top = "0px";
    const fw = floatingEl.offsetWidth || 180;
    const fh = floatingEl.offsetHeight || 40;

    let x = rect.left;
    let y = rect.bottom + gap;

    if (placement === "top") {
      x = rect.left + rect.width * 0.5 - fw * 0.5;
      y = rect.top - fh - gap;
      if (y < pad) y = rect.bottom + gap;
    } else if (placement === "bottom") {
      x = rect.left + rect.width * 0.5 - fw * 0.5;
      y = rect.bottom + gap;
      if (y + fh > vh - pad) y = rect.top - fh - gap;
    } else if (placement === "bottom-end") {
      x = rect.right - fw;
      y = rect.bottom + gap;
      if (y + fh > vh - pad) y = rect.top - fh - gap;
    } else {
      // bottom-start / point
      if (y + fh > vh - pad && rect.top - fh - gap >= pad) {
        y = rect.top - fh - gap;
      }
    }

    // Shift into viewport bounds
    x = Math.max(pad, Math.min(vw - fw - pad, x));
    y = Math.max(pad, Math.min(vh - fh - pad, y));

    floatingEl.style.left = `${Math.round(x)}px`;
    floatingEl.style.top = `${Math.round(y)}px`;
  }

  // ---- Theme Manager (Dark "Тёплый графит" default ↔ Light "Тихая студия") ----
  function getTheme() {
    return document.documentElement.dataset.theme === "light" ? "light" : "dark";
  }

  function _updateThemeButton() {
    const btn = document.getElementById("btn-theme-toggle");
    if (!btn) return;
    const isLight = getTheme() === "light";
    btn.innerHTML = icon(isLight ? "moon" : "sun");
    const tip = isLight ? "Включить тёмную тему (Тёплый графит)" : "Включить светлую тему (Тихая студия)";
    btn.setAttribute("data-tip", tip);
    btn.setAttribute("aria-label", tip);
  }

  function setTheme(mode, animate = true) {
    const next = mode === "light" ? "light" : "dark";
    if (animate) {
      document.documentElement.classList.add("theme-transitioning");
      clearTimeout(setTheme._t);
      setTheme._t = setTimeout(() => document.documentElement.classList.remove("theme-transitioning"), 280);
    }
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem(THEME_KEY, next);
    } catch (_) {}
    const metaTheme = document.querySelector('meta[name="theme-color"]');
    if (metaTheme) metaTheme.setAttribute("content", next === "light" ? "#ECEFF2" : "#0B0E11");
    _updateThemeButton();
    window.dispatchEvent(new CustomEvent("projectdesign:themechange", { detail: { theme: next } }));
  }

  function getAccent() {
    return document.documentElement.dataset.accent === "amber" ? "amber" : "emerald";
  }

  function _syncAccentButtons() {
    const cur = getAccent();
    document.querySelectorAll("[data-accent-pick]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.accentPick === cur);
    });
  }

  function setAccent(accent, animate = true) {
    const next = accent === "amber" ? "amber" : "emerald";
    if (animate) {
      document.documentElement.classList.add("theme-transitioning");
      clearTimeout(setAccent._t);
      setAccent._t = setTimeout(() => document.documentElement.classList.remove("theme-transitioning"), 280);
    }
    document.documentElement.dataset.accent = next;
    try {
      localStorage.setItem(ACCENT_KEY, next);
    } catch (_) {}
    _syncAccentButtons();
    window.dispatchEvent(new CustomEvent("projectdesign:accentchange", { detail: { accent: next } }));
  }

  function initAccent() {
    let saved = "emerald";
    try {
      const v = localStorage.getItem(ACCENT_KEY);
      if (v === "amber" || v === "emerald") saved = v;
    } catch (_) {}
    setAccent(saved, false);
    document.querySelectorAll("[data-accent-pick]").forEach((btn) => {
      btn.addEventListener("click", () => {
        setAccent(btn.dataset.accentPick || "emerald", true);
      });
    });
  }

  function toggleTheme() {
    setTheme(getTheme() === "dark" ? "light" : "dark", true);
  }

  function initTheme() {
    let saved = "dark";
    try {
      const v = localStorage.getItem(THEME_KEY);
      if (v === "light" || v === "dark") saved = v;
    } catch (_) {}
    setTheme(saved, false);
    document.getElementById("btn-theme-toggle")?.addEventListener("click", () => toggleTheme());
  }

  // ---- Sliding Tab Indicator ----
  let _tabObserver = null;
  function syncTabIndicator() {
    const bar = document.querySelector(".tabs-bar");
    if (!bar) return;
    let ind = bar.querySelector(".tab-indicator");
    if (!ind) {
      ind = document.createElement("span");
      ind.className = "tab-indicator";
      ind.setAttribute("aria-hidden", "true");
      bar.prepend(ind);
      if (window.ResizeObserver && !_tabObserver) {
        _tabObserver = new ResizeObserver(() => syncTabIndicator());
        _tabObserver.observe(bar);
      }
      window.addEventListener("resize", () => syncTabIndicator());
    }
    const active = bar.querySelector(".tab-btn.active");
    if (!active) {
      ind.style.opacity = "0";
      return;
    }
    const barRect = bar.getBoundingClientRect();
    const actRect = active.getBoundingClientRect();
    const isVertical = getComputedStyle(bar).flexDirection === "column";
    ind.style.opacity = "1";
    if (isVertical) {
      const top = actRect.top - barRect.top + bar.scrollTop;
      const left = actRect.left - barRect.left;
      ind.style.width = `${Math.round(actRect.width)}px`;
      ind.style.height = `${Math.round(actRect.height)}px`;
      ind.style.transform = `translate3d(${Math.round(left)}px, ${Math.round(top)}px, 0)`;
    } else {
      const left = actRect.left - barRect.left + bar.scrollLeft;
      ind.style.width = `${Math.round(actRect.width)}px`;
      ind.style.height = "";
      ind.style.transform = `translate3d(${Math.round(left)}px, 0, 0)`;
    }
  }

  // ---- Smart Tooltips ----
  let _tipEl = null;
  let _tipTimer = null;
  let _tipAnchor = null;

  function _ensureTipEl() {
    if (_tipEl) return _tipEl;
    _tipEl = document.createElement("div");
    _tipEl.className = "ui-tooltip hidden";
    _tipEl.setAttribute("role", "tooltip");
    document.body.appendChild(_tipEl);
    return _tipEl;
  }

  function hideTooltip() {
    clearTimeout(_tipTimer);
    _tipAnchor = null;
    if (_tipEl) _tipEl.classList.add("hidden");
  }

  function initTooltips() {
    const showFor = (el) => {
      const target = el?.closest?.("[data-tip], button[title], label[title], .palette-share-seg[title]");
      if (!target) return;
      let text = target.getAttribute("data-tip") || "";
      if (!text) {
        const nativeTitle = target.getAttribute("title");
        if (nativeTitle) {
          target.setAttribute("data-tip", nativeTitle);
          target.removeAttribute("title");
          text = nativeTitle;
        }
      }
      if (!text) return;
      clearTimeout(_tipTimer);
      _tipAnchor = target;
      _tipTimer = setTimeout(() => {
        if (_tipAnchor !== target || !target.isConnected) return;
        const tip = _ensureTipEl();
        tip.textContent = target.getAttribute("data-tip") || text;
        tip.classList.remove("hidden");
        positionFloating(target, tip, { placement: "top", gap: 8 });
      }, 360);
    };

    document.addEventListener("pointerenter", (e) => {
      if (e.pointerType === "touch") return;
      showFor(e.target);
    }, true);
    document.addEventListener("pointerleave", (e) => {
      if (e.target === _tipAnchor) hideTooltip();
    }, true);
    document.addEventListener("pointerdown", () => hideTooltip(), true);
    document.addEventListener("scroll", () => hideTooltip(), true);
    document.addEventListener("blur", () => hideTooltip(), true);
  }

  // ---- Context Menu (RMB / long-press) ----
  let _ctxOpen = false;
  function _getCtxEl() {
    let el = document.getElementById("studio-context-menu");
    if (!el) {
      el = document.createElement("div");
      el.id = "studio-context-menu";
      el.className = "ui-ctx-menu hidden";
      el.setAttribute("role", "menu");
      document.body.appendChild(el);
    }
    return el;
  }

  function hideContextMenu() {
    const el = document.getElementById("studio-context-menu");
    if (el) el.classList.add("hidden");
    _ctxOpen = false;
  }

  function showContextMenu(x, y, items) {
    if (!Array.isArray(items) || !items.length) return;
    hideTooltip();
    const el = _getCtxEl();
    el.innerHTML = "";
    for (const it of items) {
      if (!it) continue;
      if (it.separator) {
        const sep = document.createElement("div");
        sep.className = "ui-ctx-sep";
        el.appendChild(sep);
        continue;
      }
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `ui-ctx-item${it.danger ? " danger" : ""}`;
      btn.setAttribute("role", "menuitem");
      btn.innerHTML = `
        <span class="ui-ctx-item-left">${it.icon ? icon(it.icon) : ""}<span>${escHtml(it.label || "")}</span></span>
        ${it.shortcut ? `<kbd class="ui-kbd">${escHtml(it.shortcut)}</kbd>` : ""}
      `;
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        hideContextMenu();
        it.action?.();
      });
      el.appendChild(btn);
    }
    el.classList.remove("hidden");
    positionFloating({ x, y }, el, { placement: "bottom-start", gap: 2 });
    _ctxOpen = true;
  }

  document.addEventListener("pointerdown", (e) => {
    if (!_ctxOpen) return;
    const el = document.getElementById("studio-context-menu");
    if (el && !el.contains(e.target)) hideContextMenu();
  });
  document.addEventListener("scroll", () => { if (_ctxOpen) hideContextMenu(); }, true);
  window.addEventListener("blur", () => hideContextMenu());

  // ---- Command Palette (Ctrl+K) ----
  let _getCommands = () => [];
  let _cmdItems = [];
  let _cmdActiveIdx = 0;

  function _renderCmdList(query) {
    const listEl = document.getElementById("command-palette-list");
    if (!listEl) return;
    const q = String(query || "").trim().toLowerCase();
    const all = (_getCommands() || []).filter(Boolean);
    const filtered = q
      ? all.filter((c) => `${c.group || ""} ${c.label || ""} ${c.keywords || ""}`.toLowerCase().includes(q))
      : all;

    _cmdItems = filtered;
    _cmdActiveIdx = 0;
    listEl.innerHTML = "";
    if (!filtered.length) {
      listEl.innerHTML = `<div class="cmdk-empty">Ничего не найдено по запросу «${escHtml(q)}»</div>`;
      return;
    }

    let lastGroup = null;
    filtered.forEach((cmd, idx) => {
      if (cmd.group && cmd.group !== lastGroup) {
        lastGroup = cmd.group;
        const gt = document.createElement("div");
        gt.className = "cmdk-group-title";
        gt.textContent = cmd.group;
        listEl.appendChild(gt);
      }
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `cmdk-item${idx === _cmdActiveIdx ? " active" : ""}`;
      btn.dataset.cmdIdx = String(idx);
      btn.innerHTML = `
        <span class="cmdk-item-left">${cmd.icon ? icon(cmd.icon) : icon("sparkles")}<span>${escHtml(cmd.label)}</span></span>
        ${cmd.shortcut ? `<kbd class="ui-kbd">${escHtml(cmd.shortcut)}</kbd>` : ""}
      `;
      btn.addEventListener("mouseenter", () => {
        _cmdActiveIdx = idx;
        _updateCmdActive();
      });
      btn.addEventListener("click", () => {
        closeCommandPalette();
        cmd.action?.();
      });
      listEl.appendChild(btn);
    });
  }

  function _updateCmdActive() {
    const listEl = document.getElementById("command-palette-list");
    if (!listEl) return;
    listEl.querySelectorAll(".cmdk-item").forEach((el) => {
      const isAct = Number(el.dataset.cmdIdx) === _cmdActiveIdx;
      el.classList.toggle("active", isAct);
      if (isAct) el.scrollIntoView({ block: "nearest" });
    });
  }

  function openCommandPalette() {
    const modal = document.getElementById("command-palette-modal");
    const input = document.getElementById("command-palette-input");
    if (!modal || !input) return;
    hideContextMenu();
    modal.classList.remove("hidden");
    input.value = "";
    _renderCmdList("");
    setTimeout(() => input.focus(), 20);
  }

  function closeCommandPalette() {
    document.getElementById("command-palette-modal")?.classList.add("hidden");
  }

  function initCommandPalette(getCommandsFn) {
    _getCommands = typeof getCommandsFn === "function" ? getCommandsFn : () => [];
    const modal = document.getElementById("command-palette-modal");
    const input = document.getElementById("command-palette-input");
    document.getElementById("btn-command-palette")?.addEventListener("click", () => openCommandPalette());
    modal?.addEventListener("click", (e) => {
      if (e.target === modal) closeCommandPalette();
    });
    input?.addEventListener("input", (e) => _renderCmdList(e.target.value));
    input?.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        if (_cmdItems.length) {
          _cmdActiveIdx = (_cmdActiveIdx + 1) % _cmdItems.length;
          _updateCmdActive();
        }
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        if (_cmdItems.length) {
          _cmdActiveIdx = (_cmdActiveIdx - 1 + _cmdItems.length) % _cmdItems.length;
          _updateCmdActive();
        }
      } else if (e.key === "Enter") {
        e.preventDefault();
        const picked = _cmdItems[_cmdActiveIdx];
        if (picked) {
          closeCommandPalette();
          picked.action?.();
        }
      } else if (e.key === "Escape") {
        closeCommandPalette();
      }
    });

    window.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        if (modal && !modal.classList.contains("hidden")) closeCommandPalette();
        else openCommandPalette();
      } else if (e.key === "Escape") {
        hideContextMenu();
        closeCommandPalette();
        closeStylePicker();
      }
    });
  }

  // ---- Custom Style Swatch Picker Popover (3D Studio) ----
  let _pickerEl = null;
  let _pickerAnchor = null;
  let _pickerSelect = null;
  let _pickerGetStyles = () => [];

  function closeStylePicker() {
    if (_pickerEl) _pickerEl.classList.add("hidden");
  }

  function _syncPickerTrigger() {
    if (!_pickerAnchor || !_pickerSelect) return;
    const styles = _pickerGetStyles() || [];
    const val = _pickerSelect.value || "";
    const found = styles.find((s) => s.name === val);
    const colors = Array.isArray(found?.colors) ? found.colors.slice(0, 4) : [];
    const dots = colors.map((c) => `<i style="background:${escHtml(c.hex || "#888")}"></i>`).join("");
    _pickerAnchor.innerHTML = `
      <span class="style-picker-trigger-left">
        ${dots ? `<span class="style-picker-dots">${dots}</span>` : ""}
        <span class="style-picker-trigger-name">${escHtml(val || "Выберите стиль")}</span>
      </span>
      ${icon("chevron-down")}
    `;
  }

  function _renderPickerOptions(query) {
    if (!_pickerEl || !_pickerSelect) return;
    const listEl = _pickerEl.querySelector(".style-picker-list");
    if (!listEl) return;
    const q = String(query || "").trim().toLowerCase();
    const styles = _pickerGetStyles() || [];
    const currentVal = _pickerSelect.value;
    const filtered = q
      ? styles.filter((s) => `${s.name || ""} ${s.desc || ""}`.toLowerCase().includes(q))
      : styles;
    listEl.innerHTML = "";
    if (!filtered.length) {
      listEl.innerHTML = `<div class="cmdk-empty" style="padding:12px;">Стиль не найден</div>`;
      return;
    }
    for (const st of filtered) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `style-picker-option${st.name === currentVal ? " selected" : ""}`;
      const dots = (st.colors || []).slice(0, 4).map((c) => `<i style="background:${escHtml(c.hex || "#888")}"></i>`).join("");
      btn.innerHTML = `
        <span class="style-picker-option-meta">
          <span class="style-picker-option-name">${escHtml(st.name)}</span>
          <span class="style-picker-option-desc">${escHtml(st.desc || "")}</span>
        </span>
        <span class="style-picker-dots">${dots}</span>
      `;
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        _pickerSelect.value = st.name;
        _pickerSelect.dispatchEvent(new Event("change", { bubbles: true }));
        _syncPickerTrigger();
        closeStylePicker();
      });
      listEl.appendChild(btn);
    }
  }

  function initStyleSwatchPicker(selectEl, triggerBtnEl, getStylesFn) {
    if (!selectEl || !triggerBtnEl) return;
    _pickerSelect = selectEl;
    _pickerAnchor = triggerBtnEl;
    _pickerGetStyles = typeof getStylesFn === "function" ? getStylesFn : () => [];

    if (!_pickerEl) {
      _pickerEl = document.createElement("div");
      _pickerEl.className = "style-picker-popover hidden";
      _pickerEl.innerHTML = `
        <div class="style-picker-search">
          <input type="text" placeholder="Поиск стиля..." autocomplete="off" />
        </div>
        <div class="style-picker-list"></div>
      `;
      document.body.appendChild(_pickerEl);
      const searchInp = _pickerEl.querySelector("input");
      searchInp?.addEventListener("input", (e) => _renderPickerOptions(e.target.value));
      document.addEventListener("pointerdown", (e) => {
        if (!_pickerEl || _pickerEl.classList.contains("hidden")) return;
        if (!_pickerEl.contains(e.target) && !_pickerAnchor.contains(e.target)) closeStylePicker();
      });
    }

    selectEl.addEventListener("change", () => _syncPickerTrigger());
    triggerBtnEl.addEventListener("click", (ev) => {
      ev.stopPropagation();
      if (!_pickerEl.classList.contains("hidden")) {
        closeStylePicker();
        return;
      }
      const searchInp = _pickerEl.querySelector("input");
      if (searchInp) searchInp.value = "";
      _renderPickerOptions("");
      _pickerEl.classList.remove("hidden");
      positionFloating(triggerBtnEl, _pickerEl, { placement: "bottom-start", gap: 6 });
      setTimeout(() => searchInp?.focus(), 20);
    });
    _syncPickerTrigger();
  }

  window.UIKit = {
    icon,
    positionFloating,
    initTheme,
    setTheme,
    toggleTheme,
    getTheme,
    initAccent,
    setAccent,
    getAccent,
    syncTabIndicator,
    initTooltips,
    hideTooltip,
    showContextMenu,
    hideContextMenu,
    initCommandPalette,
    openCommandPalette,
    closeCommandPalette,
    initStyleSwatchPicker,
    syncStylePicker: _syncPickerTrigger,
    closeStylePicker,
  };
})();
