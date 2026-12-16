(() => {
  const DEFAULTS = {
    xr: [0, 100],
    yr: [0, 100],
    upscale: 2,
    denoise: 3.0,
    auto_gamma: true,
    gamma: 1.0,
    brightness: 0,
    contrast: 1.0,
    clahe: 2.0,
    deblur: "Richardson-Lucy",
    blur_type: "Motion",
    blur_size: 9.0,
    angle: 0,
    iters: 15,
    balance: 0.05,
    sharpen: 0.5,
    radius: 1.5,
  };

  const state = {
    imageId: null,
    filename: null,
    originalImg: null,
    origWidth: 0,
    origHeight: 0,
    upscale: DEFAULTS.upscale,
    activeView: "tripanel",
    comparePct: 50,
    dragCrop: null,
    toastTimer: null,
  };

  const $ = (id) => document.getElementById(id);

  const els = {
    fileInput: $("file-input"),
    dropzone: $("dropzone"),
    emptyState: $("empty-state"),
    btnDemo: $("btn-demo"),
    btnDemoEmpty: $("btn-demo-empty"),
    btnEnhance: $("btn-enhance"),
    btnDownload: $("btn-download"),
    btnReset: $("btn-reset"),
    btnResetCrop: $("btn-reset-crop"),
    btnRunSweep: $("btn-run-sweep"),
    busyOverlay: $("busy-overlay"),
    busyText: $("busy-text"),
    toast: $("toast"),
    // Controls
    xrMin: $("xr-min"),
    xrMax: $("xr-max"),
    yrMin: $("yr-min"),
    yrMax: $("yr-max"),
    upscaleGroup: $("upscale-group"),
    denoise: $("denoise"),
    autoGamma: $("auto-gamma"),
    gamma: $("gamma"),
    brightness: $("brightness"),
    contrast: $("contrast"),
    deblur: $("deblur"),
    deblurFields: $("deblur-fields"),
    blurType: $("blur-type"),
    blurSize: $("blur-size"),
    angle: $("angle"),
    angleWrap: $("angle-wrap"),
    iters: $("iters"),
    itersWrap: $("iters-wrap"),
    balance: $("balance"),
    balanceWrap: $("balance-wrap"),
    clahe: $("clahe"),
    sharpen: $("sharpen"),
    radius: $("radius"),
    psfCanvas: $("psf-canvas"),
    // Readouts
    valXr: $("val-xr"),
    valYr: $("val-yr"),
    valUpscale: $("val-upscale"),
    valDenoise: $("val-denoise"),
    valGamma: $("val-gamma"),
    valBrightness: $("val-brightness"),
    valContrast: $("val-contrast"),
    valBlurSize: $("val-blur-size"),
    valAngle: $("val-angle"),
    valIters: $("val-iters"),
    valBalance: $("val-balance"),
    valClahe: $("val-clahe"),
    valSharpen: $("val-sharpen"),
    valRadius: $("val-radius"),
    // Telemetry
    metaFile: $("meta-file"),
    metaDims: $("meta-dims"),
    metaBaseSharp: $("meta-base-sharp"),
    metaEnhSharp: $("meta-enh-sharp"),
    metaTime: $("meta-time"),
    origDims: $("orig-dims"),
    panelBaseSharp: $("panel-base-sharp"),
    panelEnhSharp: $("panel-enh-sharp"),
    // Visual canvases & images
    origCanvas: $("original-canvas"),
    baselineImg: $("baseline-img"),
    enhancedImg: $("enhanced-img"),
    cmpBaseline: $("cmp-baseline"),
    cmpEnhanced: $("cmp-enhanced"),
    cmpClip: $("cmp-clip"),
    cmpDivider: $("cmp-divider"),
    cmpStage: $("compare-stage"),
    comparePct: $("compare-pct"),
    // Sweep
    sweepLengths: $("sweep-lengths"),
    sweepAngles: $("sweep-angles"),
    sweepIters: $("sweep-iters"),
    sweepGrid: $("sweep-grid"),
    // Views
    views: {
      tripanel: $("view-tripanel"),
      compare: $("view-compare"),
      sweep: $("view-sweep"),
      guide: $("view-guide"),
    },
  };

  function showToast(msg) {
    els.toast.textContent = msg;
    els.toast.classList.remove("hidden");
    clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => els.toast.classList.add("hidden"), 3400);
  }

  function setBusy(on, label = "Enhancing image…") {
    els.busyText.textContent = label;
    els.busyOverlay.classList.toggle("hidden", !on);
    els.btnEnhance.disabled = on || !state.imageId;
    els.btnRunSweep.disabled = on || !state.imageId;
  }

  function getParams() {
    let x0 = Number(els.xrMin.value);
    let x1 = Number(els.xrMax.value);
    let y0 = Number(els.yrMin.value);
    let y1 = Number(els.yrMax.value);
    if (x0 >= x1) x1 = Math.min(100, x0 + 1);
    if (y0 >= y1) y1 = Math.min(100, y0 + 1);
    return {
      xr: [x0, x1],
      yr: [y0, y1],
      upscale: state.upscale,
      denoise: Number(els.denoise.value),
      auto_gamma: els.autoGamma.checked,
      gamma: Number(els.gamma.value),
      brightness: Number(els.brightness.value),
      contrast: Number(els.contrast.value),
      clahe: Number(els.clahe.value),
      deblur: els.deblur.value,
      blur_type: els.blurType.value,
      blur_size: Number(els.blurSize.value),
      angle: Number(els.angle.value),
      iters: Number(els.iters.value),
      balance: Number(els.balance.value),
      sharpen: Number(els.sharpen.value),
      radius: Number(els.radius.value),
    };
  }

  function applyParams(p) {
    els.xrMin.value = p.xr[0];
    els.xrMax.value = p.xr[1];
    els.yrMin.value = p.yr[0];
    els.yrMax.value = p.yr[1];
    state.upscale = p.upscale;
    els.upscaleGroup.querySelectorAll(".seg-btn").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.upscale) === state.upscale);
    });
    els.denoise.value = p.denoise;
    els.autoGamma.checked = Boolean(p.auto_gamma);
    els.gamma.value = p.gamma;
    els.brightness.value = p.brightness;
    els.contrast.value = p.contrast;
    els.clahe.value = p.clahe;
    els.deblur.value = p.deblur;
    els.blurType.value = p.blur_type;
    els.blurSize.value = p.blur_size;
    els.angle.value = p.angle;
    els.iters.value = p.iters;
    els.balance.value = p.balance;
    els.sharpen.value = p.sharpen;
    els.radius.value = p.radius;
    syncControlUI();
  }

  function syncControlUI() {
    let x0 = Number(els.xrMin.value);
    let x1 = Number(els.xrMax.value);
    if (x0 >= x1) {
      x1 = Math.min(100, x0 + 1);
      els.xrMax.value = x1;
    }
    let y0 = Number(els.yrMin.value);
    let y1 = Number(els.yrMax.value);
    if (y0 >= y1) {
      y1 = Math.min(100, y0 + 1);
      els.yrMax.value = y1;
    }

    els.valXr.textContent = `${x0}% – ${x1}%`;
    els.valYr.textContent = `${y0}% – ${y1}%`;
    els.valUpscale.textContent = `${state.upscale}×`;
    els.valDenoise.textContent = Number(els.denoise.value).toFixed(1);
    els.gamma.disabled = els.autoGamma.checked;
    els.valGamma.textContent = els.autoGamma.checked ? "Auto" : Number(els.gamma.value).toFixed(2);
    els.valBrightness.textContent = Number(els.brightness.value) > 0 ? `+${els.brightness.value}` : `${els.brightness.value}`;
    els.valContrast.textContent = Number(els.contrast.value).toFixed(2);
    els.valBlurSize.textContent = Number(els.blurSize.value).toFixed(1);
    els.valAngle.textContent = `${els.angle.value}°`;
    els.valIters.textContent = `${els.iters.value}`;
    els.valBalance.textContent = Number(els.balance.value).toFixed(3);
    els.valClahe.textContent = Number(els.clahe.value).toFixed(1);
    els.valSharpen.textContent = Number(els.sharpen.value).toFixed(1);
    els.valRadius.textContent = Number(els.radius.value).toFixed(1);

    const method = els.deblur.value;
    els.deblurFields.classList.toggle("hidden", method === "None");
    els.itersWrap.classList.toggle("hidden", method !== "Richardson-Lucy");
    els.balanceWrap.classList.toggle("hidden", method !== "Wiener");
    els.angleWrap.classList.toggle("hidden", els.blurType.value !== "Motion");

    drawPsfPreview();
    drawOriginalOverlay();
  }

  function drawPsfPreview() {
    const ctx = els.psfCanvas.getContext("2d");
    const w = els.psfCanvas.width;
    const h = els.psfCanvas.height;
    ctx.fillStyle = "#0a0b0d";
    ctx.fillRect(0, 0, w, h);

    // Subtle crosshair
    ctx.strokeStyle = "rgba(255,255,255,0.09)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(w / 2, 0); ctx.lineTo(w / 2, h);
    ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2);
    ctx.stroke();

    const type = els.blurType.value;
    const size = Number(els.blurSize.value);
    const angle = Number(els.angle.value) * (Math.PI / 180);
    const cx = w / 2;
    const cy = h / 2;
    const maxR = w * 0.4;
    const norm = Math.min(1, size / 40);

    if (type === "Motion") {
      const half = Math.max(4, norm * maxR);
      const dx = Math.cos(angle) * half;
      const dy = -Math.sin(angle) * half;
      ctx.strokeStyle = "#f2a944";
      ctx.lineWidth = 2.5;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(cx - dx, cy - dy);
      ctx.lineTo(cx + dx, cy + dy);
      ctx.stroke();
    } else if (type === "Gaussian") {
      const r = Math.max(5, norm * maxR);
      const grad = ctx.createRadialGradient(cx, cy, 0, cx, cy, r);
      grad.addColorStop(0, "rgba(242, 169, 68, 1)");
      grad.addColorStop(0.55, "rgba(217, 110, 43, 0.5)");
      grad.addColorStop(1, "rgba(217, 110, 43, 0)");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.fill();
    } else {
      const r = Math.max(4, norm * maxR * 0.9);
      ctx.fillStyle = "rgba(242, 169, 68, 0.85)";
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function drawOriginalOverlay() {
    if (!state.originalImg) return;
    const canvas = els.origCanvas;
    const ctx = canvas.getContext("2d");
    const w = state.origWidth;
    const h = state.origHeight;
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }

    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(state.originalImg, 0, 0, w, h);

    const x0 = (Number(els.xrMin.value) / 100) * w;
    const x1 = (Number(els.xrMax.value) / 100) * w;
    const y0 = (Number(els.yrMin.value) / 100) * h;
    const y1 = (Number(els.yrMax.value) / 100) * h;

    // Dim outside crop region
    ctx.fillStyle = "rgba(0, 0, 0, 0.45)";
    ctx.fillRect(0, 0, w, y0);
    ctx.fillRect(0, y1, w, h - y1);
    ctx.fillRect(0, y0, x0, y1 - y0);
    ctx.fillRect(x1, y0, w - x1, y1 - y0);

    // Crisp red ROI border matching Colab red rectangle
    ctx.strokeStyle = "#e05252";
    ctx.lineWidth = Math.max(2, Math.round(Math.max(w, h) / 260));
    ctx.strokeRect(x0, y0, Math.max(2, x1 - x0), Math.max(2, y1 - y0));
  }

  function setView(viewName) {
    state.activeView = viewName;
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === viewName);
    });

    const showEmpty = !state.imageId && viewName !== "guide";
    els.emptyState.classList.toggle("hidden", !showEmpty);
    Object.entries(els.views).forEach(([k, el]) => {
      el.classList.toggle("hidden", showEmpty || k !== viewName);
    });
  }

  function loadOriginalIntoState(payload) {
    state.imageId = payload.image_id;
    state.filename = payload.filename;
    state.origWidth = payload.width;
    state.origHeight = payload.height;

    els.metaFile.textContent = payload.filename;
    els.origDims.textContent = `${payload.width} × ${payload.height} px`;
    els.btnEnhance.disabled = false;

    const img = new Image();
    img.onload = () => {
      state.originalImg = img;
      if (payload.recommended_params) {
        applyParams(payload.recommended_params);
      } else {
        els.xrMin.value = 0;
        els.xrMax.value = 100;
        els.yrMin.value = 0;
        els.yrMax.value = 100;
        syncControlUI();
      }
      setView("tripanel");
      runEnhance();
    };
    img.src = payload.original_url;
  }

  async function uploadFile(file) {
    if (!file) return;
    setBusy(true, "Uploading image…");
    try {
      const form = new FormData();
      form.append("file", file);
      const res = await fetch("/api/upload", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed");
      loadOriginalIntoState(data);
    } catch (err) {
      showToast(err.message);
      setBusy(false);
    }
  }

  async function loadDemo() {
    setBusy(true, "Generating synthetic forensic plate…");
    try {
      const res = await fetch("/api/demo", { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Could not load demo");
      loadOriginalIntoState(data);
      showToast("Loaded synthetic motion-blurred demo plate.");
    } catch (err) {
      showToast(err.message);
      setBusy(false);
    }
  }

  async function runEnhance() {
    if (!state.imageId) return;
    setBusy(true, "Running forensic enhancement pipeline…");
    try {
      const res = await fetch("/api/enhance", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image_id: state.imageId, params: getParams() }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Enhancement failed");

      els.baselineImg.src = data.baseline_url;
      els.enhancedImg.src = data.enhanced_url;
      els.cmpBaseline.src = data.baseline_url;
      els.cmpEnhanced.src = data.enhanced_url;

      const ratio = data.baseline_sharpness > 0
        ? (data.enhanced_sharpness / data.baseline_sharpness).toFixed(2)
        : "—";

      els.metaDims.textContent = `${data.output_width} × ${data.output_height} px`;
      els.metaBaseSharp.textContent = data.baseline_sharpness.toFixed(0);
      els.metaEnhSharp.textContent = `${data.enhanced_sharpness.toFixed(0)} (${ratio}×)`;
      els.metaTime.textContent = `${data.elapsed_ms.toFixed(0)} ms`;

      els.panelBaseSharp.textContent = `sharpness=${data.baseline_sharpness.toFixed(0)}`;
      els.panelEnhSharp.textContent = `sharpness=${data.enhanced_sharpness.toFixed(0)}`;
      els.btnDownload.disabled = false;
    } catch (err) {
      showToast(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function runSweep() {
    if (!state.imageId) {
      showToast("Upload an image or load the demo first.");
      return;
    }
    const parseNums = (str, fallback) => {
      const nums = str.split(",").map((s) => Number(s.trim())).filter((n) => Number.isFinite(n));
      return nums.length ? nums : fallback;
    };
    const lengths = parseNums(els.sweepLengths.value, [7, 15, 25]);
    const angles = parseNums(els.sweepAngles.value, [0, 45, 90, 135]);
    const iters = Math.max(1, Math.min(60, Number(els.sweepIters.value) || 15));

    setBusy(true, `Running ${lengths.length * angles.length}-tile motion parameter sweep…`);
    try {
      const res = await fetch("/api/sweep", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image_id: state.imageId,
          params: getParams(),
          lengths,
          angles,
          iters,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Motion sweep failed");

      els.sweepGrid.innerHTML = "";
      els.sweepGrid.style.gridTemplateColumns = `repeat(${Math.min(data.lengths.length, 5)}, minmax(180px, 1fr))`;

      data.tiles.forEach((tile) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sweep-tile";
        btn.innerHTML = `
          <img src="${tile.image_url}" alt="Angle ${tile.angle} length ${tile.length}" />
          <div class="sweep-tile-meta">
            <span>angle=${tile.angle}° len=${tile.length}</span>
            <span class="accent-teal">${tile.sharpness.toFixed(0)}</span>
          </div>
        `;
        btn.addEventListener("click", () => {
          els.deblur.value = "Richardson-Lucy";
          els.blurType.value = "Motion";
          els.blurSize.value = tile.length;
          els.angle.value = tile.angle;
          els.iters.value = data.iters;
          syncControlUI();
          setView("tripanel");
          runEnhance();
          showToast(`Applied angle=${tile.angle}°, blur size=${tile.length} px`);
        });
        els.sweepGrid.appendChild(btn);
      });
      showToast(`Sweep finished in ${data.elapsed_ms.toFixed(0)} ms. Click any tile to apply.`);
    } catch (err) {
      showToast(err.message);
    } finally {
      setBusy(false);
    }
  }

  // Interactive drag-to-crop on Original canvas
  function canvasEventToPct(e) {
    const rect = els.origCanvas.getBoundingClientRect();
    const x = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const y = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    return { x: Math.round(x * 100), y: Math.round(y * 100) };
  }

  els.origCanvas.addEventListener("pointerdown", (e) => {
    if (!state.originalImg) return;
    els.origCanvas.setPointerCapture(e.pointerId);
    const pt = canvasEventToPct(e);
    state.dragCrop = { startX: pt.x, startY: pt.y };
  });

  els.origCanvas.addEventListener("pointermove", (e) => {
    if (!state.dragCrop) return;
    const pt = canvasEventToPct(e);
    const x0 = Math.min(state.dragCrop.startX, pt.x);
    const x1 = Math.max(state.dragCrop.startX, pt.x);
    const y0 = Math.min(state.dragCrop.startY, pt.y);
    const y1 = Math.max(state.dragCrop.startY, pt.y);
    if (x1 - x0 >= 2 && y1 - y0 >= 2) {
      els.xrMin.value = x0;
      els.xrMax.value = x1;
      els.yrMin.value = y0;
      els.yrMax.value = y1;
      syncControlUI();
    }
  });

  els.origCanvas.addEventListener("pointerup", () => {
    if (!state.dragCrop) return;
    state.dragCrop = null;
    runEnhance();
  });

  // Split compare drag
  function updateCompare(clientX) {
    const rect = els.cmpStage.getBoundingClientRect();
    const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
    state.comparePct = pct;
    els.cmpClip.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
    els.cmpDivider.style.left = `${pct}%`;
    els.comparePct.textContent = `${Math.round(pct)}%`;
  }

  let draggingCompare = false;
  els.cmpStage.addEventListener("pointerdown", (e) => {
    draggingCompare = true;
    els.cmpStage.setPointerCapture(e.pointerId);
    updateCompare(e.clientX);
  });
  els.cmpStage.addEventListener("pointermove", (e) => {
    if (draggingCompare) updateCompare(e.clientX);
  });
  els.cmpStage.addEventListener("pointerup", () => {
    draggingCompare = false;
  });

  // Event bindings
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => setView(btn.dataset.view));
  });

  els.upscaleGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    state.upscale = Number(btn.dataset.upscale);
    els.upscaleGroup.querySelectorAll(".seg-btn").forEach((b) => {
      b.classList.toggle("active", b === btn);
    });
    syncControlUI();
  });

  [
    els.xrMin, els.xrMax, els.yrMin, els.yrMax,
    els.denoise, els.autoGamma, els.gamma, els.brightness, els.contrast,
    els.deblur, els.blurType, els.blurSize, els.angle, els.iters, els.balance,
    els.clahe, els.sharpen, els.radius,
  ].forEach((input) => {
    input.addEventListener("input", syncControlUI);
    input.addEventListener("change", syncControlUI);
  });

  els.fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) uploadFile(e.target.files[0]);
    e.target.value = "";
  });

  ["dragenter", "dragover"].forEach((ev) => {
    els.dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      els.dropzone.classList.add("drag-over");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    els.dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      els.dropzone.classList.remove("drag-over");
    });
  });
  els.dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) uploadFile(file);
  });

  els.btnDemo.addEventListener("click", loadDemo);
  els.btnDemoEmpty.addEventListener("click", loadDemo);
  els.btnEnhance.addEventListener("click", runEnhance);
  els.btnRunSweep.addEventListener("click", runSweep);

  els.btnDownload.addEventListener("click", () => {
    if (!state.imageId) return;
    window.location.href = `/api/download/${state.imageId}`;
  });

  els.btnReset.addEventListener("click", () => {
    applyParams(DEFAULTS);
    if (state.imageId) runEnhance();
  });

  els.btnResetCrop.addEventListener("click", () => {
    els.xrMin.value = 0;
    els.xrMax.value = 100;
    els.yrMin.value = 0;
    els.yrMax.value = 100;
    syncControlUI();
    if (state.imageId) runEnhance();
  });

  window.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter" && state.imageId) {
      e.preventDefault();
      runEnhance();
    }
  });

  applyParams(DEFAULTS);
})();
