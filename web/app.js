/* Coverslip zero-build frontend: sample gallery with modality filters, upload/analysis,
 * overlay views, CSV/PNG export, human feedback, and SQL telemetry dashboard. */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const state = {
    models: [],
    samples: [],
    sampleFilter: "all",
    selectedSample: null,
    currentFile: null,
    originalDataUrl: "",
    result: null,
    view: "instance",
    sortKey: "cell_id",
    sortDir: 1,
  };

  const pngDataUrl = (b64) => `data:image/png;base64,${b64}`;
  const fmt = (v, digits = 2) => (v === null || v === undefined ? "—" : Number(v).toFixed(digits));
  const esc = (str) =>
    String(str)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");

  function setStatus(el, message, kind = "") {
    if (!el) return;
    el.textContent = message;
    el.className = `status-text ${kind}`;
  }

  function updateSliderTrack(input) {
    const min = Number(input.min);
    const max = Number(input.max);
    const val = Number(input.value);
    const pct = max > min ? ((val - min) / (max - min)) * 100 : 0;
    input.style.setProperty("--pct", `${pct}%`);
  }

  // ------------------------------------------------------------------ health
  async function refreshHealth() {
    const el = $("readyStatus");
    try {
      const resp = await fetch("/readyz");
      if (resp.ok) {
        el.textContent = "Ready";
        el.className = "status-pill status-ready";
      } else {
        el.textContent = "Not Ready";
        el.className = "status-pill status-down";
      }
    } catch (_err) {
      el.textContent = "Offline";
      el.className = "status-pill status-down";
    }
  }

  // ------------------------------------------------------------------ models
  async function loadModels() {
    try {
      const resp = await fetch("/api/v1/models");
      state.models = await resp.json();
    } catch (_err) {
      state.models = [];
    }
    const select = $("modelSelect");
    select.innerHTML = "";
    state.models.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m.model_id;
      opt.textContent = `${m.display_name} · ${m.runtime}`;
      select.appendChild(opt);
    });
    updateModelMeta();
  }

  function updateModelMeta() {
    const selected = state.models.find((m) => m.model_id === $("modelSelect").value);
    const el = $("modelMeta");
    if (!selected) {
      el.innerHTML = '<span class="meta-chip">No model loaded</span>';
      return;
    }
    const metrics = selected.extra && selected.extra.training_val_metrics;
    const chips = [
      `<span class="meta-chip">${esc(selected.version)}</span>`,
      `<span class="meta-chip">${selected.input_size[0]}×${selected.input_size[1]}</span>`,
      `<span class="meta-chip">${esc(selected.runtime)}</span>`,
    ];
    if (metrics && metrics.dice !== undefined) {
      chips.push(
        `<span class="meta-chip strong">val Dice ${Number(metrics.dice).toFixed(3)}</span>`
      );
    }
    el.innerHTML = chips.join("");
    el.title = selected.description || "";
  }

  // ------------------------------------------------------------------ samples
  const splitLabel = (split) => {
    const value = String(split || "").toLowerCase();
    if (value === "train") return "Train";
    if (value === "val" || value === "validation") return "Val";
    if (value === "test") return "Test";
    if (value === "ood") return "OOD";
    return value ? value.toUpperCase() : "";
  };

  function matchesSampleFilter(sample, filter) {
    if (filter === "all") return true;
    const mod = String(sample.modality || "").toLowerCase();
    const label = String(sample.label || "").toLowerCase();
    const split = String(sample.split || "").toLowerCase();
    if (filter === "synthetic") return mod.includes("synthetic") || split === "ood" || label.includes("synthetic");
    return mod.includes(filter) || label.includes(filter);
  }

  function renderSamples() {
    const strip = $("sampleStrip");
    strip.innerHTML = "";
    const filtered = state.samples.filter((s) => matchesSampleFilter(s, state.sampleFilter));
    $("sampleHint").textContent = state.samples.length
      ? `${filtered.length} of ${state.samples.length} microscopy samples · click any card to analyze instantly`
      : "No built-in samples available";

    filtered.forEach((s) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-card";
      if (state.selectedSample === s.name) btn.classList.add("selected");
      btn.title = s.description || s.label;
      btn.dataset.name = s.name;

      const thumbWrap = document.createElement("div");
      thumbWrap.className = "sample-thumb-wrap";
      const img = document.createElement("img");
      img.src = s.url;
      img.alt = s.label;
      img.loading = "lazy";
      thumbWrap.appendChild(img);

      const body = document.createElement("div");
      body.className = "sample-card-body";
      const label = document.createElement("span");
      label.className = "sample-card-label";
      label.textContent = s.label;
      const badges = document.createElement("div");
      badges.className = "sample-card-badges";
      if (s.modality) {
        const b = document.createElement("span");
        b.className = "badge modality";
        b.textContent = s.modality;
        badges.appendChild(b);
      }
      const split = String(s.split || "").toLowerCase();
      if (split) {
        const b = document.createElement("span");
        b.className = `badge split-${split === "validation" ? "val" : split}`;
        b.textContent = splitLabel(split);
        badges.appendChild(b);
      }
      body.append(label, badges);
      btn.append(thumbWrap, body);
      btn.addEventListener("click", () => loadSample(s, btn));
      strip.appendChild(btn);
    });
  }

  async function loadSamples() {
    try {
      const resp = await fetch("/api/v1/samples");
      state.samples = await resp.json();
    } catch (_err) {
      state.samples = [];
    }
    renderSamples();
  }

  async function loadSample(sample, cardEl) {
    document.querySelectorAll(".sample-card").forEach((c) => c.classList.remove("selected"));
    if (cardEl) cardEl.classList.add("selected");
    state.selectedSample = sample.name;
    $("fileNameHint").textContent = sample.label;
    setStatus($("runStatus"), `Loading sample: ${sample.label}…`);
    const resp = await fetch(sample.url);
    const blob = await resp.blob();
    const file = new File([blob], sample.name, { type: blob.type || "image/png" });
    await setCurrentFile(file, true);
  }

  // ------------------------------------------------------------------ file input
  async function setCurrentFile(file, autoRun = false) {
    if (!file) return;
    state.currentFile = file;
    state.originalDataUrl = await fileToDataUrl(file);
    state.result = null;
    $("fileNameHint").textContent = `${file.name} (${(file.size / 1024).toFixed(0)} KB)`;
    $("runBtn").disabled = false;
    $("exportPngBtn").disabled = true;
    $("exportCsvBtn").disabled = true;
    $("feedbackSubmit").disabled = true;
    $("warningsBox").classList.add("hidden");
    renderCanvas();
    if (autoRun) await runPredict();
  }

  function fileToDataUrl(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.onerror = () => reject(new Error("Unable to read the local file."));
      reader.readAsDataURL(file);
    });
  }

  // ------------------------------------------------------------------ predict
  async function runPredict() {
    if (!state.currentFile) return;
    const btn = $("runBtn");
    const btnLabel = $("runBtnLabel");
    btn.disabled = true;
    btnLabel.textContent = "Analyzing…";
    setStatus($("runStatus"), "Running ONNX inference in worker thread…");
    const form = new FormData();
    form.append("file", state.currentFile, state.currentFile.name || "upload.png");
    form.append("model_id", $("modelSelect").value);
    form.append("mask_threshold", $("maskThreshold").value);
    form.append("peak_threshold", $("peakThreshold").value);
    form.append("min_cell_area", $("minCellArea").value);

    try {
      const resp = await fetch("/api/v1/predict", { method: "POST", body: form });
      if (!resp.ok) {
        let detail = `HTTP ${resp.status}`;
        try {
          const body = await resp.json();
          detail = body.detail || detail;
        } catch (_e) { /* ignore non-JSON errors */ }
        throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
      }
      const result = await resp.json();
      state.result = result;
      renderResult(result);
      setStatus(
        $("runStatus"),
        `Done — detected ${result.summary.cell_count} cell${result.summary.cell_count === 1 ? "" : "s"}`,
        "ok"
      );
    } catch (err) {
      setStatus($("runStatus"), `Analysis failed: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
      btnLabel.textContent = "Analyze Image";
    }
  }

  function renderResult(result) {
    const s = result.summary;
    $("metricCellCount").textContent = s.cell_count;
    $("metricMeanArea").textContent = fmt(s.mean_area_px, 1);
    $("metricMeanCircularity").textContent = fmt(s.mean_circularity, 3);
    $("metricConfidence").textContent = fmt(result.confidence_mean, 3);
    $("metricUncertainty").textContent = fmt(result.uncertainty_mean, 3);
    $("metricForeground").textContent = `${fmt(s.foreground_ratio * 100, 1)}%`;

    const t = result.timings_ms;
    $("timingSummary").innerHTML = [
      `<span class="timing-chip">pre ${fmt(t.preprocess, 1)}ms</span>`,
      `<span class="timing-chip">infer ${fmt(t.inference, 1)}ms</span>`,
      `<span class="timing-chip">post ${fmt(t.postprocess, 1)}ms</span>`,
      `<span class="timing-chip total">total ${fmt(t.total, 1)}ms</span>`,
    ].join("");

    $("canvasSubtitle").textContent =
      `${result.model_id} · ${s.image_width}×${s.image_height}px · ${s.cell_count} cells`;

    const warnings = $("warningsBox");
    if (result.warnings && result.warnings.length) {
      warnings.innerHTML = result.warnings.map((w) => `<div>⚠ ${esc(w)}</div>`).join("");
      warnings.classList.remove("hidden");
    } else {
      warnings.classList.add("hidden");
    }

    $("exportPngBtn").disabled = false;
    $("exportCsvBtn").disabled = s.cells.length === 0;
    $("feedbackSubmit").disabled = false;
    $("feedbackStatus").textContent = "";
    renderCellTable();
    renderCanvas();
  }

  function renderCellTable() {
    const tbody = $("cellTableBody");
    if (!state.result) {
      tbody.innerHTML = '<tr><td colspan="6" class="empty-cell">No analysis yet</td></tr>';
      return;
    }
    const cells = [...state.result.summary.cells];
    const key = state.sortKey;
    cells.sort((a, b) => (Number(a[key]) - Number(b[key])) * state.sortDir);
    if (!cells.length) {
      tbody.innerHTML =
        '<tr><td colspan="6" class="empty-cell">No cells detected — try lowering the thresholds</td></tr>';
      return;
    }
    tbody.innerHTML = cells
      .map(
        (c) => `<tr>
          <td>${c.cell_id}</td>
          <td>${c.area_px}</td>
          <td>${fmt(c.centroid_x, 1)}</td>
          <td>${fmt(c.centroid_y, 1)}</td>
          <td>${fmt(c.circularity, 3)}</td>
          <td>${fmt(c.mean_confidence, 3)}</td>
        </tr>`
      )
      .join("");
  }

  function renderCanvas() {
    const stage = $("canvasStage");
    const result = state.result;
    if (!result) {
      if (state.originalDataUrl) {
        stage.innerHTML = "";
        const img = document.createElement("img");
        img.src = state.originalDataUrl;
        img.alt = "Selected microscopy image";
        stage.appendChild(img);
        $("canvasSubtitle").textContent = "Preview ready — running analysis…";
      } else {
        stage.innerHTML = `
          <div class="empty-state">
            <svg class="empty-reticle" viewBox="0 0 80 80" fill="none" aria-hidden="true">
              <path d="M14 28v-8a6 6 0 0 1 6-6h8M52 14h8a6 6 0 0 1 6 6v8M66 52v8a6 6 0 0 1-6 6h-8M28 66h-8a6 6 0 0 1-6-6v-8" stroke="currentColor" stroke-width="2" stroke-linecap="round" opacity="0.58" />
              <circle cx="34" cy="37" r="13" stroke="currentColor" stroke-width="1.6" opacity="0.65" />
              <circle cx="48" cy="46" r="9.5" stroke="#38bdf8" stroke-width="1.6" opacity="0.55" />
              <circle cx="34" cy="37" r="2.2" fill="currentColor" opacity="0.8" />
              <circle cx="48" cy="46" r="1.8" fill="#38bdf8" opacity="0.8" />
            </svg>
            <p class="empty-title">Ready for microscopy analysis</p>
            <p class="hint">Pick any sample from the gallery above or upload your own image. ONNX Runtime executes in a bounded worker thread so the async API stays responsive.</p>
          </div>`;
        $("canvasSubtitle").textContent = "Select a sample or upload an image to begin";
      }
      return;
    }
    const overlay = {
      original: state.originalDataUrl,
      instance: pngDataUrl(result.overlays.instance_overlay_png),
      mask: pngDataUrl(result.overlays.mask_overlay_png),
      uncertainty: pngDataUrl(result.overlays.uncertainty_heatmap_png),
    };
    stage.innerHTML = "";
    if (state.view === "side") {
      const grid = document.createElement("div");
      grid.className = "side-by-side";
      const pairs = [
        ["Original Image", overlay.original],
        ["Instance Contours + IDs", overlay.instance],
      ];
      pairs.forEach(([caption, src]) => {
        const fig = document.createElement("figure");
        const img = document.createElement("img");
        img.src = src;
        img.alt = caption;
        const cap = document.createElement("figcaption");
        cap.textContent = caption;
        fig.append(img, cap);
        grid.appendChild(fig);
      });
      stage.appendChild(grid);
    } else {
      const img = document.createElement("img");
      img.src = overlay[state.view] || overlay.instance;
      img.alt = state.view;
      stage.appendChild(img);
    }
  }

  // ------------------------------------------------------------------ exports
  function downloadDataUrl(url, filename) {
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  function exportPng() {
    if (!state.result) return;
    downloadDataUrl(pngDataUrl(state.result.overlays.instance_overlay_png), "coverslip_overlay.png");
  }

  function exportCsv() {
    if (!state.result) return;
    const cells = state.result.summary.cells;
    const header = [
      "cell_id", "area_px", "centroid_x", "centroid_y", "circularity", "mean_confidence",
    ];
    const lines = [header.join(",")];
    cells.forEach((c) => {
      lines.push(
        [c.cell_id, c.area_px, c.centroid_x, c.centroid_y, c.circularity, c.mean_confidence].join(",")
      );
    });
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    downloadDataUrl(url, "coverslip_cells.csv");
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  // ------------------------------------------------------------------ feedback
  async function submitFeedback(event) {
    event.preventDefault();
    if (!state.result) return;
    const countRaw = $("feedbackCount").value;
    const body = {
      inference_id: state.result.inference_id,
      corrected_count: countRaw === "" ? null : Number(countRaw),
      rating: Number($("feedbackRating").value) || null,
      comment: $("feedbackComment").value || null,
    };
    try {
      const resp = await fetch("/api/v1/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${resp.status}`);
      }
      setStatus($("feedbackStatus"), "Feedback saved — open SQL Telemetry to view online MAE.", "ok");
    } catch (err) {
      setStatus($("feedbackStatus"), `Submission failed: ${err.message}`, "error");
    }
  }

  // ------------------------------------------------------------------ dashboard
  async function refreshAnalytics() {
    let data;
    try {
      const resp = await fetch("/api/v1/analytics/summary");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      data = await resp.json();
    } catch (_err) {
      $("analyticsTotal").textContent = "—";
      return;
    }
    $("analyticsTotal").textContent = data.totals.total_requests;
    $("analyticsFeedbackCount").textContent = data.feedback.feedback_count;
    $("analyticsMae").textContent = fmt(data.feedback.online_counting_mae, 2);
    $("analyticsRating").textContent = fmt(data.feedback.mean_rating, 2);

    const modelsBody = $("analyticsModelsBody");
    modelsBody.innerHTML = data.by_model.length
      ? data.by_model
          .map(
            (m) => `<tr>
              <td>${esc(m.model_id)}</td>
              <td>${m.total_requests}</td>
              <td>${fmt(m.success_rate * 100, 1)}%</td>
              <td>${fmt(m.avg_total_ms, 1)} ms</td>
              <td>${fmt(m.p50_total_ms, 1)} ms</td>
              <td>${fmt(m.p95_total_ms, 1)} ms</td>
              <td>${fmt(m.p50_inference_ms, 1)} ms</td>
              <td>${fmt(m.p95_inference_ms, 1)} ms</td>
              <td>${fmt(m.avg_confidence, 3)}</td>
              <td>${fmt(m.avg_uncertainty, 3)}</td>
            </tr>`
          )
          .join("")
      : '<tr><td colspan="10" class="empty-cell">No inference data yet</td></tr>';

    const trend = $("analyticsTrend");
    trend.innerHTML = data.confidence_trend.length
      ? data.confidence_trend
          .map((p) => {
            const confH = Math.max(4, Math.min(64, Math.round(Number(p.avg_confidence || 0) * 64)));
            const uncH = Math.max(4, Math.min(64, Math.round(Number(p.avg_uncertainty || 0) * 64)));
            return `<div class="trend-col" title="${esc(p.bucket)} · ${p.request_count} req · conf ${fmt(p.avg_confidence, 3)} · unc ${fmt(p.avg_uncertainty, 3)}">
              <div class="trend-bars-track">
                <div class="trend-bar-conf" style="height:${confH}px"></div>
                <div class="trend-bar-unc" style="height:${uncH}px"></div>
              </div>
              <div class="trend-col-meta">
                <strong>${fmt(p.avg_confidence, 2)}</strong>
                <div>${p.request_count} req</div>
                <div>${esc(String(p.bucket).slice(11, 16) || p.bucket)}</div>
              </div>
            </div>`;
          })
          .join("")
      : '<span class="hint">No trend data yet</span>';

    const recentBody = $("recentTableBody");
    recentBody.innerHTML = data.recent_inferences.length
      ? data.recent_inferences
          .map((r) => {
            const ok = String(r.status).toLowerCase() === "ok" || String(r.status).toLowerCase() === "success";
            const pillClass = ok ? "ok" : "err";
            return `<tr>
              <td>${esc(r.created_at.replace("T", " ").slice(0, 19))}</td>
              <td>${esc(r.model_id)}</td>
              <td>${r.image_width}×${r.image_height}</td>
              <td>${r.object_count}</td>
              <td>${fmt(r.confidence_mean, 3)}</td>
              <td>${fmt(r.uncertainty_mean, 3)}</td>
              <td>${fmt(r.latency_total_ms, 1)} ms</td>
              <td><span class="cell-status-pill ${pillClass}">${esc(r.status)}</span></td>
            </tr>`;
          })
          .join("")
      : '<tr><td colspan="8" class="empty-cell">No inference data yet</td></tr>';
  }

  // ------------------------------------------------------------------ wiring
  function bindTabs() {
    document.querySelectorAll(".tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        const target = tab.dataset.tab;
        document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t === tab));
        $("workbenchPanel").classList.toggle("active", target === "workbench");
        $("dashboardPanel").classList.toggle("active", target === "dashboard");
        if (target === "dashboard") refreshAnalytics();
      });
    });
  }

  function bindSampleFilters() {
    document.querySelectorAll(".filter-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        state.sampleFilter = pill.dataset.filter;
        document.querySelectorAll(".filter-pill").forEach((p) => p.classList.toggle("active", p === pill));
        renderSamples();
      });
    });
  }

  function bindSliders() {
    const mask = $("maskThreshold");
    const peak = $("peakThreshold");
    const area = $("minCellArea");
    [mask, peak, area].forEach(updateSliderTrack);

    mask.addEventListener("input", () => {
      $("maskThresholdValue").textContent = Number(mask.value).toFixed(2);
      updateSliderTrack(mask);
    });
    peak.addEventListener("input", () => {
      $("peakThresholdValue").textContent = Number(peak.value).toFixed(2);
      updateSliderTrack(peak);
    });
    area.addEventListener("input", () => {
      $("minCellAreaValue").textContent = area.value;
      updateSliderTrack(area);
    });
    [mask, peak, area].forEach((el) => {
      el.addEventListener("change", () => {
        if (state.result) runPredict();
      });
    });
  }

  function bindViews() {
    document.querySelectorAll(".view-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.view = btn.dataset.view;
        document.querySelectorAll(".view-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderCanvas();
      });
    });
  }

  function bindUpload() {
    const drop = $("dropZone");
    const input = $("fileInput");
    input.addEventListener("change", () => {
      if (input.files && input.files[0]) {
        state.selectedSample = null;
        document.querySelectorAll(".sample-card").forEach((c) => c.classList.remove("selected"));
        setCurrentFile(input.files[0], true);
      }
    });
    ["dragenter", "dragover"].forEach((evt) =>
      drop.addEventListener(evt, (e) => {
        e.preventDefault();
        drop.classList.add("dragging");
      })
    );
    ["dragleave", "drop"].forEach((evt) =>
      drop.addEventListener(evt, (e) => {
        e.preventDefault();
        drop.classList.remove("dragging");
      })
    );
    drop.addEventListener("drop", (e) => {
      const file = e.dataTransfer.files && e.dataTransfer.files[0];
      if (file) {
        state.selectedSample = null;
        document.querySelectorAll(".sample-card").forEach((c) => c.classList.remove("selected"));
        setCurrentFile(file, true);
      }
    });
  }

  function bindTableSort() {
    document.querySelectorAll(".sortable-table th[data-sort]").forEach((th) => {
      th.addEventListener("click", () => {
        const key = th.dataset.sort;
        if (state.sortKey === key) state.sortDir *= -1;
        else {
          state.sortKey = key;
          state.sortDir = 1;
        }
        document.querySelectorAll(".sortable-table th[data-sort]").forEach((el) => {
          el.classList.remove("sort-asc", "sort-desc");
        });
        th.classList.add(state.sortDir === 1 ? "sort-asc" : "sort-desc");
        renderCellTable();
      });
    });
  }

  document.addEventListener("DOMContentLoaded", async () => {
    bindTabs();
    bindSampleFilters();
    bindSliders();
    bindViews();
    bindUpload();
    bindTableSort();
    $("runBtn").addEventListener("click", runPredict);
    $("exportPngBtn").addEventListener("click", exportPng);
    $("exportCsvBtn").addEventListener("click", exportCsv);
    $("feedbackForm").addEventListener("submit", submitFeedback);
    $("modelSelect").addEventListener("change", updateModelMeta);
    $("refreshAnalyticsBtn").addEventListener("click", refreshAnalytics);

    await Promise.all([refreshHealth(), loadModels(), loadSamples()]);
    setInterval(refreshHealth, 15000);
  });
})();
