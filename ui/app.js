const state = {
  overview: null,
  uploadedFile: null, // { filename, data_b64 }
  sampleMeta: null,
  result: null,
  jobTimer: null,
  activeJobId: null,
};

function toast(msg, isError = false) {
  const wrap = document.getElementById("toasts");
  const el = document.createElement("div");
  el.className = "toast" + (isError ? " err" : "");
  el.textContent = msg;
  wrap.appendChild(el);
  setTimeout(() => el.remove(), 4000);
}

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json();
  if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function loadImg(src) {
  return new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.onerror = reject;
    im.src = src;
  });
}

async function drawOnCanvas(canvasId, baseB64, overlayB64 = null, alpha = 0.55) {
  const c = document.getElementById(canvasId);
  if (!baseB64) return;
  const base = await loadImg(baseB64);
  c.width = base.width;
  c.height = base.height;
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  ctx.drawImage(base, 0, 0);
  if (overlayB64) {
    const ov = await loadImg(overlayB64);
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.drawImage(ov, 0, 0);
    ctx.restore();
  }
  return ctx;
}

function drawPolyline(ctx, pts, color, open = true) {
  if (!ctx || !pts || pts.length < 2) return;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  ctx.moveTo(pts[0][0], pts[0][1]);
  for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
  if (!open) ctx.closePath();
  ctx.stroke();
  ctx.restore();
}

function fillSelect(id, options, emptyText = "(none)") {
  const sel = document.getElementById(id);
  const prev = sel.value;
  sel.innerHTML = "";
  if (!options.length) {
    const o = document.createElement("option");
    o.value = "";
    o.textContent = emptyText;
    sel.appendChild(o);
    return;
  }
  for (const opt of options) {
    const o = document.createElement("option");
    o.value = opt.value ?? opt;
    o.textContent = opt.label ?? opt;
    sel.appendChild(o);
  }
  if (prev && [...sel.options].some((o) => o.value === prev)) sel.value = prev;
}

async function refreshOverview() {
  const ov = await api("/api/overview");
  state.overview = ov;

  const ckpts = ov.checkpoints || [];
  document.getElementById("env-pill").textContent =
    `${ov.environment.device.toUpperCase()} · ${ckpts.length} model${ckpts.length === 1 ? "" : "s"}`;

  const ckptOpts = ckpts.map((c) => ({
    value: c.path,
    label: `${c.path} (${c.task || "?"}, dice ${c.val_dice ?? "?"})`,
  }));

  const mSel = document.getElementById("model-ckpt");
  const prevM = mSel.value;
  mSel.innerHTML = `<option value="">No model — CGBPE Enhancement Only</option>`;
  for (const o of ckptOpts) {
    const el = document.createElement("option");
    el.value = o.value;
    el.textContent = o.label;
    mSel.appendChild(el);
  }
  if (prevM && [...mSel.options].some((o) => o.value === prevM)) mSel.value = prevM;
  else if (ckptOpts.length) mSel.value = ckptOpts[0].value;

  fillSelect("pl-ckpt", ckptOpts, "Train a model in Step 2 first");
  fillSelect("pl-cmp-select", ov.comparisons || [], "No saved comparisons");
  updateJobsUI(ov.jobs || []);
}

async function loadSampleDropdown() {
  const ds = document.getElementById("sample-dataset").value;
  const res = await api(`/api/cases?dataset=${encodeURIComponent(ds)}&limit=40&offset=0`);
  fillSelect(
    "sample-case",
    res.cases.map((c) => ({ value: c.case_id, label: c.split ? `${c.case_id} (${c.split})` : c.case_id })),
    "No cases found"
  );
  document.getElementById("slice-wrap").classList.toggle("hidden", ds !== "segthy");
}

async function renderResults() {
  const r = state.result;
  if (!r) return;
  const p = r.panels;
  const stats = r.cgbpe_stats || {};

  document.getElementById("st-name").textContent = r.case_id;
  const sp = r.spacing ? ` · ${r.spacing.map((x) => Number(x).toFixed(3)).join("×")} mm` : "";
  const shape = r.shape || state.sampleMeta?.shape || [];
  document.getElementById("st-size").textContent = shape.length ? `${shape.join(" × ")}${sp}` : "—";
  document.getElementById("st-cgbpe").textContent =
    stats.noise_sigma != null
      ? `σ=${Number(stats.noise_sigma).toFixed(4)} · ${stats.diffusion_iterations} iters`
      : "—";

  const hasModel = r.mode === "full_comparison" || r.mode === "full_segmentation";
  document.getElementById("no-model-note").classList.toggle("hidden", hasModel);

  if (r.metrics && r.metrics.baseline_dynamic_cgbpe) {
    document.getElementById("st-seg").textContent = `CGBPE Dice ${r.metrics.baseline_dynamic_cgbpe.dice}`;
  } else if (r.pred_stats && r.pred_stats.cgbpe_px != null) {
    document.getElementById("st-seg").textContent = `${r.pred_stats.cgbpe_px.toLocaleString()} wall px`;
  } else {
    document.getElementById("st-seg").textContent = "Preview only";
  }

  // Panel 1: Original (+ optional GT / Contours)
  const showGt = document.getElementById("show-gt").checked;
  const showContours = document.getElementById("show-contours").checked;
  const ctxOrig = await drawOnCanvas("c-orig", p.image_png, showGt ? p.gt_png : null, 0.45);
  if (showContours && state.sampleMeta) {
    drawPolyline(ctxOrig, state.sampleMeta.li_points, "#22d3ee", state.sampleMeta.li_open !== false);
    drawPolyline(ctxOrig, state.sampleMeta.ma_points, "#fb7185", state.sampleMeta.li_open !== false);
  }

  // Panel 2: Enhanced
  await drawOnCanvas("c-enh", p.enhanced_png);
  document.getElementById("b-enh").textContent =
    stats.enhancement_strength != null ? `Strength ${Number(stats.enhancement_strength).toFixed(2)}` : "Enhanced";

  // Panel 3: Boundary Focus / Uncertainty
  await drawOnCanvas("c-band", p.image_png, p.band_png || p.entropy_png, 0.72);

  // Panel 4: Segmentation
  if (hasModel) {
    const layer = document.getElementById("seg-layer").value;
    await drawOnCanvas("c-seg", p.image_png, p[layer] || p.cgbpe_png, 0.58);
  } else {
    await drawOnCanvas("c-seg", p.image_png, p.entropy_png, 0.65);
  }

  // Metrics table
  const mCard = document.getElementById("metrics-card");
  const tbody = document.querySelector("#metrics-table tbody");
  const entries = Object.entries(r.metrics || {});
  if (entries.length) {
    mCard.classList.remove("hidden");
    tbody.innerHTML = "";
    for (const [name, vals] of entries) {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><strong>${name}</strong></td>
        <td>${vals.dice ?? "—"}</td>
        <td>${vals.iou ?? "—"}</td>
        <td>${vals.assd ?? "—"}</td>
        <td>${vals.hd95 ?? "—"}</td>
        <td>${vals.surface_dice_1mm ?? "—"}</td>
      `;
      tbody.appendChild(tr);
    }
  } else {
    mCard.classList.add("hidden");
  }
}

async function analyzeCurrent() {
  const ckpt = document.getElementById("model-ckpt").value;
  if (state.uploadedFile) {
    state.sampleMeta = null;
    state.result = await api("/api/upload_infer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        filename: state.uploadedFile.filename,
        data_b64: state.uploadedFile.data_b64,
        checkpoint: ckpt,
      }),
    });
    await renderResults();
    return;
  }

  const ds = document.getElementById("sample-dataset").value;
  const cid = document.getElementById("sample-case").value;
  if (!cid) return;
  const sliceIdx = ds === "segthy" ? Number(document.getElementById("slice-slider").value) : -1;

  if (ds === "ar_plaqsegm1") {
    const prev = await api(`/api/case_preview?dataset=ar_plaqsegm1&case_id=${encodeURIComponent(cid)}`);
    state.sampleMeta = prev;
    state.result = await api("/api/upload_infer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename: cid, data_b64: prev.image_png, checkpoint: ckpt }),
    });
    state.result.panels.gt_png = prev.mask_png;
    await renderResults();
    return;
  }

  const [prev, inf] = await Promise.all([
    api(`/api/case_preview?dataset=${encodeURIComponent(ds)}&case_id=${encodeURIComponent(cid)}&slice_idx=${sliceIdx}`),
    api("/api/infer_case", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dataset: ds, case_id: cid, checkpoint: ckpt, slice_idx: sliceIdx }),
    }),
  ]);
  state.sampleMeta = prev;
  state.result = inf;
  if (prev.num_slices > 1) {
    const sl = document.getElementById("slice-slider");
    sl.max = String(prev.num_slices - 1);
    sl.value = String(prev.slice_idx);
    document.getElementById("slice-val").textContent = `${prev.slice_idx} / ${prev.num_slices - 1}`;
  }
  await renderResults();
}

function handleFile(file) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = async () => {
    state.uploadedFile = { filename: file.name, data_b64: reader.result };
    const badge = document.getElementById("file-chosen");
    badge.textContent = `Uploaded: ${file.name}`;
    badge.classList.remove("hidden");
    try {
      await analyzeCurrent();
      toast(`Analyzed ${file.name}`);
    } catch (e) {
      toast(e.message, true);
    }
  };
  reader.readAsDataURL(file);
}

/* Pipeline Tab */
function renderTrainChart(history) {
  const svg = document.getElementById("pl-chart");
  svg.innerHTML = "";
  const W = 560, H = 190, padL = 40, padR = 20, padT = 16, padB = 26;
  const pw = W - padL - padR, ph = H - padT - padB;
  if (!history || !history.length) {
    svg.innerHTML = `<text x="${W / 2}" y="${H / 2}" fill="#64748b" font-size="12" text-anchor="middle">Training curve will appear here</text>`;
    return;
  }
  const maxEp = Math.max(...history.map((h) => h.epoch), 2);
  const maxLoss = Math.max(...history.map((h) => h.loss), 0.1);
  const xAt = (ep) => padL + ((ep - 1) / Math.max(1, maxEp - 1)) * pw;
  const yDice = (d) => padT + (1 - Math.min(1, Math.max(0, d))) * ph;
  const yLoss = (l) => padT + (1 - Math.min(1, l / maxLoss)) * ph;

  const lossPts = history.map((h) => `${xAt(h.epoch).toFixed(1)},${yLoss(h.loss).toFixed(1)}`).join(" ");
  const dicePts = history.map((h) => `${xAt(h.epoch).toFixed(1)},${yDice(h.val_dice).toFixed(1)}`).join(" ");
  svg.innerHTML = `
    <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="rgba(148,163,184,0.2)" />
    <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="rgba(148,163,184,0.2)" />
    <polyline fill="none" stroke="#f59e0b" stroke-width="2" points="${lossPts}" />
    <polyline fill="none" stroke="#10e0b2" stroke-width="2.4" points="${dicePts}" />
    <text x="${padL + 8}" y="${padT + 10}" fill="#10e0b2" font-size="11">● Val Dice</text>
    <text x="${padL + 80}" y="${padT + 10}" fill="#f59e0b" font-size="11">● Train Loss</text>
  `;
}

function updateJobsUI(jobs) {
  const running = jobs.find((j) => j.status === "running");
  state.activeJobId = running ? running.id : null;
  document.getElementById("pl-stop-btn").disabled = !running;
  const latest = jobs[0];
  if (latest) {
    document.getElementById("pl-train-status").textContent = `${latest.kind}: ${latest.status}`;
    const con = document.getElementById("pl-console");
    con.textContent = (latest.logs || []).join("\n") || latest.command;
    con.scrollTop = con.scrollHeight;
    if (latest.kind === "train") renderTrainChart(latest.history || []);
  }
  if (!running && state.jobTimer) {
    clearInterval(state.jobTimer);
    state.jobTimer = null;
  }
}

async function startJob(payload) {
  const job = await api("/api/jobs/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  toast(`Started ${job.kind}`);
  if (state.jobTimer) clearInterval(state.jobTimer);
  state.jobTimer = setInterval(async () => {
    try {
      const res = await api("/api/jobs");
      updateJobsUI(res.jobs);
      const me = res.jobs.find((j) => j.id === job.id);
      if (me && me.status !== "running") {
        toast(`${me.kind} ${me.status}`, me.status === "failed");
        await refreshOverview();
        if (me.kind === "compare" && me.status === "completed") {
          await loadComparison(`${me.out_dir}/per_case_metrics.csv`.replace(/\\/g, "/"));
        }
      }
    } catch (_) {}
  }, 1500);
}

async function loadComparison(csvPath) {
  if (!csvPath) return;
  const data = await api(`/api/comparisons?path=${encodeURIComponent(csvPath)}`);
  const dl = document.getElementById("pl-cmp-dl");
  dl.href = `/api/download?path=${encodeURIComponent(csvPath)}`;
  dl.classList.remove("hidden");
  const tbody = document.querySelector("#pl-cmp-table tbody");
  tbody.innerHTML = "";
  for (const r of data.summary) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${r.method}</strong></td>
      <td>${r.dice?.mean?.toFixed(4) ?? "—"}</td>
      <td>${r.iou?.mean?.toFixed(4) ?? "—"}</td>
      <td>${r.assd?.mean?.toFixed(4) ?? "—"}</td>
      <td>${r.hd95?.mean?.toFixed(4) ?? "—"}</td>
    `;
    tbody.appendChild(tr);
  }
}

/* Events */
document.querySelectorAll(".nav-tab").forEach((b) => {
  b.addEventListener("click", () => {
    document.querySelectorAll(".nav-tab").forEach((x) => x.classList.toggle("active", x === b));
    document.querySelectorAll(".tab-view").forEach((v) => v.classList.toggle("active", v.id === `tab-${b.dataset.tab}`));
  });
});

const dz = document.getElementById("dropzone");
const fi = document.getElementById("file-input");
dz.addEventListener("click", () => fi.click());
fi.addEventListener("change", (e) => handleFile(e.target.files[0]));
dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
dz.addEventListener("drop", (e) => {
  e.preventDefault();
  dz.classList.remove("dragover");
  handleFile(e.dataTransfer.files[0]);
});

document.getElementById("sample-dataset").addEventListener("change", async () => {
  state.uploadedFile = null;
  document.getElementById("file-chosen").classList.add("hidden");
  await loadSampleDropdown();
  await analyzeCurrent();
});

document.getElementById("sample-case").addEventListener("change", async () => {
  state.uploadedFile = null;
  document.getElementById("file-chosen").classList.add("hidden");
  await analyzeCurrent();
});

document.getElementById("slice-slider").addEventListener("change", () => analyzeCurrent().catch((e) => toast(e.message, true)));
document.getElementById("analyze-btn").addEventListener("click", () => analyzeCurrent().catch((e) => toast(e.message, true)));
["show-gt", "show-contours", "seg-layer"].forEach((id) => {
  document.getElementById(id).addEventListener("change", () => renderResults());
});

document.getElementById("dl-enhanced").addEventListener("click", () => {
  const a = document.createElement("a");
  a.href = document.getElementById("c-enh").toDataURL("image/png");
  a.download = `${state.result?.case_id || "image"}_enhanced.png`;
  a.click();
});
document.getElementById("dl-pred").addEventListener("click", () => {
  const a = document.createElement("a");
  a.href = document.getElementById("c-seg").toDataURL("image/png");
  a.download = `${state.result?.case_id || "image"}_segmentation.png`;
  a.click();
});
document.getElementById("dl-grid").addEventListener("click", () => {
  const ids = ["c-orig", "c-enh", "c-band", "c-seg"].map((id) => document.getElementById(id));
  const w = ids[0].width || 400, h = ids[0].height || 300;
  const out = document.createElement("canvas");
  out.width = w * 2; out.height = h * 2;
  const ctx = out.getContext("2d");
  ids.forEach((c, i) => ctx.drawImage(c, (i % 2) * w, Math.floor(i / 2) * h, w, h));
  const a = document.createElement("a");
  a.href = out.toDataURL("image/png");
  a.download = `${state.result?.case_id || "image"}_results.png`;
  a.click();
});
document.getElementById("dl-json").addEventListener("click", () => {
  if (!state.result) return;
  const slim = { ...state.result };
  delete slim.panels;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(slim, null, 2)], { type: "application/json" }));
  a.download = `${slim.case_id}_report.json`;
  a.click();
});

document.getElementById("pl-dataset").addEventListener("change", (e) => {
  const ds = e.target.value;
  document.getElementById("pl-batch").value = ds === "cubs" ? "2" : "1";
  document.getElementById("pl-out").value = `runs/${ds}`;
});

document.getElementById("pl-split-btn").addEventListener("click", async () => {
  try {
    const ds = document.getElementById("pl-dataset").value;
    const maxSubj = Number(document.getElementById("pl-max-subj").value) || 0;
    const manifestPath = maxSubj > 0 ? `data/${ds}_subset_manifest.csv` : `data/${ds}_manifest.csv`;
    const splitPath = maxSubj > 0 ? `data/${ds}_subset_split.csv` : `data/${ds}_split.csv`;
    if (maxSubj > 0) {
      await api("/api/build_manifest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ task: ds, max_subjects: maxSubj, out: manifestPath }),
      });
    }
    const res = await api("/api/run_splits", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ manifest: manifestPath, out: splitPath, seed: 42 }),
    });
    const box = document.getElementById("pl-split-status");
    box.classList.remove("hidden");
    box.textContent = `Saved ${splitPath}\n${res.output}`;
    toast(`Created ${splitPath}`);
    await refreshOverview();
  } catch (e) {
    toast(e.message, true);
  }
});

document.getElementById("pl-train-btn").addEventListener("click", () => {
  const ds = document.getElementById("pl-dataset").value;
  const maxSubj = Number(document.getElementById("pl-max-subj").value) || 0;
  const splitPath = maxSubj > 0 ? `data/${ds}_subset_split.csv` : `data/${ds}_split.csv`;
  startJob({
    kind: "train",
    task: ds,
    manifest: splitPath,
    epochs: Number(document.getElementById("pl-epochs").value),
    batch_size: Number(document.getElementById("pl-batch").value),
    out: document.getElementById("pl-out").value,
  }).catch((e) => toast(e.message, true));
});

document.getElementById("pl-stop-btn").addEventListener("click", async () => {
  if (!state.activeJobId) return;
  await api("/api/jobs/stop", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ id: state.activeJobId }),
  });
  await refreshOverview();
});

document.getElementById("pl-cmp-btn").addEventListener("click", () => {
  const ds = document.getElementById("pl-dataset").value;
  const maxSubj = Number(document.getElementById("pl-max-subj").value) || 0;
  const splitPath = maxSubj > 0 ? `data/${ds}_subset_split.csv` : `data/${ds}_split.csv`;
  startJob({
    kind: "compare",
    task: ds,
    manifest: splitPath,
    checkpoint: document.getElementById("pl-ckpt").value,
    out: `runs/${ds}_comparison`,
  }).catch((e) => toast(e.message, true));
});

document.getElementById("pl-cmp-select").addEventListener("change", (e) => {
  loadComparison(e.target.value).catch((err) => toast(err.message, true));
});

(async function init() {
  try {
    await refreshOverview();
    await loadSampleDropdown();
    await analyzeCurrent();
    renderTrainChart([]);
  } catch (e) {
    toast(e.message, true);
  }
})();
