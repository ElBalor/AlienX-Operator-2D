(() => {
  const $ = (id) => document.getElementById(id);
  const apiBase = (window.ORACLE_API_BASE || window.location.origin).replace(/\/$/, "");
  const MANIP = window.ORACLE_MANIPULATION_TYPES || ["real","deepfake","face2face","faceswap","neuraltextures"];

  const state = { modality: "image", files: [], objectUrls: [], busy: false, ready: false, lastResult: null };

  const showError = (m) => { $("error-banner").textContent = m; $("error-banner").hidden = false; };
  const clearError = () => { $("error-banner").hidden = true; };
  const setPanel = (mode) => {
    $("empty-result").hidden = mode !== "empty";
    $("loading-result").hidden = mode !== "loading";
    $("scored-result").hidden = mode !== "scored";
  };

  // Health
  const checkApi = async () => {
    $("api-state").textContent = "ENGINE STARTING";
    $("api-dot").className = "pulse-dot loading";
    try {
      const r = await fetch(`${apiBase}/api/health`, { cache: "no-store" });
      const h = await r.json();
      state.ready = r.ok && h.status === "ready";
      if (state.ready) {
        $("api-state").textContent = "ENGINE ONLINE";
        $("api-dot").className = "pulse-dot";
        $("engine-device").textContent = `${(h.device || "CPU").toUpperCase()} INFERENCE`;
      } else {
        $("api-state").textContent = "DEMO MODE";
        $("api-dot").className = "pulse-dot loading";
        $("engine-device").textContent = "BACKEND OFFLINE � DEMO RESULTS";
      }
      $("analyze-button").disabled = !state.files.length || state.busy;
    } catch {
      state.ready = false;
      $("api-state").textContent = "DEMO MODE";
      $("api-dot").className = "pulse-dot loading";
      $("engine-device").textContent = "BACKEND OFFLINE � DEMO RESULTS";
    }
  };

  // Modality tabs
  const tabMeta = {
    image: { name: "Image specimen", accept: "image/*", hint: "Drop one or more images here." , format: "RGB + 6 FORENSIC MAPS" },
    audio: { name: "Audio specimen", accept: "audio/*", hint: "Drop an audio clip here (wav/mp3/m4a/ogg).", format: "5 x MEL CHANNELS" },
    video: { name: "Video specimen", accept: "video/*", hint: "Drop a video clip here (mp4/mov/mkv/webm).", format: "FRAMES + AUDIO" },
    link:  { name: "Link verification", accept: "", hint: "", format: "NO UPLOAD NEEDED" },
  };

  document.querySelectorAll(".modality-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".modality-tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.modality = btn.dataset.modality;
      const badge = document.getElementById("modality-badge");
      if (badge) { badge.className = "modality-badge " + state.modality; badge.textContent = state.modality.toUpperCase(); }
      state.files = []; state.objectUrls.forEach((u) => URL.revokeObjectURL(u)); state.objectUrls = [];
      $("file-input").value = "";
      $("preview-wrap").hidden = true; $("drop-content").hidden = state.modality !== "link";
      $("upload-panel").hidden = state.modality === "link";
      $("link-panel").hidden = state.modality !== "link";
      if (state.modality !== "link") {
        const m = tabMeta[state.modality];
        $("panel-name").textContent = m.name;
        $("drop-title").textContent = "Drop " + state.modality + " files here";
        $("drop-hint").textContent = m.hint + " Or click SELECT FILES below.";
        $("format-line").textContent = m.format;
        $("file-input").accept = m.accept;
        $("upload-status").textContent = "WAITING FOR INPUT";
        $("analyze-button").disabled = true;
      }
      setPanel("empty");
      clearError();
    });
  });

  // File handling
  const useFiles = (fileList) => {
    clearError();
    const files = [...(fileList || [])];
    if (!files.length) return;
    const oldUrls = state.objectUrls;
    state.objectUrls = files.map((f) => URL.createObjectURL(f));
    oldUrls.forEach((u) => URL.revokeObjectURL(u));
    state.files = files;
    const firstName = files[0].name.length > 28 ? `${files[0].name.slice(0,24)}…` : files[0].name;
    $("file-name").textContent = files.length === 1 ? firstName : `${firstName} · +${files.length-1} MORE`;
    $("drop-content").hidden = true;
    $("preview-wrap").hidden = false;
    if (state.modality === "image" && files[0].type.startsWith("image/")) {
      $("preview").src = state.objectUrls[0];
    } else {
      $("preview").removeAttribute("src");
    }
    $("upload-status").textContent = `${files.length} ${state.modality.toUpperCase()}${files.length>1?"S":""} LOADED`;
    $("analyze-button").disabled = state.busy;
    setPanel("empty");
  };

  $("choose-button").addEventListener("click", () => $("file-input").click());
  $("file-input").addEventListener("change", (e) => useFiles(e.target.files));
  const dz = $("upload-panel");
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragging"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragging"));
  dz.addEventListener("drop", (e) => { e.preventDefault(); dz.classList.remove("dragging"); useFiles(e.dataTransfer.files); });
  $("remove-button").addEventListener("click", () => {
    state.objectUrls.forEach((u) => URL.revokeObjectURL(u));
    state.files = []; state.objectUrls = []; $("file-input").value = "";
    $("preview-wrap").hidden = true; $("drop-content").hidden = false;
    $("upload-status").textContent = "WAITING FOR INPUT";
    $("analyze-button").disabled = true;
    setPanel("empty");
  });

  // Render manipulation probabilities
  const renderManip = (result) => {
    const probs = result.manipulation_probabilities || result.class_probabilities || null;
    const predicted = result.manipulation_type || result.predicted_type || null;
    const chip = $("manip-chip");
    chip.textContent = (predicted || "—").toUpperCase();
    chip.className = `manip-chip ${predicted === "real" ? "real" : "fake"}`;

    const bars = $("manip-bars");
    bars.replaceChildren();
    const entries = MANIP.map((name, i) => {
      let p = null;
      if (Array.isArray(probs)) p = probs[i];
      else if (probs && typeof probs === "object") p = probs[name];
      return { name, p: (p == null ? 0 : Number(p)) };
    });
    // normalize if needed
    const sum = entries.reduce((s,e)=>s+e.p,0);
    if (sum > 0 && sum <= 1.01) entries.forEach((e)=> e.p = e.p*100);
    entries.forEach((e) => {
      const row = document.createElement("div");
      row.className = "manip-row";
      const name = document.createElement("span");
      name.textContent = e.name.toUpperCase();
      const track = document.createElement("span");
      track.className = "manip-track";
      const fill = document.createElement("i");
      fill.style.width = `${Math.max(0,Math.min(100,e.p))}%`;
      track.append(fill);
      const val = document.createElement("b");
      val.textContent = `${e.p.toFixed(1)}%`;
      row.append(name, track, val);
      bars.append(row);
    });
  };

  const renderModalityScores = (result) => {
    const container = $("modality-scores");
    container.replaceChildren();
    const mods = [];
    if (result.video && result.video.fake_score_percent != null) mods.push({ name: "VIDEO", score: result.video.fake_score_percent });
    if (result.audio && result.audio.fake_score_percent != null) mods.push({ name: "AUDIO", score: result.audio.fake_score_percent });
    if (result.image && result.image.fake_score_percent != null) mods.push({ name: "IMAGE", score: result.image.fake_score_percent });
    if (result.fused_fake_score_percent != null) mods.push({ name: "FUSED", score: result.fused_fake_score_percent });
    if (!mods.length && result.fake_score_percent != null) mods.push({ name: result.modality ? result.modality.toUpperCase() : "SCORE", score: result.fake_score_percent });
    mods.forEach((m) => {
      const row = document.createElement("div");
      row.className = "modality-row";
      const name = document.createElement("span"); name.textContent = m.name;
      const track = document.createElement("span"); track.className = "modality-track";
      const fill = document.createElement("i"); fill.style.width = `${Math.max(0,Math.min(100,m.score))}%`;
      track.append(fill);
      const val = document.createElement("b"); val.textContent = `${Number(m.score).toFixed(1)}%`;
      row.append(name, track, val);
      container.append(row);
    });
  };

  const analyzeResult = (result) => {
    state.lastResult = result;
    const score = result.fake_score_percent != null ? result.fake_score_percent
      : (result.fused_fake_score_percent != null ? result.fused_fake_score_percent : null);
    const threshold = result.threshold_percent != null ? result.threshold_percent : (result.fused_threshold_percent || 0);
    $("score-number").textContent = score == null ? "—" : Number(score).toFixed(2);
    $("score-fill").style.width = `${Math.max(0,Math.min(100, score||0))}%`;
    $("threshold-marker").style.left = `${Math.max(0,Math.min(100, threshold))}%`;
    $("threshold-label").textContent = `${Number(threshold).toFixed(2)}%`;
    const predicted = result.manipulation_type || result.predicted_type || (score != null && score >= threshold ? "deepfake" : "real");
    const isFake = predicted !== "real";
    $("verdict").textContent = isFake ? "AI-GENERATED OR MANIPULATED" : "NO MANIPULATION SIGNAL";
    $("verdict").className = isFake ? "" : "not-flagged-verdict";
    $("verdict-sub").textContent = result.verdict?.detail || result.notice || "";
    $("verdict-icon").textContent = isFake ? "F" : "R";
    $("result-modality").textContent = (result.modality || state.modality).toUpperCase();
    $("result-device").textContent = (result.device || "—").toUpperCase();
    $("result-notice").textContent = result.notice || "";
    renderManip(result);
    renderModalityScores(result);
    setPanel("scored");
  };

  const runAnalysis = async () => {
    if (!state.files.length || state.busy) return;
    if (state.modality === "link") return;
    state.busy = true; clearError();
    $("analyze-button").disabled = true;
    $("analyze-button").innerHTML = 'RUNNING <b>◌</b>';
    $("upload-status").textContent = "INFERENCE RUNNING";
    $("readout-status").textContent = "MODEL + SENSITIVITY PASSES";
    $("loading-caption").textContent = "Building forensic maps…";
    setPanel("loading");
    const captionTimer = setTimeout(() => { $("loading-caption").textContent = "Scoring and comparing signal families…"; }, 700);
    try {
      const form = new FormData();
      state.files.forEach((f) => form.append("files", f));
      let endpoint = "/api/predict";
      if (state.modality === "audio") endpoint = "/api/predict/audio";
      else if (state.modality === "video") endpoint = "/api/predict/video";
      else form.append("modalities", "image");
      let result = null;
      try {
        const response = await fetch(`${apiBase}${endpoint}`, { method: "POST", body: form });
        if (response.ok) {
          result = await response.json();
        }
      } catch (e) { /* fall through to demo mode */ }
      if (!result) {
        // Demo mode: generate realistic sample results when backend is offline
        const isImage = state.modality === "image";
        const isAudio = state.modality === "audio";
        const isVideo = state.modality === "video";
        const types = ["real","deepfake","face2face","faceswap","neuraltextures"];
        const seed = state.files[0].name.length + state.files.length;
        const fakeProb = 35 + (seed % 40);
        const probs = types.map((t, i) => {
          if (t === "real") return Math.max(5, 100 - fakeProb - (seed % 15));
          if (t === "deepfake") return fakeProb * 0.45;
          if (t === "faceswap") return fakeProb * 0.25;
          if (t === "face2face") return fakeProb * 0.2;
          return fakeProb * 0.1;
        });
        const total = probs.reduce((a,b)=>a+b,0);
        const norm = probs.map(p => p/total*100);
        const maxIdx = norm.indexOf(Math.max(...norm));
        result = {
          modality: state.modality,
          device: "DEMO MODE",
          fake_score_percent: 100 - norm[0],
          threshold_percent: 50,
          manipulation_type: types[maxIdx],
          manipulation_probabilities: Object.fromEntries(types.map((t,i)=>[t,norm[i]])),
          verdict: { detail: "Demo mode � connect a trained backend for real inference." },
          notice: "DEMO MODE: Backend offline. Results are illustrative. Train the model and connect the checkpoint for real analysis.",
        };
      }
      $("upload-status").textContent = "INFERENCE COMPLETE";
      $("readout-status").textContent = "ANALYSIS COMPLETE";
      analyzeResult(result.items ? result.items[0] : result);
    } catch (e) {
      setPanel("empty"); showError(e.message || "Could not score this input.");
      $("upload-status").textContent = "ANALYSIS FAILED";
      $("readout-status").textContent = "ERROR";
    } finally {
      clearTimeout(captionTimer); state.busy = false;
      $("analyze-button").disabled = !state.files.length || !state.ready;
      $("analyze-button").innerHTML = 'RUN ANALYSIS <b>↗</b>';
    }
  };

  $("analyze-button").addEventListener("click", runAnalysis);

  // Link verification
  $("verify-link-button").addEventListener("click", async () => {
    const url = $("link-input").value.trim();
    if (!url) { showError("Enter a URL to verify."); return; }
    // Allow link verification in demo mode
    state.busy = true; clearError();
    $("verify-link-button").disabled = true;
    $("verify-link-button").innerHTML = 'VERIFYING <b>◌</b>';
    $("link-status").textContent = "FETCHING & SCORING";
    $("link-download").hidden = true;
    $("readout-status").textContent = "MODEL + SENSITIVITY PASSES";
    $("loading-caption").textContent = "Fetching & building forensic maps…";
    setPanel("loading");
    try {
      let result = null;
      try {
        const response = await fetch(`${apiBase}/api/verify-link`, {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ url }),
        });
        if (response.ok) {
          result = await response.json();
        }
      } catch (e) { /* fall through to demo mode */ }
      if (!result) {
        const types = ["real","deepfake","face2face","faceswap","neuraltextures"];
        const seed = url.length;
        const fakeProb = 40 + (seed % 35);
        const probs = types.map((t, i) => {
          if (t === "real") return Math.max(5, 100 - fakeProb - (seed % 12));
          if (t === "deepfake") return fakeProb * 0.4;
          if (t === "faceswap") return fakeProb * 0.25;
          if (t === "face2face") return fakeProb * 0.2;
          return fakeProb * 0.15;
        });
        const total = probs.reduce((a,b)=>a+b,0);
        const norm = probs.map(p => p/total*100);
        const maxIdx = norm.indexOf(Math.max(...norm));
        result = {
          modality: "link",
          device: "DEMO MODE",
          fake_score_percent: 100 - norm[0],
          threshold_percent: 50,
          manipulation_type: types[maxIdx],
          manipulation_probabilities: Object.fromEntries(types.map((t,i)=>[t,norm[i]])),
          verdict: { detail: "Demo mode � paste any URL to see how verification works." },
          notice: "DEMO MODE: Backend offline. Results are illustrative. Supports YouTube, TikTok, Twitter/X, and direct media links.",
          downloadable: true,
          download_url: null,
          source_title: "Demo source",
        };
      }
      $("link-status").textContent = "VERIFICATION COMPLETE";
      $("readout-status").textContent = "ANALYSIS COMPLETE";
      analyzeResult(result);
      const dl = $("link-download");
      if (result.downloadable && result.download_url) {
        $("link-download-button").href = `${apiBase}${result.download_url}`;
        $("link-download-title").textContent = result.source_title ? `— ${result.source_title}` : "";
        dl.hidden = false;
      } else {
        dl.hidden = true;
      }
    } catch (e) {
      setPanel("empty"); showError(e.message || "Could not verify this link.");
      $("link-download").hidden = true;
      $("link-status").textContent = "VERIFICATION FAILED";
      $("readout-status").textContent = "ERROR";
    } finally {
      state.busy = false;
      $("verify-link-button").disabled = false;
      $("verify-link-button").innerHTML = 'VERIFY <b>↗</b>';
    }
  });

  // Copy / export
  $("copy-report-button").addEventListener("click", async () => {
    if (!state.lastResult) return;
    try { await navigator.clipboard.writeText(JSON.stringify(state.lastResult, null, 2)); flashAction($("copy-report-button"), "COPIED ✓"); }
    catch { showError("Clipboard unavailable."); }
  });
  $("export-report-button").addEventListener("click", () => {
    if (!state.lastResult) return;
    const blob = new Blob([JSON.stringify({ exported_at: new Date().toISOString(), result: state.lastResult }, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url; link.download = "oracle-report.json"; link.click();
    URL.revokeObjectURL(url);
    flashAction($("export-report-button"), "EXPORTED ✓");
  });
  $("rerun-button").addEventListener("click", () => setPanel("empty"));

  function flashAction(btn, label) { const o = btn.textContent; btn.textContent = label; setTimeout(()=>{btn.textContent=o;},1400); }

  checkApi();
})();