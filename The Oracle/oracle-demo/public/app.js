(() => {
  const $ = (id) => document.getElementById(id);
  const apiBase = (window.ORACLE_API_BASE || window.location.origin).replace(/\/$/, "");
  const input = $("image-input");
  const dropZone = $("drop-zone");
  const state = { files: [], objectUrls: [], busy: false, serviceReady: false, lastResult: null, modelCard: null };

  const showError = (message) => {
    $("error-banner").textContent = message;
    $("error-banner").hidden = false;
  };
  const clearError = () => { $("error-banner").hidden = true; };
  const setPanel = (mode) => {
    $("empty-result").hidden = mode !== "empty";
    $("loading-result").hidden = mode !== "loading";
    $("scored-result").hidden = mode !== "scored";
  };

  const checkApi = async () => {
    $("api-state").textContent = "ENGINE STARTING";
    $("api-dot").className = "pulse-dot loading";
    try {
      const response = await fetch(`${apiBase}/api/health`, { cache: "no-store" });
      const health = await response.json();
      state.serviceReady = response.ok && health.status === "ready";
      $("api-state").textContent = state.serviceReady ? "ENGINE ONLINE" : "ENGINE OFFLINE";
      $("api-dot").className = `pulse-dot ${state.serviceReady ? "" : "down"}`;
      const device = health.device === "cuda"
        ? `${health.gpu_name || "NVIDIA GPU"} · ${health.gpu_memory_gb || "?"} GB VRAM · CUDA`
        : `${(health.device || "CPU").toUpperCase()} INFERENCE`;
      $("engine-device").textContent = state.serviceReady ? device : (health.error || "Checkpoint unavailable");
      $("checkpoint-tag").textContent = health.checkpoint_epoch ? `EPOCH ${health.checkpoint_epoch}` : "NOT LOADED";
      $("footer-epoch").textContent = health.checkpoint_epoch ? `EPOCH ${String(health.checkpoint_epoch).padStart(2, "0")}` : "NO CHECKPOINT";
      loadModelCard();
      $("analyze-button").disabled = !state.files.length || !state.serviceReady || state.busy;
      if (!state.serviceReady) showError(health.error || "The model did not load. Check that the checkpoint exists and CUDA is available.");
    } catch {
      state.serviceReady = false;
      $("api-state").textContent = "ENGINE NOT REACHABLE";
      $("api-dot").className = "pulse-dot down";
      $("engine-device").textContent = "RUN THE LOCAL LAUNCHER";
      $("checkpoint-tag").textContent = "WAITING";
      $("analyze-button").disabled = true;
      showError("Start the local engine with run_oracle_local.bat, then refresh this page.");
    }
  };

  const useFiles = (fileList) => {
    clearError();
    const files = [...(fileList || [])];
    if (!files.length) return;
    if (files.length > 8) {
      showError("Choose up to 8 images per analysis."); return;
    }
    const allowed = ["image/jpeg", "image/png", "image/webp", "image/bmp"];
    if (files.some((file) => !allowed.includes(file.type))) {
      showError("Choose JPEG, PNG, WebP, or BMP images."); return;
    }
    const totalBytes = files.reduce((sum, file) => sum + file.size, 0);
    if (files.some((file) => file.size > 4 * 1024 * 1024) || totalBytes > 4 * 1024 * 1024) {
      showError("The combined upload must be at most 4 MB for the hosted demo."); return;
    }
    state.objectUrls.forEach((url) => URL.revokeObjectURL(url));
    state.files = files;
    state.objectUrls = files.map((file) => URL.createObjectURL(file));
    $("preview").src = state.objectUrls[0];
    const firstName = files[0].name.length > 30 ? `${files[0].name.slice(0, 26)}…` : files[0].name;
    $("file-name").textContent = files.length === 1 ? firstName : `${firstName} · +${files.length - 1} MORE`;
    $("drop-content").hidden = true;
    $("preview-wrap").hidden = false;
    $("upload-status").textContent = `${files.length} IMAGE${files.length > 1 ? "S" : ""} LOADED · ${(totalBytes / 1024 / 1024).toFixed(2)} MB`;
    $("analyze-button").disabled = !state.serviceReady || state.busy;
    setPanel("empty");
  };

  const clearFile = () => {
    state.objectUrls.forEach((url) => URL.revokeObjectURL(url));
    state.files = []; state.objectUrls = []; state.lastResult = null; input.value = "";
    $("preview").removeAttribute("src");
    $("drop-content").hidden = false; $("preview-wrap").hidden = true;
    $("upload-status").textContent = "WAITING FOR INPUT";
    $("analyze-button").disabled = true;
    $("readout-status").textContent = "READY";
    $("batch-results").hidden = true;
    $("batch-results").replaceChildren();
    setPanel("empty"); clearError();
  };

  const reportText = () => {
    const result = state.lastResult;
    if (!result) return "No analysis has been completed.";
    const shown = state.displayed || result;
    const verdict = result.items
      ? `${result.summary.fake_like_count || 0} OF ${result.count} FAKE-LIKE${result.summary.review_required_count ? ` · ${result.summary.review_required_count} REVIEW` : ""}`
      : (shown.verdict?.headline || (result.label === "fake-like" ? "FAKE-LIKE SIGNAL" : result.flagged_for_review ? "REVIEW REQUIRED" : "NOT FLAGGED"));
    const itemLines = result.items
      ? result.items.map((item) => `${item.filename}: ${Number(item.fake_score_percent).toFixed(2)}% · ${item.label}`)
      : [`Image: ${result.image?.width} × ${result.image?.height}`];
    const lines = [
      "THE ORACLE · SIGNAL LAB",
      `Files: ${state.files.map((file) => file.name).join(", ") || "image"}`,
      `Decision: ${verdict}`,
      result.items ? `Fake-like: ${result.summary.fake_like_count || 0}/${result.count} · Review: ${result.summary.review_required_count || 0}` : `Fake-class score: ${result.fake_score_percent == null ? "unavailable" : `${Number(result.fake_score_percent).toFixed(2)}%`}`,
      result.items ? `Highest fake-class score: ${result.summary.max_fake_score_percent == null ? "unavailable" : `${Number(result.summary.max_fake_score_percent).toFixed(2)}%`}` : `Real-class score: ${result.real_score == null ? "unavailable" : `${(Number(result.real_score) * 100).toFixed(2)}%`}`,
      `Validation threshold: ${Number(result.threshold_percent).toFixed(2)}%`,
      `Checkpoint: epoch ${result.model?.checkpoint_epoch ?? result.checkpoint_epoch ?? "—"}`,
      `Device: ${result.gpu_name || result.device || "—"}`,
      ...itemLines,
      shown.domain_predictions?.[0]
        ? `Domain head: ${shown.domain_predictions[0].label} (${shown.domain_predictions[0].probability_percent}%) · ` +
          shown.domain_predictions.slice(1, 3).map((entry) => `${entry.label} ${entry.probability_percent}%`).join(" · ")
        : "",
      shown.domain?.nearest_fake || shown.domain?.nearest_real
        ? `Closest trained profile: ${[shown.domain?.nearest_fake, shown.domain?.nearest_real].filter(Boolean).map((entry) => `${entry.label} (avg ${entry.mean_fake_score_percent}%)`).join(" · ")}`
        : "",
      result.items ? "" : `Why: ${result.why?.summary || "Unavailable"}`,
      result.items ? "" : `Scope: ${result.notice || "Model output is not proof or calibrated confidence."}`,
    ];
    return lines.join("\n");
  };

  const flashAction = (button, label) => {
    const original = button.textContent;
    button.textContent = label;
    setTimeout(() => { button.textContent = original; }, 1400);
  };

  const exportReport = () => {
    if (!state.lastResult) return;
    const payload = {
      app: "The Oracle Signal Lab",
      exported_at: new Date().toISOString(),
      filenames: state.files.map((file) => file.name),
      result: state.lastResult,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${(state.files[0]?.name || "oracle-analysis").replace(/\.[^.]+$/, "")}-oracle-report.json`;
    link.click();
    URL.revokeObjectURL(url);
    flashAction($("export-report-button"), "EXPORTED ✓");
  };

  $("copy-report-button").addEventListener("click", async () => {
    if (!state.lastResult) return;
    try {
      await navigator.clipboard.writeText(reportText());
      flashAction($("copy-report-button"), "COPIED ✓");
    } catch {
      showError("Clipboard access is unavailable. Use EXPORT JSON to save the report.");
    }
  });
  $("export-report-button").addEventListener("click", exportReport);
  $("share-report-button").addEventListener("click", async () => {
    if (!state.lastResult) return;
    const text = reportText();
    try {
      if (navigator.share) {
        await navigator.share({ title: "The Oracle analysis", text });
        flashAction($("share-report-button"), "SHARED ✓");
      } else {
        await navigator.clipboard.writeText(text);
        flashAction($("share-report-button"), "COPIED ✓");
      }
    } catch (error) {
      if (error?.name !== "AbortError") showError("Sharing is unavailable. Use COPY READOUT or EXPORT JSON.");
    }
  });
  $("rerun-button").addEventListener("click", () => $("analyze-button").click());

  const renderWhy = (why) => {
    const items = why?.items || [];
    const maxDelta = Math.max(0.1, ...items.map((item) => Math.abs(item.score_change_points)));
    $("why-summary").textContent = why?.summary || "Sensitivity scores are unavailable.";
    $("why-caveat").textContent = why?.caveat || "The model does not produce a causal explanation.";
    $("why-list").replaceChildren(...items.map((item) => {
      const row = document.createElement("div");
      row.className = `why-item ${item.score_change_points < 0 ? "down" : ""}`;
      row.title = `${item.family} · ${item.direction || "sensitivity probe"} · neutralized fake-like score ${Number(item.masked_fake_score_percent).toFixed(2)}%.`;
      const name = document.createElement("span"); name.textContent = item.family;
      const track = document.createElement("span"); track.className = "why-track";
      const fill = document.createElement("i");
      fill.style.width = `${Math.min(100, Math.abs(item.score_change_points) / maxDelta * 100)}%`;
      track.append(fill);
      const delta = document.createElement("b"); delta.className = "why-delta";
      delta.textContent = `${item.score_change_points > 0 ? "+" : ""}${item.score_change_points.toFixed(2)} pp`;
      row.append(name, track, delta);
      return row;
    }));
  };

  const pctText = (value) => (value == null || Number.isNaN(Number(value)) ? "—" : `${Number(value).toFixed(2)}%`);

  const renderViews = (item) => {
    const analysis = item.analysis || {};
    const scores = Array.isArray(analysis.view_scores_percent) ? analysis.view_scores_percent : [];
    const names = Array.isArray(analysis.view_names) ? analysis.view_names : [];
    $("view-list").replaceChildren(...scores.map((score, index) => {
      const row = document.createElement("div");
      row.className = "view-row";
      const name = document.createElement("span");
      name.textContent = index === 0 ? "FULL FRAME" : String(names[index] || `crop-${index}`).replace(/-/g, " ").toUpperCase();
      const track = document.createElement("span");
      track.className = "view-track";
      const fill = document.createElement("i");
      fill.style.width = `${Math.max(0, Math.min(100, Number(score) || 0))}%`;
      track.append(fill);
      const value = document.createElement("b");
      value.textContent = pctText(score);
      row.append(name, track, value);
      return row;
    }));
    if (!scores.length) {
      const empty = document.createElement("div");
      empty.className = "view-row empty";
      empty.textContent = "NO VIEW SCORES IN THIS RESPONSE";
      $("view-list").replaceChildren(empty);
    }
    $("view-spread-label").textContent = analysis.view_spread_points == null
      ? "VIEW SPREAD —"
      : `SPREAD ${Number(analysis.view_spread_points).toFixed(2)} PP`;
    $("view-aggregation").textContent = scores.length
      ? `${analysis.views || scores.length} VIEWS · ${String(analysis.aggregation || "mean logits").toUpperCase()}`
      : (analysis.domain_shift_reason || "Multi-view diagnostics are unavailable for this input.");
  };

  const renderItem = (item, context) => {
    const batchCount = context.batchCount || 0;
    state.displayed = item;
    const index = context.index || 0;
    const hasScore = item.fake_score != null;
    const fakePct = hasScore ? Number(item.fake_score_percent) : null;
    const realPct = hasScore ? Number(item.real_score) * 100 : null;
    const thresholdPct = Number(item.threshold_percent ?? 0);
    const aiLike = item.label === "fake-like";
    const reviewRequired = Boolean(item.flagged_for_review);
    const domainShift = Boolean(item.domain_shift || item.analysis?.domain_shift);
    const decision = item.decision_text || (aiLike ? "fake-like threshold crossed" : reviewRequired ? "below threshold; authenticity not established; review required" : "below threshold");

    $("score-number").textContent = hasScore ? fakePct.toFixed(2) : "—";
    $("score-fill").style.width = `${Math.max(0, Math.min(100, fakePct ?? 0))}%`;
    $("threshold-marker").style.left = `${Math.max(0, Math.min(100, thresholdPct))}%`;
    $("threshold-label").textContent = `${thresholdPct.toFixed(2)}%`;
    const verdict = item.verdict || null;
    const tone = verdict?.tone || (aiLike ? "fake" : reviewRequired ? "review" : "real");
    $("verdict").textContent = verdict?.headline
      || (!hasScore ? "NOT PROCESSED" : aiLike ? "AI-GENERATED OR MANIPULATED" : reviewRequired ? "UNCONFIRMED — REVIEW" : "NO MANIPULATION SIGNAL");
    $("verdict").className = tone === "fake" ? "" : tone === "review" ? "review-required-verdict" : "not-flagged-verdict";
    $("verdict-sub").textContent = verdict?.detail
      || (batchCount > 1 ? `${item.filename || `image ${index + 1}`} · ${decision}` : decision);
    $("verdict-icon").textContent = tone === "fake" ? "F" : tone === "review" ? "!" : "R";
    $("verdict-icon").className = `verdict-icon ${tone === "fake" ? "" : tone === "review" ? "review-required" : "not-flagged"}`;
    $("shift-chip").hidden = !domainShift;
    $("real-score").textContent = realPct == null ? "—" : `${realPct.toFixed(2)}%`;
    $("fake-score").textContent = pctText(fakePct);
    $("real-fill").style.width = `${Math.max(0, Math.min(100, realPct ?? 0))}%`;
    $("fake-fill").style.width = `${Math.max(0, Math.min(100, fakePct ?? 0))}%`;
    $("image-size").textContent = item.image
      ? `${item.image.width} × ${item.image.height}`
      : (batchCount > 1 ? `${batchCount} IMAGES SUBMITTED` : "—");
    $("model-epoch").textContent = item.model?.checkpoint_epoch == null ? "—" : `E${item.model.checkpoint_epoch}`;
    $("result-device").textContent = (item.gpu_name || item.device || "—").toUpperCase();
    $("result-notice").textContent = item.processing_error
      || (domainShift
        ? `${item.analysis?.domain_shift_reason || "Views disagree materially."} ${item.notice || ""}`.trim()
        : item.notice || "Fail-closed readout: a below-threshold result is never proof of authenticity.");
    $("tech-input").textContent = String(item.model?.input || "multi-view RGB + 6 forensic maps").toUpperCase();
    $("tech-processing").textContent = `${item.image?.processed_size || 224} × ${item.image?.processed_size || 224} · ${item.analysis?.views || 1} VIEWS`;
    $("tech-model").textContent = String(item.model?.name || "The Oracle Hybrid Image Detector").toUpperCase();
    $("tech-decision").textContent = String(item.model?.decision_rule || `FAKE SCORE ≥ ${thresholdPct.toFixed(2)}%`).toUpperCase();
    $("tech-device").textContent = (item.gpu_name || item.device || "—").toUpperCase();
    renderDomain(item);
    renderWhy(item.why);
    renderViews(item);
  };

  const renderDomain = (item) => {
    const predictions = Array.isArray(item.domain_predictions) ? item.domain_predictions : [];
    if (predictions.length) {
      $("domain-breakdown").hidden = false;
      const confidence = item.domain_head_confidence;
      $("domain-head-method").textContent = confidence
        ? `SIX-WAY HEAD · ${String(confidence).toUpperCase()} CONFIDENCE`
        : "SIX-WAY HEAD · SOFTMAX";
      $("domain-prob-list").replaceChildren(...predictions.map((entry) => {
        const row = document.createElement("div");
        row.className = `view-row domain-row ${entry.kind}`;
        const name = document.createElement("span");
        name.textContent = String(entry.label).toUpperCase();
        const track = document.createElement("span");
        track.className = "view-track";
        const fill = document.createElement("i");
        fill.style.width = `${Math.max(0, Math.min(100, Number(entry.probability_percent)))}%`;
        track.append(fill);
        const value = document.createElement("b");
        value.textContent = `${Number(entry.probability_percent).toFixed(1)}%`;
        row.append(name, track, value);
        return row;
      }));
      $("domain-fit").hidden = true;
      $("domain-fit").textContent = "";
      return;
    }
    $("domain-breakdown").hidden = true;
    $("domain-prob-list").replaceChildren();
    const fit = item.domain;
    const fitParts = [];
    if (fit?.nearest_fake) fitParts.push(`fake side: ${fit.nearest_fake.label.toLowerCase()} (avg ${fit.nearest_fake.mean_fake_score_percent}%)`);
    if (fit?.nearest_real) fitParts.push(`real side: ${fit.nearest_real.label.toLowerCase()} (avg ${fit.nearest_real.mean_fake_score_percent}%)`);
    $("domain-fit").hidden = !fitParts.length;
    $("domain-fit").textContent = fitParts.length
      ? `Closest trained score profile — ${fitParts.join(" · ")}. Proximity to a training distribution, not an identification.`
      : "";
  };

  const renderBatch = (result) => {
    const items = result.items;
    const container = $("batch-results");
    const summary = document.createElement("p");
    summary.className = "batch-summary";
    summary.textContent = `${result.summary.fake_like_count || 0} fake-like · ${result.summary.review_required_count || 0} review · ${result.summary.domain_shift_count || 0} domain shift · mean ${pctText(result.summary.mean_fake_score_percent)}`;
    const rows = items.map((item, index) => {
      const row = document.createElement("button");
      row.type = "button";
      const rowTone = item.verdict?.tone || (item.label === "fake-like" ? "fake" : item.flagged_for_review ? "review" : "real");
      row.className = `batch-result-row ${rowTone === "fake" ? "flagged" : rowTone === "review" ? "review-required" : "not-flagged"}${index === 0 ? " selected" : ""}`;
      const name = document.createElement("span");
      name.textContent = item.filename || `image ${index + 1}`;
      const score = document.createElement("b");
      score.textContent = pctText(item.fake_score_percent);
      const label = document.createElement("small");
      label.textContent = item.processing_error ? "UNPROCESSABLE"
        : item.verdict?.code === "not-detected" ? "NOT DETECTED"
          : item.verdict?.code === "fake-like" || item.label === "fake-like" ? "FAKE-LIKE"
            : item.verdict?.code === "conflict" ? "CONFLICT"
              : item.flagged_for_review ? "REVIEW REQUIRED" : "NOT FLAGGED";
      row.append(name, score, label);
      row.title = item.processing_error || `Show the full readout for ${item.filename || `image ${index + 1}`}`;
      row.addEventListener("click", () => {
        container.querySelectorAll(".batch-result-row").forEach((element) => element.classList.toggle("selected", element === row));
        renderItem(item, { batchCount: items.length, index });
      });
      return row;
    });
    container.hidden = false;
    container.replaceChildren(summary, ...rows);
  };

  const renderDomainMap = (card) => {
    const domains = card?.domains || [];
    $("domain-caption").textContent = domains.length
      ? `Measured on the ${card.domain_split || "held-out"} split at the ${Number(card.threshold_percent).toFixed(2)}% cutoff. The checkpoint has one real/fake head: these rows are its measured reliability per domain, not a per-image label.`
      : "Per-domain metrics are unavailable in this checkpoint.";
    $("domain-grid").replaceChildren(...domains.map((domain) => {
      const cell = document.createElement("article");
      cell.className = `domain-cell ${domain.kind}${domain.evaluated ? "" : " unevaluated"}`;
      const top = document.createElement("div");
      top.className = "domain-top";
      const name = document.createElement("strong");
      name.textContent = domain.label;
      const badge = document.createElement("span");
      badge.className = `domain-badge ${domain.kind}`;
      badge.textContent = domain.kind === "fake" ? "SYNTHETIC" : "REAL";
      top.append(name, badge);
      const track = document.createElement("span");
      track.className = "domain-track";
      const fill = document.createElement("i");
      const barValue = domain.evaluated
        ? (domain.kind === "fake" ? Number(domain.rate) : 1 - Number(domain.rate))
        : 0;
      fill.style.width = `${Math.max(0, Math.min(100, barValue * 100))}%`;
      track.append(fill);
      const rate = document.createElement("p");
      rate.className = "domain-rate";
      if (!domain.evaluated) rate.textContent = "Train-only · not evaluated";
      else if (domain.kind === "fake") rate.textContent = `Caught ${(Number(domain.rate) * 100).toFixed(1)}% of ${Number(domain.n).toLocaleString()}`;
      else rate.textContent = `False alarms on ${(Number(domain.rate) * 100).toFixed(1)}% of ${Number(domain.n).toLocaleString()}`;
      cell.append(top, track, rate);
      cell.title = domain.evaluated
        ? `${domain.label}: average fake-class score ${(Number(domain.mean_fake_probability) * 100).toFixed(1)}%`
        : `${domain.label}: present in training only, so no held-out measurement exists.`;
      return cell;
    }));
  };

  const loadModelCard = async () => {
    try {
      const response = await fetch(`${apiBase}/api/model`, { cache: "no-store" });
      if (!response.ok) throw new Error(String(response.status));
      state.modelCard = await response.json();
      renderDomainMap(state.modelCard);
    } catch {
      $("domain-caption").textContent = "Per-domain metrics are unavailable on this deployment.";
    }
  };

  $("choose-button").addEventListener("click", () => input.click());
  input.addEventListener("change", () => useFiles(input.files));
  $("remove-button").addEventListener("click", clearFile);
  dropZone.addEventListener("click", (event) => {
    if (event.target.closest("button") || event.target.closest(".image-preview")) return;
    if (!state.files.length) input.click();
  });
  for (const eventName of ["dragenter", "dragover"]) dropZone.addEventListener(eventName, (event) => {
    event.preventDefault(); dropZone.classList.add("dragover");
  });
  for (const eventName of ["dragleave", "drop"]) dropZone.addEventListener(eventName, (event) => {
    event.preventDefault(); dropZone.classList.remove("dragover");
  });
  dropZone.addEventListener("drop", (event) => useFiles(event.dataTransfer.files));

  $("analyze-button").addEventListener("click", async () => {
    if (!state.files.length || !state.serviceReady || state.busy) return;
    state.busy = true; clearError();
    $("analyze-button").disabled = true;
    $("analyze-button").innerHTML = 'RUNNING <b>◌</b>';
    $("upload-status").textContent = "INFERENCE RUNNING ON THIS DEVICE";
    $("readout-status").textContent = "MODEL + SENSITIVITY PASSES";
    $("loading-caption").textContent = "Building six forensic maps…";
    setPanel("loading");
    const captionTimer = setTimeout(() => { $("loading-caption").textContent = "Scoring image and comparing signal families…"; }, 700);
    try {
      const form = new FormData(); state.files.forEach((file) => form.append("images", file));
      const response = await fetch(`${apiBase}/api/predict-batch`, { method: "POST", body: form });
      const result = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(result.detail || `Scoring failed (${response.status})`);
      state.lastResult = result;
      const items = Array.isArray(result.items) && result.items.length ? result.items : null;
      const isBatch = Boolean(items && items.length > 1);
      const scoreLabel = document.querySelector(".score-head span");
      if (scoreLabel) scoreLabel.textContent = isBatch ? "SELECTED IMAGE SCORE" : "FAKE-CLASS SCORE";
      if (isBatch) {
        $("readout-status").textContent = `${result.summary.fake_like_count || 0} OF ${result.count} FAKE-LIKE`;
        renderBatch(result);
        renderItem(items[0], { batchCount: items.length, index: 0 });
      } else if (items) {
        $("batch-results").hidden = true;
        $("batch-results").replaceChildren();
        $("readout-status").textContent = "ANALYSIS COMPLETE";
        renderItem(items[0], { batchCount: 1, index: 0 });
      } else {
        $("batch-results").hidden = true;
        $("batch-results").replaceChildren();
        $("readout-status").textContent = "ANALYSIS COMPLETE";
        renderItem(result, {});
      }
      $("upload-status").textContent = "INFERENCE COMPLETE";
      setPanel("scored");
    } catch (error) {
      setPanel("empty"); showError(error.message || "Could not score this image. Check the local model and try again.");
      $("upload-status").textContent = "ANALYSIS FAILED";
      $("readout-status").textContent = "ERROR";
    } finally {
      clearTimeout(captionTimer); state.busy = false;
      $("analyze-button").disabled = !state.files.length || !state.serviceReady;
      $("analyze-button").innerHTML = 'RUN ANALYSIS <b>↗</b>';
    }
  });

  checkApi();
})();
