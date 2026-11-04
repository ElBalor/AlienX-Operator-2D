# The Oracle — local GPU image demo

## Run it on the Victus

Double-click `run_oracle_local.bat`. It checks that the selected Python has CUDA enabled, loads `api/best.pt` onto the laptop GPU, starts the local app, and opens the browser at `http://127.0.0.1:7860`. Keep the launcher window open while using it; press Enter in that window to stop the server. The script intentionally refuses to start in CPU mode so you can confirm the GTX 1650 is active.

The local server binds only to `127.0.0.1`; uploaded images stay on the laptop and are processed in memory. The API serves the editable page from `web/public/` and uses the checkpoint copied into `api/best.pt`.

If the launcher says CUDA is unavailable, activate the Python environment that already has CUDA-enabled PyTorch, then double-click again. Do not install `requirements.txt` into that environment: it contains CPU-only PyTorch pins for the Vercel deployment. Local Python needs `torch`, `torchvision`, `fastapi`, `uvicorn`, `python-multipart`, `numpy`, and `Pillow` already available.

## What the result shows

- The real-like and fake-like scores, the stored validation threshold, and the resulting real-like or AI/fake-like decision, plus the model's own decision text.
- A “Why this score” panel that masks RGB, texture/frequency, and color/compression inputs in turn and reports how much the fake-like score changes. This is model sensitivity, not a causal explanation, heatmap, or proof. The detector's fake class covers manipulation-like examples; it cannot identify a specific AI generator.
- A “Signal channels” panel with the score of every view the model scores (one full-frame letterbox view plus aspect-aware crops), the aggregation rule, and the spread between views. A wide spread raises the DOMAIN SHIFT flag, which means the aggregate score should be treated as out-of-distribution review.
- The active device, model name, decision rule, and checkpoint epoch; the technical readout and the exported JSON contain the complete API response.
- A “Trained domains” map below the workspace, loaded from `GET /api/model`: every domain the checkpoint was fitted and evaluated on, with the detection rate it actually measured on synthetic domains and the false-alarm rate on real ones. Photoshop-style edits are marked train-only because no held-out measurement exists.
- Up to eight images per run. Each row in the batch list is selectable and loads that image's full readout (score, sensitivity, channels, metadata). Unprocessable files are reported per row instead of failing the run.

### One verdict, not two

The readout never shows the binary head and the domain head as separate answers. `_resolve_verdict` combines them:

| Binary head | Domain head top class | Headline |
|---|---|---|
| above threshold | synthetic class | **AI-GENERATED OR MANIPULATED**, naming the closest domain |
| above threshold | real class | **CONFLICTING SIGNALS** — review by hand |
| below threshold | real class | **NOT DETECTED AS SYNTHETIC**, naming the closest domain |
| below threshold | synthetic class | **CONFLICTING SIGNALS** — review by hand |
| below threshold | head absent | **UNCONFIRMED — REVIEW** (fail-closed) |

Batch rows use the same verdict, so a list can never say "review" for an image whose panel says "not detected as synthetic".

### Six-domain head (optional)

If the checkpoint contains a head trained by `finetune/train_domain_head.py`, the readout adds a **DOMAIN BREAKDOWN** with the softmax over the six trained domains and a confidence band (`LOW` under 40% top probability, `MODERATE` under 65%). With no head in the checkpoint the panel is hidden and the score-proximity line is shown instead, clearly labelled as proximity.

The head is not part of the released checkpoint yet: `api/best.pt` is binary only, so production currently shows the proximity line. To enable real domain predictions, train the head on the mixture and point `ORACLE_CHECKPOINT` at the merged checkpoint (or replace `api/best.pt`).

### What the model can and cannot say

The checkpoint has **one real/fake head**. It answers “does this look synthetic or manipulated?”; it does not have a per-generator or per-domain classifier, so it cannot declare “this is AI art” rather than “this is a deepfake”. The trained-domains map reports measured reliability per domain, and the readout's “closest trained score profile” line compares this image's score against the average score the checkpoint produced on each domain. That is proximity to a training distribution, clearly labelled as such, not an identification.

Reliability is uneven: deepfake faces are caught at about 99% but AI artwork at about 85%, and real photographs are the most likely to be flagged (about 17.5% false alarms at this threshold).

The model handles one still image per request (JPEG, PNG, WebP, BMP; up to 4 MB and 20 megapixels). It does not analyze video or audio. Its softmax score is not calibrated confidence.

## Frontend file and Vercel copy

The editable source UI is exactly `web/public/index.html`, `web/public/styles.css`, `web/public/app.js`, and `web/public/config.js`. `api.app` serves this folder locally. Vercel serves a synchronized copy from the project-root `public/` directory. Run `./sync_frontend.ps1` after changing the UI and before a Vercel redeploy.

## Vercel

The live Vercel project is configured from this `oracle-demo` directory. After syncing the frontend, redeploy with:

```powershell
./sync_frontend.ps1
vercel --prod
```

Vercel runs the same endpoint on CPU; the local launcher is the path for GPU inference on the GTX 1650. The Vercel project uses the Large Functions setting because the PyTorch dependency bundle is larger than the standard Python-function limit. Uploads are limited to 4 MB to stay below Vercel's request-body limit.

## Checkpoint evidence and release

The included checkpoint is epoch 5 of the `oracle-finetune-v1` run, recalibrated on the validation split (threshold 0.0685 at about 10% FPR). Held-out test results: FF++ ROC-AUC 0.992 with 0.990 TPR at 0.139 FPR, synthetic portraits AUC 0.988, synthetic art AUC 0.930, real photo/art negatives AUC 0.974; macro bucket AUC 0.971. Synthetic artwork is the weakest bucket and real photos carry the highest false-positive rate. Those measurements do not guarantee results on images from other sources.

The checkpoint was trained using an FF++-derived dataset. The user confirmed written permission for this public hosted demo; retain that permission with the release records. Confirm that its scope covers the model hosting and the intended non-commercial/commercial use. The parent AlienX codebase has AGPL-3.0 licensing context; review code, model, dataset, and hosting terms together before resale or relicensing.
