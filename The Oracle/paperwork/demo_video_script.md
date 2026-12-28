# The Oracle — Demo Video Script + Recording Steps
## What we are recording

A short demo video of **The Oracle Signal Lab** — the local forensic UI that
ships with the checkpoint. The buyer sees: engine online, upload a real image,
get a low fake score with natural-sensor-noise / low-JPEG-recompression
explanations; upload a generated image, get a high fake score with
JPEG-recompression / luminance-variance / chroma-offset explanations.

The demo uses the **image checkpoint** `best.pt` (the frozen multi-domain
model: test AUC 0.971, FFPP AUC 0.992, synthetic-portrait TPR 0.985,
calibrated threshold 0.0685). This is verified and ready to record NOW — it
does not wait for the AV training run.

If the AV run lands first, the same UI + recording steps apply; the engine
status panel will then show the AV checkpoint and you can add a line about
"video and audio heads trained" to the narration.

---

## 0. Prerequisites (do these first)

On Colab (or the Windows box if CUDA works there — on this Windows box OpenCV
5.0 DLL load fails, so record on Colab where torch CUDA works):

1. Mount Drive: `/content/drive/MyDrive/The Oracle`.
2. Copy `best.pt` (or `best.calibrated.pt`) to the demo's api folder:
   ```
   cp /content/drive/MyDrive/The\ Oracle/data/runs/oracle-finetune-v1/best.calibrated.pt \
      /content/drive/MyDrive/The\ Oracle/oracle-demo/api/best.pt
   ```
   (Use `best.calibrated.pt` for the calibrated 0.0685 threshold in the demo —
   it is the file with the full per-domain test breakdown.)
3. Install the demo deps on Colab:
   ```
   pip install -q fastapi uvicorn python-multipart pillow
   ```
   (`torch`, `torchvision` already present on the GPU runtime.)
4. Start the backend:
   ```
   cd "/content/drive/MyDrive/The Oracle/oracle-demo/api"
   ORACLE_CHECKPOINT=/content/drive/MyDrive/The\ Oracle/oracle-demo/api/best.pt \
   uvicorn app:app --host 0.0.0.0 --port 8000
   ```
   Confirm the cell prints `Uvicorn running on http://0.0.0.0:8000` and the
   health check returns `{"status":"ready", "device":"cuda", ...}`.
5. Open the frontend in the browser:
   `http://<colab-host>:8000/` (or forward port 8000 via Colab's "Connect" →
   port forwarding, then open localhost:8000).

---

## 1. Video structure (≈ 90–120 seconds)

| Time | What is on screen | Narration (spoken or captions) |
|---|---|---|
| 0:00–0:08 | Title card: "The Oracle — Truth leaves a fingerprint." | "This is The Oracle. A forensic deepfake-detection engine that reads image, video, and audio signals and explains which ones moved a verdict." |
| 0:08–0:18 | Engine status panel: "ENGINE ONLINE", GPU name + VRAM, "EPOCH 5" (or the AV epoch), checkpoint tag. | "The engine loaded the checkpoint on a CUDA GPU. The image backbone is a verified multi-domain model — FF++ deepfake AUC 0.992, synthetic-portrait TPR 0.985, calibrated threshold 0.0685." |
| 0:18–0:26 | Upload zone empty state. Drag-and-drop a **real photo** onto the zone (or pick a file). | "Let's start with a real photograph." |
| 0:26–0:40 | Result panel: p(fake) low (e.g. ~4%), verdict "real-like", domain predictions (real photo high, FFPP low, synthetic portrait low), signal-family sensitivity (RGB / texture / color), and the top forensic channels (natural sensor noise, low JPEG recompression, …). | "The Oracle scores this real photo as real-like — around 4% fake. The channels it read most strongly were natural sensor noise and low JPEG recompression — exactly what you'd expect from a real camera image." |
| 0:40–0:48 | Pause on the channel explanation list. | "This is the important part: not just a score, but which forensic signals moved it." |
| 0:48–0:56 | Clear the result, drag-and-drop a **generated / AI image** onto the zone. | "Now an AI-generated image." |
| 0:56–1:12 | Result panel: p(fake) high (e.g. ~65–75%), verdict "fake-like", domain predictions (synthetic portrait high, synthetic art high, FFPP lower), signal-family sensitivity, and the top forensic channels (JPEG recompression, local luminance variance, blue-green chroma offset, …). | "The Oracle now scores this as fake-like — around two-thirds fake. The strongest signals are JPEG recompression, local luminance variance, and a blue-green chroma offset — the kinds of artifacts generative and face-swap pipelines leave behind." |
| 1:12–1:20 | Pause on the comparison: real vs generated scores side by side (you can keep both results visible or cut between them). | "Same engine, same threshold, two very different scores — and in both cases, an explanation of why." |
| 1:20–1:30 | Outro card: "The Oracle — image backbone frozen and verified. Video and audio heads in training. For a government deepfake-detection pipeline." | "The image backbone is frozen and verified across real photos, real art, FFPP deepfakes, and synthetic portraits. Video and audio heads are being trained now. This is the surface a reviewer uses to evaluate an image — locally, privately, with an explanation." |

Total: about 90 seconds. Leave room to breathe on the two result panels.

---

## 2. Which images to use

Pick two images the buyer can verify themselves later:

- **Real photo**: a real photograph you have rights to show — e.g. a COCO
  sample or your own photo. Prefer a natural-light, in-the-wild photo with
  some texture and a reasonable JPEG quality, so the "natural sensor noise /
  low JPEG recompression" explanation actually shows.
- **Generated image**: a clearly AI-generated image — e.g. a Midjourney /
  Stable Diffusion portrait or artwork. Prefer one with visible generation
  artifacts (smooth skin, odd chroma, repeating texture) so the
  "JPEG recompression / luminance variance / chroma offset" explanation reads
  as plausible.

Do not use a recognizable person's likeness without permission in a
government-facing demo. If you do not have a ready generated image, the
`verify_reality.py` script can download a Midjourney-style sample and a real
COCO sample and run the explainer on them — use its outputs as the source
images for the demo.

(If the AV run has landed by the time you record, you can also do a third
segment: upload a short video clip with audio and show the video-only,
audio-only, and fused verdicts — but only if `best.av.pt` exists and reloads.)

---

## 3. Recording steps

1. Start the backend as in §0.
2. Confirm `http://localhost:8000/api/health` returns `{"status":"ready", ...}`
   and `"device":"cuda"`.
3. Open `http://localhost:8000/` in the browser.
4. Start screen recording (OBS, or the OS screen recorder, or Colab's
   screen-share if you are presenting live).
5. Narrate or add captions per the §1 table.
6. For each image:
   - drag it onto the drop zone (or click "Choose file" and pick it),
   - wait for the result panel to populate,
   - pause ~2 seconds on the channel explanation list,
   - then clear / upload the next.
7. End on the outro card.
8. Stop recording, trim the start (backend startup) and any dead air.

Audio: record a voiceover separately if the screen recorder's mic is noisy;
sync by matching the "real-like" / "fake-like" verdict moments.

---

## 4. What if the AV run has landed

If `best.av.pt` exists at
`/content/drive/MyDrive/The Oracle/data/runs/oracle-av-v1/best.av.pt` and
reloads, you can either:

- keep the demo as-is on the image checkpoint (the frontend in this folder is
  the image demo; the AV checkpoint powers the same image head plus the new
  video/audio/fusion heads), or
- narrate an added line: "The same engine now also trains on video and audio —
  the video head reads a 3D stencil over the frame grid, the audio head reads
  a 2D stencil over the spectrogram, and the fusion head combines them with
  masked attention so missing modalities still run."

To point the demo at the AV checkpoint instead of `best.pt`, set
`ORACLE_CHECKPOINT` to the AV file path when starting uvicorn. Note: the
frontend's image-only endpoints still work on the AV checkpoint because the AV
checkpoint contains the frozen image backbone; the video/audio endpoints are a
separate surface (not this UI) unless you add them to the demo app.

---

## 5. Fallback if CUDA fails on the recording machine

On this Windows box, `torch.cuda` historically errored ("Found no NVIDIA
driver") and OpenCV 5.0 failed to load DLLs. If CUDA does not work where you
record:

- start uvicorn on CPU (`DEVICE` falls back to CPU automatically),
- accept that inference is slower (still works for a demo),
- and note in the video: "Running on CPU here for the recording; in
  deployment it runs on a CUDA GPU."

The demo is functional on CPU; it is just slower. Do not let a Windows
OpenCV/CUDA issue block the demo recording — record on Colab where CUDA
works, or record the CPU path with the caveat.

---

## 6. Files reference

- Frontend: `oracle-demo/public/index.html`, `app.js`, `styles.css`,
  `config.js`.
- Backend: `oracle-demo/api/app.py` (FastAPI; endpoints
  `GET /api/health`, `GET /api/model`, `POST /api/predict`,
  `POST /api/predict-batch`).
- Checkpoint: `oracle-demo/api/best.pt` (symlink/copy of
  `data/runs/oracle-finetune-v1/best.calibrated.pt` for the calibrated
  0.0685 threshold and full per-domain breakdown).
- Local launcher: `oracle-demo/run_oracle_local.bat` / `.ps1`.
- Verifier: `verify_reality.py` (downloads real COCO vs Midjourney, runs
  `explain_image_path`, reports per-class accuracy + reasons).
