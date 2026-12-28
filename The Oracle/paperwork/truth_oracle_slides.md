# Truth Oracle — Architecture Overview
## Slide deck text (copy into PowerPoint / Google Slides)

---

### Slide 1 — Title
**The Oracle**
**Truth leaves a fingerprint.**

Audiovisual deepfake detection engine.
Frozen multi-domain image backbone + trainable video, audio, and fusion heads.

Prepared for: government deepfake-detection procurement.
Status: image backbone verified; audiovisual branches in training.

---

### Slide 2 — The problem
**What we are solving**

- Modern deepfakes are no longer a single-modality problem.
  - Face-swap video with synthetic audio (TTS voice cloning).
  - Fully generated images and portraits.
  - Re-encoded, frame-edited, screen-captured fakes that survive naive detectors.
- A detector that only looks at one signal family is brittle:
  - JPEG recompression, re-encoding, resolution changes, and color grading can
    suppress the artifacts a single-head model was trained to see.
- Government buyers need a system that:
  - reasons across image, video, and audio, and
  - explains *which forensic signal* moved a verdict, not just a score.

**The Oracle is built for exactly that.**

---

### Slide 3 — Architecture at a glance
**Three heads, one frozen backbone**

                              ┌─────────────────────────────┐
   Image (per frame)          │   FROZEN IMAGE BACKBONE      │
   ──────────────────────────▶│   isotropic-stencil (ISN)     │
                              │   512-d penultimate features   │
                              │   + 6 forensic channels        │
                              └──────┬──────────┬────────────┘
                                     │          │
                    3D stencil       │          │  2D stencil
                    over (T,S,S)     │          │  over (freq,time)
                    18 neighbours    │          │  5 forensic channels
                    8×8 grid = 512   │          │  log-mel, Δ, ΔΔ,
                    nodes            │          │  frame-contrast,
                                     │          │  high-band ratio
                              ┌──────▼───┐  ┌──▼────────┐
                              │ VIDEO    │  │ AUDIO      │
                              │ HEAD     │  │ HEAD       │
                              └────┬─────┘  └────┬───────┘
                                   │             │
                                   ▼             ▼
                              ┌─────────────────────────────────┐
                              │   FUSION HEAD                    │
                              │   cross-attention both ways      │
                              │   null tokens + masked attention  │
                              │   (missing modality → learned     │
                              │    null token, not zero)          │
                              └────────┬────────────┬───────────┘
                                       │            │
                                 FUSED      VIDEO-only   AUDIO-only
                                 verdict     verdict      verdict
                                       │            │
                                       ▼            ▼
                                 Three AUCs    Three AUCs   Three AUCs
                                 (reported)   (reported)   (reported)

Key design points:
- The image backbone is **frozen**. It is not fine-tuned during the AV run.
  Image-side behaviour is preserved, not regressed.
- Three **separate** heads (fused / video / audio), each with its own loss.
  A single logit would collapse the per-modality evidence.
- Missing modalities use **learned null tokens + key-pad masks**, not zeros.
  A clip with no audio still runs the full model; the audio head receives a
  null token instead of a silent zero tensor.
- Video branch: 3D stencil over (T, S, S), 18 neighbours,
  1 ≤ ‖d‖² ≤ 2, 8×8 grid = 512 nodes. No CNN, no RNN.
- Audio branch: 2D stencil over (freq, time) on 5 forensic channels.
  No CNN, no RNN.

---

### Slide 4 — The frozen image backbone (the strongsell)
**Already a verified multi-domain model**

The image backbone is the result of a prior fine-tuning run
(`oracle-finetune-v1/best.pt`, 48 MB, epoch 5, frozen).

Verified numbers (held-out / out-of-distribution evaluation):

| Domain | Metric | Value |
|---|---|---|
| Deepfake faces (FF++) | AUC | **0.992** |
| Synthetic portraits | TPR | **0.985** |
| Synthetic artwork | TPR | 0.848 |
| Real artwork | FPR | 0.044 |
| Real photos | FPR | 0.175 |
| Overall test | AUC | **0.971** |
| Overall test | accuracy | 0.911 |
| Overall test | balanced accuracy | 0.913 |
| Overall test | recall (fake) | 0.941 |
| Overall test | FPR (real) | 0.115 |

Calibrated operating point (criterion: FPR, max FPR 0.10):
- Threshold: **0.0685**
- Validation TPR (fake): 0.9816
- Validation FPR (real): 0.0988

Image-side parameters: 12,427,217 (frozen).
Trainable AV parameters added by the AV run: 1,694,627.
Image branch receives NO gradient during AV training.

This is the number a government buyer recognizes: a model that already
generalizes across real photos, real art, FFPP deepfakes, and synthetic
portraits, and that is **preserved as-is** when we add video and audio.

---

### Slide 5 — Why freeze the backbone
**We do not regress the image detector to add video and audio**

If we fine-tuned the image backbone on the audiovisual corpus, we would
risk:
- losing the cross-domain calibration that gives 0.971 test AUC and
  0.992 FFPP AUC, and
- entangling image forensics with video/audio signals the image backbone
  was never trained to see.

Instead:
- the image backbone stays frozen at its verified checkpoint, and
- the video, audio, and fusion heads are trained on top of it.

The image head still reports the same forensic signals (JPEG recompression,
local luminance variance, blue-green chroma offset, and others) for every
frame; the video head aggregates frame-to-frame structure over an 8×8 grid,
and the fusion head learns how to combine image + video + audio evidence.

Result: the image-side numbers in Slide 4 are a *floor*, not something we
spend the AV run trying to recover.

---

### Slide 6 — Forensic channels (what the model actually reads)
**Not a black box — a set of forensic signal families**

The image backbone reads 6 forensic channels per frame in addition to the
learned ISN features:

1. **JPEG recompression** — double-compression and quantization artifacts.
2. **Local luminance variance** — unnatural smoothness / sharpening.
3. **Blue-green chroma offset** — color-channel inconsistencies common in
   generative and face-swap pipelines.
4. **Spectral anomalies** — frequency-domain artifacts.
5. **sensor/noise-family signal** — inconsistent or absent sensor noise.
6. **motion/contrast forensic cue** — per-frame contrast structure.

(Exact channel names and descriptions are exposed to the demo frontend so a
reviewer can see *which* signals moved a verdict, not just the score.)

Audio branch channels (5):
- log-mel spectrogram
- Δ (first difference)
- ΔΔ (second difference)
- frame-contrast
- high-band ratio

These are computed with `torchaudio` (MelSpectrogram + STFT), 5 × 64 × T,
then pooled to (5, 16, 24) inside the audio branch.

---

### Slide 7 — Missing-modality handling
**A real system sees partial data**

In the field you will not always have video, or audio, or both.

The Oracle does not fall back to zeros when a modality is missing.
Instead:
- each modality has a **learned null token**,
- a **key-pad mask** tells the fusion attention which tokens are real and
  which are null, and
- the fused, video-only, and audio-only heads can all run on the same
  forward pass.

Practical consequences:
- image-only input → image head + fusion head still produces a verdict
  (the video and audio heads receive null tokens).
- video-only (no audio) → video head runs, audio head receives null token,
  fusion head masks out the missing audio.
- audio-only (no video) → audio head runs, video head receives null token,
  fusion head masks out the missing video.

This is why the demo can be run on a single image today and still be a real
Oracle, and why the same binary can later take video, audio, or both.

---

### Slide 8 — The demo (what the buyer sees)
**The Oracle Signal Lab — a local forensic UI**

A privacy-conscious local web UI (FastAPI backend + static frontend) that:

1. Loads the checkpoint on startup (CUDA if available, else CPU).
2. Shows engine status: ONLINE, GPU name + VRAM, checkpoint epoch.
3. Accepts a single image (drag-and-drop or file pick; JPEG/PNG/WebP/BMP).
4. Returns:
   - **p(fake)** score from 0 to 100.
   - **verdict** (real-like / fake-like) at the calibrated threshold.
   - **domain predictions** (FFPP, synthetic portrait, synthetic art,
     Photoshop-style edits, real photo, real artwork) as measured
     reliability — never generator identification.
   - **forensic signal-family sensitivity** — how much each of
     RGB appearance, texture & frequency, and color & compression moved
     the score.
   - **channel-level explanations** — which forensic channels contributed.

A reviewer can upload a real photo and see a low fake score with natural
sensor-noise / low-JPEG-recompression explanations, then upload a generated
image and see a high fake score with JPEG recompression / luminance variance
/ chroma-offset explanations.

---

### Slide 9 — Training data (tonight's AV run)
**What the audiovisual branches are trained on**

**Audio — garystafford / deepfake-audio-detection**
- 6 TTS systems, CC-BY-4.0, commercially clean.
- Balanced real/fake clips (target 900 real + 900 fake = 1800; tonight's
  run may start smaller if the HF rows server is down, then scale up).
- Used to train the audio head and the fusion head's audio evidence.

**Video — UniDataPro / deepfake-videos-dataset (tonight)**
- Hosted mp4 src URLs on the HF rows server.
- CC-BY-NC-ND 4.0 (non-commercial, no derivatives).
- Used tonight to prove the video head trains on real labelled video.
- **For a sellable video head, swap this later** for a commercially-clean
  video corpus:
  - a mounted local copy of FakeAVCeleb under `--video-root` (structurally
    correct 4-way video+audio labels), or
  - belkhir-nacim/deepfake-videos after gating (CC-BY-4.0 scale).

**Frozen image backbone** (the strongsell, preserved across the AV run):
- multi-domain model, test AUC 0.971, FFPP AUC 0.992,
  synthetic-portrait TPR 0.985, calibrated threshold 0.0685.

---

### Slide 10 — License caveat (say this to the buyer)
**What is commercially clean, what is not (yet)**

- **Frozen image backbone**: verified multi-domain model, numbers as in
  Slide 4. Frozen in the AV run, so these are preserved.
- **Audio**: garystafford/deepfake-audio-detection — CC-BY-4.0, commercially
  clean. The audio head and fusion audio evidence are trained on this.
- **Video tonight**: UniDataPro/deepfake-videos-dataset — CC-BY-NC-ND 4.0,
  **non-commercial, no derivatives**.
  - This is fine for proving the video head trains and for an internal
    demo, but **not for a sold product**.
  - For the final sellable video head, mount a commercially-clean video
    corpus (FakeAVCeleb local copy for 4-way labels, or belkhir-nacim/
    deepfake-videos after gating) and re-run.
- **To assert commercial audio generalization**, hold out ASVspoof 2019/2021
  as a never-trained-on test set, and split GaryStafford by TTS system if
  generator labels are available (generator-disjoint evaluation).

Bottom line for the buyer: the image backbone is commercially usable and
SOTA-grade; the audio head is trained on commercially clean data; the video
head is trained tonight on a non-commercial corpus and must be re-trained on
a clean corpus before sale. That is a stated, dated caveat, not a hidden one.

---

### Slide 11 — Expected deliverables from tonight's run
**What the AV run produces**

From a successful run, the output directory contains:
- **best.av.pt** — the trained audiovisual model. Reloads, carries the
  frozen image backbone + trained video/audio/fusion heads + threshold.
  Reports fused, video-only, and audio-only AUC.
- **last.pt** — last training checkpoint (for resume).
- **av_history.csv** — per-epoch fused/video/audio AUC and losses.
- **av_run_config.json** — exactly what was run (checkpoint, train/val
  manifest paths, epochs, batch size, learning rates, frames, image size,
  patience, device).
- **audio_manifest/{train,val,test}.csv** — GaryStafford manifest (if
  audio was large enough).
- **video_manifest/{train,val,test}.csv** — video manifest (if video was
  large enough).

Reload test (what we will show the buyer):
- `OracleAVDetector(str(best.av.pt), frames=8, video_grid=8, audio_time_bins=24)`
  reloads cleanly.
- Run the val manifest through it.
- Report fused AUC, video-only AUC, audio-only AUC, and class balance.

If the video head trained (UniDataPro cooperated): report all three.
If the video head trained blind (UniDataPro did not resolve enough): report
audio AUC + fused AUC, and state honestly that the video head is untrained.

---

### Slide 12 — Roadmap to a sellable product
**What happens after tonight**

1. **Scale the AV run** once the HF rows server cooperates:
   - audio back to 900 real + 900 fake (full GaryStafford).
   - video back to the full UniDataPro split.
2. **Swap the video corpus** for a commercially-clean one before any sale:
   - mount FakeAVCeleb locally (4-way labels) and re-run, or
   - gate and use belkhir-nacim/deepfake-videos (CC-BY-4.0).
3. **Audio generalization evidence**:
   - add ASVspoof 2019/2021 as a never-trained-on held-out test set, and
   - split GaryStafford by TTS system if generator labels exist (generator-
     disjoint evaluation).
4. **Calibration & threshold review** for the target operating point
   (currently FPR criterion, max FPR 0.10, threshold 0.0685).
5. **Integration**:
   - the `oracle-demo` local UI becomes the buyer evaluation surface, and
   - the same checkpoint powers batch scoring via `/api/predict-batch`.

---

### Appendix A — Numbers reference card
Keep this handy for Q&A.

**Image backbone (frozen, verified):**
- test AUC 0.971, accuracy 0.911, balanced accuracy 0.913,
  recall_fake 0.941, FPR_real 0.115.
- FFPP AUC 0.992.
- synthetic_portrait TPR 0.985, synthetic_art TPR 0.848.
- real_art FPR 0.044, real_photo FPR 0.175.
- calibrated threshold 0.0685 (criterion FPR, max FPR 0.10,
  validation TPR_fake 0.9816, validation FPR_real 0.0988).

**AV run (tonight):**
- audio: garystafford/deepfake-audio-detection, CC-BY-4.0, 6 TTS systems.
- video tonight: UniDataPro/deepfake-videos-dataset, CC-BY-NC-ND 4.0.
- image backbone frozen (12,427,217 params); AV heads trainable
  (1,694,627 params).
- video head: 3D stencil, (T,S,S), 18 neighbours, 1≤‖d‖²≤2, 8×8=512 nodes.
- audio head: 2D stencil, (freq,time), 5 channels → (5,16,24).
- fusion: cross-attention both ways, null tokens, masked attention.

---

### Appendix B — What NOT to claim
- The video head tonight is trained on a **non-commercial** corpus
  (UniDataPro, CC-BY-NC-ND). Do not represent it as a sold product's video
  head until it is re-trained on a clean corpus.
- Domain predictions are **measured reliability**, not generator
  identification. Do not claim the model names the generator.
- The image backbone's numbers are **held-out / out-of-distribution
  evaluation**, not training-set performance. Say so.
- Audio generalization to **unseen TTS systems / languages** is not yet
  evidenced by ASVspoof held-out results — that is a later step.
