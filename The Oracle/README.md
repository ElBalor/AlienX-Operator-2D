# The Oracle

A multimodal deepfake detector where **the operator is not a convolution**. One
isotropic stencil sees an image, a video and a spectrogram; there is no CNN, no
pretrained backbone, and no separate "image model" bolted onto an "AV model".

Four decisions come out of one forward pass:

| head | question it answers |
| --- | --- |
| `image` | which manipulation type this still image is (per frame, averaged) |
| `video` | which manipulation type the motion is |
| `audio` | which manipulation type the speech is |
| `fused` | which manipulation type the pair is jointly |

The answer is not just real/fake: every head names the manipulation family
(`real`, `deepfake`, `face2face`, `faceswap`, `neuraltextures` by default,
configurable via `num_classes`), so a clip can be told apart as a deepfake vs.
a reenactment vs. a fully synthetic generation instead of a single fake bit.

I keep them separate on purpose: a corpus where audio is trivially separable and
video is not will otherwise report a great "multimodal" score that is really one
stream wearing a costume.

---

## 1. The operator

A modality is a field sampled on a lattice — `(y, x)` for an image, `(time, y, x)`
for a video, `(frequency, time)` for audio. The operator is always the same five
steps (`oracle/stencil.py`):

1. **Isotropic neighbourhood.** 24 offsets inside a disc of radius `sqrt(8)` in
   2D, 18 offsets with `1 <= ||d||^2 <= 2` in 3D. Circular, so there is no
   preferred direction to leak into the filters — that is what kills the 45°
   residual an 8-way stencil leaves behind.
2. **Local frame.** At every node, `e1` is the normalised gradient of the
   *physical* field, with a deterministic fallback: the dominant eigenvector of
   the field's inertia tensor, sign-anchored to the field's weighted centroid so
   the frame is a function of the data and not of `eigh`'s arbitrary sign.
3. **Frame-relative geometry.** Every offset is projected into the node's frame,
   and every distance is divided by the node's own neighbour spacing `sigma`.
   Scale and rotation cancel *before* any learning happens.
4. **Harmonic gating.** The message weight is
   `sigmoid(W · [cos2a, sin2a, cos4a, sin4a]) * exp(-0.5 (d/sigma_k)^2)` — even
   harmonics, so the gate is invariant under `a -> a + pi`, times a Gaussian
   radial taper.
5. **Weighted-mean aggregation**, a pointwise node update, and a residual scaled
   by a learnable `res_scale` that starts at `0.1`.

There is no kernel. The operator depends on `||x_j - x_i|| / sigma_i` and on
frame-relative angles only, so it is the same operator at any resolution, any
rotation and any sampling. **That is what "the grid cannot collapse" means,
and it is measured, not asserted** (section 3).

Above the stack sit two mixers:

* **`ComplexQSA`** — attention whose score is
  `Re(q k*) cos(dphi) + Im(q k*) sin(dphi)`, where `dphi` is the difference of
  node-frame azimuths. Two nodes with similar features and opposite frame
  orientations do not attract. In the Gross-Pitaevskii runs ablating this phase
  mechanism cost 108.6x MSE, so it is load-bearing, not decoration.
* **`ThermalDeltaScan`** — see below.

### Which field builds the frame

**Luminance builds the frame; the six forensic channels ride along as slots.**

This is a correction I made after reading the Gross-Pitaevskii fix arc in
`../PAPER.md`. In GP, taking the frame source as `|psi|^2` instead of
`|psi|^2 |grad arg psi|^2` produced a 14x improvement, because the frame has to
be built by the *physical* field that defines directions in the domain, while
derived responses are transported quantities. The Oracle previously built its
frame from the high-pass channel: a derived residual that is near zero on every
smooth region. On those nodes the fallback fires and hands out the *global*
inertia vector — the same direction everywhere. A frame that is identical at
every node is not a frame; the angular gate collapses into a fixed harmonic
weight and the stencil has quietly become a fixed filter, i.e. a CNN.

So the node features are `[RGB, six forensic channels, (x·e1, x·e2[, x·e3]), z]`:
the scene defines the frame, the forensic evidence travels inside it.

Absolute `(x, y)` is deliberately **not** fed in. Raw coordinates are exactly
the coordinate artifact that should vanish before learning — and it is why the
model used to drift under rotation. Expressing node position in its own frame is
what makes the square-group test below bit-exact.

---

## 2. The thermal delta scan

A delta-rule write is only valid while the stored key still predicts the incoming
value. Heat is how fast the node's local field is changing, which is exactly how
fast that key decorrelates. So the decay gate is driven by the node's thermal
state instead of by a free linear projection:

```
T_k      = rho * T_{k-1} + (1 - rho) * ||message_k||^2      (leaky integral)
gamma_k  = sigmoid(W T_k + b)                               (per channel)
S_k      = gamma_k * S_{k-1}
S_k      = S_k + beta_k (v_k - S_k k_k) k_k^T               (delta write)
y_k      = S_k q_k
```

A hot node forgets fast because its memory is already stale; a cold node keeps
it. `gamma` starts closed (zero-initialised gate), `beta` starts small, and
`res_scale` starts at `0.05`, so training opens the memory as the data asks for
it instead of the branch starting as a high-gain recurrence.

The scan runs over **wavefronts, not a sort**. Each node is assigned softly (a
Gaussian kernel over shell centres) to a shell of the projection
`s_i = x_i · e1_i`. Under a rotation the coordinates and the frame rotate
together, so `s` does not change and neither does the assignment. A sort or a
hard binning would be piecewise constant in `s`, and a node crossing a boundary
under a sub-pixel resampling perturbation would produce a jump the recurrence
amplifies. The kernel makes the whole scan a continuous function of the
geometry.

For video the shells are taken per frame, so the scan travels frame by frame and
along the field inside each frame — the stencil lives through the clip instead
of being evaluated on each frame separately.

Three different objects, deliberately not merged:

* `HeatSensor` — a leaky integrate-and-fire read-out over the **autoregressive
  residual**. A score ("the physics was violated here"), not a state.
* `SelectiveSSM.dt` — a per-token **timestep** for the sequence scan.
* the thermal state above — a **per-node scalar** that drives the delta gate.

---

## 3. What is measured

Ran on the code in this folder, on an untrained network, so the numbers describe
the architecture's geometry and not a fit:

| property | measurement |
| --- | --- |
| convolution anywhere | 0 modules, 0 parameters named `conv` |
| pretrained weights | none; `torchvision` is not imported |
| rotation 90° / 180° / 270° (exact) | **0.0 – 6e-08** change in predicted probability |
| rotation 13° (bilinear resampling) | <= 0.002 |
| rotation 45° (worst case for a square lattice) | <= 0.05 |
| resolution 64 -> 128 -> 256 -> 512 px | spread 3.5e-4 |
| 64 -> 256 px on the current model | spread 2.2e-4 |

The 90/180/270 case is the important one: a bilinear rotate is *not* a symmetry
of a sampled image, but a square-group turn is, and the operator is bit-exact
under it. The arbitrary-angle residual is the interpolator, not the geometry —
which is why the equivariance test uses a band-limited field.

These are enforced by `tests/test_architecture.py`, not just claimed here:

```bash
python -m pytest tests -q      # 11 passed
```

---

## 4. Layout

```
oracle/
  stencil.py     geometry: lattices, local frames, stencil blocks, QSA, thermal scan
  branches.py    the three branches (image / video / audio) over that geometry
  heads.py       SSM, autoregressive head, heat sensor, Log-Born readout, fusion
  model.py       OracleMultimodal - one model, four decisions
  features.py    the six deterministic forensic channels
  audio_features.py  the audio evidence channels
  dataset.py     clip manifest + decoding
train.py         one multimodal trainer
demo.py          score one image / video / audio file
run_on_colab.py  one Colab cell: data, manifests, training
tools/           manifest builders
tests/           architecture guarantees
```

---

## 5. Running it

```bash
pip install torch torchaudio av scikit-learn

# manifests: data/manifests/{train,val}.csv with columns
#   path, video_label, audio_label, group, audio_path, pairing
python tools/build_manifest.py audio --n 200 --output data/manifests/audio
python tools/build_manifest.py video --video-root /path/to/videos --n 300 \
       --output-dir data/manifests/video
# FaceForensics++ (real manipulation types: deepfake/face2face/faceswap/neuraltextures)
python tools/build_manifest.py ffpp --root /path/to/FaceForensics++ \
       --compression c23 --output-dir data/manifests/ffpp --limit 300

python train.py --train data/manifests/train.csv --val data/manifests/val.csv \
                --output data/runs/oracle --epochs 20 --batch-size 8

# Truth-Oracle (universal) preset: AI-generated art + real art + deepfakes
python tools/build_manifest.py image-folder --root data/images \
       --class-names real ai_generated real_art --output-dir data/manifests/image
python train.py --train data/manifests/train.csv --val data/manifests/val.csv \
                --output data/runs/oracle --epochs 20 --batch-size 8 \
                --preset universal

python demo.py --checkpoint data/runs/oracle/best.pt --input interview.mp4
python demo.py --checkpoint data/runs/oracle/best.pt --input photo.jpg
```

`train.py` prints all four AUCs every epoch. `demo.py` prints all four
probabilities and the physics-violation spike rates, and reports a missing
modality as absent rather than folding it into the fused score.

Everything in one go on Colab: `run_on_colab.py`.
Everything in one go on Kaggle: `run_on_kaggle.py` (or `bash run_on_kaggle.sh` for background).

### Frontend demo

```bash
cd demo
# Windows:  run_demo.bat
# Unix:     bash run_demo.sh
# then open http://127.0.0.1:8000
```

The demo serves a small web UI (image / audio / video / paste-a-link) backed by
`demo/api/app.py`. It names the manipulation type (real, deepfake, face2face,
faceswap, neuraltextures) from a single forward pass of `OracleMultimodal`.
Paste-a-link accepts direct media URLs *and* YouTube/social links (resolved via
yt-dlp), scores them, and offers a "download source media" button for the
resolved file. Set `ORACLE_CHECKPOINT` to point at a trained `best.pt`.

---

## 6. What The Oracle is

The Oracle is a universal truth oracle: one stencil-only model that reads any
input — a still image, a video clip, or an audio track — and names the
manipulation family behind it. It is not a video-only detector and it is not a
real/fake bit: every head names the family (real, ai_generated, deepfake,
face2face, faceswap, neuraltextures, real_art, configurable via --preset /
--num-classes), so an AI painting, a real painting and a deepfake are told
apart in one forward pass.

The geometry is done and tested; see the table above.
* The model is pure stencil: no convolution, no pretrained backbone, no
  borrowed weights, ~400k parameters. Every modality shares one operator.
* Train it on any labelled corpus with `tools/build_manifest.py`
  (ffpp / image-folder / audio / video) and `--preset universal` for the
  full domain set.
* Synthetic audio/video pairs are labelled `pairing=synthetic` in the manifest
  and must be evaluated as their own slice. They are not deepfakes.
* A clip with no audio track must not look like a clip with silent-but-real
  audio. The fusion module uses learned null tokens for that reason.

The architecture's claim: a stencil-only operator whose geometry is exact under
the square group, scale-free across a factor of eight in resolution, and built
with no convolution and no borrowed weights — and it reads image, video and
audio in one pass, naming the manipulation family for any of them.

---

## 7. What comes next

* One-class training of the autoregressive head on real video only, so the score
  becomes "this clip violates the physics of its own motion" and flags
  manipulations it was never trained on.
* Fractional-time sampling: the space-time stencil is continuous in `(t, x, y)`,
  so evaluating it at `t + 1/2` and comparing against the real frame is a
  physics-violation residual.

— Elbàlor
