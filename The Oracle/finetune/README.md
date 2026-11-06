# Oracle domain adaptation

This folder adapts the **existing** Oracle checkpoint to standalone synthetic art,
modern image generators and retouched images. It does not rebuild anything: the
architecture and every weight come from `best.pt`, and only the learned decision
boundary moves. FF++ manipulation frames stay in the mix as replay so face
manipulation behaviour is not forgotten.

Run it top to bottom on a free Colab T4 with `colab_oracle_finetune.ipynb`, or use
the three commands below locally.

```
build_mixture.py   ->  train_finetune.py  ->  recalibrate.py
   image library           adapted weights      threshold + per-bucket report
   + split manifests       (best.pt)            (best.calibrated.pt)
```

## The architecture being fine-tuned

`OracleHybridDetector` in `oracle/hybrid.py`, unchanged by this pipeline:

1. **Input** `[B, 9, 224, 224]`: RGB in `[0,1]` plus six forensic maps. RGB is
   normalised inside the model with ImageNet mean/std.
2. **Six forensic channels** (`oracle/features.py`): high-pass magnitude
   (grayscale minus a 3x3 box average, absolute), non-DC 8x8 block-DCT energy
   (coefficients with `u+v >= 2`, RMS, expanded back to full resolution), local
   luminance standard deviation over 7x7, the two chromatic differences
   `(R-G)/0.25` and `(B-G)/0.25` clamped to +/-4, and a JPEG quality-90 4:4:4
   recompression difference. Every map is RMS-normalised and clamped to +/-8.
3. **RGB pyramid**: ImageNet ResNet-18 `conv1/bn1/relu -> maxpool -> layer1..4`,
   each stage global-average-pooled into 64 + 128 + 256 + 512 features.
4. **Forensic stem**: `Conv3x3 stride2 + BatchNorm + GELU`, 6 -> 32 -> 64 -> 128
   -> 128, taking 224x224 down to 14x14, adaptively pooled to a 14x14 graph and
   projected by `Linear + GELU + LayerNorm` to 128-d tokens (196 nodes).
5. **Local frame**: `_local_frame` estimates orientation from the **RGB
   luminance** gradient (not the high-pass map), with a deterministic weighted
   PCA/inertia fallback wherever the gradient is below 5% of its mean. It yields
   the orthonormal pair `e1, e2` and the phase `atan2(e1_y, e1_x)`.
6. **ISN message passing**: 3 x `IsotropicMessageBlock`. Each node gathers its 24
   neighbours (5x5 minus the centre), projects the offset onto `(e1, e2)`, forms
   the radial magnitude `rho` and phase `phi`, gates the message with
   `sigmoid(W * [cos2phi, sin2phi, cos4phi, sin4phi])` times a radial Gaussian
   `exp(-0.5 (rho/1.2)^2)`, runs an edge MLP over
   `[h_i, h_j, rho, cos phi, sin phi, depth]`, averages, and updates node features
   through a node MLP with residual scale 0.1.
7. **Complex QSA**: complex-valued queries/keys/values. `real = q_r k_r^T + q_i k_i^T`
   and `imag = q_i k_r^T - q_r k_i^T`, scaled by `1/sqrt(head_dim)`, then modulated
   by the geometric phase difference: `score = real * cos(dphi) + imag * sin(dphi)`.
   Softmax, complex merge through `Linear(2W -> W)`, residual plus LayerNorm.
8. **Attention pooling**: a learned query scores every node,
   `softmax(nodes . q / sqrt(W))`, and the weighted sum is the geometry feature.
9. **Fusion head**: `LayerNorm(1088) -> Linear 512 -> GELU -> Dropout(0.25) -> Linear 2`.
10. **Two learning-rate groups**: `backbone_lr` for the pretrained ResNet weights,
    `head_lr` for the forensic stem, ISN, QSA and fusion.

There is no temporal, audio or audiovisual branch in this code, so nothing here can
change behaviour on video or audio deepfakes; those parts of the concept document
remain unimplemented.

## What the mixture contains

`finetune/sources.json` is the default registry. Schemas below were read from the
Hub dataset metadata, not assumed.

| Source | Hub id | Columns used | Role | Split rule |
|---|---|---|---|---|
| FF++ replay | `terrich1/ff-images-dataset` | `image`, `label` (1 = original, 0 = manipulated), `video_id` | keeps face-manipulation behaviour | every frame of one source video in one split |
| Modern generators | `HPAI-BSC/SuSy-Dataset` | `data/train.zip`, one folder per class (COCO, DALL-E 3, DiffusionDB, Midjourney images, Midjourney TTI, SDXL) | the only generator-labelled source, so it supplies the held-out synthetic buckets | assignments are explicit per generator: DALL-E 3 + MJ-TTI train, MJ-images val, DiffusionDB + SDXL test |
| Broad AI vs real | `Parveshiiii/AI-vs-Real` | `image`, `binary_label` (0 = AI, 1 = real) | extra modern outputs and real photographs | the card names no generator, so its synthetic half is forced into train and never backs a test claim |
| Human paintings | `alfredplpl/artbench-pd-256x256` | `image`, `artist` | real artwork negatives | artist is the disjointness key |
| Human fine art | `huggan/wikiart` | `image`, `style`, `artist` | more real artwork across styles | artist is the disjointness key |
| Retouched faces | `LeeWlving/Photoshopped-faces` | `image`, `label` (0 = modified, 1 = original, 2 = reference) | all retouching = **fake** | portrait triplets carry no pair id, so the whole source stays in train; label 2 is skipped, never guessed |
| Your corpora | local folders | folder name or a `path,label` file | gothic/fantasy art, synthetic portraits, real drawings, your own retouched images | per file or per folder, your choice |

Add your own data by copying a folder block in `sources.json`, setting `enabled`
to `true` and pointing `root` at it (`group_by: "file"` for independently
generated images, `"folder"` when one artist or batch must stay together).

Three source kinds are supported: `hf` (parquet shards streamed with `datasets`),
`zip` (a single archive read over HTTP range requests, for corpora that ship one
15 GB zip instead of shards) and `folder` (local files). SuSy is the `zip` case:
`datasets` cannot load that repository because it reads the archive's top-level
`train/` directory as a class name, and the archive mixes packaging styles - four
classes are parquet members storing image bytes, two are loose PNGs.
`finetune/zip_source.py` handles both and never downloads the whole archive.

## Hard negatives

`hard_negatives.py` derives ordinary post-processing from **real** images and
keeps them labelled **real**: heavy JPEG (q35), colour grading plus sharpening,
downscale-then-upscale, screenshot-style re-encode, and web resize. Without them
the checkpoint can learn "compression artefact = fake", which is exactly the
shortcut that flags graded real art. Derived rows inherit their parent's group and
split, so a hard negative can never leak across partitions, and they carry a
sampling weight of 0.5.

Photoshop retouching stays **fake**: it changes content rather than encoding it.
That distinction is the whole reason `edited_photoshop` is a separate bucket.

## Run it

```bash
# 1. Build the library and the split manifests (~26k images at the default caps)
python finetune/build_mixture.py \
  --config finetune/sources.json \
  --out data/mixture \
  --max-per-bucket-class train=2500,val=600,test=600 \
  --hard-negative-buckets 250

# smoke-size version of the same thing
python finetune/build_mixture.py --config finetune/sources.json --out data/mixture-smoke \
  --limit-scale 0.05 --max-per-bucket-class train=200,val=60,test=60 --hard-negative-buckets 20

# build one source at a time if your connection is slow
python finetune/build_mixture.py --config finetune/sources.json --out data/mixture --only ffpp_replay

# 2. Fine-tune the existing checkpoint
python finetune/train_finetune.py \
  --checkpoint oracle-run-hybrid-pilot/best.pt \
  --train data/mixture/train.csv \
  --val data/mixture/val.csv \
  --output data/runs/oracle-finetune-v1 \
  --epochs 6 --batch-size 8 --backbone-lr 1e-5 --lr 2e-4 --freeze-backbone-epochs 1

# 3. Recalibrate the threshold and score every bucket once
python finetune/recalibrate.py \
  --checkpoint data/runs/oracle-finetune-v1/best.pt \
  --val data/mixture/val.csv \
  --test data/mixture/test.csv \
  --output data/runs/oracle-finetune-v1/calibration \
  --criterion fpr --max-fpr 0.10
```

`build_mixture.py` prints a composition table, writes `train.csv`, `val.csv`,
`test.csv`, `manifest.csv` and `mixture_report.json`, and warns about empty
buckets, one-class splits and groups that tried to straddle a partition.
`train_finetune.py` selects on **macro per-bucket AUC**, so one large bucket
cannot dominate, and saves `best.pt` with the same keys the demo API expects.
`recalibrate.py` fixes the threshold on the mixed validation set and then reads
the test manifests once, writing `calibration.json`, `test_metrics.json` and
`bucket_metrics.csv`.

## Adding the six-domain head

`best.pt` has one real/fake head, so the demo can say "synthetic" but not
"AI-generated artwork". `train_domain_head.py` adds a second head over the
frozen 512-d fused embedding, trained on the manifest's `bucket` column:
FF++, AI portraits, AI artwork, Photoshop edits, real photographs, real art. The
backbone and the binary head are untouched, so thresholds and decisions do not
move.

```bash
# 4. Fit the domain head (minutes: embeddings are extracted once)
python finetune/train_domain_head.py \
  --checkpoint data/runs/oracle-finetune-v1/calibration/best.calibrated.pt \
  --train data/mixture/train.csv \
  --val data/mixture/val.csv \
  --test data/mixture/test.csv \
  --output data/runs/oracle-finetune-v1/calibration/best.domains.pt \
  --epochs 40 --class-weighting
```

`--class-weighting` matters because `edited_photoshop` is train-only and much
smaller than the rest. The script writes `best.domains.pt` (same checkpoint plus
`domain_head`, `domain_labels`, `domain_head_config`, `domain_metrics`) and a
`.domain_metrics.json` with per-domain recall and a confusion matrix. Point the
demo at it with `ORACLE_CHECKPOINT`, or replace `oracle-demo/api/best.pt`.

Only copy the head into the demo once the **test** per-domain recall looks
usable. The head is a classifier over training-bucket labels: it inherits every
label error and every imbalance in the mixture, and a 30% top class means the
image is ambiguous, not that it is 30% real. The demo prints the confidence band
and turns head/binary disagreement into an explicit review state instead of
letting the two heads contradict each other.

## Reading the numbers

The four protocol buckets are reported separately, plus Photoshop edits:

| Group | Meaning | Metric that makes sense |
|---|---|---|
| `1_ffpp` | FF++ manipulations and originals | ROC-AUC, balanced accuracy |
| `2_synthetic_portraits` | synthetic portraits | TPR plus AUC against the pooled real images |
| `3_synthetic_artwork` | synthetic art | TPR plus AUC against the pooled real images |
| `4_real_photo_and_art` | real photographs and real artwork | FPR plus AUC against the pooled fake images |
| `5_photoshop_edits` | retouched images (train-only today) | reported when a held-out folder exists |

Synthetic buckets contain only fakes and real buckets only real images, so a
within-bucket AUC is undefined. Each one-class bucket is therefore ranked against
the pooled opposite class (`auc_vs_real_pool` / `auc_vs_fake_pool`), which is the
honest per-bucket ranking for a one-sided test set. Hard-negative variants are
reported separately so it is visible whether compression, grading or resizing
still drive the score.

The threshold is chosen on the mixture with `--criterion fpr` (default): maximise
fake recall subject to flagging at most 10% of real images. Use
`--criterion youden` if a balanced error trade-off is what you need.

## Budget on a free Colab T4

| Split | Images (default caps) |
|---|---|
| train | ~17.5k source + ~2.5k hard negatives |
| val | ~3.6k |
| test | ~3.6k |

At 224x224, batch 8, fp32 (the checkpoint was trained in fp32 and
`torch.linalg.eigh` has no half-precision CUDA kernel, so this pipeline does not
use autocast), one epoch is roughly 15-25 minutes on a T4. Six epochs fit inside
a single session. Lower `--max-per-bucket-class` if you hit time limits, and keep
`--workers 2` so JPEG decoding overlaps with the GPU.

## Honest limits

- `train_hf.py`/`train.py` remain the FF++ local protocol; this fine-tune is a
  **domain adaptation** on a mixed corpus. Numbers from it are not comparable to
  the official FF++ benchmark.
- The FF++ replay comes from a third-party Hub mirror. Use the official FF++
  access process for anything publishable.
- SuSy's `train.zip` is 15 GB, but only the sampled members are fetched: the
  four parquet classes total 2.8 GB and the loose PNG classes cost one short
  range read each. Reduce the limits or use `--limit-scale` on a slow connection;
  `--only` builds one source at a time.
- Several Hub corpora store their classes in contiguous blocks (FF++ writes its
  real frames before the first fake one). The builder therefore streams until
  both label quotas are met instead of truncating the stream, and reports the
  per-label counts for every source - a one-class bucket is otherwise invisible
  until the composition table.
- Generator-disjointness is only as good as the labels. Parveshiiii's synthetic
  half has no generator metadata, so it is trained on and never tested on.
- The public Photoshop source has no shareable pair id, so it is kept in train and
  `edited_photoshop` has no held-out rows until you point `local_photoshop_edits`
  at your own labelled edits.
- De-duplication matches byte-identical files and near-identical images
  (4x4 block signature, then 32x32 thumbnail mean grey difference <= 1.0). It is
  deliberately conservative, so it can miss a resized duplicate; use
  `--dedupe-threshold` or `--no-dedupe` to change it.
- A threshold is a decision cutoff, not a calibrated probability. The score is a
  model output, and "below threshold" still is not proof of authenticity.
- Dataset terms differ per source. Check each card (and the FF++ agreement) before
  redistributing anything you build with this tool.

## Tests

```bash
python -m pytest finetune/tests -q
```

The suite runs offline: the Hub stream is replaced by an in-memory iterator, so
label mapping, disjointness, de-duplication, hard negatives, dataset tensors and
threshold selection are all covered without downloading a dataset.
