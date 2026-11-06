# The Oracle Image Detector

The Oracle is an image-level deepfake detector research project. The `legacy` architecture is retained as the original baseline. The new `hybrid` architecture adds an ImageNet-initialized multi-scale ResNet-18 RGB pyramid, a learned forensic stem that processes maps before graph pooling, and an ISN/QSA forensic branch. Neither architecture implements video temporal reasoning, audio, or audiovisual fusion.

The goal of this phase is a reproducible baseline that can be trained on an authorized FaceForensics++ split and evaluated without tuning on held-out target datasets. The proposed benchmark values in the concept document are targets, not results. The prototype makes no claim that its channels or geometric operations are invariant or generalize until experiments establish that.

## What's implemented

- `oracle/features.py` builds high-pass magnitude, non-DC block-DCT energy, local luminance variance, R-G, B-G, and JPEG recompression-difference channels.
- `oracle/model.py` processes the feature maps with an SO(2)-framed, 24-neighbor isotropic message-passing stack, phase-modulated complex QSA, learned evidence pooling, and a binary classifier. It is an Oracle-specific implementation based on the written design; it does not import or alter the Darcy-specific S02 model.
- `oracle/hybrid.py` preserves RGB detail through a pretrained multi-scale image encoder and fuses it with learned forensic features and geometry-aware ISN/QSA processing. It avoids adding absolute pixel coordinates to ISN node features. Its invariance still has to be measured; the name does not guarantee it.
- `prepare_data.py` links rows that share a source video or identity before making group-disjoint splits. This prevents frames or identities joined by either key from crossing partitions.
- `train.py` trains only from supplied CSV manifests, selects the checkpoint on validation ROC-AUC, chooses a threshold on validation data, and evaluates the optional test split once after selection.

The six channels are candidate evidence. High-frequency residuals, chroma, variance, DCT energy, and JPEG error can all respond to ordinary cameras, lighting, resizing, and codecs; none is a universal deepfake signature. JPEG ELA in this prototype is a fixed quality-90 recompression difference and should be ablated.

## Environment setup

From this directory, create an isolated environment and install the dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The model can run on CPU, but training is intended for a CUDA GPU. Keep source datasets outside Git; `.gitignore` excludes `data/` and `runs/`.

## Prepare the dataset manifests

The scripts do not download or redistribute datasets. Obtain each dataset through its official access process and follow its license, privacy terms, and attribution requirements. Start with a UTF-8 video manifest:

```csv
video_path,label,source_video,identity
videos/original_001.mp4,real,source_001,person_001
videos/manipulated_001.mp4,fake,source_001,person_001
```

Extract a bounded number of frames per video as lossless PNGs (the source video has already undergone its dataset's compression; PNG avoids adding a second lossy save):

```powershell
python extract_frames.py data\videos.csv --output data\frames --interval-seconds 1 --max-frames 20
```

This writes `data/frames/frames.csv` with one row per frame. `source_video` must identify the original source video across all of its real and manipulated variants. `identity` must be a stable identity key across the collection; if unavailable, use a unique unknown key per source video, not one shared `unknown` value. Do not use frame filenames as source IDs. Keep dataset name, manipulation method, compression, and source provenance in your own private data inventory.

Create group-disjoint splits:

```powershell
python prepare_data.py data\frames\frames.csv --output data\splits --val-ratio 0.1 --test-ratio 0.2 --seed 42
```

Rows connected by either identity or source video are assigned to the same partition. The command stops if a partition loses one class; add more independent source groups or revise the ratios instead of weakening the leakage check. Inspect the printed class counts and retain the generated manifests with the experiment records.

## Train the image branch

```powershell
python train.py `
  --train data\splits\train.csv `
  --val data\splits\val.csv `
  --test data\splits\test.csv `
  --output runs\ffpp-oracle-image-v1 `
  --device auto
```

The test set is optional. If supplied, it is used only after validation-based checkpoint and threshold selection. Each run saves `best.pt`, `run_config.json`, `history.csv`, `validation_metrics.json`, and (when requested) `test_metrics.json`. Metrics include ROC-AUC, accuracy, balanced accuracy, precision, recall, F1, and a real/fake confusion matrix. Preserve the exact manifests and dataset version alongside the run; the CSV files are not copied into the run folder.

## Google Colab with an authorized local FF++ subset

For a subset stored in Google Drive, use the local video-manifest path above with `extract_frames.py`, `prepare_data.py`, and `train.py`. Do not pass an FF++ name to `train_hf.py`: that script expects a dataset repository that already exists on the Hugging Face Hub. The Oracle code folder alone does not contain FF++ data. Obtain FF++ through its official access process and follow its terms; use only the subset you are authorized to use.

Mount Drive in a Colab cell and install the non-Torch dependencies (Colab normally provides a GPU-enabled PyTorch build):

```python
from google.colab import drive
drive.mount("/content/drive")
```

```bash
%cd "/content/drive/MyDrive/The Oracle"
!pip install -q numpy pillow scikit-learn opencv-python-headless
```

Prepare a UTF-8 `videos.csv` in your Drive subset folder with these columns. Each manipulated video must share its original's `source_video` value. Use stable identity IDs when available; do not assign the same placeholder identity to every video.

```csv
video_path,label,source_video,identity
videos/original_001.mp4,real,source_001,person_001
videos/manipulated_001.mp4,fake,source_001,person_001
```

Sample frames to Colab's temporary disk, create leakage-resistant splits, and save the checkpoint and metrics back to Drive:

```bash
!python extract_frames.py "/content/drive/MyDrive/ffpp_subset/videos.csv" --output "/content/oracle-data/frames" --interval-seconds 1 --max-frames 20
!python prepare_data.py "/content/oracle-data/frames/frames.csv" --output "/content/oracle-data/splits" --val-ratio 0.1 --test-ratio 0.2 --seed 42
!python train.py --train "/content/oracle-data/splits/train.csv" --val "/content/oracle-data/splits/val.csv" --test "/content/oracle-data/splits/test.csv" --output "/content/drive/MyDrive/oracle-runs/ffpp-oracle-image-v1" --device auto
```

Frames in `/content` are temporary and disappear when the Colab runtime resets; the checkpoint and metrics remain in Drive. Inspect the split counts before training, and add more independent source or identity groups if a split contains one class or if the partition sizes are unsuitable for the experiment. This trains the image/frame branch; temporal video and audio branches are not implemented yet.

The same script supports controlled comparisons: `--input-mode rgb` selects RGB inputs, `--spatial-encoder none` removes ISN message passing, `--attention real` replaces complex QSA with real multi-head attention, `--attention none` removes relational attention, and `--pooling mean` replaces learned attention pooling with mean pooling. Run each variant with a separate output directory and the same partitions, seed, and training budget.

After training, evaluate another dataset without training or threshold tuning:

```powershell
python evaluate.py --checkpoint runs\ffpp-oracle-image-v1\best.pt `
  --manifest data\celebd_f\frames.csv `
  --output runs\ffpp-oracle-image-v1\celebd_f_zero_shot.json
```

The evaluator uses the threshold saved from the training run's validation partition and writes per-frame probabilities beside the metrics. Use separate manifests for each target dataset and keep their labels out of model selection.

## Stream a frame dataset from Hugging Face

`train_hf.py` streams a Hub dataset as an iterable, so it does not first download the full image dataset or create local frame manifests. The Hub repository must already contain **one frame per row** with an image column and a binary label column, and its train/validation/test splits must already be disjoint by source video and identity. The streaming command does not scan all metadata to prove those split guarantees. Raw video columns are not decoded by this trainer. Encoded image bytes are kept compressed while they are shuffled and decoded only when a batch is consumed.

Authenticate once in the terminal if the repository is private or gated, and make sure your account has been granted access:

```powershell
hf auth login
```

Then stream directly from the Hub. The default remains the legacy baseline. To train the new hybrid candidate, explicitly select it:

```powershell
python train_hf.py `
  --dataset your-account/authorized-ffpp-frames `
  --train-split train `
  --val-split validation `
  --test-split test `
  --architecture hybrid `
  --steps-per-epoch 500 `
  --output runs\ffpp-oracle-hf
```

The hybrid mode automatically uses nine input channels (RGB plus six forensic maps), a 14x14 ISN graph, and pretrained ResNet-18 weights. The pretrained weights are downloaded once from TorchVision. On a 4 GB GPU, begin with a small batch (for example `--batch-size 2`) and increase only after checking peak memory. Keep the test split out of architecture selection; compare candidates on validation.

The local synthetic GPU smoke check verifies CUDA forward/backward, memory use, and that optimization can fit a learnable signal:

```bash
python smoke_hybrid_gpu.py --epochs 20 --batch-size 2
```

This is a pipeline check only. Synthetic accuracy is not evidence of deepfake-detection quality.

Set `--image-column`, `--label-column`, `--real-label`, and `--fake-label` to match the Hub schema. Training makes one streaming pass over the split to build a bounded, uniform reservoir for each class (`--balanced-samples-per-class`, default 10,000), then reshuffles and alternates real/fake examples each epoch. Images stay encoded while the reservoirs are built. This avoids training only on the first class/category block when the Hub rows are ordered. Use `--workers 0` for this streaming sampler. Training logs per-class counts and stops before checkpointing if a class is missing. Validation and test rows are shuffled with a fixed seed before applying `--max-eval-examples`; logs also include class-conditional fake probabilities and AUC under inverted predictions to diagnose label-direction problems. The validation threshold is saved and reused unchanged for the optional test split. Authentication tokens are deliberately excluded from run configuration files.

This removes the need for local image files only when you have an authorized, frame-level dataset on the Hub. Hugging Face supports iterable dataset streaming, but the FF++ project documents its own access request and download process. Do not mirror or upload FF++ files to a Hub repository unless the dataset terms permit it.

To evaluate an already-saved streaming checkpoint without training again, run `evaluate_hf.py` against an untouched Hub test split:

```bash
python evaluate_hf.py \
  --checkpoint runs/oracle-hf-stream/best.pt \
  --split test \
  --max-eval-examples 10000 \
  --output runs/oracle-hf-stream/test_metrics.json
```

The evaluator reads the dataset and preprocessing settings from the checkpoint, reuses its validation-selected threshold, and writes test metrics. This is a meaningful held-out test only if the Hub test split is disjoint from training and validation by source video and identity. If the repository has no `test` split, this checkpoint cannot be honestly tested on that repository without obtaining or creating a separate held-out set.

For a first smoke-sized training run, pass a small manifest and use `--epochs 1 --workers 0 --batch-size 2`. This checks the end-to-end path but is not an evaluation result. The default image size is 224 and the graph is pooled to 24x24 nodes before QSA to keep attention memory bounded.

## Adapt the checkpoint to synthetic art, modern generators and edits

The `finetune/` folder adapts the saved hybrid checkpoint instead of rebuilding
it. It builds a mixed library from Hugging Face and local folders, keeps FF++
frames as replay, keeps whole source videos, artists and generators inside a
single split, derives hard negatives (heavy compression, grading, upscaling,
screenshots) from real images, fine-tunes, then recalibrates the threshold on the
mixed validation set and reports FF++, synthetic portraits, synthetic artwork and
real photographs/artwork separately.

```powershell
python finetune/build_mixture.py --config finetune/sources.json --out data\\mixture
python finetune/train_finetune.py --checkpoint oracle-run-hybrid-pilot\\best.pt `
  --train data\\mixture\\train.csv --val data\\mixture\\val.csv `
  --output data\\runs\\oracle-finetune-v1 --epochs 6 --batch-size 8
python finetune/recalibrate.py --checkpoint data\\runs\\oracle-finetune-v1\\best.pt `
  --val data\\mixture\\val.csv --test data\\mixture\\test.csv `
  --output data\\runs\\oracle-finetune-v1\\calibration --criterion fpr --max-fpr 0.10
```

`finetune/colab_oracle_finetune.ipynb` runs the same pipeline on a free Colab T4.
See `finetune/README.md` for the dataset table, the split rules and the limits of
what the resulting numbers mean.

## Research protocol

1. Establish a matched RGB baseline using the same source/identity splits, frame sampling, model-selection rule, and compute budget (`--input-mode rgb`).
2. Train this six-channel Oracle image branch on the training partition; use validation only for checkpoint selection and threshold choice.
3. Run the implemented structure ablations with the same split and seed: `--spatial-encoder none`, `--attention real`, `--attention none`, and `--pooling mean`. Per-channel removal and a learned RGB-forensic fusion remain follow-up experiments.
4. Freeze the chosen model and report untouched in-dataset test results. Then evaluate zero-shot on Celeb-DF v2 and DFDC with no target training, fine-tuning, threshold tuning, or checkpoint selection.
5. Report per-dataset results, confidence intervals across seeds, codec/resolution slices, and failures. Do not infer rotation or scale invariance from architecture alone; measure it with explicit transformations and matched controls.

The current training script is deliberately a research baseline, not a finished commercial product. Before a product release, add a reviewed model card, supported-input specification, monitoring and abuse controls appropriate to deployment, robust face-region handling, calibrated uncertainty, independent security/privacy review, and a licensing review of the complete dependency and dataset chain.

## License and commercialization

The parent S02 project contains an AGPL-3.0 license. These files are placed inside that project tree and do not declare a separate license. The Oracle implementation also follows the written AlienX/ISN design. Resolve software and model-weight licensing for the complete product before distributing a proprietary or hosted commercial version; dataset rights must be checked separately. No commercial-use permission is asserted here.
