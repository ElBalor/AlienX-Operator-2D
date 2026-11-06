# The Oracle-VA

Oracle-VA is a from-scratch audiovisual authenticity detector. It initializes learned weights randomly and does not load the image-only Oracle checkpoint or pretrained image/audio/video weights.

## Model and pipeline

- `src/oracle_va/model.py`: spatial frame encoder, temporal transformer, waveform/STFT audio encoder, cross-modal attention, and video/audio/joint fake logits.
- `src/oracle_va/data.py`: synchronized clip decoding, audio extraction from WAV/FLAC or an audio-bearing video container, strict label checks, and source/identity leakage checks.
- `src/oracle_va/train.py`: three-head training, class weighting, AMP, gradient accumulation, early stopping on validation joint AUC, and atomic `best.pt`/`last.pt` checkpoints.
- `src/oracle_va/evaluate.py`: fixed-checkpoint evaluation with validation-selected thresholds and per-generator/per-example reports.
- `src/oracle_va/prepare_hf_av.py`: DeepSpeak v2 adapter. It uses documented metadata fields, keeps the official test split held out, derives validation from grouped official training data, and fails on missing labels, media, or leakage.

## DeepSpeak v2 access and size

The selected corpus is the gated Hugging Face dataset [`faridlab/deepspeak_v2`](https://huggingface.co/datasets/faridlab/deepspeak_v2). It contains real and manipulated talking-head recordings, with video labels from `type` and audio labels from `metadata-fake.audio-config`. For fake-video rows, `audio-config=real` means authentic audio; `elevenlabs`, `playht`, or `speechify` mean synthetic audio. Real rows have authentic audio. The video containers carry the synchronized audio stream.

Access is not automatic: complete the author request form linked from the dataset card, submit the HF access request, and obtain terms that permit your intended commercial use. The authors state that academic licenses may be free and non-academic licenses may require a fee. Do not treat the Hub's visibility or a training run as commercial permission. [Dataset card and terms](https://huggingface.co/datasets/faridlab/deepspeak_v2), [author access page](https://sbarrington.com/researchprojects/deepspeakdataset).

The current HF repository is about **134 GB** and contains many multi-gigabyte ZIP shards. This adapter asks the Hub loader for streaming and bounds its row scan for a pilot, but the gated custom dataset builder's actual shard-download behavior must be confirmed in your authorized Colab runtime. It may still download/extract large shards before yielding rows. Keep adequate Colab temporary disk space; the script does not copy media into Drive.

## Colab workflow

Upload the corrected `The Oracle-VA` project folder to Drive. Keep dataset media in the Colab runtime/cache; persist only the project, logs, and checkpoints on Drive.

```python
from google.colab import drive
drive.mount("/content/drive")
```

```python
%cd "/content/drive/MyDrive/The Oracle-VA"
!apt-get -qq update && apt-get -qq install -y ffmpeg
!pip install -e ".[all,hf]"
```

After your HF account has access to the dataset, store a read token in Colab Secrets as `HF_TOKEN` and load it without printing it:

```python
from google.colab import userdata
import os
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
```

First verify the gate, row schema, and one decodable paired clip from each official split. This is the first Colab command to run after upload:

```python
!python -m oracle_va.prepare_hf_av \
  --dataset faridlab/deepspeak_v2 \
  --output-dir /content/oracle-va-data/deepspeak-v2-pilot \
  --preflight-only
```

Prepare a bounded pilot from the official splits. This scans at most 50,000 rows per official split, targets 128 examples per observed video/audio label pair, and preserves the official test rows as test. Review the curation report before training; preparation can stop with an error if the source groups cannot form valid leakage-free splits.

```python
!python -m oracle_va.prepare_hf_av \
  --dataset faridlab/deepspeak_v2 \
  --output-dir /content/oracle-va-data/deepspeak-v2-pilot \
  --seed 42 --validation-fraction 0.15 \
  --limit-per-label-pair 128 --max-scan-per-split 50000
!cat /content/oracle-va-data/deepspeak-v2-pilot/curation_report.json
```

Only if the command prints `READY` and the report has both labels for all three heads in every split, train. The manifest references media in the current Colab runtime; keep that runtime alive through training and evaluation.

```python
!python -m oracle_va.train \
  --manifest /content/oracle-va-data/deepspeak-v2-pilot/av_manifest.csv \
  --output-dir /content/drive/MyDrive/oracle-va-run-deepspeak-v2 \
  --epochs 20 --patience 5 --batch-size 2 --gradient-accumulation 4 \
  --frames 8 --image-size 160 --clip-seconds 3 --workers 2 --device auto
```

Evaluate the official held-out test split once the run/configuration is frozen:

```python
!python -m oracle_va.evaluate \
  --checkpoint /content/drive/MyDrive/oracle-va-run-deepspeak-v2/best.pt \
  --manifest /content/oracle-va-data/deepspeak-v2-pilot/av_manifest.csv \
  --split test \
  --output /content/drive/MyDrive/oracle-va-run-deepspeak-v2/test_metrics.json
```

`best.pt`, `last.pt`, `history.jsonl`, test metrics, and predictions persist on Drive. If Colab reports a dataset access error, confirm both the author form and HF gate were completed; do not substitute a guessed repo ID. If it reports disk exhaustion, stop rather than deleting the held-out split or using FF++ as commercial training data.

## Local verification and direct-manifest workflow

The local GTX 1650 synthetic plumbing check is available with `python smoke_test.py`. Its synthetic metrics do not measure detector quality. For other authorized datasets, create a CSV following `manifests/AV_SCHEMA.md`, then run:

```bash
python -m oracle_va.train --manifest /path/to/av_manifest.csv --output-dir runs/oracle_va_run
```

## Product and evaluation limits

DeepSpeak v2 is a suitable target-domain corpus, but a small capped pilot is not production validation. Report performance per modality and generator, retain its provenance/license record, and test on the official held-out set plus an external dataset whose use terms permit your purpose. Check that results are not driven by codec, file-name, identity, or generator leakage. Do not describe a model as commercially cleared or production-ready until the license, external evaluation, calibration, and deployment checks are complete.

Do not commit source media, checkpoints, or access tokens. Run outputs and data are ignored by Git.
