"""One Kaggle notebook cell for a full The Oracle run."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

# --------------------------------------------------------------------- CONFIG
KAGGLE_INPUT = "/kaggle/input/datasets/heylelbenshachar/truth-oracle"
WORK_ROOT = "/kaggle/working"
PROJECT_NAME = "truth-oracle"
AUDIO_CLIPS = 200
USE_FFPP = True
FFPP_ROOT = None
FFPP_COMPRESSION = "c23"
FFPP_CLIPS = 100
FFPP_HF_REPO = "bitmind/FaceForensicsC23"
FFPP_HF_FILE = "FaceForensics++_C23.zip"
FFPP_AUTO_DOWNLOAD = True
VIDEO_CLIPS = 300
EPOCHS = 20
BATCH_SIZE = 8
LR = 3e-4
FRAMES = 8
IMAGE_SIZE = 224
RUN_NAME = "oracle-multimodal"
SEED = 42
# ---------------------------------------------------------------------------


def run(command: str) -> None:
    print(chr(10) + '$ ' + command, flush=True)
    proc = subprocess.Popen(command, shell=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    collected: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        collected.append(line)
    proc.wait()
    if proc.returncode != 0:
        tail = "".join(collected[-50:])
        raise subprocess.CalledProcessError(proc.returncode, command,
                                            output="".join(collected),
                                            stderr=tail)


def _find_input_project() -> Path | None:
    base = Path(KAGGLE_INPUT)
    if base.is_dir() and (base / "oracle").is_dir():
        return base
    for p in Path("/kaggle/input").rglob("oracle"):
        if p.is_dir() and (p.parent / "tools").is_dir():
            return p.parent
    return None


def _find_ffpp_root() -> str | None:
    if FFPP_ROOT:
        p = Path(FFPP_ROOT)
        if p.is_dir():
            return str(p)
    candidates = [Path(WORK_ROOT) / PROJECT_NAME / "data" / "ffpp",
                  Path(WORK_ROOT) / "ffpp", Path(WORK_ROOT) / "FaceForensics++_C23"]
    for c in candidates:
        if c.is_dir():
            return str(c)
    for p in Path("/kaggle/input").iterdir() if Path("/kaggle/input").is_dir() else []:
        name = p.name.lower()
        if "ffpp" in name or "faceforensics" in name:
            if p.is_dir():
                return str(p)
    return None




def main() -> int:
    # 0. copy project to working
    src = _find_input_project()
    if src is None:
        raise SystemExit("project (oracle/ + tools/) not found in Kaggle input")
    project = Path(WORK_ROOT) / PROJECT_NAME
    if not project.exists():
        shutil.copytree(src, project)
    os.chdir(project)
    print("source project:", src, flush=True)
    print("project:", project, flush=True)

    # 1. deps
    try:
        import av, torchaudio, sklearn, requests, datasets  # noqa: F401
    except Exception:
        run("pip -q install av torchaudio scikit-learn requests datasets torchcodec")

    # 0. warm up oracle imports
    print(chr(10) + "===== STAGE 0: import warm-up =====", flush=True)
    print("warming up oracle modules (first import, may take 20-40s)...", flush=True)
    import oracle.dataset  # noqa: F401
    print("oracle modules ready", flush=True)

    manifests = project / "data" / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    video_dir = manifests / "video"
    audio_dir = manifests / "audio"
    merged_dir = manifests / "merged"

    # 1. IMAGE data (download FF++, extract frames)
    print(chr(10) + "===== STAGE 1/6: IMAGE data (FF++ download) =====", flush=True)
    if not (video_dir / "train.csv").is_file():
        if USE_FFPP:
            zip_path = project / "data" / FFPP_HF_FILE
            out = project / "data" / "ffpp"
            if zip_path.exists():
                print("FF++ zip present; removing partial extraction...", flush=True)
                if out.exists():
                    shutil.rmtree(out)
                ffpp_root = None
            else:
                ffpp_root = _find_ffpp_root()
                print(f"FF++ root: {ffpp_root}", flush=True)

            if ffpp_root is None and FFPP_AUTO_DOWNLOAD:
                print("Downloading FF++ from Hugging Face (~18GB)...", flush=True)
                url = f"https://huggingface.co/datasets/{FFPP_HF_REPO}/resolve/main/{FFPP_HF_FILE}"
                script = f"""import os, shutil, zipfile, time
import requests

url = {url!r}
zip_path = {str(zip_path)!r}
out = {str(out)!r}
max_per = {FFPP_CLIPS}
expected_size = 17883848075

token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
headers = {{}}
if token:
    headers["Authorization"] = "Bearer " + token

if not os.path.exists(zip_path) or os.path.getsize(zip_path) != expected_size:
    pos = os.path.getsize(zip_path) if os.path.exists(zip_path) else 0
    if pos:
        headers["Range"] = "bytes=%d-" % pos
    for _attempt in range(12):
        try:
            with requests.get(url, headers=headers, stream=True, timeout=120) as r:
                r.raise_for_status()
                if r.status_code == 200:
                    pos = 0
                    mode = "wb"
                else:
                    mode = "ab"
                with open(zip_path, mode) as f:
                    for chunk in r.iter_content(chunk_size=8*1024*1024):
                        if chunk:
                            f.write(chunk)
                            pos += len(chunk)
            print("download complete:", zip_path, os.path.getsize(zip_path), flush=True)
            break
        except Exception as _e:
            print("download attempt", _attempt+1, "failed:", repr(_e), flush=True)
            time.sleep(20*(_attempt+1))
            pos = os.path.getsize(zip_path) if os.path.exists(zip_path) else 0
            headers["Range"] = ("bytes=%d-" % pos) if pos else None
            if headers.get("Range") is None and "Range" in headers:
                del headers["Range"]
    else:
        raise SystemExit("FF++ download failed after retries")
else:
    print("zip already complete, skipping download", flush=True)

def category_of(name):
    low = name.lower()
    if "original_sequences" in low:
        return "real"
    if "/real/" in low or low.startswith("real/"):
        return "real"
    for meth in ("deepfakedetection", "deepfakes", "face2face", "faceswap", "neuraltextures", "faceshifter"):
        if meth in low:
            return meth
    return None

z = zipfile.ZipFile(zip_path)
members = [m for m in z.namelist() if not m.endswith("/")]
counts = {{}}
extracted_n = 0
for m in members:
    cat = category_of(m)
    if cat is None:
        continue
    if counts.get(cat, 0) >= max_per:
        continue
    z.extract(m, os.path.dirname(out) or ".")
    counts[cat] = counts.get(cat, 0) + 1
    extracted_n += 1
    if extracted_n % 200 == 0:
        print(f"  extracted {{extracted_n}} files {{counts}}", flush=True)

top = members[0].split("/")[0] if members else ""
extracted = os.path.join(os.path.dirname(out) or ".", top)
if extracted != out and os.path.isdir(extracted):
    if os.path.exists(out):
        shutil.rmtree(out)
    os.rename(extracted, out)
print("extracted", extracted_n, "files to", out, counts, flush=True)

try:
    os.remove(zip_path)
    print("removed zip to free disk", flush=True)
except OSError as _e:
    print("could not remove zip:", repr(_e), flush=True)
"""
                (project / "_download_ffpp.py").write_text(script)
                run(f'python "{project / "_download_ffpp.py"}"')
                for _d in (video_dir, merged_dir):
                    if _d.exists():
                        import shutil as _sh
                        _sh.rmtree(_d)
                        _d.mkdir(parents=True, exist_ok=True)
                ffpp_root = str(out)
            if ffpp_root is None:
                raise SystemExit("FF++ root not found and auto-download disabled.")
            print(f"FF++ ready at {ffpp_root}", flush=True)
        else:
            video_root = "data/av/videos"
            run(f"python tools/build_manifest.py video --video-root '{video_root}' "
                f"--n {VIDEO_CLIPS} --output-dir '{video_dir}' --split 0.7 0.15 0.15")
    else:
        print(f"reusing {video_dir}", flush=True)

    # 2. AUDIO data
    print(chr(10) + "===== STAGE 2/6: AUDIO data =====", flush=True)
    if not (audio_dir / "train.csv").is_file():
        run(f"python tools/build_manifest.py audio-hf --n {AUDIO_CLIPS} "
            f"--dest 'data/av/audio_downloads' --output '{audio_dir}' "
            f"--split 0.7 0.15 0.15")
    else:
        print(f"reusing {audio_dir}", flush=True)


    # 3. VIDEO data (build video manifest from FF++ clips)
    print(chr(10) + "===== STAGE 3/6: VIDEO data (build manifest) =====", flush=True)
    if not (video_dir / "train.csv").is_file():
        if USE_FFPP:
            ffpp_root = _find_ffpp_root()
            if ffpp_root is None:
                raise SystemExit("FF++ root not found.")
            limit_arg = f"--limit {FFPP_CLIPS}" if FFPP_CLIPS else ""
            run(f"python tools/build_manifest.py ffpp --root '{ffpp_root}' "
                f"--compression {FFPP_COMPRESSION} {limit_arg} "
                f"--output-dir '{video_dir}' --split 0.7 0.15 0.15")
        else:
            video_root = "data/av/videos"
            run(f"python tools/build_manifest.py video --video-root '{video_root}' "
                f"--n {VIDEO_CLIPS} --output-dir '{video_dir}' --split 0.7 0.15 0.15")
    else:
        print(f"reusing {video_dir}", flush=True)

    # 4. MERGE
    print(chr(10) + "===== STAGE 4/6: MERGE =====", flush=True)
    if not (merged_dir / "train.csv").is_file():
        merged_dir.mkdir(parents=True, exist_ok=True)
        from oracle.dataset import read_manifest, write_manifest
        for split in ("train", "val"):
            rows = []
            dropped = 0
            for folder in (audio_dir, video_dir):
                path = folder / f"{split}.csv"
                if path.is_file():
                    for row in read_manifest(path):
                        candidate = row.path
                        audio_only = (row.video_label is None
                                      and row.audio_label is not None)
                        if audio_only:
                            candidate = row.audio_path or row.path
                        if candidate and Path(candidate).is_file():
                            rows.append(row)
                        else:
                            dropped += 1
            if not rows:
                raise SystemExit(f"no usable rows for {split} (dropped {dropped})")
            write_manifest(merged_dir / f"{split}.csv", rows)
            videos = sum(1 for r in rows if r.video_label is not None)
            audios = sum(1 for r in rows if r.audio_label is not None)
            print(f"{split}: {len(rows)} rows ({videos} video, {audios} audio; dropped {dropped})", flush=True)
    else:
        print(f"reusing {merged_dir}", flush=True)

    # 5. TRAIN
    print(chr(10) + "===== STAGE 5/6: TRAIN =====", flush=True)
    ckpt_dir = project / "data" / "runs" / RUN_NAME
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    train_cmd = (f"python -u train.py --train {merged_dir}/train.csv --val {merged_dir}/val.csv "
                 f"--output {ckpt_dir} --epochs {EPOCHS} --batch-size {BATCH_SIZE} "
                 f"--lr {LR} --frames {FRAMES} --image-size {IMAGE_SIZE} --seed {SEED} "
                 f"--workers 0")
    run(train_cmd)
    print(chr(10) + "DONE. weights:", ckpt_dir / "best.pt", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
