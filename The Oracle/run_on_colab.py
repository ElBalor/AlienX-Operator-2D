"""One Colab cell for a full The Oracle run: data, manifests, training.

Paste this file into a single Colab cell (GPU runtime) and run it. It is the
only orchestration script in the project.

    0. installs the dependencies the project actually imports
    1. mounts Drive, and works in the Drive copy of the project if it is there
    2. builds an audio manifest (GaryStafford) and a video manifest (FaceForensics++
       auto-downloaded from Hugging Face, or FakeAVCeleb if USE_FFPP=False)
    3. merges them into manifests/{train,val}.csv
    4. runs train.py on all three modalities in one pass

Everything is idempotent: existing manifests and checkpoints are reused, so a
disconnected runtime can be resumed by re-running the same cell.

Edit the CONFIG block, not the code.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

# --------------------------------------------------------------------- CONFIG
REPO_URL = "https://github.com/ElBalor/AlienX-Operator-2D.git"
PROJECT_SUBDIR = "The Oracle"           # folder inside the repo
WORKDIR = "/content/AlienX-Operator-2D"  # where to clone on Colab
AUDIO_CLIPS = 200                      # per class; 200 real + 200 fake (audio)
# FaceForensics++ (real manipulation types: deepfake/face2face/faceswap/neuraltextures)
USE_FFPP = True                        # True = use FF++ (multi-class); False = FakeAVCeleb
FFPP_ROOT = "data/ffpp"               # where FaceForensics++ lives on Drive/local
FFPP_COMPRESSION = "c23"               # raw / c0 / c23 / c40 (official tree only)
FFPP_CLIPS = 300                       # max clips per manipulation (None = all)
# Auto-download from Hugging Face if the tree is missing (bitmind/FaceForensicsC23, ~18GB)
FFPP_HF_REPO = "bitmind/FaceForensicsC23"
FFPP_HF_FILE = "FaceForensics++_C23.zip"
FFPP_AUTO_DOWNLOAD = True
VIDEO_CLIPS = 300                      # total clips taken from FakeAVCeleb (if not FFPP)
# Truth-Oracle image domain: a folder tree with one subfolder per class
# (e.g. real/, ai_generated/, real_art/). Set USE_IMAGES=True and point
# IMAGE_ROOT at it to add AI-art vs real-art supervision.
USE_IMAGES = False
IMAGE_ROOT = "data/images"
IMAGE_CLIPS = 500                      # max images per class
EPOCHS = 20
BATCH_SIZE = 8                         # 8 fits a T4 at 224px / 8 frames
LR = 3e-4
FRAMES = 8
IMAGE_SIZE = 224
RUN_NAME = "oracle-multimodal"
RUN_PRESET = "universal" if USE_IMAGES else "ffpp"
# ---------------------------------------------------------------------------

IN_COLAB = "google.colab" in sys.modules

if IN_COLAB:
    try:
        from google.colab import userdata
        import os as _os
        _tok = userdata.get("HF_TOKEN")
        if _tok:
            _os.environ.setdefault("HF_TOKEN", _tok)
            _os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", _tok)
            print("HF_TOKEN loaded from Colab secrets", flush=True)
    except Exception:
        pass


def run(command: str) -> None:
    print(f"\n$ {command}", flush=True)
    import subprocess as _sp
    proc = _sp.Popen(command, shell=True, stdout=_sp.PIPE, stderr=_sp.STDOUT,
                     text=True, bufsize=1)
    collected: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        collected.append(line)
    proc.wait()
    if proc.returncode != 0:
        tail = "".join(collected[-40:])
        raise subprocess.CalledProcessError(proc.returncode, command,
                                            output="".join(collected),
                                            stderr=tail)


def main() -> int:
    if IN_COLAB:
        run("pip -q install av torchaudio scikit-learn requests datasets torchcodec qsa-attention")

    root = Path.cwd()
    if IN_COLAB:
        import os
        if not Path(WORKDIR).is_dir():
            print("cloning from GitHub...", flush=True)
            run(f"git clone --depth 1 {REPO_URL} {WORKDIR}")
        root = Path(WORKDIR) / PROJECT_SUBDIR
        if not root.is_dir():
            raise SystemExit(f"project folder not found after clone: {root}")
        print(f"project: {root}", flush=True)
    sys.path.insert(0, str(root))
    import os
    os.chdir(root)
    print(f"cwd: {Path.cwd()}", flush=True)

    # Warm up oracle imports once (first import can take 20-40s).
    print("warming up oracle modules...", flush=True)
    import oracle.dataset  # noqa: F401
    print("oracle modules ready", flush=True)

    manifests = root / "data" / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)

    # 1. audio: real and fake speech, downloaded
    audio_dir = manifests / "audio"
    if not (audio_dir / "train.csv").is_file():
        run(f"python tools/build_manifest.py audio-hf --n {AUDIO_CLIPS} "
            f"--dest 'data/av/audio_downloads' --output '{audio_dir}' "
            f"--split 0.8 0.1 0.1")
    else:
        print(f"reusing {audio_dir}", flush=True)

    # 2. video: FaceForensics++ (multi-class) OR FakeAVCeleb labels
    video_dir = manifests / "video"
    if not (video_dir / "train.csv").is_file():
        if USE_FFPP:
            ffpp_root = Path(FFPP_ROOT)
            # Auto-download + extract from Hugging Face if the tree is missing.
            if FFPP_AUTO_DOWNLOAD and not ffpp_root.is_dir():
                print("FF++ tree missing; downloading from Hugging Face (resumable, ~18GB)...", flush=True)
                script = """import os, shutil, zipfile
from huggingface_hub import hf_hub_download
p = hf_hub_download('{repo}', '{fname}', repo_type='dataset')
print('downloaded:', p, flush=True)
out = '{out}'
z = zipfile.ZipFile(p)
members = [m for m in z.namelist() if not m.endswith('/')]
print('extracting', len(members), 'files', flush=True)
z.extractall(os.path.dirname(out) or '.')
extracted = os.path.join(os.path.dirname(out) or '.', z.namelist()[0].split('/')[0])
if extracted != out and os.path.isdir(extracted):
    if os.path.exists(out):
        shutil.rmtree(out)
    os.rename(extracted, out)
print('extracted to', out, flush=True)
""".format(repo=FFPP_HF_REPO, fname=FFPP_HF_FILE, out=str(ffpp_root))
                script_path = root / "_download_ffpp.py"
                script_path.write_text(script)
                run(f'python "{script_path}"')
            ffpp_root = str(ffpp_root)
            limit_arg = (f"--limit {FFPP_CLIPS}" if FFPP_CLIPS else "")
            run(f"python tools/build_manifest.py ffpp --root '{ffpp_root}' "
                f"--compression {FFPP_COMPRESSION} {limit_arg} "
                f"--output-dir '{video_dir}' --split 0.7 0.15 0.15")
        else:
            video_root = "data/av/videos"
            run(f"python tools/build_manifest.py video --video-root '{video_root}' "
                f"--n {VIDEO_CLIPS} --output-dir '{video_dir}' --split 0.7 0.15 0.15")
    else:
        print(f"reusing {video_dir}", flush=True)

    # 2b. image domain (AI art vs real art) - optional
    image_dir = manifests / "image"
    if USE_IMAGES:
        if not (image_dir / "train.csv").is_file():
            classes = ["real", "ai_generated", "real_art"]
            run(f"python tools/build_manifest.py image-folder --root '{IMAGE_ROOT}' "
                f"--class-names {' '.join(classes)} --limit {IMAGE_CLIPS} "
                f"--output-dir '{image_dir}' --split 0.8 0.1 0.1")
        else:
            print(f"reusing {image_dir}", flush=True)

    # 3. merge both modalities into one manifest per split
    from oracle.dataset import read_manifest, write_manifest

    for split in ("train", "val"):
        rows = []
        dropped = 0
        folders = [audio_dir, video_dir]
        if USE_IMAGES:
            folders.append(image_dir)
        for folder in folders:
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
            raise SystemExit(f"no usable rows for the {split} split; build the "
                             f"manifests first (dropped {dropped})")
        write_manifest(manifests / f"{split}.csv", rows)
        videos = sum(1 for row in rows if row.video_label is not None)
        audios = sum(1 for row in rows if row.audio_label is not None)
        print(f"{split}: {len(rows)} usable rows ({videos} with a video label, "
              f"{audios} with an audio label; dropped {dropped})", flush=True)

    # 4. train all three modalities together
    run(f"python train.py --train '{manifests / 'train.csv'}' "
        f"--val '{manifests / 'val.csv'}' "
        f"--output 'data/runs/{RUN_NAME}' "
        f"--epochs {EPOCHS} --batch-size {BATCH_SIZE} --lr {LR} "
        f"--frames {FRAMES} --image-size {IMAGE_SIZE} --workers 2 "
        f"--preset {RUN_PRESET} --resume")

    print(f"\nweights: {root / 'data' / 'runs' / RUN_NAME / 'best.pt'}")
    print(f'score a file with:\n  python demo.py --checkpoint '
          f'data/runs/{RUN_NAME}/best.pt --input <file>')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
