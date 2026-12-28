import sys
from pathlib import Path
sys.path.insert(0, str(Path(".").resolve()))
import argparse, csv, json, time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from oracle import OracleMultimodal
from oracle.dataset import ClipDataset, collate, read_manifest
print("imports ok", flush=True)
print("cuda available:", torch.cuda.is_available(), flush=True)
device = torch.device("cuda")
m = OracleMultimodal(image_width=32, image_blocks=2, image_grid=16, video_width=32, video_blocks=1, video_grid=4, audio_width=32, audio_blocks=1, fusion_width=32, heads=2, frames=2, delta_dim=8)
m = m.to(device)
print("moved ok", flush=True)
