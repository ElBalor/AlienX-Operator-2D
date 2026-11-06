"""Create leakage-resistant train/validation/test CSVs from an image manifest.

Input CSV columns: path,label,source_video,identity. Rows sharing either an
identity or source video are joined into one connected split group.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def split_manifest(source: Path, output: Path, val_ratio: float,
                   test_ratio: float, seed: int) -> None:
    with source.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"path", "label", "source_video", "identity"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("Input must include path,label,source_video,identity columns")
        rows = list(reader)
    if len(rows) < 3:
        raise ValueError("At least three image rows are required")
    aliases = {"real": 0, "authentic": 0, "0": 0,
               "fake": 1, "manipulated": 1, "1": 1}
    uf = UnionFind(len(rows))
    first_seen: dict[tuple[str, str], int] = {}
    labels = []
    for index, row in enumerate(rows):
        label = row["label"].strip().lower()
        if label not in aliases:
            raise ValueError(f"Invalid label {row['label']!r} on row {index + 2}")
        labels.append(aliases[label])
        for key in ("source_video", "identity"):
            value = row[key].strip()
            if not value:
                raise ValueError(f"Missing {key} on row {index + 2}")
            token = (key, value)
            if token in first_seen:
                uf.union(index, first_seen[token])
            else:
                first_seen[token] = index
    groups = [uf.find(i) for i in range(len(rows))]

    indices = list(range(len(rows)))
    holdout_ratio = val_ratio + test_ratio
    if not 0 < val_ratio < 1 or not 0 < test_ratio < 1 or holdout_ratio >= 1:
        raise ValueError("val_ratio and test_ratio must be positive and sum to less than 1")
    outer = GroupShuffleSplit(n_splits=1, test_size=holdout_ratio, random_state=seed)
    train_idx, hold_idx = next(outer.split(indices, labels, groups))
    rel_test = test_ratio / holdout_ratio
    inner = GroupShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed + 1)
    val_rel, test_rel = next(inner.split(hold_idx, [labels[i] for i in hold_idx],
                                         [groups[i] for i in hold_idx]))
    split_indices = {
        "train": list(train_idx),
        "val": [hold_idx[i] for i in val_rel],
        "test": [hold_idx[i] for i in test_rel],
    }
    for name, part in split_indices.items():
        present = {labels[i] for i in part}
        if present != {0, 1}:
            raise ValueError(f"{name} split contains only one class; add groups or adjust ratios")
    output.mkdir(parents=True, exist_ok=True)
    for name, part in split_indices.items():
        target = output / f"{name}.csv"
        with target.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["path", "label", "source_video", "identity"])
            writer.writeheader()
            for i in part:
                row = rows[i].copy()
                image = Path(row["path"].strip())
                if not image.is_absolute():
                    row["path"] = str((source.parent / image).resolve())
                row["label"] = str(labels[i])
                writer.writerow({key: row[key] for key in writer.fieldnames})
        counts = {"real": sum(labels[i] == 0 for i in part),
                  "fake": sum(labels[i] == 1 for i in part)}
        print(f"{name}: {len(part)} frames ({counts['real']} real, {counts['fake']} fake) -> {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/splits"))
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    split_manifest(args.manifest.resolve(), args.output.resolve(),
                   args.val_ratio, args.test_ratio, args.seed)


if __name__ == "__main__":
    main()
