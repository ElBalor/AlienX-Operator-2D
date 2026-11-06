"""Audit Hub split labels and source-video overlap without decoding images."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Hugging Face dataset repo ID")
    parser.add_argument("--config", default=None, help="Optional dataset config name")
    parser.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--group-column", default="video_id",
                        help="Column identifying the original source video")
    parser.add_argument("--real-label", required=True,
                        help="Raw label value that means real; verify from the dataset card")
    parser.add_argument("--fake-label", required=True,
                        help="Raw label value that means fake; verify from the dataset card")
    parser.add_argument("--token", default=None)
    parser.add_argument("--output", type=Path, default=Path("split_audit.json"))
    args = parser.parse_args()
    if str(args.real_label) == str(args.fake_label):
        parser.error("real-label and fake-label must be different")

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install `datasets` first: pip install datasets") from exc

    report = {"dataset": args.dataset, "group_column": args.group_column,
              "label_column": args.label_column,
              "declared_mapping": {str(args.real_label): "real", str(args.fake_label): "fake"},
              "splits": {}, "group_overlap": {}}
    group_sets: dict[str, set[str]] = {}

    for split in args.splits:
        rows = load_dataset(args.dataset, name=args.config, split=split,
                            streaming=True, token=args.token)
        missing_columns = {args.label_column, args.group_column} - set(rows.column_names)
        if missing_columns:
            parser.error(f"split {split!r} lacks required columns: {sorted(missing_columns)}")
        rows = rows.select_columns([args.label_column, args.group_column])
        label_counts: Counter[str] = Counter()
        groups: set[str] = set()
        missing_group = 0
        row_count = 0
        for row in rows:
            row_count += 1
            raw_label = str(row[args.label_column])
            label_counts[raw_label] += 1
            raw_group = row.get(args.group_column)
            if raw_group is None or str(raw_group).strip() == "":
                missing_group += 1
            else:
                groups.add(str(raw_group))
            if row_count % 50_000 == 0:
                print(f"[{split}] scanned={row_count:,} groups={len(groups):,}", flush=True)
        report["splits"][split] = {
            "rows": row_count,
            "raw_label_counts": dict(label_counts),
            "real_rows": label_counts[str(args.real_label)],
            "fake_rows": label_counts[str(args.fake_label)],
            "unexpected_label_rows": sum(v for k, v in label_counts.items()
                                          if k not in {str(args.real_label), str(args.fake_label)}),
            "unique_groups": len(groups),
            "rows_missing_group_id": missing_group,
        }
        group_sets[split] = groups
        print(f"[{split}] rows={row_count:,} labels={dict(label_counts)} "
              f"unique_groups={len(groups):,} missing_group={missing_group:,}", flush=True)

    split_names = list(group_sets)
    any_overlap = False
    for i, left in enumerate(split_names):
        for right in split_names[i + 1:]:
            overlap = group_sets[left] & group_sets[right]
            report["group_overlap"][f"{left}__{right}"] = {
                "overlap_count": len(overlap),
                "examples": sorted(overlap)[:20],
            }
            any_overlap |= bool(overlap)
    report["source_video_group_disjoint"] = not any_overlap
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved audit: {args.output}")


if __name__ == "__main__":
    main()
