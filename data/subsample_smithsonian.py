#!/usr/bin/env python3
"""Derives a smaller Smithsonian sample from an existing one, without
downloading anything: a seeded choice of records per unit (museum), each
with all of its images, so the new sample's pairs are a subset of the
source's and results on the two can be compared pair by pair.

Usage:
    python3 data/subsample_smithsonian.py \\
        --source per-unit-5_max-jpgs-5_seed-0 --per-unit 2 --seed 0
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

SAMPLES_DIR = Path(__file__).resolve().parent / "smithsonian" / "samples"
GOLD_PAIRS_NAME = "gold_pairs.csv"
MANIFEST_NAME = "manifest.json"


def subsample(source: str, per_unit: int, seed: int) -> Path:
    source_dir = SAMPLES_DIR / source
    with open(source_dir / GOLD_PAIRS_NAME, newline="") as gold_file:
        reader = csv.DictReader(gold_file)
        columns = reader.fieldnames
        rows = list(reader)
    records_by_unit: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        if row["record_id"] not in records_by_unit[row["unit_code"]]:
            records_by_unit[row["unit_code"]].append(row["record_id"])
    rng = random.Random(seed)
    kept = set()
    for unit in sorted(records_by_unit):
        records = sorted(records_by_unit[unit])
        kept.update(rng.sample(records, min(per_unit, len(records))))
    kept_rows = [row for row in rows if row["record_id"] in kept]

    target_dir = SAMPLES_DIR / f"{source}_subset-per-unit-{per_unit}_seed-{seed}"
    target_dir.mkdir(parents=True, exist_ok=True)
    with open(target_dir / GOLD_PAIRS_NAME, "w", newline="") as gold_file:
        writer = csv.DictWriter(gold_file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(kept_rows)
    manifest = {
        "derived_from": source,
        "args": {"per_unit": per_unit, "seed": seed},
        "n_records": len(kept),
        "n_images": len({row["jpg_path"] for row in kept_rows}),
        "n_units": len(records_by_unit),
    }
    (target_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2))
    return target_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="a directory under data/smithsonian/samples/")
    parser.add_argument("--per-unit", type=int, required=True, help="records kept per unit")
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    target = subsample(args.source, args.per_unit, args.seed)
    print(target)
    print((target / MANIFEST_NAME).read_text())


if __name__ == "__main__":
    main()
