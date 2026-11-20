"""Merge per-model prediction exports into the single CSV used by error analysis.

The training scripts export one file per model / seed, e.g.:

    data/predictions_advanced_enhanced_seed42.csv
    data/predictions_trocr_pretrained_seed42.csv
    data/predictions_advanced_no_attention.csv

``src/error_analysis.py`` expects a single CSV with the columns
``model, sample_id, reference, prediction`` (plus optional ``writer_id``/``split``).
This utility concatenates those exports, keeps the union of columns, and writes a
consolidated file ready for error analysis.

Run from the repository root:

    # Merge every predictions_*.csv except the output file itself
    python src/merge_predictions.py --output data/predictions.csv

    # Then run the error analysis across all models at once
    python src/error_analysis.py --input data/predictions.csv --output-dir report/error_analysis

Options:
    --inputs GLOB      Input glob (default: data/predictions_*.csv)
    --output PATH      Output CSV (default: data/predictions.csv)
    --exclude GLOB     Extra glob(s) to exclude (repeatable); the output is always skipped
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
from pathlib import Path

REQUIRED = ["model", "sample_id", "reference", "prediction"]
REQUIRED_SET = set(REQUIRED)


def _read_rows(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fields = list(reader.fieldnames or [])
        if not REQUIRED_SET.issubset({f.strip() for f in fields}):
            return fields, None  # not a predictions file -> signal skip
        rows = [{(k.strip() if k else k): (v or "") for k, v in row.items()} for row in reader]
        return fields, rows


def main():
    ap = argparse.ArgumentParser(description="Merge per-model prediction CSVs for error analysis.")
    ap.add_argument("--inputs", default="data/predictions_*.csv",
                    help="Glob of input prediction CSVs (default: data/predictions_*.csv)")
    ap.add_argument("--output", default="data/predictions.csv", help="Output CSV path")
    ap.add_argument("--exclude", action="append", default=[], help="Extra glob(s) to exclude (repeatable)")
    args = ap.parse_args()

    out_path = Path(args.output).resolve()
    inputs = sorted(set(glob.glob(args.inputs)))
    excluded = set()
    for pat in args.exclude:
        excluded.update(Path(p).resolve() for p in glob.glob(pat))
    excluded.add(out_path)

    merged_fields, merged_rows = [], []
    used = []
    for raw in inputs:
        path = Path(raw).resolve()
        if path in excluded or not path.is_file():
            continue
        fields, rows = _read_rows(path)
        if rows is None:
            print(f"Skipping {path.name}: missing required columns {REQUIRED}")
            continue
        if not rows:
            print(f"Skipping {path.name}: no data rows")
            continue
        for f in fields:
            if f not in merged_fields:
                merged_fields.append(f)
        merged_rows.extend(rows)
        used.append(path.name)

    if not merged_rows:
        raise SystemExit(f"No prediction rows found from glob '{args.inputs}'.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=merged_fields)
        writer.writeheader()
        for row in merged_rows:
            writer.writerow({k: row.get(k, "") for k in merged_fields})

    per_model: dict[str, int] = {}
    for row in merged_rows:
        per_model[row.get("model", "?")] = per_model.get(row.get("model", "?"), 0) + 1

    print(f"Merged {len(merged_rows)} rows from {len(used)} file(s): {', '.join(used)}")
    print("Rows per model:")
    for model, n in sorted(per_model.items()):
        print(f"  {model}: {n}")
    print(f"Saved consolidated predictions to {out_path}")


if __name__ == "__main__":
    main()