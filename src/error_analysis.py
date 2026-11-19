"""Sample-level error analysis for handwritten text recognition.

Input CSV columns (required): model, sample_id, reference, prediction
Optional: writer_id, split
Run from repository root:
    python src/error_analysis.py --input data/predictions.csv --output-dir report/error_analysis
"""
from __future__ import annotations
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import string

try:
    from jiwer import cer as jiwer_cer, wer as jiwer_wer
except ImportError:
    jiwer_cer = jiwer_wer = None

def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j-1] + (ca != cb)))
        prev = cur
    return prev[-1]

def safe_cer(ref: str, hyp: str) -> float:
    return 100.0 * levenshtein(ref, hyp) / max(len(ref), 1)

def safe_wer(ref: str, hyp: str) -> float:
    rw, hw = ref.split(), hyp.split()
    return 100.0 * levenshtein(rw, hw) / max(len(rw), 1)

def edit_breakdown(ref: str, hyp: str) -> dict:
    """Approximate aligned edit categories using SequenceMatcher opcodes."""
    from difflib import SequenceMatcher
    counts = Counter()
    matcher = SequenceMatcher(a=ref, b=hyp, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "replace":
            counts["substitutions"] += max(i2-i1, j2-j1)
        elif tag == "delete":
            counts["deletions"] += i2-i1
        elif tag == "insert":
            counts["insertions"] += j2-j1
    return counts

def char_class(ch: str) -> str:
    if ch in string.ascii_uppercase: return "uppercase"
    if ch in string.ascii_lowercase: return "lowercase"
    if ch in string.digits: return "digits"
    if ch in string.punctuation: return "punctuation"
    if ch.isspace(): return "whitespace"
    return "other"

def read_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"model", "sample_id", "reference", "prediction"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing required CSV columns: {sorted(missing)}")
        rows = []
        for row in reader:
            row["reference"] = row.get("reference") or ""
            row["prediction"] = row.get("prediction") or ""
            rows.append(row)
    if not rows:
        raise ValueError("The predictions CSV has no data rows.")
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/predictions.csv")
    ap.add_argument("--output-dir", default="report/error_analysis")
    args = ap.parse_args()
    rows = read_rows(Path(args.input))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    sample_rows, grouped = [], defaultdict(list)
    totals = defaultdict(Counter)
    class_totals = defaultdict(Counter)
    for row in rows:
        model, ref, hyp = row["model"], row["reference"], row["prediction"]
        edits = edit_breakdown(ref, hyp)
        c = safe_cer(ref, hyp)
        w = safe_wer(ref, hyp)
        grouped[model].append((ref, hyp))
        totals[model].update(edits)
        for ch in ref:
            class_totals[model][char_class(ch)] += 1
        sample_rows.append({
            "model": model, "sample_id": row["sample_id"],
            "writer_id": row.get("writer_id", ""),
            "reference": ref, "prediction": hyp,
            "cer_percent": round(c, 3), "wer_percent": round(w, 3),
            "substitutions": edits["substitutions"],
            "deletions": edits["deletions"], "insertions": edits["insertions"],
        })

    summaries = []
    for model, pairs in sorted(grouped.items()):
        refs, hyps = zip(*pairs)
        if jiwer_cer and jiwer_wer:
            model_cer = 100 * jiwer_cer(list(refs), list(hyps))
            model_wer = 100 * jiwer_wer(list(refs), list(hyps))
        else:
            # Micro-average edit rates, consistent with the fallback evaluator.
            model_cer = 100 * sum(levenshtein(r,h) for r,h in pairs) / max(sum(len(r) for r,_ in pairs), 1)
            model_wer = 100 * sum(levenshtein(r.split(),h.split()) for r,h in pairs) / max(sum(len(r.split()) for r,_ in pairs), 1)
        t = totals[model]
        denom = max(sum(class_totals[model].values()), 1)
        summaries.append({
            "model": model, "samples": len(pairs),
            "CER_percent": round(model_cer, 3), "WER_percent": round(model_wer, 3),
            "substitutions": t["substitutions"], "deletions": t["deletions"],
            "insertions": t["insertions"],
            "uppercase_reference_chars": class_totals[model]["uppercase"],
            "lowercase_reference_chars": class_totals[model]["lowercase"],
            "digit_reference_chars": class_totals[model]["digits"],
            "punctuation_reference_chars": class_totals[model]["punctuation"],
        })

    def write_csv(path, records):
        if not records: return
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            w.writeheader(); w.writerows(records)

    write_csv(out/"per_sample_errors.csv", sample_rows)
    write_csv(out/"error_summary.csv", summaries)
    worst = sorted(sample_rows, key=lambda x: x["cer_percent"], reverse=True)[:30]
    write_csv(out/"worst_30_examples.csv", worst)
    (out/"error_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"Processed {len(rows)} predictions from {len(grouped)} model(s).")
    print(f"Saved results to: {out.resolve()}")

if __name__ == "__main__":
    main()
