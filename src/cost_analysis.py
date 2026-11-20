"""Aggregate training/inference cost fields from experiments/*.json.

Run from repository root:
    python src/cost_analysis.py --experiments-dir experiments --output report/table7_cost.csv
Missing values remain blank; they are never fabricated.
"""
from __future__ import annotations
import argparse, csv, json, statistics
from pathlib import Path

def fmt_mean_sd(values, digits=2):
    vals = [float(v) for v in values if v is not None]
    if not vals: return ""
    sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    return f"{statistics.mean(vals):.{digits}f} ± {sd:.{digits}f}"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments-dir", default="experiments")
    ap.add_argument("--output", default="report/table7_cost.csv")
    args = ap.parse_args()
    exp_dir = Path(args.experiments_dir)
    paths = sorted(exp_dir.glob("*.json"))
    if not paths:
        raise SystemExit(f"No experiment JSON files found in {exp_dir}")
    runs = []
    for path in paths:
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"Skipping {path}: {e}")
            continue
        test = d.get("test_metrics") or {}
        val = d.get("best_val_metrics") or {}
        runs.append({
            "model": d.get("model", path.stem.split("_seed")[0]),
            "seed": d.get("seed", ""),
            "parameters": d.get("parameters"),
            "model_size_mb": d.get("model_size_mb"),
            "training_time_sec": d.get("training_time_sec"),
            "inference_ms": test.get("inference_time_ms_per_sample", val.get("inference_time_ms_per_sample")),
            "peak_gpu_memory_mb": d.get("peak_gpu_memory_mb"),
            "hardware": d.get("hardware", ""),
            "hidden_size": d.get("hidden_size"),
            "lr": d.get("lr"),
            "batch_size": d.get("batch_size"),
        })
    grouped = {}
    for r in runs:
        # Keep hyperparameter configurations separate: never average unlike runs.
        config = (r["model"], r["hidden_size"], r["lr"], r["batch_size"])
        grouped.setdefault(config, []).append(r)
    output = []
    for config, rs in sorted(grouped.items(), key=lambda item: str(item[0])):
        model, hidden_size, lr, batch_size = config
        config_label = model
        details = []
        if hidden_size is not None: details.append(f"hidden={hidden_size}")
        if lr is not None: details.append(f"lr={lr:g}")
        if batch_size is not None: details.append(f"batch={batch_size}")
        if details: config_label += " (" + ", ".join(details) + ")"
        output.append({
            "Model / configuration": config_label,
            "Runs": len(rs),
            "Parameters": next((r["parameters"] for r in rs if r["parameters"] is not None), ""),
            "Model size (MB)": next((r["model_size_mb"] for r in rs if r["model_size_mb"] is not None), ""),
            "Training time (sec, mean ± SD)": fmt_mean_sd([r["training_time_sec"] for r in rs]),
            "Inference (ms/sample, mean ± SD)": fmt_mean_sd([r["inference_ms"] for r in rs]),
            "Peak GPU memory (MB)": fmt_mean_sd([r["peak_gpu_memory_mb"] for r in rs]),
            "Hardware": ", ".join(sorted({str(r["hardware"]) for r in rs if r["hardware"]})),
            "Seeds": ", ".join(str(r["seed"]) for r in rs if r["seed"] != ""),
        })
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(output[0].keys()))
        w.writeheader(); w.writerows(output)
    print(f"Saved {len(output)} model row(s) to {out.resolve()}")
    print("Note: blank peak-memory fields mean the training scripts did not record that measurement.")

if __name__ == "__main__":
    main()
