import string
import numpy as np

try:
    from jiwer import cer as compute_cer, wer as compute_wer
except ImportError:
    def _levenshtein(s1, s2):
        dp = list(range(len(s2) + 1))
        for i, c1 in enumerate(s1, 1):
            prev, dp[0] = dp[0], i
            for j, c2 in enumerate(s2, 1):
                temp = dp[j]
                dp[j] = prev if c1 == c2 else 1 + min(prev, dp[j], dp[j - 1])
                prev = temp
        return dp[-1]

    def compute_cer(refs, hyps):
        edits = sum(_levenshtein(r, h) for r, h in zip(refs, hyps))
        chars = sum(max(len(r), 1) for r in refs)
        return edits / chars

    def compute_wer(refs, hyps):
        edits = sum(_levenshtein(r.split(), h.split()) for r, h in zip(refs, hyps))
        words = sum(max(len(r.split()), 1) for r in refs)
        return edits / words


def evaluate_predictions(references, predictions):
    """
    Computes primary (CER) and secondary (WER) metrics,
    plus per-category (per-class) character accuracy and line-length breakdown.
    """
    overall_cer = compute_cer(references, predictions) * 100.0
    overall_wer = compute_wer(references, predictions) * 100.0

    # Per-class character recall breakdown (Uppercase, Lowercase, Digits, Punctuation)
    categories = {
        "uppercase": set(string.ascii_uppercase),
        "lowercase": set(string.ascii_lowercase),
        "digits": set(string.digits),
        "punctuation": set(string.punctuation),
    }
    cat_stats = {k: {"total": 0, "matched": 0} for k in categories}

    # Line-length breakdown
    length_buckets = {"short (<30 chars)": [], "medium (30-50 chars)": [], "long (>50 chars)": []}

    for ref, pred in zip(references, predictions):
        # Line length bucket
        sample_cer = compute_cer([ref], [pred]) * 100.0
        if len(ref) < 30:
            length_buckets["short (<30 chars)"].append(sample_cer)
        elif len(ref) <= 50:
            length_buckets["medium (30-50 chars)"].append(sample_cer)
        else:
            length_buckets["long (>50 chars)"].append(sample_cer)

        # Character class tracking
        for cat_name, char_set in categories.items():
            ref_chars = [c for c in ref if c in char_set]
            pred_chars = [c for c in pred if c in char_set]
            cat_stats[cat_name]["total"] += len(ref_chars)
            # Count matched occurrences up to ground truth count
            for c in set(ref_chars):
                cat_stats[cat_name]["matched"] += min(ref_chars.count(c), pred_chars.count(c))

    per_class_recall = {}
    for cat_name, stats in cat_stats.items():
        if stats["total"] > 0:
            per_class_recall[cat_name] = round((stats["matched"] / stats["total"]) * 100.0, 2)
        else:
            per_class_recall[cat_name] = None

    length_cer = {
        bucket: round(float(np.mean(vals)), 2) if vals else None
        for bucket, vals in length_buckets.items()
    }

    return {
        "CER (%)": round(overall_cer, 2),
        "WER (%)": round(overall_wer, 2),
        "per_class_recall (%)": per_class_recall,
        "cer_by_length (%)": length_cer,
    }


def aggregate_seed_results(seed_metrics_list):
    """Computes mean +- SD across multiple random seeds (required: >= 3 seeds)."""
    cers = [m["CER (%)"] for m in seed_metrics_list]
    wers = [m["WER (%)"] for m in seed_metrics_list]
    return {
        "CER_mean_sd": f"{np.mean(cers):.2f} ± {np.std(cers):.2f}",
        "WER_mean_sd": f"{np.mean(wers):.2f} ± {np.std(wers):.2f}",
    }
