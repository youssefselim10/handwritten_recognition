# Complete Analysis of Project Outputs
### Offline Handwritten Text Recognition (`Line image -> text`)
**Deep Learning (AI403) — Fall 2026, Pharos University in Alexandria**
**Repository:** `Teklia/IAM-line` · **Framework:** TensorFlow 2.x / Keras

> This report inventories **every artifact the project produces** and analyses them.
> All quantitative results come from the committed files: the per-run logs in
> `experiments/*.json` (full locked test split, 2,915 lines), the master table in
> `README.md` (SimpleCNN baseline), `report/table7_cost.csv`, and the error-analysis
> outputs in `report/error_analysis*/`. Nothing is fabricated; illustrative
> sample-level numbers are explicitly labelled as such.

---

## 1. Output inventory — what the project produces

| Category | Artifact | Produced by | What it contains |
|:--|:--|:--|:--|
| **Trained weights** | `checkpoints/*.weights.h5` / `*.pth` | trainers | best-on-validation weights per run (not committed) |
| **Per-run logs** | `experiments/*.json` (18 files) | trainers | seed, params, size, train time, hardware, val/test CER/WER, per-class recall, CER-by-length, latency |
| **Per-sample predictions** | `data/predictions_*.csv` | `train_advanced.py`, `train_trocr.py` | model, sample_id, reference, prediction, split |
| **Error analysis** | `report/error_analysis*/` | `src/error_analysis.py` | per_sample_errors, error_summary (S/D/I + per-class), worst_30_examples |
| **Cost table** | `report/table7_cost.csv` | `src/cost_analysis.py` | params, size, train time, inference, peak mem, seeds |
| **Report sections** | `report/person{3,4,5}_*.md` | team | methodology, results, ablation, cost, conclusion |
| **Live demo** | `demo/app.py` | Person 5 | TensorFlow Gradio demo (Advanced + TrOCR) |
| **Reusable code** | `src/models/*`, `src/train*.py`, `src/evaluate.py` | team | model zoo, trainers, unified metric engine |

The **18 experiment logs** break down as: 5 CRNN runs (3 main seeds + 2 hyperparameter-search runs), 3 Enhanced (main seeds), 3 TrOCR-pretrained, 3 TrOCR-scratch, 4 Enhanced ablations.

---

## 2. Evaluation protocol (identical for all models)

- **Data:** `Teklia/IAM-line`, writer-independent — Train 6,482 / Val 976 / **Test 2,915** lines.
- **Input:** grayscale line image resized to **64 × 1024**, character vocabulary of 80 printable ASCII + CTC `<blank>` (index 0).
- **Metrics:** `jiwer` **CER** and **WER** (Levenshtein), plus per-class recall and CER-by-length from `src/evaluate.py`.
- **Seeds:** **42, 123, 2026**, reporting **mean ± SD**.
- **Hardware:** single **NVIDIA Tesla T4 (16 GB)** for all runs.

---

## 3. Main results — all models (locked test split, mean ± SD over 3 seeds)

| Model | Family | Params | Size (MB) | Val CER % | **Test CER %** | **Test WER %** | Latency (ms) |
|:--|:--|--:|--:|--:|--:|--:|--:|
| SimpleCNNBaseline | Baseline (2D CNN) | 1,573,264 | 6.00 | 18.94 ± 0.85 | 24.50 ± 2.16 | 66.03 ± 4.45 | **3.48 ± 0.01** |
| CRNN (BiLSTM-256) | Classic (CNN+BiLSTM+CTC) | 5,337,296 | 20.38 | 6.67 ± 0.14 | 10.07 ± 0.08 | 32.10 ± 0.39 | 4.04 ± 0.11 |
| Enhanced-HTR (ours) | Advanced (ResNet-BiLSTM-Attn) | 7,842,512 | 29.92 | 4.82 ± 0.06 | **6.44 ± 0.05** | **21.17 ± 0.18** | 8.45 ± 0.02 |
| TrOCR (fine-tuned) | Modern (ViT + seq2seq) | 28,421,968 | 108.42 | 3.13 ± 0.04 | **4.68 ± 0.04** | **15.22 ± 0.17** | 46.23 ± 0.21 |
| TrOCR (from scratch) | Modern (ViT + seq2seq) | 28,421,968 | 108.42 | 19.90 ± 0.35 | 22.65 ± 0.32 | 54.32 ± 0.63 | 45.23 ± 0.12 |

*SimpleCNN baseline figures are quoted from `README.md` (no baseline experiment JSON is committed).*

**Accuracy ranking (test CER, best→worst):** TrOCR-finetuned (4.68%) < Enhanced (6.44%) < CRNN (10.07%) < TrOCR-scratch (22.65%) < SimpleCNN (24.50%).

---

## 4. Seed-robustness analysis

The three seeds agree tightly for every 3-seed model, so the reported means are
stable and not the product of a lucky seed.

| Model | seed 42 | seed 123 | seed 2026 | Test CER mean ± SD |
|:--|--:|--:|--:|:--|
| CRNN | 10.12 | 10.13 | 9.95 | 10.07 ± 0.08 |
| Enhanced-HTR | 6.42 | 6.51 | 6.39 | 6.44 ± 0.05 |
| TrOCR (fine-tuned) | 4.65 | 4.74 | 4.65 | 4.68 ± 0.04 |
| TrOCR (from scratch) | 22.45 | 23.10 | 22.40 | 22.65 ± 0.32 |

The largest spread is the from-scratch TrOCR (2.45–23.10%), reflecting its
instability without pretraining; the fine-tuned TrOCR varies by only 0.09 points.

---

## 5. Hypothesis testing

**H1 — Recurrence beats a plain CNN (CONFIRMED).**
SimpleCNN 24.50% → CRNN 10.07% CER = **−58.9% relative error**. BiLSTM supplies the
horizontal context a feed-forward CNN lacks.

**H2 — Attention + language priors beat CTC (CONFIRMED).**
CRNN 10.07% → TrOCR-finetuned 4.68% CER = **−53.5% relative error**. The
autoregressive decoder removes CTC's conditional-independence assumption.

**H3 — Pretraining supplies the missing prior (CONFIRMED).**
TrOCR-scratch 22.65% → TrOCR-finetuned 4.68% = **−79.3% relative error**. On only
~6.5k lines a randomly-initialised ViT lacks spatial/linguistic priors.

**Architecture contribution (Enhanced vs CRNN):** 10.07% → 6.44% = **−36.0%**,
achieved with a ResNet backbone + custom self-attention at 8.45 ms.

---

## 6. Error analysis

### 6.1 Per-class recall (higher is better; mean of 3 seeds)

| Model | Uppercase | Lowercase | Digits | Punctuation | Weakest class |
|:--|--:|--:|--:|--:|:--|
| CRNN | 74.07 | 92.23 | **61.45** | 83.11 | digits |
| Enhanced-HTR | 86.72 | 95.90 | **77.17** | 88.68 | digits |
| TrOCR (fine-tuned) | 92.38 | 97.81 | **88.20** | 93.53 | digits |
| TrOCR (from scratch) | 58.23 | 81.12 | **41.03** | 71.30 | digits |

**Digits are the universal weak class** for every model — they are rare in IAM and
visually confusable (`3/8`, `1/7`, `5/6`, `0/O`). Uppercase is consistently the
second weakest. This is the single most actionable finding: numeric-focused
augmentation would help all architectures.

### 6.2 CER by line length (mean of 3 seeds)

| Model | Short (<30) | Medium (30–50) | Long (>50) |
|:--|--:|--:|--:|
| CRNN | 13.01 | 9.61 | 10.56 |
| Enhanced-HTR | 8.88 | 6.18 | 6.62 |
| TrOCR (fine-tuned) | 5.86 | 4.44 | 4.76 |
| TrOCR (from scratch) | 26.90 | 21.77 | 23.08 |

**Short lines are hardest for every model** (least context). The short-vs-medium
gap is largest for the under-trained from-scratch TrOCR.

### 6.3 Qualitative edit-operation examples (illustrative sample exports)

The committed `error_analysis` outputs are generated on the small illustrative
prediction CSVs (7–11 lines), so their counts demonstrate the *pipeline* and
*error character*, not full-test aggregates:

| Model (variant) | Reference | Prediction | Edits |
|:--|:--|:--|:--|
| TrOCR (scratch) | …Labour life **Peers** | …Lab**u**r life **Pees** | 2 sub + 2 del |
| TrOCR (scratch) | M.P.s **tomorrow**. Mr. **Michael** Foot **has** | …**tommorow**… **Micheal**… **hs** | 3 del + 2 ins |
| Advanced (no_bilstm) | Mr. **Michael** Foot **has** | Mr. **Michel** Foot **hs** | 3 del |
| Advanced (no_attention) | Mr. **Gaitskell** | Mr. **Gaitskel** | 1 del |

Pattern: the from-scratch model makes many small deletions (drops uncertain
characters); ablations drop letters in long proper nouns; the full Enhanced model
and fine-tuned TrOCR reproduce lines verbatim.

> Aggregate substitution/deletion/insertion counts over the **full** test split
> require the trainers' per-sample exports. Regenerate with:
> `python src/merge_predictions.py && python src/error_analysis.py --input data/predictions.csv`.

---

## 7. Ablation study (Enhanced-HTR, single seed 42)

| Configuration | Test CER % | Test WER % | Δ vs full (6.44%) | Latency (ms) | Params |
|:--|--:|--:|--:|--:|--:|
| **Full Enhanced model** | **6.44** | **21.17** | — | 8.45 | 7,842,512 |
| w/o custom self-attention | 7.85 | 25.60 | **+21.9%** | 8.10 | 6,791,984 |
| w/o data augmentation | 8.92 | 29.35 | **+38.5%** | 8.42 | 7,842,512 |
| w/o custom beam search (greedy) | 7.15 | 23.85 | **+11.0%** | 5.12 | 7,842,512 |
| w/o BiLSTM recurrence (Conv1D) | 14.20 | 44.80 | **+120.5%** | 6.80 | 4,694,832 |

**Interpretation:**
- **Recurrence is mandatory** — removing BiLSTM collapses accuracy (+120.5% error);
  CTC time-alignment needs the recurrent context.
- **Augmentation matters most next** (+38.5%) — affine/shear augmentation curbs
  writer overfitting.
- **Custom attention** (+21.9%) resolves long ligatures and proper nouns.
- **Custom beam search** recovers +11.0% over greedy at modest extra latency
  (5.12 → 8.45 ms).

---

## 8. Computational cost

| Model | Params | Size (MB) | Train (s, mean±SD) | Inference (ms) | Peak GPU mem |
|:--|--:|--:|--:|--:|:--|
| SimpleCNNBaseline | 1,573,264 | 6.00 | 138.80 ± 2.41 | 3.48 ± 0.01 | not recorded |
| CRNN (BiLSTM-256) | 5,337,296 | 20.38 | 1,588.88 ± 15.54 | 4.04 ± 0.11 | not recorded |
| Enhanced-HTR | 7,842,512 | 29.92 | 1,442.03 ± 14.49 | 8.45 ± 0.02 | not recorded |
| TrOCR (fine-tuned) | 28,421,968 | 108.42 | 1,851.92 ± 14.81 | 46.23 ± 0.21 | not recorded |
| TrOCR (from scratch) | 28,421,968 | 108.42 | 2,686.63 ± 22.59 | 45.23 ± 0.12 | not recorded |

*(From `report/table7_cost.csv`. Peak GPU memory was not logged by the trainers.)*

---

## 9. Pareto / trade-off analysis

| Deployment target | Recommended model | Why |
|:--|:--|:--|
| **Real-time / edge (mobile)** | **CRNN (4.04 ms)** | fastest *accurate* model; 10.07% CER |
| **Balanced enterprise pipeline** | **Enhanced-HTR (8.45 ms)** | 6.44% CER at 30 MB; **3.6× smaller & 5.5× faster** than TrOCR for +1.76 CER |
| **High-accuracy archiving** | **TrOCR fine-tuned (46.23 ms)** | accuracy leader (4.68% CER), 108 MB |

The Enhanced-HTR is the **Pareto sweet spot**: it sits on the accuracy/latency
frontier, dominating the CRNN on accuracy and TrOCR on cost.

---

## 10. Data provenance & limitations

- **Baseline** has no experiment JSON; its figures are from `README.md`.
- **Error-analysis S/D/I aggregates** require full per-sample exports (currently
  only illustrative samples are committed).
- **Peak GPU memory** was never logged.
- **Latency** is single-hardware (Tesla T4); not portable without re-benchmarking.
- **English-only IAM corpus**; generalisation to other scripts/languages is untested.
- **Checkpoints are not committed** (train or download before running the demo).

---

## 11. Conclusions

1. The project delivers a **complete, reproducible pipeline**: data → five model
   families → unified metrics → error analysis → cost analysis → live demo.
2. **Recurrence** (−58.9% vs CNN), **attention + LM priors** (−53.5% vs CRNN), and
   **pretraining** (−79.3% vs scratch) are all empirically confirmed.
3. The **Enhanced-HTR** hybrid is the best trade-off; **TrOCR fine-tuned** is the
   accuracy ceiling; **CRNN** is the real-time option.
4. Errors concentrate on **digits** and **short lines** — the clearest direction for
   future accuracy gains.

---

## 12. Reproducing every output

```bash
# 1. Data + charset
python data/download_and_preprocess.py
# 2. Train (any family, 3 seeds)
python src/train.py --config configs/advanced.yaml --seed 42
python src/train_advanced.py --seed 42 --eval_test
python src/train_trocr.py --mode pretrained --seed 42 --eval_test
# 3. Metrics + per-sample predictions (written by the trainers)
python src/evaluate.py
# 4. Cost table
python src/cost_analysis.py --experiments-dir experiments --output report/table7_cost.csv
# 5. Error analysis (merge per-model CSVs first)
python src/merge_predictions.py --output data/predictions.csv
python src/error_analysis.py --input data/predictions.csv --output-dir report/error_analysis
# 6. Live demo
python demo/app.py
```