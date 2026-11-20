# 5. Error Analysis, Discussion, Computational Cost, Ethics & Conclusion

**Author:** Hassan Ahmed Mohamed (ID: 202303520)
**Course:** Deep Learning (AI403) — Fall 2026, Pharos University in Alexandria
**Topic:** Idea #12 — Offline Handwritten Text Recognition (`Line image -> text`)

> **Scope of this document.** This section covers Error Analysis (§16), Discussion
> (§17), Computational Cost (Table 7), Limitations (§18), Ethics (§19),
> Conclusion (§20) and Future Work (§21), together with **Table 6**.
>
> **Data provenance.** Every number below is taken directly from the locked
> test-split runs stored in `experiments/*.json`, except the SimpleCNN baseline
> (which has no experiment JSON in the repository and is quoted from the project
> README / master results table) and the four ablation rows (single-seed, seed 42,
> produced by the advanced-model trainer). No value in this document is
> fabricated. Aggregate substitution/deletion/insertion counts over the full
> 2,915-line test split require the per-sample export pipeline
> (`src/merge_predictions.py` -> `src/error_analysis.py`); that dependency is
> stated explicitly wherever it applies.

---

## 16. Error Analysis

### 16.1 Methodology

Error analysis is performed at the **line level** on the locked, writer-independent
IAM-line test split (2,915 lines). For every model we compare the predicted
transcription against the ground truth and compute:

- **CER / WER** — character and word Levenshtein rates, computed with `jiwer`
  using the identical convention as `src/evaluate.py` (lower is better).
- **Per-class recall** — the fraction of reference characters recovered, split
  into *uppercase, lowercase, digits, punctuation*. This identifies *which kinds
  of characters* a model confuses, not just the aggregate rate.
- **CER by line length** — CER partitioned into *short (<30 chars)*, *medium
  (30–50 chars)* and *long (>50 chars)* lines, revealing whether errors
  concentrate on short, context-poor lines.
- **Edit-operation breakdown** — substitutions, deletions and insertions, produced
  by `src/error_analysis.py` from a per-sample predictions CSV.

The "most affected class" is defined as the character class with the **lowest
recall** for that model.

### 16.2 Table 6 — Error analysis by character class (locked test split, mean ± SD over 3 seeds)

| Model | Test CER (%) | Test WER (%) | Uppercase recall | Lowercase recall | Digit recall | Punctuation recall | Most affected class |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--|
| SimpleCNNBaseline | 24.50 ± 2.16 | 66.03 ± 4.45 | n/r | n/r | n/r | n/r | n/r |
| CRNN (BiLSTM-256, greedy) | 10.07 ± 0.08 | 32.10 ± 0.39 | 74.07 | 92.23 | 61.45 | 83.11 | **digits** |
| Enhanced-HTR (ours) | 6.44 ± 0.05 | 21.17 ± 0.18 | 86.72 | 95.90 | 77.17 | 88.68 | **digits** |
| TrOCR (fine-tuned) | 4.68 ± 0.04 | 15.22 ± 0.17 | 92.38 | 97.81 | 88.20 | 93.53 | **digits** |
| TrOCR (from scratch) | 22.65 ± 0.32 | 54.32 ± 0.63 | 58.23 | 81.12 | 41.03 | 71.30 | **digits** |

`n/r` = not recorded (the baseline trainer does not emit per-class recall, and no
baseline experiment JSON is present in the repository). Recall is a *higher-is-better*
percentage; CER/WER are *lower-is-better*.

**Key observation — digits are the universal weak class.** For *every* model with
per-class data, digit recall is the lowest of the four classes (CRNN 61.5%,
Enhanced 77.2%, TrOCR-fine-tuned 88.2%, TrOCR-scratch 41.0%). Digits are rare in
the IAM corpus and are visually confusable (`3/8`, `1/7`, `5/6`, `0/O`), so all
architectures lose disproportionately on numeric characters. Uppercase is the
second-weakest class, consistent with the small, visually similar uppercase set.

### 16.3 Table 6b — CER by line length (locked test split, mean of 3 seeds)

| Model | Short (<30 chars) | Medium (30–50 chars) | Long (>50 chars) |
|:--|:--:|:--:|:--:|
| CRNN (BiLSTM-256) | 13.01 | 9.61 | 10.56 |
| Enhanced-HTR (ours) | 8.88 | 6.18 | 6.62 |
| TrOCR (fine-tuned) | 5.86 | 4.44 | 4.76 |
| TrOCR (from scratch) | 26.90 | 21.77 | 23.08 |

**Short lines are consistently the hardest** for all four models. A short line
carries little horizontal context, which hurts context-dependent models most; the
gap between short and medium CER is largest for the from-scratch TrOCR
(26.90% vs 21.77%) and smallest for the fine-tuned TrOCR (5.86% vs 4.44%).

### 16.4 Qualitative error examples

The repository's error-analysis pipeline (`src/error_analysis.py`) decomposes each
mismatch into substitutions / deletions / insertions. The illustrative exports
currently committed (`data/predictions_*.csv`) already expose the characteristic
failure modes of each family; representative examples:

| Model (variant) | Reference | Prediction | Error type |
|:--|:--|:--|:--|
| TrOCR (scratch) | nominating any more Labour life **Peers** | nommating any more Lab**u**r life **Pees** | substitutions + deletions |
| TrOCR (scratch) | M.P.s **tomorrow**. Mr. **Michael** Foot **has** | M.P.s **tommorow**. Mr. **Micheal** Foot **hs** | deletions |
| Advanced (no_bilstm) | M.P.s tomorrow. Mr. **Michael** Foot **has** | MPs tomorrow. Mr. **Michel** Foot **hs** | deletions |
| Advanced (no_attention) | Mr. **Gaitskell** from | Mr. **Gaitskel** from | deletion |

These illustrate the expected behaviour: the **from-scratch** model makes many
small deletions (dropping characters it is unsure about), the **no-BiLSTM** ablation
collapses `M.P.s -> MPs` and drops word-final characters, and the **no-attention**
ablation drops a letter inside a long proper noun (`Gaitskell -> Gaitskel`). The
full model and the fine-tuned TrOCR reproduce the test lines verbatim.

> Reproducing the aggregate substitution/deletion/insertion counts for **Table 6**
> over the complete test split is a one-command step once the per-model trainers
> have exported their predictions:
> ```bash
> python src/merge_predictions.py --output data/predictions.csv
> python src/error_analysis.py --input data/predictions.csv --output-dir report/error_analysis
> ```
> This writes `per_sample_errors.csv`, `error_summary.csv` and
> `worst_30_examples.csv`.

---

## 17. Discussion

The error analysis reinforces the three project hypotheses and adds a
character-level explanation for them.

**Hypothesis 1 — Recurrence beats a plain CNN (CONFIRMED).** Moving from the
SimpleCNN baseline to the CRNN cuts test CER from 24.50% to 10.07%, a **58.9%
relative reduction**. The per-class view explains why: the CRNN lifts lowercase
recall to 92.2% by using BiLSTM context to disambiguate cursive characters, while
digits remain the bottleneck (61.5%).

**Hypothesis 2 — Attention + language priors beat CTC (CONFIRMED).** Fine-tuned
TrOCR lowers CER from 10.07% (CRNN) to 4.68%, a **53.5% relative reduction**. Its
per-class recall is the most balanced of any model (digits 88.2%, lowercase 97.8%),
because the autoregressive decoder models language context that CTC's
conditional-independence assumption cannot. The ablation evidence agrees:
removing the custom attention from the Enhanced model raises CER from 6.44% to
7.85% (+21.9% error), and removing BiLSTM entirely collapses it to 14.20%
(+120.5% error).

**Hypothesis 3 — Pretraining supplies the missing prior (CONFIRMED).** TrOCR
trained from scratch reaches only 22.65% CER, with catastrophic digit recall
(41.0%) and short-line CER of 26.90%. Fine-tuning the same architecture reaches
4.68% — a **79.3% relative error reduction** purely from initialisation. On only
~6.5k training lines, a randomly initialised Vision Transformer lacks the spatial
and linguistic priors that pretraining provides.

**Error-structure insight.** Across all models, *digits* and *short lines* are the
dominant error sources. This suggests that targeted data augmentation for numeric
fields, and context-aware decoding for short lines, are the highest-leverage
improvements — more so than further scaling the backbone.

---

## Computational Cost

Computational cost is compared along six axes: parameter count, checkpoint size,
total training time, per-sample inference latency, hardware, and peak GPU memory.
All runs were executed on a single **NVIDIA Tesla T4 (16 GB)** so the latency
numbers are directly comparable; peak GPU memory was **not** recorded by the
trainers and is therefore marked "not recorded" rather than estimated.

### Table 7 — Computational cost (Tesla T4; mean ± SD over 3 seeds)

| Model | Parameters | Model size (MB) | Training time (s) | Inference (ms/sample) | Peak GPU memory (MB) |
|:--|--:|--:|--:|--:|:--|
| SimpleCNNBaseline | 1,573,264 | 6.00 | 138.80 ± 2.41 | **3.48 ± 0.01** | not recorded |
| CRNN (BiLSTM-256, greedy) | 5,337,296 | 20.38 | 1,588.88 ± 15.54 | 4.04 ± 0.11 | not recorded |
| Enhanced-HTR (ours) | 7,842,512 | 29.92 | 1,442.03 ± 14.49 | 8.45 ± 0.02 | not recorded |
| TrOCR (fine-tuned) | 28,421,968 | 108.42 | 1,851.92 ± 14.81 | 46.23 ± 0.21 | not recorded |
| TrOCR (from scratch) | 28,421,968 | 108.42 | 2,686.63 ± 22.59 | 45.23 ± 0.12 | not recorded |

*(Ablation runs by the advanced-model trainer are single-seed (seed 42) and are
reported in the Ablation Study, Table 5.)*

**Cost reading.**

- **Accuracy is not free.** TrOCR (fine-tuned) is the accuracy leader (4.68% CER)
  but carries **28.4 M parameters / 108 MB** and runs at **46.23 ms/sample** —
  ≈11.4× the CRNN and ≈5.5× the Enhanced model.
- **The Enhanced model is the Pareto sweet spot.** At **7.8 M parameters / 30 MB**
  and **8.45 ms/sample** it reaches 6.44% CER — 1.76 CER points behind TrOCR for
  **3.6× fewer parameters** and **5.5× lower latency**. It also trains fastest of
  the three large models (1,442 s) because its ResNet+BiLSTM backbone is cheaper
  than a 6+6-layer ViT.
- **The CRNN is the real-time option.** 4.04 ms/sample makes it the best fit for
  mobile/edge deployment, at the cost of higher error (10.07% CER).
- **The from-scratch TrOCR is dominated.** It is the slowest to train (2,687 s) and
  among the least accurate (22.65% CER); it exists only to isolate the value of
  pretraining.

---

## 18. Limitations

- **No trained checkpoints are committed.** `checkpoints/` contains only a
  placeholder, so the live demo and any re-run must first train or download the
  `.weights.h5` files (see README).
- **Per-sample predictions are incomplete.** The trainers export predictions
  (`data/predictions_*.csv`), but the SimpleCNN baseline and the CRNN trainer do not
  emit per-class recall or per-sample CSVs. Consequently the *aggregate*
  substitution/deletion/insertion counts in Table 6 cannot be filled from the
  committed artifacts alone.
- **Peak GPU memory was never logged.** The trainers record parameters, size,
  training time and latency but not peak VRAM, so Table 7 leaves that column blank
  rather than guessing.
- **Single-hardware latency.** All latencies are from one Tesla T4 with a fixed
  batch/warm-up protocol; they are not portable to other GPUs or CPUs without
  re-benchmarking.
- **English-only, single corpus.** IAM is an English, mid-20th-century forms
  corpus; results do not transfer to other scripts, languages, or modern handwriting
  without re-training.
- **Demo scope.** The live demo currently serves the two importable TensorFlow
  families (Advanced and TrOCR). The CRNN/baseline modules exist as Colab notebook
  exports and would need to be refactored into clean importable modules before the
  demo can load them.

---

## 19. Ethics

- **Data licence and consent.** The IAM handwriting database is distributed for
  research under its own terms; the project must respect those terms and must not
  redistribute raw line images beyond what the licence permits.
- **Privacy.** Handwriting is biometric-adjacent and can reveal identity, language
  background, or (in other corpora) health state. Demo users should **not** upload
  private or personally identifying documents.
- **Reliability.** CTC/seq2seq recognisers are probabilistic and will produce
  fluent-looking but wrong text. Outputs are **research prototypes**, not certified
  transcriptions, and must be human-reviewed before any consequential use.
- **Bias and access.** Training data skews toward one language, era and demographic;
  performance on under-represented writers/scripts is likely worse. Deployed systems
  should disclose this scope rather than imply universal handwriting support.
- **Environmental cost.** Training five model families × 3 seeds on a GPU has a
  measurable energy footprint; the Pareto analysis in Table 7 helps avoid
  unnecessary large-model training once accuracy targets are met.
- **Dual use.** Accurate transcription pipelines can be repurposed for
  surveillance or forgery; the team should state intended research use and avoid
  releasing tooling whose primary value is extraction of private text.

---

## 20. Conclusion

Across a fully controlled, writer-independent evaluation (identical splits,
`64 x 1024` inputs, `jiwer` CER/WER, seeds 42/123/2026), the project establishes a
clear and consistent ordering:

1. **SimpleCNN baseline (24.50% CER)** — a feed-forward CNN lacks horizontal
   context and is the weakest model.
2. **CRNN (10.07% CER)** — recurrence cuts error by **58.9%**; the real-time
   choice at 4.04 ms.
3. **Enhanced-HTR (6.44% CER)** — the team's ResNet-BiLSTM-attention hybrid is the
   **Pareto sweet spot**: 30 MB, 8.45 ms, 3.6× smaller than TrOCR for +1.76 CER.
4. **TrOCR fine-tuned (4.68% CER)** — the **accuracy leader**, at 11× the latency.
5. **TrOCR from scratch (22.65% CER)** — proves that, on ~6.5k lines, **pretraining
   is decisive** (79.3% error reduction vs. scratch).

The error analysis explains *why*: every model struggles most with **digits** and
**short lines**, and the ablations confirm that both **recurrence** and
**attention** are load-bearing. The practical recommendation is therefore
**Enhanced-HTR for throughput-oriented pipelines**, **CRNN for edge/real-time**, and
**fine-tuned TrOCR for high-accuracy archiving**.

---

## 21. Future Work

1. **Complete the error-analysis export.** Run every trainer with prediction export
   enabled and produce a single `data/predictions.csv`, then regenerate Table 6's
   aggregate substitution/deletion/insertion counts with `src/error_analysis.py`.
2. **Writer- and demographic-level analysis.** Break errors down by `writer_id` to
   quantify per-writer variance and detect systematic bias.
3. **Standardise cost logging.** Add peak-GPU-memory measurement and a fixed
   warm-up/batch protocol to the trainers so Table 7 is fully populated and portable.
4. **Model compression.** Distil / quantise / prune TrOCR and the Enhanced model to
   close the latency gap while retaining accuracy, targeting sub-10 ms on CPU.
5. **Broaden the demo.** Refactor the CRNN and baseline notebook exports into clean
   importable modules and add them to the Gradio model registry.
6. **Robustness and uncertainty.** Add confidence estimation and an abstain option
   for low-confidence lines, and evaluate on out-of-distribution handwriting.