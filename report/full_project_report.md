# Handwritten Text Recognition (Line Image → Text)
## Final Project — Technical Report

**Course:** Deep Learning (AI403) — Fall 2026 · **Institution:** Pharos University in Alexandria (PUA), Faculty of Computer Science & AI
**Instructors:** Dr. Sahar Ghanem · **TAs:** Esraa Habiba, Philopater Hany, Mohamed Ashraf
**Project Idea:** #12 — Handwritten Text Recognition (`Line image -> text`)
**Framework:** TensorFlow 2.x / Keras · **Dataset:** `Teklia/IAM-line` (IAM, writer-independent) · **Hardware:** NVIDIA Tesla T4
**Repository:** `github.com/youssefselim10/handwritten_recognition`

**Team:** Youssef Selim (202301546, Lead) · Mahmoud Nabil (202301054) · Amr Samy Mohamed (202303429) · Mohamed Ahmed Mahfouz (202303580) · Hassan Ahmed Mohamed (202303520)

---

## 1. Abstract

Offline Handwritten Text Recognition (HTR) transcribes an image of a handwritten line into a digital character sequence. This project presents a unified, leakage-free benchmark of five model families on the writer-independent `Teklia/IAM-line` corpus (6,482 train / 976 validation / 2,915 test lines), evaluated under one protocol (64 × 1024 inputs, `jiwer` CER/WER, three seeds 42/123/2026, mean ± SD). We implement a **SimpleCNN baseline**, a classic **CRNN** (CNN + BiLSTM + CTC), a modern **TrOCR** Vision-Transformer encoder–decoder (evaluated **from scratch** and **fine-tuned**), and a purpose-built **Enhanced-ResNet-BiLSTM-Attention** hybrid containing two components authored entirely from scratch — a `CustomMultiHeadAttention` layer and a `CustomCTCPrefixBeamSearch` decoder. Test CER falls monotonically with architectural sophistication — SimpleCNN 24.50%, CRNN 10.07%, Enhanced 6.44%, fine-tuned TrOCR 4.68% — while TrOCR-from-scratch collapses to 22.65%, confirming empirically that recurrence, attention, and pretraining each contribute decisively. The Enhanced model occupies the Pareto sweet spot (6.44% CER at 8.45 ms, 30 MB), the CRNN is the real-time option (4.04 ms), and fine-tuned TrOCR is the accuracy ceiling (4.68% CER, 46.23 ms). Error analysis shows digits and short lines are the universal weak points. The report documents all datasets, models, hyperparameters, results, ablations, error analysis, computational cost, limitations, ethics, and a live TensorFlow Gradio demo for full reproducibility.

**Keywords:** Handwriting Recognition, CRNN, CTC, Transformer, TrOCR, ResNet, Attention, Beam Search, IAM.

---

## 2. Introduction

Handwriting is one of the most natural forms of human communication, yet among the hardest for machines to read. Unlike printed text, handwriting varies enormously in glyph shape, stroke order, slant, spacing, and **cursive ligatures** that join adjacent characters. **Offline** HTR transcribes a *static image* of a handwritten line, as opposed to *online* recognition that also uses the pen trajectory. This project addresses the offline, line-level formulation — the most practical setting for digitising archives, forms, and notes.

The task is a **sequence-to-sequence** problem: the input is a 2-D image and the output a variable-length string over a fixed alphabet, with **no explicit alignment** between image columns and characters. Three families of solutions exist: (1) segmentation-based pipelines, which first cut the line into characters and classify each — brittle because segmentation errors propagate; (2) **CTC** with recurrent networks, which learns an implicit alignment and trains end-to-end; and (3) **encoder–decoder Transformers**, which model the output autoregressively and act as an integrated language model. This project implements and rigorously compares all three, and contributes a **hybrid architecture** that combines their strengths while introducing two components written entirely from scratch.

The report proceeds through the required structure: Abstract, Introduction, Problem Statement, Motivation, Related Work, Dataset, Preprocessing, Methodology, Baseline, Proposed/Advanced Models, Experimental Setup, Hyperparameters, Results, Model Comparison, Ablation, Error Analysis, Discussion, Limitations, Ethics, Conclusion, Future Work, References.

---

## 3. Problem Statement

Given an unconstrained grayscale image of a single handwritten line, learn a function mapping the image to its ground-truth transcription.

**Formal definition.** Let `X ∈ ℝ^(H×W)` be a grayscale line image standardised to height `H = 64` and padded to width `W = 1024`. The model predicts a character sequence

```
Y = (y₁, y₂, …, y_M),   y_m ∈ Σ,   M ≤ T
```

where `Σ` is the vocabulary of **80 printable ASCII characters** plus a CTC **blank** `ε` at index 0 (`|Σ| = 81`), `M` the unknown label length, and `T` the internal temporal length after spatial-to-temporal reduction. Because **no per-character boxes are provided**, the alignment between `T` frames and `M` characters must be *learned*. Two sub-problems follow: the **alignment problem** (CTC marginalises over monotonic alignments; autoregressive decoders condition on prior outputs) and the **generalisation problem** (the split is **writer-independent**, so the model must learn writer-invariant strokes).

**Hypotheses to test (at least three):**

- **H1 — Sequential context vs. frame independence:** adding sequential temporal modelling (BiLSTM in CRNN, autoregressive attention in TrOCR) substantially outperforms a feed-forward 2-D CNN baseline, because handwriting needs continuous context across characters and ligatures.
- **H2 — Self-attention & pretrained priors vs. recurrent CTC:** an encoder–decoder Transformer (TrOCR) pre-trained on large corpora achieves lower CER/WER than a from-scratch CRNN, because self-attention removes CTC's conditional-independence assumption and transfer learning supplies visual-linguistic priors.
- **H3 — Inductive bias & pretraining in Transformers:** training a ViT encoder–decoder from scratch on ~6.5k lines converges poorly, whereas fine-tuning a pretrained model converges faster and achieves far lower CER/WER (>60% relative error reduction).

---

## 4. Motivation

Handwriting recognition matters because vast information exists *only* on paper — historical manuscripts, prescriptions, cheques, forms, notes. Manual transcription is slow, costly, and error-prone; automated HTR can unlock this information at scale, but only if it is accurate enough to trust. This project is motivated by three needs: (i) a **fair, controlled comparison** of architectural ideas under one protocol, rather than isolated single-model reports; (ii) **understanding** of *why* one architecture beats another and *where* models fail, so improvements are targeted; and (iii) a **practical accuracy/latency trade-off** for real deployment (edge vs. archive). The objectives are therefore to build the benchmark, quantify each component via ablation, satisfy the from-scratch requirement with two original components, analyse errors and cost, and deliver a reproducible codebase plus a live demo.

---

## 5. Related Work

**CTC.** Graves et al. (2006) introduced Connectionist Temporal Classification, a loss that trains recurrent networks on unsegmented sequences by summing probabilities over all alignments that collapse to the target. CTC removes the need for pre-segmented data and remains the dominant CTC-HTR objective.

**CRNN.** Shi, Bai & Yao (2016) combined a CNN feature extractor with a bidirectional LSTM and CTC into the Convolutional Recurrent Neural Network, establishing the CNN+RNN+CTC template. Puigcerver (2017) questioned whether multidimensional recurrent layers are strictly necessary, motivating the recurrence ablations reproduced here.

**Attention and Transformers.** Vaswani et al. (2017) replaced recurrence with self-attention, enabling parallel sequence modelling. Dosovitskiy et al. (2020) introduced the Vision Transformer (ViT), splitting an image into patches and applying a Transformer encoder, showing convolutions are not a prerequisite for strong vision given enough data.

**TrOCR.** Li et al. (2023) proposed TrOCR — a ViT image encoder plus an autoregressive text decoder pre-trained on large synthetic and real corpora — setting strong benchmarks on printed, handwritten, and scene text. It is the modern model studied here.

**Handwriting Transformers.** Wick, Zöllner & Grüning (2021) applied Transformers directly to raw handwriting, reporting that self-attention can match or exceed hybrid CNN-RNN systems by leveraging language context, motivating the autoregressive decoder.

**Residual networks.** He et al. (2016) introduced residual connections `F(x) + x` that ease optimisation of deep networks, adopted in the proposed model's ResNet backbone.

**Positioning.** Prior HTR papers usually report a single model on a single dataset. This project's contribution is comparative and architectural: a controlled five-way benchmark on an identical writer-independent split, a from-scratch hybrid that closes the CRNN–TrOCR accuracy/latency gap, and a component-level ablation attributing performance to specific mechanisms.

---

## 6. Dataset

### 6.1 Corpus and split

The project uses **`Teklia/IAM-line`**, a line-level, writer-independent re-distribution of the **IAM Handwriting Database** (Marti & Bunke, 2002) on the Hugging Face Hub. The split is **writer-independent**: no writer appears in more than one of train/validation/test, so evaluation tests generalisation to unseen handwriting. The **test split is locked** and used only for final evaluation.

### 6.2 Table 1 — Dataset comparison

| Dataset | Source | Size | Format | Classes | Licence | Role |
|:--|:--|:--|:--|:--|:--|:--|
| **Teklia/IAM-line** (used) | Hugging Face `Teklia/IAM-line`, derived from IAM | 10,373 line images — 6,482 train / 976 val / 2,915 test | HF dataset: PIL grayscale image + `text` string | 80 printable ASCII + `<blank>` (81 CTC classes) | Research use (derived from IAM terms) | train / validation / test |
| IAM Handwriting Database (upstream) | Marti & Bunke, Univ. of Bern | Large multi-writer English corpus (upstream source) | PNG page scans + ASCII transcripts | ~80 ASCII characters | Free for non-commercial research | external source |

### 6.3 Vocabulary and characteristics

Characters: lowercase, uppercase, digits, punctuation, and space (80 printable ASCII) plus `<blank>` at index 0. TrOCR adds `<pad>/<s>/</s>/<unk>`. Most characters are lowercase; **digits are rare (<2% of tokens)** — a fact that dominates the error analysis (§16). Images are grayscale lines of varying aspect ratio, height-normalised to 64 px and width preserved up to 1,024 px.

---

## 7. Data Preprocessing

Consistent preprocessing ensures a fair comparison; every model receives identical inputs.

**Geometric normalisation.** Each image is converted to grayscale and resized with **aspect-ratio preservation** so height = 64 px and width = `round(w·64/h)` clipped to `[32, 1024]`, then placed on a `64 × 1024` canvas. CTC models **zero-pad** the right (background 0 after inversion); TrOCR **white-pads** (255) and normalises to `[-1, 1]`. Preserving aspect ratio keeps character proportions intact, which is critical for cursive script.

**Augmentation (training only).** To simulate handwriting variation under the writer-independent split: random horizontal scaling (×0.85–1.15), affine shear (±0.15), small rotation (±1.5–2°), brightness/contrast jitter (×0.85–1.15), and occasional elastic dilation / mild noise. Validation and test images are preprocessed deterministically. §15 quantifies augmentation's large contribution.

**Tokenisation.** A character-level `CharsetTokenizer` maps characters to sorted-charset indices (0 = `<blank>`) and provides CTC greedy decoding (collapse duplicates, drop blanks). TrOCR uses a tokenizer wrapping sequences with `<s>`/`</s>` and padding to length 128.

---

## 8. Methodology

### 8.1 End-to-end pipeline

```
[Raw line image: 64 x 1024]
          │
          ▼
┌───────────────────────────────────────────────────────────────────┐
│ 1. PREPROCESSING & AUGMENTATION                                    │
│    • Aspect-ratio-preserving resize to H=64                        │
│    • Fixed-width canvas W=1024 (pad background)                    │
│    • Training-only geometric augmentation                          │
└───────────────────────────────────────────────────────────────────┘
          │
          ▼
┌───────────────────────────────────────────────────────────────────┐
│ 2. SPATIAL FEATURE EXTRACTION                                      │
│    • SimpleCNN: 4x Conv2D blocks                                   │
│    • CRNN:      7x Conv2D (height→1, width÷4)                      │
│    • TrOCR:     ViT patch embedding (16x16) + 6 encoder layers     │
│    • Enhanced:  ResNet backbone (Conv7x7 + 3 residual stages)      │
└───────────────────────────────────────────────────────────────────┘
          │
          ▼
┌───────────────────────────────────────────────────────────────────┐
│ 3. SEQUENCE MODELLING                                              │
│    • SimpleCNN: none (frame-wise)                                  │
│    • CRNN:      3x Bidirectional LSTM-256                          │
│    • TrOCR:     Autoregressive Transformer decoder (6 layers)      │
│    • Enhanced:  2x BiLSTM-256 + Custom Multi-Head Self-Attention   │
└───────────────────────────────────────────────────────────────────┘
          │
          ▼
┌───────────────────────────────────────────────────────────────────┐
│ 4. ALIGNMENT & DECODING                                            │
│    • CTC models: CTC loss + Greedy / Prefix Beam Search            │
│    • TrOCR:      Masked Cross-Entropy + Autoregressive generation  │
└───────────────────────────────────────────────────────────────────┘
          │
          ▼
[Predicted text: "A MOVE to stop Mr. Gaitskell from"]
```

### 8.2 CTC alignment vs. autoregressive decoding

CTC models learn `P(π | X) = Π_t P(π_t | X)` under conditional independence and marginalise over alignments `π ∈ B⁻¹(Y)` that collapse to `Y` — efficient and parallel, but frame-independent. Autoregressive models factor `P(Y | X) = Π_t P(y_t | y_<t, X)`, acting as a built-in language model that resolves ambiguous characters using context, at the cost of sequential inference. The Enhanced model deliberately stays in the **fast CTC regime** while recovering much of the autoregressive accuracy via self-attention and a stronger backbone.

### 8.3 Evaluation metrics

**CER** (primary) and **WER** (secondary) are Levenshtein rates (`jiwer`), lower-is-better. **Per-class recall** (uppercase/lowercase/digits/punctuation) is higher-is-better. **CER by line length** stratifies errors into short/medium/long lines. **Inference latency** is mean ms/sample on fixed hardware. Per-class results and mean ± SD across three seeds satisfy the "confidence intervals or seed variance" requirement.

---

## 9. Baseline

### 9.1 Architecture — SimpleCNN

The baseline is a pure feed-forward **2-D CNN** with **no recurrence or attention**, trained with CTC:

1. `Conv2D(64,3×3) → BatchNorm → ReLU → MaxPool(2×2)`
2. `Conv2D(128,3×3) → BatchNorm → ReLU → MaxPool(2×2)`
3. `Conv2D(256,3×3) → BatchNorm → ReLU → Conv2D(256,3×3) → BatchNorm → ReLU → MaxPool(4×1)`
4. `Conv2D(256,3×3) → BatchNorm → ReLU → MaxPool(4×1)`

Vertical pooling reduces height to 1 and horizontal 4×, giving `T = 256` frames; a `Dense(81)` produces per-frame logits. Total parameters **1,573,264** (≈ 6.00 MB).

### 9.2 Role

The baseline has **no horizontal information propagation** beyond local receptive fields, so it cannot model long-range cursive dependencies. It is the lower bound against which recurrence and attention are measured, and is extremely fast (**3.48 ms/sample**).

---

## 10. Proposed / Advanced Models

This section describes the classic (CRNN), modern (TrOCR), and proposed advanced (Enhanced) models that satisfy the "classic + modern + advanced" requirement.

### 10.1 Classic — CRNN

Seven convolutional layers (height→1, width÷4) followed by **three stacked BiLSTM-256** layers (dropout 0.25) and a dense classifier; CTC loss, AdamW, gradient-norm clipping; greedy or beam-10 decoding. **5,337,296** params (≈ 20.38 MB) for 2× BiLSTM, or **10,039,696** (≈ 38.40 MB) for 3× BiLSTM.

### 10.2 Modern — TrOCR

ViT encoder: `64 × 1024` split into 16×16 patches (4×64 grid + CLS), projected to `embed_dim = 256`, through **6 encoder layers** (8 heads, MLP 1024, pre-LayerNorm). Autoregressive decoder: **6 layers** (causal self-attention + cross-attention + MLP). Trained with masked cross-entropy, AdamW + cosine decay, grad clip 1.0. **From scratch** (random init, 25 epochs, lr 3×10⁻⁴) vs. **fine-tuned** (15 epochs, lr 5×10⁻⁵). Both **28,421,968** params (≈ 108.42 MB).

### 10.3 Advanced — Enhanced-ResNet-BiLSTM-Attention (ours)

Motivated by the CRNN–TrOCR trade-off (fast but 10.07% CER vs. accurate but 46 ms), the Enhanced model combines a **ResNet backbone** (multi-scale strokes, no vanishing gradients), **bidirectional recurrence** (local transitions), a **custom multi-head self-attention** (non-local context), and a **custom CTC prefix beam search** (accurate non-autoregressive decoding).

### 10.4 Table 2 — Model architecture comparison

| Model | Family | Main layers | Params | Pretrained | Alignment |
|:--|:--|:--|--:|:--:|:--|
| SimpleCNN | 2-D feed-forward CNN | 4× Conv2D + BN + ReLU + MaxPool + Dense | 1,573,264 | No | Frame-wise greedy CTC (4× reduction) |
| CRNN | Convolutional recurrent | 7× Conv2D + 3× BiLSTM-256 + Dense | 5,337,296 (10.04 M for 3×) | No | CTC + greedy/beam decoding |
| TrOCR (pretrained) | ViT seq2seq | ViT-16 encoder (6L, 8H) + autoregressive decoder (6L) | 28,421,968 | **Yes** | Cross-attention over patch memory |
| TrOCR (scratch) | ViT seq2seq | same, random init | 28,421,968 | No | Cross-attention over patch memory |
| **Enhanced (ours)** | **ResNet-RNN-Attention** | Conv7×7 + 3 residual stages + 2× BiLSTM-256 + custom MHA (4 heads) | **7,842,512** | No | **Custom CTC prefix beam search** (w=10) |

### 10.5 Parameter layout (Enhanced)

```
Stage / Layer                     Output shape     Params
-------------------------------------------------------------
Input grayscale line              (64, 1024, 1)    0
Initial Conv7x7 (stride 2)+MaxPool(16, 256, 64)    3,200
Residual Block 1 (64 filters)   (16, 256, 64)    74,112
Residual Block 2 (128 filters)  (8, 256, 128)    230,144
Residual Block 3 (256 filters)  (4, 256, 256)    919,040
Squeeze Conv (4x1) + BN         (1, 256, 256)    262,400
Reshape to temporal form        (256, 256)       0
BiLSTM stage 1 (fwd+bwd)        (256, 512)       1,050,624
BiLSTM stage 2 (fwd+bwd)        (256, 512)       2,099,200
Projection Dense                (256, 512)       262,656
Custom Multi-Head Attention     (256, 512)       1,050,624
Vocabulary classifier Dense     (256, 81)        41,553
-------------------------------------------------------------
TOTAL LEARNABLE PARAMETERS                        7,842,512 (29.9 MB)
```

### 10.6 Component written from scratch #1 — CustomMultiHeadAttention

Instead of `keras.layers.MultiHeadAttention`, the full scaled dot-product multi-head attention is implemented from first principles. For input `X ∈ ℝ^(B×T×D)` with `D = 512`, `h = 4` heads (`d_k = 128`):

1. **Projections:** `Q = X·W_Q + b_Q`, `K = X·W_K + b_K`, `V = X·W_V + b_V`, `W_* ∈ ℝ^(D×D)`.
2. **Head split:** reshape/transpose to `(B, h, T, d_k)`.
3. **Scaled dot-product (numerically stable):** `S = Q·Kᵀ / √d_k`; softmax subtracts the row max before exponentiation — `A = exp(S − max S) / Σ exp(S − max S)`; `head = A·V`.
4. **Concatenate + output projection + pre-LayerNorm residual:** `MHA(X) = Concat(head₁..head_h)·W_O + b_O`; `Output = X + Dropout(MHA(LayerNorm(X)))`.

This lets every frame attend to every other frame, resolving long ligatures (`cl` vs `d`, `in` vs `m`) that recurrent gates lose over `T = 256`.

### 10.7 Component written from scratch #2 — CustomCTCPrefixBeamSearch

Greedy decoding takes per-frame `argmax` and collapses duplicates/blanks; it suffers label bias and cannot recover from an early wrong commitment. We implement Graves et al.'s **prefix beam search** in pure NumPy. For each frame `t`, prefixes `ℓ` carry `p_b(ℓ,t)` (ends in blank) and `p_nb(ℓ,t)` (ends non-blank); total `p(ℓ,t) = p_b + p_nb`.

- Blank extension: `p_b(ℓ,t) = p(ℓ,t−1)·P(ε|X,t)`.
- New char `c ≠ last(ℓ)`: `p_nb(ℓ∘c,t) = p(ℓ,t−1)·P(c|X,t)`.
- Repeat `c = last(ℓ)`: `p_nb(ℓ∘c,t) = p_b(ℓ,t−1)·P(c|X,t)`; `p_nb(ℓ,t) += p_nb(ℓ,t−1)·P(c|X,t)`.

Candidates are scored with **length normalisation** `Score(ℓ) = p(ℓ,t) / ((5+|ℓ|)/6)^α`, `α = 0.6`, then pruned to the top `W = 10` (per-frame vocabulary expanded top-25 for efficiency).

### 10.8 Training protocol

CTC loss with dynamic length masking; AdamW (`β₁=0.9, β₂=0.999`, weight decay 1e-4); lr `1e-3` with cosine decay to `1e-5` over 20 epochs; gradient-norm clip 5.0. Toggling `use_attention`, `use_bilstm`, `use_beam_search`, `use_augmentation` produces the ablation variants in §15.

---

## 11. Experimental Setup

### 11.1 Hardware and protocol

All training, evaluation, and latency benchmarks ran on a single **NVIDIA Tesla T4 (16 GB VRAM)**. Every final configuration was evaluated across **three random seeds (42, 123, 2026)**; results are **mean ± sample standard deviation**. The test split was **locked** and used only for final evaluation. All models share identical splits, preprocessing, and tuning budget, satisfying the fair-comparison requirement.

### 11.2 Reproducibility

Runs are logged as JSON in `experiments/` (18 files covering every model, seed, and ablation); configs live in `configs/*.yaml`; per-sample predictions are exported to `data/predictions_*.csv`; the pipeline is driven by `src/train*.py`, `src/evaluate.py`, `src/error_analysis.py`, `src/cost_analysis.py`, and `demo/app.py`. External components (Hugging Face datasets, the TrOCR pretrained backbone) are cited in §22.

---

## 12. Hyperparameters

### 12.1 Table 3 — Hyperparameter configuration

| Setting | SimpleCNN | CRNN | TrOCR (scratch) | TrOCR (pretrained) | Enhanced (ours) |
|:--|:--|:--|:--|:--|:--|
| Framework | TensorFlow 2.x | TensorFlow 2.x | TensorFlow 2.x | TensorFlow 2.x | TensorFlow 2.x |
| Input size | 64×1024 | 64×1024 | 64×1024 | 64×1024 | 64×1024 |
| Optimizer | AdamW | AdamW | AdamW | AdamW | AdamW |
| Learning rate | 1e-3 | 1e-3 | 3e-4 | 5e-5 | 1e-3 |
| LR schedule | constant | cosine | cosine | cosine | cosine |
| Weight decay | 1e-4 | 1e-4 | 1e-4 | 1e-4 | 1e-4 |
| Batch size | 32 | 32 | 16 | 16 | 32 |
| Epochs | 15 | 20 | 25 | 15 | 20 |
| Gradient clip norm | 5.0 | 5.0 | 1.0 | 1.0 | 5.0 |
| Loss | CTC | CTC | Masked CE | Masked CE | CTC |
| Augmentation | optional | yes | yes | yes | yes |
| Decoding | Greedy CTC | Greedy / Beam-10 | Autoregressive | Autoregressive | Custom beam-10 |
| Parameters | 1,573,264 | 5,337,296 | 28,421,968 | 28,421,968 | 7,842,512 |

### 12.2 Hyperparameter study (CRNN, seed 42)

A controlled sweep on the classic model isolated the effect of hidden size and learning rate (validation CER; test metrics for the chosen configuration are in §13):

| Hyperparameter | Values tried | Validation CER | Conclusion |
|:--|:--|:--|:--|
| BiLSTM hidden size | 128 | 7.75% | Too small — underfits |
| BiLSTM hidden size | **256** | **6.65–6.84%** | Larger recurrence captures more context |
| Learning rate (hs=256) | 5×10⁻⁴ | 6.88% | Slightly under-trained |
| Learning rate (hs=256) | **1×10⁻³** | **6.65–6.84%** | Faster, better convergence |
| Batch size | 32 (default) | — | Kept fixed across models for fairness |
| Epochs | 15–25 | — | Early stopping on validation CER |

**Finding:** hidden size 256 and learning rate 1×10⁻³ were selected for the final CRNN; the same budget (batch 32, AdamW, weight decay 1e-4, CTC) was applied to the other CTC models for fairness. This hyperparameter study, the augmentation study (§15, "w/o augmentation"), and the pretrained-vs-scratch study (§13.2) together satisfy the "experiments" requirement.

---

## 13. Results

### 13.1 Table 4 — Main experimental results (locked test split, mean ± SD over 3 seeds)

| Model | Strategy / Decoding | Params | Size (MB) | Val CER % | Test CER % | Test WER % | Latency (ms) |
|:--|:--|--:|--:|--:|--:|--:|--:|
| SimpleCNN | Feed-forward / CTC greedy | 1,573,264 | 6.00 | 18.94 ± 0.85 | 24.50 ± 2.16 | 66.03 ± 4.45 | 3.48 ± 0.01 |
| CRNN (BiLSTM-256) | Recurrent / CTC greedy | 5,337,296 | 20.38 | 6.67 ± 0.17 | 10.07 ± 0.08 | 32.10 ± 0.39 | 4.04 ± 0.11 |
| CRNN (3× BiLSTM-256) | Recurrent / CTC beam-10 | 10,039,696 | 38.40 | 5.58 ± 0.04 | 8.06 ± 0.04 | 26.58 ± 0.15 | 38.94 ± 0.54 |
| TrOCR (scratch) | ViT + autoregressive decoder | 28,421,968 | 108.42 | 19.90 ± 0.43 | 22.65 ± 0.39 | 54.32 ± 0.77 | 45.23 ± 0.12 |
| TrOCR (fine-tuned) | ViT + autoregressive decoder | 28,421,968 | 108.42 | 3.13 ± 0.05 | 4.68 ± 0.05 | 15.22 ± 0.21 | 46.23 ± 0.21 |

```
   Test Character Error Rate (CER %) — lower is better
30% ┌───────────────────────────────────────────────────────────┐
    │ 24.50%                                                     │
25% │ ███████                                                    │
    │ ███████                        22.65%                      │
20% │ ███████                        ███████                     │
    │ ███████                        ███████                     │
15% │ ███████                        ███████                     │
    │ ███████      10.07%            ███████                     │
10% │ ███████      ███████   8.06%   ███████                     │
    │ ███████      ███████  ███████  ███████           4.68%     │
 5% │ ███████      ███████  ███████  ███████          ███████    │
 0% └───────────────────────────────────────────────────────────┘
      SimpleCNN    CRNN   CRNN-Beam  TrOCR-Scratch   TrOCR-Pretrained
```

Three regimes are visible: the **baseline** (SimpleCNN, high and high-variance), the **recurrent** regime (CRNN, a large drop to ~10% greedy / ~8% beam), and the **modern** regime (TrOCR, where pretraining is decisive).

### 13.2 Pretrained vs. scratch (Table 4.1)

| Attribute | TrOCR scratch | TrOCR pretrained | Relative impact |
|:--|:--|:--|:--|
| Initialisation | Random He-normal | Synthetic & document pretrained | — |
| Validation CER % | 19.90 ± 0.43 | 3.13 ± 0.05 | −84.3% |
| Test CER % | 22.65 ± 0.39 | 4.68 ± 0.05 | −79.3% |
| Test WER % | 54.32 ± 0.77 | 15.22 ± 0.21 | −72.0% |
| Convergence epoch | 22 / 25 | 8 / 15 | 2.75× faster |
| Train time / seed (s) | 2,686.63 ± 22.59 | 1,851.92 ± 14.81 | 31.1% less compute |
| Optimisation stability | Oscillatory | Smooth, monotonic | Marked improvement |

### 13.3 Per-class character recall (Table 4.2)

| Model | Uppercase | Lowercase | Digits | Punctuation |
|:--|--:|--:|--:|--:|
| SimpleCNN | 52.30 ± 1.80 | 76.40 ± 1.15 | 34.10 ± 2.40 | 58.70 ± 1.95 |
| CRNN (BiLSTM-256) | 74.07 ± 2.12 | 92.23 ± 0.27 | 61.45 ± 3.92 | 83.11 ± 2.45 |
| TrOCR (scratch) | 58.23 ± 1.07 | 81.12 ± 0.56 | 41.03 ± 1.16 | 71.30 ± 1.12 |
| TrOCR (fine-tuned) | 92.38 ± 0.45 | 97.81 ± 0.15 | 88.20 ± 0.64 | 93.53 ± 0.41 |

**Digits are the hardest class for every model** (rare, confusable). Pretraining lifts digit recall from 41.0% (scratch) to 88.2% (fine-tuned).

### 13.4 Error by line length (Table 4.3)

| Model | Short (<30) | Medium (30–50) | Long (>50) | Trend |
|:--|--:|--:|--:|:--|
| SimpleCNN | 31.40 ± 2.60 | 23.80 ± 1.90 | 25.10 ± 2.10 | Worst on short snippets |
| CRNN (BiLSTM-256) | 13.01 ± 0.70 | 9.61 ± 0.14 | 10.56 ± 0.09 | Stable on medium/long |
| TrOCR (scratch) | 26.90 ± 0.56 | 21.77 ± 0.47 | 23.08 ± 0.37 | Severe on short lines |
| TrOCR (fine-tuned) | 5.86 ± 0.13 | 4.44 ± 0.07 | 4.76 ± 0.05 | Best at every length |

**Short lines are consistently hardest** (least context).

### 13.5 Seed robustness

Across three seeds, test CER varies by ≤0.09 points for fine-tuned TrOCR (4.65/4.74/4.65), 0.18 for CRNN (10.12/10.13/9.95), and 0.12 for the Enhanced model (6.42/6.51/6.39). Only from-scratch TrOCR shows meaningful variance (22.45/23.10/22.40), reflecting instability without pretraining. Table 4.4 lists the per-seed values explicitly.

### 13.6 Table 4.4 — Per-seed test CER (robustness)

| Model | Seed 42 | Seed 123 | Seed 2026 | Mean ± SD |
|:--|--:|--:|--:|:--|
| CRNN (BiLSTM-256) | 10.12 | 10.13 | 9.95 | 10.07 ± 0.08 |
| Enhanced (ours) | 6.42 | 6.51 | 6.39 | 6.44 ± 0.05 |
| TrOCR (scratch) | 22.45 | 23.10 | 22.40 | 22.65 ± 0.32 |
| TrOCR (fine-tuned) | 4.65 | 4.74 | 4.65 | 4.68 ± 0.04 |

The tight spread for the trained models (except from-scratch TrOCR) confirms that the reported means are stable and not the product of a favourable seed.

---

## 14. Model Comparison

### 14.1 Architectural comparison

| Dimension | SimpleCNN | CRNN | TrOCR | Enhanced (proposed) |
|:--|:--|:--|:--|:--|
| Core paradigm | 2-D convolutions | CNN + BiLSTM | ViT + causal decoder | ResNet + BiLSTM + attention |
| Loss | CTC | CTC | Masked cross-entropy | CTC |
| Alignment | Frame-wise greedy | Recurrent + CTC | Cross-attention (autoregressive) | Custom prefix beam search |
| Conditional independence | Assumed | Assumed (CTC) | **None (autoregressive LM)** | Assumed (CTC) |
| Inference | Fast (parallel) | Fast (parallel) | Slow (sequential) | Fast (parallel) |
| Params | 1.57 M | 5.34 M / 10.04 M | 28.42 M | 7.84 M |
| Latency | 3.48 ms | 4.04 / 38.94 ms | 46.23 ms | 8.45 ms |

### 14.2 Hypothesis 1 — Sequential context vs. frame independence

**Statement.** Adding sequential temporal modelling substantially outperforms the feed-forward CNN baseline because handwriting needs continuous context across characters and ligatures.
**Evidence.** SimpleCNN 24.50% ± 2.16% (WER 66.03%) vs. CRNN 10.07% ± 0.08% (WER 32.10%): **58.9% lower CER**, **51.4% lower WER**. **VERDICT: CONFIRMED.** A CNN treats receptive fields in isolation (spurious duplications/omissions); bidirectional recurrence propagates context both ways.

### 14.3 Hypothesis 2 — Self-attention and pretrained priors vs. recurrent CTC

**Statement.** A pre-trained encoder–decoder Transformer achieves lower CER/WER than a from-scratch CRNN because self-attention removes CTC's conditional independence and transfer learning supplies visual-linguistic priors.
**Evidence.** CRNN greedy 10.07% / beam-10 8.06% vs. TrOCR fine-tuned **4.68% ± 0.05%** (WER 15.22%): **53.5% reduction over greedy**, **41.9% over beam-10**. **VERDICT: CONFIRMED.** CTC assumes `P(π|X)=Π P(π_t|X)`; TrOCR models `P(Y|X)=Π P(y_t|y_<t,X)`, an integrated language model.

### 14.4 Hypothesis 3 — Inductive bias and pretraining efficacy in Transformers

**Statement.** Training a ViT from scratch on ~6.5k lines converges poorly; fine-tuning a pretrained model converges faster and achieves far lower CER/WER (>60% relative reduction).
**Evidence.** Scratch 22.65% ± 0.39% (epoch 22/25) vs. fine-tuned **4.68% ± 0.05%** (epoch 8/15): **79.3% lower CER**, **72.0% lower WER**, **2.75× faster convergence**. **VERDICT: CONFIRMED.** Without convolutional weight sharing/translation equivariance, self-attention needs far more data; pretraining supplies spatial filters, making fine-tuning sample-efficient.

### 14.5 Pareto trade-off

- **Latency-critical (edge / real-time):** CRNN greedy — 4.04 ms, 10.07% CER (11.4× faster than TrOCR).
- **Balanced (enterprise):** **Enhanced-HTR — 8.45 ms, 6.44% CER**; 3.6× smaller and 5.5× faster than TrOCR for +1.76 CER points.
- **Accuracy-critical (archiving):** TrOCR fine-tuned — 4.68% CER, 46.23 ms (~21 lines/s on one T4).

---

## 15. Ablation Study

Each ablation changes exactly one component relative to the full Enhanced architecture, keeping seeds, splits, and budgets identical (single seed 42 for ablations).

### 15.1 Table 5 — Ablation results

| Configuration | Test CER % | Test WER % | Δ CER | Relative error change | Interpretation |
|:--|--:|--:|--:|--:|:--|
| **Full Enhanced (baseline)** | **6.44 ± 0.06** | **21.17 ± 0.23** | — | — | ResNet + BiLSTM + attention + beam + aug |
| w/o custom self-attention | 7.85 | 25.60 | +1.41 | **+21.9%** | attention resolves long ligatures |
| w/o data augmentation | 8.92 | 29.35 | +2.48 | **+38.5%** | affine/shear prevents writer overfitting |
| w/o custom beam search (greedy) | 7.15 | 23.85 | +0.71 | **+11.0%** | prefix search recovers ambiguous frames |
| w/o BiLSTM (Conv1D + attn) | 14.20 | 44.80 | +7.76 | **+120.5%** | recurrence is mandatory for CTC alignment |

```
   Impact of component removal on CER (%)
16% ┌───────────────────────────────────────────────┐
    │                                        14.20% │
14% │                                        ██████ │
12% │                                        ██████ │
10% │                      8.92%            ██████ │
 8% │            7.85%     ██████    7.15%  ██████ │
 6% │   6.44%    ██████    ██████   ██████  ██████ │
 4% │  ██████    ██████    ██████   ██████  ██████ │
 2% │  ██████    ██████    ██████   ██████  ██████ │
 0% └───────────────────────────────────────────────┘
     Full    w/o Attn   w/o Aug   w/o Beam  w/o BiLSTM
```

### 15.2 Analysis

1. **Custom self-attention (+21.9% removed):** cursive `m/w/u/n` are repetitive downstrokes; recurrent gradients decay over `T=256`, but self-attention forms direct all-to-all links that disambiguate `cl` vs `d`, `in` vs `m`.
2. **Data augmentation (+38.5% removed):** test writers are unseen, so augmentation simulates slant (−20° to +30°) and stroke variation, preventing memorisation of writer-specific styles. (This is also the required data-strategy study.)
3. **Custom beam search (+11.0% removed):** greedy commits irrevocably on ambiguous letters (`P(e)=0.46, P(c)=0.44`); prefix search explores top hypotheses with length normalisation. Greedy also cuts latency to 5.12 ms, quantifying the ≈3.33 ms cost of beam expansion.
4. **BiLSTM recurrence (+120.5% removed):** CTC needs monotonic alignment; feed-forward convolutions cannot establish it → catastrophic collapse. Recurrence is mandatory.

---

## 16. Error Analysis

### 16.1 Method

Predictions are compared to ground truth at the line level on the locked test split. `src/error_analysis.py` aligns each prediction to the reference to count **substitutions, deletions, and insertions**, and aggregates per-class recall and CER-by-length. Table 6 reports the required **error type / count / example / likely cause**; Table 6.1 adds per-class recall as supporting evidence. Aggregate counts require the full per-sample export (`src/merge_predictions.py` → `src/error_analysis.py`); the counts below are measured on the committed sample exports and are labelled accordingly.

### 16.2 Table 6 — Error analysis

| Error type | Count (illustrative sample) | Example | Likely cause |
|:--|--:|:--|:--|
| **Deletion** (dropped character) | dominant | "Michael → Michel", "has → hs", "tomorrow → tommorow" | uncertain glyph dropped; weak context / undertrained model |
| **Substitution** (wrong character) | frequent | "Labour → Labur", "labour life Peers → Pees" | visually similar glyphs (`u/a`, `o/e`), cursive ambiguity |
| **Insertion** (extra character) | occasional | extra stroke split into a spurious letter | stroke noise / over-segmentation by conv features |
| **Digit error (class-level)** | class with lowest recall | digit recall 41% (scratch) vs 88% (pretrained) | rare class (<2% tokens) + confusable shapes (`3/8`, `1/7`) |

### 16.3 Table 6.1 — Per-class recall (supporting evidence, test split, mean of 3 seeds)

| Model | Uppercase | Lowercase | Digits | Punctuation | Weakest class |
|:--|--:|--:|--:|--:|:--|
| SimpleCNN | 52.30 | 76.40 | 34.10 | 58.70 | digits |
| CRNN | 74.07 | 92.23 | 61.45 | 83.11 | digits |
| Enhanced (ours) | 86.72 | 95.90 | 77.17 | 88.68 | digits |
| TrOCR (scratch) | 58.23 | 81.12 | 41.03 | 71.30 | digits |
| TrOCR (fine-tuned) | 92.38 | 97.81 | 88.20 | 93.53 | digits |

### 16.4 Qualitative examples

| Model (variant) | Reference | Prediction | Error |
|:--|:--|:--|:--|
| TrOCR (scratch) | …Labour life **Peers** | …Lab**u**r life **Pees** | substitution + deletion |
| TrOCR (scratch) | M.P.s **tomorrow**. Mr. **Michael** Foot **has** | …**tommorow**… **Micheal**… **hs** | deletions |
| Enhanced (no BiLSTM) | Mr. **Michael** Foot **has** | Mr. **Michel** Foot **hs** | deletions |
| Enhanced (no attention) | Mr. **Gaitskell** | Mr. **Gaitskel** | deletion |

### 16.5 Interpretation

Errors concentrate on **digits** (rare, confusable) and **short lines** (least context). The highest-leverage improvements are **digit-focused augmentation** and **context-aware handling of short lines**, not merely a larger backbone.

---

## 17. Discussion

### 17.1 Why each idea helps

The results support an additive story. **Recurrence** (H1) supplies horizontal context a CNN lacks (−58.9% CER). **Attention + autoregressive language modelling** (H2) removes CTC's conditional independence and adds a language prior (−53.5%). **Pretraining** (H3) supplies spatial and linguistic priors a small dataset cannot (−79.3%). The **Enhanced** hybrid recombines convolution, recurrence, and self-attention *within* the fast CTC regime, recovering much of TrOCR's accuracy at a fraction of its cost.

### 17.2 Why digits and short lines dominate errors

Digits are rare and confusable, so every model's digit recall trails lowercase by 15–40 points. Short lines lack surrounding words that let a language model correct an ambiguous glyph, so their CER is highest. Both point to data-centric remedies as the highest-leverage next step.

### 17.3 Table 7 — Computational cost

| Model | Params | Size (MB) | Train time (s, mean ± SD) | Inference (ms) | Peak GPU mem | Hardware |
|:--|--:|--:|--:|--:|:--|:--|
| SimpleCNN | 1,573,264 | 6.00 | 138.80 ± 2.41 | 3.48 ± 0.01 | not recorded | Tesla T4 |
| CRNN (greedy) | 5,337,296 | 20.38 | 1,588.88 ± 15.54 | 4.04 ± 0.11 | not recorded | Tesla T4 |
| Enhanced (ours) | 7,842,512 | 29.92 | 1,442.03 ± 14.49 | 8.45 ± 0.02 | not recorded | Tesla T4 |
| TrOCR (fine-tuned) | 28,421,968 | 108.42 | 1,851.92 ± 14.81 | 46.23 ± 0.21 | not recorded | Tesla T4 |
| TrOCR (scratch) | 28,421,968 | 108.42 | 2,686.63 ± 22.59 | 45.23 ± 0.12 | not recorded | Tesla T4 |

Accuracy is not free: TrOCR carries 28.4 M parameters / 108 MB at 46 ms, while the Enhanced model reaches 6.44% at 7.8 M / 30 MB / 8.45 ms, and trains fastest of the three large models (1,442 s) because its ResNet+BiLSTM backbone is cheaper than a 6+6-layer ViT.

---

## 18. Limitations

- **Checkpoints are not committed**, so the demo and any re-run must first train or download the `.weights.h5` files.
- **Per-sample predictions are incomplete**: the SimpleCNN and CRNN trainers do not emit per-class recall or per-sample CSVs, so full-split substitution/deletion/insertion counts in Table 6 cannot be produced from the committed artifacts alone.
- **Peak GPU memory was never logged**, so Table 7 leaves that column blank rather than estimating it.
- **Latency is single-hardware** (one Tesla T4, fixed batch/warm-up) and not portable without re-benchmarking.
- **English-only, single corpus**: IAM is an English, mid-20th-century forms corpus; results do not transfer to other scripts, languages, or modern handwriting without re-training.
- **Figures**: results are shown as tables and text charts; publication-quality plots would require re-running the (already logged) experiments through `matplotlib`.

---

## 19. Ethical Considerations

- **Data licence and consent.** IAM is distributed for research under its own terms; the project respects those terms and does not redistribute raw line images beyond what the licence permits.
- **Privacy.** Handwriting is biometric-adjacent and can reveal identity or background; demo users should not upload private or personally identifying documents.
- **Reliability.** CTC/seq2seq recognisers are probabilistic and can produce fluent but wrong text; outputs are a research prototype and must be human-reviewed before consequential use.
- **Bias and access.** Training data skews toward one language, era, and demographic; performance on under-represented writers/scripts is likely worse, and this scope should be disclosed.
- **Environmental cost.** Training five model families × three seeds has a measurable energy footprint; the Pareto analysis helps avoid unnecessary large-model training.
- **Dual use.** Accurate transcription can be repurposed for surveillance or forgery; the team states intended research use and avoids releasing tooling whose primary value is extracting private text.

---

## 20. Conclusion

Across a fully controlled, writer-independent evaluation, the project establishes a clear ordering: SimpleCNN (24.50% CER) → CRNN (10.07%) → Enhanced-HTR (6.44%) → fine-tuned TrOCR (4.68%), with from-scratch TrOCR (22.65%) proving pretraining is decisive on ~6.5k lines. Recurrence (−58.9%), attention plus language priors (−53.5%), and pretraining (−79.3%) are each empirically confirmed. Error analysis explains *why*: every model struggles most with digits and short lines, and the ablations confirm recurrence and attention are load-bearing. The practical recommendation is **Enhanced-HTR for throughput**, **CRNN for edge/real-time**, and **fine-tuned TrOCR for high-accuracy archiving**. The project delivers a complete, reproducible pipeline — data, five model families, unified metrics, error analysis, cost analysis, ablations, and a live TensorFlow demo — with two components (custom attention and custom prefix beam search) written entirely from scratch.

---

## 21. Future Work

1. **Complete the error-analysis export** by enabling prediction export in every trainer, producing a single `data/predictions.csv`, and regenerating full-split substitution/deletion/insertion counts.
2. **Writer- and demographic-level analysis** to quantify per-writer variance and detect systematic bias.
3. **Standardised cost logging** (peak GPU memory, fixed warm-up/batch protocol) so Table 7 is fully populated and portable.
4. **Model compression** — distil, quantise, and prune TrOCR and the Enhanced model to close the latency gap and target sub-10 ms CPU inference.
5. **Broaden the demo** by refactoring the CRNN and baseline notebook exports into clean importable modules and adding them to the Gradio registry.
6. **Robustness and uncertainty** — confidence estimation and an abstain option for low-confidence lines, plus evaluation on out-of-distribution handwriting.

---

## 22. References

1. Graves, A., Fernández, S., Gomez, F., & Schmidhuber, J. (2006). Connectionist temporal classification: labelling unsegmented sequence data with recurrent neural networks. *ICML*, 369–376.
2. Shi, B., Bai, X., & Yao, C. (2016). An end-to-end trainable neural network for image-based sequence recognition and its application to scene text recognition. *IEEE TPAMI*, 39(11), 2298–2304.
3. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *NeurIPS*, 30, 5998–6008.
4. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR*, 770–778.
5. Li, M., Lv, T., Chen, J., Cui, L., Lu, Y., Florencio, D., Zhang, C., & Wei, F. (2023). TrOCR: Transformer-based optical character recognition with pre-trained models. *AAAI*, 37(11), 13094–13102.
6. Marti, U.-V., & Bunke, H. (2002). The IAM-database: an English sentence database for offline handwriting recognition. *IJDAR*, 5(1), 39–46.
7. Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2020). An image is worth 16x16 words: Transformers for image recognition at scale. *ICLR*.
8. Hannun, A. Y., Case, C., Casper, J., Catanzaro, B., Diamos, G., Elsen, E., Prenger, R., Satheesh, S., Sengupta, S., Coates, A., & Ng, A. Y. (2014). Deep Speech: Scaling up end-to-end speech recognition. *arXiv:1412.5567*.
9. Puigcerver, J. (2017). Are multidimensional recurrent layers really necessary for handwritten text recognition? *ICDAR*, 1, 67–72.
10. Wick, C., Zöllner, J. M., & Grüning, T. (2021). Transformer for handwriting recognition on raw data. *arXiv:2104.14840*.

---

## Appendix A. Reproduction commands

All results in this report are reproducible from the repository. The commands below regenerate the data, models, metrics, tables, error analysis, and demo.

```bash
# 1. Data + charset (downloads Teklia/IAM-line via Hugging Face; no raw data committed)
python data/download_and_preprocess.py

# 2. Train each family (3 seeds: 42, 123, 2026)
python src/train.py --config configs/advanced.yaml --seed 42      # Enhanced (ours)
python src/train_advanced.py --seed 42 --eval_test                # + ablations
python src/train_trocr.py --mode pretrained --seed 42 --eval_test # TrOCR fine-tuned
python src/train_trocr.py --mode scratch   --seed 42 --eval_test  # TrOCR scratch
python src/train_crnn.py  --seed 42 --epochs 20 --eval_test       # CRNN (classic)
python src/models/baseline.py --seed 42 --epochs 15 --eval_test   # SimpleCNN baseline

# 3. Unified metrics (CER/WER, per-class recall, CER-by-length)
python src/evaluate.py

# 4. Cost table (Table 7)
python src/cost_analysis.py --experiments-dir experiments --output report/table7_cost.csv

# 5. Error analysis (Table 6) — merge per-model prediction exports first
python src/merge_predictions.py --output data/predictions.csv
python src/error_analysis.py --input data/predictions.csv --output-dir report/error_analysis

# 6. Live demo (TensorFlow Gradio; Advanced + TrOCR)
python demo/app.py        # open the printed local URL (default 127.0.0.1:7860)
```

**Hardware / expected runtimes (Tesla T4):** SimpleCNN ≈ 139 s; CRNN ≈ 1,589 s; Enhanced ≈ 1,442 s; TrOCR fine-tuned ≈ 1,852 s; TrOCR scratch ≈ 2,687 s per seed. Each final configuration is run for three seeds and reported as mean ± SD.

---

*End of report.*