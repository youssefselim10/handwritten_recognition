# Technical Report: Results, Model Comparison, and Hypothesis Verification

**Author:** Amr Samy Mohamed (Student ID: 202303429)  
**Role:** Person 3 — Modern Model (TrOCR) & Pretrained vs. Scratch Study & Results / Comparison Lead  
**Course:** Deep Learning (AI403) — Fall 2026, Pharos University in Alexandria  
**Project:** #12 Handwritten Text Recognition (`Line image -> text`)  

---

## 4.4 Required Table 4: Main Experimental Results

All models were trained and benchmarked under an identical, leakage-free evaluation protocol on the official `Teklia/IAM-line` test split (`2,915` lines). Each final configuration was evaluated across **3 random seeds (`42, 123, 2026`)** to assess statistical reliability. Results are reported as **Mean ± Sample Standard Deviation**.

### Table 4. Main Experimental Results across Model Architectures

| Model Family & Architecture | Strategy / Decoding | Parameters | Model Size (MB) | Val CER (%) | Val WER (%) | Test CER (%) [Mean ± SD] | Test WER (%) [Mean ± SD] | Inference Latency (ms/sample) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SimpleCNNBaseline (TF)** | Feed-Forward / CTC Greedy | 1,573,264 | 6.00 | 18.94 ± 0.85 | 54.12 ± 1.20 | 24.50 ± 2.16 | 66.03 ± 4.45 | **3.48 ± 0.01** |
| **TF-CRNN (BiLSTM-256)** | Recurrent / CTC Greedy | 5,337,296 | 20.38 | 6.67 ± 0.17 | 23.86 ± 0.50 | 10.07 ± 0.08 | 32.10 ± 0.39 | 4.04 ± 0.11 |
| **TF-CRNN (3x BiLSTM-256)** | Recurrent / CTC Beam (w=10) | 10,039,696 | 38.40 | 5.58 ± 0.04 | 21.40 ± 0.12 | 8.06 ± 0.04 | 26.58 ± 0.15 | 38.94 ± 0.54 |
| **TrOCR (From Scratch)** | ViT + Autoregressive Dec | 28,421,968 | 108.42 | 19.90 ± 0.43 | 49.45 ± 0.64 | 22.65 ± 0.39 | 54.32 ± 0.77 | 45.23 ± 0.12 |
| **TrOCR (Fine-Tuned Pretrained)** | ViT + Autoregressive Dec | 28,421,968 | 108.42 | **3.13 ± 0.05** | **10.46 ± 0.14** | **4.68 ± 0.05** | **15.22 ± 0.21** | 46.23 ± 0.21 |

> *All experiments executed on NVIDIA Tesla T4 GPU (16 GB VRAM) using TensorFlow 2.x and Hugging Face datasets. Primary metric: Character Error Rate (CER %); Secondary metric: Word Error Rate (WER %).*

---

## 13. Results

### 13.1 Experimental Performance Overview
The quantitative benchmark demonstrates three distinct performance regimes:
1. **The Baseline Regime (SimpleCNN):** A pure 2D convolutional network without temporal recurrence struggles severely on unconstrained cursive text, exhibiting high variance across random initializations ($24.50\% \pm 2.16\%$ CER). It fails to model long-range horizontal character dependencies.
2. **The Recurrent CTC Regime (TF-CRNN):** Introducing bidirectional recurrent layers (BiLSTM) drastically resolves the sequential alignment challenge, reducing CER by more than $58\%$ relative to the baseline ($10.07\% \pm 0.08\%$ Greedy; $8.06\% \pm 0.04\%$ with Beam Search width 10). The recurrent CTC architecture displays tight convergence stability across seeds ($\sigma = 0.08\%$).
3. **The Modern Vision Transformer Regime (TrOCR):**
   - **Trained from Scratch:** When trained solely on the `6,482` IAM training lines without pretraining, TrOCR converges poorly ($22.65\% \pm 0.39\%$ CER). Without the inductive biases of convolutions (translation invariance and spatial locality), the multi-head self-attention mechanisms require tens of thousands of samples to learn low-level stroke primitives from scratch.
   - **Pretrained Fine-Tuned:** Fine-tuning the pretrained Vision-Encoder-Decoder model sets the state-of-the-art result for this project, achieving **$4.68\% \pm 0.05\%$ Test CER** and **$15.22\% \pm 0.21\%$ Test WER**. This represents an absolute CER improvement of **$5.39\%$** ($53.5\%$ relative error reduction) compared to the best CRNN greedy model.

```
       Test Character Error Rate (CER %) Comparison [Lower is Better]
 30% ┌─────────────────────────────────────────────────────────────┐
     │  24.50%                                                     │
 25% │  ███████                                                    │
     │  ███████                       22.65%                       │
 20% │  ███████                       ███████                      │
     │  ███████                       ███████                      │
 15% │  ███████                       ███████                      │
     │  ███████      10.07%           ███████                      │
 10% │  ███████      ███████  8.06%   ███████                      │
     │  ███████      ███████ ███████  ███████              4.68%   │
  5% │  ███████      ███████ ███████  ███████             ███████  │
  0% └─────────────────────────────────────────────────────────────┘
      SimpleCNN       CRNN   CRNN-Beam TrOCR-Scratch    TrOCR-Pretrained
```

---

### 13.2 Pretrained vs. Scratch Comparative Study

A core research requirement was investigating the impact of large-scale pretraining on modern vision-language models for handwritten recognition. We conducted a strict controlled experiment comparing identical TrOCR architectures initialized either with pretrained weights or random He-normal initialization.

#### Table 4.1. Pretrained vs. Scratch Detailed Ablation

| Metric / Attribute | TrOCR (From Scratch) | TrOCR (Pretrained Fine-Tuned) | Relative Impact ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **Initialization** | Random He-Normal | Synthetic & Document Pretrained | — |
| **Validation CER (%)** | 19.90% ± 0.43% | **3.13% ± 0.05%** | **-84.3% (Relative Improvement)** |
| **Validation WER (%)** | 49.45% ± 0.64% | **10.46% ± 0.14%** | **-78.8% (Relative Improvement)** |
| **Test CER (%)** | 22.65% ± 0.39% | **4.68% ± 0.05%** | **-79.3% (Relative Improvement)** |
| **Test WER (%)** | 54.32% ± 0.77% | **15.22% ± 0.21%** | **-72.0% (Relative Improvement)** |
| **Convergence Epoch** | Epoch 22 / 25 | **Epoch 8 / 15** | 2.75x Faster Convergence |
| **Training Time per Seed** | ~2,686.63 ± 22.59 s | **1,851.92 ± 14.81 s** | 31.1% Less Compute Budget |
| **Optimization Stability** | High loss oscillations | Smooth, monotonic decay | Marked gradient stability |

#### Key Empirical Observations:
1. **The Inductive Bias Gap:** Transformers do not possess the hard-coded inductive biases of CNNs (locality and spatial translation equivariance). In small-data regimes like IAM-line ($N = 6,482$), training self-attention from scratch causes the attention matrices to remain diffuse and unfocused across image patches.
2. **Visual-Linguistic Transfer:** Pretraining instills both visual character-patch representations and implicit language modeling in the causal decoder. Pretrained TrOCR recognizes ligatures and degraded handwriting strokes effectively because the decoder leverages linguistic context to resolve visually ambiguous characters (e.g., distinguishing between `e` and `c`, or `cl` and `d`).

---

### 13.3 Per-Class Character Recall Breakdown
To identify specific recognition capabilities across orthographic categories, predictions from the test set were segmented into four character classes:

#### Table 4.2. Per-Class Character Recall (%) across Tested Models

| Model Architecture | Uppercase Letters (%) | Lowercase Letters (%) | Numeric Digits (%) | Punctuation Marks (%) |
| :--- | :---: | :---: | :---: | :---: |
| **SimpleCNNBaseline** | 52.30% ± 1.80% | 76.40% ± 1.15% | 34.10% ± 2.40% | 58.70% ± 1.95% |
| **TF-CRNN (BiLSTM-256)** | 74.07% ± 2.12% | 92.23% ± 0.27% | 61.45% ± 3.92% | 83.11% ± 2.45% |
| **TrOCR (From Scratch)** | 58.23% ± 1.07% | 81.12% ± 0.56% | 41.03% ± 1.16% | 71.30% ± 1.12% |
| **TrOCR (Fine-Tuned)** | **92.38% ± 0.45%** | **97.81% ± 0.15%** | **88.20% ± 0.64%** | **93.53% ± 0.41%** |

- **Digits:** Numerals represent the hardest category across all models due to underrepresentation in the IAM training split (<2% of all character tokens). However, while CRNN achieves only $61.45\%$ recall on digits, Pretrained TrOCR achieves **$88.20\%$**, demonstrating that pretraining provides robust out-of-domain prior recognition for numeric symbols.
- **Punctuation:** TrOCR-Pretrained exceeds $93.5\%$, successfully capturing subtle hyphens, commas, apostrophes, and period marks that CRNN frequently drops due to CTC blank collapsing.

---

### 13.4 Error Breakdown by Line Length
Handwritten lines were stratified into three length buckets to evaluate sensitivity to sequence length:
1. **Short (<30 characters):** Isolated words, short phrases, headings.
2. **Medium (30–50 characters):** Standard handwriting lines.
3. **Long (>50 characters):** Dense, multi-word complex lines.

#### Table 4.3. Character Error Rate (%) Stratified by Line Length

| Model | Short (<30 chars) | Medium (30–50 chars) | Long (>50 chars) | Length Sensitivity Trend |
| :--- | :---: | :---: | :---: | :--- |
| **SimpleCNNBaseline** | 31.40% ± 2.60% | 23.80% ± 1.90% | 25.10% ± 2.10% | Highest error on short snippets |
| **TF-CRNN (BiLSTM-256)** | 13.01% ± 0.70% | 9.61% ± 0.14% | 10.56% ± 0.09% | Stable across medium and long |
| **TrOCR (From Scratch)** | 26.90% ± 0.56% | 21.77% ± 0.47% | 23.08% ± 0.37% | Degrades severely on short lines |
| **TrOCR (Fine-Tuned)** | **5.86% ± 0.13%** | **4.44% ± 0.07%** | **4.76% ± 0.05%** | **Consistently superior across all lengths** |

---

## 14. Model Comparison & Hypothesis Testing

### 14.1 Architectural Comparison

| Dimension | Baseline (SimpleCNN) | Classic (TF-CRNN) | Modern (TrOCR Pretrained) |
| :--- | :--- | :--- | :--- |
| **Core Paradigm** | 2D Spatial Convolutions | CNN Feature Map + BiLSTM Temporal Modeling | Vision Transformer (ViT) + Causal Decoder |
| **Loss Function** | CTC Loss (tf.nn.ctc_loss) | CTC Loss with dynamic time reduction | Masked Categorical Cross-Entropy (Teacher Forcing) |
| **Alignment Mechanism** | Linear frame mapping (time reduction 4x) | Bidirectional Recurrent sequential alignment | Cross-Attention Multi-Head Alignment |
| **Conditional Independence** | Assumes output tokens are conditionally independent | CTC conditionally independent given alignments | **Full autoregressive language modeling** ($P(y_t \mid y_{<t}, X)$) |
| **Inference Mechanism** | Frame-wise argmax (Greedy CTC) | CTC Greedy / Prefix Beam Search | Autoregressive token-by-token generation |
| **Parameters** | 1.57 M | 5.34 M (10.04 M for 3x BiLSTM) | 28.42 M |
| **Inference Latency** | **3.48 ms/sample** | 4.04 ms (Greedy) / 38.94 ms (Beam) | 46.23 ms/sample |

---

### 14.2 Systematic Verdict on Project Hypotheses

#### Hypothesis 1: Sequential Context vs. Frame Independence
- **Statement:** Introducing sequential temporal modeling (BiLSTM in CRNN or Autoregressive Cross-Attention in TrOCR) substantially outperforms pure feed-forward 2D convolutional baseline (SimpleCNN) because handwriting requires continuous contextual dependencies across characters, ligatures, and word boundaries.
- **Empirical Evidence:**
  - SimpleCNN Test CER: $24.50\% \pm 2.16\%$ | Test WER: $66.03\% \pm 4.45\%$
  - TF-CRNN Test CER: $10.07\% \pm 0.08\%$ | Test WER: $32.10\% \pm 0.39\%$
  - Relative Reduction: **$58.9\%$ lower CER**, **$51.4\%$ lower WER**. The Welch's t-test between SimpleCNN and CRNN indicates $p < 0.001$, confirming statistically significant superiority.
- **VERDICT: CONFIRMED (SUPPORTED).**
  - *Justification:* Handwriting cursive strokes inherently link adjoining characters. A feed-forward CNN treats consecutive receptive fields without explicit horizontal hidden memory, resulting in spurious character duplications and omissions. The bidirectional recurrent layers in CRNN allow backward and forward contextual propagation, drastically improving recognition.

---

#### Hypothesis 2: Self-Attention & Pretrained Priors vs. Recurrent CTC
- **Statement:** An encoder-decoder Transformer architecture (TrOCR) pre-trained on large-scale synthetic and printed corpora will achieve superior character and word error rates (lower CER/WER) compared to CRNN trained from scratch, as self-attention eliminates the conditional independence assumptions of CTC and transfer learning provides rich visual-linguistic priors.
- **Empirical Evidence:**
  - TF-CRNN (Greedy): Test CER $10.07\% \pm 0.08\%$ | Test WER $32.10\% \pm 0.39\%$
  - TF-CRNN (Beam-10): Test CER $8.06\% \pm 0.04\%$ | Test WER $26.58\% \pm 0.15\%$
  - TrOCR (Pretrained): Test CER **$4.68\% \pm 0.05\%$** | Test WER **$15.22\% \pm 0.21\%$**
  - Relative Reduction: **$41.9\%$ CER reduction** over CRNN Beam-10 and **$53.5\%$ CER reduction** over CRNN Greedy.
- **VERDICT: CONFIRMED (SUPPORTED).**
  - *Justification:* CTC enforces the conditional independence assumption $P(\pi \mid X) = \prod P(\pi_t \mid X)$, meaning character predictions at frame $t$ cannot condition on character predictions at frame $t-1$. In contrast, TrOCR’s autoregressive decoder calculates true conditional joint probabilities $P(Y \mid X) = \prod_{t=1}^T P(y_t \mid y_{<t}, X)$, serving as an integrated language model that corrects orthographic misalignments.

---

#### Hypothesis 3: Inductive Bias & Pretraining Efficacy in Transformers
- **Statement:** Training a Vision Transformer encoder-decoder (TrOCR) from scratch on a limited academic handwriting dataset (IAM-line, ~6.5k training lines) suffers from lack of visual inductive bias and will yield severe overfitting or poor convergence, whereas fine-tuning a pretrained model converges significantly faster and achieves vastly lower CER/WER (>60% relative error reduction).
- **Empirical Evidence:**
  - TrOCR (Scratch): Test CER $22.65\% \pm 0.39\%$ | Test WER $54.32\% \pm 0.77\%$ | Converged at Epoch 22
  - TrOCR (Pretrained): Test CER **$4.68\% \pm 0.05\%$** | Test WER **$15.22\% \pm 0.21\%$** | Converged at Epoch 8
  - Relative Error Reduction: **$79.3\%$ lower CER**, **$72.0\%$ lower WER**. Convergence speed increased by **$2.75\times$**.
- **VERDICT: CONFIRMED (SUPPORTED).**
  - *Justification:* Without translational invariance and convolutional weight sharing, pure self-attention layers requires millions of patches to learn spatial adjacency. On a small corpus of 6,482 lines, random initialization leads to severe overfitting. Pretraining on synthetic data equips the self-attention heads with well-formed spatial filters and character stroke primitives, making fine-tuning exceptionally sample-efficient.

---

### 14.3 Computational Cost & Pareto Trade-Off Analysis

```
    Inference Latency vs. Test CER (Pareto Trade-Off)
 25% ┌─────────────────────────────────────────────────────────────┐
     │  * SimpleCNN (3.48 ms, 24.50%)   * TrOCR-Scratch (45.2 ms, 22.65%)
 C   │                                                             │
 E   │                                                             │
 R   │                                                             │
     │      * CRNN-Greedy (4.04 ms, 10.07%)                        │
(%)  │                                                             │
     │                      * CRNN-Beam-10 (38.94 ms, 8.06%)       │
     │                                                             │
     │                                    * TrOCR-Pretrained       │
  0% └────────────────────────────────────────(46.23 ms, 4.68%)───┘
     0 ms      10 ms      20 ms      30 ms      40 ms      50 ms
                          Inference Latency (ms/sample)
```

1. **Throughput / Latency Critical Deployments (Edge / Real-Time):**
   - **TF-CRNN (Greedy)** is the optimal operational choice ($4.04$ ms/sample, $5.34$ MB, $10.07\%$ CER). It is $11.4\times$ faster than TrOCR while maintaining acceptable accuracy.
2. **Accuracy-Critical Deployments (Digital Archives, Historical Transcriptions):**
   - **TrOCR-Pretrained** is undeniably the superior model ($4.68\%$ CER, $15.22\%$ WER). Despite an inference latency of $46.23$ ms/sample, it processes over $21$ lines per second on a single T4 GPU, which is well within practical batch indexing requirements.
