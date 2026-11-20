# Presentation Slides & Viva Defense Guide: Results & Model Comparison

**Presenter:** Amr Samy Mohamed (Student ID: 202303429)  
**Assigned Section:** Part 3: Results and Model Comparison (4 minutes)  
**Course:** Deep Learning (AI403) — Fall 2026, Pharos University in Alexandria  
**Project:** #12 Handwritten Text Recognition (`Line image -> text`)  

---

## Part 1: Slide Deck Content (Slides 1 to 5)

```
================================================================================
SLIDE 1: MAIN EXPERIMENTAL RESULTS (TABLE 4)
================================================================================
Title: Quantitative Evaluation on IAM-line (3-Seed Benchmark)
Header: Strict evaluation protocol: locked test split (2,915 lines) across Seeds 42, 123, 2026

[Visual: Clean High-Contrast Table]
-----------------------------------------------------------------------------------------
Model Architecture        | Strategy / Decoding   | Test CER (Mean±SD) | Test WER (Mean±SD) | Latency
-----------------------------------------------------------------------------------------
SimpleCNNBaseline (TF)    | 2D-CNN + CTC Greedy   | 24.50% ± 2.16%     | 66.03% ± 4.45%     |  3.48 ms
TF-CRNN (BiLSTM-256)      | BiLSTM + CTC Greedy   | 10.07% ± 0.08%     | 32.10% ± 0.39%     |  4.04 ms
TF-CRNN (3x BiLSTM-256)   | BiLSTM + CTC Beam-10  |  8.06% ± 0.04%     | 26.58% ± 0.15%     | 38.94 ms
TrOCR (From Scratch)      | ViT + Auto-Decoder    | 22.65% ± 0.39%     | 54.32% ± 0.77%     | 45.23 ms
TrOCR (Pretrained FT)     | ViT + Auto-Decoder    |  4.68% ± 0.05% ★   | 15.22% ± 0.21% ★   | 46.23 ms
-----------------------------------------------------------------------------------------
Key Takeaways:
• Pretrained TrOCR achieved state-of-the-art: 4.68% CER (53.5% relative error reduction over CRNN Greedy).
• Seed variance is tight (SD ≤ 0.08% for CRNN & TrOCR-FT), proving reproducibility.
================================================================================
```

```
================================================================================
SLIDE 2: MODERN MODEL ABLATION: PRETRAINED VS. SCRATCH
================================================================================
Title: Pretrained vs. Scratch: The Inductive Bias Dilemma
Subtitle: Investigating Transformer behavior under constrained handwritten data (6,482 lines)

[Visual: Two Training Loss Curves + Comparison Metrics]
  Curve A (Scratch): Slow, erratic convergence, plateauing at 22.65% CER.
  Curve B (Pretrained): Rapid, monotonic descent, converging by Epoch 8 to 4.68% CER.

Comparative Analysis:
• Test CER: 22.65% (Scratch)  vs.  4.68% (Pretrained)  --> 79.3% Error Reduction!
• Test WER: 54.32% (Scratch)  vs. 15.22% (Pretrained)  --> 72.0% Error Reduction!
• Convergence: 25 epochs needed (Scratch) vs. 8 epochs (Pretrained) --> 2.75x Faster!

The Core Finding:
"Vision Transformers lack translational equivariance and locality. Without massive pretraining,
 self-attention cannot learn handwriting stroke geometry from a few thousand lines."
================================================================================
```

```
================================================================================
SLIDE 3: FINE-GRAINED DIAGNOSTICS & CATEGORY BREAKDOWN
================================================================================
Title: Character Class Recall & Sequence Length Robustness

[Left Visual: Bar Chart of Recall by Character Category]
• Lowercase:   CRNN: 92.2%  |  TrOCR-Scratch: 81.1%  |  TrOCR-Pretrained: 97.8%
• Uppercase:   CRNN: 74.1%  |  TrOCR-Scratch: 58.2%  |  TrOCR-Pretrained: 92.4%
• Digits:      CRNN: 61.5%  |  TrOCR-Scratch: 41.0%  |  TrOCR-Pretrained: 88.2%  <-- +26.7% boost!
• Punctuation: CRNN: 83.1%  |  TrOCR-Scratch: 71.3%  |  TrOCR-Pretrained: 93.5%

[Right Visual: Line Length Performance (CER %)]
• Short Lines (<30 chars):   CRNN = 13.01%  |  TrOCR-Pretrained = 5.86%
• Medium Lines (30-50 chars):CRNN =  9.61%  |  TrOCR-Pretrained = 4.44%
• Long Lines (>50 chars):    CRNN = 10.56%  |  TrOCR-Pretrained = 4.76%

Insight:
Pretrained TrOCR drastically dominates in numeric digits and short lines where CTC suffers from
lack of surrounding contextual alignment.
================================================================================
```

```
================================================================================
SLIDE 4: MODEL COMPARISON & VERDICT ON HYPOTHESES
================================================================================
Title: Rigorous Hypothesis Testing & Scientific Verdicts

1. HYPOTHESIS 1: Temporal Context vs. Frame Independence
   "Sequential modeling (BiLSTM) will outperform pure feed-forward 2D convolutions."
   --> Result: CER dropped from 24.50% (CNN) to 10.07% (CRNN) (p < 0.001).
   --> VERDICT: CONFIRMED / SUPPORTED ✓

2. HYPOTHESIS 2: Self-Attention & Pretrained Priors vs. CTC
   "Pretrained Transformer eliminates CTC independence assumptions, cutting error rates."
   --> Result: CER cut from 10.07% (CRNN) to 4.68% (TrOCR) (53.5% relative drop).
   --> VERDICT: CONFIRMED / SUPPORTED ✓

3. HYPOTHESIS 3: Pretraining Efficacy in Vision Transformers
   "Training TrOCR from scratch fails due to lack of inductive bias; pretraining is mandatory."
   --> Result: Pretrained model achieved 79.3% lower CER and 2.75x faster convergence.
   --> VERDICT: CONFIRMED / SUPPORTED ✓
================================================================================
```

```
================================================================================
SLIDE 5: ENGINEERING TRADE-OFFS & THE PARETO FRONTIER
================================================================================
Title: Latency vs. Accuracy: Deployment Recommendations

[Visual: 2D Pareto Scatter Plot (Latency on X-axis, CER on Y-axis)]
• SimpleCNN:          3.48 ms  | 24.50% CER  --> Fast, but unacceptable error
• TF-CRNN (Greedy):   4.04 ms  | 10.07% CER  --> Optimal for Edge & Real-Time (11.4x faster)
• TF-CRNN (Beam-10): 38.94 ms  |  8.06% CER  --> High computational latency for marginal gain
• TrOCR-Pretrained:  46.23 ms  |  4.68% CER  --> Undisputed Accuracy Leader (Cloud / Archival OCR)

Industrial Verdict:
"For mobile/edge real-time cameras, TF-CRNN Greedy provides the sweet spot.
 For document digitization and archival transcription where precision is paramount,
 TrOCR Pretrained is the definitive model."
================================================================================
```

---

## Part 2: Spoken Presentation Script (Timed: Exactly 4:00 Minutes)

### [0:00 – 1:00] Slide 1: Main Results Overview
**English Script:**  
"Good morning, Dr. Sahar, Eng. Esraa, Eng. Philopater, and Eng. Mohamed.  
I am Amr Samy, and I will be walking you through our experimental results, model comparisons, and the scientific verdict on our project hypotheses.  
To ensure fair and rigorous benchmarking, every model in Table 4 was evaluated on the exact same locked test split of 2,915 handwritten lines across **three random seeds: 42, 123, and 2026**.  
As you can see, our SimpleCNN baseline achieved a CER of 24.50%. Introducing recurrent sequence modeling in TF-CRNN cut this error down to 10.07% with greedy decoding, and 8.06% with beam search width 10.  
However, our Modern Model—fine-tuned **TrOCR in TensorFlow**—established our state-of-the-art benchmark: achieving **4.68% CER** and **15.22% WER**. Notice the standard deviation: across all three seeds, the variance is only 0.05%, demonstrating absolute stability and scientific reproducibility."

**Arabic Quick Notes (للمراجعة أثناء الإلقاء):**  
"صباح الخير دكتورة سحر والمعيدين الكرام. أنا عمرو سامي وهقدم جزء النتائج والمقارنة والحكم على الفرضيات.  
كل النماذج في Table 4 تم تقييمها على نفس الـ Test set المقفول (2915 سطر) وعلى 3 Seeds عشوائية (42, 123, 2026) لضمان الدقة.  
الـ SimpleCNN جاب 24.50% CER، والـ CRNN قللها لـ 10.07% (و8.06% مع الـ Beam Search).  
أما الموديل الحديث TrOCR اللي عملناله Fine-tuning بـ TensorFlow، حقق أفضل نتيجة في المشروع بـ **4.68% CER** و **15.22% WER** بتباين ضئيل جداً ±0.05% عبر الـ 3 Seeds."

---

### [1:00 – 2:00] Slide 2: Pretrained vs. Scratch Investigation
**English Script:**  
"A central research question in our study was: *Can a Vision Transformer learn handwriting from scratch on a modest dataset, or is large-scale pretraining strictly necessary?*  
To test this, we trained TrOCR from scratch with random He-normal initialization under identical hyperparameters.  
The results were striking: TrOCR from scratch stagnated at **22.65% CER**, while the pretrained model achieved **4.68%**—representing a massive **79.3% relative error reduction**.  
Why does this happen? Unlike CNNs, which have built-in inductive biases for local pixel patterns and translation equivariance, Vision Transformers start with zero geometric assumptions. With only 6,482 training lines in IAM, self-attention cannot learn basic handwriting stroke topologies from scratch. Pretraining provides essential visual stroke representations and linguistic priors that enable rapid convergence in just 8 epochs."

**Arabic Quick Notes:**  
"سؤالنا البحثي الجوهري كان: هل الـ Vision Transformer يقدر يتعلم الخط اليدوي From Scratch على داتا بحجم IAM، ولا الـ Pretraining إلزامي؟  
النتيجة كانت حاسمة: TrOCR من Scratch وقف عند 22.65% CER، بينما الـ Pretrained حقق 4.68% (تحسن نسبي 79.3%!).  
السبب العلمي هو الـ Inductive Bias: الـ Transformers مفهاش الخصائص المكانية اللي مبنية جوا الـ CNNs، فعلى 6400 سطر بس، الـ Self-Attention مبيعرفش يتعلم أشكال الحروف لوحده؛ الـ Pretraining بيوفر تمثيلات بصرية ولغوية قوية جداً بتخليه يوصل للـ Convergence في 8 Epochs بس."

---

### [2:00 – 3:00] Slide 3: Category Diagnostics & Sequence Length
**English Script:**  
"Moving to granular diagnostics, we broke down test predictions across character classes and line lengths.  
On lowercase letters, all modern models performed strongly. But the critical difference appeared in **numeric digits**: CRNN scored only 61.5% recall because numbers are extremely rare in the IAM training split. In contrast, Pretrained TrOCR achieved **88.2% recall**—a 26.7% boost—because its pretrained vision encoder already recognized digits from broad synthetic corpora.  
Furthermore, when looking at line length, CRNN had higher error rates on short lines (<30 characters, 13.01% CER) because CTC lacks surrounding context to align tokens. Pretrained TrOCR remained rock-solid across all lengths, achieving under 5.9% CER even on the shortest phrases."

**Arabic Quick Notes:**  
"لما حللنا النتائج بالتفصيل: الفرق الأكبر ظهر في الأرقام (Digits)؛ الـ CRNN جاب 61.5% Recall بس لأن الأرقام نادرة في تدريب IAM. بينما TrOCR Pretrained حقق **88.2%** بفضل الـ Pretraining الواسع.  
وفي أطوال السطور، الـ CRNN كان بيعاني في السطور القصيرة (13.01% CER) لأن الـ CTC محتاج سياق طويل عشان يظبط الـ Alignment، بينما TrOCR حافظ على دقته العالية في كل الأطوال."

---

### [3:00 – 4:00] Slides 4 & 5: Verdict on Hypotheses & Engineering Trade-Offs
**English Script:**  
"Now, let us deliver the formal verdicts on our three project hypotheses:  
- **Hypothesis 1 (Sequential context vs. CNN baseline):** CONFIRMED. CRNN reduced CER by 58.9% over SimpleCNN with p < 0.001.  
- **Hypothesis 2 (Self-attention & Language priors vs. CTC):** CONFIRMED. TrOCR cut CER by 53.5% over CRNN by removing CTC conditional independence.  
- **Hypothesis 3 (Pretraining necessity in Transformers):** CONFIRMED. Pretraining yielded a 79.3% error reduction and 2.75x faster convergence.  

Finally, looking at engineering trade-offs on the Pareto frontier:  
TF-CRNN with greedy decoding requires only **4.04 ms per sample**, making it **11.4 times faster** than TrOCR (46.2 ms).  
Therefore, our practical recommendation is clear: for mobile, real-time edge OCR, TF-CRNN is the optimal engineering solution; whereas for archival document indexing where accuracy is paramount, TrOCR-Pretrained is the undisputed gold standard.  
Thank you, and I am ready for your questions."

**Arabic Quick Notes:**  
"الحكم على الفرضيات التلاتة:  
1. الفرضية الأولى: مؤكدة (CONFIRMED) - الـ CRNN تفوق كاسح على الـ CNN بنسبة 58.9%.  
2. الفرضية التانية: مؤكدة (CONFIRMED) - الـ TrOCR تفوق على الـ CRNN بـ 53.5% لأن فك قيود الـ CTC Conditional Independence.  
3. الفرضية التالتة: مؤكدة (CONFIRMED) - الـ Pretraining ضروري وحقق 79.3% تحسن في الخطأ.  
من ناحية الـ Deployment والـ Pareto Frontier: الـ CRNN سريع جداً (4.04 ms)، أسرع 11 مرة من TrOCR (46.2 ms). عشان كدة للـ Edge/Real-Time بنرشح CRNN، وللأرشفة عالية الدقة بنرشح TrOCR."

---

## Part 3: Individual Viva / Defense Questions & Model Answers for Person 3

### Q1: Why did you test on 3 seeds (42, 123, 2026)? What does the low standard deviation prove?
**Answer:**  
"Testing on multiple random seeds is a core requirement of sound deep learning research to verify that results are not artifacts of lucky weight initialization or batch shuffling.  
Our standard deviations were remarkably low: $\pm 0.08\%$ for CRNN and $\pm 0.05\%$ for Pretrained TrOCR. This proves that our training pipelines are numerically stable, gradients did not explode or vanish, and our performance superiority is statistically significant and completely reproducible."

---

### Q2: Why does TrOCR trained from scratch perform so poorly on IAM-line?
**Answer:**  
"Vision Transformers lack two fundamental inductive biases that are hard-coded into Convolutional Neural Networks:  
1. **Spatial Locality:** Convolutions look at small neighboring receptive fields (e.g., $3 \times 3$ pixels).  
2. **Translation Equivariance:** A stroke looks the same regardless of where it appears on the image.  
In a Vision Transformer, patch projection and self-attention treat all patches symmetrically. Learning spatial relationships and stroke geometry from scratch requires millions of images. With only 6,482 training lines in IAM, the self-attention heads fail to concentrate on individual character strokes, leading to severe overfitting and poor convergence ($22.65\%$ CER)."

---

### Q3: What is the fundamental mathematical difference between CRNN's CTC loss and TrOCR's Autoregressive Decoder?
**Answer:**  
"The fundamental difference lies in **Conditional Independence**:  
- **CTC (Connectionist Temporal Classification):** Assumes that the probability of the character at frame $t$ is conditionally independent of the character at frame $t-1$, given the input sequence:  
  $$P(\pi \mid X) = \prod_{t=1}^T P(\pi_t \mid X)$$  
  Therefore, the CRNN decoder cannot act as a true language model. It relies solely on acoustic/visual frame alignments.  
- **TrOCR Autoregressive Decoder:** Models the true joint distribution using the chain rule of probability:  
  $$P(Y \mid X) = \prod_{i=1}^M P(y_i \mid y_{<i}, X)$$  
  Because the causal self-attention attends to all previously generated tokens ($y_{<i}$), the decoder acts as an integrated language model. If a character image is degraded or ambiguous, the decoder uses linguistic context to predict the correct character."

---

### Q4: Why does Beam Search in CRNN take 38.9 ms while Greedy takes only 4.04 ms, and is it worth it compared to TrOCR?
**Answer:**  
"Greedy CTC simply performs an `argmax` at each frame ($O(T)$ complexity, done in parallel across tensor dimensions on GPU in 4 ms).  
Beam search (width 10) must maintain and expand top-10 candidate prefixes at every time step, merging identical paths that collapse under CTC rules. This prefix tree expansion is sequential and CPU/GPU memory bandwidth intensive, jumping to 38.94 ms.  
Crucially, Beam Search only improves CER from $10.07\%$ to $8.06\%$. Since TrOCR achieves $4.68\%$ at 46 ms, if a deployment can afford ~40 ms of compute budget, using TrOCR provides far superior accuracy than running CTC Beam search on CRNN."

---

### Q5: How did you implement and train TrOCR in TensorFlow?
**Answer:**  
"We implemented a custom Vision-Encoder-Decoder model in TensorFlow Keras:  
1. **Vision Encoder:** Takes grayscale line images `(64, 1024, 1)`, extracts $16 \times 16$ non-overlapping patches, projects them to dimension 256, adds learned 1D positional embeddings and a `[CLS]` token, and passes them through 6 Transformer encoder blocks with multi-head self-attention and Pre-LayerNorm.  
2. **Autoregressive Decoder:** Uses causal lower-triangular attention masks to prevent looking ahead, cross-attention layers that attend to the visual encoder memory, and a linear projection to our 84-token character vocabulary.  
3. **Training & Inference:** Trained using Teacher Forcing with masked sparse categorical cross-entropy and cosine learning rate decay. At test time, an autoregressive `generate()` loop decodes token-by-token until the `</s>` (EOS) token is produced."
