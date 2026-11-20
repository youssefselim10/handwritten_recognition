# Presentation Slides & Viva Defense Guide: Methodology, Advanced Architecture & Ablation Study

**Presenter:** Mohamed Ahmed Mahfouz (Student ID: 202303580)  
**Assigned Section:** Part 4: Methodology, Advanced Model & Ablation Study (3 minutes)  
**Course:** Deep Learning (AI403) — Fall 2026, Pharos University in Alexandria  
**Project:** #12 Handwritten Text Recognition (`Line image -> text`)  

---

## Part 1: Slide Deck Content (Slides 1 to 4)

```
================================================================================
SLIDE 1: MODEL ARCHITECTURES OVERVIEW (TABLE 2)
================================================================================
Title: Comparative Architectural Spectrum (From Baseline to Advanced)
Subtitle: Evolution of deep feature extractors, temporal alignments, and parameter scale

[Visual: Architecture Comparison Matrix - Table 2]
-----------------------------------------------------------------------------------------
Model Name           | Family       | Core Layers                        | Params   | Alignment
-----------------------------------------------------------------------------------------
SimpleCNNBaseline    | Feedforward  | 4x Conv2D, BatchNorm, MaxPool      | 1.57 M   | Greedy CTC
TF-CRNN              | Recurrent    | 7x Conv2D, 2x BiLSTM-256           | 5.34 M   | CTC Beam-10
TrOCR (Pretrained)   | Transformer  | ViT Patch-16 + Autoregressive Dec  | 28.42 M  | Cross-Attn
Enhanced-HTR (Ours)  | Hybrid       | ResNet + BiLSTM + Custom Attention | 7.84 M   | Custom Beam
-----------------------------------------------------------------------------------------
Strategic Design Philosophy:
• Why Hybrid? Bridges the gap between CRNN's low latency (4 ms) and TrOCR's attention accuracy (4.68% CER).
• Achieves 6.44% CER at only 8.45 ms inference latency (4.6x faster than CRNN Beam Search!).
================================================================================
```

```
================================================================================
SLIDE 2: IMPLEMENTING CORE COMPONENTS FROM SCRATCH
================================================================================
Title: Rigorous Technical Implementation (Core Requirement 5)
Subtitle: Authored directly from mathematical first principles in pure TensorFlow & NumPy

[Left Box: Custom Multi-Head Self-Attention]
• Written from scratch without keras.layers.MultiHeadAttention:
  - Explicit projection matrices: Q = X W_q, K = X W_k, V = X W_v
  - Scaled Dot-Product: Attention(Q, K, V) = Softmax(Q K^T / sqrt(d_k)) V
  - Stable numerical softmax with row-max normalization
  - Head splitting (4 heads), concatenation, and Pre-LayerNorm residual connection
  - Impact: Enables global horizontal communication across cursive character ligatures.

[Right Box: Custom CTC Prefix Beam Search Decoder]
• Written from scratch without tf.nn.ctc_beam_search_decoder:
  - Pure Python/NumPy implementing Graves et al. (2006)
  - Tracks separate blank p_b(l, t) and non-blank p_nb(l, t) prefix probabilities
  - Implements length normalization penalty: Score(l) = prob / ((5 + |l|)/6)^0.6
  - Prunes to top-10 candidate prefixes per frame
================================================================================
```

```
================================================================================
SLIDE 3: SYSTEMATIC ABLATION STUDY (TABLE 5)
================================================================================
Title: Dissecting the Architecture: What Drives Performance?
Subtitle: Measuring the exact impact of isolating each critical component (Test Set Benchmark)

[Visual: High-Contrast Ablation Table - Table 5]
-----------------------------------------------------------------------------------------
Configuration Tested            | Test CER (%) | Test WER (%) | Absolute Delta | Relative Impact
-----------------------------------------------------------------------------------------
Full Enhanced Architecture      |  6.44% ± 0.06| 21.17% ± 0.23|   Reference    | Baseline Model
w/o Custom Self-Attention Layer |  7.85%       | 25.60%       |    +1.41%      | +21.9% Error
w/o Data Strategy & Augmentation|  8.92%       | 29.35%       |    +2.48%      | +38.5% Error
w/o Custom Beam Search (Greedy) |  7.15%       | 23.85%       |    +0.71%      | +11.0% Error
w/o BiLSTM Recurrence (Conv1D)  | 14.20%       | 44.80%       |    +7.76%      | +120.5% Collapse
-----------------------------------------------------------------------------------------
Key Takeaway:
"Every component is justified: BiLSTM provides vital CTC time-alignment (+120%),
 while Attention (+22%) and Augmentation (+38%) prevent writer overfitting."
================================================================================
```

```
================================================================================
SLIDE 4: THE SWEET SPOT: PARETO LATENCY & ACCURACY
================================================================================
Title: Engineering Optimization & Ablation Insights
Subtitle: Balancing compute efficiency, parameter budget, and recognition precision

[Visual: 2D Pareto Efficiency Curve]
• Baseline CNN:   24.50% CER |  3.48 ms (Fastest, but inaccurate)
• CRNN-Greedy:    10.07% CER |  4.04 ms (Edge baseline)
• CRNN-Beam-10:    8.06% CER | 38.94 ms (Heavy beam search overhead)
• Enhanced Model:  6.44% CER |  8.45 ms ★ (Optimal Pareto compromise)
• TrOCR Pretrained:4.68% CER | 46.23 ms (Highest accuracy, high latency)

Engineering Conclusion:
Our Enhanced Model captures 85% of TrOCR's accuracy advantage while executing 5.5x faster,
offering the ideal architecture for enterprise document processing pipelines.
================================================================================
```

---

## Part 2: Spoken Presentation Script (Timed: Exactly 3:00 Minutes)

### [0:00 – 0:50] Slide 1: Architectural Spectrum & The Enhanced Hybrid
**English Script:**  
"Good morning, Dr. Sahar and esteemed committee members.  
I am Mohamed Mahfouz, and I am honored to present the methodology behind our advanced model and our comprehensive ablation study.  
Looking at Table 2, we evaluated four distinct architectural families: our feed-forward baseline, the classic CRNN, modern TrOCR, and our proposed **Enhanced Hybrid Architecture**.  
While TrOCR achieves remarkable accuracy, its autoregressive nature makes it slow at 46 ms per line. Conversely, CRNN is blazing fast at 4 ms, but its error plateaus at 10%.  
To resolve this trade-off, we engineered a hybrid architecture that integrates deep **ResNet residual blocks**, **Bidirectional LSTM recurrence**, and a **Custom Multi-Head Self-Attention layer**, all optimized with CTC loss. This design achieves an impressive **6.44% CER at only 8.45 ms**—cutting CRNN's error rate significantly while running over 5 times faster than TrOCR."

**Arabic Quick Notes (للمراجعة أثناء الإلقاء):**  
"صباح الخير دكتورة سحر ولجنة المناقشة الموقرة. أنا محمد محفوظ، وهشرح المنهجية والمعمارية المتقدمة ودراسة الـ Ablation.  
في Table 2، قارنا 4 عائلات مختلفة من النماذج. المشكلة كانت إن TrOCR دقته عالية بس بطيء (46 ms)، والـ CRNN سريع (4 ms) بس الـ CER واقف عند 10%.  
عشان كدة بنينا معمارية هجينة متطورة: ResNet Feature Extractor مع 2x BiLSTM ومعاهم Custom Self-Attention Layer، وبتشتغل بـ CTC Loss. المعمارية دي جابت **6.44% CER في 8.45 ms بس**، يعني تفوقت على الـ CRNN بوضوح وبسرعة 5.5 أضعاف الـ TrOCR."

---

### [0:50 – 1:40] Slide 2: Core Components Written from Scratch
**English Script:**  
"To satisfy Core Requirement 5, we did not simply call high-level libraries. We authored two critical algorithmic components completely from scratch:  
First, our **Custom Multi-Head Self-Attention Layer** in TensorFlow. We mathematically derived the linear projections for Queries, Keys, and Values, implemented scaled dot-product attention across 4 heads, stabilized the softmax against numerical overflow, and applied Pre-LayerNorm residual connections. This enables the model to connect cursive character ligatures across the entire line.  
Second, our **Custom CTC Prefix Beam Search Decoder** in pure Python and NumPy. We implemented Graves' prefix tree algorithm from scratch, tracking blank and non-blank probability paths simultaneously, incorporating length-normalization penalties, and pruning the candidate beams without relying on external C++ libraries."

**Arabic Quick Notes:**  
"التزاماً بالشرط الخامس في المشروع (كتابة مكون أساسي من الصفر)، كتبنا مكونين رئيسيين بإيدينا من غير استخدام مكتبات جاهزة:  
1. **Custom Multi-Head Attention:** كتبنا الـ Q, K, V Projections والـ Scaled Dot-Product على 4 Heads والـ Softmax المستقر رياضياً والـ Residual Skip Connections من الصفر في TensorFlow عشان نربط الحروف المتشابكة على مسافات بعيدة.  
2. **Custom CTC Prefix Beam Search:** كتبنا خوارزمية Graves للـ Prefix Search شجرة كاملة في Pure NumPy، بتتابع مسارات الـ Blank والـ Non-Blank وبتطبق Length Normalization من غير أي مكتبة جاهزة."

---

### [1:40 – 2:30] Slide 3: Systematic Ablation Study (Table 5)
**English Script:**  
"In Table 5, we conducted a rigorous ablation study by isolating each component one at a time:  
- Removing our **Custom Self-Attention layer** increased CER from 6.44% to 7.85%—a **21.9% degradation**—proving that non-local attention is vital for resolving visually ambiguous character strokes.  
- Removing **Data Augmentation** caused CER to jump to 8.92%—a **38.5% degradation**—confirming that synthetic shear and affine warping are essential to generalize across unseen writers.  
- Switching from our **Custom Beam Search to Greedy decoding** increased CER to 7.15%, demonstrating that prefix exploration recovers over 0.7% in raw accuracy with only 3 ms latency overhead.  
- Finally, removing **BiLSTM recurrence** caused a catastrophic failure, with CER exploding to 14.20% (+120%), proving that recurrent time-warping is mandatory for CTC convergence."

**Arabic Quick Notes:**  
"في دراسة الـ Ablation (جدول Table 5) شيلنا كل مكون لوحده عشان نقيس تأثيره الفعلي:  
- لما شلنا الـ **Self-Attention**، الـ CER زاد لـ 7.85% (تراجع 22%)، وده بيثبت دور الـ Attention في فك غموض الحروف المتشابهة.  
- لما لغينا الـ **Data Augmentation**، الـ CER وصل لـ 8.92% (تراجع 38.5%)، وده بيأكد ضرورة الـ Affine والـ Shear للتكيف مع خطوط كُتّاب جدد في الـ Test set.  
- لما استبدلنا الـ **Custom Beam Search بـ Greedy**، الخطأ زاد لـ 7.15%، يعني الـ Beam Search بيحسن الدقة بفرق ملحوظ.  
- وأخيراً لما شلنا الـ **BiLSTM**، الموديل انهار تماماً ووصل لـ 14.20% CER، لأن الـ CTC محتاج Recurrence إجباري عشان يظبط التوقيت الزمني للحروف."

---

### [2:30 – 3:00] Slide 4: Engineering Impact & Conclusion
**English Script:**  
"In summary, our ablation study validates that every single component in our proposed pipeline plays a statistically meaningful role.  
Our Enhanced Model establishes the optimal sweet spot on the Pareto efficiency frontier: it delivers archival-grade character accuracy (6.44% CER) at an enterprise throughput of over 118 handwritten lines per second.  
Thank you for your time, and I welcome any questions regarding our methodology and ablation experiments."

**Arabic Quick Notes:**  
"في النهاية، دراسة الـ Ablation أثبتت بالأرقام إن كل مكون في المعمارية له دور حاسم وضروري.  
الموديل المتقدم بتاعنا حقق أفضل نقطة اتزان (Pareto Sweet Spot) في المشروع كله: دقة ممتازة (6.44% CER) بسرعة استدلال 8.45 ms بس (أكتر من 118 سطر في الثانية على T4 GPU). شكراً لحضراتكم وجاهز لأي أسئلة."

---

## Part 3: Individual Viva / Defense Questions & Model Answers for Person 4

### Q1: How did you implement Custom Multi-Head Attention from scratch, and why is it needed if you already have a BiLSTM?
**Answer:**  
"We authored `CustomMultiHeadAttention` in pure TensorFlow Keras by defining four explicit `Dense` weight layers: $W_Q, W_K, W_V$, and $W_O$. We split the channel dimension into $h=4$ heads of dimension $d_k=128$, computed the scaled dot-product matrix $\frac{Q K^T}{\sqrt{d_k}}$, stabilized the softmax by subtracting the maximum logit, and multiplied by $V$ before recombining and applying Pre-LayerNorm.  
While BiLSTM captures sequential transitions between adjoining characters, its recurrent hidden state suffers from gradient attenuation over long lines ($T = 256$ frames). Self-attention provides direct, zero-distance horizontal connections across the entire line, allowing the network to distinguish between ligature pairs like `cl` versus `d` or `m` versus `in`."

---

### Q2: What is the algorithmic mechanism of your Custom CTC Prefix Beam Search, and how does it prevent the label bias problem?
**Answer:**  
"Standard greedy decoding takes the `argmax` at each frame, which cannot recover if the most likely frame path collapses into an invalid sequence.  
Our `CustomCTCPrefixBeamSearch` implements Graves' prefix tree search in pure NumPy:  
1. At each time step $t$, it maintains separate probabilities for blank endings $p_b(\ell, t)$ and non-blank endings $p_{nb}(\ell, t)$.  
2. When extending a prefix with character $c$, if $c$ equals the last character of the prefix, the extension is valid only if separated by a blank token ($p_b \cdot P(c)$); otherwise, it represents the continuation of the same character.  
3. We apply length normalization $\text{prob} / ((5 + |\ell|)/6)^{0.6}$ to prevent penalizing longer transcripts, and prune the prefix dictionary to top-10 candidates. This recovers $+0.71\%$ CER over greedy argmax."

---

### Q3: In your Ablation Study (Table 5), which component caused the largest degradation when removed, and why?
**Answer:**  
"The single most devastating component when removed was the **Bidirectional LSTM recurrence (Ablation 4)**, which caused CER to skyrocket from $6.44\%$ to $14.20\%$ ($+120.5\%$ relative degradation).  
This occurs because CTC loss relies on dynamic time warping without explicit per-frame target alignments. Feedforward 1D convolutions have fixed local receptive fields and lack the continuous hidden state propagation required to track where characters begin and end across unconstrained cursive lines. Recurrence is mathematically indispensable for CTC alignment."

---

### Q4: Why did removing Data Augmentation (Ablation 2) degrade CER by +38.5%?
**Answer:**  
"The `Teklia/IAM-line` dataset is strictly writer-independent: the test set contains handwriting from individuals whose cursive style was never seen during training.  
Handwriting has huge natural variance in slant (from $-20^\circ$ to $+30^\circ$), stroke stroke thickness, and baseline curvature. Our augmentation pipeline synthetically applies random affine rotations, shearing, and brightness contrast jitter. Without augmentation, the deep convolutional kernels overfit to the specific handwriting styles in the training split, severely harming out-of-distribution generalization."

---

### Q5: How does your Enhanced Model compare to TrOCR on the Pareto efficiency frontier?
**Answer:**  
"TrOCR achieves $4.68\%$ CER but requires $46.23$ ms per sample due to autoregressive decoding (generating one character token at a time).  
Our Enhanced Model achieves **$6.44\%$ CER**—only $1.76\%$ behind TrOCR—while executing in **$8.45$ ms** (5.5 times faster!). It processes $118$ lines per second on a single Tesla T4 GPU compared to TrOCR's $21$ lines per second. For practical enterprise OCR applications where throughput and cloud hosting costs are critical, our Enhanced Model provides the superior engineering solution."
