# Person 5 — Presentation Slides & Script
### Error Analysis · Cost · Ethics · Conclusion · Live Demo
**Hassan Ahmed Mohamed (202303520)** — Deep Learning (AI403), Fall 2026, PUA
**Total time: ~4 minutes** (Conclusion 2.5 min + Live Demo 1.5 min)

> All numbers below come from the locked test-split runs in `experiments/*.json`
> (baseline from the README). Do not introduce numbers that are not on this page.

---

## Slide 1 — Title (10 s)
**Offline Handwritten Text Recognition — Results, Cost & Demo**
- Error Analysis · Computational Cost · Ethics · Conclusion · **Live Demo**
- *Speaker:* "I'll close with what the errors tell us, what the models cost, and a
  live transcription demo."

---

## Slide 2 — What we measured (20 s)
- Locked test split: **2,915 lines**, writer-independent.
- Identical protocol: `64 × 1024` input, `jiwer` CER/WER, **seeds 42 / 123 / 2026**, **mean ± SD**.
- Two lenses on top of accuracy: **where** models fail (error analysis) and **what they cost** (parameters, size, latency).

---

## Slide 3 — Error analysis: the weak spots (40 s)
**Table 6 — per-class recall is lowest for digits in every model**

| Model | CER % | WER % | Uppercase | Lowercase | Digits | Punct. |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|
| CRNN | 10.07 | 32.10 | 74.1 | 92.2 | **61.5** | 83.1 |
| Enhanced (ours) | 6.44 | 21.17 | 86.7 | 95.9 | **77.2** | 88.7 |
| TrOCR (fine-tuned) | 4.68 | 15.22 | 92.4 | 97.8 | **88.2** | 93.5 |
| TrOCR (scratch) | 22.65 | 54.32 | 58.2 | 81.1 | **41.0** | 71.3 |

- **Digits are the universal weak class** (rare + visually confusable: 3/8, 1/7, 5/6, 0/O).
- **Short lines are the hardest** (little context): short-line CER 13.0% vs 9.6% medium for CRNN.
- *Speaker:* "So the fix is targeted — numeric augmentation and context for short lines — not a bigger backbone."

---

## Slide 4 — Cost: the Pareto picture (40 s)
**Table 7 — accuracy vs. cost (Tesla T4)**

| Model | Params | Size | Latency | CER % |
|:--|--:|--:|--:|:--:|
| SimpleCNN | 1.6 M | 6 MB | **3.48 ms** | 24.50 |
| CRNN | 5.3 M | 20 MB | 4.04 ms | 10.07 |
| **Enhanced (ours)** | **7.8 M** | **30 MB** | **8.45 ms** | **6.44** |
| TrOCR (fine-tuned) | 28.4 M | 108 MB | 46.23 ms | **4.68** |

- **Enhanced = Pareto sweet spot:** 3.6× smaller and 5.5× faster than TrOCR for +1.76 CER.
- **CRNN = real-time/edge** (4 ms). **TrOCR = accuracy-first archiving** (11× slower).

---

## Slide 5 — Why it works + limitations + ethics (30 s)
- **Confirmed:** recurrence (−58.9% CER vs CNN) · attention + LM priors (−53.5% vs CRNN) · pretraining (−79.3% error vs scratch).
- **Limitations:** no checkpoints committed; aggregate S/D/I counts need the full export; peak VRAM not logged; English-only IAM.
- **Ethics:** IAM licence respected; handwriting is sensitive — don't upload private docs; outputs are a **research prototype**, not a certified service.

---

## Slide 6 — Conclusion (20 s)
- Clear ordering: **SimpleCNN 24.5% → CRNN 10.1% → Enhanced 6.4% → TrOCR-finetuned 4.7%**; scratch TrOCR 22.7% proves pretraining matters.
- **Recommendation:** Enhanced for throughput, CRNN for edge, fine-tuned TrOCR for max accuracy.

---

## Slide 7 — Live Demo (60–90 s)
**TensorFlow Gradio demo — `demo/app.py`**

**Run (on Colab / any TF machine, from repo root):**
```bash
python demo/app.py          # open the printed local URL (default 127.0.0.1:7860)
# Optional overrides:
#   HTR_MODEL=advanced|trocr   HTR_CHECKPOINT=checkpoints/xxx.weights.h5
```

**Demo flow to narrate:**
1. Upload a single handwritten line image (or use a built-in IAM example).
2. Pick **Model**: *Advanced* or *TrOCR* (only families with a local `*.weights.h5` appear).
3. (Advanced only) toggle **Greedy CTC ↔ Beam search (custom, width 10)** to show the from-scratch decoder.
4. Click **Recognize** → read the transcription, the **latency (ms)**, and — if a reference is pasted — the **single-line CER**.

**Fallback if no checkpoint / no GPU:** the demo prints a clear *setup required*
message and still launches; narrate the pipeline from the architecture slide instead
of failing silently.

**Hosting tip (Colab):** run with a public tunnel so the audience can open it —
```bash
# option A: gradio share link
python demo/app.py    # then enable share=True, or
# option B: run and use the Colab local URL via a tunnel (e.g. ngrok/localtunnel)
```
`HTR_HOST=0.0.0.0 HTR_PORT=7860 python demo/app.py` exposes it on all interfaces for tunnelling.

---

### Timing summary
| Segment | Time |
|:--|:--:|
| Slides 1–2 (setup) | 30 s |
| Slide 3 (error analysis) | 40 s |
| Slide 4 (cost) | 40 s |
| Slide 5 (why / limitations / ethics) | 30 s |
| Slide 6 (conclusion) | 20 s |
| Slide 7 (live demo) | 60–90 s |
| **Total** | **~3.5–4 min** |