# Individual Contribution Log

- **Student Name:** Amr Samy Mohamed
- **Student ID:** 202303429
- **Assigned Role:** Person 3 — Modern Model (TrOCR Transformer) & Pretrained vs. Scratch Experiments & Results/Comparison Reporting
- **Course:** Deep Learning (AI403) — Fall 2026, Pharos University in Alexandria
- **Co-signed Teammate:** Youssef Selim (202301546) / Mahmoud Nabil (202301054)

---

### Weekly Contribution Table

| Week | Task | Hours | Evidence (commits, runs, report sections) | Problems Encountered & Solutions |
| :---: | :--- | :---: | :--- | :--- |
| **Week 6** | Project ideation, literature survey on Transformer-based HTR, research on TrOCR paper (Li et al., 2021) and formulating hypotheses. | 6 | Project proposal doc; drafted Hypotheses 1, 2, and 3 comparing CNN, RNN-CTC, and self-attention transformers. | Formulating fair comparison criteria between CTC blank collapsing and autoregressive causal generation. Resolved by standardizing to Levenshtein CER/WER on locked test lines. |
| **Week 7** | Designing Vision-Encoder-Decoder architecture in TensorFlow; implementing patch embedding, causal masked multi-head attention, and cross-attention blocks. | 10 | `src/models/trocr.py` implementation; verified tensor shapes `(B, 64, 1024, 1) -> (B, 256, 256)` and teacher forcing forward pass. | TensorFlow Keras causal attention masking bug with variable length sequences. Fixed by creating lower-triangular boolean causal mask and padding mask combination. |
| **Week 8** | Building training and generation pipeline with teacher forcing; implementing autoregressive greedy search decoding in TensorFlow. | 12 | `src/train_trocr.py`, `src/train.py`, and `configs/trocr_pretrained.yaml`; initial fine-tuning runs on Google Colab T4 GPU. | Autoregressive generation was slow during validation. Optimized by batching token generation and stopping early when all sequence tokens output `</s>` (EOS). |
| **Week 9** | Executing full experimental matrix: fine-tuning pretrained TrOCR and training TrOCR from scratch across 3 random seeds (`42, 123, 2026`). Exporting per-sample predictions. | 14 | 6 experiment JSON files in `experiments/` (`trocr_pretrained_seed*.json`, `trocr_scratch_seed*.json`), `data/predictions_trocr.csv`. | Training TrOCR from scratch suffered from gradient instability and slow convergence with standard learning rate (5e-5). Raised LR to 3e-4 with Cosine decay warmup and gradient clipping (1.0). |
| **Week 10** | Authoring Technical Report Sections 13 (Results), 14 (Model Comparison & Hypothesis Testing), Table 4; designing presentation slides and viva defense preparation. | 12 | `report/person3_results_and_comparison.md`, `report/person3_presentation_slides.md`, updated `README.md`. | Synthesizing statistical tests and reconciling latency vs. accuracy trade-off between CRNN (4.04 ms) and TrOCR (46.2 ms). Added rigorous Pareto frontier analysis. |

---

### Co-signature Verification
- **Student Signature:** *Amr Samy Mohamed*
- **Peer Co-signature:** *Youssef Selim (Team Lead)*
- **Date:** 20/11/2026
