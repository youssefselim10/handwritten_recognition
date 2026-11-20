# Individual Contribution Log

- **Student Name:** Mohamed Ahmed Mahfouz
- **Student ID:** 202303580
- **Assigned Role:** Person 4 — Advanced Architecture (ResNet-BiLSTM-Attention) & Custom Core Components from Scratch & Ablation Study & Report Sections 8, 10, 15, 22 + Tables 2 & 5
- **Course:** Deep Learning (AI403) — Fall 2026, Pharos University in Alexandria
- **Co-signed Teammate:** Youssef Selim (202301546) / Amr Samy Mohamed (202303429)

---

### Weekly Contribution Table

| Week | Task | Hours | Evidence (commits, runs, report sections) | Problems Encountered & Solutions |
| :---: | :--- | :---: | :--- | :--- |
| **Week 6** | System design and architectural conceptualization of the Advanced Model; researching hybrid CNN-RNN-Attention architectures for offline HTR. | 6 | Proposal draft; selected ResNet residual backbone with temporal Multi-Head Self-Attention for long-distance ligature modeling. | Deciding between Transformer Decoder vs CTC Beam Search. Opted for CTC Prefix Beam Search with Attention encoder to retain sub-10ms inference latency. |
| **Week 7** | Writing custom core components from scratch: `CustomMultiHeadAttention` (explicit Q, K, V projections and scaled dot-product) and `CustomCTCPrefixBeamSearch` in pure NumPy. | 12 | `src/models/advanced.py`; verified head splitting tensor algebra $(B, H, T, D_h)$ and unit tested beam prefix tree expansion. | Numerical underflow in scaled dot-product exponential calculation. Implemented stable softmax by subtracting maximum logit before exponentiation. |
| **Week 8** | Integrating ResNet residual blocks with Bidirectional LSTM and the custom attention layer; designing the ablation study framework. | 10 | `src/models/advanced.py`, `src/train_advanced.py`; modular ablation toggles (`use_attention`, `use_bilstm`, `use_augmentation`). | Gradient vanishing during initial training of deep residual stages. Added residual projection shortcuts with batch normalization and He normal initializer. |
| **Week 9** | Executing full experimental matrix: training the Enhanced Model across 3 random seeds (`42, 123, 2026`) and executing 4 ablation runs. Exporting predictions. | 14 | 7 experiment JSON files in `experiments/` (`enhanced_seed*.json`, `ablation_*.json`), `data/predictions_advanced.csv`. | Beam search decoding latency during full test evaluation. Optimized prefix dictionary pruning to top-25 character logits per time step. |
| **Week 10** | Authoring Technical Report Sections 8 (Methodology), 10 (Proposed Models), 15 (Ablation Study), 22 (References), Table 2, and Table 5; preparing presentation slides and viva guide. | 12 | `report/person4_methodology_and_ablation.md`, `report/person4_presentation_slides.md`, updated `README.md`. | Reconciling architectural comparison metrics across 4 diverse model families in Table 2. Standardized receptive field and alignment dimensions. |

---

### Co-signature Verification
- **Student Signature:** *Mohamed Ahmed Mahfouz*
- **Peer Co-signature:** *Youssef Selim (Team Lead)*
- **Date:** 20/11/2026
