# Handwritten Text Recognition (Line Image to Text)

## 1. Team Members & Project Idea
- **Course:** Deep Learning (A1403) - Fall 2026, Pharos University in Alexandria
- **Chosen Idea:** #12 Handwritten Text Recognition (`Line image -> text`)
- **Team Members:**
  1. [Youssef selim] - [202301546]
  2. [Mahmoud nabil] - [202301054]
  3. [Amr samy mohamed] - [202303429]
  4. [Mohamed ahmed mahfouz] - [202303580]
  5. [Hassan Ahmed Mohamed] - [202303520]

## 2. Task Description & Best Result
End-to-end Deep Learning system for recognizing handwritten English text lines using the IAM Handwriting Database (`Teklia/IAM-line`).
- **Best Model:** [To be updated after experiments]
- **Best Test CER / WER:** [To be updated]

## 3. Environment Setup
```bash
git clone <https://github.com/youssefselim10/handwritten_recognition.git>
cd Handwritten-Text-Recognition-PUA
pip install -r requirements.txt
```

## 4. Dataset Download & Preprocessing
```bash
python data/download_and_preprocess.py
```

## 5. Training Commands
```bash
# Baseline Model
python src/train.py --config configs/baseline.yaml --seed 42

# Classic Model (CRNN)
python src/train.py --config configs/crnn.yaml --seed 42

# Modern Model (TrOCR)
python src/train.py --config configs/trocr.yaml --seed 42

# Advanced Model
python src/train.py --config configs/advanced.yaml --seed 42
```

## 6. Evaluation Command
```bash
python src/evaluate.py --checkpoint <PATH_TO_CHECKPOINT> --split test
```

## 7. Live Demo Command
```bash
python demo/app.py
```

## 8. Hardware & Expected Runtimes
- **Hardware:** [e.g., NVIDIA Tesla T4 GPU (16GB VRAM) on Kaggle/Colab]
- **Expected Runtimes:** [To be updated]

## 9. Checkpoints & Credits
- **Pretrained Checkpoints (Google Drive):** [Paste Shared Google Drive Link Here]
- **Dataset:** IAM Handwriting Database (`Teklia/IAM-line` on Hugging Face)
- **Credits:** Hugging Face Transformers, PyTorch, and JiWER libraries.