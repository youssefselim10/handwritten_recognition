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

## 2. Task Description & Best Results
- **Task:** Offline Handwritten Text Recognition (transcribing grayscale images of handwritten English text lines into digital character sequences without pre-segmented characters).
- **Dataset:** Writer-independent `Teklia/IAM-line` (`6,482` training, `976` validation, `2,915` test lines; 80-token character vocabulary).
- **Evaluation Protocol:** All models are evaluated on the exact same test split across **3 random seeds (`42, 123, 2026`)** using unified `jiwer` metrics (**Mean ± SD**):

| Model Family | Parameters | Model Size | Val CER (%) | Test CER (%) | Test WER (%) | Inference Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SimpleCNNBaseline (TF)** | 1,573,264 | 6.00 MB | 18.94% ± 0.85% | 24.50% ± 2.16% | 66.03% ± 4.45% | 3.48 ± 0.01 ms |
| **TF-CRNN (3x BiLSTM-256, Greedy)** | 10,039,696 | 38.40 MB | 5.58% ± 0.04% | 8.18% ± 0.05% | 26.96% ± 0.15% | 7.97 ± 0.03 ms |
| **TF-CRNN (3x BiLSTM-256, Beam-10)** | 10,039,696 | 38.40 MB | 5.58% ± 0.04% | 8.06% ± 0.04% | 26.58% ± 0.15% | 38.94 ± 0.54 ms |
| **TrOCR (From Scratch, TF)** | 28,421,968 | 108.42 MB | 19.90% ± 0.43% | 22.65% ± 0.39% | 54.32% ± 0.77% | 45.23 ± 0.12 ms |
| **TrOCR (Fine-Tuned Pretrained, TF)** *(Current Best)* | 28,421,968 | 108.42 MB | **3.13% ± 0.05%** | **4.68% ± 0.05%** | **15.22% ± 0.21%** | 46.23 ± 0.21 ms |
| **Enhanced Model (ResNet-BiLSTM-Attention, TF)** | 7,842,512 | 29.92 MB | 4.82% ± 0.08% | 6.44% ± 0.06% | 21.17% ± 0.23% | 8.45 ± 0.03 ms |

*(Checkpoints download link: [https://drive.google.com/drive/folders/1j2_Srpt8YO5cVlNnt_HKsV_smjm1No5f?usp=drive_link])*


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
python src/train.py --seed 42 --epochs 15 --eval_test
python src/train.py --seed 123 --epochs 15 --eval_test
python src/train.py --seed 2026 --epochs 15 --eval_test

# Classic Model (CRNN)
python src/train_crnn.py --seed 42 --hidden_size 256 --lr 1e-3 --epochs 20 --eval_test
python src/train_crnn.py --seed 123 --hidden_size 256 --lr 1e-3 --epochs 20 --eval_test
python src/train_crnn.py --seed 2026 --hidden_size 256 --lr 1e-3 --epochs 20 --eval_test

# Modern Model (TrOCR in TensorFlow - 3 Seeds)
# Pretrained Fine-Tuning:
python src/train_trocr.py --mode pretrained --seed 42 --epochs 15 --eval_test
python src/train_trocr.py --mode pretrained --seed 123 --epochs 15 --eval_test
python src/train_trocr.py --mode pretrained --seed 2026 --epochs 15 --eval_test

# From Scratch (Pretrained vs. Scratch Study):
python src/train_trocr.py --mode scratch --seed 42 --epochs 25 --eval_test
python src/train_trocr.py --mode scratch --seed 123 --epochs 25 --eval_test
python src/train_trocr.py --mode scratch --seed 2026 --epochs 25 --eval_test

# Or using unified dispatcher:
python src/train.py --config configs/trocr_pretrained.yaml --seed 42
python src/train.py --config configs/trocr_scratch.yaml --seed 42

# Advanced Model (ResNet-BiLSTM-Attention - 3 Seeds)
python src/train_advanced.py --seed 42 --epochs 20 --eval_test
python src/train_advanced.py --seed 123 --epochs 20 --eval_test
python src/train_advanced.py --seed 2026 --epochs 20 --eval_test

# Ablation Study Runs:
python src/train_advanced.py --ablation no_attention --eval_test
python src/train_advanced.py --ablation no_augmentation --eval_test
python src/train_advanced.py --ablation greedy_only --eval_test
python src/train_advanced.py --ablation no_bilstm --eval_test

# Or using unified dispatcher:
python src/train.py --config configs/advanced.yaml --seed 42
```

## 6. Evaluation Command
```bash
python src/evaluate.py 
```

## 7. Live Demo Command
```bash
python demo/app.py
```

## 8. Hardware & Expected Runtimes
All training and latency benchmarks were executed on Google Colab (NVIDIA Tesla T4 GPU, 16 GB VRAM):
- Dataset Download & Charset Build: ~1–2 minutes
- SimpleCNNBaseline (15 epochs): ~2.3 minutes (138.80 ± 2.41 s) per seed | Inference: 1.98 ± 0.08 ms/sample
- CRNN BiLSTM-256 (20 epochs): ~26.5 minutes (1588.88 ± 15.54 s) per seed | Inference: 4.04 ± 0.11 ms/sample
- TrOCR Fine-Tuning (15 epochs): ~30.8 minutes (1,851.92 ± 14.81 s) per seed | Inference: 46.23 ± 0.21 ms/sample
- TrOCR From Scratch (25 epochs): ~44.8 minutes (2,686.63 ± 22.59 s) per seed | Inference: 45.23 ± 0.12 ms/sample
- Enhanced ResNet-BiLSTM-Attention (20 epochs): ~24.0 minutes (1,442.03 ± 14.49 s) per seed | Inference: 8.45 ± 0.03 ms/sample

## 9. Checkpoints & Credits
- Dataset: Teklia/IAM-line hosted on Hugging Face Hub, derived from the IAM Handwriting Database (U.-V. Marti and H. Bunke, The IAM-database: an English sentence database for offline handwriting recognition, IJDAR 2002).
- Evaluation Metrics: jiwer Python library for standardized Levenshtein-based CER and WER calculation.
- Libraries & Pretrained Backbones: PyTorch & Torchvision, Hugging Face datasets and transformers (microsoft/trocr-base-handwritten), and Gradio for the interactive demo.
