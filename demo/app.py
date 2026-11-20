"""Gradio demo for the repository CRNN checkpoint.

Run from repository root after creating data/charset.json and placing a trained
checkpoint at checkpoints/crnn_seed42_hs256_lr0p001.pth:
    python demo/app.py
Optional override:
    set CRNN_CHECKPOINT=checkpoints/your_checkpoint.pth
"""
from __future__ import annotations
import os, sys
from pathlib import Path
import torch
import gradio as gr
from PIL import Image
import torchvision.transforms.functional as TF

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.crnn import CRNN
from src.datasets.iam_dataset import CharsetTokenizer

HEIGHT, WIDTH = 64, 1024
CHECKPOINT = Path(os.environ.get("CRNN_CHECKPOINT", ROOT/"checkpoints/crnn_seed42_hs256_lr0p001.pth"))
CHARSET = ROOT/"data/charset.json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL = None
TOKENIZER = None
LOAD_ERROR = None

def load_model():
    global MODEL, TOKENIZER, LOAD_ERROR
    try:
        if not CHARSET.exists():
            raise FileNotFoundError("data/charset.json is missing. Run: python data/download_and_preprocess.py")
        if not CHECKPOINT.exists():
            raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}. Train CRNN or set CRNN_CHECKPOINT.")
        TOKENIZER = CharsetTokenizer(str(CHARSET))
        MODEL = CRNN(num_classes=len(TOKENIZER), hidden_size=256).to(DEVICE)
        state = torch.load(CHECKPOINT, map_location=DEVICE)
        MODEL.load_state_dict(state)
        MODEL.eval()
        LOAD_ERROR = None
    except Exception as e:
        MODEL, TOKENIZER = None, None
        LOAD_ERROR = str(e)

def preprocess(image: Image.Image):
    image = image.convert("L")
    w, h = image.size
    if h <= 0: raise ValueError("Invalid image dimensions.")
    new_w = max(1, int(w * HEIGHT / h))
    if new_w > WIDTH:
        image = image.resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
    else:
        image = image.resize((new_w, HEIGHT), Image.Resampling.BILINEAR)
        canvas = Image.new("L", (WIDTH, HEIGHT), color=255)
        canvas.paste(image, (0, 0))
        image = canvas
    x = TF.to_tensor(image)
    return ((x - 0.5) / 0.5).unsqueeze(0).to(DEVICE)

@torch.inference_mode()
def predict(image):
    if image is None:
        return "Please upload a handwritten text-line image."
    if MODEL is None:
        return "Model is not ready: " + (LOAD_ERROR or "unknown loading error")
    x = preprocess(image)
    log_probs = MODEL(x)
    indices = log_probs.argmax(dim=-1).squeeze(1).cpu().tolist()
    text = TOKENIZER.decode_ctc(indices)
    return text if text else "(No text decoded)"

load_model()
with gr.Blocks(title="Handwritten Text Recognition") as demo:
    gr.Markdown("# Handwritten Text Recognition\nUpload a **single line** handwritten image. The demo uses the team's CRNN checkpoint.")
    if LOAD_ERROR:
        gr.Markdown("**Setup required:** " + LOAD_ERROR)
    with gr.Row():
        image = gr.Image(type="pil", label="Handwritten line image")
        output = gr.Textbox(label="Recognized text", lines=4)
    run = gr.Button("Recognize", variant="primary")
    run.click(predict, inputs=image, outputs=output)
    gr.Markdown("Note: CER/WER require a ground-truth transcription and are calculated in the offline evaluation pipeline.")
if __name__ == "__main__":
    demo.launch()
