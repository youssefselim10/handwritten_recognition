"""TensorFlow / Keras Gradio demo for the Handwritten Text Recognition models.

This demo serves the TensorFlow model families whose checkpoints are produced by
the repository training scripts:

  * Advanced : Enhanced-ResNet-BiLSTM-Attention   -> checkpoints/enhanced_seed*.weights.h5
  * TrOCR    : ViT encoder + autoregressive decoder -> checkpoints/trocr_*_seed*.weights.h5

Run from the repository root (Colab or any machine with the TensorFlow stack):

    python demo/app.py

Environment overrides:
    HTR_MODEL       force a family: "advanced" | "trocr"  (default: auto-detect)
    HTR_CHECKPOINT  path to a specific *.weights.h5 checkpoint
    HTR_CHARSET     path to charset.json (default: data/charset.json)

The Advanced family additionally exposes the from-scratch
``CustomCTCPrefixBeamSearch`` decoder, so the demo showcases the team's own
beam-search implementation next to plain greedy CTC decoding.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# --------------------------------------------------------------------------- #
# Guarded imports: keep this module importable (for linting) even when the heavy
# runtime dependencies are not installed, and surface a friendly setup message in
# the UI instead of a bare traceback.
# --------------------------------------------------------------------------- #
try:
    import cv2
    import numpy as np
    from PIL import Image
    _DEP_ERR = ""
except Exception as exc:  # pragma: no cover - environment dependent
    cv2 = np = Image = None
    _DEP_ERR = str(exc)

try:
    import tensorflow as tf
    from src.models.advanced import CustomCTCPrefixBeamSearch, build_advanced_model
    from src.models.trocr import TrOCRTokenizer, build_trocr_model
    TF_OK, TF_ERR = True, ""
except Exception as exc:  # pragma: no cover - environment dependent
    tf = None
    CustomCTCPrefixBeamSearch = build_advanced_model = None
    TrOCRTokenizer = build_trocr_model = None
    TF_OK, TF_ERR = False, str(exc)

try:
    import gradio as gr
except Exception:  # pragma: no cover - environment dependent
    gr = None

HEIGHT, WIDTH = 64, 1024
CHARSET = Path(os.environ.get("HTR_CHARSET", str(ROOT / "data" / "charset.json")))
CKPT_DIR = ROOT / "checkpoints"


# --------------------------------------------------------------------------- #
# Tokenizer (CTC models: blank == index 0)
# --------------------------------------------------------------------------- #
class CharsetTokenizer:
    """Character tokenizer for the CTC models.

    Mirrors ``src/train_advanced.py`` exactly, including the fallback charset,
    so a demo built without ``data/charset.json`` still matches the vocabulary
    used during training.
    """

    def __init__(self, path=str(CHARSET)):
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as fh:
                self.charset = json.load(fh)
        else:
            self.charset = ["<blank>"] + sorted(
                list(" abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,'-:;!?()\"")
            )
        self.char2idx = {c: i for i, c in enumerate(self.charset)}
        self.idx2char = {i: c for i, c in enumerate(self.charset)}
        self.blank_idx = 0

    def decode_ctc(self, seq):
        out, prev = [], None
        for i in seq:
            i = int(i)
            if i != self.blank_idx and i != prev:
                out.append(self.idx2char.get(i, ""))
            prev = i
        return "".join(out)

    def __len__(self):
        return len(self.charset)


# --------------------------------------------------------------------------- #
# Pre-processing (must match the training scripts exactly)
# --------------------------------------------------------------------------- #
def _resize_to_line(pil_img):
    """Grayscale + height-normalised resize to (new_w, HEIGHT)."""
    img = np.array(pil_img.convert("L"))
    h, w = img.shape
    if h <= 0 or w <= 0:
        raise ValueError("Invalid image dimensions.")
    new_w = int(np.clip(round(w * HEIGHT / h), 32, WIDTH))
    img = cv2.resize(img, (new_w, HEIGHT), interpolation=cv2.INTER_AREA)
    return img, new_w


def prep_image_advanced(pil_img):
    """Matches train_advanced.py: invert, scale to [0, 1], zero-pad to WIDTH."""
    img, new_w = _resize_to_line(pil_img)
    norm = (255 - img).astype(np.float32) / 255.0
    if new_w < WIDTH:
        norm = np.pad(norm, ((0, 0), (0, WIDTH - new_w)), constant_values=0.0)
    else:
        norm = norm[:, :WIDTH]
    return np.expand_dims(norm, axis=-1).astype(np.float32)  # (H, W, 1)


def prep_image_trocr(pil_img):
    """Matches train_trocr.py: white-pad, scale to [-1, 1]."""
    img, new_w = _resize_to_line(pil_img)
    if new_w < WIDTH:
        img = np.pad(img, ((0, 0), (0, WIDTH - new_w)), constant_values=255)
    else:
        img = img[:, :WIDTH]
    norm = (img.astype(np.float32) / 127.5) - 1.0
    return np.expand_dims(norm, axis=-1).astype(np.float32)


# --------------------------------------------------------------------------- #
# Model registry / lazy loading
# --------------------------------------------------------------------------- #
def _find_checkpoint(patterns):
    for pat in patterns:
        hits = sorted(glob.glob(str(CKPT_DIR / pat)))
        if hits:
            return hits[0]
    return None


class LoadedModel:
    def __init__(self, family, model, tokenizer, checkpoint, kind):
        self.family = family
        self.model = model
        self.tokenizer = tokenizer
        self.checkpoint = checkpoint
        self.kind = kind  # "ctc" | "seq2seq"


_CACHE = {}


def _build_advanced():
    tok = CharsetTokenizer()
    model = build_advanced_model(
        num_classes=len(tok), hidden_size=256, num_heads=4,
        use_attention=True, use_bilstm=True,
    )
    _ = model(tf.zeros((1, HEIGHT, WIDTH, 1), dtype=tf.float32), training=False)
    ckpt = os.environ.get("HTR_CHECKPOINT") or _find_checkpoint(
        ["enhanced_seed42.weights.h5", "enhanced_seed*.weights.h5", "ablation_*.weights.h5"]
    )
    if not ckpt:
        raise FileNotFoundError(
            "No Advanced checkpoint found in checkpoints/ "
            "(expected e.g. checkpoints/enhanced_seed42.weights.h5)."
        )
    model.load_weights(ckpt)
    return LoadedModel("Advanced (Enhanced-ResNet-BiLSTM-Attention)", model, tok, ckpt, "ctc")


def _build_trocr():
    tok = TrOCRTokenizer(str(CHARSET), max_len=128)
    model = build_trocr_model(
        vocab_size=len(tok), pretrained=True, img_size=(HEIGHT, WIDTH),
        embed_dim=256, enc_layers=6, dec_layers=6, num_heads=8, mlp_dim=1024,
    )
    _ = model(
        {"images": tf.zeros((1, HEIGHT, WIDTH, 1), dtype=tf.float32),
         "decoder_input_ids": tf.zeros((1, 10), dtype=tf.int32)},
        training=False,
    )
    ckpt = os.environ.get("HTR_CHECKPOINT") or _find_checkpoint(
        ["trocr_pretrained_seed42.weights.h5", "trocr_pretrained_seed*.weights.h5",
         "trocr_scratch_seed42.weights.h5"]
    )
    if not ckpt:
        raise FileNotFoundError(
            "No TrOCR checkpoint found in checkpoints/ "
            "(expected e.g. checkpoints/trocr_pretrained_seed42.weights.h5)."
        )
    model.load_weights(ckpt)
    return LoadedModel("TrOCR (ViT Encoder + Autoregressive Decoder)", model, tok, ckpt, "seq2seq")


_BUILDERS = {"advanced": _build_advanced, "trocr": _build_trocr}
_LABELS = {
    "advanced": "Advanced - Enhanced-ResNet-BiLSTM-Attention (custom beam search)",
    "trocr": "TrOCR - ViT encoder + autoregressive decoder",
}


def available_families():
    forced = os.environ.get("HTR_MODEL")
    if forced in _BUILDERS:
        return [forced]
    fams = []
    if _find_checkpoint(["enhanced_seed*.weights.h5", "ablation_*.weights.h5"]):
        fams.append("advanced")
    if _find_checkpoint(["trocr_*_seed*.weights.h5"]):
        fams.append("trocr")
    return fams


def get_model(family):
    if family in _CACHE:
        return _CACHE[family]
    lm = _BUILDERS[family]()
    _CACHE[family] = lm
    return lm


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
def _levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def char_error_rate(reference, hypothesis):
    return 100.0 * _levenshtein(reference, hypothesis) / max(len(reference), 1)


def transcribe(lm, pil_img, use_beam=False):
    if lm.kind == "ctc":
        x = prep_image_advanced(pil_img)[None, ...]
        logits = lm.model(x, training=False).numpy()[0]  # (T, C)
        if use_beam:
            beam = CustomCTCPrefixBeamSearch(
                idx_to_char=lm.tokenizer.idx2char, blank_idx=0,
                beam_width=10, length_penalty=0.6,
            )
            return beam.decode_sequence(logits)
        return lm.tokenizer.decode_ctc(np.argmax(logits, axis=-1))

    x = prep_image_trocr(pil_img)[None, ...]
    out = lm.model.generate(tf.constant(x), lm.tokenizer, max_length=lm.tokenizer.max_len)
    return out[0] if out else ""


def transcribe_image(family, pil_img, decode_mode, reference):
    """Gradio callback. Returns (text, cer, info_markdown)."""
    if pil_img is None:
        return "Please upload a handwritten text-line image.", "", ""
    if not TF_OK:
        return "", "", f"**TensorFlow unavailable:** `{TF_ERR}`\n\nInstall the runtime first: `pip install -r requirements.txt`"
    if not family:
        return "", "", "**No model selected / no checkpoints found.** See setup notes below."

    try:
        lm = get_model(family)
    except Exception as exc:
        return "", "", f"**Failed to load model `{family}`:** `{exc}`"

    use_beam = lm.kind == "ctc" and str(decode_mode).lower().startswith("beam")
    t0 = time.perf_counter()
    try:
        text = transcribe(lm, pil_img, use_beam=use_beam)
    except Exception as exc:
        return "", "", f"**Inference failed:** `{exc}`"
    latency_ms = (time.perf_counter() - t0) * 1000.0

    if not text:
        text = "(No text decoded)"

    cer_line = ""
    if reference and reference.strip():
        cer = char_error_rate(reference, text)
        cer_line = f"\n**CER vs. reference:** {cer:.2f}%"

    info = (
        f"**Model:** {lm.family}\n\n"
        f"**Checkpoint:** `{Path(lm.checkpoint).name}`\n\n"
        f"**Decoding:** {'Custom CTC beam search (width 10)' if use_beam else ('Autoregressive greedy' if lm.kind == 'seq2seq' else 'Greedy CTC')}\n\n"
        f"**Latency:** {latency_ms:.1f} ms"
        f"{cer_line}"
    )
    return text, (f"{char_error_rate(reference, text):.2f}" if cer_line else ""), info


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
def build_ui():
    fams = available_families()
    choices = [( _LABELS[f], f) for f in fams]
    default = choices[0][1] if choices else None

    with gr.Blocks(title="Handwritten Text Recognition") as demo:
        gr.Markdown(
            "# Handwritten Text Recognition\n"
            "Upload a **single handwritten text line**. The demo runs the team's "
            "**TensorFlow** models (Advanced Enhanced-HTR and TrOCR)."
        )

        if not TF_OK:
            gr.Markdown(f"**Setup required (TensorFlow):** `{TF_ERR}`")
        elif _DEP_ERR:
            gr.Markdown(f"**Setup required (dependencies):** `{_DEP_ERR}`")
        elif not fams:
            gr.Markdown(
                "**Setup required (checkpoints):** no `*.weights.h5` files were found in "
                "`checkpoints/`. Train a model first (see README) or set `HTR_CHECKPOINT`."
            )

        with gr.Row():
            with gr.Column(scale=3):
                image = gr.Image(type="pil", label="Handwritten line image")
                model_dd = gr.Dropdown(
                    choices=choices, value=default, label="Model",
                    info="Only families with a local checkpoint are listed.",
                )
                decode = gr.Radio(
                    choices=["Greedy CTC", "Beam search (custom, width 10)"],
                    value="Greedy CTC", label="Decoding (CTC models only)",
                )
                reference = gr.Textbox(
                    label="Reference transcription (optional)", lines=1,
                    placeholder="Paste ground truth to compute the single-line CER.",
                )
                run = gr.Button("Recognize", variant="primary")
            with gr.Column(scale=4):
                output = gr.Textbox(label="Recognized text", lines=4)
                cer_out = gr.Textbox(label="CER (%)", lines=1, interactive=False)
                info_out = gr.Markdown()

        run.click(
            transcribe_image,
            inputs=[model_dd, image, decode, reference],
            outputs=[output, cer_out, info_out],
        )
        gr.Markdown(
            "Note: CER/WER over the full locked test split are computed by the offline "
            "`src/evaluate.py` and `src/error_analysis.py` pipelines, not in this demo."
        )
    return demo


def main():
    if gr is None:
        sys.stderr.write(
            "Gradio is not installed. Install the demo dependencies:\n"
            "    pip install -r requirements.txt\n"
        )
        raise SystemExit(1)
    demo = build_ui()
    demo.launch(server_name=os.environ.get("HTR_HOST", "127.0.0.1"),
                server_port=int(os.environ.get("HTR_PORT", "7860")))


if __name__ == "__main__":
    main()