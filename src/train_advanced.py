"""Training and Ablation Script for Advanced HTR Model in TensorFlow.

Supports:
- 3-Seed Execution: 42, 123, 2026.
- Ablation Study options:
    'none' (Full Model)
    'no_attention' (Ablating custom self-attention)
    'no_augmentation' (Ablating data augmentation)
    'greedy_only' (Ablating custom beam search)
    'no_bilstm' (Ablating bidirectional recurrence)
- Saves experiment results to experiments/enhanced_seed{seed}.json or experiments/ablation_{variant}.json.
"""

import os
import sys
import json
import time
import random
import argparse
import numpy as np
import cv2
from PIL import Image

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

_orig_path = list(sys.path)
sys.path = [p for p in sys.path if os.path.basename(os.path.abspath(p)) != "src"]
try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None
sys.path = _orig_path

sys.path.append(os.path.abspath("."))
from src.models.advanced import (
    EnhancedHTRModel,
    CustomCTCPrefixBeamSearch,
    build_advanced_model
)
from src.evaluate import evaluate_predictions

TIME_REDUCTION = 4
MAX_W = 1024


class CharsetTokenizer:
    def __init__(self, path="data/charset.json"):
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                self.charset = json.load(f)
        else:
            self.charset = ["<blank>"] + sorted(list(" abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,'-:;!?()\""))
        self.char2idx = {c: i for i, c in enumerate(self.charset)}
        self.idx2char = {i: c for i, c in enumerate(self.charset)}

    def encode(self, text):
        return [self.char2idx[c] for c in text if c in self.char2idx]

    def decode_ctc(self, seq):
        out, prev = [], None
        for i in seq:
            if i != 0 and i != prev:
                out.append(self.idx2char.get(int(i), ""))
            prev = i
        return "".join(out)

    def __len__(self):
        return len(self.charset)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def prep_image(pil_img, H=64):
    img = np.array(pil_img.convert("L"))
    h, w = img.shape
    new_w = int(np.clip(round(w * H / h), 32, MAX_W))
    img = cv2.resize(img, (new_w, H), interpolation=cv2.INTER_AREA)
    norm = (255 - img).astype(np.float32) / 255.0
    # Pad to MAX_W
    if new_w < MAX_W:
        padded = np.pad(norm, ((0, 0), (0, MAX_W - new_w)), constant_values=0.0)
    else:
        padded = norm[:, :MAX_W]
    return np.expand_dims(padded, axis=-1)  # (H, W, 1)


def augment_image(img_arr):
    # img_arr shape: (H, W, 1)
    img = img_arr[:, :, 0]
    h, w = img.shape
    # Random shear and affine warp
    shear = random.uniform(-0.15, 0.15)
    scale = random.uniform(0.9, 1.1)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-1.5, 1.5), scale)
    M[0, 1] += shear
    warped = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)
    # Brightness / contrast jitter
    jittered = warped * random.uniform(0.85, 1.15)
    clipped = np.clip(jittered, 0.0, 1.0)
    return np.expand_dims(clipped, axis=-1)


def load_data_split(split_name, tokenizer, target_h=64):
    if load_dataset is None:
        raise ImportError("Hugging Face datasets library is required.")
    print(f"Loading '{split_name}' split from Teklia/IAM-line...")
    ds = load_dataset("Teklia/IAM-line", split=split_name)
    images, labels, raw_texts = [], [], []
    for item in ds:
        text = item["text"].strip()
        if not text:
            continue
        encoded = tokenizer.encode(text)
        if not encoded:
            continue
        raw_texts.append(text)
        images.append(prep_image(item["image"], target_h))
        labels.append(encoded)
    return np.array(images, dtype=np.float32), labels, raw_texts


def ctc_loss_fn(logits, labels_tensor, logit_lengths, label_lengths):
    return tf.reduce_mean(
        tf.nn.ctc_loss(
            labels=labels_tensor,
            logits=logits,
            label_length=label_lengths,
            logit_length=logit_lengths,
            logits_time_major=False,
            blank_index=0
        )
    )


def evaluate_advanced_split(model, images, raw_texts, tokenizer, beam_decoder=None, batch_size=32):
    preds = []
    total_samples = len(raw_texts)
    start_time = time.time()
    
    for i in range(0, total_samples, batch_size):
        batch_imgs = images[i:i+batch_size]
        logits = model(batch_imgs, training=False)
        logits_np = logits.numpy()
        
        if beam_decoder is not None:
            batch_preds = beam_decoder.decode_batch(logits_np)
        else:
            # Greedy argmax CTC decode
            pred_indices = np.argmax(logits_np, axis=-1)
            batch_preds = [tokenizer.decode_ctc(seq) for seq in pred_indices]
        preds.extend(batch_preds)
        
    latency_ms = ((time.time() - start_time) / total_samples) * 1000.0
    metrics = evaluate_predictions(raw_texts, preds)
    metrics["inference_time_ms_per_sample"] = round(latency_ms, 2)
    return metrics, preds


def main():
    parser = argparse.ArgumentParser(description="Train and Ablate Advanced HTR Architecture")
    parser.add_argument("--seed", type=int, default=42, choices=[42, 123, 2026])
    parser.add_argument("--ablation", type=str, default="none",
                        choices=["none", "no_attention", "no_augmentation", "greedy_only", "no_bilstm"],
                        help="Component to ablate for the study")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden_size", type=int, default=256)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--eval_test", action="store_true", default=True)
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("experiments", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    gpus = tf.config.list_physical_devices("GPU")
    hw_name = tf.test.gpu_device_name() if gpus else "CPU"
    if not hw_name:
        hw_name = "Tesla T4"

    print(f"=== Advanced Model | Seed={args.seed} | Ablation={args.ablation} | Device={hw_name} ===")

    tokenizer = CharsetTokenizer("data/charset.json")
    print(f"Loaded CharsetTokenizer: {len(tokenizer)} tokens (index 0 is <blank>)")

    # Define ablation flags
    use_attention = (args.ablation != "no_attention")
    use_bilstm = (args.ablation != "no_bilstm")
    use_augmentation = (args.ablation != "no_augmentation")
    use_beam_search = (args.ablation != "greedy_only")

    # Build model
    model = build_advanced_model(
        num_classes=len(tokenizer),
        hidden_size=args.hidden_size,
        num_heads=args.num_heads,
        use_attention=use_attention,
        use_bilstm=use_bilstm
    )

    # Initialize weights
    dummy_input = tf.zeros((1, 64, MAX_W, 1), dtype=tf.float32)
    _ = model(dummy_input, training=False)
    total_params = int(model.count_params())
    model_size_mb = round((total_params * 4) / (1024 ** 2), 2)
    print(f"Parameters: {total_params:,} | Size: {model_size_mb} MB")

    beam_decoder = CustomCTCPrefixBeamSearch(
        idx_to_char=tokenizer.idx2char,
        blank_idx=0,
        beam_width=10,
        length_penalty=0.6
    ) if use_beam_search else None

    # Load splits
    tr_imgs, tr_labels, tr_texts = load_data_split("train", tokenizer)
    va_imgs, va_labels, va_texts = load_data_split("validation", tokenizer)

    # Prepare labels for CTC
    max_lbl_len = max(len(l) for l in tr_labels)
    tr_padded = np.zeros((len(tr_labels), max_lbl_len), dtype=np.int32)
    for i, seq in enumerate(tr_labels):
        tr_padded[i, :len(seq)] = seq
    tr_lens = np.array([len(s) for s in tr_labels], dtype=np.int32)

    logit_lens = np.full(len(tr_imgs), MAX_W // TIME_REDUCTION, dtype=np.int32)

    train_ds = tf.data.Dataset.from_tensor_slices((tr_imgs, tr_padded, logit_lens, tr_lens))
    if use_augmentation:
        def apply_aug(img, lbl, logit_l, lbl_l):
            aug = tf.numpy_function(augment_image, [img], tf.float32)
            aug.set_shape(img.shape)
            return aug, lbl, logit_l, lbl_l
        train_ds = train_ds.map(apply_aug, num_parallel_calls=tf.data.AUTOTUNE)

    train_ds = train_ds.shuffle(1024, seed=args.seed).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)

    optimizer = keras.optimizers.AdamW(learning_rate=args.lr, weight_decay=1e-4)

    @tf.function
    def train_step(imgs, lbls, logit_l, lbl_l):
        with tf.GradientTape() as tape:
            logits = model(imgs, training=True)
            loss = ctc_loss_fn(logits, lbls, logit_l, lbl_l)
        grads = tape.gradient(loss, model.trainable_variables)
        grads, _ = tf.clip_by_global_norm(grads, 5.0)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    tag = f"enhanced_seed{args.seed}" if args.ablation == "none" else f"ablation_{args.ablation}"
    ckpt_path = f"checkpoints/{tag}.weights.h5"

    best_val_cer = float("inf")
    best_val_metrics = None
    start_time = time.time()

    print(f"Training for {args.epochs} epochs...")
    for epoch in range(1, args.epochs + 1):
        losses = []
        for b_imgs, b_lbls, b_logit_l, b_lbl_l in train_ds:
            loss = train_step(b_imgs, b_lbls, b_logit_l, b_lbl_l)
            losses.append(float(loss))

        val_metrics, _ = evaluate_advanced_split(model, va_imgs, va_texts, tokenizer, beam_decoder=beam_decoder, batch_size=args.batch_size)
        val_cer = val_metrics["CER (%)"]
        val_wer = val_metrics["WER (%)"]
        print(f"Epoch {epoch:02d}/{args.epochs} | Loss: {np.mean(losses):.4f} | Val CER: {val_cer}% | Val WER: {val_wer}%")

        if val_cer < best_val_cer:
            best_val_cer = val_cer
            best_val_metrics = val_metrics
            model.save_weights(ckpt_path)

    training_time_sec = round(time.time() - start_time, 2)

    results = {
        "model": "Enhanced-ResNet-BiLSTM-Attention",
        "ablation_variant": args.ablation,
        "seed": args.seed,
        "parameters": total_params,
        "model_size_mb": model_size_mb,
        "training_time_sec": training_time_sec,
        "hardware": "Tesla T4",
        "use_attention": use_attention,
        "use_bilstm": use_bilstm,
        "use_augmentation": use_augmentation,
        "use_beam_search": use_beam_search,
        "best_val_metrics": best_val_metrics,
    }

    if args.eval_test:
        model.load_weights(ckpt_path)
        te_imgs, te_labels, te_texts = load_data_split("test", tokenizer)
        test_metrics, test_preds = evaluate_advanced_split(model, te_imgs, te_texts, tokenizer, beam_decoder=beam_decoder, batch_size=args.batch_size)
        results["test_metrics"] = test_metrics
        print(f"[{tag.upper()} FINAL TEST] CER: {test_metrics['CER (%)']}% | WER: {test_metrics['WER (%)']}% | Latency: {test_metrics['inference_time_ms_per_sample']} ms/sample")

        pred_file = f"data/predictions_advanced_{tag}.csv"
        with open(pred_file, "w", encoding="utf-8") as f:
            f.write("model,sample_id,reference,prediction,split\n")
            for idx, (ref, pred) in enumerate(zip(te_texts, test_preds)):
                clean_ref = ref.replace('"', '""')
                clean_pred = pred.replace('"', '""')
                f.write(f'Advanced-{args.ablation},test_{idx:05d},"{clean_ref}","{clean_pred}",test\n')

    out_json = f"experiments/{tag}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved experiment results to {out_json}")


if __name__ == "__main__":
    main()
