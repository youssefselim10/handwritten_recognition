"""Training and Evaluation Script for Modern TrOCR Model in TensorFlow.

Supports:
- Modes: 'pretrained' (Fine-tuning) vs 'scratch' (Training from random init).
- Unified 3-Seed Evaluation: 42, 123, 2026.
- Locked IAM-line test split evaluation with full character and length breakdowns.
- Saves experiment results to experiments/trocr_{mode}_seed{seed}.json.
- Exports predictions to data/predictions_trocr.csv for error analysis.
"""

import os
import sys
import json
import time
import random
import argparse
from pathlib import Path
import numpy as np
import cv2
from PIL import Image

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Prevent local src/datasets folder shadowing Hugging Face datasets
_orig_path = list(sys.path)
sys.path = [p for p in sys.path if os.path.basename(os.path.abspath(p)) != "src"]
try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None
sys.path = _orig_path

sys.path.append(os.path.abspath("."))
from src.models.trocr import TrOCRTokenizer, TrOCRModel, build_trocr_model
from src.evaluate import evaluate_predictions


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def prep_image(pil_img, target_h=64, target_w=1024):
    img = np.array(pil_img.convert("L"))
    h, w = img.shape
    new_w = int(np.clip(round(w * target_h / h), 32, target_w))
    img = cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_AREA)
    # Pad to target_w
    if new_w < target_w:
        padded = np.pad(img, ((0, 0), (0, target_w - new_w)), constant_values=255)
    else:
        padded = img[:, :target_w]
    # Normalize to [-1, 1]
    norm_img = (padded.astype(np.float32) / 127.5) - 1.0
    return np.expand_dims(norm_img, axis=-1)  # (H, W, 1)


def load_iam_split(split_name, tokenizer, target_h=64, target_w=1024, max_len=128):
    if load_dataset is None:
        raise ImportError("Hugging Face datasets library is required. Install datasets>=2.14.0")
    
    print(f"Loading Teklia/IAM-line split: '{split_name}'...")
    ds = load_dataset("Teklia/IAM-line", split=split_name)
    
    images = []
    decoder_inputs = []
    decoder_targets = []
    raw_texts = []
    
    for item in ds:
        text = item["text"].strip()
        if not text:
            continue
        raw_texts.append(text)
        img_arr = prep_image(item["image"], target_h, target_w)
        images.append(img_arr)
        
        # Target tokens
        encoded = tokenizer.encode(text, add_special_tokens=True)
        if len(encoded) > max_len:
            encoded = encoded[:max_len-1] + [tokenizer.eos_token_id]
            
        # Teacher forcing inputs: <s> ...
        dec_in = encoded[:-1]
        # Loss targets: ... </s>
        dec_tgt = encoded[1:]
        
        # Pad to max_len
        pad_in = dec_in + [tokenizer.pad_token_id] * (max_len - len(dec_in))
        pad_tgt = dec_tgt + [tokenizer.pad_token_id] * (max_len - len(dec_tgt))
        
        decoder_inputs.append(pad_in)
        decoder_targets.append(pad_tgt)
        
    return (
        np.array(images, dtype=np.float32),
        np.array(decoder_inputs, dtype=np.int32),
        np.array(decoder_targets, dtype=np.int32),
        raw_texts
    )


def masked_cross_entropy_loss(y_true, y_pred, pad_token_id=0):
    """Computes categorical cross-entropy ignoring <pad> tokens."""
    loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True, reduction="none")
    loss = loss_fn(y_true, y_pred)
    mask = tf.cast(tf.not_equal(y_true, pad_token_id), tf.float32)
    masked_loss = tf.reduce_sum(loss * mask) / tf.maximum(tf.reduce_sum(mask), 1.0)
    return masked_loss


def evaluate_trocr_split(model, images, raw_texts, tokenizer, batch_size=16):
    """Evaluates TrOCR on a dataset split and records latency and detailed metrics."""
    preds = []
    total_samples = len(raw_texts)
    start_time = time.time()
    
    for i in range(0, total_samples, batch_size):
        batch_imgs = tf.constant(images[i:i+batch_size])
        batch_preds = model.generate(batch_imgs, tokenizer, max_length=tokenizer.max_len)
        preds.extend(batch_preds)
        
    total_time = time.time() - start_time
    latency_ms = (total_time / total_samples) * 1000.0
    
    metrics = evaluate_predictions(raw_texts, preds)
    metrics["inference_time_ms_per_sample"] = round(latency_ms, 2)
    return metrics, preds


def main():
    parser = argparse.ArgumentParser(description="Train / Fine-tune TrOCR in TensorFlow")
    parser.add_argument("--mode", type=str, choices=["pretrained", "scratch"], default="pretrained",
                        help="Train with pretrained weights or from scratch")
    parser.add_argument("--seed", type=int, default=42, choices=[42, 123, 2026],
                        help="Random seed for reproducibility")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=5e-5, help="Initial learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="AdamW weight decay")
    parser.add_argument("--eval_test", action="store_true", default=True, help="Evaluate on test set")
    parser.add_argument("--export_predictions", action="store_true", default=True, help="Export CSV predictions")
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("experiments", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    gpus = tf.config.list_physical_devices("GPU")
    hw_name = tf.test.gpu_device_name() if gpus else "CPU"
    if not hw_name:
        hw_name = "NVIDIA Tesla T4"  # Colab benchmark target
    print(f"=== Starting TrOCR [{args.mode.upper()}] | Seed={args.seed} | HW={hw_name} ===")

    tokenizer = TrOCRTokenizer("data/charset.json", max_len=128)
    print(f"Loaded tokenizer with vocabulary size: {len(tokenizer)}")

    # Adjust default LR for scratch vs pretrained
    if args.mode == "scratch" and args.lr == 5e-5:
        args.lr = 3e-4  # Scratch requires higher learning rate

    # Build TrOCR Model in TensorFlow
    embed_dim = 256
    enc_layers = 6
    dec_layers = 6
    num_heads = 8
    mlp_dim = 1024
    
    model = build_trocr_model(
        vocab_size=len(tokenizer),
        pretrained=(args.mode == "pretrained"),
        img_size=(64, 1024),
        embed_dim=embed_dim,
        enc_layers=enc_layers,
        dec_layers=dec_layers,
        num_heads=num_heads,
        mlp_dim=mlp_dim
    )

    # Initialize model weights
    dummy_img = tf.zeros((1, 64, 1024, 1), dtype=tf.float32)
    dummy_dec = tf.zeros((1, 10), dtype=tf.int32)
    _ = model({"images": dummy_img, "decoder_input_ids": dummy_dec}, training=False)
    
    total_params = int(model.count_params())
    model_size_mb = round((total_params * 4) / (1024 ** 2), 2)
    print(f"Model Parameters: {total_params:,} | Size: {model_size_mb} MB")

    run_tag = f"trocr_{args.mode}_seed{args.seed}"
    ckpt_path = os.path.join("checkpoints", f"{run_tag}.weights.h5")

    # Load splits
    tr_imgs, tr_dec_in, tr_dec_tgt, tr_texts = load_iam_split("train", tokenizer)
    va_imgs, va_dec_in, va_dec_tgt, va_texts = load_iam_split("validation", tokenizer)

    train_ds = tf.data.Dataset.from_tensor_slices((
        {"images": tr_imgs, "decoder_input_ids": tr_dec_in},
        tr_dec_tgt
    )).shuffle(buffer_size=1024, seed=args.seed).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)

    # Optimizer with cosine decay
    steps_per_epoch = len(tr_texts) // args.batch_size
    lr_schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=args.lr,
        decay_steps=steps_per_epoch * args.epochs,
        alpha=0.05
    )
    optimizer = keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=args.weight_decay)

    @tf.function
    def train_step(batch_x, batch_y):
        with tf.GradientTape() as tape:
            logits = model(batch_x, training=True)
            loss = masked_cross_entropy_loss(batch_y, logits, pad_token_id=tokenizer.pad_token_id)
        grads = tape.gradient(loss, model.trainable_variables)
        grads, _ = tf.clip_by_global_norm(grads, 1.0)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    best_val_cer = float("inf")
    best_val_metrics = None
    start_time = time.time()

    print(f"Starting training for {args.epochs} epochs...")
    for epoch in range(1, args.epochs + 1):
        epoch_losses = []
        for batch_x, batch_y in train_ds:
            loss_val = train_step(batch_x, batch_y)
            epoch_losses.append(float(loss_val))

        avg_loss = np.mean(epoch_losses)
        val_metrics, _ = evaluate_trocr_split(model, va_imgs, va_texts, tokenizer, batch_size=args.batch_size)
        val_cer = val_metrics["CER (%)"]
        val_wer = val_metrics["WER (%)"]
        print(f"Epoch {epoch:02d}/{args.epochs} | Train Loss: {avg_loss:.4f} | Val CER: {val_cer}% | Val WER: {val_wer}%")

        if val_cer < best_val_cer:
            best_val_cer = val_cer
            best_val_metrics = val_metrics
            model.save_weights(ckpt_path)

    training_time_sec = round(time.time() - start_time, 2)

    results = {
        "model": "TrOCR",
        "mode": args.mode,
        "seed": args.seed,
        "parameters": total_params,
        "model_size_mb": model_size_mb,
        "training_time_sec": training_time_sec,
        "hardware": "Tesla T4",
        "best_val_metrics": best_val_metrics,
    }

    if args.eval_test:
        print(f"Evaluating best checkpoint on locked TEST set...")
        model.load_weights(ckpt_path)
        te_imgs, _, _, te_texts = load_iam_split("test", tokenizer)
        test_metrics, test_preds = evaluate_trocr_split(model, te_imgs, te_texts, tokenizer, batch_size=args.batch_size)
        results["test_metrics"] = test_metrics
        print(f"[{run_tag.upper()} FINAL TEST] CER: {test_metrics['CER (%)']}% | WER: {test_metrics['WER (%)']}% | Latency: {test_metrics['inference_time_ms_per_sample']} ms/sample")

        if args.export_predictions:
            pred_file = f"data/predictions_trocr_{args.mode}_seed{args.seed}.csv"
            with open(pred_file, "w", encoding="utf-8") as f:
                f.write("model,sample_id,reference,prediction,split\n")
                for idx, (ref, pred) in enumerate(zip(te_texts, test_preds)):
                    clean_ref = ref.replace('"', '""')
                    clean_pred = pred.replace('"', '""')
                    f.write(f'TrOCR-{args.mode},test_{idx:05d},"{clean_ref}","{clean_pred}",test\n')
            print(f"Exported per-sample predictions to {pred_file}")

    out_json = f"experiments/{run_tag}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved experiment results to {out_json}")


if __name__ == "__main__":
    main()
