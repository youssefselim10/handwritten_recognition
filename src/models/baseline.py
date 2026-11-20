%%writefile src/models/baseline_tf.py
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from datasets import load_dataset
from PIL import Image


def load_charset(charset_path="data/charset.json"):
    with open(charset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "char_to_idx" in data:
        char_to_idx = data["char_to_idx"]
        idx_to_char = {int(v): k for k, v in char_to_idx.items()}
    elif isinstance(data, dict):
        char_to_idx = data
        idx_to_char = {int(v): k for k, v in char_to_idx.items()}
    else:
        idx_to_char = {i: ch for i, ch in enumerate(data)}
        char_to_idx = {ch: i for i, ch in enumerate(data)}
    return char_to_idx, idx_to_char


def preprocess_pil_image(pil_img, target_h=64, target_w=1024):
    img = pil_img.convert("L")
    w, h = img.size
    new_w = max(1, min(target_w, int(round(w * (target_h / float(h))))))
    img = img.resize((new_w, target_h), Image.Resampling.BILINEAR)

    canvas = Image.new("L", (target_w, target_h), color=255)
    canvas.paste(img, (0, 0))

    arr = np.asarray(canvas, dtype=np.float32)
    arr = (arr / 127.5) - 1.0  # Normalize to [-1, 1]
    return np.expand_dims(arr, axis=-1)  # (64, 1024, 1)


def build_tf_dataset(split_name, char_to_idx, batch_size=32, shuffle=False, augment=False):
    hf_ds = load_dataset("Teklia/IAM-line", split=split_name)

    images = []
    labels = []
    label_lengths = []

    for item in hf_ds:
        img_arr = preprocess_pil_image(item["image"])
        text = item["text"]
        encoded = [char_to_idx[c] for c in text if c in char_to_idx]
        if len(encoded) == 0:
            continue
        images.append(img_arr)
        labels.append(encoded)
        label_lengths.append(len(encoded))

    images = np.stack(images, axis=0)
    max_len = max(label_lengths)
    padded_labels = np.zeros((len(labels), max_len), dtype=np.int32)
    for i, seq in enumerate(labels):
        padded_labels[i, : len(seq)] = seq
    label_lengths = np.asarray(label_lengths, dtype=np.int32)

    ds = tf.data.Dataset.from_tensor_slices((images, padded_labels, label_lengths))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(images), reshuffle_each_iteration=True)

    if augment:
        def apply_aug(img, lbl, lbl_len):
            img = tf.image.random_brightness(img, max_delta=0.1)
            img = tf.image.random_contrast(img, lower=0.9, upper=1.1)
            img = tf.clip_by_value(img, -1.0, 1.0)
            return img, lbl, lbl_len
        ds = ds.map(apply_aug, num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def build_simple_cnn_baseline_tf(num_classes=80, input_shape=(64, 1024, 1)):
    inputs = layers.Input(shape=input_shape, name="image_input")

    # Block 1: (64, 1024, 1) -> (32, 512, 64)
    x = layers.Conv2D(64, kernel_size=3, padding="same", use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)

    # Block 2: (32, 512, 64) -> (16, 256, 128)
    x = layers.Conv2D(128, kernel_size=3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)

    # Block 3: (16, 256, 128) -> (4, 256, 256)
    x = layers.Conv2D(256, kernel_size=3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(256, kernel_size=3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(pool_size=(4, 1))(x)

    # Block 4: (4, 256, 256) -> (1, 256, 256)
    x = layers.Conv2D(256, kernel_size=3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(pool_size=(4, 1))(x)

    # Sequence projection: (B, 1, 256, 256) -> (B, 256, 256) -> (B, 256, 80)
    x = layers.Reshape((256, 256))(x)
    x = layers.Dropout(0.2)(x)
    logits = layers.Dense(num_classes, name="ctc_logits")(x)

    return models.Model(inputs=inputs, outputs=logits, name="SimpleCNNBaselineTF")

%%writefile src/train_tf.py
import os
import sys
import json
import time
import argparse
import numpy as np
import tensorflow as tf

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.models.baseline_tf import (
    load_charset,
    build_tf_dataset,
    build_simple_cnn_baseline_tf,
)
from src.evaluate import evaluate_predictions


def greedy_ctc_decode(logits_np, idx_to_char, blank_idx=0):
    preds = np.argmax(logits_np, axis=-1)
    decoded_texts = []
    for seq in preds:
        chars = []
        prev = None
        for idx in seq:
            idx = int(idx)
            if idx != blank_idx and idx != prev:
                chars.append(idx_to_char.get(idx, ""))
            prev = idx
        decoded_texts.append("".join(chars))
    return decoded_texts


def decode_ground_truth(labels_np, label_lengths_np, idx_to_char):
    refs = []
    for seq, length in zip(labels_np, label_lengths_np):
        chars = [idx_to_char.get(int(idx), "") for idx in seq[: int(length)]]
        refs.append("".join(chars))
    return refs


def ctc_loss_fn(logits, labels, label_lengths):
    batch_size = tf.shape(logits)[0]
    time_steps = tf.shape(logits)[1]
    logit_lengths = tf.fill([batch_size], time_steps)
    loss = tf.nn.ctc_loss(
        labels=labels,
        logits=logits,
        label_length=label_lengths,
        logit_length=logit_lengths,
        logits_time_major=False,
        blank_index=0,
    )
    return tf.reduce_mean(loss)


def evaluate_split(model, dataset, idx_to_char, measure_latency=False):
    all_refs, all_hyps = [], []
    total_time = 0.0
    total_samples = 0

    for imgs, lbls, lbl_lens in dataset:
        t0 = time.perf_counter()
        logits = model(imgs, training=False)
        if measure_latency:
            _ = logits.numpy()
            total_time += time.perf_counter() - t0
            total_samples += imgs.shape[0]

        hyps = greedy_ctc_decode(logits.numpy(), idx_to_char, blank_idx=0)
        refs = decode_ground_truth(lbls.numpy(), lbl_lens.numpy(), idx_to_char)
        all_hyps.extend(hyps)
        all_refs.extend(refs)

    metrics = evaluate_predictions(all_refs, all_hyps)
    if measure_latency and total_samples > 0:
        metrics["inference_time_ms_per_sample"] = round((total_time / total_samples) * 1000.0, 2)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--eval_test", action="store_true")
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(args.seed)
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("experiments", exist_ok=True)

    char_to_idx, idx_to_char = load_charset("data/charset.json")
    num_classes = len(char_to_idx)

    print("Loading IAM-line datasets into TensorFlow...")
    train_ds = build_tf_dataset("train", char_to_idx, batch_size=args.batch_size, shuffle=True, augment=args.augment)
    val_ds = build_tf_dataset("validation", char_to_idx, batch_size=args.batch_size, shuffle=False, augment=False)

    model = build_simple_cnn_baseline_tf(num_classes=num_classes)
    optimizer = tf.keras.optimizers.AdamW(learning_rate=args.lr, weight_decay=1e-4)

    @tf.function
    def train_step(imgs, lbls, lbl_lens):
        with tf.GradientTape() as tape:
            logits = model(imgs, training=True)
            loss = ctc_loss_fn(logits, lbls, lbl_lens)
        grads = tape.gradient(loss, model.trainable_variables)
        grads, _ = tf.clip_by_global_norm(grads, 5.0)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    aug_tag = "_aug" if args.augment else ""
    run_tag = f"baseline_tf_seed{args.seed}{aug_tag}"
    ckpt_path = f"checkpoints/{run_tag}.weights.h5"

    best_val_cer = float("inf")
    best_val_metrics = None
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        losses = []
        for imgs, lbls, lbl_lens in train_ds:
            loss = train_step(imgs, lbls, lbl_lens)
            losses.append(float(loss))

        val_metrics = evaluate_split(model, val_ds, idx_to_char)
        val_cer = val_metrics["CER (%)"]
        val_wer = val_metrics["WER (%)"]
        print(f"Epoch {epoch:02d}/{args.epochs} | Loss: {np.mean(losses):.4f} | Val CER: {val_cer}% | Val WER: {val_wer}%")

        if val_cer < best_val_cer:
            best_val_cer = val_cer
            best_val_metrics = val_metrics
            model.save_weights(ckpt_path)

    train_duration = round(time.time() - start_time, 2)
    params_count = int(model.count_params())
    model_size_mb = round((params_count * 4) / (1024 ** 2), 2)

    results = {
        "model": "SimpleCNNBaselineTF",
        "framework": "TensorFlow",
        "seed": args.seed,
        "augment": args.augment,
        "parameters": params_count,
        "model_size_mb": model_size_mb,
        "training_time_sec": train_duration,
        "best_val_metrics": best_val_metrics,
    }

    if args.eval_test:
        model.load_weights(ckpt_path)
        test_ds = build_tf_dataset("test", char_to_idx, batch_size=args.batch_size, shuffle=False, augment=False)
        test_metrics = evaluate_split(model, test_ds, idx_to_char, measure_latency=True)
        results["test_metrics"] = test_metrics
        print(f"[FINAL TEST] {run_tag} -> Test CER: {test_metrics['CER (%)']}% | Test WER: {test_metrics['WER (%)']}%")

    out_json = f"experiments/{run_tag}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {out_json}")


if __name__ == "__main__":
    main()

with open("src/models/baseline_tf.py", "r", encoding="utf-8") as f:
    code = f.read()

old_import = "from datasets import load_dataset"
new_import = """import sys, os
_orig_path = list(sys.path)
sys.path = [p for p in sys.path if os.path.basename(os.path.abspath(p)) != "src"]
from datasets import load_dataset
sys.path = _orig_path"""

code = code.replace(old_import, new_import, 1)
with open("src/models/baseline_tf.py", "w", encoding="utf-8") as f:
    f.write(code)

!python src/train_tf.py --seed 42 --epochs 15 --eval_test
!python src/train_tf.py --seed 123 --epochs 15 --eval_test
!python src/train_tf.py --seed 2026 --epochs 15 --eval_test
