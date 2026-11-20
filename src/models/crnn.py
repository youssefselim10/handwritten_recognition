%%writefile src/models/tf_crnn.py
import os
import sys
import json
import time
import random
import argparse
import numpy as np
import cv2
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import jiwer

# تجنب تعارض اسم فولدر src/datasets مع مكتبة datasets
_orig_path = list(sys.path)
sys.path = [p for p in sys.path if os.path.basename(os.path.abspath(p)) != "src"]
from datasets import load_dataset
sys.path = _orig_path

sys.path.append(os.path.abspath("."))
try:
    from src.evaluate import evaluate_predictions
except Exception:
    def evaluate_predictions(refs, preds):
        return {
            "CER (%)": round(jiwer.cer(refs, preds) * 100, 2),
            "WER (%)": round(jiwer.wer(refs, preds) * 100, 2),
        }

TIME_REDUCTION = 4
MAX_W = 1024


class CharsetTokenizer:
    def __init__(self, path="data/charset.json"):
        with open(path, "r", encoding="utf-8") as f:
            self.charset = json.load(f)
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

    def decode_ids(self, seq):
        return "".join(self.idx2char.get(int(i), "") for i in seq)

    def __len__(self):
        return len(self.charset)


def prep_image(pil_img, H):
    img = np.array(pil_img.convert("L"))
    h, w = img.shape
    new_w = int(np.clip(round(w * H / h), 32, MAX_W))
    img = cv2.resize(img, (new_w, H), interpolation=cv2.INTER_AREA)
    return 255 - img


def pad_fixed(img):
    w = img.shape[1]
    if w < MAX_W:
        return np.pad(img, ((0, 0), (0, MAX_W - w)))
    return img[:, :MAX_W]


def augment(img):
    h, w = img.shape
    nw = int(np.clip(w * random.uniform(0.85, 1.15), 32, MAX_W))
    img = cv2.resize(img, (nw, h), interpolation=cv2.INTER_LINEAR)
    h, w = img.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-2, 2), 1.0)
    shear = random.uniform(-0.2, 0.2)
    M[0, 1] += shear
    M[0, 2] += -shear * h / 2 + random.uniform(-3, 3)
    M[1, 2] += random.uniform(-2, 2)
    img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    r = random.random()
    k = np.ones((2, 2), np.uint8)
    if r < 0.15:
        img = cv2.dilate(img, k)
    elif r < 0.30:
        img = cv2.erode(img, k)
    f = img.astype(np.float32) * random.uniform(0.75, 1.1)
    if random.random() < 0.3:
        f += np.random.normal(0, 6, f.shape)
    return np.clip(f, 0, 255).astype(np.uint8)


def make_ds(images, texts, tok, H, batch_size, train, max_lbl_len=128):
    labels = [np.array(tok.encode(t)[:max_lbl_len], np.int32) for t in texts]

    def gen():
        idx = np.arange(len(images))
        if train:
            np.random.shuffle(idx)
        for i in idx:
            img = images[i]
            if train:
                img = augment(img)
            img = pad_fixed(img)
            x = (img.astype(np.float32) / 255.0).T[..., None]  # ثابت: [1024, H, 1]
            yield x, labels[i], np.int32(MAX_W), np.int32(len(labels[i]))

    sig = (
        tf.TensorSpec((MAX_W, H, 1), tf.float32),
        tf.TensorSpec((None,), tf.int32),
        tf.TensorSpec((), tf.int32),
        tf.TensorSpec((), tf.int32),
    )
    ds = tf.data.Dataset.from_generator(gen, output_signature=sig)
    ds = ds.padded_batch(batch_size, padded_shapes=([MAX_W, H, 1], [max_lbl_len], [], []))
    return ds.prefetch(tf.data.AUTOTUNE)


def conv_block(x, filters, pool=None):
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    if pool is not None:
        x = layers.MaxPool2D(pool, pool)(x)
    return x


def build_model(H, num_classes, hidden=256, dropout=0.25):
    assert H % 16 == 0, "height must be divisible by 16"
    inp = keras.Input((MAX_W, H, 1))
    x = conv_block(inp, 64, (2, 2))
    x = conv_block(x, 128, (2, 2))
    x = conv_block(x, 256)
    x = conv_block(x, 256, (1, 2))
    x = conv_block(x, 384)
    x = conv_block(x, 384, (1, 2))
    x = layers.Dropout(dropout)(x)
    x = layers.Reshape((MAX_W // TIME_REDUCTION, (H // 16) * 384))(x)
    for _ in range(3):
        x = layers.Bidirectional(layers.LSTM(hidden, return_sequences=True))(x)
        x = layers.Dropout(dropout)(x)
    out = layers.Dense(num_classes, dtype="float32")(x)
    return keras.Model(inp, out)


def ctc_loss_fn(logits, labels, logit_len, label_len):
    loss = tf.nn.ctc_loss(
        labels=labels, logits=logits, label_length=label_len,
        logit_length=logit_len, logits_time_major=False, blank_index=0,
    )
    loss = tf.where(tf.math.is_finite(loss), loss, tf.zeros_like(loss))
    return tf.reduce_mean(loss / tf.cast(tf.maximum(label_len, 1), tf.float32))


def beam_decode(logits, logit_len, tok, beam_width):
    rolled = tf.concat([logits[..., 1:], logits[..., :1]], axis=-1)
    tm = tf.transpose(rolled, [1, 0, 2])
    dec, _ = tf.nn.ctc_beam_search_decoder(tm, logit_len, beam_width=beam_width, top_paths=1)
    dense = tf.sparse.to_dense(dec[0], default_value=-1).numpy()
    return [tok.decode_ids([i + 1 for i in row if i >= 0]) for row in dense]


def predict(model, ds, tok, beam=1):
    preds = []
    t0 = time.time()
    n = 0
    for x, y, wl, ll in ds:
        logits = model(x, training=False)
        logit_len = wl // TIME_REDUCTION
        if beam <= 1:
            ids = tf.argmax(logits, -1).numpy()
            for seq, L in zip(ids, logit_len.numpy()):
                preds.append(tok.decode_ctc(seq[:L].tolist()))
        else:
            preds.extend(beam_decode(logits, logit_len, tok, beam))
        n += x.shape[0]
    return preds, (time.time() - t0) / max(n, 1) * 1000.0


def evaluate_split(model, ds, refs, tok, beam=1):
    preds, ms = predict(model, ds, tok, beam)
    m = evaluate_predictions(refs, preds)
    m["inference_time_ms_per_sample"] = round(ms, 2)
    return m


def lr_at(step, total, warmup, base):
    if step < warmup:
        return base * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return base * (0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * p)))


def load_split(split, H):
    ds = load_dataset("Teklia/IAM-line", split=split)
    imgs = [prep_image(s["image"], H) for s in ds]
    texts = [s["text"] for s in ds]
    return imgs, texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden_size", type=int, default=256)
    ap.add_argument("--height", type=int, default=64)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--beam", type=int, default=10)
    ap.add_argument("--eval_test", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); tf.random.set_seed(args.seed)
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    gpus = tf.config.list_physical_devices("GPU")
    hw = "GPU" if gpus else "CPU"
    print(f"TF CRNN | seed={args.seed} hidden={args.hidden_size} lr={args.lr} H={args.height} device={hw}")

    tok = CharsetTokenizer()
    tr_imgs, tr_txt = load_split("train", args.height)
    va_imgs, va_txt = load_split("validation", args.height)
    train_ds = make_ds(tr_imgs, tr_txt, tok, args.height, args.batch_size, train=True)
    val_ds = make_ds(va_imgs, va_txt, tok, args.height, args.batch_size, train=False)

    model = build_model(args.height, len(tok), args.hidden_size)
    params = model.count_params()
    print("Parameters:", params)
    opt = keras.optimizers.AdamW(learning_rate=args.lr, weight_decay=1e-4)

    @tf.function
    def train_step(x, y, wl, ll):
        with tf.GradientTape() as tape:
            logits = model(x, training=True)
            loss = ctc_loss_fn(logits, y, wl // TIME_REDUCTION, ll)
        grads = tape.gradient(loss, model.trainable_variables)
        grads, _ = tf.clip_by_global_norm(grads, 5.0)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("experiments", exist_ok=True)
    tag = f"tfcrnn_seed{args.seed}_hs{args.hidden_size}_lr{str(args.lr).replace('.', 'p')}_h{args.height}"
    ckpt = os.path.join("checkpoints", tag + ".weights.h5")

    steps_per_epoch = int(np.ceil(len(tr_imgs) / args.batch_size))
    total_steps = steps_per_epoch * args.epochs
    warmup = steps_per_epoch * 2
    step, best_cer, best_val, bad = 0, float("inf"), None, 0
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        tot, n = 0.0, 0
        ep_t0 = time.time()
        for x, y, wl, ll in train_ds:
            opt.learning_rate.assign(lr_at(step, total_steps, warmup, args.lr))
            tot += float(train_step(x, y, wl, ll)); n += 1; step += 1
            if epoch == 1 and n % 50 == 0:
                print(f"  [Epoch 1 progress] step {n}/{steps_per_epoch} ({time.time() - ep_t0:.1f}s)")
        val = evaluate_split(model, val_ds, va_txt, tok, beam=1)
        print(f"Epoch {epoch:02d}/{args.epochs} ({time.time() - ep_t0:.1f}s) | Loss {tot / n:.4f} | "
              f"Val CER {val['CER (%)']}% | Val WER {val['WER (%)']}%")
        if val["CER (%)"] < best_cer:
            best_cer, best_val, bad = val["CER (%)"], val, 0
            model.save_weights(ckpt)
        else:
            bad += 1
            if bad >= args.patience:
                print("Early stopping.")
                break

    results = {
        "model": "TF-CRNN", "seed": args.seed, "hidden_size": args.hidden_size, "lr": args.lr,
        "height": args.height, "epochs_run": epoch, "batch_size": args.batch_size,
        "parameters": int(params), "model_size_mb": round(os.path.getsize(ckpt) / 2**20, 2),
        "training_time_sec": round(time.time() - t_start, 2), "hardware": hw,
        "best_val_metrics": best_val,
    }

    if args.eval_test:
        te_imgs, te_txt = load_split("test", args.height)
        test_ds = make_ds(te_imgs, te_txt, tok, args.height, args.batch_size, train=False)
        model.load_weights(ckpt)
        results["test_metrics_greedy"] = evaluate_split(model, test_ds, te_txt, tok, beam=1)
        results["test_metrics_beam"] = evaluate_split(model, test_ds, te_txt, tok, beam=args.beam)
        for k in ("greedy", "beam"):
            m = results[f"test_metrics_{k}"]
            print(f"[FINAL TEST - {k}] {tag} -> CER {m['CER (%)']}% | WER {m['WER (%)']}%")

    path = os.path.join("experiments", tag + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("Saved results to", path)


if __name__ == "__main__":
    main()

!python src/models/tf_crnn.py --seed 42 --epochs 15 --eval_test
!python src/models/tf_crnn.py --seed 123 --epochs 15 --eval_test
!python src/models/tf_crnn.py --seed 2026 --epochs 15 --eval_test
