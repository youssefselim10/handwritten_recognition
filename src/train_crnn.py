import os
import sys
import time
import json
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.append(os.path.abspath("."))
from src.datasets.iam_dataset import IAMLineDataset, iam_collate_fn
from src.models.crnn import CRNN
from src.evaluate import evaluate_predictions


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


@torch.no_grad()
def evaluate_split(model, loader, tokenizer, device):
    model.eval()
    all_preds, all_refs = [], []
    start_inf = time.time()

    for batch in loader:
        images = batch["images"].to(device)
        log_probs = model(images)  # [T, B, C]
        pred_indices = log_probs.argmax(dim=-1).permute(1, 0).cpu().tolist()
        for seq in pred_indices:
            all_preds.append(tokenizer.decode_ctc(seq))
        all_refs.extend(batch["texts"])

    inf_time_total = time.time() - start_inf
    inf_time_ms_per_sample = (inf_time_total / len(all_refs)) * 1000.0
    metrics = evaluate_predictions(all_refs, all_preds)
    metrics["inference_time_ms_per_sample"] = round(inf_time_ms_per_sample, 2)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden_size", type=int, default=256)
    parser.add_argument("--eval_test", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hw_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Running CRNN | Seed={args.seed} | Hidden={args.hidden_size} | LR={args.lr} | Device={hw_name}")

    train_ds = IAMLineDataset(split="train", use_augmentation=True)
    val_ds = IAMLineDataset(split="validation", use_augmentation=False)
    tokenizer = train_ds.tokenizer

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, collate_fn=iam_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=iam_collate_fn)

    model = CRNN(num_classes=len(tokenizer), hidden_size=args.hidden_size).to(device)
    param_count = sum(p.numel() for p in model.parameters())

    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("experiments", exist_ok=True)
    lr_str = str(args.lr).replace(".", "p")
    run_tag = f"crnn_seed{args.seed}_hs{args.hidden_size}_lr{lr_str}"
    ckpt_path = os.path.join("checkpoints", f"{run_tag}.pth")

    best_val_cer = float("inf")
    best_val_metrics = None
    start_train = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            images = batch["images"].to(device)
            targets = batch["targets"].to(device)
            target_lengths = batch["target_lengths"].to(device)

            optimizer.zero_grad()
            log_probs = model(images)  # [T, B, C]
            T_len, B_len, _ = log_probs.shape
            input_lengths = torch.full(size=(B_len,), fill_value=T_len, dtype=torch.long, device=device)

            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        val_metrics = evaluate_split(model, val_loader, tokenizer, device)
        scheduler.step(val_metrics["CER (%)"])
        print(f"Epoch {epoch:02d}/{args.epochs} | Loss: {avg_loss:.4f} | Val CER: {val_metrics['CER (%)']}% | Val WER: {val_metrics['WER (%)']}%")

        if val_metrics["CER (%)"] < best_val_cer:
            best_val_cer = val_metrics["CER (%)"]
            best_val_metrics = val_metrics
            torch.save(model.state_dict(), ckpt_path)

    train_time_sec = round(time.time() - start_train, 2)
    model_size_mb = round(os.path.getsize(ckpt_path) / (1024 * 1024), 2)

    results = {
        "model": "CRNN",
        "seed": args.seed,
        "hidden_size": args.hidden_size,
        "lr": args.lr,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "parameters": param_count,
        "model_size_mb": model_size_mb,
        "training_time_sec": train_time_sec,
        "hardware": hw_name,
        "best_val_metrics": best_val_metrics,
    }

    if args.eval_test:
        test_ds = IAMLineDataset(split="test", use_augmentation=False)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=iam_collate_fn)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        results["test_metrics"] = evaluate_split(model, test_loader, tokenizer, device)
        print(f"\n[FINAL TEST] {run_tag} -> Test CER: {results['test_metrics']['CER (%)']}% | Test WER: {results['test_metrics']['WER (%)']}%")

    res_path = os.path.join("experiments", f"{run_tag}.json")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {res_path}")


if __name__ == "__main__":
    main()
