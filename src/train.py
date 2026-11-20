"""Unified Training Dispatcher for Handwritten Text Recognition.

Dispatches training to:
- TrOCR (Modern Model - Pretrained or Scratch)
- TF-CRNN (Classic Model)
- SimpleCNNBaseline (Baseline Model)
"""

import os
import sys
import argparse
import subprocess

def main():
    parser = argparse.ArgumentParser(description="Unified Trainer Entrypoint")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML")
    parser.add_argument("--model", type=str, choices=["trocr", "crnn", "baseline", "advanced"], default="trocr")
    parser.add_argument("--mode", type=str, choices=["pretrained", "scratch"], default="pretrained")
    parser.add_argument("--ablation", type=str, default="none")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--eval_test", action="store_true", default=True)
    args, unknown = parser.parse_known_args()

    # If config file specified, parse simple yaml
    if args.config:
        print(f"Loading configuration from {args.config}...")
        cfg = args.config.lower()
        if "scratch" in cfg:
            args.mode = "scratch"
            args.lr = 3e-4
        if "crnn" in cfg:
            args.model = "crnn"
        elif "baseline" in cfg:
            args.model = "baseline"
        elif "advanced" in cfg or "enhanced" in cfg or "ablation" in cfg:
            args.model = "advanced"
            if "no_attention" in cfg:
                args.ablation = "no_attention"
            elif "no_augmentation" in cfg:
                args.ablation = "no_augmentation"
            elif "greedy" in cfg:
                args.ablation = "greedy_only"
            elif "no_bilstm" in cfg:
                args.ablation = "no_bilstm"
        else:
            args.model = "trocr"

    print(f"Dispatched model: {args.model} | Mode: {args.mode} | Ablation: {args.ablation} | Seed: {args.seed}")

    if args.model == "advanced":
        cmd = [
            sys.executable, "src/train_advanced.py",
            "--seed", str(args.seed),
            "--ablation", args.ablation,
            "--epochs", str(args.epochs if args.epochs != 15 else 20),
            "--batch_size", str(args.batch_size if args.batch_size != 16 else 32),
        ]
        if args.eval_test:
            cmd.append("--eval_test")
        subprocess.run(cmd, check=True)
    elif args.model == "trocr":
        cmd = [
            sys.executable, "src/train_trocr.py",
            "--mode", args.mode,
            "--seed", str(args.seed),
            "--epochs", str(args.epochs),
            "--batch_size", str(args.batch_size),
            "--lr", str(args.lr)
        ]
        if args.eval_test:
            cmd.append("--eval_test")
        subprocess.run(cmd, check=True)
    elif args.model == "crnn":
        cmd = [
            sys.executable, "src/train_crnn.py",
            "--seed", str(args.seed),
            "--epochs", str(args.epochs),
        ]
        if args.eval_test:
            cmd.append("--eval_test")
        subprocess.run(cmd, check=True)
    elif args.model == "baseline":
        cmd = [
            sys.executable, "src/models/baseline.py",
            "--seed", str(args.seed),
            "--epochs", str(args.epochs),
        ]
        if args.eval_test:
            cmd.append("--eval_test")
        subprocess.run(cmd, check=True)

if __name__ == "__main__":
    main()
