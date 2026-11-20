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
    parser.add_argument("--model", type=str, choices=["trocr", "crnn", "baseline"], default="trocr")
    parser.add_argument("--mode", type=str, choices=["pretrained", "scratch"], default="pretrained")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--eval_test", action="store_true", default=True)
    args, unknown = parser.parse_known_args()

    # If config file specified, parse simple yaml
    if args.config:
        print(f"Loading configuration from {args.config}...")
        if "scratch" in args.config.lower():
            args.mode = "scratch"
            args.lr = 3e-4
        if "crnn" in args.config.lower():
            args.model = "crnn"
        elif "baseline" in args.config.lower():
            args.model = "baseline"
        else:
            args.model = "trocr"

    print(f"Dispatched model: {args.model} | Mode: {args.mode} | Seed: {args.seed}")

    if args.model == "trocr":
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
