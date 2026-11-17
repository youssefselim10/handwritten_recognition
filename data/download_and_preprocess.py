import os
import json
from datasets import load_dataset
import numpy as np

def main():
    print("Downloading Teklia/IAM-line dataset from Hugging Face...")
    dataset = load_dataset("Teklia/IAM-line")

    # Verify leakage-free splits
    train_data = dataset["train"]
    val_data = dataset["validation"]
    test_data = dataset["test"]

    print(f"Train samples: {len(train_data)}")
    print(f"Validation samples: {len(val_data)}")
    print(f"Test samples (locked for final evaluation): {len(test_data)}")

    # Build character vocabulary ONLY from training set to prevent data leakage
    unique_chars = set()
    train_lengths = []
    widths, heights = [], []

    for sample in train_data:
        text = sample["text"]
        unique_chars.update(text)
        train_lengths.append(len(text))
        w, h = sample["image"].size
        widths.append(w)
        heights.append(h)

    sorted_chars = sorted(list(unique_chars))
    # Index 0 is reserved for CTC <blank> token
    charset = ["<blank>"] + sorted_chars

    os.makedirs("data", exist_ok=True)
    charset_path = os.path.join("data", "charset.json")
    with open(charset_path, "w", encoding="utf-8") as f:
        json.dump(charset, f, ensure_ascii=False, indent=2)

    print(f"\nSaved vocabulary ({len(charset)} tokens including <blank>) to {charset_path}")
    print(f"Avg text length (train): {np.mean(train_lengths):.1f} chars | Max: {np.max(train_lengths)}")
    print(f"Avg image size (train): {np.mean(widths):.0f}x{np.mean(heights):.0f} px")

if __name__ == "__main__":
    main()
