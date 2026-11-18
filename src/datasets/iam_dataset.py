import os
import sys
import json
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image

# Prevent local src/datasets folder from shadowing Hugging Face 'datasets' library
_src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _src_dir in sys.path:
    sys.path.remove(_src_dir)

from datasets import load_dataset


class CharsetTokenizer:
    def __init__(self, charset_path="data/charset.json"):
        with open(charset_path, "r", encoding="utf-8") as f:
            self.charset = json.load(f)
        self.char2idx = {c: i for i, c in enumerate(self.charset)}
        self.idx2char = {i: c for i, c in enumerate(self.charset)}
        self.blank_idx = 0

    def encode(self, text):
        return [self.char2idx[c] for c in text if c in self.char2idx]

    def decode_ctc(self, indices):
        """Greedy CTC decoding: collapse consecutive duplicates and remove <blank>."""
        chars = []
        prev_idx = None
        for idx in indices:
            if idx != self.blank_idx and idx != prev_idx:
                chars.append(self.idx2char.get(idx, ""))
            prev_idx = idx
        return "".join(chars)

    def __len__(self):
        return len(self.charset)


class IAMLineDataset(Dataset):
    def __init__(
        self,
        split="train",
        charset_path="data/charset.json",
        img_height=64,
        max_width=1024,
        use_augmentation=False,
    ):
        self.dataset = load_dataset("Teklia/IAM-line", split=split)
        self.tokenizer = CharsetTokenizer(charset_path)
        self.img_height = img_height
        self.max_width = max_width
        self.use_augmentation = use_augmentation and (split == "train")

        self.augment = T.Compose([
            T.RandomAffine(degrees=2, translate=(0.01, 0.03), shear=2, fill=255),
            T.ColorJitter(brightness=0.2, contrast=0.2),
        ])

    def _resize_and_pad(self, img: Image.Image) -> Image.Image:
        img = img.convert("L")  # Grayscale
        w, h = img.size
        new_w = int(w * (self.img_height / h))

        if new_w > self.max_width:
            img = img.resize((self.max_width, self.img_height), Image.BILINEAR)
        else:
            img = img.resize((new_w, self.img_height), Image.BILINEAR)
            padded = Image.new("L", (self.max_width, self.img_height), color=255)
            padded.paste(img, (0, 0))
            img = padded
        return img

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]
        img = self._resize_and_pad(sample["image"])

        if self.use_augmentation:
            img = self.augment(img)

        # Convert to tensor [1, H, W] normalized to [-1, 1]
        tensor_img = TF.to_tensor(img)
        tensor_img = (tensor_img - 0.5) / 0.5

        text = sample["text"]
        target = torch.tensor(self.tokenizer.encode(text), dtype=torch.long)

        return {
            "image": tensor_img,
            "target": target,
            "target_length": len(target),
            "text": text,
        }


def iam_collate_fn(batch):
    images = torch.stack([item["image"] for item in batch], dim=0)
    targets = torch.cat([item["target"] for item in batch], dim=0)
    target_lengths = torch.tensor([item["target_length"] for item in batch], dtype=torch.long)
    texts = [item["text"] for item in batch]

    return {
        "images": images,
        "targets": targets,
        "target_lengths": target_lengths,
        "texts": texts,
    }
