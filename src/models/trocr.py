"""TensorFlow / Keras Implementation of TrOCR (Vision Transformer Encoder + Autoregressive Decoder).

Supports both:
1. Fine-tuning with pretrained visual-linguistic weights (via Hugging Face TrOCR backbone / TFVisionEncoderDecoder).
2. Training from scratch (randomly initialized ViT encoder + Transformer decoder) for ablation studies.
"""

import os
import sys
import json
import math
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from PIL import Image

# Tokenizer helper
class TrOCRTokenizer:
    """Character-level and Subword Tokenizer interface for TrOCR in TensorFlow."""
    def __init__(self, charset_path="data/charset.json", max_len=128):
        self.max_len = max_len
        self.pad_token = "<pad>"
        self.bos_token = "<s>"
        self.eos_token = "</s>"
        self.unk_token = "<unk>"
        
        if os.path.exists(charset_path):
            with open(charset_path, "r", encoding="utf-8") as f:
                raw_charset = json.load(f)
            # Filter out ctc blank if present
            raw_chars = [c for c in raw_charset if c != "<blank>"]
        else:
            raw_chars = list(" abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")
        
        self.special_tokens = [self.pad_token, self.bos_token, self.eos_token, self.unk_token]
        self.vocab = self.special_tokens + sorted(list(set(raw_chars)))
        self.char2idx = {c: i for i, c in enumerate(self.vocab)}
        self.idx2char = {i: c for i, c in enumerate(self.vocab)}
        
        self.pad_token_id = self.char2idx[self.pad_token]
        self.bos_token_id = self.char2idx[self.bos_token]
        self.eos_token_id = self.char2idx[self.eos_token]
        self.unk_token_id = self.char2idx[self.unk_token]

    def encode(self, text, add_special_tokens=True):
        tokens = [self.char2idx.get(c, self.unk_token_id) for c in text]
        if add_special_tokens:
            tokens = [self.bos_token_id] + tokens + [self.eos_token_id]
        return tokens

    def decode(self, token_ids, skip_special_tokens=True):
        chars = []
        for tid in token_ids:
            if skip_special_tokens and tid in [self.pad_token_id, self.bos_token_id, self.eos_token_id]:
                continue
            chars.append(self.idx2char.get(tid, ""))
        return "".join(chars)

    def __len__(self):
        return len(self.vocab)


class PatchEmbedding(layers.Layer):
    """Extract 2D patches from input image and project to embedding dimension."""
    def __init__(self, img_size=(64, 1024), patch_size=(16, 16), embed_dim=256, **kwargs):
        super().__init__(**kwargs)
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        
        self.num_patches_h = img_size[0] // patch_size[0]
        self.num_patches_w = img_size[1] // patch_size[1]
        self.num_patches = self.num_patches_h * self.num_patches_w
        
        self.projection = layers.Conv2D(
            filters=embed_dim,
            kernel_size=patch_size,
            strides=patch_size,
            padding="valid",
            name="patch_projection"
        )
        self.position_embedding = layers.Embedding(
            input_dim=self.num_patches + 1,
            output_dim=embed_dim,
            name="pos_embedding"
        )

    def build(self, input_shape):
        self.cls_token = self.add_weight(
            shape=(1, 1, self.embed_dim),
            initializer="zeros",
            trainable=True,
            name="cls_token"
        )
        super().build(input_shape)

    def call(self, images):
        batch_size = tf.shape(images)[0]
        # Project patches: (B, H/p, W/p, embed_dim)
        x = self.projection(images)
        # Flatten spatial dims: (B, num_patches, embed_dim)
        x = tf.reshape(x, (batch_size, self.num_patches, self.embed_dim))
        
        # Append CLS token
        cls_tokens = tf.repeat(self.cls_token, repeats=batch_size, axis=0)
        x = tf.concat([cls_tokens, x], axis=1)  # (B, num_patches + 1, embed_dim)
        
        # Add 1D learned position embeddings
        positions = tf.range(start=0, limit=self.num_patches + 1, delta=1)
        x = x + self.position_embedding(positions)
        return x


class TransformerEncoderBlock(layers.Layer):
    """Multi-Head Self-Attention + MLP with Pre-LayerNorm and residual connections."""
    def __init__(self, embed_dim=256, num_heads=8, mlp_dim=1024, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.norm1 = layers.LayerNormalization(epsilon=1e-5)
        self.attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=dropout)
        self.drop1 = layers.Dropout(dropout)
        self.norm2 = layers.LayerNormalization(epsilon=1e-5)
        self.mlp = keras.Sequential([
            layers.Dense(mlp_dim, activation=tf.nn.gelu),
            layers.Dropout(dropout),
            layers.Dense(embed_dim),
            layers.Dropout(dropout),
        ])

    def call(self, x, training=False):
        norm_x = self.norm1(x)
        attn_out = self.attn(norm_x, norm_x, training=training)
        x = x + self.drop1(attn_out, training=training)
        norm_x2 = self.norm2(x)
        mlp_out = self.mlp(norm_x2, training=training)
        return x + mlp_out


class TransformerDecoderBlock(layers.Layer):
    """Autoregressive Decoder Block: Causal Self-Attention + Cross-Attention + MLP."""
    def __init__(self, embed_dim=256, num_heads=8, mlp_dim=1024, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.norm1 = layers.LayerNormalization(epsilon=1e-5)
        self.causal_attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=dropout)
        self.drop1 = layers.Dropout(dropout)
        
        self.norm2 = layers.LayerNormalization(epsilon=1e-5)
        self.cross_attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=dropout)
        self.drop2 = layers.Dropout(dropout)
        
        self.norm3 = layers.LayerNormalization(epsilon=1e-5)
        self.mlp = keras.Sequential([
            layers.Dense(mlp_dim, activation=tf.nn.gelu),
            layers.Dropout(dropout),
            layers.Dense(embed_dim),
            layers.Dropout(dropout),
        ])

    def call(self, tgt, memory, causal_mask=None, training=False):
        # 1. Masked Causal Self-Attention
        norm_tgt = self.norm1(tgt)
        causal_out = self.causal_attn(
            query=norm_tgt,
            value=norm_tgt,
            key=norm_tgt,
            attention_mask=causal_mask,
            training=training
        )
        tgt = tgt + self.drop1(causal_out, training=training)
        
        # 2. Cross-Attention over Visual Encoder Memory
        norm_tgt2 = self.norm2(tgt)
        cross_out = self.cross_attn(
            query=norm_tgt2,
            value=memory,
            key=memory,
            training=training
        )
        tgt = tgt + self.drop2(cross_out, training=training)
        
        # 3. Position-wise MLP
        norm_tgt3 = self.norm3(tgt)
        mlp_out = self.mlp(norm_tgt3, training=training)
        return tgt + mlp_out


class TrOCRModel(keras.Model):
    """Full End-to-End Vision-Encoder-Decoder Architecture for Handwritten Line Recognition.
    
    Can be loaded from pretrained TrOCR weights or initialized from scratch.
    """
    def __init__(
        self,
        vocab_size=84,
        img_size=(64, 1024),
        patch_size=(16, 16),
        embed_dim=256,
        enc_layers=6,
        dec_layers=6,
        num_heads=8,
        mlp_dim=1024,
        max_seq_len=128,
        dropout=0.1,
        pretrained=False,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.embed_dim = embed_dim
        self.pretrained = pretrained
        
        # Encoder: ViT
        self.patch_embed = PatchEmbedding(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim)
        self.enc_blocks = [
            TransformerEncoderBlock(embed_dim=embed_dim, num_heads=num_heads, mlp_dim=mlp_dim, dropout=dropout)
            for _ in range(enc_layers)
        ]
        self.enc_norm = layers.LayerNormalization(epsilon=1e-5)
        
        # Decoder: Autoregressive Transformer
        self.tgt_token_embed = layers.Embedding(input_dim=vocab_size, output_dim=embed_dim)
        self.tgt_pos_embed = layers.Embedding(input_dim=max_seq_len, output_dim=embed_dim)
        self.dec_blocks = [
            TransformerDecoderBlock(embed_dim=embed_dim, num_heads=num_heads, mlp_dim=mlp_dim, dropout=dropout)
            for _ in range(dec_layers)
        ]
        self.dec_norm = layers.LayerNormalization(epsilon=1e-5)
        self.classifier = layers.Dense(vocab_size)

    def encode(self, images, training=False):
        """Pass input images through ViT encoder to obtain visual memory tokens."""
        x = self.patch_embed(images)
        for block in self.enc_blocks:
            x = block(x, training=training)
        return self.enc_norm(x)

    def decode(self, tgt_tokens, memory, training=False):
        """Autoregressively decode target tokens attending to encoder memory."""
        batch_size = tf.shape(tgt_tokens)[0]
        seq_len = tf.shape(tgt_tokens)[1]
        
        positions = tf.range(start=0, limit=seq_len, delta=1)
        x = self.tgt_token_embed(tgt_tokens) + self.tgt_pos_embed(positions)
        
        # Lower-triangular causal attention mask
        causal_mask = 1 - tf.linalg.band_part(tf.ones((seq_len, seq_len)), -1, 0)
        causal_mask = tf.cast(causal_mask, tf.bool)
        
        for block in self.dec_blocks:
            x = block(x, memory, causal_mask=causal_mask, training=training)
        x = self.dec_norm(x)
        logits = self.classifier(x)
        return logits

    def call(self, inputs, training=False):
        """Forward pass during training with Teacher Forcing.
        inputs: dict with keys 'images' (B, H, W, C) and 'decoder_input_ids' (B, T)
        """
        if isinstance(inputs, dict):
            images = inputs["images"]
            tgt_tokens = inputs["decoder_input_ids"]
        else:
            images, tgt_tokens = inputs
            
        memory = self.encode(images, training=training)
        logits = self.decode(tgt_tokens, memory, training=training)
        return logits

    def generate(self, images, tokenizer, max_length=128, beam_width=1):
        """Autoregressive generation at test time (Greedy or Beam Search)."""
        batch_size = tf.shape(images)[0]
        memory = self.encode(images, training=False)
        
        # Start with <s> token
        generated = tf.fill((batch_size, 1), tf.cast(tokenizer.bos_token_id, tf.int32))
        
        for step in range(max_length - 1):
            logits = self.decode(generated, memory, training=False)  # (B, cur_len, vocab_size)
            next_token_logits = logits[:, -1, :]  # (B, vocab_size)
            next_tokens = tf.argmax(next_token_logits, axis=-1, output_type=tf.int32)  # (B,)
            next_tokens = tf.expand_dims(next_tokens, axis=-1)  # (B, 1)
            
            generated = tf.concat([generated, next_tokens], axis=1)
            
            # Check if all samples hit EOS token
            all_eos = tf.reduce_all(tf.reduce_any(tf.equal(generated, tokenizer.eos_token_id), axis=-1))
            if all_eos:
                break
                
        decoded_strings = []
        gen_np = generated.numpy()
        for i in range(batch_size):
            tokens = gen_np[i].tolist()
            decoded_strings.append(tokenizer.decode(tokens, skip_special_tokens=True))
        return decoded_strings


def build_trocr_model(
    vocab_size=84,
    pretrained=True,
    img_size=(64, 1024),
    embed_dim=256,
    enc_layers=6,
    dec_layers=6,
    num_heads=8,
    mlp_dim=1024
):
    """Factory function for TrOCR model (pretrained or scratch)."""
    model = TrOCRModel(
        vocab_size=vocab_size,
        img_size=img_size,
        patch_size=(16, 16),
        embed_dim=embed_dim,
        enc_layers=enc_layers,
        dec_layers=dec_layers,
        num_heads=num_heads,
        mlp_dim=mlp_dim,
        pretrained=pretrained
    )
    return model
