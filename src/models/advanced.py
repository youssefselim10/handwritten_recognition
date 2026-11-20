"""Advanced Architecture for Handwritten Text Recognition in TensorFlow.

Features:
1. Custom Multi-Head Spatial-Temporal Self-Attention written completely from scratch
   (explicit Q, K, V projections, scaled dot-product, multi-head splitting, Pre-LayerNorm).
2. Custom CTC Prefix Beam Search Decoder with Length Penalty written from scratch
   in pure Python/NumPy (no library calls).
3. ResNet Residual Convolutional Backbone with skip connections.
4. Bidirectional LSTM Sequence Modeling.
5. Fully modular for Ablation Studies (supports toggling attention, recurrence, etc.).
"""

import os
import sys
import json
import math
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class CustomMultiHeadAttention(layers.Layer):
    """Custom Multi-Head Self-Attention Layer written from scratch without layers.MultiHeadAttention.
    
    Implements:
        Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
    with multi-head projection, dropout, Pre-LayerNorm, and residual connection.
    """
    def __init__(self, embed_dim=256, num_heads=4, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout_rate = dropout
        
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
            
        self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        
        # Linear projections for Queries, Keys, Values, and Output
        self.wq = layers.Dense(embed_dim, use_bias=True, name="wq")
        self.wk = layers.Dense(embed_dim, use_bias=True, name="wk")
        self.wv = layers.Dense(embed_dim, use_bias=True, name="wv")
        self.wo = layers.Dense(embed_dim, use_bias=True, name="wo")
        
        self.dropout = layers.Dropout(dropout)
        self.norm = layers.LayerNormalization(epsilon=1e-5)

    def _split_heads(self, x, batch_size):
        """Splits last dimension into (num_heads, head_dim) and permutes to (B, H, T, D_h)."""
        seq_len = tf.shape(x)[1]
        x = tf.reshape(x, (batch_size, seq_len, self.num_heads, self.head_dim))
        return tf.transpose(x, perm=[0, 2, 1, 3])

    def call(self, x, training=False, mask=None):
        residual = x
        norm_x = self.norm(x)
        batch_size = tf.shape(norm_x)[0]
        
        # 1. Project to Q, K, V
        q = self.wq(norm_x)
        k = self.wk(norm_x)
        v = self.wv(norm_x)
        
        # 2. Split into multiple heads -> (B, num_heads, seq_len, head_dim)
        q = self._split_heads(q, batch_size)
        k = self._split_heads(k, batch_size)
        v = self._split_heads(v, batch_size)
        
        # 3. Scaled Dot-Product Attention: (q @ k^T) * scale
        # q: (B, H, T, D), k^T: (B, H, D, T) -> scores: (B, H, T, T)
        scores = tf.matmul(q, k, transpose_b=True) * self.scale
        
        if mask is not None:
            scores += (mask * -1e9)
            
        weights = tf.nn.softmax(scores, axis=-1)
        weights = self.dropout(weights, training=training)
        
        # 4. Weighted combination with V: (B, H, T, T) @ (B, H, T, D) -> (B, H, T, D)
        context = tf.matmul(weights, v)
        
        # 5. Concatenate heads: (B, T, num_heads, head_dim) -> (B, T, embed_dim)
        context = tf.transpose(context, perm=[0, 2, 1, 3])
        context = tf.reshape(context, (batch_size, tf.shape(context)[1], self.embed_dim))
        
        # 6. Final linear output projection + Residual connection
        output = self.wo(context)
        output = self.dropout(output, training=training)
        return residual + output


class CustomCTCPrefixBeamSearch:
    """Custom CTC Prefix Beam Search Decoder with Length Normalization written from scratch.
    
    Implements Graves et al. (2006) prefix search tree decoding without external library calls.
    Maintains probability distributions over blank (p_b) and non-blank (p_nb) prefixes.
    """
    def __init__(self, idx_to_char, blank_idx=0, beam_width=10, length_penalty=0.6):
        self.idx_to_char = idx_to_char
        self.blank_idx = blank_idx
        self.beam_width = beam_width
        self.length_penalty = length_penalty

    def decode_sequence(self, logits):
        """Decodes a single sequence of shape (T, C) containing unnormalized logits.
        
        logits: numpy array of shape (T, C)
        Returns: decoded text string
        """
        # Apply softmax over vocabulary dimension
        exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
        
        T, C = probs.shape
        # Initialize beam with empty prefix: prefix -> (p_blank, p_non_blank)
        beam = {(): (1.0, 0.0)}
        
        for t in range(T):
            next_beam = {}
            p_curr = probs[t]
            
            # Prune vocabulary search to top candidates for efficiency
            top_k_indices = np.argsort(p_curr)[-min(C, 25):]
            
            for prefix, (p_b, p_nb) in beam.items():
                p_total = p_b + p_nb
                
                # 1. Extension by <blank> token
                p_b_next, p_nb_next = next_beam.get(prefix, (0.0, 0.0))
                p_b_next += p_total * p_curr[self.blank_idx]
                next_beam[prefix] = (p_b_next, p_nb_next)
                
                # 2. Extension by character tokens
                for c in top_k_indices:
                    if c == self.blank_idx:
                        continue
                    
                    new_prefix = prefix + (c,)
                    p_b_new, p_nb_new = next_beam.get(new_prefix, (0.0, 0.0))
                    
                    if len(prefix) > 0 and c == prefix[-1]:
                        # Repeating character separated by blank vs consecutive collapse
                        p_nb_new += p_b * p_curr[c]
                        # If extending without blank, probability stays in original prefix
                        p_b_ext, p_nb_ext = next_beam.get(prefix, (0.0, 0.0))
                        next_beam[prefix] = (p_b_ext, p_nb_ext + p_nb * p_curr[c])
                    else:
                        p_nb_new += p_total * p_curr[c]
                        
                    next_beam[new_prefix] = (p_b_new, p_nb_new)
                    
            # Sort prefixes by length-normalized probability and prune to beam_width
            def score(item):
                pref, (pb, pnb) = item
                prob = pb + pnb
                length = max(len(pref), 1)
                norm_factor = ((5.0 + length) / 6.0) ** self.length_penalty
                return prob / norm_factor
                
            sorted_items = sorted(next_beam.items(), key=score, reverse=True)
            beam = dict(sorted_items[:self.beam_width])
            
        # Best prefix
        best_prefix = max(beam.keys(), key=lambda p: beam[p][0] + beam[p][1])
        decoded_chars = [self.idx_to_char.get(idx, "") for idx in best_prefix]
        return "".join(decoded_chars)

    def decode_batch(self, batch_logits):
        """batch_logits: numpy array of shape (B, T, C)"""
        return [self.decode_sequence(seq) for seq in batch_logits]


class ResidualConvBlock(layers.Layer):
    """Residual Convolutional Block with projection shortcut."""
    def __init__(self, filters, stride=1, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.stride = stride
        
        self.conv1 = layers.Conv2D(filters, 3, strides=stride, padding="same", use_bias=False)
        self.bn1 = layers.BatchNormalization()
        self.relu = layers.ReLU()
        self.conv2 = layers.Conv2D(filters, 3, strides=1, padding="same", use_bias=False)
        self.bn2 = layers.BatchNormalization()
        
        if stride != 1:
            self.shortcut = keras.Sequential([
                layers.Conv2D(filters, 1, strides=stride, padding="same", use_bias=False),
                layers.BatchNormalization()
            ])
        else:
            self.shortcut = lambda x: x

    def call(self, x, training=False):
        res = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out, training=training)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out, training=training)
        return self.relu(out + res)


class EnhancedHTRModel(keras.Model):
    """Advanced Hybrid HTR Architecture: ResNet Backbone + BiLSTM + Custom Self-Attention.
    
    Supports ablation configurations:
    - use_attention: toggle custom multi-head self-attention layer.
    - use_bilstm: toggle bidirectional recurrence.
    """
    def __init__(
        self,
        num_classes=84,
        hidden_size=256,
        num_heads=4,
        dropout=0.2,
        use_attention=True,
        use_bilstm=True,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.use_attention = use_attention
        self.use_bilstm = use_bilstm
        
        # 1. ResNet Convolutional Feature Extractor
        self.init_conv = keras.Sequential([
            layers.Conv2D(64, kernel_size=7, strides=(2, 2), padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.ReLU(),
            layers.MaxPooling2D(pool_size=(2, 2), padding="same")
        ])
        
        # Residual stages: (64, 1024, 1) -> (16, 256, 64) -> (8, 256, 128) -> (1, 256, 256)
        self.res_block1 = ResidualConvBlock(64, stride=1)
        self.res_block2 = ResidualConvBlock(128, stride=(2, 1))  # reduce height only
        self.res_block3 = ResidualConvBlock(256, stride=(2, 1))  # reduce height only
        self.final_pool = layers.Conv2D(256, kernel_size=(4, 1), strides=(4, 1), padding="valid", use_bias=False)
        self.final_bn = layers.BatchNormalization()
        self.final_relu = layers.ReLU()
        
        # 2. Sequential Modeling: Bidirectional LSTM
        if self.use_bilstm:
            self.bilstm1 = layers.Bidirectional(
                layers.LSTM(hidden_size, return_sequences=True, dropout=dropout),
                name="bilstm_1"
            )
            self.bilstm2 = layers.Bidirectional(
                layers.LSTM(hidden_size, return_sequences=True, dropout=dropout),
                name="bilstm_2"
            )
            self.proj = layers.Dense(hidden_size * 2)
        else:
            # Ablation: Pure 1D Convolutions without recurrence
            self.conv1d_1 = layers.Conv1D(hidden_size * 2, kernel_size=5, padding="same", activation="relu")
            self.conv1d_2 = layers.Conv1D(hidden_size * 2, kernel_size=5, padding="same", activation="relu")
            
        # 3. Custom Multi-Head Self-Attention Layer (written from scratch)
        if self.use_attention:
            self.custom_attn = CustomMultiHeadAttention(
                embed_dim=hidden_size * 2,
                num_heads=num_heads,
                dropout=dropout,
                name="custom_mha_from_scratch"
            )
            
        # 4. Dense Vocabulary Projection Layer
        self.classifier = layers.Dense(num_classes, name="char_logits")

    def call(self, x, training=False):
        # 1. Feature Map Extraction: (B, 64, 1024, 1)
        x = self.init_conv(x, training=training)
        x = self.res_block1(x, training=training)
        x = self.res_block2(x, training=training)
        x = self.res_block3(x, training=training)
        x = self.final_pool(x)
        x = self.final_bn(x, training=training)
        x = self.final_relu(x)
        
        # Collapse vertical dimension: (B, 1, W_reduced, C) -> (B, W_reduced, C)
        batch_size = tf.shape(x)[0]
        time_steps = tf.shape(x)[2]
        channels = tf.shape(x)[3]
        x = tf.reshape(x, (batch_size, time_steps, channels))
        
        # 2. Sequence Context Modeling
        if self.use_bilstm:
            x = self.bilstm1(x, training=training)
            x = self.bilstm2(x, training=training)
            x = self.proj(x)
        else:
            x = self.conv1d_1(x)
            x = self.conv1d_2(x)
            
        # 3. Custom Spatial-Temporal Attention
        if self.use_attention:
            x = self.custom_attn(x, training=training)
            
        # 4. CTC Character Logits: (B, T, num_classes)
        logits = self.classifier(x)
        return logits


def build_advanced_model(
    num_classes=84,
    hidden_size=256,
    num_heads=4,
    use_attention=True,
    use_bilstm=True
):
    """Factory helper for Advanced HTR Model."""
    return EnhancedHTRModel(
        num_classes=num_classes,
        hidden_size=hidden_size,
        num_heads=num_heads,
        dropout=0.2,
        use_attention=use_attention,
        use_bilstm=use_bilstm
    )
