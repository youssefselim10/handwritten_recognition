import torch
import torch.nn as nn
import torch.nn.functional as F


class CRNN(nn.Module):
    """
    Classic Convolutional Recurrent Neural Network (CNN + 2-layer BiLSTM + CTC)
    for Handwritten Text Recognition.
    """
    def __init__(self, num_classes: int, hidden_size: int = 256, dropout: float = 0.2):
        super().__init__()
        self.cnn = nn.Sequential(
            # Input: [B, 1, 64, 1024]
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> [B, 64, 32, 512]

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> [B, 128, 16, 256]

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # -> [B, 256, 8, 256]

            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # -> [B, 256, 4, 256]

            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, None)),  # -> [B, 512, 1, 256]
        )

        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            dropout=dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 1, 64, 1024]
        feat = self.cnn(x)               # [B, 512, 1, T=256]
        feat = feat.squeeze(2)           # [B, 512, T]
        feat = feat.permute(2, 0, 1)     # [T, B, 512]
        rnn_out, _ = self.rnn(feat)      # [T, B, hidden_size * 2]
        logits = self.classifier(self.dropout(rnn_out))  # [T, B, num_classes]
        return F.log_softmax(logits, dim=-1)
