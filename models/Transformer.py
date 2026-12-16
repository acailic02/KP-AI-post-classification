import math

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        frequency = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        encoding = torch.zeros(max_len, d_model)
        encoding[:, 0::2] = torch.sin(position * frequency)
        encoding[:, 1::2] = torch.cos(position * frequency)
        self.register_buffer("encoding", encoding)

    def forward(self, x):
        return x + self.encoding[:x.size(1)]


class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, num_layers, dropout, max_len):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        nn.init.normal_(self.embedding.weight, std=d_model ** -0.5)
        self.positional_encoding = PositionalEncoding(d_model, max_len)
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, num_heads, dim_feedforward=4 * d_model,
                                           dropout=dropout, batch_first=True)
        self.layers = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)

    def forward(self, x):
        padding = x == 0
        x = self.embedding(x) * math.sqrt(self.d_model)
        x = self.dropout(self.positional_encoding(x))
        return self.layers(x, src_key_padding_mask=padding)


class TransformerClassifier(nn.Module):
    def __init__(self, encoder, num_classes):
        super().__init__()
        self.encoder = encoder
        self.linear = nn.Linear(encoder.d_model, num_classes)

    def forward(self, x):
        mask = (x != 0).unsqueeze(-1)
        output = self.encoder(x) * mask
        title_vector = output.sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return self.linear(title_vector)


class MaskedLanguageModel(nn.Module):
    def __init__(self, encoder, vocab_size):
        super().__init__()
        self.encoder = encoder
        self.linear = nn.Linear(encoder.d_model, vocab_size)

    def forward(self, x, masked):
        return self.linear(self.encoder(x)[masked])
