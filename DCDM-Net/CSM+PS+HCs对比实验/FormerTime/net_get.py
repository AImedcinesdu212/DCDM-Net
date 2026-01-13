import torch
import torch.nn as nn
import torch.optim as optim


class FormerTime(nn.Module):
    def __init__(self, input_size, emb_size, num_heads, num_layers, num_classes, dropout=0.1):
        super(FormerTime, self).__init__()

        self.input_size = input_size
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.num_classes = num_classes

        # Embedding layer to project input to a higher dimension
        self.embedding = nn.Linear(input_size, emb_size)

        # Positional encoding (Learnable or Fixed)
        self.positional_encoding = nn.Parameter(torch.zeros(1, 1803, emb_size))  # Max length = 500 (adjustable)

        # Transformer Encoder Layers
        self.transformer_layers = nn.TransformerEncoderLayer(
            d_model=emb_size, nhead=num_heads, dim_feedforward=emb_size * 4, dropout=dropout
        )

        self.transformer_encoder = nn.TransformerEncoder(
            self.transformer_layers, num_layers=num_layers
        )

        # Classification Layer
        self.classifier = nn.Linear(emb_size, num_classes)

    def forward(self, x):
        # x: (batch_size, seq_len, input_size)

        # Embed input
        x = self.embedding(x)  # (batch_size, seq_len, emb_size)

        # Add positional encoding
        seq_len = x.size(1)
        x = x + self.positional_encoding[:, :seq_len, :]

        # Transform the input for the transformer
        x = x.permute(1, 0, 2)  # (seq_len, batch_size, emb_size) for transformer

        # Pass through transformer encoder layers
        x = self.transformer_encoder(x)

        # Pooling (we use the output from the last sequence token for classification)
        x = x.mean(dim=0)  # (batch_size, emb_size)

        # Classification layer
        out = self.classifier(x)  # (batch_size, num_classes)
        out1 = nn.Softmax(dim=1)(out)
        return out, out1

