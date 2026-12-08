import torch
import torch.nn as nn

# Bigramモデル。比較実験用に残しておく。
class BigramModel:
    def __init__(self, vocab_size, device):
        self.weights = torch.randn(
            vocab_size,
            vocab_size,
            device=device,
            requires_grad=True
        )

    def forward(self, x):
        return self.weights[x]
    
class TransformerModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        block_size=16,
        d_model=64,
        n_heads=4
    ):
        super().__init__()

        self.block_size = block_size

        self.token_embedding = nn.Embedding(
            vocab_size, d_model
        )

        self.position_embedding = nn.Embedding(
            block_size, d_model
        )

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=1,
            enable_nested_tensor=False
        )

        self.lm_head = nn.Linear(
            d_model, vocab_size
        )

    def forward(self, x):

        T = x.size(1)

        positions = torch.arange(
            T, device=x.device
        )

        h = (
            self.token_embedding(x)
            + self.position_embedding(positions)
        )

        mask = positions[None, :] > positions[:, None]

        h = self.transformer(h, mask=mask)

        return self.lm_head(h)