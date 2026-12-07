import torch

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