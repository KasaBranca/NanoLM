import torch
import torch.nn.functional as F

from tokenizer import Tokenizer
from model import BigramModel

device = "mps" if torch.backends.mps.is_available() else "cpu"

# 学習データの読み込み
with open("data/input.txt", encoding="utf-8") as f:
    text = f.read()

# Tokenizerの初期化
tokenizer = Tokenizer(text)

# トークン化
data = torch.tensor(
    tokenizer.encode(text),
    device=device
)

# 入力と正解を定義
x = data[:-1]
y = data[1:]

# モデルの初期化
model = BigramModel(
    tokenizer.vocab_size,
    device
)

# AdamW最適化器の初期化

optimizer=torch.optim.AdamW(
    [model.weights],
    lr=0.05
)

# 学習ループ

for step in range(1000):

    logits =model.forward(x)
    loss=F.cross_entropy(logits,y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if(step%100==0):
        print("Step:",step,"Loss:",loss.item())

# モデルの保存
torch.save({
    "weights":model.weights.detach().cpu(),
    "chars": tokenizer.chars
},"checkpoints/model.pt")

print("Training completed!")