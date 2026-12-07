import torch

from tokenizer import Tokenizer
from model import BigramModel

device="mps" if torch.backends.mps.is_available() else "cpu"

# モデルの読み込み
checkpoint =torch.load(
    "checkpoints/model.pt",
    map_location="cpu"
)

tokenizer=Tokenizer("".join(checkpoint["chars"]))

model = BigramModel(
    tokenizer.vocab_size,
    device
)

model.weights=checkpoint["weights"].to(device)

# 入力
prompt =input("プロンプトを入力 :")

tokens=tokenizer.encode(prompt)

# 推論

with torch.no_grad():
    for i in range(100):

        x=torch.tensor(
            [tokens[-1]],
            device=device
        )

        logits = model.forward(x)

        probalities =torch.softmax(logits,dim=-1)

        next_token=torch.multinomial(
            probalities,
            num_samples=1
        ).item()
        tokens.append(next_token)
                      
                
print("生成されたテキスト : ",tokenizer.decode(tokens))