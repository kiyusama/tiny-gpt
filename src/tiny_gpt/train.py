from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from tiny_gpt.data import get_batch, load_data
from tiny_gpt.model import GPT

data_path = "dataset/input.txt"
model_dir = Path("runs")
batch_size = 32
lr = 3e-4
num_steps = 3000
device = "cuda" if torch.cuda.is_available() else "cpu"


def train():
    # チェックポイントの保存先
    save_dir = model_dir / f"{datetime.now():%Y%m%d_%H%M%S}"
    save_dir.mkdir(parents=True, exist_ok=True)

    data, tokenizer = load_data(data_path)
    model = GPT(len(tokenizer.chars)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    # 進捗バー
    pbar = tqdm(range(num_steps))
    for _ in pbar:
        inputs, targets = get_batch(data, batch_size, device)
        logits = model(inputs)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        pbar.set_postfix(loss=f"{loss.item():.4f}")

    torch.save({"model": model.state_dict(), "chars": tokenizer.chars}, save_dir / "ckpt.pt")


if __name__ == "__main__":
    train()
