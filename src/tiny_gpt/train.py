from datetime import datetime

import torch
import torch.nn.functional as F
from tqdm import tqdm

from tiny_gpt import config
from tiny_gpt.data import get_batch, load_data
from tiny_gpt.model import GPT


def train():
    # チェックポイントの保存先
    save_dir = config.MODEL_DIR / f"{datetime.now():%Y%m%d_%H%M%S}"
    save_dir.mkdir(parents=True, exist_ok=True)

    data, tokenizer = load_data(config.DATA_PATH)
    model = GPT(len(tokenizer.chars)).to(config.DEVICE)
    model.compile()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LR)

    # 進捗バー
    pbar = tqdm(range(config.NUM_STEPS))
    for _ in pbar:
        inputs, targets = get_batch(data, config.BATCH_SIZE, config.DEVICE)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(inputs)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        pbar.set_postfix(loss=f"{loss.item():.4f}")

    torch.save({"model": model.state_dict(), "chars": tokenizer.chars}, save_dir / "ckpt.pt")


if __name__ == "__main__":
    train()
