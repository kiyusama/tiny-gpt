from pathlib import Path

import torch

from tiny_gpt.data import CharTokenizer
from tiny_gpt.model import GPT

model_dir = Path("runs")
prompt = "hello world!\n"
max_new_tokens = 500
device = "cuda" if torch.cuda.is_available() else "cpu"


def latest_checkpoint():
    return max(model_dir.glob("*/ckpt.pt"))


def infer():
    ckpt = torch.load(latest_checkpoint(), map_location=device)
    tokenizer = CharTokenizer(ckpt["chars"])
    model = GPT(len(tokenizer.chars)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    tokens = torch.tensor([tokenizer.encode(prompt)], device=device)
    generated = model.generate(tokens, max_new_tokens)
    print(tokenizer.decode(generated[0].tolist()))


if __name__ == "__main__":
    infer()
