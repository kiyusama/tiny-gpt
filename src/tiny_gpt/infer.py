import torch

from tiny_gpt import config
from tiny_gpt.data import CharTokenizer
from tiny_gpt.model import GPT


def latest_checkpoint():
    return max(config.MODEL_DIR.glob("*/ckpt.pt"))


def infer():
    ckpt = torch.load(latest_checkpoint(), map_location=config.DEVICE)
    tokenizer = CharTokenizer(ckpt["chars"])
    model = GPT(len(tokenizer.chars)).to(config.DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()

    tokens = torch.tensor([tokenizer.encode(config.PROMPT)], device=config.DEVICE)
    generated = model.generate(tokens, config.MAX_NEW_TOKENS)
    print(tokenizer.decode(generated[0].tolist()))


if __name__ == "__main__":
    infer()
