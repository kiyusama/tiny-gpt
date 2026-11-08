import random

import torch

from tiny_gpt import config


# 文字を数値に、数値を文字に変換する
class CharTokenizer:
    def __init__(self, chars):
        self.chars = chars

    def encode(self, text):
        ids = []
        for ch in text:
            ids.append(self.chars.index(ch))
        return ids

    def decode(self, ids):
        text = ""
        for i in ids:
            text += self.chars[i]
        return text


def load_data(data_path):
    with open(data_path, encoding="utf-8") as f:
        text = f.read()
    tokenizer = CharTokenizer(sorted(set(text)))
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    return data, tokenizer


# ランダムにcontext_length個の文章を切り出し
# 1文字ずらしたものを正解にする
def get_batch(data, batch_size, device):
    input_list = []
    target_list = []
    for _ in range(batch_size):
        i = random.randint(0, len(data) - config.CONTEXT_LENGTH - 1)
        input_list.append(data[i : i + config.CONTEXT_LENGTH])
        target_list.append(data[i + 1 : i + config.CONTEXT_LENGTH + 1])
    inputs = torch.stack(input_list)
    targets = torch.stack(target_list)
    return inputs.to(device), targets.to(device)
