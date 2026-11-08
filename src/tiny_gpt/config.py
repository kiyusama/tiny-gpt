from pathlib import Path

import torch

# モデル
CONTEXT_LENGTH = 128  # コンテキスト長
N_EMBD = 128  # 埋め込み次元
N_HEAD = 4  # ヘッド数
N_LAYER = 4  # Block数
DROPOUT = 0.1

# 学習
DATA_PATH = "dataset/input.txt"
MODEL_DIR = Path("runs")
BATCH_SIZE = 32
LR = 3e-4
NUM_STEPS = 10000

# 推論
PROMPT = "\n"
MAX_NEW_TOKENS = 500

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
