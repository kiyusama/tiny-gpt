import torch
import torch.nn as nn

context_length = 128  # コンテキスト長
n_embd = 128  # 埋め込み次元
n_head = 4  # ヘッド数
n_layer = 4  # Block数
dropout = 0.1


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.mha = nn.MultiheadAttention(n_embd, n_head, dropout=dropout, batch_first=True)
        mask = torch.triu(torch.ones(context_length, context_length, dtype=torch.bool), diagonal=1)
        self.register_buffer("mask", mask)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        T = x.shape[1]
        out, _ = self.mha(
            query=x,
            key=x,
            value=x,
            attn_mask=self.mask[:T, :T],
            need_weights=False,
        )
        return self.dropout(out)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(n_embd, 4 * n_embd)
        self.gelu = nn.GELU()
        self.proj = nn.Linear(4 * n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc(x)
        x = self.gelu(x)
        x = self.proj(x)
        x = self.dropout(x)
        return x


class GPTBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(n_embd)
        self.attn = Attention()
        self.norm2 = nn.LayerNorm(n_embd)
        self.mlp = MLP()

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x
