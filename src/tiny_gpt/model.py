import torch
import torch.nn as nn
import torch.nn.functional as F

from tiny_gpt import config


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.mha = nn.MultiheadAttention(config.N_EMBD, config.N_HEAD, dropout=config.DROPOUT, batch_first=True)
        mask = torch.triu(torch.ones(config.CONTEXT_LENGTH, config.CONTEXT_LENGTH, dtype=torch.bool), diagonal=1)
        self.register_buffer("mask", mask)
        self.dropout = nn.Dropout(config.DROPOUT)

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
        self.fc = nn.Linear(config.N_EMBD, 4 * config.N_EMBD)
        self.gelu = nn.GELU()
        self.proj = nn.Linear(4 * config.N_EMBD, config.N_EMBD)
        self.dropout = nn.Dropout(config.DROPOUT)

    def forward(self, x):
        x = self.fc(x)
        x = self.gelu(x)
        x = self.proj(x)
        x = self.dropout(x)
        return x


class GPTBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.N_EMBD)
        self.attn = Attention()
        self.norm2 = nn.LayerNorm(config.N_EMBD)
        self.mlp = MLP()

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, config.N_EMBD)
        self.position_embedding = nn.Embedding(config.CONTEXT_LENGTH, config.N_EMBD)
        self.blocks = nn.ModuleList([GPTBlock() for _ in range(config.N_LAYER)])
        self.norm = nn.LayerNorm(config.N_EMBD)
        self.head = nn.Linear(config.N_EMBD, vocab_size)

    def forward(self, tokens):
        seq_length = tokens.shape[1]
        positions = torch.arange(seq_length, device=tokens.device)

        x = self.token_embedding(tokens) + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        logits = self.head(x)
        return logits

    @torch.no_grad()
    def generate(self, tokens, max_new_tokens):
        for _ in range(max_new_tokens):
            context = tokens[:, -config.CONTEXT_LENGTH :]

            logits = self(context)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)

            next_token = torch.multinomial(probs, num_samples=1)
            tokens = torch.cat([tokens, next_token], dim=1)
        return tokens
