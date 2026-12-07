"""A GPT-style decoder-only transformer, written from scratch in PyTorch.

Nothing here uses nn.Transformer or nn.MultiheadAttention: attention, the causal
mask, multi-head splitting, residual connections and LayerNorm placement are all
written out so each piece can be read (and switched off for ablations).
"""
from dataclasses import dataclass, asdict
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 65
    block_size: int = 128      # context length: how many previous tokens the model can see
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1
    # Ablation switches (all True = a normal GPT)
    use_pos_emb: bool = True
    use_residual: bool = True
    use_layernorm: bool = True

    def to_dict(self):
        return asdict(self)


class CausalSelfAttention(nn.Module):
    """Multi-head masked self-attention.

    Every position produces a query, a key and a value. A position's output is a
    weighted average of the values of itself and all *earlier* positions, with
    weights softmax(q . k / sqrt(head_dim)). The causal mask sets the scores for
    future positions to -inf, so the model can never look ahead.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)   # one matmul for q, k and v
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)      # mixes the heads back together
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size), persistent=False)
        self.last_attn = None  # filled when return_attn=True, for visualisation

    def forward(self, x, return_attn=False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, n_head, T, head_dim): each head attends independently
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)   # (B, nh, T, T)
        scores = scores.masked_fill(~self.mask[:, :, :T, :T], float("-inf"))
        attn = F.softmax(scores, dim=-1)
        if return_attn:
            self.last_attn = attn.detach()
        attn = self.attn_drop(attn)
        out = attn @ v                                                   # (B, nh, T, head_dim)
        out = out.transpose(1, 2).contiguous().view(B, T, C)            # concatenate heads
        return self.resid_drop(self.proj(out))


class MLP(nn.Module):
    """Position-wise feed-forward network: expand 4x, GELU, project back."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """One transformer block (pre-LayerNorm, as in GPT-2):
        x = x + attn(ln1(x))     # tokens communicate
        x = x + mlp(ln2(x))      # each token computes on what it gathered
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        norm = nn.LayerNorm if cfg.use_layernorm else (lambda d: nn.Identity())
        self.ln1 = norm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = norm(cfg.n_embd)
        self.mlp = MLP(cfg)
        self.use_residual = cfg.use_residual

    def forward(self, x, return_attn=False):
        a = self.attn(self.ln1(x), return_attn=return_attn)
        x = x + a if self.use_residual else a
        m = self.mlp(self.ln2(x))
        x = x + m if self.use_residual else m
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd) if cfg.use_pos_emb else None
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd) if cfg.use_layernorm else nn.Identity()
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying: same matrix embeds and un-embeds
        self.apply(self._init_weights)
        # GPT-2 trick: scale the init of layers that write into the residual stream
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("net.2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None, return_attn=False):
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"sequence length {T} > block_size {self.cfg.block_size}"
        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            x = x + self.pos_emb(torch.arange(T, device=idx.device))
        x = self.drop(x)
        for block in self.blocks:
            x = block(x, return_attn=return_attn)
        logits = self.head(self.ln_f(x))                     # (B, T, vocab)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def attention_maps(self):
        """Attention weights from the last forward pass with return_attn=True: list per layer of (B, nh, T, T)."""
        return [b.attn.last_attn for b in self.blocks]

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, generator=None):
        """Autoregressive sampling: predict next token, sample it, append, repeat."""
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]          # crop to the context window
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            if temperature == 0:
                nxt = logits.argmax(dim=-1, keepdim=True)     # greedy
            else:
                logits = logits / temperature
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float("-inf")
                probs = F.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1, generator=generator)
            idx = torch.cat([idx, nxt], dim=1)
        return idx


class BigramLM(nn.Module):
    """Baseline: next character depends only on the current character (a lookup table of logits)."""

    def __init__(self, vocab_size):
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)
        nn.init.zeros_(self.table.weight)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None, return_attn=False):
        logits = self.table(idx)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, generator=None):
        self.eval()
        for _ in range(max_new_tokens):
            logits = self.table(idx[:, -1]) / max(temperature, 1e-8)
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1, generator=generator)
            idx = torch.cat([idx, nxt], dim=1)
        return idx
