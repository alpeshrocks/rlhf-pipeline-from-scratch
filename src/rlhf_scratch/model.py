"""A small decoder-only transformer, with a scalar head for reward and value models."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

KVCache = list[tuple[Tensor, Tensor]]


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int
    n_layer: int = 4
    n_head: int = 4
    d_model: int = 256
    max_len: int = 192

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


class Attention(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)

    def forward(
        self, x: Tensor, past: tuple[Tensor, Tensor] | None
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        b, t, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=2)
        shape = (b, t, self.n_head, d // self.n_head)
        q, k, v = (z.view(shape).transpose(1, 2) for z in (q, k, v))
        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        # With a cache the new queries sit at the end, so they may see every key.
        y = F.scaled_dot_product_attention(q, k, v, is_causal=past is None and t > 1)
        y = y.transpose(1, 2).contiguous().view(b, t, d)
        return self.proj(y), (k, v)


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, 4 * cfg.d_model),
            nn.GELU(),
            nn.Linear(4 * cfg.d_model, cfg.d_model),
        )

    def forward(
        self, x: Tensor, past: tuple[Tensor, Tensor] | None
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        a, kv = self.attn(self.ln1(x), past)
        x = x + a
        return x + self.mlp(self.ln2(x)), kv


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.max_len, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok.weight
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("mlp.2.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def hidden(self, idx: Tensor, past: KVCache | None = None) -> tuple[Tensor, KVCache]:
        start = 0 if past is None else past[0][0].shape[2]
        pos = torch.arange(start, start + idx.shape[1], device=idx.device)
        x = self.tok(idx) + self.pos(pos)
        new: KVCache = []
        for i, block in enumerate(self.blocks):
            x, kv = block(x, None if past is None else past[i])
            new.append(kv)
        return self.ln_f(x), new

    def forward(self, idx: Tensor) -> Tensor:
        h, _ = self.hidden(idx)
        logits: Tensor = self.head(h)
        return logits

    def step(self, idx: Tensor, past: KVCache | None) -> tuple[Tensor, KVCache]:
        h, new = self.hidden(idx, past)
        logits: Tensor = self.head(h[:, -1])
        return logits, new

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters()) - self.pos.weight.numel()


class ScalarModel(nn.Module):
    """A GPT body with one number per position: a reward model or a value model."""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.body = GPT(cfg)
        self.score = nn.Linear(cfg.d_model, 1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    def per_position(self, idx: Tensor) -> Tensor:
        h, _ = self.body.hidden(idx)
        out: Tensor = self.score(h).squeeze(-1)
        return out

    def at(self, idx: Tensor, last: Tensor) -> Tensor:
        """Score at index `last` of each row (the final real token)."""
        values = self.per_position(idx)
        return values.gather(1, last.unsqueeze(1)).squeeze(1)

    @classmethod
    def from_gpt(cls, gpt: GPT) -> ScalarModel:
        model = cls(gpt.cfg)
        model.body.load_state_dict(gpt.state_dict())
        return model
