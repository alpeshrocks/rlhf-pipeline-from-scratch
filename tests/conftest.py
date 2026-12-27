from __future__ import annotations

import random

import pytest
import torch

from rlhf_scratch.model import GPT, GPTConfig
from rlhf_scratch.tokenizer import Tokenizer


@pytest.fixture(scope="session")
def tok() -> Tokenizer:
    return Tokenizer.build()


@pytest.fixture
def tiny(tok: Tokenizer) -> GPT:
    torch.manual_seed(0)
    return GPT(GPTConfig(tok.size, n_layer=2, n_head=2, d_model=32, max_len=192))


@pytest.fixture
def rng() -> random.Random:
    return random.Random(0)
