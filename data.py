"""Tiny Shakespeare (~1.1M characters, public domain) and a character-level tokenizer."""
from pathlib import Path
import urllib.request

import torch

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_PATH = Path(__file__).parent / "data" / "input.txt"


def load_text(path: Path = DATA_PATH) -> str:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading Tiny Shakespeare to {path} ...")
        urllib.request.urlretrieve(DATA_URL, path)
    return path.read_text(encoding="utf-8")


class CharTokenizer:
    """Every distinct character is one token. Simple, no unknown words, but sequences are long."""

    def __init__(self, text: str = None, chars=None):
        self.chars = list(chars) if chars is not None else sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for i, c in enumerate(self.chars)}

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, s: str):
        unknown = sorted(set(s) - set(self.stoi))
        if unknown:
            raise ValueError(f"Characters not in vocabulary: {unknown}")
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        return "".join(self.itos[int(i)] for i in ids)


def train_val_split(data: torch.Tensor, val_frac: float = 0.1):
    """Contiguous split: the last 10% of the play text is held out (no shuffling, so no leakage)."""
    n = int(len(data) * (1 - val_frac))
    return data[:n], data[n:]


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device="cpu", generator=None):
    """Random windows of block_size characters. y is x shifted one to the left:
    at every position the target is the next character."""
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=generator)
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)
