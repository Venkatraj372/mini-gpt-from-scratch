"""Generate text from the trained mini GPT.

    python generate.py --prompt "JULIET:" --chars 400 --temperature 0.8
    python generate.py --prompt "To be" --temperature 0.2 --top-k 10
"""
import argparse
from pathlib import Path

import torch

from data import CharTokenizer
from model import GPT, GPTConfig

CKPT = Path(__file__).parent / "checkpoints" / "mini_gpt.pt"


def load_model(path=CKPT, device="cpu"):
    if not Path(path).exists():
        raise SystemExit(f"No checkpoint at {path}. Run `python train.py --main-only` first.")
    ckpt = torch.load(path, map_location=device)
    model = GPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, CharTokenizer(chars=ckpt["chars"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="ROMEO:\n")
    ap.add_argument("--chars", type=int, default=500)
    ap.add_argument("--temperature", type=float, default=0.8, help="0 = greedy; <1 safer, >1 wilder")
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = load_model(device=device)
    prompt = args.prompt.replace("\\n", "\n")
    g = torch.Generator(device=device).manual_seed(args.seed)
    idx = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
    out = model.generate(idx, args.chars, temperature=args.temperature, top_k=args.top_k, generator=g)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
