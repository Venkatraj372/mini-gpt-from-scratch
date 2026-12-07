"""Train the mini GPT on Tiny Shakespeare, plus baselines and ablations.

    python train.py            # everything: baselines, 5 ablations, main model (~25 min on 2 CPU cores, a few min on a GPU)
    python train.py --main-only
    python train.py --quick    # smoke test, ~1 min

Outputs: results.json, checkpoints/mini_gpt.pt, samples.md, plots/*.png
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from data import CharTokenizer, get_batch, load_text, train_val_split
from model import GPT, BigramLM, GPTConfig

ROOT = Path(__file__).parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LN2 = math.log(2)


@torch.no_grad()
def evaluate(model, data, block_size, batch_size=32, n_batches=40, seed=1234):
    """Mean cross-entropy (nats per character) on fixed random windows: same windows for every model."""
    model.eval()
    g = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(n_batches):
        x, y = get_batch(data, block_size, batch_size, DEVICE, generator=g)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def lr_at(step, max_steps, peak_lr, warmup=100):
    """Linear warmup, then cosine decay to 10% of the peak."""
    if step < warmup:
        return peak_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, max_steps - warmup)
    return peak_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def train_model(model, train_data, val_data, block_size, steps, batch_size, peak_lr, eval_every,
                tok=None, sample_at=(), seed=0, label=""):
    torch.manual_seed(seed)
    model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=0.1)
    g = torch.Generator().manual_seed(seed)
    history, samples = [], {}
    t0 = time.time()
    for step in range(steps + 1):
        if step in sample_at and tok is not None:
            samples[step] = sample_text(model, tok, "ROMEO:\n", 200, temperature=0.8, seed=7)
        if step % eval_every == 0 or step == steps:
            tr = evaluate(model, train_data, block_size, n_batches=20)
            va = evaluate(model, val_data, block_size)
            history.append({"step": step, "train_loss": tr, "val_loss": va, "time_s": round(time.time() - t0, 1)})
            print(f"[{label}] step {step:5d} | train {tr:.3f} | val {va:.3f} | {time.time() - t0:6.0f}s", flush=True)
        if step == steps:
            break
        for group in opt.param_groups:
            group["lr"] = lr_at(step, steps, peak_lr)
        x, y = get_batch(train_data, block_size, batch_size, DEVICE, generator=g)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return history, samples, time.time() - t0


def sample_text(model, tok, prompt, n_chars, temperature=0.8, top_k=None, seed=0):
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    idx = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=DEVICE)
    out = model.generate(idx, n_chars, temperature=temperature, top_k=top_k, generator=g)
    model.train()
    return tok.decode(out[0].tolist())


def count_baselines(train_data, val_data, vocab_size):
    """Uniform guessing, and unigram (character frequency) cross-entropy on validation."""
    counts = torch.bincount(train_data, minlength=vocab_size).float() + 1  # add-one smoothing
    probs = counts / counts.sum()
    unigram = -torch.log(probs[val_data]).mean().item()
    return {"uniform": math.log(vocab_size), "unigram": unigram}


def summary(val_loss):
    return {"val_loss": round(val_loss, 4), "bits_per_char": round(val_loss / LN2, 3),
            "perplexity": round(math.exp(val_loss), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny smoke-test run")
    ap.add_argument("--main-only", action="store_true", help="skip baselines and ablations")
    ap.add_argument("--steps", type=int, default=3000, help="training steps for the main model")
    ap.add_argument("--ablation-steps", type=int, default=1500)
    args = ap.parse_args()
    if args.quick:
        args.steps, args.ablation_steps = 60, 30

    torch.manual_seed(0)
    text = load_text()
    tok = CharTokenizer(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    train_data, val_data = train_val_split(data)
    print(f"device={DEVICE} | {len(text):,} chars | vocab {tok.vocab_size} | train {len(train_data):,} | val {len(val_data):,}")

    results = {"device": DEVICE, "dataset": {"chars": len(text), "vocab_size": tok.vocab_size,
                                             "train_chars": len(train_data), "val_chars": len(val_data)}}
    eval_every = max(10, args.ablation_steps // 10)

    # ---------- 1. Baselines ----------
    if not args.main_only:
        base = count_baselines(train_data, val_data, tok.vocab_size)
        results["baselines"] = {"uniform": summary(base["uniform"]), "unigram": summary(base["unigram"])}
        bigram = BigramLM(tok.vocab_size)
        hist, _, secs = train_model(bigram, train_data, val_data, 64, args.ablation_steps, 32, 1e-1,
                                    eval_every, label="bigram")
        results["baselines"]["bigram"] = {**summary(hist[-1]["val_loss"]), "params": bigram.num_params(),
                                          "train_time_s": round(secs, 1)}
        results["baselines"]["bigram"]["sample"] = sample_text(bigram, tok, "ROMEO:\n", 200, 0.8, seed=7)

    # ---------- 2. Ablations: same small budget, one thing changed at a time ----------
    if not args.main_only:
        small = dict(vocab_size=tok.vocab_size, n_embd=128, n_layer=4, n_head=4, block_size=64)
        ablations = {
            "full": {},
            "no_positional_embedding": {"use_pos_emb": False},
            "no_residual_connections": {"use_residual": False},
            "single_head": {"n_head": 1},
            "context_8_chars": {"block_size": 8},
        }
        results["ablations"] = {}
        for name, change in ablations.items():
            cfg = GPTConfig(**{**small, **change})
            m = GPT(cfg)
            hist, _, secs = train_model(m, train_data, val_data, cfg.block_size, args.ablation_steps, 32, 2e-3,
                                        eval_every, seed=0, label=name)
            results["ablations"][name] = {**summary(hist[-1]["val_loss"]), "params": m.num_params(),
                                          "train_time_s": round(secs, 1), "change": change, "history": hist}

    # ---------- 3. Main model ----------
    cfg = GPTConfig(vocab_size=tok.vocab_size, n_embd=128, n_layer=4, n_head=4, block_size=128, dropout=0.1)
    model = GPT(cfg)
    print(f"main model: {model.num_params():,} parameters")
    sample_at = sorted({0, args.steps // 10, args.steps // 3, args.steps})
    hist, progress_samples, secs = train_model(model, train_data, val_data, cfg.block_size, args.steps, 16, 2e-3,
                                               max(10, args.steps // 15), tok=tok, sample_at=sample_at,
                                               seed=0, label="main")
    results["main"] = {**summary(hist[-1]["val_loss"]), "params": model.num_params(), "config": cfg.to_dict(),
                       "steps": args.steps, "batch_size": 16, "train_time_s": round(secs, 1), "history": hist,
                       "final_train_loss": round(hist[-1]["train_loss"], 4)}

    temps = {}
    for t in (0.2, 0.8, 1.5):
        temps[t] = sample_text(model, tok, "ROMEO:\n", 300, temperature=t, seed=11)

    (ROOT / "checkpoints").mkdir(exist_ok=True)
    torch.save({"model": model.state_dict(), "config": cfg.to_dict(), "chars": tok.chars},
               ROOT / "checkpoints" / "mini_gpt.pt")

    out_name = "results_quick.json" if args.quick else "results.json"
    (ROOT / out_name).write_text(json.dumps(results, indent=2))
    write_samples(progress_samples, temps, results, quick=args.quick)
    if not args.quick:
        from plots import make_all_plots
        make_all_plots(results, model, tok)
    print(f"saved {out_name}, checkpoints/mini_gpt.pt")


def write_samples(progress, temps, results, quick=False):
    lines = ["# Samples from the mini GPT", "",
             "All samples start from the prompt `ROMEO:` and are generated one character at a time.", ""]
    if "baselines" in results:
        lines += ["## Bigram baseline (looks only at the previous character)", "", "```",
                  results["baselines"]["bigram"]["sample"], "```", ""]
    lines += ["## The GPT as it trains (temperature 0.8)", ""]
    for step, s in sorted(progress.items()):
        lines += [f"### After {step} steps", "", "```", s, "```", ""]
    lines += ["## Temperature (final model)", ""]
    for t, s in temps.items():
        lines += [f"### Temperature {t}", "", "```", s, "```", ""]
    (ROOT / ("samples_quick.md" if quick else "samples.md")).write_text("\n".join(lines))


if __name__ == "__main__":
    main()
