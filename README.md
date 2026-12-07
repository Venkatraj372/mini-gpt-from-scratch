# Day 12 / 30: Mini GPT from Scratch

A GPT-style decoder-only transformer built from scratch in PyTorch and trained character by character on Tiny Shakespeare (1.1M characters).

- **No `nn.Transformer`, no `nn.MultiheadAttention`.** Masked self-attention, multi-head splitting, the causal mask, residual connections, pre-LayerNorm, weight tying and sampling are all written out in [`model.py`](model.py) (~200 lines).
- **Baselines:** uniform guessing, letter frequency (unigram) and a bigram model.
- **Ablations:** remove one component at a time (positional embeddings, residual connections, multi-head attention, long context) to see what each one is worth.
- **Inside the model:** attention heatmaps, samples saved during training, and the effect of temperature.

Part of my **30 Days of AI** series. Previous: [Day 10 model API](https://github.com/Venkatraj372/sentiment-api-fastapi-docker) · [Day 11 NER](https://github.com/Venkatraj372/ner-document-extraction) · [all repos](https://github.com/Venkatraj372?tab=repositories)

## The model

| | |
|---|---|
| Parameters | 818,048 |
| Layers / heads / embedding size | 4 / 4 / 128 |
| Context | 128 characters |
| Vocabulary | 65 characters |
| Training | 3,000 steps × 16 sequences, AdamW, warmup + cosine LR, grad clipping |

```
tokens ─► token embedding + position embedding
        ─► [ LayerNorm → masked multi-head attention → + residual
             LayerNorm → MLP (4x, GELU)              → + residual ] × 4
        ─► LayerNorm ─► linear (tied to token embedding) ─► next-character probabilities
```

## Results

Trained on my laptop GPU (RTX 3050, 4 GB): **81 seconds** for the main model. All scores are on the held-out last 10% of the text; lower is better.

![Loss curves](plots/loss_curves.png)

| Model | Val loss (nats/char) | Bits/char | Perplexity | Params |
|---|---|---|---|---|
| Uniform guess over 65 chars | 4.174 | 6.02 | 65.0 | 0 |
| Unigram (letter frequency) | 3.347 | 4.83 | 28.4 | — |
| Bigram (previous char only) | 2.480 | 3.58 | 11.9 | 4,225 |
| **Mini GPT** | **1.723** | **2.49** | **5.6** | 818,048 |

Perplexity 5.6 means that at each step the model is, on average, about as unsure as choosing between 5–6 characters, versus 65 for random guessing and 12 for the bigram. The gap between train (1.568) and validation (1.723) loss shows mild overfitting: 1 MB of text is small.

### What it writes as it learns (prompt `ROMEO:`)

| Steps | Output |
|---|---|
| 0 | `k;;VeJ!-lwigr,t;zFJc:yZZBnqvM$FyURw...` |
| 300 | `I ther tha halthe o te cenereissas l t ouceat te...` |
| 1,000 | `I well the hat he come conersims! / Merrd the with comp ford my...` |
| 3,000 | `I will the had heart you let is a while the worth / That had my prother be the soul...` |

Random characters, then letter patterns, then real words and line breaks, then speaker names, verse layout and almost-grammar. It never understands meaning: compared with GPT-2 small it has 150x fewer parameters and about 36,000x less training text (1 MB vs 40 GB). Full samples, including temperature 0.2 / 0.8 / 1.5, are in [`samples.md`](samples.md).

### Ablations (same budget: 1,500 steps, context 64, one change each)

![Ablations](plots/ablations.png)

| Variant | Val loss | vs full model |
|---|---|---|
| Full model | **1.842** | — |
| 1 attention head instead of 4 | 1.843 | +0.001 |
| No positional embedding | 2.020 | +0.18 |
| Context of 8 characters instead of 64 | 2.117 | +0.28 |
| **No residual connections** | **3.344** | **+1.50** |

- **Without residual connections the model never learns.** Its loss sits at 3.34 for all 1,500 steps, the same as the unigram baseline (3.35): it only learned letter frequencies and was *worse than the 4K-parameter bigram*. Gradients can't get through four stacked blocks without the residual "shortcut". This is why every deep network since ResNet uses residual connections.
- **Positional embeddings matter:** without them attention only sees *which* characters came before, not their order.
- **Context matters:** with only 8 characters of context the model can't follow words across a line.
- **One head did as well as four at this tiny scale.** Multi-head attention is expected to matter more in bigger models with longer contexts. I'm reporting the result as it came out.

### Inside the attention

![Attention heads](plots/attention_heads.png)

- **Layer 1, head 3** attends almost entirely to the *previous character*, a learned bigram lookup, much like the "previous-token heads" found in interpretability research.
- **Layer 1, heads 1, 2 and 4** look at a short window of recent characters (the last few letters of the current word).
- **Layer 4, head 4** keeps attending back to the **line break after `ROMEO:`**. It has learned that where a line or speaker starts is useful information.
- Everything above the diagonal is empty: the causal mask works.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/Mac: source .venv/bin/activate)
pip install torch --index-url https://download.pytorch.org/whl/cu124   # GPU build; skip for CPU
pip install -r requirements.txt

pytest -q                 # 19 tests, a few seconds
python train.py           # baselines + 5 ablations + main model; downloads the data automatically
python generate.py --prompt "JULIET:" --chars 400 --temperature 0.8
```

Other options: `python train.py --quick` (1-minute smoke test), `python train.py --main-only`, `python generate.py --temperature 0` (greedy), `--top-k 10`.

## Files

| File | What it does |
|---|---|
| `model.py` | GPT from scratch: attention, MLP, block, model, generation; bigram baseline |
| `data.py` | Downloads Tiny Shakespeare, character tokenizer, train/val split, batching |
| `train.py` | Baselines, ablations, main training run; writes results, checkpoint, samples |
| `plots.py` | Loss curves, ablation chart, attention heatmaps |
| `generate.py` | Sample text from the trained checkpoint |
| `test_gpt.py` | Causal mask never peeks ahead, attention rows sum to 1, parameter-count formula, overfit-one-batch, generation |
| `CONCEPTS.md` | Notes: attention, positional embeddings, residuals, perplexity, temperature, interview questions |

## What the tests check
- **The causal mask works:** changing a later character never changes the predictions for earlier positions.
- **Attention is a proper weighted average:** each row sums to 1 and everything above the diagonal is zero.
- **Without positional embeddings, attention can't see order:** shuffling the earlier characters doesn't change the last prediction.
- **The parameter count matches the formula:** V·d + T·d + L·(12d² + 13d) + 2d.
- **It can learn:** the model memorises a single batch, and it beats a bigram model on repetitive text.

## Data
Tiny Shakespeare (public domain), via [karpathy/char-rnn](https://github.com/karpathy/char-rnn). The architecture follows GPT-2 and Andrej Karpathy's nanoGPT and "Let's build GPT" lecture, rewritten here with ablation switches and tests.
