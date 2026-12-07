# Day 12: Core concepts

## 1. Language modelling = next-token prediction
A language model assigns a probability to the next token given the previous ones: P(x_t | x_1 … x_{t-1}). Train it with **cross-entropy** on real text, then generate by repeatedly sampling the next token and appending it (**autoregressive** generation). ChatGPT, Claude and Llama are this same idea, scaled up and then fine-tuned (Days 22–23).

## 2. Tokenization
- **Character-level** (this project): vocabulary of 65 characters, no unknown words. The catch is long sequences, and the model has to learn spelling.
- **Subword (BPE, WordPiece, SentencePiece)**: frequent chunks like "ing" or " the" become single tokens. GPT-2 has about 50k tokens, and modern LLMs have 100k–200k. Sequences are shorter, so the same context window covers far more text.
- Loss values are only comparable between models that use the **same tokenizer**.

## 3. Measuring a language model
- **Cross-entropy loss** (nats per token): average −ln P(correct next token).
- **Bits per character** = loss / ln 2. Lower means the model compresses text better.
- **Perplexity** = e^loss, the "effective number of choices" per step. A uniform guess over 65 characters has perplexity 65.
- Always compare against baselines: uniform (ln 65 ≈ 4.17), unigram (letter frequencies), bigram (previous character only).

## 4. Embeddings
- **Token embedding**: a learned vector per token.
- **Positional embedding**: a learned vector per position. Attention on its own is order-blind, so without positions "dog bites man" and "man bites dog" look like the same set of tokens. Alternatives: sinusoidal (the original Transformer), **RoPE** (Llama), ALiBi.
- **Weight tying**: the output layer reuses the token embedding matrix, which saves parameters and usually helps.

## 5. Self-attention
For each position, compute a **query** (what am I looking for?), a **key** (what do I contain?) and a **value** (what do I pass on?).

`Attention(Q, K, V) = softmax(Q Kᵀ / √d_k) V`

- **Scaling by √d_k** keeps the dot products from growing with the dimension. Without it, softmax saturates and gradients vanish.
- **Causal mask**: scores for future positions are set to −∞ before the softmax, so position t only sees positions ≤ t. That is what makes it a *decoder* (GPT) rather than an *encoder* (BERT, Day 9).
- **Multi-head**: split d_model into h heads that attend independently (one head may track the previous character, another the start of the word or line), then concatenate them and project.
- Cost is **O(T²)** in sequence length, which is why long context windows are expensive (FlashAttention, KV caching and sliding windows all address this).

## 6. The transformer block
```
x = x + Attention(LayerNorm(x))    # communicate between positions
x = x + MLP(LayerNorm(x))          # compute at each position (expand 4x, GELU, project back)
```
- **Residual connections** create a "residual stream" that each layer adds to. Gradients flow straight through, so deep stacks train.
- **Pre-LayerNorm** (GPT-2 onwards) trains more stably than the original post-LN. Modern models often use RMSNorm.
- Parameters per block ≈ **12·d²** (4d² for attention, 8d² for the MLP).

## 7. Training details that matter
- **AdamW** with weight decay, **learning-rate warmup** followed by **cosine decay**, and **gradient clipping**.
- **Small init** (std 0.02), with the residual-output layers scaled down by 1/√(2·layers) (a GPT-2 trick).
- **Dropout** for regularisation. Watch the train vs validation gap for overfitting.
- **Overfit one batch first**: if a model can't memorise a single batch, there's a bug.

## 8. Sampling
- **Temperature** divides the logits before the softmax. Below 1 is sharper and safer but repetitive; above 1 is flatter, more creative and more broken. Temperature 0 is greedy decoding.
- **Top-k / top-p (nucleus)**: sample only from the k most likely tokens, or the smallest set covering probability p. This cuts off the long tail of nonsense.

## 9. From this mini GPT to real LLMs
| | This project | GPT-2 small | Modern LLMs |
|---|---|---|---|
| Parameters | 0.8M | 124M | 7B–1T+ |
| Context | 128 chars | 1,024 tokens | 128k–1M+ tokens |
| Training data | 1 MB | 40 GB | 10–30+ trillion tokens |
| Tokenizer | characters | BPE 50k | BPE 100k+ |

The architecture is almost the same. Modern models change details (RoPE, RMSNorm, SwiGLU, grouped-query attention, mixture of experts), then add **instruction tuning** and **RLHF/DPO** to turn a text-continuer into an assistant.

## 10. Interview questions
1. Why divide by √d_k in attention?
2. What does the causal mask do, and how is GPT different from BERT?
3. Why are positional encodings needed?
4. Why do residual connections help deep networks train?
5. What is perplexity? Can you compare perplexities across tokenizers?
6. How does temperature change generation? What do top-k and top-p do?
7. What is the time and memory complexity of self-attention in sequence length?
8. What is a KV cache, and why does it speed up generation?
9. Roughly how many parameters does a transformer block have, in terms of d_model?
10. Pre-LN vs post-LN: what's the difference?
