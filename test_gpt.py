"""Tests for the from-scratch GPT. Run: pytest -q  (a few seconds on CPU, no download needed)."""
import math

import pytest
import torch

from data import CharTokenizer, get_batch, train_val_split
from model import GPT, BigramLM, GPTConfig

TEXT = "First Citizen:\nBefore we proceed any further, hear me speak.\n\nAll:\nSpeak, speak.\n" * 20


@pytest.fixture
def tok():
    return CharTokenizer(TEXT)


def tiny_cfg(tok, **kw):
    base = dict(vocab_size=tok.vocab_size, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    return GPTConfig(**{**base, **kw})


# ---------- tokenizer and data ----------
def test_tokenizer_roundtrip(tok):
    s = "Speak, speak.\nAll:"
    assert tok.decode(tok.encode(s)) == s


def test_tokenizer_rejects_unknown_chars(tok):
    with pytest.raises(ValueError):
        tok.encode("zebra€")


def test_split_is_contiguous_and_disjoint():
    data = torch.arange(100)
    tr, va = train_val_split(data, 0.1)
    assert len(tr) == 90 and len(va) == 10
    assert tr[-1].item() == 89 and va[0].item() == 90


def test_batch_targets_are_inputs_shifted_by_one():
    data = torch.arange(1000)
    x, y = get_batch(data, block_size=8, batch_size=4)
    assert x.shape == y.shape == (4, 8)
    assert torch.equal(y[:, :-1], x[:, 1:])
    assert torch.equal(y[:, -1], x[:, -1] + 1)


# ---------- model ----------
def test_output_shapes_and_initial_loss(tok):
    torch.manual_seed(0)
    model = GPT(tiny_cfg(tok))
    x = torch.randint(tok.vocab_size, (3, 16))
    y = torch.randint(tok.vocab_size, (3, 16))
    logits, loss = model(x, y)
    assert logits.shape == (3, 16, tok.vocab_size)
    # small init => near-uniform predictions => loss close to ln(vocab)
    assert abs(loss.item() - math.log(tok.vocab_size)) < 0.2


def test_causal_mask_no_peeking_at_future(tok):
    """Changing a later character must not change predictions at earlier positions."""
    torch.manual_seed(0)
    model = GPT(tiny_cfg(tok)).eval()
    x = torch.randint(tok.vocab_size, (1, 16))
    x2 = x.clone()
    x2[0, 10:] = (x2[0, 10:] + 1) % tok.vocab_size
    l1, _ = model(x)
    l2, _ = model(x2)
    assert torch.allclose(l1[0, :10], l2[0, :10], atol=1e-6)
    assert not torch.allclose(l1[0, 10:], l2[0, 10:])


def test_attention_rows_sum_to_one_and_upper_triangle_zero(tok):
    model = GPT(tiny_cfg(tok)).eval()
    x = torch.randint(tok.vocab_size, (2, 12))
    model(x, return_attn=True)
    for a in model.attention_maps():
        assert a.shape == (2, 2, 12, 12)
        assert torch.allclose(a.sum(-1), torch.ones(2, 2, 12), atol=1e-5)
        assert torch.all(torch.triu(a, diagonal=1) == 0)


def test_weight_tying(tok):
    model = GPT(tiny_cfg(tok))
    assert model.head.weight.data_ptr() == model.tok_emb.weight.data_ptr()


def test_param_count_formula(tok):
    """Per block: 12*d^2 weights + 13*d biases/LN params. Plus embeddings and final LN."""
    cfg = tiny_cfg(tok)
    d, V, T, L = cfg.n_embd, cfg.vocab_size, cfg.block_size, cfg.n_layer
    expected = V * d + T * d + L * (12 * d * d + 13 * d) + 2 * d
    assert GPT(cfg).num_params() == expected


def test_rejects_sequence_longer_than_context(tok):
    model = GPT(tiny_cfg(tok))
    with pytest.raises(AssertionError):
        model(torch.zeros(1, 17, dtype=torch.long))


def test_without_positional_embedding_is_order_blind_for_last_token(tok):
    """No position info + causal attention: the final position sees the same *set* of tokens
    whatever their order, so its prediction is identical for a permuted prefix.
    (One layer: with more layers the earlier positions' own outputs depend on order.)"""
    torch.manual_seed(0)
    model = GPT(tiny_cfg(tok, use_pos_emb=False, n_layer=1)).eval()
    x = torch.randint(tok.vocab_size, (1, 10))
    perm = torch.cat([torch.randperm(9), torch.tensor([9])])
    l1, _ = model(x)
    l2, _ = model(x[:, perm])
    assert torch.allclose(l1[0, -1], l2[0, -1], atol=1e-5)


def test_ablation_switches_build_and_run(tok):
    for kw in ({"use_residual": False}, {"use_layernorm": False}, {"n_head": 1}, {"block_size": 4}):
        cfg = tiny_cfg(tok, **kw)
        _, loss = GPT(cfg)(torch.randint(tok.vocab_size, (2, cfg.block_size)),
                           torch.randint(tok.vocab_size, (2, cfg.block_size)))
        assert torch.isfinite(loss)


def test_n_embd_must_divide_heads(tok):
    with pytest.raises(AssertionError):
        GPT(tiny_cfg(tok, n_head=3))


# ---------- learning and generation ----------
def test_overfits_a_single_batch(tok):
    """Sanity check every from-scratch model should pass: it can memorise one batch."""
    torch.manual_seed(0)
    model = GPT(tiny_cfg(tok))
    data = torch.tensor(tok.encode(TEXT))
    x, y = get_batch(data, 16, 4, generator=torch.Generator().manual_seed(0))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(300):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1


def test_gpt_beats_bigram_on_repetitive_text(tok):
    """With context, the GPT should learn this repeated text far better than a bigram table."""
    data = torch.tensor(tok.encode(TEXT))
    results = {}
    for name, model in (("bigram", BigramLM(tok.vocab_size)), ("gpt", GPT(tiny_cfg(tok)))):
        torch.manual_seed(0)
        g = torch.Generator().manual_seed(0)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2 if name == "bigram" else 3e-3)
        for _ in range(200):
            x, y = get_batch(data, 16, 16, generator=g)
            _, loss = model(x, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        results[name] = loss.item()
    assert results["gpt"] < results["bigram"] - 0.5


def test_generate_length_and_valid_tokens(tok):
    model = GPT(tiny_cfg(tok))
    idx = torch.tensor([tok.encode("All:")])
    out = model.generate(idx, 40, temperature=1.0, top_k=5, generator=torch.Generator().manual_seed(0))
    assert out.shape == (1, 44)
    assert out[0, :4].tolist() == idx[0].tolist()      # prompt kept
    tok.decode(out[0].tolist())                        # all ids decodable


def test_generate_beyond_context_window(tok):
    model = GPT(tiny_cfg(tok))
    out = model.generate(torch.zeros(1, 1, dtype=torch.long), 50, temperature=1.0)
    assert out.shape == (1, 51)


def test_greedy_generation_is_deterministic(tok):
    model = GPT(tiny_cfg(tok))
    idx = torch.tensor([tok.encode("Speak")])
    a = model.generate(idx, 20, temperature=0)
    b = model.generate(idx, 20, temperature=0)
    assert torch.equal(a, b)


def test_top_k_1_equals_greedy(tok):
    torch.manual_seed(0)
    model = GPT(tiny_cfg(tok))
    idx = torch.tensor([tok.encode("Speak")])
    greedy = model.generate(idx, 20, temperature=0)
    topk1 = model.generate(idx, 20, temperature=1.0, top_k=1, generator=torch.Generator().manual_seed(3))
    assert torch.equal(greedy, topk1)
