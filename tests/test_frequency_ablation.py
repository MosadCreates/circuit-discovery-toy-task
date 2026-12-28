import math

import pytest
import torch

from src.analysis.frequency_ablation import (key_frequencies, logits_with_embedding, part,
                                             sum_part)
from src.data.modular_addition import ModularAdditionDataset

P = 113


def wave(k, phase=0.3):
    return torch.cos(2 * math.pi * k * torch.arange(P, dtype=torch.float64) / P + phase)


def test_key_frequencies_finds_a_planted_set_and_no_more():
    noise = 1e-3 * torch.randn(3, P, generator=torch.Generator().manual_seed(0))
    w = torch.stack([3 * wave(7), 2 * wave(20), 2 * wave(41, 1.0)]) + 5 + noise
    key, share = key_frequencies(w, 0.9)
    assert set(key) == {7, 20, 41} and key[0] == 7 and share > 0.99


def test_part_splits_a_signal_exactly():
    w = torch.stack([wave(7) + 2 * wave(20) + 4, wave(20, 1.0)], dim=1)
    assert torch.allclose(part(w, [7])[:, 0], wave(7), atol=1e-10)
    assert part(w, [7])[:, 1].abs().max() < 1e-10
    assert torch.allclose(part(w, range(57)), w, atol=1e-10)


def test_editing_the_embedding(ctx):
    x, _ = ctx.all_pairs()
    w = ctx.model.embed.W_E.detach()[:13]
    clean = ctx.model(x)[:, -1]
    assert torch.equal(logits_with_embedding(ctx.model, x, w), clean)
    # With every frequency gone all numbers look alike, so the output cannot vary.
    blank = logits_with_embedding(ctx.model, x, w - part(w, range(1, 7)))
    assert torch.allclose(blank, blank[:1].expand_as(blank), atol=1e-4)
    # Editing by hook must equal editing the weights.
    edited = w - part(w, [2, 3])
    hooked = logits_with_embedding(ctx.model, x, edited)
    ctx.model.embed.W_E.data[:13] = edited
    assert torch.allclose(hooked, ctx.model(x)[:, -1], atol=1e-5)
    assert not torch.allclose(hooked, clean, atol=1e-2)


def test_sum_part_keeps_a_plus_b_and_ignores_a_minus_b():
    x = ModularAdditionDataset(P).inputs
    a, b = x[:, 0], x[:, 1]
    plus, minus = wave(7)[(a + b) % P], wave(7)[(a - b) % P]
    z = torch.stack([plus, minus, plus + minus + 2], dim=1)
    got = sum_part(z, x, [7], P)
    assert torch.allclose(got, torch.stack([plus, 0 * plus, plus], dim=1), atol=1e-8)
    assert sum_part(z, x, [8], P).abs().max() < 1e-8
