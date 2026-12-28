import pytest
import torch

from src.patching.path_patch import head_paths
from src.patching.patcher import (STRATEGIES, ActivationPatcher, logit_diff, make_pairs,
                                  recovery, sample_pairs)


@pytest.fixture
def patcher(ctx):
    return ActivationPatcher(ctx.model, ctx.p, *ctx.all_pairs(), strategy="a", seed=0)


def test_patching_everything_recovers_100_percent(patcher):
    cfg = patcher.model.cfg
    patched = patcher.patch(range(cfg.n_heads), range(cfg.d_mlp))
    assert torch.allclose(patched, patcher.clean_diff, atol=1e-4)
    rec = patcher.recovery(patched)
    assert [t.item() for t in (rec.value, rec.low, rec.high)] == pytest.approx([1] * 3, abs=1e-4)


def test_patching_nothing_recovers_0_percent(patcher):
    rec = patcher.recovery(patcher.patch())
    assert [t.item() for t in (rec.value, rec.low, rec.high)] == pytest.approx([0] * 3, abs=1e-6)


def test_partial_patch_is_neither(patcher):
    """Guards the two tests above against a metric that ignores the patch."""
    values = patcher.recovery(patcher.each_head()).value
    assert ((values > 0.02) & (values < 0.98)).all()


def test_batch_matches_one_pair_at_a_time(patcher):
    batch = patcher.patch(heads=[1], neurons=[3, 4])
    for i in (0, 40, 168):
        single = ActivationPatcher(patcher.model, patcher.p, patcher.clean[i:i + 1],
                                   patcher.labels[i:i + 1])
        single.corrupted = patcher.corrupted[i:i + 1]
        assert single.patch(heads=[1], neurons=[3, 4]).item() == pytest.approx(
            batch[i].item(), abs=1e-4)


def test_logit_diff_by_hand():
    logits = torch.tensor([[1., 2., 6., 100.]])  # the '=' token (last) is ignored
    assert logit_diff(logits, torch.tensor([2]), 3).item() == pytest.approx(6 - 1.5)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_corruption_always_changes_the_answer_and_is_seeded(ctx, strategy):
    x, y = ctx.all_pairs()
    make = lambda s: make_pairs(x, ctx.p, strategy, torch.Generator().manual_seed(s))
    bad = make(0)
    assert ((bad[:, 0] + bad[:, 1]) % ctx.p != y).all()
    assert (bad[:, 2] == ctx.p).all() and bad[:, :2].min() >= 0 and bad[:, :2].max() < ctx.p
    assert torch.equal(bad, make(0)) and not torch.equal(bad, make(1))


@pytest.mark.parametrize("strategy", ["symmetric", "zero_ablation"])
def test_invalid_corruptions_are_refused(ctx, strategy):
    with pytest.raises(ValueError, match="removed"):
        make_pairs(ctx.all_pairs()[0], ctx.p, strategy, torch.Generator())


def test_recovery_is_a_ratio_of_means():
    """One pair with a tiny gap must not dominate, as it did with a mean of ratios."""
    clean, corrupted = torch.tensor([10., 10., 0.001]), torch.zeros(3)
    patched = torch.tensor([[5., 5., 1.]])
    mean_of_ratios = ((patched - corrupted) / (clean - corrupted)).mean()
    assert mean_of_ratios > 300
    assert recovery(patched, clean, corrupted).value.item() == pytest.approx(11 / 20.001)


def test_interval_contains_estimate_and_narrows_with_more_pairs():
    gen = torch.Generator().manual_seed(0)
    def interval(n):
        clean = 5 + torch.randn(n, generator=gen)
        r = recovery((0.4 * clean + torch.randn(n, generator=gen))[None], clean, torch.zeros(n))
        assert r.low < r.value < r.high
        return (r.high - r.low).item()
    assert interval(4000) < interval(100) / 3


def test_recovery_without_a_gap_fails():
    noise = torch.randn(50, generator=torch.Generator().manual_seed(0))
    with pytest.raises(ValueError, match="undefined"):
        recovery(noise[None], noise, noise)


def test_total_path_equals_head_patch(patcher):
    direct, via_mlp, total = head_paths(patcher, 0)
    assert torch.allclose(total, patcher.patch(heads=[0]), atol=1e-5)
    assert not torch.allclose(direct, via_mlp, atol=1e-2)


def test_sample_pairs_is_distinct_and_seeded(ctx):
    x, y = ctx.all_pairs()
    a, labels = sample_pairs(x, y, 50, seed=3)
    assert len({tuple(r) for r in a.tolist()}) == 50
    assert torch.equal(labels, (a[:, 0] + a[:, 1]) % ctx.p)
    assert torch.equal(a, sample_pairs(x, y, 50, seed=3)[0])
