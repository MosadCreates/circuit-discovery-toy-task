import math

import pytest
import torch

from src.analysis.fourier import (fourier_basis, fourier_transform, fourier_transform_2d,
                                  frequency_energy, inverse_fourier_transform,
                                  sum_and_difference_energy, top_frequency_share)

P = 113


@pytest.mark.parametrize("p", [13, 47, 113])
def test_round_trip(p):
    basis, _ = fourier_basis(p, dtype=torch.float64)
    x = torch.randn(5, p, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    coeffs = fourier_transform(x, basis)
    assert torch.allclose(inverse_fourier_transform(coeffs, basis), x, atol=1e-12)
    assert torch.allclose(coeffs.square().sum(), x.square().sum())


def test_2d_round_trip():
    basis, _ = fourier_basis(P, dtype=torch.float64)
    grid = torch.randn(P, P, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    back = basis.T @ fourier_transform_2d(grid, basis) @ basis
    assert torch.allclose(back, grid, atol=1e-12)


def wave(k, phase=0.0):
    return torch.cos(2 * math.pi * k * torch.arange(P, dtype=torch.float64) / P + phase)


def test_frequency_energy_combines_sin_and_cos():
    """A single wave is one frequency at any phase."""
    for phase in (0.0, 0.7, math.pi / 2):
        energy = frequency_energy(wave(5, phase))
        assert energy.argmax() == 5
        assert (energy[5] / energy.sum()).item() == pytest.approx(1)


def test_top_frequencies_are_chosen_once_for_the_matrix():
    """Rows using different frequencies are not concentrated. Per-row top-1 would say 100%."""
    share = top_frequency_share(torch.stack([wave(k) for k in range(1, 11)]))
    assert share["top_k_share"]["1"] == pytest.approx(0.1)
    assert share["top_k_share"]["10"] == pytest.approx(1)
    assert share["n_frequencies"] == 56


def grid(sign, phase):
    n = torch.arange(P, dtype=torch.float64)
    return torch.cos(2 * math.pi * 5 * (n[:, None] + sign * n[None]) / P + phase) + 3


@pytest.mark.parametrize("phase", [0.0, 0.7, math.pi / 2])
@pytest.mark.parametrize("sign", [1, -1])
def test_sum_and_difference_neurons_are_told_apart(sign, phase):
    plus, minus = sum_and_difference_energy(grid(sign, phase)[None])
    hit, miss = (plus, minus) if sign == 1 else (minus, plus)
    assert hit[0, 4].item() == pytest.approx(1) and miss.sum().item() == pytest.approx(0, abs=1e-9)


def test_neurons_that_ignore_the_sum_score_zero():
    only_a = wave(5)[:, None].expand(P, P)
    plus, minus = sum_and_difference_energy(torch.stack([only_a, torch.ones(P, P).double()]))
    assert plus.abs().max() < 1e-9 and minus.abs().max() < 1e-9
