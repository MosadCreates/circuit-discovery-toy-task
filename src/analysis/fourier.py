"""Fourier tools over Z/pZ (p odd).

Component index vs frequency: the basis has p components, ordered
[constant, cos 1, sin 1, cos 2, sin 2, ...], but only (p-1)/2 nonzero frequencies.
A frequency's energy is its cos and sin parts together, because the split between them
is only a choice of phase.
"""
import math

import torch


def fourier_basis(p, device="cpu", dtype=torch.float32):
    """Return (basis [p, p] with one orthonormal vector per ROW, frequency of each row)."""
    if p % 2 == 0:
        raise ValueError("p must be odd")
    n = torch.arange(p, dtype=torch.float64)
    k = torch.arange(1, (p - 1) // 2 + 1, dtype=torch.float64)
    # Reduce k*n mod p first, which keeps the angles small and accurate.
    angle = 2 * math.pi * ((k[:, None] * n) % p) / p
    waves = torch.stack([angle.cos(), angle.sin()], dim=1).reshape(p - 1, p) * math.sqrt(2 / p)
    basis = torch.cat([torch.full((1, p), 1 / math.sqrt(p), dtype=torch.float64), waves])
    freqs = torch.cat([torch.zeros(1), k.repeat_interleave(2)]).long()
    return basis.to(device, dtype), freqs.to(device)


def fourier_transform(x, basis):
    """Coefficients of x along its last dimension, which must index tokens 0..p-1."""
    return x @ basis.T


def inverse_fourier_transform(coeffs, basis):
    return coeffs @ basis


def fourier_transform_2d(grid, basis):
    """Coefficients of grid[..., a, b]. Basis vectors are rows, so this is B @ grid @ B.T."""
    return basis @ grid @ basis.T


def frequency_energy(x):
    """Energy per true frequency k = 0..(p-1)/2, summed over every row of x [..., p]."""
    p = x.shape[-1]
    basis, freqs = fourier_basis(p, x.device, torch.float64)
    energy = fourier_transform(x.double().reshape(-1, p), basis).square().sum(0)
    return torch.zeros((p + 1) // 2, dtype=torch.float64, device=x.device).index_add_(
        0, freqs, energy)


def top_frequency_share(x, ks=(1, 3, 5, 10)):
    """Share of non-constant energy in the top-K frequencies, chosen once for the matrix.

    `uniform_share` is what a perfectly flat spectrum would give.
    """
    energy = frequency_energy(x)[1:]
    order = energy.argsort(descending=True)
    share = energy[order].cumsum(0) / energy.sum()
    n = len(energy)
    return {"n_frequencies": n,
            "frequencies_by_energy": (order + 1).tolist(),
            "energy_share_by_frequency": (energy / energy.sum()).tolist(),
            "top_k_share": {str(k): share[k - 1].item() for k in ks if k <= n},
            "uniform_share": {str(k): k / n for k in ks if k <= n}}


def sum_and_difference_energy(grids):
    """How much of each neuron's variation is a function of a+b, and how much of a-b.

    grids: [neurons, p, p], activation indexed by (a, b). Returns two [neurons, (p-1)/2]
    tensors, as shares of non-constant energy, for frequencies 1..(p-1)/2.

    cos k(a+b) = CC - SS and sin k(a+b) = SC + CS, while cos k(a-b) = CC + SS and
    sin k(a-b) = SC - CS. Using both cos and sin makes the result independent of phase.
    """
    p = grids.shape[-1]
    basis, _ = fourier_basis(p, grids.device, torch.float64)
    f = fourier_transform_2d(grids.double(), basis)
    total = f.square().sum((-1, -2)) - f[:, 0, 0].square()
    cos = torch.arange(1, p, 2, device=grids.device)
    sin = cos + 1
    cc, ss, sc, cs = f[:, cos, cos], f[:, sin, sin], f[:, sin, cos], f[:, cos, sin]
    scale = 2 * total.clamp(min=1e-12)[:, None]
    return (((cc - ss) ** 2 + (sc + cs) ** 2) / scale,
            ((cc + ss) ** 2 + (sc - cs) ** 2) / scale)
