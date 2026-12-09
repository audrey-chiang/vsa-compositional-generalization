"""The PoC's complex phasor VSA: n_in = 24, p = 3 (cube roots of unity).

VERBATIM from the PoC's single_object_holdout_experiment.py:
  generate_hadamard_q0_codebooks (the PoC's "hadamard_q0" arm: random signs on disjoint coordinate blocks, type on the
  first half and position on the second, not a Hadamard code), compute_type_pos_q.
RECONSTRUCTED (the PoC's versions are in modules that were not available):
  random_fixed_codebooks  -- stands in for the PoC's forked nvsa.perception.metrics.generate_IM(n_in, p, rng):
                             independent uniform cube roots of unity, rows L2-normalised.
  slot_roles              -- stands in for generate_slot_roles(n_in, p, rng):
                             unit-modulus cube roots of unity, so conj(r) is the exact inverse.
"""

from __future__ import annotations

import numpy as np
import torch

ATTR_SIZES = {"type": 5, "size": 6, "color": 10, "pos": 4}
ATTRS = ("type", "size", "color", "pos")


def generate_hadamard_q0_codebooks(n_in: int) -> dict[str, torch.Tensor]:
    # ---- verbatim from the PoC's code -------------------------------------
    if n_in % 2 != 0:
        raise ValueError("n_in must be even for the q0 proof-of-concept codebook.")

    half = n_in // 2

    def make_block_codes(num_codes: int, active_slice: slice, seed: int) -> torch.Tensor:
        rng = np.random.default_rng(seed)
        codes = np.zeros((num_codes, n_in), dtype=np.complex64)

        for i in range(num_codes):
            signs = rng.choice([1.0, -1.0], size=(active_slice.stop - active_slice.start,))
            codes[i, active_slice] = signs.astype(np.complex64)

        norms = np.linalg.norm(codes, axis=1, keepdims=True)
        codes = codes / norms
        return torch.from_numpy(codes)

    return {
        "type": make_block_codes(ATTR_SIZES["type"], slice(0, half), seed=101),
        "size": make_block_codes(ATTR_SIZES["size"], slice(0, half), seed=102),
        "color": make_block_codes(ATTR_SIZES["color"], slice(0, half), seed=103),
        "pos": make_block_codes(ATTR_SIZES["pos"], slice(half, n_in), seed=104),
    }


def _phasors(k: np.ndarray, p: int) -> np.ndarray:
    return np.exp(2j * np.pi * k.astype(np.float64) / p).astype(np.complex64)


def random_fixed_codebooks(n_in: int, p: int, rng: np.random.Generator) -> dict[str, torch.Tensor]:
    out = {}
    for a in ATTRS:
        z = _phasors(rng.integers(0, p, size=(ATTR_SIZES[a], n_in)), p)
        out[a] = torch.from_numpy(z / np.linalg.norm(z, axis=1, keepdims=True))
    return out


def slot_roles(n_in: int, p: int, rng: np.random.Generator) -> dict[str, torch.Tensor]:
    return {a: torch.from_numpy(_phasors(rng.integers(0, p, size=(n_in,)), p)) for a in ATTRS}


def build_codebooks(kind: str, n_in: int, p: int, codebook_seed: int) -> dict[str, torch.Tensor]:
    if kind == "random_fixed":
        return random_fixed_codebooks(n_in, p, np.random.default_rng(codebook_seed))
    if kind == "hadamard_q0":
        return generate_hadamard_q0_codebooks(n_in)
    raise ValueError(kind)


def compute_type_pos_q(codebooks: dict[str, torch.Tensor], roles: dict[str, torch.Tensor]) -> float:
    # ---- verbatim from the PoC's code -------------------------------------
    type_codes = codebooks["type"]
    pos_codes = codebooks["pos"]

    r_type = roles["type"]
    r_pos = roles["pos"]

    g = torch.conj(r_type) * r_pos
    eta = g.unsqueeze(0) * pos_codes
    overlaps = torch.abs(torch.matmul(torch.conj(type_codes), eta.T))

    type_norms = torch.norm(type_codes, dim=1, keepdim=True)
    eta_norms = torch.norm(eta, dim=1, keepdim=True)

    normalized = overlaps / (type_norms * eta_norms.T)

    return float(torch.max(normalized).item())


def split_reim(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Complex tensor -> (real, imag) float32 tensors. All training-time VSA arithmetic is done on
    real and imaginary parts separately, because complex support on the Apple-GPU backend is partial."""
    return t.real.float().contiguous(), t.imag.float().contiguous()
