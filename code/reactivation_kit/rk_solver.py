#!/usr/bin/env python3
"""
rk_solver.py -- the published landscape and first-passage solver, written for
speed so that every candidate motif can be scored.

Landscape (= myc_facilitated_diffusion.build_dense_landscape): measured CpG
methylation is linearly interpolated onto every bp of the window (constant
beyond the outermost CpGs), smoothed with a Gaussian of sigma = footprint/4 in
bp, and U = U_max x smoothed methylation.

Search time (= sk_kinetics.mfpt): bound protein hops with detailed balance on
U (D = D0 exp(-U)), unbinds at koff0 exp(U), diffuses with D3D while unbound,
rebinds at kon; reflecting window ends; target = motif centre +/- 6 bp.
T_i (bound) and S_i (unbound) are interleaved, which makes the 2N x 2N system
pentadiagonal. The chain is reversible (bound weights exp(-U), unbound weights
koff0/kon), so after multiplying each row by its weight the matrix is symmetric
positive definite and a banded Cholesky solve is used (mfpt_sym, ~1 ms for the
10-kb window); mfpt_banded (banded LU on the published equations) is kept as
the reference. R00 checks both against sk_kinetics.mfpt and the landscape
against build_dense_landscape.

Demethylation scenario: every CpG keeps a fraction (1 - f) of its methylation.
Interpolation and smoothing are linear, so U_post = (1 - f) U_pre.
Feature for model C = log2(T_post / T_pre) (search time from a uniformly random
bound start); the closed-form local occupancy change is the expected-null
companion (detailed balance makes occupancy a weighted average of exp(-U)).
"""
import numpy as np
from scipy.linalg import solve_banded, solveh_banded
from scipy.ndimage import gaussian_filter1d

import rk_common as R


def landscape(pos, m, start, end, sigma, u_max):
    x = np.arange(start, end + 1)
    if len(pos) == 0:
        dense = np.zeros(len(x))
    else:
        dense = np.interp(x, pos, m)
    return u_max * gaussian_filter1d(dense, sigma)


def mfpt_banded(U, target, D0, d3d, koff0, kon):
    """Same equations as sk_kinetics.mfpt; returns (T_bound, S_unbound)."""
    U = np.asarray(U, float)
    N = len(U)
    Um = 0.5 * (U[:-1] + U[1:])
    Dm = D0 * np.exp(-Um)
    fwd = Dm * np.exp(0.5 * (U[:-1] - U[1:]))
    bwd = Dm * np.exp(0.5 * (U[1:] - U[:-1]))
    koff = koff0 * np.exp(U)
    out = np.zeros(N)
    out[:-1] += fwd
    out[1:] += bwd
    nt = ~np.asarray(target, bool)
    n = 2 * N
    ab = np.zeros((5, n))
    rhs = np.zeros(n)
    i = np.arange(N)
    rb = 2 * i                       # bound rows
    ru = 2 * i + 1                   # unbound rows
    # bound, non-target
    ib = i[nt]
    ab[2, 2 * ib] = (out[ib] + koff[ib]) / D0
    up = ib[ib < N - 1]
    ab[0, 2 * up + 2] = -fwd[up] / D0                     # A[2i, 2i+2]
    lo = ib[ib > 0]
    ab[4, 2 * lo - 2] = -bwd[lo - 1] / D0                 # A[2i, 2i-2]
    ab[1, 2 * ib + 1] = -koff[ib] / D0                    # A[2i, 2i+1]
    rhs[2 * ib] = 1.0 / D0
    # target rows: T = 0
    it = i[~nt]
    ab[2, 2 * it] = 1.0
    # unbound rows
    nb = np.full(N, 2.0)
    nb[0] = nb[-1] = 1.0
    ab[2, ru] = (kon + nb * d3d) / d3d
    ab[0, ru[:-1] + 2] = -1.0                             # A[2i+1, 2i+3]
    ab[4, ru[1:] - 2] = -1.0                              # A[2i+1, 2i-1]
    ab[3, ru - 1] = -kon / d3d                            # A[2i+1, 2i]
    rhs[ru] = 1.0 / d3d
    x = solve_banded((2, 2), ab, rhs, overwrite_ab=True, overwrite_b=True, check_finite=False)
    return x[rb], x[ru]


def mfpt_sym(U, target, D0, d3d, koff0, kon):
    """Symmetrised (detailed-balance weighted) form of the same equations; banded Cholesky."""
    U = np.asarray(U, float)
    N = len(U)
    Um = 0.5 * (U[:-1] + U[1:])
    Dm = D0 * np.exp(-Um)
    wB = np.exp(-U)
    wU = koff0 / kon
    fwd = Dm * np.exp(0.5 * (U[:-1] - U[1:]))
    bwd = Dm * np.exp(0.5 * (U[1:] - U[:-1]))
    koff = koff0 * np.exp(U)
    out = np.zeros(N)
    out[:-1] += fwd
    out[1:] += bwd
    nt = ~np.asarray(target, bool)
    n = 2 * N
    ab = np.zeros((3, n))                   # lower form: ab[0] diagonal, ab[1] A[j+1, j], ab[2] A[j+2, j]
    rhs = np.zeros(n)
    i = np.arange(N)
    dB = wB * (out + koff)
    dB[~nt] = 1.0
    ab[0, 2 * i] = dB
    rhs[2 * i] = np.where(nt, wB, 0.0)
    nb = np.full(N, 2.0)
    nb[0] = nb[-1] = 1.0
    ab[0, 2 * i + 1] = wU * (kon + nb * d3d)
    rhs[2 * i + 1] = wU
    ab[1, 2 * i] = np.where(nt, -koff0, 0.0)              # T_i - S_i
    cTT = -Dm * np.exp(-Um)                                # T_i - T_{i+1} (weighted hop rate, symmetric)
    cTT[~(nt[:-1] & nt[1:])] = 0.0
    ab[2, 2 * i[:-1]] = cTT
    ab[2, 2 * i[:-1] + 1] = -wU * d3d                      # S_i - S_{i+1}
    x = solveh_banded(ab, rhs, lower=True, overwrite_ab=True, overwrite_b=True, check_finite=False)
    return x[0::2], x[1::2]


def search_time(U, target, D0, k):
    T, _ = mfpt_sym(U, target, D0, k["D3D"], k["K_OFF0"], k["K_ON"])
    return float(T.mean())


def local_occ(U, centre_idx, k):
    w = np.exp(-U)
    tau = w.mean() / k["K_OFF0"]
    lo, hi = max(0, centre_idx - k["OCC_FLANK"]), centre_idx + k["OCC_FLANK"] + 1
    return float((k["K_ON"] / k["K_OFF0"]) * (w[lo:hi].sum() / len(w)) / (1.0 + k["K_ON"] * tau))


class Scorer:
    """Scores one site: pre-treatment search time for each D0 and the change for each (f, D0) and occupancy."""

    def __init__(self, k, half=R.HALF_WIN, f_grid=R.F_GRID, d0_grid=R.D0_GRID, target_r=R.TARGET_R):
        self.k, self.half, self.f_grid, self.d0_grid = k, half, list(f_grid), list(d0_grid)
        N = 2 * half + 1
        self.c_idx = half
        self.target = np.abs(np.arange(N) - half) <= target_r
        self.T_flat = {d0: search_time(np.zeros(N), self.target, d0, k) for d0 in self.d0_grid}
        self.occ_flat = local_occ(np.zeros(N), half, k)

    def U(self, pos, m, centre):
        return landscape(pos, m, centre - self.half, centre + self.half, self.k["SIGMA"], self.k["U_MAX"])

    def score(self, U, variants=None):
        """variants: list of (f, d0) to compute (default: full grid). Returns dict."""
        out = {}
        occ0 = local_occ(U, self.c_idx, self.k)
        for f in self.f_grid:
            occ1 = self.occ_flat if f >= 1 else local_occ((1 - f) * U, self.c_idx, self.k)
            out[R.occ_col(f)] = float(np.log2(occ1 / occ0))
        todo = variants or [(f, d0) for f in self.f_grid for d0 in self.d0_grid]
        base = {}
        for f, d0 in todo:
            if d0 not in base:
                base[d0] = search_time(U, self.target, d0, self.k)
                out["logT_pre_D{:.0e}".format(d0).replace("e+0", "e")] = float(np.log2(base[d0]))
            Tp = self.T_flat[d0] if f >= 1 else search_time((1 - f) * U, self.target, d0, self.k)
            out[R.solver_col(f, d0)] = float(np.log2(Tp / base[d0]))
        return out


# ---------------------------------------------------------------------------
# Within-band shuffles (positions fixed, values permuted within each band and side)
# ---------------------------------------------------------------------------
def band_index(pos, motif_start, strand, L, bands=R.BANDS):
    """For CpG units (C position): side code (0 'up', 1 'dn', -1 motif window) and band index (-1 outside)."""
    pos = np.asarray(pos, np.int64)
    ms = int(motif_start)
    in_motif = (pos >= ms - 3) & (pos <= ms + L + 2)
    left = ms - pos
    right = pos - (ms + L - 1)
    gap = np.where(pos < ms, left, right)
    is_left = pos < ms
    up = is_left if strand == "+" else ~is_left
    side = np.where(up, 0, 1)
    side[in_motif] = -1
    edges = np.array([b[0] for b in bands] + [bands[-1][1]])
    bi = np.searchsorted(edges, gap, side="right") - 1
    bi[(gap < edges[0]) | (gap >= edges[-1]) | in_motif] = -1
    return side, bi


def shuffle_within(m, side, bi, rng, allowed_bands=None):
    """Permute methylation among CpGs that share side and band (bands not allowed stay fixed)."""
    m2 = m.copy()
    for s in (0, 1):
        for b in np.unique(bi[(side == s) & (bi >= 0)]):
            if allowed_bands is not None and b not in allowed_bands:
                continue
            idx = np.flatnonzero((side == s) & (bi == b))
            if len(idx) > 1:
                m2[idx] = m[idx[rng.permutation(len(idx))]]
    return m2
