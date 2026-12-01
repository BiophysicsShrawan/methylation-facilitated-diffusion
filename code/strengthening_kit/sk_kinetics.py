#!/usr/bin/env python3
"""
sk_kinetics.py -- exact kinetic readouts of the published model, the ones the
paper says equilibrium data cannot provide.

The bound protein hops on a 1-bp lattice with rates that obey detailed balance
on U(x) and give local diffusivity D(x) = D0 exp(-U); it unbinds at
koff0 exp(U); unbound, its coordinate diffuses with D3D and it rebinds at kon
where it is (reflecting window ends). This is the continuous-time version of
the Euler-Maruyama scheme in myc_facilitated_diffusion._simulate_core.

  search time : mean first-passage time to the motif (|x - c| <= r, bound),
                averaged over a uniformly random starting position (bound)
  residence   : mean time a protein that is bound inside a region stays there
                before it slides out or unbinds (start drawn from equilibrium)

Both are linear solves (sparse; the unbound block is tridiagonal because the
unbound coordinate diffuses), so all sites take minutes on one core.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def hop_rates(U, D0):
    """Rates i->i+1 (fwd) and i+1->i (bwd) on a 1-bp grid; detailed balance on U."""
    U = np.asarray(U, float)
    Umid = 0.5 * (U[:-1] + U[1:])
    Dmid = D0 * np.exp(-Umid)
    fwd = Dmid * np.exp(0.5 * (U[:-1] - U[1:]))
    bwd = Dmid * np.exp(0.5 * (U[1:] - U[:-1]))
    return fwd, bwd


def mfpt(U, target, D0, d3d, koff0, kon):
    """Returns (T_bound, S_unbound) mean times to reach `target` (bool array) while bound."""
    U = np.asarray(U, float)
    N = len(U)
    fwd, bwd = hop_rates(U, D0)
    koff = koff0 * np.exp(U)
    out_rate = np.zeros(N)
    out_rate[:-1] += fwd
    out_rate[1:] += bwd
    nt = ~np.asarray(target, bool)
    sB, sS = 1.0 / D0, 1.0 / d3d
    i = np.arange(N)
    rows, cols, vals = [], [], []
    # bound rows (non-target): (out+koff) T_i - fwd_i T_{i+1} - bwd_{i-1} T_{i-1} - koff_i S_i = 1
    ib = i[nt]
    rows += [ib]; cols += [ib]; vals += [(out_rate[ib] + koff[ib]) * sB]
    up = ib[ib < N - 1]
    rows += [up]; cols += [up + 1]; vals += [-fwd[up] * sB]
    lo = ib[ib > 0]
    rows += [lo]; cols += [lo - 1]; vals += [-bwd[lo - 1] * sB]
    rows += [ib]; cols += [N + ib]; vals += [-koff[ib] * sB]
    # target rows: T_i = 0
    it = i[~nt]
    rows += [it]; cols += [it]; vals += [np.ones(len(it))]
    # unbound rows: (kon + nb*d3d) S_i - d3d S_{i+-1} - kon T_i = 1   (reflecting ends)
    nb = np.full(N, 2.0)
    nb[0] = nb[-1] = 1.0
    rows += [N + i]; cols += [N + i]; vals += [(kon + nb * d3d) * sS]
    rows += [N + i[:-1]]; cols += [N + i[:-1] + 1]; vals += [-np.ones(N - 1)]
    rows += [N + i[1:]]; cols += [N + i[1:] - 1]; vals += [-np.ones(N - 1)]
    rows += [N + i]; cols += [i]; vals += [-kon * sS * np.ones(N)]
    A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(2 * N, 2 * N))
    rhs = np.concatenate([np.where(nt, sB, 0.0), np.full(N, sS)])
    x = spla.spsolve(A, rhs)
    return x[:N], x[N:]


def residence(U, region, D0, koff0):
    """Mean exit time from `region` (slide out or unbind), start ~ exp(-U) inside it."""
    U = np.asarray(U, float)
    fwd, bwd = hop_rates(U, D0)
    koff = koff0 * np.exp(U)
    idx = np.flatnonzero(region)
    n = len(idx)
    out_rate = np.zeros(len(U))
    out_rate[:-1] += fwd
    out_rate[1:] += bwd
    diag = (out_rate[idx] + koff[idx]) / D0
    up = np.zeros(n - 1)
    dn = np.zeros(n - 1)
    contig = np.diff(idx) == 1
    up[contig] = -fwd[idx[:-1][contig]] / D0
    dn[contig] = -bwd[idx[:-1][contig]] / D0
    A = sp.diags([dn, diag, up], [-1, 0, 1], format="csc")
    E = spla.spsolve(A, np.full(n, 1.0 / D0))
    w = np.exp(-U[idx])
    return float(np.sum(w * E) / np.sum(w))


def readouts(U, centre_index, D0, d3d, koff0, kon, target_r=6, res_r=(6, 50)):
    N = len(U)
    x = np.arange(N)
    target = np.abs(x - centre_index) <= target_r
    T, S = mfpt(U, target, D0, d3d, koff0, kon)
    w = np.exp(-np.asarray(U))
    out = {"search_uniform": float(T.mean()), "search_equilibrium": float(np.sum(w * T) / np.sum(w))}
    for r in res_r:
        out["residence_{}".format(r)] = residence(U, np.abs(x - centre_index) <= r, D0, koff0)
    return out


# ---------------------------------------------------------------------------
# Self-tests (run by 06_kinetic_readouts.py --selftest; no data needed)
# ---------------------------------------------------------------------------
def selftest_analytic(D0=1e6):
    """No unbinding, flat landscape: mean first-passage time from a uniform
    start to one end of a reflecting segment of length l is l^2/(3 D0)."""
    l = 2000
    U = np.zeros(l + 1)
    target = np.zeros(l + 1, bool)
    target[0] = True
    T, _ = mfpt(U, target, D0, 5e7, 1e-12, 4.0)
    expect = l ** 2 / (3 * D0)
    return float(T.mean()), float(expect)


def simulate_fpt(U, centre_index, start_index, D0, d3d, koff0, kon, target_r, n_traj=1000, dt=1.8e-5,
                 t_max=20.0, seed=7):
    """Vectorised Euler-Maruyama with the published update rule (clamped edges,
    nearest-grid lookup, D' drift term); first time bound within target_r."""
    rng = np.random.default_rng(seed)
    U = np.asarray(U, float)
    N = len(U)
    D = np.maximum(D0 * np.exp(-U), 1e-6)
    gU, gD = np.gradient(U), np.gradient(D)
    x = np.full(n_traj, float(start_index))
    bound = np.ones(n_traj, bool)
    t_hit = np.full(n_traj, np.nan)
    alive = np.ones(n_traj, bool)
    steps = int(t_max / dt)
    for k in range(1, steps + 1):
        a = np.flatnonzero(alive)
        if len(a) == 0:
            break
        xi = x[a]
        idx = np.clip(np.rint(xi).astype(np.int64), 0, N - 1)
        b = bound[a]
        z = rng.standard_normal(len(a))
        Dv = D[idx]
        step_b = (gD[idx] - Dv * gU[idx]) * dt + np.sqrt(2 * Dv * dt) * z
        step_u = np.sqrt(2 * d3d * dt) * z
        xn = xi + np.where(b, step_b, step_u)
        u = rng.random(len(a))
        p_off = koff0 * np.exp(U[idx]) * dt
        p_on = kon * dt
        bn = np.where(b, ~(u < p_off), u < p_on)
        xn = np.clip(xn, 0.0, N - 1.0)
        x[a], bound[a] = xn, bn
        hit = bn & (np.abs(xn - centre_index) <= target_r)
        if hit.any():
            h = a[hit]
            t_hit[h] = k * dt
            alive[h] = False
    return t_hit


def selftest_simulation(D0=1e6, d3d=5e7, koff0=2.0, kon=4.0, n_traj=1000, seed=7):
    """Small window with a methylation-like landscape: exact solve vs simulation."""
    rng = np.random.default_rng(seed)
    N = 1201
    f = np.convolve(rng.random(N), np.ones(25) / 25, mode="same")
    U = 1.5 * (f - f.min()) / (f.max() - f.min())
    centre, start, r = 300, 800, 25
    target = np.abs(np.arange(N) - centre) <= r
    T, _ = mfpt(U, target, D0, d3d, koff0, kon)
    th = simulate_fpt(U, centre, start, D0, d3d, koff0, kon, r, n_traj=n_traj, seed=seed)
    ok = np.isfinite(th)
    return {"exact": float(T[start]), "simulated": float(np.mean(th[ok])),
            "sem": float(np.std(th[ok], ddof=1) / np.sqrt(ok.sum())), "n_hit": int(ok.sum()), "n": int(n_traj)}
