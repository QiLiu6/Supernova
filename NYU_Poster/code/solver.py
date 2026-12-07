"""Least-action path of the poster's method: unbalanced transport in x = log(lambda/lambda_0) with a black-body
growth term and the brightness imposed at the hidden time (poster, Eqs. 2-5; decisions D1, D4-D6).

Continuous problem (s in [0, 1] rescaled to the gap, rho = lambda f):
    min  int_0^1 int ( w^2 + delta^2 (g - g_phys)^2 ) rho dx ds
    s.t. d_s rho + d_x(w rho) = g rho,  rho_0 = f_a,  rho_1 = f_b,  zero flux at both window edges,
         int rho_alpha dx = F_t.
With momentum m = w rho and source z = g rho every term is (linear)^2 / rho, jointly convex, and the constraints are
linear, so the minimizer is unique for delta > 0.

Discretization (finite volume on the native bins). Cells j = 0..n-1 have widths h_j in x and centre distances d_j.
Time nodes s_0 = 0 < ... < s_K = 1 with K/2 equal steps on [0, alpha] and K/2 on [alpha, 1]. Unknowns: cell masses
M[k, j] at the interior nodes and the mass Q[k, j] moved from cell j to j+1 during step k (zero through the edges).
Exact mass balance in each step defines the created mass Z[k, j] = M[k+1, j] - M[k, j] + Q[k, j] - Q[k, j-1], and
    action = sum_k [ sum_faces (Q d)^2 / (dt Mf)  +  delta^2 sum_cells (Z - dt g_phys Mbar)^2 / (dt Mbar) ],
Mbar = (M[k] + M[k+1]) / 2, Mf = d_j (Mbar_j / h_j + Mbar_{j+1} / h_{j+1}) / 2 (the face density times d).
The solver minimizes action / delta^2 = sum (Q d / delta)^2 / (dt Mf) + sum (Z - dt g_phys Mbar)^2 / (dt Mbar)
(masses and transfers divided by a common scale).
Each term is u^2 / D with u, D linear in the unknowns. Newton's method with a log barrier on the masses (barrier
weight continuation); the brightness sum M[K/2] = F_t is an equality row of every Newton step, so every iterate
satisfies it exactly.
"""
import numpy as np
from scipy import sparse as sp
from scipy.linalg import cho_solve_banded, cholesky_banded


def time_grid(alpha, K=16):
    """Node times on [0, 1] with node K // 2 exactly at alpha."""
    h = K // 2
    return np.r_[np.linspace(0, alpha, h + 1), np.linspace(alpha, 1, K - h + 1)[1:]], h


def _operators(h, d, dt, delta, g_phys):
    """Sparse maps x_full = [M (K+1)n, Q K(n-1)] -> numerators u and denominators D of the action terms."""
    n, K = len(h), len(dt)
    eye = sp.identity(n, format="csr")
    rs = sp.diags(1 / np.sqrt(dt))
    diff = sp.diags([-1.0, 1.0], [0, 1], shape=(K, K + 1))
    avg = sp.diags([0.5, 0.5], [0, 1], shape=(K, K + 1))
    out = sp.diags([1.0, -1.0], [0, -1], shape=(n, n - 1))            # net outflow of each cell
    face = sp.diags(d) @ sp.diags([0.5, 0.5], [0, 1], shape=(n - 1, n)) @ sp.diags(1 / h)
    gm = sp.diags((g_phys * dt[:, None]).ravel())                       # dt g_phys, per (step, cell)
    Mbar = sp.kron(avg, eye)
    # growth: (Z - dt g Mbar) / sqrt(dt), Z = diff M + out Q;  transport: Q (d / delta) / sqrt(dt)
    u_grow_M = sp.kron(rs, eye) @ (sp.kron(diff, eye) - gm @ Mbar)
    u_grow_W = sp.kron(rs, out)
    u_kin_W = sp.kron(rs, sp.diags(d / delta))
    A = sp.bmat([[u_grow_M, u_grow_W], [None, u_kin_W]], format="csr")
    zeros = sp.csr_matrix((Mbar.shape[0] + K * (n - 1), K * (n - 1)))
    B = sp.hstack([sp.vstack([Mbar, sp.kron(avg, face)]), zeros], format="csr")
    return A, B


def _cell_major(n, K):
    """Permutation of the free unknowns [M (K-1)n, W K(n-1)] that groups them by cell: the Hessian becomes banded."""
    n_M = (K - 1) * n
    out = []
    for j in range(n):
        out.extend((k - 1) * n + j for k in range(1, K))
        if j < n - 1:
            out.extend(n_M + k * (n - 1) + j for k in range(K))
    return np.array(out)


class BandedSPD:
    """Cholesky factorization of a sparse SPD matrix that is banded after the permutation `perm`."""

    def __init__(self, H, perm):
        Hp = H.tocsr()[perm][:, perm].todia()
        bw = int(Hp.offsets.max())
        ab = np.zeros((bw + 1, Hp.shape[0]))
        for off, row in zip(Hp.offsets, Hp.data):
            if off >= 0:
                ab[bw - off] += row                       # dia: data[k, j] = H[j - off, j]
        self.perm, self.shift = perm, 0.0
        diag = ab[bw].copy()
        for rel in (0.0, 1e-12, 1e-10, 1e-8, 1e-6):       # H is PSD but can be near-singular: tiny diagonal shift
            try:
                ab[bw] = diag * (1 + rel)
                self.cb, self.shift = cholesky_banded(ab, lower=False), rel
                return
            except np.linalg.LinAlgError:
                continue
        raise np.linalg.LinAlgError("Hessian not positive definite even with a 1e-6 diagonal shift")

    def solve(self, b):
        out = np.empty_like(b)
        out[self.perm] = cho_solve_banded((self.cb, False), b[self.perm])
        return out


def initial_path(M_a, M_b, alpha, F_t, times, R=None):
    """R times the geometric path of M / R (R = 1 if None), rescaled smoothly to have brightness F_t at alpha."""
    if R is None:
        R = np.ones((len(times), M_a.size))
    s = times[:, None]
    path = R * (M_a / R[0]) ** (1 - s) * (M_b / R[-1]) ** s
    if F_t is not None:
        h = int(np.argmin(abs(times - alpha)))
        c = np.log(F_t / path[h].sum())
        path *= np.exp(c * np.interp(times, [0, alpha, 1], [0, 1, 0]))[:, None]
    return path


def solve(M_a, M_b, alpha, F_t, edges, delta, g_phys=None, R=None, K=16, tol=1e-10, max_iter=300, start=None, mu_start=0.0,
          verbose=False):
    """Least-action path from M_a to M_b with sum M_alpha = F_t (F_t=None: no brightness constraint).

    M_a, M_b   (n,) positive bin masses on the cells with wavelength `edges` (n+1,)
    delta      transport-vs-growth coefficient (> 0), in units of x = ln(lambda)
    g_phys     (K, n) growth rate per step and cell (None: 0)
    R          (K+1, n) reference path used only for the starting point (None: plain geometric path)
    start      warm start: the info of an earlier solve of the same triplet (its path and Q), e.g. at another delta
    mu_start   log10 of the first barrier weight relative to the start's action per mass (0 cold; ~-4 warm)
    Returns (M_alpha, info): info = action, iterations, converged, path (K+1, n), Q (K, n-1), times, decrement.
    """
    from data import grid
    M_a, M_b = np.asarray(M_a, float), np.asarray(M_b, float)
    n = M_a.size
    times, hk = time_grid(alpha, K)
    dt = np.diff(times)
    h, d = grid(edges)
    g = np.zeros((K, n)) if g_phys is None else np.asarray(g_phys, float)
    scale = 0.5 * (M_a.mean() + M_b.mean())
    A, B = _operators(h, d, dt, delta, g)
    n_W = K * (n - 1)
    if start is None:
        full = np.r_[initial_path(M_a, M_b, alpha, F_t, times, R).ravel() / scale, np.zeros(n_W)]
    else:
        full = np.r_[start["path"].ravel(), start["Q"].ravel()] / scale
        full[:n], full[K * n:(K + 1) * n] = M_a / scale, M_b / scale
    fixed = np.r_[0:n, K * n:(K + 1) * n]
    free = np.setdiff1d(np.arange(full.size), fixed)
    a0, b0 = A[:, fixed] @ full[fixed], B[:, fixed] @ full[fixed]
    A, B, x = A[:, free].tocsr(), B[:, free].tocsr(), full[free]
    BT = B.T.tocsr()
    n_M = (K - 1) * n
    perm = _cell_major(n, K)
    c = np.zeros(x.size)
    if F_t is not None:
        c[(hk - 1) * n:hk * n] = 1.0

    def parts(x):
        u, D = A @ x + a0, B @ x + b0
        return u, D, u / D

    def merit(x, mu):
        if np.any(x[:n_M] <= 0):
            return np.inf
        u, D, r = parts(x)
        if np.any(D <= 0):
            return np.inf
        return float(u @ r) - mu * np.log(x[:n_M]).sum()

    it, converged, decrement = 0, False, np.nan
    obj0 = float(parts(x)[0] @ parts(x)[2])
    for mu in obj0 * 10.0 ** np.arange(mu_start, -15.0, -1.0) / n_M:  # barrier continuation (central path)
        converged = False
        for _ in range(max_iter):
            it += 1
            u, D, r = parts(x)
            grad = 2 * (A.T @ r) - BT @ (r * r)
            grad[:n_M] -= mu / x[:n_M]
            J = (A - sp.diags(r) @ B).tocsr()
            H = 2 * (J.T @ sp.diags(1 / D) @ J)
            H = (H + sp.diags(np.r_[mu / x[:n_M] ** 2, np.zeros(n_W)])).tocsc()
            lu = BandedSPD(H, perm)
            step = -lu.solve(grad)
            if F_t is not None:                                          # project on {c . step = 0}
                y = lu.solve(c)
                step -= y * (c @ step) / (c @ y)
            decrement = float(-grad @ step)
            f0 = merit(x, mu)
            if decrement <= tol * max(abs(f0), 1.0):
                converged = True
                break
            t = 1.0
            neg = step[:n_M] < 0
            if neg.any():
                t = min(1.0, 0.99 * float(np.min(-x[:n_M][neg] / step[:n_M][neg])))
            while merit(x + t * step, mu) > f0 - 0.25 * t * decrement and t > 1e-14:
                t *= 0.5
            x = x + t * step
            if verbose:
                print(f"mu {mu:.1e} it {it} t {t:.2e} dec {decrement:.2e} f {f0:.6e} shift {lu.shift:g}")

    full[free] = x
    path = full[:(K + 1) * n].reshape(K + 1, n) * scale
    Q = full[(K + 1) * n:].reshape(K, n - 1)
    u, D, r = parts(x)
    info = dict(action=float(u @ r) * scale * delta ** 2, iterations=it, converged=converged, path=path,
                Q=Q * scale, times=times, decrement=decrement)
    return path[hk], info
