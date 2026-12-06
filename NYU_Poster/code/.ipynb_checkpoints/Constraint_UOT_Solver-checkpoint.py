"""Wasserstein-Fisher-Rao (WFR) least-action path between two spectra with the brightness imposed at the hidden time.

Problem (time s in [0, 1] rescaled to the gap, x = Doppler velocity c ln(lambda) in km/s):

    min  int_0^1 int  rho ( |v|^2 / (2 ell^2) + g^2 / 2 )  dx ds
    s.t. d_s rho + d_x(rho v) = g rho,   rho_0 = f_a,   rho_1 = f_b,   int rho_alpha dx = F.

v is the velocity (transport) and g the growth rate. ell (km/s) sets their relative cost: flux is moved over Doppler
distances below ~ell and created/destroyed beyond. ell -> 0 is Fisher-Rao (no transport), ell -> inf balanced W2.
With momentum m = rho v and source z = g rho the integrand is (m^2 / ell^2 + z^2) / (2 rho), jointly convex; the
constraints are linear, so the minimum is unique. The brightness is a constraint of this problem, not a rescaling.

Discretization (finite volumes): K time steps with a node exactly at alpha (K/2 on each side). Unknowns: masses
M[k, j] at the interior nodes and transfers P[k, j] = mass moved from bin j to j+1 during step k (closed ends).
Per step k (length dt) and bin j, exact mass balance defines the created mass
    Z[k, j] = M[k+1, j] - M[k, j] + P[k, j] - P[k, j-1],
and the action is
    sum_k  1 / (2 dt) * [ sum_j Z^2 / Mbar  +  sum_faces (P dx / ell)^2 / Mbar_face ],
Mbar = mean of the step's two nodes, Mbar_face = mean of the two adjacent Mbar. Each term is u^2 / (2 d) with u, d
linear in the unknowns. Solved by Newton's method with the brightness as an equality row of the KKT system (every
iterate satisfies it exactly) and a log barrier on the masses.
"""
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve


def time_grid(alpha, steps=8):
    """Node times on [0, 1] with node steps//2 exactly at alpha."""
    h = steps // 2
    return np.r_[np.linspace(0, alpha, h + 1), np.linspace(alpha, 1, steps - h + 1)[1:]], h


def _operators(n, dx, dt, ell):
    """Sparse maps from (all masses, transfers) to the numerators u and denominators d of the action terms."""
    K = len(dt)
    eye, w = sp.eye(n), sp.diags(1 / np.sqrt(dt))
    diff = sp.diags([-1.0, 1.0], [0, 1], shape=(K, K + 1))
    avg = sp.diags([0.5, 0.5], [0, 1], shape=(K, K + 1))
    div = sp.diags([1.0, -1.0], [0, -1], shape=(n, n - 1))           # outflow of each bin
    face = sp.diags([0.5, 0.5], [0, 1], shape=(n - 1, n))
    if ell == 0:                                                       # Fisher-Rao: no transfers
        return sp.kron(w @ diff, eye, "csr"), sp.kron(avg, eye, "csr")
    A = sp.bmat([[sp.kron(w @ diff, eye), sp.kron(w, div)],
                 [None, sp.kron(w, sp.diags(dx / ell))]], format="csr")
    B = sp.bmat([[sp.kron(avg, eye), None], [sp.kron(avg, face), None]], format="csr")
    B = sp.hstack([B, sp.csr_matrix((B.shape[0], K * (n - 1)))], format="csr")
    return A, B


def solve(f_a, f_b, alpha, total, dx, ell, steps=8, tol=1e-11):
    """WFR path from f_a to f_b with sum(rho_alpha) = total (total=None: unconstrained geodesic).

    f_a, f_b  (n,) positive bin masses; dx (n-1,) distances between bin centres (km/s); ell same unit.
    Returns (rho_alpha, info) with info = action, iterations, converged, max_velocity (dx units per gap), path.
    """
    f_a, f_b, dx = (np.asarray(v, float) for v in (f_a, f_b, dx))
    n = f_a.size
    times, h = time_grid(alpha, steps)
    dt = np.diff(times)
    scale = max(f_a.mean(), f_b.mean())
    a, b = f_a / scale, f_b / scale

    # Start: the Fisher-Rao path (sqrt of the masses linear in time) through a node of the right brightness.
    mid = ((1 - alpha) * np.sqrt(a) + alpha * np.sqrt(b)) ** 2
    if total is not None:
        mid *= total / scale / mid.sum()
    path = np.array([((1 - s / alpha) * np.sqrt(a) + s / alpha * np.sqrt(mid)) ** 2 if s <= alpha else
                     ((1 - (s - alpha) / (1 - alpha)) * np.sqrt(mid) + (s - alpha) / (1 - alpha) * np.sqrt(b)) ** 2
                     for s in times])

    A, B = _operators(n, dx, dt, ell)
    n_tr = 0 if ell == 0 else steps * (n - 1)
    full = np.r_[path.ravel(), np.zeros(n_tr)]
    fixed = np.r_[0:n, steps * n:(steps + 1) * n]                      # the two endpoints
    free = np.setdiff1d(np.arange(full.size), fixed)
    a0, b0 = A[:, fixed] @ full[fixed], B[:, fixed] @ full[fixed]
    A, B, x = A[:, free], B[:, free], full[free]
    n_m = (steps - 1) * n                                              # free masses come first
    C = sp.csr_matrix((np.ones(n), (np.zeros(n, int), np.arange((h - 1) * n, h * n))), shape=(1, x.size))

    def objective(x, mu):
        u, d = A @ x + a0, B @ x + b0
        return 0.5 * u @ (u / d) - mu * np.log(x[:n_m]).sum()

    converged, it = False, 0
    for mu in 10.0 ** np.arange(-6, -13, -2):                          # barrier continuation
        for _ in range(100):
            it += 1
            u, d = A @ x + a0, B @ x + b0
            r = u / d
            grad = A.T @ r - 0.5 * (B.T @ r ** 2)
            grad[:n_m] -= mu / x[:n_m]
            J = A - B.multiply(r[:, None])
            H = (J.T @ J.multiply(1 / d[:, None]) + sp.diags(np.r_[mu / x[:n_m] ** 2, np.zeros(x.size - n_m)])).tocsc()
            if total is None:
                step = spsolve(H, -grad)
            else:                                                      # Newton step on {C x = const}
                step = spsolve(sp.bmat([[H, C.T], [C, None]], format="csc"), np.r_[-grad, 0.0])[:-1]
            decrement = -grad @ step
            f0 = objective(x, mu)
            if decrement < tol * max(abs(f0), 1e-12):
                converged = True
                break
            neg = step[:n_m] < 0                                       # stay inside m > 0
            t = min(1.0, 0.99 * np.min(-x[:n_m][neg] / step[:n_m][neg])) if neg.any() else 1.0
            while objective(x + t * step, mu) > f0 - 0.01 * t * decrement and t > 1e-12:
                t *= 0.5
            x = x + t * step
        else:
            converged = False

    full[free] = x
    path = full[:path.size].reshape(path.shape) * scale
    u, d = A @ x + a0, B @ x + b0
    info = dict(action=0.5 * float(u @ (u / d)) * scale, iterations=it, converged=converged, path=path, times=times)
    if ell > 0:
        P = full[path.size:].reshape(steps, n - 1)
        mbar = 0.5 * (full[:path.size].reshape(path.shape)[1:] + full[:path.size].reshape(path.shape)[:-1])
        info["max_velocity"] = float(np.max(np.abs(P * dx / (0.5 * (mbar[:, 1:] + mbar[:, :-1])) / dt[:, None])))
    return path[h], info


if __name__ == "__main__":                                             # checks
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "wfr"))
    from geodesic import constrained_geodesic

    x = np.arange(60.0)
    fa = 0.2 + np.exp(-((x - 22) / 4) ** 2)
    fb = 0.3 + 1.5 * np.exp(-((x - 30) / 4) ** 2)
    dx = np.ones(59)
    for total in (None, 25.0):
        ours, info = solve(fa, fb, 0.45, total, dx, 6.0)
        ref, _, m, _ = constrained_geodesic(fa, fb, total, 0.45, 1.0, 6.0, 8)
        print(f"total={total}: vs wfr/geodesic.py max rel diff {np.max(abs(ours / ref[m] - 1)):.1e}, "
              f"iterations {info['iterations']}, converged {info['converged']}")
    rho, _ = solve(fa, fb, 0.45, 25.0, dx, 6.0)
    print(f"brightness at alpha: {rho.sum():.15f} (target 25)")
    alpha, errs = 0.4, []
    fr = ((1 - alpha) * np.sqrt(fa) + alpha * np.sqrt(fb)) ** 2
    for steps in (4, 8, 16):
        rho, _ = solve(fa, fb, alpha, 30.0, dx, 0.0, steps)
        errs.append(np.max(abs(rho / (fr * 30 / fr.sum()) - 1)))
    print("Fisher-Rao limit (ell=0) vs rescaled sqrt mean, 4/8/16 steps:", np.round(errs, 6))
    print("Constrained vs rescaled unconstrained (ell=6): rel. shape change",
          np.max(abs(solve(fa, fb, 0.45, 40.0, dx, 6.0)[0] / 40
                     - (lambda r: r / r.sum())(solve(fa, fb, 0.45, None, dx, 6.0)[0]))))
