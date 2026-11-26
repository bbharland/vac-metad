"""Multi-exponential fit, C(t) ~ sum_i a_i exp(-t/t_i).

    for n in (2, 3, 4):
        m = fit_multi_exponential(acf, n, sum_to_one=True)
        print(n, m.coeffs.round(3), m.timescales.round(1), f"cond={m.cond:.2g}")

Imports: noise.
"""

import numpy as np
from scipy.optimize import least_squares

from ..dataclass import DataClass
from .noise import acf_sigma, fit_window


def _unpack(p, n, sum_to_one):
    """Fit parameters p -> (a, t).  t = exp(log t); a = exp(log a), or softmax."""
    if sum_to_one:
        z = np.concatenate([[0.0], p[: n - 1]])
        a = np.exp(z - z.max())
        a /= a.sum()
    else:
        a = np.exp(p[:n])
    return a, np.exp(p[-n:])


def _dat_dp(a, t, sum_to_one):
    """Jacobian d(a, t)/dp of the (a, t) parametrization."""
    n = a.size
    M = np.zeros((2 * n, 2 * n - 1 if sum_to_one else 2 * n))
    if sum_to_one:  # a = softmax(0, z_2..z_n): da_i/dz_j = a_i (delta_ij - a_j)
        for j in range(1, n):
            M[:n, j - 1] = a * ((np.arange(n) == j) - a[j])
    else:
        M[:n, :n] = np.diag(a)
    M[n:, -n:] = np.diag(t)
    return M


def _jac_at(t, a, ts, s):
    """Weighted Jacobian of C(t) = sum_i a_i exp(-t/t_i) w.r.t. (a, t)."""
    E = np.exp(-t[:, None] / ts)
    return np.hstack([E, a * t[:, None] * E / ts**2]) / s[:, None]


def fit_multi_exponential(
    acf,
    n_terms,
    t_max=None,
    sum_to_one=False,
    n_starts=8,
    rng=None,
    k_sigma=3.0,
    noise_factor=1.0,
):
    """Fit C(t) ~ sum_{i=1}^{n} a_i exp(-t/t_i) on [0, t_max].

    Least squares in p = (log a_i, log t_i), weighted by 1/sigma^2 when
    acf_sigma(acf, noise_factor) exists, from n_starts starts; lowest cost wins.
    With sum_to_one, a = softmax(0, z_2..z_n), so sum_i a_i = 1.

    Parameters
    ----------
    acf : ACF DataClass (t, ct, frametime, num_frames, optional ct_err)
    n_terms : number of exponentials n
    t_max : end of the fit range (default: noise cutoff from fit_window;
        the last lag if noise-free).  Cost ~ num_points * n_starts: on the
        noise-free toy (20k lags) n=4 takes 35 s; t_max ~ 3 t_1 gives 4 s.
    sum_to_one : impose sum_i a_i = 1
    n_starts : start 0 has log-spaced t_i; the rest are log-uniform in [dt, t_max]
    rng : numpy Generator for the starts (default: seeded with 0, repeatable)
    k_sigma, noise_factor : noise cutoff, see fit_window and acf_sigma

    Returns
    -------
    DataClass with
        coeffs, timescales : a_i, t_i, slowest first
        coeffs_err, timescales_err : from the Jacobian (optimistic)
        corr : (2n, 2n) correlation matrix of (a_1..a_n, t_1..t_n)
        cond : condition number of the correlation matrix of p (> 1e4: the
            parameters are not separately determined)
        chi2_dof : reduced chi^2 (residual variance if noise-free)
        n_distinct : starts reaching the best cost (rel. 1e-6) with some t_i
            more than 5% different
        fit : model C(t) on acf.t
        t_max : fit range end
    """
    if rng is None:
        rng = np.random.default_rng(0)
    if t_max is None:
        _, t_max = fit_window(acf, t_min=0.0, k_sigma=k_sigma, noise_factor=noise_factor)
    sigma = acf_sigma(acf, noise_factor)
    sel = acf.t <= t_max
    t, c = acf.t[sel], acf.ct[sel]
    s = np.ones_like(c) if sigma is None else sigma[sel]
    n = int(n_terms)
    dt = acf.frametime

    def resid(p):
        a, ts = _unpack(p, n, sum_to_one)
        return (np.exp(-t[:, None] / ts) @ a - c) / s

    def jac(p):
        a, ts = _unpack(p, n, sum_to_one)
        return _jac_at(t, a, ts, s) @ _dat_dp(a, ts, sum_to_one)

    # bounds: t_i in [dt/10, 100 t_max]; log a_i <= 1 (or softmax z in [-30, 30])
    n_a = n - 1 if sum_to_one else n
    lo = np.r_[np.full(n_a, -30.0), np.full(n, np.log(dt / 10.0))]
    hi = np.r_[np.full(n_a, 30.0 if sum_to_one else 1.0), np.full(n, np.log(100.0 * t_max))]

    sols = []
    for k in range(n_starts):
        if k == 0:
            lt0 = np.linspace(np.log(t_max / 2), np.log(dt), n)
        else:
            lt0 = np.sort(rng.uniform(np.log(dt), np.log(t_max), n))[::-1]
        la0 = np.zeros(n_a) if sum_to_one else np.full(n, np.log(1.0 / n))
        p0 = np.clip(np.r_[la0, lt0], lo + 1e-9, hi - 1e-9)
        try:
            sols.append(least_squares(resid, p0, jac=jac, bounds=(lo, hi), x_scale="jac"))
        except (ValueError, np.linalg.LinAlgError):
            continue
    if not sols:
        raise RuntimeError("all starts failed")
    best = min(sols, key=lambda r: r.cost)

    best_t = np.sort(_unpack(best.x, n, sum_to_one)[1])
    n_distinct = 0
    for r in sols:
        if r.cost <= best.cost * (1 + 1e-6) + 1e-30:
            tr = np.sort(_unpack(r.x, n, sum_to_one)[1])
            n_distinct += int(np.any(np.abs(tr / best_t - 1.0) > 0.05))

    a, ts = _unpack(best.x, n, sum_to_one)
    order = np.argsort(ts)[::-1]
    a, ts = a[order], ts[order]

    # covariance of (a, t): cov_p = (J_p^T J_p)^-1, cov = M cov_p M^T, M = d(a,t)/dp
    p_sorted = np.r_[np.log(a[1:] / a[0]) if sum_to_one else np.log(a), np.log(ts)]
    M = _dat_dp(*_unpack(p_sorted, n, sum_to_one), sum_to_one)
    J_p = _jac_at(t, a, ts, s) @ M
    chi2_dof = 2.0 * best.cost / max(t.size - J_p.shape[1], 1)
    cov_p = np.linalg.pinv(J_p.T @ J_p)
    if sigma is None:
        cov_p *= chi2_dof
    cov = M @ cov_p @ M.T
    sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = cov / np.outer(sd, sd)
    sdp = np.sqrt(np.clip(np.diag(cov_p), 1e-300, None))
    cond = float(np.linalg.cond(cov_p / np.outer(sdp, sdp)))

    return DataClass(
        coeffs=a,
        timescales=ts,
        coeffs_err=sd[:n],
        timescales_err=sd[n:],
        corr=corr,
        cond=cond,
        chi2_dof=chi2_dof,
        n_distinct=n_distinct,
        fit=np.exp(-acf.t[:, None] / ts) @ a,
        t_max=float(t_max),
    )
