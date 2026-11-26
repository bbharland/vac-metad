"""Single-exponential fit of the slow tail, C(t) ~ a_1 exp(-t/t_1), with
sandwich (Bartlett) errors.

    fit = fit_slow_exponential(acf)                         # tail fit
    loc = fit_slow_exponential(acf, t_min=300, t_max=1200)  # local fit
    fit.a1, fit.a1_err, fit.t1, fit.t1_err

Imports: noise.
"""

import numpy as np
from scipy.optimize import curve_fit

from ..dataclass import DataClass
from ..math import weighted_linear_fit
from .noise import acf_sigma, fit_window, sandwich_cov


def fit_slow_exponential(
    acf,
    t_min=None,
    t_max=None,
    method="nonlinear",
    unit_amplitude=False,
    k_sigma=3.0,
    t_min_frac=0.1,
    noise_factor=1.0,
):
    """Fit C(t) ~ a_1 exp(-t / t_1) on [t_min, t_max].

    Parameters
    ----------
    acf : ACF DataClass (t, ct, frametime, num_frames, optional ct_err)
    t_min, t_max, k_sigma, t_min_frac : fit window, see fit_window
    method : 'nonlinear' (default) fits C itself, weighted by 1/sigma^2.
             'log' fits ln C by a straight line, weighted by C^2/sigma^2
             (the consistent weight for ln C).  Points with C <= 0 are
             dropped, which biases it upward in a noisy tail.
    unit_amplitude : force a_1 = 1 (the fit then goes through C(0) = 1)
    noise_factor : multiplies the Bartlett sigma_C, see acf_sigma; also
        scales the sandwich errors

    Returns
    -------
    DataClass with
        a1, t1 : fitted slow mode
        a1_err, t1_err : sandwich errors (main errors).  The fit itself is
            unchanged (diagonal weights); its linear response G = d(a1, t1)/dC_hat
            is combined with the full Bartlett covariance of C_hat over the
            window, Cov = G Sigma G^T (see sandwich_cov).  NaN if
            acf.num_frames is None.  Gaussian u assumed: for a two-state u the
            excursion term is missing, so they are still too small (~4-5x).
        a1_t1_corr : correlation of (a1, t1) from the sandwich
        a1_fit_err, t1_fit_err : the fit's own (diagonal) errors.  They treat
            every lag as independent and are 4-40x too small.
        t_min, t_max, num_points : fit window
    """
    t_min, t_max = fit_window(acf, t_min, t_max, k_sigma, t_min_frac, noise_factor)
    sigma = acf_sigma(acf, noise_factor)
    sel = (acf.t >= t_min) & (acf.t <= t_max)
    t, c = acf.t[sel], acf.ct[sel]
    s = np.ones_like(c) if sigma is None else sigma[sel]

    # log-linear fit (also the starting guess for the nonlinear fit)
    pos = c > 0.0
    if pos.sum() < 2:
        raise ValueError("fewer than 2 positive C values in the fit window")
    s_log = None if sigma is None else s[pos] / c[pos]
    slope, icpt, cov = weighted_linear_fit(
        t[pos], np.log(c[pos]), s_log, through_origin=unit_amplitude
    )
    k, a = -slope, np.exp(icpt)
    k_err, a_err = np.sqrt(cov[0, 0]), a * np.sqrt(cov[1, 1])

    if method == "nonlinear":
        if unit_amplitude:
            f = lambda t, k: np.exp(-k * t)
            p0 = [k]
        else:
            f = lambda t, a, k: a * np.exp(-k * t)
            p0 = [a, k]
        p, pcov = curve_fit(f, t, c, p0=p0, sigma=s, absolute_sigma=sigma is not None)
        if unit_amplitude:
            k, k_err = p[0], np.sqrt(pcov[0, 0])
        else:
            (a, k), (a_err, k_err) = p, np.sqrt(np.diag(pcov))
    elif method != "log":
        raise ValueError("method must be 'nonlinear' or 'log'")

    # sandwich: G = d(a, k)/dC_j, then Cov(a, k) = G Sigma G^T
    G = slow_fit_response(t, c, s, a, k, method, unit_amplitude)
    i0 = int(np.flatnonzero(sel)[0])
    V = sandwich_cov(acf, G, i0, a, 1.0 / k, k_sigma, noise_factor)
    # (a, k) -> (a, t1 = 1/k): dt1 = -dk / k^2
    a1_err = np.sqrt(V[0, 0])
    t1_err = np.sqrt(V[1, 1]) / k**2
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = -V[0, 1] / np.sqrt(V[0, 0] * V[1, 1])

    return DataClass(
        a1=a,
        t1=1.0 / k,
        a1_err=a1_err,
        t1_err=t1_err,
        a1_t1_corr=corr,
        a1_fit_err=a_err,
        t1_fit_err=k_err / k**2,
        t_min=t_min,
        t_max=t_max,
        num_points=int(sel.sum()),
    )


def slow_fit_response(t, c, s, a, k, method="nonlinear", unit_amplitude=False):
    """Linear response of the slow-tail fit to the data, G = d(a, k)/dC_j.

    t, c, s : lags, C_hat and sigma in the fit window
    a, k : fitted amplitude and rate (k = 1/t_1)

    'nonlinear' : G = (J^T W J)^-1 J^T W, J = d(a e^{-kt})/d(a, k), W = 1/s^2.
    'log'       : the straight-line fit of ln C with W = C^2/s^2, chained with
                  d ln C_j = dC_j / C_j; dropped points (C <= 0) get G = 0.

    Returns G, shape (2, num_points), rows (da, dk); the da row is zero with
    unit_amplitude.
    """
    G = np.zeros((2, t.size))
    if method == "nonlinear":
        e = np.exp(-k * t)
        J = (-a * t * e)[:, None] if unit_amplitude else np.column_stack([e, -a * t * e])
        w = 1.0 / s**2
        rows = np.linalg.solve(J.T @ (w[:, None] * J), (w[:, None] * J).T)
        G[2 - rows.shape[0]:] = rows
    else:
        pos = c > 0.0
        tp = t[pos]
        X = tp[:, None] if unit_amplitude else np.column_stack([tp, np.ones_like(tp)])
        w = c[pos] ** 2 / s[pos] ** 2
        B = np.linalg.solve(X.T @ (w[:, None] * X), (w[:, None] * X).T) / c[pos]
        G[1, pos] = -B[0]  # k = -slope
        if not unit_amplitude:
            G[0, pos] = a * B[1]  # a = exp(intercept)
    return G
