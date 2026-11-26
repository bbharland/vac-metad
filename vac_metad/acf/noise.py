"""Noise model of an ACF estimate C_hat(t): Bartlett errors and covariance.

Given an acf DataClass with fields:
    t, ct : array (num_lags,)               C(t), normalized C(0) = 1
    frametime : float                       dt (in, say, ps)
    num_frames : int                        length of full simulation
    ct_err : (optional) array (num_lags,)   used as sigma in place of Bartlett
                                            if present

acf_sigma, bartlett_sigma : 1-sigma error per lag
fit_window : fit range ending where C_hat sinks into the noise
bartlett_rho, sandwich_cov : G Sigma G^T for any linear estimator G of C_hat,
    with Sigma the full Bartlett covariance (never formed)

Imports nothing from the package.
"""

import numpy as np
from scipy.signal import fftconvolve


def acf_sigma(acf, noise_factor=1.0):
    """1-sigma error on C(t): ct_err if present, else Bartlett, else None."""
    if getattr(acf, "ct_err", None) is not None:
        return acf.ct_err
    if acf.num_frames is not None:
        return np.full(acf.ct.shape, noise_factor * bartlett_sigma(acf.ct, acf.num_frames))
    return None


def bartlett_sigma(ct, num_frames):
    """Large-lag Bartlett standard error of C_hat, constant in tau:

        sigma_C^2 = (1 + 2 sum_{k>=1} C_k^2) / n_frames.

    The sum runs up to the first lag where C_hat <= 0, so the noisy tail
    does not add to it.  Gaussian statistics assumed.
    """
    ct = np.asarray(ct, float)
    neg = np.flatnonzero(ct <= 0.0)
    k_end = neg[0] if neg.size else ct.size
    return float(np.sqrt((1.0 + 2.0 * np.sum(ct[1:k_end] ** 2)) / num_frames))


def fit_window(acf, t_min=None, t_max=None, k_sigma=3.0, t_min_frac=0.1, noise_factor=1.0):
    """Return (t_min, t_max) for the slow-tail fit.

    t_max : given, or the last lag before C_hat first drops below
            k_sigma * sigma (searching from lag 1), or the last lag if
            there is no noise information (acf_sigma is None).
    t_min : given, or t_min_frac * t_max.
    """
    t, ct = acf.t, acf.ct
    if t_max is None:
        sigma = acf_sigma(acf, noise_factor)
        if sigma is None:
            t_max = t[-1]
        else:
            low = np.flatnonzero(ct[1:] < k_sigma * sigma[1:])
            t_max = t[low[0]] if low.size else t[-1]  # low[0]+1 is the first bad lag
    if t_min is None:
        t_min = t_min_frac * t_max
    if t_min >= t_max:
        raise ValueError(f"empty fit window: t_min={t_min} >= t_max={t_max}")
    return float(t_min), float(t_max)


def bartlett_rho(acf, a1, t1, k_sigma=3.0, noise_factor=1.0, n_tail=10.0, max_lags=2**22):
    """Model of the true C for Bartlett's formula, on lags 0..M (frames).

    C_hat up to the noise cutoff (fit_window's default t_max), where it is
    well above the noise; a1 exp(-t/t1) beyond it, out to n_tail * t1 past
    the data (at most max_lags lags in all).
    """
    dt = acf.frametime
    _, t_cut = fit_window(acf, t_min=0.0, k_sigma=k_sigma, noise_factor=noise_factor)
    i_cut = int(round(t_cut / dt))
    M = acf.ct.size + int(np.ceil(n_tail * min(t1, 1e12) / dt))
    M = int(min(M, max_lags))
    rho = a1 * np.exp(-dt * np.arange(M + 1) / t1)
    rho[: i_cut + 1] = acf.ct[: i_cut + 1]
    return rho


def sandwich_cov(acf, G, i0, a1, t1, k_sigma=3.0, noise_factor=1.0):
    """Cov = G Sigma G^T, Sigma = Bartlett covariance of C_hat, without forming Sigma.

    G : (p, n) response to C_hat at lags i0 .. i0 + n - 1 (frames).
    a1, t1 : slow mode, used by bartlett_rho to extend C past the data.

    Bartlett (Brockwell & Davis, Thm 7.2.1) in moving-average form:
        Sigma_hl = (1/N) sum_{k>=1} A_hk A_lk,
        A_hk = rho(k+h) + rho(k-h) - 2 rho(h) rho(k),
    so G Sigma G^T = (1/N) Y Y^T with Y = G A, and each row of Y is
        y(k) = (g*rho)(k) + (g*rho)(-k) - 2 rho(k) sum_h g(h) rho(h),
    one FFT convolution per row: O(M log M), no n x n matrix.
    Gaussian statistics; scaled by noise_factor^2.

    Returns (p, p) array, or NaNs if acf.num_frames is None.
    """
    p, n = G.shape
    if acf.num_frames is None:
        return np.full((p, p), np.nan)
    rho = bartlett_rho(acf, a1, t1, k_sigma, noise_factor)
    M = rho.size - 1
    if i0 + n - 1 > M:
        raise ValueError("fit window extends past the rho model")
    r = np.concatenate([rho[:0:-1], rho])  # rho(-M..M), index M <-> lag 0
    g = np.zeros((p, i0 + n))
    g[:, i0:] = G  # g(h) on lags 0 .. i0 + n - 1
    z = fftconvolve(g, r[None, :], axes=1)  # z[:, M + m] = (g*rho)(m)
    k = np.arange(1, M + 1)
    Y = z[:, M + k] + z[:, M - k] - 2.0 * rho[k] * (g @ rho[: i0 + n])[:, None]
    return noise_factor**2 * (Y @ Y.T) / acf.num_frames
