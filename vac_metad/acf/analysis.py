"""Timescales of an ACF and its slow-mode / fast-remainder split.

See claude/2026.11.acf-analysis/acf.analysis.md

Given an acf DataClass with fields:
    t, ct : array (num_lags,)               C(t), normalized C(0) = 1
    frametime : float                       dt (in, say, ps)
    num_frames : int                        length of full simulation
    ct_err : (optional) array (num_lags,)   used as sigma in place of Bartlett
                                            if present

Usage:
    ts = acf_timescales(acf)
    sm = slow_mode_analysis(acf, split_window=(300.0, 1200.0))
    plot_timescales_slow_mode(acf, ts, sm)

Errors: sm.a1_err, sm.t1_err (sandwich, free); bootstrap.slow_mode_errors
for tau_R, gap, tau_int.

Imports: slow_fit.
"""

import numpy as np

from ..dataclass import DataClass
from ..math import running_trapezoid
from .slow_fit import fit_slow_exponential


def sokal_window(running, frametime, c_window):
    """Index M of the smallest window (M >= 1) with t_M >= c_window * I(t_M),
    where running[k] = I(k * frametime) is a running integral, I(0) = 0.
    Falls back to the last lag, with a warning, if the window never closes.
    """
    m = np.arange(running.size)
    ok = (m >= 1) & (m * frametime >= c_window * running)
    if not ok.any():
        print("[warn] Sokal window never closed; using the full series.")
        return running.size - 1
    return int(np.argmax(ok))


def sokal_tau_int(acf, c_window=5.0):
    """Sokal-windowed integrated time (trapezoid rule).

    Smallest window M with t_M >= c_window * tau_int(M).  Agrees with
    acf.compute_acf to within C(M) * frametime / 2.

    Returns (tau_int, t_window).
    """
    running = running_trapezoid(acf.ct, acf.frametime)
    M = sokal_window(running, acf.frametime, c_window)
    return float(running[M]), float(acf.t[M])


def tail_corrected_tau_int(acf, a1, t1, t_max):
    """tau_int = int_0^{t_max} C_hat dt + a_1 t_1 exp(-t_max / t_1).

    Integrates the data up to the noise cutoff and adds the fitted slow tail
    analytically, so there is neither a noisy tail nor a truncation bias.
    """
    i = int(round(t_max / acf.frametime))
    running = running_trapezoid(acf.ct[: i + 1], acf.frametime)
    return float(running[i] + a1 * t1 * np.exp(-t_max / t1))


def acf_timescales(acf, c_window=5.0, **fit_kwargs):
    """The main timescales of an ACF.

    Parameters
    ----------
    acf : ACF DataClass (t, ct, frametime, num_frames, optional ct_err)
    c_window : Sokal window constant for tau_int_sokal
    fit_kwargs : passed to fit_slow_exponential (t_min, t_max, method,
        noise_factor, ...)

    Returns
    -------
    DataClass with
        tau_0 : one-frame chord -dt / ln C(dt); approximates -1/C'(0) only
            for dt much shorter than the fastest mode
        tau_int_sokal : Sokal-windowed integral of C (as in acf.py)
        tau_int_window : the Sokal window, in time units
        tau_int : tail-corrected integral of C (preferred)
        t1 : slowest timescale in u (= tau_exp), from the slow-tail fit
        a1 : slow-mode weight (fit intercept)
        a1_err, t1_err : sandwich errors (Gaussian u), see fit_slow_exponential
        purity : tau_int / t1, an upper bound on a1 (equal to it when the
            fast modes are negligibly short)
        t_min, t_max : slow-tail fit window
    """
    fit = fit_slow_exponential(acf, **fit_kwargs)
    tau_sokal, t_win = sokal_tau_int(acf, c_window)
    tau_int = tail_corrected_tau_int(acf, fit.a1, fit.t1, fit.t_max)
    c1 = acf.ct[1]
    tau_0 = -acf.frametime / np.log(c1) if 0.0 < c1 < 1.0 else np.nan
    return DataClass(
        tau_0=tau_0,
        tau_int_sokal=tau_sokal,
        tau_int_window=t_win,
        tau_int=tau_int,
        t1=fit.t1,
        a1=fit.a1,
        t1_err=fit.t1_err,
        a1_err=fit.a1_err,
        purity=tau_int / fit.t1,
        t_min=fit.t_min,
        t_max=fit.t_max,
    )


def slow_mode_analysis(acf, c_window_R=8.0, split_window=None, **fit_kwargs):
    """Split C(t) = a_1 exp(-t/t_1) + R(t), R(0) = 1 - a_1, and report

        tau_R = int_0^W R dt / (1 - a_1)        weight-averaged fast timescale
        gap   = t_1 / tau_R                     spectral gap
        tau_int = a_1 t_1 + (1 - a_1) tau_R     identity (checked by identity_error)

    W (the R window):
        split_window = None : Sokal window, smallest W with W >= c_window_R * tau_R(W).
        split_window = (t_lo, t_hi) : a_1 is refitted on [t_lo, t_hi], just past
            the fast modes, and W = t_lo.  A slow-fit error da leaks into tau_R as
            da * W / (1 - a_1), so a short W helps; the local a_1 is also less
            noisy than the tail a_1.  t_1 still comes from the full tail fit.

    Parameters
    ----------
    acf : ACF DataClass (t, ct, frametime, num_frames, optional ct_err)
    c_window_R : Sokal constant for the R integral (split_window = None only)
    split_window : None, or (t_lo, t_hi)
    fit_kwargs : passed to fit_slow_exponential (both fits, apart from t_min, t_max)

    Returns
    -------
    DataClass with
        a1, t1 : slow mode (a1 from the local fit if split_window)
        a1_err, t1_err : sandwich errors of a1 and t1 (from the fits that give
            them), see fit_slow_exponential.  Gaussian u; NaN if num_frames is
            None.  Errors of tau_R, gap, tau_int: slow_mode_errors.
        a1_tail, a1_tail_err : a1 from the full tail fit, and its sandwich error
        tau_R, R_window : fast timescale and its window W
        tau_R_resolved : 1.0 if R(dt)/(1 - a_1) > 1/e, else 0.0 (then tau_R ~ dt/2
            is only an upper bound, gap only a lower bound)
        gap : t1 / tau_R
        tau_int : tail-corrected integral of C
        identity_error : a1 t1 + (1 - a1) tau_R - tau_int
        t_min, t_max : tail-fit window
        R : C(t) - a1 exp(-t/t1), on acf.t
    """
    fit = fit_slow_exponential(acf, **fit_kwargs)
    t1 = fit.t1
    if split_window is None:
        a1, a1_err = fit.a1, fit.a1_err
        R = acf.ct - a1 * np.exp(-acf.t / t1)
    else:
        t_lo, t_hi = split_window
        loc_kwargs = {**fit_kwargs, "t_min": t_lo, "t_max": t_hi}
        loc = fit_slow_exponential(acf, **loc_kwargs)
        a1, a1_err = loc.a1, loc.a1_err
        R = acf.ct - a1 * np.exp(-acf.t / loc.t1)

    w = 1.0 - a1
    if w <= 0.0:
        tau_R, t_R = np.nan, np.nan
    else:
        running = running_trapezoid(R / w, acf.frametime)
        if split_window is None:
            M = sokal_window(running, acf.frametime, c_window_R)
        else:
            M = int(round(split_window[0] / acf.frametime))
        tau_R, t_R = float(running[M]), float(acf.t[M])
    # The trapezoid needs R to survive one frame; otherwise tau_R ~ dt/2.
    resolved = w > 0.0 and R[1] / w > np.exp(-1.0)

    tau_int = tail_corrected_tau_int(acf, fit.a1, t1, fit.t_max)

    return DataClass(
        a1=a1,
        a1_err=a1_err,
        a1_tail=fit.a1,
        a1_tail_err=fit.a1_err,
        t1=t1,
        t1_err=fit.t1_err,
        tau_R=tau_R,
        R_window=t_R,
        tau_R_resolved=float(resolved),
        gap=t1 / tau_R,
        tau_int=tau_int,
        identity_error=a1 * t1 + w * tau_R - tau_int,
        t_min=fit.t_min,
        t_max=fit.t_max,
        R=R,
    )
