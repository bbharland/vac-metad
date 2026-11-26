"""Parametric-bootstrap errors of slow_mode_analysis.

    sm = slow_mode_analysis(acf, split_window=(300.0, 1200.0))
    err = slow_mode_errors(acf, sm=sm, split_window=(300.0, 1200.0))
    err.tau_R, err.gap, err.tau_int     # sds over 200 Bartlett draws

The only acf module that imports toy (for toy_model and bartlett_draws).

Imports: analysis, toy.
"""

import numpy as np

from ..dataclass import DataClass
from .analysis import slow_mode_analysis
from .toy import toy_model, bartlett_draws


SLOW_MODE_ERROR_FIELDS = ("a1", "a1_tail", "t1", "tau_R", "gap", "tau_int")


def slow_mode_errors(acf, num_draws=200, seed=0, sm=None, **kwargs):
    """Parametric-bootstrap errors of slow_mode_analysis.

    1. Fit: sm = slow_mode_analysis(acf, **kwargs) (or pass sm).
    2. Model: C_m(t) = a1 exp(-t/t1) + (1 - a1) exp(-t/tau_R), which has the
       fitted a1, t1, tau_R and tau_int = a1 t1 + (1 - a1) tau_R.  Bartlett
       noise depends on C mainly through int C^2, which the slow mode
       dominates, so the shape of the fast part matters little.
    3. num_draws Bartlett draws of C_hat from C_m (bartlett_draws, same lags,
       frametime and num_frames as acf), with the deviations scaled by
       kwargs' noise_factor (default 1).
    4. slow_mode_analysis(draw, **kwargs) on each; the errors are the sds.

    Cost: one slow_mode_analysis per draw (about 10 ms each on the toy).

    Gaussian u assumed (like the sandwich errors): for a two-state u, pass
    noise_factor to inflate the noise.

    Parameters
    ----------
    acf : ACF DataClass (t, ct, frametime, num_frames, optional ct_err)
    num_draws : number of synthetic ACFs
    seed : seed for the draws
    sm : optional result of slow_mode_analysis(acf, **kwargs), to skip step 1
    kwargs : passed to slow_mode_analysis (split_window, noise_factor, ...)

    Returns
    -------
    DataClass with, for a1, a1_tail, t1, tau_R, gap, tau_int: the sd over the
    draws, under the same names; num_ok, the number of draws analysed (draws
    whose fits fail are skipped).
    """
    if acf.num_frames is None:
        raise ValueError("slow_mode_errors needs acf.num_frames")
    if sm is None:
        sm = slow_mode_analysis(acf, **kwargs)
    if 0.0 < sm.a1 < 1.0 and sm.tau_R > 0.0:
        coeffs, timescales = (sm.a1, 1.0 - sm.a1), (sm.t1, sm.tau_R)
    else:
        coeffs, timescales = (1.0,), (sm.t1,)
    model = toy_model(acf.frametime, acf.t.size, acf.num_frames, coeffs, timescales)
    b = bartlett_draws(model, num_draws, rng=np.random.default_rng(seed))
    nf = kwargs.get("noise_factor", 1.0)

    out = {k: [] for k in SLOW_MODE_ERROR_FIELDS}
    for ct in b.draws:
        d = DataClass(
            t=acf.t, ct=b.mean + nf * (ct - b.mean),
            frametime=acf.frametime, num_frames=acf.num_frames,
        )
        try:
            r = slow_mode_analysis(d, **kwargs)
        except (RuntimeError, ValueError):
            continue
        for k in SLOW_MODE_ERROR_FIELDS:
            out[k].append(getattr(r, k))
    num_ok = len(out["a1"])
    if num_ok < 2:
        raise RuntimeError(f"only {num_ok} of {num_draws} draws could be analysed")
    return DataClass(
        **{k: float(np.nanstd(v, ddof=1)) for k, v in out.items()},
        num_ok=num_ok,
    )
