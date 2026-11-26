import matplotlib.pyplot as plt
import numpy as np

from ..math import running_trapezoid
from ..acf.noise import acf_sigma
from ..acf.compute import compute_theta
from .style import CURVE, REF, FILL

def plot_acf(ax, ns, acf, time_eigval, num_frames, label=True, xlabel=True):
    t = ns[:num_frames]
    ct = acf.ct[:num_frames]
    time_acf = acf.tau / 1000

    ax.plot(t, ct, alpha=0.4, lw=3)
    if label:
        ax.text(
            t[num_frames // 2],
            0.8,
            rf"$\tau_1$ = {time_eigval:.1f} ns,  $\tau_\mathrm{{int}}$={time_acf:.1f} ns",
        )
    if xlabel:
        ax.set_xlabel(r"$\tau$ (ns)")
    ax.set_ylabel(r"$C(\tau)$")


def plot_theta(ax, ns, theta, time_eigval, time_acf, num_frames, legend=True):
    t = ns[:num_frames]
    theta = theta[:num_frames] / 1000

    ax.plot(t, theta, alpha=0.4, lw=3)
    label = rf"$\tau_1$ = {time_eigval:.1f} ns"
    ax.axhline(time_eigval, ls=":", color="k", lw=1, label=label)
    label = rf"$\tau_\mathrm{{int}}$ = {time_acf:.1f} ns"
    ax.axhline(time_acf, ls="--", color="k", lw=1, label=label)
    ax.set_xlabel(r"$\tau$ (ns)")
    ax.set_ylabel(r"$\theta(\tau)$ (ns)")
    if legend:
        ax.legend()


def plot_acf_theta(ns, acf, theta, time_eigval, num_frames):
    time_acf = acf.tau / 1000
    fig, axs = plt.subplots(2, 1, figsize=(6, 4), sharex=True)
    plot_acf(axs[0], ns, acf, time_eigval, num_frames, label=False, xlabel=False)
    plot_theta(axs[1], ns, theta, time_eigval, time_acf, num_frames, legend=False)
    axs[0].legend(*axs[1].get_legend_handles_labels())
    fig.tight_layout()


def plot_timescales_slow_mode(acf, ts, sm, split_window=(300.0, 1200.0), t_fast=3000.0):
    """Four panels: slow-tail fit, running integral of C, residual r(t), tau_R.

    split_window : the window passed to slow_mode_analysis (shaded in panel c);
        None draws no window.
    t_fast : right edge (ps) of the log-time axes of the residual panels (c, d).
    """
    t, ct = acf.t, acf.ct

    fig, axs = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)

    # (a) ln C with the slow-tail fit and its window
    ax = axs[0, 0]
    ax.semilogy(t, ct, **CURVE, label="C(t)")
    ax.semilogy(
        t, ts.a1 * np.exp(-t / ts.t1), ls="--", **REF, label=f"a1 e^(-t/t1), t1={ts.t1:.0f}"
    )
    ax.axvspan(ts.t_min, ts.t_max, alpha=0.1, label="fit window")
    ax.set(xlabel="t (ps)", ylabel="C(t)", title="Slow mode", ylim=(1e-5, 1))
    ax.legend()

    # (b) running integral of C: Sokal vs tail-corrected tau_int
    ax = axs[0, 1]
    ax.plot(t, running_trapezoid(ct, acf.frametime), **CURVE, label="∫₀ᵗ C")
    ax.axhline(ts.tau_int, ls="--", **REF, label=f"tau_int={ts.tau_int:.0f}")
    ax.axhline(ts.tau_int_sokal, ls=":", **REF, label=f"Sokal={ts.tau_int_sokal:.0f}")
    ax.axvline(ts.tau_int_window, ls=":", **REF)
    ax.set(xlabel="t (ps)", ylabel="ps", title="Integrated time")
    ax.legend()

    # (c) residual r(t) = R / (1 - a1), fast part
    w = 1 - sm.a1
    m = t <= t_fast  # autoscale y on the visible part only
    ax = axs[1, 0]
    ax.plot(t[m], sm.R[m] / w, **CURVE, label="r(t)")
    if split_window is not None:
        ax.axvspan(*split_window, alpha=0.1, label="split_window")
    ax.axhline(0, c="k", lw=0.5)
    ax.set(xscale="log", xlim=(1, t_fast), xlabel="t (ps)", ylabel="r(t)", title="Residual")
    ax.legend()

    # (d) running integral of r: tau_R
    ax = axs[1, 1]
    ax.plot(t[m], running_trapezoid(sm.R / w, acf.frametime)[m], **CURVE)
    ax.axhline(sm.tau_R, ls="--", **REF, label=f"tau_R={sm.tau_R:.1f}, gap={sm.gap:.0f}")
    ax.axvline(sm.R_window, ls=":", **REF, label="R_window")
    ax.set(xscale="log", xlim=(1, t_fast), xlabel="t (ps)", ylabel="ps", title="Fast time")
    ax.legend()







def plot_acf_overview(
    acf, ts, t1_ref=None, ref_label="ref", k_sigma=3.0, unit=1000.0, unit_label="ns"
):
    """C(t) with its noise band and slow-tail fit, and theta(t) where C is
    above the noise.  Successor of plot_acf_theta for ACF DataClass input.

    acf : ACF DataClass (t, ct, frametime, num_frames, optional ct_err)
    ts : acf_timescales(acf)
    t1_ref : optional reference t1 (ps), e.g. the SRV sd.timescales[0]
    ref_label : legend tag for t1_ref
    k_sigma : band of +- k_sigma * sigma_C around 0 (sigma from acf_sigma);
        theta is drawn only up to ts.t_max, where C first sinks into it
    unit, unit_label : time axis in ps / unit (default ns)
    """
    t = acf.t / unit
    sigma = acf_sigma(acf)
    theta = compute_theta(acf.ct, acf.frametime)
    keep = acf.t <= ts.t_max

    fig, axs = plt.subplots(2, 1, figsize=(6, 5), sharex=True, constrained_layout=True)

    ax = axs[0]
    ax.plot(t, acf.ct, **CURVE, label=r"$\hat C(t)$")
    ax.plot(t, ts.a1 * np.exp(-acf.t / ts.t1), ls="--", **REF, label=r"$a_1 e^{-t/t_1}$")
    if sigma is not None:
        ax.fill_between(t, -k_sigma * sigma, k_sigma * sigma, **FILL, label=rf"$\pm{k_sigma:g}\sigma_C$")
    ax.axvspan(ts.t_min / unit, ts.t_max / unit, color="k", alpha=0.05, lw=0, label="fit window")
    ax.axhline(0, c="k", lw=0.5)
    ax.set(ylabel=r"$C(t)$")
    ax.legend()

    ax = axs[1]
    ax.plot(t[keep], theta[keep] / unit, **CURVE)
    lines = [
        (ts.t1, "--", rf"$t_1$ = {ts.t1 / unit:.3g} {unit_label} (fit)"),
        (ts.tau_int, ":", rf"$\tau_\mathrm{{int}}$ = {ts.tau_int / unit:.3g} {unit_label}"),
    ]
    if t1_ref is not None:
        lines.append((t1_ref, "-.", rf"$t_1$ = {t1_ref / unit:.3g} {unit_label} ({ref_label})"))
    for y, ls, label in lines:
        ax.axhline(y / unit, ls=ls, c="k", lw=1, label=label)
    ax.set(xlabel=rf"$t$ ({unit_label})", ylabel=rf"$\theta(t)$ ({unit_label})")
    ax.legend()
    return fig
