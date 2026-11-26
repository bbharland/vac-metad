import matplotlib.pyplot as plt
import numpy as np

from ..math import running_trapezoid
from ..acf.analysis import acf_sigma
from .style import CURVE, REF, FILL


def plot_multi_fits(acf, multi, noise_factor=1.0, t_plot=None):
    """Goodness of fit for a set of multi-exponential fits.

    Panels
    ------
    1. C(t) and each fit, log y.  The band is C +- sigma_C (if noise info).
    2. Residuals against log t, since the fits differ at the fast modes.
       With noise info: z(t) = (C - fit) / sigma_C, with z = 0, +-1 marked.
       A good fit stays inside +-1 with no systematic swing.
       Noise-free: |C - fit| on log y.
    3. Spectrum: a_i against t_i (log x), with the fit's error bars, and the
       true (t_i, a_i) as black open circles if acf has coeffs/timescales.
       The legend gives cond and chi^2/dof per n.

    Parameters
    ----------
    acf : ACF DataClass (t, ct, frametime, num_frames, optional ct_err)
    multi : dict {n: fit_multi_exponential result}
    noise_factor : passed to acf_sigma
    t_plot : x range of panels 1-2 (default: largest fit t_max)

    Returns
    -------
    fig, axes
    """
    LW, ALPHA = CURVE["lw"], CURVE["alpha"]

    sigma = acf_sigma(acf, noise_factor)
    if t_plot is None:
        t_plot = max(m.t_max for m in multi.values())
    sel = acf.t <= t_plot
    t, c = acf.t[sel], acf.ct[sel]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.8))
    colors = plt.cm.viridis(np.linspace(0.0, 0.85, len(multi)))

    # 1. data and fits
    ax1.plot(t, c, color="k", lw=LW, alpha=0.3, label=r"$\hat C$")
    if sigma is not None:
        s = sigma[sel]
        ax1.fill_between(t, c - s, c + s, color="k", alpha=0.15, lw=0)
    for col, (n, m) in zip(colors, multi.items()):
        ax1.plot(t, m.fit[sel], color=col, lw=LW, alpha=ALPHA, label=f"n={n}")
    ax1.set_yscale("log")
    ax1.set_ylim(max(c[c > 0].min(), 1e-4) / 2, 1.05)
    ax1.set_xlabel("t")
    ax1.set_ylabel("C(t)")
    ax1.legend()

    # 2. residuals
    for col, (n, m) in zip(colors, multi.items()):
        r = (c - m.fit[sel])[1:]  # skip t = 0 (log x)
        if sigma is None:
            ax2.plot(t[1:], np.abs(r), color=col, lw=LW, alpha=ALPHA, label=f"n={n}")
        else:
            ax2.plot(
                t[1:], r / sigma[sel][1:], color=col, lw=LW, alpha=ALPHA, label=f"n={n}"
            )
        ax2.axvline(m.t_max, color=col, ls=":", lw=1.5)
    if sigma is None:
        ax2.set_yscale("log")
        ax2.set_ylabel(r"$|\hat C - $fit$|$")
    else:
        for y, ls in ((0, "-"), (1, "--"), (-1, "--")):
            ax2.axhline(y, ls=ls, **REF)
        ax2.set_ylabel(r"$(\hat C - $fit$)\,/\,\sigma_C$")
    ax2.set_xscale("log")
    ax2.set_xlabel("t")
    ax2.legend()

    # 3. spectrum
    if hasattr(acf, "timescales") and hasattr(acf, "coeffs"):
        ax3.plot(
            acf.timescales,
            acf.coeffs,
            "o",
            ms=14,
            mfc="none",
            mec="k",
            mew=1.5,
            label="true",
        )
    for col, (n, m) in zip(colors, multi.items()):
        ax3.errorbar(
            m.timescales,
            m.coeffs,
            xerr=m.timescales_err,
            yerr=m.coeffs_err,
            fmt="o",
            ms=8,
            color=col,
            alpha=ALPHA + 0.2,
            capsize=4,
            lw=2,
            label=f"n={n}: cond={m.cond:.1g}, "
            + r"$\chi^2$/dof"
            + f"={m.chi2_dof:.2g}",
        )
    ax3.set_xscale("log")
    ax3.set_xlabel(r"$t_i$")
    ax3.set_ylabel(r"$a_i$")
    ax3.legend(fontsize=9)

    fig.tight_layout()
    return fig, (ax1, ax2, ax3)


def plot_bartlett_draws(b, k_sigma=3.0, max_draws=40):
    """Synthetic ACF draws with the mean and a ±k_sigma Bartlett band.

    b : DataClass from bartlett_draws (t, draws, mean, sigma).
    max_draws : plot at most this many draws (all are kept in b).
    Left: linear y.  Right: log y.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    lo, hi = b.mean - k_sigma * b.sigma, b.mean + k_sigma * b.sigma
    for ax in axes:
        ax.fill_between(b.t, lo, hi, **FILL, label=rf"$\pm{k_sigma:g}\sigma_C$")
        ax.plot(b.t, b.draws[:max_draws].T, color="C0", lw=0.5)
        ax.plot(b.t, b.mean, **REF, label="mean")
        ax.set_xlabel("t (ps)")
    axes[0].set_ylabel(r"$\hat C(t)$")
    axes[0].axhline(0, **REF, ls=":")
    axes[1].set_yscale("log")
    axes[1].set_ylim(np.min(b.sigma[1:]) / 10, 1.2)
    axes[0].legend()
    fig.tight_layout()
    return fig, axes


CAL_LABELS = dict(
    a1=r"$a_1$",
    a1_tail=r"$a_1^{\rm tail}$",
    t1=r"$t_1$",
    tau_R=r"$\tau_R$",
    gap=r"$g$",
    tau_int=r"$\tau_{\rm int}$",
)


def plot_bartlett_calibration(
    cal,
    truth,
    ref=None,
    pulls=("a1", "t1"),
    rel=("a1", "t1", "tau_R", "gap", "tau_int"),
    bins=30,
):
    """Bias and error-bar calibration of the slow-mode analysis over Bartlett draws.

    cal : DataClass of per-draw arrays (a1, a1_err, t1, t1_err, tau_R, gap,
        tau_int, ...); NaN where a fit failed.
    truth : DataClass of true values, same names.
    ref : optional DataClass, the analysis of the noise-free mean C (same
        windows), so method bias can be told apart from noise.
    pulls : one panel each, z = (est - true) / reported err.  Calibrated
        errors give mean(z) = 0, sd(z) = 1; sd(z) = 5 means the reported
        error is 5x too small.
    rel : relative errors (est - true) / true in the last panel.  Box =
        quartiles, whiskers = 5-95%.  Red bars: ± median reported relative
        error, for the names that have an _err field.

    Returns fig, axes.
    """
    n = len(pulls)
    fig, axes = plt.subplots(
        1, n + 1, figsize=(4.2 * n + 6, 4.2), width_ratios=[1] * n + [1.6]
    )

    # pull histograms
    for ax, name in zip(axes, pulls):
        z = (getattr(cal, name) - getattr(truth, name)) / getattr(cal, name + "_err")
        z = z[np.isfinite(z)]
        m, s = z.mean(), z.std(ddof=1)
        ax.hist(z, bins=bins, density=True, **FILL)
        ax.hist(z, bins=bins, density=True, histtype="step", color="C0", lw=1.5)
        x = np.linspace(*ax.get_xlim(), 400)
        gauss = lambda x, m, s: np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
        ax.plot(x, gauss(x, m, s), ls="--", **REF, label=f"mean {m:+.2f}, sd {s:.2f}")
        ax.plot(x, gauss(x, 0, 1), c="C3", lw=1.5, label="N(0, 1)")
        ax.set_ylim(0, 1.6 * np.histogram(z, bins=bins, density=True)[0].max())
        ax.set_xlabel(f"z = ({CAL_LABELS.get(name, name)} - true) / err")
        ax.set_title(f"{CAL_LABELS.get(name, name)} pulls, {z.size} draws")
        ax.legend(loc="upper left", fontsize=9)
    axes[0].set_ylabel("density")

    # relative errors
    ax = axes[-1]
    data = []
    for name in rel:
        x = (getattr(cal, name) - getattr(truth, name)) / getattr(truth, name)
        data.append(x[np.isfinite(x)])
    pos = np.arange(len(rel))
    ax.boxplot(data, positions=pos, widths=0.5, whis=(5, 95), showfliers=False,
               medianprops=dict(color="k"))
    rng = np.random.default_rng(0)
    for p, x in zip(pos, data):
        ax.plot(p + rng.uniform(-0.18, 0.18, x.size), x, ".", color="C0", ms=3, alpha=0.4)
    for p, name, x in zip(pos, rel, data):
        note = f"sd {100 * x.std(ddof=1):.2g}%"
        err = getattr(cal, name + "_err", None)
        if err is not None:
            e = np.nanmedian(err) / getattr(truth, name)
            note += f"\nerr {100 * e:.2g}%"
            ax.errorbar(p + 0.36, 0, yerr=e, color="C3", lw=2, capsize=4,
                        label="± median reported err" if p == 0 else None)
        ax.text(p, 0.97, note, ha="center", va="top", fontsize=8,
                transform=ax.get_xaxis_transform())
        if ref is not None:
            r = (getattr(ref, name) - getattr(truth, name)) / getattr(truth, name)
            ax.plot(p, r, "D", mfc="none", mec="k", ms=7,
                    label="noise-free C" if p == 0 else None)
    ax.axhline(0, **REF, ls=":")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.25 * (hi - lo))  # room for the notes
    ax.set_xticks(pos, [CAL_LABELS.get(name, name) for name in rel])
    ax.set_ylabel("(est - true) / true")
    ax.set_title("Relative error")
    ax.legend(loc="lower left", fontsize=9)

    fig.tight_layout()
    return fig, axes
