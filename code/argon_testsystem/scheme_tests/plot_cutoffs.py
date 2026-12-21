"""Plot the argon LJ potential with the four cutoff treatments of chemHMC (LJ.hpp):
  none         plain truncation at r_c: V and its derivatives jump
  shift        V(r) - V(r_c): V continuous, the force jumps
  force_shift  V(r) - V(r_c) - (r - r_c) V'(r_c): V and the force continuous, V'' jumps
  switch       V(r) S(r), C^4 polynomial switch from switch_on to r_c: V and its first four derivatives continuous

Panels: the whole potential, then V, the force -V' and V'' near the cutoff.
Usage: python3 plot_cutoffs.py [--rc 12] [--switch-on 10] [--out ../Plots/cutoff_schemes.png]
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EPS, SIGMA = 0.237949, 3.405          # argon, kcal/mol and A (Input_files/*/parameters.inp)
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dd"
STYLES = {  # fixed categorical order; plain truncation as the dashed grey reference
    "none":        dict(color="#6b6a63", ls=(0, (5, 3)), label="none (plain truncation)"),
    "shift":       dict(color="#2a78d6", ls="-", label="shift (force jumps)"),
    "force_shift": dict(color="#eb6834", ls="-", label="force_shift (V'' jumps)"),
    "switch":      dict(color="#1baf7a", ls="-", label="switch (smooth, C$^4$)"),
}


def lj(r):
    """V, V', V'' of the plain LJ potential."""
    s6 = (SIGMA / r) ** 6
    s12 = s6 * s6
    return 4 * EPS * (s12 - s6), 4 * EPS * (-12 * s12 + 6 * s6) / r, 4 * EPS * (156 * s12 - 42 * s6) / r ** 2


def switch_fn(r, r_on, r_c):
    """S, S', S'' of the C^4 switch used in LJ.hpp (S = 1 below r_on, 0 at r_c)."""
    w = r_c - r_on
    x = np.clip((r - r_on) / w, 0.0, 1.0)
    S = 1 - x ** 5 * (126 + x * (-420 + x * (540 + x * (-315 + x * 70))))
    dS = -630 * x ** 4 * (1 - x) ** 4 / w
    d2S = -2520 * x ** 3 * (1 - x) ** 3 * (1 - 2 * x) / w ** 2
    return S, dS, d2S


def treated(name, r, r_c, r_on):
    """V, V', V'' with the cutoff treatment; zero beyond r_c."""
    V, dV, d2V = lj(r)
    Vc, dVc, _ = lj(np.array(r_c))
    if name == "shift":
        V = V - Vc
    elif name == "force_shift":
        V, dV = V - Vc - (r - r_c) * dVc, dV - dVc
    elif name == "switch":
        S, dS, d2S = switch_fn(r, r_on, r_c)
        V, dV, d2V = V * S, dV * S + V * dS, d2V * S + 2 * dV * dS + V * d2S
    out = r >= r_c
    return [np.where(out, 0.0, q) for q in (V, dV, d2V)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rc", type=float, default=12.0)
    p.add_argument("--switch-on", type=float, default=10.0)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "Plots" / "cutoff_schemes.png")
    args = p.parse_args()
    r_c, r_on = args.rc, args.switch_on

    plt.rcParams.update({"font.size": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    (a1, a2), (a3, a4) = axes
    for ax in axes.flat:
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)

    # (a) whole potential: on this scale all four coincide
    r = np.linspace(3.2, 13.5, 3000)
    for name, st in STYLES.items():
        V, _, _ = treated(name, r, r_c, r_on)
        a1.plot(r, V, lw=2, **st)
    a1.set_ylim(-1.3 * EPS, 0.6 * EPS)
    a1.set_ylabel("V(r) [kcal/mol]")
    a1.set_title("(a) whole potential: the four are indistinguishable\n ", fontsize=12)
    a1.add_patch(plt.Rectangle((8, -0.02), 5.5, 0.04, fill=False, ec=MUTED, lw=1, ls=":"))
    a1.text(8.1, 0.025, "zoomed in (b)–(d)", color=MUTED, fontsize=10)

    # (b)-(d) near the cutoff, drawn on each side of r_c separately so jumps stay visible
    zoom = [(a2, 0, "V(r) [kcal/mol]", "(b) potential near the cutoff\n(switch equals none below switch_on)"),
            (a3, 1, "force −V'(r) [kcal/mol/Å]", "(c) force: jumps for none and shift\n(none and shift coincide below $r_c$)"),
            (a4, 2, "V''(r) [kcal/mol/Å$^2$]", "(d) V'': jumps for none, shift and force_shift\n(the three coincide below $r_c$)")]
    left, right = np.linspace(8.0, r_c, 1500, endpoint=False), np.linspace(r_c, 13.5, 300)
    for ax, k, ylabel, title in zoom:
        for name, st in STYLES.items():
            sgn = -1.0 if k == 1 else 1.0                     # plot the force, -V'
            yl, yr = sgn * treated(name, left, r_c, r_on)[k], sgn * treated(name, right, r_c, r_on)[k]
            ax.plot(left, yl, lw=2, **st)
            ax.plot(right, yr, lw=2, color=st["color"], ls=st["ls"])
            if abs(yl[-1] - yr[0]) > 1e-12 * max(1.0, abs(yl[-1])):      # mark the jump at r_c
                ax.plot([r_c], [yl[-1]], "o", ms=6, color=st["color"], mec="white", mew=1, zorder=4)
                ax.plot([r_c], [yr[0]], "o", ms=6, mfc="white", mec=st["color"], mew=1.5, zorder=4)
        ax.set_ylabel(ylabel); ax.set_title(title, fontsize=12)
        ax.axhline(0, color=MUTED, lw=0.8)
    for ax in axes.flat:
        for x, txt in ((r_on, "switch_on"), (r_c, "$r_c$")):
            ax.axvline(x, color=MUTED, lw=1, ls=":")
        ax.set_xlabel("r [Å]")
    for x, txt in ((r_on, f"switch_on = {r_on:g} Å"), (r_c, f"$r_c$ = {r_c:g} Å")):
        a2.text(x - 0.08, a2.get_ylim()[0] * 0.95, txt, color=MUTED, fontsize=10, ha="right", va="bottom", rotation=90)

    handles = [plt.Line2D([], [], lw=2, color=st["color"], ls=st["ls"], label=st["label"]) for st in STYLES.values()]
    handles += [plt.Line2D([], [], ls="none", marker="o", color=MUTED, mec="white", label="value just below $r_c$"),
                plt.Line2D([], [], ls="none", marker="o", mfc="white", mec=MUTED, mew=1.5, label="value just above $r_c$")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=11, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(f"Argon Lennard-Jones (ε = {EPS} kcal/mol, σ = {SIGMA} Å) with the chemHMC cutoff_scheme options",
                 fontsize=13, y=0.925)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130); fig.savefig(args.out.with_suffix(".pdf"))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
