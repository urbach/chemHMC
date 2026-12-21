"""Cloud plot for one family (order n, cycles q): every scheme of the AB and BA orderings as a point at
(distance from the origin, theoretical error), coloured by the experimental error measured with
run_schemes_cloud.py at a fixed cost. Same layout as the Trotter-Suzuki scheme comparison plots.

  x: distance from the origin ||(c, d) - 1/(2q)||  (parameters_c, parameters_d; --ord 1 or 2)
  y: theoretical error sqrt(Error^2) at the scheme's own order (from the scheme files)
  colour: experimental energy error, RMS of dE over [0, T] (--metric rms, default) or max|dE| (--metric maxabs),
          geometric mean over the seeds; --color diff shows Err - min(Err) instead, as in the Trotter plots
  star: lowest experimental error in each ordering; grey x: diverged or failed runs (plotted at their theory point),
        i.e. runs that stopped or whose max|dE| exceeds --diverged (default 1 kT for the whole box);
        they are left out of the colour scale, and --hide-diverged leaves them out of the plot

Examples:
  python3 plot_schemes_cloud.py --order 6 --q 9
  python3 plot_schemes_cloud.py --order 6 --q 9 --color diff --out cloud.pdf
  python3 plot_schemes_cloud.py --order 4 --q 6 --density high --cutoff shift --metric maxabs --top 20
"""
import argparse, json
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap

import schemes as S

HERE = Path(__file__).resolve().parent
TESTSYS = HERE.parent
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dd"
KT = 0.5961 * 4.184e-4               # k_B * 300 K in amu A^2/fs^2


def colormap():
    try:
        import cmocean
        base = cmocean.cm.algae
    except ImportError:
        base = plt.get_cmap("viridis_r")
    # cap the dark end so the darkest points stay distinguishable (as ALGAE_CAPPED in the Trotter plots)
    return LinearSegmentedColormap.from_list("cloud_cmap", base(np.linspace(0.0, 0.95, 256)))


def ranks(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r


def spearman(x, y):
    return np.corrcoef(ranks(x), ranks(y))[0, 1] if len(x) > 2 else np.nan


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--order", type=int, required=True)
    p.add_argument("--q", type=int, required=True)
    p.add_argument("--orderings", default="AB,BA")
    p.add_argument("--density", choices=["low", "high"], default="low")
    p.add_argument("--cutoff", default="switch")
    p.add_argument("--rc", type=float, default=12.0)
    p.add_argument("--T", type=float, default=100.0)
    p.add_argument("--steps", type=int, help="N_steps of the runs to plot (needed if the file holds several)")
    p.add_argument("--cost", type=int, help="alternative to --steps: N_steps = round(cost / q)")
    p.add_argument("--metric", choices=["rms", "maxabs"], default="rms")
    p.add_argument("--color", choices=["error", "diff"], default="error",
                   help="colour by the experimental error (default) or by its difference to the best scheme")
    p.add_argument("--ord", type=int, choices=[1, 2], default=2, help="norm of the distance (default 2)")
    p.add_argument("--size", type=float, help="marker size (default depends on the number of schemes)")
    p.add_argument("--diverged", type=float, default=KT,
                   help="max|dE| above this counts as diverged (default 1 kT = 2.5e-4 amu A^2/fs^2)")
    p.add_argument("--hide-diverged", action="store_true", help="do not draw diverged or failed runs at all")
    p.add_argument("--top", type=int, default=10, help="print the TOP schemes by experimental error (default 10)")
    p.add_argument("--results", type=Path)
    p.add_argument("--precision", default="long_double", choices=["long_double", "double"])
    p.add_argument("--out", type=Path, help="figure file (default next to the results, .png and .pdf)")
    args = p.parse_args()
    args.results = args.results or (TESTSYS / "Data" / f"{args.density}_dens" / "Scheme_tests" /
                                    f"cloud_n{args.order}_q{args.q}.jsonl")
    orderings = args.orderings.split(",")

    # ---- experimental errors: (scheme id) -> list over seeds ----
    rows = []
    with open(args.results) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if (r["density"] == args.density and r["cutoff"] == args.cutoff and r["rc"] == args.rc
                        and r["T"] == args.T and r["order"] == args.order and r["q"] == args.q):
                    rows.append(r)
    ns = sorted({r["n"] for r in rows})
    n = args.steps or (round(args.cost / args.q) if args.cost else None)
    if n is None:
        if len(ns) != 1:
            raise SystemExit(f"the results hold N_steps = {ns}; choose one with --steps")
        n = ns[0]
    rows = [r for r in rows if r["n"] == n]
    if not rows:
        raise SystemExit(f"no results for N_steps = {n} (available: {ns})")
    runs = defaultdict(list)
    for r in rows:
        runs[r["scheme"]].append(r)
    nseeds = max(len(v) for v in runs.values())

    data = {}
    for o in orderings:
        t = S.family_table(args.order, args.q, o, args.precision, args.ord)
        idx = [i for i, sid in enumerate(t["id"]) if sid in runs]
        ok = [all(r["status"] == "ok" and r["maxabs"] <= args.diverged for r in runs[t["id"][i]]) for i in idx]
        exp = np.array([10 ** np.mean(np.log10([r[args.metric] for r in runs[t["id"][i]]])) if good else np.nan
                        for i, good in zip(idx, ok)])
        data[o] = dict(id=[t["id"][i] for i in idx], distance=t["distance"][idx], theo=t["theo_error"][idx],
                       eff=t["efficiency"][idx], exp=exp, ok=np.array(ok, dtype=bool), total=len(t["id"]))

    allexp = np.concatenate([d["exp"][d["ok"]] for d in data.values()])
    if not len(allexp):
        raise SystemExit("no successful runs to plot")
    best = allexp.min()
    if args.color == "diff":
        for d in data.values():
            d["c"] = d["exp"] - best
        positive = np.concatenate([d["c"][d["ok"]] for d in data.values()])
        positive = positive[positive > 0]
        norm = LogNorm(vmin=positive.min(), vmax=positive.max())
        clabel = (r"experimental error difference $\Delta\mathrm{Err}^{\mathrm{exp}}$" +
                  f"\n({'RMS of ΔE' if args.metric == 'rms' else 'max|ΔE|'} − best) [amu Å$^2$/fs$^2$]")
    else:
        for d in data.values():
            d["c"] = d["exp"]
        norm = LogNorm(vmin=allexp.min(), vmax=allexp.max())
        clabel = ("experimental error $\\mathrm{Err}^{\\mathrm{exp}}$, " +
                  ("RMS of ΔE over [0, T]" if args.metric == "rms" else "max$_{t\\leq T}$|ΔE|") + " [amu Å$^2$/fs$^2$]")

    # ---- plot ----
    cmap = colormap()
    npts = sum(len(d["id"]) for d in data.values())
    size = args.size or float(np.clip(2500 / np.sqrt(max(npts, 1)), 12, 300))
    plt.rcParams.update({"font.size": 13, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
    fig, axes = plt.subplots(1, len(orderings), figsize=(7.5 * len(orderings) + 1.5, 6.4), sharey=True,
                             constrained_layout=True, squeeze=False)
    axes = axes[0]
    sc = None
    for ax, o in zip(axes, orderings):
        d = data[o]
        ax.grid(True, which="major", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        good = d["ok"]
        order_plot = np.argsort(-d["exp"][good])         # best schemes drawn last, on top
        ib = int(np.nanargmin(np.where(good, d["exp"], np.nan))) if good.any() else None
        keep = np.array([i for i in np.where(good)[0][order_plot] if i != ib], dtype=int)
        if args.color == "diff":
            keep = keep[d["c"][keep] > 0]
        sc = ax.scatter(d["distance"][keep], d["theo"][keep], c=d["c"][keep], cmap=cmap, norm=norm, s=size,
                        marker=".", lw=0, rasterized=True)
        if (~good).any() and not args.hide_diverged:
            ax.scatter(d["distance"][~good], d["theo"][~good], marker="x", s=max(size * 0.35, 40), color="#6b6a63", lw=1.5, zorder=4,
                       label=f"diverged ({(~good).sum()}): max|ΔE| > {args.diverged:.2g} or failed")
        if ib is not None:
            ax.scatter(d["distance"][ib], d["theo"][ib], marker="*", s=max(size * 2.5, 220), c="#d6f9cf",
                       edgecolor="black", lw=0.8, zorder=3, label=f"lowest exp. error: {d['id'][ib]}")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"distance from origin $\bar{x}$" + ("$_1$" if args.ord == 1 else ""))
        shown, total = len(d["id"]), d["total"]
        count = f"{shown} schemes" if shown == total else f"{shown} of {total} schemes"
        first = "drift" if o == "AB" else "kick"
        ax.set_title(f"{o} ordering ({first} first), {count}", fontsize=13)
        ax.legend(loc="upper left", fontsize=10.5, frameon=True, framealpha=0.95)
    axes[0].set_ylabel(r"theoretical error $\mathrm{Err}_{" + str(args.order) + r"}$")
    cbar = fig.colorbar(sc, ax=list(axes), pad=0.01)
    cbar.set_label(clabel, fontsize=12)
    h = args.T / n
    fig.suptitle(f"Scheme comparison: order {args.order}, q = {args.q}, cost q·N = {args.q * n} "
                 f"(N = {n} steps, h = {h:.3g} fs, T = {args.T:g} fs); argon {args.density} density, "
                 f"cutoff_scheme {args.cutoff}, {nseeds} initial condition{'s' if nseeds > 1 else ''}", fontsize=13)
    out = args.out or args.results.parent / (f"cloud_n{args.order}_q{args.q}_{args.density}_{args.cutoff}"
                                             f"_N{n}_{args.metric}_{args.color}.png")
    fig.savefig(out, dpi=150)
    if Path(out).suffix != ".pdf":
        fig.savefig(Path(out).with_suffix(".pdf"))
    print(f"saved {out}")

    # ---- summary ----
    for o, d in data.items():
        g = d["ok"]
        print(f"{o}: {g.sum()} ok, {(~g).sum()} diverged or failed; Spearman rank correlation "
              f"theory vs experiment = {spearman(d['theo'][g], d['exp'][g]):.2f}")
    table = [(d["exp"][i], d["id"][i], d["theo"][i], d["distance"][i], d["eff"][i])
             for d in data.values() for i in np.where(d["ok"])[0]]
    table.sort()
    print(f"\n{'scheme':16s} {'exp. error':>11s} {'theo. error':>11s} {'distance':>9s} {'efficiency':>11s}")
    for e, sid, t, x, eff in table[:args.top]:
        print(f"{sid:16s} {e:11.3e} {t:11.3e} {x:9.3f} {eff:11.4g}")


if __name__ == "__main__":
    main()
