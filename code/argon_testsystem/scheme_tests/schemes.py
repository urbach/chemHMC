"""Read the splitting schemes in argon_testsystem/Data/Schemes and turn them into chemHMC input.

Convention (the same as the GENERAL_AB / GENERAL_BA integrators):
  A = kinetic part   -> drift (position update), coefficients a
  B = potential part -> kick (momentum update),  coefficients b
  AB: drift first, len(a) = q+1, len(b) = q   -> integrator GENERAL_AB
  BA: kick first,  len(a) = q,   len(b) = q+1 -> integrator GENERAL_BA
One step costs q force evaluations. The files store the first half of the symmetric a and b.

A scheme is named n<order>q<cycles><AB|BA>#<row>, e.g. n6q7AB#0, where <row> is the row in the files.
Leapfrog/velocity Verlet is n2q1BA#0.

Usage:
  python3 schemes.py list                                  # what is available
  python3 schemes.py list --order 6 --q 7 --top 5          # best schemes by efficiency
  python3 schemes.py yaml n6q7AB#0 --dt 2.0 --steps 1      # integrator block for an input file
  python3 schemes.py list @selected_schemes.txt            # details of the selected schemes (also n6:top3, ids, ...)
"""
import argparse
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# SCHEMES_DIR=../Data/Schemes_preF33fix reads the scheme families from before the Err8 (F33) fix
DATA = Path(os.environ.get("SCHEMES_DIR", Path(__file__).resolve().parent.parent / "Data" / "Schemes")).resolve()
ID_RE = re.compile(r"^n(\d+)q(\d+)(AB|BA)#(\d+)$")
LIT_RE = re.compile(r"^[A-Z]+\d*_(RKN|SS|S)(\d+)q(\d+)(AB|BA)$")    # literature schemes, see literature.py


@dataclass
class Scheme:
    id: str
    order: int
    q: int
    ordering: str
    row: int
    a: list          # drift coefficients
    b: list          # kick coefficients
    error: float     # Error^2 of the leading (order+1) terms, from the files
    efficiency: float

    @property
    def integrator(self):
        return f"GENERAL_{self.ordering}"

    def yaml(self, dt=1.0, steps=1):
        fmt = lambda v: "[" + ", ".join(repr(x) for x in v) + "]"
        return (f"integrator:\n  name: {self.integrator}\n  dt: {dt!r}\n  steps: {steps}\n"
                f"  cycles: {self.q}\n  a: {fmt(self.a)}\n  b: {fmt(self.b)}\n")


def _dir(order, q, ordering, precision):
    return DATA / precision / f"order_n{order}" / f"cycles_q{q}" / ordering


def _expand(half, n):
    """First ceil(n/2) coefficients of a symmetric sequence -> all n (rounded to double)."""
    h = [float(x) for x in half]
    if len(h) != (n + 1) // 2:
        raise ValueError(f"expected {(n + 1) // 2} stored coefficients, found {len(h)}")
    return h + h[:n - len(h)][::-1]


def families(precision="long_double"):
    """All (order, q, ordering, number of schemes) that have data."""
    out = []
    for f in sorted((DATA / precision).glob("order_n*/cycles_q*/*/standard_parameters_a_q*.npy")):
        ordering, qd, od = f.parent.name, f.parent.parent.name, f.parent.parent.parent.name
        out.append((int(od[7:]), int(qd[8:]), ordering, len(np.load(f, mmap_mode="r"))))
    return sorted(out)


def load_family(order, q, ordering, precision="long_double"):
    d = _dir(order, q, ordering, precision)
    A = np.load(d / f"standard_parameters_a_q{q}.npy")
    B = np.load(d / f"standard_parameters_b_q{q}.npy")
    col = order // 2 - 1     # columns are the error terms of order 2, 4, 6, 8
    err = np.load(d / f"errors_per_order_q{q}.npy")[:, col]
    eff = np.load(d / f"efficiencies_per_order_q{q}.npy")[:, col]
    na, nb = (q + 1, q) if ordering == "AB" else (q, q + 1)
    return [Scheme(f"n{order}q{q}{ordering}#{i}", order, q, ordering, i, _expand(A[i], na), _expand(B[i], nb),
                   float(err[i]), float(eff[i])) for i in range(len(A))]


def family_table(order, q, ordering, precision="long_double", norm_ord=2):
    """Per-scheme quantities for the cloud plots, indexed by row:
    distance from the origin ||(c, d) - 1/(2q)|| (parameters_c and parameters_d, as in the Trotter-Suzuki plots),
    theoretical error sqrt(Error^2) and efficiency at the scheme's own order."""
    d = _dir(order, q, ordering, precision)
    c_vecs = np.load(d / f"parameters_c_q{q}.npy").astype(np.float64)
    d_vecs = np.load(d / f"parameters_d_q{q}.npy").astype(np.float64)
    col = order // 2 - 1
    err2 = np.load(d / f"errors_per_order_q{q}.npy")[:, col].astype(np.float64)
    eff = np.load(d / f"efficiencies_per_order_q{q}.npy")[:, col].astype(np.float64)
    dist = np.linalg.norm(np.hstack((c_vecs, d_vecs)) - 1.0 / (2 * q), ord=norm_ord, axis=1)
    ids = [f"n{order}q{q}{ordering}#{i}" for i in range(len(c_vecs))]
    return dict(id=ids, distance=dist, theo_error=np.sqrt(err2), efficiency=eff)


def literature(scheme_id):
    """A scheme from literature.py (Blanes, Casas & Murua 2024 tables), e.g. BM02_RKN6q11BA."""
    from literature import SCHEMES
    if scheme_id not in SCHEMES:
        raise ValueError(f"unknown literature scheme '{scheme_id}'; available: {', '.join(SCHEMES)}")
    d = SCHEMES[scheme_id]
    col = d["order"] // 2 - 1
    return Scheme(scheme_id, d["order"], d["q"], d["ordering"], -1, list(d["a"]), list(d["b"]),
                  d["err2"][col], d["eff"][col])


def get(scheme_id, precision="long_double"):
    if LIT_RE.match(scheme_id):
        return literature(scheme_id)
    m = ID_RE.match(scheme_id)
    if not m:
        raise ValueError(f"scheme id must look like n6q7AB#0 or BM02_RKN6q11BA, got '{scheme_id}'")
    order, q, ordering, row = int(m[1]), int(m[2]), m[3], int(m[4])
    fam = load_family(order, q, ordering, precision)
    if row >= len(fam):
        raise ValueError(f"{scheme_id}: n{order}q{q}{ordering} has only {len(fam)} schemes")
    return fam[row]


def best(order=None, q=None, ordering=None, top=5, precision="long_double"):
    """Most efficient schemes (efficiency at their own order) among the matching families."""
    out = []
    for o, qq, ab, _ in families(precision):
        if (order is None or o == order) and (q is None or qq == q) and (ordering is None or ab == ordering):
            out += load_family(o, qq, ab, precision)
    out.sort(key=lambda s: -s.efficiency)
    return out[:top] if top else out


def read_selection(path):
    """Scheme ids from a selection file: first word of every line, '#' comments and blank lines ignored.
    Relative paths are looked up in the current directory, then next to this script."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = Path(__file__).resolve().parent / path
    ids = []
    for line in path.read_text().splitlines():
        word = line.split()[0] if line.split() else ""
        if word and not word.startswith("#"):
            if not ID_RE.match(word) and not LIT_RE.match(word):
                raise ValueError(f"{path}: '{word}' is not a scheme id like n6q7AB#0 or BM02_RKN6q11BA")
            ids.append(word)
    return ids


def _order_q_ordering(scheme_id):
    m = ID_RE.match(scheme_id)
    if m:
        return m[1], m[2], m[3]
    m = LIT_RE.match(scheme_id)
    return m[2], m[3], m[4]


def _matches(scheme_id, filt):
    """filt like n4, n4q6, n6q14BA (order, q, ordering); for literature schemes also a kind: RKN, S, SS."""
    if filt in ("RKN", "S", "SS"):
        m = LIT_RE.match(scheme_id)
        return bool(m) and m[1] == filt
    m = re.match(r"^n(\d+)(?:q(\d+))?(AB|BA)?$", filt)
    if not m:
        raise ValueError(f"cannot read filter '{filt}' (examples: n4, n4q6, n6q14BA, or RKN/S/SS for literature schemes)")
    o, q, ab = _order_q_ordering(scheme_id)
    return o == m[1] and (not m[2] or q == m[2]) and (not m[3] or ab == m[3])


def select(spec, precision="long_double"):
    """'n6q7AB#0' -> that scheme; 'n6q7AB:top3', 'n6q7:top3', 'n6:top5', 'n6BA:top2' -> best schemes;
    '@file' -> the schemes listed in a selection file, '@file:n4' or '@file:n4q6' -> only that order or (order, q);
    'BM02_RKN6q11BA' -> a literature scheme (literature.py), 'lit' -> all of them, 'lit:n6' or 'lit:RKN' -> some."""
    if spec.startswith("@"):
        path, _, filt = spec[1:].partition(":")
        ids = read_selection(path)
        if filt:
            ids = [i for i in ids if _matches(i, filt)]
        return [get(i, precision) for i in ids]
    if spec == "lit" or spec.startswith("lit:"):
        from literature import SCHEMES
        filt = spec[4:]
        return [literature(i) for i in SCHEMES if not filt or _matches(i, filt)]
    if "#" in spec or LIT_RE.match(spec):
        return [get(spec, precision)]
    m = re.match(r"^n(\d+)(?:q(\d+))?(AB|BA)?:top(\d+)$", spec)
    if not m:
        raise ValueError(f"cannot read scheme selection '{spec}' (examples: n6q7AB#0, n6q7:top3, n6:top5, @selected_schemes.txt)")
    return best(int(m[1]), int(m[2]) if m[2] else None, m[3], int(m[4]), precision)


def step_trace(scheme, x):
    """Trace of the step matrix of the harmonic oscillator (omega = 1) at h*omega = x (array)."""
    x = np.asarray(x, dtype=float)
    m11, m12, m21, m22 = np.ones_like(x), np.zeros_like(x), np.zeros_like(x), np.ones_like(x)
    ops = []
    if scheme.ordering == "AB":
        for i in range(scheme.q):
            ops += [("drift", scheme.a[i]), ("kick", scheme.b[i])]
        ops.append(("drift", scheme.a[-1]))
    else:
        for i in range(scheme.q):
            ops += [("kick", scheme.b[i]), ("drift", scheme.a[i])]
        ops.append(("kick", scheme.b[-1]))
    for kind, c in ops:
        if kind == "drift":        # [[1, c x], [0, 1]] @ M
            m11, m12 = m11 + c * x * m21, m12 + c * x * m22
        else:                      # [[1, 0], [-c x, 1]] @ M
            m21, m22 = m21 - c * x * m11, m22 - c * x * m12
    return m11 + m22


def stability_gaps(scheme, xmax=20.0, dx=5e-6):
    """Unstable intervals of h*omega up to xmax: list of (start, end, growth), growth = max(|lambda|) - 1 per step.
    Almost every scheme has narrow gaps at h omega ~ pi, 2 pi, ..., where tr ~ 2 cos(h omega) touches +-2;
    for good schemes they are 1e-4 to 1e-2 wide with a growth of 1e-4 to 1e-2 per step, so a fine grid is needed."""
    x = np.arange(dx, xmax, dx)
    t = np.abs(step_trace(scheme, x))
    bad = np.where(t > 2 + 1e-13)[0]
    if not len(bad):
        return []
    br = np.where(np.diff(bad) > 1)[0]
    out = []
    for i0, i1 in zip(np.r_[bad[0], bad[br + 1]], np.r_[bad[br], bad[-1]]):
        tm = t[i0:i1 + 1].max()
        out.append((float(x[i0]), float(x[i1]), float((tm + np.sqrt(tm * tm - 4)) / 2 - 1)))
    return out


def stability_limit(scheme, tol=1e-2, xmax=20.0, dx=5e-6, gaps=None):
    """Linear stability limit (h omega)_max per step: start of the first unstable interval whose growth per step
    exceeds tol (default 1 %; tol = 0 gives the strict limit, the first h omega with |trace| > 2)."""
    gaps = stability_gaps(scheme, xmax, dx) if gaps is None else gaps
    return next((a for a, _, g in gaps if g > tol), np.inf)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("list", help="list families; the best schemes with --order/--q/--ordering; "
                                     "or the schemes of selections (n6:top3, @selected_schemes.txt, ...)")
    pl.add_argument("selections", nargs="*", help="scheme ids or selections to show in detail")
    pl.add_argument("--order", type=int); pl.add_argument("--q", type=int)
    pl.add_argument("--ordering", choices=["AB", "BA"]); pl.add_argument("--top", type=int, default=10)
    py = sub.add_parser("yaml", help="print the integrator block for one scheme")
    py.add_argument("scheme"); py.add_argument("--dt", type=float, default=1.0); py.add_argument("--steps", type=int, default=1)
    for s in (pl, py):
        s.add_argument("--precision", default="long_double", choices=["long_double", "double"])
    args = p.parse_args()

    if args.cmd == "yaml":
        print(get(args.scheme, args.precision).yaml(args.dt, args.steps), end="")
    elif args.selections:
        chosen = []
        for spec in args.selections:
            chosen += [x for x in select(spec, args.precision) if x.id not in {c.id for c in chosen}]
        tables = {}
        print(f"{'scheme':16s} {'integrator':11s} {'Err_p':>9s} {'Err_p+2':>9s} {'efficiency':>10s} {'distance':>8s} "
              f"{'stab/step':>9s} {'stab/q':>7s} {'strict':>7s} {'gap growth':>10s}")
        for x in chosen:
            if x.row < 0:        # literature scheme: errors stored in literature.py
                from literature import SCHEMES
                d, col = SCHEMES[x.id], x.order // 2 - 1
                err, dist = np.sqrt(d["err2"][col]), d["distance"]
                nxt = np.sqrt(d["err2"][col + 1]) if col + 1 < len(d["err2"]) else np.nan
            else:
                key = (x.order, x.q, x.ordering)
                if key not in tables:
                    d = _dir(*key, args.precision)
                    tables[key] = (family_table(*key, args.precision),
                                   np.load(d / f"errors_per_order_q{x.q}.npy").astype(np.float64))
                t, err2 = tables[key]
                err, dist = t["theo_error"][x.row], t["distance"][x.row]
                nxt = np.sqrt(err2[x.row, x.order // 2]) if err2.shape[1] > x.order // 2 else np.nan
            gaps = stability_gaps(x)
            st = stability_limit(x, gaps=gaps)
            weak = max((g for a, _, g in gaps if a < st), default=0.0)
            print(f"{x.id:16s} {x.integrator:11s} {err:9.2e} {nxt:9.2e} {x.efficiency:10.4g} "
                  f"{dist:8.2f} {st:9.2f} {st / x.q:7.2f} {stability_limit(x, 0, gaps=gaps):7.2f} "
                  f"{weak:10.1e}")
    elif args.order is None and args.q is None and args.ordering is None:
        print(f"{'order':>5s} {'q':>3s} {'ordering':>8s} {'schemes':>8s}")
        for o, q, ab, n in families(args.precision):
            print(f"{o:5d} {q:3d} {ab:>8s} {n:8d}")
    else:
        print(f"{'scheme':16s} {'integrator':11s} {'Error^2':>10s} {'efficiency':>11s}")
        for s in best(args.order, args.q, args.ordering, args.top, args.precision):
            print(f"{s.id:16s} {s.integrator:11s} {s.error:10.3e} {s.efficiency:11.4g}")


if __name__ == "__main__":
    main()
