"""Run every scheme of one family (order n, cycles q, AB and BA) at a fixed cost, for the cloud plots.

All schemes integrate the same initial condition for the same time T with the same number of
force evaluations, cost = q * N_steps, so N_steps = round(cost / q) and dt = T / N_steps.
Choose the cost so that dt lies in the scaling region of this order (see the scaling plots):
above round-off (max|dE| >~ 1e-13) and below the large-dt region where the schemes diverge.

Results are appended to a JSON-lines file (one run per line), by default
Data/<density>_dens/Scheme_tests/cloud_n<order>_q<q>.jsonl. Runs that are already there are skipped,
so a sweep can be stopped (Ctrl-C) and restarted, or extended with more seeds.

Examples:
  python3 run_schemes_cloud.py --order 6 --q 9 --cost 180 --dry-run      # N_steps = 20, dt = 5 fs at T = 100 fs
  python3 run_schemes_cloud.py --order 6 --q 9 --cost 180
  python3 run_schemes_cloud.py --order 6 --q 14 --cost 280 --sample 2000  # random subset of each ordering
  python3 run_schemes_cloud.py --order 4 --q 6 --cost 120 --density high --cutoff shift --seeds 1-8
  # selected schemes only (any q, N_steps = round(cost / q) for each), several seeds, own results file:
  python3 run_schemes_cloud.py --schemes @selected_schemes.txt --cost 1000 --T 1000 --seeds 1-16
"""
import argparse, json, os, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import schemes as S
import run_schemes_scaling as R

# rough elapsed seconds with 4 workers: per run (start-up) and per force evaluation
TIME_PER_RUN = 0.03
TIME_PER_EVAL = {"low": 6e-5, "high": 2.8e-3}


def key(sid, args, n, seed):
    return f"{sid}|{args.density}|{args.cutoff}|rc{args.rc:g}|T{args.T:g}|n{n}|seed{seed}"


def read_results(path):
    done = {}
    if path.exists():
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    done[r["key"]] = r
    return done


def choose_rows(fam, args, ordering):
    rows = list(range(len(fam)))
    if args.rows:
        rows = [i for i in R.parse_steps(args.rows) if i < len(fam)]
    if args.limit:
        rows = sorted(rows, key=lambda i: -fam[i].efficiency)[:args.limit]
    if args.sample and args.sample < len(rows):
        rng = np.random.default_rng(args.sample_seed + (0 if ordering == "AB" else 1))
        rows = sorted(rng.choice(rows, args.sample, replace=False).tolist())
    return [fam[i] for i in rows]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--order", type=int, help="order of the family (with --q)")
    p.add_argument("--q", type=int, help="cycles = force evaluations per step")
    p.add_argument("--schemes", nargs="+", help="instead of a family: scheme ids or selections "
                   "(n6q7AB#0, n6:top3, @selected_schemes.txt); results go to selected_cost<cost>_T<T>.jsonl")
    p.add_argument("--orderings", default="AB,BA")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--cost", type=int, help="force evaluations over T; N_steps = round(cost / q)")
    g.add_argument("--steps", type=int, help="N_steps directly (cost = q * N_steps)")
    p.add_argument("--T", type=float, default=100.0, help="simulated time in fs (default 100)")
    p.add_argument("--density", choices=["low", "high"], default="low")
    p.add_argument("--cutoff", choices=["shift", "force_shift", "switch", "none"], default="switch",
                   help="LJ cutoff_scheme (default switch: no cutoff error in the measured order)")
    p.add_argument("--rc", type=float, default=12.0)
    p.add_argument("--switch-on", type=float, help="start of the switch (default rc - 2)")
    p.add_argument("--seeds", default="123", help="seeds for the initial momenta, e.g. 1-8 (default 123)")
    p.add_argument("--rows", help="only these rows of each ordering, e.g. 0-99")
    p.add_argument("--limit", type=int, help="only the LIMIT most efficient schemes (theory) of each ordering")
    p.add_argument("--sample", type=int, help="random subset of SAMPLE schemes of each ordering")
    p.add_argument("--sample-seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--timeout", type=float, default=3600)
    p.add_argument("--results", type=Path)
    p.add_argument("--exe", type=Path, default=R.EXE)
    p.add_argument("--precision", default="long_double", choices=["long_double", "double"])
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    args.switch_on = args.switch_on if args.switch_on is not None else args.rc - 2.0
    folder = R.TESTSYS / "Data" / f"{args.density}_dens" / "Scheme_tests"
    chosen = []
    if args.schemes:
        if args.steps:
            p.error("--schemes mixes different q: give --cost, N_steps = round(cost / q) per scheme")
        for spec in args.schemes:
            chosen += [x for x in S.select(spec, args.precision) if x.id not in {c.id for c in chosen}]
        args.results = args.results or folder / f"selected_cost{args.cost}_T{args.T:g}.jsonl"
    else:
        if args.order is None or args.q is None:
            p.error("give --order and --q, or --schemes")
        for ordering in args.orderings.split(","):
            fam = S.load_family(args.order, args.q, ordering, args.precision)
            chosen += choose_rows(fam, args, ordering)
        args.results = args.results or folder / f"cloud_n{args.order}_q{args.q}.jsonl"
    nsteps = lambda s: args.steps or max(1, round(args.cost / s.q))

    seeds = R.parse_steps(args.seeds)
    done = read_results(args.results)
    jobs = [(s, nsteps(s), sd) for s in chosen for sd in seeds if key(s.id, args, nsteps(s), sd) not in done]

    evals = sum(s.q * n for s, n, _ in jobs)
    est = (len(jobs) * TIME_PER_RUN + evals * TIME_PER_EVAL[args.density]) * 4 / args.workers
    if args.schemes:
        print(f"{len(chosen)} selected schemes, {len(seeds)} seeds; N_steps = round({args.cost} / q) for each, "
              f"T = {args.T:g} fs")
    else:
        n = nsteps(chosen[0])
        print(f"n{args.order} q{args.q}: {len(chosen)} schemes "
              f"({', '.join(f'{o} {sum(s.ordering == o for s in chosen)}' for o in args.orderings.split(','))}), "
              f"{len(seeds)} seeds")
        print(f"N_steps = {n}, dt = {args.T / n:.4g} fs, cost = q N_steps = {args.q * n} force evaluations over T = {args.T:g} fs")
    print(f"{len(jobs)} runs to do ({len(chosen) * len(seeds) - len(jobs)} already in {args.results}); "
          f"{args.density} density, cutoff_scheme {args.cutoff}; roughly {est / 60:.0f} min with {args.workers} workers")
    if args.dry_run or not jobs:
        return
    if not args.exe.exists():
        sys.exit(f"executable not found: {args.exe}")
    args.results.parent.mkdir(parents=True, exist_ok=True)

    t0, finished, bad = time.time(), 0, 0
    with tempfile.TemporaryDirectory(prefix="scheme_cloud_") as work, open(args.results, "a") as out:
        ex = ThreadPoolExecutor(args.workers)
        futures = {ex.submit(R.run_one, s, args, n, sd, work): (s, n, sd) for s, n, sd in jobs}
        try:
            for f in as_completed(futures):
                s, n, sd = futures[f]
                r = dict(f.result(), key=key(s.id, args, n, sd), cost=s.q * n)
                out.write(json.dumps(r) + "\n"); out.flush()
                finished += 1
                bad += r["status"] != "ok"
                if finished % 50 == 0 or finished == len(jobs):
                    el = time.time() - t0
                    print(f"[{finished}/{len(jobs)}] {el:.0f} s, about {el / finished * (len(jobs) - finished) / 60:.1f} min left",
                          flush=True)
        except KeyboardInterrupt:
            ex.shutdown(wait=False, cancel_futures=True)
            sys.exit(f"\ninterrupted: {finished} runs saved in {args.results}; run the same command to continue")
        ex.shutdown()
    print(f"done: {finished - bad} ok, {bad} diverged or failed -> {args.results}")


if __name__ == "__main__":
    main()
