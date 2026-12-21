# Testing splitting schemes on the argon systems

Run the scripts from this folder after building `code/builds/openMP`.

| script | does |
|---|---|
| `schemes.py` | reads `../Data/Schemes`, lists and ranks schemes, prints the `integrator:` block for an input file |
| `run_schemes_scaling.py` | runs energy-error sweeps at a fixed simulated time T and stores the results in JSON |
| `plot_schemes_scaling.py` | plots max\|ΔE\| against the time step, and the RMS of ΔE against the cost |
| `run_schemes_cloud.py` | runs every scheme of one order and q (AB and BA) at one fixed cost |
| `plot_schemes_cloud.py` | cloud plot: distance from the origin vs theoretical error, coloured by the measured error |

## Scheme names

`n<order>q<cycles><AB|BA>#<row>`, for example `n6q7AB#0`. The row is the row in the files.
`q` is the number of force evaluations per step.
In the files, A is the kinetic part (drift, `a`) and B is the potential part (kick, `b`).
AB schemes run with `GENERAL_AB` (drift first) and BA schemes with `GENERAL_BA` (kick first).
Velocity Verlet is `n2q1BA#0`.

The coefficients are read from `long_double` and rounded to double (`--precision double` uses the other folder).

The row numbers are positions in the efficiency-sorted family files, so they change when the families are regenerated.
`Data/Schemes_preF33fix` is a copy of the families from before the Err8 fix (2026-12-07, the old Err8 included the
vanishing F33 term); `SCHEMES_DIR=../Data/Schemes_preF33fix python3 ...` makes every script read that copy, which is
what the ids in the existing `results.json` and cloud files refer to. The coefficients of every family scheme measured
in `results.json` are also stored in `Data/low_dens/Scheme_tests/measured_schemes_preF33fix.json`.

## Workflow

```bash
cd code/argon_testsystem/scheme_tests

# 1. what is there, and the most efficient schemes (efficiency at the scheme's own order, from the files)
python3 schemes.py list
python3 schemes.py list --order 6 --top 10
python3 schemes.py list --order 6 --q 9 --ordering BA

# 2. order check: smooth cutoff, so every scheme shows its true order
python3 run_schemes_scaling.py 'n2q1BA#0' n4:top3 n6:top4 --cutoff switch --dry-run   # how much work
python3 run_schemes_scaling.py 'n2q1BA#0' n4:top3 n6:top4 --cutoff switch
python3 plot_schemes_scaling.py --cutoff switch --table

# 3. production potential, dense system
python3 run_schemes_scaling.py 'n2q1BA#0' n4:top3 n6:top4 --cutoff shift --density high
python3 plot_schemes_scaling.py --cutoff shift --density high

# 4. one scheme in your own input file
python3 schemes.py yaml 'n6q7AB#0' --dt 2.0
```

Selections: an id (`n6q7AB#0`), or the most efficient schemes of a family:
`n6q7AB:top3`, `n6q7:top3` (both orderings), `n6:top5` (all q), `n6BA:top5`.
Put ids with `#` in quotes.

### Selected schemes

`selected_schemes.txt` lists the schemes chosen for further analysis (one id per line, with the reason as a comment).
It works wherever a selection is accepted: `@selected_schemes.txt` (all), `@selected_schemes.txt:n4` (one order),
`@selected_schemes.txt:n4q6` (one order and q). For example
```bash
python3 schemes.py list @selected_schemes.txt          # Err_p, next-order Err_p+2, efficiency, distance, stability limits
python3 run_schemes_scaling.py @selected_schemes.txt:n4 --cutoff switch --T 1000
python3 plot_schemes_scaling.py @selected_schemes.txt:n4 --cutoff switch --T 1000
```
`stab/step` is the linear (harmonic-oscillator) stability limit (hω)_max of one step, `stab/q` the same per force evaluation.
It is the start of the first unstable interval with a growth of more than 1 % per step (`stability_limit(scheme, tol=1e-2)`).
Almost every multi-stage scheme also has narrow resonance gaps at hω ≈ π, 2π, ..., where the trace of the step matrix
(≈ 2 cos hω) touches ±2; they are about 1e-3 wide, so a coarse scan finds or misses them at random.
`strict` is the first hω with |tr| > 2 (usually ≈ π because of such a gap), `gap growth` the largest growth per step
in the gaps below `stab/step`.

### Literature schemes

`literature.py` holds 40 symmetric schemes (orders 4, 6 and 8) from the coefficient files of Blanes, Casas & Murua, *Splitting methods
for differential equations*, Acta Numerica (2024) (https://www.gicas.uji.es/SplittingMethods.html), in our convention
(a = drift, b = kick), with their Err² and efficiency per order from the Trotterization code (Code/Coefficients,
routine 3) and their distance from the origin. Names are `<ref>_<kind><order>q<q><AB|BA>`:
- `RKN`: Runge–Kutta–Nyström schemes (Blanes & Moan 2002, Okunbor & Skeel 1994, Blanes, Casas & Escorihuela-Tomàs 2022, order 8),
  e.g. `BM02_RKN6q11BA`; the roles of A and B are fixed (checked: with A = kick they drop to order 4);
- `S`: general splittings for separable systems (McLachlan 1995, Blanes & Moan 2002), both role assignments;
- `SS`: compositions of leapfrog (Forest–Ruth, Suzuki, Yoshida, Kahan–Li, Sofroniou–Spaletta; order 8: McLachlan q = 15
  and 17, Kahan–Li q = 17, Sofroniou–Spaletta q = 19 and 21), BA = of velocity Verlet.

They work like any other scheme id; `lit` selects all of them, `lit:n6`, `lit:RKN`, `lit:SS` a subset:
```bash
python3 schemes.py list lit:RKN
python3 run_schemes_scaling.py lit --cutoff switch --T 100 --seeds 1-16,123
```

## run_schemes_scaling.py

- Every run uses the same initial configuration and integrates to `--T` (default 100 fs) with
  n = T/dt steps, n from `--steps` (default `1-20,25,40,50,80,100,200,400,500,1000`).
- `--density low|high`, `--cutoff switch|shift|force_shift|none` (default `switch`), `--rc` (default 12 Å).
- Results go to `../Data/<density>_dens/Scheme_tests/results.json` (or `--results`).
  Each run is stored with all its settings, so one file can hold several cutoffs, cutoff radii and T.
  Runs already in the file are skipped: you can stop a sweep with Ctrl-C (it saves every 10 runs)
  and restart it, or add schemes and step counts later. `--rerun` forces new runs.
- `--workers` runs in parallel (default 4), each with `--threads` OpenMP threads (default 1).
- Cost: the low-density box needs about 0.2 ms per force evaluation, the high-density box about 4 ms.
  `--dry-run` prints the number of force evaluations of a sweep.
- Runs that stop or produce non-finite energies are stored as `failed` or `diverged`.

## plot_schemes_scaling.py

- Choose results with `--density`, `--cutoff`, `--rc`, `--T`; list scheme ids to plot a subset (max 8).
- The local slope in the legend is fitted to the points with 1e-13 ≤ max\|ΔE\| ≤ 1e-8 (`--fit`).
  Schemes with very small leading error constants can show a larger local slope than their order
  in that range, because the next-order terms still dominate.
- Below about 1e-15 the error is round-off.
- Runs with \|ΔE\| > 0.1 are drawn as × at the top (`--diverged`); the dotted line is 1 kT for the whole box.
- `--table` prints max\|ΔE\| for every scheme and step count.

## Cloud plots: all schemes of one family at a fixed cost

```bash
# 1. pick a cost in the scaling region of the order (look at the scaling plots first):
#    the best schemes must stay above round-off (~1e-14) and the worst ones must not diverge
python3 run_schemes_cloud.py --order 6 --q 9 --steps 5 --dry-run     # N = 5 steps, h = 20 fs at T = 100 fs
# 2. run all 514 schemes (AB and BA) and plot
python3 run_schemes_cloud.py --order 6 --q 9 --steps 5
python3 plot_schemes_cloud.py --order 6 --q 9
python3 plot_schemes_cloud.py --order 6 --q 9 --color diff            # colour by Err - min(Err), as in the Trotter plots
```

- Fixed cost: give `--cost` (force evaluations over T, N = round(cost/q)) or `--steps` N directly.
  Every scheme of the family runs with the same N, h = T/N, initial condition and potential.
- x: distance from the origin, ‖(c, d) − 1/(2q)‖ from `parameters_c`/`parameters_d` (`--ord 1|2`);
  y: theoretical error √(Error²) at the scheme's order; colour: RMS of ΔE over [0, T] (`--metric maxabs` for max|ΔE|),
  geometric mean over `--seeds`. Star: lowest measured error per ordering; grey ×: diverged runs, i.e. runs that
  stopped or whose max|ΔE| exceeds `--diverged` (default 1 kT = 2.5e-4 amu Å²/fs²). They are left out of the colour
  scale; `--hide-diverged` leaves them out of the plot.
- The plot script also prints the Spearman rank correlation between theoretical and measured error,
  and the `--top` schemes by measured error.
- Results are appended to `../Data/<density>_dens/Scheme_tests/cloud_n<order>_q<q>.jsonl`, one run per line;
  existing runs are skipped, so Ctrl-C and restart, or add seeds later. A file can hold several N;
  choose one for the plot with `--steps`.
- Large families: q = 14 has about 31,500 schemes. The dry run prints a rough time; `--sample N` runs a random subset
  of each ordering, `--limit N` the N most efficient by theory, `--rows 0-99` a range of rows.
- Time with 4 workers: all 514 q = 9 schemes took 7 s at low density (N = 5 and 20);
  a full q = 14 cloud (31,553 schemes) is estimated at about 20 min at low density and about 2 h at high density.
