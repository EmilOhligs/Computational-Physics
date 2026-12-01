"""Timing and pivoting experiments for exercise 7. Run: ../.venv/bin/python experiments.py [2ab 2c 2d]

Each part saves its PNG next to this file and stores its numbers in results.json.
"""
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.linalg import lu_factor, lu_solve  # noqa: E402

from lu_fast import lu_block, lu_outer, lu_rows  # noqa: E402
from my_lu import gauss_solve_pivot, lu_nopivot, lu_solve_nopivot  # noqa: E402

HERE = Path(__file__).parent
RESULTS = HERE / "results.json"

# validated categorical palette (blue, orange, aqua, yellow, violet), ink and grid tones
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 11, "mathtext.fontset": "cm",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2,
    "legend.frameon": False, "legend.fontsize": 9.5, "axes.titleweight": "bold", "axes.titlesize": 12,
    "axes.titlelocation": "left", "figure.constrained_layout.use": True,
})


def save(fig, name):
    fig.savefig(HERE / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def store(part, values):
    data = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    data[part] = values
    RESULTS.write_text(json.dumps(data, indent=1, default=float))
    print(part, json.dumps(values, default=float)[:600])


# ---------------------------------------------------------------- helpers

def fit_slope(N, t):
    """Exponent p of t ~ N^p: slope of the line through log t over log N."""
    return np.polyfit(np.log(N), np.log(t), 1)[0]


def epsilon_errors(eps_values):
    """Max-norm errors of A x = b, A = [[eps, 1], [1, 1]], b = (1, 2): (without pivoting, with pivoting)."""
    b = np.array([1.0, 2.0])
    without, with_pivot = [], []
    for eps in eps_values:
        A = np.array([[eps, 1.0], [1.0, 1.0]])
        x = np.array([1.0, 1 - 2 * eps]) / (1 - eps)
        without.append(np.abs(lu_solve_nopivot(*lu_nopivot(A), b) - x).max())
        with_pivot.append(np.abs(gauss_solve_pivot(A, b) - x).max())
    return np.array(without), np.array(with_pivot)


def random_matrix(n):
    """Diagonally dominant test matrix (no pivoting needed), fixed seed."""
    return np.random.default_rng(n).uniform(-1, 1, (n, n)) + n * np.eye(n)


def best_time(f, min_runs=3, total=0.2, slow=2.0, max_runs=1000):
    """Minimum over repeated runs after one warm-up call; stops after 2 runs if a run is slower than `slow` s."""
    f()
    ts = []
    while len(ts) < max_runs:
        t0 = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t0)
        if len(ts) >= min_runs and sum(ts) >= total or len(ts) >= 2 and ts[-1] > slow:
            break
    return min(ts)


# ---------------------------------------------------------------- 2a/2b scaling

def part_2ab():
    small = [20, 30, 45, 70, 100, 140, 200]
    mid = small + [300, 500, 700, 1000]
    big = mid + [1400, 2000]
    sizes = {"lu_nopivot": small, "lu_rows": mid, "lu_outer": big,
             "lu_block": big + [3000, 5000], "SciPy lu_factor": [100, 200, 500, 1000, 2000, 3500, 5000]}
    funcs = {"lu_nopivot": lu_nopivot, "lu_rows": lu_rows, "lu_outer": lu_outer, "lu_block": lu_block,
             "SciPy lu_factor": lu_factor}
    lu_t = {name: [best_time(lambda: f(A)) for A in map(random_matrix, sizes[name])] for name, f in funcs.items()}
    # solve: own substitution with (L, U) from lu_block, SciPy lu_solve with lu_factor
    solve_sizes = {"lu_solve_nopivot": big, "SciPy lu_solve": sizes["SciPy lu_factor"]}
    solve_t = {"lu_solve_nopivot": [], "SciPy lu_solve": []}
    for n in big:
        L, U = lu_block(random_matrix(n))
        solve_t["lu_solve_nopivot"].append(best_time(lambda: lu_solve_nopivot(L, U, np.ones(n))))
    for n in solve_sizes["SciPy lu_solve"]:
        lu, b = lu_factor(random_matrix(n)), np.ones(n)
        solve_t["SciPy lu_solve"].append(best_time(lambda: lu_solve(lu, b)))

    tail = {name: 0 if name == "lu_nopivot" else -3 for name in funcs}      # slope: all N or the 3 largest
    slopes = {name: fit_slope(sizes[name][tail[name]:], t[tail[name]:]) for name, t in lu_t.items()}
    slopes_solve = {name: fit_slope(solve_sizes[name][-3:], t[-3:]) for name, t in solve_t.items()}
    ratio = {f"{name}/SciPy N={n}": lu_t[name][sizes[name].index(n)] / lu_t["SciPy lu_factor"][sizes["SciPy lu_factor"].index(n)]
             for name in funcs if name != "SciPy lu_factor" for n in (100, 200)}
    ratio |= {f"lu_solve_nopivot/SciPy N={n}": solve_t["lu_solve_nopivot"][big.index(n)]
              / solve_t["SciPy lu_solve"][solve_sizes["SciPy lu_solve"].index(n)] for n in (100, 200)}
    L0, U0 = lu_nopivot(random_matrix(200))
    deviation = {name: [np.abs(M - M0).max() for M, M0 in zip(funcs[name](random_matrix(200)), (L0, U0))]
                 for name in ("lu_rows", "lu_outer", "lu_block")}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for i, name in enumerate(funcs):
        ax1.loglog(sizes[name], lu_t[name], "o-", color=C[i], ms=4, label=f"{name}  (Steigung {slopes[name]:.2f})")
    for i, name in enumerate(solve_t):
        ax2.loglog(solve_sizes[name], solve_t[name], "o-", color=C[i], ms=4,
                   label=f"{name}  (Steigung {slopes_solve[name]:.2f})")
    for ax, powers, t_anchor in ((ax1, (2, 3), lu_t["lu_block"][-1] / 10), (ax2, (2,), solve_t["SciPy lu_solve"][-1] / 10)):
        N = np.array([200, 5000])
        for p in powers:
            ax.loglog(N, t_anchor * (N / 5000.0) ** p, "--" if p == 3 else ":", color=MUTED, lw=1.2, label=f"$N^{p}$")
    ax1.set(xlabel="$N$", ylabel="Zeit [s]", title="LU-Zerlegung: Zeit über $N$")
    ax2.set(xlabel="$N$", ylabel="Zeit [s]", title="Lösen mit gegebenem $L$, $U$")
    for ax in (ax1, ax2):
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    save(fig, "scaling_2ab.png")
    store("2ab", {"sizes": sizes, "solve_sizes": solve_sizes, "lu_times": lu_t, "solve_times": solve_t,
                  "slopes_lu": slopes, "slopes_solve": slopes_solve, "ratio_own_over_scipy": ratio,
                  "max_deviation_N200_L_U": deviation})


# ---------------------------------------------------------------- 2c many right-hand sides

def part_2c():
    ks, Ns = [1, 2, 5, 10, 20, 50, 100], [500, 1000, 2000]
    B = np.random.default_rng(0).uniform(-1, 1, (max(ks), max(Ns)))
    t_solve, t_lu = {}, {}
    for n in Ns:
        A = random_matrix(n)

        def direct(k):
            return np.array([np.linalg.solve(A, b) for b in B[:k, :n]])

        def factored(k):
            lu = lu_factor(A)
            return np.array([lu_solve(lu, b) for b in B[:k, :n]])

        t_solve[n], t_lu[n] = [], []
        for k in ks:
            assert np.allclose(direct(k), factored(k))
            t_solve[n].append(best_time(lambda: direct(k)))
            t_lu[n].append(best_time(lambda: factored(k)))
    speedup = {n: [a / b for a, b in zip(t_solve[n], t_lu[n])] for n in Ns}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax1.loglog(ks, t_solve[1000], "o-", color=C[0], label="$k\\times$ np.linalg.solve")
    ax1.loglog(ks, t_lu[1000], "o-", color=C[1], label="1$\\times$ lu_factor + $k\\times$ lu_solve")
    ax1.set(xlabel="Anzahl rechter Seiten $k$", ylabel="Zeit [s]", title="$N=1000$: Zeit über $k$")
    ax1.legend(loc="upper left")
    for i, n in enumerate(Ns):
        ax2.semilogx(ks, speedup[n], "o-", color=C[i], label=f"$N={n}$")
    ax2.set(xlabel="Anzahl rechter Seiten $k$", ylabel="Speedup (solve / LU)", title="Gewinn durch einmalige Zerlegung")
    ax2.legend(loc="upper left")
    save(fig, "many_rhs_2c.png")
    store("2c", {"k": ks, "t_solve": t_solve, "t_lu": t_lu, "speedup": speedup,
                 "speedup_k100": {n: speedup[n][-1] for n in Ns}})


# ---------------------------------------------------------------- 2d pivoting

def part_2d():
    eps = 10.0 ** -np.arange(1, 21)
    without, with_pivot = epsilon_errors(eps)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.loglog(eps, np.maximum(without, 1e-17), "o-", color=C[1], label="ohne Pivotisierung")
    ax.loglog(eps, np.maximum(with_pivot, 1e-17), "o-", color=C[0], label="mit Pivotisierung")
    ax.loglog(eps, np.minimum(1, np.finfo(float).eps / eps), "--", color=MUTED, lw=1.2, label=r"$\varepsilon_{mach}/\varepsilon$")
    ax.set(xlabel=r"$\varepsilon$", ylabel=r"$\max|x - x_{exakt}|$", ylim=(5e-18, 5),
           title=r"$\varepsilon$-Matrix: Fehler (Fehler 0 als $10^{-17}$ gezeichnet)")
    ax.legend(loc="center left")
    save(fig, "pivoting_2d.png")
    store("2d", {"eps": eps.tolist(), "error_without_pivot": without.tolist(),
                 "error_with_pivot": with_pivot.tolist()})


PARTS = {"2ab": part_2ab, "2c": part_2c, "2d": part_2d}

if __name__ == "__main__":
    for p in sys.argv[1:] or PARTS:
        PARTS[p]()
