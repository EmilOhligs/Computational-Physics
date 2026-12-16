"""Experiments for exercise 9, task 2. Run: ../.venv/bin/python experiments.py [2a 2b 2c]

Each part saves its PNG next to this file and stores its numbers in results.json.
All parts use the Poisson problem of task 1d: matrix of the lecture notes, f = 1, b_j = 1/2 dx^2, start x = 0.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.sparse.linalg import LinearOperator, cg as scipy_cg, gmres, spilu  # noqa: E402

from my_cg import cg, poisson_matrix, rel_residuals, steepest_descent  # noqa: E402

HERE = Path(__file__).parent
RESULTS = HERE / "results.json"
TOL = 1e-8

# same plot style as exercises 7 and 8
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


def to_json(o):
    return o.tolist() if hasattr(o, "tolist") else float(o)


def store(part, values):
    data = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    data[part] = values
    RESULTS.write_text(json.dumps(data, indent=1, default=to_json))
    print(part, json.dumps(values, default=to_json)[:600])


# ---------------------------------------------------------------- helpers

def poisson(N):
    return poisson_matrix(N), 0.5 / N**2 * np.ones(N - 1)


def count_steps(method, N):
    """Steps of my steepest descent ("sd") or CG ("cg") to ||r||/||b|| < 1e-8, start x = 0."""
    A, b = poisson(N)
    solver = {"sd": steepest_descent, "cg": cg}[method]
    _, xs = solver(A, b, np.zeros(N - 1), tol=TOL)
    return len(xs) - 1


def kappa_estimate(N):
    """lambda_max / lambda_min = (1 + cos(pi/N)) / (1 - cos(pi/N)) ~ 4 N^2 / pi^2."""
    return 4 * N**2 / np.pi**2


def loglog_slope(x, y):
    """Slope of the least-squares line through (log x, log y)."""
    return np.polyfit(np.log(x), np.log(y), 1)[0]


def scaled_system(N, seed=0):
    """Equation i multiplied by s_i in [1, 10]: SA x = Sb, same solution, not symmetric."""
    A, b = poisson(N)
    s = np.random.default_rng(seed).uniform(1, 10, N - 1)
    return s[:, None] * A, s * b, s


def gmres_history(A, b, restart):
    """Relative residual after every inner GMRES iteration (scipy, no preconditioner)."""
    hist = []
    gmres(A, b, rtol=TOL, atol=0, restart=restart, maxiter=10000,
          callback=hist.append, callback_type="pr_norm")
    return np.array(hist)


def jacobi_preconditioner(A):
    """P = D: applying P^-1 is a division by the diagonal."""
    d = np.diag(A).copy()
    return LinearOperator(A.shape, matvec=lambda r: r / d, dtype=float)


def ilu_preconditioner(A):
    """Incomplete LU (spilu, default drop tolerance); P^-1 r = U^-1 L^-1 r."""
    ilu = spilu(sp.csc_matrix(A))
    return LinearOperator(A.shape, matvec=ilu.solve, dtype=float)


def scipy_steps(method, A, b, M=None):
    """Iterations of scipy cg / gmres (no restart) to rtol 1e-8; one callback call per iteration."""
    calls = []
    if method == "cg":
        scipy_cg(A, b, rtol=TOL, atol=0, M=M, maxiter=100000, callback=calls.append)
    else:
        gmres(A, b, rtol=TOL, atol=0, M=M, restart=len(b), maxiter=10000,
              callback=calls.append, callback_type="pr_norm")
    return len(calls)


# ---------------------------------------------------------------- 2a) cost

def part_2a():
    Ns_cg = np.array([16, 32, 64, 128, 256, 512, 1024])
    Ns_sd = np.array([16, 32, 64, 128])
    k_cg = np.array([count_steps("cg", N) for N in Ns_cg])
    k_sd = np.array([count_steps("sd", N) for N in Ns_sd])
    slope_cg, slope_sd = loglog_slope(Ns_cg, k_cg), loglog_slope(Ns_sd, k_sd)
    # extrapolate steepest descent with the fitted power law
    c_sd = np.exp(np.polyfit(np.log(Ns_sd), np.log(k_sd), 1)[1])
    sd_1024 = c_sd * 1024**slope_sd

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    N_line = np.array([16, 1024])
    ax.loglog(N_line, kappa_estimate(N_line), "--", color=MUTED, lw=1.5, label=r"$\kappa \approx 4N^2/\pi^2$")
    ax.loglog(N_line, np.sqrt(kappa_estimate(N_line)), ":", color=MUTED, lw=1.5, label=r"$\sqrt{\kappa}$")
    ax.loglog(Ns_sd, k_sd, "o-", color=C[1], label=f"steepest descent (slope {slope_sd:.2f})")
    ax.loglog(Ns_cg, k_cg, "s-", color=C[0], label=f"CG (slope {slope_cg:.2f})")
    ax.loglog([1024], [sd_1024], "o", mfc="white", color=C[1], label=f"SD extrapolated: {sd_1024:.1e}")
    ax.set_xlabel("$N$")
    ax.set_ylabel(r"steps to $\|r\|/\|b\| < 10^{-8}$")
    ax.set_title("Cost: steps versus N")
    ax.legend()
    save(fig, "cost_2a.png")
    store("2a", {"N_cg": Ns_cg, "steps_cg": k_cg, "N_sd": Ns_sd, "steps_sd": k_sd,
                 "slope_cg": slope_cg, "slope_sd": slope_sd, "sd_1024_extrapolated": sd_1024,
                 "kappa": kappa_estimate(Ns_cg), "sqrt_kappa": np.sqrt(kappa_estimate(Ns_cg)),
                 "sd_over_kappa": k_sd / kappa_estimate(Ns_sd), "cg_over_sqrt_kappa": k_cg / np.sqrt(kappa_estimate(Ns_cg))})


# ---------------------------------------------------------------- 2b) GMRES

def part_2b():
    N = 64
    SA, Sb, s = scaled_system(N)
    x_exact = np.linalg.solve(*poisson(N))
    x_cg, xs = cg(SA, Sb, np.zeros(N - 1), tol=TOL, maxiter=2000)
    res_cg = rel_residuals(SA, Sb, xs)
    h63, h20 = gmres_history(SA, Sb, restart=63), gmres_history(SA, Sb, restart=20)

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.semilogy(np.arange(1, len(res_cg)), res_cg[1:], color=C[1], lw=1.2, label=f"my CG on $SA$ ({len(res_cg) - 1} steps, not converged)")
    ax.semilogy(np.arange(1, len(h63) + 1), h63, color=C[0], label=f"GMRES, restart = 63 ({len(h63)} steps)")
    ax.semilogy(np.arange(1, len(h20) + 1), h20, color=C[2], label=f"GMRES, restart = 20 ({len(h20)} steps)")
    for k in range(20, len(h20), 20):
        ax.axvline(k, color=GRID, lw=1, zorder=0)
    ax.axhline(TOL, color=MUTED, ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("iteration")
    ax.set_ylabel(r"$\|Sb - SAx\|/\|Sb\|$")
    ax.set_title(r"Not symmetric: $SAx = Sb$, $N = 64$")
    ax.legend()
    save(fig, "gmres_2b.png")
    store("2b", {"N": N, "symmetric": bool(np.allclose(SA, SA.T)), "cond_A": np.linalg.cond(poisson(N)[0]),
                 "cond_SA": np.linalg.cond(SA), "cg_steps": len(res_cg) - 1, "cg_final_residual": res_cg[-1],
                 "cg_min_residual": res_cg.min(), "cg_error": np.max(np.abs(x_cg - x_exact)),
                 "gmres63_steps": len(h63), "gmres20_steps": len(h20),
                 "gmres63_final": h63[-1], "gmres20_final": h20[-1],
                 "stored_floats_63": 63 * (N - 1), "stored_floats_20": 20 * (N - 1)})


# ---------------------------------------------------------------- 2c) preconditioners

def part_2c():
    N = 64
    A, b = poisson(N)
    SA, Sb, _ = scaled_system(N)
    rows = {}
    for name, M_of in (("none", lambda X: None), ("jacobi", jacobi_preconditioner), ("ilu", ilu_preconditioner)):
        rows[name] = {"cg_A": scipy_steps("cg", A, b, M=M_of(A)),
                      "gmres_SA": scipy_steps("gmres", SA, Sb, M=M_of(SA))}
    ilu = spilu(sp.csc_matrix(SA))
    fill = {"nnz_SA": int(np.count_nonzero(SA)), "nnz_L_plus_U": int(ilu.L.nnz + ilu.U.nnz)}
    D_inv_SA = SA / np.diag(SA)[:, None]
    store("2c", {"N": N, "steps": rows, "ilu_fill": fill,
                 "jacobi_SA_equals_A": bool(np.allclose(D_inv_SA, A))})
    print(f"{'':8s} {'CG on A':>8s} {'GMRES on SA':>12s}")
    for name, r in rows.items():
        print(f"{name:8s} {r['cg_A']:8d} {r['gmres_SA']:12d}")


PARTS = {"2a": part_2a, "2b": part_2b, "2c": part_2c}

if __name__ == "__main__":
    for part in sys.argv[1:] or PARTS:
        PARTS[part]()
