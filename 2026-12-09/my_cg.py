# Steepest descent and CG, exercise 9, task 1
import numpy as np
import matplotlib.pyplot as plt


def poisson_matrix(N):
    # matrix of the lecture notes (exercise 8): -1/2 u_{j-1} + u_j - 1/2 u_{j+1}, unknowns u_1, ..., u_{N-1}
    n = N - 1
    return np.eye(n) - 0.5 * np.eye(n, k=1) - 0.5 * np.eye(n, k=-1)


def steepest_descent(A, b, x0, tol=1e-8, maxiter=100000):
    # returns the solution and the array of all iterates x^0, x^1, ... (one per row)
    x = np.array(x0, dtype=float)
    xs = [x.copy()]
    for k in range(maxiter):
        # YOUR CODE HERE
        r = b - A @ x
        alpha = r @ r / (r @ (A @ r))
        x = x + alpha * r
        xs.append(x.copy())
        if np.linalg.norm(b - A @ x) < tol * np.linalg.norm(b):
            break
    return x, np.array(xs)


def cg(A, b, x0, tol=1e-8, maxiter=100000):
    # returns the solution and the array of all iterates x_0, x_1, ... (one per row)
    x = np.array(x0, dtype=float)
    r = b - A @ x
    p = r.copy()
    xs = [x.copy()]
    for k in range(maxiter):
        # YOUR CODE HERE
        alpha = r @ r / (p @ (A @ p))
        x = x + alpha * p
        r_new = r - alpha * (A @ p)
        beta = r_new @ r_new / (r @ r)
        p_new = r_new + beta * p
        r = r_new
        p = p_new
        xs.append(x.copy())
        if np.linalg.norm(r) < tol * np.linalg.norm(b):
            break
    return x, np.array(xs)


def pcg(A, b, x0, d, tol=1e-8, maxiter=100000):
    # CG with Jacobi preconditioner P = D, d = diagonal of A as a vector
    x = np.array(x0, dtype=float)
    xs = [x.copy()]
    # as cg, with z = r / d; append x to xs after every step and stop when ||r|| < tol ||b||
    # YOUR CODE HERE
    raise NotImplementedError
    return x, np.array(xs)


def plot_paths(A, b, paths, labels):
    # contour lines of f(x) = 1/2 x^T A x - b^T x and the iterates (rows of each path), for 2x2 matrices
    x_star = np.linalg.solve(A, b)
    span = 1.2 * max(np.max(np.abs(path - x_star)) for path in paths)
    X, Y = np.meshgrid(np.linspace(x_star[0] - span, x_star[0] + span, 300),
                       np.linspace(x_star[1] - span, x_star[1] + span, 300))
    F = 0.5 * (A[0, 0] * X**2 + 2 * A[0, 1] * X * Y + A[1, 1] * Y**2) - b[0] * X - b[1] * Y
    plt.contour(X, Y, F, levels=15, colors="lightgray")
    for path, label in zip(paths, labels):
        plt.plot(path[:, 0], path[:, 1], "o-", ms=4, label=f"{label} ({len(path) - 1} steps)")
    plt.plot(*x_star, "kx", ms=12, mew=2)
    plt.gca().set_aspect("equal")
    plt.xlabel("$x_1$")
    plt.ylabel("$x_2$")
    plt.legend()
    plt.show()


def rel_residuals(A, b, xs):
    return np.linalg.norm(b - xs @ A.T, axis=1) / np.linalg.norm(b)
