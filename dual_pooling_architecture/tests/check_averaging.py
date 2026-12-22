"""Averaging the iterates of gradient descent is a ridge penalty towards the start. (Neu & Rosasco 2018 show it for SGD.)

Linear least squares, f(x) = f0(x) + x'(theta - theta0), step eta, geometric weights (1-g) g^t on the iterates t = 0, 1, ...:
the averaged iterate equals exactly argmin |X theta - y|^2 / (2n) + lam/2 |theta - theta0|^2 with 1/lam = eta g / (1 - g).
So the average is worth as much as its centre: from a start that is a solution it removes noise, from a random one it adds bias.
Part 2 compares the test error of the last and the uniformly averaged iterate from a good and from a random start."""
import numpy as np

rng = np.random.default_rng(0)
n, d = 60, 40
X, theta0 = rng.normal(size=(n, d)) @ np.diag(0.97 ** np.arange(d)), rng.normal(size=d)
y = X @ rng.normal(size=d) + rng.normal(size=n)
S, c = X.T @ X / n, X.T @ y / n
eta = 0.5 / np.linalg.eigvalsh(S).max()
for g in (0.9, 0.99, 0.999):
    th, avg, w = theta0.copy(), np.zeros(d), 1 - g
    for _ in range(int(40 / (1 - g))):
        avg += w * th
        w *= g
        th = th - eta * (S @ th - c)
    lam = (1 - g) / (eta * g)
    ridge = np.linalg.solve(S + lam * np.eye(d), c + lam * theta0)
    print(f"geometric weights g = {g}: |average - ridge towards the start| / |ridge| = {np.linalg.norm(avg - ridge) / np.linalg.norm(ridge):.1e}")


def run(start_err, steps=400, reps=60, n=200, d=300, noise=1.0, batch=20):
    """Mean squared error on new rows of SGD's last iterate, of the average of all iterates, and of the start itself."""
    out = []
    for r in range(reps):
        g = np.random.default_rng(r)
        scale = 1 / np.sqrt(1 + np.arange(d) / 10)
        star = g.normal(size=d) * scale
        th = star + start_err * g.normal(size=d) * scale                                  # distance of the start to the truth
        X = g.normal(size=(n, d)) * scale
        y = X @ star + noise * g.normal(size=n)
        risk = lambda t: ((t - star) ** 2 * scale ** 2).sum()                             # noqa: E731
        avg, res, eta = th.copy(), [risk(th)], 0.02
        for t in range(1, steps + 1):
            i = g.integers(0, n, batch)
            lr = eta * min(t / (0.06 * steps), (steps - t) / (0.94 * steps))             # the harness's schedule
            th = th - lr * X[i].T @ (X[i] @ th - y[i]) / batch * 10
            avg += (th - avg) / (t + 1)
        out.append(res + [risk(th), risk(avg)])
    m = np.mean(out, 0)
    d_ = np.array(out)[:, 2] - np.array(out)[:, 1]
    return m, d_.mean(), d_.std(ddof=1) / len(d_) ** 0.5


print("excess risk            start    last iterate   average of all   average - last (± s.e.)")
for name, e in (("start near the solution", 0.3), ("random start", 1.4)):
    m, dm, se = run(e)
    print(f"{name:23s}{m[0]:5.2f}   {m[1]:9.3f}   {m[2]:12.3f}      {dm:+.3f} ± {se:.3f}")
