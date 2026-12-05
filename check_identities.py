"""Independent check of the identities for the errors at prescribed points.

The identities of the manuscript express the error at the tip, the error of the
spatial derivative at an interior point and the error at the edge as integrals
of the remainder B_N of the sawtooth series evaluated at the gap d(u) and at
d_+(u) = 2u - d(u).  This program evaluates those integrals by quadrature, with
the closed form of B_N, and compares them with the errors tabulated in
pair/trazas.csv, hyperbola/trazas.csv and energy/energias.csv, which were
obtained from the exact field.  It also checks the closed sums for a straight
edge, the two-sided bound of the lemma for Q_N and the bounds of the
proposition for the error at the tip.  Only NumPy is required and no other
program of this package is imported.  Run it with

    python check_identities.py
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE = Path(__file__).resolve().parent
H, L, BETA2, BETA3 = 0.5, 1 / 6, 1 / 4, 27 / 16


def sawtooth_remainder(n_harm, w):
    """B_N(w) = sum over n > N of sin(2 pi n w) / n."""
    w = np.asarray(w, float)
    f = w - np.floor(w)
    n = np.arange(1, n_harm + 1)[:, None]
    value = np.pi * (0.5 - f) - np.sum(np.sin(2 * np.pi * n * w[None, :]) / n, axis=0)
    return np.where(f == 0.0, 0.0, value)


def primitive(n_harm, w):
    """Q_N(w) = sum over n > N of (1 - cos(2 pi n w)) / n^2."""
    w = np.atleast_1d(np.asarray(w, float))
    f = w - np.floor(w)
    n = np.arange(1, n_harm + 1)[:, None]
    return np.pi ** 2 * f * (1 - f) - np.sum((1 - np.cos(2 * np.pi * n * w[None, :])) / n ** 2, axis=0)


def nodes(n_harm, breaks, order=16):
    """Gauss-Legendre rule on [0, H] with panels of width 1/(6N), split at the given points."""
    pts = np.unique(np.clip(np.r_[np.linspace(0, H, max(8, 3 * n_harm) + 1), breaks], 0, H))
    x, w = leggauss(order)
    mid, half = (pts[:-1] + pts[1:]) / 2, np.diff(pts) / 2
    return (mid[:, None] + half[:, None] * x).ravel(), (half[:, None] * w).ravel()


class Gap:
    """Gap d(u) of the four families: A, B, R (straight) and H (hyperbolic)."""

    def __init__(self, kind, delta, alpha=None):
        self.kind, self.delta, self.alpha = kind, delta, alpha
        if kind == "H":
            self.k = math.sqrt(delta / (2 - delta))
            self.p_end = (1 - delta) / math.sqrt(delta * (2 - delta))
        self.D = float(self.d(H))

    def d(self, u):
        u = np.asarray(u, float)
        if self.kind == "A":
            return self.delta * u + BETA2 * u ** 2
        if self.kind == "B":
            return self.delta * u + BETA3 * np.maximum(u - L, 0) ** 3
        if self.kind == "R":
            return self.delta * u
        p = self.p_end - self.alpha * u
        g, g_end = np.hypot(1, p), math.hypot(1, self.p_end)
        return u * (self.k + 1 / (g + p)) / (g_end + g)

    def d_plus(self, u):
        return 2 * np.asarray(u, float) - self.d(u)

    def root(self, function, target):
        lo, hi = 0.0, H
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if function(mid) < target else (lo, mid)
        return (lo + hi) / 2

    def dwell(self, n_harm):
        return H if self.D <= 1 / n_harm else self.root(self.d, 1 / n_harm)


def errors(gap, n_harm):
    """Tip error, its slow part, interior slope error and edge error from the identities."""
    b = lambda w: sawtooth_remainder(n_harm, w)
    u, w = nodes(n_harm, [L])
    tip = (w @ (b(gap.d(u)) + b(gap.d_plus(u)) + 2 * b(u))) / np.pi
    slow = (w @ b(gap.d(u))) / np.pi
    u, w = nodes(n_harm, [L, gap.root(gap.d_plus, 0.25)])
    interior = (w @ (b(0.25 - gap.d_plus(u)) + b(gap.d_plus(u))
                     - b(0.25 + gap.d(u)) + b(gap.d(u)))) / (2 * np.pi)
    breaks = [L]
    if 1 - 2 * gap.D < gap.d_plus(H):
        breaks.append(gap.root(gap.d_plus, 1 - 2 * gap.D))
    u, w = nodes(n_harm, breaks)
    edge = (w @ (b(gap.d(u)) + b(2 * gap.D - gap.d(u)) + b(gap.d_plus(u))
                 - b(2 * gap.D + gap.d_plus(u)))) / (2 * np.pi)
    return tip, slow, interior, edge


def straight_sums(n_harm, delta):
    """Closed sums for a straight edge, written as complete sums minus partial sums."""
    n = np.arange(1, n_harm + 1, dtype=float)
    h = delta * (2 - delta)
    tip = 0.5 - np.sum((1 - (-1.0) ** n + (1 - np.cos(np.pi * n * delta)) / h) / (np.pi * n) ** 2)
    edge = (1 - delta) / (2 * (2 - delta)) - np.sum(np.sin(np.pi * n * delta) ** 2 / (h * (np.pi * n) ** 2))
    return tip, edge


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=HERE / "calculations")
    data = parser.parse_args().data

    worst, cases, bound_ok = 0.0, 0, True
    for row in read(data / "pair" / "trazas.csv"):
        n_harm = int(row["N"])
        if n_harm > 256:
            continue
        gap = Gap(row["borde"], float(row["delta"]))
        tip, slow, interior, _ = errors(gap, n_harm)
        tau = gap.dwell(n_harm)
        worst = max(worst, abs(tip - float(row["traza_t"])), abs(interior - float(row["traza_x"])),
                    abs(tau - float(row["tau"])))
        bound_ok &= tau / (32 * np.pi ** 2) <= slow <= tau / 2 and abs(tip - slow) <= 3 / (np.pi ** 2 * n_harm)
        cases += 1
    print(f"A and B, {cases} cases: largest difference between the identities and the tabulated "
          f"tip error, interior error and dwell time = {worst:.1e}")
    total = worst

    worst, cases = 0.0, 0
    for row in read(data / "hyperbola" / "trazas.csv"):
        n_harm = int(row["N"])
        if n_harm > 256:
            continue
        gap = Gap("H", float(row["delta_final"]), float(row["alpha"]))
        tip, slow, interior, edge = errors(gap, n_harm)
        tau = gap.dwell(n_harm)
        worst = max(worst, abs(tip - float(row["T_punta"])), abs(edge - float(row["X_borde"])),
                    abs(interior - float(row["X_aux"])), abs(gap.D - float(row["D"])),
                    abs(tau - float(row["tau"])))
        bound_ok &= tau / (32 * np.pi ** 2) <= slow <= tau / 2 and abs(tip - slow) <= 3 / (np.pi ** 2 * n_harm)
        cases += 1
    print(f"Hyperbolic edge, {cases} cases: largest difference in the tip, edge and interior "
          f"errors, D and the dwell time = {worst:.1e}")
    total = max(total, worst)

    worst_field, worst_sum, cases = 0.0, 0.0, 0
    for row in read(data / "energy" / "energias.csv"):
        n_harm = int(row["N"])
        if row["borde"] != "R" or n_harm > 256:
            continue
        delta = float(row["delta"])
        tip_sum, edge_sum = straight_sums(n_harm, delta)
        tip, slow, _, edge = errors(Gap("R", delta), n_harm)
        worst_field = max(worst_field, abs(tip_sum - float(row["traza_t"])))
        worst_sum = max(worst_sum, abs(tip_sum - tip), abs(edge_sum - edge))
        cases += 1
    print(f"Straight edge, {cases} cases: closed sum for the tip error against the tabulated "
          f"value = {worst_field:.1e}; closed sums against the identities = {worst_sum:.1e}")

    rng = np.random.default_rng(1)
    lemma_ok, smallest = True, np.inf
    for n_harm in (1, 2, 3, 5, 17, 64, 257, 1000):
        ell = np.r_[rng.uniform(1e-6, 0.5, 4000), 10.0 ** rng.uniform(-7, -0.31, 4000), 0.5]
        q = primitive(n_harm, ell)
        scale = np.minimum(ell, 1 / n_harm)
        lemma_ok &= bool(np.all(q >= scale / 16) and np.all(q <= np.pi ** 2 * scale * (1 + 1e-12)))
        smallest = min(smallest, float(np.min(q / scale)))
    print(f"Lemma for Q_N on 64008 samples: holds = {lemma_ok}; smallest ratio "
          f"Q_N(l)/min(l,1/N) = {smallest:.4f} (the lemma guarantees 1/16)")
    print(f"Bounds of the proposition for the tip error in the 40 cases: hold = {bound_ok}")
    assert total < 1e-11 and worst_field < 1e-11 and worst_sum < 1e-11 and lemma_ok and bound_ok


if __name__ == "__main__":
    main()
