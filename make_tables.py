"""Tables 1 and 3 of the manuscript and the other numbers quoted in its text.

The tables and the numbers of Sections 5, 7 and 8 are read from the tabulated
results.  The numbers of Section 5.3 on infinitely differentiable trajectories
follow from their closed-form gaps by one quadrature and one root search.  Run
with

    python make_tables.py

The option --latex prints the rows of the two tables in LaTeX form.
"""
import argparse
import csv
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(data, name):
    with (data / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sci(value, digits=3):
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return rf"${mantissa}\times10^{{{int(exponent)}}}$"


def table_hyperbola(data, perfil, latex):
    labels = {"N^-2": (r"$N^{-2}$", "N^-2"), "1/N": (r"$N^{-1}$", "1/N"),
              "3/N": (r"$3/N$", "3/N"), "N^-1/2": (r"$N^{-1/2}$", "N^-1/2")}
    print("Table 1. Hyperbolic edge, alpha = 1, N = 8192")
    print("path          z        T_N       F(z)        X_N      F(2z)     T_N-T_N^c   leading order")
    for row in read(data, "hyperbola/trazas.csv"):
        if int(row["N"]) != 8192 or float(row["alpha"]) != 1:
            continue
        n, delta = 8192, float(row["delta_final"])
        z = n * delta
        tip, edge = float(row["T_punta"]), float(row["X_borde"])
        diff = tip - float(row["T_recta"])
        lead = (1 - math.sin(math.pi * z) / (math.pi * z)) / (2 * math.sqrt(2) * math.pi ** 2 * n * math.sqrt(delta))
        tex, plain = labels[row["camino"]]
        if latex:
            ztext = sci(z, 1) if z < 0.01 else (f"${z:.0f}$" if abs(z - round(z)) < 1e-9 else f"${z:.1f}$")
            print(f"{tex} & {ztext} & ${tip:.6f}$ & ${perfil(z):.6f}$ & ${edge:.6f}$ & "
                  f"${perfil(2 * z):.6f}$ & {sci(diff)} & {sci(lead)}\\\\")
        else:
            print(f"{plain:8s} {z:9.4f}  {tip:.6f}  {perfil(z):.6f}  {edge:.6f}  {perfil(2 * z):.6f}  "
                  f"{diff:.4e}  {lead:.4e}")


def table_energy(data, latex):
    tip = {r["borde"]: r for r in read(data, "energy/limite.csv")}
    aperture = {r["borde"]: r for r in read(data, "energy/detector.csv") if int(r["N"]) == 1024}
    total = {r["borde"]: r for r in read(data, "energy/refinamiento_1024.csv")}
    names = {"A": "A", "B": "B", "R": "Straight", "H": r"Hyperbolic, $\alpha=1$"}
    limits = {"A": ("0", 0.0), "B": ("11/36", 100 * 11 / 36), "R": ("3/4", 75.0), "H": ("3/4", 75.0)}
    print("\nTable 3. Relative energy deficits in percent, N = 1024, delta = N^-2")
    print("edge                  peak     aperture        total   limit of the peak deficit")
    for key, name in names.items():
        assert float(aperture[key]["anchura"]) == 1 / 32
        peak = 100 * float(tip[key]["deficit_local"])
        window = 100 * float(aperture[key]["deficit_sensor_rel"])
        mean = 100 * float(total[key]["deficit_global_rel"])
        fraction, value = limits[key]
        if latex:
            limit = "$0$" if value == 0 else f"${value:.2f}$ \\ $({fraction})$".replace(" \\ ", "\\ ")
            print(f"{name} & ${peak:.3f}$ & ${window:.4f}$ & {sci(mean)} & {limit}\\\\")
        else:
            print(f"{name.replace('$', ''):20s} {peak:8.4f}  {window:10.6f}  {mean:12.9f}  {value:8.4f}")


def quoted_numbers(data):
    rows = read(data, "energy/energias.csv")
    print("\nSection 7. Sampled errors divided by the dwell time, 60 cases")
    for column, text in (("max_t", "temporal"), ("max_q", "spatial ")):
        ratios = [float(r[column]) / float(r["tau"]) for r in rows]
        print(f"  {text} derivative: between {min(ratios):.4f} and {max(ratios):.4f}")
    gap = max(abs(float(r["max_t"]) - abs(float(r["traza_t"]))) for r in rows)
    ratio = [float(r["max_q"]) / float(r["max_t"]) for r in rows]
    print(f"  largest |sampled temporal maximum - tip error| = {gap:.1e}")
    print(f"  spatial over temporal sampled error: between {min(ratio):.4f} and {max(ratio):.4f}")

    print("\nSection 5. Tip errors of A and B along delta = N^-2")
    coefficient = math.gamma(1 / 3) / (2 * math.pi * (2 * math.pi * 27 / 16) ** (1 / 3))
    print(f"  limits: 1/pi = {1 / math.pi:.4f}, coefficient of N^(-1/3) = {coefficient:.6f}")
    for r in read(data, "pair/trazas.csv"):
        if r["regimen"] != "N^-2":
            continue
        n, tip = int(r["N"]), float(r["traza_t"])
        if r["borde"] == "A":
            print(f"  A  N={n:6d}  tau_N={float(r['tau']):.5f}  sqrt(N) T_N = {math.sqrt(n) * tip:.4f}")
        else:
            print(f"  B  N={n:6d}  tau_N={float(r['tau']):.5f}  (T_N - 1/12) N^(1/3) = {(tip - 1 / 12) * n ** (1 / 3):.4f}")

    print("\nSection 8. Scaled deficit N (E - mean energy) at N = 1024 and its limit")
    total = {r["borde"]: r for r in read(data, "energy/refinamiento_1024.csv")}
    limit = {float(r["L"]): float(r["C"]) for r in read(data, "energy/coeficientes_limite.csv")
             if float(r["z"]) == 0}
    for key, length, name in (("B", 1 / 6, "B"), ("R", 0.5, "straight"), ("H", 0.5, "hyperbolic")):
        print(f"  {name:10s} {float(total[key]['N_defecto']):.8f}   limit {limit[length]:.8f}")


def smooth_trajectories():
    """Section 5.3: the infinitely differentiable trajectory with u0 = 0 as delta -> 0.

    Its gap is d(u) = q * integral of exp(-1/(24 s)) over (0, u), with q fixed by
    d(H) = 1/16, and the dwell time decreases with delta, so that its supremum
    over 0 < delta < 1/4 is the limit delta -> 0.
    """
    from scipy.integrate import quad
    from scipy.optimize import brentq

    half = 0.5

    def kernel(s):
        return math.exp(-1 / (24 * s)) if s > 0 else 0.0

    def integral(u):
        return quad(kernel, 0, u, epsabs=1e-16, epsrel=1e-13, limit=200)[0]

    q = 1 / (16 * integral(half))
    print("\nSection 5.3. Infinitely differentiable trajectory with u0 = 0, delta -> 0")
    print(f"  q = {q:.4f}")
    for exponent in (10, 20):
        n = 2 ** exponent
        dwell = brentq(lambda u: q * integral(u) - 1 / n, 1e-9, half, xtol=1e-15)
        bound = 1 / (24 * math.log(q * n / 2))
        print(f"  N = 2^{exponent}: sup tau_N = {dwell:.4f}, lower bound "
              f"1/(24 ln(qN/2)) = {bound:.4f}; boundary A: 2/sqrt(N) = {2 / math.sqrt(n):.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=HERE / "calculations")
    parser.add_argument("--latex", action="store_true")
    args = parser.parse_args()
    sys.path.append(str(args.data / "energy"))
    from hiperbola import perfil
    table_hyperbola(args.data, perfil, args.latex)
    table_energy(args.data, args.latex)
    if not args.latex:
        quoted_numbers(args.data)
        smooth_trajectories()


if __name__ == "__main__":
    main()
