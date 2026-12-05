"""Static first-mode normalization, Eq. (58) of arXiv:2610.10746v1."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "calculations" / "energy"))
from medicion import Recta, energia

if __name__ == "__main__":
    exact = 4 / math.pi**4
    for order in (6, 12):
        value = energia(Recta(1), 1, oq=order, os=10, ft=20)["E_media"]
        print(f"order {order:2d}: {value:.17f}   absolute error {abs(value-exact):.2e}")
        assert abs(value - exact) < 1e-16
