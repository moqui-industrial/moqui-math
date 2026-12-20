"""The oracle of the matrix exponential and of the complex linear systems (Language.md 8.4): scipy's expm, numpy's solve,
lstsq and inv. Nothing here reads moqui-math. Run it where numpy and scipy are installed and keep its output as expm.json:

    podman run --rm --network=none -v "$PWD/test/fixtures/expm:/w:ro" <an image with scipy> python -I /w/expm.py > expm.json
"""
import json
import sys

import numpy as np
import scipy
import scipy.linalg


def numbers(rows, cols, k, scale):
    """Numbers that need no generator."""
    return np.array([[((i * cols + j) * 37 + k * 11) % 17 - 8 for j in range(cols)] for i in range(rows)]) / scale


def value(a):
    a = np.asarray(a)
    if np.iscomplexobj(a):
        return {"real": a.real.tolist(), "imaginary": a.imag.tolist()}
    return a.tolist()


out = {"numpy": np.__version__, "scipy": scipy.__version__, "expm": {}, "systems": {}}

# one matrix for each degree of the approximant, by its 1-norm: 3, 5, 7, 9, and 13 with and without squarings
base = numbers(4, 4, 1, 1.0)
for norm in [0.01, 0.2, 0.9, 2.0, 5.0, 40.0]:
    a = base * norm / np.abs(base).sum(axis=0).max()
    out["expm"]["norm %g" % norm] = {"A": value(a), "expm": value(scipy.linalg.expm(a))}
# a rotation, a nilpotent one, a complex one, and a complex one past θ₁₃
out["expm"]["rotation"] = {"A": value([[0.0, -2.0], [2.0, 0.0]]), "expm": value(scipy.linalg.expm([[0.0, -2.0], [2.0, 0.0]]))}
n = np.array([[0.0, 1.0, 2.0], [0.0, 0.0, 3.0], [0.0, 0.0, 0.0]])
out["expm"]["nilpotent"] = {"A": value(n), "expm": value(scipy.linalg.expm(n))}
c = numbers(3, 3, 2, 4.0) + 1j * numbers(3, 3, 3, 4.0)
out["expm"]["complex"] = {"A": value(c), "expm": value(scipy.linalg.expm(c))}
out["expm"]["complex large"] = {"A": value(6 * c), "expm": value(scipy.linalg.expm(6 * c))}

# a square system with two right sides, least squares with four equations of two unknowns, and an inverse
A = numbers(3, 3, 4, 4.0) + 1j * numbers(3, 3, 5, 4.0) + 3 * np.eye(3)
B = numbers(3, 2, 6, 2.0) + 1j * numbers(3, 2, 7, 2.0)
out["systems"]["square"] = {"A": value(A), "B": value(B), "X": value(np.linalg.solve(A, B))}
b = B[:, 0]
out["systems"]["vector"] = {"A": value(A), "B": value(b), "X": value(np.linalg.solve(A, b))}
T = numbers(4, 2, 8, 4.0) + 1j * numbers(4, 2, 9, 4.0)
y = numbers(4, 1, 10, 2.0)[:, 0] + 0j
out["systems"]["least squares"] = {"A": value(T), "B": value(y), "X": value(np.linalg.lstsq(T, y, rcond=None)[0])}
r = numbers(3, 3, 11, 4.0) + 3 * np.eye(3)
out["systems"]["real A, complex B"] = {"A": value(r), "B": value(b), "X": value(np.linalg.solve(r, b))}
out["systems"]["inverse"] = {"A": value(A), "X": value(np.linalg.inv(A))}

json.dump(out, sys.stdout, indent=1)
print()
