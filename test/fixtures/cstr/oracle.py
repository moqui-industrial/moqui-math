"""The reactors of test/fixtures/cstr without moqui-math: numpy and scipy on the numbers of problem M8.3.

    python3 -I oracle.py cstr.json

The steady states are found by a bracketing search on the balance written here again, the identification by lstsq on the
records that this script makes with the exact discretization (expm)."""
import json
import sys

import numpy as np
from scipy.linalg import expm, logm
from scipy.optimize import brentq

H = {"cstr100": (4.5564, 1.4582), "cstr5000": (5.1432, 0.87136)}
a, b, g = -7.9909, -0.013674, 2922.9
RATE, C_S, T_S = 4.0, 0.066, 101.1 + 459.67     # 1/h from 15 minutes; lbmol/ft³; °R
K_S = -a - RATE
C_F = C_S * -a / RATE
HEAT = g / K_S                                   # °F ft³/lbmol
E = -b * T_S**2 / (K_S * C_S)                    # E/R, °R


def pair(values):
    v = sorted(np.asarray(values, complex), key=lambda z: (z.real, z.imag))
    return {"real": [z.real for z in v], "imaginary": [z.imag for z in v]}


def state(q, u, th):
    k = K_S * np.exp(E * (1 / T_S - 1 / (T_S + th)))
    c = RATE * C_F / (RATE + k)
    slope = k * E / (T_S + th) ** 2 * c
    balance = HEAT * (k * c - K_S * C_S) - (RATE + q) * th + q * u
    return balance, np.array([[-(RATE + k), -slope], [HEAT * k, HEAT * slope - RATE - q]]), c


def steady(q, u):
    grid = np.linspace(-60, 120, 18001) + 1e-4
    f = [state(q, u, x)[0] for x in grid]
    found = [brentq(lambda x: state(q, u, x)[0], p, r, xtol=1e-13) for p, r, s, t in zip(grid, grid[1:], f, f[1:]) if s * t < 0]
    return [{"theta": x, "c": state(q, u, x)[2], "poles": pair(np.linalg.eigvals(state(q, u, x)[1]))} for x in found]


def identification():
    d, q = H["cstr100"]
    M = np.zeros((3, 3))
    M[:2, :2], M[1, 2] = [[a, b], [g, d]], q
    step = 0.1
    Phi = expm(M * step)
    rng = np.random.default_rng(83)
    u = rng.choice([-5.0, 5.0], 30)
    x = [np.zeros(2)]
    for v in u:
        x.append(Phi[:2, :2] @ x[-1] + Phi[:2, 2] * v)
    x = np.array(x).T
    x[0] = np.round(x[0] + rng.normal(0, 2e-6, 31), 7)     # an instrument: noise, and a last digit
    x[1] = np.round(x[1] + rng.normal(0, 2e-3, 31), 4)
    Z = np.vstack([x[:, :-1], u])
    W = np.linalg.lstsq(Z.T, x[:, 1:].T, rcond=None)[0].T
    return {"step": step, "x": x.tolist(), "u": u.tolist(), "W": W.tolist(),
            "poles": pair(np.linalg.eigvals(logm(W[:, :2])) / step), "exact": Phi[:2].tolist()}


if __name__ == "__main__":
    out = {"steady": {n: {str(u): steady(q, u) for u in (-10, 0, 10, 20)} for n, (_, q) in H.items()},
           "identification": identification()}
    json.dump(out, open(sys.argv[1], "w"), indent=1)
