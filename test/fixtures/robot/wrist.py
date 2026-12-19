"""The place of the hand of wrist_forward.math by the product of six Denavit and Hartenberg matrices (standard
convention), numpy alone: none of the sines the model writes out are used here.

    python3 -I wrist.py wrist.json

The wrist turns Rz(q3) Ry(−q4) Rz(q5), hence the alphas 90 and −90."""
import json
import sys

import numpy as np

A1, A2, A3, D1, D3, D4, D6 = 100.0, 400.0, 50.0, 250.0, 30.0, 350.0, 100.0
#        offset of the angle, d, a, alpha (degrees)
AXES = [(0, D1, A1, 90), (90, 0, A2, 0), (0, D3, A3, 90), (0, D4, 0, 90), (0, 0, 0, -90), (0, D6, 0, 0)]


def dh(theta, d, a, alpha):
    t, al = np.radians([theta, alpha])
    ct, st, ca, sa = np.cos(t), np.sin(t), np.cos(al), np.sin(al)
    return np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st], [0, sa, ca, d], [0, 0, 0, 1.0]])


def place(q):
    t = np.eye(4)
    for angle, (offset, d, a, alpha) in zip(q, AXES):
        t = t @ dh(angle + offset, d, a, alpha)
    return np.concatenate([t[:3, 3], t[:3, 0], t[:3, 1], t[:3, 2]])


if __name__ == "__main__":
    cases = [[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 90, 0], [37, 20, -30, 40, 55, -61], [0, 0, 0, 25, 0, 35]]
    out = {"pose": "x y z nx ny nz ox oy oz hx hy hz".split(),
           "cases": [{"q": q, "place": [float(v) + 0.0 for v in place(q)]} for q in cases]}
    json.dump(out, open(sys.argv[1], "w"), indent=1)
