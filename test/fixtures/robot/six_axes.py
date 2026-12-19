"""The oracle of six_axes.math: an arm of six joints with a spherical wrist, with numpy alone.

    python3 -I six_axes.py > six_axes.json

The poses are products of the four elementary motions of Denavit and Hartenberg, where the model uses the exponential of
each joint's screw. All the joint values that reach a pose come from the closed solution of this geometry: the centre of
the wrist gives the first three joints, its rotation the others. Each is put back in the poses before it is written.
"""

import json
import sys

import numpy as np

# d, a, α of each joint
LINKS = [(0.4, 0.18, -np.pi / 2), (0, 0.6, 0), (0, 0.12, -np.pi / 2), (0.62, 0, np.pi / 2), (0, 0, -np.pi / 2), (0.115, 0, 0)]
LOWER = np.array([-2.9, -2.6, -2.0, -3.1, -2.1, -3.1])
UPPER = -LOWER + [0, -1.2, 0.5, 0, 0, 0]


def motion(axis, angle=0.0, along=0.0):
    m = np.eye(4)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    m[i, i] = m[j, j] = np.cos(angle)
    m[j, i], m[i, j] = np.sin(angle), -np.sin(angle)
    m[axis, 3] = along
    return m


def frames(q):
    out = [np.eye(4)]
    for t, (d, a, alpha) in zip(q, LINKS):
        out.append(out[-1] @ motion(2, t, d) @ motion(0, alpha, a))
    return out


def pose(q):
    return frames(q)[-1]


def screws():
    """The matrix of the twist of each joint with all the joints at 0: its axis and the moment of a point of it."""
    out = []
    for f in frames(np.zeros(6))[:-1]:
        axis, point = f[:3, 2], f[:3, 3]
        s = np.zeros((4, 4))
        s[:3, :3] = [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
        s[:3, 3] = -s[:3, :3] @ point
        out.append(s)
    return np.array(out)


def jacobian(q):
    """By columns, the velocity of the hand for each joint: ω × r over ω."""
    f = frames(q)
    return np.array([np.r_[np.cross(g[:3, 2], f[-1][:3, 3] - g[:3, 3]), g[:3, 2]] for g in f[:-1]]).T


def wrap(q):
    return (np.asarray(q) + np.pi) % (2 * np.pi) - np.pi


def solutions(target):
    """Every joint vector in (−π, π] that reaches `target`, away from the singular ones."""
    (d1, a1, _), (_, a2, _), (_, a3, _), (d4, *_), _, (d6, *_) = LINKS
    centre = target[:3, 3] - d6 * target[:3, 2]
    length, bend = np.hypot(a3, d4), np.arctan2(d4, a3)
    out = []
    for side in (0, np.pi):
        q1 = np.arctan2(centre[1], centre[0]) + side
        x, y, _, _ = np.linalg.inv(motion(2, q1, d1) @ motion(0, -np.pi / 2, a1)) @ np.r_[centre, 1]
        c = (x * x + y * y - a2 * a2 - length * length) / (2 * a2 * length)
        if abs(c) > 1:
            continue
        for e in (np.arccos(c), -np.arccos(c)):
            q2, q3 = np.arctan2(y, x) - np.arctan2(length * np.sin(e), a2 + length * np.cos(e)), e - bend
            w = frames([q1, q2, q3, 0, 0, 0])[3][:3, :3].T @ target[:3, :3]
            for sign in (1, -1):
                s = sign * np.hypot(w[0, 2], w[1, 2])
                q = [q1, q2, q3, np.arctan2(-w[1, 2] * sign, -w[0, 2] * sign), np.arctan2(s, w[2, 2]),
                     np.arctan2(-w[2, 1] * sign, w[2, 0] * sign)]
                assert np.abs(pose(q) - target).max() < 1e-12, (q, np.abs(pose(q) - target).max())
                out.append(wrap(q))
    return np.array(out)


def plain(value):
    return [plain(v) for v in value] if np.ndim(value) else float(f"{value:.15g}")


rng = np.random.default_rng(20261219)
configurations = np.round(rng.uniform(0.6 * LOWER, 0.6 * UPPER, (12, 6)), 4)
configurations = configurations[np.abs(np.sin(configurations[:, 4])) > 0.2][:5]
cases = []
for q in configurations:
    all_of_them = solutions(pose(q))
    inside = ((all_of_them >= LOWER) & (all_of_them <= UPPER)).all(axis=1)
    cases.append({"q": q, "pose": pose(q), "solutions": all_of_them, "inside": inside.astype(float), "jacobian": jacobian(q)})
bend = np.arctan2(0.62, 0.12)
singular = {
    "wrist": [0.3, -0.7, 0.4, 0.5, 0.0, -0.2],      # axes 4 and 6 on one line
    "elbow": [0.3, -0.7, -bend, 0.5, 0.8, -0.2],    # the arm stretched out
}
q2 = -1.1
# the centre of the wrist on the first axis: a1 + a2 cos q2 + L cos(q2 + e) = 0
e = np.arccos((-0.18 - 0.6 * np.cos(q2)) / np.hypot(0.12, 0.62)) - q2
singular["shoulder"] = [0.3, q2, e - bend, 0.5, 0.8, -0.2]
far = pose(configurations[0])
far[:3, 3] *= 3 / np.linalg.norm(far[:3, 3])
out = {
    "numpy": np.__version__, "screws": screws(), "home": pose(np.zeros(6)), "lower": LOWER, "upper": UPPER,
    "reach": np.hypot(0.12, 0.62) + 0.6 + 0.18 + 0.115 + 0.4,
}
out = {k: v if isinstance(v, str) else plain(v) for k, v in out.items()}
out["cases"] = [{k: plain(v) for k, v in c.items()} for c in cases]
out["singular"] = {k: {"q": plain(q), "pose": plain(pose(q)), "rank": int(np.linalg.matrix_rank(jacobian(q), tol=1e-9))} for k, q in singular.items()}
out["outOfReach"] = plain(far)
json.dump(out, sys.stdout, separators=(",", ":"))
print()
