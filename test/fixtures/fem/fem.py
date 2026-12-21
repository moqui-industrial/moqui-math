# The expected values of tests/fem.rs, by scikit-fem 12.0.2 on the same mesh: numpy, scipy, scikit-fem.
import json, sys
import numpy as np
from skfem import *
from skfem.helpers import *

rng = np.random.default_rng(7)
out = {}

def irregular(kind, counts, amount):
    """A grid with its inner points moved: the points, the cells (from 0)."""
    axes = [np.linspace(0, 1, n + 1) for n in counts]
    m = kind.init_tensor(*axes)
    p = m.p.copy()
    inner = np.all((p > 1e-9) & (p < 1 - 1e-9), axis=0)
    p[:, inner] += rng.uniform(-amount, amount, (p.shape[0], inner.sum()))
    return kind(p, m.t)

def mesh_of(m):
    return {"X": m.p.T.tolist(), "C": (m.t.T + 1).tolist()}

def nodes(basis, x, components=1):
    """Values with the coordinates of their node: [[coordinates], [components]]"""
    d = {}
    for i in range(basis.N):
        d.setdefault(tuple(np.round(basis.doflocs[:, i], 12)), []).append(x[i])
    return [[list(k), v] for k, v in d.items()]

# 1. (1 + x) ∇u·∇v + (b·∇u) v + 2 u v = x y v, u = 1 + x² on x = 0 ∪ y = 0, flux 3 y on x = 1, Robin u v on y = 1
tri = irregular(MeshTri, (4, 3), 0.07)
out["tri"] = mesh_of(tri)
for name, e in (("p1", ElementTriP1()), ("p2", ElementTriP2())):
    B = Basis(tri, e, intorder=8)
    a = BilinearForm(lambda u, v, w: (1 + w.x[0]) * dot(grad(u), grad(v)) + (2 * grad(u)[0] - grad(u)[1]) * v + 2 * u * v).assemble(B)
    f = LinearForm(lambda v, w: w.x[0] * w.x[1] * v).assemble(B)
    right = FacetBasis(tri, e, facets=tri.facets_satisfying(lambda x: np.isclose(x[0], 1)), intorder=8)
    top = FacetBasis(tri, e, facets=tri.facets_satisfying(lambda x: np.isclose(x[1], 1)), intorder=8)
    f = f + LinearForm(lambda v, w: 3 * w.x[1] * v).assemble(right)
    a = a + BilinearForm(lambda u, v, w: u * v).assemble(top)
    D = B.get_dofs(lambda x: np.isclose(x[0], 0) | np.isclose(x[1], 0)).all()
    x = np.zeros(B.N); x[D] = 1 + B.doflocs[0, D] ** 2
    x = solve(*condense(a, f, x=x, D=D))
    ends = FacetBasis(tri, e, intorder=8)
    out["heat_" + name] = {
        "u": nodes(B, x),
        "at": [float((B.probes(np.array([[0.31], [0.62]])) @ x)[0])],
        "square": float(Functional(lambda w: w.u ** 2).assemble(B, u=B.interpolate(x))),
        "flux": float(Functional(lambda w: (1 + w.x[0]) * dot(grad(w.u), w.n)).assemble(ends, u=ends.interpolate(x))),
    }

# 2. elasticity in the plane, P2²: 2 μ ε(u):ε(v) + λ div u div v = b·v + ∫ t·v; u = 0 on x = 0, u₁ = 0.01 on x = 1
e = ElementVector(ElementTriP2())
B = Basis(tri, e, intorder=8)
eps = lambda w: sym_grad(w)
a = BilinearForm(lambda u, v, w: 2 * 3 * ddot(eps(u), eps(v)) + 5 * div(u) * div(v)).assemble(B)
f = LinearForm(lambda v, w: -2 * v[1]).assemble(B)
top = FacetBasis(tri, e, facets=tri.facets_satisfying(lambda x: np.isclose(x[1], 1)), intorder=8)
f = f + LinearForm(lambda v, w: w.x[0] * v[0] + 0.5 * v[1]).assemble(top)
left = B.get_dofs(lambda x: np.isclose(x[0], 0)).all()
right = B.get_dofs(lambda x: np.isclose(x[0], 1)).all(["u^1"])
x = np.zeros(B.N); x[right] = 0.01
x = solve(*condense(a, f, x=x, D=np.union1d(left, right)))
out["elastic"] = {"u": nodes(B, x), "energy": float(0.5 * x @ (a @ x))}

# 3. Stokes, P2² and P1: a parabola enters on the left, walls below and above, free on the right
Bv, Bp = Basis(tri, e, intorder=8), Basis(tri, ElementTriP1(), intorder=8)
A = BilinearForm(lambda u, v, w: 2 * ddot(grad(u), grad(v))).assemble(Bv)
Bm = BilinearForm(lambda u, q, w: div(u) * q).assemble(Bv, Bp)
from scipy.sparse import bmat
K = bmat([[A, -Bm.T], [-Bm, None]], "csr")
F = np.zeros(K.shape[0])
D = Bv.get_dofs(lambda x: np.isclose(x[0], 0) | np.isclose(x[1], 0) | np.isclose(x[1], 1)).all()
x = np.zeros(K.shape[0])
inlet = Bv.get_dofs(lambda x: np.isclose(x[0], 0)).all(["u^1"])
x[inlet] = 4 * Bv.doflocs[1, inlet] * (1 - Bv.doflocs[1, inlet])
x = solve(*condense(K, F, x=x, D=D))
out["stokes"] = {"u": nodes(Bv, x[: Bv.N]), "p": nodes(Bp, x[Bv.N :])}

# 4. in space: k ∇u·∇v = z v, u = x y on z = 0, P1 and P2; elasticity P1³
tet = irregular(MeshTet, (2, 2, 3), 0.08)
out["tet"] = mesh_of(tet)
for name, el in (("p1", ElementTetP1()), ("p2", ElementTetP2())):
    B = Basis(tet, el, intorder=6)
    a = BilinearForm(lambda u, v, w: (1 + w.x[1]) * dot(grad(u), grad(v))).assemble(B)
    f = LinearForm(lambda v, w: w.x[2] * v).assemble(B)
    side = FacetBasis(tet, el, facets=tet.facets_satisfying(lambda x: np.isclose(x[2], 1)), intorder=6)
    f = f + LinearForm(lambda v, w: w.x[0] * v).assemble(side)
    D = B.get_dofs(lambda x: np.isclose(x[2], 0)).all()
    x = np.zeros(B.N); x[D] = B.doflocs[0, D] * B.doflocs[1, D]
    x = solve(*condense(a, f, x=x, D=D))
    out["space_" + name] = {"u": nodes(B, x)}
e3 = ElementVector(ElementTetP1())
B = Basis(tet, e3, intorder=6)
a = BilinearForm(lambda u, v, w: 2 * 3 * ddot(eps(u), eps(v)) + 5 * div(u) * div(v)).assemble(B)
f = LinearForm(lambda v, w: -v[2]).assemble(B)
x = solve(*condense(a, f, D=B.get_dofs(lambda x: np.isclose(x[0], 0)).all()))
out["beam"] = {"u": nodes(B, x)}

# 5. on a line: u'' with a source, P2, value on the left, flux on the right
line = MeshLine(np.array([0, 0.1, 0.35, 0.6, 1.0, 1.3]))
B = Basis(line, ElementLineP2(), intorder=8)
a = BilinearForm(lambda u, v, w: (1 + w.x[0]) * dot(grad(u), grad(v))).assemble(B)
f = LinearForm(lambda v, w: w.x[0] ** 2 * v).assemble(B)
end = FacetBasis(line, ElementLineP2(), facets=line.facets_satisfying(lambda x: np.isclose(x[0], 1.3)))
f = f + LinearForm(lambda v, w: 0.5 * v).assemble(end)
x = np.zeros(B.N); D = B.get_dofs(lambda x: np.isclose(x[0], 0)).all(); x[D] = 2
x = solve(*condense(a, f, x=x, D=D))
out["line"] = mesh_of(line) | {"u": nodes(B, x)}
# 6. fields that change with the time, on the mesh of 1: M u' + K u = b from u = x y, and the wave M w'' + C w' + K w = 0 from
# w = sin(pi x) sin(pi y), w' = x (1 - x) y (1 - y). The values at the end are those of the exponential of the matrix
from scipy.linalg import expm
def at_the_end(A, b, y, T):
    n = len(y)
    E = np.zeros((n + 1, n + 1)); E[:n, :n] = A; E[:n, n] = b
    return (expm(T * E) @ np.append(y, 1))[:n]
B = Basis(tri, ElementTriP2(), intorder=8)
M = BilinearForm(lambda u, v, w: (1 + w.x[0]) * u * v).assemble(B).toarray()
K = BilinearForm(lambda u, v, w: dot(grad(u), grad(v)) + 3 * grad(u)[0] * v).assemble(B).toarray()
b = LinearForm(lambda v, w: 5 * w.x[1] * v).assemble(B)
D = B.get_dofs(lambda x: np.isclose(x[0], 0)).all()
I = np.setdiff1d(np.arange(B.N), D)
x = B.doflocs[0] * B.doflocs[1]
x[D] = 0
Mi = np.linalg.inv(M[np.ix_(I, I)])
x[I] = at_the_end(-Mi @ K[np.ix_(I, I)], Mi @ b[I], x[I], 0.2)
out["time"] = {"u": nodes(B, x)}
D = B.get_dofs().all()
I = np.setdiff1d(np.arange(B.N), D)
n = len(I)
M = BilinearForm(lambda u, v, w: u * v).assemble(B).toarray()[np.ix_(I, I)]
K = BilinearForm(lambda u, v, w: 2 * dot(grad(u), grad(v))).assemble(B).toarray()[np.ix_(I, I)]
Mi = np.linalg.inv(M)
X, Y = B.doflocs[:, I]
A = np.block([[np.zeros((n, n)), np.eye(n)], [-Mi @ K, -0.5 * np.eye(n)]])
w = np.zeros(B.N)
w[I] = at_the_end(A, np.zeros(2 * n), np.concatenate([np.sin(np.pi * X) * np.sin(np.pi * Y), X * (1 - X) * Y * (1 - Y)]), 1.0)[:n]
out["wave"] = {"u": nodes(B, w)}

json.dump(out, sys.stdout)
