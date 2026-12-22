"""The decompositions and functions of a complex matrix, for crates/math-engines/tests/complex.rs (Language.md 8.4, Of a
complex matrix).

    podman run --rm --network=none -v "$PWD:/w:ro" localhost/sci-oracle python -I /w/decompositions.py > decompositions.json

numpy and scipy (LAPACK) give the values that do not depend on a choice of phases: the Cholesky factor (real diagonal above
0), L and D of LDLᴴ without pivoting (from it), the eigenvalues of a Hermitian matrix, the singular values, |R| of QR,
the pivots of QR with column pivoting and |R| of it, rank, cond, the pseudoinverse, the eigenvalues of a general matrix
(by their real part, then by the imaginary one), its eigenvectors scaled as the document says (norm 2 equal to 1, the
element of largest modulus real and above 0), the solution of a system and κ₁ = ‖A‖₁ ‖A⁻¹‖₁ of an ill-conditioned one.
"""

import json
import sys

import numpy as np
import scipy.linalg as sl

rng = np.random.default_rng(23)


def cplx(shape):
    return np.round(rng.normal(size=shape), 3) + 1j * np.round(rng.normal(size=shape), 3)


def parts(z):
    z = np.asarray(z)
    return [np.real(z).ravel().tolist(), np.imag(z).ravel().tolist()]


A = cplx((3, 3))
M = cplx((4, 3))
b = cplx(3)
X = cplx((3, 3))
H = X @ X.conj().T + 3 * np.eye(3)  # Hermitian positive definite
H = np.round(H.real, 6) + 1j * np.round(H.imag, 6)
H = (H + H.conj().T) / 2
N = np.array([[1, 2 - 1j, 0.5j], [2 + 1j, -3, 1 - 2j], [-0.5j, 1 + 2j, 0.25]])  # Hermitian, indefinite
Y = cplx((3, 2))
S = Y @ np.array([[1, 1j, 2], [0.5, -1, 1j]])  # rank 2
S = np.round(S.real, 9) + 1j * np.round(S.imag, 9)

out = dict(A=parts(A), M=parts(M), b=parts(b), H=parts(H), N=parts(N), S=parts(S))

K = np.linalg.cholesky(H)
out["chol"] = parts(K)
d = np.real(np.diag(K)) ** 2
out["ldl_L"] = parts(K / np.sqrt(d))
out["ldl_D"] = d.tolist()
out["eigh"] = np.linalg.eigvalsh(H).tolist()
out["sigma"] = np.linalg.svd(M, compute_uv=False).tolist()
out["qr_R_abs"] = np.abs(np.linalg.qr(M, mode="reduced")[1]).ravel().tolist()
_, R2, piv = sl.qr(M, mode="economic", pivoting=True)
out["qrp_R_abs"] = np.abs(R2).ravel().tolist()
P = np.zeros((3, 3))
for row, column in enumerate(piv):  # A[:, piv] = Q R, so A = Q R P with P[row, piv[row]] = 1
    P[row, column] = 1.0
out["qrp_P"] = P.ravel().tolist()
out["rank"] = int(np.linalg.matrix_rank(S))
out["cond"] = float(np.linalg.cond(M))
out["pinv"] = parts(np.linalg.pinv(S))
w, V = np.linalg.eig(A)
order = np.lexsort((w.imag, w.real))
w, V = w[order], V[:, order]
for j in range(3):
    v = V[:, j] / np.linalg.norm(V[:, j])
    big = v[np.argmax(np.abs(v))]
    V[:, j] = v * (abs(big) / big)
out["eigvals"] = parts(w)
out["eigvecs"] = parts(V)
out["solve"] = parts(np.linalg.solve(A, b))

# an ill-conditioned complex system: the Hilbert matrix of order 8 times phases that are not a scaling
n = 8
Hil = np.array([[1.0 / (i + j + 1) for j in range(n)] for i in range(n)])
phase = np.array([[np.exp(1j * 0.25 * (i - j)) for j in range(n)] for i in range(n)])
C = Hil * phase
out["ill"] = parts(C)
out["ill_b"] = parts(C @ np.ones(n))
out["ill_kappa"] = float(np.linalg.norm(C, 1) * np.linalg.norm(np.linalg.inv(C), 1))

# the oracle checks itself
assert np.allclose(K @ K.conj().T, H, atol=1e-12)
assert np.linalg.matrix_rank(S) == 2
assert np.allclose(sl.qr(M, mode="economic", pivoting=True)[0] @ R2 @ P, M, atol=1e-12)
assert np.allclose(A @ V, V * w, atol=1e-12)
json.dump(out, sys.stdout)
