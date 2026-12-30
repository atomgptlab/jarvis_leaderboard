"""CPU kernels for differentiable periodic moment invariants."""

import numpy as np
from numba import njit


def radial_basis(r, rcut, nmax, rmin=0.5):
    """Chebyshev polynomials on a scaled radius times a smooth cutoff.

    Returns w (n_pairs, nmax) and dw/dr (n_pairs, nmax).
    """
    fc = 0.5 * (1.0 + np.cos(np.pi * r / rcut))  # cutoff fn
    dfc = -0.5 * np.pi / rcut * np.sin(np.pi * r / rcut)
    fc2 = fc * fc  # ^2 -> smooth value+slope at rcut
    dfc2 = 2.0 * fc * dfc

    xi = 2.0 * (r - rmin) / (rcut - rmin) - 1.0
    dxi = 2.0 / (rcut - rmin)

    T = np.empty((len(r), nmax))
    dT = np.empty((len(r), nmax))
    T[:, 0] = 1.0
    dT[:, 0] = 0.0
    if nmax > 1:
        T[:, 1] = xi
        dT[:, 1] = 1.0
    for n in range(2, nmax):
        T[:, n] = 2.0 * xi * T[:, n - 1] - T[:, n - 2]
        dT[:, n] = 2.0 * T[:, n - 1] + 2.0 * xi * dT[:, n - 1] - dT[:, n - 2]

    w = T * fc2[:, None]
    dw = dT * dxi * fc2[:, None] + T * dfc2[:, None]
    return w, dw


# ----------------------------------------------------------------------------- neighbour list
def neighbour_list(pos, cell, rcut):
    """Full periodic neighbour list. Returns (i_idx, j_idx, dvec) with dvec = r_j + shift - r_i."""
    pos = np.asarray(pos, float)
    cell = np.asarray(cell, float)
    n = len(pos)
    # how many repeats along each lattice vector are needed
    vol = abs(np.linalg.det(cell))
    heights = np.array(
        [vol / np.linalg.norm(np.cross(cell[(k + 1) % 3], cell[(k + 2) % 3])) for k in range(3)]
    )
    reps = np.ceil(rcut / heights).astype(int)
    shifts = np.array(
        [
            [a, b, c]
            for a in range(-reps[0], reps[0] + 1)
            for b in range(-reps[1], reps[1] + 1)
            for c in range(-reps[2], reps[2] + 1)
        ],
        float,
    )
    cart_shifts = shifts @ cell  # (n_shift, 3)

    I, J, D = [], [], []
    for s_i, s in enumerate(cart_shifts):
        d = pos[None, :, :] + s[None, None, :] - pos[:, None, :]  # (i, j, 3)
        r2 = np.einsum("ijk,ijk->ij", d, d)
        if np.allclose(s, 0.0):
            np.fill_diagonal(r2, 1e30)
        m = r2 < rcut * rcut
        if not m.any():
            continue
        ii, jj = np.nonzero(m)
        I.append(ii)
        J.append(jj)
        D.append(d[ii, jj])
    if not I:
        return (np.zeros(0, int), np.zeros(0, int), np.zeros((0, 3)))
    return np.concatenate(I), np.concatenate(J), np.concatenate(D)


@njit
def invariants(starts, u, r, w, dw, l, b, k):
    """Sum site invariants and differentiate with respect to directed bond vectors.

    A, B, C are scalar, vector and rank-two radial moments. After the two-body
    terms we contract pairs up to angular rank l, then form four-body terms
    B.C.B, tr(C.C.C), A*A*A and A times a pair contraction. b and k truncate
    the radial indices used for each family of four-body terms.
    """
    m = w.shape[1]
    q = m * (m + 1) // 2
    nv = b * b * (b + 1) // 2
    nw = b * (b + 1) * (b + 2) // 6
    nr = k * (k + 1) * (k + 2) // 6
    nq = k * k * (k + 1) // 2
    nf = m + q * (l + 1) + nv + nw + nr + nq * min(3, l)
    total = np.zeros(nf)
    G = np.zeros((len(r), 3, nf))
    for t in range(len(starts) - 1):
        lo, hi = starts[t], starts[t + 1]
        A = np.zeros(m)
        B = np.zeros((b, 3))
        C = np.zeros((b, 3, 3))
        # a,b,c are radial channels
        for j in range(lo, hi):
            for a in range(m):
                A[a] += w[j, a]
            for a in range(b):
                for p in range(3):
                    B[a, p] += w[j, a] * u[j, p]
                    for d in range(3):
                        C[a, p, d] += w[j, a] * u[j, p] * u[j, d]
        CB = np.zeros((b, b, 3))
        for a in range(b):
            for c in range(b):
                for p in range(3):
                    for d in range(3):
                        CB[a, c, p] += C[a, p, d] * B[c, d]
        # Auxiliary S(h,j,a)=sum_s w_sa (u_j.u_s)^(h-1) u_s.
        S = np.zeros((hi - lo, l + 1, m, 3))
        P = np.zeros((l + 1, k, k))
        for j in range(lo, hi):
            for s in range(lo, hi):
                dp = u[j, 0] * u[s, 0] + u[j, 1] * u[s, 1] + u[j, 2] * u[s, 2]
                mul = 1.0
                for h in range(1, l + 1):
                    for a in range(m):
                        val = mul * w[s, a]
                        for p in range(3):
                            S[j - lo, h, a, p] += val * u[s, p]
                    mul *= dp
            for h in range(1, min(3, l) + 1):
                for a in range(k):
                    val = 0.0
                    for p in range(3):
                        val += S[j - lo, h, a, p] * u[j, p]
                    for c in range(a, k):
                        P[h, a, c] += val * w[j, c]
        for a in range(m):
            total[a] += A[a]
        off = m + q * (l + 1)
        for a in range(b):
            for c in range(a, b):
                for d in range(b):
                    for p in range(3):
                        total[off] += B[a, p] * CB[d, c, p]
                    off += 1
        for a in range(b):
            for d in range(a, b):
                for c in range(d, b):
                    for p in range(3):
                        for f in range(3):
                            for g in range(3):
                                total[off] += C[a, p, f] * C[d, f, g] * C[c, g, p]
                    off += 1
        for a in range(k):
            for c in range(a, k):
                for d in range(c, k):
                    total[off] += A[a] * A[c] * A[d]
                    off += 1
        for h in range(1, min(3, l) + 1):
            for a in range(k):
                for c in range(k):
                    for d in range(c, k):
                        total[off] += A[a] * P[h, c, d]
                        off += 1
        U = np.empty((l + 1, m))
        UB = np.empty(b)
        UC = np.empty((b, 3))
        UU = np.empty((b, b))
        UU3 = np.empty((b, b, 3))
        for j in range(lo, hi):
            inv = 1.0 / r[j]
            for a in range(m):
                for p in range(3):
                    G[j, p, a] = dw[j, a] * u[j, p]
                U[0, a] = A[a]
            off = m
            for h in range(l + 1):
                if h:
                    for a in range(m):
                        val = 0.0
                        for p in range(3):
                            val += S[j - lo, h, a, p] * u[j, p]
                        U[h, a] = val
                for a in range(m):
                    for c in range(a, m):
                        total[off] += w[j, a] * U[h, c]
                        wr = h * inv
                        rad = (dw[j, a] - wr * w[j, a]) * U[h, c] + (dw[j, c] - wr * w[j, c]) * U[h, a]
                        for p in range(3):
                            G[j, p, off] = u[j, p] * rad + wr * (
                                w[j, a] * S[j - lo, h, c, p] + w[j, c] * S[j - lo, h, a, p]
                            )
                        off += 1
            for a in range(b):
                UB[a] = 0.0
                for p in range(3):
                    UB[a] += u[j, p] * B[a, p]
                    UC[a, p] = 0.0
                    for d in range(3):
                        UC[a, p] += C[a, p, d] * u[j, d]
            for a in range(b):
                for c in range(b):
                    UU[a, c] = 0.0
                    for p in range(3):
                        UU[a, c] += u[j, p] * CB[a, c, p]
                        UU3[a, c, p] = 0.0
                        for d in range(3):
                            UU3[a, c, p] += C[a, p, d] * UC[c, d] + C[c, p, d] * UC[a, d]
            for a in range(b):
                for c in range(a, b):
                    for d in range(b):
                        rad = (
                            (dw[j, a] - inv * w[j, a]) * UU[d, c]
                            + (dw[j, c] - inv * w[j, c]) * UU[d, a]
                            + (dw[j, d] - 2 * inv * w[j, d]) * UB[a] * UB[c]
                        )
                        for p in range(3):
                            G[j, p, off] = u[j, p] * rad + inv * (
                                w[j, a] * CB[d, c, p]
                                + w[j, c] * CB[d, a, p]
                                + w[j, d] * (UB[a] * B[c, p] + UB[c] * B[a, p])
                            )
                        off += 1
            for a in range(b):
                for c in range(b):
                    UU[a, c] = 0.0
                    for p in range(3):
                        UU[a, c] += UC[a, p] * UC[c, p]
            for a in range(b):
                for d in range(a, b):
                    for c in range(d, b):
                        rad = (
                            (dw[j, a] - 2 * inv * w[j, a]) * UU[d, c]
                            + (dw[j, c] - 2 * inv * w[j, c]) * UU[d, a]
                            + (dw[j, d] - 2 * inv * w[j, d]) * UU[a, c]
                        )
                        for p in range(3):
                            G[j, p, off] = u[j, p] * rad + inv * (
                                w[j, a] * UU3[d, c, p] + w[j, c] * UU3[d, a, p] + w[j, d] * UU3[a, c, p]
                            )
                        off += 1
            for a in range(k):
                for c in range(a, k):
                    for d in range(c, k):
                        rad = dw[j, a] * A[c] * A[d] + dw[j, c] * A[a] * A[d] + dw[j, d] * A[a] * A[c]
                        for p in range(3):
                            G[j, p, off] = u[j, p] * rad
                        off += 1
            for h in range(1, min(3, l) + 1):
                wr = h * inv
                for a in range(k):
                    for c in range(k):
                        for d in range(c, k):
                            rad = dw[j, a] * P[h, c, d] + A[a] * (
                                (dw[j, c] - wr * w[j, c]) * U[h, d] + (dw[j, d] - wr * w[j, d]) * U[h, c]
                            )
                            for p in range(3):
                                G[j, p, off] = u[j, p] * rad + A[a] * wr * (
                                    w[j, c] * S[j - lo, h, d, p] + w[j, d] * S[j - lo, h, c, p]
                                )
                            off += 1
    return total, G


def descriptors(pos, cell, rcut, nmax, numax, four_body, extra, rmin):
    from scipy.sparse import coo_matrix

    n = len(pos)
    frac = pos @ np.linalg.inv(cell)
    pos = (frac - np.floor(frac)) @ cell
    i, j, d = neighbour_list(pos, cell, rcut)
    order = np.argsort(i, kind="stable")
    i, j, d = i[order], j[order], d[order]
    r = np.linalg.norm(d, axis=1)
    if (r <= 0).any():
        raise ValueError("Coincident atoms")
    w, dw = radial_basis(r, rcut, nmax, rmin)
    starts = np.r_[0, np.bincount(i, minlength=n).cumsum()]
    total, g = invariants(starts, d / r[:, None], r, w, dw, numax, four_body, extra)
    indices = np.arange(len(r))
    pick = coo_matrix(
        (np.r_[np.ones(len(r)), -np.ones(len(r))], (np.r_[j, i], np.r_[indices, indices])), shape=(n, len(r))
    ).tocsr()
    gf = g.reshape(len(r), 3 * len(total))
    return dict(Xsum=total, dEdr=(pick @ gf).reshape(n, 3, -1), virial=(d.T @ gf).reshape(3, 3, -1), natoms=n)
