"""Directional-derivative and invariance checks on a small periodic cell."""

import numpy as np
from moments import descriptors
from run import METAL, COVALENT


def check(shape):
    rng = np.random.default_rng(613)
    cell = np.array([[5.68, 0.09, 0.0], [0.0, 5.76, 0.11], [0.04, 0.0, 5.74]])
    grid = np.array([[i, j, k] for i in (0.19, 0.69) for j in (0.20, 0.70) for k in (0.23, 0.73)])
    pos = grid @ cell + rng.normal(0, 0.094, size=grid.shape)
    displ = rng.normal(size=pos.shape)
    strain = rng.normal(0, 0.2, size=(3, 3))
    rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    base = descriptors(pos, cell, *shape)

    def val(x, c):
        return descriptors(x, c, *shape)["Xsum"]

    def relative(a, b):
        return np.linalg.norm(a - b) / np.linalg.norm(b)

    h = 1.0e-6
    analytic = np.einsum("ij,ijk->k", displ, base["dEdr"])
    numeric = (val(pos + h * displ, cell) - val(pos - h * displ, cell)) / (2 * h)
    err = relative(numeric, analytic)
    analytic = np.einsum("ij,ijk->k", strain, base["virial"])
    numeric = (
        val(pos + h * pos @ strain, cell + h * cell @ strain)
        - val(pos - h * pos @ strain, cell - h * cell @ strain)
    ) / (2 * h)
    vir = relative(numeric, analytic)
    print("feature count", len(analytic), "position error", err, "strain error", vir)
    assert max(err, vir) < 2.0e-7
    changed = pos.copy()
    changed[0] += cell[1]
    for result in (val(pos[::-1], cell), val(pos @ rotation, cell @ rotation), val(changed, cell)):
        assert relative(result, base["Xsum"]) < 1.0e-12
    assert np.max(np.abs(base["dEdr"].sum(axis=0))) < 1.0e-10


if __name__ == "__main__":
    for config in (METAL, COVALENT):
        check(config)
