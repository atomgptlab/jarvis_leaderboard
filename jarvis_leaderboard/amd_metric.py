"""Dependency-free AMD (average minimum distance, Widdowson & Kurlin).

AMD_k = mean over the atoms of the cell of the sorted distances to the k
nearest neighbours in the periodic set (the atom itself excluded).
"""

import numpy as np


def amd_np(lattice, frac_coords, k=100):
    lat = np.asarray(lattice, float)
    frac = np.asarray(frac_coords, float) % 1.0
    cart = frac @ lat
    n = len(cart)
    vol = abs(np.linalg.det(lat))
    # interplanar spacings, to know how many images cover a radius r
    recip = np.linalg.inv(lat).T
    spacing = 1.0 / np.linalg.norm(recip, axis=1)
    r = 1.5 * (3.0 * (k + 1) * vol / (4.0 * np.pi * n)) ** (1.0 / 3.0)
    while True:
        m = np.ceil(r / spacing).astype(int)
        rng = [np.arange(-mi, mi + 1) for mi in m]
        shifts = np.array(np.meshgrid(*rng, indexing="ij")).reshape(3, -1).T
        pts = (cart[None, :, :] + (shifts @ lat)[:, None, :]).reshape(-1, 3)
        d = np.linalg.norm(cart[:, None, :] - pts[None, :, :], axis=2)
        d.sort(axis=1)
        d = d[:, 1 : k + 1]  # drop the zero self-distance
        if d.shape[1] == k and d[:, -1].max() <= r:
            return d.mean(axis=0)
        r *= 1.5


def ccrmsd_pair(lat_a, x_a, lat_b, x_b, k=100):
    """Per-structure distance: max |AMD_k(a) - AMD_k(b)| (L-infinity)."""
    return float(np.abs(amd_np(lat_a, x_a, k) - amd_np(lat_b, x_b, k)).max())
