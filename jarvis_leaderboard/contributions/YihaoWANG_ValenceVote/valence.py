"""Single-threaded ensembles on structure descriptors."""

import numpy as np


def enrich(features, table):
    """Valence summaries, packing, and cell-metric descriptors."""
    z = np.zeros((120, len(next(iter(table.values())))))
    for row in table.values():
        z[int(row[10])] = row
    fraction = features[:, -120:].astype(float)
    val = z[:, 6:10].sum(axis=1)
    # Total valence-electron counts in the cell and reduced formula.
    mean = fraction @ val
    n = features[:, 1].astype(float)
    f = features[:, 0].astype(float)
    extra = [
        mean,
        np.rint(mean * f) % 2,
        np.rint(mean * n) % 2,
        np.rint(mean * f) % 8,
        np.rint(mean * n) % 8,
        np.rint(mean * f) % 18,
        mean / features[:, 9],
    ]
    for occupied in (z[:, 8], z[:, 9]):
        present = occupied > 0
        extra.extend(
            [
                fraction @ present,
                fraction @ occupied,
                np.rint(n * (fraction @ occupied)) % 2,
            ]
        )
    length = features[:, 17:20].astype(float)
    reciprocal = features[:, 20:23].astype(float)
    angles = features[:, 23:26]
    extra.extend(
        [
            length[:, 1] / length[:, 0],
            length[:, 2] / length[:, 1],
            length.max(1) - length.min(1),
            1.0 / reciprocal[:, 0],
            1.0 / reciprocal[:, 1],
            1.0 / reciprocal[:, 2],
            np.sum(np.abs(np.diff(length, axis=1)) < 0.001, axis=1),
            np.sum(angles < 1e-4, axis=1),
            np.sum(np.abs(angles - 0.5) < 1e-4, axis=1),
        ]
    )
    return np.column_stack([features, *extra]).astype(np.float32)
