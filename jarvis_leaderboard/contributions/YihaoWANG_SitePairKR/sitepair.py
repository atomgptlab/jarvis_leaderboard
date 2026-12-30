"""SitePair-KR: permutation-invariant formula model for 2D magnetism."""
from collections import Counter
import re

import numpy as np

D_ROWS = ['Sc Ti V Cr Mn Fe Co Ni Cu Zn', 'Y Zr Nb Mo Tc Ru Rh Pd Ag Cd',
          'La Hf Ta W Re Os Ir Pt Au Hg']
P_ROWS = ['B C N', 'Al Si P', 'Ga Ge As', 'In Sn Sb', 'Tl Pb Bi']
D_SITE = {s: (i + 4, j + 3) for i, row in enumerate(D_ROWS)
          for j, s in enumerate(row.split())}
P_SITE = {s: (i + 2, j + 13) for i, row in enumerate(P_ROWS)
          for j, s in enumerate(row.split())}


def signature(formula):
    """Represent substitution sites relative to the common Cr/Te backbone."""
    counts = Counter()
    for symbol, number in re.findall(r'([A-Z][a-z]?)([0-9]*)', formula):
        counts[symbol] += int(number or 1)
    counts.subtract({'Cr': 1, 'Te': 6})
    if min(counts.values()) < 0 or sum(counts.values()) != 3:
        raise ValueError('Unexpected stoichiometry')
    metal, = [D_SITE[k] for k in counts.elements() if k in D_SITE]
    a, b = sorted(P_SITE[k] for k in counts.elements() if k in P_SITE)
    return metal + a + b


def kernel(x):
    """Symmetric similarity with a soft periodic group prior."""
    period, group, p, h, q, j = np.asarray(x).T

    def d(a, b=None):
        return np.abs(a[:, None] - (a if b is None else b))

    def match(a):
        return np.equal.outer(a, a).astype(float)

    # Compare both assignments of the two interchangeable p-block sites.
    direct = 4 * (d(h) + d(j)) + d(p) + d(q)
    cross = 4 * (d(h, j) + d(j, h)) + d(p, q) + d(q, p)
    pair = np.minimum(direct, cross)
    metal = match(period) * match(group)
    similar = np.exp(-0.4 * d(period) - 1.1 * d(group))
    transition = metal + 0.25 * match(group) + 0.04 * similar
    valence = 1.0 + match(h + j) + np.exp(-1.4 * d(h + j))
    within = 1.0 + 0.05 * np.exp(-0.055 * pair)
    return transition * valence * within + 0.2 * np.exp(-0.2 * pair)


def predict(train, y, query):
    """Four iteratively reweighted solves, downweighting large residuals."""
    n = len(train)
    k = kernel(list(train) + list(query))
    center = np.median(y)
    ridge = 0.04
    diag = np.full(n, ridge)
    for _ in range(4):
        alpha = np.linalg.solve(k[:n, :n] + np.diag(diag), y - center)
        residual = alpha * diag
        diag = ridge * np.maximum(1., abs(residual) / 0.10)
    return k[n:, :n] @ alpha + center
