"""Composition kernels with an approximate oxidation-state assignment."""

import csv
import itertools
import math
import re
from collections import Counter
from io import StringIO
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

PERIODS = [
    "H He",
    "Li Be B C N O F Ne",
    "Na Mg Al Si P S Cl Ar",
    "K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr",
    "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe",
    "Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn",
    "Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og",
]
SYMBOLS = " ".join(PERIODS).split() + ["D", "T"]
NO = {s: i for i, s in enumerate(SYMBOLS)}
PERIOD = np.array([j + 1 for j, p in enumerate(PERIODS) for _ in p.split()] + [1, 1])
GROUP = np.array(
    [1, 18]
    + [1, 2, 13, 14, 15, 16, 17, 18] * 2
    + list(range(1, 19)) * 2
    + ([1, 2] + [3] * 15 + list(range(4, 19))) * 2
    + [1, 1]
)


def counts(formula):
    assert re.fullmatch(r"([A-Z][a-z]?\d*)+", formula)
    c = Counter()
    for e, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        c[e] += int(n or "1")
    assert min(c.values()) > 0
    g = math.gcd(*c.values())
    return tuple(sorted((e, n // g) for e, n in c.items()))


def read_table(raw):
    values = list(csv.DictReader(StringIO(raw.decode("utf8"))))
    assert len(values) == 118 and all(
        int(v["AtomicNumber"]) == i + 1 for i, v in enumerate(values)
    )

    def field(name):
        vals = np.array(
            [float(v[name]) if v[name] else np.nan for v in values], dtype="f4"
        )
        return np.where(np.isnan(vals), np.nanmedian(vals), vals)

    en = field("Electronegativity")
    props = dict(
        en=en,
        ion=field("IonizationEnergy"),
        affinity=field("ElectronAffinity"),
        radius=field("AtomicRadius") * 0.01,
        melting=field("MeltingPoint"),
        boiling=field("BoilingPoint"),
        density=field("Density"),
    )
    ox = [
        np.array(
            [int(i) for i in re.findall(r"[+-]?\d+", row["OxidationStates"])] or [0],
            dtype=int,
        )
        for row in values
    ]
    return en, ox, props


LABELS = SYMBOLS[:118]
ELEMENTS = {s: i for i, s in enumerate(LABELS)}
ION = dict(
    F=1, O=2, Cl=1, Br=1, I=1, S=2, Se=2, Te=2, N=3, P=3, As=3, H=1, B=3, C=4, Si=4
)
ANIONS = set("F Cl Br I".split())
PRIMARY = dict(
    Li=1,
    Na=1,
    K=1,
    Rb=1,
    Cs=1,
    Be=2,
    Mg=2,
    Ca=2,
    Sr=2,
    Ba=2,
    Al=3,
    B=3,
    Ge=4,
    Sn=4,
    C=4,
    Si=4,
    Ti=4,
    Th=4,
    V=5,
    Zr=4,
    Hf=4,
    Cr=3,
    Fe=3,
    Co=2,
    Ni=2,
    Mn=2,
    Zn=2,
    Cu=2,
    Mo=6,
    W=6,
    P=5,
    S=6,
    Cl=5,
    Br=5,
    Se=4,
    Te=4,
    As=5,
    Ag=1,
    Au=3,
    H=1,
    U=4,
    Pu=4,
    N=5,
    Pb=2,
    In=3,
    Ce=3,
    Nb=5,
    Ta=5,
)


def split_atoms(formula, ref):
    en, ox, _ = ref
    symbols = dict(counts(formula))
    if len(symbols) == 1:
        return []

    def z(e):
        return ELEMENTS[e]

    top = max(symbols, key=lambda e: (en[z(e)], z(e)))
    an = {top}
    halides = ANIONS & symbols.keys()
    if "O" in symbols:
        an = {"O"}
        valence = sum(
            symbols[e] * PRIMARY.get(e, 3) for e in symbols if e not in halides | an
        )
        if (
            halides
            and valence >= 2 * symbols["O"] + sum(symbols[e] for e in halides) - 0.5
        ):
            an |= halides
        elif "F" in symbols and len(symbols) > 2:
            an.add("F")
    elif halides and len(symbols) > len(halides):
        an = halides
    elif top not in ION:
        if "B" in symbols and en[z(top)] < 2.2:
            an = {"B"}
        if "Si" in symbols and en[z(top)] < 2.0:
            an = {"Si"}
    pos = sorted(symbols.keys() - an)

    def valence(e):
        if e in ION:
            return ION[e]
        return 2 if GROUP[z(e)] <= 12 else max(1, 18 - GROUP[z(e)])

    wanted = sum(symbols[e] * valence(e) for e in an)
    options = []
    for e in pos:
        q = ox[z(e)]
        values = q[q > 0].tolist()
        preferred = PRIMARY.get(
            e, 3 if 56 <= z(e) <= 70 else (values[0] if values else 2)
        )
        options.append(
            [
                (v, (v - preferred) ** 2 + 0.01 * (v / 6) ** 2)
                for v in sorted(set(values + [preferred]))
            ]
        )
    if len(pos) == 1:
        charges = [wanted / symbols[pos[0]]]
    else:
        choice = min(
            itertools.product(*options),
            key=lambda vv: 30
            * (sum(symbols[e] * v for e, (v, _) in zip(pos, vv)) - wanted) ** 2
            + sum(symbols[e] * loss for e, (_, loss) in zip(pos, vv)),
        )
        charges = [v for v, _ in choice]
        factor = wanted / sum(symbols[e] * q for e, q in zip(pos, charges))
        charges = [factor * q for q in charges]
    n = sum(symbols.values())
    return [
        (z(e), z(f), q, valence(f), symbols[e] / n * symbols[f] * valence(f) / wanted)
        for e, q in zip(pos, charges)
        for f in sorted(an)
    ]


def inputs(rows, ref):
    terms = []
    x = np.zeros((len(rows), 118))
    for i, formula in enumerate(rows):
        c = dict(counts(formula))
        for e, n in c.items():
            x[i, ELEMENTS[e]] = n / sum(c.values())
        terms.extend([(i, *q) for q in split_atoms(formula, ref)])
    return x, np.asarray(terms).T


def elemental(ref):
    en, _, props = ref
    period = PERIOD[:118]
    group = GROUP[:118]
    gp = group[:, None] == group
    d = abs(period[:, None] - period) + 1.0 / 3 * abs(group[:, None] - group)
    block = (group >= 13) * 3 + ((group >= 3) & (group <= 12)) * 2 + (group <= 2)
    r = props["radius"]
    broad = np.column_stack(
        [
            en * 1.8,
            props["ion"] * 0.28,
            props["affinity"] * 0.4,
            r,
            group * 0.1,
            period * 0.2,
            block * 0.5,
        ]
    )
    phys = np.column_stack(
        [
            broad,
            props["melting"] / 2400,
            props["boiling"] / 2500,
            np.log(1.0 + props["density"]) * 0.3,
        ]
    )
    de = cdist(phys, phys)
    s = cdist(broad, broad)
    return [
        np.ones_like(gp, dtype=float),
        np.eye(118),
        np.exp(-s),
        np.exp(-de * 0.75),
        np.exp(-0.7 * d) * (0.3 + 0.7 * gp),
        np.exp(-0.25 * d) * (0.2 + 0.8 * gp),
        np.exp(-0.3 * s**2),
        np.exp(-(de**2)),
        gp.astype(float),
    ]


def by_row(A, idx, n):
    out = np.zeros((n, len(idx)))
    np.add.at(out, idx, A)
    ret = np.zeros((n, n))
    np.add.at(ret, idx, out.T)
    return ret


def kernels(rows, ref):
    x, (idx, c, a, q, v, wt) = inputs(rows, ref)
    idx, c, a = map(lambda u: u.astype(int), (idx, c, a))
    n = len(x)
    E = elemental(ref)
    q = np.minimum(7, q)
    r = wt * (1.0 + q / v)
    charge = wt * q
    dc = abs(q[:, None] - q)
    cation = 0.45 * E[3] + 0.25 * E[5] + 0.2 * E[7] + 0.1 * E[1]
    anion = 0.45 * E[6] + 0.3 * E[5] + 0.25 * E[1]

    def pair(u, w, scale, weights):
        m = u[c[:, None], c] * w[a[:, None], a]
        if scale:
            m *= np.exp(-scale * dc**2)
        return by_row(m * weights[:, None] * weights, idx, n)

    yield "base", pair(cation, anion, 0.07, r)
    yield "chem", pair(E[6], E[6], 0.04, charge)
    yield "broad", pair(E[3], E[3], 0, r)
    yield "diff", pair(E[0], E[0], 0.1, charge)
    non = np.count_nonzero(x, axis=1) > 1
    yield "second", (x @ E[7] @ x.T) ** 2 * non[:, None] * non


def estimate(matrices, target, train, query):
    # Fit kernel amplitudes on the current training rows only.
    keys = ["base", "chem", "diff", "broad", "second"]
    gram = sum(matrices[k] / matrices[k].diagonal()[train].mean() for k in keys) / len(
        keys
    )
    K = gram[np.ix_(train, train)]
    A = gram[np.ix_(query, train)]
    y = target[train]
    weights = np.ones(len(train))
    diagonal = np.diag_indices(len(train))
    for step in range(3):
        prior = K.copy()
        prior[diagonal] += 0.01 * weights
        factor = cho_factor(prior)
        alpha = cho_solve(factor, y)
        if step < 2:
            # Leave-one-out residuals under the current diagonal noise.
            residual = alpha / np.diag(cho_solve(factor, np.eye(len(train))))
            weights = 1.0 + (residual / 0.32) ** 2
    return A @ alpha


def predict(rows, target, reference, validate):
    n = len(target)
    matrices = {name: k for name, k in kernels(rows, reference)}
    if not validate:
        return estimate(matrices, target, np.arange(n), np.arange(n, len(rows)))
    scores = []
    for seed in [915, 72, 147, 216, 902, 361, 43]:
        order = np.random.RandomState(seed).permutation(n)
        pred = np.zeros(n)
        for i in range(5):
            query = order[i::5]
            fit = np.setdiff1d(order, query)
            pred[query] = estimate(matrices, target, fit, query)
        scores.append(float(abs(pred - target).mean()))
        print("Seed", seed, "MAE", round(scores[-1], 8), flush=True)
    print("Validation MAE", round(float(np.mean(scores)), 8), flush=True)
