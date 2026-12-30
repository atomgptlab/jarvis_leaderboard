"""Symmetry-aware composition and cell features for cubic halide perovskites."""

from collections import Counter

import numpy as np
from coreg import delta, expdist

B = ["Ca", "Sr", "Ba", "Ge", "Sn", "Pb"]
H = ["Cl", "Br", "I"]


def cell(atoms):
    coord = np.array(atoms["coords"])
    assert not atoms["cartesian"]
    lat = np.array(atoms["lattice_mat"])
    species = np.array(atoms["elements"])
    cnt = Counter(atoms["elements"])
    a = [cnt[s] for s in ["K", "Rb", "Cs"]] + [
        int(cnt["H"] == 48) * 8,
        int(cnt["H"] == 40) * 8,
    ]
    assert sum(a) == 8
    x = np.array([cnt[s] for s in B]) / 8
    b = H.index(next(s for s in H if cnt[s]))
    hal = np.flatnonzero(np.isin(species, H))
    central = np.flatnonzero(np.isin(species, B))
    assert len(hal) == 24 and len(central) == 8
    vol = abs(np.linalg.det(lat)) / 8.0
    scale = vol ** (1 / 3)
    ell = np.linalg.norm(lat, axis=1)
    angle = (lat / ell[:, None]) @ (lat / ell[:, None]).T
    # Wrapped central-ion to halogen bonds inside a double unit cell.
    offset = coord[hal][None, :, :] - coord[central][:, None, :]
    cart = (offset - np.round(offset)) @ lat
    dist = np.linalg.norm(cart, axis=-1)
    idx = np.arange(8)[:, None]
    near = np.argsort(dist, axis=1)[:, :6]
    v = cart[idx, near]
    r = dist[idx, near]
    local = r.mean(axis=1)
    asym = r.std(axis=1)
    shift = np.linalg.norm(v.mean(axis=1), axis=1)
    units = v / r[:, :, None]
    octa = np.sort(units @ units.transpose(0, 2, 1), axis=2)
    tilt = np.maximum(0.0, octa[:, :, 0] + 1)
    equat = np.sqrt(np.mean(octa[:, :, 1:5] ** 2, axis=(1, 2)))
    # Angle of each B-X-B bridge and associated species pair.
    ends = np.argsort(dist, axis=0)[:2]
    ij = np.arange(24)
    z = cart[ends, ij]
    ub = z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-12)
    ang = 1 + (ub[0] * ub[1]).sum(axis=1)
    centers = np.array([B.index(s) for s in species[central]])
    pair = np.minimum(centers[ends[0]], centers[ends[1]]) * 6 + np.maximum(
        centers[ends[0]], centers[ends[1]]
    )
    types = np.bincount(pair, minlength=36) / 24
    unmix = x[:, None] * x[None, :]
    expected = (np.triu(unmix, 1) * 2 + np.diag(np.diag(unmix))).ravel()
    geom = np.array(
        [
            scale - 6,
            ell.std(),
            np.linalg.norm(angle - np.eye(3)),
            np.mean(local) - scale / 2,
            local.std(),
            asym.mean(),
            shift.mean(),
            shift.std(),
            tilt.mean(),
            equat.mean(),
            ang.mean(),
            ang.std(),
        ]
    )
    shape = geom[1:] / [
        0.22,
        0.09,
        0.06,
        0.12,
        0.09,
        0.23,
        0.15,
        0.03,
        0.10,
        0.12,
        0.09,
    ]
    # Permutation-invariant sums of local geometry for each constituent.
    sites = np.zeros((6, 7))
    for k, e in enumerate(centers):
        sites[e] += (
            np.array(
                [
                    local[k] - 3,
                    asym[k],
                    shift[k],
                    equat[k],
                    tilt[k].mean(),
                    local[k] - scale / 2,
                    shift[k] ** 2,
                ]
            )
            / 8
        )
    return int(np.argmax(a)), b, x, vol, geom, shape, sites, types - expected


def build(rows, variant):
    a, h, x, vol, u, q, s, p = map(np.array, zip(*(cell(v) for v in rows)))
    m = len(a)
    A = delta(a)
    Z = delta(h)
    AG = delta(a < 3)
    XY = x @ x.T
    lin = np.c_[x[:, :3].sum(1), x[:, 3:].sum(1)]
    fam = lin @ lin.T
    supp = np.sqrt(x) @ np.sqrt(x).T
    pres = (x > 0).astype(float)
    active = pres @ pres.T
    cap = np.c_[x[:, 3:].sum(1) > 0, x[:, 3] > 0, x[:, 4] > 0, x[:, 5] > 0].astype(
        float
    )
    act = cap @ cap.T
    ent = -np.sum(x * np.log(np.maximum(x, 1e-6)), 1)
    W = np.outer(ent, ent)
    R = XY**2
    t = np.c_[x[:, 3:].sum(1) ** 0.5, x[:, 3:].sum(1) ** 2]
    parts = t @ t.T
    grams = {
        "constant": np.ones((m, m)),
        "a": A,
        "ag": AG,
        "h": Z,
        "b": XY,
        "xt": supp,
        "chem": fam,
        "xh": XY * Z,
        "ax": A * XY,
        "hf": Z * fam,
        "af": A * fam,
        "ga": AG * XY,
        "ah": A * Z,
        "ahg": AG * Z,
        "ahb": A * XY * Z,
        "gha": AG * Z * XY,
        "ax2": A * R,
        "hx2": Z * R,
        "b2": R,
        "b3": XY**3,
        "mix": W,
        "mixZ": W * Z,
        "mixA": W * A,
        "pooled": parts,
        "presence": active,
        "active": act,
        "pa": A * act,
        "pz": Z * act,
        "ph": active * Z,
        "bh": Z * supp,
        "ba": A * supp,
        "nonlin": expdist(XY, 0.38),
        "low": expdist(XY, 0.98),
    }
    lattice = np.outer(u[:, 0], u[:, 0])
    shape = q @ q.T
    site = s.reshape(m, -1) @ s.reshape(m, -1).T
    pair = p @ p.T
    grams.update(
        lattice=lattice,
        latZ=lattice * Z,
        latB=lattice * XY,
        latA=lattice * A,
        shape=shape,
        shapeB=shape * XY,
        shapeZ=shape * Z,
        site=site,
        siteZ=site * Z,
        pair=pair,
        pairZ=pair * Z,
        strain=shape**2,
        nonshape=expdist(shape, 2.5),
        latfam=lattice * fam,
    )
    if variant >= 2:
        for j in range(q.shape[1]):
            g = np.outer(q[:, j], q[:, j])
            grams["geom" + str(j)] = g
            grams["gX" + str(j)] = g * XY
        for j in range(s.shape[2]):
            g = s[:, :, j] @ s[:, :, j].T
            grams["site" + str(j)] = g
            grams["siteZ" + str(j)] = g * Z
        grams.update(geomAZ=shape * A * Z, sA=site * A, pA=pair * A)
    return grams, vol


def transform(y, vol, mode, invert=False):
    if mode == 1:
        if not invert:
            return (y**2 - 1.0) / (y**2 + 2.0) * vol
        t = np.clip(y / vol, 0.0, 0.95)
        return np.sqrt((1.0 + 2.0 * t) / (1.0 - t))
    return y


def neighbors(atoms):
    pos = np.array(atoms["coords"])
    lat = np.array(atoms["lattice_mat"])
    sp = np.array(atoms["elements"])
    b = np.flatnonzero(np.isin(sp, B))
    h = np.flatnonzero(np.isin(sp, H))
    a = np.flatnonzero(np.isin(sp, ["Cs", "Rb", "K", "C"]))
    btype = np.array([B.index(e) for e in sp[b]])
    flags = np.c_[np.ones(8), btype > 2, btype == 3, btype == 4, btype == 5, btype < 3]

    def links(j, k):
        v = pos[k][None, :, :] - pos[j][:, None]
        return (v - np.round(v)) @ lat

    vec = links(b, h)
    mag = np.linalg.norm(vec, axis=-1)
    # First coordination shell
    ids = np.arange(8)[:, None]
    nei = np.argsort(mag, axis=1)[:, :6]
    d = mag[ids, nei]
    unit = vec[ids, nei] / d[:, :, None]
    cos = unit @ unit.transpose(0, 2, 1)
    anti = np.argmin(cos, axis=2)
    bends = 1 + np.min(cos, axis=2)
    shared = (d + np.take_along_axis(d, anti, axis=1)) / 2
    off = np.linalg.norm(np.mean(vec[ids, nei], axis=1), axis=1)
    spread = np.sqrt(
        np.maximum(0.0, np.mean(np.sort(cos, axis=2)[:, :, 1:5] ** 2, axis=(1, 2)))
    )
    # Bridge-angle statistics with nearest two B sites of each X.
    pair = np.argsort(mag, axis=0)[:2]
    ix = np.arange(24)
    w = vec[pair, ix]
    w /= np.linalg.norm(w, axis=-1, keepdims=True)
    bend = 1 + (w[0] * w[1]).sum(axis=1)
    local = bend[nei]
    value = np.c_[
        (d.mean(1) - 3) / 0.35,
        d.std(1) / 0.12,
        (shared.mean(1) - 3) / 0.35,
        shared.std(1) / 0.12,
        off / 0.28,
        spread / 0.1,
        bends.mean(1) / 0.05,
        local.mean(1) / 0.16,
        local.std(1) / 0.09,
        local.max(1) / 0.25,
    ]
    # min, max, and mean of near contacts around A.
    cage = np.sort(np.linalg.norm(links(a, h), axis=2), axis=1)[:, :12]
    ca = np.c_[(cage.mean(1) - 4) / 0.5, cage.std(1) / 0.3, (cage.min(1) - 4) / 0.7]
    cn = np.flatnonzero(np.isin(sp, ["N"]))
    hh = np.flatnonzero(np.isin(sp, ["H"]))
    organic = np.zeros(6)
    if cn.size:
        for q, k in enumerate([cn, hh]):
            near = np.linalg.norm(links(k, h), axis=2).min(1)
            organic[3 * q : 3 * q + 3] = [near.mean() - 3, near.std(), near.min() - 3]
    apos = np.array([ca.mean(0), ca.std(0)]).ravel()
    per_site = (flags.T @ value) / 8
    any_active = (btype > 2).any()
    signature = value[btype > 2].mean(0) if any_active else np.zeros(value.shape[1])
    extremes = np.r_[value.max(0), value.min(0)]
    # Neighbor incidence at active vs inactive sites.
    jj, kk = btype[pair].min(0), btype[pair].max(0)
    bb = np.bincount(6 * jj + kk, weights=bend, minlength=36) / 24
    return apos, organic, per_site, signature, extremes, bb


def extra(rows, version):
    g, vol = build(rows, 1)
    a, h, x, _, _u, q, _s, _p = map(np.array, zip(*(cell(z) for z in rows)))
    A = delta(a)
    Z = delta(h)
    AG = delta(a < 3)
    xy = x @ x.T
    active = x[:, 3:].sum(1)
    dom = np.c_[x[:, :3].sum(1), active]
    fam = dom @ dom.T
    organic = a >= 3
    pure = (x == 1).any(1)
    mixed = ~pure
    support = (x > 0).astype(float)
    alk = np.c_[
        x[:, :3].sum(1), x[:, 3:] > 0, x[:, 4] > 0, x[:, 5] > 0, active > 0
    ].astype(float)
    al = alk @ alk.T
    ent = -np.sum(x * np.log(np.maximum(x, 1e-6)), axis=1)
    nc = support.sum(1)
    pair = x[:, None, :] * x[:, :, None]
    edge = np.triu(pair, 1).reshape(len(x), -1)
    pp = edge @ edge.T
    g.update(
        a1=A * Z * xy**2,
        shapes=pp,
        fam=fam,
        cp=delta(pure),
        cg=delta(pure) * AG,
        entX=np.outer(ent, ent) * xy,
        ai=al,
        ai2=al**2,
        aiZ=al * Z,
        broader=al * AG,
        halZ=delta(h < 2),
        ahComp=A * Z * al,
        agX=AG * Z * al,
        half=np.sqrt(x) @ np.sqrt(x).T * AG * Z,
        site_group=xy**2 * Z * AG,
        phase=pp * A,
        permutation=pp * Z,
        nonact=expdist(xy, 0.65) * Z,
    )
    for lab, condition in [
        ("org", organic),
        ("iod", h == 2),
        ("mix", mixed),
        ("simple", pure),
        ("chlor", h == 0),
        ("methyl", a == 3),
        ("form", a == 4),
        ("complex", nc > 2),
        ("kin", a == 0),
        ("Sn", x[:, 4] > 0),
        ("Ge", x[:, 3] > 0),
    ]:
        g["err" + lab] = np.diag(condition.astype(float))
    g["strainerr"] = np.diag(np.sum(q**2, 1))
    g["activeerr"] = np.diag(active)
    g["errHeavymix"] = np.diag(active * (1 - active))
    g["errOrgCl"] = np.diag((organic & (h == 0)).astype(float))
    g["latentAHBX"] = xy * Z * A * delta(active > 0)
    g["pureAHX"] = xy * Z * A * delta(pure)
    if version == 1:
        return g, vol
    ca, org, site, sig, ext, bridge = map(np.array, zip(*(neighbors(x) for x in rows)))
    for name, vec in [
        ("cage", ca),
        ("amine", org),
        ("group", site.reshape(len(rows), -1)),
        ("signature", sig),
        ("extremes", ext),
        ("angle", bridge),
    ]:
        gram = vec @ vec.T
        g[name] = gram
        g[name + "z"] = gram * Z
        g[name + "a"] = gram * AG
        g[name + "b"] = gram * xy
        if version >= 3:
            g[name + "dist"] = expdist(gram, np.sqrt(vec.shape[1]))
            g[name + "2"] = gram**2
            g[name + "ph"] = gram * delta(active > 0)
    if version >= 3:
        for j in range(site.shape[2]):
            mat = site[:, :, j] @ site[:, :, j].T
            g["env" + str(j)] = mat
        for j in range(len(q[0])):
            g["d" + str(j)] = np.outer(q[:, j], q[:, j])
    return g, vol
