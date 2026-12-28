"""Shared parsing and generic conditioning-feature extraction for phase 3.

Conditioning uses only generic encodings of the inputs:
  * log FFT magnitude of the STEM image, sampled on a polar grid
    (radius x angle) plus a Cartesian centre crop, and
  * chemical-formula composition (element fractions by atomic number).
No template matching, no candidate lattice estimates, no tree models.
"""
import io, re, collections
import numpy as np
from PIL import Image

ELEMENT_Z = {
    'H':1,'He':2,'Li':3,'Be':4,'B':5,'C':6,'N':7,'O':8,'F':9,'Ne':10,
    'Na':11,'Mg':12,'Al':13,'Si':14,'P':15,'S':16,'Cl':17,'Ar':18,
    'K':19,'Ca':20,'Sc':21,'Ti':22,'V':23,'Cr':24,'Mn':25,'Fe':26,
    'Co':27,'Ni':28,'Cu':29,'Zn':30,'Ga':31,'Ge':32,'As':33,'Se':34,
    'Br':35,'Kr':36,'Rb':37,'Sr':38,'Y':39,'Zr':40,'Nb':41,'Mo':42,
    'Tc':43,'Ru':44,'Rh':45,'Pd':46,'Ag':47,'Cd':48,'In':49,'Sn':50,
    'Sb':51,'Te':52,'I':53,'Xe':54,'Cs':55,'Ba':56,'La':57,'Ce':58,
    'Pr':59,'Nd':60,'Pm':61,'Sm':62,'Eu':63,'Gd':64,'Tb':65,'Dy':66,
    'Ho':67,'Er':68,'Tm':69,'Yb':70,'Lu':71,'Hf':72,'Ta':73,'W':74,
    'Re':75,'Os':76,'Ir':77,'Pt':78,'Au':79,'Hg':80,'Tl':81,'Pb':82,
    'Bi':83,'Po':84,'At':85,'Rn':86,
}
MAX_ATOMS = 12

def parse_formula(question):
    m = re.search(r'chemical formula is ([A-Za-z0-9]+)\.', question)
    return m.group(1) if m else None

def formula_counts(formula):
    return {el: int(n) if n else 1
            for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', formula) if el}

def parse_answer(answer):
    lines = [l.strip() for l in answer.strip().splitlines() if l.strip()]
    # Optional first line: number of formula units, e.g. 'Z=2' or '2'
    if lines and re.fullmatch(r'(Z\s*=\s*)?\d+', lines[0]) and len(lines) > 2:
        lines = lines[1:]
    lat = list(map(float, lines[0].split()))
    ang = list(map(float, lines[1].split()))
    atoms = []
    for l in lines[2:]:
        m = re.match(r'([A-Z][a-z]?)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)', l)
        if m:
            atoms.append((m.group(1), float(m.group(2)), float(m.group(3)), float(m.group(4))))
    return lat, ang, atoms

def slot_elements(formula, max_atoms=MAX_ATOMS):
    """Element symbol for each of the max_atoms slots.

    Slots are ordered by repetition of the formula unit (repeat 0,1,2,3),
    with elements sorted alphabetically inside each repeat.  A structure
    whose cell contains `mult` formula units occupies the first
    mult * n_formula_atoms slots.  Slot elements are therefore known from
    the formula alone, before generation.
    """
    counts = formula_counts(formula)
    unit = []
    for el in sorted(counts):
        unit += [el] * counts[el]
    slots = []
    while len(slots) < max_atoms:
        slots += unit
    return slots[:max_atoms], len(unit)

def structure_target(formula, lat, ang, atoms):
    """Return (lattice_vec[7], coord_sincos[12,6], occupancy_mask[12]).

    lattice_vec = [log a, log b, log c, (alpha-90)/10, (beta-90)/10,
                   (gamma-105)/15, log multiplier]
    Coordinates are wrapped to [0,1) and encoded as sin/cos pairs so the
    diffusion process respects periodicity.
    """
    counts = formula_counts(formula)
    n_unit = sum(counts.values())
    mult = len(atoms) / n_unit
    # assign atoms to slots: group by element, sort by wrapped coords,
    # chunk into repeats of size counts[el]
    by_el = collections.defaultdict(list)
    for el, x, y, z in atoms:
        by_el[el].append((x % 1.0, y % 1.0, z % 1.0))
    for el in by_el:
        by_el[el].sort()
    slots, _ = slot_elements(formula)
    # position of each slot within its element's atom list
    seen = collections.Counter()
    coords = np.zeros((MAX_ATOMS, 3), dtype=np.float64)
    mask = np.zeros(MAX_ATOMS, dtype=np.float64)
    # slot index -> (element, ordinal among that element in slot order)
    ordinal = []
    c = collections.Counter()
    for el in slots:
        ordinal.append(c[el]); c[el] += 1
    # atoms of element el in slot order are by_el[el] in sorted order,
    # because repeats chunk the sorted list consecutively
    for i, el in enumerate(slots):
        k = ordinal[i]
        if k < len(by_el.get(el, [])):
            coords[i] = by_el[el][k]
            mask[i] = 1.0
    lattice = np.array([
        np.log(lat[0]), np.log(lat[1]), np.log(lat[2]),
        (ang[0] - 90.0) / 10.0, (ang[1] - 90.0) / 10.0,
        (ang[2] - 105.0) / 15.0, np.log(mult),
    ], dtype=np.float64)
    ang_rad = 2 * np.pi * coords
    sincos = np.concatenate([np.sin(ang_rad), np.cos(ang_rad)], axis=1)  # [12,6]
    return lattice, sincos, mask, mult

def decode_lattice(vec):
    """Inverse of lattice_vec encoding -> a,b,c,alpha,beta,gamma,mult."""
    return (np.exp(vec[..., 0]), np.exp(vec[..., 1]), np.exp(vec[..., 2]),
            vec[..., 3] * 10 + 90, vec[..., 4] * 10 + 90,
            vec[..., 5] * 15 + 105, np.exp(vec[..., 6]))

def decode_coords(sincos):
    s, c = sincos[..., :3], sincos[..., 3:]
    return (np.arctan2(s, c) / (2 * np.pi)) % 1.0

# ---------------- conditioning features ----------------

_R = np.arange(0.5, 32.01, 0.5)          # 64 radii (FFT bins)
_THETA = np.linspace(0, 2 * np.pi, 36, endpoint=False)
_RR, _TT = np.meshgrid(_R, _THETA, indexing='ij')   # [64,36]
_PX = 128 + _RR * np.cos(_TT)
_PY = 128 + _RR * np.sin(_TT)
_WIN = np.hanning(256)[:, None] * np.hanning(256)[None, :]

def _bilinear(img, xs, ys):
    x0 = np.floor(xs).astype(int); y0 = np.floor(ys).astype(int)
    x1 = np.clip(x0 + 1, 0, 255); y1 = np.clip(y0 + 1, 0, 255)
    x0 = np.clip(x0, 0, 255); y0 = np.clip(y0, 0, 255)
    fx = xs - np.floor(xs); fy = ys - np.floor(ys)
    return ((img[y0, x0] * (1 - fx) + img[y0, x1] * fx) * (1 - fy) +
            (img[y1, x0] * (1 - fx) + img[y1, x1] * fx) * fy)

def image_features(img_bytes):
    """Return (polar[64,36], cart[65,65]) log FFT magnitude encodings."""
    arr = np.asarray(Image.open(io.BytesIO(img_bytes)), dtype=np.float64)
    F = np.fft.fftshift(np.fft.fft2((arr - arr.mean()) * _WIN))
    logmag = np.log1p(np.abs(F))
    # robust per-image normalisation (contrast/brightness invariance)
    med = np.median(logmag)
    iqr = np.percentile(logmag, 75) - np.percentile(logmag, 25) + 1e-9
    logmag = (logmag - med) / iqr
    polar = _bilinear(logmag, _PX, _PY).astype(np.float32)
    cart = logmag[96:161, 96:161].astype(np.float32)
    return polar, cart

def composition_features(formula):
    counts = formula_counts(formula)
    tot = sum(counts.values())
    frac = np.zeros(86, dtype=np.float32)
    for el, n in counts.items():
        frac[ELEMENT_Z[el] - 1] = n / tot
    extra = np.array([tot, len(counts), max(counts.values()) / tot],
                     dtype=np.float32)
    return np.concatenate([frac, extra])

def slot_element_z(formula):
    slots, _ = slot_elements(formula)
    return np.array([ELEMENT_Z[el] for el in slots], dtype=np.int64)
