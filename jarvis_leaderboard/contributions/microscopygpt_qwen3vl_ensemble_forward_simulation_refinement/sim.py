"""Own forward STEM simulator and similarity scoring.

Concept only: a generative model proposes complete crystal structures, each
proposal is rendered with a simple projected Gaussian atom model, and the
render is compared with the input STEM image. No test labels, no database
lookup, no scalar regression model. Candidate selection uses input image
agreement only. Optional continuous lattice scale search is kept separate
and flagged in outputs because eligibility wording must be disclosed.
"""
import io, math
import numpy as np
from PIL import Image
from common import ELEMENT_Z, parse_answer

WIN = np.hanning(256)[:, None] * np.hanning(256)[None, :]

def parse_generated(text):
    t = text.strip()
    for pref in ("Lattice:", "Lattice", "lattice:"):
        if t.startswith(pref):
            t = t[len(pref):].strip()
    try:
        lat, ang, atoms = parse_answer(t)
    except Exception:
        return None
    if not (1.0 < lat[0] < 15 and 1.0 < lat[1] < 15 and 5 < lat[2] < 40):
        return None
    if not atoms or any(el not in ELEMENT_Z for el, *_ in atoms):
        return None
    return lat, ang, atoms

def render(lat, ang, atoms, L=12.92, sigma=3.0, alpha=1.7, size=256):
    a, b, c = lat
    gamma = np.deg2rad(min(max(ang[2], 60.0), 150.0))
    avec = np.array([a, 0.0])
    bvec = np.array([b * np.cos(gamma), b * np.sin(gamma)])
    img = np.zeros((size, size), dtype=np.float64)
    # enough periodic images to fill field of view for small cells
    na = int(np.ceil(L / max(a, 0.5))) + 2
    nb = int(np.ceil(L / max(b * np.sin(gamma), 0.5))) + 2
    for el, x, y, z in atoms:
        base = (x % 1.0) * avec + (y % 1.0) * bvec
        w = float(ELEMENT_Z[el]) ** alpha
        for n in range(-na, na + 1):
            for m in range(-nb, nb + 1):
                p = base + n * avec + m * bvec
                px, py = p[0] / L * size, p[1] / L * size
                if 0 <= px < size and 0 <= py < size:
                    x0, y0 = int(px), int(py)
                    fx, fy = px - x0, py - y0
                    img[y0, x0] += w * (1 - fx) * (1 - fy)
                    img[y0, (x0 + 1) % size] += w * fx * (1 - fy)
                    img[(y0 + 1) % size, x0] += w * (1 - fx) * fy
                    img[(y0 + 1) % size, (x0 + 1) % size] += w * fx * fy
    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.fftfreq(size)[None, :]
    kern = np.exp(-2 * (np.pi * sigma) ** 2 * (fx ** 2 + fy ** 2))
    img = np.real(np.fft.ifft2(np.fft.fft2(img) * kern))
    mx = img.max()
    if mx > 0:
        img = img / mx
    return img.T.copy()

def load_image(bts):
    arr = np.asarray(Image.open(io.BytesIO(bts)).convert("L"), dtype=np.float64)
    if arr.shape != (256, 256):
        arr = np.asarray(Image.fromarray(arr.astype(np.uint8)).resize((256, 256)), dtype=np.float64)
    mx = arr.max()
    return arr / mx if mx > 0 else arr

def fft_logmag(img):
    F = np.fft.fftshift(np.fft.fft2((img - img.mean()) * WIN))
    lm = np.log1p(np.abs(F))
    # centre crop excludes DC dominated centre and far noise corners
    crop = lm[64:192, 64:192].copy()
    crop[60:68, 60:68] = np.median(crop)
    return crop

def radial_profile(lm):
    yy, xx = np.mgrid[0:lm.shape[0], 0:lm.shape[1]]
    r = np.sqrt((xx - lm.shape[1] / 2) ** 2 + (yy - lm.shape[0] / 2) ** 2).astype(int)
    out = np.zeros(64)
    for i in range(64):
        m = r == i
        out[i] = lm[m].mean() if m.any() else 0
    return out

def corr(x, y):
    x = x.ravel() - x.mean(); y = y.ravel() - y.mean()
    d = np.linalg.norm(x) * np.linalg.norm(y)
    return float(x @ y / d) if d > 0 else -1.0

class Scorer:
    def __init__(self, real_img, L=12.92, sigma=3.0, alpha=1.7):
        self.real = real_img
        self.real_lm = fft_logmag(real_img)
        self.real_rad = radial_profile(self.real_lm)
        self.L, self.sigma, self.alpha = L, sigma, alpha
    def score(self, lat, ang, atoms):
        sim = render(lat, ang, atoms, self.L, self.sigma, self.alpha)
        lm = fft_logmag(sim)
        c_fft = corr(lm, self.real_lm)
        c_rad = corr(radial_profile(lm), self.real_rad)
        # direct image agreement allowing circular translation, via FFT
        Fa = np.fft.fft2(self.real - self.real.mean())
        Fb = np.fft.fft2(sim - sim.mean())
        cc = np.real(np.fft.ifft2(Fa * np.conj(Fb)))
        denom = np.linalg.norm(self.real - self.real.mean()) * np.linalg.norm(sim - sim.mean())
        c_img = float(cc.max() / denom) if denom > 0 else -1.0
        return {"fft": c_fft, "rad": c_rad, "img": c_img,
                "total": 0.55 * c_fft + 0.20 * c_rad + 0.25 * c_img}
