#!/usr/bin/env python3
"""
MicroscopyGPT / JARVIS-Leaderboard entry: predict lattice parameter a (Angstrom)
from simulated STEM image + chemical formula (C2DB).

Method
------
The simulated images have a fixed field of view (~13 Angstrom), so the reciprocal
lattice spacing in the FFT is inversely proportional to the lattice parameter
(hexagonal: r0 ~= 14.92/a cycles/image; square/rectangular: f ~= 12.92/a).
We combine FFT reciprocal-lattice template scores (several transforms / extinction
patterns / projection curves), composition features, image/autocorrelation/blob
statistics, kNN neighbour features and an out-of-fold prior model in gradient
boosting stackers trained separately for hexagonal vs square/rectangular lattices.
Phase 2 adds ExtraTrees log-target stackers (strongest single models in train
CV, MAE ~0.099), LightGBM members (incl. sample_weight=a), curve-softmax/
candidate derived features and FFT/image-thumbnail PCA features; final
prediction = 0.6*median(ExtraTrees family) + 0.4*median(boosting family)
(train 5-fold CV MAE 0.0973, formula-grouped ET CV 0.0981).

Data hygiene
------------
Only the TRAIN split is used for fitting, tuning and model selection
(all choices were made by cross-validation on train). For test inference the
test parquet is read with columns=['id','image','question'] only, so test
answers are never loaded. No training on test data.

Usage: python run.py [--outdir DIR] [--cache-dir DIR]
Writes AI-AtomGen-stem_a-c2db-test-mae.csv and .csv.zip into outdir.
"""
import argparse, io, json, os, re, sys, time, urllib.request, zipfile
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, ExtraTreesRegressor, RandomForestRegressor
import lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

HF_TRAIN = "https://huggingface.co/api/datasets/knc6/microscopygpt-c2db-stem/parquet/default/train/0.parquet"
HF_TEST = "https://huggingface.co/api/datasets/knc6/microscopygpt-c2db-stem/parquet/default/test/0.parquet"
C_HEX, L_SQ = 14.92, 12.92

# Element properties (from the `mendeleev` package, embedded for reproducibility).
# NaN values are encoded as null in JSON and restored below.
ELEMENT_PROPS_JSON = r"""{"Ag": {"Z": 47.0, "mass": 107.8682, "covrad": 128.0, "en": 1.93, "group": 11.0, "period": 5.0, "atomrad": 160.0, "ioniz": null, "eaff": 1.3019999999999998, "density": 10.5, "melt": 1234.9299999999998, "vdw": 211.0, "dipole": 55.0}, "Al": {"Z": 13.0, "mass": 26.9815385, "covrad": 126.0, "en": 1.61, "group": 13.0, "period": 3.0, "atomrad": 125.0, "ioniz": null, "eaff": 0.43283, "density": 2.7, "melt": 933.473, "vdw": 184.0, "dipole": 57.8}, "As": {"Z": 33.0, "mass": 74.921595, "covrad": 121.0, "en": 2.18, "group": 15.0, "period": 4.0, "atomrad": 115.0, "ioniz": null, "eaff": 0.804, "density": 5.75, "melt": 1090.15, "vdw": 185.0, "dipole": 30.0}, "Au": {"Z": 79.0, "mass": 196.966569, "covrad": 124.0, "en": 2.4, "group": 11.0, "period": 6.0, "atomrad": 135.0, "ioniz": null, "eaff": 2.30863, "density": 19.3, "melt": 1337.33, "vdw": 214.0, "dipole": 36.0}, "B": {"Z": 5.0, "mass": 10.81, "covrad": 85.0, "en": 2.04, "group": 13.0, "period": 2.0, "atomrad": 85.0, "ioniz": null, "eaff": 0.279723, "density": 2.34, "melt": 2350.15, "vdw": 192.0, "dipole": 20.5}, "Ba": {"Z": 56.0, "mass": 137.327, "covrad": 196.0, "en": 0.89, "group": 2.0, "period": 6.0, "atomrad": 215.0, "ioniz": null, "eaff": 0.14462, "density": 3.62, "melt": 1000.15, "vdw": 268.0, "dipole": 272.0}, "Bi": {"Z": 83.0, "mass": 208.9804, "covrad": 151.0, "en": 1.9, "group": 15.0, "period": 6.0, "atomrad": 160.0, "ioniz": null, "eaff": 0.942362, "density": 9.79, "melt": 544.5519999999999, "vdw": 206.99999999999997, "dipole": 48.0}, "Br": {"Z": 35.0, "mass": 79.904, "covrad": 113.99999999999999, "en": 2.96, "group": 17.0, "period": 4.0, "atomrad": 115.0, "ioniz": null, "eaff": 3.3635882000000006, "density": 3.1028, "melt": 265.95, "vdw": 185.0, "dipole": 21.0}, "C": {"Z": 6.0, "mass": 12.011, "covrad": 75.0, "en": 2.55, "group": 14.0, "period": 2.0, "atomrad": 70.0, "ioniz": null, "eaff": 1.262119, "density": 2.2, "melt": null, "vdw": 170.0, "dipole": 11.3}, "Ca": {"Z": 20.0, "mass": 40.078, "covrad": 171.0, "en": 1.0, "group": 2.0, "period": 4.0, "atomrad": 180.0, "ioniz": null, "eaff": 0.02455, "density": 1.54, "melt": 1115.15, "vdw": 231.0, "dipole": 160.8}, "Cd": {"Z": 48.0, "mass": 112.414, "covrad": 136.0, "en": 1.69, "group": 12.0, "period": 5.0, "atomrad": 155.0, "ioniz": null, "eaff": null, "density": 8.69, "melt": 594.219, "vdw": 218.00000000000003, "dipole": 46.0}, "Cl": {"Z": 17.0, "mass": 35.45, "covrad": 99.0, "en": 3.16, "group": 17.0, "period": 3.0, "atomrad": 100.0, "ioniz": null, "eaff": 3.612725, "density": 0.002898, "melt": 171.64999999999998, "vdw": 175.0, "dipole": 14.6}, "Co": {"Z": 27.0, "mass": 58.933194, "covrad": 111.00000000000001, "en": 1.88, "group": 9.0, "period": 4.0, "atomrad": 135.0, "ioniz": null, "eaff": 0.66225646, "density": 8.86, "melt": 1768.15, "vdw": 200.0, "dipole": 55.0}, "Cr": {"Z": 24.0, "mass": 51.9961, "covrad": 122.0, "en": 1.66, "group": 6.0, "period": 4.0, "atomrad": 140.0, "ioniz": null, "eaff": 0.6659999999999999, "density": 7.15, "melt": 2180.15, "vdw": 206.0, "dipole": 83.0}, "Cs": {"Z": 55.0, "mass": 132.90545196, "covrad": 231.99999999999997, "en": 0.79, "group": 1.0, "period": 6.0, "atomrad": 260.0, "ioniz": null, "eaff": 0.47162600000000005, "density": 1.873, "melt": 301.65, "vdw": 343.0, "dipole": 400.9}, "Cu": {"Z": 29.0, "mass": 63.546, "covrad": 112.00000000000001, "en": 1.9, "group": 11.0, "period": 4.0, "atomrad": 135.0, "ioniz": null, "eaff": 1.235, "density": 8.96, "melt": 1357.77, "vdw": 196.0, "dipole": 46.5}, "F": {"Z": 9.0, "mass": 18.998403163, "covrad": 64.0, "en": 3.98, "group": 17.0, "period": 2.0, "atomrad": 50.0, "ioniz": null, "eaff": 3.4011897000000006, "density": 0.001553, "melt": 53.47999999999999, "vdw": 147.0, "dipole": 3.74}, "Fe": {"Z": 26.0, "mass": 55.845, "covrad": 115.99999999999999, "en": 1.83, "group": 8.0, "period": 4.0, "atomrad": 140.0, "ioniz": null, "eaff": 0.151, "density": 7.87, "melt": 1811.15, "vdw": 204.0, "dipole": 62.0}, "Ga": {"Z": 31.0, "mass": 69.723, "covrad": 124.0, "en": 1.81, "group": 13.0, "period": 4.0, "atomrad": 130.0, "ioniz": null, "eaff": 0.43, "density": 5.91, "melt": 302.91459999999995, "vdw": 187.0, "dipole": 50.0}, "Ge": {"Z": 32.0, "mass": 72.63, "covrad": 121.0, "en": 2.01, "group": 14.0, "period": 4.0, "atomrad": 125.0, "ioniz": null, "eaff": 1.232712, "density": 5.3234, "melt": 1211.4, "vdw": 211.0, "dipole": 40.0}, "H": {"Z": 1.0, "mass": 1.008, "covrad": 32.0, "en": 2.2, "group": 1.0, "period": 1.0, "atomrad": 25.0, "ioniz": null, "eaff": 0.754195, "density": 8.2e-05, "melt": 13.989999999999952, "vdw": 110.00000000000001, "dipole": 4.50711}, "Hf": {"Z": 72.0, "mass": 178.49, "covrad": 152.0, "en": 1.3, "group": 4.0, "period": 6.0, "atomrad": 155.0, "ioniz": null, "eaff": 0.013999999999999999, "density": 13.3, "melt": 2506.15, "vdw": 223.0, "dipole": 103.0}, "Hg": {"Z": 80.0, "mass": 200.592, "covrad": 133.0, "en": 1.9, "group": 12.0, "period": 6.0, "atomrad": 150.0, "ioniz": null, "eaff": null, "density": 13.5336, "melt": 234.32099999999997, "vdw": 223.0, "dipole": 33.91}, "I": {"Z": 53.0, "mass": 126.90447, "covrad": 133.0, "en": 2.66, "group": 17.0, "period": 5.0, "atomrad": 140.0, "ioniz": null, "eaff": 3.0590368, "density": 4.933, "melt": 386.84999999999997, "vdw": 198.0, "dipole": 32.9}, "In": {"Z": 49.0, "mass": 114.818, "covrad": 142.0, "en": 1.78, "group": 13.0, "period": 5.0, "atomrad": 155.0, "ioniz": null, "eaff": 0.3, "density": 7.31, "melt": 429.7485, "vdw": 193.0, "dipole": 65.0}, "Ir": {"Z": 77.0, "mass": 192.217, "covrad": 122.0, "en": 2.2, "group": 9.0, "period": 6.0, "atomrad": 135.0, "ioniz": null, "eaff": 1.5638, "density": 22.5622, "melt": 2719.15, "vdw": 213.0, "dipole": 54.0}, "K": {"Z": 19.0, "mass": 39.0983, "covrad": 196.0, "en": 0.82, "group": 1.0, "period": 4.0, "atomrad": 220.0, "ioniz": null, "eaff": 0.50147, "density": 0.89, "melt": 336.65, "vdw": 275.0, "dipole": 289.7}, "Li": {"Z": 3.0, "mass": 6.94, "covrad": 133.0, "en": 0.98, "group": 1.0, "period": 2.0, "atomrad": 145.0, "ioniz": null, "eaff": 0.618049, "density": 0.534, "melt": 453.65, "vdw": 182.0, "dipole": 164.1125}, "Mg": {"Z": 12.0, "mass": 24.305, "covrad": 139.0, "en": 1.31, "group": 2.0, "period": 3.0, "atomrad": 150.0, "ioniz": null, "eaff": null, "density": 1.74, "melt": 923.15, "vdw": 173.0, "dipole": 71.2}, "Mn": {"Z": 25.0, "mass": 54.938044, "covrad": 119.0, "en": 1.55, "group": 7.0, "period": 4.0, "atomrad": 140.0, "ioniz": null, "eaff": null, "density": 7.3, "melt": 1519.15, "vdw": 204.99999999999997, "dipole": 68.0}, "Mo": {"Z": 42.0, "mass": 95.95, "covrad": 138.0, "en": 2.16, "group": 6.0, "period": 5.0, "atomrad": 145.0, "ioniz": null, "eaff": 0.748, "density": 10.2, "melt": 2895.15, "vdw": 217.0, "dipole": 87.0}, "N": {"Z": 7.0, "mass": 14.007, "covrad": 71.0, "en": 3.04, "group": 15.0, "period": 2.0, "atomrad": 65.0, "ioniz": null, "eaff": -1.4, "density": 0.001145, "melt": 63.14999999999998, "vdw": 155.0, "dipole": 7.4}, "Na": {"Z": 11.0, "mass": 22.98976928, "covrad": 155.0, "en": 0.93, "group": 1.0, "period": 3.0, "atomrad": 180.0, "ioniz": null, "eaff": 0.547926, "density": 0.97, "melt": 370.94399999999996, "vdw": 227.0, "dipole": 162.7}, "Nb": {"Z": 41.0, "mass": 92.90637, "covrad": 147.0, "en": 1.6, "group": 5.0, "period": 5.0, "atomrad": 145.0, "ioniz": null, "eaff": 0.917406, "density": 8.57, "melt": 2750.15, "vdw": 218.00000000000003, "dipole": 98.0}, "Ni": {"Z": 28.0, "mass": 58.6934, "covrad": 110.00000000000001, "en": 1.91, "group": 10.0, "period": 4.0, "atomrad": 135.0, "ioniz": null, "eaff": 1.156, "density": 8.9, "melt": 1728.15, "vdw": 197.0, "dipole": 49.0}, "O": {"Z": 8.0, "mass": 15.999, "covrad": 63.0, "en": 3.44, "group": 16.0, "period": 2.0, "atomrad": 60.0, "ioniz": null, "eaff": 1.4611135, "density": 0.0013080000000000001, "melt": 54.359999999999985, "vdw": 152.0, "dipole": 5.3}, "Os": {"Z": 76.0, "mass": 190.23, "covrad": 129.0, "en": 2.2, "group": 8.0, "period": 6.0, "atomrad": 130.0, "ioniz": null, "eaff": 1.1, "density": 22.5872, "melt": 3306.15, "vdw": 216.0, "dipole": 57.0}, "P": {"Z": 15.0, "mass": 30.973761998, "covrad": 111.00000000000001, "en": 2.19, "group": 15.0, "period": 3.0, "atomrad": 100.0, "ioniz": null, "eaff": 0.746607, "density": 1.823, "melt": null, "vdw": 180.0, "dipole": 25.0}, "Pb": {"Z": 82.0, "mass": 207.2, "covrad": 144.0, "en": 1.8, "group": 14.0, "period": 6.0, "atomrad": 180.0, "ioniz": null, "eaff": 0.35674316, "density": 11.3, "melt": 600.612, "vdw": 202.0, "dipole": 47.0}, "Pd": {"Z": 46.0, "mass": 106.42, "covrad": 120.0, "en": 2.2, "group": 10.0, "period": 5.0, "atomrad": 140.0, "ioniz": null, "eaff": 0.562, "density": 12.0, "melt": 1827.9499999999998, "vdw": 210.0, "dipole": 26.14}, "Pt": {"Z": 78.0, "mass": 195.084, "covrad": 123.0, "en": 2.2, "group": 10.0, "period": 6.0, "atomrad": 135.0, "ioniz": null, "eaff": 2.128, "density": 21.5, "melt": 2041.35, "vdw": 213.0, "dipole": 48.0}, "Rb": {"Z": 37.0, "mass": 85.4678, "covrad": 210.0, "en": 0.82, "group": 1.0, "period": 5.0, "atomrad": 235.0, "ioniz": null, "eaff": 0.48591999999999996, "density": 1.53, "melt": 312.45, "vdw": 303.0, "dipole": 319.8}, "Re": {"Z": 75.0, "mass": 186.207, "covrad": 131.0, "en": 1.9, "group": 7.0, "period": 6.0, "atomrad": 135.0, "ioniz": null, "eaff": 0.15, "density": 20.8, "melt": 3458.15, "vdw": 216.0, "dipole": 62.0}, "Rh": {"Z": 45.0, "mass": 102.9055, "covrad": 125.0, "en": 2.28, "group": 9.0, "period": 5.0, "atomrad": 135.0, "ioniz": null, "eaff": 1.137, "density": 12.4, "melt": 2236.15, "vdw": 210.0, "dipole": 66.0}, "Ru": {"Z": 44.0, "mass": 101.07, "covrad": 125.0, "en": 2.2, "group": 8.0, "period": 5.0, "atomrad": 130.0, "ioniz": null, "eaff": 1.05, "density": 12.1, "melt": 2606.15, "vdw": 213.0, "dipole": 72.0}, "S": {"Z": 16.0, "mass": 32.06, "covrad": 103.0, "en": 2.58, "group": 16.0, "period": 3.0, "atomrad": 100.0, "ioniz": null, "eaff": 2.07710403, "density": 2.07, "melt": null, "vdw": 180.0, "dipole": 19.4}, "Sb": {"Z": 51.0, "mass": 121.76, "covrad": 140.0, "en": 2.05, "group": 15.0, "period": 5.0, "atomrad": 145.0, "ioniz": null, "eaff": 1.046, "density": 6.68, "melt": 903.778, "vdw": 206.0, "dipole": 43.0}, "Sc": {"Z": 21.0, "mass": 44.955908, "covrad": 148.0, "en": 1.36, "group": 3.0, "period": 4.0, "atomrad": 160.0, "ioniz": null, "eaff": 0.188, "density": 2.99, "melt": 1814.15, "vdw": 215.0, "dipole": 97.0}, "Se": {"Z": 34.0, "mass": 78.971, "covrad": 115.99999999999999, "en": 2.55, "group": 16.0, "period": 4.0, "atomrad": 115.0, "ioniz": null, "eaff": 2.02067, "density": 4.809, "melt": null, "vdw": 190.0, "dipole": 28.9}, "Si": {"Z": 14.0, "mass": 28.085, "covrad": 115.99999999999999, "en": 1.9, "group": 14.0, "period": 3.0, "atomrad": 110.0, "ioniz": null, "eaff": 1.3895211, "density": 2.3296, "melt": 1687.15, "vdw": 210.0, "dipole": 37.3}, "Sn": {"Z": 50.0, "mass": 118.71, "covrad": 140.0, "en": 1.96, "group": 14.0, "period": 5.0, "atomrad": 145.0, "ioniz": null, "eaff": 1.112067, "density": 7.287, "melt": null, "vdw": 217.0, "dipole": 53.0}, "Sr": {"Z": 38.0, "mass": 87.62, "covrad": 185.0, "en": 0.95, "group": 2.0, "period": 5.0, "atomrad": 200.0, "ioniz": null, "eaff": 0.048, "density": 2.64, "melt": 1050.15, "vdw": 249.00000000000003, "dipole": 197.2}, "Ta": {"Z": 73.0, "mass": 180.94788, "covrad": 146.0, "en": 1.5, "group": 5.0, "period": 6.0, "atomrad": 145.0, "ioniz": null, "eaff": 0.322, "density": 16.4, "melt": 3290.15, "vdw": 222.00000000000003, "dipole": 74.0}, "Te": {"Z": 52.0, "mass": 127.6, "covrad": 136.0, "en": 2.1, "group": 16.0, "period": 5.0, "atomrad": 140.0, "ioniz": null, "eaff": 1.9708759999999999, "density": 6.232, "melt": 722.66, "vdw": 206.0, "dipole": 38.0}, "Ti": {"Z": 22.0, "mass": 47.867, "covrad": 136.0, "en": 1.54, "group": 4.0, "period": 4.0, "atomrad": 140.0, "ioniz": null, "eaff": 0.079, "density": 4.506, "melt": 1943.15, "vdw": 211.0, "dipole": 87.0}, "Tl": {"Z": 81.0, "mass": 204.38, "covrad": 144.0, "en": 1.8, "group": 13.0, "period": 6.0, "atomrad": 190.0, "ioniz": null, "eaff": 0.377, "density": 11.8, "melt": 577.15, "vdw": 196.0, "dipole": 50.0}, "V": {"Z": 23.0, "mass": 50.9415, "covrad": 134.0, "en": 1.63, "group": 5.0, "period": 4.0, "atomrad": 135.0, "ioniz": null, "eaff": 0.525, "density": 6.0, "melt": 2183.15, "vdw": 206.99999999999997, "dipole": 87.0}, "W": {"Z": 74.0, "mass": 183.84, "covrad": 137.0, "en": 1.7, "group": 6.0, "period": 6.0, "atomrad": 135.0, "ioniz": null, "eaff": 0.81626, "density": 19.3, "melt": 3687.15, "vdw": 218.00000000000003, "dipole": 68.0}, "Y": {"Z": 39.0, "mass": 88.90584, "covrad": 163.0, "en": 1.22, "group": 3.0, "period": 5.0, "atomrad": 180.0, "ioniz": null, "eaff": 0.307, "density": 4.47, "melt": 1795.15, "vdw": 231.99999999999997, "dipole": 162.0}, "Zn": {"Z": 30.0, "mass": 65.38, "covrad": 118.0, "en": 1.65, "group": 12.0, "period": 4.0, "atomrad": 135.0, "ioniz": null, "eaff": null, "density": 7.134, "melt": 692.6769999999999, "vdw": 200.99999999999997, "dipole": 38.67}, "Zr": {"Z": 40.0, "mass": 91.224, "covrad": 154.0, "en": 1.33, "group": 4.0, "period": 5.0, "atomrad": 155.0, "ioniz": null, "eaff": 0.426, "density": 6.52, "melt": 2127.15, "vdw": 223.0, "dipole": 112.0}}"""
ELEMENT_PROPS = {el: {k: (float('nan') if v is None else v) for k, v in d.items()}
                 for el, d in json.loads(ELEMENT_PROPS_JSON).items()}

def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)

def download(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 1000000:
        log("using cached", path); return
    log("downloading", url)
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=120) as r, open(path, 'wb') as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)

def parse_formula(q):
    m = re.search(r'chemical formula is ([A-Za-z0-9]+)\.', q)
    return m.group(1) if m else None

def load_split(path, is_train):
    if is_train:
        t = pq.read_table(path, columns=['id', 'image', 'question', 'answer'])
        df = t.to_pandas()
        vals = []
        for a in df['answer']:
            toks = a.strip().split()
            vals.append([float(toks[i]) for i in range(6)])
        vals = np.array(vals)
        for i, name in enumerate(['a', 'b', 'c', 'alpha', 'beta', 'gamma']):
            df[name] = vals[:, i]
        df = df.drop(columns=['answer'])
    else:
        # Inputs only: answer/messages columns are never read.
        t = pq.read_table(path, columns=['id', 'image', 'question'])
        df = t.to_pandas()
    df['formula'] = df['question'].map(parse_formula)
    images = [d['bytes'] for d in df['image']]
    return df.drop(columns=['image', 'question']), images

# ---------------------------------------------------------------- composition
HALOGEN = {'F', 'Cl', 'Br', 'I'}; CHALC = {'O', 'S', 'Se', 'Te'}; PNICT = {'N', 'P', 'As', 'Sb', 'Bi'}

def parse_counts(f):
    return {el: int(n) if n else 1 for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', f) if el}

def comp_features(formulas, elements):
    metal = set(elements) - HALOGEN - CHALC - PNICT - {'H', 'C', 'Si', 'Ge', 'B'}
    prop_names = list(next(iter(ELEMENT_PROPS.values())).keys())
    rows = []
    for f in formulas:
        c = parse_counts(f); tot = sum(c.values()); row = {}
        for el in elements:
            row[f'frac_{el}'] = c.get(el, 0) / tot
            row[f'cnt_{el}'] = c.get(el, 0)
        fracs = np.array([v / tot for v in c.values()])
        row['n_elements'] = len(c); row['n_atoms_formula'] = tot
        row['frac_max'] = fracs.max(); row['frac_min'] = fracs.min()
        row['frac_entropy'] = -(fracs * np.log(fracs)).sum()
        for name, group in [('halogen', HALOGEN), ('chalcogen', CHALC), ('pnictogen', PNICT), ('metal', metal)]:
            row[f'frac_{name}'] = sum(v for k, v in c.items() if k in group) / tot
        for p in prop_names:
            vals = np.array([ELEMENT_PROPS.get(el, {}).get(p, np.nan) for el in c], dtype=float)
            w = np.array([c[el] / tot for el in c]); ok = ~np.isnan(vals)
            if ok.sum() == 0:
                row[f'{p}_wmean'] = row[f'{p}_wstd'] = row[f'{p}_min'] = row[f'{p}_max'] = row[f'{p}_range'] = np.nan
            else:
                v, w2 = vals[ok], w[ok]; w2 = w2 / w2.sum(); m = (v * w2).sum()
                row[f'{p}_wmean'] = m; row[f'{p}_wstd'] = np.sqrt((w2 * (v - m) ** 2).sum())
                row[f'{p}_min'] = v.min(); row[f'{p}_max'] = v.max(); row[f'{p}_range'] = v.max() - v.min()
        rows.append(row)
    return pd.DataFrame(rows)

def stoich_features(formulas):
    rows = []
    for f in formulas:
        c = sorted(parse_counts(f).values(), reverse=True)
        row = {'stoich_n': len(c), 'stoich_total': sum(c), 'stoich_max': max(c), 'stoich_min': min(c)}
        for j in range(4):
            row[f'stoich_c{j}'] = c[j] if j < len(c) else 0
        rows.append(row)
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- image basics
YY, XX = np.mgrid[-128:128, -128:128]
RGRID = np.sqrt(XX ** 2 + YY ** 2)
RINT = np.clip(np.round(RGRID).astype(int), 0, 128)
ANG = (np.arctan2(YY, XX) + np.pi) / (2 * np.pi)
WIN = np.hanning(256)[:, None] * np.hanning(256)[None, :]

def load_arr(b):
    return np.asarray(Image.open(io.BytesIO(b)), dtype=np.float64)

def fft_mag(arr):
    return np.abs(np.fft.fftshift(np.fft.fft2((arr - arr.mean()) * WIN)))

def radial_mean(values):
    prof = np.zeros(129); cnt = np.zeros(129)
    np.add.at(prof, RINT.ravel(), values.ravel()); np.add.at(cnt, RINT.ravel(), 1)
    return prof / np.maximum(cnt, 1)

def mag_logsub(mag):
    lm = np.log1p(mag)
    return lm - radial_mean(lm)[RINT]

def mag_ratio(mag):
    return mag / (radial_mean(mag)[RINT] + 1e-9) - 1.0

def image_features(images):
    rows = []; fft_thumb = []; img_thumb = []
    for b in images:
        arr = load_arr(b); row = {}
        row['im_mean'] = arr.mean(); row['im_std'] = arr.std(); row['im_max'] = arr.max(); row['im_min'] = arr.min()
        for q in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
            row[f'im_p{q}'] = np.percentile(arr, q)
        x = (arr - arr.mean()) / (arr.std() + 1e-9)
        gx = np.gradient(x, axis=1); gy = np.gradient(x, axis=0)
        gmag = np.sqrt(gx ** 2 + gy ** 2)
        row['grad_mean'] = gmag.mean(); row['grad_std'] = gmag.std(); row['grad_p90'] = np.percentile(gmag, 90)
        lap = -4 * x + np.roll(x, 1, 0) + np.roll(x, -1, 0) + np.roll(x, 1, 1) + np.roll(x, -1, 1)
        row['lap_std'] = lap.std()
        mag = fft_mag(arr); power = mag ** 2
        prof = radial_mean(mag); pprof = radial_mean(power)
        base = prof[3:9].max() + 1e-9
        for r in range(1, 81):
            row[f'fft_r{r}'] = np.log(prof[r] / base + 1e-6)
        e = pprof.copy(); e[0] = 0; cum = np.cumsum(e) / e.sum()
        for q in [0.5, 0.8, 0.9, 0.95, 0.99]:
            row[f'spec_r{int(q*100)}'] = int(np.searchsorted(cum, q))
        rr = np.arange(129)
        row['spec_centroid'] = (rr * e).sum() / e.sum()
        row['spec_bw'] = np.sqrt((((rr - row['spec_centroid']) ** 2) * e).sum() / e.sum())
        peaks = []
        for r in range(2, 80):
            if prof[r] >= prof[r - 1] and prof[r] >= prof[r + 1]:
                peaks.append((prof[r] / base, r))
        peaks.sort(reverse=True)
        for k in range(8):
            if k < len(peaks):
                row[f'rpeak{k}_r'] = peaks[k][1]; row[f'rpeak{k}_v'] = np.log(peaks[k][0] + 1e-6)
            else:
                row[f'rpeak{k}_r'] = 0; row[f'rpeak{k}_v'] = -14
        for lo, hi in [(2, 8), (8, 16), (16, 32), (32, 64)]:
            mask = (RGRID >= lo) & (RGRID < hi)
            sec = np.zeros(12); idx = (ANG[mask] * 12).astype(int) % 12
            np.add.at(sec, idx, power[mask]); sec = sec / (sec.sum() + 1e-9)
            for s in range(12):
                row[f'ang_{lo}_{hi}_{s}'] = sec[s]
            row[f'ang_{lo}_{hi}_max'] = sec.max()
            row[f'ang_{lo}_{hi}_ent'] = -(sec * np.log(sec + 1e-12)).sum()
        ac = np.fft.fftshift(np.real(np.fft.ifft2(np.abs(np.fft.fft2((arr - arr.mean()) * WIN)) ** 2)))
        ac = ac / ac[128, 128]
        acprof = radial_mean(ac)
        for lag in range(1, 81):
            row[f'ac_r{lag}'] = acprof[lag]
        for thr in [0.5, 0.2, 0.0]:
            below = np.where(acprof[1:60] < thr)[0]
            row[f'ac_width_{thr}'] = below[0] + 1 if len(below) else 60
        acpeaks = []
        for lag in range(8, 100):
            if acprof[lag] >= acprof[lag - 1] and acprof[lag] >= acprof[lag + 1]:
                acpeaks.append((acprof[lag], lag))
        acpeaks.sort(reverse=True)
        for k in range(6):
            if k < len(acpeaks):
                row[f'acpeak{k}_lag'] = acpeaks[k][1]; row[f'acpeak{k}_v'] = acpeaks[k][0]
            else:
                row[f'acpeak{k}_lag'] = 0; row[f'acpeak{k}_v'] = 0
        m2 = mag.copy(); m2[(RGRID < 2) | (RGRID > 64)] = 0
        top = []; work = m2.copy()
        for k in range(16):
            idx = np.unravel_index(np.argmax(work), work.shape)
            fy, fx = idx[0] - 128, idx[1] - 128
            top.append((fx, fy, work[idx]))
            work[max(0, idx[0] - 2):idx[0] + 3, max(0, idx[1] - 2):idx[1] + 3] = 0
        vmax = top[0][2] + 1e-9
        for k, (fx, fy, val) in enumerate(top):
            row[f'pk{k}_fx'] = fx; row[f'pk{k}_fy'] = fy; row[f'pk{k}_r'] = np.hypot(fx, fy)
            row[f'pk{k}_v'] = np.log(val / vmax + 1e-6)
        rows.append(row)
        thumb = np.log1p(mag[96:161, 96:161]); thumb = (thumb - thumb.mean()) / (thumb.std() + 1e-9)
        fft_thumb.append(thumb.astype(np.float32))
        small = np.asarray(Image.fromarray(arr.astype(np.uint8)).resize((32, 32)), dtype=np.float32)
        small = (small - small.mean()) / (small.std() + 1e-9)
        img_thumb.append(small)
    return pd.DataFrame(rows), np.stack(fft_thumb), np.stack(img_thumb)

def axis_features(images):
    cand = np.arange(1.2, 10.01, 0.02)
    def harmonic_scores(prof):
        scores = np.zeros(len(cand))
        for k in range(1, 9):
            pos = k * cand; valid = pos <= 63
            scores[valid] += np.interp(pos[valid], np.arange(65), prof[:65]) / k
        return scores
    rows = []
    for b in images:
        arr = load_arr(b); mag = np.log1p(fft_mag(arr))
        prof_x = mag[127:130, 128:193].mean(axis=0)
        prof_y = mag[128:193, 127:130].mean(axis=1)
        row = {}
        for name, s in [('x', harmonic_scores(prof_x)), ('y', harmonic_scores(prof_y))]:
            order = np.argsort(s)[::-1]; picked = []
            for o in order:
                if all(abs(cand[o] - p) > 0.3 for p in picked):
                    picked.append(cand[o])
                if len(picked) >= 5:
                    break
            for k, p in enumerate(picked):
                row[f'f{name}{k}'] = p
            row[f'f{name}_best'] = cand[order[0]]; row[f's{name}_best'] = s[order[0]]
        for f in range(1, 41):
            row[f'ax_{f}'] = prof_x[f]; row[f'ay_{f}'] = prof_y[f]
        rows.append(row)
    return pd.DataFrame(rows)

def blob_features(images):
    rows = []
    for b in images:
        arr = load_arr(b); row = {}
        for sigma in [1.0, 2.0]:
            sm = gaussian_filter(arr, sigma); mx = maximum_filter(sm, size=9)
            peaks = (sm == mx); vals = sm[peaks]
            for q in [70, 80, 90, 95]:
                thr = np.percentile(sm, q); sel = vals[vals > thr]
                row[f'blob_s{sigma}_n{q}'] = len(sel)
                row[f'blob_s{sigma}_mean{q}'] = sel.mean() if len(sel) else 0
            thr = np.percentile(sm, 90)
            ys, xs = np.where(peaks & (sm > thr))
            row[f'blob_s{sigma}_n90b'] = len(xs)
            if len(xs) > 3:
                pts = np.stack([xs, ys], axis=1).astype(float)[:200]
                d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2))
                np.fill_diagonal(d, np.inf); nn = d.min(axis=1)
                row[f'blob_s{sigma}_nn_mean'] = nn.mean(); row[f'blob_s{sigma}_nn_med'] = np.median(nn)
                row[f'blob_s{sigma}_nn_std'] = nn.std()
            else:
                row[f'blob_s{sigma}_nn_mean'] = row[f'blob_s{sigma}_nn_med'] = row[f'blob_s{sigma}_nn_std'] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- FFT templates
R_HEX = np.arange(1.30, 7.601, 0.01)
F_SQ = np.arange(1.10, 5.601, 0.01)

def template_offsets(kind, pattern='all'):
    offs = []
    if kind == 'hex':
        for m in range(-7, 8):
            for n in range(-7, 8):
                if m == 0 and n == 0: continue
                x = m * 0.5 + n * (-0.5); y = (m + n) * 0.8660254; r = np.hypot(x, y)
                if r <= 6.01: offs.append((x, y, r))
    else:
        for m in range(-9, 10):
            for n in range(-9, 10):
                if m == 0 and n == 0: continue
                r = np.hypot(m, n)
                if r > 8.01: continue
                if pattern == 'centered' and (m + n) % 2 != 0: continue
                if pattern == 'meven' and m % 2 != 0: continue
                if pattern == 'neven' and n % 2 != 0: continue
                offs.append((m, n, r))
    return np.array(offs, float)

def template_curve(mag_t, offs, grid, thr):
    out = np.empty(len(grid))
    for gi, g in enumerate(grid):
        pts = offs[:, :2] * g; rad = offs[:, 2] * g; keep = rad <= 36
        vals = map_coordinates(mag_t, [pts[keep, 1] + 128, pts[keep, 0] + 128],
                               order=1, mode='constant', cval=-0.5)
        w = np.exp(-rad[keep] / 18.0)
        out[gi] = (w * (vals - thr)).sum() / w.sum()
    return out

def axis_curve(mag_t, grid, axis, thr):
    out = np.empty(len(grid)); ms = np.arange(1, 13)
    for gi, g in enumerate(grid):
        pos = ms * g; keep = pos <= 36; pos = pos[keep]
        if axis == 'x':
            vals = map_coordinates(mag_t, [np.full_like(pos, 128.0), pos + 128], order=1, mode='constant', cval=-0.5)
            vals2 = map_coordinates(mag_t, [np.full_like(pos, 128.0), -pos + 128], order=1, mode='constant', cval=-0.5)
        else:
            vals = map_coordinates(mag_t, [pos + 128, np.full_like(pos, 128.0)], order=1, mode='constant', cval=-0.5)
            vals2 = map_coordinates(mag_t, [-pos + 128, np.full_like(pos, 128.0)], order=1, mode='constant', cval=-0.5)
        v = (vals + vals2) / 2; w = np.exp(-pos / 18.0)
        out[gi] = (w * (v - thr)).sum() / w.sum()
    return out

def harmonic_profile_curve(profile, grid):
    ms = np.arange(1, 13); out = np.empty(len(grid)); xs = np.arange(-64, 65)
    for gi, g in enumerate(grid):
        pos = ms * g; keep = pos <= 36; pos = pos[keep]
        vals = (np.interp(pos, xs, profile) + np.interp(-pos, xs, profile)) / 2
        w = np.exp(-pos / 18.0)
        out[gi] = (w * vals).sum() / w.sum()
    return out

def all_curves(images):
    """Returns dict of score-curve arrays for every template variant used."""
    hex_off = template_offsets('hex'); sq_off = template_offsets('square')
    ext_off = {p: template_offsets('square', p) for p in ['all', 'centered', 'meven', 'neven']}
    store = {k: [] for k in ['hex', 'sq', 'ax', 'ay', 'rhex', 'rsq', 'rax', 'ray',
                             'px', 'py', 'pxr', 'pyr',
                             'ext_all', 'ext_centered', 'ext_meven', 'ext_neven']}
    for b in images:
        arr = load_arr(b); mag = fft_mag(arr)
        ml = mag_logsub(mag); mr = mag_ratio(mag)
        store['hex'].append(template_curve(ml, hex_off, R_HEX, 0.8))
        store['sq'].append(template_curve(ml, sq_off, F_SQ, 0.8))
        store['ax'].append(axis_curve(ml, F_SQ, 'x', 0.8))
        store['ay'].append(axis_curve(ml, F_SQ, 'y', 0.8))
        store['rhex'].append(template_curve(mr, hex_off, R_HEX, 0.5))
        store['rsq'].append(template_curve(mr, sq_off, F_SQ, 0.5))
        store['rax'].append(axis_curve(mr, F_SQ, 'x', 0.5))
        store['ray'].append(axis_curve(mr, F_SQ, 'y', 0.5))
        for M, kx, ky in [(ml, 'px', 'py'), (mr, 'pxr', 'pyr')]:
            colprof = M[128 - 40:128 + 41, 128 - 64:128 + 65].mean(axis=0)
            rowprof = M[128 - 64:128 + 65, 128 - 40:128 + 41].mean(axis=1)
            store[kx].append(harmonic_profile_curve(colprof, F_SQ))
            store[ky].append(harmonic_profile_curve(rowprof, F_SQ))
        for p, offs in ext_off.items():
            store[f'ext_{p}'].append(template_curve(mr, offs, F_SQ, 0.5))
    return {k: np.array(v, dtype=np.float32) for k, v in store.items()}

def curve_feats(S, grid, const, prefix, prior, local_maxima=False):
    idx = np.argmax(S, axis=1); fbest = grid[idx]; sbest = S[np.arange(len(S)), idx]
    feats = {f'{prefix}_fbest': fbest, f'{prefix}_sbest': sbest, f'{prefix}_base_a': const / fbest}
    def score_at(freq):
        return np.array([np.interp(freq[i], grid, S[i]) for i in range(len(S))])
    for k in [0.5, 2, 3]:
        feats[f'{prefix}_S_div{k}'] = score_at(fbest / k)
    feats[f'{prefix}_S_prior'] = score_at(const / prior)
    feats[f'{prefix}_S_prior_half'] = score_at(const / (prior / 2))
    feats[f'{prefix}_S_prior_double'] = score_at(const / (prior * 2))
    a_cand = const / grid
    for lam in [0.5, 1, 2, 5, 10, 20]:
        obj = S - lam * (np.log(a_cand)[None, :] - np.log(prior)[:, None]) ** 2
        j = np.argmax(obj, axis=1)
        feats[f'{prefix}_pen{lam}_a'] = a_cand[j]; feats[f'{prefix}_pen{lam}_S'] = S[np.arange(len(S)), j]
    if local_maxima:
        for rank in range(3):
            vals = np.full(len(S), np.nan); sc = np.full(len(S), np.nan)
            for i in range(len(S)):
                s = S[i]
                loc = np.where((s[1:-1] >= s[:-2]) & (s[1:-1] >= s[2:]))[0] + 1
                if len(loc) == 0: continue
                order = loc[np.argsort(s[loc])[::-1]]; picked = []
                for o in order:
                    if all(abs(grid[o] - grid[p]) > 0.25 for p in picked):
                        picked.append(o)
                    if len(picked) > rank: break
                if len(picked) > rank:
                    vals[i] = const / grid[picked[rank]]; sc[i] = s[picked[rank]]
            feats[f'{prefix}_loc{rank}_a'] = vals; feats[f'{prefix}_loc{rank}_S'] = sc
    return pd.DataFrame(feats)

def rect_feats(images, prior, prior_b):
    offs = []
    for m in range(-8, 9):
        for n in range(-8, 9):
            if m == 0 and n == 0: continue
            if np.hypot(m, n) <= 8.01: offs.append((m, n))
    offs = np.array(offs, float)
    deltas = np.arange(-0.70, 0.701, 0.05)
    rows = []
    for i, b in enumerate(images):
        arr = load_arr(b); mr = mag_ratio(fft_mag(arr))
        a_cand = prior[i] * np.exp(deltas); b_cand = prior_b[i] * np.exp(deltas)
        fx = L_SQ / a_cand; fy = L_SQ / b_cand
        S = np.empty((len(deltas), len(deltas)))
        for ia in range(len(deltas)):
            xs = offs[:, 0] * fx[ia]
            for ib in range(len(deltas)):
                ys = offs[:, 1] * fy[ib]
                rad = np.hypot(xs, ys); keep = rad <= 36
                vals = map_coordinates(mr, [ys[keep] + 128, xs[keep] + 128],
                                       order=1, mode='constant', cval=-0.5)
                w = np.exp(-rad[keep] / 18.0)
                S[ia, ib] = (w * (vals - 0.5)).sum() / w.sum()
        row = {}
        for lam in [0, 1, 2, 5, 10]:
            obj = S - lam * (deltas[:, None] ** 2 + deltas[None, :] ** 2)
            ia, ib = np.unravel_index(np.argmax(obj), obj.shape)
            row[f'rect_pen{lam}_a'] = a_cand[ia]; row[f'rect_pen{lam}_b'] = b_cand[ib]
            row[f'rect_pen{lam}_S'] = S[ia, ib]
        row['rect_S_prior'] = S[len(deltas) // 2, len(deltas) // 2]
        row['rect_S_max'] = S.max()
        rows.append(row)
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- kNN features
def knn_transform(parts_tr, parts_te, y_tr, yb_tr, prefix, ks=(3, 5, 10)):
    """parts: list of (X_tr, X_te, ncomp_or_None, weight). Neighbours from train only."""
    Ztr, Zte = [], []
    for (Xtr, ncomp, w), (Xte, _, _) in zip(parts_tr, parts_te):
        if ncomp:
            pca = PCA(n_components=ncomp, random_state=0).fit(Xtr)
            Xtr, Xte = pca.transform(Xtr), pca.transform(Xte)
        sc = StandardScaler().fit(Xtr)
        Ztr.append(sc.transform(Xtr) * w); Zte.append(sc.transform(Xte) * w)
    Ztr = np.hstack(Ztr); Zte = np.hstack(Zte)
    nn = NearestNeighbors(n_neighbors=max(ks)).fit(Ztr)
    d, idx = nn.kneighbors(Zte); wts = 1.0 / (d + 1e-6)
    feats = {}
    for k in ks:
        feats[f'{prefix}_knn{k}'] = (wts[:, :k] * y_tr[idx[:, :k]]).sum(axis=1) / wts[:, :k].sum(axis=1)
    feats[f'{prefix}_knn_b'] = (wts[:, :5] * yb_tr[idx[:, :5]]).sum(axis=1) / wts[:, :5].sum(axis=1)
    feats[f'{prefix}_dist1'] = d[:, 0]
    feats[f'{prefix}_nstd'] = y_tr[idx[:, :5]].std(axis=1)
    return feats

def knn_all(train_ctx, test_ctx, y, yb, folds):
    """OOF kNN features for train; full-train neighbours for test.
    ctx: dict with fft, img, compfrac, compprop arrays and formulas."""
    specs = [
        ('fft', [(train_ctx['fft'], 30, 1.0)], [(test_ctx['fft'], 30, 1.0)]),
        ('img', [(train_ctx['img'], 80, 1.0)], [(test_ctx['img'], 80, 1.0)]),
        ('img30', [(train_ctx['img'], 30, 1.0)], [(test_ctx['img'], 30, 1.0)]),
        ('compfrac', [(train_ctx['compfrac'], None, 1.0)], [(test_ctx['compfrac'], None, 1.0)]),
        ('compprop', [(train_ctx['compprop'], None, 1.0)], [(test_ctx['compprop'], None, 1.0)]),
        ('imgcomp', [(train_ctx['img'], 80, 1.0), (train_ctx['compfrac'], None, 2.0)],
                    [(test_ctx['img'], 80, 1.0), (test_ctx['compfrac'], None, 2.0)]),
        ('imgcomp5', [(train_ctx['img'], 80, 1.0), (train_ctx['compfrac'], None, 5.0)],
                     [(test_ctx['img'], 80, 1.0), (test_ctx['compfrac'], None, 5.0)]),
        ('fftcomp', [(train_ctx['fft'], 30, 1.0), (train_ctx['compfrac'], None, 2.0)],
                    [(test_ctx['fft'], 30, 1.0), (test_ctx['compfrac'], None, 2.0)]),
        ('imgfft', [(train_ctx['img'], 80, 1.0), (train_ctx['fft'], 30, 1.0)],
                   [(test_ctx['img'], 80, 1.0), (test_ctx['fft'], 30, 1.0)]),
    ]
    # names used in exploration: first five go to knn block, last four to 'more' block
    train_feats, test_feats = {}, {}
    for prefix, parts_tr, parts_te in specs:
        # OOF for train
        oof = {}
        for tr, te in folds:
            ptr = [(X[tr], n, w) for X, n, w in parts_tr]
            pte = [(X[te], n, w) for X, n, w in parts_tr]
            f = knn_transform(ptr, pte, y[tr], yb[tr], prefix)
            for k, v in f.items():
                oof.setdefault(k, np.zeros(len(y)))[te] = v
        train_feats.update(oof)
        test_feats.update(knn_transform(parts_tr, parts_te, y, yb, prefix))
    # same-formula stats
    for ctx, feats, is_train in [(train_ctx, train_feats, True), (test_ctx, test_feats, False)]:
        mean = np.full(len(ctx['formulas']), np.nan)
        count = np.zeros(len(ctx['formulas'])); std = np.full(len(ctx['formulas']), np.nan)
        if is_train:
            for tr, te in folds:
                g = pd.DataFrame({'f': train_ctx['formulas'][tr], 'a': y[tr]}).groupby('f')['a'].agg(['mean', 'count', 'std'])
                for i in te:
                    f = train_ctx['formulas'][i]
                    if f in g.index:
                        mean[i] = g.loc[f, 'mean']; count[i] = g.loc[f, 'count']; std[i] = g.loc[f, 'std']
        else:
            g = pd.DataFrame({'f': train_ctx['formulas'], 'a': y}).groupby('f')['a'].agg(['mean', 'count', 'std'])
            for i, f in enumerate(ctx['formulas']):
                if f in g.index:
                    mean[i] = g.loc[f, 'mean']; count[i] = g.loc[f, 'count']; std[i] = g.loc[f, 'std']
        feats['same_formula_mean_a'] = mean; feats['same_formula_count'] = count; feats['same_formula_std'] = std
    knn_cols = [c for c in train_feats if c.split('_')[0] in ('fft', 'img', 'img30', 'compfrac', 'compprop', 'same')]
    more_cols = [c for c in train_feats if c not in knn_cols]
    return (pd.DataFrame({c: train_feats[c] for c in knn_cols}),
            pd.DataFrame({c: test_feats[c] for c in knn_cols}),
            pd.DataFrame({c: train_feats[c] for c in more_cols}),
            pd.DataFrame({c: test_feats[c] for c in more_cols}))

# ---------------------------------------------------------------- models
def hgb_reg(**kw):
    return HistGradientBoostingRegressor(
        max_iter=kw.get('max_iter', 350), learning_rate=kw.get('lr', 0.06),
        max_leaf_nodes=kw.get('leaves', 31), min_samples_leaf=kw.get('min_leaf', 10),
        l2_regularization=1.0, random_state=kw.get('seed', 0))

def gamma_class(gamma):
    return np.where((gamma >= 115) | (gamma <= 65), 0, np.where(gamma == 90, 1, 2))

def prior_models(X_tr, X_te, df_tr, folds):
    """Global prior (a, b, gamma class) OOF for train + full-train for test."""
    gtrue = gamma_class(df_tr['gamma'].values)
    oof = {}; test_pred = {}
    for target in ['a', 'b']:
        y = df_tr[target].values; pred = np.zeros(len(y))
        for tr, te in folds:
            m = hgb_reg(); m.fit(X_tr[tr], y[tr]); pred[te] = m.predict(X_tr[te])
        oof[target] = pred
        m = hgb_reg(); m.fit(X_tr, y); test_pred[target] = m.predict(X_te)
    pred = np.zeros(len(df_tr), int); proba = np.zeros((len(df_tr), 3))
    for tr, te in folds:
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, random_state=0)
        m.fit(X_tr[tr], gtrue[tr]); pred[te] = m.predict(X_tr[te]); proba[te] = m.predict_proba(X_tr[te])
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, random_state=0)
    m.fit(X_tr, gtrue)
    test_gpred = m.predict(X_te); test_gproba = m.predict_proba(X_te)
    return oof, proba, pred, test_pred, test_gproba, test_gpred, gtrue

def prior2_models(X_tr, X_te, df_tr, gtrue, gpred_tr, gpred_te, folds):
    """Separate-by-gamma-class log-target prior."""
    oof = {}; test_pred = {}
    for target in ['a', 'b']:
        y = np.log(df_tr[target].values); pred = np.zeros(len(y))
        for tr, te in folds:
            for cls in [0, 1, 2]:
                trc = tr[gtrue[tr] == cls]; tec = te[gpred_tr[te] == cls]
                if len(tec) == 0: continue
                src = tr if len(trc) < 200 else trc
                m = hgb_reg(); m.fit(X_tr[src], y[src]); pred[tec] = m.predict(X_tr[tec])
        oof[target] = np.exp(pred)
        tp = np.zeros(len(X_te))
        for cls in [0, 1, 2]:
            trc = np.where(gtrue == cls)[0]; tec = np.where(gpred_te == cls)[0]
            if len(tec) == 0: continue
            src = np.arange(len(df_tr)) if len(trc) < 200 else trc
            m = hgb_reg(); m.fit(X_tr[src], y[src]); tp[tec] = m.predict(X_te[tec])
        test_pred[target] = np.exp(tp)
    return oof, test_pred

def separate_stacker(X_tr, X_te, y, gtrue, gpred_te, log=False, **kw):
    yt = np.log(y) if log else y
    pred = np.zeros(len(X_te))
    for cls in [0, 1, 2]:
        trc = np.where(gtrue == cls)[0]; tec = np.where(gpred_te == cls)[0]
        if len(tec) == 0: continue
        src = np.arange(len(y)) if len(trc) < 200 else trc
        m = hgb_reg(**kw); m.fit(X_tr[src], yt[src]); pred[tec] = m.predict(X_te[tec])
    return np.exp(pred) if log else pred


# ---------------------------------------------------------------- phase 2
def _curve_derived(S, a_grid, prefix, prior):
    order = np.argsort(a_grid); a = a_grid[order]; S = S[:, order].astype(float)
    la = np.log(a); lp = np.log(prior); res = {}
    for T in [0.005, 0.01, 0.02, 0.04]:
        w = np.exp((S - S.max(1, keepdims=True)) / T); w /= w.sum(1, keepdims=True)
        mu = (w * la).sum(1); var = (w * (la - mu[:, None]) ** 2).sum(1)
        res[f'{prefix}_soft{T}_logmean'] = mu
        res[f'{prefix}_soft{T}_logstd'] = np.sqrt(var)
        res[f'{prefix}_soft{T}_entropy'] = -(w * np.log(w + 1e-12)).sum(1)
        res[f'{prefix}_soft{T}_logmean_minus_prior'] = mu - lp
    for mult in [0.5, 0.667, 0.707, 0.8, 1.0, 1.25, 1.414, 1.5, 2.0]:
        res[f'{prefix}_S_at_priorx{mult}'] = np.array(
            [np.interp(lp[i] + np.log(mult), la, S[i]) for i in range(len(S))])
    base = res[f'{prefix}_S_at_priorx1.0']
    for mult in [0.5, 0.667, 0.707, 1.414, 1.5, 2.0]:
        res[f'{prefix}_Sdiff_priorx{mult}'] = res[f'{prefix}_S_at_priorx{mult}'] - base
    n, m = S.shape
    pad = np.pad(S, ((0, 0), (3, 3)), constant_values=-9)
    ismax = np.ones_like(S, dtype=bool)
    for sh in range(1, 4):
        ismax &= S >= pad[:, 3-sh:3-sh+m]; ismax &= S >= pad[:, 3+sh:3+sh+m]
    idx = np.argsort(-np.where(ismax, S, -9), axis=1)[:, :5]
    for k in range(5):
        res[f'{prefix}_cand{k}_loga'] = la[idx[:, k]]
        res[f'{prefix}_cand{k}_logratio_prior'] = la[idx[:, k]] - lp
        res[f'{prefix}_cand{k}_S'] = S[np.arange(n), idx[:, k]]
    res[f'{prefix}_cand_Sgap01'] = res[f'{prefix}_cand0_S'] - res[f'{prefix}_cand1_S']
    res[f'{prefix}_n_localmax'] = ismax.sum(1).astype(float)
    return res

def derived_feats(curves, prior, prior_b):
    out = {}
    out.update(_curve_derived(curves['hex'], C_HEX / R_HEX, 'curve_hex', prior))
    out.update(_curve_derived(curves['sq'], L_SQ / F_SQ, 'curve_sq', prior))
    out.update(_curve_derived(curves['ax'], L_SQ / F_SQ, 'curve_ax', prior))
    out.update(_curve_derived(curves['ay'], L_SQ / F_SQ, 'curve_ay', prior_b))
    out.update(_curve_derived(curves['rhex'], C_HEX / R_HEX, 'rcurve_hex', prior))
    out.update(_curve_derived(curves['rsq'], L_SQ / F_SQ, 'rcurve_sq', prior))
    out.update(_curve_derived(curves['px'], L_SQ / F_SQ, 'curve_px', prior))
    out.update(_curve_derived(curves['py'], L_SQ / F_SQ, 'curve_py', prior_b))
    for p in ['all', 'centered', 'meven', 'neven']:
        out.update(_curve_derived(curves[f'ext_{p}'], L_SQ / F_SQ, f'curve_ext_{p}', prior))
    out['log_prior_b_over_a'] = np.log(prior_b / prior)
    out['log_prior_a'] = np.log(prior)
    return pd.DataFrame(out)

def pca_feats(fft_tr, thumb_tr, fft_te, thumb_te):
    def block(A_tr, A_te, nc):
        p = PCA(n_components=nc, random_state=0)
        return p.fit_transform(A_tr.reshape(len(A_tr), -1).astype(np.float32)), \
               p.transform(A_te.reshape(len(A_te), -1).astype(np.float32))
    parts_tr, parts_te = [], []
    z_tr, z_te = block(fft_tr, fft_te, 120); parts_tr.append(z_tr); parts_te.append(z_te)
    z_tr, z_te = block(fft_tr[:, 16:49, 16:49], fft_te[:, 16:49, 16:49], 80)
    parts_tr.append(z_tr); parts_te.append(z_te)
    z_tr, z_te = block(thumb_tr, thumb_te, 80); parts_tr.append(z_tr); parts_te.append(z_te)
    return np.hstack(parts_tr), np.hstack(parts_te)

def et_reg(seed=0, **kw):
    return ExtraTreesRegressor(n_estimators=kw.get('n', 500),
        min_samples_leaf=kw.get('min_leaf', 2), max_features=kw.get('mf', 0.4),
        n_jobs=4, random_state=seed)

def lgb_reg(seed=0, **kw):
    return lgb.LGBMRegressor(objective=kw.get('objective', 'regression'),
        n_estimators=500, learning_rate=0.05, num_leaves=kw.get('leaves', 31),
        min_child_samples=kw.get('min_leaf', 10), reg_lambda=1.0,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.6,
        random_state=seed, n_jobs=4, verbose=-1)

def separate_predict(X_tr, X_te, y, gtrue, gpred_te, make_model, log=True, sample_weight=None):
    yt = np.log(y) if log else y
    pred = np.zeros(len(X_te))
    for cls in [0, 1, 2]:
        trc = np.where(gtrue == cls)[0]; tec = np.where(gpred_te == cls)[0]
        if len(tec) == 0: continue
        src = np.arange(len(y)) if len(trc) < 200 else trc
        m = make_model()
        if sample_weight is not None:
            m.fit(X_tr[src], yt[src], sample_weight=sample_weight[src])
        else:
            m.fit(X_tr[src], yt[src])
        pred[tec] = m.predict(X_te[tec])
    return np.exp(pred) if log else pred

# ---------------------------------------------------------------- main

def extract_cached(df, images, elements, prefix):
    import pickle
    cache_file = prefix + '_blocks.pkl'
    if os.path.exists(cache_file):
        log("using cached feature blocks", cache_file)
        with open(cache_file, 'rb') as f:
            return pickle.load(f)
    blocks = extract_blocks(df, images, elements)
    with open(cache_file, 'wb') as f:
        pickle.dump(blocks, f)
    return blocks

def extract_blocks(df, images, elements):
    log("composition features")
    comp = comp_features(df['formula'].values, elements)
    log("image features")
    img, fft_thumb, img_thumb = image_features(images)
    log("axis features")
    axis = axis_features(images)
    log("blob features")
    blob = blob_features(images)
    log("FFT template curves (this takes a few minutes)")
    curves = all_curves(images)
    return comp, img, axis, blob, curves, fft_thumb, img_thumb

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--outdir', default='.')
    ap.add_argument('--cache-dir', default='.')
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True); os.makedirs(args.cache_dir, exist_ok=True)
    train_path = os.path.join(args.cache_dir, 'train.parquet')
    test_path = os.path.join(args.cache_dir, 'test.parquet')
    download(HF_TRAIN, train_path); download(HF_TEST, test_path)
    df_tr, img_tr = load_split(train_path, is_train=True)
    df_te, img_te = load_split(test_path, is_train=False)
    log(f"train {len(df_tr)} rows, test {len(df_te)} rows (test inputs only)")
    elements = sorted({el for f in df_tr['formula'] for el in re.findall(r'[A-Z][a-z]?', f)})
    comp_tr, imgf_tr, axis_tr, blob_tr, curves_tr, fft_tr, thumb_tr = extract_cached(df_tr, img_tr, elements, os.path.join(args.cache_dir, 'train'))
    comp_te, imgf_te, axis_te, blob_te, curves_te, fft_te, thumb_te = extract_cached(df_te, img_te, elements, os.path.join(args.cache_dir, 'test'))
    comp_te = comp_te.reindex(columns=comp_tr.columns, fill_value=0)

    folds_prior = list(KFold(5, shuffle=True, random_state=0).split(np.zeros(len(df_tr))))
    folds_knn = list(KFold(5, shuffle=True, random_state=1).split(np.zeros(len(df_tr))))

    log("prior models (OOF + full-train)")
    axis_cols = [c for c in axis_tr.columns if c.startswith(('ax_', 'ay_', 'fx', 'fy', 'sx', 'sy'))]
    Xp_tr = np.hstack([comp_tr.values, imgf_tr.values, axis_tr[axis_cols].values]).astype(float)
    Xp_te = np.hstack([comp_te.values, imgf_te.values, axis_te[axis_cols].values]).astype(float)
    import pickle as _pickle
    _prior_cache = os.path.join(args.cache_dir, 'prior_cache.pkl')
    if os.path.exists(_prior_cache):
        log("using cached prior models", _prior_cache)
        with open(_prior_cache, 'rb') as _f:
            oof, gproba_tr, gpred_tr, prior_te, gproba_te, gpred_te, gtrue, oof2, prior2_te = _pickle.load(_f)
    else:
        oof, gproba_tr, gpred_tr, prior_te, gproba_te, gpred_te, gtrue = prior_models(Xp_tr, Xp_te, df_tr, folds_prior)
    prior_tr, priorb_tr = oof['a'], oof['b']
    Xp2_tr = np.hstack([Xp_tr, blob_tr.values]).astype(float)
    Xp2_te = np.hstack([Xp_te, blob_te.values]).astype(float)
    if not os.path.exists(_prior_cache):
        oof2, prior2_te = prior2_models(Xp2_tr, Xp2_te, df_tr, gtrue, gpred_tr, gpred_te, folds_prior)
        with open(_prior_cache, 'wb') as _f:
            _pickle.dump((oof, gproba_tr, gpred_tr, prior_te, gproba_te, gpred_te, gtrue, oof2, prior2_te), _f)

    log("kNN features")
    frac_cols = [c for c in comp_tr.columns if c.startswith('frac_') and len(c) < 12]
    prop_cols = [c for c in comp_tr.columns if c.endswith('_wmean')]
    def prop_matrix(comp):
        pv = comp[prop_cols].values.astype(float)
        med = np.nanmedian(pv, axis=0); med = np.where(np.isnan(med), 0, med)
        return np.where(np.isnan(pv), med, pv)
    ctx_tr = {'fft': fft_tr.reshape(len(df_tr), -1).astype(float),
              'img': thumb_tr.reshape(len(df_tr), -1).astype(float),
              'compfrac': comp_tr[frac_cols].values.astype(float),
              'compprop': prop_matrix(comp_tr), 'formulas': df_tr['formula'].values}
    ctx_te = {'fft': fft_te.reshape(len(df_te), -1).astype(float),
              'img': thumb_te.reshape(len(df_te), -1).astype(float),
              'compfrac': comp_te[frac_cols].values.astype(float),
              'compprop': prop_matrix(comp_te), 'formulas': df_te['formula'].values}
    knn_tr, knn_te, more_tr, more_te = knn_all(ctx_tr, ctx_te, df_tr['a'].values, df_tr['b'].values, folds_knn)
    more_tr = pd.concat([more_tr, stoich_features(df_tr['formula'].values)], axis=1)
    more_te = pd.concat([more_te, stoich_features(df_te['formula'].values)], axis=1)

    log("template / projection / extinction / rect features")
    def assemble(curves, prior, prior_b, gproba):
        tf = pd.concat([
            curve_feats(curves['hex'], R_HEX, C_HEX, 'hex', prior, local_maxima=True),
            curve_feats(curves['sq'], F_SQ, L_SQ, 'sq', prior, local_maxima=True),
            curve_feats(curves['ax'], F_SQ, L_SQ, 'ax', prior, local_maxima=True),
            curve_feats(curves['ay'], F_SQ, L_SQ, 'ay', prior_b, local_maxima=True)], axis=1)
        tf['prior_a'] = prior; tf['prior_b'] = prior_b
        for k in range(3):
            tf[f'gproba{k}'] = gproba[:, k]
        pf = pd.concat([
            curve_feats(curves['px'], F_SQ, L_SQ, 'px', prior),
            curve_feats(curves['py'], F_SQ, L_SQ, 'py', prior_b),
            curve_feats(curves['pxr'], F_SQ, L_SQ, 'pxr', prior),
            curve_feats(curves['pyr'], F_SQ, L_SQ, 'pyr', prior_b)], axis=1)
        rf = pd.concat([
            curve_feats(curves['rhex'], R_HEX, C_HEX, 'rhex', prior),
            curve_feats(curves['rsq'], F_SQ, L_SQ, 'rsq', prior),
            curve_feats(curves['rax'], F_SQ, L_SQ, 'rax', prior),
            curve_feats(curves['ray'], F_SQ, L_SQ, 'ray', prior_b)], axis=1)
        ext = pd.concat([
            curve_feats(curves[f'ext_{p}'], F_SQ, L_SQ, f'ext_{p}', prior)
            for p in ['all', 'centered', 'meven', 'neven']], axis=1)
        return tf, pf, rf, ext
    tf_tr, pf_tr, rf_tr, ext_tr = assemble(curves_tr, prior_tr, priorb_tr, gproba_tr)
    tf_te, pf_te, rf_te, ext_te = assemble(curves_te, prior_te['a'], prior_te['b'], gproba_te)
    rect_tr = rect_feats(img_tr, prior_tr, priorb_tr)
    rect_te = rect_feats(img_te, prior_te['a'], prior_te['b'])

    def ratio_block(prior, prior_b, rect, knn, prior2):
        return pd.DataFrame({
            'prior_b_over_a': prior_b / prior, 'prior_log_ratio': np.log(prior_b / prior),
            'rect_pen5_ratio': rect.rect_pen5_b / rect.rect_pen5_a,
            'rect_pen2_ratio': rect.rect_pen2_b / rect.rect_pen2_a,
            'rect_pen10_ratio': rect.rect_pen10_b / rect.rect_pen10_a,
            'knn_img_b_over_a': knn.img_knn_b / knn.img_knn5,
            'knn_fft_b_over_a': knn.fft_knn_b / knn.fft_knn5,
            'prior2_a': prior2['a'], 'prior2_b': prior2['b'],
            'prior2_ratio': prior2['b'] / prior2['a']})
    ratio_tr = ratio_block(prior_tr, priorb_tr, rect_tr, knn_tr, oof2)
    ratio_te = ratio_block(prior_te['a'], prior_te['b'], rect_te, knn_te, prior2_te)

    base_tr = [comp_tr, imgf_tr, tf_tr, pf_tr, knn_tr, rf_tr, blob_tr, more_tr]
    base_te = [comp_te, imgf_te, tf_te, pf_te, knn_te, rf_te, blob_te, more_te]
    X_base_tr = np.hstack([d.values for d in base_tr]).astype(float)
    X_base_te = np.hstack([d.values for d in base_te]).astype(float)
    X_rect_tr = np.hstack([X_base_tr, rect_tr.values]).astype(float)
    X_rect_te = np.hstack([X_base_te, rect_te.values]).astype(float)
    X_full_tr = np.hstack([X_rect_tr, ext_tr.values, ratio_tr.values]).astype(float)
    X_full_te = np.hstack([X_rect_te, ext_te.values, ratio_te.values]).astype(float)
    log("feature shapes", X_base_tr.shape, X_rect_tr.shape, X_full_tr.shape)

    y = df_tr['a'].values
    log("phase-2 derived + PCA features")
    der_tr = derived_feats(curves_tr, prior_tr, priorb_tr)
    der_te = derived_feats(curves_te, prior_te['a'], prior_te['b'])
    der_te = der_te.reindex(columns=der_tr.columns, fill_value=0)
    pca_tr, pca_te = pca_feats(fft_tr, thumb_tr, fft_te, thumb_te)
    X_der_tr = np.hstack([X_full_tr, der_tr.values]).astype(float)
    X_der_te = np.hstack([X_full_te, der_te.values]).astype(float)
    X_dp_tr = np.hstack([X_der_tr, pca_tr]).astype(float)
    X_dp_te = np.hstack([X_der_te, pca_te]).astype(float)
    log("derived shapes", X_der_tr.shape, X_dp_tr.shape)

    # Member families chosen by train CV (phase 2): ExtraTrees log-target
    # stackers are the strongest single models (CV MAE ~0.099); gradient
    # boosting members add diversity. Blend = 0.6*median(ET family) +
    # 0.4*median(boosting family), CV MAE 0.0973 (5-fold, seed 1).
    et_members = [
        ("et log seed0", X_full_tr, X_full_te, lambda: et_reg(0), True, None),
        ("et log seed1", X_full_tr, X_full_te, lambda: et_reg(1), True, None),
        ("et log seed2", X_full_tr, X_full_te, lambda: et_reg(2), True, None),
        ("et log minleaf1", X_full_tr, X_full_te, lambda: et_reg(0, min_leaf=1), True, None),
        ("et log mf0.6", X_full_tr, X_full_te, lambda: et_reg(0, mf=0.6), True, None),
        ("et log mf0.6 seed1", X_full_tr, X_full_te, lambda: et_reg(1, mf=0.6), True, None),
        ("et log derived+pca", X_dp_tr, X_dp_te, lambda: et_reg(0), True, None),
        ("rf log", X_full_tr, X_full_te,
         lambda: RandomForestRegressor(n_estimators=500, min_samples_leaf=2,
                                       max_features=0.4, n_jobs=4, random_state=0), True, None),
    ]
    boost_members = [
        ("hgb plain base", X_base_tr, X_base_te, lambda: hgb_reg(), False, None),
        ("hgb log base", X_base_tr, X_base_te, lambda: hgb_reg(), True, None),
        ("hgb log rect", X_rect_tr, X_rect_te, lambda: hgb_reg(), True, None),
        ("hgb log full", X_full_tr, X_full_te, lambda: hgb_reg(), True, None),
        ("hgb plain full", X_full_tr, X_full_te, lambda: hgb_reg(), False, None),
        ("hgb log leaves63 full", X_full_tr, X_full_te, lambda: hgb_reg(leaves=63), True, None),
        ("lgb log full", X_full_tr, X_full_te, lambda: lgb_reg(0), True, None),
        ("lgb log w=a full", X_full_tr, X_full_te, lambda: lgb_reg(0), True, y),
        ("lgb log derived+pca", X_dp_tr, X_dp_te, lambda: lgb_reg(0), True, None),
        ("lgb log w=a derived+pca", X_dp_tr, X_dp_te, lambda: lgb_reg(0), True, y),
    ]
    def run_family(members):
        preds = []
        for name, Xtr, Xte, mk, log_target, w in members:
            log("training member:", name)
            p = separate_predict(Xtr, Xte, y, gtrue, gpred_te, mk,
                                 log=log_target, sample_weight=w)
            log(name, "pred mean %.3f median %.3f" % (p.mean(), np.median(p)))
            preds.append(p)
        return np.array(preds)
    et_preds = run_family(et_members)
    boost_preds = run_family(boost_members)
    np.savez(os.path.join(args.outdir, 'member_test_preds.npz'),
             et=et_preds, boost=boost_preds)
    pred = 0.6 * np.median(et_preds, axis=0) + 0.4 * np.median(boost_preds, axis=0)
    out = pd.DataFrame({'id': df_te['id'].values, 'prediction': pred})
    csv_path = os.path.join(args.outdir, 'AI-AtomGen-stem_a-c2db-test-mae.csv')
    out.to_csv(csv_path, index=False)
    zip_path = csv_path + '.zip'
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(csv_path, arcname=os.path.basename(csv_path))
    log(f"wrote {csv_path} and {zip_path} ({len(out)} rows)")

if __name__ == '__main__':
    main()
