"""Regenerate the structure-only inputs and train-neighbor IDs from Figshare."""

import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from pymatgen.optimization.neighbors import find_points_in_spheres

SOURCES = (
    (
        "jdft_3d-12-12-2022.json.zip",
        "38521619",
        "d4c64660e9e1fa45c82bd8868a96ec10162195eed69636445972c05550d8d0d6",
    ),
    (
        "X_dft_3d.csv.zip",
        "40389173",
        "401c15119fcaf8e7719f0bb45d45e7b5386fb9ec3d8653a3270d0b5aec2af5d1",
    ),
)


def _sources(raw_dir):
    files = []
    commands = []
    for name, number, digest in SOURCES:
        path = Path(raw_dir) / name
        if not path.is_file():
            commands.append(
                f'curl -fL https://ndownloader.figshare.com/files/{number} -o "{path}"'
            )
            continue
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected SHA-256 for {name}")
        files.append(path)
    if commands:
        raise FileNotFoundError(
            "Create the raw data directory and run:\n" + "\n".join(commands)
        )
    return files


def _structures(path):
    decoder = json.JSONDecoder()
    buf = ""
    with (
        ZipFile(path) as archive,
        io.TextIOWrapper(
            archive.open(archive.namelist()[0]), encoding="utf-8"
        ) as stream,
    ):
        while chunk := stream.read(1 << 20):
            buf += chunk
            i = 0
            while i < len(buf):
                if buf[i] in " \t\n\r,[]":
                    i += 1
                    continue
                try:
                    record, i = decoder.raw_decode(buf, i)
                except json.JSONDecodeError:
                    break
                yield record["jid"], record["atoms"], record["spg_number"]
            buf = buf[i:]
    if buf.strip():
        raise ValueError("Incomplete crystal archive")


def _radial(atoms):
    lattice = np.array(atoms["lattice_mat"], dtype=float)
    x = np.array(atoms["coords"], dtype=float)
    if not atoms["cartesian"]:
        x = x @ lattice
    n = len(x)
    volume = abs(np.linalg.det(lattice)) / n
    radius = min(18.0, max(4.0, (12 * volume) ** (1 / 3)))
    for cutoff in (radius, 1.6 * radius, 2.5 * radius):
        i, j, _, r = find_points_in_spheres(x, x, cutoff, np.ones(3, np.int64), lattice)
        keep = r > 1e-6
        i, j, r = i[keep], j[keep], r[keep]
        counts = np.bincount(i, minlength=n)
        if counts.min() >= 24:
            break
    else:
        raise ValueError("Fewer than 24 periodic neighbors")
    order = np.lexsort((r, i))
    nearest = r[order[(counts.cumsum() - counts)[:, None] + np.arange(24)]]
    # Include all periodic neighbors in the element-sensitive radial moments.
    _, z = np.unique(atoms["elements"], return_inverse=True)
    same = (z[i] == z[j]).astype(float)
    relative = r / nearest[i, 0]
    w1 = np.exp(-6 * (relative - 1))
    w2 = np.exp(-3 * (relative - 1))
    return np.r_[
        volume,
        nearest.mean(0),
        nearest.std(0),
        sum(w1 * same) / n,
        sum(w2 * same) / n,
        sum(w1 * (1 + z[i]) * (1 + z[j])) / n,
    ]


def _encode(crystals, descriptors, ids):
    lookup = {jid: i for i, jid in enumerate(ids)}
    radial = np.empty((len(ids), 52))
    composition = [None] * len(ids)
    info = np.empty((len(ids), 3), dtype=np.int64)
    for jid, atoms, spg in _structures(crystals):
        if jid not in lookup:
            continue
        i = lookup.pop(jid)
        counts = Counter(atoms["elements"])
        factor = math.gcd(*counts.values())
        composition[i] = tuple(sorted((e, n // factor) for e, n in counts.items()))
        info[i] = len(atoms["elements"]), int(spg), len(counts)
        radial[i] = _radial(atoms)
    if lookup:
        raise ValueError(f"Missing {len(lookup)} crystal structures")
    columns = pd.read_csv(descriptors, nrows=0).columns[-273:].tolist()
    if columns[0] != "minimum CN_VoronoiNN" or columns[-1] != "avg ionic char":
        raise ValueError("Unexpected Matminer schema")
    table = pd.read_csv(
        descriptors,
        index_col="jid",
        usecols=["jid", *columns],
        dtype={c: "float32" for c in columns},
    )
    table = table.loc[~table.index.duplicated(), columns].loc[ids]
    # Freeze the reduction order for the float32 training statistics.
    mat = np.ascontiguousarray(table.to_numpy())
    mat[~np.isfinite(mat)] = np.nan
    return radial, mat, composition, info


def _match(train, composition, radial, x):
    groups = defaultdict(list)
    n = len(train)
    for i, key in enumerate(composition[:n]):
        groups[key].append(i)
    distances = np.full(len(composition) - n, np.nan)
    neighbors = [""] * len(distances)
    for q, key in enumerate(composition[n:]):
        if key not in groups:
            continue
        j = np.asarray(groups[key])
        ref = radial[n + q]
        dv = np.abs(np.log(radial[j, 0] / ref[0]))
        dr = np.abs(radial[j, 1:49] - ref[1:49]).mean(axis=1) / ref[1]
        chem = (np.abs(radial[j, 49:] - ref[49:]) / (1 + ref[49:])).mean(axis=1)
        desc = np.abs(x[j, :128] - x[n + q, :128]).mean(axis=1)
        score = dr + dv * 0.12 + chem * 0.03 + np.minimum(desc, 0.2) * 0.007
        distances[q] = score.min()
        tied = j[score <= distances[q] * 1.01 + 1e-8]
        neighbors[q] = "|".join(train[i] for i in tied)
    return distances, neighbors


def regenerate(raw_dir: Path, train: list[str], query: list[str]) -> pd.DataFrame:
    """Rebuild query features using ordered clean train IDs and disjoint query IDs."""
    ids = list(train) + list(query)
    n = len(train)
    if not n or not len(query) or len(ids) != len(set(ids)):
        raise ValueError("Expected nonempty, disjoint ID lists without duplicates")
    radial, mat, composition, info = _encode(*_sources(raw_dir), ids)
    med = np.nanmedian(mat[:n], axis=0)
    sd = np.maximum(np.nanstd(mat[:n], axis=0), 1e-5)
    x = np.clip((np.where(np.isnan(mat), med, mat) - med) / sd, -6, 6)
    dist, neighbors = _match(train, composition, radial, x)
    sites, spg, elements = info[n:].T

    def decimal(col):
        # The original stack reads the shortest round-trip decimal for each float32.
        return x[n:, col].astype(str).astype(np.float64)

    return pd.DataFrame(
        {
            "sites": sites,
            "spg": spg,
            "n_elements": elements,
            "missing": np.isnan(mat[n:, :128]).any(axis=1).astype(int),
            "charge": mat[n:, 270].astype(int),
            "atomic": decimal(137),
            "var_d": radial[n:, 25],
            "mag": decimal(257),
            "pack": decimal(124),
            "d_frac": decimal(268),
            "f_frac": decimal(269),
            "ionic": decimal(271),
            "unit_cell_odd": (np.rint(mat[n:, 137] * sites) % 2).astype(int),
            "seen": np.isfinite(dist).astype(int),
            "dist": dist,
            "neighbors": neighbors,
        },
        index=pd.Index(query, name="jid"),
    )
