"""Streaming loader for the JARVIS-DFT structure archive."""

import json
from io import TextIOWrapper
from zipfile import ZipFile


def entries(source):
    decoder = json.JSONDecoder()
    with (
        ZipFile(source) as archive,
        TextIOWrapper(archive.open("jdft_3d-12-12-2022.json"), encoding="utf-8") as fp,
    ):
        buf = ""
        while True:
            part = fp.read(1 << 20)
            buf += part
            i = 0
            while i < len(buf):
                if buf[i] in " \t\n\r[,":
                    i += 1
                    continue
                if buf[i] == "]":
                    return
                try:
                    row, i = decoder.raw_decode(buf, i)
                except json.JSONDecodeError:
                    if not part:
                        raise
                    break
                a = row["atoms"]
                yield (
                    row["jid"],
                    {
                        k: a[k]
                        for k in ("elements", "coords", "lattice_mat", "cartesian")
                    },
                )
            if not part:
                raise ValueError("incomplete archive")
            buf = buf[i:]
