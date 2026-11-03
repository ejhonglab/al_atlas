"""Read Amira (AmiraMesh) label fields, e.g. a ``.labels.am`` exported by Amira."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np


@dataclass
class Labels:
    labels: np.ndarray  # (Z, Y, X) uint8, value = index into ``names``
    names: list[str]  # names[0] is normally "Exterior"
    colors: list[tuple[float, float, float] | None]
    spacing: tuple[float, float, float]  # (z, y, x) um
    origin: tuple[float, float, float]  # (z, y, x) um, center of voxel 0


def _rle_decode(buf: bytes, n: int) -> np.ndarray:
    """HxByteRLE: a control byte c < 0x80 repeats the next byte c times; otherwise
    the next c & 0x7F bytes are copied as they are."""
    out = np.empty(n, np.uint8)
    src = np.frombuffer(buf, np.uint8)
    i = o = 0
    while o < n:
        c = int(src[i])
        if c & 0x80:
            k = c & 0x7F
            out[o: o + k] = src[i + 1: i + 1 + k]
            i += 1 + k
        else:
            out[o: o + c] = src[i + 1]
            i += 2
        o += c & 0x7F
    return out


def _materials(header: str):
    m = re.search(r"Materials \{(.*?)\n    \}", header, re.S)
    names, colors = [], []
    for name, body in re.findall(r"\n        (\S+) \{(.*?)\n        \}", m.group(1), re.S):
        names.append(name)
        c = re.search(r"\bColor ([\d.eE+-]+) ([\d.eE+-]+) ([\d.eE+-]+)", body)
        colors.append(tuple(float(x) for x in c.groups()) if c else None)
    return names, colors


def read_labels(path) -> Labels:
    raw = open(path, "rb").read()
    split = raw.index(b"# Data section follows")
    header = raw[:split].decode("latin1")
    if "BINARY-LITTLE-ENDIAN" not in header:
        raise NotImplementedError("only binary little-endian AmiraMesh files")
    nx, ny, nz = map(int, re.search(r"define Lattice (\d+) (\d+) (\d+)", header).groups())
    x0, x1, y0, y1, z0, z1 = map(float, re.search(r"\n    BoundingBox ([^,\n]+)", header).group(1).split())
    enc = re.search(r"Lattice \{ byte \w+ \} @1(?:\((\w+),(\d+)\))?", header)
    start = raw.index(b"\n@1\n", split) + 4
    n = nx * ny * nz
    if enc.group(1) == "HxByteRLE":
        data = _rle_decode(raw[start: start + int(enc.group(2))], n)
    elif enc.group(1) is None:
        data = np.frombuffer(raw, np.uint8, n, start)
    else:
        raise NotImplementedError(enc.group(1))
    names, colors = _materials(header)
    # The bounding box spans voxel centers.
    spacing = tuple((b - a) / (k - 1) for a, b, k in ((z0, z1, nz), (y0, y1, ny), (x0, x1, nx)))
    return Labels(data.reshape(nz, ny, nx), names, colors, spacing, (z0, y0, x0))
