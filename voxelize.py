"""Fill closed triangle meshes into voxel masks, by casting one ray along x through
each (z, y) row of voxel centers and filling between pairs of crossings."""
from __future__ import annotations

import numba
import numpy as np

# Keeps rays off exact vertices/edges, where a crossing could be counted twice.
_JITTER = (1.234567e-4, 2.345678e-4)


@numba.njit(cache=True)
def _crossings(v, f, ny, nz, count_only, rows, xs):
    n = 0
    for t in range(f.shape[0]):
        a, b, c = v[f[t, 0]], v[f[t, 1]], v[f[t, 2]]
        y0 = max(0, int(np.ceil(min(a[1], b[1], c[1]))))
        y1 = min(ny - 1, int(np.floor(max(a[1], b[1], c[1]))))
        z0 = max(0, int(np.ceil(min(a[2], b[2], c[2]))))
        z1 = min(nz - 1, int(np.floor(max(a[2], b[2], c[2]))))
        d = (b[1] - a[1]) * (c[2] - a[2]) - (c[1] - a[1]) * (b[2] - a[2])
        if d == 0:
            continue
        for z in range(z0, z1 + 1):
            pz = z + _JITTER[1]
            for y in range(y0, y1 + 1):
                py = y + _JITTER[0]
                u = ((b[1] - py) * (c[2] - pz) - (c[1] - py) * (b[2] - pz)) / d
                w = ((c[1] - py) * (a[2] - pz) - (a[1] - py) * (c[2] - pz)) / d
                s = 1 - u - w
                if u < 0 or w < 0 or s < 0:
                    continue
                if not count_only:
                    rows[n] = z * ny + y
                    xs[n] = u * a[0] + w * b[0] + s * c[0]
                n += 1
    return n


@numba.njit(cache=True)
def _fill(rows, xs, mask):
    nz, ny, nx = mask.shape
    order = np.argsort(rows * 1e7 + xs)  # rows, then x within a row
    i, n_odd = 0, 0
    while i < order.shape[0]:
        r = rows[order[i]]
        j = i
        while j < order.shape[0] and rows[order[j]] == r:
            j += 1
        if (j - i) % 2:
            n_odd += 1
        z, y = r // ny, r % ny
        for k in range(i, j - 1, 2):
            x0 = max(0, int(np.ceil(xs[order[k]])))
            x1 = min(nx - 1, int(np.floor(xs[order[k + 1]])))
            for x in range(x0, x1 + 1):
                mask[z, y, x] = True
        i = j
    return n_odd


def voxelize(vertices, faces, shape) -> tuple[np.ndarray, int]:
    """vertices: (N, 3) in voxel index units, (x, y, z) order. Returns the (Z, Y, X)
    mask and the number of rays with an odd number of crossings (0 if the mesh is
    closed)."""
    v = np.ascontiguousarray(vertices, np.float64)
    f = np.ascontiguousarray(faces, np.int64)
    nz, ny, nx = shape
    n = _crossings(v, f, ny, nz, True, np.empty(0, np.int64), np.empty(0))
    rows, xs = np.empty(n, np.int64), np.empty(n)
    _crossings(v, f, ny, nz, False, rows, xs)
    mask = np.zeros(shape, bool)
    return mask, _fill(rows, xs, mask)
