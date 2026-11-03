"""Read triangle meshes out of a U3D (ECMA-363) stream, e.g. one embedded in a 3D PDF.

Only handles what static surface exports use: CLOD meshes stored entirely as base
meshes (no progressive resolution updates), group and model nodes, shading modifiers,
lit texture shaders and materials. Block layouts are from ECMA-363 4th edition
(clause 9), and the face decoder follows its reference bitstream reader (Annex A).

Everything before the first compressed value in a block decodes to the raw bytes, so
headers, positions and normals are read directly and only the faces go through the
arithmetic decoder.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

import numba
import numpy as np

_MODIFIER_CHAIN = 0xFFFFFF14
_GROUP_NODE = 0xFFFFFF21
_MODEL_NODE = 0xFFFFFF22
_CLOD_DECL = 0xFFFFFF31
_CLOD_BASE = 0xFFFFFF3B
_CLOD_PROGRESSIVE = 0xFFFFFF3C
_SHADING_MOD = 0xFFFFFF45
_LIT_TEXTURE_SHADER = 0xFFFFFF53
_MATERIAL = 0xFFFFFF54

_STATIC_FULL = 0x400
_MAX_STATIC_RANGE = 0x3FFE


@dataclass
class Mesh:
    name: str  # model node name
    vertices: np.ndarray  # (N, 3) float64, world coordinates
    faces: np.ndarray  # (M, 3) int64
    color: tuple[float, float, float] | None  # material diffuse RGB
    opacity: float | None


def u3d_from_pdf(path) -> bytes:
    """Decoded bytes of the first U3D stream in a PDF."""
    import pikepdf

    with pikepdf.open(path) as pdf:
        for obj in pdf.objects:
            if isinstance(obj, pikepdf.Stream) and obj.get("/Subtype") == "/U3D":
                return obj.read_bytes()
    raise ValueError(f"no U3D stream in {path}")


class _Raw:
    """Reader for the uncompressed prefix of a block (identical to raw bytes)."""

    def __init__(self, b: bytes, off: int = 0):
        self.b, self.o = b, off

    def u32(self):
        (v,) = struct.unpack_from("<I", self.b, self.o)
        self.o += 4
        return v

    def f32(self, n=None):
        k = 1 if n is None else n
        v = np.frombuffer(self.b, "<f4", k, self.o)
        self.o += 4 * k
        return float(v[0]) if n is None else v.astype(np.float64)

    def string(self):
        (n,) = struct.unpack_from("<H", self.b, self.o)
        s = self.b[self.o + 2: self.o + 2 + n].decode("utf-8", "replace")
        self.o += 2 + n
        return s

    def parents(self):
        out = []
        for _ in range(self.u32()):
            name = self.string()
            out.append((name, self.f32(16).reshape(4, 4).T))  # stored column-major
        return out


def _blocks(b: bytes, off: int = 0, end: int | None = None):
    end = len(b) if end is None else end
    while off + 12 <= end:
        t, ds, ms = struct.unpack_from("<III", b, off)
        yield t, b[off + 12: off + 12 + ds]
        off += 12 + ds + (-ds % 4) + ms + (-ms % 4)


def _chain_blocks(body: bytes):
    r = _Raw(body)
    r.string()
    r.u32()  # chain type
    attrs = r.u32()
    if attrs & 1:
        r.o += 16  # bounding sphere
    if attrs & 2:
        r.o += 24  # axis-aligned bounding box
    r.o += -r.o % 4
    r.u32()  # modifier count
    return _blocks(body, r.o)


# --- arithmetic decoder (ECMA-363 Annex A BitStreamRead / ContextManager) ---------

_FAST_NOT_MASK = np.array([0xFFFF, 0x7FFF, 0x3FFF, 0x1FFF, 0x0FFF], np.int64)
_READ_COUNT = np.array([4, 3, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], np.int64)
_HIST_SIZE = 4096


@numba.njit(cache=True, inline="always")
def _bit(words, k):
    return (words[k >> 5] >> (k & 31)) & 1


@numba.njit(cache=True)
def _add_symbol(hist, sym):
    if sym >= _HIST_SIZE:
        return
    sc, cc = hist[0], hist[1]
    if cc[0] >= 0x1FFF:  # halve counts so the histogram keeps adapting
        acc = 0
        for i in range(sc.shape[0] - 1, -1, -1):
            sc[i] >>= 1
            acc += sc[i]
            cc[i] = acc
        sc[0] += 1
        cc[0] += 1
    sc[sym] += 1
    for i in range(sym + 1):
        cc[i] += 1


@numba.njit(cache=True)
def _read_symbol(st, words, hist, kind, total_static):
    """kind 0: uniform over total_static symbols (Context8 / range contexts);
    kind 1: the dynamic histogram ``hist`` (row 0: symbol counts, row 1: count of
    that symbol and all larger ones). st = [bit position, low, high, underflow]."""
    pos, low, high, underflow = st[0], st[1], st[2], st[3]
    code = _bit(words, pos) << 15
    p = pos + 1 + underflow
    for i in range(15):
        code |= _bit(words, p + i) << (14 - i)
    rng = high + 1 - low
    if kind == 0:
        total = total_static
        freq = (total * (1 + code - low) - 1) // rng
        sym = freq + 1
        cum, f = sym - 1, 1
    else:
        sc, cc = hist[0], hist[1]
        total = cc[0]
        freq = (total * (1 + code - low) - 1) // rng
        sym = 0
        if freq != 0 and total >= freq:
            for i in range(sc.shape[0]):
                if cc[0] - cc[i] <= freq:
                    sym = i
                else:
                    break
        cum, f = cc[0] - cc[sym], sc[sym]
    high = low - 1 + rng * (cum + f) // total
    low = low + rng * cum // total
    if kind == 1:
        _add_symbol(hist, sym)
    n = _READ_COUNT[((low >> 12) ^ (high >> 12)) & 0xF]
    low &= _FAST_NOT_MASK[n]
    high &= _FAST_NOT_MASK[n]
    high <<= n
    low <<= n
    high |= (1 << n) - 1
    ml, mh = low & 0x8000, high & 0x8000
    while (ml | mh) == 0 or (ml == 0x8000 and mh == 0x8000):
        low = (low & 0x7FFF) << 1
        high = ((high & 0x7FFF) << 1) | 1
        ml, mh = low & 0x8000, high & 0x8000
        n += 1
    saved_low, saved_high = ml, mh
    if n > 0:
        n += underflow
        underflow = 0
    ml, mh = low & 0x4000, high & 0x4000
    while ml == 0x4000 and mh == 0:
        low = (low & 0x3FFF) << 1
        high = ((high & 0x3FFF) << 1) | 1
        ml, mh = low & 0x4000, high & 0x4000
        underflow += 1
    st[0], st[1], st[2], st[3] = pos + n, low | saved_low, high | saved_high, underflow
    return sym


@numba.njit(cache=True)
def _read_u32(st, words, hist):
    v = 0
    for i in range(4):
        b = _read_symbol(st, words, hist, 0, 256) - 1
        r = 0
        for j in range(8):
            r |= ((b >> j) & 1) << (7 - j)
        v |= r << (8 * i)
    return v


@numba.njit(cache=True)
def _read_range(st, words, hist, r):
    """Compressed U32 with a static range context of size r."""
    if r > _MAX_STATIC_RANGE:
        return _read_u32(st, words, hist)
    return _read_symbol(st, words, hist, 0, r) - 1


@numba.njit(cache=True)
def _decode_faces(words, start_bit, n_faces, counts, exclude_normals, shading_attrs, shading_layers):
    """Base faces: shading ID [cShading], then per corner position, normal, diffuse,
    specular and per-layer texture coord indices, each with a range context."""
    st = np.array([start_bit, 0, 0xFFFF, 0], np.int64)
    hist = np.zeros((2, _HIST_SIZE), np.int64)
    hist[0, 0] = hist[1, 0] = 1  # escape symbol
    faces = np.empty((n_faces, 3), np.int64)
    n_pos, n_norm, n_diff, n_spec, n_tex = counts[0], counts[1], counts[2], counts[3], counts[4]
    for i in range(n_faces):
        sym = _read_symbol(st, words, hist, 1, 0)
        if sym != 0:
            shading = sym - 1
        else:
            shading = _read_u32(st, words, hist)
            _add_symbol(hist, shading + 1)
        if shading >= shading_attrs.shape[0]:
            return faces[:i], -1
        for c in range(3):
            faces[i, c] = _read_range(st, words, hist, n_pos)
            if not exclude_normals:
                _read_range(st, words, hist, n_norm)
            if shading_attrs[shading] & 1:
                _read_range(st, words, hist, n_diff)
            if shading_attrs[shading] & 2:
                _read_range(st, words, hist, n_spec)
            for _ in range(shading_layers[shading]):
                _read_range(st, words, hist, n_tex)
    # The encoder flushes with an uncompressed U32 0, so this checks the whole decode.
    flush = _read_u32(st, words, hist)
    return faces, st[0] if flush == 0 else -2


# --- scene -------------------------------------------------------------------------

def _parse_decl(body):
    r = _Raw(body)
    name = r.string()
    r.u32()  # chain index
    mesh_attrs = r.u32()
    r.o += 4 * 6  # max face/position/normal/diffuse/specular/texcoord counts
    attrs, layers = [], []
    for _ in range(r.u32()):
        attrs.append(r.u32())
        n = r.u32()
        layers.append(n)
        r.o += 4 * n + 4  # texture coord dimensions, original shading ID
    return name, dict(exclude_normals=bool(mesh_attrs & 1), attrs=attrs, layers=layers)


def _parse_base(body, decl):
    r = _Raw(body)
    name = r.string()
    r.u32()  # chain index
    n_face, n_pos, n_norm, n_diff, n_spec, n_tex = (r.u32() for _ in range(6))
    pos = r.f32(3 * n_pos).reshape(-1, 3)
    r.o += 4 * (3 * n_norm + 4 * n_diff + 4 * n_spec + 4 * n_tex)
    words = np.frombuffer(body + b"\0" * (12 - len(body) % 4), "<u4").astype(np.int64)
    faces, end = _decode_faces(
        words, 8 * r.o, n_face, np.array([n_pos, n_norm, n_diff, n_spec, n_tex], np.int64),
        decl["exclude_normals"], np.array(decl["attrs"], np.int64), np.array(decl["layers"], np.int64))
    if end < 0 or end > 8 * len(body) or faces.size and faces.max() >= n_pos:
        raise ValueError(f"{name}: face decoding failed")
    return name, pos, faces


def read_u3d(data: bytes) -> list[Mesh]:
    """All model nodes with a mesh, in world coordinates."""
    parents, model_res, shader_lists, decls = {}, {}, {}, {}
    shaders, materials, bases = {}, {}, {}

    def handle(t, body):
        if t == _MODIFIER_CHAIN:
            for st, sb in _chain_blocks(body):
                handle(st, sb)
        elif t in (_GROUP_NODE, _MODEL_NODE):
            r = _Raw(body)
            name = r.string()
            parents[name] = r.parents()
            if t == _MODEL_NODE:
                model_res[name] = r.string()
        elif t == _SHADING_MOD:
            r = _Raw(body)
            name = r.string()
            r.u32()
            r.u32()  # chain index, shading attributes
            lists = []
            for _ in range(r.u32()):
                lists.append([r.string() for _ in range(r.u32())])
            shader_lists[name] = lists
        elif t == _CLOD_DECL:
            name, d = _parse_decl(body)
            decls[name] = d
        elif t == _CLOD_BASE:
            bases[_Raw(body).string()] = body
        elif t == _CLOD_PROGRESSIVE:
            raise NotImplementedError("progressive mesh continuation blocks")
        elif t == _LIT_TEXTURE_SHADER:
            r = _Raw(body)
            name = r.string()
            r.o += 4 * 7  # attributes ... alpha texture channels
            shaders[name] = r.string()
        elif t == _MATERIAL:
            r = _Raw(body)
            name = r.string()
            r.u32()
            f = r.f32(14)  # ambient, diffuse, specular, emissive, reflectivity, opacity
            materials[name] = (tuple(f[3:6]), float(f[13]))

    for t, body in _blocks(data):
        handle(t, body)

    def world(name):
        ps = parents.get(name, [])
        if not ps:
            return np.eye(4)
        p, m = ps[0]  # nodes with several parents (instancing) only use the first
        return world(p) @ m if p else m

    out = []
    for node, res in model_res.items():
        if res not in bases:
            continue
        _, pos, faces = _parse_base(bases[res], decls[res])
        m = world(node)
        verts = pos @ m[:3, :3].T + m[:3, 3]
        lists = shader_lists.get(node) or [[]]
        mat = materials.get(shaders.get(lists[0][0])) if lists[0] else None
        out.append(Mesh(node, verts, faces, mat[0] if mat else None, mat[1] if mat else None))
    return out
