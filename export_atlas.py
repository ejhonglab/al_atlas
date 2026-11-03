#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "numba", "pikepdf", "tifffile", "trimesh"]
# ///
"""Export the Grabe et al. 2016 in vivo AL atlas to standard formats.

Reads the meshes from the 3D PDF (invivoALatlas.pdf) and the label field Veit sent
(from_veit/*.am), and writes, on the voxel grid of invivoALstack.tif:

    grabe2016/labels.tif      (Z, Y, X) uint8 glomerulus labels, see structures.csv
    grabe2016/al_mask.tif     (Z, Y, X) uint8 antennal lobes (both), from the PDF mesh
    grabe2016/structures.csv  label, names, side, receptor, color, volume, centroid
    grabe2016/meshes/*.ply    every structure in the PDF, in um (x, y, z), voxel
                              (0, 0, 0) at the origin, so index = coordinate / spacing
    grabe2016/atlas.glb       the same meshes in one scene, for viewing

Labels come from the .am file where it has a material of the same name; the PDF
meshes were made from those (they agree to a median Dice of ~0.98). Glomeruli only in
the PDF are filled in from its meshes: just VP2, which the .am lumps with VM6 and VC6
("VP2_*_VM6andVC6", Dice ~0.65 with the PDF's VP2) and which is left out. The PDF stores coordinates centered and scaled to about +-0.5; the scale and offset
are fit from glomerulus centroids shared with the .am labels.
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np
import tifffile

import amira
import u3d
import voxelize

HERE = Path(__file__).parent


def split_name(name: str):
    """'DL4_left_Or49a_Or85f' -> ('DL4', 'left', 'Or49a_Or85f')"""
    m = re.fullmatch(r"([A-Z]+\d*[a-z]*)_(left|right)_?(.*?)_?", name)
    return (m.group(1), m.group(2), m.group(3)) if m else ("", "", "")


def mesh_centroid(v, f):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    vol = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
    return (vol[:, None] * (a + b + c) / 4).sum(0) / vol.sum()


def fit_scale_offset(src, dst):
    """Least squares s, t with dst ~= s * src + t."""
    sc, dc = src - src.mean(0), dst - dst.mean(0)
    s = (sc * dc).sum() / (sc ** 2).sum()
    return s, dst.mean(0) - s * src.mean(0)


def write_labels_tif(path, vol, spacing):
    tifffile.imwrite(path, vol, imagej=True, compression="zlib",
                     resolution=(1 / spacing[2], 1 / spacing[1]),
                     metadata={"spacing": spacing[0], "unit": "um", "axes": "ZYX"})


def hex_color(c):
    return "" if c is None else "#" + "".join(f"{int(round(255 * min(max(x, 0), 1))):02x}" for x in c)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pdf", type=Path, default=HERE / "invivoALatlas.pdf")
    ap.add_argument("--am", type=Path,
                    default=HERE / "from_veit" / "Merged_2-101221a-labels_only_sure_ones_Sensillarcolors.am")
    ap.add_argument("--out", type=Path, default=HERE / "grabe2016")
    ap.add_argument("--no-meshes", action="store_true", help="skip writing PLY/GLB files")
    a = ap.parse_args()

    am = amira.read_labels(a.am)
    meshes = u3d.read_u3d(u3d.u3d_from_pdf(a.pdf))
    spacing = np.array(am.spacing)  # (z, y, x)
    xyz_spacing = spacing[::-1]
    shape = am.labels.shape

    # Match non-empty .am materials to PDF meshes by name.
    nz = np.nonzero(am.labels)
    lab = am.labels[nz]
    pts = np.stack(nz[::-1], 1) * xyz_spacing
    am_centroid = {i: pts[lab == i].mean(0) for i in np.unique(lab)}
    am_names = {n: i for i, n in enumerate(am.names) if i in am_centroid and split_name(n)[0]}
    am_idx = {m.name: am_names[m.name] for m in meshes if m.name in am_names}
    print("only in .am (left out):", sorted(set(am_names) - set(am_idx)))
    print("only in PDF (from meshes):", sorted(m.name for m in meshes if split_name(m.name)[0] and m.name not in am_idx))

    # Fit PDF coordinates -> um, with voxel (0, 0, 0) at the origin.
    shared = [m for m in meshes if m.name in am_idx]
    s, t = fit_scale_offset(np.array([mesh_centroid(m.vertices, m.faces) for m in shared]),
                            np.array([am_centroid[am_idx[m.name]] for m in shared]))
    res = [np.linalg.norm(s * mesh_centroid(m.vertices, m.faces) + t - am_centroid[am_idx[m.name]])
           for m in shared]
    print(f"PDF -> um: scale {s:.3f}, offset {np.round(t, 3)} (x, y, z); "
          f"centroid residual median {np.median(res):.3f} um, max {max(res):.3f} um")

    vox = {}
    for m in meshes:
        m.vertices = s * m.vertices + t
        mask, n_odd = voxelize.voxelize(m.vertices / xyz_spacing, m.faces, shape)
        vox[m.name] = mask
        if n_odd:
            print(f"  {m.name}: {n_odd} rays crossed the mesh an odd number of times (small holes)")

    # Labels: .am masks where there is one, otherwise the voxelized PDF mesh.
    entries = []
    for m in meshes:
        if m.name in am_idx:
            i = am_idx[m.name]
            entries.append(dict(name=m.name, source="am", mask=am.labels == i, color=am.colors[i]))
        elif split_name(m.name)[0]:
            entries.append(dict(name=m.name, source="pdf_mesh", mask=vox[m.name], color=m.color))
    entries.sort(key=lambda e: (split_name(e["name"])[1], split_name(e["name"])[0]))

    labels = np.zeros(shape, np.uint8)
    rows = []
    for k, e in enumerate(entries, 1):
        mask = e["mask"] & (labels == 0)  # .am labels never overlap; PDF ones yield to them
        labels[mask] = k
        g, side, receptor = split_name(e["name"])
        c = np.stack(np.nonzero(mask), 1).mean(0) * spacing
        dice = ""
        if e["source"] == "am":
            v = vox[e["name"]]
            dice = round(2 * (v & e["mask"]).sum() / (v.sum() + e["mask"].sum()), 3)
        rows.append(dict(label=k, name=e["name"], glomerulus=g, side=side, receptor=receptor,
                         source=e["source"], n_voxels=int(mask.sum()),
                         volume_um3=round(float(mask.sum() * spacing.prod()), 1),
                         centroid_z_um=round(c[0], 2), centroid_y_um=round(c[1], 2),
                         centroid_x_um=round(c[2], 2), color=hex_color(e["color"]), pdf_mesh_dice=dice))

    a.out.mkdir(parents=True, exist_ok=True)
    write_labels_tif(a.out / "labels.tif", labels, tuple(spacing))
    write_labels_tif(a.out / "al_mask.tif", vox["Antennal Lobe"].astype(np.uint8), tuple(spacing))
    with open(a.out / "structures.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} glomeruli to {a.out / 'labels.tif'} (grid {shape}, spacing {tuple(round(float(x), 3) for x in spacing)} um)")

    if not a.no_meshes:
        import trimesh
        from trimesh.visual.material import PBRMaterial

        (a.out / "meshes").mkdir(exist_ok=True)
        scene = trimesh.Scene()
        for m in meshes:
            rgb = [int(round(255 * x)) for x in (m.color or (0.8, 0.8, 0.8))]
            tm = trimesh.Trimesh(m.vertices, m.faces, process=False,
                                 vertex_colors=np.tile(rgb + [255], (len(m.vertices), 1)))
            tm.export(a.out / "meshes" / f"{m.name.replace(' ', '_')}.ply")
            glom = bool(split_name(m.name)[0])  # see the glomeruli through the other structures
            tm.visual = trimesh.visual.TextureVisuals(material=PBRMaterial(
                name=m.name, baseColorFactor=rgb + [255 if glom else 50],
                alphaMode="OPAQUE" if glom else "BLEND", doubleSided=True))
            scene.add_geometry(tm, node_name=m.name, geom_name=m.name)
        scene.export(a.out / "atlas.glb")
        print(f"wrote {len(meshes)} meshes to {a.out / 'meshes'} and {a.out / 'atlas.glb'}")


if __name__ == "__main__":
    main()
