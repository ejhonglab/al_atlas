#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "numba", "tifffile", "trimesh"]
# ///
"""Export the hemibrain right AL glomerulus meshes from the plotly HTML to standard formats.

    hemibrain/labels.tif      (Z, Y, X) uint8 glomerulus labels, see glomeruli.csv. Axes
                              are hemibrain z, y, x. The hemibrain coordinate (um) of
                              voxel (0, 0, 0) is in the ImageJ origin metadata and printed.
    hemibrain/glomeruli.csv   label, names, side, color, volume, centroid (um, grid
                              coordinates, i.e. index * spacing)
    hemibrain/meshes/*.ply    one per glomerulus, in um on the same grid coordinates

Mesh coordinates in the HTML are 8 nm hemibrain voxels. The translucent whole-brain
outline trace is skipped.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import tifffile

import voxelize

HERE = Path(__file__).parent
HEMIBRAIN_VOXEL_UM = 0.008


def read_plotly_meshes(path):
    html = Path(path).read_text(encoding="utf-8")
    call = html.rindex("Plotly.newPlot(")  # the figure, after the bundled plotly.js
    traces, _ = json.JSONDecoder().raw_decode(html, html.index("[", html.index(",", call) + 1))
    return [t for t in traces if t.get("type") == "mesh3d" and t.get("name")]


def parse_color(c):
    m = re.fullmatch(r"rgba?\(([\d.]+),([\d.]+),([\d.]+)(?:,[\d.]+)?\)", c.replace(" ", ""))
    return "#" + "".join(f"{int(float(x)):02x}" for x in m.groups()) if m else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--html", type=Path, default=HERE / "pk_hemibrain_atlas_colored_hover.html")
    ap.add_argument("--out", type=Path, default=HERE / "hemibrain")
    ap.add_argument("--spacing", type=float, default=0.5, help="isotropic voxel size of labels.tif, um")
    ap.add_argument("--margin", type=float, default=5, help="um of empty space around the glomeruli")
    ap.add_argument("--no-meshes", action="store_true", help="skip writing PLY files")
    a = ap.parse_args()

    traces = read_plotly_meshes(a.html)
    glom = []
    for t in traces:
        m = re.fullmatch(r"AL-(\w+)\((R|L)\)", t["name"])
        if m:
            v = np.c_[t["x"], t["y"], t["z"]] * HEMIBRAIN_VOXEL_UM
            f = np.c_[t["i"], t["j"], t["k"]].astype(np.int64)
            glom.append(dict(name=t["name"], glomerulus=m.group(1), side={"R": "right", "L": "left"}[m.group(2)],
                             vertices=v, faces=f, color=parse_color(t.get("color", ""))))
    glom.sort(key=lambda g: (g["side"], g["glomerulus"]))

    lo = np.floor((np.min([g["vertices"].min(0) for g in glom], 0) - a.margin) / 10) * 10
    hi = np.max([g["vertices"].max(0) for g in glom], 0) + a.margin
    nx, ny, nz = np.ceil((hi - lo) / a.spacing).astype(int) + 1
    print(f"grid: (z, y, x) = ({nz}, {ny}, {nx}) at {a.spacing} um; voxel (0, 0, 0) is at "
          f"hemibrain (x, y, z) = {tuple(float(x) for x in lo)} um")

    labels = np.zeros((nz, ny, nx), np.uint8)
    rows = []
    for k, g in enumerate(glom, 1):
        g["vertices"] = g["vertices"] - lo
        mask, n_odd = voxelize.voxelize(g["vertices"] / a.spacing, g["faces"], labels.shape)
        if n_odd:
            print(f"  {g['name']}: {n_odd} rays crossed the mesh an odd number of times (small holes)")
        mask &= labels == 0
        labels[mask] = k
        c = np.stack(np.nonzero(mask), 1).mean(0) * a.spacing
        rows.append(dict(label=k, name=g["name"], glomerulus=g["glomerulus"], side=g["side"],
                         n_voxels=int(mask.sum()), volume_um3=round(float(mask.sum() * a.spacing ** 3), 1),
                         centroid_z_um=round(c[0], 2), centroid_y_um=round(c[1], 2),
                         centroid_x_um=round(c[2], 2), color=g["color"]))

    a.out.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(a.out / "labels.tif", labels, imagej=True, compression="zlib",
                     resolution=(1 / a.spacing, 1 / a.spacing),
                     metadata={"spacing": a.spacing, "unit": "um", "axes": "ZYX",
                               # ImageJ origins are in pixels, with the sign flipped
                               "xorigin": -lo[0] / a.spacing, "yorigin": -lo[1] / a.spacing,
                               "zorigin": -lo[2] / a.spacing})
    with open(a.out / "glomeruli.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} glomeruli to {a.out / 'labels.tif'}")

    if not a.no_meshes:
        import trimesh

        (a.out / "meshes").mkdir(exist_ok=True)
        for g in glom:
            rgb = [int(g["color"][i: i + 2], 16) for i in (1, 3, 5)] if g["color"] else [200] * 3
            trimesh.Trimesh(g["vertices"], g["faces"], process=False,
                            vertex_colors=np.tile(rgb + [255], (len(g["vertices"]), 1))
                            ).export(a.out / "meshes" / f"{g['glomerulus']}_{g['side']}.ply")
        print(f"wrote {len(glom)} meshes to {a.out / 'meshes'}")


if __name__ == "__main__":
    main()
