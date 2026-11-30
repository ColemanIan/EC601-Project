"""Turn one image's prediction folder into PLY files to look at in Open3D or MeshLab (plan task P5.5).

python scripts/export_scene.py --pred $CAGE_RUNS/system_indoor/predictions/sunrgbd/test/000123 --out scene_000123

Writes <out>/background.ply (points), <out>/object_<k>.ply (one mesh per object) and <out>/boxes.ply (the edges of
the 3D boxes, as thin point lines). Everything is in the camera frame turned to Open3D's axes (x right, y up, z
toward the viewer), the same view as scripts/view_sample.py.
"""
import argparse
from pathlib import Path

import numpy as np

from cage.eval.predictions import read_prediction
from cage.geometry.boxes import BOX_EDGES, box3d_corners, box7_from_dict
from cage.geometry.frames import to_open3d


def write_ply(path, vertices, faces=None):
    """A minimal ASCII PLY writer: points, or a triangle mesh when faces is given."""
    faces = [] if faces is None else faces
    with open(path, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\n")
        f.write(f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n")
        f.writelines(f"{x:.5f} {y:.5f} {z:.5f}\n" for x, y, z in vertices)
        f.writelines(f"3 {a} {b} {c}\n" for a, b, c in faces)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    prediction, out = read_prediction(args.pred), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if prediction["background"] is not None:
        write_ply(out / "background.ply", to_open3d(prediction["background"]))
    for k, mesh in enumerate(prediction["meshes"] or []):
        if mesh is not None:
            write_ply(out / f"object_{k}.ply", to_open3d(mesh[0]), mesh[1])
    R_gravity = prediction["R_gravity"] if prediction["R_gravity"] is not None else np.eye(3)
    lines = []
    for obj in prediction["objects"] or []:
        if obj.get("box3d"):
            box = box7_from_dict(obj["box3d"])
            corners = box3d_corners(box[:3], box[3:6], box[6]) @ R_gravity                 # upright -> camera
            lines += [corners[a] + (corners[b] - corners[a]) * t for a, b in BOX_EDGES for t in np.linspace(0, 1, 40)]
    if lines:
        write_ply(out / "boxes.ply", to_open3d(np.array(lines)))
    print(f"wrote {sorted(p.name for p in out.glob('*.ply'))} to {out}")


if __name__ == "__main__":
    main()
