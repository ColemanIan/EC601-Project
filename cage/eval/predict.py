"""Run a model over a split and write its output in the prediction format (plan tasks F1.3, P4.5, P5.5).

One function serves every stage: it writes whatever the model's branches produced (cage/eval/predictions.py lists
the files), and scripts/eval.py scores whatever is there.
"""
import numpy as np
import torch

from cage.data.loaders import make_loader
from cage.eval.predictions import prediction_dir, write_prediction
from cage.geometry.boxes import box7_to_dict

BACKGROUND_POINTS = 20000          # points kept for the part of the scene that belongs to no object


def image_prediction(model, batch, out, b):
    """The parts of one image's prediction, as keyword arguments for write_prediction. b: index within the batch."""
    meta = batch["meta"][b]
    height, width = meta["height"], meta["width"]
    numpy = lambda tensor: tensor.detach().float().cpu().numpy()
    parts = {}
    if "geometry" in out:                                          # depth and K are written only when the model made them
        parts["depth"], parts["K"] = numpy(out["geometry"]["depth"][b, :height, :width]), numpy(out["geometry"]["K"][b])
    if "layout" in out:
        parts["R_gravity"], parts["layout"] = numpy(out["R_gravity"][b]), box7_to_dict(numpy(out["layout_box"][b]))
    if "proposals" not in out:
        return parts
    proposals = out["proposals"]
    rows = torch.nonzero(proposals["batch_idx"] == b)[:, 0]
    masks = numpy(proposals["mask_probs"][rows, 0, :height, :width]) > 0.5
    parts["masks"] = masks
    parts["objects"] = []
    for k, n in enumerate(rows.tolist()):
        entry = {"id": k + 1, "class": model.classes[int(proposals["class_index"][n])], "score": float(proposals["scores"][n]),
                 "bbox2d_amodal": numpy(proposals["boxes"][n]).tolist(), "has_mask": bool(masks[k].any()), "box3d": None}
        if "boxes3d" in out:
            entry["box3d"] = box7_to_dict(numpy(out["boxes3d"][n]))
        parts["objects"].append(entry)
    if "mesh_camera" in out:
        mesh_of = {int(n): k for k, n in enumerate(out["mesh_rows"].tolist())}
        faces = numpy(model.mesh.faces).astype(np.int32)
        parts["meshes"] = [(numpy(out["mesh_camera"][mesh_of[n]]), faces[numpy(out["mesh"]["face_kept"][mesh_of[n]]).astype(bool)])
                           if n in mesh_of else None for n in rows.tolist()]
        free = numpy(out["valid"][b, :height, :width]).astype(bool) & ~masks.any(axis=0)
        background = numpy(out["points"][b, :height, :width])[free]
        parts["background"] = background[np.linspace(0, len(background) - 1, min(len(background), BACKGROUND_POINTS)).astype(np.int64)]
    return parts


@torch.no_grad()
def predict_split(model, sources, dataset, split, root, limit=None, point_source=None, device="cuda", workers=4):
    """Write <root>/<dataset>/<split>/<sample_id>/ for every sample (the first `limit`). The model must be in eval mode."""
    assert not model.training, "predict_split needs model.eval()"
    from cage.train.engine import to_device
    loader = make_loader(dataset, split, 1, model.classes, train=False, num_workers=workers, limit=limit, point_source=point_source)
    for batch in loader:
        batch = to_device(batch, device)
        out = model(batch, sources)
        write_prediction(prediction_dir(root, dataset, split, batch["meta"][0]["sample_id"]), **image_prediction(model, batch, out, 0))


@torch.no_grad()
def predict_shapes(model, split, root, limit=None, occlude=False, device="cuda", workers=4):
    """Pix3D: write each sample's predicted mesh, in the model frame, as mesh 0 of <root>/pix3d/<split>/<sample_id>/meshes.npz
    (what evaluate_shape_split reads). occlude=True pastes each sample's fixed occluder first (plan task P5.3b)."""
    assert not model.training, "predict_shapes needs model.eval()"
    from cage.data.dataset import OccludeCrop
    from cage.train.engine import to_device
    loader = make_loader("pix3d", split, 16, train=False, num_workers=workers, limit=limit, transform=OccludeCrop(fixed=True) if occlude else None)
    faces = model.mesh.faces.cpu().numpy().astype(np.int32)
    for batch in loader:
        out = model.forward_shapes(to_device(batch, device))
        for k, sample_id in enumerate(batch["meta"]["sample_id"]):
            mesh = (out["vertices"][k].float().cpu().numpy(), faces[out["face_kept"][k].cpu().numpy()])
            write_prediction(prediction_dir(root, "pix3d", split, sample_id), objects=[{"id": 1}], meshes=[mesh])
