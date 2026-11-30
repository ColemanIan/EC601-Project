"""Tests of the layout head, the mesh head and the combined model (cage/models/layout.py, mesh.py, scene.py), with
the small stand-ins of tests/tiny.py for the geometry branch and the detector."""
import pytest

torch = pytest.importorskip("torch")

import synthetic
import tiny
from cage.geometry import torch_ops as tg
from cage.models.layout import LayoutHead

GT = {"points": "gt", "intrinsics": "gt", "gravity": "gt", "boxes": "gt", "placement": None}
PREDICTED = {"points": "model", "intrinsics": "model", "gravity": "model", "boxes": "detector", "placement": "model"}


@pytest.fixture
def batch(tmp_path):
    return tiny.scene_batch(tmp_path)


def test_layout_head_that_outputs_zeros_predicts_the_average_room():
    head = LayoutHead(14, tiny.LAYOUT_STATS["center"], tiny.LAYOUT_STATS["size_lwh"]).eval()
    for layer in (head.camera, head.room):
        torch.nn.init.zeros_(layer.weight); torch.nn.init.zeros_(layer.bias)
    R_gravity, room = head.decode(head(torch.randn(2, 14)))
    assert torch.allclose(room[0], torch.tensor(tiny.LAYOUT_STATS["center"] + tiny.LAYOUT_STATS["size_lwh"] + [0.0]), atol=1e-6)
    assert torch.allclose(R_gravity @ R_gravity.transpose(1, 2), torch.eye(3).expand(2, 3, 3), atol=1e-5)   # a rotation


def test_mesh_head_shapes_and_face_removal(tmp_path):
    model = tiny.tiny_model(tmp_path, ["mesh"]).eval()
    mesh = model.mesh
    assert mesh.vertices.shape == (12, 3) and mesh.faces.shape == (20, 3) and mesh.edges.shape == (30, 2)
    assert int(mesh.faces.min()) == 0 and mesh.edge_faces.sum(dim=1).tolist() == [2] * 30      # every edge borders two faces
    out = mesh(torch.rand(2, 3, 256, 256), torch.tensor([1, 3]), cut_threshold=0.0)
    assert out["vertices"].shape == out["coarse"].shape == (2, 12, 3)
    assert out["edge_kept"].all() and out["face_kept"].all()                  # threshold 0 cuts nothing
    cut = mesh(torch.rand(2, 3, 256, 256), torch.tensor([1, 3]), cut_threshold=1.1)
    assert not cut["edge_kept"].any() and not cut["face_kept"].any()          # threshold above 1 cuts everything


def test_placed_meshes_fill_their_boxes(tmp_path, batch):
    model = tiny.tiny_model(tmp_path, ["mesh"]).eval()
    boxes = batch["boxes3d"][0]
    vertices = torch.randn(2, 12, 3) * torch.tensor([0.1, 3.0, 1.0])          # any shape and size
    upright, camera = model.place_meshes(vertices, boxes, batch["R_gravity"][[0, 0]])
    for k in range(2):
        in_box_axes = (upright[k] - boxes[k, :3]) @ tg.rot_y(boxes[k, 6])
        half = torch.stack([boxes[k, 3], boxes[k, 5], boxes[k, 4]]) / 2
        assert torch.allclose(in_box_axes.abs().max(dim=0).values, half, atol=1e-5)   # the mesh touches all six faces of its box
    assert torch.allclose(camera[0] @ batch["R_gravity"][0].T, upright[0], atol=1e-5)


def test_teacher_forced_pass_returns_boxes_for_every_labeled_object(tmp_path, batch):
    model = tiny.tiny_model(tmp_path, ["frustum"]).eval()
    out = model(batch, GT)
    assert out["boxes3d"].shape == (4, 7) and out["frustum"]["seg_logits"].shape[0] == 4
    assert torch.equal(out["R_gravity"], batch["R_gravity"]) and "geometry" not in out and "mesh" not in out


def test_scene_level_stage_stops_before_the_objects(tmp_path, batch):
    model = tiny.tiny_model(tmp_path, ["geometry", "layout"]).eval()
    out = model(batch, dict(GT, boxes=None))
    assert "layout" in out and out["layout_box"].shape == (2, 7) and "proposals" not in out
    assert torch.equal(out["points"], tg.unproject_depth(batch["depth"], batch["K"]))      # points = gt was respected


def test_geometry_runs_on_unpadded_images_and_pads_its_output(tmp_path):
    """Two images of different size in one batch: each is processed at its own size; padding stays empty."""
    root = tmp_path / "processed" / "sunrgbd"
    synthetic.write_dataset(root, ("a", "b"))
    from cage.data.dataset import SceneDataset, collate_scenes
    from cage.geometry.frames import SUNRGBD_CLASSES
    data = SceneDataset("sunrgbd", "train", SUNRGBD_CLASSES, root=root)
    small = data[1]
    for key in ("image", "depth", "instances"):                              # crop sample b to 96 x 128
        small[key] = small[key][..., :96, :128]
    small["meta"] = dict(small["meta"], height=96, width=128)
    batch = collate_scenes([data[0], small])
    model = tiny.tiny_model(tmp_path, ["geometry"]).eval()
    geometry = model.run_geometry(batch, known_intrinsics=False)
    assert geometry["points"].shape == (2, 120, 160, 3) and geometry["feature"].shape == (2, 14)
    assert not geometry["valid"][1, 96:].any() and not geometry["valid"][1, :, 128:].any() and geometry["valid"][1, :96, :128].any()
    assert (geometry["depth"][1, 96:] == 0).all()
    alone = model.run_geometry(collate_scenes([small]), known_intrinsics=False)
    assert torch.allclose(alone["depth"][0], geometry["depth"][1, :96, :128], atol=1e-5)   # batching does not change an image's result
    assert float(alone["K"][0, 0, 2]) == pytest.approx((128 - 1) / 2)                      # principal point of the UNPADDED image


def test_metric_points_agree_with_their_depth_and_intrinsics(tmp_path, batch):
    model = tiny.tiny_model(tmp_path, ["geometry"]).eval()
    geometry = model.run_geometry(batch, known_intrinsics=True)
    assert torch.allclose(geometry["K"], batch["K"])
    assert torch.allclose(geometry["points"], tg.unproject_depth(geometry["depth"], geometry["K"]), atol=1e-5)
    assert (geometry["depth"][geometry["valid"]] > 0).all()


def test_fully_predicted_pass_has_every_output(tmp_path, batch, monkeypatch):
    tiny.use_tiny_detector(monkeypatch)
    model = tiny.tiny_model(tmp_path, ["geometry", "detector", "frustum", "layout", "mesh"]).eval()
    out = model(batch, PREDICTED)
    assert {"geometry", "layout", "layout_box", "proposals", "frustums", "frustum", "boxes3d", "mesh", "mesh_camera", "mesh_upright"} <= set(out)
    assert out["mesh_camera"].shape == (4, 12, 3) and out["mesh_rows"].tolist() == [0, 1, 2, 3]
    assert not torch.equal(out["R_gravity"], batch["R_gravity"])              # the layout head's estimate was used


def test_gt_placement_uses_the_labeled_boxes(tmp_path, batch):
    model = tiny.tiny_model(tmp_path, ["mesh"]).eval()
    out = model(batch, dict(GT, placement="gt"))
    assert "boxes3d" not in out and torch.allclose(out["mesh_boxes"], torch.cat(batch["boxes3d"]), atol=1e-5)


def test_one_loss_at_the_end_reaches_every_branch(tmp_path, batch, monkeypatch):
    """The claim "end to end" as a test: a loss on the placed meshes (the last output) must give a gradient to the
    mesh head, the frustum networks, the layout head, the geometry heads and the detector's mask output."""
    tiny.use_tiny_detector(monkeypatch)
    model = tiny.tiny_model(tmp_path, ["geometry", "detector", "frustum", "layout", "mesh"])
    model.train()
    out = model(batch, PREDICTED)
    (out["mesh_camera"].sum() + out["frustum"]["seg_logits"].sum()).backward()
    for name in ("mesh.decoders.1.conv4.weight", "frustum.box.head.1.weight", "frustum.seg.classifier.weight", "layout.camera.weight",
                 "geometry.points_head.weight", "geometry.scale_head.weight", "geometry.encoder.backbone.0.weight", "detector.mask.3.weight"):
        gradient = dict(model.named_parameters())[name].grad
        assert gradient is not None and gradient.abs().sum() > 0, name


def test_unknown_source_is_rejected(tmp_path, batch):
    with pytest.raises(AssertionError, match="choices"):
        tiny.tiny_model(tmp_path, ["frustum"])(batch, dict(GT, boxes="ground_truth"))
