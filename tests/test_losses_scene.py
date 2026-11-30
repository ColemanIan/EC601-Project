"""Tests of the layout, mesh and joint losses (cage/losses/layout.py, mesh.py, joint.py) on hand-made input and on
the synthetic scenes: zero for a perfect output, and a known value for a known error."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

import synthetic
import tiny
from cage.eval.mesh import chamfer_distance
from cage.geometry import torch_ops as tg
from cage.geometry.frames import PITCH_BINS, ROLL_BINS
from cage.losses import joint, layout, mesh
from cage.models.layout import LayoutHead


# ---------------------------------------------------------------- layout

@pytest.fixture
def batch(tmp_path):
    return tiny.scene_batch(tmp_path)


def perfect_layout_output(batch, head):
    out = {}
    for name, bins, angle in zip(("pitch", "roll"), (PITCH_BINS, ROLL_BINS), tg.pitch_roll_from_gravity(batch["R_gravity"])):
        true_bin, residual = tg.angle_to_bin(bins, angle)
        out[f"{name}_scores"] = 30.0 * torch.nn.functional.one_hot(true_bin, len(bins)).float()
        out[f"{name}_residuals"] = residual[:, None].expand(-1, len(bins)).clone()
    room = tg.canonical_layout(torch.stack(batch["layout"]))
    out.update(center=room[:, :3], size_log_ratio=(room[:, 3:6] / head.mean_size).log(), heading=room[:, 6])
    return out


def test_layout_terms_are_zero_for_the_true_camera_and_room(batch):
    head = LayoutHead(14, tiny.LAYOUT_STATS["center"], tiny.LAYOUT_STATS["size_lwh"])
    out = perfect_layout_output(batch, head)
    terms = layout.layout_terms(out, batch, head)
    assert len(terms) == 8 and all(float(v) < 1e-5 for v in terms.values()), terms
    R_gravity, room = head.decode(out)                                       # and decode returns that camera and room
    assert torch.allclose(R_gravity, batch["R_gravity"], atol=1e-5)
    assert torch.allclose(room, tg.canonical_layout(torch.stack(batch["layout"])), atol=1e-5)


def test_layout_corner_term_is_the_distance_of_a_shifted_room(batch):
    head = LayoutHead(14, tiny.LAYOUT_STATS["center"], tiny.LAYOUT_STATS["size_lwh"])
    out = perfect_layout_output(batch, head)
    out["center"] = out["center"] + torch.tensor([0.3, 0.0, 0.4])
    assert float(layout.layout_terms(out, batch, head)["layout_corner"]) == pytest.approx(0.5, abs=1e-5)


def test_room_terms_are_absent_without_a_layout_label(batch):
    head = LayoutHead(14, tiny.LAYOUT_STATS["center"], tiny.LAYOUT_STATS["size_lwh"])
    out = perfect_layout_output(batch, head)
    terms = layout.layout_terms(out, dict(batch, layout=[None, None]), head)
    assert set(terms) == {"layout_pitch_class", "layout_pitch_residual", "layout_roll_class", "layout_roll_residual"}


# ---------------------------------------------------------------- mesh

def test_chamfer_matches_the_numpy_metric_and_is_zero_for_equal_sets():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(1, 300, 3)).astype(np.float32), rng.normal(size=(1, 200, 3)).astype(np.float32)
    assert float(mesh.chamfer(torch.as_tensor(a), torch.as_tensor(b))[0]) == pytest.approx(chamfer_distance(a[0], b[0]), rel=1e-4)
    assert float(mesh.chamfer(torch.as_tensor(a), torch.as_tensor(a))[0]) == pytest.approx(0.0, abs=1e-8)


def test_edge_length_is_the_mean_squared_edge_and_skips_cut_edges():
    vertices = torch.tensor([[[0.0, 0, 0], [1.0, 0, 0], [1.0, 2.0, 0]]])
    edges = torch.tensor([[0, 1], [1, 2]])
    assert float(mesh.edge_length(vertices, edges)) == pytest.approx((1 + 4) / 2)
    assert float(mesh.edge_length(vertices, edges, torch.tensor([[True, False]]))) == pytest.approx(1 / 2)


# ---------------------------------------------------------------- joint

def test_reprojected_true_boxes_are_the_labeled_amodal_boxes(batch):
    """The synthetic 2D boxes ARE the projections of the 3D boxes, so this checks the whole chain of conventions:
    corner order, upright -> camera, projection, clipping."""
    boxes3d = torch.cat(batch["boxes3d"])
    image = torch.tensor([0, 0, 1, 1])
    width, height = torch.full((4,), synthetic.WIDTH), torch.full((4,), synthetic.HEIGHT)
    projected = joint.reprojected_box2d(boxes3d, batch["R_gravity"][image], batch["K"][image], width, height)
    assert torch.allclose(projected, torch.cat(batch["boxes2d"]), atol=1e-2)
    assert float(joint.box2d_loss(boxes3d, batch["R_gravity"][image], batch["K"][image], width, height, torch.cat(batch["boxes2d"]))) < 1e-6
    moved = boxes3d + torch.tensor([0.5, 0, 0, 0, 0, 0, 0])
    assert float(joint.box2d_loss(moved, batch["R_gravity"][image], batch["K"][image], width, height, torch.cat(batch["boxes2d"]))) > 1e-3


def test_physical_violation_is_the_overshoot_along_the_rooms_axes():
    room = torch.tensor([[0.0, 0.0, 0.0, 6.0, 4.0, 3.0, 0.0]])               # half sizes: x 3, y 1.5, z 2
    inside = torch.tensor([[1.0, 0.0, 0.5, 1.0, 1.0, 1.0, 0.3]])
    assert float(joint.physical_violation(inside, room).abs().max()) == 0.0
    through_wall = torch.tensor([[2.9, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]])       # reaches x = 3.4
    assert joint.physical_violation(through_wall, room)[0].tolist() == pytest.approx([0.4, 0.0, 0.0], abs=1e-5)
    turned_room = torch.tensor([[0.0, 0.0, 0.0, 6.0, 4.0, 3.0, np.pi / 2]])  # the same room turned: its length now lies along z
    assert joint.physical_violation(through_wall, turned_room)[0].tolist() == pytest.approx([0.0, 0.0, 1.4], abs=1e-4)


def test_scene_mesh_loss_is_zero_when_the_observed_points_lie_on_the_mesh():
    mesh_points = torch.rand(2, 100, 3)
    observed, valid = mesh_points[:, :30].clone(), torch.ones(2, 30, dtype=torch.bool)
    assert float(joint.scene_mesh_loss(mesh_points, observed, valid)) < 1e-10
    observed[0] += torch.tensor([0.0, 0.0, 5.0])                              # object 0's points are 5 m off; object 1 is ignored
    valid[1] = False
    assert float(joint.scene_mesh_loss(mesh_points, observed, valid)) > 10.0
    assert float(joint.scene_mesh_loss(mesh_points, observed, torch.zeros(2, 30, dtype=torch.bool))) == 0.0


def test_mesh_frustum_loss_weights_points_by_their_foreground_probability():
    mesh_points = torch.zeros(1, 4, 3)
    points = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]]])               # the second point is 2 m from the mesh
    valid = torch.ones(1, 2, dtype=torch.bool)
    assert float(joint.mesh_frustum_loss(mesh_points, points, torch.tensor([[1.0, 0.0]]), valid)) == pytest.approx(0.0)
    assert float(joint.mesh_frustum_loss(mesh_points, points, torch.tensor([[1.0, 1.0]]), valid)) == pytest.approx(2.0)
    assert float(joint.mesh_frustum_loss(mesh_points, points, torch.tensor([[0.0, 1.0]]), valid)) == pytest.approx(4.0)


def test_observed_object_points_come_from_the_objects_visible_mask(batch):
    from cage.models.frustum import ground_truth_proposals
    proposals = ground_truth_proposals(batch)
    points, valid = joint.observed_object_points(batch, proposals, torch.tensor([0, 3]), count=64)
    assert points.shape == (2, 64, 3) and valid.all()
    upright = points[0] @ batch["R_gravity"][0].T
    grown = batch["boxes3d"][0][0] + torch.tensor([0, 0, 0, 0.02, 0.02, 0.02, 0])
    assert tg.points_in_box(upright, grown).all()                              # object 0's observed points are on object 0
