"""Tests of the frustum lifter (cage/models/frustum.py) on the synthetic scenes, where the right answer is known:
depth, masks, 2D boxes and 3D boxes are rendered from the same geometry."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

import synthetic
import tiny
from cage.geometry import torch_ops as tg
from cage.geometry.frames import FRUSTUM_GRID
from cage.models import frustum as lifter


@pytest.fixture
def batch(tmp_path):
    return tiny.scene_batch(tmp_path)


def lift(batch, proposals):
    points = tg.unproject_depth(batch["depth"], batch["K"])
    return lifter.lift_frustums(points, batch["depth"] > 0, batch["image"], proposals, batch["K"], batch["R_gravity"])


def test_box_grid_covers_the_expanded_box_and_names_real_pixels():
    boxes = torch.tensor([[10.0, 20.0, 50.0, 60.0]])
    positions, pixel_index = lifter.box_grid(boxes, height=120, width=160, grid=5, expand=0.1)
    x = (positions[0, 0, :, 0] + 1) / 2 * 159                                 # back from [-1, 1] to pixel columns
    y = (positions[0, :, 0, 1] + 1) / 2 * 119
    assert x.tolist() == pytest.approx([6, 17, 28, 39, 54][:1] + list(np.linspace(6, 54, 5))[1:], abs=1e-4)
    assert y.tolist() == pytest.approx(list(np.linspace(16, 64, 5)), abs=1e-4)
    assert pixel_index.shape == (1, 25) and int(pixel_index[0, 0]) == 16 * 160 + 6 and int(pixel_index[0, -1]) == 64 * 160 + 54


def test_box_grid_stays_inside_the_image():
    positions, pixel_index = lifter.box_grid(torch.tensor([[-5.0, -5.0, 200.0, 200.0]]), height=120, width=160)
    assert positions.min() >= -1 and positions.max() <= 1 and pixel_index.max() < 120 * 160


def test_ground_truth_proposals_list_every_labeled_object(batch):
    proposals = lifter.ground_truth_proposals(batch)
    assert len(proposals["boxes"]) == 4 and proposals["batch_idx"].tolist() == [0, 0, 1, 1] and proposals["match"].tolist() == [0, 1, 0, 1]
    assert proposals["mask_probs"].shape == (4, 1, synthetic.HEIGHT, synthetic.WIDTH)
    assert torch.equal(proposals["mask_probs"][0, 0] > 0.5, batch["instances"][0] == 1)


def test_jitter_moves_boxes_by_at_most_the_stated_share():
    boxes = torch.tensor([[10.0, 20.0, 50.0, 60.0]]).repeat(200, 1)
    moved = lifter.jitter_boxes(boxes, amount=0.1)
    center_shift = ((moved[:, :2] + moved[:, 2:]) / 2 - 30 - torch.tensor([0.0, 10.0])).abs()
    size = moved[:, 2:] - moved[:, :2]
    assert center_shift.max() <= 4.0 + 1e-4 and size.min() >= 36 - 1e-4 and size.max() <= 44 + 1e-4
    assert center_shift.max() > 1.0                                           # and it does move them


def test_match_boxes_uses_the_iou_threshold():
    labeled = torch.tensor([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 40.0, 40.0]])
    boxes = torch.tensor([[1.0, 1.0, 10.0, 10.0], [20.0, 20.0, 40.0, 29.0], [100.0, 100.0, 110.0, 110.0]])
    assert lifter.match_boxes(boxes, labeled).tolist() == [0, -1, -1]          # IoU 0.81, 0.45, 0
    assert lifter.match_boxes(boxes, labeled[:0]).tolist() == [-1, -1, -1]


def test_lifted_points_are_the_scene_points_in_the_frustum_frame(batch):
    proposals = lifter.ground_truth_proposals(batch)
    frustums = lift(batch, proposals)
    assert frustums["xyz"].shape == (4, FRUSTUM_GRID ** 2, 3) and frustums["features"].shape == (4, FRUSTUM_GRID ** 2, 4)
    n = 0                                                                     # object 0 of image 0
    upright = tg.from_frustum_frame(frustums["xyz"], frustums["angle"])[n]
    scene = (tg.unproject_depth(batch["depth"], batch["K"])[0] @ batch["R_gravity"][0].T).reshape(-1, 3)
    assert torch.allclose(upright, scene[frustums["pixel_index"][n]], atol=1e-4)  # nearest sampling copies real pixels
    center_ray = frustums["xyz"][n][frustums["valid"][n]].mean(dim=0)
    assert abs(float(center_ray[0])) < 0.35 * float(center_ray[2])            # the frustum looks along +z


def test_labels_follow_the_visible_mask_and_most_foreground_points_are_inside_the_true_box(batch):
    proposals = lifter.ground_truth_proposals(batch)
    frustums = lift(batch, proposals)
    labels = lifter.frustum_labels(frustums, batch, proposals["match"])
    for n in range(4):
        b, j = int(proposals["batch_idx"][n]), int(proposals["match"][n])
        mask = (batch["instances"][b] == batch["instance_ids"][b][j]).flatten()[frustums["pixel_index"][n]]
        assert torch.equal(labels[n] == 1, mask & frustums["valid"][n])
        foreground = tg.from_frustum_frame(frustums["xyz"], frustums["angle"])[n][labels[n] == 1]
        grown = batch["boxes3d"][b][j] + torch.tensor([0, 0, 0, 0.02, 0.02, 0.02, 0])
        assert len(foreground) > 20 and tg.points_in_box(foreground, grown).all()


def test_unmatched_proposal_is_all_background(batch):
    proposals = lifter.ground_truth_proposals(batch)
    proposals["match"][:] = -1
    labels = lifter.frustum_labels(lift(batch, proposals), batch, proposals["match"])
    assert set(labels.unique().tolist()) <= {0, -1}


def test_box_targets_decode_back_to_the_labeled_boxes(batch):
    proposals = lifter.ground_truth_proposals(batch)
    frustums = lift(batch, proposals)
    templates = torch.tensor(tiny.TEMPLATES)
    target = lifter.box_targets(frustums, batch, proposals["match"], batch["R_gravity"], templates)
    assert target["has_box"].all()
    size = tg.decode_size(target["size_residual"], templates[target["size_class"]])
    heading = tg.decode_heading(target["heading_bin"], target["heading_residual"])
    in_frustum = torch.cat([target["box7"][:, :3], size, heading[:, None].to(size.dtype)], dim=-1)
    decoded = tg.box_from_frustum_frame(in_frustum, frustums["angle"])
    truth = torch.cat([batch["boxes3d"][0], batch["boxes3d"][1]])
    assert torch.allclose(decoded[:, :6], truth[:, :6], atol=1e-4)
    assert torch.allclose(tg.wrap_angle(decoded[:, 6] - truth[:, 6]), torch.zeros(4), atol=1e-4)
    assert target["size_class"].tolist() == torch.cat(batch["labels"]).tolist()


def test_box_targets_follow_a_different_gravity_estimate(batch):
    """With a predicted R_gravity the same physical box has other coordinates; in the camera frame it must not move."""
    proposals = lifter.ground_truth_proposals(batch)
    tilted = tg.gravity_from_pitch_roll(torch.tensor([-0.30, -0.28]), torch.tensor([0.02, 0.0]))
    points = tg.unproject_depth(batch["depth"], batch["K"])
    frustums = lifter.lift_frustums(points, batch["depth"] > 0, batch["image"], proposals, batch["K"], tilted)
    target = lifter.box_targets(frustums, batch, proposals["match"], tilted, torch.tensor(tiny.TEMPLATES))
    in_tilted = tg.box_from_frustum_frame(target["box7"], frustums["angle"])
    center_camera = (in_tilted[:2, None, :3] @ tilted[0])[:, 0]              # rows: p_C = R^T p_U
    assert torch.allclose(center_camera, (batch["boxes3d"][0][:, None, :3] @ batch["R_gravity"][0])[:, 0], atol=1e-4)
