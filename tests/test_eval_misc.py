"""Tests for the smaller metric modules: layout, frustum, mesh, scene rendering, prediction files, results.csv."""
import numpy as np
import pytest

import synthetic
from cage.eval import frustum as frustum_eval
from cage.eval import results
from cage.eval.layout import camera_errors, layout_iou
from cage.eval.mesh import chamfer_by_group, chamfer_distance, nearest_distance, one_way_distance
from cage.eval.predictions import read_prediction, write_prediction
from cage.eval.scene import render_depth, scene_abs_rel
from cage.geometry.boxes import box3d_corners
from cage.geometry.camera import unproject_depth
from cage.geometry.frames import gravity_from_total3d, normalize_to_unit_cube
from cage.geometry.mesh_ops import box_mesh, merge_meshes, sample_surface, triangle_areas


# ---------------------------------------------------------------- camera and layout

def test_camera_errors_in_degrees():
    truth = gravity_from_total3d(np.radians(-25), np.radians(3))
    errors = camera_errors(gravity_from_total3d(np.radians(-20), np.radians(1)), truth)
    assert errors["pitch_err_deg"] == pytest.approx(5.0) and errors["roll_err_deg"] == pytest.approx(2.0)
    assert 0 < errors["gravity_err_deg"] < 5.0 + 2.0                          # one angle, never more than the two together
    assert camera_errors(truth, truth) == pytest.approx({"pitch_err_deg": 0, "roll_err_deg": 0, "gravity_err_deg": 0}, abs=1e-5)
    pure_pitch = camera_errors(gravity_from_total3d(np.radians(-20), 0), gravity_from_total3d(np.radians(-25), 0))
    assert pure_pitch["gravity_err_deg"] == pytest.approx(5.0)


def test_layout_iou_of_a_room_and_a_room_half_as_deep():
    room = synthetic.LAYOUT
    half = room.copy()
    half[4] /= 2                                                               # half the width, same center
    assert layout_iou(room, room) == pytest.approx(1.0) and layout_iou(half, room) == pytest.approx(0.5)


# ---------------------------------------------------------------- frustum

def test_frustum_recall_counts_visible_pixels_inside_the_matched_box():
    instances = np.zeros((40, 60), np.uint16)
    instances[10:30, 10:30] = 1                                                # a 20 x 20 object
    valid = np.ones((40, 60), bool)
    gt_box = [10, 10, 29, 29]
    assert frustum_eval.frustum_recall(instances, [1], valid, [gt_box], [gt_box])[0] == 1.0
    left_half = [10, 10, 20, 29]                                               # IoU with the true box is above 0.5
    recall = frustum_eval.frustum_recall(instances, [1], valid, [left_half], [gt_box])[0]
    assert recall == pytest.approx(12 / 20)                                    # columns 10..21 after the 10% expansion
    assert frustum_eval.frustum_recall(instances, [1], valid, [[40, 0, 59, 9]], [gt_box])[0] == 0.0     # no matching box
    assert np.isnan(frustum_eval.frustum_recall(instances, [1], np.zeros((40, 60), bool), [gt_box], [gt_box])[0])


def test_segmentation_scores_ignore_unlabeled_points():
    labels = np.array([1, 1, 0, 0, -1, -1])
    probability = np.array([0.9, 0.2, 0.1, 0.8, 0.99, 0.01])
    scores = frustum_eval.segmentation_scores(probability, labels)
    assert scores["seg_accuracy"] == pytest.approx(0.5) and scores["seg_iou"] == pytest.approx(1 / 3)


def test_foreground_in_box_rate_on_a_rendered_scene():
    s = synthetic.scene()
    upright = unproject_depth(s["depth"], s["K"])[0] @ s["R_gravity"].T
    assert frustum_eval.foreground_in_box_rate(upright[s["instances"] == 1], synthetic.BOXES[0]) == 1.0
    assert frustum_eval.foreground_in_box_rate(upright[s["instances"] == 2], synthetic.BOXES[0]) == 0.0


# ---------------------------------------------------------------- meshes

def test_chamfer_distance_of_shifted_planes():
    """Two parallel planes of points 0.1 apart: every nearest distance is 0.1, so the chamfer is 2 * 0.1^2."""
    grid = np.stack(np.meshgrid(np.arange(20.0), np.arange(20.0)), -1).reshape(-1, 2)
    a = np.c_[grid, np.zeros(len(grid))]
    b = a + [0.0, 0.0, 0.1]
    assert np.allclose(nearest_distance(a, b), 0.1)
    assert chamfer_distance(a, b) == pytest.approx(0.02) and chamfer_distance(a, a) == 0.0
    assert one_way_distance(a, b) == pytest.approx(0.1)


def test_one_way_distance_ignores_the_unseen_side():
    """Points on the front face of a box are at distance 0 from the box surface, whatever the back looks like."""
    vertices, faces = box_mesh(box3d_corners([0, 0, 5], [2, 1, 1], 0.0))
    surface = sample_surface(vertices, faces, 20000)
    front = surface[surface[:, 2] < 4.5 + 1e-9]
    assert one_way_distance(front, surface) == pytest.approx(0.0, abs=1e-12)
    assert one_way_distance(surface, front) > 0.1                              # the reverse direction sees the missing back


def test_surface_samples_are_uniform_and_box_mesh_has_the_right_area():
    vertices, faces = box_mesh(box3d_corners([0, 0, 0], [2.0, 1.0, 3.0], 0.4))         # l = 2, w = 1, h = 3
    assert triangle_areas(vertices, faces).sum() == pytest.approx(2 * (2 * 1 + 2 * 3 + 1 * 3))
    points = sample_surface(vertices, faces, 60000, np.random.default_rng(0))
    top = np.isclose(points[:, 1], -1.5)                                       # the l x w face at y = -h/2
    assert top.mean() == pytest.approx(2 * 1 / 22, abs=0.01)                   # its share of the area
    both, all_faces = merge_meshes([(vertices, faces), (vertices + 10, faces)])
    assert both.shape == (16, 3) and all_faces.max() == 15


def test_normalize_to_unit_cube_fills_every_axis():
    points = np.random.default_rng(0).uniform(-1, 1, (500, 3)) * [0.2, 1.0, 0.5] + [3.0, 0.0, -1.0]
    cube = normalize_to_unit_cube(points)
    assert np.allclose(cube.min(axis=0), -1.0) and np.allclose(cube.max(axis=0), 1.0)


def test_chamfer_by_group():
    out = chamfer_by_group([1.0, 3.0, 5.0], ["none", "none", "occluded"])
    assert out == {"chamfer/none": 2.0, "chamfer/occluded": 5.0, "chamfer/all": 3.0}


# ---------------------------------------------------------------- scene rendering

def test_rendering_the_unprojected_depth_returns_the_depth():
    s = synthetic.scene()
    points, valid = unproject_depth(s["depth"], s["K"])
    rendered = render_depth(points[valid], s["K"], *s["depth"].shape)
    assert np.allclose(rendered, s["depth"], atol=1e-5)


def test_z_buffer_keeps_the_nearest_point():
    K = synthetic.K
    points = np.array([[0.0, 0.0, 5.0], [0.0, 0.0, 2.0], [0.0, 0.0, -1.0]])    # same pixel; one is behind the camera
    rendered = render_depth(points, K, synthetic.HEIGHT, synthetic.WIDTH)
    assert rendered.max() == 2.0 and (rendered > 0).sum() == 1


def test_scene_metric_is_zero_for_the_true_scene_and_grows_when_an_object_moves():
    s = synthetic.scene()
    points, valid = unproject_depth(s["depth"], s["K"])
    background = points[valid & (s["instances"] == 0)]
    to_camera = lambda box: box_mesh(box3d_corners(box[:3], box[3:6], box[6]) @ s["R_gravity"])
    exact = scene_abs_rel([to_camera(b) for b in synthetic.BOXES], background, s["K"], s["depth"])
    assert exact["scene/abs_rel"] < 0.01 and exact["scene/coverage"] > 0.9
    moved = [b + [0, 0, 0.5, 0, 0, 0, 0] for b in synthetic.BOXES]             # every object half a meter too far
    assert scene_abs_rel([to_camera(b) for b in moved], background, s["K"], s["depth"])["scene/abs_rel"] > 2 * exact["scene/abs_rel"]


# ---------------------------------------------------------------- files

def test_prediction_round_trip_and_absent_parts(tmp_path):
    s = synthetic.scene()
    objects = [dict(o, score=0.9) for o in s["objects"]]
    mesh = box_mesh(box3d_corners([0, 0, 3], [1, 1, 1], 0.0))
    write_prediction(tmp_path / "full", depth=s["depth"], K=s["K"], R_gravity=s["R_gravity"], objects=objects,
                     masks=np.stack([s["instances"] == 1, s["instances"] == 2]), layout=s["layout"],
                     meshes=[mesh, None], background=np.zeros((5, 3)))
    back = read_prediction(tmp_path / "full")
    assert np.allclose(back["depth"], s["depth"], atol=1 / 256) and np.allclose(back["K"], s["K"])
    assert np.allclose(back["R_gravity"], s["R_gravity"]) and back["objects"] == objects and back["layout"] == s["layout"]
    assert back["masks"].shape == (2, synthetic.HEIGHT, synthetic.WIDTH) and back["masks"].dtype == np.uint8
    assert np.allclose(back["meshes"][0][0], mesh[0]) and back["meshes"][1] is None and back["background"].shape == (5, 3)
    write_prediction(tmp_path / "depth_only", depth=s["depth"], K=s["K"])
    partial = read_prediction(tmp_path / "depth_only")
    assert partial["R_gravity"] is None and partial["objects"] is None and partial["masks"] is None and partial["meshes"] is None


def test_results_file_appends_rows_with_a_header_once(tmp_path):
    path = tmp_path / "results.csv"
    results.append_results("exp_a", "sunrgbd", "test", {"map0.25": 0.5, "metric/abs_rel": 0.123456789}, path)
    results.append_results("exp_b", "sunrgbd", "test", {"map0.25": 0.6}, path)
    rows = results.read_results(path)
    assert [r["experiment"] for r in rows] == ["exp_a", "exp_a", "exp_b"]
    assert rows[1]["metric"] == "metric/abs_rel" and rows[1]["value"] == pytest.approx(0.123457)
    assert path.read_text().count("git_commit") == 1


# ---------------------------------------------------------------- KITTI label lines (cage/eval/kitti_labels.py)

def test_kitti_label_line_reads_back_as_the_same_box():
    from cage.eval.kitti_labels import kitti_label_line
    from cage.geometry.frames import kitti_label_to_box
    t_cam2 = np.array([0.06, -0.01, 0.003])
    obj = {"class": "Car", "score": 0.83, "bbox2d_amodal": [100.0, 120.5, 300.0, 250.0],
           "box3d": {"center": [2.0, 1.0, 15.0], "size_lwh": [3.9, 1.6, 1.5], "heading": -1.2}}
    columns = kitti_label_line(obj, t_cam2).split()
    assert len(columns) == 16 and columns[:3] == ["Car", "-1", "-1"]
    numbers = [float(c) for c in columns[3:]]
    center, size_lwh, heading = kitti_label_to_box(numbers[5:8], numbers[8:11], numbers[11], t_cam2)
    np.testing.assert_allclose(center, obj["box3d"]["center"], atol=1e-4)
    np.testing.assert_allclose(size_lwh, obj["box3d"]["size_lwh"], atol=1e-4)
    assert heading == pytest.approx(-1.2, abs=1e-4) and numbers[12] == pytest.approx(0.83)
    assert numbers[1:5] == obj["bbox2d_amodal"]
    location_x, location_z = numbers[8], numbers[10]
    assert numbers[0] == pytest.approx(-1.2 - np.arctan2(location_x, location_z), abs=1e-3)     # alpha
