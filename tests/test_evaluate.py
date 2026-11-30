"""End-to-end test of the evaluation on a synthetic dataset (plan task E5.1): the ground truth written as a
prediction must score perfectly on every metric, and each deliberate error must show up in the metric that measures it."""
import numpy as np
import pytest

import synthetic
from cage.data.sample_io import read_sample
from cage.eval.evaluate import box_in_true_upright_frame, evaluate_split
from cage.eval.predictions import write_prediction
from cage.geometry.boxes import box3d_corners, box7_from_dict, box7_to_dict
from cage.geometry.camera import unproject_depth
from cage.geometry.frames import gravity_from_total3d
from cage.geometry.mesh_ops import box_mesh

IDS = ("a", "b", "c")


def write_truth_as_prediction(processed, pred_root, change=None):
    """For every sample write a prediction equal to the ground truth; `change(parts)` may then alter the parts."""
    for sample_id in IDS:
        gt = read_sample(processed / "sunrgbd", sample_id)
        K, R = np.array(gt["meta"]["K"]), np.array(gt["meta"]["R_gravity"])
        points, valid = unproject_depth(gt["depth"], K)
        boxes = [box7_from_dict(o["box3d"]) for o in gt["objects"]]
        parts = {"depth": gt["depth"].copy(), "K": K, "R_gravity": R, "layout": dict(gt["layout"]),
                 "objects": [dict(o, score=0.9) for o in gt["objects"]],
                 "masks": np.stack([gt["instances"] == o["id"] for o in gt["objects"]]),
                 "meshes": [box_mesh(box3d_corners(b[:3], b[3:6], b[6]) @ R) for b in boxes],      # upright -> camera frame
                 "background": points[valid & (gt["instances"] == 0)]}
        if change:
            change(parts)
        write_prediction(pred_root / sample_id, **parts)


@pytest.fixture
def data(tmp_path):
    synthetic.write_dataset(tmp_path / "processed" / "sunrgbd", IDS, split="test")
    return tmp_path / "processed", tmp_path / "pred"


def test_ground_truth_as_prediction_scores_perfectly(data):
    processed, pred = data
    write_truth_as_prediction(processed, pred)
    out = evaluate_split(pred, "sunrgbd", "test", processed=processed)
    assert out["samples"] == 3
    for name in ("metric/abs_rel", "kitti/rmse", "kitti/silog", "rel_point", "fov_x_err_deg", "pitch_err_deg", "roll_err_deg"):
        assert out[name] == pytest.approx(0.0, abs=1e-3), name                 # 1e-3: depth is stored in steps of 1/256 m
    for name in ("coverage", "metric/delta1", "layout_iou", "frustum_recall", "ap0.25/chair", "ap0.25/table", "map0.25", "map0.15"):
        assert out[name] == pytest.approx(1.0, abs=1e-6), name
    assert out["matched/center_m"] == pytest.approx(0.0, abs=1e-9) and out["matched/heading_deg"] == pytest.approx(0.0, abs=1e-6)
    assert out["scene/abs_rel"] < 0.01 and out["mesh/front_distance_m"] < 0.01
    for name in ("mask/ap", "mask/ap50", "box/ap", "box/ap50"):                # computed by pycocotools' COCOeval
        assert out[name] == pytest.approx(1.0, abs=1e-6), name


def test_each_error_shows_in_its_own_metric(data):
    processed, pred = data

    def spoil(parts):
        parts["depth"] *= 1.1                                                  # scale error in depth
        parts["R_gravity"] = gravity_from_total3d(-0.2, 0.0)                   # wrong camera tilt
        parts["objects"][0]["box3d"]["center"][2] += 10.0                      # the first object 10 m too far
        parts["layout"]["size_lwh"][1] *= 0.5                                  # room half as wide
    write_truth_as_prediction(processed, pred, spoil)
    out = evaluate_split(pred, "sunrgbd", "test", processed=processed)
    assert out["metric/abs_rel"] == pytest.approx(0.1, abs=2e-3) and out["scale/abs_rel"] < 2e-3
    assert out["pitch_err_deg"] > 3.0
    assert out["ap0.25/chair"] == 0.0
    assert out["layout_iou"] < 0.75


def test_a_box_predicted_in_a_wrong_upright_frame_is_moved_through_the_camera():
    R_gt, R_pred = gravity_from_total3d(-0.3, 0.05), gravity_from_total3d(-0.25, 0.0)
    box_gt = synthetic.BOXES[0]
    in_pred_frame = box_gt.copy()
    in_pred_frame[:3] = R_pred @ R_gt.T @ box_gt[:3]                           # the same 3D point, written in the predicted frame
    moved = box_in_true_upright_frame(in_pred_frame, R_pred, R_gt)
    assert np.allclose(moved[:3], box_gt[:3])
    assert np.array_equal(box_in_true_upright_frame(box_gt, None, R_gt), box_gt)


def test_missing_prediction_folders_are_not_counted(data):
    processed, pred = data
    write_truth_as_prediction(processed, pred)
    for name in ("b", "c"):
        for file in (pred / name).iterdir():
            file.unlink()
        (pred / name).rmdir()
    assert evaluate_split(pred, "sunrgbd", "test", processed=processed)["samples"] == 1


def test_pix3d_chamfer_by_occlusion(tmp_path):
    import json
    root = tmp_path / "processed" / "pix3d"
    cube = box_mesh(box3d_corners([0, 0, 0], [2, 2, 2], 0.0))                  # fills [-1, 1]^3
    from cage.geometry.mesh_ops import sample_surface
    for sample_id, occlusion, scale in (("1", "none", 1.0), ("2", "occluded", 0.8)):
        folder = root / "samples" / sample_id
        folder.mkdir(parents=True)
        np.save(folder / "points.npy", sample_surface(*cube, 10000, np.random.default_rng(1)).astype(np.float32))
        (folder / "meta.json").write_text(json.dumps({"occlusion": occlusion, "class": "chair"}))
        write_prediction(tmp_path / "pred" / sample_id, meshes=[(cube[0] * scale, cube[1])], objects=[{}])
    (root / "test.txt").write_text("1\n2\n")
    out = evaluate_split(tmp_path / "pred", "pix3d", "test", processed=tmp_path / "processed")
    assert out["samples"] == 2 and out["chamfer/none"] < 2e-3                  # two samplings of the same surface
    assert out["chamfer/occluded"] > 10 * out["chamfer/none"]                  # a cube 20% too small
