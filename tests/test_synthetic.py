"""The synthetic scenes are the ground truth of many other tests, so they are tested first."""
import numpy as np

import synthetic
from cage.data import report
from cage.geometry.boxes import points_in_box
from cage.geometry.camera import unproject_depth


def test_depth_points_lie_on_the_floor_or_on_their_box():
    s = synthetic.scene()
    points, valid = unproject_depth(s["depth"], s["K"])
    upright = points @ s["R_gravity"].T
    floor = valid & (s["instances"] == 0)
    assert floor.any() and np.allclose(upright[floor][:, 1], synthetic.FLOOR_Y, atol=1e-4)      # every floor point is at floor height
    for k, box in enumerate(synthetic.BOXES):
        on_object = upright[s["instances"] == k + 1]
        assert len(on_object) > 50
        assert points_in_box(on_object, box[:3], box[3:6] + 1e-4, box[6]).all()                  # on the box's surface


def test_a_written_scene_passes_the_dataset_report(tmp_path):
    synthetic.write_dataset(tmp_path / "sunrgbd")
    result = report.build_report("sunrgbd", tmp_path, check_count=False)
    assert result["problems"] == []
    assert result["geometry"]["median_box_iou"] > 0.99 and result["geometry"]["tall_boxes_without_points"] == 0
