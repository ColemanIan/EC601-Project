"""Tests of cage/data/templates.py on the synthetic dataset, whose box sizes are known exactly."""
import json

import numpy as np
import pytest

import synthetic
from cage.data.templates import size_templates
from cage.geometry.box_encoding import canonical_layout


def test_templates_are_the_class_means_and_the_canonical_room(tmp_path):
    synthetic.write_dataset(tmp_path, ("a", "b", "c"))
    stats = size_templates(tmp_path, synthetic.CLASSES)
    for box, name in zip(synthetic.BOXES, synthetic.CLASSES):                # every scene holds the same two boxes
        np.testing.assert_allclose(stats["classes"][name], box[3:6], atol=1e-4)
        assert stats["counts"][name] == 3
    room = canonical_layout(synthetic.LAYOUT)
    np.testing.assert_allclose(stats["layout"]["center"], room[:3], atol=1e-4)
    np.testing.assert_allclose(stats["layout"]["size_lwh"], room[3:6], atol=1e-4)
    json.dumps(stats)                                                        # the result is written as JSON


def test_a_class_without_boxes_is_an_error(tmp_path):
    synthetic.write_dataset(tmp_path, ("a",))
    with pytest.raises(ValueError, match="bed"):
        size_templates(tmp_path, synthetic.CLASSES + ["bed"])


def test_kitti_has_no_layout_statistics(tmp_path):
    synthetic.write_dataset(tmp_path, ("a",), dataset="kitti_object")
    assert size_templates(tmp_path, ["Car", "Pedestrian"])["layout"] is None
