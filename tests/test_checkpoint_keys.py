"""Tests of the key bookkeeping of cage/train/checkpoint.py. Plain Python: no PyTorch needed."""
import pytest

from cage.train import checkpoint


def test_strip_prefix_keeps_only_matching_keys():
    state = {"frustum.box.w": 1, "frustum.seg.w": 2, "frustumX.w": 3, "mesh.w": 4}
    assert checkpoint.branch_state(state, "frustum") == {"box.w": 1, "seg.w": 2}


@pytest.mark.parametrize("wrapper", ["", "module."])                          # saved with and without nn.DataParallel
def test_total3d_mesh_keys_are_renamed(wrapper):
    state = {f"mesh_reconstruction.{wrapper}encoder.conv1.weight": 1, f"mesh_reconstruction.{wrapper}decoders.0.conv1.bias": 2,
             "layout_estimation.fc.weight": 3, "object_detection.fc.weight": 4}
    assert checkpoint.total3d_mesh_state(state) == {"encoder.conv1.weight": 1, "decoders.0.conv1.bias": 2}


def test_key_differences_lists_both_directions():
    assert checkpoint.key_differences(["a", "b", "c"], ["b", "c", "d"]) == (["a"], ["d"])
    assert checkpoint.key_differences(["a"], ["a"]) == ([], [])
