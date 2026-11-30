"""Tests of weight loading (cage/train/checkpoint.py): the round trip of every branch, the strictness of every load,
and Total3D's key format. The key bookkeeping is tested without PyTorch in tests/test_checkpoint_keys.py."""
import pytest


torch = pytest.importorskip("torch")

import tiny
from cage.train import checkpoint

BRANCHES = ["geometry", "detector", "frustum", "layout", "mesh"]


def randomized(model, seed):
    torch.manual_seed(seed)
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter)
    return model


def test_each_branch_round_trips_through_a_checkpoint(tmp_path):
    saved = randomized(tiny.tiny_model(tmp_path, BRANCHES), 1)
    checkpoint.save_checkpoint(tmp_path / "run" / "last.pt", saved, epoch=3, stage={"name": "x"})
    for branch in BRANCHES:
        fresh = randomized(tiny.tiny_model(tmp_path, BRANCHES), 2)
        assert checkpoint.load_init(fresh, {"branches": [branch]}, tmp_path / "run" / "last.pt") == [branch]
        for name, value in fresh.state_dict().items():
            same = torch.equal(value, saved.state_dict()[name])
            assert same == name.startswith(branch + "."), name               # that branch was loaded, and nothing else


def test_a_model_with_fewer_branches_loads_its_part_of_a_larger_checkpoint(tmp_path):
    saved = randomized(tiny.tiny_model(tmp_path, BRANCHES), 1)
    checkpoint.save_checkpoint(tmp_path / "last.pt", saved)
    small = tiny.tiny_model(tmp_path, ["frustum"])
    checkpoint.load_init(small, {"branches": ["frustum"]}, tmp_path / "last.pt")
    assert torch.equal(small.frustum.box.head[1].weight, saved.frustum.box.head[1].weight)
    assert torch.equal(small.frustum.templates, saved.frustum.templates)      # the size templates travel with the weights


def test_buffers_that_are_data_are_not_in_the_checkpoint(tmp_path):
    keys = tiny.tiny_model(tmp_path, ["mesh"]).state_dict().keys()
    assert not any(key.split(".")[-1] in ("vertices", "faces", "edges", "edge_faces", "shape_class") for key in keys)


@pytest.mark.parametrize("damage, message", [
    (lambda state: state.pop("box.head.1.weight"), "1 keys missing"),
    (lambda state: state.update({"box.extra.weight": torch.zeros(1)}), "1 keys in the file"),
])
def test_a_missing_or_extra_key_is_an_error_that_names_it(tmp_path, damage, message):
    model = tiny.tiny_model(tmp_path, ["frustum"])
    state = dict(model.frustum.state_dict())
    damage(state)
    with pytest.raises(KeyError, match=message):
        checkpoint.load_strict(model.frustum, state, "test")


def test_a_wrong_shape_is_an_error(tmp_path):
    model = tiny.tiny_model(tmp_path, ["frustum"])
    state = dict(model.frustum.state_dict())
    state["box.head.1.weight"] = torch.zeros(3, 3)
    with pytest.raises(RuntimeError, match="size mismatch"):
        checkpoint.load_strict(model.frustum, state, "test")


def test_total3d_checkpoint_format_loads_into_the_mesh_head(tmp_path):
    """A file shaped like Total3D's (keys under mesh_reconstruction.module., other networks beside it) fills the
    mesh head completely; the parameter names of cage/models/mesh.py are Total3D's."""
    source = randomized(tiny.tiny_model(tmp_path, ["mesh"]), 1)
    total3d = {"mesh_reconstruction.module." + key: value for key, value in source.mesh.state_dict().items()}
    total3d["layout_estimation.module.fc.weight"] = torch.zeros(2, 2)
    torch.save({"model_state_dict": total3d}, tmp_path / "total3d.pth")
    target = randomized(tiny.tiny_model(tmp_path, ["mesh"]), 2)
    checkpoint.load_init(target, {"source": "total3d_mesh", "branches": ["mesh"]}, tmp_path / "total3d.pth")
    assert all(torch.equal(value, source.mesh.state_dict()[key]) for key, value in target.mesh.state_dict().items())
    names = set(target.mesh.state_dict())
    assert {"encoder.conv1.weight", "encoder.fc.weight", "decoders.1.conv4.bias", "decoders.0.bn3.running_mean",
            "error_estimators.0.conv1.weight"} <= names                       # Total3D's own names


def test_saving_is_atomic_and_keeps_the_training_state(tmp_path):
    model = tiny.tiny_model(tmp_path, ["frustum"])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    checkpoint.save_checkpoint(tmp_path / "last.pt", model, optimizer, epoch=7, stage={"name": "s"})
    saved = torch.load(tmp_path / "last.pt", weights_only=True)
    assert saved["epoch"] == 7 and saved["stage"] == {"name": "s"} and saved["optimizer"] is not None
    assert not (tmp_path / "last.tmp").exists()
