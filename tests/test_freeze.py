"""Tests of freezing by stage (cage/train/freeze.py and cage/train/stepcheck.py).

For every stage file, a small model with that stage's branches is put in training mode by the same function the
training loop uses, and then checked three ways:
  1. the set of trainable parameters is exactly the stage's `trainable` list
  2. frozen parts are in eval mode, and one forward pass does not move their BatchNorm statistics
  3. one backward pass gives gradients to the trainable parts and to nothing else
"""
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import tiny
from cage.losses.terms import scene_terms, shape_terms, weighted_total
from cage.train import freeze, stepcheck
from cage.train.stages import load_stage, term_weights, under

STAGE_DIR = Path(__file__).resolve().parents[1] / "configs" / "stages"
TRAINING_STAGES = sorted(p.stem for p in STAGE_DIR.glob("*.yaml") if not p.stem.startswith("system_"))


def staged_model(tmp_path, name):
    stage = load_stage(STAGE_DIR / f"{name}.yaml")
    model = tiny.tiny_model(tmp_path, stage["model"]["branches"], stage["track"])
    freeze.train_mode(model, stage)
    return stage, model


@pytest.mark.parametrize("name", TRAINING_STAGES)
def test_trainable_parameters_are_exactly_the_stage_list(tmp_path, name):
    stage, model = staged_model(tmp_path, name)
    for parameter_name, parameter in model.named_parameters():
        assert parameter.requires_grad == under(parameter_name, stage["trainable"]), parameter_name
    assert any(p.requires_grad for p in model.parameters())


@pytest.mark.parametrize("name", TRAINING_STAGES)
def test_frozen_parts_are_in_eval_mode(tmp_path, name):
    stage, model = staged_model(tmp_path, name)
    for module_name, module in model.named_modules():
        if isinstance(module, freeze.BATCHNORM):
            learns = any(p.requires_grad for p in module.parameters())
            expected = learns and not under(module_name, stage["frozen_batchnorm"])
            assert module.training == expected, module_name
    for branch in stage["model"]["branches"]:
        if not any(under(prefix, [branch]) for prefix in stage["trainable"]):
            assert not any(m.training for m in getattr(model, branch).modules()), f"{branch} is frozen but in training mode"


def test_model_train_undoes_the_modes_and_train_mode_restores_them(tmp_path):
    stage, model = staged_model(tmp_path, "mesh_clean")
    assert not model.mesh.decoders[0].bn1.training
    model.train()                                                             # what a careless loop does every epoch
    assert model.mesh.decoders[0].bn1.training
    freeze.train_mode(model, stage)
    assert not model.mesh.decoders[0].bn1.training and model.mesh.decoders[0].conv1.weight.requires_grad


def test_a_misspelled_prefix_is_an_error(tmp_path):
    model = tiny.tiny_model(tmp_path, ["frustum"])
    with pytest.raises(ValueError, match="frustum.boxx"):
        freeze.set_trainable(model, ["frustum.seg", "frustum.boxx"])


def test_requires_grad_alone_does_not_freeze_batchnorm_statistics(tmp_path):
    """The reason set_modes exists: with requires_grad = False but training mode on, statistics still move."""
    model = tiny.tiny_model(tmp_path, ["frustum"])
    layer = model.frustum.seg.local[1]
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.train()
    before = layer.running_mean.clone()
    model.frustum.seg.local(torch.randn(4, 7, 50))
    assert not torch.equal(layer.running_mean, before)                        # moved although nothing is trainable
    freeze.set_modes(model)
    before = layer.running_mean.clone()
    model.frustum.seg.local(torch.randn(4, 7, 50))
    assert torch.equal(layer.running_mean, before)


def test_parameter_groups_assign_the_most_specific_learning_rate(tmp_path):
    model = tiny.tiny_model(tmp_path, ["geometry", "frustum"])
    freeze.set_trainable(model, ["geometry", "frustum"])
    groups = freeze.parameter_groups(model, 1e-4, {"geometry": 1e-5, "geometry.scale_head": 1e-3})
    rate_of = {id(p): group["lr"] for group in groups for p in group["params"]}
    assert rate_of[id(model.geometry.scale_head.weight)] == 1e-3
    assert rate_of[id(model.geometry.neck.weight)] == 1e-5 and rate_of[id(model.frustum.box.head[1].weight)] == 1e-4
    assert len(rate_of) == len(list(model.parameters()))                       # every trainable parameter is in exactly one group
    freeze.set_trainable(model, ["frustum"])
    assert all(group["lr"] == 1e-4 for group in freeze.parameter_groups(model, 1e-4, {"geometry": 1e-5}))


def test_describe_counts_parameters_and_batchnorm_layers(tmp_path):
    stage, model = staged_model(tmp_path, "frustum_gt_sunrgbd")
    rows = freeze.describe(model)
    assert set(rows) == {"frustum.seg", "frustum.tnet", "frustum.box"}
    assert all(row["trainable"] == row["parameters"] and row["batchnorm_training"] == row["batchnorm"] > 0 for row in rows.values())
    assert "frustum.box" in freeze.format_description(rows)


# ---------------------------------------------------------------- one real step per stage

def one_step_report(tmp_path, monkeypatch, name):
    tiny.use_tiny_detector(monkeypatch)
    stage, model = staged_model(tmp_path, name)
    weights = term_weights(stage)

    def loss():
        total = 0.0
        if stage["data"].get("scenes"):
            batch = tiny.scene_batch(tmp_path, dataset="sunrgbd" if stage["track"] == "indoor" else "kitti_object")
            if stage["data"].get("point_source"):                             # the cached prediction: here, the true depth
                batch["depth_pred"], batch["K_pred"] = batch["depth"], batch["K"]
            out = model(batch, stage["sources"])
            total = total + weighted_total(scene_terms(model, batch, out, stage["losses"], stage["weight_2d"]), weights)
        if stage["data"].get("shapes"):
            shapes = {"crop": torch.rand(2, 3, 256, 256), "label": torch.tensor([1, 3]), "points": torch.rand(2, 200, 3) - 0.5}
            total = total + weighted_total(shape_terms(model, shapes, model.forward_shapes(shapes)), weights)
        return total

    return stage, stepcheck.step_report(model, loss)


@pytest.mark.parametrize("name", TRAINING_STAGES)
def test_one_step_gives_gradients_to_the_trainable_parts_only(tmp_path, monkeypatch, name):
    stage, report = one_step_report(tmp_path, monkeypatch, name)
    assert stepcheck.problems(report) == [], stepcheck.format_report(report)
    for part, row in report.items():
        assert row["trainable"] == any(under(part, [prefix]) or under(prefix, [part]) for prefix in stage["trainable"]), part


def test_problems_reports_each_kind_of_inconsistency():
    report = {"a": {"trainable": False, "gradient": 0.1, "statistics_moved": False},
              "b": {"trainable": False, "gradient": None, "statistics_moved": True},
              "c": {"trainable": True, "gradient": None, "statistics_moved": False},
              "d": {"trainable": True, "gradient": 0.2, "statistics_moved": True}}
    found = stepcheck.problems(report)
    assert len(found) == 3 and "a is frozen but received a gradient" in found and "c is trainable but received no gradient" in found
