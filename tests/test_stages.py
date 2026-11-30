"""Tests of the stage files (configs/stages/*.yaml) and of cage/train/stages.py. No PyTorch, no data.

The stage files are the description of how CAGE is trained in phases, so they are tested like code:
  - every file passes check_stage
  - the files form a chain: a stage that loads $CAGE_RUNS/<name>/last.pt names an existing stage that owns those branches
  - the table of what learns in each stage (the plan's training rules) is asserted file by file
  - check_stage rejects each kind of inconsistent file
"""
import copy
from pathlib import Path

import pytest

from cage.losses.weights import DEFAULT_WEIGHTS, GROUPS
from cage.train.stages import BRANCHES, check_stage, load_stage, lr_factor, term_weights, under

STAGE_DIR = Path(__file__).resolve().parents[1] / "configs" / "stages"
FILES = sorted(STAGE_DIR.glob("*.yaml"))
PREDICT_ONLY = ("system_indoor", "system_outdoor")


def load(name):
    return load_stage(STAGE_DIR / f"{name}.yaml", for_training=name not in PREDICT_ONLY)


def trained_branches(stage):
    return {branch for branch in BRANCHES if any(under(prefix, [branch]) for prefix in stage["trainable"])}


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_every_stage_file_is_consistent_and_named_after_its_file(path):
    assert load(path.stem)["name"] == path.stem


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_weights_are_loaded_from_a_stage_that_owns_them(path):
    """An init entry '$CAGE_RUNS/<other>/last.pt' must name a stage file whose model holds the branches it loads."""
    for entry in load(path.stem)["model"].get("init", []):
        if entry["file"].startswith("$CAGE_RUNS/"):
            other = load(entry["file"].split("/")[1])
            assert set(entry["branches"]) <= set(other["model"]["branches"]), entry
            assert set(entry["branches"]) & (trained_branches(other) | {"geometry"}), f"{other['name']} does not train {entry['branches']}"


# What learns in each stage. "heads" = MoGe's points, mask and scale heads; the encoder and neck are named separately.
HEADS = {"geometry.points_head", "geometry.mask_head", "geometry.scale_head"}
MESH = {"mesh.encoder", "mesh.decoders"}                     # never mesh.error_estimators
TRAINING_RULES = {
    "detector_sunrgbd": {"detector"}, "detector_kitti": {"detector"}, "detector_kitti_occ": {"detector"},
    "frustum_gt_sunrgbd": {"frustum"}, "frustum_moge2_sunrgbd": {"frustum"}, "frustum_moge3_sunrgbd": {"frustum"},
    "frustum_det_sunrgbd": {"frustum"}, "frustum_det_kitti": {"frustum"}, "frustum_det_kitti_occ": {"frustum"},
    "pointmap_sunrgbd": HEADS, "pointmap_kitti": HEADS,
    "layout_sunrgbd": {"layout"},
    "mesh_clean": MESH, "mesh_occluded": MESH, "mesh_placement": MESH,
    "joint_indoor_1": HEADS | MESH | {"detector", "frustum", "layout"},
    "joint_indoor_2": HEADS | MESH | {"detector", "frustum", "layout", "geometry.encoder", "geometry.neck"},
    "joint_outdoor_1": HEADS | {"detector", "frustum"},
    "joint_outdoor_2": HEADS | {"detector", "frustum", "geometry.encoder", "geometry.neck"},
    "ablation_indoor_no_consistency": HEADS | MESH | {"detector", "frustum", "layout"},
    "ablation_indoor_moge3": MESH | {"detector", "frustum", "layout"},
}


def test_the_rules_table_covers_every_training_stage():
    assert set(TRAINING_RULES) == {path.stem for path in FILES} - set(PREDICT_ONLY)


@pytest.mark.parametrize("name", sorted(TRAINING_RULES))
def test_trainable_parts_match_the_training_rules(name):
    stage = load(name)
    assert set(stage["trainable"]) == TRAINING_RULES[name]
    assert "geometry.normal_head" not in stage["trainable"] and "mesh.error_estimators" not in stage["trainable"]


@pytest.mark.parametrize("name", sorted(TRAINING_RULES))
def test_stage_rules_that_hold_for_every_file(name):
    stage = load(name)
    if "mesh" in trained_branches(stage):                       # the mesh head's BatchNorm statistics stay Total3D's
        assert "mesh" in stage["frozen_batchnorm"]
    if "detector" not in trained_branches(stage):               # a frozen detector cannot learn from the 3D side
        assert stage["weight_2d"] == 0
    if stage["track"] == "outdoor":
        assert not {"layout", "mesh"} & set(stage["model"]["branches"]) and stage["sources"]["gravity"] == "gt"
    if name.startswith("joint_") and name.endswith("_2"):       # stage 2 continues stage 1 and lowers the encoder's rate
        first = name[:-1] + "1"
        assert any(entry["file"] == f"$CAGE_RUNS/{first}/last.pt" for entry in stage["model"]["init"])
        assert stage["optimizer"]["lr_overrides"]["geometry.encoder"] < stage["optimizer"]["lr"]


def test_joint_stages_use_only_predicted_inputs():
    for name in ("joint_indoor_1", "joint_indoor_2"):
        assert load(name)["sources"] == {"points": "model", "intrinsics": "model", "gravity": "model", "boxes": "detector", "placement": "model"}


def test_term_weights_are_the_defaults_with_the_stage_overrides():
    stage = copy.deepcopy(load("frustum_gt_sunrgbd"))
    assert term_weights(stage) == DEFAULT_WEIGHTS
    stage["loss_weights"] = {"corner": 3.0}
    assert term_weights(stage)["corner"] == 3.0 and term_weights(stage)["seg"] == DEFAULT_WEIGHTS["seg"]
    assert len(DEFAULT_WEIGHTS) == sum(len(group) for group in GROUPS.values())        # no term name is used twice


# ---------------------------------------------------------------- check_stage rejects inconsistent files

def broken(name, **changes):
    stage = copy.deepcopy(load(name))
    for path, value in changes.items():
        target, keys = stage, path.split("__")
        for key in keys[:-1]:
            target = target[key]
        target[keys[-1]] = value
    return stage


@pytest.mark.parametrize("name, changes, message", [
    ("frustum_gt_sunrgbd", {"sources__points": "model"}, "needs the geometry branch"),
    ("frustum_gt_sunrgbd", {"sources__boxes": "detector"}, "needs the detector branch"),
    ("frustum_gt_sunrgbd", {"sources__points": "moge2"}, "data.point_source"),
    ("frustum_gt_sunrgbd", {"sources__boxes": "ground_truth"}, "is not one of"),
    ("frustum_gt_sunrgbd", {"trainable": ["frustrum"]}, "not inside a built branch"),
    ("frustum_gt_sunrgbd", {"trainable": []}, "nothing would learn"),
    ("frustum_gt_sunrgbd", {"losses": ["layout"]}, "needs one of the branches"),
    ("frustum_gt_sunrgbd", {"losses": ["frustums"]}, "unknown group"),
    ("frustum_gt_sunrgbd", {"loss_weights": {"corners": 1.0}}, "unknown term"),
    ("frustum_gt_sunrgbd", {"sources__boxes": None}, "need sources.boxes"),
    ("frustum_det_sunrgbd", {"weight_2d": 0.5}, "part of the detector must be trainable"),
    ("frustum_det_sunrgbd", {"trainable": ["frustum", "detector"]}, "is trainable but none of the loss groups"),
    ("layout_sunrgbd", {"model__branches": ["layout"]}, "reads the geometry branch"),
    ("pointmap_sunrgbd", {"sources__points": "gt"}, "needs sources.points = model"),
    ("pointmap_sunrgbd", {"model__init": []}, "source: moge2"),
    ("mesh_clean", {"losses": []}, "go together"),
    ("detector_kitti", {"model__branches": ["detector", "mesh"]}, "only on the indoor track"),
    ("joint_indoor_1", {"sources__placement": "model", "model__branches": ["geometry", "detector", "layout", "mesh"]}, "needs the frustum branch"),
])
def test_check_stage_names_the_inconsistency(name, changes, message):
    with pytest.raises(ValueError, match=message):
        check_stage(broken(name, **changes))


# ---------------------------------------------------------------- small functions

def test_under_respects_name_boundaries():
    assert under("geometry.neck.0.weight", ["geometry.neck"]) and under("geometry.neck", ["geometry"])
    assert under("frustum", ["frustum"]) and not under("geometry.necklace", ["geometry.neck"])
    assert not under("geometry", ["geometry.neck"])


def test_warmup_rises_linearly_to_one():
    schedule = {"warmup_steps": 4}
    assert [lr_factor(step, 100, schedule) for step in range(5)] == [0.25, 0.5, 0.75, 1.0, 1.0]


def test_milestone_decay_drops_at_the_listed_epochs():
    schedule = {"decay": {"milestones": [8, 11], "gamma": 0.1}}
    factors = [lr_factor(epoch * 10, 10, schedule) for epoch in (0, 7, 8, 10, 11, 12)]
    assert factors == pytest.approx([1, 1, 0.1, 0.1, 0.01, 0.01])


def test_periodic_decay_halves_every_period():
    schedule = {"decay": {"every_epochs": 27, "gamma": 0.5}}
    assert [lr_factor(epoch * 5, 5, schedule) for epoch in (0, 26, 27, 54, 81)] == [1, 1, 0.5, 0.25, 0.125]


def test_no_decay_keeps_the_rate():
    assert lr_factor(10_000, 10, {"epochs": 20}) == 1.0
