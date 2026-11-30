"""The training loop end to end on a synthetic dataset with the small models of tests/tiny.py (cage/train/engine.py):
it learns, it changes only what the stage allows, it resumes, it stops on a bad loss, and its checkpoints produce
predictions that the evaluation can score."""
import json

import pytest

torch = pytest.importorskip("torch")

import synthetic
import tiny
from cage.data import dataset
from cage.eval.evaluate import evaluate_split
from cage.eval.predict import predict_split
from cage.eval.predictions import read_prediction
from cage.train import checkpoint, engine
from cage.train.stages import DEFAULTS, check_stage

IDS = ("a", "b", "c", "d")


def make_stage(**changes):
    stage = {"name": "tiny_frustum", "track": "indoor", **{key: (dict(value) if isinstance(value, dict) else list(value) if isinstance(value, list) else value)
                                                           for key, value in DEFAULTS.items()}}
    stage.update(data={"scenes": {"dataset": "sunrgbd", "batch_size": 2}}, model={"branches": ["frustum"]}, trainable=["frustum"],
                 losses=["frustum"], optimizer={"name": "adam", "lr": 0.003}, schedule={"epochs": 2})
    stage["sources"] = dict(stage["sources"], boxes="gt")
    stage.update(changes)
    check_stage(stage)
    return stage


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Synthetic data under tmp_path/processed, runs under tmp_path/runs, tiny models, tiny detector."""
    synthetic.write_dataset(tmp_path / "processed" / "sunrgbd", IDS)
    monkeypatch.setattr(dataset, "PROCESSED", tmp_path / "processed")
    monkeypatch.setattr(engine, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(engine, "build_model", lambda stage: tiny.tiny_model(tmp_path, stage["model"]["branches"], stage["track"]))
    tiny.use_tiny_detector(monkeypatch)
    torch.manual_seed(0)
    return tmp_path


def read_log(run):
    return [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]


def test_overfitting_four_scenes_lowers_the_loss(workspace):
    stage = make_stage(schedule={"epochs": 40})
    run = engine.train(stage, limit=4, device="cpu", workers=0, log_every=1)
    log = read_log(run)
    first, last = sum(r["total"] for r in log[:5]) / 5, sum(r["total"] for r in log[-5:]) / 5
    assert last < 0.6 * first, (first, last)
    assert run.name == "tiny_frustum_overfit" and (run / "overfit.pt").exists() and not (run / "last.pt").exists()
    assert set(log[0]) >= {"epoch", "step", "lr", "total", "seg", "center", "corner"}       # every term is logged by name


def test_only_the_trainable_branch_changes(workspace):
    stage = make_stage(model={"branches": ["frustum", "detector"]}, losses=["frustum", "consistency"])
    stage["sources"]["boxes"] = "detector"
    check_stage(stage)
    reference = tiny.tiny_model(workspace, ["frustum", "detector"])
    torch.manual_seed(0)
    engine.build_model = lambda s, model=reference: model                      # train this very object, to compare afterwards
    before = {name: value.clone() for name, value in reference.state_dict().items()}
    engine.train(stage, device="cpu", workers=0)
    after = reference.state_dict()
    changed = {name for name in before if not torch.equal(before[name], after[name])}
    assert changed and all(name.startswith("frustum.") for name in changed), sorted(changed)[:5]
    assert "frustum.box.head.1.weight" in changed
    assert not any(name.startswith("detector.") for name in changed)          # weights AND BatchNorm statistics of the frozen detector


def test_a_run_resumes_from_its_last_checkpoint(workspace):
    run = engine.train(make_stage(schedule={"epochs": 1}), device="cpu", workers=0, log_every=1)
    assert torch.load(run / "last.pt", weights_only=True)["epoch"] == 1
    steps_in_first_run = len(read_log(run))
    engine.train(make_stage(schedule={"epochs": 3}), device="cpu", workers=0, log_every=1)
    saved = torch.load(run / "last.pt", weights_only=True)
    log = read_log(run)
    assert saved["epoch"] == 3 and len(log) == 3 * steps_in_first_run          # epochs 2 and 3 were run, epoch 1 was not repeated
    assert [r["step"] for r in log] == list(range(1, len(log) + 1))
    assert json.loads((run / "stage.json").read_text())["name"] == "tiny_frustum"


def test_learning_rate_follows_the_schedule(workspace):
    stage = make_stage(schedule={"epochs": 3, "decay": {"milestones": [1, 2], "gamma": 0.1}})
    log = read_log(engine.train(stage, device="cpu", workers=0, log_every=1))
    per_epoch = len(log) // 3
    assert log[0]["lr"] == pytest.approx(0.003) and log[per_epoch]["lr"] == pytest.approx(0.0003) and log[-1]["lr"] == pytest.approx(0.00003)


def test_a_loss_that_is_not_finite_stops_the_run_and_names_the_terms(workspace, monkeypatch):
    weight = torch.nn.Parameter(torch.tensor(1.0))
    monkeypatch.setattr(engine, "loss_terms", lambda model, kind, batch, stage: {"seg": weight * float("nan"), "center": weight * 1.0})
    with pytest.raises(FloatingPointError, match="seg=nan"):
        engine.train(make_stage(), device="cpu", workers=0)


def test_mixed_scene_and_shape_batches(workspace, monkeypatch):
    """A stage with scenes and shapes draws both kinds of batch; here the shapes come from a stand-in loader."""
    shapes = [{"crop": torch.rand(2, 3, 256, 256), "label": torch.tensor([1, 3]), "points": torch.rand(2, 100, 3) - 0.5}] * 2
    real_make_loader = engine.make_loader
    monkeypatch.setattr(engine, "make_loader", lambda name, *a, **k: shapes if name == "pix3d" else real_make_loader(name, *a, **k))
    stage = make_stage(name="tiny_mesh", data={"scenes": {"dataset": "sunrgbd", "batch_size": 2, "weight": 1}, "shapes": {"batch_size": 2, "weight": 1}},
                       model={"branches": ["mesh"]}, trainable=["mesh.decoders"], frozen_batchnorm=["mesh"], losses=["joint", "mesh"])
    stage["sources"].update(boxes="gt", placement="gt")
    check_stage(stage)
    log = read_log(engine.train(stage, device="cpu", workers=0, log_every=1))
    assert {r["kind"] for r in log} == {"scenes", "shapes"}
    assert any("joint_scene_mesh" in r for r in log) and any("mesh_chamfer" in r for r in log)


def test_predictions_of_a_trained_model_can_be_scored(workspace):
    stage = make_stage(schedule={"epochs": 1})
    run = engine.train(stage, device="cpu", workers=0)
    model = tiny.tiny_model(workspace, ["frustum"])
    checkpoint.load_strict(model, torch.load(run / "last.pt", weights_only=True)["model"], "last.pt")
    predict_split(model.eval(), stage["sources"], "sunrgbd", "train", run / "predictions", device="cpu", workers=0)
    folder = run / "predictions" / "sunrgbd" / "train"
    prediction = read_prediction(folder / "a")
    assert len(prediction["objects"]) == 2 and prediction["masks"].shape == (2, synthetic.HEIGHT, synthetic.WIDTH)
    assert prediction["objects"][0]["class"] in synthetic.CLASSES and len(prediction["objects"][0]["box3d"]["center"]) == 3
    assert prediction["depth"] is None                                         # this model has no geometry branch
    metrics = evaluate_split(folder, "sunrgbd", "train", processed=workspace / "processed")
    assert metrics["samples"] == len(IDS) and "map0.25" in metrics


def test_pix3d_mesh_predictions_can_be_scored(workspace, monkeypatch):
    """predict_shapes writes one mesh per Pix3D sample in the folder layout that evaluate_shape_split reads."""
    import numpy as np
    from PIL import Image
    from cage.data.sample_io import write_splits
    from cage.eval.evaluate import evaluate_shape_split
    from cage.eval.predict import predict_shapes
    root = workspace / "processed" / "pix3d"
    for sample_id in ("1", "2"):
        folder = root / "samples" / sample_id
        folder.mkdir(parents=True)
        Image.fromarray(np.full((40, 30, 3), 120, np.uint8)).save(folder / "crop.png")
        np.save(folder / "points.npy", (np.random.default_rng(0).random((10000, 3)) - 0.5).astype(np.float32))
        (folder / "meta.json").write_text(json.dumps({"dataset": "pix3d", "sample_id": sample_id, "class": "chair", "class_id": 3,
                                                       "split": "test", "occlusion": "none", "truncated": False}))
    write_splits(root, {"test": ["1", "2"]})
    model = tiny.tiny_model(workspace, ["mesh"]).eval()
    predict_shapes(model, "test", workspace / "predictions", device="cpu", workers=0)
    metrics = evaluate_shape_split(workspace / "predictions" / "pix3d" / "test", "test", processed=workspace / "processed")
    assert metrics["samples"] == 2
