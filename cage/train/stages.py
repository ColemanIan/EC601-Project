"""Stage files: one YAML file per training stage (configs/stages/*.yaml), read and checked here.

CAGE is trained in stages. A stage says which branches exist, which of their parts learn, what stands in for the
branches that are absent or frozen (teacher forcing), which losses are summed, and where the starting weights come
from. Everything a stage does is in its file; scripts/train.py has no per-stage code.

  name: frustum_gt_sunrgbd            the run folder is $CAGE_RUNS/<name>/
  track: indoor                       indoor (sunrgbd, pix3d) or outdoor (kitti)
  data:
    scenes: {dataset: sunrgbd, extra: [], batch_size: 4, weight: 3}       images per step; optional
    shapes: {batch_size: 32, occlude: false, weight: 1}                   pix3d crops per step; optional
    point_source: null                moge2 or moge3: also load that model's cached prediction for every image
  model:
    branches: [frustum]               which of geometry, detector, frustum, layout, mesh are built
    num_tokens: 1200                  MoGe's token count (image resolution inside the encoder)
    init:                             weights loaded before the first step, in order
      - {branches: [detector], file: $CAGE_RUNS/detector_sunrgbd/last.pt}
  sources: {points: gt, intrinsics: gt, gravity: gt, boxes: gt_jitter, placement: null}     see cage/models/scene.py
  trainable: [frustum]                parameter-name prefixes that learn; everything else is frozen
  frozen_batchnorm: []                trainable parts whose BatchNorm statistics must not move
  losses: [frustum]                   groups from cage/losses/weights.py
  loss_weights: {}                    overrides of single term weights
  weight_2d: 0.0                      share of the 2D-3D consistency loss that trains the 2D mask
  optimizer: {name: adam, lr: 0.001, weight_decay: 0.0, lr_overrides: {}}     lr_overrides: prefix -> learning rate
  schedule: {epochs: 200, warmup_steps: 0, decay: {every_epochs: 27, gamma: 0.5, min_lr: 0.00001}}
                                      decay is {every_epochs, gamma, min_lr} or {milestones: [8, 11], gamma: 0.1}
"""
from pathlib import Path

import yaml

from cage.losses.weights import DEFAULT_WEIGHTS, GROUPS, SHAPE_GROUPS

BRANCHES = ("geometry", "detector", "frustum", "layout", "mesh")
SOURCE_CHOICES = {"points": ("model", "gt", "moge2", "moge3"), "intrinsics": ("model", "gt"), "gravity": ("model", "gt"),
                  "boxes": ("detector", "gt", "gt_jitter", None), "placement": ("model", "gt", None)}
INIT_SOURCES = ("cage", "moge2", "total3d_mesh")
# the loss groups whose gradient can reach each branch (consistency reaches the detector only when weight_2d > 0)
GRADIENT_FROM = {"geometry": {"pointmap", "frustum", "consistency", "joint"}, "detector": {"detector", "consistency"},
                 "frustum": {"frustum", "consistency", "joint"}, "layout": {"layout", "joint"}, "mesh": {"mesh", "joint"}}
DEFAULTS = {"data": {}, "model": {}, "trainable": [], "frozen_batchnorm": [], "losses": [], "loss_weights": {}, "weight_2d": 0.0,
            "sources": {"points": "gt", "intrinsics": "gt", "gravity": "gt", "boxes": None, "placement": None}}


def under(name, prefixes):
    """True when the dotted name is one of the prefixes or lies below one: 'geometry.neck.x' is under 'geometry.neck'
    and under 'geometry', and is not under 'geometry.ne'."""
    return any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes)


def check_stage(stage, for_training=True):
    """Raise ValueError with every inconsistency found in a stage dict. Checks that need no model and no data.
    for_training=False skips the checks about losses and trainable parts (a stage file used only to predict)."""
    problems = []
    branches, sources = stage["model"].get("branches", []), stage["sources"]
    scenes, shapes = stage["data"].get("scenes"), stage["data"].get("shapes")
    need = lambda condition, message: problems.append(message) if not condition else None

    need(stage.get("track") in ("indoor", "outdoor"), "track must be indoor or outdoor")
    need(branches and set(branches) <= set(BRANCHES), f"model.branches must be a non-empty subset of {BRANCHES}")
    for key, value in sources.items():
        need(key in SOURCE_CHOICES and value in SOURCE_CHOICES.get(key, ()), f"sources.{key} = {value!r} is not one of {SOURCE_CHOICES.get(key)}")
    for prefix in stage["trainable"] + stage["frozen_batchnorm"] + list(stage["optimizer"].get("lr_overrides", {})):
        need(under(prefix, branches), f"'{prefix}' is not inside a built branch {branches}")
    for group in stage["losses"]:
        need(group in GROUPS, f"losses: unknown group '{group}'; known: {list(GROUPS)}")
    for term in stage["loss_weights"]:
        need(term in DEFAULT_WEIGHTS, f"loss_weights: unknown term '{term}'")
    for entry in stage["model"].get("init", []):
        need(entry.get("source", "cage") in INIT_SOURCES, f"init source must be one of {INIT_SOURCES}")
        need(set(entry.get("branches", [])) <= set(branches), f"init entry loads branches that are not built: {entry}")

    # a branch whose output is used must exist
    need(sources["points"] != "model" or "geometry" in branches, "sources.points = model needs the geometry branch")
    need(sources["gravity"] != "model" or "layout" in branches, "sources.gravity = model needs the layout branch")
    need(sources["boxes"] != "detector" or "detector" in branches, "sources.boxes = detector needs the detector branch")
    need("layout" not in branches or "geometry" in branches, "the layout branch reads the geometry branch's features")
    need("geometry" not in branches or any(e.get("source") == "moge2" for e in stage["model"].get("init", [])),
         "the geometry branch needs an init entry with source: moge2 (MoGe's file also holds the architecture)")
    need(sources["placement"] is None or "mesh" in branches, "sources.placement needs the mesh branch")
    need(sources["placement"] != "model" or "frustum" in branches, "sources.placement = model needs the frustum branch's boxes")
    need(sources["placement"] is None or sources["boxes"] is not None, "sources.placement needs sources.boxes")
    need(sources["points"] not in ("moge2", "moge3") or stage["data"].get("point_source") == sources["points"],
         "sources.points = moge2/moge3 needs data.point_source set to the same name")
    need(stage["track"] == "indoor" or not ({"layout", "mesh"} & set(branches)) and not shapes, "layout, mesh and shapes exist only on the indoor track")
    if for_training:
        need(scenes or shapes, "data needs scenes, shapes or both")
        # a loss group must have something to compare
        requires = {"detector": ["detector"], "pointmap": ["geometry"], "frustum": ["frustum"], "consistency": ["frustum"],
                    "layout": ["layout"], "mesh": ["mesh"], "joint": ["frustum", "mesh"]}
        for group in stage["losses"]:
            need(set(requires.get(group, ())) & set(branches), f"loss group '{group}' needs one of the branches {requires.get(group)}")
        need("pointmap" not in stage["losses"] or sources["points"] == "model", "loss group 'pointmap' needs sources.points = model")
        need("detector" not in stage["losses"] or sources["boxes"] == "detector", "loss group 'detector' needs sources.boxes = detector")
        need(not ({"frustum", "consistency", "joint"} & set(stage["losses"])) or sources["boxes"] is not None,
             "the frustum, consistency and joint loss groups need sources.boxes")
        need(bool(shapes) == bool(set(stage["losses"]) & set(SHAPE_GROUPS)), "data.shapes and the 'mesh' loss group go together")
        need(not scenes or set(stage["losses"]) - set(SHAPE_GROUPS), "data.scenes is set but no scene loss group is listed")
        learns = lambda branch: any(under(prefix, [branch]) for prefix in stage["trainable"])
        need(stage["weight_2d"] == 0 or learns("detector"), "weight_2d > 0 trains the 2D mask, so part of the detector must be trainable")
        # something must learn, and every branch that learns must be reached by a listed loss group
        need(stage["trainable"], "trainable is empty: nothing would learn")
        for branch in branches:
            reaching = GRADIENT_FROM[branch] - ({"consistency"} if branch == "detector" and stage["weight_2d"] == 0 else set())
            need(not learns(branch) or reaching & set(stage["losses"]),
                 f"branch '{branch}' is trainable but none of the loss groups {sorted(reaching)} is listed")
    if problems:
        raise ValueError(f"stage '{stage.get('name')}':\n  " + "\n  ".join(problems))


def load_stage(path, for_training=True):
    """Read a stage file, fill in the defaults, check it, and return the dict."""
    stage = yaml.safe_load(Path(path).read_text())
    for key, default in DEFAULTS.items():
        stage[key] = {**default, **stage[key]} if isinstance(default, dict) and key in stage else stage.get(key, default)
    for key in ("name", "track") + (("optimizer", "schedule") if for_training else ()):
        if key not in stage:
            raise ValueError(f"{path}: missing key '{key}'")
    stage.setdefault("optimizer", {})
    check_stage(stage, for_training)
    return stage


def term_weights(stage):
    """The weight of every term: the defaults of cage/losses/weights.py with the stage's overrides."""
    return {**DEFAULT_WEIGHTS, **stage["loss_weights"]}


def lr_factor(step, steps_per_epoch, schedule):
    """The learning rate at `step` as a multiple of the base rate.

    Warm-up: the factor rises linearly from 1/warmup_steps to 1 over the first warmup_steps steps, because the
    first updates of freshly initialized layers are large and unreliable. Decay: gamma^(number of drops so far),
    with drops either every `every_epochs` epochs or at the listed `milestones` epochs, and never below min_lr
    (given as an absolute rate together with base_lr, see cage/train/engine.py).
    """
    warmup = schedule.get("warmup_steps", 0)
    if step < warmup:
        return (step + 1) / warmup
    decay, epoch = schedule.get("decay") or {}, step // steps_per_epoch
    if "every_epochs" in decay:
        drops = epoch // decay["every_epochs"]
    else:
        drops = sum(epoch >= milestone for milestone in decay.get("milestones", []))
    return decay.get("gamma", 1.0) ** drops
