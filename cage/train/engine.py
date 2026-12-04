"""The training engine: one loop for every stage (plan tasks F1.2, P4.6, P4.7, P5.2 to P5.4, P6.3).

build_model   builds the branches a stage lists and loads their starting weights
build_loader  yields (kind, batch) pairs, kind = "scenes" or "shapes"
train         the loop: forward, loss terms, weighted total, backward, clip, step, log, checkpoint

What the loop guarantees, whatever the stage:
  - only the parameters under the stage's `trainable` prefixes change (cage/train/freeze.py)
  - frozen parts run in eval mode, so their BatchNorm statistics do not move
  - a loss that is not finite stops the run with the values of all terms, instead of training on NaN
  - a killed job resumes from $CAGE_RUNS/<name>/last.pt, written after every epoch
"""
import json
import time

import torch

from cage.config import REPO, RUNS, resolve
from cage.data.dataset import OccludeCrop
from cage.data.loaders import MixedLoader, make_loader
from cage.losses.terms import scene_terms, shape_terms, weighted_total
from cage.geometry.frames import CAGE_CLASSES
from cage.models.scene import CAGEModel
from cage.train import checkpoint
from cage.train.freeze import describe, format_description, parameter_groups, train_mode
from cage.train.stages import lr_factor, term_weights

# The size templates of the 13 classes come from the two datasets that label them; the room statistics from SUN RGB-D.
TEMPLATE_DATASETS = ("sunrgbd", "kitti_object")
SPHERE_TEMPLATE = "$REPO/total3d/data/sphere2562.pkl"
GRADIENT_CLIP = 1.0                     # the gradient's norm is scaled down to this when it is larger
LOG_EVERY = 20                          # steps


def read_templates():
    """The two configs/size_templates_<dataset>.json files (written by scripts/size_templates.py) ->
    (class sizes [13, 3] in the order of CAGE_CLASSES, SUN RGB-D's layout statistics)."""
    stats = [json.loads((REPO / "configs" / f"size_templates_{dataset}.json").read_text()) for dataset in TEMPLATE_DATASETS]
    sizes = {name: size for per_dataset in stats for name, size in per_dataset["classes"].items()}
    return [sizes[name] for name in CAGE_CLASSES], stats[0].get("layout")


def build_model(stage, pretrained_detector=True):
    """A CAGEModel with the stage's branches, starting weights loaded, on the CPU."""
    from cage.models.instance2d import build_detector
    from cage.models.layout import LayoutHead
    from cage.models.mesh import MeshNet
    from cage.models.moge2 import MoGe2
    from cage.models.pointnet import FrustumNets
    branches = stage["model"]["branches"]
    init = stage["model"].get("init", [])
    templates, layout_stats = read_templates()
    parts = {}
    if "geometry" in branches:
        moge_file = next(entry["file"] for entry in init if entry.get("source") == "moge2")
        parts["geometry"] = MoGe2.from_checkpoint(resolve(moge_file))
        if stage["model"].get("gradient_checkpointing"):
            parts["geometry"].encoder.enable_gradient_checkpointing()
    if "detector" in branches:
        parts["detector"] = build_detector(len(CAGE_CLASSES), pretrained_detector)
    if "frustum" in branches:
        parts["frustum"] = FrustumNets(templates)
    if "layout" in branches:
        encoder = parts["geometry"].encoder
        feature_dim = encoder.dim_features + encoder.output_projections[0].out_channels
        parts["layout"] = LayoutHead(feature_dim, layout_stats["center"], layout_stats["size_lwh"])
    if "mesh" in branches:
        parts["mesh"] = MeshNet(resolve(SPHERE_TEMPLATE))
    model = CAGEModel(num_tokens=stage["model"].get("num_tokens", 1200), **parts)
    for entry in init:
        if entry.get("source") != "moge2":
            loaded = checkpoint.load_init(model, entry, resolve(entry["file"]))
            print(f"loaded {loaded} from {entry['file']}")
    return model


def build_loader(stage, limit=None, workers=8):
    """-> (iterable of (kind, batch), steps per epoch). With scenes and shapes, each step draws one of the two
    with probability proportional to its `weight`, and an epoch is one pass over the scenes."""
    data, loaders, weights = stage["data"], {}, {}
    if data.get("scenes"):
        scenes = data["scenes"]
        loaders["scenes"] = make_loader(scenes["dataset"], "train", scenes["batch_size"], CAGE_CLASSES, extra=scenes.get("extra", ()),
                                        limit=limit, num_workers=workers, point_source=data.get("point_source"),
                                        require_masks=scenes.get("require_masks", False))
        weights["scenes"] = scenes.get("weight", 1)
    if data.get("shapes"):
        shapes = data["shapes"]
        loaders["shapes"] = make_loader("pix3d", "train", shapes["batch_size"], limit=limit, num_workers=workers,
                                        transform=OccludeCrop() if shapes.get("occlude") else None)
        weights["shapes"] = shapes.get("weight", 1)
    if len(loaders) == 1:
        (kind, loader), = loaders.items()
        return [(kind, loader)], len(loader)
    steps = round(len(loaders["scenes"]) * sum(weights.values()) / weights["scenes"])
    return [(None, MixedLoader(loaders, weights, steps))], steps


def batches(sources):
    """Flatten build_loader's result into (kind, batch) pairs for one epoch."""
    for kind, loader in sources:
        for item in loader:
            yield item if kind is None else (kind, item)


def to_device(value, device):
    """Move every tensor inside nested dicts and lists; leave everything else (meta, None) as it is."""
    if torch.is_tensor(value):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {key: to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [to_device(item, device) for item in value]
    return value


def loss_terms(model, kind, batch, stage):
    """Forward pass and unweighted loss terms of one batch -> {name: scalar tensor}."""
    if kind == "shapes":
        return shape_terms(model, batch, model.forward_shapes(batch))
    out = model(batch, stage["sources"])
    return scene_terms(model, batch, out, stage["losses"], stage["weight_2d"])


def make_optimizer(model, stage, steps_per_epoch):
    """-> (optimizer, scheduler). The scheduler is stepped once per training step."""
    settings, schedule = stage["optimizer"], stage["schedule"]
    groups = parameter_groups(model, settings["lr"], settings.get("lr_overrides"))
    if settings["name"] == "sgd":
        optimizer = torch.optim.SGD(groups, lr=settings["lr"], momentum=0.9, weight_decay=settings.get("weight_decay", 0.0))
    else:
        optimizer = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[settings["name"]](
            groups, lr=settings["lr"], weight_decay=settings.get("weight_decay", 0.0))
    floor = (schedule.get("decay") or {}).get("min_lr", 0.0) / settings["lr"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(lr_factor(step, steps_per_epoch, schedule), floor))
    return optimizer, scheduler


def train(stage, limit=None, max_steps=None, device="cuda", workers=8, log_every=LOG_EVERY):
    """Run a stage. limit: train on the first `limit` samples only, without resuming (an overfitting check);
    max_steps: stop after that many steps and log each one (a smoke test). Returns the run folder."""
    run = RUNS / (stage["name"] + ("_overfit" if limit else ""))
    run.mkdir(parents=True, exist_ok=True)
    (run / "stage.json").write_text(json.dumps(stage, indent=1))
    model = build_model(stage).to(device)
    train_mode(model, stage)
    print(format_description(describe(model)))
    sources, steps_per_epoch = build_loader(stage, limit, workers)
    optimizer, scheduler = make_optimizer(model, stage, steps_per_epoch)
    weights, first_epoch, step = term_weights(stage), 0, 0
    if (run / "last.pt").exists() and not limit:
        saved = torch.load(run / "last.pt", map_location=device, weights_only=True)
        checkpoint.load_strict(model, saved["model"], f"{run / 'last.pt'}")
        optimizer.load_state_dict(saved["optimizer"]); scheduler.load_state_dict(saved["scheduler"])
        first_epoch, step = saved["epoch"], saved["epoch"] * steps_per_epoch
        print(f"resumed after epoch {first_epoch}")
    trainable = [p for p in model.parameters() if p.requires_grad]

    for epoch in range(first_epoch, stage["schedule"]["epochs"]):
        train_mode(model, stage)                                    # after any evaluation, and at the start of every epoch
        started = time.time()
        for kind, batch in batches(sources):
            terms = loss_terms(model, kind, to_device(batch, device), stage)
            total = weighted_total(terms, weights)
            step += 1
            if not torch.is_tensor(total) or not total.requires_grad:   # a batch without labels for any listed term
                scheduler.step()
                continue
            if not torch.isfinite(total.detach()):
                raise FloatingPointError(f"step {step}: loss is not finite: " + ", ".join(f"{k}={float(v.detach()):.4g}" for k, v in terms.items()))
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(trainable, GRADIENT_CLIP)
            optimizer.step()
            scheduler.step()
            if step % log_every == 0 or max_steps:
                record = {"epoch": epoch, "step": step, "kind": kind, "lr": optimizer.param_groups[0]["lr"], "total": float(total.detach()),
                          **{name: float(value.detach()) for name, value in terms.items()}}
                with open(run / "log.jsonl", "a") as log:
                    log.write(json.dumps(record) + "\n")
                print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in record.items()), flush=True)
            if max_steps and step >= max_steps:
                return run
        checkpoint.save_checkpoint(run / ("overfit.pt" if limit else "last.pt"), model, optimizer, scheduler, epoch + 1, stage)
        print(f"epoch {epoch + 1} done in {time.time() - started:.0f} s", flush=True)
    return run
