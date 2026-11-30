"""Which parameters learn, and which layers run in training mode (plan tasks P5.3b and P6.3).

Freezing a part of a network takes TWO separate switches, and forgetting the second is a classic silent error:

  1. requires_grad = False on its parameters: the optimizer no longer changes them.
  2. .eval() on its BatchNorm (and Dropout) layers. A BatchNorm layer in training mode replaces its stored mean
     and variance with a running average of the batches it sees, on every forward pass, with or without
     gradients. A "frozen" network left in training mode therefore drifts away from the statistics its weights
     were trained with.

model.train() switches every layer back to training mode, so set_modes must run after every model.train(). The
training loop calls train_mode(model, stage), which does both.

Rules applied by set_modes:
  - a BRANCH with no trainable parameter runs entirely in eval mode
  - a BatchNorm layer whose own weight and bias are frozen runs in eval mode
  - a BatchNorm layer under a `frozen_batchnorm` prefix runs in eval mode even though it learns its weight and
    bias (used for the mesh head: its batches of objects are small and varied, so its statistics stay Total3D's)
"""
import torch.nn as nn

from cage.train.stages import BRANCHES, under

BATCHNORM = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)


def set_trainable(model, prefixes):
    """requires_grad = True exactly for the parameters whose name lies under one of `prefixes`. Every prefix must
    match at least one parameter; a typo would otherwise freeze the part it meant to train."""
    names = [name for name, _ in model.named_parameters()]
    unused = [prefix for prefix in prefixes if not any(under(name, [prefix]) for name in names)]
    if unused:
        raise ValueError(f"trainable prefixes that match no parameter: {unused}")
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(under(name, prefixes))


def set_modes(model, frozen_batchnorm=()):
    """Put the model in training mode, then apply the three rules in this file's header."""
    model.train()
    for branch in BRANCHES:
        module = getattr(model, branch, None)
        if module is not None and not any(p.requires_grad for p in module.parameters()):
            module.eval()
    for name, module in model.named_modules():
        if isinstance(module, BATCHNORM):
            learns = any(p.requires_grad for p in module.parameters())
            if not learns or under(name, frozen_batchnorm):
                module.eval()


def train_mode(model, stage):
    set_trainable(model, stage["trainable"])
    set_modes(model, stage["frozen_batchnorm"])


def parameter_groups(model, base_lr, lr_overrides=None):
    """Optimizer groups over the trainable parameters: one per entry of lr_overrides (prefix -> learning rate; the
    longest matching prefix wins) and one with base_lr for the rest."""
    lr_overrides = lr_overrides or {}
    groups = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            matching = [prefix for prefix in lr_overrides if under(name, [prefix])]
            lr = lr_overrides[max(matching, key=len)] if matching else base_lr
            groups.setdefault(float(lr), []).append(parameter)
    return [{"params": parameters, "lr": lr} for lr, parameters in groups.items()]


def describe(model, depth=2):
    """One row per part of the model (name cut at `depth` levels): parameters, trainable parameters, and how many of
    its BatchNorm layers are in training mode. This table is the first thing to read before starting a stage."""
    rows = {}
    cut = lambda name: ".".join(name.split(".")[:depth])
    for name, parameter in model.named_parameters():
        row = rows.setdefault(cut(name), {"parameters": 0, "trainable": 0, "batchnorm": 0, "batchnorm_training": 0})
        row["parameters"] += parameter.numel()
        row["trainable"] += parameter.numel() if parameter.requires_grad else 0
    for name, module in model.named_modules():
        if isinstance(module, BATCHNORM) and cut(name) in rows:
            rows[cut(name)]["batchnorm"] += 1
            rows[cut(name)]["batchnorm_training"] += int(module.training)
    return rows


def format_description(rows):
    lines = [f"{'part':34s} {'parameters':>12s} {'trainable':>12s}   BatchNorm layers updating statistics"]
    for name, row in rows.items():
        lines.append(f"{name:34s} {row['parameters']:12,d} {row['trainable']:12,d}   {row['batchnorm_training']} of {row['batchnorm']}")
    total = sum(r["parameters"] for r in rows.values()), sum(r["trainable"] for r in rows.values())
    return "\n".join(lines + [f"{'total':34s} {total[0]:12,d} {total[1]:12,d}"])
