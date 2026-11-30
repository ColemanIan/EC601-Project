"""One training step under a microscope (plan task P6.3, "step check"): which parts received a gradient, and whose
BatchNorm statistics moved. scripts/check_stage.py prints the table; tests/test_freeze.py asserts on it.

Reading the table for a correct stage:
  - a frozen part has gradient "none" and statistics "fixed"
  - a trainable part has a gradient > 0. A trainable part with gradient 0 or "none" is not connected to any
    listed loss: either the stage file lists the wrong losses, or a .detach() cuts the graph on the way.
"""
import torch

from cage.train.freeze import BATCHNORM


def batchnorm_statistics(model):
    return {name: module.running_mean.clone() for name, module in model.named_modules() if isinstance(module, BATCHNORM)}


def step_report(model, loss_function, depth=2):
    """Run loss_function() once (it must do the forward pass and return a scalar), backpropagate, and report.

    -> {part: {"trainable": bool, "gradient": largest |gradient| over its parameters or None, "statistics_moved": bool}}
    The model's parameters are not changed (no optimizer step); its BatchNorm statistics are, exactly as they
    would be in training, which is what the report measures.
    """
    cut = lambda name: ".".join(name.split(".")[:depth])
    before = batchnorm_statistics(model)
    model.zero_grad(set_to_none=True)
    loss_function().backward()
    report = {}
    for name, parameter in model.named_parameters():
        row = report.setdefault(cut(name), {"trainable": False, "gradient": None, "statistics_moved": False})
        row["trainable"] |= parameter.requires_grad
        if parameter.grad is not None:
            row["gradient"] = max(row["gradient"] or 0.0, float(parameter.grad.abs().max()))
    for name, mean in batchnorm_statistics(model).items():
        if cut(name) in report and not torch.equal(mean, before[name]):
            report[cut(name)]["statistics_moved"] = True
    return report


def problems(report):
    """The rows of a report that contradict the freezing rules -> list of sentences (empty = the stage is consistent)."""
    found = []
    for part, row in report.items():
        if not row["trainable"] and row["gradient"] is not None:
            found.append(f"{part} is frozen but received a gradient")
        if not row["trainable"] and row["statistics_moved"]:
            found.append(f"{part} is frozen but its BatchNorm statistics moved")
        if row["trainable"] and not row["gradient"]:
            found.append(f"{part} is trainable but received no gradient")
    return found


def format_report(report):
    lines = [f"{'part':34s} {'trainable':>9s} {'max |gradient|':>15s}   BatchNorm statistics"]
    for part, row in report.items():
        gradient = "none" if row["gradient"] is None else f"{row['gradient']:.3e}"
        lines.append(f"{part:34s} {'yes' if row['trainable'] else 'no':>9s} {gradient:>15s}   {'moved' if row['statistics_moved'] else 'fixed'}")
    return "\n".join(lines)
