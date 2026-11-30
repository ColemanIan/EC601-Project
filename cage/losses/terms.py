"""From a model output to the loss terms of a stage. The table of term names and weights is cage/losses/weights.py.

scene_terms and shape_terms return UNWEIGHTED terms, so the log shows each term in its own units; weighted_total
applies the weights.
"""
from cage.losses import frustum as frustum_losses
from cage.losses.joint import joint_terms
from cage.losses.layout import layout_terms
from cage.losses.mesh import mesh_terms
from cage.losses.pointmap import pointmap_terms
from cage.losses.weights import GROUPS  # noqa: F401  (re-exported for callers that already import this module)
from cage.models.frustum import box_targets, frustum_labels

def scene_terms(model, batch, out, groups, weight_2d=0.0):
    """Unweighted terms of the listed groups for one scene batch -> {name: scalar}.

    A term is absent when the batch gives it nothing to work on (no labeled layout, fewer than 2 proposals, ...).
    weight_2d: the share of the 2D-3D consistency loss that trains the 2D mask (0 while the detector is frozen).
    """
    terms = {}
    if "detector" in groups and "detector_losses" in out:
        terms.update({"det_" + name.removeprefix("loss_"): value for name, value in out["detector_losses"].items()})
    if "pointmap" in groups:
        geometry = out["geometry"]
        terms.update(pointmap_terms({"points": geometry["points_affine"], "mask": geometry["mask"], "metric_scale": geometry["metric_scale"]}, batch))
    if "layout" in groups:
        terms.update(layout_terms(out["layout"], batch, model.layout))
    if "frustum" in out:
        frustums, match = out["frustums"], out["proposals"]["match"]
        if "frustum" in groups:
            labels = frustum_labels(frustums, batch, match)
            target = box_targets(frustums, batch, match, out["R_gravity"], model.frustum.templates)
            terms.update(frustum_losses.frustum_terms(out["frustum"], labels, target, model.frustum.templates))
        if "consistency" in groups:
            terms["mask_consistency"] = frustum_losses.mask_consistency_loss(out["frustum"]["foreground"], frustums["features"][..., 3],
                                                                             frustums["valid"], weight_2d)
    if "joint" in groups:
        terms.update(joint_terms(out, batch))
    return terms


def shape_terms(model, batch, out):
    """Unweighted terms for one Pix3D batch: the mesh head against the sampled true surface."""
    return mesh_terms(out, batch["points"], model.mesh.edges)


def weighted_total(terms, weights):
    """sum of weights[name] * terms[name]. Every term must have a weight: a missing one is a KeyError, never a silent 0."""
    return sum(weights[name] * value for name, value in terms.items())
