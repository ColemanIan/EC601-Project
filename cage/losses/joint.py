"""Losses that tie CAGE's branches to each other (plan tasks P5.4 and P6.1).

Each one compares the output of one branch with the output of another, or with a label of a different kind, so its
gradient reaches several branches at once. After Total3D's JointLoss and ReconLoss (total3d/models/loss.py), except
mesh_frustum_loss, which is CAGE's own.
"""
import torch
import torch.nn.functional as F

from cage.geometry import torch_ops as tg
from cage.losses.mesh import nearest_squared
from cage.losses.pointmap import spread

OBSERVED_POINTS = 1024       # labeled depth points per object used by scene_mesh_loss


def reprojected_box2d(box7, R_gravity, K, width, height):
    """The 2D extent of a 3D box's projection, clipped to the image. box7 [N, 7] upright frame; R_gravity, K [N, 3, 3];
    width, height [N] in pixels -> [N, 4] (x0, y0, x1, y1)."""
    corners_camera = tg.box3d_corners(box7) @ R_gravity                              # rows: p_C = R^T p_U
    pixels = tg.project_points(corners_camera, K)                                   # [N, 8, 2]
    low, high = pixels.min(dim=1).values, pixels.max(dim=1).values
    limit = torch.stack([width - 1, height - 1], dim=-1).to(pixels.dtype)
    return torch.cat([torch.minimum(low.clamp(min=0), limit), torch.minimum(high.clamp(min=0), limit)], dim=-1)


def box2d_loss(box7, R_gravity, K, width, height, true_boxes2d):
    """Smooth L1 between the re-projected box and the labeled amodal 2D box, both divided by half the image size
    (Total3D divides by the principal point). A 3D box that is right in depth but wrong in size or position across
    the view shows up here, in pixels, which the camera measures best."""
    half = torch.stack([width, height, width, height], dim=-1).to(box7.dtype) / 2.0
    return F.smooth_l1_loss(reprojected_box2d(box7, R_gravity, K, width, height) / half, true_boxes2d / half)


def physical_violation(box7, layout7):
    """How far each object box reaches outside its room -> [N, 3] meters along the room's own axes (0 = inside).

    The object's corners are written in the room's frame; a coordinate beyond the room's half size is a violation.
    Total3D compares world-axis-aligned extents instead, which is the same thing for a room aligned with the axes.
    """
    corners = tg.box3d_corners(box7) - layout7[:, None, :3]
    local = corners @ tg.rot_y(layout7[:, 6])                                       # rows: R^T (p - c)
    half = torch.stack([layout7[:, 3], layout7[:, 5], layout7[:, 4]], dim=-1) / 2.0
    return F.relu(local.abs() - half[:, None]).max(dim=1).values


def scene_mesh_loss(mesh_camera, observed, observed_valid):
    """One-way chamfer from the labeled depth points of each object to its placed mesh -> scalar, meters^2.

    mesh_camera [n, V, 3]; observed [n, P, 3] camera frame; observed_valid bool [n, P]. Only the visible side of an
    object has depth points, so the loss asks that the observed surface lies ON the mesh, and says nothing about
    the rest of the mesh (the shape loss on Pix3D keeps the back of the shape sensible).
    """
    if not observed_valid.any():
        return mesh_camera.sum() * 0.0
    return nearest_squared(observed, mesh_camera)[observed_valid].mean()


def mesh_frustum_loss(mesh_upright, frustum_points, foreground, valid):
    """One-way chamfer from each object's PREDICTED foreground points to its placed mesh -> scalar. Needs no labels.

    frustum_points [n, M, 3] in the same frame as mesh_upright; foreground [n, M] is the 3D segmentation's
    probability, used as a fixed weight. The gradient reaches the mesh, the box that places it, and the point map.
    """
    weight = foreground.detach() * valid
    return (weight * nearest_squared(frustum_points, mesh_upright)).sum() / weight.sum().clamp(min=1e-6)


def observed_object_points(batch, proposals, rows, count=OBSERVED_POINTS):
    """The labeled depth points inside each matched object's visible mask -> (points [n, count, 3] camera frame,
    valid bool [n, count]). Objects with fewer points are padded with invalid entries; unmatched rows are all invalid."""
    true_points = tg.unproject_depth(batch["depth"], batch["K"])
    points = true_points.new_zeros(len(rows), count, 3)
    valid = torch.zeros(len(rows), count, dtype=torch.bool, device=points.device)
    for k, n in enumerate(rows.tolist()):
        b, j = int(proposals["batch_idx"][n]), int(proposals["match"][n])
        if j < 0:
            continue
        pixels = torch.nonzero((batch["instances"][b] == batch["instance_ids"][b][j]) & (batch["depth"][b] > 0))
        pixels = pixels[spread(len(pixels), count, pixels.device)]
        points[k, :len(pixels)], valid[k, :len(pixels)] = true_points[b, pixels[:, 0], pixels[:, 1]], True
    return points, valid


def joint_terms(out, batch):
    """Unweighted joint terms for one scene batch -> {name: scalar}; a term is absent when its inputs are.

      joint_box2d          box2d_loss over the proposals matched to a labeled object
      joint_physical       mean squared physical_violation of the predicted boxes against the PREDICTED room, over the
                           objects of images with a labeled room (an outdoor image has no room to stay inside)
      joint_scene_mesh     scene_mesh_loss            joint_mesh_frustum     mesh_frustum_loss
    """
    terms = {}
    proposals = out.get("proposals")
    if proposals is None:
        return terms
    image, match = proposals["batch_idx"], proposals["match"]
    matched = torch.nonzero(match >= 0)[:, 0]
    if "boxes3d" in out and len(matched):
        b = image[matched]
        size = torch.tensor([[batch["meta"][i]["width"], batch["meta"][i]["height"]] for i in b.tolist()], device=b.device)
        true_boxes = torch.stack([batch["boxes2d"][i][j] for i, j in zip(b.tolist(), match[matched].tolist())])
        terms["joint_box2d"] = box2d_loss(out["boxes3d"][matched], out["R_gravity"][b], out["K"][b], size[:, 0], size[:, 1], true_boxes)
    if "boxes3d" in out and "layout_box" in out:
        in_room = torch.tensor([batch["layout"][b] is not None for b in image.tolist()], dtype=torch.bool, device=image.device)
        if in_room.any():
            terms["joint_physical"] = physical_violation(out["boxes3d"][in_room], out["layout_box"][image[in_room]]).pow(2).mean()
    if "mesh_camera" in out:
        rows = out["mesh_rows"]
        observed, observed_valid = observed_object_points(batch, proposals, rows)
        terms["joint_scene_mesh"] = scene_mesh_loss(out["mesh_camera"], observed, observed_valid)
        if "frustum" in out:
            frustums = out["frustums"]
            upright = tg.from_frustum_frame(frustums["xyz"][rows], frustums["angle"][rows])
            terms["joint_mesh_frustum"] = mesh_frustum_loss(out["mesh_upright"], upright, out["frustum"]["foreground"][rows], frustums["valid"][rows])
    return terms
