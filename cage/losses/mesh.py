"""Losses of the mesh head (plan tasks P5.3 and P5.4), after Total3D's SVRLoss (total3d/models/loss.py).

Chamfer distance between two point sets A and B: every point looks for its nearest point in the other set,
    chamfer(A, B) = mean_a min_b |a - b|^2 + mean_b min_a |a - b|^2.
It needs no correspondence between the two sets, which is why it can compare a predicted mesh with a scanned one.
The first half alone ("one-way") asks only that A lies on B, and is used when B is known to be incomplete.

Left out of Total3D's recipe: the face (edge classifier) loss and the boundary loss. The edge classifier keeps
Total3D's weights and is never trained in CAGE (see the plan's list of changes).
"""
import torch


def nearest_squared(a, b):
    """a [N, P, 3], b [N, Q, 3] -> [N, P]: squared distance from each point of a to its nearest point of b."""
    return torch.cdist(a.float(), b.float()).min(dim=2).values ** 2


def chamfer(a, b):
    """Symmetric chamfer distance per pair of sets -> [N]."""
    return nearest_squared(a, b).mean(dim=1) + nearest_squared(b, a).mean(dim=1)


def edge_length(vertices, edges, edge_kept=None):
    """Mean squared length of the mesh edges -> scalar. Short, even edges keep the surface smooth; without this term
    chamfer distance alone lets vertices clump. vertices [N, V, 3]; edges [E, 2]; edge_kept bool [N, E] or None."""
    squared = (vertices[:, edges[:, 0]] - vertices[:, edges[:, 1]]).pow(2).sum(dim=-1)
    return squared.mean() if edge_kept is None else (squared * edge_kept).mean()


def mesh_terms(out, true_points, edges):
    """out: MeshNet.forward; true_points [N, Q, 3] sampled from the true surface, in the same frame and size as the
    prediction (Pix3D's normalized model frame) -> {'mesh_chamfer', 'mesh_edge'}, each averaged over both decoders."""
    stages = (out["coarse"], out["vertices"])
    return {"mesh_chamfer": torch.stack([chamfer(v, true_points).mean() for v in stages]).mean(),
            "mesh_edge": torch.stack([edge_length(v, edges, out["edge_kept"]) for v in stages]).mean()}
