"""Saving and loading weights. Every load is STRICT: a key that is missing or left over is an error that lists the
keys, never a silent skip. A network that quietly keeps random weights in one layer still runs and still produces
numbers, which makes that the most expensive kind of mistake to find later.

Three kinds of file are read:
  cage          a checkpoint written by save_checkpoint: {"model": state_dict of CAGEModel, ...}. Branches are
                loaded one at a time by name, so a stage can take the detector from one run and the frustum
                networks from another.
  moge2         MoGe's model.pt: {"model_config": ..., "model": state_dict}. Read by MoGe2.from_checkpoint.
  total3d_mesh  Total3D's checkpoint, written by its CheckpointIO (total3d/net_utils/utils.py):
                {"net": state_dict, "epoch": ..., "min_loss": ..., and in training files "optimizer", "scheduler"}.
                The mesh network's keys start with "mesh_reconstruction."; a "module." segment appears in keys of
                networks saved from inside nn.DataParallel. Both the full pretrained model and the separate
                pretrained Mesh Generation Net of Total3D's README have this layout.

The functions on dictionaries of keys (strip_prefix, branch_state, key_differences) are plain Python and are tested
without PyTorch.
"""
from pathlib import Path

TOTAL3D_MESH_PREFIX = "mesh_reconstruction."
STATE_KEYS = ("model", "net", "model_state_dict", "state_dict")      # where checkpoints of different origins keep weights


def strip_prefix(state, prefix):
    """Keep the entries whose key starts with `prefix`, and remove the prefix from their keys."""
    return {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}


def branch_state(state, branch):
    """The entries of a CAGEModel state_dict that belong to one branch, keyed as that branch's own state_dict."""
    return strip_prefix(state, branch + ".")


def without_data_parallel(key):
    """Remove every "module." segment that nn.DataParallel adds: "module.a.module.b" -> "a.b". No CAGE or Total3D
    layer is named "module", so nothing else is removed."""
    return ".".join(part for part in key.split(".") if part != "module")


def state_of(checkpoint):
    """The state_dict inside a loaded checkpoint file, whichever of STATE_KEYS holds it (or the file itself, when it
    is a bare state_dict)."""
    for key in STATE_KEYS:
        if key in checkpoint:
            return checkpoint[key]
    if all(hasattr(value, "shape") for value in checkpoint.values()):
        return checkpoint
    raise KeyError(f"no weights found: the file's top-level keys are {list(checkpoint)}, none of {STATE_KEYS}")


def total3d_mesh_state(state):
    """Total3D's state_dict -> the mesh network's entries under MeshNet's key names."""
    return strip_prefix({without_data_parallel(key): value for key, value in state.items()}, TOTAL3D_MESH_PREFIX)


def key_differences(expected, found):
    """-> (missing, unexpected): keys the module has that the file lacks, and keys of the file the module lacks."""
    return sorted(set(expected) - set(found)), sorted(set(found) - set(expected))


def load_strict(module, state, what):
    """module.load_state_dict(state) with an error message that names `what` and lists every differing key."""
    missing, unexpected = key_differences(module.state_dict().keys(), state.keys())
    if missing or unexpected:
        raise KeyError(f"{what}: {len(missing)} keys missing from the file {missing[:8]}; "
                       f"{len(unexpected)} keys in the file that the module does not have {unexpected[:8]}")
    module.load_state_dict(state, strict=True)        # also checks every tensor's shape


def save_checkpoint(path, model, optimizer=None, scheduler=None, epoch=0, stage=None):
    """Write {"model", "optimizer", "scheduler", "epoch", "stage"} atomically (to a temporary file, then renamed), so
    a job killed while saving leaves the previous checkpoint intact."""
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "epoch": epoch, "stage": stage,
                "optimizer": optimizer.state_dict() if optimizer else None,
                "scheduler": scheduler.state_dict() if scheduler else None}, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)


def load_init(model, entry, file):
    """Apply one `model.init` entry of a stage file: load `file` into the listed branches of `model`.

    entry: {"source": "cage" (default) or "total3d_mesh", "branches": [...]}. Returns the branch names loaded.
    (source "moge2" is handled when the geometry branch is built, because the file also holds its configuration.)
    """
    import torch
    source = entry.get("source", "cage")
    checkpoint = torch.load(file, map_location="cpu", weights_only=source == "cage")
    if source == "total3d_mesh":
        load_strict(model.mesh, total3d_mesh_state(state_of(checkpoint)), f"{file} -> mesh")
        return ["mesh"]
    for branch in entry["branches"]:
        load_strict(getattr(model, branch), branch_state(checkpoint["model"], branch), f"{file} -> {branch}")
    return list(entry["branches"])
