#!/usr/bin/env python
"""Visual demonstration of copy-paste occlusion (CAGE project plan, section D6).

Three commands. Each saves PNG figures into --out (default: ./occlusion_demo).

  python occlusion_demo.py synthetic     # needs no data: drawn cars on a drawn road
  python occlusion_demo.py kitti         # needs $CAGE_DATA/processed/kitti_object, with KINS masks (plan D3)
  python occlusion_demo.py pix3d         # needs Total3D's Pix3D pickles in $CAGE_DATA/raw/pix3d (plan D5.1)

The script is self-contained. It needs numpy, Pillow and matplotlib, and it does not import the cage package.
Its paste follows the rules of paste_object in cage/data/occlusion.py (plan D6.1). It leaves out the depth map,
which a figure does not need, so it also skips the rule that compares the paste with measured LiDAR depth.
"""
import argparse
import json
import os
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                                   # no display needed, so it runs on a cluster node
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Polygon
from matplotlib.transforms import Bbox
from PIL import Image, ImageFilter

PASTE_CLASSES = ("Car", "Pedestrian", "Cyclist")
C_TARGET, C_PASTE, C_HIDDEN, C_OTHER = "#f28e2b", "#4e79a7", "#e15759", "#9aa0a6"
PIX3D_CLASSES = ["misc", "bed", "bookcase", "chair", "desk", "sofa", "table", "tool", "wardrobe"]


# ---------------------------------------------------------------- geometry (OpenCV camera: x right, y down, z forward)

def box_corners(center, size_lwh, heading):
    """8 corners of a 3D box. Corners 0-3 are the bottom face (y points down). Frustum PointNets order."""
    l, w, h = size_lwh
    x = np.array([l, l, -l, -l, l, l, -l, -l]) / 2
    y = np.array([h, h, h, h, -h, -h, -h, -h]) / 2
    z = np.array([w, -w, -w, w, w, -w, -w, w]) / 2
    c, s = np.cos(heading), np.sin(heading)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])    # rotation about the camera's y axis
    return (R @ np.vstack([x, y, z])).T + np.asarray(center, dtype=float)


def project(points, K):
    """Pinhole projection: [N, 3] camera points -> [N, 2] pixels (u, v)."""
    p = np.atleast_2d(np.asarray(points, dtype=float))
    return np.stack([K[0, 0] * p[:, 0] / p[:, 2] + K[0, 2], K[1, 1] * p[:, 1] / p[:, 2] + K[1, 2]], axis=1)


def radius(box):
    """Half the diagonal of a box's footprint on the ground, in meters."""
    return 0.5 * float(np.hypot(box["size_lwh"][0], box["size_lwh"][1]))


def extent(mask):
    """Pixel bounds of a mask: [x1, y1, x2, y2]."""
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def soft_alpha(mask):
    """The mask blurred by about 5 x 5 pixels, used as a blending weight so the paste has no sharp edge."""
    im = Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.GaussianBlur(radius=1))
    return np.asarray(im, dtype=np.float32)[..., None] / 255.0


# ---------------------------------------------------------------- the copy-paste itself

def paste(t, s, so, rng, min_occ=0.2, max_occ=0.7, min_z=4.0, min_target_h=50):
    """Copy object `so` out of scene `s` and paste it in front of one object of scene `t`.

    A scene is a dict: image uint8 [H, W, 3], instances int [H, W] (object id per pixel, 0 = background),
    objects (list of label dicts), K (3 x 3 intrinsics). Returns a dict describing the pasted scene, or None when
    this random placement breaks a rule. The caller simply tries again.
    """
    Kt, Ks = t["K"], s["K"]
    H, W = t["image"].shape[:2]
    inst = t["instances"]

    # Choose a target: a labeled, unoccluded object, so its visible mask is its complete silhouette.
    targets = [o for o in t["objects"]
               if o["class"] in PASTE_CLASSES and o.get("box3d") and o.get("has_mask") and not o.get("occluded")
               and (inst == o["id"]).any() and o["bbox2d_visible"][3] - o["bbox2d_visible"][1] >= min_target_h]
    if not targets:
        return None
    to = targets[int(rng.integers(len(targets)))]
    tb, sb = to["box3d"], so["box3d"]

    # 1. Depth of the paste: in front of the target, far enough that the two footprints cannot touch.
    far = tb["center"][2] - radius(tb) - radius(sb) - 0.5
    if far < min_z:
        return None
    z_new = float(rng.uniform(max(min_z, far - 8.0), far))
    z_src = float(sb["center"][2])

    # 2. Image scale. An object moved from depth z_src to z_new changes size by z_src / z_new (pinhole model);
    #    the focal-length ratio accounts for two different cameras.
    f = float(Kt[0, 0] / Ks[0, 0] * z_src / z_new)
    if not 0.5 <= f <= 2.0:
        return None                                             # a larger change would blur or pixelate the patch
    src_mask = s["instances"] == so["id"]
    if not src_mask.any():
        return None
    x0, y0, x1, y1 = extent(src_mask)
    x1, y1 = x1 + 1, y1 + 1
    nw, nh = int(round((x1 - x0) * f)), int(round((y1 - y0) * f))
    if nw < 8 or nh < 8:
        return None
    rgb = np.asarray(Image.fromarray(s["image"][y0:y1, x0:x1]).resize((nw, nh), Image.BILINEAR))
    mask = np.asarray(Image.fromarray(src_mask[y0:y1, x0:x1].astype(np.uint8) * 255).resize((nw, nh), Image.BILINEAR)) > 127

    # 3. Position. Pick an image column that crosses the target, then back-project to a 3D position on the
    #    target's ground height, so both objects stand on the same road.
    a, _, b, _ = extent(inst == to["id"])
    u_new = float(rng.uniform(a, b))
    y_new = tb["center"][1] + tb["size_lwh"][2] / 2 - sb["size_lwh"][2] / 2
    x_new = (u_new - Kt[0, 2]) * z_new / Kt[0, 0]
    v_new = Kt[1, 1] * y_new / z_new + Kt[1, 2]
    us, vs = project(sb["center"], Ks)[0]
    left, top = int(round(u_new + f * (x0 - us))), int(round(v_new + f * (y0 - vs)))
    if left < 0 or top < 0 or left + nw > W or top + nh > H:
        return None                                             # keep the whole pasted object inside the image

    # 4. No collision in 3D with any labeled object.
    for o in t["objects"]:
        if o.get("box3d"):
            c = o["box3d"]["center"]
            if np.hypot(c[0] - x_new, c[2] - z_new) < radius(o["box3d"]) + radius(sb) + 0.2:
                return None

    # 5. Compose far to near: objects nearer than the paste, and objects of unknown depth, stay in front of it.
    mask_full = np.zeros((H, W), bool)
    mask_full[top:top + nh, left:left + nw] = mask
    front = np.zeros((H, W), bool)
    for o in t["objects"]:
        if o.get("has_mask") and (not o.get("box3d") or o["box3d"]["center"][2] < z_new):
            front |= inst == o["id"]
    visible = mask_full & ~front
    if visible.sum() < 64:
        return None

    # 6. Amount of occlusion: the target loses 20-70% of its pixels, and no other object loses more than 70%.
    lost = {}
    for o in t["objects"]:
        m = inst == o["id"]
        if o.get("has_mask") and m.any():
            lost[o["id"]] = float((m & visible).sum() / m.sum())
    if not min_occ <= lost[to["id"]] <= max_occ or max(lost.values()) > max_occ:
        return None

    # 7. Pixels: paste, then blend the edge.
    canvas = t["image"].copy()
    canvas[top:top + nh, left:left + nw][mask] = rgb[mask]
    canvas[~visible] = t["image"][~visible]
    alpha = soft_alpha(visible)
    image = (alpha * canvas + (1 - alpha) * t["image"]).round().astype(np.uint8)
    new_id = max(o["id"] for o in t["objects"]) + 1
    instances = inst.copy()
    instances[visible] = new_id

    # 8. Labels of the pasted object. The patch shows the object from one fixed viewing angle, so the heading
    #    relative to the viewing ray must stay the same when the ray changes.
    heading = sb["heading"] - np.arctan2(sb["center"][0], z_src) + np.arctan2(x_new, z_new)
    heading = float((heading + np.pi) % (2 * np.pi) - np.pi)
    new_box = {"center": [float(x_new), float(y_new), z_new], "size_lwh": sb["size_lwh"], "heading": heading}
    return {"image": image, "instances": instances, "visible": visible, "mask_full": mask_full, "target": to,
            "new_id": new_id, "new_box": new_box, "new_class": so["class"], "lost": lost[to["id"]],
            "scale": f, "z_src": z_src, "z_new": z_new}


def occlude_crop(crop, rgba, rng, cover=(0.1, 0.5)):
    """Paste one RGBA cut-out over an object crop (the indoor case). The cut-out covers 10-50% of the crop's area."""
    H, W = crop.shape[:2]
    h, w = rgba.shape[:2]
    scale = np.sqrt(rng.uniform(*cover) * H * W / max((rgba[..., 3] > 0).sum(), 1))
    scale = min(scale, W / w, H / h)
    nw, nh = max(int(round(w * scale)), 1), max(int(round(h * scale)), 1)
    patch = np.asarray(Image.fromarray(rgba).resize((nw, nh), Image.BILINEAR))
    x, y = int(rng.integers(0, W - nw + 1)), int(rng.integers(0, H - nh + 1))
    full = np.zeros((H, W), bool)
    full[y:y + nh, x:x + nw] = patch[..., 3] > 127
    canvas = crop.copy()
    canvas[y:y + nh, x:x + nw][patch[..., 3] > 127] = patch[..., :3][patch[..., 3] > 127]
    alpha = soft_alpha(full)
    return (alpha * canvas + (1 - alpha) * crop).round().astype(np.uint8), full


# ---------------------------------------------------------------- drawing

def draw_box(ax, box, K, color, lw=2.0, ls="-"):
    """Draw the 12 edges of a 3D box on an image axis."""
    c = box_corners(box["center"], box["size_lwh"], box["heading"])
    if (c[:, 2] < 0.3).any():
        return
    uv = project(c, K)
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]:
        ax.plot(uv[[i, j], 0], uv[[i, j], 1], color=color, lw=lw, ls=ls, solid_capstyle="round")


def show(ax, image, title, window=None):
    ax.imshow(image)
    H, W = image.shape[:2]
    x0, y0, x1, y1 = window or (0, 0, W, H)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=11, loc="left")


def padded(box, shape, pad):
    """Grow [x1, y1, x2, y2] by a fraction of its size, clipped to the image."""
    x0, y0, x1, y1 = box
    dx, dy = pad * (x1 - x0) + 12, pad * (y1 - y0) + 12
    return max(0, x0 - dx), max(0, y0 - dy), min(shape[1], x1 + dx), min(shape[0], y1 + dy)


def save_axes(fig, axes, path):
    """Save only the given axes as their own image, for use on a slide."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    bb = Bbox.union([a.get_tightbbox(r) for a in axes]).transformed(fig.dpi_scale_trans.inverted())
    fig.savefig(path, bbox_inches=bb.padded(0.08), dpi=200)


def scene_figure(t, s, so, r, out, name):
    """One figure that tells the whole story: before, after, close-ups, labels, and the view from above."""
    K, to = t["K"], r["target"]
    H, W = t["image"].shape[:2]
    before, after = t["instances"] == to["id"], r["instances"] == to["id"]
    hidden = before & ~after
    fig = plt.figure(figsize=(14, 13.5))
    gs = fig.add_gridspec(4, 4, height_ratios=[1, 1, 1.25, 1.7], hspace=0.28, wspace=0.08)

    ax_b = fig.add_subplot(gs[0, :])
    show(ax_b, t["image"], "1. Target frame before the paste. The target's 3D box label is drawn.")
    draw_box(ax_b, to["box3d"], K, C_TARGET)

    ax_a = fig.add_subplot(gs[1, :])
    show(ax_a, r["image"], f"2. After the paste: the image the model trains on. A {r['new_class'].lower()} copied from "
                           f"another frame now hides {100 * r['lost']:.0f}% of the target.")
    draw_box(ax_a, to["box3d"], K, C_TARGET)
    draw_box(ax_a, r["new_box"], K, C_PASTE)

    union = [min(a, b) for a, b in zip(extent(before)[:2], extent(r["mask_full"])[:2])] + \
            [max(a, b) for a, b in zip(extent(before)[2:], extent(r["mask_full"])[2:])]
    win = padded(union, (H, W), 0.25)
    src_mask = s["instances"] == so["id"]
    ax1, ax2, ax3, ax4 = (fig.add_subplot(gs[2, i]) for i in range(4))
    show(ax1, s["image"], "3a. Copied object (source frame)", padded(extent(src_mask), src_mask.shape, 0.3))
    ax1.contour(src_mask, levels=[0.5], colors=[C_PASTE], linewidths=2)
    show(ax2, t["image"], "3b. Target, fully visible", win)
    ax2.contour(before, levels=[0.5], colors=[C_TARGET], linewidths=2)
    show(ax3, r["image"], "3c. Target, partly hidden", win)
    gray = np.repeat((t["image"].mean(axis=2, keepdims=True) * 0.45).astype(np.uint8), 3, axis=2)
    overlay = gray.astype(np.float32)
    for m, c in [(after, C_TARGET), (r["visible"], C_PASTE), (hidden, C_HIDDEN)]:    # hidden last: it lies under the paste
        rgb = np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.float32)
        overlay[m] = 0.25 * overlay[m] + 0.75 * rgb
    show(ax4, overlay.astype(np.uint8), "3d. What the labels say", win)
    ax4.legend(handles=[Patch(color=C_TARGET, label="target, visible"), Patch(color=C_HIDDEN, label="target, hidden but still labeled"),
                        Patch(color=C_PASTE, label="pasted object")], loc="lower center", bbox_to_anchor=(0.5, -0.36),
               fontsize=8.5, frameon=False, ncol=1)

    # View from above: x to the right, z forward. This is where the paste is checked for collisions.
    ax_t = fig.add_subplot(gs[3, :2])
    zmax = to["box3d"]["center"][2] + 12
    for u in (0, W):
        ax_t.plot([0, (u - K[0, 2]) / K[0, 0] * zmax], [0, zmax], color=C_OTHER, lw=1, ls=":")
    for o in t["objects"]:
        if o.get("box3d") and o["id"] != to["id"]:
            c = box_corners(o["box3d"]["center"], o["box3d"]["size_lwh"], o["box3d"]["heading"])[:4]
            ax_t.add_patch(Polygon(c[:, [0, 2]], closed=True, fc="none", ec=C_OTHER, lw=1.2))
    for box, col, lab in [(to["box3d"], C_TARGET, "target (label unchanged)"), (r["new_box"], C_PASTE, "pasted object (new label)")]:
        c = box_corners(box["center"], box["size_lwh"], box["heading"])[:4]
        ax_t.add_patch(Polygon(c[:, [0, 2]], closed=True, fc=col, ec=col, alpha=0.75))
        ax_t.annotate(lab, (c[:, 0].max(), box["center"][2]), textcoords="offset points", xytext=(8, -3), fontsize=9, color=col)
    ax_t.plot([0, to["box3d"]["center"][0]], [0, to["box3d"]["center"][2]], color=C_TARGET, lw=1, ls="--")
    ax_t.plot(0, 0, marker="^", color="k", ms=9)
    ax_t.annotate("camera", (0, 0), textcoords="offset points", xytext=(8, -2), fontsize=9)
    half = max(8.0, 0.5 * zmax)
    ax_t.set_xlim(-half, half)
    ax_t.set_ylim(-1.5, zmax)
    ax_t.set_aspect("equal")
    ax_t.set_xlabel("x, to the right (m)")
    ax_t.set_ylabel("z, forward (m)")
    ax_t.set_title("4. The same paste seen from above: placed in 3D, not only in the image", fontsize=11, loc="left")
    ax_t.grid(alpha=0.25)

    ax_n = fig.add_subplot(gs[3, 2:])
    ax_n.axis("off")
    nb, tbx = r["new_box"], to["box3d"]
    lines = [
        "How the paste was placed",
        f"  source depth          {r['z_src']:6.1f} m",
        f"  pasted depth          {r['z_new']:6.1f} m   (target at {tbx['center'][2]:.1f} m)",
        f"  image scale           {r['scale']:6.2f}",
        "      = (f_target / f_source) x (z_source / z_pasted)",
        f"  pasted position       x = {nb['center'][0]:.1f} m, on the target's ground height",
        "",
        "What the model is given",
        f"  input                 image with {100 * r['lost']:.0f}% of the target hidden",
        "",
        "What the model must still predict",
        f"  target 3D box         center ({tbx['center'][0]:.1f}, {tbx['center'][1]:.1f}, {tbx['center'][2]:.1f}) m, unchanged",
        "  target full outline   visible + hidden pixels in panel 3d",
        f"  pasted 3D box         center ({nb['center'][0]:.1f}, {nb['center'][1]:.1f}, {nb['center'][2]:.1f}) m, heading {nb['heading']:.2f} rad",
    ]
    ax_n.text(0.04, 0.97, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=9.5, transform=ax_n.transAxes)

    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    save_axes(fig, [ax_b, ax_a], out / f"{name}_before_after.png")
    save_axes(fig, [ax1, ax2, ax3, ax4], out / f"{name}_closeups.png")
    save_axes(fig, [ax_t], out / f"{name}_top_view.png")
    plt.close(fig)
    print(f"wrote {out / name}.png and three panel images; target hidden {100 * r['lost']:.0f}%, scale {r['scale']:.2f}")


# ---------------------------------------------------------------- command: synthetic

def synthetic_scene(cars, seed, W=1242, H=375):
    """A drawn road scene with labeled cars, in the same dict layout as a real sample."""
    rng = np.random.default_rng(seed)
    K = np.array([[721.5, 0, 609.6], [0, 721.5, 172.9], [0, 0, 1.0]])
    v = np.arange(H)[:, None, None]
    sky = np.array([178, 205, 232]) - (v / 173.0) * np.array([30, 25, 15])
    road = np.array([92, 94, 98]) + ((v - 173) / 202.0) * np.array([40, 40, 40])
    image = np.broadcast_to(np.where(v < 173, sky, road), (H, W, 3)).astype(np.uint8).copy()
    inst, objects = np.zeros((H, W), np.int64), []
    size = [3.9, 1.6, 1.5]
    for n, (x, z, heading) in enumerate(sorted(cars, key=lambda c: -c[1])):          # far to near
        center = [x, 1.65 - size[2] / 2, z]
        uv = project(box_corners(center, size, heading), K)
        x0, y0, x1, y1 = [int(round(q)) for q in (uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max())]
        yy, xx = np.mgrid[0:H, 0:W]
        fx, fy = (xx - x0) / max(x1 - x0, 1), (yy - y0) / max(y1 - y0, 1)
        body = (fx >= 0) & (fx <= 1) & (fy >= 0.42) & (fy <= 0.9)
        cabin = (fx >= 0.18) & (fx <= 0.82) & (fy >= 0) & (fy < 0.42)
        wheels = ((np.abs(fx - 0.2) < 0.1) | (np.abs(fx - 0.8) < 0.1)) & (fy > 0.75) & (fy <= 1.0)
        color = rng.integers(60, 230, 3)
        image[body], image[cabin], image[wheels] = color, (color * 0.55).astype(np.uint8), (25, 25, 28)
        m = body | cabin | wheels
        inst[m] = n + 1
        objects.append({"id": n + 1, "class": "Car", "box3d": {"center": center, "size_lwh": size, "heading": heading},
                        "has_mask": True, "occluded": 0, "truncated": 0.0, "bbox2d_visible": [float(q) for q in extent(m)]})
    for o in objects:                                               # nearer cars may cover farther ones
        m = inst == o["id"]
        o["has_mask"] = bool(m.any())
        if o["has_mask"]:
            o["bbox2d_visible"] = [float(q) for q in extent(m)]
    return {"id": f"synthetic{seed}", "image": image, "instances": inst, "objects": objects, "K": K}


def run_synthetic(args):
    t = synthetic_scene([(-2.5, 16.0, -1.45), (3.0, 24.0, -1.7), (7.5, 34.0, -1.57)], seed=1)
    s = synthetic_scene([(1.5, 11.0, -1.3), (-4.0, 19.0, -1.6)], seed=2)
    so = next(o for o in s["objects"] if o["box3d"]["center"][2] < 12)
    rng = np.random.default_rng(args.seed)
    for _ in range(2000):
        r = paste(t, s, so, rng)
        if r:
            return scene_figure(t, s, so, r, args.out, "synthetic")
    raise SystemExit("no valid placement found; try another --seed")


# ---------------------------------------------------------------- command: kitti

def load_scene(root, sid):
    """Read one sample in the plan's scene format (D2.1)."""
    d = root / "samples" / sid
    meta = json.load(open(d / "meta.json"))
    return {"id": sid, "image": np.asarray(Image.open(d / "image.png").convert("RGB")),
            "instances": np.asarray(Image.open(d / "instances.png")).astype(np.int64),
            "objects": json.load(open(d / "objects.json")), "K": np.array(meta["K"], dtype=float)}


def is_source(o):
    """An object that may be copied: labeled, fully visible, and at least 40 pixels tall."""
    return (o["class"] in PASTE_CLASSES and o.get("box3d") and o.get("has_mask") and o.get("occluded") == 0
            and (o.get("truncated") or 0) < 0.15 and o["bbox2d_visible"][3] - o["bbox2d_visible"][1] >= 40)


def run_kitti(args):
    root = args.data / "processed" / args.dataset
    if not (root / "train.txt").exists():
        raise SystemExit(f"{root}/train.txt not found. This command needs the converted KITTI object set with KINS masks "
                         f"(plan D3). Pass --data, or run the 'synthetic' command, which needs no data.")
    ids = [line.strip() for line in open(root / "train.txt") if line.strip()]
    rng = np.random.default_rng(args.seed)
    order = [ids[i] for i in rng.permutation(len(ids))]

    # Source bank: read only the small JSON label files of the first --scan frames.
    bank = []
    for sid in ([args.source] if args.source else order[:args.scan]):
        for o in json.load(open(root / "samples" / sid / "objects.json")):
            if is_source(o):
                bank.append((sid, o["id"]))
    if not bank:
        raise SystemExit("no object qualifies as a source. Check that objects.json holds has_mask, occluded and box3d.")
    print(f"{len(bank)} source objects in the bank")

    made, cache = 0, {}
    for tid in ([args.target] if args.target else order):
        t = load_scene(root, tid)
        for _ in range(args.tries):
            sid, oid = bank[int(rng.integers(len(bank)))]
            if sid == tid:
                continue
            s = cache[sid] if sid in cache else cache.setdefault(sid, load_scene(root, sid))
            so = next(o for o in s["objects"] if o["id"] == oid)
            r = paste(t, s, so, rng, min_target_h=args.min_target_height)
            if r:
                scene_figure(t, s, so, r, args.out, f"kitti_{tid}_from_{sid}")
                made += 1
                break
        if len(cache) > 200:
            cache.clear()
        if made == args.n:
            return
    print(f"made {made} of {args.n} figures; raise --tries or --scan, or lower --min-target-height")


# ---------------------------------------------------------------- command: pix3d

def find_occluder(args, rng):
    """An RGBA cut-out of a real indoor object. Returns (rgba, description)."""
    if args.occluder:
        return np.asarray(Image.open(args.occluder).convert("RGBA")), f"cut-out {Path(args.occluder).name}"
    cuts = sorted((args.data / "processed" / "occluders_indoor").glob("*.png"))
    if cuts:
        p = cuts[int(rng.integers(len(cuts)))]
        return np.asarray(Image.open(p).convert("RGBA")), f"SUN RGB-D cut-out {p.name}"
    root = args.data / "processed" / "sunrgbd"
    if (root / "train.txt").exists():
        ids = [line.strip() for line in open(root / "train.txt") if line.strip()]
        for i in rng.permutation(len(ids))[:200]:
            s = load_scene(root, ids[i])
            for o in s["objects"]:
                m = s["instances"] == o["id"]
                if o.get("has_mask") and m.any():
                    x0, y0, x1, y1 = extent(m)
                    if min(x1 - x0, y1 - y0) >= 64:
                        rgba = np.dstack([s["image"], m.astype(np.uint8) * 255])[y0:y1 + 1, x0:x1 + 1]
                        return rgba, f"{o['class']} cut from SUN RGB-D image {ids[i]}"
    return None, None


def run_pix3d(args):
    src = args.data / "raw" / "pix3d" / "total3d_processed"
    pkls = [Path(args.pkl)] if args.pkl else sorted(p for p in src.rglob("*.pkl") if "flipped" not in p.name)
    if not pkls:
        raise SystemExit(f"no pickles under {src}. This command needs Total3D's Pix3D pickles (plan D5.1). Pass --data or --pkl.")
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    for n in range(args.n):
        p = pkls[int(rng.integers(len(pkls)))]
        data = pickle.load(open(p, "rb"))
        crop = np.asarray(Image.fromarray(np.asarray(data["img"], dtype=np.uint8)[..., :3]).resize((256, 256), Image.BILINEAR))
        points = np.asarray(data["gt_3dpoints"], dtype=np.float32)
        rgba, what = find_occluder(args, rng)
        if rgba is None:                                            # stand-in: a rectangle from another Pix3D crop
            q = pickle.load(open(pkls[int(rng.integers(len(pkls)))], "rb"))
            other = np.asarray(q["img"], dtype=np.uint8)[..., :3]
            rgba, what = np.dstack([other, np.full(other.shape[:2], 255, np.uint8)]), "stand-in: another Pix3D crop (no SUN RGB-D cut-outs found)"
        occluded, covered = occlude_crop(crop, rgba, rng)

        fig = plt.figure(figsize=(15, 4.3))
        axes = [fig.add_subplot(1, 4, i + 1) for i in range(3)]
        show(axes[0], crop, f"1. Pix3D crop ({PIX3D_CLASSES[int(data['class_id'])]})")
        checker = (np.indices(rgba.shape[:2]).sum(axis=0) // 12 % 2 * 40 + 190).astype(np.uint8)[..., None].repeat(3, axis=2)
        alpha = rgba[..., 3:4] / 255.0
        show(axes[1], (alpha * rgba[..., :3] + (1 - alpha) * checker).astype(np.uint8), "2. Occluder cut-out")
        show(axes[2], occluded, f"3. Network input ({100 * covered.mean():.0f}% covered)")
        ax = fig.add_subplot(1, 4, 4, projection="3d")
        k = rng.choice(len(points), size=min(3000, len(points)), replace=False)
        other_axes = [a for a in range(3) if a != args.up]
        ax.scatter(points[k, other_axes[0]], points[k, other_axes[1]], points[k, args.up], s=1.2, c=points[k, args.up], cmap="viridis")
        ax.set_box_aspect(np.ptp(points[:, other_axes + [args.up]], axis=0) + 1e-6)
        ax.set_axis_off()
        ax.view_init(elev=18, azim=-60)
        ax.set_title("4. Target: complete shape, unchanged", fontsize=11)
        fig.suptitle(f"Indoor copy-paste: the input loses pixels, the shape target does not.   Occluder: {what}", fontsize=10, y=0.02, va="bottom")
        path = args.out / f"pix3d_{p.stem}.png"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print("wrote", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["synthetic", "kitti", "pix3d"])
    ap.add_argument("--data", type=Path, default=Path(os.environ.get("CAGE_DATA", ".")), help="data root; default $CAGE_DATA")
    ap.add_argument("--out", type=Path, default=Path("occlusion_demo"), help="folder for the PNG files")
    ap.add_argument("--n", type=int, default=3, help="number of figures to make")
    ap.add_argument("--seed", type=int, default=0, help="change it to get different examples")
    ap.add_argument("--dataset", default="kitti_object", help="kitti: folder under processed/")
    ap.add_argument("--target", help="kitti: sample id of the frame to paste into")
    ap.add_argument("--source", help="kitti: sample id of the frame to copy from")
    ap.add_argument("--scan", type=int, default=400, help="kitti: frames searched for objects to copy")
    ap.add_argument("--tries", type=int, default=60, help="kitti: random placements tried per target frame")
    ap.add_argument("--min-target-height", type=int, default=50, help="kitti: smallest target, in pixels, so the figure is legible")
    ap.add_argument("--pkl", help="pix3d: one pickle file to use")
    ap.add_argument("--occluder", help="pix3d: an RGBA PNG to paste")
    ap.add_argument("--up", type=int, default=1, choices=[0, 1, 2], help="pix3d: which axis of gt_3dpoints is drawn upward")
    a = ap.parse_args()
    {"synthetic": run_synthetic, "kitti": run_kitti, "pix3d": run_pix3d}[a.command](a)