#!/usr/bin/env python
"""Write 2D preview images of every CAGE dataset, read straight from the raw downloads.

  python dataset_previews.py                           # all five datasets, 4 samples each
  python dataset_previews.py --only kins pix3d --n 8   # some datasets, more samples
  python dataset_previews.py --seed 1                  # different samples

Output: PNG files in ./dataset_previews (or --out), named <dataset>_<sample>.png.

The script reads the raw folder layout of the project plan (Datasets tab) under $CAGE_DATA/raw. Each location
can be overridden with its own option; run with --help to see them. It does not need the converted (processed)
datasets and does not import the cage package.

Needs numpy, Pillow and matplotlib. pycocotools is used only if a KINS mask is stored as compressed RLE.
A dataset that fails prints its error and the script goes on to the next one.
"""
import argparse
import json
import os
import pickle
import traceback
from itertools import islice
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                                   # no display needed on a cluster node
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle
from PIL import Image, ImageDraw

DPI = 150
DEPTH_CMAP = "turbo"
PALETTE = [plt.get_cmap("tab20")(i)[:3] for i in range(20)]
KITTI_COLORS = {"Car": "#4e79a7", "Van": "#76b7b2", "Truck": "#59a14f", "Pedestrian": "#e15759", "Person_sitting": "#ff9da7",
                "Cyclist": "#f28e2b", "Tram": "#b07aa1", "Misc": "#9c755f"}
PIX3D_CLASSES = ["misc", "bed", "bookcase", "chair", "desk", "sofa", "table", "tool", "wardrobe"]   # Total3D's order
# NYU-40 class names in the order Total3D uses (configs/data_config.py). boxes["size_cls"] indexes this list.
NYU40 = ["void", "wall", "floor", "cabinet", "bed", "chair", "sofa", "table", "door", "window", "bookshelf", "picture", "counter",
         "blinds", "desk", "shelves", "curtain", "dresser", "pillow", "mirror", "floor_mat", "clothes", "ceiling", "books",
         "refridgerator", "television", "paper", "towel", "shower_curtain", "box", "whiteboard", "person", "night_stand",
         "toilet", "sink", "lamp", "bathtub", "bag", "otherstructure", "otherfurniture", "otherprop"]


# ---------------------------------------------------------------- shared helpers

def show(ax, image, title):
    ax.imshow(image)
    ax.set_xlim(0, image.shape[1])
    ax.set_ylim(image.shape[0], 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10, loc="left")


def dim(image, k=0.45):
    """A darkened gray copy of an image, as a background for colored overlays."""
    g = np.asarray(image, dtype=np.float32)[..., :3].mean(axis=2, keepdims=True) * k
    return np.repeat(g, 3, axis=2).astype(np.uint8)


def pick(items, n, rng):
    items = list(items)
    if not items:
        return []
    return [items[i] for i in sorted(rng.choice(len(items), size=min(n, len(items)), replace=False))]


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("  wrote", path)


def read_kitti_depth(path):
    """KITTI depth PNG: uint16, meters x 256, 0 = no measurement."""
    return np.asarray(Image.open(path), dtype=np.float32) / 256.0


def backproject(depth, K, step=1):
    """Depth map [H, W] and intrinsics K -> camera-frame points [N, 3] and their pixel coordinates (v, u)."""
    v, u = np.nonzero(depth > 0)
    v, u = v[::step], u[::step]
    z = depth[v, u]
    return np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], axis=1), v, u


def top_view(ax, pts, colors, title, zmax, xhalf, s=0.4, **kw):
    """Camera-frame points seen from above. Forward (z) runs to the right; the camera's left side is at the top."""
    ax.scatter(pts[:, 2], pts[:, 0], c=colors, s=s, linewidths=0, **kw)
    ax.plot(0, 0, marker=">", color="k", ms=8)
    ax.set_xlim(-1, zmax)
    ax.set_ylim(xhalf, -xhalf)
    ax.set_aspect("equal")
    ax.set_xlabel("z, forward (m)")
    ax.set_ylabel("x, right (m)")
    ax.grid(alpha=0.25)
    ax.set_title(title, fontsize=10, loc="left")


# ---------------------------------------------------------------- 1. KITTI depth benchmark

def preview_kitti_depth(args, rng):
    """RGB, accumulated ground-truth depth, the single raw LiDAR scan, and the depth lifted to 3D and seen from above."""
    sel = args.kitti_depth / "depth_selection" / "val_selection_cropped"
    images = sorted((sel / "image").glob("*.png"))
    if not images:                                              # fall back to depth maps without RGB
        maps = list(islice(args.kitti_depth.rglob("proj_depth/groundtruth/image_02/*.png"), 2000))
        if not maps:
            raise FileNotFoundError(f"no depth maps under {args.kitti_depth}")
        print(f"  {sel}/image not found; showing ground-truth depth maps without RGB")
        for p in pick(maps, args.n, rng):
            d = read_kitti_depth(p)
            fig, ax = plt.subplots(figsize=(12, 4))
            show(ax, np.ma.masked_equal(d, 0), f"{p.parent.parent.parent.parent.name}/{p.name}: ground-truth depth, "
                                               f"{100 * (d > 0).mean():.0f}% of pixels measured")
            ax.images[0].set_cmap(DEPTH_CMAP)
            save(fig, args.out, f"kitti_depth_{p.parent.parent.parent.parent.name}_{p.stem}")
        return
    for p in pick(images, args.n, rng):
        image = np.asarray(Image.open(p).convert("RGB"))
        gt = read_kitti_depth(sel / "groundtruth_depth" / p.name.replace("_image_", "_groundtruth_depth_", 1))
        raw_path = sel / "velodyne_raw" / p.name.replace("_image_", "_velodyne_raw_", 1)
        raw = read_kitti_depth(raw_path) if raw_path.exists() else None
        K = np.loadtxt(sel / "intrinsics" / (p.stem + ".txt")).reshape(3, 3)

        fig = plt.figure(figsize=(12, 13.5))
        gs = fig.add_gridspec(4, 1, height_ratios=[1, 1, 1, 1.5], hspace=0.22)
        show(fig.add_subplot(gs[0]), image, f"KITTI depth benchmark, selected validation frame {p.stem}   ({image.shape[1]} x {image.shape[0]})")
        for row, (d, name) in enumerate([(gt, "ground truth (11 LiDAR scans accumulated)"), (raw, "raw LiDAR (one scan)")], start=1):
            ax = fig.add_subplot(gs[row])
            if d is None:
                ax.axis("off")
                continue
            show(ax, dim(image), f"{name}: {100 * (d > 0).mean():.1f}% of pixels measured, "
                                 f"{d[d > 0].min():.1f} to {d[d > 0].max():.1f} m, median {np.median(d[d > 0]):.1f} m")
            v, u = np.nonzero(d > 0)
            sc = ax.scatter(u, v, c=d[v, u], s=0.6, linewidths=0, cmap=DEPTH_CMAP, vmin=0, vmax=80)
            fig.colorbar(sc, ax=ax, fraction=0.012, pad=0.01, label="depth (m)")
        pts, _, _ = backproject(gt, K)
        ax = fig.add_subplot(gs[3])
        top_view(ax, pts, -pts[:, 1], "Point map from the ground-truth depth: p = Z K^-1 [u, v, 1], seen from above. Color = height.",
                 zmax=80, xhalf=20, cmap="viridis", vmin=-2, vmax=2)
        save(fig, args.out, f"kitti_depth_{p.stem}")


# ---------------------------------------------------------------- 2. KITTI 3D object benchmark

def read_calib(path):
    """KITTI calibration file -> P2 [3, 4], R0_rect [4, 4], Tr_velo_to_cam [4, 4]."""
    c = {}
    for line in open(path):
        if ":" in line:
            key, val = line.split(":", 1)
            c[key.strip()] = np.array(val.split(), dtype=np.float64)
    R0, Tr = np.eye(4), np.eye(4)
    R0[:3, :3] = c["R0_rect"].reshape(3, 3)
    Tr[:3, :4] = c["Tr_velo_to_cam"].reshape(3, 4)
    return c["P2"].reshape(3, 4), R0, Tr


def read_labels(path):
    """KITTI label file -> list of dicts. location is the bottom center of the box in the rectified camera-0 frame."""
    out = []
    for line in open(path):
        f = line.split()
        if len(f) >= 15:
            out.append({"type": f[0], "truncated": float(f[1]), "occluded": int(float(f[2])), "bbox": [float(x) for x in f[4:8]],
                        "h": float(f[8]), "w": float(f[9]), "l": float(f[10]), "loc": [float(x) for x in f[11:14]], "ry": float(f[14])})
    return out


def kitti_corners(o):
    """8 box corners in the rectified camera frame, as the KITTI devkit computes them. Corners 0-3 are the bottom face."""
    l, w, h = o["l"], o["w"], o["h"]
    x = np.array([l, l, -l, -l, l, l, -l, -l]) / 2
    y = np.array([0, 0, 0, 0, -h, -h, -h, -h])                # y points down; the label's location is the bottom center
    z = np.array([w, -w, -w, w, w, -w, -w, w]) / 2
    c, s = np.cos(o["ry"]), np.sin(o["ry"])
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return (R @ np.vstack([x, y, z])).T + np.array(o["loc"])


def project_P(points, P):
    """[N, 3] rectified camera points -> [N, 2] pixels with a 3 x 4 projection matrix."""
    h = P @ np.hstack([points, np.ones((len(points), 1))]).T
    return (h[:2] / h[2]).T


def preview_kitti_object(args, rng):
    """Image with 2D and 3D box labels, LiDAR projected through the calibration chain, and the scene from above."""
    tr = args.kitti_object / "training"
    images = sorted((tr / "image_2").glob("*.png"))
    if not images:
        raise FileNotFoundError(f"no images under {tr}/image_2")
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    for p in pick(images, args.n, rng):
        sid = p.stem
        image = np.asarray(Image.open(p).convert("RGB"))
        H, W = image.shape[:2]
        P2, R0, Tr = read_calib(tr / "calib" / f"{sid}.txt")
        labels = read_labels(tr / "label_2" / f"{sid}.txt")
        objs = [o for o in labels if o["type"] != "DontCare"]

        fig = plt.figure(figsize=(12, 13))
        gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.7], hspace=0.2)
        counts = ", ".join(f"{sum(o['type'] == t for o in objs)} {t}" for t in sorted({o["type"] for o in objs})) or "no objects"
        ax = fig.add_subplot(gs[0])
        show(ax, image, f"KITTI 3D object, training frame {sid}   ({W} x {H})   labels: {counts}.   Thin box = 2D label, thick = 3D label.")
        for o in labels:
            x1, y1, x2, y2 = o["bbox"]
            col = KITTI_COLORS.get(o["type"], "#bbbbbb")
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=col, lw=0.8, ls=":" if o["type"] == "DontCare" else "-"))
            if o["type"] == "DontCare":
                continue
            c = kitti_corners(o)
            if (c[:, 2] > 0.3).all():
                uv = project_P(c, P2)
                for i, j in edges:
                    ax.plot(uv[[i, j], 0], uv[[i, j], 1], color=col, lw=1.8)
            ax.text(x1, max(y1 - 3, 8), f"{o['type']} occ={o['occluded']}", color="white", fontsize=6.5,
                    bbox=dict(fc=col, ec="none", pad=1))

        ax = fig.add_subplot(gs[1])
        velo_file = tr / "velodyne" / f"{sid}.bin"
        cam = None
        if velo_file.exists():
            velo = np.fromfile(velo_file, dtype=np.float32).reshape(-1, 4)
            cam = (R0 @ Tr @ np.hstack([velo[:, :3], np.ones((len(velo), 1))]).T).T[:, :3]     # Velodyne -> rectified camera 0
            cam = cam[cam[:, 2] > 0.5]                                                          # drop points behind the camera
            uv = project_P(cam, P2)
            keep = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
            cam, uv = cam[keep], uv[keep]
            show(ax, dim(image), f"LiDAR scan projected into the image with P2 R0_rect Tr_velo_to_cam: {len(cam):,} of {len(velo):,} points land in view")
            sc = ax.scatter(uv[:, 0], uv[:, 1], c=cam[:, 2], s=0.8, linewidths=0, cmap=DEPTH_CMAP, vmin=0, vmax=70)
            fig.colorbar(sc, ax=ax, fraction=0.012, pad=0.01, label="depth (m)")
        else:
            show(ax, dim(image), f"{velo_file} not found, so no LiDAR is shown")

        ax = fig.add_subplot(gs[2])
        if cam is not None:
            top_view(ax, cam, -cam[:, 1], "The same scan from above (points in view only), with the 3D box footprints. Color = height.",
                     zmax=70, xhalf=22, cmap="viridis", vmin=-2, vmax=2)
        else:
            top_view(ax, np.zeros((0, 3)), [], "3D box footprints from above", zmax=70, xhalf=22)
        for o in objs:
            c = kitti_corners(o)[:4]
            ax.add_patch(Polygon(c[:, [2, 0]], closed=True, fill=False, ec=KITTI_COLORS.get(o["type"], "#444444"), lw=2))
            front = c[:2].mean(axis=0)                                                          # corners 0 and 1 are the front
            ax.plot([o["loc"][2], front[2]], [o["loc"][0], front[0]], color=KITTI_COLORS.get(o["type"], "#444444"), lw=2)
        save(fig, args.out, f"kitti_object_{sid}")


# ---------------------------------------------------------------- 3. KINS masks over KITTI object images

def to_mask(segm, h, w):
    """A KINS / COCO segmentation (polygons, uncompressed RLE or compressed RLE) -> bool [h, w]."""
    if isinstance(segm, list):                                  # polygons: [[x1, y1, x2, y2, ...], ...]
        im = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(im)
        for poly in segm:
            if len(poly) >= 6:
                draw.polygon([(poly[i], poly[i + 1]) for i in range(0, len(poly) - 1, 2)], fill=1)
        return np.asarray(im, dtype=bool)
    counts = segm["counts"]
    if isinstance(counts, list):                                # uncompressed RLE: run lengths, column by column
        flat, pos, val = np.zeros(h * w, np.uint8), 0, 0
        for c in counts:
            if val:
                flat[pos:pos + c] = 1
            pos, val = pos + c, 1 - val
        return flat.reshape((h, w), order="F").astype(bool)
    from pycocotools import mask as mask_utils                  # compressed RLE
    return mask_utils.decode(segm).astype(bool)


def preview_kins(args, rng):
    """Visible masks, amodal outlines, and the hidden region (amodal minus visible) over the KITTI object image."""
    print(f"  loading {args.kins}")
    kins = json.load(open(args.kins))
    cats = {c["id"]: c["name"] for c in kins["categories"]}
    anns = {}
    for a in kins["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)
    print(f"  {len(kins['images'])} images, {len(kins['annotations'])} annotations, fields: {sorted(kins['annotations'][0].keys())}")

    # Prefer images that actually contain occlusion: rank by hidden area (amodal area minus visible area).
    def hidden_area(im):
        return sum(max(a.get("a_area", 0) - a.get("i_area", 0), 0) for a in anns.get(im["id"], []))
    ranked = sorted(kins["images"], key=hidden_area, reverse=True)[:max(300, args.n)]
    for im in pick(ranked, args.n, rng):
        name = im["file_name"].split("/")[-1]
        path = args.kitti_object / "training" / "image_2" / name
        if not path.exists():
            print(f"  {path} not found; skipping")
            continue
        image = np.asarray(Image.open(path).convert("RGB"))
        H, W = image.shape[:2]
        vis_layer, amo_layer = image.astype(np.float32), dim(image).astype(np.float32)
        outlines, hidden_px = [], 0
        for k, a in enumerate(anns.get(im["id"], [])):
            col = np.array(PALETTE[k % 20]) * 255
            amodal = to_mask(a["a_segm"], H, W)
            visible = to_mask(a["i_segm"], H, W) if a.get("i_segm") is not None else amodal
            hidden = amodal & ~visible
            hidden_px += int(hidden.sum())
            vis_layer[visible] = 0.4 * vis_layer[visible] + 0.6 * col
            amo_layer[visible] = 0.5 * amo_layer[visible] + 0.5 * col
            amo_layer[hidden] = 0.25 * amo_layer[hidden] + 0.75 * np.array([225, 60, 60])
            outlines.append((amodal, col / 255, a))

        fig = plt.figure(figsize=(12, 11.5))
        gs = fig.add_gridspec(3, 1, hspace=0.2)
        show(fig.add_subplot(gs[0]), image, f"KINS over KITTI object frame {Path(name).stem}: {len(outlines)} annotated objects")
        show(fig.add_subplot(gs[1]), vis_layer.astype(np.uint8), "Visible masks (i_segm): the pixels of each object the camera sees")
        ax = fig.add_subplot(gs[2])
        show(ax, amo_layer.astype(np.uint8), f"Amodal masks (a_segm): outline = whole object; red = hidden part, amodal minus visible ({hidden_px:,} px)")
        for amodal, col, a in outlines:
            if amodal.any():
                ax.contour(amodal, levels=[0.5], colors=[col], linewidths=1.2)
            x, y = a["a_bbox"][:2]
            ax.text(x, max(y - 3, 8), cats.get(a["category_id"], str(a["category_id"])), color="white", fontsize=6.5,
                    bbox=dict(fc=col, ec="none", pad=1))
        save(fig, args.out, f"kins_{Path(name).stem}")


# ---------------------------------------------------------------- 4. SUN RGB-D (Total3D's pickles)

T3D = np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]], dtype=np.float64)        # Total3D axes <-> OpenCV axes; its own inverse
PITCH_BINS = np.deg2rad([[-60, -20], [-20, 20]])                            # total3d/configs/data_config.py
ROLL_BINS = np.deg2rad([[-20, 0], [0, 20]])


def gravity_rotation(cam):
    """Total3D's camera dict -> (R_gravity, pitch, roll). p_upright = R_gravity p_camera."""
    def from_bins(bins, cls, reg):
        return bins[int(cls)].mean() + float(reg) * (bins[0][1] - bins[0][0])
    pitch = from_bins(PITCH_BINS, cam["pitch_cls"], cam["pitch_reg"])
    roll = from_bins(ROLL_BINS, cam["roll_cls"], cam["roll_reg"])
    cp, sp, cr, sr = np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    cam_R = np.array([[cp, -cr * sp, sp * sr], [sp, cp * cr, -cp * sr], [0.0, sr, cr]])
    return T3D @ cam_R @ T3D, pitch, roll


def footprint(corners_xz):
    """The 8 corners of an upright box projected on the ground -> its 4-corner outline, whatever the corner order."""
    pts = np.unique(np.round(corners_xz, 3), axis=0)
    c = pts.mean(axis=0)
    return pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]


def describe(d, depth=0):
    """Keys of a (nested) dict with the type and shape of each value, as text lines."""
    lines = []
    for k, v in d.items():
        if isinstance(v, dict) and depth < 1:
            lines.append(f"{'  ' * depth}{k}:")
            lines += describe(v, depth + 1)
        else:
            shape = getattr(v, "shape", None) or (f"len {len(v)}" if hasattr(v, "__len__") and not isinstance(v, str) else "")
            lines.append(f"{'  ' * depth}{k}: {type(v).__name__} {shape}")
    return lines


def preview_sunrgbd(args, rng):
    """RGB with 2D boxes, sensor depth, instance masks, and the depth lifted to a point map seen from above and from the side."""
    pkls = sorted(p for p in args.sunrgbd.rglob("*.pkl") if not p.stem.endswith("_flip"))
    if not pkls:
        raise FileNotFoundError(f"no pickles under {args.sunrgbd}")
    print(f"  {len(pkls)} pickles (flipped copies ignored)")
    for n, p in enumerate(pick(pkls, args.n, rng)):
        data = pickle.load(open(p, "rb"))
        if n == 0:
            print("  keys of one pickle:\n    " + "\n    ".join(describe(data)))
        image = np.asarray(data["rgb_img"])[..., :3].astype(np.uint8)
        depth = np.asarray(data["depth_map"], dtype=np.float32)
        K = np.asarray(data["camera"]["K"], dtype=np.float64)
        H, W = image.shape[:2]
        boxes = data.get("boxes", {})
        try:
            R, pitch, roll = gravity_rotation(data["camera"])
            frame = f"upright frame (pitch {np.degrees(pitch):.1f} deg, roll {np.degrees(roll):.1f} deg)"
        except Exception as e:                                   # tilt fields missing: stay in the camera frame
            R, frame = np.eye(3), f"camera frame (camera tilt not read: {e})"

        fig = plt.figure(figsize=(15, 10.5))
        gs = fig.add_gridspec(2, 3, hspace=0.22, wspace=0.16)
        ax = fig.add_subplot(gs[0, 0])
        show(ax, image, f"SUN RGB-D {p.stem}   ({W} x {H}), {len(boxes.get('bdb2D_pos', []))} objects")
        for j, b in enumerate(boxes.get("bdb2D_pos", [])):
            col = PALETTE[j % 20]
            x1, y1, x2, y2 = [float(v) for v in b]
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=col, lw=1.6))
            cls = int(boxes["size_cls"][j]) if "size_cls" in boxes else -1
            ax.text(x1, max(y1 - 3, 10), NYU40[cls] if 0 <= cls < len(NYU40) else f"class {cls}", color="white", fontsize=7,
                    bbox=dict(fc=col, ec="none", pad=1))

        ax = fig.add_subplot(gs[0, 1])
        valid = depth > 0
        show(ax, np.ma.masked_where(~valid, depth), f"Sensor depth: {100 * valid.mean():.0f}% of pixels measured, "
                                                    f"{depth[valid].min():.2f} to {depth[valid].max():.2f} m")
        ax.images[0].set_cmap(DEPTH_CMAP)
        ax.set_facecolor("#dddddd")
        fig.colorbar(ax.images[0], ax=ax, fraction=0.035, pad=0.02, label="depth (m)")

        ax = fig.add_subplot(gs[0, 2])
        layer, n_masks = dim(image, 0.6).astype(np.float32), 0
        for j, m in enumerate(boxes.get("mask", [])):
            if m is None:
                continue
            crop = np.asarray(m["msk"]).astype(bool)
            x1, y1 = int(m["msk_bdb"][0]), int(m["msk_bdb"][1])
            h, w = min(crop.shape[0], H - y1), min(crop.shape[1], W - x1)
            full = np.zeros((H, W), bool)
            full[y1:y1 + h, x1:x1 + w] = crop[:h, :w]
            layer[full] = 0.35 * layer[full] + 0.65 * np.array(PALETTE[j % 20]) * 255
            n_masks += 1
        show(ax, layer.astype(np.uint8), f"Visible instance masks: {n_masks} of {len(boxes.get('mask', []))} objects have one")

        # Point map: back-project every measured pixel, rotate into the upright frame, color by the image.
        pts, v, u = backproject(depth, K, step=max(1, int(valid.sum() // 60000)))
        up = pts @ R.T
        rgb = image[v, u] / 255.0
        ax = fig.add_subplot(gs[1, 0])
        ax.scatter(up[:, 0], up[:, 2], c=rgb, s=0.5, linewidths=0)
        try:
            for j, c in enumerate(boxes.get("bdb3D", [])):
                f = footprint((np.asarray(c, dtype=np.float64) @ T3D.T)[:, [0, 2]])        # Total3D world -> upright
                ax.add_patch(Polygon(f, closed=True, fill=False, ec=PALETTE[j % 20], lw=1.8))
            if "layout" in data:
                f = footprint((np.asarray(data["layout"]["bdb3D"], dtype=np.float64) @ T3D.T)[:, [0, 2]])
                ax.add_patch(Polygon(f, closed=True, fill=False, ec="k", lw=1.5, ls="--"))
        except Exception as e:
            print(f"  3D boxes not drawn for {p.stem}: {e}")
        ax.plot(0, 0, marker="^", color="k", ms=8)
        ax.set_aspect("equal")
        ax.set_xlabel("x, right (m)")
        ax.set_ylabel("z, forward (m)")
        ax.grid(alpha=0.25)
        ax.set_title("Point map from above, 3D boxes, room box (dashed)", fontsize=10, loc="left")

        ax = fig.add_subplot(gs[1, 1])
        ax.scatter(up[:, 2], -up[:, 1], c=rgb, s=0.5, linewidths=0)
        ax.plot(0, 0, marker=">", color="k", ms=8)
        ax.set_aspect("equal")
        ax.set_xlabel("z, forward (m)")
        ax.set_ylabel("height above the camera (m)")
        ax.grid(alpha=0.25)
        ax.set_title("Point map from the side: the floor should be level", fontsize=10, loc="left")

        ax = fig.add_subplot(gs[1, 2])
        ax.axis("off")
        text = [f"file     {p.name}", f"points   drawn in the {frame}", f"K        fx {K[0, 0]:.1f}  fy {K[1, 1]:.1f}  cx {K[0, 2]:.1f}  cy {K[1, 2]:.1f}",
                "", "pickle contents:"] + ["  " + line for line in describe(data)]
        ax.text(0, 1, "\n".join(text[:40]), va="top", ha="left", family="monospace", fontsize=7.5, transform=ax.transAxes)
        save(fig, args.out, f"sunrgbd_{p.stem}")


# ---------------------------------------------------------------- 5. Pix3D (Total3D's pickles)

def preview_pix3d(args, rng):
    """The image crop beside three flat views of the 10,000 points sampled on the object's complete 3D model."""
    pkls = sorted(p for p in args.pix3d.rglob("*.pkl") if "flipped" not in p.name)
    if not pkls:
        raise FileNotFoundError(f"no pickles under {args.pix3d}")
    meta = json.load(open(args.pix3d_json)) if args.pix3d_json.exists() else None
    print(f"  {len(pkls)} pickles (flipped copies ignored); pix3d.json {'found' if meta else 'not found, so no occlusion flags'}")
    for n, p in enumerate(pick(pkls, args.n, rng)):
        data = pickle.load(open(p, "rb"))
        if n == 0:
            print("  keys of one pickle:\n    " + "\n    ".join(describe(data)))
        crop = np.asarray(data["img"], dtype=np.uint8)[..., :3]
        pts = np.asarray(data["gt_3dpoints"], dtype=np.float32)
        cid = int(data["class_id"])
        title = f"Pix3D sample {p.stem}: {PIX3D_CLASSES[cid] if 0 <= cid < 9 else cid}, crop {crop.shape[1]} x {crop.shape[0]}, {len(pts):,} points"
        if meta is not None:
            m = meta[int(data["sample_id"])]
            title += f"\n{m['img']}   truncated={m['truncated']}  occluded={m['occluded']}  slightly_occluded={m['slightly_occluded']}"

        fig, axes = plt.subplots(1, 4, figsize=(16, 4.6))
        show(axes[0], crop, "image crop at the object's 2D box")
        lim = float(np.abs(pts).max()) * 1.08
        for ax, (a, b, c) in zip(axes[1:], [(0, 1, 2), (2, 1, 0), (0, 2, 1)]):
            order = np.argsort(pts[:, c])
            ax.scatter(pts[order, a], pts[order, b], c=pts[order, c], s=1.0, linewidths=0, cmap="viridis")
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect("equal")
            ax.set_xlabel("xyz"[a])
            ax.set_ylabel("xyz"[b])
            ax.grid(alpha=0.25)
            ax.set_title(f"points, {'xyz'[a]}-{'xyz'[b]} plane (color = {'xyz'[c]})", fontsize=10, loc="left")
        rng_txt = "   ".join(f"{'xyz'[i]} in [{pts[:, i].min():.2f}, {pts[:, i].max():.2f}]" for i in range(3))
        fig.suptitle(f"{title}\n{rng_txt}", fontsize=10, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        save(fig, args.out, f"pix3d_{p.stem}")


# ---------------------------------------------------------------- main

PREVIEWS = {"kitti_depth": preview_kitti_depth, "kitti_object": preview_kitti_object, "kins": preview_kins,
            "sunrgbd": preview_sunrgbd, "pix3d": preview_pix3d}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path(os.environ.get("CAGE_DATA", "/projectnb/ece601/colemian/data")),
                    help="data root that holds raw/; default $CAGE_DATA")
    ap.add_argument("--out", type=Path, default=Path("dataset_previews"), help="folder for the PNG files")
    ap.add_argument("--n", type=int, default=4, help="samples per dataset")
    ap.add_argument("--seed", type=int, default=0, help="change it to get different samples")
    ap.add_argument("--only", nargs="+", choices=list(PREVIEWS), default=list(PREVIEWS), help="datasets to preview")
    ap.add_argument("--kitti-depth", type=Path, help="default <data>/raw/kitti/depth")
    ap.add_argument("--kitti-object", type=Path, help="default <data>/raw/kitti/object")
    ap.add_argument("--kins", type=Path, help="default <data>/raw/kitti/kins/update_train_2020.json")
    ap.add_argument("--sunrgbd", type=Path, help="default <data>/raw/sunrgbd/total3d_processed")
    ap.add_argument("--pix3d", type=Path, help="default <data>/raw/pix3d/total3d_processed")
    ap.add_argument("--pix3d-json", type=Path, help="default <data>/raw/pix3d/pix3d.json")
    args = ap.parse_args()
    raw = args.data / "raw"
    args.kitti_depth = args.kitti_depth or raw / "kitti" / "depth"
    args.kitti_object = args.kitti_object or raw / "kitti" / "object"
    args.kins = args.kins or raw / "kitti" / "kins" / "update_train_2020.json"
    args.sunrgbd = args.sunrgbd or raw / "sunrgbd" / "total3d_processed"
    args.pix3d = args.pix3d or raw / "pix3d" / "total3d_processed"
    args.pix3d_json = args.pix3d_json or raw / "pix3d" / "pix3d.json"

    failed = []
    for name in args.only:
        print(f"[{name}]")
        try:
            PREVIEWS[name](args, np.random.default_rng(args.seed))
        except Exception:
            traceback.print_exc()
            failed.append(name)
    print(f"\ndone; images are in {args.out.resolve()}" + (f"; failed: {', '.join(failed)}" if failed else ""))