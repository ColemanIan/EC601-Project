"""Every loss term of CAGE in one table: its name, the group it belongs to, and its default weight.

A stage file (configs/stages/*.yaml) lists GROUPS of terms under `losses`; a stage can override single weights
under `loss_weights`. total = sum over the terms of weight * value. This file imports nothing, so the stage files
can be checked without PyTorch. The functions that compute the terms are in cage/losses/terms.py.

Where the default weights come from:
  det_*        torchvision's Mask R-CNN losses, 1 each
  pointmap_*   MoGe-2's training configuration (moge/configs/train/v2.json): global and edge 1, scale and mask 0.1
  seg ... corner   Frustum PointNets' get_loss: box terms 1, residuals 20, corner 10
  mask_consistency CAGE's own, 1
  layout_*     Total3D's PoseLoss: classification 1, regression 10 (cls_reg_ratio)
  mesh_*       Total3D's SVRLoss, 100 each
  joint_*      Total3D's JointLoss and ReconLoss: 2D box 200, physical 20, scene mesh 100; joint_mesh_frustum is
               CAGE's own and starts at 10 (to be tuned, plan task P6.3)
"""
GROUPS = {
    "detector": {"det_classifier": 1.0, "det_box_reg": 1.0, "det_mask": 1.0, "det_objectness": 1.0, "det_rpn_box_reg": 1.0},
    "pointmap": {"pointmap_global": 1.0, "pointmap_edge": 1.0, "pointmap_scale": 0.1, "pointmap_mask": 0.1},
    "frustum": {"seg": 1.0, "center": 1.0, "stage1_center": 1.0, "heading_class": 1.0, "heading_residual": 20.0,
                "size_class": 1.0, "size_residual": 20.0, "corner": 10.0},
    "consistency": {"mask_consistency": 1.0},
    "layout": {"layout_pitch_class": 1.0, "layout_pitch_residual": 10.0, "layout_roll_class": 1.0, "layout_roll_residual": 10.0,
               "layout_center": 10.0, "layout_size": 10.0, "layout_heading": 10.0, "layout_corner": 1.0},
    "mesh": {"mesh_chamfer": 100.0, "mesh_edge": 100.0},
    "joint": {"joint_box2d": 200.0, "joint_physical": 20.0, "joint_scene_mesh": 100.0, "joint_mesh_frustum": 10.0},
}
DEFAULT_WEIGHTS = {name: weight for group in GROUPS.values() for name, weight in group.items()}
SHAPE_GROUPS = ("mesh",)                 # groups computed on Pix3D batches; all others are computed on scene batches
