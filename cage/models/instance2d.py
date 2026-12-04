"""The 2D instance detector (plan task F1): torchvision's Mask R-CNN, fine-tuned on CAGE's classes.

WHERE IT SITS IN CAGE
  image --> [this detector] --> 2D boxes, classes, mask probabilities --> the lifter (cage/models/frustum.py)
  It is the "detector" branch of CAGEModel. The lifter uses its boxes to cut each object's frustum out of the point
  map, and its mask probabilities travel with every frustum point as the 7th feature channel.

THE NETWORK, PART BY PART (names are the parameter-name prefixes; "detector." is prepended inside CAGEModel)
  transform                    resizes each image (short side 800, long side at most 2000; see IMAGE_SIZE), normalizes it
                               with ImageNet's mean and std, and pads the batch to one size. No parameters.
  backbone.body                ResNet-50: five stages (conv1 + bn1, layer1 ... layer4) turning the image into feature
                               maps 4, 8, 16 and 32 times smaller than the input.
  backbone.fpn                 Feature Pyramid Network: mixes those four maps top-down into five maps of 256 channels
                               ("0" ... "3" and "pool"), so that small and large objects both find a suitable scale.
  rpn                          Region Proposal Network: at every position of every pyramid level, scores 3 anchor
                               boxes as object / not object and refines them. Keeps about 2,000 proposals per image
                               in training (1,000 in evaluation) after non-maximum suppression.
  roi_heads.box_roi_pool       RoIAlign: cuts a 7 x 7 x 256 feature patch per proposal from the pyramid. No parameters.
  roi_heads.box_head           4 convolutions + 1 fully connected layer (FastRCNNConvFCHead): patch -> 1,024 numbers.
  roi_heads.box_predictor      FastRCNNPredictor, two linear layers: cls_score (1,024 -> K + 1 class scores) and
                               bbox_pred (1,024 -> 4 (K + 1) box corrections, one set per class).
  roi_heads.mask_roi_pool      RoIAlign: a 14 x 14 x 256 patch per detected box. No parameters.
  roi_heads.mask_head          4 convolutions of 256 channels (MaskRCNNHeads): patch -> 14 x 14 x 256.
  roi_heads.mask_predictor     MaskRCNNPredictor: conv5_mask (a 2 x 2 transposed convolution, 14 -> 28 pixels) and
                               mask_fcn_logits (1 x 1 convolution -> K + 1 mask logits of 28 x 28, one per class).
  K is the number of CAGE classes (13: SUN RGB-D's 10, then KITTI's 3). The "+ 1" is torchvision's background class 0, so CAGE's
  class c is torchvision's label c + 1.

WHICH WEIGHTS COME FROM WHERE (build_detector)
  Everything except the two predictors is loaded from torchvision's COCO checkpoint (MaskRCNN_ResNet50_FPN_V2_Weights
  .COCO_V1: trained on COCO's 80 object classes, 91 output slots). The two predictors (REPLACED_LAYERS) are created
  new, with random weights, because their output sizes depend on the number of classes: COCO's 91 slots do not fit
  CAGE's 11 or 4. Training then fine-tunes the whole network except conv1, bn1 and layer1 (stage files list the
  trainable prefixes; this matches torchvision's default trainable_backbone_layers=3). So the answer to "are the
  box and mask modules random?" is: their heads (box_head, mask_head) start from COCO; only the final predictors
  start random.
  weights_backbone=None means: do not ALSO load an ImageNet ResNet-50 separately; the COCO checkpoint already holds
  a backbone, and torchvision ignores weights_backbone whenever `weights` is given.

TRAINING DATA (stage file stage1_detector.yaml)
  sunrgbd train and kitti_object train (with KINS masks), mixed in every batch; optionally kitti_object_occ as well.
  Box targets are AMODAL boxes (the whole object, also where it is hidden), mask targets are VISIBLE masks (the pixels
  that show the object). The frustum must contain the whole object; 3D points exist only where it is visible.
  Mask R-CNN crops each mask target with its box, so a visible mask inside an amodal box is a valid target: the
  hidden part counts as background inside the crop.

torchvision's model returns losses in training mode and detections in eval mode, never both. Joint training needs
both from one pass, so `detect_and_losses` calls the model's own parts in the order torchvision does.
tests/test_walkthrough_detector.py prints every tensor along this path; run it with  pytest -s -m slow.
"""
import torch
import torch.nn.functional as F
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.models.detection.roi_heads import maskrcnn_inference, paste_masks_in_image

# torchvision resizes each image so that its short side is min_size, unless that makes the long side exceed max_size.
# One rule serves every image. A SUN RGB-D image of 730 x 530 becomes 1102 x 800 (torchvision's default short side).
# A KITTI image of 1242 x 375 is held by the long side and becomes 2000 x 604, which enlarges distant objects 1.6x; a
# short side of 800 would need about 1.8x the memory. (max_size = 2000 replaces torchvision's default of 1333.)
IMAGE_SIZE = {"min_size": 800, "max_size": 2000}
REPLACED_LAYERS = ("roi_heads.box_predictor", "roi_heads.mask_predictor")      # created new, random weights


def build_detector(num_classes, pretrained=True):
    """Mask R-CNN (ResNet-50 FPN v2) with COCO weights and new output layers for num_classes object classes.

    num_classes counts CAGE's classes only; the network gets num_classes + 1 outputs (background is class 0).
    pretrained=False builds the same architecture with random weights everywhere (for tests: no download).
    """
    model = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1 if pretrained else None,
                                     weights_backbone=None, **IMAGE_SIZE)
    # box_predictor: box_head's 1,024 numbers -> class scores and per-class box corrections
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, num_classes + 1)
    # mask_predictor: mask_head's 14 x 14 x 256 patch -> one 28 x 28 mask logit map per class
    model.roi_heads.mask_predictor = MaskRCNNPredictor(model.roi_heads.mask_predictor.conv5_mask.in_channels, 256, num_classes + 1)
    return model


def detector_targets(batch):
    """A collated scene batch -> torchvision's target list, one dict per image:
         boxes [n, 4] float (x0, y0, x1, y1) pixels, amodal      labels [n] int64 in 1..K      masks [n, H, W] uint8, visible

    Left out: objects with no visible pixel, and boxes thinner than one pixel (torchvision rejects them). An image
    without masks (has_masks false) contributes no objects; such images must not be used to train the detector,
    because their real objects would count as background (stage files set require_masks: true).
    """
    targets = []
    for b, (boxes, labels, ids) in enumerate(zip(batch["boxes2d"], batch["labels"], batch["instance_ids"])):
        masks = batch["instances"][b][None] == ids[:, None, None]
        keep = masks.flatten(1).any(dim=1) & (boxes[:, 2] > boxes[:, 0] + 1) & (boxes[:, 3] > boxes[:, 1] + 1)
        targets.append({"boxes": boxes[keep], "labels": labels[keep] + 1, "masks": masks[keep].to(torch.uint8)})
    return targets


def image_list(batch):
    """The batch's images without their padding, as torchvision expects (it resizes and pads them itself):
    a list of [3, h, w] float tensors in [0, 1]."""
    return [image[:, :meta["height"], :meta["width"]] for image, meta in zip(batch["image"], batch["meta"])]


def as_proposals(detections, height, width, score_threshold):
    """torchvision's detections (one dict per image) -> CAGE's proposals dict, the lifter's input:

         boxes [N, 4] pixels of the original image     class_index [N] in 0..K-1     scores [N]
         mask_probs [N, 1, height, width]               batch_idx [N] image of each box   match [N] = -1 (filled later)

    N counts the detections of all images together. mask_probs are full-image probability maps: each 28 x 28 mask
    was pasted into its box with bilinear resizing (which keeps the gradient to the mask head), then padded to the
    batch's size. Detections scoring below score_threshold are dropped.
    """
    boxes, class_index, scores, masks, batch_idx = [], [], [], [], []
    for b, detection in enumerate(detections):
        keep = detection["scores"] >= score_threshold
        pasted = detection["masks"][keep]                                          # [n, 1, h, w] of this image
        masks.append(F.pad(pasted, (0, width - pasted.shape[-1], 0, height - pasted.shape[-2])))
        boxes.append(detection["boxes"][keep]); class_index.append(detection["labels"][keep] - 1); scores.append(detection["scores"][keep])
        batch_idx.append(torch.full((int(keep.sum()),), b, dtype=torch.long, device=pasted.device))
    return {"boxes": torch.cat(boxes), "class_index": torch.cat(class_index), "scores": torch.cat(scores),
            "mask_probs": torch.cat(masks), "batch_idx": torch.cat(batch_idx),
            "match": torch.full((sum(len(b) for b in boxes),), -1, dtype=torch.long, device=boxes[0].device)}


@torch.no_grad()
def detect(model, batch, score_threshold=0.5):
    """Inference with a detector in eval mode -> proposals. No gradient. Used whenever the detector is frozen."""
    assert not model.training, "detect() needs model.eval(); in training mode torchvision returns losses instead"
    height, width = batch["image"].shape[-2:]
    return as_proposals(model(image_list(batch)), height, width, score_threshold)


def detect_and_losses(model, batch, score_threshold=0.5):
    """One pass that returns (proposals, losses) -> used when the detector learns (its own stages and joint training).

    The five losses are torchvision's own:
      loss_objectness, loss_rpn_box_reg   RPN: is there an object at this anchor; how to move the anchor onto it
      loss_classifier, loss_box_reg       box branch: which class; how to correct the proposal's box
      loss_mask                           mask branch: per-pixel binary cross-entropy of the 28 x 28 mask of the true class
    The detections come from a second run of the box and mask heads on the SAME backbone features, following
    RoIHeads.forward's inference branch (torchvision/models/detection/roi_heads.py). Boxes and scores are constants
    (detached below; torchvision leaves their gradient on); the mask probabilities keep their gradient, which is how the 2D-3D consistency loss
    reaches the mask head.
    """
    assert model.training, "detect_and_losses() needs model.train()"
    targets = detector_targets(batch)
    originals = image_list(batch)
    images, targets = model.transform(originals, targets)                         # resized, normalized, padded
    features = model.backbone(images.tensors)                                      # the five pyramid maps
    proposals, rpn_losses = model.rpn(images, features, targets)                   # ~2,000 boxes per image
    _, head_losses = model.roi_heads(features, proposals, images.image_sizes, targets)

    heads = model.roi_heads                                                        # the inference branch, by hand
    box_features = heads.box_head(heads.box_roi_pool(features, proposals, images.image_sizes))
    class_logits, box_regression = heads.box_predictor(box_features)
    boxes, scores, labels = heads.postprocess_detections(class_logits, box_regression, proposals, images.image_sizes)
    # postprocess_detections decodes the boxes from box_regression and does not detach them. The detections are
    # inputs of the lifter, not outputs under training (the box branch learns from loss_box_reg), so cut the gradient.
    boxes, scores = [b.detach() for b in boxes], [s.detach() for s in scores]
    mask_logits = heads.mask_predictor(heads.mask_head(heads.mask_roi_pool(features, boxes, images.image_sizes)))
    mask_probs = maskrcnn_inference(mask_logits, labels)                           # per image [n, 1, 28, 28]
    detections = []
    for b, original in enumerate(originals):                                       # back to each image's own pixels
        scale_y, scale_x = (original.shape[-2] / images.image_sizes[b][0], original.shape[-1] / images.image_sizes[b][1])
        image_boxes = boxes[b] * boxes[b].new_tensor([scale_x, scale_y, scale_x, scale_y])
        pasted = paste_masks_in_image(mask_probs[b], image_boxes, original.shape[-2:])
        detections.append({"boxes": image_boxes, "scores": scores[b], "labels": labels[b], "masks": pasted})
    height, width = batch["image"].shape[-2:]
    return as_proposals(detections, height, width, score_threshold), {**rpn_losses, **head_losses}
