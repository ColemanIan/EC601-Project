"""The 2D instance detector (plan task F1): torchvision's Mask R-CNN, fine-tuned per track.

Mask R-CNN proposes boxes, classifies them, and predicts a 28 x 28 mask inside each box. CAGE trains its box branch
on AMODAL boxes (the whole object, also where it is hidden) and its mask branch on VISIBLE masks (the pixels that
show the object), because the frustum needs the whole object's extent and the 3D points exist only where the
object is visible.

torchvision's model returns losses in training mode and detections in eval mode, never both. Joint training needs
both from one pass, so `detect_and_losses` calls the model's own parts in the order torchvision does.
"""
import torch
import torch.nn.functional as F
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.models.detection.roi_heads import maskrcnn_inference, paste_masks_in_image

IMAGE_SIZE = {"indoor": {"min_size": 480, "max_size": 800},        # the short side is resized to min_size (keeping the
              "outdoor": {"min_size": 600, "max_size": 2000}}      # aspect ratio), capped by max_size on the long side


def build_detector(num_classes, track, pretrained=True):
    """Mask R-CNN (ResNet-50 FPN v2) with COCO weights and new output layers for num_classes object classes.

    Class 0 is torchvision's background, so the network has num_classes + 1 outputs and CAGE's class c is label c + 1.
    Backbone weights (Optional) = <ResNet50_Weights> as an example
    """
    model = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1 if pretrained else None,
                                     weights_backbone=None, **IMAGE_SIZE[track])
    
    # box_predictor (nn.Module): module that takes the output of box_head and returns the
    # classification logits and box regression deltas.
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, num_classes + 1)
    
    # mask_predictor (nn.Module): module that takes the output of the mask_head and returns the
    # segmentation mask logits
    model.roi_heads.mask_predictor = MaskRCNNPredictor(model.roi_heads.mask_predictor.conv5_mask.in_channels, 256, num_classes + 1)
    return model


def detector_targets(batch):
    """A collated scene batch -> torchvision's target list: per image {boxes [n, 4], labels [n], masks [n, H, W]}.

    boxes = amodal boxes, masks = visible masks, labels = class + 1. Left out: objects with no visible pixel, and boxes
    thinner than one pixel (torchvision rejects them). An image without masks (has_masks false) contributes n   o
    objects; such images must not be used to train the detector, because their real objects would count as background.
    """
    targets = []
    for b, (boxes, labels, ids) in enumerate(zip(batch["boxes2d"], batch["labels"], batch["instance_ids"])):
        masks = batch["instances"][b][None] == ids[:, None, None]
        keep = masks.flatten(1).any(dim=1) & (boxes[:, 2] > boxes[:, 0] + 1) & (boxes[:, 3] > boxes[:, 1] + 1)
        targets.append({"boxes": boxes[keep], "labels": labels[keep] + 1, "masks": masks[keep].to(torch.uint8)})
    return targets


def image_list(batch):
    """The batch's images without their padding, as torchvision expects (it resizes and pads them itself)."""
    return [image[:, :meta["height"], :meta["width"]] for image, meta in zip(batch["image"], batch["meta"])]


def as_proposals(detections, height, width, score_threshold):
    """torchvision's detections (one dict per image) -> CAGE's proposals dict (see cage/models/frustum.py).

    mask_probs [N, 1, height, width] are full-image probability maps: each 28 x 28 mask is pasted into its box with
    bilinear resizing, which keeps the gradient to the mask head. The maps are padded to the batch's size.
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
    """Inference with a detector in eval mode -> proposals. No gradient."""
    assert not model.training, "detect() needs model.eval(); in training mode torchvision returns losses instead"
    height, width = batch["image"].shape[-2:]
    return as_proposals(model(image_list(batch)), height, width, score_threshold)


def detect_and_losses(model, batch, score_threshold=0.5):
    """One pass that returns (proposals, losses) -> used when the detector is trained together with the 3D branch.

    The five losses are torchvision's own (loss_objectness, loss_rpn_box_reg, loss_classifier, loss_box_reg,
    loss_mask). The detections come from a second run of the box and mask heads on the SAME backbone features,
    following RoIHeads.forward's inference branch. Boxes and scores are constants (torchvision detaches them); the
    mask probabilities keep their gradient, which is how the 3D consistency loss reaches the mask head.
    """
    assert model.training, "detect_and_losses() needs model.train()"
    targets = detector_targets(batch)
    originals = image_list(batch)
    images, targets = model.transform(originals, targets)
    features = model.backbone(images.tensors)
    proposals, rpn_losses = model.rpn(images, features, targets)
    _, head_losses = model.roi_heads(features, proposals, images.image_sizes, targets)

    heads = model.roi_heads
    box_features = heads.box_head(heads.box_roi_pool(features, proposals, images.image_sizes))
    class_logits, box_regression = heads.box_predictor(box_features)
    boxes, scores, labels = heads.postprocess_detections(class_logits, box_regression, proposals, images.image_sizes)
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
