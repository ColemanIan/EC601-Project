"""Tests of the detector wrapper (cage/models/instance2d.py) with torchvision's real Mask R-CNN, untrained.

These build a ResNet-50 and run it on the CPU, which takes about a minute; they are marked `slow` and run with
    pytest -m slow tests/test_instance2d.py
"""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

import synthetic
import tiny
from cage.geometry.frames import SUNRGBD_CLASSES
from cage.models import instance2d

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def detector():
    torch.manual_seed(0)
    model = instance2d.build_detector(len(SUNRGBD_CLASSES), "indoor", pretrained=False)
    model.transform.min_size, model.transform.max_size = (160,), 320            # small images keep the test fast
    model.roi_heads.score_thresh = 0.0                                         # an untrained network is never confident
    return model


@pytest.fixture
def batch(tmp_path):
    return tiny.scene_batch(tmp_path)


def test_output_layers_have_one_extra_class_for_background(detector):
    assert detector.roi_heads.box_predictor.cls_score.out_features == len(SUNRGBD_CLASSES) + 1
    assert detector.roi_heads.mask_predictor.mask_fcn_logits.out_channels == len(SUNRGBD_CLASSES) + 1


def test_targets_use_amodal_boxes_visible_masks_and_shifted_labels(batch):
    targets = instance2d.detector_targets(batch)
    assert len(targets) == 2 and targets[0]["boxes"].shape == (2, 4)
    assert torch.equal(targets[0]["boxes"], batch["boxes2d"][0])               # amodal boxes
    assert torch.equal(targets[0]["labels"], batch["labels"][0] + 1)           # 0 is background
    assert torch.equal(targets[0]["masks"][0].bool(), batch["instances"][0] == 1) and targets[0]["masks"].dtype == torch.uint8


def test_an_object_without_visible_pixels_is_left_out(batch):
    batch["instances"][0][batch["instances"][0] == 2] = 0
    assert instance2d.detector_targets(batch)[0]["labels"].tolist() == [int(batch["labels"][0][0]) + 1]


def test_training_pass_returns_losses_and_detections_with_mask_gradient(detector, batch):
    detector.train()
    proposals, losses = instance2d.detect_and_losses(detector, batch, score_threshold=0.0)
    assert set(losses) == {"loss_objectness", "loss_rpn_box_reg", "loss_classifier", "loss_box_reg", "loss_mask"}
    count = len(proposals["boxes"])
    assert count > 0 and proposals["mask_probs"].shape == (count, 1, synthetic.HEIGHT, synthetic.WIDTH)
    assert proposals["class_index"].min() >= 0 and proposals["class_index"].max() < len(SUNRGBD_CLASSES)
    assert proposals["boxes"][:, [0, 2]].max() <= synthetic.WIDTH and proposals["boxes"][:, [1, 3]].max() <= synthetic.HEIGHT   # in the image's own pixels
    assert not proposals["boxes"].requires_grad and proposals["mask_probs"].requires_grad
    detector.zero_grad()
    proposals["mask_probs"].sum().backward()
    assert detector.roi_heads.mask_predictor.mask_fcn_logits.weight.grad.abs().sum() > 0


def test_inference_pass_returns_the_same_structure_without_gradient(detector, batch):
    detector.eval()
    proposals = instance2d.detect(detector, batch, score_threshold=0.0)
    assert set(proposals) == {"boxes", "class_index", "scores", "mask_probs", "batch_idx", "match"}
    assert not proposals["mask_probs"].requires_grad and (proposals["match"] == -1).all()
    with pytest.raises(AssertionError, match="eval"):
        detector.train()
        instance2d.detect(detector, batch)
