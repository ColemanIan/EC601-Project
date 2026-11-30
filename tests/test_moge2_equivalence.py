"""CAGE's MoGe-2 port against MoGe's own code (plan task F4.3). Needs three things that the ordinary test run does
not have, and is skipped without them:
  - MoGe's checkpoint at $CAGE_DATA/weights/moge-2-vitb-normal/model.pt
  - the DINOv2 code copied to cage/models/third_party/dinov2/
  - MoGe's own package importable (the moge-ref environment, or PYTHONPATH=$PWD/moge)
Run it on the SCC with:  pytest -m weights tests/test_moge2_equivalence.py
"""
import pytest

torch = pytest.importorskip("torch")

from cage.config import WEIGHTS

CHECKPOINT = WEIGHTS / "moge-2-vitb-normal" / "model.pt"
pytestmark = [pytest.mark.weights, pytest.mark.skipif(not CHECKPOINT.exists(), reason=f"{CHECKPOINT} is not there")]


@pytest.fixture(scope="module")
def ours():
    pytest.importorskip("cage.models.third_party.dinov2.hub.backbones")
    from cage.models.moge2 import MoGe2
    return MoGe2.from_checkpoint(CHECKPOINT).eval()


@pytest.fixture(scope="module")
def reference():
    module = pytest.importorskip("moge.model.v2")
    return module.MoGeModel.from_pretrained(str(CHECKPOINT)).eval()


def images():
    torch.manual_seed(0)
    return [torch.rand(1, 3, 240, 320), torch.rand(1, 3, 375, 1242), torch.rand(1, 3, 530, 730)]


def test_checkpoint_loads_strictly_and_names_every_part(ours):
    """from_checkpoint uses strict=True, so reaching this line means every key matched. Check the parts by name."""
    parts = {name.split(".")[0] for name in ours.state_dict()}
    assert {"encoder", "neck", "points_head", "mask_head", "scale_head"} <= parts


def test_forward_matches_moge(ours, reference):
    for image in images():
        with torch.no_grad():
            a, b = ours(image, num_tokens=1800), reference(image, num_tokens=1800)
        for key in ("points", "mask", "metric_scale", "normal"):
            if key in b:
                assert torch.allclose(a[key], b[key], atol=1e-4, rtol=1e-4), key


def test_metric_point_map_matches_moge_infer(ours, reference):
    from cage.geometry.frames import moge_K_to_pixels
    from cage.models.moge2 import metric_point_map
    for image in images():
        with torch.no_grad():
            depth, K, points, valid = metric_point_map(ours(image, num_tokens=1800))
            expected = reference.infer(image[0], num_tokens=1800, use_fp16=False)
        height, width = image.shape[-2:]
        inside = expected["mask"] & valid[0]
        assert inside.float().mean() > 0.5 * expected["mask"].float().mean()
        relative = ((depth[0] - expected["depth"]).abs() / expected["depth"])[inside]
        assert float(relative.max()) < 1e-3
        K_expected = moge_K_to_pixels(expected["intrinsics"].numpy(), width, height)
        assert abs(float(K[0, 0, 0]) / K_expected[0, 0] - 1) < 1e-3 and abs(float(K[0, 0, 2]) - K_expected[0, 2]) < 1e-3
