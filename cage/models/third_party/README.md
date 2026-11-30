Third-party code that CAGE uses unchanged.

dinov2/   copy of moge/moge/model/modules/dinov2 (the DINOv2 Vision Transformer, Apache License 2.0, Meta Platforms).
          It is copied whole, with its license file, so that MoGe's checkpoint loads with identical parameter names:

              cp -r moge/moge/model/modules/dinov2 cage/models/third_party/dinov2

          cage/models/moge2.py imports cage.models.third_party.dinov2.hub.backbones. Nothing else imports it.
