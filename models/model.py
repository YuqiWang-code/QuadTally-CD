"""SChanger controls and QuadTally-CD variants."""

from .backbones import SChangerSmall
from .quad_tally_cd import QuadTallyCD

TRAIN_VARIANTS = ("a0", "a1", "a2", "a5")


def build_model(variant, pretrained=None):
    if variant in ("a0", "a1"):
        model = SChangerSmall(full_resolution=variant == "a0", fusion_channels=5 if variant == "a0" else 4)
        trunk = model
    else:
        model = QuadTallyCD(variant)
        trunk = model.backbone
    if pretrained is not None:
        model.initialization = trunk.load_pretrained(pretrained)
    return model


def predict(model, a, b):
    result = model(a, b)
    if isinstance(model, SChangerSmall):
        logits, maps = result
        return {"logits": logits, "maps": maps}
    return result
