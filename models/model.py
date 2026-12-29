"""SChanger controls and QuadTally-CD variants."""

from .backbones import SChangerSmall
from .quad_tally_cd import RUN4_VARIANTS, QuadTallyCD

V1_VARIANTS = ("a0", "a1", "a2", "a5")
TRAIN_VARIANTS = V1_VARIANTS + RUN4_VARIANTS


def build_model(variant, pretrained=None, *, paired_init=False):
    if paired_init:
        reference = SChangerSmall()
        reference.initialization = reference.load_pretrained(pretrained)
        if variant == "a0":
            return reference
    if variant in ("a0", "a1"):
        model = SChangerSmall(full_resolution=variant == "a0", fusion_channels=5 if variant == "a0" else 4)
        trunk = model
    else:
        model = QuadTallyCD(variant)
        trunk = model.backbone
    if paired_init:
        # Include temporal fusion layers absent from the single-date checkpoint.
        source = reference.state_dict()
        common = {key: source[key] for key in trunk.state_dict()}
        if variant == "a1":
            common["head6.0.conv.weight"] = common["head6.0.conv.weight"][:, :4]
        trunk.load_state_dict(common)
        model.initialization = {
            "loaded_keys": sum(".diff." not in k for k in common),
            "loaded_params": sum(p.numel() for k, p in trunk.named_parameters() if ".diff." not in k),
        }
    elif pretrained is not None:
        model.initialization = trunk.load_pretrained(pretrained)
    return model


def predict(model, a, b):
    result = model(a, b)
    if isinstance(model, SChangerSmall):
        logits, maps = result
        return {"logits": logits, "maps": maps}
    return result
