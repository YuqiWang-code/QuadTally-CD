"""Time-specific RGB statistics in [0, 1], before random time reversal."""

import numpy as np
from PIL import Image, ImageStat

# SChanger training statistics: levir.json (445 source pairs), sysu.json
# (12,000 patches), cdd.json (10,000 patches).
# https://github.com/zhouziyu-cn/SChanger/tree/main/evaluation/normalization
NORMALIZATION = {
    "LEVIR-CD-256": {
        "A": {
            "means": [0.45026044289717515, 0.446668114688959, 0.3813465843039952],
            "stds": [0.1925891780535157, 0.18164736340554913, 0.16908678193942883],
        },
        "B": {
            "means": [0.34552285333028, 0.33819558165046604, 0.2888154650337241],
            "stds": [0.14433633445688848, 0.1401681538629398, 0.13276723187123793],
        },
    },
    "SYSU-CD-256": {
        "A": {
            "means": [0.3965957462346802, 0.5284619560142358, 0.4654002889618278],
            "stds": [0.20213536989712155, 0.1581118941680373, 0.15296702515659855],
        },
        "B": {
            "means": [0.4020236350192378, 0.48766126711418234, 0.3989568755030632],
            "stds": [0.18235274970981602, 0.15682769317319617, 0.15437150396398888],
        },
    },
    "CDD-CD-256": {
        "A": {
            "means": [0.35389370022153016, 0.391042128623277, 0.3430657129250467],
            "stds": [0.15333629660289735, 0.15479207785390317, 0.1429063016015105],
        },
        "B": {
            "means": [0.4732441990595311, 0.4986155928853899, 0.46873126817047595],
            "stds": [0.1606831526578404, 0.1639589279582724, 0.15758858984299004],
        },
    },
}


def train_normalization(directory, names):
    """Average RGB means and population standard deviations over training images."""
    result = {}
    for phase in ("A", "B"):
        moments = np.zeros((2, 3), dtype=np.float64)
        for name in names:
            with Image.open(directory / phase / name) as image:
                stats = ImageStat.Stat(image.convert("RGB"))
                moments += [stats.mean, stats.stddev]
        mean, std = moments / (255 * len(names))
        result[phase] = {"means": mean.tolist(), "stds": std.tolist()}
    return result
