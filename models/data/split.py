"""Source-disjoint training subsets for LEVIR-CD-256."""

import random


def levir_partition(names):
    # train_<source>_<tile>.png, sixteen tiles per 1024² source.
    groups = {}
    for name in names:
        source, _ = name.rsplit("_", 1)
        groups.setdefault(source, []).append(name)
    sources = sorted(groups)
    random.Random(36).shuffle(sources)
    n_main = int(len(sources) * 0.8)
    n_fit = (len(sources) - n_main) // 2
    parts = {
        "main": sources[:n_main],
        "fit": sources[n_main:n_main + n_fit],
        "dev": sources[n_main + n_fit:],
    }
    return {key: [tile for group in ids for tile in sorted(groups[group])] for key, ids in parts.items()}
