"""Global binary scores and ground-truth 2×2 cell diagnostics."""

import torch


def _ratio(num, den):
    return num / den if den else 0.0


class ChangeMetrics:
    """Accumulate binary [B, H, W] predictions without per-batch device transfers."""

    def __init__(self):
        self.counts = None

    @torch.no_grad()
    def update(self, pred, target):
        if pred.shape != target.shape or target.ndim != 3:
            raise ValueError("pred and target must have the same [B,H,W] shape")
        batch, h, w = target.shape
        if h % 2 or w % 2:
            raise ValueError("2×2 diagnostics require even image dimensions")

        # Cells start at the top left of each image. Classify cells by the
        # number of true positives in the label, then count errors in pixels.
        true = target.bool().reshape(batch, h // 2, 2, w // 2, 2)
        positive = pred.bool().reshape_as(true)
        k = true.sum(dim=(2, 4), keepdim=True)
        tp = (true & positive).sum()
        fp = (~true & positive).sum()
        fn = (true & ~positive).sum()
        tn = true.numel() - tp - fp - fn
        pure_bg_fp = ((k == 0) & positive).sum()
        pure_change_fn = ((k == 4) & ~positive).sum()
        pure_change_pixels = 4 * (k == 4).sum()
        counts = torch.stack((tp, fp, fn, tn, pure_bg_fp, pure_change_fn, pure_change_pixels))
        if self.counts is None:
            self.counts = counts
        else:
            self.counts += counts

    def compute(self):
        if self.counts is None:
            raise ValueError("No samples to evaluate")
        tp, fp, fn, tn, bg_fp, change_fn, change_pixels = self.counts.tolist()
        n = tp + fp + fn + tn
        expected = (tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)
        mixed_tp = tp - (change_pixels - change_fn)
        mixed_fp, mixed_fn = fp - bg_fp, fn - change_fn
        return {
            "recall": _ratio(tp, tp + fn),
            "precision": _ratio(tp, tp + fp),
            "oa": _ratio(tp + tn, n),
            "f1": _ratio(2 * tp, 2 * tp + fp + fn),
            "iou": _ratio(tp, tp + fp + fn),
            "kappa": _ratio(n * (tp + tn) - expected, n * n - expected),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "mixed_f1": _ratio(2 * mixed_tp, 2 * mixed_tp + mixed_fp + mixed_fn),
            "mixed_tp": mixed_tp, "mixed_fp": mixed_fp, "mixed_fn": mixed_fn,
            "pure_bg_fp": bg_fp, "pure_change_fn": change_fn,
        }
