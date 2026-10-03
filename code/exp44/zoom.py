"""Zoom distillation.

Evidence from Exp.42 (T1): detect-then-zoom at test time gives +0.010 Sm on
COD10K (small objects) and about 0 on CAMO/NC4K. Here the zoom is moved into
training: an EMA teacher predicts on an object-centred zoomed crop, and the
student's single global pass is trained to reproduce it inside the crop.
Inference then needs one pass only.
"""
import torch
import torch.nn.functional as F


@torch.no_grad()
def object_boxes(ref, margin=0.25, min_side=0.2, max_area=0.35):
    """Object-centred crop boxes from a reference mask.

    ref : (B,1,H,W) bool/float mask (pseudo-mask or scribble foreground)
    Returns a list of (x0, y0, x1, y1) or None. A box is None when there is no
    foreground or when the crop would cover more than ``max_area`` of the image
    (zooming a large object adds nothing). Boxes keep the image aspect ratio.
    """
    B, _, H, W = ref.shape
    out = []
    for i in range(B):
        ys, xs = torch.nonzero(ref[i, 0] > 0.5, as_tuple=True)
        if ys.numel() == 0:
            out.append(None)
            continue
        y0, y1 = ys.min().item(), ys.max().item() + 1
        x0, x1 = xs.min().item(), xs.max().item() + 1
        bh, bw = (y1 - y0) * (1 + 2 * margin), (x1 - x0) * (1 + 2 * margin)
        bh, bw = max(bh, min_side * H), max(bw, min_side * W)
        s = max(bh / H, bw / W)          # same aspect ratio as the image
        bh, bw = s * H, s * W
        if s * s > max_area or s >= 1.0:
            out.append(None)
            continue
        cy, cx = 0.5 * (y0 + y1), 0.5 * (x0 + x1)
        ny0 = int(round(min(max(cy - bh / 2, 0), H - bh)))
        nx0 = int(round(min(max(cx - bw / 2, 0), W - bw)))
        ny1, nx1 = min(H, ny0 + int(round(bh))), min(W, nx0 + int(round(bw)))
        if ny1 - ny0 < 8 or nx1 - nx0 < 8:
            out.append(None)
            continue
        out.append((nx0, ny0, nx1, ny1))
    return out


def zoom_targets(images, boxes, teacher_fn):
    """Run the teacher on the zoomed crops once. Returns a list of (index, box, target)
    where target is the teacher probability resampled to the crop's size in the global view."""
    idx = [i for i, b in enumerate(boxes) if b is not None]
    if not idx:
        return []
    H, W = images.shape[-2:]
    crops = torch.cat([
        F.interpolate(images[i:i + 1, :, boxes[i][1]:boxes[i][3], boxes[i][0]:boxes[i][2]],
                      size=(H, W), mode="bilinear", align_corners=False) for i in idx])
    with torch.no_grad():
        t = teacher_fn(crops).float()
    out = []
    for j, i in enumerate(idx):
        x0, y0, x1, y1 = boxes[i]
        out.append((i, boxes[i], F.adaptive_avg_pool2d(t[j:j + 1], (y1 - y0, x1 - x0))))
    return out


def zoom_loss_from_targets(student_logits, targets, gamma=1.0):
    """Confidence-weighted BCE between the student's global-view logits inside each crop
    and the teacher's zoomed prediction. Returns a scalar (0 if there are no targets)."""
    loss = student_logits.sum() * 0.0
    if not targets:
        return loss
    for i, (x0, y0, x1, y1), tz in targets:
        s = student_logits[i:i + 1, :, y0:y1, x0:x1].float()
        wgt = (2 * tz - 1).abs().pow(gamma)
        loss = loss + (wgt * F.binary_cross_entropy_with_logits(s, tz, reduction="none")).sum() \
            / wgt.sum().clamp_min(1.0)
    return loss / len(targets)


def zoom_distill_loss(student_logits, images, boxes, teacher_fn, gamma=1.0):
    """Convenience wrapper. Returns (loss, fraction of the batch that was zoomed)."""
    targets = zoom_targets(images, boxes, teacher_fn)
    return zoom_loss_from_targets(student_logits, targets, gamma), len(targets) / max(1, len(boxes))
