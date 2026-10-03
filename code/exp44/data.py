"""Datasets for scribble-supervised COD.

Expected layout (all masks are PNGs named <image stem>.png):
  img_dir/       RGB images (.jpg / .png)
  scribble_dir/  S-COD scribbles; pixel value fg_value = foreground, bg_value = background,
                 anything else = unlabelled. CHECK the values in your copy (defaults 1 and 2).
  pseudo_dir/    pseudo-masks (AMSP), 0-255
  alp_dir/       optional ALP maps from tools/precompute_alp.py, 0-255
"""
import hashlib
import math
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def list_stems(d):
    return {os.path.splitext(f)[0]: f for f in sorted(os.listdir(d)) if f.lower().endswith(IMG_EXT)}


def split_holdout(stems, pct=10, seed=0):
    """Deterministic train / held-out split of TRAINING images (hash of the file stem)."""
    tr, ho = [], []
    for s in sorted(stems):
        h = int(hashlib.md5(f"{seed}:{s}".encode()).hexdigest(), 16) % 100
        (ho if h < pct else tr).append(s)
    return tr, ho


def _load_gray(path):
    return torch.from_numpy(np.array(Image.open(path).convert("L"))).float()


class WSCODTrain(Dataset):
    def __init__(self, img_dir, scribble_dir, pseudo_dir, alp_dir=None, size=672,
                 mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), train=True,
                 fg_value=1, bg_value=2, stems=None, scale=(0.5, 1.0)):
        self.img_dir, self.scribble_dir, self.pseudo_dir, self.alp_dir = img_dir, scribble_dir, pseudo_dir, alp_dir
        files = list_stems(img_dir)
        have = [s for s in files if os.path.exists(os.path.join(scribble_dir, s + ".png"))
                and os.path.exists(os.path.join(pseudo_dir, s + ".png"))
                and (alp_dir is None or os.path.exists(os.path.join(alp_dir, s + ".png")))]
        have_set = set(have)
        self.stems = [s for s in (stems if stems is not None else sorted(have)) if s in have_set]
        if not self.stems:
            raise RuntimeError("no samples found: check img_dir / scribble_dir / pseudo_dir / alp_dir")
        self.files = files
        self.size, self.train, self.scale = size, train, scale
        self.fg_value, self.bg_value = fg_value, bg_value
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)

    def __len__(self):
        return len(self.stems)

    def check_scribble_values(self, n=20):
        """Fail early if the scribble encoding does not match fg_value / bg_value."""
        seen = set()
        for s in self.stems[:n]:
            seen |= set(np.unique(np.array(Image.open(os.path.join(self.scribble_dir, s + ".png")).convert("L"))).tolist())
        if self.fg_value not in seen or self.bg_value not in seen:
            raise RuntimeError(f"scribble values found {sorted(seen)}; expected fg={self.fg_value}, bg={self.bg_value}. "
                               "Set --scribble_fg / --scribble_bg to match your files.")
        return sorted(seen)

    def __getitem__(self, i):
        s = self.stems[i]
        img = torch.from_numpy(np.array(Image.open(os.path.join(self.img_dir, self.files[s])).convert("RGB")))
        img = img.permute(2, 0, 1).float() / 255.0
        sc = _load_gray(os.path.join(self.scribble_dir, s + ".png"))
        maps = [(sc == self.fg_value).float(), (sc == self.bg_value).float(),
                _load_gray(os.path.join(self.pseudo_dir, s + ".png")) / 255.0]
        if self.alp_dir is not None:
            maps.append(_load_gray(os.path.join(self.alp_dir, s + ".png")) / 255.0)
        maps = torch.stack(maps)
        if maps.shape[-2:] != img.shape[-2:]:
            maps = F.interpolate(maps[None], size=img.shape[-2:], mode="nearest")[0]
        H, W = img.shape[-2:]
        if self.train:
            y0, x0, h, w = self._rrc(H, W)
            img, maps = img[:, y0:y0 + h, x0:x0 + w], maps[:, y0:y0 + h, x0:x0 + w]
        S = (self.size, self.size)
        img = F.interpolate(img[None], size=S, mode="bilinear", align_corners=False, antialias=True)[0].clamp(0, 1)
        maps = F.interpolate(maps[None], size=S, mode="bilinear", align_corners=False, antialias=True)[0]
        if self.train:
            if random.random() < 0.5:
                img, maps = img.flip(-1), maps.flip(-1)
            img = self._photometric(img)
        fg, bg = maps[0] > 0.2, maps[1] > 0.2
        scrib = torch.zeros(S, dtype=torch.long)
        scrib[fg & ~bg] = 1
        scrib[bg & ~fg] = 2
        out = {"image": (img - self.mean) / self.std, "scribble": scrib[None],
               "pseudo": maps[2:3].clamp(0, 1), "name": s}
        if self.alp_dir is not None:
            out["alp"] = maps[3:4].clamp(0, 1)
        return out

    def _rrc(self, H, W):
        for _ in range(10):
            area = random.uniform(*self.scale) * H * W
            ratio = math.exp(random.uniform(math.log(3 / 4), math.log(4 / 3))) * W / H
            w, h = int(round(math.sqrt(area * ratio))), int(round(math.sqrt(area / ratio)))
            if 0 < w <= W and 0 < h <= H:
                return random.randint(0, H - h), random.randint(0, W - w), h, w
        return 0, 0, H, W

    @staticmethod
    def _photometric(img):
        img = img * random.uniform(0.8, 1.2)
        m = img.mean()
        img = (img - m) * random.uniform(0.8, 1.2) + m
        return img.clamp(1e-4, 1).pow(random.uniform(0.8, 1.25))


class TestSet(Dataset):
    def __init__(self, img_dir, size=672, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        self.img_dir = img_dir
        self.files = list_stems(img_dir)
        self.stems = sorted(self.files)
        self.size = size
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        s = self.stems[i]
        im = Image.open(os.path.join(self.img_dir, self.files[s])).convert("RGB")
        W, H = im.size
        x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255.0
        x = F.interpolate(x[None], size=(self.size, self.size), mode="bilinear", align_corners=False,
                          antialias=True)[0].clamp(0, 1)
        return {"image": (x - self.mean) / self.std, "name": s, "hw": torch.tensor([H, W])}
