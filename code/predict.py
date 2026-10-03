#!/usr/bin/env python
"""Write prediction PNGs for a test folder. Metrics are optional and never used for selection.

  python predict.py --ckpt runs/exp44_s0/ema_last.pth --img_dir CAMO/Imgs --out preds/CAMO [--gt_dir CAMO/GT]
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from exp44 import FARNet
from exp44.data import TestSet


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True); p.add_argument("--img_dir", required=True)
    p.add_argument("--out", required=True); p.add_argument("--gt_dir", default=None)
    p.add_argument("--size", type=int, default=None); p.add_argument("--flip", action="store_true")
    p.add_argument("--batch", type=int, default=8); p.add_argument("--workers", type=int, default=4)
    p.add_argument("--no_pretrained", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)
    ck = torch.load(a.ckpt, map_location="cpu")
    ca = ck["args"]
    device = torch.device(a.device)
    model = FARNet(ca["encoder"], not a.no_pretrained, lora_r=ca["lora_r"], lora_alpha=ca["lora_alpha"]).to(device)
    model.load_trainable_state_dict(ck["model"])
    model.eval()
    size = a.size or ca["size"]
    ds = TestSet(a.img_dir, size, model.encoder.mean, model.encoder.std)
    os.makedirs(a.out, exist_ok=True)
    amp = torch.bfloat16 if device.type == "cuda" else None
    mae = []
    metrics = None
    if a.gt_dir:
        try:
            import py_sod_metrics as M
            metrics = {"Sm": M.Smeasure(), "wFm": M.WeightedFmeasure(), "Em": M.Emeasure()}
        except ImportError:
            print("py_sod_metrics not installed: reporting MAE only")
    for b in DataLoader(ds, a.batch, num_workers=a.workers):
        with torch.autocast(device_type=device.type, dtype=amp, enabled=amp is not None):
            prob = model.predict(b["image"].to(device), flip=a.flip).float().cpu()
        for i, name in enumerate(b["name"]):
            H, W = b["hw"][i].tolist()
            pr = F.interpolate(prob[i:i + 1], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
            arr = (pr.clamp(0, 1) * 255).round().byte().numpy()
            Image.fromarray(arr).save(os.path.join(a.out, name + ".png"))
            if a.gt_dir:
                gt = np.array(Image.open(os.path.join(a.gt_dir, name + ".png")).convert("L"))
                mae.append(np.abs(arr / 255.0 - (gt > 127)).mean())
                if metrics:
                    for m in metrics.values():
                        m.step(pred=arr, gt=gt)
    if a.gt_dir:
        res = {"N": len(mae), "MAE": float(np.mean(mae))}
        if metrics:
            res["Sm"] = float(metrics["Sm"].get_results()["sm"])
            res["wFm"] = float(metrics["wFm"].get_results()["wfm"])
            res["Em"] = float(metrics["Em"].get_results()["em"]["curve"].mean())
        print(json.dumps(res))
        json.dump(res, open(os.path.join(a.out, "_metrics.json"), "w"))


if __name__ == "__main__":
    main()
