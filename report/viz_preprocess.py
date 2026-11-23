"""Draw the preprocessing pipeline of preprocess.py, one panel per stage.

Every stage calls the real code in ``model.dataset`` -- ``letterbox`` and
``NEUDetDataset._augment`` with all but one probability forced to zero -- so
the figure cannot drift away from what the dataloader actually does.  The
boxes are drawn from the labels each stage returns, which is the point: a
label transform that is wrong shows up here as a box sliding off its defect,
and nothing in a loss curve ever says so.

    python3 -m report.viz_preprocess --data neu-det-3way --img crazing_100.jpg
    python3 -m report.viz_preprocess --data gc10-3way --n 3 --out visual/preprocess
"""
# img_files[i]                          路径（可能是符号链接，open() 自动跟随）
#    │
#    ├─► PIL open → RGB                 NEU 原图 640×640；GC10 2048×1000
#    │
#    ├─► letterbox(imgsz)               等比缩放 + 灰边填充到 640×640
#    │      └─ 标签同步变换：cx,cy,w,h 按缩放比 r 和填充量 dx,dy 重算
#    │
#    ├─► 增广（仅 train）                水平翻转 0.5 / 垂直 0.3 / 90° 旋转 0.3
#    │                                  亮度 0.3 / 仿射缩放 0.5 / 平移 0.1
#    │                                  **mosaic = 0（实测有害，见 模型架构.md 1.3）**
#    │
#    ├─► to tensor, /255                (3, 640, 640) float
#    │
#    └─► 标准化                          (x − mean) / std
#           mean = (0.485, 0.456, 0.406)   ← ImageNet 常数，SAM2 训练时所用
#           std  = (0.229, 0.224, 0.225)


import argparse
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from model.dataset import (SAM2_MEAN, SAM2_STD, NEUDetDataset, dataset_classes,
                           letterbox)

BOX_COLOR = "#00c853"


def _to_xyxy(lab: np.ndarray, w: int, h: int):
    """(n,5) [cls, cx, cy, w, h] normalised -> absolute xyxy + class."""
    out = []
    for c, cx, cy, bw, bh in lab:
        out.append((int(c), (cx - bw / 2) * w, (cy - bh / 2) * h,
                    (cx + bw / 2) * w, (cy + bh / 2) * h))
    return out


def _panel(ax, arr, lab, title, names, subtitle=""):
    ax.imshow(arr)
    h, w = arr.shape[:2]
    for c, x1, y1, x2, y2 in _to_xyxy(lab, w, h):
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                   edgecolor=BOX_COLOR, linewidth=1.4))
        ax.text(x1, max(y1 - 4, 6), names[c] if c < len(names) else str(c),
                color=BOX_COLOR, fontsize=6, va="bottom")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(subtitle or f"{w}x{h}  |  {len(lab)} box", fontsize=7)
    ax.set_xticks([]); ax.set_yticks([])


def stages(ds: NEUDetDataset, idx: int, seed: int = 0):
    """The pipeline, stage by stage, as ``(title, uint8 image, labels)``."""
    path = ds.img_files[idx]
    im = Image.open(path).convert("RGB")
    lab0 = ds._load_label(ds.lbl_files[idx])
    out = [("1. original (PIL, RGB)", np.asarray(im, np.uint8), lab0.copy())]

    # --- letterbox: the labels follow the scale r and the pad (dx, dy) ---
    w0, h0 = im.size
    lb, r, (dx, dy) = letterbox(im, ds.imgsz)
    lab = lab0.copy()
    if len(lab):
        lab[:, 1] = (lab[:, 1] * w0 * r + dx) / ds.imgsz
        lab[:, 2] = (lab[:, 2] * h0 * r + dy) / ds.imgsz
        lab[:, 3] = lab[:, 3] * w0 * r / ds.imgsz
        lab[:, 4] = lab[:, 4] * h0 * r / ds.imgsz
    arr = np.asarray(lb, np.uint8)
    out.append((f"2. letterbox({ds.imgsz})",
                arr, lab.copy()))

    # --- one augmentation at a time, through the dataset's own _augment ---
    probs = dict(hflip=ds.hflip, vflip=ds.vflip, rot90=ds.rot90,
                 brightness=ds.brightness)
    order = [("affine", "3. affine (scale/translate)"),
             ("hflip", "4. horizontal flip"),
             ("vflip", "5. vertical flip"),
             ("rot90", "6. rot90"),
             ("brightness", "7. brightness")]
    for k, (key, title) in enumerate(order):
        for p in probs:                      # silence every other branch
            setattr(ds, p, 1.0 if p == key else 0.0)
        random.seed(seed + 17 * k)
        arr, lab = ds._augment(arr.copy(), lab.copy(), affine=(key == "affine"))
        out.append((title, np.ascontiguousarray(arr), lab.copy()))
    for p, v in probs.items():               # leave the dataset as we found it
        setattr(ds, p, v)

    # --- to tensor, /255, standardise ---
    img = torch.from_numpy(arr.transpose(2, 0, 1).copy()).float().div_(255.0)
    norm = (img - torch.tensor(SAM2_MEAN).view(3, 1, 1)) / \
        torch.tensor(SAM2_STD).view(3, 1, 1)
    return out, img, norm, lab


def figure(ds, idx, names, seed, out_png):
    panels, img, norm, lab = stages(ds, idx, seed)
    fig = plt.figure(figsize=(16, 7.5))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.95], hspace=0.28,
                          wspace=0.12)

    for k, (title, arr, plab) in enumerate(panels[:7]):
        _panel(fig.add_subplot(gs[k // 4, k % 4]), arr, plab, title, names)

    # 8th panel: the normalised tensor, mapped back to 0..1 only so it can be
    # shown -- the model sees the unclipped values the histogram plots.
    ax = fig.add_subplot(gs[1, 3])
    show = (norm * torch.tensor(SAM2_STD).view(3, 1, 1) +
            torch.tensor(SAM2_MEAN).view(3, 1, 1)).clamp(0, 1)
    _panel(ax, show.permute(1, 2, 0).numpy(), lab,
           "8. tensor /255 + standardise", names,
           subtitle=f"CHW float {tuple(norm.shape)}  |  "
                    f"mean {norm.mean():+.2f}  std {norm.std():.2f}")

    fig.suptitle(f"preprocessing: {os.path.basename(ds.img_files[idx])}",
                 fontsize=11)
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close(fig)

    # value distribution before / after standardisation, on its own axes
    fig2, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, t, ttl in ((axes[0], img, "after /255"),
                       (axes[1], norm, "after (x - mean) / std")):
        for c, col in zip(range(3), ("#d32f2f", "#388e3c", "#1976d2")):
            ax.hist(t[c].flatten().numpy(), bins=80, histtype="step",
                    color=col, linewidth=1.1)
        ax.axvline(0, color="0.5", linewidth=0.8, linestyle="--")
        ax.set_title(f"{ttl}   (mean {t.mean():+.3f}, std {t.std():.3f})",
                     fontsize=9)
        ax.set_yticks([])
    fig2.tight_layout()
    hist_png = out_png.replace(".png", "_hist.png")
    fig2.savefig(hist_png, dpi=140)
    plt.close(fig2)
    return out_png, hist_png


def main(argv=None):
    ap = argparse.ArgumentParser("visualise the preprocessing pipeline")
    ap.add_argument("--data", default="neu-det-3way")
    ap.add_argument("--split", default="train")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--img", default=None, help="filename substring to pick")
    ap.add_argument("--n", type=int, default=1, help="how many images")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="visual/preprocess")
    args = ap.parse_args(argv)

    names = dataset_classes(args.data)
    ds = NEUDetDataset(args.data, args.split, imgsz=args.imgsz, augment=True,
                       classes=names, normalize=True)
    idxs = [i for i, f in enumerate(ds.img_files)
            if args.img is None or args.img in os.path.basename(f)]
    if not idxs:
        raise SystemExit(f"no image matching {args.img!r} in {args.data}/{args.split}")
    if args.img is None:
        idxs = random.Random(args.seed).sample(idxs, min(args.n, len(idxs)))
    idxs = idxs[:args.n]

    os.makedirs(args.out, exist_ok=True)
    for i in idxs:
        stem = os.path.splitext(os.path.basename(ds.img_files[i]))[0]
        p, h = figure(ds, i, names, args.seed, os.path.join(args.out, stem + ".png"))
        print(p)
        print(h)


if __name__ == "__main__":
    main()
