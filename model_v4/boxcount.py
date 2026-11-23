"""工作点上到底出几个框？—— 预测数与真值数的逐类对照。

    python -m model_v4.boxcount --weights runs/fp_tiny_s0/best.pt \
        --data neu-det-3way --split test --thr 0.232

viz 默认用 conf 0.05 画图，那远低于实际工作点（thrcal 校准出的
max-F1 阈值是 NEU 0.232 / GC10 0.229），所以图上框特别多。本脚本量的是
**工作点上**每张图出几个框、和真值数差多少。

"框太多"有两种，要分开：
    数量对但认错   ->  精确率问题，受排序能力限制（AUC 0.904 已封顶）
    数量本身超标   ->  可以靠阈值/抑制直接压下去
"""
import argparse
from collections import defaultdict

import numpy as np
import torch

from model.dataset import build_dataloader, dataset_classes
from model.head import non_max_suppression
from model.val import xywhn_to_xyxy
from model.yolo_sam2 import YOLOSAM2


def main(argv=None):
    ap = argparse.ArgumentParser("预测框数 vs 真值框数")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="neu-det-3way")
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--thr", type=float, nargs="+",
                    default=[0.05, 0.15, 0.25, 0.35],
                    help="要对照的置信度阈值")
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    names = dataset_classes(args.data)
    model = YOLOSAM2.load(args.weights, map_location="cpu").to(args.device).eval()
    loader = build_dataloader(args.data, args.split, classes=names,
                              imgsz=args.imgsz, batch_size=args.batch_size,
                              augment=False, shuffle=False, workers=args.workers)
    nd = {t: defaultdict(list) for t in args.thr}
    ng = defaultdict(list)
    nimg = 0
    with torch.no_grad():
        for imgs, targets, _ in loader:
            imgs = imgs.to(args.device)
            det = non_max_suppression(model(imgs), conf_thres=min(args.thr),
                                      iou_thres=args.iou, max_det=300,
                                      multi_label=True)
            for i in range(imgs.shape[0]):
                lab = targets[targets[:, 0] == i][:, 1:].cpu()
                d = det[i].cpu()
                for ci, c in enumerate(names):
                    g = int((lab[:, 0] == ci).sum())
                    if g == 0:
                        continue          # 只统计该类真的出现的图
                    ng[c].append(g)
                    dc = d[d[:, 5] == ci]
                    for t in args.thr:
                        nd[t][c].append(int((dc[:, 4] >= t).sum()))
            nimg += imgs.shape[0]

    print(f"{args.data}/{args.split}  {nimg} 张图\n")
    print(f"{'类别':<18}{'真值/图':>9}" +
          "".join(f"{'conf'+str(t):>12}" for t in args.thr))
    for c in names:
        if not ng[c]:
            continue
        row = f"{c:<18}{np.mean(ng[c]):>9.2f}"
        for t in args.thr:
            v = np.mean(nd[t][c])
            row += f"{v:>8.2f}({v/np.mean(ng[c]):>2.1f}x)"
        print(row)
    print("\n括号内是预测数/真值数的倍率。1.0x 表示数量已经正常。")
    print("倍率接近 1 而 AP 仍低 -> 数量对、认错了，是排序问题；")
    print("倍率远大于 1          -> 数量本身超标，阈值/抑制能直接压。")


if __name__ == "__main__":
    main()
