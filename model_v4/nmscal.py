"""逐类 NMS 阈值：val 上扫，test 上验。

    python -m model_v4.nmscal --weights runs/fp_tiny_s0/best.pt --data neu-det-3way

## 为什么这条和"提高置信度门槛"不同

置信度阈值对 AP 是恒等或有害操作 —— AP 已对所有阈值取平均，截尾只会不变或
掉 recall。**NMS 阈值不是**：它按几何重叠删框，不按分数次序，删掉一个压在
TP 上面的高分 FP，AP 会真的涨。

## 动机

viz_crazing/06_crazing_246.png：4 个真值带，十几个预测带，彼此是纵向范围
不同的嵌套裁剪。fpgeom 量到 crazing 的 FP 有 61% 落在真值半个框宽以内，
|尺度比| 中位 0.251 —— 两个同心带差 1.29 倍时 IoU 约 0.60，差 1.6 倍时约
0.39，**正好卡在全局 NMS 阈值 0.45 底下活下来**。

而当前 NMS 用全类统一的 0.45，是在 val 上按全局 mAP50 调的。弥散类需要比
紧致类更狠的抑制，这从形态上就该不一样，但逐类阈值从没试过（归档里试过
"类级缩放规则 +0.000"，那是改框大小，不是改抑制强度）。

## 协议

在 val 上对每个类独立扫 IoU 阈值取 AP50 最优，冻结后在 test 上评。
逐类挑 = 6~10 个自由度，必须在独立划分上验，否则就是在测试集上调参。
"""
import argparse
import json

import numpy as np
import torch

from model.dataset import build_dataloader, dataset_classes
from model.head import non_max_suppression
from model.metrics import DetMetrics
from model.val import xywhn_to_xyxy
from model.yolo_sam2 import YOLOSAM2

GRID = (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7)


def raw(model, loader, imgsz, device, conf):
    """只跑一次前向，把 NMS 前的预测缓存下来 —— 扫阈值不该重复推理。"""
    out = []
    with torch.no_grad():
        for imgs, targets, _ in loader:
            imgs = imgs.to(device)
            p = model(imgs)
            for i in range(imgs.shape[0]):
                lab = xywhn_to_xyxy(
                    targets[targets[:, 0] == i][:, 1:].to(device), imgsz)
                out.append((p[i:i+1].cpu(), lab.cpu()))
    return out


def score(cache, names, thr_map, conf, maxdet=300):
    m = DetMetrics(names)
    for p, lab in cache:
        keep = []
        for ci, c in enumerate(names):
            d = non_max_suppression(p, conf_thres=conf, iou_thres=thr_map[c],
                                    max_det=maxdet, multi_label=True)[0]
            keep.append(d[d[:, 5] == ci])
        m.update(torch.cat(keep, 0) if keep else torch.zeros(0, 6), lab)
    return m.compute()


def main(argv=None):
    ap = argparse.ArgumentParser("逐类 NMS 阈值")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="neu-det-3way")
    ap.add_argument("--fit-split", default="val")
    ap.add_argument("--eval-split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--base-iou", type=float, default=0.45)
    ap.add_argument("--json", default=None)
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    names = dataset_classes(args.data)
    model = YOLOSAM2.load(args.weights, map_location="cpu").to(args.device).eval()
    def mk(s):
        return build_dataloader(args.data, s, classes=names, imgsz=args.imgsz,
                                batch_size=args.batch_size, augment=False,
                                shuffle=False, workers=args.workers)
    cv = raw(model, mk(args.fit_split), args.imgsz, args.device, args.conf)
    ct = raw(model, mk(args.eval_split), args.imgsz, args.device, args.conf)

    # val 上逐类扫：每个类单独变阈值，其余类固定在 base
    print(f"{args.fit_split} 上逐类扫 NMS IoU 阈值（其余类固定 {args.base_iou}）\n")
    best = {c: args.base_iou for c in names}
    print(f"{'类别':<18}{'最优阈值':>10}{'val AP50':>11}{'@0.45':>10}{'Δ':>9}")
    for c in names:
        aps = []
        for t in GRID:
            tm = dict(best); tm[c] = t
            aps.append(score(cv, names, tm, args.conf)["per_class"][c]["AP50"])
        i = int(np.argmax(aps))
        b45 = aps[list(GRID).index(args.base_iou)]
        best[c] = GRID[i]
        print(f"{c:<18}{GRID[i]:>10.2f}{aps[i]:>11.4f}{b45:>10.4f}"
              f"{aps[i]-b45:>+9.4f}")

    base = {c: args.base_iou for c in names}
    rb = score(ct, names, base, args.conf)
    rr = score(ct, names, best, args.conf)
    print(f"\n{args.data}/{args.eval_split}  （阈值选自 {args.fit_split}）\n")
    print(f"{'':<18}{'统一0.45':>12}{'逐类':>12}{'Δ':>10}")
    for k in ("mAP50", "mAP50-95"):
        print(f"{k:<18}{rb[k]:>12.4f}{rr[k]:>12.4f}{rr[k]-rb[k]:>+10.4f}")
    print(f"\n{'类别':<18}{'阈值':>7}{'AP50 统一':>12}{'AP50 逐类':>12}{'Δ':>10}")
    for c in names:
        a, b = rb["per_class"][c]["AP50"], rr["per_class"][c]["AP50"]
        print(f"{c:<18}{best[c]:>7.2f}{a:>12.4f}{b:>12.4f}{b-a:>+10.4f}")
    print(f"\nMDE = 0.028")
    if args.json:
        json.dump({"thr": best,
                   "base": {k: rb[k] for k in ("mAP50", "mAP50-95")},
                   "tuned": {k: rr[k] for k in ("mAP50", "mAP50-95")}},
                  open(args.json, "w"), indent=2)


if __name__ == "__main__":
    main()
