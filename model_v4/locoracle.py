"""定位紧致度的神谕：mAP50-95 那条轴上还有多少空间？

    python -m model_v4.locoracle --weights runs/fp_tiny_s0/best.pt \
        --data neu-det-3way --split val --imgsz 640

## 为什么要问这个

排序那条轴已经封闭：五个探针、四组特征（逐框几何 / 候选间关系 / 学出来的
inside-ring-context / (min,max) 连通层级）、两种学习器（线性 + 树），
crazing 的 AUC 一律停在 0.904，最好 +0.002。

但排序管的是"哪个框对（IoU>=0.5 能不能匹配上）"，**"框有多紧"是独立的失效
模式**，探针覆盖不到。而全项目五十多个配置**全部按 mAP50 选轮次、按 mAP50
判定**，`--iou-type` 里也只有 ciou/siou/iou —— 这条轴从没被针对过。

本脚本不训练任何东西，只做变量替换后重算指标，几分钟出结果。

## 六个变体

    baseline       原样
    oracle_score   分数 <- 与同类真值的最大 IoU        （排序神谕，作对照）
    oracle_center  保留预测的 w,h，中心移到匹配真值的中心
    oracle_size    保留预测的中心，w,h 换成匹配真值的
    oracle_box     整个框换成匹配的真值框               （定位神谕）
    oracle_both    框换成真值 且 分数 <- 1              （上界）

center 与 size 两个变体把定位误差拆成"位置"与"尺度"两项 —— 若差距主要来自
size，那说明模型不知道缺陷该有多大（与弥散类的范围歧义一致）；若来自
center，那是另一回事。

## 判读

mAP50-95 从 baseline 到 oracle_box 的跳幅，就是"定位紧致度"这条轴的头顶
空间。跳幅 < 0.05 -> 这条轴也关闭，停止找架构。
"""
import argparse
import json

import torch

from model.dataset import build_dataloader, dataset_classes
from model.val import xywhn_to_xyxy
from model.head import non_max_suppression
from model.metrics import DetMetrics
from model.yolo_sam2 import YOLOSAM2

VARIANTS = ("baseline", "oracle_score", "oracle_center", "oracle_size",
            "oracle_box", "oracle_both")


def _iou(a, b):
    if a.numel() == 0 or b.numel() == 0:
        return torch.zeros(a.shape[0], b.shape[0], device=a.device)
    tl = torch.max(a[:, None, :2], b[None, :, :2])
    br = torch.min(a[:, None, 2:], b[None, :, 2:])
    wh = (br - tl).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def _make(det, lab, name, min_iou=0.1):
    """lab: (m,5) cls,xyxy。返回该变体的 detections。"""
    d = det.clone()
    if det.shape[0] == 0 or lab.shape[0] == 0 or name == "baseline":
        return d
    best_iou = torch.zeros(det.shape[0], device=det.device)
    best_box = det[:, :4].clone()
    for ci in det[:, 5].unique():
        dm = det[:, 5] == ci
        gm = lab[:, 0] == ci
        if not dm.any() or not gm.any():
            continue
        iou = _iou(det[dm, :4], lab[gm, 1:])
        v, j = iou.max(dim=1)
        best_iou[dm] = v
        best_box[dm] = lab[gm, 1:][j]
    hit = best_iou >= min_iou
    if name == "oracle_score":
        d[:, 4] = best_iou
        return d
    if name == "oracle_center":
        w = (d[:, 2] - d[:, 0]); h = (d[:, 3] - d[:, 1])
        cx = (best_box[:, 0] + best_box[:, 2]) / 2
        cy = (best_box[:, 1] + best_box[:, 3]) / 2
        nb = torch.stack([cx - w/2, cy - h/2, cx + w/2, cy + h/2], 1)
        d[hit, :4] = nb[hit]
        return d
    if name == "oracle_size":
        cx = (d[:, 0] + d[:, 2]) / 2; cy = (d[:, 1] + d[:, 3]) / 2
        w = (best_box[:, 2] - best_box[:, 0]); h = (best_box[:, 3] - best_box[:, 1])
        nb = torch.stack([cx - w/2, cy - h/2, cx + w/2, cy + h/2], 1)
        d[hit, :4] = nb[hit]
        return d
    if name in ("oracle_box", "oracle_both"):
        d[hit, :4] = best_box[hit]
        if name == "oracle_both":
            d[hit, 4] = 1.0
        return d
    raise ValueError(name)


def main(argv=None):
    ap = argparse.ArgumentParser("定位紧致度的神谕")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="neu-det-3way")
    ap.add_argument("--split", default="val")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--min-iou", type=float, default=0.1,
                    help="低于此 IoU 的检测不做替换（它离任何真值都太远）")
    ap.add_argument("--json", default=None)
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    names = dataset_classes(args.data)
    model = YOLOSAM2.load(args.weights, map_location="cpu").to(args.device).eval()
    loader = build_dataloader(args.data, args.split, classes=names,
                              imgsz=args.imgsz, batch_size=args.batch_size,
                              augment=False, shuffle=False, workers=args.workers)
    M = {v: DetMetrics(names) for v in VARIANTS}
    with torch.no_grad():
        for imgs, targets, _ in loader:
            imgs = imgs.to(args.device)
            dets = non_max_suppression(model(imgs), conf_thres=args.conf,
                                       iou_thres=args.iou, max_det=300,
                                       multi_label=True)
            for i, det in enumerate(dets):
                lab = targets[targets[:, 0] == i][:, 1:].to(args.device)
                lab = xywhn_to_xyxy(lab, args.imgsz)
                for v in VARIANTS:
                    M[v].update(_make(det, lab, v, args.min_iou), lab)

    res = {v: M[v].compute() for v in VARIANTS}
    b = res["baseline"]
    print(f"{args.data}/{args.split}  {args.imgsz}px\n")
    print(f"{'变体':<16}{'mAP50':>10}{'Δ':>9}{'mAP50-95':>12}{'Δ':>9}")
    for v in VARIANTS:
        r = res[v]
        print(f"{v:<16}{r['mAP50']:>10.4f}{r['mAP50']-b['mAP50']:>+9.4f}"
              f"{r['mAP50-95']:>12.4f}{r['mAP50-95']-b['mAP50-95']:>+9.4f}")

    print(f"\n逐类 mAP50-95")
    print(f"{'类别':<18}{'baseline':>10}{'+center':>10}{'+size':>10}"
          f"{'+box':>10}{'框数':>7}")
    for c in names:
        row = f"{c:<18}"
        for v in ("baseline", "oracle_center", "oracle_size", "oracle_box"):
            row += f"{res[v]['per_class'][c]['AP50-95']:>10.4f}"
        print(row + f"{res['baseline']['per_class'][c]['n_gt']:>7}")

    gap = res["oracle_box"]["mAP50-95"] - b["mAP50-95"]
    print(f"\n定位紧致度的头顶空间 = {gap:+.4f}  (MDE = 0.028)")
    print("  -> 有空间，是一条未封闭的轴。" if gap > 0.05 else
          "  -> 空间不足，这条轴也关闭。")
    print(f"排序神谕作对照: mAP50-95 {res['oracle_score']['mAP50-95']-b['mAP50-95']:+.4f}")

    if args.json:
        json.dump({v: {k: res[v][k] for k in ("mAP50", "mAP50-95", "per_class")}
                   for v in VARIANTS}, open(args.json, "w"), indent=2)


if __name__ == "__main__":
    main()
