"""几何条件化的事后重打分：在 val 上拟合，在 test 上验。

    python -m model_v4.rescore --weights runs/fp_tiny_s0/best.pt \
        --data neu-det-3way --imgsz 640

## 依据

rankprobe 存下的特征矩阵显示，模型**自己的分数**在 crazing 上只有
AUC 0.8862，加上框的几何（面积/长宽比/中心/离边距离）到 0.9040，+0.0178。
其余类别 +0.004 ~ +0.017（scratches −0.013）。

这个信息模型本来就有 —— 框是它自己回归出来的 —— 但 anchor-free 解耦头的
分类分支**结构上看不到自己回归出的框**。fpgeom 进一步显示 crazing 的错框
61% 贴在真值半个框宽以内、主要差在尺度：几个嵌套裁剪里哪个尺度更可能被
标注，部分是可以从框本身判断的。

本脚本量的是这条信息值多少 AP，并给"几何条件化的头"定一个收益上界：
若事后重打分在 test 上只值 +0.005，那把它做进网络也不会值多少。

## 协议

**在 val 上拟合，在 test 上评**。逐类一个逻辑回归，特征全部是推理时已有的，
零额外计算。新分数 = 原分数 × P(match)，保留原分数的量级信息。

不用交叉验证报结果 —— 那是探针的做法。这里 val 与 test 是两个不相交的
划分，拟合与评估天然分离，和论文里的用法一致。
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
from model_v4.relprobe import _ap_labels

FEAT = ["score", "area", "aspect", "cx", "cy", "edge_dist"]


def _feats(det, imgsz):
    box, score = det[:, :4], det[:, 4]
    w = (box[:, 2]-box[:, 0]).clamp_min(1e-6)
    h = (box[:, 3]-box[:, 1]).clamp_min(1e-6)
    cx = (box[:, 0]+box[:, 2])/2/imgsz
    cy = (box[:, 1]+box[:, 3])/2/imgsz
    return torch.stack([score, (w*h)/(imgsz**2), w/h, cx, cy,
                        torch.min(torch.stack([cx, cy, 1-cx, 1-cy]), 0).values], 1)


def collect(model, loader, names, imgsz, conf, iou, device, want_label):
    """返回 per-class 的 (特征, 标签)，以及逐图的检测用于重算 mAP。"""
    X = {c: [] for c in names}; Y = {c: [] for c in names}
    cache = []
    with torch.no_grad():
        for imgs, targets, _ in loader:
            imgs = imgs.to(device)
            dets = non_max_suppression(model(imgs), conf_thres=conf,
                                       iou_thres=iou, max_det=300,
                                       multi_label=True)
            for i, det in enumerate(dets):
                lab = xywhn_to_xyxy(
                    targets[targets[:, 0] == i][:, 1:].to(device), imgsz)
                cache.append((det.cpu(), lab.cpu()))
                if not want_label:
                    continue
                for ci, c in enumerate(names):
                    m = det[:, 5] == ci
                    if not m.any():
                        continue
                    d = det[m].cpu()
                    g = lab[lab[:, 0] == ci][:, 1:].cpu()
                    y, _ = _ap_labels(d, g, thr=0.5)
                    X[c].append(_feats(d, imgsz).numpy()); Y[c].append(y.numpy())
    return X, Y, cache


def main(argv=None):
    ap = argparse.ArgumentParser("几何条件化的事后重打分")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="neu-det-3way")
    ap.add_argument("--fit-split", default="val")
    ap.add_argument("--eval-split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--json", default=None)
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    from sklearn.linear_model import LogisticRegression
    names = dataset_classes(args.data)
    model = YOLOSAM2.load(args.weights, map_location="cpu").to(args.device).eval()

    def mk(split):
        return build_dataloader(args.data, split, classes=names,
                                imgsz=args.imgsz, batch_size=args.batch_size,
                                augment=False, shuffle=False, workers=args.workers)

    X, Y, _ = collect(model, mk(args.fit_split), names, args.imgsz,
                      args.conf, args.iou, args.device, True)
    clf, mu, sd = {}, {}, {}
    for c in names:
        if not X[c]:
            continue
        M = np.nan_to_num(np.concatenate(X[c], 0), posinf=0, neginf=0)
        y = np.concatenate(Y[c], 0).astype(int)
        if y.sum() < 20 or (1-y).sum() < 20:
            continue
        mu[c], sd[c] = M.mean(0), M.std(0) + 1e-9
        clf[c] = LogisticRegression(max_iter=3000, C=0.3).fit((M-mu[c])/sd[c], y)
    print(f"在 {args.fit_split} 上拟合了 {len(clf)} 个类的重打分器: "
          f"{', '.join(sorted(clf))}")

    _, _, cache = collect(model, mk(args.eval_split), names, args.imgsz,
                          args.conf, args.iou, args.device, False)
    base, resc = DetMetrics(names), DetMetrics(names)
    for det, lab in cache:
        base.update(det, lab)
        d = det.clone()
        for ci, c in enumerate(names):
            if c not in clf:
                continue
            m = det[:, 5] == ci
            if not m.any():
                continue
            F = np.nan_to_num(_feats(det[m], args.imgsz).numpy(),
                              posinf=0, neginf=0)
            p = clf[c].predict_proba((F-mu[c])/sd[c])[:, 1]
            # 乘以原分数：保留原分数的量级，只让几何调整相对次序
            d[m, 4] = det[m, 4] * torch.tensor(p, dtype=det.dtype)
        resc.update(d, lab)

    rb, rr = base.compute(), resc.compute()
    print(f"\n{args.data}/{args.eval_split}  （重打分器拟合于 {args.fit_split}）\n")
    print(f"{'':<18}{'baseline':>12}{'rescored':>12}{'Δ':>10}")
    for k in ("mAP50", "mAP50-95"):
        print(f"{k:<18}{rb[k]:>12.4f}{rr[k]:>12.4f}{rr[k]-rb[k]:>+10.4f}")
    print(f"\n{'类别':<18}{'AP50 base':>12}{'AP50 resc':>12}{'Δ':>10}{'框数':>7}")
    for c in names:
        a, b = rb["per_class"][c]["AP50"], rr["per_class"][c]["AP50"]
        print(f"{c:<18}{a:>12.4f}{b:>12.4f}{b-a:>+10.4f}"
              f"{rb['per_class'][c]['n_gt']:>7}")
    print(f"\nMDE = 0.028。这同时是『几何条件化的头』的收益上界：")
    print(f"事后重打分只值 {rr['mAP50']-rb['mAP50']:+.4f}，端到端做进网络不会多很多。")
    if args.json:
        json.dump({"base": {k: rb[k] for k in ("mAP50", "mAP50-95")},
                   "rescored": {k: rr[k] for k in ("mAP50", "mAP50-95")},
                   "per_class": {c: {"base": rb["per_class"][c]["AP50"],
                                     "resc": rr["per_class"][c]["AP50"]}
                                 for c in names}},
                  open(args.json, "w"), indent=2)


if __name__ == "__main__":
    main()
