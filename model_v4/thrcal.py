"""工作点的选择性高估：max-F1 阈值在评估集上挑 vs 在 val 上挑。

    python -m model_v4.thrcal --weights runs/fp_tiny_s0/best.pt --data neu-det-3way

model/metrics.py:116 报的 P/R 取自 IoU=0.5 曲线的 **max-F1 工作点**，而那个
点是在被评估的那个划分上挑的。对方论文报 F1（NEU 0.81 / GC10 0.78），所以
这一列会进对照表 —— 那就必须问：这个数字里有多少是"在测试集上挑阈值"挣来的？

本脚本报三个数：
    test 上挑        当前报法，乐观上界
    val 上挑, test 用  诚实报法
    两者之差          工作点选择带来的高估

AP 不受影响 —— AP 已经对所有阈值取平均，提高门槛对它是恒等或有害操作。
这里量的只是 F1 这一列。
"""
import argparse
import json

import numpy as np
import torch

from model.dataset import build_dataloader, dataset_classes
from model.head import non_max_suppression
from model.val import xywhn_to_xyxy
from model.yolo_sam2 import YOLOSAM2
from model_v4.relprobe import _iou_matrix


def collect(model, loader, names, imgsz, device, iou_nms):
    """返回 (分数, 是否TP, 类别) 三元组，以及每类真值数。"""
    S, T, C = [], [], []
    ngt = np.zeros(len(names), dtype=int)
    with torch.no_grad():
        for imgs, targets, _ in loader:
            imgs = imgs.to(device)
            dets = non_max_suppression(model(imgs), conf_thres=0.001,
                                       iou_thres=iou_nms, max_det=300,
                                       multi_label=True)
            for i, det in enumerate(dets):
                lab = xywhn_to_xyxy(
                    targets[targets[:, 0] == i][:, 1:].to(device), imgsz).cpu()
                det = det.cpu()
                for ci in range(len(names)):
                    g = lab[lab[:, 0] == ci][:, 1:]
                    ngt[ci] += g.shape[0]
                    d = det[det[:, 5] == ci]
                    if d.shape[0] == 0:
                        continue
                    tp = torch.zeros(d.shape[0])
                    if g.shape[0]:
                        iou = _iou_matrix(d[:, :4], g)
                        taken = torch.zeros(g.shape[0], dtype=torch.bool)
                        for k in d[:, 4].argsort(descending=True).tolist():
                            j = int(iou[k].argmax())
                            if iou[k, j] >= 0.5 and not taken[j]:
                                taken[j] = True; tp[k] = 1
                    S.append(d[:, 4].numpy()); T.append(tp.numpy())
                    C.append(np.full(d.shape[0], ci))
    return (np.concatenate(S), np.concatenate(T), np.concatenate(C), ngt)


def prf(S, T, ngt_total, thr):
    m = S >= thr
    tp = T[m].sum(); n = m.sum()
    p = tp / max(n, 1); r = tp / max(ngt_total, 1)
    return p, r, 2*p*r/max(p+r, 1e-9)


def main(argv=None):
    ap = argparse.ArgumentParser("工作点的选择性高估")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="neu-det-3way")
    ap.add_argument("--fit-split", default="val")
    ap.add_argument("--eval-split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--iou", type=float, default=0.45)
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
    Sv, Tv, Cv, gv = collect(model, mk(args.fit_split), names, args.imgsz,
                             args.device, args.iou)
    St, Tt, Ct, gt = collect(model, mk(args.eval_split), names, args.imgsz,
                             args.device, args.iou)

    grid = np.unique(np.concatenate([np.linspace(0.001, 0.99, 400)]))
    fv = [prf(Sv, Tv, gv.sum(), t)[2] for t in grid]
    ft = [prf(St, Tt, gt.sum(), t)[2] for t in grid]
    t_val = grid[int(np.argmax(fv))]
    t_test = grid[int(np.argmax(ft))]

    print(f"{args.data}  全局 F1（IoU=0.5）\n")
    print(f"{'挑阈值的划分':<22}{'阈值':>8}{'P':>9}{'R':>9}{'F1':>9}")
    for lab, t in ((f"{args.eval_split}（当前报法）", t_test),
                   (f"{args.fit_split} -> {args.eval_split}（诚实）", t_val)):
        p, r, f = prf(St, Tt, gt.sum(), t)
        print(f"{lab:<22}{t:>8.3f}{p:>9.3f}{r:>9.3f}{f:>9.3f}")
    p1 = prf(St, Tt, gt.sum(), t_test)[2]; p2 = prf(St, Tt, gt.sum(), t_val)[2]
    print(f"\n工作点选择带来的高估 = {p1-p2:+.4f}")
    print(f"（对方论文报 F1: NEU-DET 0.81 / GC10-DET 0.78，未说明阈值如何选）")
    print("\n注: AP 不受阈值影响 —— AP 已对所有阈值取平均，"
          "提高门槛对它是恒等或有害操作。")
    if args.json:
        json.dump({"t_eval": float(t_test), "t_fit": float(t_val),
                   "f1_eval_picked": float(p1), "f1_fit_picked": float(p2)},
                  open(args.json, "w"), indent=2)


if __name__ == "__main__":
    main()
