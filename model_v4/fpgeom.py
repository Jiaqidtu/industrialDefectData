"""错框相对真值框的几何分布 —— 肉眼看不出的规律，用聚合分布看。

    python -m model_v4.fpgeom --weights runs/fp_tiny_s0/best.pt \
        --data neu-det-3way --split val --imgsz 640

对每张图的每个同类检测，取该图**最近的真值框**作参照，算
    中心偏移  (dcx, dcy) / sqrt(gw*gh)
    尺度比    log( sqrt(pw*ph) / sqrt(gw*gh) )
再把 TP（AP 匹配上的）与 FP 分开统计。

两种形态，含义完全不同：
  FP 聚在偏移 ~0、尺度比 ~0 附近  -> 错框是真值区域的不同裁剪/缩放，
                                    即"该圈多大"的嵌套歧义
  FP 散布在整幅图                 -> 模型在整片纹理上到处触发，
                                    与某一个真值无关
"""
import argparse
from collections import defaultdict

import numpy as np
import torch

from model.dataset import build_dataloader, dataset_classes
from model.head import non_max_suppression
from model.val import xywhn_to_xyxy
from model.yolo_sam2 import YOLOSAM2
from model_v4.relprobe import _ap_labels, _iou_matrix


def main(argv=None):
    ap = argparse.ArgumentParser("错框的几何分布")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="neu-det-3way")
    ap.add_argument("--split", default="val")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    names = dataset_classes(args.data)
    model = YOLOSAM2.load(args.weights, map_location="cpu").to(args.device).eval()
    loader = build_dataloader(args.data, args.split, classes=names,
                              imgsz=args.imgsz, batch_size=args.batch_size,
                              augment=False, shuffle=False, workers=args.workers)
    rec = defaultdict(lambda: {"tp": [], "fp": []})
    with torch.no_grad():
        for imgs, targets, _ in loader:
            imgs = imgs.to(args.device)
            dets = non_max_suppression(model(imgs), conf_thres=args.conf,
                                       iou_thres=args.iou, max_det=300,
                                       multi_label=True)
            for i, det in enumerate(dets):
                lab = xywhn_to_xyxy(
                    targets[targets[:, 0] == i][:, 1:].to(args.device), args.imgsz)
                if det.shape[0] == 0 or lab.shape[0] == 0:
                    continue
                for ci in det[:, 5].unique():
                    dm = det[:, 5] == ci; gm = lab[:, 0] == ci
                    if not dm.any() or not gm.any():
                        continue
                    d = det[dm].cpu(); g = lab[gm, 1:].cpu()
                    y, _ = _ap_labels(d, g, thr=0.5)
                    pc = torch.stack([(d[:, 0]+d[:, 2])/2, (d[:, 1]+d[:, 3])/2], 1)
                    gc = torch.stack([(g[:, 0]+g[:, 2])/2, (g[:, 1]+g[:, 3])/2], 1)
                    gs = torch.sqrt((g[:, 2]-g[:, 0])*(g[:, 3]-g[:, 1])).clamp_min(1)
                    ps = torch.sqrt((d[:, 2]-d[:, 0])*(d[:, 3]-d[:, 1])).clamp_min(1)
                    dist = torch.cdist(pc[None], gc[None])[0]
                    j = dist.argmin(1)
                    off = (dist.gather(1, j[:, None]).squeeze(1) / gs[j])
                    sc = torch.log(ps / gs[j])
                    k = names[int(ci)]
                    for m, tag in ((y > 0.5, "tp"), (y <= 0.5, "fp")):
                        if m.any():
                            rec[k][tag].append(
                                torch.stack([off[m], sc[m]], 1).numpy())

    print(f"{args.data}/{args.split}   中心偏移以真值框边长为单位\n")
    print(f"{'类别':<18}{'':>4}{'n':>6}{'偏移中位':>10}{'偏移90%':>10}"
          f"{'|尺度比|中位':>13}{'偏移<0.5占比':>13}")
    for c in names:
        for tag in ("tp", "fp"):
            if not rec[c][tag]:
                continue
            A = np.concatenate(rec[c][tag], 0)
            near = (A[:, 0] < 0.5).mean()
            print(f"{c if tag=='tp' else '':<18}{tag.upper():>4}{len(A):>6}"
                  f"{np.median(A[:, 0]):>10.3f}{np.percentile(A[:, 0], 90):>10.3f}"
                  f"{np.median(np.abs(A[:, 1])):>13.3f}{near:>13.1%}")
    print("\n判读: FP 的『偏移<0.5 占比』高 -> 错框贴着真值，是嵌套裁剪歧义；")
    print("      该占比低、偏移 90% 分位大 -> 错框散布全图，是纹理场到处触发。")


if __name__ == "__main__":
    main()
