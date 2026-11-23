"""定位残差的结构：四条边独立预测（DFL）是不是设定错误？

    python -m model_v4.boxprobe --weights runs/fp_tiny_s0/best.pt \
        --data neu-det-3way --split val --imgsz 640

## 为什么问这个

locoracle 在两个数据集上一致地测出：定位紧致度的头顶空间约 +0.47 mAP50-95
（NEU +0.4873 / GC10 +0.4735），是排序空间（+0.14 / +0.12）的三到四倍。
而且**超可加**：只修中心 +0.08、只修尺度 +0.07，两者同时修 +0.49。
高 IoU 阈值要求位置与尺度**同时**正确。

当前的头是 DFL：对 (l, t, r, b) 四条边各预测一个**独立**的 1 维分布。
四个独立的边缘分布在结构上表示不了它们之间的相关性 —— 若真实残差是相关的，
这就是模型设定错误，不是容量不足（reg_max 24/32 已测过，无增益）。

## 度量

对每个能匹配上真值的检测（IoU >= thr），算四个残差，按真值框尺寸归一化：

    dl = (px1-gx1)/gw   dt = (py1-gy1)/gh   dr = (px2-gx2)/gw   db = (py2-gy2)/gh

再换到另一个基： dcx, dcy, dlogw, dlogh。

报告两个基下的相关矩阵、各分量的标准差、以及 (l,t,r,b) 残差协方差的特征
分解 —— 主轴若明显偏离坐标轴，说明独立假设被违反，而特征向量直接给出
"该换到哪个基"。

判读:
    |rho| 最大值 < 0.2  -> 独立假设站得住，这条轴的空间来自别处
    dl-dr 显著正相关    -> 平移误差（整体偏移）为主
    dl-dr 显著负相关    -> 尺度误差（框整体大小错）为主
    主轴解释比例悬殊    -> 存在一个低维的主要误差方向，可以直接建模
"""
import argparse
import json
from collections import defaultdict

import numpy as np
import torch

from model.dataset import build_dataloader, dataset_classes
from model.head import non_max_suppression
from model.val import xywhn_to_xyxy
from model.yolo_sam2 import YOLOSAM2

EDGE = ["dl", "dt", "dr", "db"]
CTR = ["dcx", "dcy", "dlogw", "dlogh"]


def _iou(a, b):
    tl = torch.max(a[:, None, :2], b[None, :, :2])
    br = torch.min(a[:, None, 2:], b[None, :, 2:])
    wh = (br - tl).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    aa = (a[:, 2]-a[:, 0])*(a[:, 3]-a[:, 1])
    ab = (b[:, 2]-b[:, 0])*(b[:, 3]-b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def _corr(M):
    M = M - M.mean(0, keepdims=True)
    s = M.std(0) + 1e-9
    return (M / s).T @ (M / s) / M.shape[0]


def _show(name, C, labels):
    print(f"\n  {name}")
    print("        " + "".join(f"{l:>9}" for l in labels))
    for i, l in enumerate(labels):
        print(f"  {l:<6}" + "".join(f"{C[i, j]:>9.3f}" for j in range(len(labels))))


def main(argv=None):
    ap = argparse.ArgumentParser("定位残差的结构")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="neu-det-3way")
    ap.add_argument("--split", default="val")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--conf", type=float, default=0.05,
                    help="只看有意义的检测；0.001 会掺进大量噪声框")
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--match", type=float, default=0.5,
                    help="残差只对匹配上的检测有意义")
    ap.add_argument("--json", default=None)
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    names = dataset_classes(args.data)
    model = YOLOSAM2.load(args.weights, map_location="cpu").to(args.device).eval()
    loader = build_dataloader(args.data, args.split, classes=names,
                              imgsz=args.imgsz, batch_size=args.batch_size,
                              augment=False, shuffle=False, workers=args.workers)
    res = defaultdict(list)
    with torch.no_grad():
        for imgs, targets, _ in loader:
            imgs = imgs.to(args.device)
            dets = non_max_suppression(model(imgs), conf_thres=args.conf,
                                       iou_thres=args.iou, max_det=300,
                                       multi_label=True)
            for i, det in enumerate(dets):
                lab = xywhn_to_xyxy(targets[targets[:, 0] == i][:, 1:].to(args.device),
                                    args.imgsz)
                if det.shape[0] == 0 or lab.shape[0] == 0:
                    continue
                for ci in det[:, 5].unique():
                    dm = det[:, 5] == ci; gm = lab[:, 0] == ci
                    if not dm.any() or not gm.any():
                        continue
                    p = det[dm, :4]; g = lab[gm, 1:]
                    v, j = _iou(p, g).max(1)
                    keep = v >= args.match
                    if not keep.any():
                        continue
                    p = p[keep]; q = g[j[keep]]
                    gw = (q[:, 2]-q[:, 0]).clamp_min(1e-6)
                    gh = (q[:, 3]-q[:, 1]).clamp_min(1e-6)
                    pw = (p[:, 2]-p[:, 0]).clamp_min(1e-6)
                    ph = (p[:, 3]-p[:, 1]).clamp_min(1e-6)
                    r = torch.stack([(p[:, 0]-q[:, 0])/gw, (p[:, 1]-q[:, 1])/gh,
                                     (p[:, 2]-q[:, 2])/gw, (p[:, 3]-q[:, 3])/gh], 1)
                    c = torch.stack([
                        ((p[:, 0]+p[:, 2])-(q[:, 0]+q[:, 2]))/2/gw,
                        ((p[:, 1]+p[:, 3])-(q[:, 1]+q[:, 3]))/2/gh,
                        torch.log(pw/gw), torch.log(ph/gh)], 1)
                    # 同时记下真值框尺寸：按尺寸分层看误差，能分辨
                    # "固定像素量化"与"固有乘性噪声"两种成因
                    sz = torch.sqrt(gw * gh).unsqueeze(1)
                    res[names[int(ci)]].append(
                        torch.cat([r, c, sz], 1).cpu().numpy())

    allm = np.concatenate([np.concatenate(v, 0) for v in res.values()], 0)
    print(f"{args.data}/{args.split}  匹配上的检测 {allm.shape[0]} 个 "
          f"(IoU>={args.match}, conf>={args.conf})")

    E, C, SZ = allm[:, :4], allm[:, 4:8], allm[:, 8]
    _show("边基 (l,t,r,b) 残差相关矩阵", _corr(E), EDGE)
    _show("中心基 (cx,cy,logw,logh) 残差相关矩阵", _corr(C), CTR)

    print("\n  各分量标准差（按真值框尺寸归一化）")
    print("  " + "".join(f"{l:>9}" for l in EDGE + CTR))
    print("  " + "".join(f"{s:>9.3f}" for s in allm[:, :8].std(0)))

    # ---- 决定性检验：误差是"固定像素"还是"固定比例"？----
    print("\n  按真值框尺寸分层（判定量化是否为瓶颈）")
    print(f"  {'尺寸区间(px)':<16}{'n':>6}{'std(dlogw)':>12}{'std(dcx)':>10}"
          f"{'|dw|中位(px)':>14}{'中位尺寸':>10}")
    qs = np.percentile(SZ, [0, 25, 50, 75, 100])
    for i in range(4):
        m = (SZ >= qs[i]) & (SZ <= qs[i+1])
        if m.sum() < 20:
            continue
        dw_px = np.abs(np.expm1(C[m, 2])) * SZ[m]      # 绝对宽度误差（像素）
        print(f"  {f'{qs[i]:.0f}-{qs[i+1]:.0f}':<16}{m.sum():>6}"
              f"{C[m, 2].std():>12.3f}{C[m, 0].std():>10.3f}"
              f"{np.median(dw_px):>14.1f}{np.median(SZ[m]):>10.0f}")
    lo = (SZ <= qs[1]); hi = (SZ >= qs[3])
    r_rel = C[lo, 2].std() / max(C[hi, 2].std(), 1e-9)
    print(f"\n  小框/大框 的 std(dlogw) 比 = {r_rel:.2f}")
    print("  -> 小框相对误差明显更大：固定像素量化是瓶颈，对数基离散化有依据。"
          if r_rel > 1.3 else
          "  -> 相对误差与尺寸无关：误差是固有乘性噪声，量化不是瓶颈。")

    w, V = np.linalg.eigh(np.cov(E.T))
    order = w.argsort()[::-1]; w, V = w[order], V[:, order]
    print("\n  边基残差协方差的特征分解")
    print(f"  {'主轴':<6}{'解释比例':>10}   载荷 (dl, dt, dr, db)")
    for i in range(4):
        v = V[:, i]
        print(f"  PC{i+1:<4}{w[i]/w.sum():>10.3f}   "
              + " ".join(f"{x:+.2f}" for x in v))

    off = np.abs(_corr(E) - np.eye(4)).max()
    print(f"\n  边基相关矩阵的最大非对角 |rho| = {off:.3f}")
    print("  -> 独立 DFL 设定错误，耦合/换基有依据。" if off > 0.2 else
          "  -> 独立假设站得住，空间来自别处。")

    print("\n逐类：最大非对角 |rho|（边基） / dl-dr 相关 / 样本数")
    print(f"{'类别':<18}{'max|rho|':>10}{'rho(dl,dr)':>12}{'n':>8}")
    per = {}
    for c in names:
        if c not in res:
            continue
        M = np.concatenate(res[c], 0)[:, :4]
        if M.shape[0] < 30:
            print(f"{c:<18}{'样本不足':>10}{'':>12}{M.shape[0]:>8}"); continue
        Cc = _corr(M)
        per[c] = {"max_off": float(np.abs(Cc-np.eye(4)).max()),
                  "rho_lr": float(Cc[0, 2]), "n": int(M.shape[0])}
        print(f"{c:<18}{per[c]['max_off']:>10.3f}{per[c]['rho_lr']:>12.3f}"
              f"{per[c]['n']:>8}")

    if args.json:
        json.dump({"corr_edge": _corr(E).tolist(), "corr_ctr": _corr(C).tolist(),
                   "std": allm.std(0).tolist(),
                   "eig": {"w": w.tolist(), "V": V.tolist()},
                   "per_class": per}, open(args.json, "w"), indent=2)


if __name__ == "__main__":
    main()
