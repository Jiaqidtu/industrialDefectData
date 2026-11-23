"""UCF 的事前否决探针：嵌套连通层级里，有没有能预测 AP 标签的信号？

    python -m model_v4.ucfprobe --weights runs/fp_tiny_s0/best.pt \
        --data neu-det-3way --split val --imgsz 640

不训练任何东西，不建任何网络。归档里 CTHL 与 BEP 都是这样被事前否决的。

## 假设

弥散缺陷在图像里有的是**一族嵌套的合理区域**，标注者从中挑了一层。现有
算子（卷积 / 注意力 / 亲和度扩散）全是 sum-product 半环，表示不出"连通"，
更表示不出这一族。把 (min,max) 半环下的最小最大路径连通层级取出来，看它
能不能预测"哪个候选框是标注者认领的那个"。

## 度量的对象

对相邻特征格 (i,j) 取边代价 c_ij = 1 - cos(h_i, h_j)。对一组阈值（每张图
自己的分位数）各取一次"只保留 c <= theta 的边"后的连通分量。探针不需要
梯度，所以这里用**精确连通分量**而不是迭代扩散 —— 更准且更快。

每个候选框在每个层级上得到三个量：
    ucf_iou_L    框与其主导分量外接框的 IoU  <- 核心：这个框是不是"恰好等于
                                                某个尺度上的一个连通分量"
    ucf_pure_L   框内属于主导分量的格子占比
    ucf_cover_L  主导分量落在框内的比例
外加 ucf_size_L（主导分量大小，占全图格数）。

## 判据（事前登记）

crazing 上，加入 UCF 组后较"逐框"的 AUC 提升 > 0.03 才建 UCF 网络。
参照系：relprobe v2 在同一权重、同一标签下测得
    逐框 0.883-0.904，+关系 −0.007，+外观标量 +0.002，+外观向量 −0.007。
若 UCF 也推不动，这是关于"图像可及排序上限"的第四条独立证据。

## 与归档的重叠（如实记录）

CTHL / 分量树假设格 曾被事前否决，理由是"候选生成不是瓶颈（神谕召回
0.922）"—— 那是把分量树当**候选生成器**。这里是当**排序用的表示**，判据
也不同（AUC 而非召回）。数学同源，问的问题不同。
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np
import torch

from model.dataset import build_dataloader, dataset_classes
from model.head import non_max_suppression
from model.yolo_sam2 import YOLOSAM2

PERBOX = ["score", "area", "aspect", "cx", "cy", "edge_dist"]
QUANTS = (0.3, 0.5, 0.7, 0.85, 0.95)


def _iou_matrix(a, b):
    if a.numel() == 0 or b.numel() == 0:
        return torch.zeros(a.shape[0], b.shape[0])
    tl = torch.max(a[:, None, :2], b[None, :, :2])
    br = torch.min(a[:, None, 2:], b[None, :, 2:])
    wh = (br - tl).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def _ap_labels(det, gb, thr=0.5):
    """AP 的匹配规则：按分数贪心，每个真值只被认领一次。"""
    n = det.shape[0]
    y = torch.zeros(n)
    if gb.numel() == 0:
        return y
    iou = _iou_matrix(det[:, :4], gb)
    taken = torch.zeros(gb.shape[0], dtype=torch.bool)
    for i in det[:, 4].argsort(descending=True).tolist():
        j = int(iou[i].argmax())
        if iou[i, j] >= thr and not taken[j]:
            taken[j] = True
            y[i] = 1.0
    return y


def _components(feat: np.ndarray):
    """特征图 (C,H,W) -> 每个阈值层级的 (标号图, 分量大小表)。

    边代价用 1 - cos 相似度；阈值取该图边代价的分位数，因此层级是尺度无关的。
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    C, H, W = feat.shape
    f = feat.reshape(C, -1)
    f = f / (np.linalg.norm(f, axis=0, keepdims=True) + 1e-9)
    idx = np.arange(H * W).reshape(H, W)
    # 水平与垂直两组边
    eh_a, eh_b = idx[:, :-1].ravel(), idx[:, 1:].ravel()
    ev_a, ev_b = idx[:-1, :].ravel(), idx[1:, :].ravel()
    a = np.concatenate([eh_a, ev_a]); b = np.concatenate([eh_b, ev_b])
    cost = 1.0 - (f[:, a] * f[:, b]).sum(0)
    out = []
    for q in QUANTS:
        thr = np.quantile(cost, q)
        m = cost <= thr
        g = coo_matrix((np.ones(m.sum()), (a[m], b[m])), shape=(H * W, H * W))
        ncomp, lab = connected_components(g, directed=False)
        sizes = np.bincount(lab, minlength=ncomp)
        out.append((lab.reshape(H, W), sizes))
    return out


def _ucf_feats(comps, boxes_px, stride, H, W):
    """每个框在每个层级上的四个量。"""
    n = boxes_px.shape[0]
    F = {f"ucf_{k}_{l}": np.zeros(n)
         for l in range(len(comps)) for k in ("iou", "pure", "cover", "size")}
    total = H * W
    for bi, (x1, y1, x2, y2) in enumerate(boxes_px.tolist()):
        cx1 = max(0, min(W - 1, int(x1 // stride)))
        cx2 = max(cx1 + 1, min(W, int(-(-x2 // stride))))
        cy1 = max(0, min(H - 1, int(y1 // stride)))
        cy2 = max(cy1 + 1, min(H, int(-(-y2 // stride))))
        barea = (cx2 - cx1) * (cy2 - cy1)
        for l, (lab, sizes) in enumerate(comps):
            patch = lab[cy1:cy2, cx1:cx2]
            if patch.size == 0:
                continue
            vals, cnts = np.unique(patch, return_counts=True)
            dom = vals[cnts.argmax()]; ncell = cnts.max()
            F[f"ucf_pure_{l}"][bi] = ncell / barea
            F[f"ucf_cover_{l}"][bi] = ncell / max(sizes[dom], 1)
            F[f"ucf_size_{l}"][bi] = sizes[dom] / total
            ys, xs = np.where(lab == dom)
            if ys.size:
                # 主导分量的外接框（特征坐标）与该候选框的 IoU
                ax1, ax2 = xs.min(), xs.max() + 1
                ay1, ay2 = ys.min(), ys.max() + 1
                ix1, ix2 = max(ax1, cx1), min(ax2, cx2)
                iy1, iy2 = max(ay1, cy1), min(ay2, cy2)
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                uni = (ax2-ax1)*(ay2-ay1) + barea - inter
                F[f"ucf_iou_{l}"][bi] = inter / max(uni, 1)
    return F


def _perbox(det, imgsz):
    box, score = det[:, :4], det[:, 4]
    w = (box[:, 2] - box[:, 0]).clamp_min(1e-6)
    h = (box[:, 3] - box[:, 1]).clamp_min(1e-6)
    cx = (box[:, 0] + box[:, 2]) / 2 / imgsz
    cy = (box[:, 1] + box[:, 3]) / 2 / imgsz
    return {"score": score, "area": (w*h)/(imgsz**2), "aspect": w/h,
            "cx": cx, "cy": cy,
            "edge_dist": torch.min(torch.stack([cx, cy, 1-cx, 1-cy]), 0).values}


def main(argv=None):
    ap = argparse.ArgumentParser("UCF 连通层级的事前否决探针")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="neu-det-3way")
    ap.add_argument("--split", default="val")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--json", default=None)
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    names = dataset_classes(args.data)
    model = YOLOSAM2.load(args.weights, map_location="cpu").to(args.device).eval()
    loader = build_dataloader(args.data, args.split, classes=names,
                              imgsz=args.imgsz, batch_size=args.batch_size,
                              augment=False, shuffle=False, workers=args.workers)
    neck_out = {}
    model.neck.register_forward_hook(lambda m, i, o: neck_out.__setitem__("f", o))

    UCF = [f"ucf_{k}_{l}" for l in range(len(QUANTS))
           for k in ("iou", "pure", "cover", "size")]
    rows = defaultdict(lambda: {"f": defaultdict(list), "y": [], "img": []})
    img_id = 0
    with torch.no_grad():
        for imgs, targets, _ in loader:
            imgs = imgs.to(args.device)
            preds = model(imgs)
            fm = neck_out["f"][0]
            stride = args.imgsz // fm.shape[-1]
            dets = non_max_suppression(preds, conf_thres=args.conf,
                                       iou_thres=args.iou, max_det=300)
            for b, det in enumerate(dets):
                det = det.detach().float().cpu()
                if det.shape[0] == 0:
                    continue
                comps = _components(fm[b].float().cpu().numpy())
                H, W = fm.shape[-2], fm.shape[-1]
                t = targets[targets[:, 0] == b]
                for ci, cname in enumerate(names):
                    d = det[det[:, 5] == ci]
                    if d.shape[0] == 0:
                        continue
                    g = t[t[:, 1] == ci]
                    gb = (torch.stack([(g[:,2]-g[:,4]/2)*args.imgsz,
                                       (g[:,3]-g[:,5]/2)*args.imgsz,
                                       (g[:,2]+g[:,4]/2)*args.imgsz,
                                       (g[:,3]+g[:,5]/2)*args.imgsz], 1)
                          if g.numel() else torch.zeros(0, 4))
                    y = _ap_labels(d, gb)
                    fe = {k: v.numpy() for k, v in _perbox(d, args.imgsz).items()}
                    fe.update(_ucf_feats(comps, d[:, :4].numpy(), stride, H, W))
                    for k, v in fe.items():
                        rows[cname]["f"][k].extend(np.asarray(v).tolist())
                    rows[cname]["y"].extend(y.tolist())
                    rows[cname]["img"].extend([img_id + b] * d.shape[0])
            img_id += imgs.shape[0]

    # ---------------- 类内 Spearman ---------------- #
    from scipy.stats import spearmanr
    print(f"类内 Spearman rho(特征, AP 匹配标签)   {args.data}/{args.split}\n")
    print(f"{'特征':<16}" + "".join(f"{c[:9]:>10}" for c in names))
    rho = {}
    for k in PERBOX + UCF:
        line = f"{k:<16}"
        for c in names:
            x = np.array(rows[c]["f"][k]); y = np.array(rows[c]["y"])
            r = (spearmanr(x, y).statistic
                 if x.size > 8 and x.std() > 0 and y.std() > 0 else float("nan"))
            rho.setdefault(k, {})[c] = None if r != r else float(r)
            line += f"{r:>10.3f}" if r == r else f"{'—':>10}"
        print(line + ("  ·UCF" if k in UCF else ""))

    # ---------------- AUC ---------------- #
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    print("\n\nAUC（正样本 = AP 匹配上的框），按图像划分，5 折\n")
    print(f"{'类别':<18}{'逐框':>10}{'+UCF':>10}{'Δ':>10}{'n':>8}{'正例':>7}")
    auc = {}
    for c in names:
        y = np.array(rows[c]["y"]).astype(int)
        g = np.array(rows[c]["img"])
        if y.sum() < 20 or (1 - y).sum() < 20:
            print(f"{c:<18}{'样本不足':>10}"); continue
        X = {k: np.array(rows[c]["f"][k]) for k in PERBOX + UCF}
        def run(keys):
            M = np.nan_to_num(np.stack([X[k] for k in keys], 1),
                              posinf=0, neginf=0)
            ug = np.unique(g); np.random.RandomState(0).shuffle(ug)
            oof = np.zeros(len(y))
            for f in np.array_split(ug, 5):
                te = np.isin(g, f); tr = ~te
                if y[tr].sum() < 5 or (1 - y[tr]).sum() < 5:
                    continue
                mu, sd = M[tr].mean(0), M[tr].std(0) + 1e-9
                A = (M - mu) / sd
                lr = LogisticRegression(max_iter=3000, C=0.3)
                lr.fit(A[tr], y[tr]); oof[te] = lr.predict_proba(A[te])[:, 1]
            return roc_auc_score(y, oof)
        a1, a2 = run(PERBOX), run(PERBOX + UCF)
        auc[c] = {"perbox": a1, "with_ucf": a2, "delta": a2 - a1}
        print(f"{c:<18}{a1:>10.3f}{a2:>10.3f}{a2-a1:>+10.3f}{len(y):>8}{int(y.sum()):>7}")

    print("\n判据（事前登记）: crazing 上 +UCF 较 逐框 的 AUC 提升 > 0.03")
    print("参照: relprobe v2 同权重同标签 —— +关系 −0.007, +外观标量 +0.002, "
          "+外观向量 −0.007")
    if "crazing" in auc:
        d = auc["crazing"]["delta"]
        print(f"  crazing +UCF AUC Δ = {d:+.3f}")
        print("  -> 有信号，值得建 UCF 网络。" if d > 0.03 else
              "  -> 无信号。不建；这是关于图像可及排序上限的第四条独立证据。")
    if args.json:
        json.dump({"rho": rho, "auc": auc}, open(args.json, "w"), indent=2)


if __name__ == "__main__":
    main()
