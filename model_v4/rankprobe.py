"""排序的可学习上限：任何函数能把 AUC 推过 0.904 吗？

    python -m model_v4.rankprobe --weights runs/fp_tiny_s0/best.pt \
        --data neu-det-3way --split val --imgsz 640 --npz runs/rank_neu.npz

## 补的是哪个洞

此前四个探针（归档 3.2、以及 UCF）都只用**逻辑回归**。若信号是非线性的，
线性模型看不见它，而"AUC 0.904 是图像可及的上限"这个结论就下早了。本探针
把四组特征全放在一起，同时用线性与非线性两种学习器：

    逐框几何      score / area / aspect / cx / cy / edge_dist
    候选间关系    分数排名、与他框 IoU、重叠数、面积比中位数、最近邻距离…
    跨界外观      neck 特征在 inside / ring / context 三区的池化（标量 + PCA 向量）
    连通层级      (min,max) 半环下多阈值连通分量的 iou / pure / cover / size

学习器:
    LogisticRegression      线性（此前四个探针用的）
    HistGradientBoosting    非线性、可交互，树模型对特征尺度不敏感

## 判据（事前登记）

crazing 上，**任一学习器 × 全特征** 较"逐框 + 线性"的 AUC 提升 > 0.03。
参照：relprobe v2 与 ucfprobe 在同权重同标签下，三组特征的 Δ 分别是
−0.007 / +0.002 / −0.007，逐框基线 0.904。

过线 -> 信号存在且非线性，值得建一个专门的质量头。
不过线 -> "图像可及的排序上限"这个结论在**非线性学习器下也成立**，此前四条
         证据升级为一条更强的：不是我们的模型不够好，是证据不在图像里。

特征矩阵会存进 --npz，后续分析不必重跑推理。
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
from model_v4.relprobe import (APPEARANCE, PERBOX, RELATIONAL, _ap_labels,
                               _features, _region_feats)
from model_v4.ucfprobe import QUANTS, _components, _ucf_feats

UCF = [f"ucf_{k}_{l}" for l in range(len(QUANTS))
       for k in ("iou", "pure", "cover", "size")]
GROUPS = {"逐框": PERBOX,
          "+关系": PERBOX + RELATIONAL,
          "+外观": PERBOX + APPEARANCE,
          "+连通": PERBOX + UCF,
          "全部": PERBOX + RELATIONAL + APPEARANCE + UCF}


def main(argv=None):
    ap = argparse.ArgumentParser("排序的可学习上限")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="neu-det-3way")
    ap.add_argument("--split", default="val")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--npz", default=None, help="把特征矩阵存下来，免得重跑推理")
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

    rows = defaultdict(lambda: {"f": defaultdict(list), "y": [], "img": [],
                                "vec": []})
    img_id = 0
    with torch.no_grad():
        for imgs, targets, _ in loader:
            imgs = imgs.to(args.device)
            preds = model(imgs)
            fm = neck_out["f"][0]
            stride = args.imgsz // fm.shape[-1]
            H, W = fm.shape[-2], fm.shape[-1]
            dets = non_max_suppression(preds, conf_thres=args.conf,
                                       iou_thres=args.iou, max_det=300)
            for b, det in enumerate(dets):
                det = det.detach().float().cpu()
                if det.shape[0] == 0:
                    continue
                comps = _components(fm[b].float().cpu().numpy())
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
                    y, _ = _ap_labels(d, gb, thr=0.5)
                    fe = {k: np.asarray(v) for k, v in _features(d, args.imgsz).items()}
                    reg = _region_feats(fm[b], d[:, :4].to(fm.device), stride)
                    eps = 1e-9
                    app = defaultdict(list)
                    for mi, mr, mc, si, sr in reg:
                        app["cos_in_ring"].append(float((mi@mr)/(mi.norm()*mr.norm()+eps)))
                        app["cos_in_ctx"].append(float((mi@mc)/(mi.norm()*mc.norm()+eps)))
                        app["l2_in_ring"].append(float((mi-mr).norm()/(mi.norm()+mr.norm()+eps)))
                        app["std_in"].append(float(si.mean()))
                        app["std_ring"].append(float(sr.mean()))
                        app["std_ratio"].append(float(si.mean()/(sr.mean()+eps)))
                        rows[cname]["vec"].append(
                            torch.cat([mi, mr, mc]).float().cpu().numpy())
                    fe.update({k: np.asarray(v) for k, v in app.items()})
                    fe.update(_ucf_feats(comps, d[:, :4].numpy(), stride, H, W))
                    for k, v in fe.items():
                        rows[cname]["f"][k].extend(np.asarray(v).tolist())
                    rows[cname]["y"].extend(y.tolist())
                    rows[cname]["img"].extend([img_id + b] * d.shape[0])
            img_id += imgs.shape[0]

    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    ALL = PERBOX + RELATIONAL + APPEARANCE + UCF

    def auc_of(X, y, g, keys, learner):
        M = np.nan_to_num(np.stack([X[k] for k in keys], 1), posinf=0, neginf=0)
        ug = np.unique(g); np.random.RandomState(0).shuffle(ug)
        oof = np.zeros(len(y))
        for f in np.array_split(ug, 5):
            te = np.isin(g, f); tr = ~te
            if y[tr].sum() < 5 or (1 - y[tr]).sum() < 5:
                continue
            if learner == "lr":
                mu, sd = M[tr].mean(0), M[tr].std(0) + 1e-9
                A = (M - mu) / sd
                m = LogisticRegression(max_iter=3000, C=0.3)
            else:
                A = M
                m = HistGradientBoostingClassifier(
                    max_iter=300, learning_rate=0.06, max_leaf_nodes=15,
                    min_samples_leaf=20, l2_regularization=1.0,
                    early_stopping=True, validation_fraction=0.2,
                    random_state=0)
            m.fit(A[tr], y[tr])
            oof[te] = m.predict_proba(A[te])[:, 1]
        return roc_auc_score(y, oof)

    print(f"AUC（正样本 = AP 匹配上的框），按图像分 5 折   "
          f"{args.data}/{args.split}\n")
    hdr = f"{'类别':<18}" + "".join(f"{g:>9}" for g in GROUPS) + \
          "".join(f"{g+'/树':>11}" for g in ("逐框", "全部")) + f"{'n':>7}{'正例':>7}"
    print(hdr)
    out = {}
    for c in names:
        y = np.array(rows[c]["y"]).astype(int)
        g = np.array(rows[c]["img"])
        if y.sum() < 20 or (1 - y).sum() < 20:
            print(f"{c:<18}{'正例不足，跳过':>12}   (n={len(y)}, 正例={int(y.sum())})")
            continue
        X = {k: np.array(rows[c]["f"][k]) for k in ALL}
        line = f"{c:<18}"
        rec = {}
        for gname, keys in GROUPS.items():
            a = auc_of(X, y, g, keys, "lr"); rec[gname] = a
            line += f"{a:>9.3f}"
        for gname in ("逐框", "全部"):
            a = auc_of(X, y, g, GROUPS[gname], "gb"); rec[gname + "/树"] = a
            line += f"{a:>11.3f}"
        print(line + f"{len(y):>7}{int(y.sum()):>7}")
        out[c] = rec

    print("\n判据（事前登记）: crazing 上任一学习器×全特征 较『逐框/线性』"
          "的 AUC 提升 > 0.03")
    if "crazing" in out:
        base = out["crazing"]["逐框"]
        best = max(out["crazing"].values())
        who = max(out["crazing"], key=out["crazing"].get)
        print(f"  逐框/线性 = {base:.3f}   最好 = {best:.3f}（{who}）   "
              f"Δ = {best-base:+.3f}")
        print("  -> 有信号，值得建质量头。" if best - base > 0.03 else
              "  -> 无信号。非线性学习器下同样推不动，"
              "『图像可及的排序上限』这个结论成立。")

    if args.npz:
        np.savez_compressed(
            args.npz,
            **{f"{c}__{k}": np.array(rows[c]["f"][k])
               for c in names for k in ALL if rows[c]["f"][k]},
            **{f"{c}__y": np.array(rows[c]["y"]) for c in names if rows[c]["y"]},
            **{f"{c}__img": np.array(rows[c]["img"]) for c in names if rows[c]["img"]})
        print(f"\n特征矩阵已存: {args.npz}")
    if args.json:
        json.dump(out, open(args.json, "w"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
