"""事前否决探针：候选之间的关系里，有没有能预测 IoU 的信号？

    python -m model_v4.relprobe --weights runs/fp_tiny_s0/best.pt \
        --data neu-det-3way --split val --imgsz 640

不训练任何东西。归档里 CTHL 与 BEP 都是这样被事前否决的——先测信号在不在，
再决定要不要建模块。

**为什么问这个问题.** 神谕重排把分数换成真值 IoU，crazing 从 0.298 到 0.895；
候选召回 0.922，改框只到 0.422。也就是说对的框已经在输出里，模型只是不知道
哪个对。归档第一节封掉的是一个很具体的命题：**框内与跨边界的证据无法预测
这个框的 IoU**（DFL 熵 ρ=0.045，四个环特征 |ρ|<0.1）。

它没有封掉另一条：**一个候选好不好，能否由它与同图其他候选的关系判断。**
现在的检测头逐 anchor 独立打分，结构上表达不了这种关系。建那个头之前，先
在这里量一下信号在不在。

**标签（2026-09-09 修正）.** 第一版把"与任一真值 IoU>=0.5"当正样本，那是错的：
AP 对每个真值只承认一个检测框（按分数贪心匹配），其余重叠框即使 IoU 0.9 也
计入 FP。而 crazing 的病症正是"3 个真值吐 20 个框"，那些重复框被第一版标成
了正样本。于是第一版测的是"这附近有没有缺陷"（crazing AUC 已达 0.848），而
不是"这堆重叠框里哪个是标注者圈的那个"——后者才是 AP 真正排序的任务，也是
关系特征唯一可能有用的地方。本版用 AP 的匹配规则。

**度量.** 与归档同一套：类内 Spearman ρ(特征, 真值 IoU)。参照系是现成的——
同一批框内特征在 crazing 上 ρ≈0.045，在 patches 上 0.576。另加一个按图像
划分的逻辑回归 AUC，比较"只用逐框特征"与"加上关系特征"。

**判据（事前登记）.** 关系特征在 crazing 上的最大类内 |ρ| 若不超过 0.15，
或加入关系特征后 AUC 提升不足 0.03，则判定为无信号，不建集合级重打分头。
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

# 逐框特征：与归档已经测过的那一批同源，作为参照基线
PERBOX = ["score", "area", "aspect", "cx", "cy", "edge_dist"]
# 关系特征：只能由"同图同类的其他候选"算出，逐框头结构上表达不了
RELATIONAL = ["score_rank", "score_frac", "n_same", "max_iou_other",
              "mean_iou_other", "n_overlap", "area_ratio_med", "nn_dist"]
# 外观特征：从 neck 对候选框的 inside / ring / context 三区池化后导出。
# 归档测过的是跨界"台阶统计量"与冻结 DINOv2 特征，都不是以 IoU 为目标学出来
# 的 g(F_in, F_ring, F_out)。标量放进 ρ 表与归档可比，完整向量进 AUC 对比。
APPEARANCE = ["cos_in_ring", "cos_in_ctx", "l2_in_ring",
              "std_in", "std_ring", "std_ratio"]


def _iou_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a (n,4), b (m,4) -> (n,m) IoU，xyxy。"""
    if a.numel() == 0 or b.numel() == 0:
        return torch.zeros(a.shape[0], b.shape[0])
    tl = torch.max(a[:, None, :2], b[None, :, :2])
    br = torch.min(a[:, None, 2:], b[None, :, 2:])
    wh = (br - tl).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def _features(det: torch.Tensor, imgsz: int):
    """det (n,6) 同一张图同一个类别的检测框 -> dict(名字 -> (n,) 张量)。"""
    n = det.shape[0]
    box, score = det[:, :4], det[:, 4]
    w = (box[:, 2] - box[:, 0]).clamp_min(1e-6)
    h = (box[:, 3] - box[:, 1]).clamp_min(1e-6)
    cx = (box[:, 0] + box[:, 2]) / 2 / imgsz
    cy = (box[:, 1] + box[:, 3]) / 2 / imgsz
    f = {
        "score": score,
        "area": (w * h) / (imgsz ** 2),
        "aspect": w / h,
        "cx": cx, "cy": cy,
        "edge_dist": torch.min(torch.stack(
            [cx, cy, 1 - cx, 1 - cy]), dim=0).values,
    }
    # ---- 关系特征 ----
    order = score.argsort(descending=True)
    rank = torch.empty(n)
    rank[order] = torch.arange(n, dtype=torch.float32)
    f["score_rank"] = rank
    f["score_frac"] = score / score.max().clamp_min(1e-9)
    f["n_same"] = torch.full((n,), float(n))
    iou = _iou_matrix(box, box)
    iou.fill_diagonal_(0.0)
    f["max_iou_other"] = iou.max(dim=1).values if n > 1 else torch.zeros(n)
    f["mean_iou_other"] = (iou.sum(dim=1) / max(n - 1, 1)) if n > 1 else torch.zeros(n)
    f["n_overlap"] = (iou > 0.1).sum(dim=1).float()
    med = f["area"].median().clamp_min(1e-9)
    f["area_ratio_med"] = f["area"] / med
    c = torch.stack([cx, cy], dim=1)
    d = torch.cdist(c[None], c[None])[0]
    d.fill_diagonal_(float("inf"))
    f["nn_dist"] = d.min(dim=1).values if n > 1 else torch.full((n,), 1.0)
    return f


def _ap_labels(det: torch.Tensor, gb: torch.Tensor, thr: float = 0.5):
    """AP 的匹配规则：按分数从高到低，每个真值只被认领一次。

    返回 (y, iou_best)。y=1 仅当这个框是某个真值的**首个** IoU>=thr 的匹配；
    重叠在同一真值上的其余框，无论 IoU 多高都是 FP —— 这正是 crazing
    "3 个真值吐 20 个框"时亏掉 AP 的地方。
    """
    n = det.shape[0]
    y = torch.zeros(n)
    if gb.numel() == 0:
        return y, torch.zeros(n)
    iou = _iou_matrix(det[:, :4], gb)                 # (n, m)
    best = iou.max(dim=1).values
    taken = torch.zeros(gb.shape[0], dtype=torch.bool)
    for i in det[:, 4].argsort(descending=True).tolist():
        j = int(iou[i].argmax())
        if iou[i, j] >= thr and not taken[j]:
            taken[j] = True
            y[i] = 1.0
    return y, best


def _region_feats(fmap: torch.Tensor, boxes: torch.Tensor, stride: int,
                  ctx_scale: float = 2.0):
    """对每个框在 neck 特征图上取 inside / ring / context 三区的通道均值与方差。

    ring = context \ inside。三个区域都是矩形，所以用积分图式的减法算，
    不需要构造掩码 —— 一张图几十个框，逐框构掩码会是瓶颈。
    """
    C, H, W = fmap.shape
    ones = torch.ones(1, H, W, device=fmap.device, dtype=fmap.dtype)
    cs = torch.cat([fmap, fmap.pow(2), ones], 0).cumsum(1).cumsum(2)
    cs = torch.nn.functional.pad(cs, (1, 0, 1, 0))

    def rect(b):
        x1, y1, x2, y2 = b
        x1 = int(max(0, min(W, x1 // stride)));  x2 = int(max(0, min(W, -(-x2 // stride))))
        y1 = int(max(0, min(H, y1 // stride)));  y2 = int(max(0, min(H, -(-y2 // stride))))
        if x2 <= x1: x2 = min(W, x1 + 1)
        if y2 <= y1: y2 = min(H, y1 + 1)
        return cs[:, y2, x2] - cs[:, y1, x2] - cs[:, y2, x1] + cs[:, y1, x1]

    out = []
    for b in boxes.tolist():
        x1, y1, x2, y2 = b
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        hw, hh = (x2 - x1) / 2 * ctx_scale, (y2 - y1) / 2 * ctx_scale
        s_in = rect((x1, y1, x2, y2))
        s_ct = rect((cx - hw, cy - hh, cx + hw, cy + hh))
        s_rg = s_ct - s_in
        def stats(s):
            n = s[-1].clamp_min(1.0)
            mu = s[:C] / n
            var = (s[C:2 * C] / n - mu.pow(2)).clamp_min(0)
            return mu, var.sqrt()
        mi, si = stats(s_in); mr, sr = stats(s_rg); mc, sc = stats(s_ct)
        out.append((mi, mr, mc, si, sr))
    return out


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 8 or np.all(x == x[0]) or np.all(y == y[0]):
        return float("nan")
    from scipy.stats import spearmanr
    r = spearmanr(x, y).statistic
    return float(r) if r == r else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser("候选间关系信号的事前否决探针")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="neu-det-3way")
    ap.add_argument("--split", default="val")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--conf", type=float, default=0.001, help="与评估同值")
    ap.add_argument("--iou", type=float, default=0.45, help="NMS 阈值，与评估同值")
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--json", default=None)
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    names = dataset_classes(args.data)
    model = YOLOSAM2.load(args.weights, map_location="cpu").to(args.device).eval()
    loader = build_dataloader(args.data, args.split, classes=names,
                              imgsz=args.imgsz, batch_size=args.batch_size,
                              augment=False, shuffle=False, workers=args.workers)

    # rows[类别] = list of (特征 dict, 真值 IoU, 图像 id)
    rows = defaultdict(lambda: {"f": defaultdict(list), "y": [], "img": [],
                                "vec": []})
    # neck 的输出就是检测头看到的特征。挂钩子而不是重跑一遍主干。
    neck_out = {}
    model.neck.register_forward_hook(
        lambda m, i, o: neck_out.__setitem__("f", o))
    img_id = 0
    with torch.no_grad():
        for imgs, targets, _ in loader:
            imgs = imgs.to(args.device)
            preds = model(imgs)
            fmaps = neck_out["f"][0]          # 最细层级 (B,C,H,W)，stride 8
            fstride = args.imgsz // fmaps.shape[-1]
            dets = non_max_suppression(preds, conf_thres=args.conf,
                                       iou_thres=args.iou, max_det=args.max_det)
            for b, det in enumerate(dets):
                det = det.detach().float().cpu()
                t = targets[targets[:, 0] == b]
                for ci, cname in enumerate(names):
                    d = det[det[:, 5] == ci]
                    if d.shape[0] == 0:
                        continue
                    g = t[t[:, 1] == ci]
                    if g.numel():
                        gb = torch.stack([
                            (g[:, 2] - g[:, 4] / 2) * args.imgsz,
                            (g[:, 3] - g[:, 5] / 2) * args.imgsz,
                            (g[:, 2] + g[:, 4] / 2) * args.imgsz,
                            (g[:, 3] + g[:, 5] / 2) * args.imgsz], dim=1)
                    else:
                        gb = torch.zeros(0, 4)
                    y, _ = _ap_labels(d, gb, thr=0.5)
                    fe = _features(d, args.imgsz)
                    # ---- 外观：inside / ring / context ----
                    reg = _region_feats(fmaps[b], d[:, :4].to(fmaps.device),
                                        fstride)
                    eps = 1e-9
                    ap_f = defaultdict(list)
                    for mi, mr, mc, si, sr in reg:
                        cir = float((mi @ mr) / (mi.norm() * mr.norm() + eps))
                        cic = float((mi @ mc) / (mi.norm() * mc.norm() + eps))
                        ap_f["cos_in_ring"].append(cir)
                        ap_f["cos_in_ctx"].append(cic)
                        ap_f["l2_in_ring"].append(
                            float((mi - mr).norm() / (mi.norm() + mr.norm() + eps)))
                        ap_f["std_in"].append(float(si.mean()))
                        ap_f["std_ring"].append(float(sr.mean()))
                        ap_f["std_ratio"].append(
                            float(si.mean() / (sr.mean() + eps)))
                        rows[cname]["vec"].append(
                            torch.cat([mi, mr, mc]).float().cpu().numpy())
                    fe.update({k: torch.tensor(v) for k, v in ap_f.items()})
                    for k, v in fe.items():
                        rows[cname]["f"][k].extend(v.tolist())
                    rows[cname]["y"].extend(y.tolist())
                    rows[cname]["img"].extend([img_id + b] * d.shape[0])
            img_id += imgs.shape[0]

    # ---------------- 类内 Spearman，与归档同一套度量 ---------------- #
    print(f"类内 Spearman ρ(特征, AP 匹配标签)   {args.data}/{args.split} "
          f"{args.imgsz}px\n")
    print("参照系（归档已测）: DFL 熵在 crazing 上 ρ=0.045；"
          "四个环特征 |ρ|<0.1；同类特征在 patches 上 0.576\n")
    allf = PERBOX + RELATIONAL + APPEARANCE
    print(f"{'特征':<16}" + "".join(f"{c[:9]:>10}" for c in names))
    rho = {}
    for k in allf:
        line = f"{k:<16}"
        mark = "  ·关系" if k in RELATIONAL else ("  ·外观" if k in APPEARANCE else "")
        for c in names:
            r = _spearman(np.array(rows[c]["f"][k]), np.array(rows[c]["y"]))
            rho.setdefault(k, {})[c] = r
            line += f"{r:>10.3f}" if r == r else f"{'—':>10}"
        print(line + mark)

    print(f"\n{'候选数':<16}" + "".join(f"{len(rows[c]['y']):>10}" for c in names))

    # ---------------- 逻辑回归 AUC：逐框 vs 逐框+关系 ---------------- #
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    print("\n\nAUC（正样本 = AP 匹配上的框），按图像划分，5 折\n")
    print(f"{'类别':<18}{'逐框':>9}{'+关系':>9}{'+外观标量':>11}{'+外观向量':>11}{'最好Δ':>9}{'n':>7}{'正例':>7}")
    aucs = {}
    for c in names:
        y = (np.array(rows[c]["y"]) >= 0.5).astype(int)
        g = np.array(rows[c]["img"])
        if y.sum() < 20 or (1 - y).sum() < 20:
            print(f"{c:<18}{'样本不足':>10}"); continue
        X = {k: np.array(rows[c]["f"][k]) for k in allf}
        V = np.stack(rows[c]["vec"], 0) if rows[c]["vec"] else None

        def auc_for(keys, use_vec=False, npc=16):
            M = np.stack([X[k] for k in keys], axis=1)
            M = np.nan_to_num(M, posinf=0, neginf=0)
            ug = np.unique(g); rs = np.random.RandomState(0); rs.shuffle(ug)
            oof = np.zeros(len(y))
            for f in np.array_split(ug, 5):
                te = np.isin(g, f); tr = ~te
                if y[tr].sum() < 5 or (1 - y[tr]).sum() < 5:
                    continue
                A = M
                if use_vec and V is not None:
                    # PCA 只在训练折上拟合：288 维通道均值直接喂进去会在几百个
                    # 样本上过拟合，而在全量上拟合 PCA 会把测试折的信息漏进来
                    from sklearn.decomposition import PCA
                    pc = PCA(n_components=min(npc, int(tr.sum()) - 1,
                                              V.shape[1]))
                    pc.fit(V[tr])
                    A = np.concatenate([M, pc.transform(V)], axis=1)
                mu, sd = A[tr].mean(0), A[tr].std(0) + 1e-9
                A = (A - mu) / sd
                lr = LogisticRegression(max_iter=3000, C=0.3)
                lr.fit(A[tr], y[tr])
                oof[te] = lr.predict_proba(A[te])[:, 1]
            return roc_auc_score(y, oof)

        a1 = auc_for(PERBOX)
        a2 = auc_for(PERBOX + RELATIONAL)
        a3 = auc_for(PERBOX + APPEARANCE)
        a4 = auc_for(PERBOX, use_vec=True)
        best = max(a2, a3, a4) - a1
        aucs[c] = {"perbox": a1, "with_rel": a2, "with_app": a3,
                   "with_vec": a4, "delta": best}
        print(f"{c:<18}{a1:>9.3f}{a2:>9.3f}{a3:>11.3f}{a4:>11.3f}"
              f"{best:>+9.3f}{len(y):>7}{int(y.sum()):>7}")

    # ---------------- 事前登记的判据 ---------------- #
    print("\n判据（事前登记）: 在 AP 匹配标签下，crazing 上"
          "「+关系」「+外观标量」「+外观向量」任一组较「逐框」AUC 提升 > 0.03")
    cz = "crazing"
    if cz in aucs:
        a = aucs[cz]
        for tag, k in (("关系", "with_rel"), ("外观标量", "with_app"),
                       ("外观向量", "with_vec")):
            print(f"  crazing +{tag:<8} AUC Δ = {a[k] - a['perbox']:+.3f}")
        if a["delta"] > 0.03:
            win = max(("with_rel", "with_app", "with_vec"), key=lambda k: a[k])
            print(f"  -> 有信号（{win}）。值得建质量头，用这一组特征。")
        else:
            print("  -> 无信号。三条路一起封掉：候选间关系、跨界外观标量、"
                  "以及学出来的 inside/ring/context 表示。")

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)) or ".",
                    exist_ok=True)
        with open(args.json, "w") as fh:
            json.dump({"rho": rho, "auc": aucs}, fh, indent=2)


if __name__ == "__main__":
    main()
