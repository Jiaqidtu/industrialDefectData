"""尺度误差里有多少是可约的？—— 用多个种子把误差拆成系统项与方差项。

    python -m model_v4.agreeprobe --data neu-det-3way --split val --imgsz 640 \
        --weights runs/fp_tiny_s0/best.pt runs/fp_tiny_s1/best.pt runs/fp_tiny_s2/best.pt

跨分辨率模式（成员 = 权重 x 分辨率，rho 按配对类型分开报）：

    python -m model_v4.agreeprobe --data neu-det-3way --split val \
        --weights runs/fp_tiny_s0/best.pt --imgsz-list 256 384 512 640

## 要回答的问题

locoracle 在两个数据集上一致测出：定位紧致度的头顶空间约 +0.47 mAP50-95，
是排序空间（+0.12~0.14）的三到四倍。boxprobe 进一步定位到**尺度**：
std(dlogw) = 0.162 (NEU) / 0.185 (GC10)，是位置误差的两倍；而且**框从 24px
到 384px 相对误差恒定**（小/大比 0.97 / 0.93），所以量化不是瓶颈。

于是只剩一个问题：这 17% 的尺度误差，是**模型没学好**（可约），还是
**"框该画多大"本身就有 ±17% 的模糊性**（不可约）？

## 方法

把每个种子的检测框都锚到**同一个真值框**上，得到每个模型的对数尺度误差
e_k = log(w_k / w_gt)。若误差在种子间的相关系数为 rho：

    sigma^2 = sigma^2_shared + sigma^2_indep,   sigma^2_shared = rho * sigma^2

  rho -> 1  两个种子犯**同样**的错 -> 系统性（数据/标注/架构），重训无益
  rho -> 0  误差互相独立           -> 纯方差，集成 n 个种子可降到 1/sqrt(n)

集成上界也一并算出来：把 n 个种子的框取几何平均，重新量 std。

这个分解不需要重新标注，也不需要训练，只需要已有的多个种子权重。
"""
import argparse
import json
from itertools import combinations

import numpy as np
import torch

from model.dataset import build_dataloader, dataset_classes
from model.head import non_max_suppression
from model.val import xywhn_to_xyxy
from model.yolo_sam2 import YOLOSAM2


def _iou(a, b):
    tl = torch.max(a[:, None, :2], b[None, :, :2])
    br = torch.min(a[:, None, 2:], b[None, :, 2:])
    wh = (br - tl).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    aa = (a[:, 2]-a[:, 0])*(a[:, 3]-a[:, 1])
    ab = (b[:, 2]-b[:, 0])*(b[:, 3]-b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def _best_for_gt(det, lab, thr):
    """每个真值框配一个最优检测（同类、IoU>=thr、取分数最高者）。

    锚到真值而不是模型互配：两个模型的检测互相匹配本身就带噪声，会把
    要测的量污染掉。共同的锚点让 e_1 与 e_2 严格可比。
    """
    out = {}
    if det.shape[0] == 0 or lab.shape[0] == 0:
        return out
    for gi in range(lab.shape[0]):
        ci = int(lab[gi, 0])
        m = det[:, 5] == ci
        if not m.any():
            continue
        d = det[m]
        iou = _iou(d[:, :4], lab[gi:gi+1, 1:]).squeeze(1)
        ok = iou >= thr
        if not ok.any():
            continue
        k = int(d[ok, 4].argmax())
        out[gi] = d[ok][k, :4]
    return out


def _collect(model, args, names, imgsz):
    """跑一遍某个 (权重, 分辨率) 成员。

    返回 (det, gt)，两者都以 ``(img, gi)`` 为键、以**本成员自己的 imgsz**
    为像素单位。误差取 log(w_k / w_gt) 之后无量纲，所以不同分辨率的成员
    仍然严格可比 —— 这正是跨分辨率配对能与跨种子配对放在一张表里的原因。
    """
    loader = build_dataloader(args.data, args.split, classes=names,
                              imgsz=imgsz, batch_size=args.batch_size,
                              augment=False, shuffle=False, workers=args.workers)
    det, gt = {}, {}
    gid = 0
    with torch.no_grad():
        for imgs, targets, _ in loader:
            imgs = imgs.to(args.device)
            out = non_max_suppression(model(imgs), conf_thres=args.conf,
                                      iou_thres=args.iou, max_det=300,
                                      multi_label=True)
            for i in range(imgs.shape[0]):
                lab = xywhn_to_xyxy(
                    targets[targets[:, 0] == i][:, 1:].to(args.device), imgsz)
                if lab.shape[0] == 0:
                    continue
                per = _best_for_gt(out[i], lab, args.match)
                for gi in range(lab.shape[0]):
                    key = (gid + i, gi)
                    g = lab[gi, 1:]
                    gt[key] = (names[int(lab[gi, 0])],
                               (g[2]-g[0]).item(), (g[3]-g[1]).item(),
                               ((g[0]+g[2])/2).item(), ((g[1]+g[3])/2).item())
                    if gi in per:
                        b = per[gi]
                        det[key] = ((b[2]-b[0]).item(), (b[3]-b[1]).item(),
                                    ((b[0]+b[2])/2).item(), ((b[1]+b[3])/2).item())
            gid += imgs.shape[0]
    return det, gt


def _rho(ea, eb):
    if ea.size < 25 or ea.std() < 1e-9 or eb.std() < 1e-9:
        return float("nan")
    return float(np.corrcoef(ea, eb)[0, 1])


def main(argv=None):
    ap = argparse.ArgumentParser("尺度误差的可约性分解")
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--data", default="neu-det-3way")
    ap.add_argument("--split", default="val")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--imgsz-list", nargs="+", type=int, default=None,
                    help="多个输入分辨率。成员 = 权重 x 分辨率 的叉乘，"
                         "rho 按配对类型分开报（同权重跨分辨率 / 同分辨率跨权重）。"
                         "不给则退化为原行为（只跨种子）。")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--match", type=float, default=0.5)
    ap.add_argument("--json", default=None)
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    scales = args.imgsz_list or [args.imgsz]
    names = dataset_classes(args.data)

    # 成员 = (权重下标, 分辨率)。一个权重一次载入，在它上面跑完所有分辨率，
    # 避免把同一个 checkpoint 反复搬上显卡。
    members, dets, gts = [], [], []
    for wi, w in enumerate(args.weights):
        model = YOLOSAM2.load(w, map_location="cpu").to(args.device).eval()
        for s in scales:
            d, g = _collect(model, args, names, s)
            members.append((wi, s))
            dets.append(d)
            gts.append(g)
            print(f"  成员 w{wi}@{s}px: 检出 {len(d)} / 真值 {len(g)}")
        del model
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    K = len(members)
    keys = sorted(set.intersection(*[set(d) for d in dets]))
    print(f"\n{args.data}/{args.split}  {K} 个成员"
          f"（{len(args.weights)} 权重 x {len(scales)} 分辨率）"
          f"全部检出的真值框 {len(keys)} 个 (IoU>={args.match}, conf>={args.conf})\n")
    if len(keys) < 30:
        raise SystemExit("样本太少，无法分解")

    # E[j] / Eh[j]: 第 j 个成员的对数尺度误差，各自以本成员的真值像素为分母
    E, Eh = {}, {}
    for j in range(K):
        gw = np.array([gts[j][k][1] for k in keys])
        gh = np.array([gts[j][k][2] for k in keys])
        E[j] = np.log(np.array([dets[j][k][0] for k in keys]) / gw)
        Eh[j] = np.log(np.array([dets[j][k][1] for k in keys]) / gh)

    sig = float(np.mean([E[j].std() for j in range(K)]))
    sigh = float(np.mean([Eh[j].std() for j in range(K)]))

    # 按配对类型分组：这是本次改动的要点。rho 的三种含义完全不同。
    cat = {"同权重·跨分辨率": [], "同分辨率·跨权重": [], "两者都不同": []}
    for a, b in combinations(range(K), 2):
        wa, sa = members[a]
        wb, sb = members[b]
        if wa == wb and sa != sb:
            cat["同权重·跨分辨率"].append((a, b))
        elif sa == sb and wa != wb:
            cat["同分辨率·跨权重"].append((a, b))
        else:
            cat["两者都不同"].append((a, b))

    print(f"{'成对相关（同一批真值框）':<20}{'对数':>6}{'rho(log w)':>12}"
          f"{'rho(log h)':>12}{'可约占比':>10}")
    rho_by_cat = {}
    for name, pairs in cat.items():
        if not pairs:
            continue
        rw = float(np.nanmean([_rho(E[a], E[b]) for a, b in pairs]))
        rh = float(np.nanmean([_rho(Eh[a], Eh[b]) for a, b in pairs]))
        rho_by_cat[name] = {"pairs": len(pairs), "rho_w": rw, "rho_h": rh}
        print(f"{name:<20}{len(pairs):>6}{rw:>12.3f}{rh:>12.3f}"
              f"{1-max(rw, 0):>10.1%}")

    print(f"\nsigma 总: log w {sig:.4f}   log h {sigh:.4f}")
    print(f"{'':<20}{'系统项':>10}{'方差项':>10}")
    for name, v in rho_by_cat.items():
        r = max(v["rho_w"], 0.0)
        print(f"{name:<20}{sig*np.sqrt(r):>10.4f}{sig*np.sqrt(1-r):>10.4f}")

    # 集成上界：分别只沿分辨率平均、只沿种子平均、以及全部平均。
    # 三者放一起才能分辨"多尺度融合"是否比"多种子集成"拿到更多。
    print(f"\n集成（对数尺度上取均值，即宽高的几何平均）")
    print(f"{'':<24}{'std(log w)':>12}{'std(log h)':>12}{'降幅(w)':>10}")
    groups = {"单成员（平均）": None}
    if len(scales) > 1:
        for wi in range(len(args.weights)):
            groups[f"只沿分辨率 w{wi}"] = [j for j in range(K)
                                            if members[j][0] == wi]
    if len(args.weights) > 1:
        for s in scales:
            groups[f"只沿种子 @{s}px"] = [j for j in range(K)
                                           if members[j][1] == s]
    groups["全部成员"] = list(range(K))
    ens_out = {}
    for name, sel in groups.items():
        if sel is None:
            ew, eh = sig, sigh
        else:
            if len(sel) < 2:
                continue
            ew = float(np.log(np.exp(np.mean([E[j] for j in sel], 0))).std())
            eh = float(np.log(np.exp(np.mean([Eh[j] for j in sel], 0))).std())
        ens_out[name] = {"std_w": ew, "std_h": eh}
        print(f"{name:<24}{ew:>12.4f}{eh:>12.4f}{1-ew/sig:>+10.1%}")

    print(f"\n逐类 log w（rho 取 同权重·跨分辨率 与 同分辨率·跨权重 两列）")
    print(f"{'类别':<18}{'n':>6}{'sigma':>10}{'rho跨分辨率':>13}{'rho跨种子':>11}")
    per = {}
    for c in names:
        idx = [i for i, k in enumerate(keys) if gts[0][k][0] == c]
        if len(idx) < 25:
            continue
        s = float(np.mean([E[j][idx].std() for j in range(K)]))
        row = {"n": len(idx), "sigma": s}
        for key_, name_ in (("rho_scale", "同权重·跨分辨率"),
                            ("rho_seed", "同分辨率·跨权重")):
            pairs = cat[name_]
            row[key_] = (float(np.nanmean([_rho(E[a][idx], E[b][idx])
                                           for a, b in pairs]))
                         if pairs else float("nan"))
        per[c] = row
        print(f"{c:<18}{len(idx):>6}{s:>10.4f}"
              f"{row['rho_scale']:>13.3f}{row['rho_seed']:>11.3f}")

    print(f"\n判读: rho -> 1 误差是系统性的（数据/标注/架构），重训与集成无益；")
    print(f"      rho -> 0 误差可由该轴上的集成降低。")
    rs = rho_by_cat.get("同权重·跨分辨率", {}).get("rho_w")
    rk = rho_by_cat.get("同分辨率·跨权重", {}).get("rho_w")
    if rs is not None and rk is not None:
        print(f"\n本次的判别（预注册判据 rho_scale < 0.5）：")
        print(f"  rho_scale = {rs:.3f}   rho_seed = {rk:.3f}")
        if rs < 0.5 <= rk:
            print("  -> 系统项里有**与 stride 绑定**的一块：换输入分辨率就解相关，"
                  "说明它不是标注模糊。定位·尺度轴上存在跨 level/跨尺度融合能拿到的空间。")
        elif rs >= 0.5 and rk >= 0.5:
            print("  -> 两条轴上都高度相关：偏差与输入分辨率无关，"
                  "指向**标注/内容绑定**。这是不用重标注就能拿到的不可约性证据。")
        else:
            print("  -> 与预期方向不符（跨种子比跨分辨率更解相关），先查成员是否载错。")
    elif rs is not None:
        print(f"\n  rho_scale = {rs:.3f}（只有一个权重，"
              f"跨种子那一列需要多给几个 --weights 才能同底对比）")

    if args.json:
        json.dump({"members": [{"weight": args.weights[w], "imgsz": s}
                               for w, s in members],
                   "n": len(keys), "sigma_w": sig, "sigma_h": sigh,
                   "rho_by_pair_type": rho_by_cat,
                   "ensemble": ens_out, "per_class": per},
                  open(args.json, "w"), indent=2)


if __name__ == "__main__":
    main()
