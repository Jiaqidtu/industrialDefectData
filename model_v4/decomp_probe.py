"""解耦判定：把归档第一节的"跨界特征台阶"证据，在阴影分量 S 上重测一遍。

    python -m model_v4.decomp_probe --weights runs/ph_ias_s0/best.pt \
        --data neu-det-3way --split val --imgsz 640

归档第一节判定 crazing 结案的核心证据是：**标注边界在图像里没有对应物**——
跨边界的特征台阶，crazing 只有紧致类的 0.54–0.59。那个测量做在原图 I 上，
而 I = A · S 是反射率与阴影的乘积。

如果几何缺陷的边界确实存在、只是被反射率纹理淹没了，那么同一个台阶度量在
S 上应当抬升；如果不抬升，"目标量不由图像决定"这个结论就更硬了。**两种
结果都是结果，而且都不受 mAP 那个 0.028 噪声底的限制。**

台阶度量：沿真值框边界取内外各一条宽 w 的环带，
    step = |mean(内环) − mean(外环)| / pooled_std(内环, 外环)
即一个 Cohen's d。它对通道的整体尺度与偏移免疫，因此 I、A、S 三个分量上
的数值可以直接比较。

判据（事前登记）：
    reported = step(crazing) / mean(step(patches), step(pitted_surface))
    S 上的 reported 比 I 上高出 0.15 以上，才算"阴影分量恢复了边界"。
    0.15 来自 I 上该比值的自举标准差的三倍（脚本会一并算出来核对）。
"""
import argparse
import json
import os
from collections import defaultdict

import torch

from model.dataset import build_dataloader, dataset_classes
from model.yolo_sam2 import YOLOSAM2

COMPACT = ("patches", "pitted_surface")
DIFFUSE = ("crazing", "rolled-in_scale")


def _ring_masks(h, w, box, band):
    """返回真值框边界内外各一条环带的布尔掩码。box = (x1,y1,x2,y2) 像素。"""
    x1, y1, x2, y2 = box
    ys = torch.arange(h).view(-1, 1)
    xs = torch.arange(w).view(1, -1)
    inside = (xs >= x1) & (xs < x2) & (ys >= y1) & (ys < y2)
    outer = ((xs >= x1 - band) & (xs < x2 + band) &
             (ys >= y1 - band) & (ys < y2 + band))
    inner = ((xs >= x1 + band) & (xs < x2 - band) &
             (ys >= y1 + band) & (ys < y2 - band))
    return inside & ~inner, outer & ~inside


def _step(chan, m_in, m_out):
    a, b = chan[m_in], chan[m_out]
    if a.numel() < 32 or b.numel() < 32:
        return None
    sd = torch.sqrt((a.var() + b.var()) / 2).clamp_min(1e-6)
    return float((a.mean() - b.mean()).abs() / sd)


def main(argv=None):
    ap = argparse.ArgumentParser("跨界台阶：I / A / S 三个分量上的对照")
    ap.add_argument("--weights", required=True, help="训练好的 photo 检查点")
    ap.add_argument("--data", default="neu-det-3way")
    ap.add_argument("--split", default="val")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--band", type=int, default=8, help="环带宽度（像素）")
    ap.add_argument("--boot", type=int, default=1000, help="自举重采样次数")
    ap.add_argument("--json", default=None)
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    model = YOLOSAM2.load(args.weights, map_location="cpu")
    dec = getattr(model.backbone, "decomp", None)
    if dec is None:
        raise SystemExit(
            f"{args.weights} 不是 photo 模型（backbone 里没有 decomp）。\n"
            f"这个诊断要的是解耦本身，不是检测器。")
    dec = dec.to(args.device).eval()

    names = dataset_classes(args.data)
    loader = build_dataloader(args.data, args.split, classes=names,
                              imgsz=args.imgsz, batch_size=args.batch_size,
                              augment=False, shuffle=False, workers=args.workers)

    steps = {c: defaultdict(list) for c in ("I", "A", "S")}
    with torch.no_grad():
        for imgs, targets, _ in loader:
            imgs = imgs.to(args.device)
            d = dec(imgs)
            chans = {"I": d["log_i"], "A": d["log_a"], "S": d["log_s"]}
            _, _, H, W = imgs.shape
            for t in targets:
                bi, cls, cx, cy, bw, bh = [float(v) for v in t]
                x1 = int((cx - bw / 2) * W); x2 = int((cx + bw / 2) * W)
                y1 = int((cy - bh / 2) * H); y2 = int((cy + bh / 2) * H)
                if x2 - x1 < 4 * args.band or y2 - y1 < 4 * args.band:
                    continue                      # 框太小，环带会自相重叠
                m_in, m_out = _ring_masks(H, W, (x1, y1, x2, y2), args.band)
                m_in = m_in.to(args.device); m_out = m_out.to(args.device)
                for k, c in chans.items():
                    v = _step(c[int(bi), 0], m_in, m_out)
                    if v is not None:
                        steps[k][names[int(cls)]].append(v)

    # ---------------------------------------------------------------- #
    def ratio(per_class):
        dif = [torch.tensor(per_class[c]).mean() for c in DIFFUSE if per_class[c]]
        com = [torch.tensor(per_class[c]).mean() for c in COMPACT if per_class[c]]
        if not dif or not com:
            return float("nan")
        return float(torch.stack(dif).mean() / torch.stack(com).mean())

    print(f"跨界台阶（Cohen's d，环带 {args.band}px）  "
          f"{args.data}/{args.split}  {args.imgsz}px\n")
    hdr = f"{'类别':<20}" + "".join(f"{k:>10}" for k in ("I", "A", "S")) + f"{'n':>7}"
    print(hdr)
    for c in names:
        row = f"{c:<20}"
        for k in ("I", "A", "S"):
            v = steps[k][c]
            row += f"{(sum(v)/len(v) if v else float('nan')):>10.3f}"
        print(row + f"{len(steps['I'][c]):>7}")

    print(f"\n{'弥散类 / 紧致类 台阶比':<20}", end="")
    r = {k: ratio(steps[k]) for k in ("I", "A", "S")}
    for k in ("I", "A", "S"):
        print(f"{r[k]:>10.3f}", end="")
    print()

    # 自举出 I 上该比值的标准差，作为判据尺度的核对
    import random
    boots = []
    for _ in range(args.boot):
        rs = {c: [random.choice(v) for v in [steps["I"][c]] for _ in v]
              if steps["I"][c] else [] for c in names}
        boots.append(ratio(rs))
    boots = torch.tensor([b for b in boots if b == b])
    sd = float(boots.std()) if boots.numel() > 1 else float("nan")
    print(f"\nI 上该比值的自举标准差 = {sd:.3f}，判据阈值 3sd = {3*sd:.3f}")
    delta = r["S"] - r["I"]
    print(f"S − I = {delta:+.3f}")
    if delta > max(0.15, 3 * sd):
        print("-> 阴影分量恢复了边界。归档第一节"
              "「目标量不由图像决定」需要改写为「被光照纠缠」。")
    else:
        print("-> 未达线。阴影分量没有恢复边界，"
              "归档第一节的结论不变，且多了一条独立证据。")

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)) or ".",
                    exist_ok=True)
        with open(args.json, "w") as fh:
            json.dump({"per_class": {k: {c: steps[k][c] for c in names}
                                     for k in steps},
                       "ratio": r, "boot_sd": sd, "delta": delta}, fh, indent=2)


if __name__ == "__main__":
    main()
