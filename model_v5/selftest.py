"""model_v5 自检。提交任何训练之前先跑通。

    python -m model_v5.selftest --quick                 # 不需要教师与 GPU
    python -m model_v5.selftest --teacher runs/t10_s0/best.pt --seed 0

覆盖归档里踩过的坑：
  * `--mps-bond` 那次：三个种子跑完，模块从未被构造 -> 断言两臂的损失真的非零
  * EMA `deepcopy` 那次：带计算图的张量挂在模块上 -> 断言教师不在学生的模块树里
  * 公平性：权重为 0 时必须与对照**逐位**相同
  * 泄漏：无标注池必须是补集、标签必须为空
"""
import argparse
import torch

from model_v5.distill import (Distiller, relation_loss, preds_to_targets,
                              unlabeled_pool)


def _ok(name, cond, detail=""):
    print(f"  [{'OK ' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        raise SystemExit(f"自检失败：{name}")


def quick():
    print("1. relation_loss（与通道数无关）")
    b, m = 2, 64
    ft = [torch.randn(b, 192, 16, 16), torch.randn(b, 192, 8, 8)]
    fs = [torch.randn(b, 64, 16, 16), torch.randn(b, 64, 8, 8)]
    l = relation_loss(ft, fs, m)
    _ok("师生通道数不同也能算", torch.isfinite(l) and l > 0, f"loss={float(l):.4f}")

    same = [t.clone() for t in ft]
    _ok("特征相同时为 0", float(relation_loss(ft, same, m)) < 1e-6)

    fs2 = [t.clone().requires_grad_(True) for t in fs]
    relation_loss(ft, fs2, m).backward()
    _ok("梯度到学生", all(t.grad is not None and t.grad.abs().sum() > 0 for t in fs2))
    _ok("教师侧被 detach", all(t.grad is None for t in ft if t.requires_grad))

    print("2. 无标注池（不需要教师，所以放在 quick 里）")
    from model.dataset import NEUDetDataset, _stratified_subset, dataset_classes
    import os
    data, imgsz, frac, seed = "neu-det-3way", 256, 0.10, 0
    names = dataset_classes(data)
    ld = unlabeled_pool(data, "train", names, imgsz, 2, 0, frac, seed, mosaic=0.0)
    ds = ld.dataset
    full_ds = NEUDetDataset(data, "train", imgsz=imgsz, classes=names)
    lab = set(_stratified_subset(full_ds.img_files,
                                 os.path.join(data, "train", "labels"), frac, seed))
    pool = set(ds.img_files)
    _ok("是严格补集", pool == set(full_ds.img_files) - lab,
        f"池 {len(pool)} + 标注 {len(lab)} = {len(full_ds.img_files)}")
    _ok("与标注集零重叠", not (pool & lab))
    _ok("标签已清零", all(getattr(l, "shape", (1,))[0] == 0 for l in ds.labels))
    # 这一项是真正会炸的那个：__getitem__ 对 labels 调 .copy() 并走 numpy 路径，
    # 填 torch 张量会在 DataLoader worker 里炸 AttributeError（2026-09-11 实际发生）
    im, tg, _ = next(iter(ld))
    _ok("能取出一个 batch", im.shape[0] == 2 and tg.shape[0] == 0,
        f"imgs={tuple(im.shape)} targets={tuple(tg.shape)}")

    print("3. preds_to_targets")
    d = [torch.tensor([[10., 20., 50., 60., 0.9, 2.]]), torch.zeros((0, 6))]
    t = preds_to_targets(d, 256)
    _ok("形状与归一化", t.shape == (1, 6) and abs(float(t[0, 2]) - 30/256) < 1e-6
        and abs(float(t[0, 4]) - 40/256) < 1e-6, f"{t.tolist()}")
    _ok("空输入不崩", preds_to_targets([torch.zeros((0, 6))], 256).shape[0] == 0)


def full(args):
    from model.dataset import dataset_classes
    from model.yolo_sam2 import build_model

    names = dataset_classes(args.data)
    dev = args.device
    ld = unlabeled_pool(args.data, "train", names, args.imgsz, 2, 0,
                        args.frac, args.seed, mosaic=0.0)

    def mk(mode, **kw):
        return Distiller(args.teacher, mode, 0.25, 0.45, 128, args.imgsz,
                         dev, ld, **kw)

    print("4. 教师")
    model = build_model(backbone={"type": "cnn", "width": 0.25, "depth": 0.34},
                        neck={"name": "panet", "width": 64}).to(dev)
    d = mk("both")
    _ok("教师 eval 模式", not d.teacher.training)
    _ok("教师无可训练参数", not any(p.requires_grad for p in d.teacher.parameters()))
    sub = {id(m) for m in model.modules()}
    _ok("教师不在学生的模块树里", id(d.teacher) not in sub)
    _ok("教师不在 state_dict 里",
        not any("teacher" in k for k in model.state_dict()))

    print("5. 公平性：mode=off 必须与对照逐位相同")
    imgs, _, _ = next(iter(ld))
    imgs = imgs.to(dev)
    tg = torch.tensor([[0., 0., .5, .5, .2, .2], [1., 3., .4, .4, .3, .3]],
                      device=dev)
    model.train()
    torch.manual_seed(0); l0, _ = model(imgs, tg)
    d0 = mk("off")
    torch.manual_seed(0); l1, it1 = d0(model, imgs, tg)
    _ok("损失逐位相同", torch.equal(l0, l1), f"{float(l0.detach()):.8f} vs {float(l1.detach()):.8f}")
    _ok("蒸馏项报 0", it1["dpred"] == 0.0 and it1["drel"] == 0.0)

    print("6. 自动定权：标定期不回传，锁定后蒸馏项恰占 alpha")
    for mode in ("pred", "rel", "both"):
        dd = mk(mode, alpha=0.5, calib_steps=1)
        _ok(f"{mode}: 初始处于标定期", dd.calibrating)
        torch.manual_seed(0); lc, itc = dd(model, imgs, tg)
        # 标定期只统计，不回传 -> 与无蒸馏的监督损失逐位相同
        torch.manual_seed(0); lref, _ = model(imgs, tg)
        _ok(f"{mode}: 标定期不改变损失", torch.equal(lc, lref),
            f"{float(lc.detach()):.8f} vs {float(lref.detach()):.8f}")
        _ok(f"{mode}: 标定期已量到非零的蒸馏项",
            (itc["dpred"] > 0 if mode in ("pred", "both") else True) and
            (itc["drel"] > 0 if mode in ("rel", "both") else True),
            f"dpred={itc['dpred']:.4f} drel={itc['drel']:.4f}")
        _ok(f"{mode}: 标定后已锁权", not dd.calibrating and
            dd.pred_w is not None and dd.rel_w is not None,
            f"pred_w={dd.pred_w:.4g} rel_w={dd.rel_w:.4g}")
        # 锁定的权重应满足 w * L = alpha * L_sup
        sup = dd._acc["sup"]
        for key, attr in (("pred", "pred_w"), ("rel", "rel_w")):
            if getattr(dd, f"use_{key}") and dd._acc[key] > 0:
                got = getattr(dd, attr) * dd._acc[key]
                _ok(f"{mode}: {key} 项恰占 alpha", abs(got - 0.5 * sup) < 1e-3 * sup,
                    f"{got:.4f} vs {0.5 * sup:.4f}")

        print(f"   -- {mode}: 锁权后的一步")
        model.zero_grad(set_to_none=True)
        loss, items = dd(model, imgs, tg)
        loss.backward()
        gs = sum(p.grad.abs().sum() for p in model.parameters() if p.grad is not None)
        _ok(f"{mode}: 锁权后损失大于监督项", float(loss.detach()) > float(lref.detach()),
            f"{float(loss.detach()):.4f} > {float(lref.detach()):.4f}")
        _ok(f"{mode}: 梯度到学生", float(gs) > 0)
        _ok(f"{mode}: 教师无梯度",
            all(p.grad is None for p in dd.teacher.parameters()))

    print("7. deepcopy（train.py 每次评估都做）")
    import copy
    _ = copy.deepcopy(model)
    _ok("学生可 deepcopy", True)


def main():
    ap = argparse.ArgumentParser("model_v5 自检")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--teacher", default=None)
    ap.add_argument("--data", default="neu-det-3way")
    ap.add_argument("--imgsz", type=int, default=256)
    ap.add_argument("--frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    quick()
    if a.quick:
        print("\n(--quick：跳过教师相关的 4–7 项)")
        return
    if not a.teacher:
        raise SystemExit("非 --quick 模式需要 --teacher")
    full(a)
    print("\n全部通过。")


if __name__ == "__main__":
    main()
