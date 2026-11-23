"""两臂蒸馏：A 蒸预测、B 蒸度量结构。

    python -m model.train --backbone cnn --cnn-width 0.25 --neck-width 64 \
        --data neu-det-3way --train-split train --val-split val \
        --imgsz 256 --epochs 150 --train-frac 0.10 --seed 0 \
        --distill rel --distill-teacher runs/t10_s0/best.pt --name b10_s0

## 为什么是两臂，以及为什么 A 臂的结果是事前预言的

归档 §3.3：排序能力卡在 AUC 0.904，任何特征、任何学习器都推不动 —— 教师的
**分数**不含学生拿不到的信息。归档 §4.4：尺度误差跨种子 rho 0.79、跨分辨率
0.71，是标注绑定的 —— 教师的**框**带着同一个系统性误差。

两条合起来给出一个**事前登记的预言**：`--distill pred`（标准检测蒸馏）≈ 0。
这条预言只有本项目能做，因为只有本项目做了那套诊断。它同时是 B 臂的对照：
没有 A 臂，B 臂的任何数字都无法归因。

真正携带 +0.0518（SA-1B 对 COCO，126 张）的不是预测，预测的形式两者完全一样；
是**表示的几何结构** —— 哪些区域"是同一种表面"。所以 B 臂蒸的是成对相似度
结构，不是输出，也不是特征本身（教师 neck 宽 192、学生 64，维度对不上，而
Gram 矩阵是 M×M 的，与通道数无关）。

## 无标注池

低标注区（`--distill-pool complement`，默认）：学生的 126 张来自
`_stratified_subset(frac=0.10, frac_seed=seed)`，本模块取它的
**补集**（1134 张），并把标签**清零**，保证不可能泄漏。教师 `t10_s{seed}` 正是
在同一个 seed 的 126 张上训的，所以它也从未见过这 1134 张的标签 —— 种子必须
配对，`--distill-teacher` 与 `--seed` 不匹配就是泄漏。

满数据（`--distill-pool train`）：frac = 1.0 时补集为空，池子指向整个训练集，
蒸馏退化成**经典 KD**。此时 A 臂在已有真标注的图上是重复信息，事前预言 ≈ 0；
B 臂与标注多少无关。两者之差检验"教师哪一部分可转移取决于标注预算"。

## 公平性

`--distill off` 或两个权重都为 0 时，训练与对照**逐位相同**（selftest 有断言）。
教师 `eval()` + `requires_grad_(False)`，不进优化器；蒸馏损失只回传到学生。
教师对象挂在 Distiller 上，**不是**学生的子模块 —— 否则 train.py 每次评估的
`deepcopy(model)` 会连教师一起拷，且 `model.save` 会把教师写进 best.pt。
"""
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from model.dataset import NEUDetDataset, _stratified_subset, build_dataloader
from model.head import non_max_suppression
from model.yolo_sam2 import YOLOSAM2


def unlabeled_pool(root: str, split: str, classes, imgsz: int, batch_size: int,
                   workers: int, frac: float, frac_seed: int,
                   pool: str = "complement", **aug):
    """教师产出监督的那批图，标签一律清零。

    `pool="complement"`（低标注区）：frac 子集的**补集**。与训练集用同一个
    `_stratified_subset`，所以补集严格是"学生没有标注的那些图"，教师也从未
    见过它们的标签——"零额外标注"由此成立。

    `pool="train"`（满数据）：整个训练集。`frac = 1.0` 时补集为空，蒸馏退化成
    **经典 KD**：师生看同一批有标注的图，学生同时学真标注与教师的输出/结构。
    这时 A 臂（伪标注）在已有真标注的图上基本是重复信息，事前预言 ≈ 0；
    B 臂（表示结构）与标注多少无关，仍可能为正。两者之差正是"教师身上哪一
    部分可转移取决于标注预算"这条主张的检验。

    清零标签在两种模式下都做：蒸馏路径的任何一步都不该读它们，真标注只从
    train_loader 进来。
    """
    lbl_dir = os.path.join(root, split, "labels")
    ds = NEUDetDataset(root, split, imgsz=imgsz, augment=True, classes=classes,
                       **aug)
    if pool == "complement":
        labeled = set(_stratified_subset(ds.img_files, lbl_dir, frac, frac_seed))
        keep = [i for i, f in enumerate(ds.img_files) if f not in labeled]
        if not keep:
            raise ValueError(
                "无标注池为空：frac = 1.0 时补集不存在。满数据请用 "
                "--distill-pool train（经典 KD）。")
    elif pool == "train":
        keep = list(range(len(ds.img_files)))
    else:
        raise ValueError(f"未知的 pool：{pool}")
    ds.img_files = [ds.img_files[i] for i in keep]
    ds.lbl_files = [ds.lbl_files[i] for i in keep]
    if ds.labels is not None:
        # 清零而不是保留：确保任何误用都退化成"无框"，而不是静默泄漏。
        # 必须是 np.ndarray —— `NEUDetDataset.__getitem__` 对它调 `.copy()`
        # 后走 numpy 路径（增广、裁剪都在 numpy 上做），torch 张量会在
        # DataLoader worker 里炸成 AttributeError
        ds.labels = [np.zeros((0, 5), dtype=np.float32) for _ in keep]
    return torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=True, num_workers=workers,
        pin_memory=torch.cuda.is_available(), drop_last=True,
        collate_fn=NEUDetDataset.collate_fn, persistent_workers=workers > 0)


def relation_loss(feats_t: List[torch.Tensor], feats_s: List[torch.Tensor],
                  points: int, generator: Optional[torch.Generator] = None
                  ) -> torch.Tensor:
    """成对余弦相似度结构的差。

    每层随机取 M 个空间位置（师生**同一批位置** —— 同一张输入、同一个 stride，
    网格逐格对应），各自在通道维 L2 归一化后求 M×M 的 Gram。Gram 与通道数无关，
    所以教师 192 通道、学生 64 通道可以直接比，不需要投影层 —— 投影层会引入
    可训练参数，而本项目的规律是低标注下加参数有害。
    """
    assert len(feats_t) == len(feats_s), "师生层数不一致"
    total = feats_t[0].new_zeros(())
    for ft, fs in zip(feats_t, feats_s):
        assert ft.shape[-2:] == fs.shape[-2:], f"网格不一致 {ft.shape} {fs.shape}"
        b, _, h, w = ft.shape
        m = min(points, h * w)
        idx = torch.randperm(h * w, device=ft.device, generator=generator)[:m]
        t = ft.flatten(2)[:, :, idx]                      # (B, Ct, M)
        s = fs.flatten(2)[:, :, idx]                      # (B, Cs, M)
        t = F.normalize(t, dim=1)
        s = F.normalize(s, dim=1)
        gt = torch.bmm(t.transpose(1, 2), t)              # (B, M, M)
        gs = torch.bmm(s.transpose(1, 2), s)
        total = total + F.smooth_l1_loss(gs, gt.detach())
    return total / len(feats_t)


def preds_to_targets(dets: List[torch.Tensor], imgsz: int) -> torch.Tensor:
    """NMS 输出 (n,6) xyxy+conf+cls -> criterion 要的 (N,6) [img, cls, cx,cy,w,h] 归一化。"""
    rows = []
    for i, d in enumerate(dets):
        if d.numel() == 0:
            continue
        x1, y1, x2, y2 = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
        rows.append(torch.stack([
            torch.full_like(x1, float(i)), d[:, 5],
            (x1 + x2) / 2 / imgsz, (y1 + y2) / 2 / imgsz,
            (x2 - x1) / imgsz, (y2 - y1) / imgsz], dim=1))
    if not rows:
        return torch.zeros((0, 6), device=dets[0].device if dets else "cpu")
    return torch.cat(rows, 0)


class Distiller:
    """替掉训练循环里的 `model(imgs, targets)` 那一行。

    教师**不是** nn.Module 树的一部分（见模块文档）。

    ## 自动等权

    两项的天然量级差三个数量级（实测：`dpred` ≈ 106、`drel` ≈ 0.11，而有监督项
    box+cls+dfl ≈ 12.9）。用同一个 `w=1.0` 会让 A 臂的伪标注占掉 89% 的梯度、
    B 臂只占 0.8% —— 那样 A 的零结果可以被归因为"基线被调崩了"、B 的零结果可以
    被归因为"这一项根本没参与训练"，**两个数字都失去归因能力**。

    所以权重不由手调，而由一条事前登记的规则定：前 `calib_steps` 步只统计、
    不回传蒸馏项，然后锁死

        w = alpha * mean(L_sup) / mean(L_distill)

    使蒸馏项恒占有监督项的 `alpha`（默认 0.5）。两臂**按构造等权**，且这条规则
    不消耗任何验证集信息 —— 避开归档 §5.2 那个"val 上挑、test 上翻转"的坑。
    """

    KEYS = ("dpred", "drel")

    def __init__(self, teacher_ckpt: str, mode: str, conf: float, iou: float,
                 points: int, imgsz: int, device: str, loader,
                 alpha: float = 0.5, calib_steps: int = 20,
                 pred_w: Optional[float] = None, rel_w: Optional[float] = None,
                 out_dir: Optional[str] = None):
        self.mode = mode
        self.use_pred = mode in ("pred", "both")
        self.use_rel = mode in ("rel", "both")
        self.conf, self.iou, self.points, self.imgsz = conf, iou, points, imgsz
        self.device = device
        self.loader = loader
        self.alpha, self.calib_steps, self.out_dir = alpha, calib_steps, out_dir
        # None = 自动定权；显式给了数就直接用（消融时才该给）
        self.pred_w = (pred_w if self.use_pred else 0.0)
        self.rel_w = (rel_w if self.use_rel else 0.0)
        self._n = 0
        self._acc = {"sup": 0.0, "pred": 0.0, "rel": 0.0}
        self._it = None
        self.teacher = YOLOSAM2.load(teacher_ckpt, map_location="cpu").to(device)
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)

    # ---------------------------------------------------------------- #
    @property
    def calibrating(self) -> bool:
        """还在统计量级、蒸馏项尚未回传的阶段。"""
        auto = (self.use_pred and self.pred_w is None) or \
               (self.use_rel and self.rel_w is None)
        return auto and self._n < self.calib_steps

    def _lock_weights(self):
        n = max(self._n, 1)
        sup = self._acc["sup"] / n
        msg = [f"[distill] 定权完成（alpha={self.alpha}, {self._n} 步）  "
               f"L_sup={sup:.3f}"]
        for key, attr in (("pred", "pred_w"), ("rel", "rel_w")):
            if getattr(self, f"use_{key}") and getattr(self, attr) is None:
                raw = self._acc[key] / n
                if raw <= 1e-12:
                    setattr(self, attr, 0.0)
                    msg.append(f"  {key}: 原始量级为 0 -> w=0（这一臂不会起作用，"
                               f"多半是教师在无标注图上没产出框，检查 --distill-conf）")
                else:
                    w = self.alpha * sup / raw
                    setattr(self, attr, w)
                    msg.append(f"  {key}: L={raw:.4f} -> w={w:.4g}")
        for k in ("pred_w", "rel_w"):
            if getattr(self, k) is None:
                setattr(self, k, 0.0)
        print("\n".join(msg), flush=True)
        if self.out_dir:
            import json
            with open(os.path.join(self.out_dir, "distill_weights.json"), "w") as fh:
                json.dump({"alpha": self.alpha, "calib_steps": self._n,
                           "L_sup": sup,
                           "L_pred": self._acc["pred"] / n,
                           "L_rel": self._acc["rel"] / n,
                           "pred_w": self.pred_w, "rel_w": self.rel_w}, fh, indent=2)

    def _next(self) -> torch.Tensor:
        if self._it is None:
            self._it = iter(self.loader)
        try:
            imgs, _, _ = next(self._it)
        except StopIteration:
            self._it = iter(self.loader)
            imgs, _, _ = next(self._it)
        return imgs.to(self.device, non_blocking=True)

    @staticmethod
    def _student(model, x):
        """学生的一次前向，同时交出 neck 特征 —— 避免为了拿特征再跑一遍。"""
        return model.neck(model.backbone(x))

    def __call__(self, model, imgs: torch.Tensor, targets: torch.Tensor
                 ) -> Tuple[torch.Tensor, Dict]:
        feats = self._student(model, imgs)
        raw = model.head(feats)
        loss, items = model.criterion(raw, targets, model.head)
        items = dict(items)
        items.update({k: 0.0 for k in self.KEYS})
        if not (self.use_pred or self.use_rel):
            return loss, items                      # 与对照逐位相同
        if self.pred_w == 0.0 and self.rel_w == 0.0:
            return loss, items                      # 两臂都被显式关掉

        calib = self.calibrating
        u = self._next()
        with torch.no_grad():
            ft = self.teacher.neck(self.teacher.backbone(u))
            tgt = None
            if self.use_pred:
                preds, _ = self.teacher.head(ft)
                dets = non_max_suppression(preds, conf_thres=self.conf,
                                           iou_thres=self.iou, max_det=300,
                                           multi_label=False)
                tgt = preds_to_targets(dets, self.imgsz).to(self.device)
        fs = self._student(model, u)

        lp = lr_ = None
        if self.use_pred and tgt is not None and tgt.shape[0]:
            lp, _ = model.criterion(model.head(fs), tgt, model.head)
            items["dpred"] = float(lp.detach())
        if self.use_rel:
            lr_ = relation_loss(ft, fs, self.points)
            items["drel"] = float(lr_.detach())

        if calib:
            # 只统计量级，**不回传** —— 这几步的训练与对照完全一致
            self._acc["sup"] += float(loss.detach())
            self._acc["pred"] += items["dpred"]
            self._acc["rel"] += items["drel"]
            self._n += 1
            if not self.calibrating:
                self._lock_weights()
            return loss, items

        if lp is not None and self.pred_w:
            loss = loss + self.pred_w * lp
        if lr_ is not None and self.rel_w:
            loss = loss + self.rel_w * lr_
        return loss, items


def build(args, classes, device) -> Optional["Distiller"]:
    """从命令行参数造 Distiller；`--distill off` 返回 None。"""
    if getattr(args, "distill", "off") == "off":
        return None
    if not args.distill_teacher:
        raise ValueError("--distill 需要 --distill-teacher")
    tag = f"_s{args.seed}"
    if tag not in args.distill_teacher:
        print(f"[distill] 警告：教师 {args.distill_teacher} 的名字里没有 {tag}。"
              f"教师必须与 --seed 配对，否则它见过无标注池的标签（泄漏）。")
    loader = unlabeled_pool(
        args.data, args.train_split, classes, args.imgsz, args.batch_size,
        args.workers, args.train_frac, args.seed,
        pool=getattr(args, "distill_pool", "complement"),
        mosaic=0.0, scale=args.scale, translate=args.translate,
        hflip=args.hflip, vflip=args.vflip, rot90=args.rot90,
        brightness=args.brightness, affine_scale=args.affine_scale,
        affine_translate=args.affine_translate,
        min_box_visibility=args.min_box_visibility)
    out_dir = os.path.join(args.project, args.name)
    print(f"[distill] mode={args.distill}  池={getattr(args, 'distill_pool', 'complement')} "
          f"{len(loader.dataset)} 张  "
          f"教师 {args.distill_teacher}  alpha={args.distill_alpha} "
          f"（前 {args.distill_calib} 步只统计量级、不回传）")
    return Distiller(args.distill_teacher, args.distill, args.distill_conf,
                     args.iou, args.distill_points, args.imgsz, device, loader,
                     alpha=args.distill_alpha, calib_steps=args.distill_calib,
                     pred_w=args.distill_pred_w, rel_w=args.distill_rel_w,
                     out_dir=out_dir)
