"""把 NEU-DET 与 GC10-DET 合成一个 16 类的数据集。

    python make_merged.py            # 生成 neu-gc10-3way/
    python make_merged.py --check    # 只报告已有的

## 为什么不重新划分

两边的 3-way 划分直接沿用，不重切。重切会让合并后的结果与既有的 NEU/GC10
数字不可比，而且有把某张图从 test 挪进 train 的风险。

## 类别：16 个，不是 15

两个数据集都有 `inclusion`。**分开算**，因为归档 §4.4 测出框的约定是
**数据集绑定**的（跨分辨率 rho 0.71、跨种子 0.79，系统项来自标注而非模型），
把两套标注约定塞进同一个标签会污染这条主张本身。要检验它们是不是同一种缺陷，
应该另开一个"合并同名类"的消融格，而不是在这里默认合并。

## 多出来的两个 split

`test_neu` / `test_gc10`：同一个 16 类标签空间，但只含一个域的图。
16 类模型要和 6 类模型比"在 NEU 上的能力"，就得在只有 NEU 图的集合上评，
否则跨域误检会混进来 —— 那是另一个量（部署时的实际表现），该单独报。
"""
import argparse
import glob
import json
import os
import shutil
from collections import Counter

NEU = "neu-det-3way"
GC10 = "gc10-3way"
DST = "neu-gc10-3way"
SPLITS = ("train", "val", "test")


def _names(root):
    """(英文类名, 中文类名或 None)。

    NEU 的 `split.json` 里**没有** classes_en —— 它的类名是
    `model.dataset.dataset_classes()` 里硬编码兜底的，GC10 才把类名写进了
    split.json。所以这里必须走同一个函数，而不是自己读 json：既修掉
    NEU 返回 None 的问题，也保证合并后的类名与训练时看到的**完全一致**。
    """
    from model.dataset import dataset_classes
    en = list(dataset_classes(root))
    cn = None
    f = os.path.join(root, "split.json")
    if os.path.exists(f):
        try:
            cn = json.load(open(f)).get("classes")
        except Exception:
            cn = None
    return en, cn


def _link(src, dst):
    if os.path.islink(dst) or os.path.exists(dst):
        os.remove(dst)
    os.symlink(os.path.realpath(src), dst)


def _shift_label(src, dst, offset):
    """GC10 的标签必须重写：类别 id 全部 +offset。不能软链。"""
    rows = []
    with open(src) as fh:
        for line in fh:
            p = line.split()
            if len(p) >= 5:
                rows.append(" ".join([str(int(float(p[0])) + offset)] + p[1:]))
    with open(dst, "w") as fh:
        fh.write("\n".join(rows) + ("\n" if rows else ""))


def build(args):
    neu_en, neu_cn = _names(NEU)
    gc_en, gc_cn = _names(GC10)
    offset = len(neu_en)
    names_en = list(neu_en) + [f"gc10_{n}" if n in neu_en else n for n in gc_en]
    names_cn = list(neu_cn or neu_en) + list(gc_cn or gc_en)
    print(f"[merge] {len(neu_en)} + {len(gc_en)} = {len(names_en)} 类，"
          f"GC10 的 id 偏移 +{offset}")
    dup = [n for n in gc_en if n in neu_en]
    if dup:
        print(f"[merge] 两边同名、已分开算：{dup} -> gc10_{dup[0]} 等")

    if os.path.exists(DST):
        if not args.force:
            raise SystemExit(f"{DST} 已存在，要重建加 --force")
        shutil.rmtree(DST)

    stems, counts = {}, {}
    # test_neu / test_gc10：同一标签空间、单一域，见模块文档
    for split in list(SPLITS) + ["test_neu", "test_gc10"]:
        os.makedirs(os.path.join(DST, split, "images"))
        os.makedirs(os.path.join(DST, split, "labels"))

    for src, off, tag in ((NEU, 0, "neu"), (GC10, offset, "gc10")):
        for split in SPLITS:
            imgs = sorted(glob.glob(os.path.join(src, split, "images", "*")))
            n = 0
            for img in imgs:
                stem = os.path.splitext(os.path.basename(img))[0]
                if stem in stems:
                    raise SystemExit(
                        f"文件名冲突：{stem} 同时出现在 {stems[stem]} 与 {tag}。"
                        f"合并前必须消歧，否则标签会互相覆盖。")
                stems[stem] = tag
                lbl = os.path.join(src, split, "labels", stem + ".txt")
                if not os.path.exists(lbl):
                    continue
                ext = os.path.splitext(img)[1]
                targets = [split] + (
                    [f"test_{tag}"] if split == "test" else [])
                for t in targets:
                    _link(img, os.path.join(DST, t, "images", stem + ext))
                    dl = os.path.join(DST, t, "labels", stem + ".txt")
                    if off:
                        _shift_label(lbl, dl, off)
                    else:
                        _link(lbl, dl)
                n += 1
            counts[(tag, split)] = n
            print(f"  {tag:<5} {split:<10} {n}")

    json.dump({"classes_en": names_en, "classes": names_cn,
               "source": [NEU, GC10], "offset": {NEU: 0, GC10: offset},
               "note": "沿用两边各自的 3-way 划分，未重切"},
              open(os.path.join(DST, "split.json"), "w"),
              ensure_ascii=False, indent=2)

    here = os.path.abspath(DST)
    with open(os.path.join(DST, f"{DST}.yaml"), "w") as fh:
        fh.write(f"# NEU-DET + GC10-DET 合并，{len(names_en)} 类\n")
        fh.write(f"path: {here}\ntrain: train/images\nval: val/images\n"
                 # 自定义 split 键不会被 ultralytics 拼上 path:（data/utils.py 只处理
                 # train/val/test/minival），所以这两个必须写绝对路径
                 f"test_neu: {here}/test_neu/images\n"
                 f"test_gc10: {here}/test_gc10/images\n"
                 f"test: test/images\nnc: {len(names_en)}\nnames:\n")
        for i, n in enumerate(names_en):
            fh.write(f"  {i}: {n}\n")
    check(args)


def check(args):
    names, _ = _names(DST)
    print(f"\n{'split':<12}{'图数':>7}{'框数':>8}{'NEU 框':>9}{'GC10 框':>9}")
    off = len(_names(NEU)[0])
    for split in list(SPLITS) + ["test_neu", "test_gc10"]:
        d = os.path.join(DST, split)
        if not os.path.isdir(d):
            continue
        imgs = glob.glob(os.path.join(d, "images", "*"))
        c = Counter()
        for p in glob.glob(os.path.join(d, "labels", "*.txt")):
            with open(p) as fh:
                for line in fh:
                    if line.strip():
                        c[int(line.split()[0])] += 1
        lo = sum(v for k, v in c.items() if k < off)
        hi = sum(v for k, v in c.items() if k >= off)
        print(f"{split:<12}{len(imgs):>7}{sum(c.values()):>8}{lo:>9}{hi:>9}")
        bad = [k for k in c if k >= len(names)]
        if bad:
            raise SystemExit(f"{split}: 越界的类别 id {bad}")
    print(f"\n类别 ({len(names)}): {', '.join(names)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser("合并 NEU-DET 与 GC10-DET")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    check(a) if a.check else build(a)
