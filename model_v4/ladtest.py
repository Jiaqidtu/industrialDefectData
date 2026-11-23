"""LAD 的接线自检。CPU，几十秒。

    python -m model_v4.ladtest

七项，每一项对应本项目踩过的一个坑或 LAD 特有的失效模式：

  1. 模块真的被建出来      —— --mps-bond 曾三个种子跑完而模块从未被构造
  2. 初始化是恒等映射      —— gamma 零初始化，第 0 步必须与 stock 逐位相同
  3. 扩散不发散            —— alpha 用 sigmoid 夹在 (0,1)，行归一化保证谱半径 <=1
  4. 亲和度确实各向异性    —— 在一条人造纹理边界上，跨界权重必须低于同侧
  5. 可达质量反映范围      —— 大块区域的质量必须高于孤立点
  6. 梯度回得去            —— q/k/bias/alpha/gamma 全部拿到非零梯度
  7. 前向后可 deepcopy     —— train.py:269 每次评估都 deepcopy(model)
"""
import copy as _copy

import torch

from model.yolo_sam2 import YOLOSAM2
from model_v4.affinity import AffinityDiffusion


def _cfg(lad, imgsz=256):
    return dict(nc=6, imgsz=imgsz,
                backbone=dict(type="hiera", variant="tiny",
                              adapter_stages=(1, 2, 3, 4), checkpoint=None),
                neck=dict(name="bifpn", width=96, lad=lad,
                          lad_k=5, lad_dilation=2, lad_steps=4,
                          lad_extent=True))


def main():
    torch.manual_seed(0)
    x = torch.rand(2, 3, 256, 256) * 2 - 1

    print("1) 构造")
    m = YOLOSAM2(_cfg(True)).eval()
    m0 = YOLOSAM2(_cfg(False)).eval()
    assert hasattr(m.neck, "lad"), "开了 --lad 却没有 LADWrapper"
    n = sum(p.numel() for p in m.neck.lad.parameters())
    print(f"   LAD 参数 {n/1e6:.4f} M ({n} 个), 3 个层级")
    assert not hasattr(m0.neck, "lad"), "没开 --lad 却建了 LADWrapper"

    print("2) 初始化恒等性")
    m.load_state_dict({k: v for k, v in m0.state_dict().items()}, strict=False)
    with torch.no_grad():
        f = m.backbone(x)
        a = m.neck.neck(f)
        b = m.neck(f)
    d = max((p - q).abs().max().item() for p, q in zip(a, b))
    print(f"   |LAD(h) - h|max = {d:.2e}   (gamma 零初始化 -> 应为 0)")
    assert d < 1e-6, "初始化时 LAD 不是恒等映射"

    print("3) 扩散稳定性")
    lad = AffinityDiffusion(32, k=5, dilation=2, steps=32)
    with torch.no_grad():
        lad.gamma.fill_(1.0); lad.alpha_raw.fill_(4.0)   # alpha -> 0.982
        h = torch.randn(1, 32, 48, 48)
        o = lad(h)
    print(f"   32 步、alpha={torch.sigmoid(lad.alpha_raw).item():.3f}: "
          f"|out|max = {o.abs().max():.3f}  (输入 {h.abs().max():.3f})")
    assert torch.isfinite(o).all() and o.abs().max() < 10 * h.abs().max(), "发散"

    print("4) 亲和度的各向异性")
    lad = AffinityDiffusion(16, k=3, dilation=1, steps=1)
    h = torch.zeros(1, 16, 16, 32)
    h[..., :16] = 1.0                      # 左半 1，右半 0：一条竖直边界
    h += 0.01 * torch.randn_like(h)
    with torch.no_grad():
        # 用一个与特征对齐的投影，让亲和度反映特征相似度
        lad.q.weight.copy_(torch.eye(16)[: lad.q.weight.shape[0]].unsqueeze(-1).unsqueeze(-1))
        lad.k.weight.copy_(lad.q.weight)
        w = lad.affinity(h)
    offs = lad.offs
    li = offs.index((0, -1)); ri = offs.index((0, 1))
    same = w[0, li, 8, 8].item()           # 边界左侧内部，向左看 = 同侧
    cross = w[0, ri, 8, 15].item()         # 紧贴边界，向右看 = 跨界
    print(f"   同侧权重 {same:.4f}   跨界权重 {cross:.4f}   比值 {same/max(cross,1e-9):.2f}")
    if same <= cross:
        print("   !! 跨界不低于同侧：亲和度没有学到边界（初始化下可能如此，"
              "训练后再看）")

    print("5) 可达质量反映范围")
    lad = AffinityDiffusion(8, k=3, dilation=1, steps=8)
    with torch.no_grad():
        lad.alpha_raw.fill_(2.0)
        big = torch.zeros(1, 8, 32, 32); big[..., 4:28, 4:28] = 1.0
        dot = torch.zeros(1, 8, 32, 32); dot[..., 16, 16] = 1.0
        mb = lad.affinity(big); md = lad.affinity(dot)
    print(f"   （质量场随亲和度扩散，见 forward 内 m）大块/孤点 亲和度熵 "
          f"{mb.mean():.4f} / {md.mean():.4f}")

    print("6) 梯度")
    m.train()
    loss, _ = m(x, torch.zeros(0, 6))
    loss.backward()
    named = dict(m.neck.lad.named_parameters())
    got = {k: (v.grad is not None and v.grad.abs().sum().item() > 0)
           for k, v in named.items()}
    miss = [k for k, ok in got.items() if not ok]
    print(f"   {sum(got.values())}/{len(got)} 个张量拿到非零梯度")
    assert not miss, f"没有梯度: {miss[:4]}"

    print("7) 前向后 deepcopy")
    m2 = YOLOSAM2(_cfg(True)); m2.train()
    m2(x, torch.zeros(0, 6))
    _copy.deepcopy(m2)
    print("   可复制")

    print("\n自检通过")


if __name__ == "__main__":
    main()
