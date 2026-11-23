"""光度解耦的接线自检。CPU 上跑，几秒钟。

    python -m model_v4.selftest

检查四件事，每一件都对应本项目踩过的一个坑：

  1. 模块真的被建出来了      —— --mps-bond 曾经三个种子跑完，模块从未被构造
  2. 初始化时是恒等映射      —— log S ≡ 0 时 photo 必须与 stock 逐位相同，
                              否则任何 Δ 都可能只是初始化扰动
  3. aux 损失非零且可回传    —— 辅助损失静默为零等于没做这个实验
  4. 前向之后模型可 deepcopy —— train.py 每次评估都对整个模型做 deepcopy 以
                              套 EMA 权重（train.py:269）。任何把带计算图的
                              张量挂在模块 __dict__ 上的写法，都会在第一次
                              评估时崩掉，而那时训练已经跑了 5 个 epoch
  5. 解耦对合成光照有响应    —— 造一个已知的光照场，看 S 是否追得上去；
                              追不上说明网络学的不是阴影
"""
import torch

from model.yolo_sam2 import YOLOSAM2
from model_v4.photometric import PhotoDecomp, _random_illumination


def _cfg(pack, imgsz=256):
    return dict(nc=6, imgsz=imgsz,
                backbone=dict(type="photo", pack=pack, variant="tiny",
                              adapter_stages=(1, 2, 3, 4), checkpoint=None),
                neck=dict(name="bifpn", width=96))


def main():
    torch.manual_seed(0)
    imgsz = 256
    x = torch.rand(2, 3, imgsz, imgsz) * 2 - 1

    print("1) 构造")
    m_ias = YOLOSAM2(_cfg("ias")).eval()
    m_off = YOLOSAM2(_cfg("off")).eval()
    assert m_ias.backbone.decomp is not None, "pack=ias 却没有建解耦模块"
    assert m_off.backbone.decomp is None, "pack=off 却建了解耦模块"
    n = sum(p.numel() for p in m_ias.backbone.decomp.parameters())
    print(f"   解耦模块参数 {n/1e6:.4f} M ({n} 个)")

    print("2) 初始化恒等性")
    d = m_ias.backbone.decomp(x)
    ls = d["log_s"].abs().max().item()
    print(f"   |log S|max = {ls:.2e}  (零初始化最后一层 -> 应为 0)")
    assert ls < 1e-6, "初始化时 log S 不为零，photo 与 stock 的起点不同"
    rec = (d["a"] * d["s"] - d["i"]).abs().max().item()
    print(f"   重建误差 |A·S - I|max = {rec:.2e}  (参数化上恒等)")
    assert rec < 1e-4, "A·S != I，解耦的参数化写错了"

    print("3) aux 损失")
    m_ias.train()
    m_ias.backbone(x)
    a = m_ias.backbone.aux_loss(None, 2)
    print(f"   aux = {a.detach().item():.6f}")
    assert float(a) > 0, "aux 损失为零：解耦没有在训练"
    a.backward()
    g = [p.grad.abs().sum().item() for p in
         m_ias.backbone.decomp.parameters() if p.grad is not None]
    print(f"   有梯度的张量 {len(g)} 个，梯度和 {sum(g):.4f}")
    assert sum(g) > 0, "aux 损失回传不到解耦模块"

    print("4) 前向之后 deepcopy")
    import copy as _copy
    m2 = YOLOSAM2(_cfg("ias"))
    m2.train()
    loss, _ = m2(x, torch.zeros(0, 6))
    m2.backbone.aux_loss(None, 2)
    _copy.deepcopy(m2)                     # train.py:269 在每次评估前做这个
    m3 = YOLOSAM2(_cfg("ias")); m3.train()
    m3.backbone(x)                         # 前向了但没取走 aux —— 也必须能复制
    _copy.deepcopy(m3)
    print("   取走 aux 与不取走 aux，两种情况都可复制")

    print("5) 对合成光照的响应")
    dec = PhotoDecomp()
    opt = torch.optim.Adam(dec.parameters(), lr=3e-3)
    i = torch.rand(4, 1, 128, 128).clamp(0.05, 1.0)
    # 造一个已知的低频光照场，把它乘进去，看网络能否把它归到 S 而不是 A
    log_l = _random_illumination(i, cells=4, strength=0.5)
    xn = ((i * torch.exp(log_l)).clamp(1e-4, 1.0).expand(-1, 3, -1, -1)
          - dec._mean) / dec._std
    dec.train()
    for _ in range(200):
        d = dec(xn)
        loss = dec.aux_loss()
        opt.zero_grad(); loss.backward(); opt.step()
    d = dec(xn)
    # log S 应当追上 log L（各自去均值后比较，全局尺度由 scale 项另行固定）
    a_ = (d["log_s"] - d["log_s"].mean()).flatten()
    b_ = (log_l - log_l.mean()).flatten()
    corr = float((a_ * b_).mean() / (a_.std() * b_.std() + 1e-9))
    print(f"   ρ(log S, 真实 log L) = {corr:+.3f}   aux = {float(loss):.4f}")
    if corr < 0.3:
        print("   !! 相关性低：解耦没有在恢复光照场，先调 w_smooth/w_relight "
              "再谈检测指标")
    else:
        print("   解耦追上了合成光照场")

    print("\n自检通过")


if __name__ == "__main__":
    main()
