"""光度解耦（photometric decomposition）前端。

动机在 .claude/已归档的尝试.md 第一节之外：那一节用五条证据判定 crazing 的
标注边界"在图像里没有对应物"，但那五条证据全部是在**原图**上测的，而原图是
反射率与阴影的乘积。工业表面检测的实际做法是掠射照明——几何缺陷（裂纹、
划痕、轧入氧化皮）靠阴影可见，材质缺陷（斑块、夹杂）靠反射率可见。单张
固定光照的图把两者乘在了一起。

本模块检验的是一个此前没有被检验过的可能：**信息不是不存在，而是被纠缠了。**

物理模型（Retinex）:  I = A · S
  I  观测强度      A  反射率（材质，分片常数）      S  阴影（几何，低频平滑）

参数化上预测 log S，于是 log A = log I − log S，重建恒等成立，不需要重建损失。

四项自监督约束，全部不需要标注:
  smooth   ‖∇ log S‖²      阴影随几何缓变
  sparse   |∇ log A|       反射率分片常数（L1 容许边缘）
  relight  换光不变性       合成一个低频光照场 L，令 I' = I·L；物理要求 A 不变。
                           这是唯一带方向性的约束，也是"多观测"的替代品——
                           我们没有多光源数据，就用物理定律造出第二次观测。
  scale    mean(log S)²    固定 A·S 的全局尺度歧义

NEU-DET 是灰度图（实测通道间差中位数 0），三通道冗余，因此 (I, A, S) 直接
打包进原有的 3 通道，冻结主干的输入接口一字不改，也不增加任何前向开销。
"""
import weakref
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.dataset import SAM2_MEAN, SAM2_STD
from model.hiera import HieraAdapterBackbone

EPS = 1e-4

# 每步的辅助损失与解耦结果带着计算图，而 train.py 在每次评估前对整个模型做
# deepcopy（train.py:269，为了套 EMA 权重）。非叶子张量不支持 deepcopy 协议，
# 因此这些临时状态一旦作为模块属性存在 __dict__ 里，训练在第一次评估时必崩。
# 放进以模块为弱键的表，__dict__ 里就没有图张量，deepcopy 无条件安全；
# 复制出来的那份查不到条目，aux_loss 返回零 —— 对一个只用于评估的副本，
# 这正是想要的行为。
_STASH: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_LAST: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _grad(x: torch.Tensor):
    """前向差分梯度，返回 (dx, dy)，尺寸与输入一致（末行/末列补零）。"""
    dx = F.pad(x[..., :, 1:] - x[..., :, :-1], (0, 1, 0, 0))
    dy = F.pad(x[..., 1:, :] - x[..., :-1, :], (0, 0, 0, 1))
    return dx, dy


class ShadingNet(nn.Module):
    """预测 log S 的小网络。

    用空洞卷积把感受野撑到 ~60 px 而不下采样：阴影是低频的，但"低频"指的是
    空间尺度大，不是分辨率低——下采样再上采样会把裂纹处的阴影阶跃抹掉，
    而那正是我们要找的东西。
    """

    def __init__(self, width: int = 16, log_s_range: float = 1.5):
        super().__init__()
        self.log_s_range = float(log_s_range)
        d = width
        self.net = nn.Sequential(
            nn.Conv2d(1, d, 3, padding=1), nn.GroupNorm(4, d), nn.SiLU(),
            nn.Conv2d(d, d, 3, padding=2, dilation=2), nn.GroupNorm(4, d), nn.SiLU(),
            nn.Conv2d(d, d, 3, padding=4, dilation=4), nn.GroupNorm(4, d), nn.SiLU(),
            nn.Conv2d(d, d, 3, padding=8, dilation=8), nn.GroupNorm(4, d), nn.SiLU(),
            nn.Conv2d(d, 1, 1),
        )
        # 零初始化最后一层：训练开始时 log S ≡ 0，即 A = I，整个前端是恒等映射。
        # 这样 photo 模型的第 0 步与 stock 模型逐位相同，任何差异都只能来自
        # 后续学到的解耦，而不是初始化扰动。
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, log_i: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(log_i)) * self.log_s_range


def _random_illumination(x: torch.Tensor, cells: int = 4,
                         strength: float = 0.4) -> torch.Tensor:
    """合成一个低频光照场 log L：小格随机数双线性上采样。

    低频是本质的——真实的光照变化在空间上比缺陷本身尺度大得多。若用逐像素
    随机场，这个约束会退化成去噪，网络可以靠平滑性平凡地满足它。
    """
    b, _, h, w = x.shape
    g = torch.randn(b, 1, cells, cells, device=x.device, dtype=x.dtype) * strength
    return F.interpolate(g, size=(h, w), mode="bilinear", align_corners=False)


class PhotoDecomp(nn.Module):
    """I = A · S 的解耦，及其四项自监督损失。"""

    def __init__(self, width: int = 16, log_s_range: float = 1.5,
                 w_smooth: float = 0.05, w_sparse: float = 0.02,
                 w_relight: float = 0.10, w_scale: float = 0.01,
                 relight_cells: int = 4, relight_strength: float = 0.4):
        super().__init__()
        self.shading = ShadingNet(width, log_s_range)
        self.w = dict(smooth=w_smooth, sparse=w_sparse,
                      relight=w_relight, scale=w_scale)
        self.relight_cells = int(relight_cells)
        self.relight_strength = float(relight_strength)
        self.register_buffer("_mean", torch.tensor(SAM2_MEAN).view(1, 3, 1, 1),
                             persistent=False)
        self.register_buffer("_std", torch.tensor(SAM2_STD).view(1, 3, 1, 1),
                             persistent=False)

    # ------------------------------------------------------------------ #
    def denormalise(self, x: torch.Tensor) -> torch.Tensor:
        """把 dataloader 的 SAM2 标准化还原成 [0,1] 亮度，单通道。"""
        i = x * self._std.to(x.dtype) + self._mean.to(x.dtype)
        return i.mean(dim=1, keepdim=True).clamp(EPS, 1.0)

    def decompose(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """返回 dict(i, a, s, log_i, log_s)，全部为 (B,1,H,W)。"""
        i = self.denormalise(x)
        log_i = torch.log(i)
        log_s = self.shading(log_i)
        log_a = log_i - log_s
        return dict(i=i, log_i=log_i, log_s=log_s, log_a=log_a,
                    s=torch.exp(log_s), a=torch.exp(log_a))

    # ------------------------------------------------------------------ #
    def losses(self, d: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        log_s, log_a, i = d["log_s"], d["log_a"], d["i"]
        sx, sy = _grad(log_s)
        ax, ay = _grad(log_a)
        out = {
            "smooth": (sx.pow(2) + sy.pow(2)).mean(),
            "sparse": (ax.abs() + ay.abs()).mean(),
            "scale": log_s.mean(dim=(1, 2, 3)).pow(2).mean(),
        }
        # 换光不变性：I' = I·L 之后，反射率必须不变。
        # 只重跑小网络，不重跑主干，所以代价可以忽略。
        log_l = _random_illumination(i, self.relight_cells, self.relight_strength)
        log_i2 = d["log_i"] + log_l
        log_s2 = self.shading(log_i2)
        log_a2 = log_i2 - log_s2
        out["relight"] = (log_a2 - log_a).abs().mean()
        return out

    def aux_loss(self, targets=None, batch_size: int = 1) -> torch.Tensor:
        """train.py 的钩子：forward 里算好，这里取走。"""
        loss = _STASH.pop(self, None)
        if loss is None:
            return torch.zeros((), device=next(self.parameters()).device)
        return loss

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        d = self.decompose(x)
        if self.training:
            terms = self.losses(d)
            _STASH[self] = sum(self.w[k] * v for k, v in terms.items())
            d["terms"] = {k: float(v.detach()) for k, v in terms.items()}
        return d


class PhotoBackbone(nn.Module):
    """光度解耦前端 + 冻结 Hiera 主干。

    pack 决定送进主干的三个通道：
      ias  (I, A, S)  提出的模型
      iii  (I, I, I)  对照组：解耦照常训练、损失照常回传，但主干看到的输入
                      与 stock 完全一致。它把"解耦作为辅助任务的正则效应"
                      与"把 A、S 喂进主干"这两件事分开——没有它，任何 Δ 都
                      无法归因。
      off             完全不建解耦，等价于 stock hiera（接线自检用）
    """

    PACKS = ("ias", "iii", "off")

    def __init__(self, pack: str = "ias", photo_width: int = 16,
                 log_s_range: float = 1.5, w_smooth: float = 0.05,
                 w_sparse: float = 0.02, w_relight: float = 0.10,
                 w_scale: float = 0.01, relight_cells: int = 4,
                 relight_strength: float = 0.4, **trunk_kwargs):
        super().__init__()
        if pack not in self.PACKS:
            raise ValueError(f"pack 必须是 {self.PACKS} 之一，收到 {pack!r}")
        self.pack = pack
        self.trunk = HieraAdapterBackbone(**trunk_kwargs)
        self.decomp = None if pack == "off" else PhotoDecomp(
            photo_width, log_s_range, w_smooth, w_sparse, w_relight, w_scale,
            relight_cells, relight_strength)
        self.out_channels: List[int] = self.trunk.out_channels
        self.out_strides: List[int] = self.trunk.out_strides

    # 让 train.py / yolo_sam2.py 的既有调用透过包装层落到主干上
    def load_sam2_checkpoint(self, *a, **k):
        return self.trunk.load_sam2_checkpoint(*a, **k)

    @property
    def adapters(self):
        return self.trunk.adapters

    @property
    def adapter_stages(self):
        # param_counts() 读的是 backbone.adapter_stages。不透传的话日志里会
        # 印出 adapter_stages: []，让人以为消融变量关掉了，而实际是建了的。
        return self.trunk.adapter_stages

    def aux_loss(self, targets=None, batch_size: int = 1) -> torch.Tensor:
        if self.decomp is None:
            return torch.zeros((), device=next(self.parameters()).device)
        return self.decomp.aux_loss(targets, batch_size)

    @property
    def last_decomposition(self) -> Optional[Dict[str, torch.Tensor]]:
        """上一次前向的解耦结果（已 detach），可视化与诊断用。"""
        return _LAST.get(self)

    def _renorm(self, three: torch.Tensor) -> torch.Tensor:
        m = self.decomp._mean.to(three.dtype)
        s = self.decomp._std.to(three.dtype)
        return (three - m) / s

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        if self.decomp is None:
            return self.trunk(x)
        d = self.decomp(x)
        _LAST[self] = {k: v.detach() for k, v in d.items()
                       if isinstance(v, torch.Tensor)}
        if self.pack == "ias":
            # S 可以大于 1，clamp 到 [0,1] 会把最亮的阴影削平——那恰好是掠射
            # 照明下凸起的高光。改成除以逐图最大值保序压缩。
            s = d["s"] / d["s"].amax(dim=(1, 2, 3), keepdim=True).clamp_min(EPS)
            a = d["a"].clamp(0.0, 1.0)
            three = torch.cat([d["i"], a, s], dim=1)
        else:                                    # iii
            three = d["i"].expand(-1, 3, -1, -1)
        return self.trunk(self._renorm(three))
