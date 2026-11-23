"""LAD —— Learned Affinity Diffusion：范围感知的 neck 后置算子。

## 它解决的是哪个薄弱点

两个数据集的瓶颈类别是同一个缺陷的两面（report/项目总结.md §4, §176）：

  NEU  crazing  真值是纹理场里的**一块**，模型满场碎框
                （val 上 1653 个候选只有 105 个能被 AP 认领，正例率 6.4%，
                 而 patches 是 22.8%）
  GC10 crease   真值是**一整条**长折痕，而模型输出的是碎片
                （AP 0.1194，神谕上界 0.3821）

固定规则的"邻接并集"在 crease 上 0.1194 -> 0.2488（翻倍），但全局
0.6190 -> 0.3856（崩）。**信号存在，但固定规则不看内容。**

现有部件里没有任何一个表示"这个缺陷的连通范围"：卷积的感受野固定且与内容
无关；自注意力是全对全的单跳加权，不表示连通性；检测头逐格独立打分。

## 机制

对每个格子 i 与其局部邻域偏移 d，学一个亲和度，再行归一化后迭代扩散到不动点：

    a_{i,d} = sigmoid( <W1 h_i, W2 h_{i+d}> / sqrt(c) + b_d )
    w_{i,d} = a_{i,d} / sum_d' a_{i,d'}
    h^{t+1}_i = (1-alpha) h^0_i + alpha * sum_d w_{i,d} h^t_{i+d}

不动点处，每个格子聚合到的是"在学出来的亲和度下与它连通的那片区域"——
**范围由内容决定，在纹理边界处自动截断**。这既不是固定感受野（卷积），
也不是全对全（注意力），而是稀疏、各向异性、有效范围无界的传播。

同一组权重再扩散一个全 1 场，得到每格的**可达质量**，即"我所在这片缺陷有
多大"的显式估计 —— 正是排序缺的那个量（relprobe 测得逐框特征无一能推动
crazing 的 AUC 0.904）。

## 与三个已归档失败方法的区别

  区域解码（分割图连通分量出框）  crazing AP 0.073/0.124 对检测器 0.358
      -> LAD **不替换框的生成**，只在 neck 注入范围信息，头与损失不动。
  邻接并集（固定规则合并）        crease +0.13 但全局 −0.23
      -> LAD 的亲和度由内容决定，该连的才连。
  增加可训练容量                  在 1260 张预算下一律有害
      -> LAD 每层级约 9k 参数，且 gamma 零初始化 -> 训练第 0 步是恒等映射。

## 前人工作（如实记录）

spatial propagation networks (Liu et al. 2017)、learned affinity + random walk
分割 (Bertasius et al.)、convolutional CRF 都在这条线上。LAD 不是凭空的范式；
它的新处在于**用作弥散型工业缺陷检测的范围感知 neck 算子**、不动点形式、
以及显式的可达质量通道。
"""
from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _offsets(k: int, dilation: int) -> List[tuple]:
    """kxk 邻域的偏移，去掉中心。dilation 让有效范围更大而边数不变。"""
    r = k // 2
    return [(dy * dilation, dx * dilation)
            for dy in range(-r, r + 1) for dx in range(-r, r + 1)
            if not (dy == 0 and dx == 0)]


def _shift(x: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """按 (dy, dx) 平移，边界补零。补零而非复制：图像外不该有亲和度。"""
    return F.pad(x, (max(dx, 0), max(-dx, 0), max(dy, 0), max(-dy, 0))
                 )[..., max(-dy, 0): x.shape[-2] + max(-dy, 0),
                   max(-dx, 0): x.shape[-1] + max(-dx, 0)]


class AffinityDiffusion(nn.Module):
    """单个层级上的 LAD。参数量约 2*c*(c//2) + |d| + 2。"""

    def __init__(self, ch: int, k: int = 5, dilation: int = 2,
                 steps: int = 4, proj: int = 0, extent_channel: bool = True):
        super().__init__()
        self.offs = _offsets(k, dilation)
        self.steps = int(steps)
        p = proj or max(8, ch // 4)
        self.q = nn.Conv2d(ch, p, 1, bias=False)
        self.k = nn.Conv2d(ch, p, 1, bias=False)
        self.bias = nn.Parameter(torch.zeros(len(self.offs)))
        self.scale = p ** -0.5
        # alpha 用 sigmoid 参数化保证落在 (0,1)，否则迭代可能发散
        self.alpha_raw = nn.Parameter(torch.zeros(()))
        # gamma 零初始化：训练第 0 步 LAD 是恒等映射，任何 Delta 都只能来自
        # 学到的亲和度，而不是初始化扰动（与 model_v4/photometric.py 同一纪律）
        self.gamma = nn.Parameter(torch.zeros(()))
        self.extent_channel = bool(extent_channel)
        if extent_channel:
            # 可达质量是标量场，用一个 1x1 卷积把它并回特征
            self.ext = nn.Conv2d(ch + 1, ch, 1)
            nn.init.zeros_(self.ext.weight)
            nn.init.zeros_(self.ext.bias)

    def affinity(self, h: torch.Tensor) -> torch.Tensor:
        """返回 (B, |d|, H, W) 的行归一化转移权重。"""
        q, k = self.q(h), self.k(h)
        logits = [ (q * _shift(k, dy, dx)).sum(1, keepdim=True) * self.scale
                   + self.bias[i]
                   for i, (dy, dx) in enumerate(self.offs) ]
        a = torch.sigmoid(torch.cat(logits, 1))
        return a / a.sum(1, keepdim=True).clamp_min(1e-6)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        w = self.affinity(h)
        alpha = torch.sigmoid(self.alpha_raw)
        x = h
        one = torch.ones_like(h[:, :1])
        m = one
        for _ in range(self.steps):
            agg = sum(w[:, i:i + 1] * _shift(x, dy, dx)
                      for i, (dy, dx) in enumerate(self.offs))
            x = (1 - alpha) * h + alpha * agg
            if self.extent_channel:
                aggm = sum(w[:, i:i + 1] * _shift(m, dy, dx)
                           for i, (dy, dx) in enumerate(self.offs))
                m = (1 - alpha) * one + alpha * aggm
        if self.extent_channel:
            x = x + self.ext(torch.cat([x, m], 1))
        return h + self.gamma * (x - h)


class LADWrapper(nn.Module):
    """把一个已有的 neck 包起来，在它的每个输出层级后接一个 LAD。

    包装而不是新写一个 neck：BiFPN 的拓扑已经被成分归因测过（model_v3/neckx），
    重写会把两个变量混在一起。这样 LAD 的 Delta 是干净的。
    """

    def __init__(self, neck: nn.Module, k: int = 5, dilation: int = 2,
                 steps: int = 4, extent_channel: bool = True,
                 levels: Sequence[int] = ()):
        super().__init__()
        self.neck = neck
        ch = list(neck.out_channels)
        self.levels = tuple(levels) if levels else tuple(range(len(ch)))
        self.lad = nn.ModuleDict({
            str(i): AffinityDiffusion(ch[i], k, dilation, steps, extent_channel)
            for i in self.levels})
        self.out_channels = neck.out_channels
        self.out_strides = neck.out_strides

    def forward(self, feats):
        outs = self.neck(feats)
        return [self.lad[str(i)](o) if str(i) in self.lad else o
                for i, o in enumerate(outs)]
