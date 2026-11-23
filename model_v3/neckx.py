"""Neck topology, decomposed and then extended.

Measured first: on 126 training images with a frozen trunk, BiFPN beats PANet
by +0.037 (t=3.75, n=5) while changing the neck's width does nothing (+0.008 at
96, -0.010 at 64).  Topology is the live variable, capacity is not.

But "BiFPN" is three changes at once, and the repo's implementation makes that
explicit: a same-level skip into the bottom-up node, a learnable scalar per
fusion edge, and `repeats=2`, which is also twice PANet's fusion depth.  Adding
edges on top of an effect we have not decomposed is how the last four modules
in this project failed.  `BiFPNX` turns each of the three into a switch so the
+0.037 can be attributed before anything new is designed.

Then one change that is ours, and that comes from this setting rather than from
someone else's figure.  `_NeckBase.project()` folds C2 (stride 4) into P3 with
a single 1x1 and drops it:

    c3 = c2_fuse(cat([c3, upsample(c2_down(c2))]))

so the finest level never enters the iterative fusion.  With a frozen trunk
that is the level with the least semantic content, and it is also the only one
that resolves thin scratches and crack networks.  `p2_node=True` gives it its
own node in the graph: the top-down pass reaches stride 4, and the bottom-up
pass carries what it found back up.  The detection head still consumes strides
8/16/32, so nothing downstream changes and the comparison stays clean.

    python -m model_v3.neckx      # shapes, parameter counts, switch matrix
"""

from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.layers import C2f, Conv, SPPF
from model.neck import _NeckBase, _upsample_to


class Fuse(nn.Module):
    """Normalised fusion of n inputs, with the weighting switchable off.

    `learn_weights=False` keeps the identical parameter count everywhere else
    and the identical graph -- only the n scalars stop being learnable, fixed
    at a uniform average.  That is the cleanest form the "does the weighting
    matter" question can take.
    """

    def __init__(self, n_inputs: int, channels: int, learn_weights: bool = True,
                 eps: float = 1e-4):
        super().__init__()
        self.eps = eps
        self.learn = learn_weights
        w = torch.ones(n_inputs, dtype=torch.float32)
        if learn_weights:
            self.w = nn.Parameter(w)
        else:
            self.register_buffer("w", w)
        self.conv = C2f(channels, channels, n=1)

    def forward(self, xs: List[torch.Tensor]) -> torch.Tensor:
        w = F.relu(self.w)
        w = w / (w.sum() + self.eps)
        return self.conv(sum(wi * xi for wi, xi in zip(w, xs)))


class BiFPNX(_NeckBase):
    """BiFPN with its three ingredients separable, plus an optional P2 node."""

    def __init__(self, in_channels, width=256, depth=1, use_sppf=True,
                 use_c2=True, repeats: int = 2, learn_weights: bool = True,
                 level_skip: bool = True, p2_node: bool = False,
                 fine_repeats: int = 0):
        # p2_node consumes C2 itself, so the base must not fold it away first
        super().__init__(in_channels, width, use_sppf,
                         use_c2 and not p2_node)
        self.repeats = repeats
        self.level_skip = level_skip
        self.p2_node = p2_node
        if p2_node:
            self.lat_c2 = Conv(in_channels[0], width, 1, 1)

        # Asymmetric depth.  `repeats` applies the same number of fusion passes
        # to every level, but under a frozen trunk the levels are not
        # equivalent: the fine ones carry the least semantic content and are
        # where thin defects live.  fine_repeats > 0 runs the extra passes on
        # the fine half of the graph only, at no extra parameter cost beyond
        # the modules those passes use.
        self.fine_repeats = max(fine_repeats, repeats) if fine_repeats else repeats
        F_ = lambda n: Fuse(n, width, learn_weights)
        r = range(repeats)
        rf = range(self.fine_repeats)
        # top-down
        self.td4 = nn.ModuleList(F_(2) for _ in r)
        self.td3 = nn.ModuleList(F_(2) for _ in rf)
        self.td2 = nn.ModuleList(F_(2) for _ in rf) if p2_node else None
        # bottom-up; the same-level skip is the third input of the middle nodes
        self.bu3 = nn.ModuleList(F_(3 if level_skip else 2) for _ in rf) \
            if p2_node else None
        self.bu4 = nn.ModuleList(F_(3 if level_skip else 2) for _ in r)
        self.bu5 = nn.ModuleList(F_(2) for _ in r)
        self.down2 = nn.ModuleList(Conv(width, width, 3, 2) for _ in rf) \
            if p2_node else None
        self.down3 = nn.ModuleList(Conv(width, width, 3, 2) for _ in r)
        self.down4 = nn.ModuleList(Conv(width, width, 3, 2) for _ in r)

    def forward(self, feats):
        p3, p4, p5 = self.project(feats)
        p2 = self.lat_c2(feats[0]) if self.p2_node else None
        for i in range(self.fine_repeats):
            # the coarse half stops after `repeats` passes; the fine half keeps
            # going, which is the whole point of the asymmetry
            coarse = i < self.repeats
            t4 = self.td4[i]([p4, _upsample_to(p5, p4)]) if coarse else p4
            t3 = self.td3[i]([p3, _upsample_to(t4, p3)])
            if self.p2_node:
                o2 = self.td2[i]([p2, _upsample_to(t3, p2)])
                o3 = self.bu3[i](([p3, t3, self.down2[i](o2)] if self.level_skip
                                  else [t3, self.down2[i](o2)]))
                p2 = o2
            else:
                o3 = t3
            if coarse:
                o4 = self.bu4[i](([p4, t4, self.down3[i](o3)] if self.level_skip
                                  else [t4, self.down3[i](o3)]))
                o5 = self.bu5[i]([p5, self.down4[i](o4)])
                p4, p5 = o4, o5
            p3 = o3
        return [p3, p4, p5]


def _selftest():
    torch.manual_seed(0)
    ch = [96, 192, 384, 768]
    feats = [torch.randn(2, c, 256 // s, 256 // s)
             for c, s in zip(ch, (4, 8, 16, 32))]
    cfgs = [
        ("bifpn 复现 (r2, 权重, 跳连)", dict()),
        ("消融: repeats=1", dict(repeats=1)),
        ("消融: 固定均匀权重", dict(learn_weights=False)),
        ("消融: 去掉同层跳连", dict(level_skip=False)),
        ("我们的: + P2 节点", dict(p2_node=True)),
        ("我们的: P2 节点, r1", dict(p2_node=True, repeats=1)),
        ("我们的: 细层级多融合 r2/f4", dict(fine_repeats=4)),
        ("我们的: P2 + 细层级 r2/f4", dict(p2_node=True, fine_repeats=4)),
    ]
    for lab, kw in cfgs:
        m = BiFPNX(ch, width=96, **kw)
        out = m(feats)
        assert [o.shape[1] for o in out] == [96, 96, 96]
        assert [o.shape[-1] for o in out] == [32, 16, 8], [o.shape for o in out]
        n = sum(p.numel() for p in m.parameters() if p.requires_grad)
        print(f"[ok] {lab:<26} 可训练 {n/1e6:.3f}M")
    print("\n形状与参数量自检通过")


if __name__ == "__main__":
    _selftest()
