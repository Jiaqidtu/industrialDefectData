"""v3: the one architectural change that survived its own criterion.

`neckx.BiFPNX` — BiFPN with its three ingredients separable (same-level skip,
learnable fusion weights, repeats) plus two deformations of ours (a stride-4
node in the fusion graph, asymmetric depth on the fine half).  Registered as
`--neck bifpnx` through `model/neck.py`.

The other three modules that lived here — hierax (context-conditioned
adapters), domcal (domain calibration of frozen features) and dualprior (a
second frozen prior) — all failed their pre-registered criteria and now sit in
`.claude/归档代码/model_v3_废弃/`.  See `.claude/已归档的尝试.md` before
rebuilding any of them.
"""

from .neckx import BiFPNX, Fuse

__all__ = ["BiFPNX", "Fuse"]
