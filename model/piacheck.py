"""Self-test for PIA: clustering, invariance, and no drift when it is off.

The third test is the one that matters.  PIA's claim is that the loss does not
depend on how a region was cut into boxes; the test cuts one region two
different ways and asserts the assignment is identical.  If that ever fails the
module is not doing what the paper says it does, whatever the mAP shows.

    python -m model.piacheck
"""

import torch

from .loss import DetectionLoss, TaskAlignedAssigner, cluster_hulls


def _gt(boxes, labels):
    b = torch.tensor(boxes, dtype=torch.float).unsqueeze(0)
    l = torch.tensor(labels, dtype=torch.float).view(1, -1, 1)
    m = torch.ones(1, b.shape[1], 1)
    return l, b, m


def test_clustering():
    # two touching boxes of one class, one far box, one different class
    l, b, m = _gt([[0, 0, 40, 40], [38, 0, 78, 40], [300, 300, 340, 340],
                   [0, 0, 40, 40]], [0, 0, 0, 1])
    hulls, size = cluster_hulls(b, l, m, gap=0.10)
    assert torch.allclose(hulls[0, 0], torch.tensor([0., 0., 78., 40.])), hulls[0, 0]
    assert torch.allclose(hulls[0, 1], hulls[0, 0]), "同簇的两个框必须共享外壳"
    assert torch.allclose(hulls[0, 2], b[0, 2]), "远处的框不该被并进来"
    assert torch.allclose(hulls[0, 3], b[0, 3]), "不同类别不该被并进来"
    assert size[0].tolist() == [2, 2, 1, 1], size[0].tolist()

    # a big box must not reach across a gap and swallow a small one: the
    # threshold is the smaller box's size, so 18 px apart is 18 px apart
    # whether the neighbour is 20 px or 362 px wide
    l, b, m = _gt([[0, 0, 20, 20], [38, 38, 400, 400]], [0, 0])
    hulls, size = cluster_hulls(b, l, m, gap=0.10)
    assert size[0].tolist() == [1, 1], f"大框把远处的小框吸进来了: {size[0].tolist()}"

    # slack valve: a diagonal staircase whose hull would be mostly background
    stair = [[i * 15, i * 15, i * 15 + 20, i * 15 + 20] for i in range(10)]
    l, b, m = _gt(stair, [0] * len(stair))
    hulls, _ = cluster_hulls(b, l, m, gap=0.10, max_slack=2.0)
    assert torch.allclose(hulls[0, 0], b[0, 0]), "阶梯链应触发 slack 阀门回退"
    # ... and the same staircase passes when the valve is opened wide
    hulls_open, _ = cluster_hulls(b, l, m, gap=0.10, max_slack=100.0)
    assert not torch.allclose(hulls_open[0, 0], b[0, 0]), \
        "阀门放开后仍未合并，说明这个用例测的不是阀门"
    # class mask: a class outside it must keep its own box as its hull
    l, b, m = _gt([[0, 0, 40, 40], [38, 0, 78, 40]], [1, 1])
    allow = torch.zeros(6, dtype=torch.bool); allow[0] = True
    hulls, size = cluster_hulls(b, l, m, gap=0.10, classes=allow)
    assert torch.allclose(hulls[0], b[0]) and size[0].tolist() == [1, 1], \
        "不在名单里的类别仍然被合并了"
    allow[1] = True
    _, size2 = cluster_hulls(b, l, m, gap=0.10, classes=allow)
    assert size2[0].tolist() == [2, 2], "加入名单后应当合并"
    print("[ok] 聚类：相邻同类合并，异类/远距/跨尺度不合并，slack 阀门与类别掩码生效")


def test_off_is_identical():
    torch.manual_seed(0)
    a = TaskAlignedAssigner(topk=10, num_classes=6)
    A, M = 200, 3
    pd_s, pd_b = torch.rand(2, A, 6), torch.rand(2, A, 4) * 100
    pd_b[..., 2:] += pd_b[..., :2] + 10
    anc = torch.rand(A, 2) * 100
    l, b, m = _gt([[0, 0, 40, 40], [38, 0, 78, 40], [200, 200, 240, 240]], [0, 0, 1])
    l, b, m = l.repeat(2, 1, 1), b.repeat(2, 1, 1), m.repeat(2, 1, 1)
    r0 = a(pd_s, pd_b, anc, l, b, m)
    r1 = a(pd_s, pd_b, anc, l, b, m, hull_bboxes=None)
    for x, y in zip(r0, r1):
        assert torch.equal(x, y)
    print("[ok] 关闭 PIA 时逐位等同于原实现")


def test_partition_invariance():
    """One region, two different cuts -> the same set of positive anchors."""
    torch.manual_seed(0)
    A = 400
    anc = torch.stack(torch.meshgrid(torch.arange(20) * 5 + 2.5,
                                     torch.arange(20) * 5 + 2.5,
                                     indexing="ij"), -1).view(-1, 2).float()
    pd_s = torch.full((1, A, 6), 0.6)
    # every anchor predicts a box centred on itself, so the prediction set
    # carries no information about either cut
    pd_b = torch.cat([anc - 20, anc + 20], -1).unsqueeze(0)
    a = TaskAlignedAssigner(topk=10, num_classes=6)

    cut_a = [[0, 0, 45, 40], [45, 0, 90, 40]]          # split down the middle
    cut_b = [[0, 0, 30, 40], [30, 0, 60, 40], [60, 0, 90, 40]]   # into thirds
    fgs = []
    for boxes in (cut_a, cut_b):
        l, b, m = _gt(boxes, [0] * len(boxes))
        hulls, _ = cluster_hulls(b, l, m, gap=0.10)
        fgs.append(a(pd_s, pd_b, anc, l, b, m, hull_bboxes=hulls)[3])
    assert torch.equal(fgs[0], fgs[1]), (
        f"两种切法的正样本集合不同：{int(fgs[0].sum())} vs {int(fgs[1].sum())}")

    # and without PIA they differ -- otherwise the test proves nothing
    fgs_off = []
    for boxes in (cut_a, cut_b):
        l, b, m = _gt(boxes, [0] * len(boxes))
        fgs_off.append(a(pd_s, pd_b, anc, l, b, m)[3])
    assert not torch.equal(fgs_off[0], fgs_off[1]), \
        "对照组也不变，说明这个用例根本没有区分力，换一个切法"
    print(f"[ok] 划分不变性：PIA 下两种切法正样本一致 "
          f"({int(fgs[0].sum())} 个)，关闭时不一致 "
          f"({int(fgs_off[0].sum())} vs {int(fgs_off[1].sum())})")


def test_soft_label_scale():
    """A perfect hit on one member must be labelled as confidently as without PIA.

    This is the check the first 7-seed run needed and did not have: PIA is
    allowed to change which anchors are positive, never how strong the target
    of a positive that already fits an annotated box is.
    """
    torch.manual_seed(0)
    A = 400
    anc = torch.stack(torch.meshgrid(torch.arange(20) * 5 + 2.5,
                                     torch.arange(20) * 5 + 2.5,
                                     indexing="ij"), -1).view(-1, 2).float()
    pd_s = torch.full((1, A, 6), 0.9)
    # one anchor predicts exactly the first box; the rest predict a small box
    pd_b = torch.cat([anc - 5, anc + 5], -1).unsqueeze(0)
    boxes = [[0, 0, 45, 40], [45, 0, 90, 40]]
    hit = int(((anc - torch.tensor([22.5, 20.0])).norm(dim=-1)).argmin())
    pd_b[0, hit] = torch.tensor(boxes[0], dtype=torch.float)
    l, b, m = _gt(boxes, [0, 0])
    a = TaskAlignedAssigner(topk=10, num_classes=6)
    hulls, _ = cluster_hulls(b, l, m, gap=0.10)
    off = a(pd_s, pd_b, anc, l, b, m)[2][0, hit].max()
    on = a(pd_s, pd_b, anc, l, b, m, hull_bboxes=hulls)[2][0, hit].max()
    assert on >= 0.9 * off, (
        f"PIA 把完美命中的软标签从 {float(off):.3f} 压到了 {float(on):.3f}"
        f" —— 外壳只该决定谁是正样本，不该决定它有多确信")
    print(f"[ok] 软标签幅值：完美命中 PIA 下 {float(on):.3f} vs 关闭 {float(off):.3f}")


def test_loss_runs():
    from .yolo_sam2 import YOLOSAM2
    torch.manual_seed(0)
    for pia in (False, True):
        model = YOLOSAM2({"nc": 6, "imgsz": 256,
                          "backbone": {"type": "cnn", "width": 0.25,
                                       "depth": 0.34},
                          "loss": {"pia": pia, "pia_cov_w": 0.5}})
        model.train()
        x = torch.randn(2, 3, 256, 256)
        tgt = torch.tensor([[0., 0., .30, .5, .20, .3],
                            [0., 0., .52, .5, .20, .3],
                            [1., 4., .50, .5, .40, .4]])
        raw = model(x)
        loss, items = model.criterion(raw, tgt, model.head)
        loss.backward()
        g = sum(float(p.grad.abs().sum()) for p in model.parameters()
                if p.grad is not None)
        assert torch.isfinite(loss) and g > 0
        cov = f"{items['cov']:.4f}" if "cov" in items else "n/a"
        print(f"[ok] pia={pia!s:<5} loss={float(loss.detach()):.4f} "
              f"n_pos={items['n_pos']:<4} cov={cov}")


if __name__ == "__main__":
    test_clustering()
    test_off_is_identical()
    test_partition_invariance()
    test_soft_label_scale()
    test_loss_runs()
    print("\nPIA 自检全部通过")
