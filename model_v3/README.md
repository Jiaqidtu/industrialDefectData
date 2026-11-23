# model_v3 — 冻结基础模型路径的架构改动

只放新模块，训练/评测框架仍用 `model/`。通过 `--backbone hierax` 接入，
`model/` 与 `model_v2/` 一行未动。

## 出发点（都是实测，不是设想）

| 事实 | 数字 |
| --- | --- |
| 冻结 Hiera + 逐 stage adapter 打不过从零 CNN | 0.7380 对 0.7498 mAP50 (n=3, 640px) |
| adapter 容量/类型改动无效 | mlp→conv、ratio 4→2 均无变化 |
| 全量微调主干更差 | 0.3805 |

前两条合起来说明：**限制不在 adapter 能算多少**。所以 v3 改的是它们
**看得到什么**，以及**输入给它们的特征处在什么统计分布上**。

## 两个模块

### `xadapter` — 上下文条件化的 adapter

原来四个 adapter 各管各的：stride-4 的那个（唯一能覆盖细划痕与裂纹网络的
层级）没有任何语义信息，无法判断它下面的高频结构是缺陷还是轧制纹理。
Neck 修不了这件事，因为 neck 在主干之后，只能重组主干已经产出的东西。

做法：主干跑两遍。第一遍是**不插任何模块、无梯度的冻结预览**，产出
C2–C5；一个轻量自顶向下金字塔把它们变成逐 stage 的上下文图；第二遍带
adapter 跑，每个 adapter 由本层级的上下文做 FiLM 调制（逐通道 scale/shift）。

关键差别：调制发生在**主干内部**，stage 1 的计算在 stage 2–4 运行之前
就已经被 stage 4 的语义条件化了。

代价：一次额外的冻结前向，无梯度，无参数。

### `domcal` — 冻结特征的域校准

主干全程冻结且 eval，它施加的每一个统计量都来自 SA-1B。LayerNorm 本身
逐 token 归一化、不携带数据集统计量，但它学到的仿射携带，其下游的一切
也携带。钢材表面是低对比度灰度图，通道分布与自然照片相去甚远，于是
冻结特征到达时是偏心、偏尺度的，adapter 得先花容量把它掰回来。

做法：用目标域自己的逐通道均值/方差（running statistics，和 BatchNorm
一样）重新标准化冻结特征，再做可学习仿射。残差门 `alpha` 初值 0。

与 `--train-norm` 的区别：那个让主干自己的 LayerNorm 仿射可训练，
**改的是冻结模型**；这个不动主干，改的是它的输出。

## 公平性

两个模块都**零初始化**（`up` 权重为零、FiLM 为零、`alpha` 为零），
所以初始时与原主干**逐位等价**——自检里有 `drift < 1e-4` 的断言。
`--no-xadapter --no-domcal` 复现原架构。

## 用法

```bash
python -m model_v3.hierax          # 形状、参数量、恒等性、反传自检

python -m model.train --backbone hierax --variant tiny \
  --adapter-stages 1,2,3,4 --sam2-ckpt ~/sam2/checkpoints/sam2.1_hiera_tiny.pt \
  --data neu-det-3way --imgsz 256 --epochs 150 --name x_full
```

消融：`--no-xadapter` / `--no-domcal` 单独或同时关闭，四格。
