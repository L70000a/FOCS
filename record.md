# FCOS 学习记录

> 本文档记录 FCOS 论文学习过程中的提问与解答。
> 论文：[FCOS: Fully Convolutional One-Stage Object Detection (arXiv:1904.01355)](https://arxiv.org/abs/1904.01355)
> 代码：[tianzhi0549/FCOS](https://github.com/tianzhi0549/FCOS)

---

## Q1：把论文和代码下载下来，安装名为 FCOS 的 conda 环境

### 环境信息

- **硬件**：RTX 3090（Ampere, sm_86），CUDA 驱动 13.0
- **不能用原 INSTALL.md 的 CUDA 10.2**：CUDA 10.2 不支持 sm_86，跑不了 3090
- **目标版本**：Python 3.8 + PyTorch 1.10.1 + torchvision 0.11.2 + CUDA 11.3
  （社区验证过最稳的 FCOS 兼容组合，再新的 PyTorch 会因 maskrcnn-benchmark 的废弃 API 编译失败）

### 文件布局

```
/root/FCOS/
├── FCOS_paper.pdf        # 3.3M, 从 arXiv 下载
├── code/                 # git clone tianzhi0549/FCOS
└── record.md             # 本文档
```

### 安装步骤

```bash
# 1. 创建环境
source /root/miniconda3/etc/profile.d/conda.sh
conda create -n FCOS python=3.8 -y
conda activate FCOS

# 2. 装 PyTorch 1.10.1 + cu113（用 pip 比 conda 快很多）
pip install torch==1.10.1+cu113 torchvision==0.11.2+cu113 \
    --extra-index-url https://download.pytorch.org/whl/cu113

# 3. 装其他依赖
pip install ninja yacs cython matplotlib tqdm opencv-python \
    scikit-image ipython pycocotools

# 4. 编译 fcos_core._C C++/CUDA 扩展
cd /root/FCOS/code
export TORCH_CUDA_ARCH_LIST="8.6"
export FORCE_CUDA=1
python setup.py build develop --no-deps
```

### 源码兼容性修复

- `fcos_core/csrc/cuda/deform_conv_cuda.cu`：`AT_CHECK` → `TORCH_CHECK`
- `fcos_core/csrc/cuda/deform_pool_cuda.cu`：同上
- `setup.py`：`include_dirs` 改为绝对路径

### 验证结果

```
torch: 1.10.1+cu113
cuda available: True
device: NVIDIA GeForce RTX 3090
fcos_core._C ops sample: ['deform_conv_backward_input',
  'deform_conv_backward_parameters', 'deform_conv_forward',
  'deform_psroi_pooling_backward', 'deform_psroi_pooling_forward', 'ml_nms']
cfg OK, USE_FPN = False
```

完整算子：`nms`、`ml_nms`、`roi_align_forward/backward`、`roi_pool_forward/backward`、`sigmoid_focalloss`、`deform_conv_*` 全部就位。

---

## Q2：网络结构——从输入到输出的 forward 流程、维度、函数入口

### 顶层入口

`fcos_core/modeling/detector/generalized_rcnn.py:GeneralizedRCNN.forward`（第 30 行）。虽然名字叫 GeneralizedRCNN，但 FCOS 配置里 `RPN_ONLY=True`、`FCOS_ON=True`、`roi_heads=None`，所以它退化成「one-stage 检测器」：

```
images ──► backbone ──► FCOSModule(rpn) ──► (训练: losses) / (推理: detections)
```

输入 `images` 是一个 `ImageList`：`tensors: (N, 3, H, W)`，原图按 800/1333 短/长边规约 + padding 到 32 倍数。

---

### 1. Backbone：ResNet-50 + FPN（含 P6/P7）

**入口**：`build_backbone(cfg)` → `R-50-FPN-RETINANET` 注册函数，文件 `fcos_core/modeling/backbone/backbone.py:49`。

`features = self.backbone(images.tensors)` 返回一个 5 元 tuple `(P3, P4, P5, P6, P7)`，全部 256 通道。

| 层 | stride | 来源 | shape（输入 800×1024 为例） |
|---|---|---|---|
| C3 | 8 | ResNet stage3 | (N, 512, 100, 128) |
| C4 | 16 | ResNet stage4 | (N, 1024, 50, 64) |
| C5 | 32 | ResNet stage5 | (N, 2048, 25, 32) |
| **P3** | 8 | 1×1 conv(C3) + upsample(P4) | **(N, 256, 100, 128)** |
| **P4** | 16 | 1×1 conv(C4) + upsample(P5) | **(N, 256, 50, 64)** |
| **P5** | 32 | 1×1 conv(C5) | **(N, 256, 25, 32)** |
| **P6** | 64 | `LastLevelP6P7`: Conv2d(P5, 256, 3, s=2) | **(N, 256, 13, 16)** |
| **P7** | 128 | Conv2d(ReLU(P6), 256, 3, s=2) | **(N, 256, 7, 8)** |

注意配置里 `RETINANET.USE_C5: False`，所以 **P6 是从 P5 算的**（FCOS 的小改动，原 RetinaNet 从 C5 算）。

- FPN 主体：`fcos_core/modeling/backbone/fpn.py:FPN.forward` (line 7)
- P6/P7 模块：`fcos_core/modeling/backbone/fpn.py:LastLevelP6P7` (line 83)

---

### 2. FCOS Head：5 个 FPN 层共享权重的检测头

**入口**：`fcos_core/modeling/rpn/fcos/fcos.py:FCOSModule.forward`。

#### 2.1 共享 tower（4 层 3×3 conv + GN + ReLU）

对**每个** Pi（i=3..7）分别走两路 tower（参数共享，5 层不共享 Scale）：

```python
cls_tower  = Sequential(Conv3x3+GN+ReLU) × 4   # in=256, out=256
bbox_tower = Sequential(Conv3x3+GN+ReLU) × 4   # in=256, out=256
```

代码：`FCOSHead.__init__`（line 27-65）。注意 maskrcnn-benchmark 的 RPN 通常没有 GN，FCOS 加了。

#### 2.2 三个预测分支

对每个层 Pi（feature shape `(N, 256, Hi, Wi)`）输出：

| 分支 | 接在 | 输出 shape | 物理含义 |
|---|---|---|---|
| `cls_logits` | cls_tower | **(N, 80, Hi, Wi)** | 每个位置 80 类（COCO，不含背景）的 sigmoid logits |
| `bbox_pred` | bbox_tower → `Scale[i]` → exp 或 ReLU | **(N, 4, Hi, Wi)** | 每个位置 (l, t, r, b)：到框 4 边的距离 |
| `centerness` | cls_tower（默认）或 bbox_tower | **(N, 1, Hi, Wi)** | "中心度" $\sqrt{\frac{\min(l,r)}{\max(l,r)} \cdot \frac{\min(t,b)}{\max(t,b)}}$ |

代码：`FCOSHead.forward` (line 95-117)。

- `Scale[i]` 是 5 个可学习标量（每个 FPN 层一个），用来缩放回归值，因为不同层的 stride 差很大
- 默认 `bbox_pred = exp(scale * raw)`；若 `NORM_REG_TARGETS=True` 则用 `ReLU(scale * raw)`（V2 风格）
- `centerness` 默认从 cls_tower 出，新版本 `CENTERNESS_ON_REG=True` 则从 bbox_tower 出（论文 v2 改动）

输出三个 list，每个 len=5（对应 P3..P7）。

#### 2.3 计算 locations（每个 feature 点对应原图坐标）

`FCOSModule.compute_locations` (line 158-181)：每个 Pi 上的格点 `(x, y)` 映射回原图坐标 `(x*stride + stride//2, y*stride + stride//2)`，得到 `(Hi*Wi, 2)` 的张量。这是 FCOS "anchor-free" 的关键 —— 没有 anchor，只有点。

`FPN_STRIDES = [8, 16, 32, 64, 128]` 对应 P3..P7。

---

### 3. 训练分支：loss

**入口**：`fcos_core/modeling/rpn/fcos/loss.py:FCOSLossComputation.__call__`（由 `FCOSModule._forward_train` 调用）。

三个 loss：

| Loss | 算法 | 仅作用于 |
|---|---|---|
| `loss_cls` | **Sigmoid Focal Loss**（α=0.25, γ=2.0） | 全部点（正/负） |
| `loss_reg` | **IoU Loss / GIoU**（`IOU_LOSS_TYPE`） | 仅正样本 |
| `loss_centerness` | BCE | 仅正样本 |

正样本判定：点 `(x, y)` 落在某 GT 框内 **且** 该 GT 的最大边长在该 FPN 层的负责范围内（多尺度分配）。范围：

```
P3:[-1,  64],  P4:[64,128], P5:[128,256], P6:[256,512], P7:[512,INF]
```

新版本可选 `CENTER_SAMPLING_RADIUS > 0`（论文 v2 提的"center sampling"，只把靠中心的点当正样本，提点）。

---

### 4. 推理分支：post-processing

**入口**：`fcos_core/modeling/rpn/fcos/inference.py:FCOSPostProcessor`（由 `FCOSModule._forward_test` 调用）。

每层独立处理：

1. `cls_logits.sigmoid() * centerness.sigmoid()` → 得到最终置信度（centerness 起到抑制远离中心点低质量框的作用）
2. 阈值 `INFERENCE_TH=0.05` 过滤
3. 每层每图最多保留 `PRE_NMS_TOP_N=1000` 个
4. 由 `(l, t, r, b) + location(x, y)` 解码出框：
   ```
   x1 = x - l,  y1 = y - t,  x2 = x + r,  y2 = y + b
   ```
5. 5 层 concat 后跨类 NMS（`NMS_TH=0.6`），每图最多保留 `FPN_POST_NMS_TOP_N=100` 个 → 返回 `BoxList` per image

---

### 一张数据流图

```
ImageList(N,3,800,1024)
        │
        ▼
   ResNet-50  ──► C3(N,512,100,128) C4(N,1024,50,64) C5(N,2048,25,32)
        │             │                   │                  │
        │             ▼                   ▼                  ▼
        └────►   FPN: 1×1 + top-down + 3×3 smooth
                      │                   │                  │
                  P3(N,256,100,128) P4(N,256,50,64) P5(N,256,25,32)
                                                              │
                                                  Conv3×3,s=2 ▼
                                                       P6(N,256,13,16)
                                                              │  ReLU+Conv3×3,s=2
                                                              ▼
                                                       P7(N,256,7,8)

每个 Pi ──► cls_tower(4×Conv+GN+ReLU)  ──► cls_logits  : (N,80,Hi,Wi)
       │                                ╲─► centerness : (N,1, Hi,Wi)
       └─► bbox_tower(4×Conv+GN+ReLU) ──► Scale_i·exp ─► bbox_pred  : (N,4, Hi,Wi)

5层输出 + locations(每层 Hi*Wi 个原图坐标)
        │
        ├── 训练 ──► FCOSLossComputation ──► {loss_cls, loss_reg, loss_centerness}
        └── 推理 ──► FCOSPostProcessor   ──► list[BoxList]   每图 ≤100 框
```

---

### 关键函数入口速查表

| 阶段 | 文件:行 | 入口 |
|---|---|---|
| 顶层 forward | `modeling/detector/generalized_rcnn.py:30` | `GeneralizedRCNN.forward` |
| FPN | `modeling/backbone/fpn.py:7` | `FPN.forward` |
| P6/P7 | `modeling/backbone/fpn.py:83` | `LastLevelP6P7.forward` |
| FCOS 模块 | `modeling/rpn/fcos/fcos.py:135` | `FCOSModule.forward` |
| FCOS Head | `modeling/rpn/fcos/fcos.py:95` | `FCOSHead.forward` |
| Locations | `modeling/rpn/fcos/fcos.py:158` | `compute_locations` |
| Loss | `modeling/rpn/fcos/loss.py` | `FCOSLossComputation.__call__` |
| Post-process | `modeling/rpn/fcos/inference.py` | `FCOSPostProcessor.forward` |
| Config | `fcos_core/config/defaults.py:289` | `_C.MODEL.FCOS.*` |

---

## Q3：详细讲一下论文第三章的内容

第三章是 FCOS 的核心方法部分，分三小节：
- 3.1 全卷积单阶段检测器（per-pixel 预测重写）
- 3.2 用 FPN 的多级预测（解决召回 & 歧义）
- 3.3 Center-ness 分支（抑制低质量框）

### 3.1 Fully Convolutional One-Stage Object Detector

#### 符号与基本设定

- $F_i \in \mathbb{R}^{H \times W \times C}$：backbone 第 $i$ 层 feature map，到该层的总 stride 为 $s$
- GT 框集合 $\{B_i\}$，每个框 $B_i = (x_0^{(i)}, y_0^{(i)}, x_1^{(i)}, y_1^{(i)}, c^{(i)}) \in \mathbb{R}^4 \times \{1,\dots,C\}$
- COCO 上 $C = 80$

#### 关键设计 1：feature 上的点 → 原图坐标

feature 上位置 $(x, y)$ 映射回原图：
$$
\left(\left\lfloor \tfrac{s}{2} \right\rfloor + xs,\ \left\lfloor \tfrac{s}{2} \right\rfloor + ys\right)
$$
也就是该 feature 格点对应感受野的中心位置。**这就是 `compute_locations_per_level` 的实现**（fcos.py:174）。

#### 关键设计 2：每个点本身就是训练样本（不是 anchor）

- anchor-based：把"该 location 上铺的若干 anchor"当训练样本，每个 anchor 跟 GT 算 IoU 决定正负
- **FCOS：location 本身就是样本**。落进 GT 框就是正样本，类标签 = 该 GT 框的类，否则负样本 $c^* = 0$

这相当于把检测当成语义分割来做。

#### 关键设计 3：回归目标 $(l^*, t^*, r^*, b^*)$

正样本回归"到 4 条边的距离"，而不是回归框的中心/宽高：

$$
l^* = x - x_0^{(i)},\quad t^* = y - y_0^{(i)},\quad r^* = x_1^{(i)} - x,\quad b^* = y_1^{(i)} - y \tag{1}
$$

好处：
1. 4 个值都是正数 → 网络输出用 $\exp(\cdot)$ 自然映射到 $(0,\infty)$
2. **几乎所有落进 GT 框的点都能参与回归**（不像 anchor 只有 IoU 高的少数 anchor 当正样本）——这是 FCOS 性能好的关键原因之一

#### 歧义点处理

一个点同时落进多个 GT 框：选**面积最小**的那个作为目标。FPN 多级预测后，这种歧义占比从 23.16% 降到 7.14%（Table 2）。

#### 网络输出

每个 feature 点产出：
- 80 维分类向量 $\mathbf{p}$（80 个 sigmoid 二分类器，不是 softmax）
- 4 维回归向量 $\mathbf{t} = (l, t, r, b)$

head 结构：每个 FPN 层后接 4 个 `Conv3×3+GN+ReLU`，然后分两路出 cls 和 reg（→ `cls_tower` / `bbox_tower`）。

**输出变量数是 anchor-based 的 1/9**（RetinaNet 每点 9 个 anchor）。

#### Loss

$$
L(\{\mathbf{p}_{x,y}\}, \{\mathbf{t}_{x,y}\}) = \frac{1}{N_{\text{pos}}}\sum_{x,y} L_{\text{cls}}(\mathbf{p}_{x,y}, c^*_{x,y}) + \frac{\lambda}{N_{\text{pos}}}\sum_{x,y} \mathbb{1}_{\{c^*_{x,y} > 0\}} L_{\text{reg}}(\mathbf{t}_{x,y}, \mathbf{t}^*_{x,y}) \tag{2}
$$

- $L_{\text{cls}}$：**focal loss**（α=0.25, γ=2.0），作用于所有点
- $L_{\text{reg}}$：**IoU loss**（UnitBox），仅正样本
- $\lambda = 1$

#### 推理

1. 取分类分数 $p_{x,y} > 0.05$ 的点
2. 用公式 (1) 反解：$x_1 = x + r$、$y_1 = y + b$、$x_0 = x - l$、$y_0 = y - t$
3. NMS

---

### 3.2 Multi-level Prediction with FPN for FCOS

#### 问题 1：大 stride 导致召回率低？

担心：CNN 最终 feature 上没点落进小物体 GT 框，FCOS 就完全无法召回。

**论文反驳**（Table 1）：

| Method | w/ FPN | Low-quality matches | BPR (%) |
|---|---|---|---|
| RetinaNet | ✓ | None (IoU≥0.5) | 86.82 |
| RetinaNet | ✓ | ≥ 0.4 | 90.92 |
| RetinaNet | ✓ | All | 99.23 |
| **FCOS** |   | - | **95.55** |
| **FCOS** | ✓ | - | **98.40** |

单层 FCOS 就比 RetinaNet 官方配置高，加 FPN 后达 98.40，逼近上限。**BPR 不是问题**。

#### 问题 2：GT 框重叠歧义

**解决：把不同 size 的物体分到不同 FPN 层**——同一层内重叠物体 size 接近、概率低；不同 size 物体分到不同层，互不干扰。

#### FPN 结构（与 RetinaNet 不同的小改动）

- 用 $\{P_3, P_4, P_5, P_6, P_7\}$ 五层
- $P_3, P_4, P_5$ 由 $C_3, C_4, C_5$ 经 1×1 conv + top-down 得到
- **$P_6$ 由 $P_5$ 卷一刀（stride=2）得到**（RetinaNet 是从 $C_5$ 算的）
- $P_7$ 从 $P_6$ 再卷一刀
- 五层 stride 依次为 **8, 16, 32, 64, 128**

#### 多尺度分配规则（关键）

直接**限制每层能回归的距离范围**。对每个点计算 $(l^*, t^*, r^*, b^*)$ 后：

- 若 $\max(l^*, t^*, r^*, b^*) > m_i$ **或** $\max(l^*, t^*, r^*, b^*) < m_{i-1}$，设为**负样本**
- $m_2, m_3, m_4, m_5, m_6, m_7 = 0,\ 64,\ 128,\ 256,\ 512,\ \infty$

| 层 | 负责的"最大边距离"范围 | 直观对应物体规模 |
|---|---|---|
| P3 | (0, 64] | 小物体 |
| P4 | (64, 128] | 中等 |
| P5 | (128, 256] | 中大 |
| P6 | (256, 512] | 大 |
| P7 | (512, ∞) | 超大 |

⚠️ 用的是"**到 4 边的最大距离**"而非"框边长"——同一个框的中心点和角落点可能分到不同层。

#### Heads 共享 + 可学习 scale

5 层**共享 head 参数**，但每层负责的距离范围差别很大，所以引入**可学习标量 $s_i$**，回归输出变成 $\exp(s_i x)$——每层一个独立的 $s_i$。对应代码：

```python
self.scales = nn.ModuleList([Scale(init_value=1.0) for _ in range(5)])
```

---

### 3.3 Center-ness for FCOS

#### 动机

加完 FPN 后跟 anchor-based 仍有 gap。论文发现：**远离物体中心的点**虽被当正样本训练，但回归出来的框不准——产生大量低质量框污染 NMS。

#### 解决：head 上并行加一个单层分支

在 head 上**并行加 center-ness 分支**（与 classification 分支并列），预测中心度。

#### Center-ness 定义

对正样本点的回归目标 $(l^*, t^*, r^*, b^*)$：

$$
\text{centerness}^* = \sqrt{\frac{\min(l^*, r^*)}{\max(l^*, r^*)} \cdot \frac{\min(t^*, b^*)}{\max(t^*, b^*)}} \tag{3}
$$

性质：
- 点在物体中心：$l^*=r^*$、$t^*=b^*$，centerness = 1
- 点靠框边缘：centerness → 0
- 取 sqrt 是**减缓衰减**
- 值域 [0, 1] → 用 **BCE loss** 训练

#### 推理用法

最终排序得分：
$$
\text{score}_{\text{final}} = p_{x,y} \times \text{centerness}_{x,y}
$$

低 centerness 点的分数被压低，NMS 时被高质量框压掉。**不引入新超参**。

#### 论文脚注补充

最初放在 cls 分支上；投稿后发现放在 **regression 分支** 上更好（更直觉，centerness 描述的是回归质量）。FCOS v2 把它移到 reg tower：

```python
if self.centerness_on_reg:
    centerness.append(self.centerness(box_tower))  # v2
else:
    centerness.append(self.centerness(cls_tower))  # v1
```

#### 备选：center sampling

只把**框中心一小块区域**的点当正样本（引入"中心区域半径"超参）。论文实验显示两者结合效果最好——对应代码里的 `CENTER_SAMPLING_RADIUS`。

---

### 3.1–3.3 整体逻辑串联

```
3.1: 把检测改写成 "per-pixel 预测"  → 简单、统一、参数省 9 倍
   但有两个潜在问题:
       (a) 小物体在大 stride feature 上没点 → 召回低?
       (b) GT 重叠时点该回归谁?

3.2: 用 FPN 多级预测 + 距离范围分层
        (a) 实测 BPR 高 (98.4%)，不输 RetinaNet
        (b) 不同 size 分到不同层，歧义降到 3.75%

3.3: 加 center-ness 分支
        进一步压制 "在框内但远离中心" 点产生的低质量框
        score *= centerness → NMS 时被高质量框压掉

→ 最终在 COCO 拿到 44.7% AP，超过同期 anchor-based 方法
```

### 论文公式 ↔ 代码对照

| 论文章节 | 论文公式/概念 | 代码位置 |
|---|---|---|
| 3.1 反解坐标 | feature 点 → 原图 | `fcos.py:compute_locations_per_level` |
| 3.1 距离回归 (1) | $(l^*,t^*,r^*,b^*)$ | `loss.py:compute_targets_for_locations` |
| 3.1 损失 (2) | focal + IoU | `loss.py:FCOSLossComputation.__call__` |
| 3.2 FPN | P3–P7 | `backbone/fpn.py + LastLevelP6P7` |
| 3.2 距离范围分层 | $m_i$ 阈值 | `loss.py: object_sizes_of_interest` |
| 3.2 可学习 scale | $\exp(s_i x)$ | `fcos.py:Scale` + `self.scales` |
| 3.3 centerness (3) | sqrt 的几何均值 | `loss.py:compute_centerness_targets` |
| 3.3 score 乘法 | 推理排序 | `inference.py: scores * centerness` |

---

## Q4：举一个数学实例，feature 上的点是怎么得到原图坐标的

### 设定

- 输入图像（padding 后）：**800 × 1024** (H × W)
- 看 **P3**，stride = 8
- P3 feature map 尺寸：$H/s = 800/8 = 100$，$W/s = 1024/8 = 128$
- 即 P3 shape = `(N, 256, 100, 128)`，共 **12800 个格点**

### 公式

代码里对每个 feature 格点 `(x_f, y_f)` 的映射：

```python
orig_x = x_f * stride + stride // 2
orig_y = y_f * stride + stride // 2
```

对 stride=8 来说 `stride // 2 = 4`：

$$
\text{orig\_x} = 8 x_f + 4, \quad \text{orig\_y} = 8 y_f + 4
$$

### 直观理解：每个 feature 格点 "代表" 原图的一个 8×8 patch

```
原图 (1024 宽, 800 高):
┌──┬──┬──┬──┬──┬──┬─ … ─┬──┐
│0 │1 │2 │3 │4 │5 │     │127│  ← feature x 索引 (P3, 共128列)
├──┼──┼──┼──┼──┼──┼─ … ─┼──┤
│  │  │  │  │  │  │     │   │
└──┴──┴──┴──┴──┴──┴─ … ─┴──┘
  ↑  ↑
 8px 8px

每个 cell = 原图 8×8 像素块
cell (x_f, y_f) 覆盖原图  [8 x_f, 8 x_f + 7] × [8 y_f, 8 y_f + 7]
中心点取  (8 x_f + 4, 8 y_f + 4)   ← stride//2 = 4 offset
```

### 几个具体格点

| feature 索引 $(x_f, y_f)$ | 原图坐标 $(8 x_f + 4,\ 8 y_f + 4)$ | 含义 |
|---|---|---|
| (0, 0) | **(4, 4)** | 左上角第一个格点，对应原图 [0,7]×[0,7] 块的中心 |
| (1, 0) | (12, 4) | 向右移一格 = 原图右移 8 像素 |
| (0, 1) | (4, 12) | 向下移一格 = 原图下移 8 像素 |
| (3, 2) | **(28, 20)** | 对应原图 [24,31]×[16,23] 块的中心 |
| (50, 40) | (404, 324) | 大约图像中部 |
| (127, 99) | (1020, 796) | 右下角最后一个格点 |

### 为什么加 `stride // 2` offset

把感受野中心对齐。不加的话 feature (0,0) 直接映射到原图 (0,0)——那是 8×8 块的**角**而不是中心，会让位置编码有半个 cell 的系统性偏差。

### 跨 FPN 层对比同一 feature 索引

同一个索引 `(x_f, y_f) = (3, 2)` 在不同层得到的原图坐标完全不同：

| 层 | stride | $\text{orig\_x}$ | $\text{orig\_y}$ | 原图坐标 |
|---|---|---|---|---|
| P3 |   8 | 3·8 + 4   = 28  | 2·8 + 4   = 20  | (28, 20) |
| P4 |  16 | 3·16 + 8  = 56  | 2·16 + 8  = 40  | (56, 40) |
| P5 |  32 | 3·32 + 16 = 112 | 2·32 + 16 = 80  | (112, 80) |
| P6 |  64 | 3·64 + 32 = 224 | 2·64 + 32 = 160 | (224, 160) |
| P7 | 128 | 3·128 + 64= 448 | 2·128 + 64= 320 | (448, 320) |

→ 越深的层每个格点覆盖原图越大；P7 上的 (3,2) 已经覆盖 128×128 = 16384 像素。

### 代码验证

```python
import torch

def compute_locations_per_level(h, w, stride, device='cpu'):
    shifts_x = torch.arange(0, w * stride, step=stride,
                            dtype=torch.float32, device=device)
    shifts_y = torch.arange(0, h * stride, step=stride,
                            dtype=torch.float32, device=device)
    shift_y, shift_x = torch.meshgrid(shifts_y, shifts_x)
    shift_x = shift_x.reshape(-1)
    shift_y = shift_y.reshape(-1)
    locations = torch.stack((shift_x, shift_y), dim=1) + stride // 2
    return locations

locs = compute_locations_per_level(h=100, w=128, stride=8)
print(locs.shape)          # torch.Size([12800, 2])
print(locs[0])             # tensor([4., 4.])              ← (0,0)
print(locs[3])             # tensor([28., 4.])             ← (3,0)
print(locs[2*128 + 3])     # tensor([28., 20.])            ← (3,2) ✓
print(locs[-1])            # tensor([1020., 796.])         ← (127,99)
```

### 为什么要算这个原图坐标

FCOS 的回归目标是该点到 4 条 GT 框边的距离：

$$
l^* = \text{orig\_x} - x_0,\quad t^* = \text{orig\_y} - y_0,\quad r^* = x_1 - \text{orig\_x},\quad b^* = y_1 - \text{orig\_y}
$$

GT 框 $(x_0, y_0, x_1, y_1)$ 是**原图坐标系**下的，所以必须先把 feature 格点搬回原图坐标系才能算距离。

### 完整例子：一个 GT 框 + 回归目标

假设原图里有个 GT 框：$(x_0, y_0, x_1, y_1) = (20, 10, 60, 50)$。

P3 上 feature 索引 (3, 2) 映射到原图 (28, 20)。落进了这个 GT 框（20≤28≤60, 10≤20≤50），所以它是**正样本**。

回归目标：

$$
\begin{aligned}
l^* &= 28 - 20 = 8 \\
t^* &= 20 - 10 = 10 \\
r^* &= 60 - 28 = 32 \\
b^* &= 50 - 20 = 30
\end{aligned}
$$

$\max(l^*, t^*, r^*, b^*) = 32$，落在 P3 的距离范围 $(0, 64]$ 内 → **由 P3 负责**，分层正确。

centerness 目标：

$$
c^* = \sqrt{\frac{\min(8,32)}{\max(8,32)} \cdot \frac{\min(10,30)}{\max(10,30)}} = \sqrt{\tfrac{8}{32} \cdot \tfrac{10}{30}} = \sqrt{\tfrac{1}{12}} \approx 0.289
$$

这个点离框中心 (40, 30) 比较远（离左/上边比右/下边近得多），所以 centerness 比较低，推理时分数会被压制。

---

## Q5：5 个 FPN 共享 Head，每个 FPN 的维度不一样，怎么共享？

### 核心答案

**"共享 head" = 共享 head 里的卷积参数（权重），不是共享中间 feature map。**

5 个 FPN 层是各自走一遍同一套 conv 模块——同一套参数被调用 5 次。就像用同一把尺子量 5 张大小不同的桌子，尺子（参数）一样，量出来的数（feature）每张都不同。

### 为什么 conv 不在乎空间尺寸

`nn.Conv2d` 的权重形状：

```python
nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3)
# 权重 shape: (out_C, in_C, kH, kW) = (256, 256, 3, 3)
```

**权重形状里没有 H 和 W**。卷积是 sliding window：3×3 的窗在 feature 上每个位置乘加一次。窗口走 100×128 次还是 7×8 次，**用的都是同一组 3×3 权重**。

所以一个 `Conv2d(256, 256, 3)`：
- 输入 P3 `(N, 256, 100, 128)` → 输出 `(N, 256, 100, 128)` ✓
- 输入 P7 `(N, 256, 7, 8)`     → 输出 `(N, 256, 7, 8)`   ✓

**只要通道数 256 对得上，空间尺寸任意。**

### FPN 必须把 5 层都变成 256 通道

| 层 | 通道（FPN 前）| 通道（FPN 后）|
|---|---|---|
| C3 | 512  | **P3: 256** |
| C4 | 1024 | **P4: 256** |
| C5 | 2048 | **P5: 256** |
| -  |  -   | **P6: 256** |
| -  |  -   | **P7: 256** |

FPN 用 1×1 conv 把所有层映射到 **256 通道**（`BACKBONE_OUT_CHANNELS=256`）——**为了让 head 能共享**。如果 P3 是 512、P7 是 256，head 第一个 Conv2d 没法同时接两者。

### 代码验证

```python
# fcos.py:FCOSHead.__init__
# 各只定义一份
self.add_module('cls_tower', nn.Sequential(*cls_tower))    # 1 个
self.add_module('bbox_tower', nn.Sequential(*bbox_tower))  # 1 个
self.cls_logits = nn.Conv2d(in_channels, num_classes, 3)   # 1 个
self.bbox_pred  = nn.Conv2d(in_channels, 4, 3)             # 1 个
self.centerness = nn.Conv2d(in_channels, 1, 3)             # 1 个

# fcos.py:FCOSHead.forward
def forward(self, x):                      # x = [P3, P4, P5, P6, P7]
    logits, bbox_reg, centerness = [], [], []
    for l, feature in enumerate(x):        # 循环 5 次
        cls_tower = self.cls_tower(feature)    # 同一个 cls_tower
        box_tower = self.bbox_tower(feature)   # 同一个 bbox_tower
        logits.append(self.cls_logits(cls_tower))      # 同一个 conv
        centerness.append(self.centerness(cls_tower))  # 同一个 conv
        bbox_pred = self.scales[l](self.bbox_pred(box_tower))  # scale 是独立的!
        bbox_reg.append(torch.exp(bbox_pred))
    return logits, bbox_reg, centerness
```

要点：
- 5 个模块各**只定义一份**
- `for` 循环里对 P3..P7 各调用一次——**同一组参数复用 5 次**
- `optimizer.step()` 时 5 次 forward 产生的梯度会**累加到同一组参数上**，相当于"被 5 个尺度同时训练"
- 输出 `logits`、`bbox_reg`、`centerness` 是 5 元素 list，每个 H×W 不同

### 数值示例（cls_logits, 输出 80 通道）

| 输入 | shape | 经过 head | 输出 shape |
|---|---|---|---|
| P3 | (N, 256, 100, 128) | 同一套 head | (N, 80, 100, 128) |
| P4 | (N, 256, 50, 64)   | 同一套 head | (N, 80, 50, 64) |
| P5 | (N, 256, 25, 32)   | 同一套 head | (N, 80, 25, 32) |
| P6 | (N, 256, 13, 16)   | 同一套 head | (N, 80, 13, 16) |
| P7 | (N, 256, 7, 8)     | 同一套 head | (N, 80, 7, 8) |

同一组卷积权重处理 5 种不同 H×W，因为卷积只看通道。

### 唯一**不共享**的：`Scale`

```python
self.scales = nn.ModuleList([Scale(init_value=1.0) for _ in range(5)])
```

`Scale` 是可学习标量 $s_i$，回归输出变成 $\exp(s_i \cdot \text{raw})$。

**为什么这个不能共享？** 5 层负责的距离范围差太多：
- P3 要回归 $(0, 64]$
- P7 要回归 $(512, \infty)$

如果用同一个 exp 输出，P3 和 P7 的 raw 数值得相差 8 倍，但前 4 层 conv 已完全共享，没法产生这么大差异。让每层一个独立 $s_i$ 自适应调节 exp 的"基数"，是最小代价的解决方案。

论文 3.2 末尾原话："*instead of using the standard exp(x), we make use of exp($s_i x$) with a trainable scalar $s_i$ to automatically adjust the base of the exponential function for feature level $P_i$.*"

### 为什么要共享？两个理由

1. **参数效率**：head 是 4 层 conv（每层 256×256×3×3 ≈ 590K 参数），5 层都不共享会多出 5 倍参数
2. **正则化 / 泛化**：每个尺度训练同一组检测算子，迫使学到"尺度不变的检测规则"——论文实验显示这反而**提点**（不只是省参数）

### 一句话总结

> **共享的是参数（同一组 conv weight 被 5 次调用），不共享的是中间 feature（每层 H×W 不同所以输出形状不同）；唯一独立的"小尾巴"是每层各自的 `Scale` 标量，用来适配 5 个尺度不同的回归距离范围。**

---

## Q6：Head 结构就是 Conv3x3+GN+ReLU 重复 4 遍？一共多少学习参数？

实测：**Head 共 4,920,666 ≈ 4.92M 参数**。

### Head 完整结构（不只 3 层重复 4 遍）

```
FCOSHead
├── cls_tower:   [Conv3x3+GN+ReLU] × 4   (4 个 block，共 12 层)
├── bbox_tower:  [Conv3x3+GN+ReLU] × 4   (4 个 block，共 12 层)
├── cls_logits:  Conv3x3 → 80 通道       ← 分类输出
├── bbox_pred:   Conv3x3 →  4 通道       ← 回归输出
├── centerness:  Conv3x3 →  1 通道       ← 中心度输出
└── scales:      ModuleList[Scale × 5]   ← 每层一个可学习标量
```

要点：
- **tower 部分** 确实是 `Conv3x3 + GN + ReLU` 重复 4 遍——但 **cls 和 bbox 各有一套**，是**两套独立的 tower**（参数不共享）
- tower 之后还有 **3 个 1 层的预测 conv**（cls / bbox / centerness）
- 加上 5 个 `Scale` 标量

### 一个 Block 的参数

每个 `Conv3x3+GN+ReLU` block：

| 组件 | 公式 | 参数数 |
|---|---|---|
| Conv2d(256→256, k=3, bias=True) | 256·256·3·3 + 256 | 589,824 + 256 = **590,080** |
| GroupNorm(32 groups, 256 ch) | 256 (γ) + 256 (β) | **512** |
| ReLU | 无参数 | **0** |
| **每 block 小计** |  | **590,592** |

每个 tower 4 个 block：4 × 590,592 = **2,362,368**

### 总参数表

| 模块 | 参数数 | 占比 |
|---|---|---|
| `cls_tower` (4 × Conv+GN+ReLU) | 2,362,368 | 48.0% |
| `bbox_tower` (4 × Conv+GN+ReLU) | 2,362,368 | 48.0% |
| `cls_logits` (256 → 80) | 184,400 | 3.7% |
| `bbox_pred` (256 → 4) | 9,220 | 0.2% |
| `centerness` (256 → 1) | 2,305 | 0.05% |
| `scales` (5 个 Scale) | 5 | ~0% |
| **TOTAL** | **4,920,666** | 100% |

### 几个观察

#### 1. tower 占了 96%

两个 tower 加起来 472 万参数，是 head 的绝对大头。三个预测 conv 加起来才 19.6 万。

#### 2. `cls_logits` 比 `bbox_pred` 大 20 倍

因为前者输出 80 通道（80 类），后者只输出 4 通道。这也是 anchor-free 节省的地方：anchor-based 每点要预测 80×9 = 720 个分类 logit，FCOS 只要 80。

#### 3. 这 4.92M 是**整个网络共用**的

因为 5 个 FPN 层共享这套 head，不会再乘 5。如果每层独立 head 要 ≈ 25M。

#### 4. `Scale` 真的就是一个标量

```python
class Scale(nn.Module):
    def __init__(self, init_value=1.0):
        super().__init__()
        self.scale = nn.Parameter(torch.FloatTensor([init_value]))
    def forward(self, input):
        return input * self.scale
```

每个 `Scale` 就 1 个 float，5 个加起来才 5 个参数——但作用关键（让每层自适应 exp 的输出范围）。

#### 5. 跟 backbone 比 head 很小

| 模块 | 参数数 |
|---|---|
| ResNet-50 backbone | ~25.6M |
| FPN | ~3.3M |
| **FCOS Head** | **~4.92M** |
| **整个 R-50-FCOS** | **~32M** |

Head 只占整个检测器的 ~15%。**FCOS 的"轻"主要在每点只预测 1 套（不是 9 套 anchor），不是在 head 结构本身。**

### 跟 RetinaNet 对比

RetinaNet head 跟 FCOS 几乎一样（4 层 conv + GN tower × 2 + 预测 conv），但：

| | FCOS | RetinaNet |
|---|---|---|
| `cls_logits` 输出 | 80 通道 | 80 × 9 = **720** 通道 |
| `bbox_pred` 输出 | 4 通道 | 4 × 9 = **36** 通道 |
| centerness | 1 通道 | 无 |
| Scale | 5 个标量 | 无 |

→ RetinaNet 预测层参数 = (256·720+720) + (256·36+36) = ~1.93M
→ FCOS 预测层参数 = 184,400 + 9,220 + 2,305 = ~0.20M

光预测层就少了 **9 倍**（论文 3.1 末尾说"9× fewer network output variables"指的就是这个）。

### 验证脚本

```python
import sys
sys.path.insert(0, '/root/FCOS/code')
from fcos_core.config import cfg
from fcos_core.modeling.rpn.fcos.fcos import FCOSHead

cfg.merge_from_file('/root/FCOS/code/configs/fcos/fcos_R_50_FPN_1x.yaml')
head = FCOSHead(cfg, in_channels=256)

total = sum(p.numel() for p in head.parameters())
print(f'Head total params: {total:,}')   # 4,920,666
```

---

## Q7：Loss 设计中只有 Lcls 和 Lreg，centerness 怎么训练？最后怎么起作用？

### TL;DR

- 论文 Eq.(2) 是 3.1 写的"原始版"。3.3 节加了一句"**The loss is added to the loss function Eq. (2).**"——但没重写完整公式
- 真实完整 loss 是 **3 项**：$L = L_{\text{cls}} + L_{\text{reg}} + L_{\text{centerness}}$
- centerness 用 **BCE loss**，**只在正样本上算**
- 推理时：$\text{final\_score} = p_{\text{cls}} \times p_{\text{centerness}}$，排序时再开根号

---

### 1. centerness 是怎么训练的

#### Loss 函数：BCE with Logits

`loss.py:53`：

```python
self.centerness_loss_func = nn.BCEWithLogitsLoss(reduction="sum")
```

`BCEWithLogitsLoss` = 内部先 sigmoid 再算二元交叉熵。网络输出的是 **logit**（未过 sigmoid），target 是 [0, 1] 的实数。

⚠️ 跟分类不一样：分类 target 是 0/1 离散标签；centerness target 是 [0, 1] **连续值**。BCE 数学上能处理连续 target（"soft label"）：

$$
\text{BCE}(p, y) = -y \log(\sigma(p)) - (1-y) \log(1 - \sigma(p)), \quad y \in [0, 1]
$$

#### Target 怎么算（公式 (3)）

`loss.py:201-206`：

```python
def compute_centerness_targets(self, reg_targets):
    left_right = reg_targets[:, [0, 2]]   # (l*, r*)
    top_bottom = reg_targets[:, [1, 3]]   # (t*, b*)
    centerness = (left_right.min(dim=-1)[0] / left_right.max(dim=-1)[0]) * \
                 (top_bottom.min(dim=-1)[0] / top_bottom.max(dim=-1)[0])
    return torch.sqrt(centerness)
```

直接对应论文公式 (3)：

$$
c^* = \sqrt{\frac{\min(l^*, r^*)}{\max(l^*, r^*)} \cdot \frac{\min(t^*, b^*)}{\max(t^*, b^*)}}
$$

target **从 GT 框算出来**（不需要额外标注）——centerness 是 self-supervised 信号：回归目标确定后 centerness target 就跟着确定。

#### 关键：只算正样本

`loss.py:248`：

```python
centerness_flatten = centerness_flatten[pos_inds]   # 只留正样本
```

为什么？
- 负样本（点在 GT 框外）没有"距框边距离"概念，centerness 无意义
- 全部点算 BCE 会被海量负样本主导
- 同样，$L_{\text{reg}}$ 也只算正样本——对称设计

#### 损失数值化例子

承接 Q4：正样本点 (28, 20)，$(l^*, t^*, r^*, b^*) = (8, 10, 32, 30)$。

target：

$$
c^* = \sqrt{\tfrac{8}{32} \cdot \tfrac{10}{30}} = \sqrt{\tfrac{1}{12}} \approx 0.289
$$

假设网络该点输出的 centerness logit = $-1.5$，$\sigma(-1.5) \approx 0.182$：

$$
\text{loss} = -0.289 \cdot \log(0.182) - 0.711 \cdot \log(0.818) \approx 0.636
$$

累加（reduction='sum'）后除以正样本数归一化。

#### 完整训练流程

`fcos.py:147-156`：

```python
def _forward_train(self, locations, box_cls, box_regression, centerness, targets):
    loss_box_cls, loss_box_reg, loss_centerness = self.loss_evaluator(...)
    losses = {
        "loss_cls": loss_box_cls,
        "loss_reg": loss_box_reg,
        "loss_centerness": loss_centerness   # ← 第三项
    }
    return None, losses
```

外层训练 loop 把 dict 里所有 loss **直接相加**：

$$
L_{\text{total}} = L_{\text{cls}} + L_{\text{reg}} + L_{\text{centerness}}
$$

3 项权重都是 1，没有额外超参。

#### 小彩蛋：reg_loss 也被 centerness 加权

`loss.py:268-272`，论文里没写、v2 代码加的小技巧：

```python
reg_loss = self.box_reg_loss_func(
    box_regression_flatten,
    reg_targets_flatten,
    centerness_targets       # ← 用作回归 loss 的权重
) / sum_centerness_targets_avg_per_gpu
```

即：

$$
L_{\text{reg}} = \frac{\sum_{x,y \in \text{pos}} c^*_{x,y} \cdot \text{IoULoss}(t_{x,y}, t^*_{x,y})}{\sum_{x,y \in \text{pos}} c^*_{x,y}}
$$

直觉：**靠中心的点（target centerness 高）回归更准、更可信，给它们更高权重；靠边缘的点权重小**。

---

### 2. centerness 在推理时怎么起作用

#### 关键一行：score 相乘

`inference.py:62-73`：

```python
box_cls = box_cls.reshape(N, -1, C).sigmoid()       # (N, HW, 80)
centerness = centerness.view(N, 1, H, W).permute(0, 2, 3, 1)
centerness = centerness.reshape(N, -1).sigmoid()    # (N, HW)

# multiply the classification scores with centerness scores
box_cls = box_cls * centerness[:, :, None]          # 广播乘法
```

逐元素乘到分类分数上：

$$
\text{score}_{x,y,c} = \underbrace{\sigma(p_{x,y,c})}_{\text{分类概率}} \times \underbrace{\sigma(\text{ctr}_{x,y})}_{\text{中心度概率}}
$$

centerness **每个位置一个标量**，对该位置所有 80 类同时打折。

#### NMS 用的最终分数：取 sqrt

`inference.py:108`：

```python
boxlist.add_field("scores", torch.sqrt(per_box_cls))
```

$$
\text{nms\_score} = \sqrt{p_{\text{cls}} \cdot p_{\text{ctr}}}
$$

两者的**几何平均**。开根号是为了把数值尺度拉回来（**对排序结果无影响**，sqrt 单调）。

#### 数值化（同一个例子）

边缘点：$p_{\text{cls}} = 0.8$、$p_{\text{ctr}} = 0.3$
- 相乘后 cls score: $0.8 \times 0.3 = 0.24$
- NMS score: $\sqrt{0.24} \approx 0.490$

同物体的中心点：$p_{\text{cls}} = 0.8$、$p_{\text{ctr}} = 0.95$
- 相乘后: $0.76$
- NMS score: $\sqrt{0.76} \approx 0.872$

→ NMS 保留 0.872，丢掉 0.490。**偏离中心的低质量框被压掉**。

#### 完整推理流程

```
sigmoid(cls) × sigmoid(ctr)
        │
        ▼
阈值过滤 (>0.05)        ← INFERENCE_TH
        │
        ▼
每层每图取 top-1000     ← PRE_NMS_TOP_N
        │
        ▼
反解 (l,t,r,b) → 框
        │
        ▼
sqrt 得最终 score
        │
        ▼
5 层 concat
        │
        ▼
跨类 NMS (IoU > 0.6)    ← NMS_TH
        │
        ▼
每图保留 top-100        ← FPN_POST_NMS_TOP_N
```

---

### 3. 论文公式 vs 真实完整公式

论文 Eq.(2)（3.1 节"早期版本"）：

$$
L = \frac{1}{N_{\text{pos}}} \sum_{x,y} L_{\text{cls}} + \frac{\lambda}{N_{\text{pos}}} \sum_{x,y} \mathbb{1}_{\{c^*_{x,y} > 0\}} L_{\text{reg}}
$$

加上 3.3 后真实使用的完整公式：

$$
L = \underbrace{\frac{1}{N_{\text{pos}}} \sum_{x,y} L_{\text{cls}}(\mathbf{p}_{x,y}, c^*_{x,y})}_{\text{focal loss}} + \underbrace{\frac{1}{N_{\text{ctr}}} \sum_{x,y \in \text{pos}} c^*_{x,y} \cdot L_{\text{reg}}(\mathbf{t}_{x,y}, \mathbf{t}^*_{x,y})}_{\text{centerness-加权 IoU loss}} + \underbrace{\frac{1}{N_{\text{pos}}} \sum_{x,y \in \text{pos}} \text{BCE}(\text{ctr}_{x,y}, c^*_{x,y})}_{\text{centerness BCE}}
$$

其中 $N_{\text{ctr}} = \sum c^*_{x,y}$。

---

### 4. 直觉总结

| 阶段 | centerness 的角色 |
|---|---|
| **训练** | self-supervised 回归任务：学预测"这个点离物体中心多近"。只在正样本上算 BCE。 |
| **推理** | score 的"质量过滤器"：靠中心的点 score 不变，远离中心的点 score 被压低，NMS 时被同物体中心点的高 score 框压掉。 |
| **整体效果** | 用 ~2000 个额外参数（一个 1 通道 conv）+ 一个 BCE loss，把 FCOS 从"prone to noisy boxes"修成"产框干净"，COCO AP 涨 ~2 点。 |

### 一句话总结

> **centerness 是学到的"我这框可信吗"的标量信号；训练用 GT 框算出的中心度做 soft label + BCE 监督；推理与分类分数相乘，把远离中心的低质量框打折，让 NMS 过滤掉它们。**

---

## Q8：例子里的 (8,10,32,30) 是 GT 吗？centerness 会不会矫枉过正？

### Q8.1：那些数都是什么

**已知（数据本身）**：
- 特征点 (28, 20)：来自 feature 索引 + stride 的映射
- GT 框 $(x_0, y_0, x_1, y_1) = (20, 10, 60, 50)$：标注数据

**算出来的目标值 $(l^*, t^*, r^*, b^*) = (8, 10, 32, 30)$**：
- 不是网络输出，也不是标注里直接给的
- 是用公式 (1) 从 GT 框反推出来的：

$$
l^* = 28 - 20 = 8,\quad t^* = 20 - 10 = 10,\quad r^* = 60 - 28 = 32,\quad b^* = 50 - 20 = 30
$$

带星号 $^*$ 是论文约定：**target**（监督目标）。网络的输出是 $(l, t, r, b)$（无星号），训练时拉近 $(l, t, r, b)$ 和 $(l^*, t^*, r^*, b^*)$。

类似地，centerness target $c^* = 0.289$ 也是从 $(l^*, t^*, r^*, b^*)$ 算出来的——不是标注，是 GT 框 + 点位置算出的"伪标签"。网络要预测这个值。

**"星号 = GT 反推出来的目标值，无星号 = 网络要输出的预测值"**。

---

### Q8.2：centerness 的灵魂质疑

两个疑问：
- (a) 如果 reg 回归得好，即使点不在中心，结果也应该好——为什么要 centerness？
- (b) centerness 会不会把"靠中心但 reg 差的点"错误地选上？

#### 层 1：centerness 不是"判断好坏"，是"打统计学的牌"

centerness 没有直接看网络的回归质量——它只看**点的位置**（中心 vs 边缘）。这是一个**先验**：

> "经验上，靠中心的点产生的 reg 更准。"

**为什么靠中心的点 reg 更准？** 三个原因：

1. **预测难度不对称**。中心点的 $(l^*, t^*, r^*, b^*) ≈ (20, 20, 20, 20)$，4 个值大小接近。边缘点像 $(8, 10, 32, 30)$，要同时预测 4 和 32 两个差 8 倍的数——更难。
2. **感受野含义模糊**。边缘点的感受野一半在物体内、一半在背景里。"这个点是猫的哪部分？"比中心点不确定得多。
3. **训练样本数不对称**。一个 80×80 框里有 ~6400 点，但绝对靠中心的只有几百；边缘有几千。回归头对边缘点的训练数据更多但更嘈杂——平均质量更差。

→ 论文 4.1.2 节消融：**加 centerness 涨 2.4 AP**。统计学优势，不是个例。

#### 层 2：你担心的"边缘点 reg 好却被压制"——真的会损失吗？

**关键洞察：同一物体通常被多个点同时检出。**

回到那只猫，框是 (20, 10, 60, 50)，落进框内的 P3 点（步幅 8）大约有 5×5=25 个。NMS 之前 25 个点都会预测一个框，NMS 只能留 1 个。

考虑三种情况：

**情况 A：中心点和边缘点都预测准**

```
中心点 P1 (40, 30): cls=0.85, ctr=0.95, 预测框=(20,10,60,50)
边缘点 P2 (28, 20): cls=0.85, ctr=0.29, 预测框=(20,10,60,50)
```

无 centerness：两个 score=0.85，NMS 随便选——**结果一样准**。
有 centerness：P1=0.898, P2=0.494，选 P1——**结果也一样准**。
→ "边缘点被压制" 在这种情况下**不损失任何东西**。

**情况 B：中心点 reg 好，边缘点 reg 差（最常见）**

```
中心点 P1: 预测 (20,10,60,50)    ← 准
边缘点 P2: 预测 (15,8,55,45)     ← 偏 5 像素
```

有 centerness 把 P2 压下去——**这就是 centerness 要解决的问题**。

**情况 C：中心点 reg 差，边缘点 reg 好（你担心的）**

```
中心点 P1: 预测 (15,8,65,55)     ← 偏 5 像素
边缘点 P2: 预测 (20,10,60,50)    ← 准
```

有 centerness 反而选了 reg 差的 P1——**这确实是损失**。

**但是这种情况罕见**，因为：
1. centerness 是统计先验，"中心点 reg 差"本身就违反统计
2. 同一物体里**至少有几个中心点**（centerness 高的不止一个），它们的 reg 取均值后大概率比边缘点准
3. cls 分数本身也学到了类似"中心偏置"——中心点的 cls score 通常也更高，进一步主导排序

涨 2.4 AP 说明：情况 B 比情况 C 多得多，**净收益正**。

#### 层 3：cls 分数自己不够吗？

你可能问："cls 分数也学出来的，它不会自动反映 reg 质量吗？"

**因为 cls 和 reg 的训练目标解耦了**：
- $L_{\text{cls}}$（focal loss）监督"这位置是不是某类物体"，跟回归质量无关
- $L_{\text{reg}}$（IoU loss）监督"框的形状对不对"
- 两个 loss 间没有耦合

结果：一个边缘点可能 cls 很自信（"这里是猫的一部分"），但 reg 很差（"猫边界在哪不知道"）。它的 cls=0.9 但产框偏 10 像素。只看 cls，NMS 会留下这个"自信但歪"的框。**centerness 就是用来标记"虽然 cls 自信，但这个点的位置不利于精确定位"的信号**。

#### 层 4：FCOS 之后的改进

**改进 1：IoU-aware（直接预测 box 质量）**

centerness 用几何位置做代理是间接的。**直接让网络预测"我这框跟 GT 的 IoU 多少"**：

代表工作：**IoU-Net、IoU-aware RetinaNet**。直接监督 $\text{score}_{\text{IoU}} = \text{IoU}(\text{pred}, \text{GT})$。

→ 论文 Section 10 讨论过这个对比。FCOS 作者辩护：centerness target 不依赖网络输出（只依赖 GT），训练更稳定；IoU-aware 是"鸡生蛋"问题。

**改进 2：GFL（Generalized Focal Loss）**

把 cls 分数和 box 质量**合并成一个分布预测**端到端学习。GFL 论文批评 centerness：

> "Center-ness is a hand-crafted, fixed signal that doesn't reflect actual prediction quality."

**改进 3：FCOS v2 把 centerness 移到 reg tower**

```python
if self.centerness_on_reg:
    centerness.append(self.centerness(box_tower))
```

直觉：centerness 描述"框的质量"，应挂在 reg 分支上，跟 reg 共享特征。涨 ~0.5 AP。

### 简短总结

| 疑问 | 简短回答 |
|---|---|
| (l\*,t\*,r\*,b\*) 是 GT？ | 从 GT 框反推出的 target；星号 = 目标值 |
| reg 好就够了，为什么要 centerness？ | reg 训练目标里没有"我哪个点会更准"的信号；centerness 是用几何先验做的"框质量代理"，统计上有效 |
| 会不会错杀"偏中心但 reg 好"的点？ | 会，但同一物体多点检出，损失被中心点的相似预测掩盖；净收益正（+2.4 AP） |
| 这设计完美吗？ | 不完美，IoU-aware / GFL 后续在改进——但 centerness 简单稳定、target 不依赖预测，是实用方案 |

### 一句话

> **centerness 不在判断"这次 reg 准不准"，而是在打"靠中心的点统计上 reg 更准"这副牌。它会偶尔押错，但赢的次数远多于输的次数，所以净 mAP 涨。**

---

## Q9：Focal Loss 和 IoU Loss 分别怎么算？分类为什么不用 CrossEntropy？

### 1. Focal Loss

#### 1.1 从标准 CE 出发

二分类交叉熵：

$$
\text{CE}(p, y) = \begin{cases} -\log(p) & \text{if } y = 1 \\ -\log(1-p) & \text{if } y = 0 \end{cases}
$$

定义 $p_t$（"对该样本正确类别的预测概率"）：

$$
p_t = \begin{cases} p & y = 1 \\ 1 - p & y = 0 \end{cases}
\quad\Rightarrow\quad \text{CE} = -\log(p_t)
$$

**问题**：当模型对某样本已经很自信（$p_t \to 1$），$-\log(p_t) \to 0$ 但**不为 0**。

举例：负样本预测 $p = 0.01$ → $p_t = 0.99$ → CE ≈ 0.01。单个很小，但 FCOS 每张图有 **~10 万负样本，~10 正样本**：
- 负样本总 loss: $10^5 \times 0.01 = 1000$
- 正样本总 loss: $10 \times 1 = 10$

→ 梯度被简单负样本 100:1 压死，模型学不动正样本。

#### 1.2 Focal Loss 的修正

加调制因子 $(1 - p_t)^{\gamma}$：

$$
\text{FL}(p_t) = -\alpha_t (1 - p_t)^{\gamma} \log(p_t)
$$

FCOS 用 $\alpha = 0.25, \gamma = 2.0$。$\alpha_t$：正样本用 $\alpha$，负样本用 $1 - \alpha$。

**关键性质**：
- 简单样本（$p_t \to 1$）：$(1-p_t)^\gamma \to 0$，loss **几乎被消除**
- 难样本（$p_t \to 0$）：$(1-p_t)^\gamma \to 1$，loss **保持原样**

$\gamma = 2$ 时，$p_t = 0.9$ 的样本权重 $(1-0.9)^2 = 0.01$——比 CE 小 **100 倍**。

#### 1.3 FCOS 用的 Sigmoid Focal Loss

不是 softmax + multi-class FL，而是 **80 个独立的二分类 FL**。

代码（`layers/sigmoid_focal_loss.py:40-52`）：

```python
class_range = torch.arange(1, num_classes+1, ...)  # [1..80]
t = targets.unsqueeze(1)
p = torch.sigmoid(logits)                       # (N, 80)
term1 = (1 - p) ** gamma * torch.log(p)         # 正样本: -log(p) * (1-p)^γ
term2 = p ** gamma * torch.log(1 - p)           # 负样本: -log(1-p) * p^γ

return (
    -(t == class_range).float() * term1 * alpha
    -((t != class_range) * (t >= 0)).float() * term2 * (1 - alpha)
)
```

- 如果 target == class（该类正样本）：用 term1 + α
- 如果 target != class 且 ≥ 0（该类负样本）：用 term2 + (1-α)
- 注意：负样本是**逐类的**，target=cat 的点对 dog 是负样本

GPU 实现是 CUDA 内核（`_C.sigmoid_focalloss_forward`），公式相同。

#### 1.4 数值化例子

简单负样本：80 类全输出 $p_c = 0.01$：

| 项 | CE | FL（γ=2, α=0.25） |
|---|---|---|
| 单类 loss | $-\log(0.99) \approx 0.01$ | $0.01^2 \cdot \log(0.99) \cdot 0.75 \approx 7.5\times 10^{-7}$ |
| 80 类总和 | 0.8 | $6\times 10^{-5}$ |

→ 压低 **~13000 倍**。10 万个累计 ~6 loss，比正样本总贡献小。

难负样本，$p = 0.6$（错认成物体）：

| 项 | CE | FL |
|---|---|---|
| 单类 loss | $-\log(0.4) \approx 0.916$ | $0.6^2 \cdot 0.916 \cdot 0.75 \approx 0.247$ |

→ 难负样本仍贡献可观 loss。

---

### 2. IoU Loss

#### 2.1 为什么不用 L1/L2 直接回归 (l, t, r, b)？

smooth L1 独立回归 4 个距离的问题：
1. **4 量被当独立的**——$(10,10,10,10)$ 偏 vs $(0,0,0,10)$ 偏，loss 相同但后者明显更准
2. **数值尺度问题**——大物体 l=100、小物体 l=5，同样 10 像素偏差影响完全不同
3. **跟评价指标不一致**——评估用 IoU，训练用 L1

#### 2.2 IoU Loss 定义

UnitBox 论文提的：

$$
L_{\text{IoU}} = -\log(\text{IoU}(\text{pred}, \text{GT}))
$$

性质：
- IoU [0, 1] 比例，**尺度无关**
- 4 量耦合算
- 直接优化评估指标
- IoU → 0 时 loss → ∞，IoU → 1 时 loss → 0

#### 2.3 用 (l, t, r, b) 算 IoU 的妙招

FCOS 预测和 GT 都是"距同一特征点 4 边的距离"——`iou_loss.py:23-35`：

```python
target_area = (target_left + target_right) * (target_top + target_bottom)
pred_area   = (pred_left + pred_right) * (pred_top + pred_bottom)

w_intersect = torch.min(pred_left, target_left) + torch.min(pred_right, target_right)
h_intersect = torch.min(pred_bottom, target_bottom) + torch.min(pred_top, target_top)

area_intersect = w_intersect * h_intersect
area_union = target_area + pred_area - area_intersect
ious = (area_intersect + 1.0) / (area_union + 1.0)
losses = -torch.log(ious)
```

**为什么这样算交集**：两框共享同一中心 $(c_x, c_y)$。
- pred 框左边 $c_x - l_p$，target 框左边 $c_x - l_t$
- 交集左边 $= c_x - \min(l_p, l_t)$，交集右边 $= c_x + \min(r_p, r_t)$
- 交集宽 $= \min(l_p, l_t) + \min(r_p, r_t)$ ✓

不用反解坐标，直接用距离最值算。`+1.0` 是平滑（防 0/0、log(0)）。

#### 2.4 三种变体

```python
if loss_type == 'iou':         losses = -torch.log(ious)    # FCOS 默认
elif loss_type == 'linear_iou': losses = 1 - ious           # 线性，梯度均匀
elif loss_type == 'giou':       losses = 1 - gious          # Generalized IoU
```

GIoU 用最小外接框补偿"无交集就梯度消失"：

$$
\text{GIoU} = \text{IoU} - \frac{|C \setminus (A \cup B)|}{|C|}, \quad C = \text{最小外接框}
$$

#### 2.5 数值化例子

GT $(l^*,t^*,r^*,b^*) = (8, 10, 32, 30)$，target 面积 40×40=1600。

| 预测 | 交集 w·h | 交集面积 | pred 面积 | IoU | $-\log\text{IoU}$ |
|---|---|---|---|---|---|
| (8,10,32,30) 准 | 40×40 | 1600 | 1600 | 1.00 | **0** |
| (10,12,28,25) 偏 | 36×35 | 1260 | 1406 | 0.722 | **0.326** |
| (40,50,5,5) 很偏 | 13×15 | 195 | 2475 | 0.050 | **3.0** |

预测越烂 loss 越大，**一个数衡量整框质量**。

---

### 3. 为什么分类不用 CrossEntropy？

两个子问题：(a) 为什么不用 softmax CE，(b) 为什么用 focal loss 不用普通 BCE。

#### 3.1 为什么不用 softmax（multi-class CE）？

| 方面 | Softmax CE | Sigmoid + 80 个 binary |
|---|---|---|
| 类别独立性 | 强耦合：80 类和=1 | 独立 |
| 背景 | 必须加第 81 类 | 80 类全 0 即背景 |
| 多 label | 不支持 | 支持 |
| Focal loss | 不好加 | 天然兼容 |
| 类别不平衡 | 难处理 | 每类独立 α 加权 |

FCOS 沿用 RetinaNet 的 sigmoid focal loss 范式。

#### 3.2 为什么不用普通 CE？

**核心问题：类别极度不平衡**。

| 来源 | 数量 |
|---|---|
| 单图全部 location | $\sum H_i W_i \approx$ 17000 |
| 正样本 | ~50–300 |
| 负样本 | ~16700 |
| 比例 | **~100:1 到 1000:1** |

普通 BCE 下：
- 简单负样本（$p = 0.01$）单独 loss = 0.01
- 一万个累计 100 分
- hard 正样本几十个累计也才几十分

→ 梯度被简单负样本主导，正样本信号被淹没。

历史上的方案：
1. **OHEM**：只保留 hard negatives 参与训练（离散筛选）
2. **正负采样**（RPN）：每图 256 个，1:1
3. **Focal Loss**：保留所有样本，软压简单样本（连续加权）

#### 3.3 数字感受 focal loss 的去噪能力

假设：100 hard 正样本（$p_t=0.4$）、16000 easy 负样本（$p_t=0.99$）、800 hard 负样本（$p_t=0.7$）。

**BCE 总 loss**：
$$
100 \times 0.916 + 16000 \times 0.010 + 800 \times 0.357 = 91.6 + 160 + 285.6 = 537
$$
正样本占比 = 17%。

**Focal loss 总 loss**：
$$
100 \times 0.25 \times 0.6^2 \times 0.916 + 16000 \times 0.75 \times 0.01^2 \times 0.010 + 800 \times 0.75 \times 0.3^2 \times 0.357
$$
$$
\approx 8.24 + 0.012 + 19.3 = 27.5
$$
正样本占比 = 30%，hard 负样本 = 70%，easy 负样本 ≈ 0.04%。

→ **梯度集中在真正难学的样本上**。

---

### 三者总览

| Loss | 作用对象 | 形式 | 解决的关键问题 |
|---|---|---|---|
| **Sigmoid Focal Loss** | 全部 location × 80 类 | $-\alpha(1-p_t)^\gamma \log(p_t)$ | 1000:1 类别不平衡 |
| **IoU Loss** | 仅正样本 | $-\log(\text{IoU})$ | 4 距离独立回归不对齐评估指标 |
| **BCE（centerness）** | 仅正样本 | $-y \log p - (1-y) \log(1-p)$ | centerness 是 [0,1] soft label |

### 一句话总结

> **Focal loss 用 $(1-p_t)^\gamma$ 自动消除海量 easy 负样本的影响，让 CE 在 1000:1 类别不平衡下还能学；IoU loss 用一个数衡量整框质量、尺度无关、对齐评估指标，比 4 个独立 L1 更适合检测。CE 不能直接用，因为它的梯度会被 99% 的简单背景样本占满。**

---

## Q10：正负样本在梯度上的贡献？负样本是完全没有贡献吗？怎么通过补充负样本减少误检？

短答案：**负样本绝对有梯度贡献**，焦点在"哪类负样本贡献什么样的梯度"。

### 1. 先把"梯度"算出来

对 **logit** $z$ 求梯度（不是对概率 $p$）。$p = \sigma(z)$，$\frac{dp}{dz} = p(1-p)$。

#### 1.1 普通 BCE 的梯度

$$
\text{BCE} = -y \log(p) - (1-y) \log(1-p)
$$

$$
\frac{\partial \text{BCE}}{\partial z} = p - y
$$

| 样本类型 | $y$ | $p$ | 梯度 $p - y$ | 含义 |
|---|---|---|---|---|
| 简单正 | 1 | 0.9 | -0.1 | 已经认对，弱推 |
| 难正 | 1 | 0.1 | -0.9 | 没认出来，强拉 |
| 简单负 | 0 | 0.01 | +0.01 | 已经认对，弱压 |
| 难负 | 0 | 0.7 | +0.7 | 错认了，强压 |

**关键观察**：简单负样本梯度虽小（0.01），但有 $10^5$ 个：
- 简单负样本梯度总贡献：$10^5 \times 0.01 = 1000$
- 难正样本梯度总贡献：$10 \times 0.9 = 9$

→ 模型被"把所有点的预测概率往下推一点点"主导，正样本信号被淹没。

#### 1.2 Focal Loss 的梯度

Focal loss：$\text{FL} = -\alpha_t (1-p_t)^\gamma \log(p_t)$

对 $y=1$ 求导：

$$
\frac{\partial \text{FL}_+}{\partial z} = \alpha (1-p)^\gamma \big[\gamma p \log(p) - (1-p)\big]
$$

对 $y=0$ 求导：

$$
\frac{\partial \text{FL}_-}{\partial z} = (1-\alpha) p^\gamma \big[-\gamma(1-p)\log(1-p) + p\big]
$$

代数（$\alpha = 0.25, \gamma = 2$）：

| 样本类型 | $y$ | $p$ | BCE 梯度（带 α） | FL 梯度 | FL/BCE |
|---|---|---|---|---|---|
| 简单正 | 1 | 0.9 | -0.025 | -0.000725 | ~ 1/35 |
| 难正 | 1 | 0.1 | -0.225 | **-0.276** | ~1.2× |
| 简单负 | 0 | 0.01 | +0.0075 | +2.24×10⁻⁶ | **~1/3000** |
| 难负 | 0 | 0.7 | +0.525 | **+0.523** | ~1× |

**这张表是 focal loss 全部精髓**：

- **简单负样本**：梯度被压 **3000 倍**——基本不再推动模型
- **难负样本**：梯度**几乎不变**——FP 的清除全靠它们
- **难正样本**：梯度**略涨**——把学习重心拉回这些样本
- **简单正样本**：梯度被压 35 倍——已经学会了不浪费算力

---

### 2. 负样本是不是"完全没贡献"？

**不是**。把 FL 列的总和算出来（同样数量假设）：

| 类别 | 个数 | 单个 FL 梯度 | 总 FL 梯度 |
|---|---|---|---|
| 难正 | 10 | 0.276 | 2.76 |
| 简单正 | 几乎 0 | 0.000725 | ≈ 0 |
| 难负 | 100（错认的 FP）| 0.523 | **52.3** |
| 简单负 | 10⁵ | 2.24×10⁻⁶ | **0.224** |

→ Focal loss 下，**难负样本的总梯度（52.3）比难正样本（2.76）还大 19 倍**。这就是模型在训练中**主动清除 FP** 的力量。

简单负样本总贡献只有 0.224，可以忽略——这才是 focal loss "几乎消除"它们的意思：**相对意义上小到不重要，不是数学上为零**。

---

### 3. "通过补充负样本减少误检"——理解需修正

在 dense detection（FCOS、RetinaNet）里，**负样本天然过剩，不需要"补充"**：

- 单图 FPN 上 ~17000 个 location
- 落进 GT 框的（正样本）~100–300 个
- **剩下 16700+ 全是天然负样本**——负样本比正样本多 100 倍

所以问题**不是"如何增加负样本"**，而是"如何让海量负样本里**对的那部分**贡献梯度"。

#### "补充负样本"概念来自两阶段检测器

Faster R-CNN / R-CNN 里：
- RPN 先出 ~2000 个 proposal
- 第二阶段 ROI head 对这些 proposal 做精分类
- proposal 里大多是正样本附近——负样本相对少
- → 需要"采样"或"硬负样本挖掘（OHEM）"来**补充**负样本

但 FCOS 没有这个问题。dense prediction 一上来就有十万级负样本。

---

### 4. 负样本如何"清除"误检：硬负样本挖掘角度

虽然 FCOS 不显式做硬负样本挖掘，但 **focal loss 本质上是一种"软"的硬负样本挖掘**：

#### OHEM（显式挖掘）

```
1. 全部样本跑一遍 forward 算 loss
2. 按 loss 排序，只保留 top-K 样本
3. top-K 大概率是 hard 样本（hard pos + hard neg）
4. 只用 top-K 算梯度反传
```

#### Focal Loss（隐式挖掘）

```
1. 全部样本跑一遍 forward
2. 用 (1-p_t)^γ 自动给每个样本打权重
3. 简单样本权重→0（相当于"丢弃"）
4. 难样本权重→1（相当于"保留"）
5. 全部样本算梯度，但简单样本贡献微乎其微
```

两者效果相似，但 focal loss 是**连续可微的**，不需要"选 K"超参，工程上简单很多。

#### 误检（FP）具体被消除的过程

```
某次 forward:
- (x1, y1) 位置：模型把背景当 cat，p_cat = 0.7  ← FP!
- focal loss 对这个 y=0 样本：
    FL = 0.75 × 0.7^2 × log(0.3) ≈ 0.45
    梯度 ≈ +0.52（往下压 p_cat）
- 反传后 z_cat 下降，下次 forward p_cat 降到 ~0.6
- 多步训练后模型学会该位置不再认为是 cat → FP 被清除
```

同时：

```
位置 (x2, y2)：背景，p_cat = 0.05  ← 已经认对
- FL ≈ 0.000003，梯度 ≈ 6×10⁻⁶
- 几乎不更新——模型不浪费学习能力在已掌握的位置
```

---

### 5. 损失对 $p$ 的直观曲线

```
loss
  │
4 │\          ← 难正样本区
  │ \
3 │  \  BCE
  │   \         FL
2 │    \      ╱
  │     \   ╱
1 │      \ ╱
  │       ╳━━━━━ ← FL 比 BCE 低很多
0 │_______╲╲╲___________________
  0      0.5      1     p (for y=1)

loss
  │
4 │                              /│
  │                            /  │
3 │                          /    │ BCE
  │                        /      │
2 │                      /  FL    │
  │                    /     ╲   │  ← 难负样本区
1 │                  /        ╲ ╲│
0 │__━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  0      0.5      1     p (for y=0)
```

两端"扁平化"了简单样本，保留了难样本的陡峭部分。

---

### 6. 总结

#### 关于"负样本梯度贡献"

| 类型 | 在 BCE 下贡献 | 在 FL 下贡献 |
|---|---|---|
| 简单负（$p < 0.05$）| 单个小但数量极大→**主导总梯度** | 单个被压 3000×→总贡献微乎其微 |
| 难负（$p > 0.5$，FP）| 大 | **基本不变，仍贡献主梯度** |
| 难正 | 大 | 略涨 |
| 简单正 | 小 | 更小 |

→ **负样本绝对不是零贡献**。FL 只是把"已经预测对的简单负"压扁，让"还在犯错的难负"主导训练。

#### 关于"如何通过负样本减少误检"

dense detection 里**负样本不需要补充**（天然过剩，比正样本多 100 倍）。FP 的清除靠**难负样本的梯度信号**：

1. 模型对某背景位置错认成物体（$p$ 高）→ 这是个 hard negative
2. FL 给它的梯度近似等于 BCE 的梯度——**不被压制**
3. 反传后压低该位置的 logit
4. 下次 forward 该位置 $p$ 降低，FP 减少

**FL 的设计哲学**：不是"用某种损失彻底压制负样本"，而是"让损失只关注还没学会的样本（包括正难、负难），自动跳过已经学会的"。

### 一句话

> **负样本不仅有梯度贡献，难负样本（false positives）的梯度还是清除误检的主力。Focal loss 不是消灭负样本梯度，而是在 10⁵ 个负样本里自动挑出那些"还在犯错的"，让模型把学习能力集中在它们身上。**

---

## Q11：Scale 起到了什么作用？回归输出为什么要变成 exp(s·x)？

### 1. Scale 是什么：参数极少的"放大器"

```python
class Scale(nn.Module):
    def __init__(self, init_value=1.0):
        super().__init__()
        self.scale = nn.Parameter(torch.FloatTensor([init_value]))
    def forward(self, input):
        return input * self.scale
```

只有 **1 个可学习标量** $s$，对输入逐元素乘。

```python
self.scales = nn.ModuleList([Scale(init_value=1.0) for _ in range(5)])
```

5 个 Scale 对应 P3..P7 各一个——**head 里唯一不共享的部分**。

Forward（默认 `NORM_REG_TARGETS=False`）：

```python
raw = self.bbox_pred(box_tower)
scaled = self.scales[l](raw)         # = s_l * raw
bbox_pred = torch.exp(scaled)        # = exp(s_l * raw)
```

完整公式：

$$
(l, t, r, b) = \exp(s_l \cdot \text{raw})
$$

---

### 2. 为什么需要 exp？因为回归目标必须为正

回归目标 $(l^*, t^*, r^*, b^*) \in (0, \infty)$，但 conv 输出是任意实数。三个候选：

| 函数 | 形式 | 优缺点 |
|---|---|---|
| `relu` | $\max(0, x)$ | 简单，但 x<0 梯度死掉，输出可以是 0 |
| `softplus` | $\log(1 + e^x)$ | 平滑，但增长慢，难表达大距离 |
| `exp` | $e^x$ | 处处可导、自然表达"任意尺度" |

**exp 还有隐藏优势**：$\exp(a + b) = \exp(a) \cdot \exp(b)$。网络可以用"加法"思考"倍数关系"——raw 加 1，预测距离 ×2.7；加 2，×7.4。相同 raw 范围能覆盖更宽的距离范围。

Faster R-CNN 的 anchor 回归 $w_{\text{pred}} = w_{\text{anchor}} \cdot \exp(t_w)$ 同样是 exp，FCOS 沿用了这个传统。

---

### 3. 为什么还需要 $s_l$？head 共享 + 距离尺度差太大

#### 3.1 各层目标距离差 16 倍

| 层 | stride | 负责距离范围 | 典型回归目标 |
|---|---|---|---|
| P3 | 8 | (0, 64] | ~30 |
| P4 | 16 | (64, 128] | ~90 |
| P5 | 32 | (128, 256] | ~180 |
| P6 | 64 | (256, 512] | ~380 |
| P7 | 128 | (512, ∞) | ~800+ |

#### 3.2 但 head 共享卷积权重

5 层走**同一套** `bbox_tower` + `bbox_pred`，conv 输出的 raw 数值统计分布大致相同。

假设 raw = 0：
- P3 想要 ~30 → 需要 raw = $\log(30) \approx 3.4$
- P7 想要 ~800 → 需要 raw = $\log(800) \approx 6.7$

**同一个 conv 没法对 P3 和 P7 分别产出 3.4 和 6.7**——权重就那一组。

#### 3.3 $s_l$ 的妙用

代入公式 $\exp(s_l \cdot \text{raw})$：

- P3：$s_3 \approx 1.7$，conv 出 raw $\approx 2$，预测 $= \exp(1.7 \times 2) \approx 30$ ✓
- P7：$s_7 \approx 3.4$，conv 出 raw $\approx 2$，预测 $= \exp(3.4 \times 2) \approx 900$ ✓

**两层的 raw 都是 ~2，conv 只学一组"通用规律"**（把"距离的对数"映射到 raw）；$s_l$ 把不同尺度还原回各自物理量级。

数学上：

$$
\exp(s_l \cdot \text{raw}) = (\exp(\text{raw}))^{s_l}
$$

$s_l$ 是**指数的"放大幂次"**：
- $s_l$ 大 → raw 变化引发剧烈距离变化（适合 P7 大尺度）
- $s_l$ 小 → raw 变化温和（适合 P3 精细）

#### 3.4 类比：5 个收音机的"频率倍乘器"

```
                            ┌─── × s_3 = 1.7  ── exp ──→ P3 距离 (~ 30)
                            ├─── × s_4 = 2.2  ── exp ──→ P4 距离 (~ 90)
共享 conv (学距离的对数) ──┼─── × s_5 = 2.7  ── exp ──→ P5 距离 (~180)
                            ├─── × s_6 = 3.1  ── exp ──→ P6 距离 (~380)
                            └─── × s_7 = 3.4  ── exp ──→ P7 距离 (~800)
```

主电路学"形状"，5 个倍乘器各自调音。代价 5 个 float，解决跨尺度矛盾。

---

### 4. 论文原话

> "instead of using the standard $\exp(x)$, we make use of $\exp(s_i x)$ with a trainable scalar $s_i$ to **automatically adjust the base of the exponential function** for feature level $P_i$"

**"automatically adjust the base"**：

$$
\exp(s_i x) = (\exp(x))^{s_i} = (\underbrace{e^{s_i}}_{\text{基数}})^x
$$

- $s_3 = 1.7$ → 基数 5.5
- $s_7 = 3.4$ → 基数 30

raw 每变化 1，P3 涨 5.5 倍、P7 涨 30 倍——这种"敏感度差异"是必要的。

---

### 5. 替代设计：NORM_REG_TARGETS

FCOS v2 推荐：

```python
if self.norm_reg_targets:
    bbox_pred = F.relu(bbox_pred)         # 不用 exp
    if self.training:
        bbox_reg.append(bbox_pred)
    else:
        bbox_reg.append(bbox_pred * self.fpn_strides[l])  # 推理 × stride
```

思路：训练时把回归目标除以 stride 归一化——所有层 target 都在 [0, 8] 量级，用 ReLU 即可。Scale 仍保留但作用减弱。轻微涨点。

| 方案 | 输出公式 | 复杂度 | 数值稳定性 |
|---|---|---|---|
| 默认 (v1) | $\exp(s_l \cdot \text{raw})$ | exp 易爆炸 | 训练初期不稳 |
| NORM_REG_TARGETS (v2) | $\text{ReLU}(s_l \cdot \text{raw}) \cdot \text{stride}_l$ | 简单 | 更稳定 |

---

### 6. 总结

#### Scale 起的作用

| 作用 | 解释 |
|---|---|
| **打破 head 共享和尺度差异的矛盾** | 5 层共享 conv，但目标距离量级差 25 倍；$s_l$ 让 conv 学"统一形状"，由 $s_l$ 各自缩放 |
| **数值上充当"指数基数"** | $\exp(s_l x) = (e^{s_l})^x$，每层有自己的灵敏度 |
| **训练初期快速对齐尺度** | 单个标量梯度集中，比 conv 权重收敛快得多 |
| **参数代价极低** | 5 个 float，相比 head 472 万参数微不足道 |

#### 为什么是 exp(s·x)

- **必须 exp**：保证输出正、覆盖宽尺度、乘法 ↔ 加法的对偶性
- **必须有 s**：head 共享导致跨层 raw 分布相同，但目标距离量级不同，靠 $s_l$ 桥接

### 一句话总结

> **Scale 是 FCOS 让"head 共享"这个设计能成立的胶水：conv 学到的是 5 个尺度通用的"距离对数模式"，$s_l$ 各自调节 exp 的灵敏度，把同一种 raw 输出复原到 P3..P7 各自需要的物理距离量级。代价 5 个 float，回报是一套 head 服务 5 个尺度。**

---

## Q12：Scale 之后输出还是 4 个值吗？还能用 IoU loss 吗？

**Scale 不是把 (l, t, r, b) 4 个值合成 1 个值，而是用 1 个 scalar 乘到 4 个通道上**（PyTorch 广播）。最后还是 4 个值。

### 1. 看 Tensor 形状跟着走一遍

```python
box_tower → bbox_pred: Conv(256 → 4)  → raw       # (N, 4, H, W)  ← 4 个通道
scaled = self.scales[l](raw)                       # = s_l * raw, 形状不变
bbox_pred = torch.exp(scaled)                      # 逐元素 exp, 形状不变
```

| 步骤 | 形状 | 含义 |
|---|---|---|
| `bbox_pred` 卷积后 raw | (N, **4**, H, W) | 每位置 4 个 raw 值 |
| 乘 $s_l$（标量广播） | (N, **4**, H, W) | 每位置 4 个 scaled 值 |
| `exp` 逐元素 | (N, **4**, H, W) | 每位置 4 个最终预测 |

$s_l$ 是 scalar，PyTorch 把它广播到全部 (N, 4, H, W)：

```python
scaled[n, 0, y, x] = s_l * raw[n, 0, y, x]   # l
scaled[n, 1, y, x] = s_l * raw[n, 1, y, x]   # t
scaled[n, 2, y, x] = s_l * raw[n, 2, y, x]   # r
scaled[n, 3, y, x] = s_l * raw[n, 3, y, x]   # b
```

→ **4 个通道用同一个 $s_l$**，但每个通道仍然独立。

### 2. 4 个通道分别是 l, t, r, b

```python
# inference.py 反解时
pred_left   = bbox_pred[:, 0]
pred_top    = bbox_pred[:, 1]
pred_right  = bbox_pred[:, 2]
pred_bottom = bbox_pred[:, 3]
```

每个位置 $(y, x)$：

$$
l = \exp(s_l \cdot \text{raw}_0),\quad t = \exp(s_l \cdot \text{raw}_1),\quad r = \exp(s_l \cdot \text{raw}_2),\quad b = \exp(s_l \cdot \text{raw}_3)
$$

**4 个独立预测值**，共用同一 $s_l$，raw 不同所以 4 个值不同。

### 3. 跟 GT 怎么算 IoU loss（数值例子）

正样本点 (28, 20)，GT target $(l^*, t^*, r^*, b^*) = (8, 10, 32, 30)$。

假设网络输出 raw $= (1.0, 1.2, 1.6, 1.5)$，$s_3 = 1.7$：

| 通道 | raw | $s_3 \cdot \text{raw}$ | $\exp(\cdot)$ |
|---|---|---|---|
| 0 (l) | 1.0 | 1.70 | $e^{1.70} \approx 5.5$ |
| 1 (t) | 1.2 | 2.04 | $e^{2.04} \approx 7.7$ |
| 2 (r) | 1.6 | 2.72 | $e^{2.72} \approx 15.2$ |
| 3 (b) | 1.5 | 2.55 | $e^{2.55} \approx 12.8$ |

→ 预测 $(l, t, r, b) = (5.5, 7.7, 15.2, 12.8)$，**4 个独立值**。

IoU loss 直接用：

```python
target = (8, 10, 32, 30)
pred   = (5.5, 7.7, 15.2, 12.8)

target_area = (8+32)*(10+30) = 1600
pred_area   = (5.5+15.2)*(7.7+12.8) ≈ 424
w_intersect = min(5.5,8) + min(15.2,32) = 20.7
h_intersect = min(7.7,10) + min(12.8,30) = 20.5
area_intersect ≈ 424
area_union = 1600 + 424 - 424 = 1600
IoU = (424+1)/(1600+1) ≈ 0.265
loss = -log(0.265) ≈ 1.33
```

### 4. 关键澄清

| 误解 | 实际 |
|---|---|
| Scale 把 4 个值合成 1 个 | ❌ Scale 是 scalar 乘法，广播到 4 通道，4 值仍独立 |
| 出来只剩 1 个数，IoU 没法算 | ❌ 出来仍是 4 个数，IoU 直接用 |
| 4 通道各有自己的 scale | ❌ 4 通道共用同一 $s_l$，5 个 FPN 层各有不同 $s_l$ |

数学上：

$$
\text{Scale}(s_l) : \mathbb{R}^4 \to \mathbb{R}^4, \quad (l, t, r, b) \mapsto (s_l l, s_l t, s_l r, s_l b)
$$

### 5. 为什么 4 通道用同一个 $s_l$？

1. **对称性**：l、t、r、b 物理意义对称（4 边距离）
2. **统计同尺度**：同一层负责的框，4 边距离量级相近
3. **避免过参数化**：4 通道独立 = 20 个；单 scale = 5 个
4. **避免畸形**：如果 l 用 $s = 1.5$、r 用 $s = 3.0$，预测框会左右不一致

### 6. 完整数据流

```
[1] feature P3        shape (N, 256, 100, 128)
       │  bbox_tower
[2] feature           shape (N, 256, 100, 128)
       │  bbox_pred (Conv 256 → 4)
[3] raw               shape (N,  4,  100, 128)   ← 4 个独立值
       │  scales[0] (× s_3)
[4] scaled            shape (N,  4,  100, 128)   ← 仍 4 值
       │  torch.exp
[5] pred (l,t,r,b)    shape (N,  4,  100, 128)   ← 仍 4 值
       │  reshape, 筛正样本
[6] pred              shape (Npos, 4)
       │  IoULoss(pred, target)
[7] reg_loss          scalar
```

### 一句话总结

> **Scale 是一个 scalar 通过广播乘到 4 个回归通道上，输入输出都是 (l, t, r, b) 4 个值；它只是统一缩放数值大小，不改变维数。IoU loss 直接用这 4 个值和 GT 的 4 个 target 值算交并比。**
