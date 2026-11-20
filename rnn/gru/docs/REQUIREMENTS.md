# GRU 算子需求文档

## 1 需求背景

GRU（门控循环单元）是深度学习基础循环算子，接口语义对齐 PyTorch `torch.nn.GRU`（多层堆叠/双向/batchFirst/PackedSequence/hx 初始隐状态/train 中间量）。本仓 `rnn/gru/`（分支 pr-8945-new @ 99d7b0efc）已具备 AscendC 成熟实现（A2/A3 商用），需求为 **GRU/GRUBackward 适配兼容 A5（Ascend 950）**：

- 建设 managed 算子工程（op_host/op_kernel/op_api 完整结构），A5 本机（950PR）精度实测验收，性能优先考虑；
- 保持 A2/A3（Ascend910B/Ascend910_93）既有能力（三平台 AddConfig 注册）；
- 精度标准使用 **ttk 三方对比 2.1 标准 L2**（cross_check），并采集 NPU/GPU 性能对比数据。

参考实现：`rnn/gru/`（接口语义与实现思路参考，不强制零漂移植）——aclnnGRU.md 接口文档、aclnn_gru.cpp/gru.cpp（L2/L0）、gru_def.cpp/gru_tiling.cpp（Host）、gru.cpp/gru_fp32.h（Kernel）。GRU 与 GRUBackward 为两个独立算子工程（GRUBackward 需求文档见 `../gru_grad/REQUIREMENTS.md`）。

## 2 功能描述

实现 GRU 前向计算：r/z/n 门控更新 + 隐状态凸组合推进，支持：

- **模式空间**：定长/不定长（PackedSequence）× 单向/双向（bidirection，D∈{1,2}）× 多层堆叠（numLayers≥1）× train/inference × fp16/fp32 × 有/无偏置（hasBias）× 有/无初始隐状态（hx 空指针时 h₀=0）。
- **train 中间量输出**：train=true 时额外输出 r/z/n/n_h/h 五组门控中间量（aclTensorList，按层×方向排布），供 GRUBackward 反向使用。
- **dropout 占位**：当前版本未实现，传入任意值不影响计算结果（与基线一致，不得自行实现）。

边界行为：

| 输入/场景 | 输出行为 |
|:----------|:---------|
| input 空 Tensor（T>0 且 B=0 或 I=0） | GetWorkspaceSize 直接将 output/hy（及 train 模式 5 组门控输出）回填为 0 并返回成功，不进入 GRU kernel（底层不支持特征维为 0 的 matmul）；workspaceSize 取执行器申报值 |
| input 序列长度 T=0 | 返回 161002 参数错误（对齐 PyTorch aten::gru 的 seq_len>0 校验，20260915 定案） |
| hx 空指针 | h₀ 为零向量（输出排布不变） |
| hasBias=false | params 无偏置项，公式中偏置置零 |
| batchFirst=true | input/output 布局 (B,T,·)，内部转置回 (T,B,·) |
| 不定长（batchSizes 非空） | t 时刻仅前 batchSizes[t] 个 batch 行有效，input 为 (sum(batch_size),I) |
| bidirection=true | 正/反两方向独立推进，输出特征维拼接为 D·H，hy 按 (L·D,B,H) 逐层先正后反排布（与 torch h_n 一致） |

## 3 数学定义

**门控计算**：

$$r_t = \sigma(W_{ir} x_t + b_{ir} + W_{hr} h_{t-1} + b_{hr})$$

$$z_t = \sigma(W_{iz} x_t + b_{iz} + W_{hz} h_{t-1} + b_{hz})$$

$$n_t = \tanh(W_{in} x_t + b_{in} + r_t \odot (W_{hn} h_{t-1} + b_{hn}))$$

**隐状态更新（凸组合）**：

$$h_t = (1 - z_t) \odot n_t + z_t \odot h_{t-1}$$

- $W_{i*}$ 为输入权重 $[3H, cur\_input\_size]$（首层 cur_input_size=I，非首层=D·H）；$W_{h*}$ 为隐层权重 $[3H, H]$；行块 [0:H)/[H:2H)/[2H:3H) 分别对应 r/z/n 门。
- hasBias=false 时 $b_{i*}=b_{h*}=0$；hx 空指针时 $h_0=0$。
- 多层：layer l+1 以 layer l 输出为输入，层间串行；双向：反向 t=T-1..0 独立推进。
- 输出有界性：$r,z \in (0,1)$、$n,h \in (-1,1)$（hx 超界时 $|h_t|$ 单调不放大）。

## 4 接口规格

### 4.1 ACLNN 接口（两段式）

```cpp
aclnnStatus aclnnGRUGetWorkspaceSize(
    const aclTensor *input, const aclTensorList *params, const aclTensor *hx,
    const aclTensor *batchSizes,
    bool hasBias, int64_t numLayers, double dropout, bool train, bool bidirection, bool batchFirst,
    aclTensor *output, aclTensor *hy,
    aclTensorList *rOut, aclTensorList *zOut, aclTensorList *nOut, aclTensorList *hnOut, aclTensorList *hOut,
    uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnGRU(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);
```

| 字段分组 | 字段名 | 类型 | 规格 |
|:---------|:-------|:-----|:-----|
| 输入 | input | FLOAT16/FLOAT32 | 定长 (T,B,I)/(B,T,I)，不定长 (sum(batch_size),I)；ND；支持非连续 |
| 输入 | params | aclTensorList | 长度 2·bScale·dScale·L（bScale=hasBias?2:1）；w_ih:[3H,cur_I]、w_hh:[3H,H]、b_ih/b_hh:[3H] |
| 可选输入 | hx | FLOAT16/FLOAT32 | (L·D,B,H)；空指针时 h₀=0 |
| 可选输入 | batchSizes | INT64 | (T,)；空指针为定长模式 |
| 属性 | hasBias/numLayers/dropout/train/bidirection/batchFirst | bool/int64/double/bool/bool/bool | numLayers≥1；dropout 占位 |
| 输出 | output | FLOAT16/FLOAT32 | 定长 (T,B,D·H)/(B,T,D·H)，不定长 (sum(batch_size),D·H) |
| 输出 | hy | FLOAT16/FLOAT32 | (L·D,B,H) |
| 可选输出 | rOut/zOut/nOut/hnOut/hOut | aclTensorList | 长度 D·L，train 模式必传；元素 (T,B,H)/不定长 (sum(batch_size),H) |

**错误码**：ACLNN_ERR_PARAM_NULLPTR（161001）——input/params/output/hy 空指针、train 模式门控输出空指针、params 或 train 模式门控输出列表存在空元素；ACLNN_ERR_PARAM_INVALID（161002）——dtype 不支持或不一致、列表长度不正确、numLayers<1（定长与不定长统一）、维度/shape 不符、定长双向 output 末维非偶数、输入/参数维度为负值（-1/-2 动态维标记）、不定长约束不满足。

### 4.2 算子定义（OpDef，L0 单层单向）

`op_host/gru_def.cpp` 以 OpDef 类注册算子定义（dtype 精确声明；动态 shape/rank/format flag；三平台 AddConfig）。注册字段规格：

| 字段 | 规格（dtype 约束由 OpDef 承载） |
|:-----|:-----|
| x | (T,B,I) 定长 / (sum(batch_size),I) 不定长；FLOAT16/FLOAT32 |
| wi / wh | 已转置权重 (I,3H) / (H,3H)；L2 编排时将 ACLNN 级 [3H,I]/[3H,H] 权重经 Transpose 后传入 L0，kernel/GEIR 直接调用方须同样传入已转置权重（tiling 以 wh 第 2 维（=3H）推导 H，传入未转置权重会发生整除截断） |
| bi / bh（可选） | (3H)；hasBias=false 时不传 |
| batch_sizes（可选） | (T,)，INT64；不定长模式 |
| init_h（可选） | (B,H)；空表示 h₀ 为零向量 |
| y / output_h | (T,B,H) 定长；output_h 不定长为紧凑最终隐状态 (B,H) |
| r / z / n / n_h | shape 同 y；n_h = W_hn·h_(t-1)+b_hn |
| direction | "UNIDIRECTIONAL" 正向 / "REDIRECTIONAL" 反向 |
| is_training | 是否训练模式（决定 r/z/n/n_h 是否写回有效值） |

多层/双向由 L2 按层×方向循环编排（Transpose/ConcatD/Slice/ViewCopy）。

## 5 支持数据类型

| # | dtype | Kernel 计算路径 |
|:--|:------|:----------------|
| 1 | float32 | 全程 FP32 |
| 2 | float16 | 输入/输出 FP16；matmul C 输出、门控激活、h_t 更新全 FP32 中间，输出 Cast 回 FP16（FP32 中间精度路径，AP-007） |

不支持：bfloat16、double、整型。约束：全部浮点 Tensor dtype 必须一致；batchSizes 仅 INT64。数据格式 ND；支持动态 shape/动态 rank；支持非连续 Tensor（内部转连续）。

## 6 精度要求

精度验证方式：**ttk 三方交叉校验 cross_check 2.1 标准 L2**——以 CPU 高精度 golden(g) 为真值，比较 NPU(t) 与 GPU 第三方实现(b) 相对 g 的误差比值。

**判定规则**（按 golden 值域分两路，逐输出张量独立判定）：

- **大值域**（|g| ≥ small_value）：三比值判据——mare_ratio = max(rel_npu)/max(rel_gpu) ≤ 10.0、mere_ratio ≤ 2.0、rmse_ratio ≤ 2.0（比值分母夹 small_value 底；无大值域元素记 N/A 不判 FAIL）。
- **小值域**（|g| < small_value）：误差计数比 err_npu/max(err_gpu,1) ≤ 2.0（small_value_atol 阈值）。
- **NaN/Inf 特殊位置**：t 与 g 或 b 数值匹配（或双方同为 NaN）即通过。
- small_value 阈值：fp16=2^-11 / fp32=2^-14；small_value_atol：fp16=2^-16 / fp32=2^-30。

**验收对象**：output、hy 及 train 模式全部 5 组门控输出，逐输出独立判定。验收结果（2026-08-25，950PR）：**100/100 PASS**（fp32 50 + fp16 50），见 `测试报告/`。

## 7 芯片类型

| 产品 | 是否支持 |
|:-----|:--------:|
| Ascend 950PR / Ascend 950DT | √ |
| Atlas A3 训练系列 / Atlas A3 推理系列 | √ |
| Atlas A2 训练系列 / Atlas A2 推理系列 | √ |
| Atlas 200I/500 A2 推理产品 | × |
| Atlas 推理系列产品 | × |
| Atlas 训练系列产品 | × |

三平台（ascend950/ascend910b/ascend910_93）单代码路径注册：平台参数（核数、UB/L1 大小）运行时动态获取，A5 资源红利（Cube 32 核、UB 248KB）经 tiling 自动生效。

## 8 调用方式

| 类别 | 描述 |
|:-----|:-----|
| 调用方式 | ACLNN 两段式（**本轮验收通路**，ttk kernel 模式） |
| 反向算子 | GRUBackward（aclnnGRUBackward，见 `../gru_grad/`） |

## 9 性能目标与资源约束

- **性能口径**：GPU 对标 `aten::gru`（远端 A100，ttk `--xpu-perf`），带宽与算力分别折算后加速比 ≥0.3。
- **资源约束**：workspace 由 tiling 按 shape 动态计算（inputMM + hiddenMM + 系统空间）；32B 对齐分块；usedCoreNum = AiCore 核数（MM 分块上限 = SetDim = 启动 block 数 = 向量网格上界三者一致；向量 nCnt 按整除切分保证 mCnt×nCnt ≤ 启动数；baseM ≤ 32 钳制已实施，防 DAV_3510 DataCopyPad blockCount 隐式上限静默丢零）。
- **已知风险（已实施钳制）**：DAV_3510 上 2D strided DataCopyPad blockCount 存在 ~29-32 行隐式上限（超限静默丢零），tiling 已实施 baseM≤32 钳制；建议 H=128/256/1024 fp16 用例回归验证。

## 10 可行性评估

### 10.1 交付件现状

| 交付件 | 状态 | 路径 |
|:-------|:-----|:-----|
| OpDef（三平台注册） | ✅ | operators/gru/op_host/gru_def.cpp |
| Tiling | ✅ | operators/gru/op_host/gru_tiling.h/.cpp |
| Kernel（MIX 单 Kernel） | ✅ | operators/gru/op_kernel/gru.cpp + gru_fp32.h |
| L2/L0 接口 | ✅ | operators/gru/op_api/aclnn_gru.cpp + gru.cpp |
| 接口文档 | ✅ | docs/aclnnGRU.md（工程内） |
| UT | ✅ | operators/gru/tests/ut/（op_host/op_api） |
| TTK 三方验收 | ✅ | 本目录 测试报告/（100/100 PASS）+ golden文件/gru.py |
| spec/DESIGN | ✅ | 本目录 spec.yaml + DESIGN.md |

### 10.2 风险与待确认项

| # | 风险/待确认 | 影响 | 建议 |
|:--|:-----------|:-----|:-----|
| 1 | A2/A3 无实机（编译 + 代码审查保障） | 三平台一致性 | 对照外部接口契约与数学语义审查 |
| 2 | GPU 远端环境阶段性不可达（跳板机 60023 转发失效） | cross_check 正式验收 | 验收期重试；恢复前 NPU vs golden 两方预筛（非正式口径） |
| 3 | 950 DataCopyPad strided blockCount 隐式上限（大 H fp16 可触限） | 静默丢零风险 | tiling 钳制 baseM≤32；H=128/256/1024 回归覆盖 |
| 4 | 不定长 + hx 空指针曾现 SIGSEGV（已修复：GetWorkspaceSize 判空） | 边界组合稳定性 | 已修复并通过 ST L0_005（396 万元素 maxAbs=0），需保持回归 |
| 5 | numLayers≥3 大 shape 组合可能超时 | 长尾性能 | tiling 优化或分批执行，文档标注约束 |
