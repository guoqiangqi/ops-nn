# Depthwise Conv2d_v2 NHWC 适配 — 原理与测试详解

| 项目 | 内容 |
|------|------|
| 分支 | `feat/depthwise-nhwc` |
| 目标芯片 | ascend950 (A5 / arch35) |
| 文档日期 | 2026-07-23 |
| 关联文档 | `depthwise_nhwc_test_report.md` / `depthwise_nhwc_950_test_guide.md` |

---

## 一、TTK 测试原理

### 1.1 三层测试架构

TTK(ops-test-kit)对应昇腾技术栈的三层,从底向上覆盖通路递增:

```
┌──────────────────────────────────────────────────┐
│  应用框架层  Torch · TensorFlow · ...             │  ← E2E 模式(覆盖全链路)
├──────────────────────────────────────────────────┤
│  引擎层     GE · ACLNN                           │  ← ACLNN 模式(覆盖编译+执行)
├──────────────────────────────────────────────────┤
│  算子层     AiCore · AiCpu                        │  ← Kernel 模式(覆盖编译+执行)
└──────────────────────────────────────────────────┘
```

模式由 CSV 表头自动判断:
- 无 `api_name` 列 → **Kernel 模式**
- 有 `api_name` 列且值以 `aclnn` 开头 → **ACLNN 模式**
- 有 `api_name` 列且值不以 `aclnn` 开头 → **E2E 模式**

### 1.2 Kernel 模式(本项目使用)

核心流程:
```
读 CSV → 生成输入(numpy) → 从源码编译 kernel(ccec) → 下发 NPU 执行 → 生成 golden(numpy) → 精度比对
```

#### 编译方式

| 方式 | 命令参数 | 原理 | 适用场景 |
|------|---------|------|---------|
| 动态 shape 编译(默认) | 无 | 维度为符号(-1),运行时适配 | 通用测试 |
| 静态 shape 编译 | `-c` | 按具体维度编译专用 kernel | 特定 shape 验证 |
| 二进制执行 | `-b release` | 使用预编译二进制,跳过编译 | 验证发布态 |

**重要:三个模式是独立开关,默认 Dyn 开启、Cst/Bin 关闭。`-c` 只开启 Cst,不会关闭 Dyn。若只想静态编译,必须用 `-c -d false`**,否则 TTK 会先跑动态编译(很慢),再跑静态编译。

| 开关 | 默认 | 开启 | 关闭 |
|------|------|------|------|
| Dyn(动态) | **开启** | (默认) | `-d false` |
| Cst(静态) | 关闭 | `-c` | (默认) |
| Bin(二进制) | 关闭 | `-b release` | (默认) |

**关键:TTK 自己调 ccec 从源码编译单个 kernel,不需要 build.sh 预构建 op 库**。

#### 精度比对

- NPU 输出 vs golden 逐元素比对
- 比对方式:`close`(绝对容差)/ `stat_rel_err`(统计相对误差)/ `cosine`(余弦相似度)
- 容差优先级:`--compare` > `Spec.tolerance` > CSV `precision_tolerances` > 默认

### 1.3 ACLNN 模式

核心流程:
```
读 CSV → 解析 aclnn*.h 头文件获取 API 签名 → 生成输入(torch) → 调 aclnnXXGetWorkspaceSize → 调 aclnnXX(NPU执行) → 生成 golden(torch) → 精度比对
```

与 Kernel 模式的关键差异:

| 维度 | Kernel 模式 | ACLNN 模式 |
|------|------------|-----------|
| 编译 kernel | 是(TTK 调 ccec 从源码编译) | 否(调用预构建的 aclnn C API) |
| 需要预构建 op 库 | 否 | 是 |
| golden 数据类型 | numpy.ndarray | torch.Tensor |
| 覆盖范围 | kernel 本身精度 | GE 编译 + tiling + kernel 全链路 |

### 1.4 Golden 机制

**Golden = 黄金参考值**(expected output),即"正确答案"。

在算子测试中,golden 是用独立于 NPU 的方式(CPU 上的 numpy/torch)计算出的参考结果,用来和 NPU 的实际输出做比对:

```
NPU 执行 kernel → 实际输出
                      ↓ 精度比对(eps 容差)
CPU 计算 golden  → 参考输出
```

本项目的 golden 实现(`conv/conv2d_v2/tests/assets/golden.py:196`):
```python
def conv2d_v2_golden(x, filter, bias=None, *, strides, pads, groups, data_format, ...):
    # 用 torch.nn.functional.conv2d 在 CPU 上算出"正确答案"
    out = torch.nn.functional.conv2d(input_torch, weight_torch, ...)
    return [out]
```

- NPU 上 kernel 用 fp16 计算 → 可能有精度损失
- CPU 上 golden 用 fp32 计算 → 作为"标准答案"
- 两者比对,差异在容差内即 PASS

### 1.5 Plugin 机制

TTK 的插件系统支持两种注册方式:

**旧式(`__golden__`/`__input__` 字典)**:
```python
__golden__ = {
    "kernel": {
        "conv2dv2": "conv2d_v2_golden"   # key=op_name, value=函数名
    }
}
```

**新式(TestSpec 类)**:
```python
__spec__ = {"conv2dv2": "Conv2dV2TestSpec"}
class Conv2dV2TestSpec:
    def golden(x, filter, *, strides, pads, **kwargs):
        return [result]
```

本项目使用旧式,注册在 `"kernel"` level 下,与 CSV 的 `op_name=conv2dv2` 匹配。

### 1.6 为什么 Kernel 模式最适合本场景

| 优势 | 说明 |
|------|------|
| 无需预构建 op 库 | 直接从源码编译单个 kernel |
| 内存极低 | 只编译 1 个 kernel(ccec 1 个进程) |
| 精度验证完整 | 编译→NPU 执行→golden 比对 |
| 快速迭代 | 改 kernel 代码后直接重跑 |

局限:不覆盖 GE 编译和 tiling 选路(已通过 UT 验证)。

---

## 二、Tiling 选路 UT 测试原理

### 2.1 什么是"tiling 选路"

Conv2d_v2 有多种 kernel 实现路径,host 侧 tiling 函数根据输入参数决定走哪条路径。决策结果编码在 tiling key 中,对应数值 `groupType`:

| groupType | 含义 | 对应 kernel |
|-----------|------|------------|
| 0 | NORMAL_CONV | 普通卷积 |
| 1 | ORI_GROUP_CONV | 原始分组卷积 |
| 2 | OPT_GROUP_CONV | 优化分组卷积(通用路径) |
| **3** | **OPT_SIMPLIFIED_GROUP_CONV** | **简化深度卷积核**(NHWC 适配目标) |

### 2.2 选路决策逻辑

核心函数:`GetGroupTypeVal()`(`conv2d_v2_base_tiling_tilingkey.cpp:24-61`)

```
输入: NHWC fmap + HWCN weight + groups=ci(depthwise)
  ↓
条件1: ci == groups?           → 是(depthwise 定义)
条件2: opType == "Conv2DV2"?   → 是
条件3: mSplitModeFlag?         → 是(M-split 模式)
条件4: L1 full-load?           → 是(小 shape 全载)
条件5: formatOk?               → 是(NHWC+HWCN 匹配)
条件6: dtypeOk?                → 是(fp16/bf16/fp32)
条件7: nDim == 1?              → 是(单核即可)
  ↓
全部满足 → return 3 (OPT_SIMPLIFIED_GROUP_CONV)
```

NHWC 适配的关键新增(条件5):
```cpp
bool formatOk = (descInfo_.fMapFormat == ge::FORMAT_NCHW &&
                 !IsWeightNZFormat(descInfo_.weightFormat)) ||
                (descInfo_.fMapFormat == ge::FORMAT_NHWC &&
                 descInfo_.weightFormat == ge::FORMAT_HWCN);  // NHWC 新增
```

### 2.3 UT 测试驱动过程

UT 用 `gert::TilingContextFaker` 模拟 GE 引擎,构造假的 `TilingContext`,直接调用真实的 tiling 函数。整个过程在 **host CPU 上运行,不需要 NPU**。

#### Step 1: 构造测试参数

```cpp
// 用例 507:
Conv2DParams{
    {1,16,16,16},      // fmShape (NHWC: N=1,H=16,W=16,C=16)
    {3,3,1,16},         // weightShape (HWCN: H=3,W=3,C=1,N=16=co)
    {1,1,1,1},          // pads
    {1,1},              // strides
    {1,1},              // dilations
    ge::DT_FLOAT16,     // dtype
    1, 0, false,        // hasBias, hasScale, enableHf32
    16,                 // groups (= ci = 16, depthwise 条件)
    "SPECIFIC",         // padMode
    false,              // isErrorCase
    "NHWC"              // format ← 触发 NHWC 路径
}
```

#### Step 2: 设置 format 和 shape

```cpp
fmapFormat = ge::FORMAT_NHWC;      // ← NHWC
weightFormat = ge::FORMAT_HWCN;    // ← HWCN
outputFormat = ge::FORMAT_NHWC;
featuremap = {{1, 16, 16, 16}, ...};  // N,H,W,C
weight = {{3, 3, 1, 16}, ...};        // H,W,C,N
```

#### Step 3: 构造假 TilingContext

```cpp
auto holder = gert::TilingContextFaker()
    .SetOpType("Conv2DV2")
    .NodeInputTd(0, DT_FLOAT16, FORMAT_NHWC, FORMAT_NHWC)   // fmap 格式
    .NodeInputTd(1, DT_FLOAT16, FORMAT_HWCN, FORMAT_HWCN)   // weight 格式
    .NodeAttrs({{"groups", 16}, {"data_format", "NHWC"}, ...})
    .PlatformInfo(...)      // 模拟 950 硬件 (NpuArch="3510")
    .Build();
```

关键点:
- `NodeInputTd(0, ..., FORMAT_NHWC)` → 设置 fmap 格式,使 `descInfo_.fMapFormat = FORMAT_NHWC`
- `NpuArch = "3510"` → 使 `GetSupportedFormats` 走 `DAV_3510` 分支(支持 NHWC+HWCN)

#### Step 4: 调用真实 tiling 函数

```cpp
auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv2DV2")->tiling;
EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
```

触发完整 tiling 调用链:
```
Conv2DV2TilingFunc
  → ConvTilingFunc
    → ConvTilingRegistry::DoTilingImpl
      → GetShapeAttrsInfo  (读取 format/dtype/shape/attrs)
        → GetDescInfo      (填充 descInfo_.fMapFormat = NHWC)
        → CheckInputDesc   (验证 NHWC+HWCN 在支持列表)
      → DoOpTiling
        → PrepareTiling    (计算 L1 full-load 等)
        → SetTilingKey
          → GetGroupTypeVal  ← 核心:判定 groupType=3
          → GET_TPL_TILING_KEY (编码 tilingKey=3386)
      → PostTiling (写回 tiling data)
```

#### Step 5: 验证结果

```cpp
EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);  // tiling 成功
auto buf = reinterpret_cast<TilingParam*>(...->GetData());
EXPECT_GE(tilingParam.batchDim, 1);   // tiling 参数有效
EXPECT_GE(tilingParam.groupDim, 1);
CheckValidTilingData(tilingParam, ...);  // 校验 tiling 数据合法性
```

### 2.4 为什么 UT 能校验通过

4 个前提条件全部满足:

| 前提 | 如何满足 | 证据 |
|------|---------|------|
| NHWC 格式被接受 | `SUPPORT_CONV2D_FORMAT_LIST` 含 `{NHWC,HWCN,NHWC}`;`NpuArch=3510` 走到该列表 | 无 format 报错 |
| 维度解析正确 | 修复后按 NHWC 顺序解析 fmShape/weightShape | 修复前 `coPerGroup=0`,修复后消失 |
| depthwise 条件满足 | `ci=16 == groups=16` | 用例参数 `groups=16, cin=16` |
| 6 个选路条件全满足 | formatOk+dtypeOk+opTypeOk+l1FullLoad+mSplitMode+singleCore | tiling key=3386, groupType=3 |

通过过程:
```
tiling_func 被调用
  ↓
GetShapeAttrsInfo 读取 context:
  fMapFormat = NHWC, weightFormat = HWCN, fMapDtype = FP16
  ci = 16, groups = 16
  ↓
CheckInputDesc → GetSupportedFormats:
  NpuArch = 3510 → SUPPORT_CONV2D_FORMAT_LIST
  {NHWC, HWCN, NHWC} 在列表 → 通过
  ↓
DoOpTiling → PrepareTiling:
  shape 小 → L1 full-load → mSplitMode → nDim=1
  ↓
SetTilingKey → GetGroupTypeVal:
  ci == groups → 16 == 16 → 继续
  formatOk → NHWC + HWCN → true
  dtypeOk → fp16 → true
  全部满足 → return 3
  ↓
tilingKey = 3386, groupType = 3
  ↓
tiling_func 返回 GRAPH_SUCCESS
  ↓
所有 EXPECT 断言通过 → PASS
```

### 2.5 UT 验证范围

| 验证了 | 没验证 |
|--------|--------|
| host tiling 对 NHWC+HWCN 的接受性 | kernel 在 NPU 上的实际计算精度 |
| GetGroupTypeVal 选路正确性(groupType=3) | kernel binary 能否编译通过 |
| tiling key 编码正确(3386) | tiling data 在 NPU 运行时是否生效 |
| tiling 参数合法性 | NHWC `if constexpr` 分支编译后正确性 |
| NCHW 回归无影响 | stride>1 / dilation>1 边界场景 |

**结论:UT 验证了"host 侧正确选择了简化核路径",kernel 计算精度需 TTK kernel 模式或 example e2e 在 950 设备上完成。**

---

## 三、参考文件

| 文件 | 说明 |
|------|------|
| `conv/conv2d_v2/op_host/op_tiling/arch35/conv2d_v2_base_tiling_tilingkey.cpp` | `GetGroupTypeVal()` 选路逻辑 |
| `conv/conv2d_v2/op_host/op_tiling/arch35/conv2d_v2_base_tiling.cpp` | tiling 入口 `DoOpTiling()` |
| `conv/common/op_host/op_tiling/arch35/conv_base.cpp` | `GetSupportedFormats()` 格式校验 |
| `conv/common/op_host/op_tiling/arch35/conv_base_utils.h` | `SUPPORT_CONV2D_FORMAT_LIST` 定义 |
| `conv/common/op_kernel/arch35/conv_tilingkey.h` | groupType 枚举定义 |
| `conv/conv2d_v2/tests/ut/op_tiling/test_conv2d_v2_ascendc_tiling.cpp` | UT 用例(505-510) |
| `conv/conv2d_v2/tests/st/arch35/ttk_kernel_conv2dv2_st.csv` | TTK kernel CSV 用例 |
| `conv/conv2d_v2/tests/assets/golden.py` | golden 插件(支持 NHWC) |
