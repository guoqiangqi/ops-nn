# LpNormReduceV2

Lp 范数两步计算（LpNormReduceV2 → LpNormUpdateV2）的「归约段」L0 子算子，本仓
**PyPTO-Pro kernel 接入示例**：kernel 由 PyPTO DSL（`op_kernel/lp_norm_reduce_v2.py`）
编写并离线编译，host 侧交付（OpDef / tiling / infershape / aclnn）为标准 AscendC
工程结构。

## 算子语义

```
y = Σ|x|^p        沿 axes 归约（空 axes = 全轴，负轴按 +rank 折算）
```

- `p=0`：非零计数 `y = Σ[x≠0]`
- `p=±inf`：`max|x| / min|x|`（Float 属性无法稳定携带 ±inf，全链路按家族约定编码为
  `2147483647.0 / -2147483648.0`，tiling 侧 isclose 识别）
- 一般 `p>0`：幂求和；`p=2` 特化为平方和连乘（主流场景 RMSNorm/梯度裁剪），
  其余 p 走 `exp(p·ln|x|)`（运行时 p_val，语义同 canndev PLogExp/PDyn 模板）
- 本算子不做 1/p 开方；`epsilon` 属性为与 LpNormUpdateV2 家族签名对齐保留，
  Reduce 段不参与计算
- dtype：fp16/fp32/bf16（输出=输入 dtype），fp16/bf16 核内升 fp32 计算、输出按
  CAST_RINT（最近偶舍入）还原
- 确定性：无跨核 atomic，每行在单核内按固定归约树归约，无 workspace

## 接口

| 项 | 内容 |
| --- | --- |
| GEIR 原型 | 沿用公共扩展头 `op_nn_proto_extend.h` 的 `REG_OP(LpNormReduceV2)`（本目录不重复注册） |
| OpDef | `op_host/lp_norm_reduce_v2_def.cpp`，注册名 `LpNormReduceV2`，仅 ascend950 |
| aclnn | `ACLNNTYPE aclnn` 自动生成：`aclnnLpNormReduceV2GetWorkspaceSize` / `aclnnLpNormReduceV2` |
| 输入/输出 | `x: fp16/fp32/bf16 ND` → `y: 同 dtype`，shape 由 axes+keepdim 推导 |
| 属性 | `p(Float,2.0)` `axes(ListInt,{})` `keepdim(Bool,false)` `epsilon(Float,1e-12)` |

## 已知约束（相对 canndev TBE 版本）

- **非连续 axes（如 `{0,2}`）通过多段 fiber 循环通路支持，rank≤8 内轴集合无限制**：
  归约轴拆单轴段，外层段 ≤6、mid 轴（前缀非归约轴 + 夹层非归约轴的合并计数）≤6
  ——恰好覆盖 rank≤8 的全部合法轴集合（多段要求 ≥2 归约轴 + ≥1 夹层轴，故
  segs=#reduce−1≤6、mid≤#非归约轴≤6）。注意 ≥2 前缀轴时全部并入 mid（多前缀轴
  行块 stride 不均匀）。浅结构（≤3 槽）与深结构（4..6 槽）使用独立 TilingKey
  模板：浅模板与历史版本逐字节一致（已支持形状性能零影响），深模板为新增性能。
- 输入张量任意维长度为 0 时 tiling 拒绝（±inf 无单位元；求和类空归约按 aclnn
  家族约定由 API 层 FillScalar 填 0，不进入 kernel）。
- 仅注册 ascend950（PyPTO arch 自动推导 a5）。其他芯片需先确认 kernel 指令集后
  扩展 `AICore().AddConfig`。

## 编译

```bash
source <ascend-toolkit>/set_env.sh
bash build.sh --pkg --soc=ascend950 --ops=lp_norm_reduce_v2
```

## 接入方式（PyPTO 算子通用步骤）

在算子 `op_host/CMakeLists.txt` 中，于 `add_modules_sources` **之前**加两行（本目录已按此接入）：

```cmake
require_pypto_pro(lp_norm_reduce_v2)
enable_pypto_kernel(lp_norm_reduce_v2)

add_modules_sources(... OPTYPE lp_norm_reduce_v2 ACLNNTYPE aclnn ...)
```

- `require_pypto_pro(<op_name>)`：环境中没有 `pypto_pro` 时告警并跳过本算子，不会让
  整个 configure 失败。
- `enable_pypto_kernel(<op_file>)`：`<op_file>` 需与 `op_kernel/<op_file>.py`、算子定义里
  `ExtendCfgInfo("opFile.value", ...)` 三者保持一致。

`enable_pypto_kernel` 在 **configure 阶段**调用 `scripts/util/pypto_codegen.py` 对
kernel 的 `.py` 做 codegen：

| 产物 | 用途 |
| --- | --- |
| `LpNormReduceV2Tiling_tiling.h` | tiling 结构体，host 侧 tiling 直接使用 |
| `LpNormReduceV2TilingKey_tilingkey.h` | `ASCENDC_TPL` tiling key 声明 |
| `lp_norm_reduce_v2_pypto_infer.cpp` | 供 `.i` infer 使用的自包含源码（build 阶段产出） |

tiling 的 codegen 目录会以 `target_include_directories` 注入 tiling 目标的 include
路径，`*_tiling*.cpp` 需**显式 include** 生成的头文件（顺序：tilingkey 在前，tiling
在后）。**build 阶段**，wrapper（`<build>/tbe/dynamic/<op_file>.py`）调用
`pypto_compile_op` 按 (TilingKey, datatype) 组合编出 kernel 二进制：
TilingKey 含 `Mode`（6 个 p 分支）× `Inner`（2 条数据通路），datatype 特化
fp16/fp32/bf16 三份。

## kernel 设计要点（双通路）

tiling 将归约轴融合为单个连续段 `[k, m]`：`outer = ∏x[0..k)`、`R = ∏x[k..m]`、
`inner = ∏x[m+1..)`，输出 y 恒为 `outer*inner` 个连续元素（与 keepdim 无关）。

- **通路 1（inner==1，TilingKey Inner=0）**：视图 `[outer, R]`，`[16,128]` tile 行归约
  （`pl.sum/maximum/minimum(dim=0)` → DN `[16,1]`），跨块部分和在同地址 `[1,16]`
  RowMajor alias 上累加（DN tile 上的标量链会运行时 fault），store 经 y 视图
  `[1, outer]`。
- **通路 2（inner>1，TilingKey Inner=1）**：视图 `[outer, R*inner]`（列 stride 恒 1），
  r 外层循环 + t 窗口内层，每 r 载入 `[16,128]` 后按 (o,t) 元素级累加——acc 即输出块，
  store 经 y 视图 `[outer, inner]`。

> 注：当前工具链（CANN 9.3.0）GM tile 搬运对列 stride≠1 的支持不完整（实测截断），
> 因此两通路都要求列方向 stride=1，这也是「axes 单连续段」约束的来源。

## 调用说明

aclnn 接口由算子定义自动生成，无需在 `op_api/` 目录下手写源码；生成的头文件为
`aclnn_lp_norm_reduce_v2.h`，两段式接口为 `aclnnLpNormReduceV2GetWorkspaceSize` 与
`aclnnLpNormReduceV2`。

| 调用方式 | 调用样例 |
| --- | --- |
| aclnn 调用 | [examples/test_aclnn_lp_norm_reduce_v2.cpp](./examples/test_aclnn_lp_norm_reduce_v2.cpp) |

编译、安装并运行该样例：

```bash
bash build.sh --pkg --soc=ascend950 --ops=lp_norm_reduce_v2
./build_out/cann-ops-nn-*linux*.run
# 参见 docs/zh/invocation/quick_op_invocation.md 完成算子编译和验证
```

## 验证状态

- PyPTO kernel 原型在线 JIT 验证（Ascend950PR / CANN 9.3.0）：33 个功能用例
  （双通路 × 6 p 模式 × 3 dtype、行/列尾块、多核、全归约、尾部多轴、负轴、
  R 最长 12345）+ 18 个特殊值用例（NaN 传播、±0、±inf 输入、大数值、分数 p、
  fp16 溢出）全部通过，且复跑结果位稳定。
- host tiling UT：`tests/ut/op_host/test_lp_norm_reduce_v2_tiling.cpp`（轴融合、
  TilingKey 路由互异性、BlockDim、非法输入拒绝、空输出空转）。
