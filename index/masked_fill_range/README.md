# MaskedFillRange（PyPTO-Pro kernel，ascend950）

区间条件填充算子：对 `x` 沿 `axis` 维将每一行的 `[start, end)` 左闭右开区间替换
为 `value`，多轮（round）按顺序覆盖，后轮胜出；区间外元素比特级保留 `x` 原值。
kernel 由 PyPTO DSL 编写（`op_kernel/masked_fill_range.py`），经
`enable_pypto_kernel` 接入 ops-nn 的 AscendC 构建体系。

## 语义（验收基准：需求 SE 分析 / ST-golden）

| 输入维度 | axis | 行为 |
| --- | --- | --- |
| 1D | 0 | 单行区间填充 |
| 2D | 任意 | 恒按最后一维逐行填充（axis 仅归一化校验） |
| 3D | 0 / 2 / -1 | 按 (n, c) 行沿最后一维填充，窗口来自 batch n |
| 3D | 1 | 通道填充 `y[:, K, :] = value[i]`，`K = ∪_b [start[i,b], end[i,b])` |

## 接口

```
MaskedFillRange(x: T, start: int32[num, B], end: int32[num, B], value: T[num], axis: int(req)) -> y: T
T ∈ {FLOAT, FLOAT16, INT32, INT8}，x/value/y 同 dtype；x 为 1D/2D/3D ND，
元素数 ≤ 2^30；start/end 同形 2D int32；axis ∈ [-dim, dim-1]（负值归一化，
修复老实现 `abs(axis)` 误杀 `axis=-dim` 的缺陷）。
约束：num（axis=1 折叠后 run 数）≤ 128。
```

aclnn 接口由算子定义自动生成（`aclnnMaskedFillRangeGetWorkspaceSize` /
`aclnnMaskedFillRange`），无需手写 `op_api` 源码。

## 目录

```
masked_fill_range/
├── CMakeLists.txt              # require_pypto_pro + enable_pypto_kernel + 芯片隔离
├── op_kernel/masked_fill_range.py   # PyPTO-Pro kernel（OPC 形态：Ptr+TilingData+workspace）
├── op_host/
│   ├── masked_fill_range_def.cpp         # OpDef（仅注册 ascend950）
│   ├── masked_fill_range_tiling.cpp      # host tiling（折叠 + TilingData + GET_TPL_TILING_KEY）
│   └── masked_fill_range_infershape.cpp  # y.shape/y.dtype = x
└── tests/ut/op_host/test_masked_fill_range_tiling.cpp   # tiling UT（合法/非法用例）
```

## 编译（需可访问 cann-cmake 的构建环境）

```bash
source <ascend-toolkit>/set_env.sh
bash build.sh --pkg --ops=masked_fill_range --soc=ascend950
# host tiling UT：
bash build.sh --ut_mode=ophost --ops=masked_fill_range --soc=ascend950
```

`enable_pypto_kernel(masked_fill_range)` 在 configure 阶段对
`op_kernel/masked_fill_range.py` 做 codegen（`scripts/util/pypto_codegen.py`），
生成 `MaskedFillRangeTiling_tiling.h` / `MaskedFillRangeTilingKey_tilingkey.h`，
经 `pypto_include_tiling_gen()` 注入 tiling 目标 include 路径，host 与 kernel
共享同一份 tiling 布局与 tiling-key 位分配。build 阶段 wrapper 调用
`pypto_compile_op`（`PYPTO_JIT_ARCH=a5`），复用 AscendC 后端编出 kernel 二进制。

## TilingKey（bit2-0）

| 字段 | 位 | 取值 | 选择规则（host） |
| --- | --- | --- | --- |
| Dtype | 1-0 | 0=FP32 1=FP16 2=INT32 3=INT8 | x.dtype |
| Win | 2 | 1=向量比较域 0=前缀掩码域 | 32-bit dtype 且 rounds*batches ≤ 64 时取 1，否则 0 |

TilingData（与 kernel `MaskedFillRangeTiling` dataclass 一一对应）：
`rows / cols / rounds / batches / repeat`。blockDim = min(AIV 核数, rows)；
workspace = 0。

## 芯片隔离（A2/A3 保护）

- `masked_fill_range_def.cpp` 只 `AICore().AddConfig("ascend950", ...)`：
  ascend910b / ascend910_93（arch22）不注册本算子，其 ops-info、tiling 库与
  kernel 二进制均不含 MaskedFillRange，既有 A2/A3 构建与运行不受影响。
- 算子 `CMakeLists.txt` 的 `SUPPORT_COMPUTE_UNIT` 仅含 `ascend950`；多 SoC
  联合构建时本算子的 kernel 只对 ascend950 计算单元生成。
- PyPTO codegen arch 由 `pypto_soc_to_arch` 固定映射（ascend950→a5），不会
  影响其它 SoC 的编译单元（`pypto_jit_arch_env` 只对启用了 PyPTO kernel 的
  SoC 导出 `PYPTO_JIT_ARCH`）。

## kernel 设计（与在线 JIT 验证版一致）

- 行唯一 writer：grid-stride 行分配，任何 shape 免跨核同步（消除老 tik 实现
  的 GM barrier 兜底）。
- Win=1（FP32/INT32，rounds*batches ≤ 64）：整 tile 单次 VF，arange 列坐标 +
  链式向量比较 + gather 提取每轮 s/e/v，寄存器累积，每 64-lane chunk 一次
  load/store，无 mem_bar。
- Win=0（其余）：JIT 标量边界 + 数据 dtype 粒度 count 前缀掩码
  `prefix(el) & ~prefix(sl)` + `vf.select`；INT8 整 tile/轮、FP16 每 chunk
  两种粒度（按 key 常量折叠）；跨 VF 调用同 tile 读写由 tile group
  auto_mutex 排序。
- 纯选择/搬运：四种 dtype 全部 bit-exact，INT8 无老实现的 fp16 vconv 绕道。
- UB 峰值 = 2×16384×elem + 3×128×4 ≤ 135168 B < 262144 B（规范化 Vec 容量）；
  无 L1/L0/Acc、无 GM workspace。

## 已完成验证 / 待联网复验

- ✅ OPC codegen 头生成通过（`generate_binary_headers`，arch=3510）
- ✅ kernel 在线等价 13/13（全 dtype × 全 axis × 双 Win 路径 × 多 tile ×
  代表 shape [32,64,1688]，bit-exact 对照独立 CPU golden）
- ✅ host 源文件 `g++ -fsyntax-only` 通过（含真实生成的 tiling/tilingkey 头）
- ✅ 交付件规范自检（对照 `pypto-pro-cann-delivery`：参数序 inputs→outputs→
  workspace→tiling、Ptr+TilingData、单 @pl.jit、opFile/value 三处一致、
  GET_TPL_TILING_KEY 非手工编码、TilingParse/CompileInfo 注册、UT 覆盖
  合法+非法+负 axis 边界）
- ⏳ 仓级 cmake configure / build：被 `cann-cmake`（fetch_cann_cmake.cmake 自
  gitcode/OBS 拉取 `cmake-master-058.tar.gz`）网络不可达阻塞。本环境仅
  `mirrors.tools.huawei.com/pypi` 可达且该源无此构件。需在可达网络执行：
  `bash build.sh --pkg --ops=masked_fill_range --soc=ascend950`（首次 configure
  自动拉取 cann-cmake 并缓存到 `build/_deps`）。
