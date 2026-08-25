# ApplyCamePart3 详细设计

## 修订记录

| 版本 | 日期 | 修改人 | 修改内容 |
|---|---|---|---|
| V1.0 | 2026-08-17 | chensi79 | 初始 arch35 设计 |
| V1.1 | 2026-08-24 | yanzhi2024、chensi79 | 增补 ACLNN 接入、二分归约与 FP32 归约顺序 |
| V1.2 | 2026-08-25 | chensi79 | 增补 A5 轴/总和精度方案与 `m_out` 补偿路径，统一 `__simd_vf__` 结构 |

## 1. 总体结构

```text
op_graph/proto
      │
      ├── op_host/infershape + arch35 tiling
      │                         │
      │                         └── tiling data + workspace layout
      └── op_kernel/arch35 RegBase AIV kernel
```

算子注册为 `ApplyCamePart3`，kernel 文件名为 `apply_came_part3`。CMake 使用
`add_all_modules_sources(... ACLNNTYPE aclnn ...)` 收集 host 源，并从 OpDef
自动生成 `aclnnApplyCamePart3` 头文件和接口实现，打入 vendor-local
`libcust_opapi.so`。生成 wrapper 的 SoC 支持列表包含 Ascend 950，executor 按
op type `ApplyCamePart3` 派发到本仓 kernel，避免回落到官方 `libopapi.so` 的旧
SoC 支持列表。

## 2. Tiling 设计

### 2.1 切分方向

- `N >= M`：按行切分。每个核独占一段行，直接得到对应 `sum_u_r`；各核把列部分和写入 workspace，第二阶段合并为 `sum_u_c`。
- `N < M`：按列切分。每个核独占一段列，直接得到对应 `sum_u_c`；各核把行部分和写入 workspace，第二阶段合并为 `sum_u_r`。

该选择使跨核归约轴取较短维度，并让矩阵主体按连续列块访问。

### 2.2 多核参数

```text
split_axis   = N (row mode) or M (column mode)
partial_axis = M (row mode) or N (column mode)
split_factor = align_up(ceil_div(split_axis, aiv_core_num), alignment)
used_cores   = ceil_div(split_axis, split_factor)
partial_stride = align_up(partial_axis, 8)
merge_factor = align_up(ceil_div(partial_axis, used_cores), 8)
```

行切分的 alignment 根据 `M` 与 32B moment block 的最大公约数确定，列切分按一个完整 moment block 对齐。最大使用 64 个 AIV 核。

### 2.3 UB 预算

每个 tile 同时占用：

- `u` FP32 输入；
- 输入 `m` 和输出 `m` 两个 moment dtype buffer；
- FP32 merge 输入；
- FP32 列归约树。树的第 0 段为当前行的 `stat`，后续各段分别保存
  `1/2/4/...` 行规模的普通 FP32 partial；
- 32B scalar buffer 和 2 KiB 分阶段复用的 UB 归约状态。主体计算阶段前
  64 个 FP32 元素保存 tile scalar tree，其余 448 个元素作为行方向
  repeat partial scratch；最终总和阶段前 128 个元素改为 64 路
  high/low 补偿累加状态。

主 buffer 单元素字节数为 `3 * sizeof(float) + 2 * sizeof(moment)`，从 UB 总量中预留 4 KiB 后计算 `ubFactor`，并向下对齐到 64 个 FP32 元素。

## 3. Kernel 流程

1. 通过 `DataCopyPad` 将四个 FP32 标量搬入 UB 后读取；缺省 `global_shape` 时使用 tiling 中的本地 `N/M`，否则同样先将 `[2]` 搬入 UB。
2. 计算 `inverse_clip = 1 / max(1, sum_square_u/(global_N*global_M)/clip_threshold)`。
3. 初始化本核的直接输出或 partial workspace，并执行 `SyncAll`。
4. 按 UB tile 搬入一行中的连续列段，计算 `u_hat` 和 `stat`。`stat`
   路径按等价式 `beta1 * (u_hat - m_in)` 后平方，再以 `MulAddDst`
   融合加入 `epsilon`，减少 `u_hat - m_new` 路径的中间舍入。
5. `use_first_moment=true` 时，计算
   `m_out = m_in * beta1 + u_hat * (1 - beta1)`：先以 `Muls` 得到两个 FP32
   乘积高位，再以 `MulAddDst` 恢复两个乘积残差，使用 TwoSum 恢复
   高位和的加法残差，最后统一规整到 FP32。NaN/Inf 场景选择未补偿的
   两乘积高位和，保留 IEEE 分类。`use_first_moment=false` 时跳过该补偿路径，
   `m_out` 返回 `m_in`，`stat` 路径不受输出选择影响。
6. moment 为 FP16/BF16 时先解包并转换为 FP32；输出 `m` 在写回前按
   RINT 转回原 dtype。FP32 输出直接写回补偿规整结果。
7. 行方向先对每个 64 元素 repeat 执行 `Reduce(SUM)`，再将这些 partial
   按固定二分树折叠；列方向使用二进制层级槽在线两两折叠行 partial。
   完成的列 partial 写入 workspace。
8. `SyncAll` 后，各核合并其负责的跨核归约输出。通用二维 shape 保留既有
   power-of-two fold；一维 shape 采用相邻 producer 两两折叠，使直接输出轴和
   跨核轴的累加顺序一致。
9. 再次 `SyncAll` 后，核 0 从已完成的 `sum_u_r` 生成 `[1]` 的 `sum_u_rc`：
   整 64 元素段以 64 路 FP32 TwoSum high/low 状态跨 tile 累加，最后对 lane
   和尾部再做补偿合并。这使行切和列切统一使用同一个完整行投影。
   `beta1=0` 时 `stat` 退化为常量项，行和已发生一次舍入；该场景使用本地
   tile total 的 producer 平衡树，避免精确地再次归约行和导致系统性双重舍入。

## 4. Workspace 布局

host 返回的 workspace 大小为：

```text
16 MiB system workspace
+ used_cores * partial_stride * sizeof(float)
+ used_cores * 8 * sizeof(float)
```

kernel 通过 `GetUserWorkspace` 跳过系统区。用户区前半段存每核的行/列
partial，后半段按 8 个 FP32 元素一个 slot 保存每核 tile total，保证每个
slot 32B 对齐。通用总和路径在跨核行和完成后重新扫描 `sum_u_r`；
tile total slot 保留给 `beta1=0` 的平衡树退化路径。

## 5. RegBase API 与同步

- 搬运：`DataCopyPad`，用于非 32B 对齐尾块。
- 向量：`CreateMask`、`UpdateMask`、`LoadAlign`、`StoreAlign`、`Cast`、`Duplicate`、`Muls`、
  `MulAddDst`、`Add`、`Sub`、`Compare`、`Select`、`Reduce`、`LocalMemBar`。
- 尾块：`UpdateMask(remain)`控制有效元素，padding不参与计算。
- VF结构：寄存器操作直接位于 `__simd_vf__` 函数体，不额外嵌套 `__VEC_SCOPE__`。
- VF控制流：按 [SIMD VF 编程约束](https://gitcode.com/cann/cann-samples/blob/master/Samples/1_Features/hardware_features/simd_vf_constraints/README.md)，Scalar侧预计算初始`foldPoint`、stage数和paired-block数；六个`__simd_vf__`及三个`__simd_callee__`调用链内不含运行时`if`、`while`、三元表达式、`break`或`continue`，只保留`uint16_t`规范`for`和编译期`if constexpr`，最大语法嵌套两层。内层边界在该次内层循环期间不变，已消除直接 mutable-bound 违规；后续 stage 的边界仍由外层 loop-carried 状态计算，因此只声称源码约束和 arch35 目标构建通过，不凭源码声称已生成特定的嵌套 VLOOP。
- 同步：队列 EnQue/DeQue 管理 MTE2/V；显式 event 同步 V/MTE3、V/S、S/MTE3；跨核阶段使用 `SyncAll`。
- 确定性：`ENABLE_DETERMINISTIC()`、schedule mode 1、固定 producer 合并顺序。

## 6. 正确性不变量

- 行切分时每个 `sum_u_r[row]` 只有一个核写；列切分时每个 `sum_u_c[col]` 只有一个核写。
- 需要跨核合并的轴只写 workspace，合并阶段每个输出段仅由一个核写。
- `use_first_moment=true` 仅在 `m_out` 路径启用 TwoProduct/TwoSum 补偿计算；
  `use_first_moment=false` 跳过更新计算并返回 `m_in`。两条路径的 `stat` 和三个
  归约输出完全一致。
- 每个有效矩阵元素恰好参与一次 `stat` 计算，三个输出由同一份 `stat` 派生。

## 7. 边界与验证口径

- host 不读取输入 Tensor 数值；`clip_threshold=0`、非有限标量或非正 `global_shape` 均按 A2 的 FP32/IEEE 分支执行，不做额外拒绝。
- 本仓 custom package 安装自动生成的 `aclnn_apply_came_part3.h`；ACLNN 验证
  编译、链接并加载 vendor-local `libcust_opapi.so`。真机验证确认
  `sum_u_rc=[1]` 为合法契约；旧 canndev GE shape UT 使用的标量 `[]` 会在
  ACLNN `GetWorkspaceSize` 阶段被拒绝。
- 跨核partial使用workspace和全核同步，以保证通用shape与确定性。
- `m_out` 补偿路径经 1000 个 CPU 公式 case、6 个严格判据 A/B case 和 108 个
  冻结 case 回放验证；三个归约输出在修改前后 bytewise 一致。详见
  [精度调试总结](./precision-debug-summary.md)。
- GEIR以动态图构图、编译、执行、四输出三方cross-check和XPU `device_us`作为通路证据。GEIR runner不产出kernel runner的binary OOB token；内存/OOB由800条release-kernel泛化用例单独覆盖。
- 本仓ACLNN接口仅对shape为`[1]`的`sum_u_rc`及其余合法契约声称执行支持；shape为`[]`的负例用于验证参数拒绝，不计入合法通路数。
- 性能以Ascend 950发布二进制上板数据为准；A100对照使用等价PyTorch Tensor组合的`torch.compile(fullgraph=True)`结果，不把它描述为融合ApplyCamePart3 API。
- VF控制流改造的因果效果采用同设备A/B/A括号测试；正式性能门禁采用200条release-binary与A100同名case逐条比较。
