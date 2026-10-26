# SyncResizeBilinearV2Grad

SyncResizeBilinearV2Grad 是双线性插值缩放算子 `SyncResizeBilinearV2`（华为 TF 适配 Sync 变体）的
反向传播算子：将缩放后特征的梯度 `grads` 按前向插值权重的转置散射回缩放前特征 `y`。相对 TF 原生
`ResizeBilinearGrad` 的扩展：`size`/`ori_image_size` 属性化（动态 shape 运行期同步），
`src_start_w`/`dst_start_w` 支持大图按宽切分并行 resize 后的坐标还原。

**本算子的 kernel 由 PyPTO-Pro DSL 编写**（`op_kernel/sync_resize_bilinear_v2_grad.py`），自 ops-cv 仓
（`image/sync_resize_bilinear_v2_grad`）迁移而来，是 PyPTO 算子经完整验证的实践：确定性 per-output
gather（无原子加，逐位可复现），覆盖原仓
`ops-cv ResizeBilinearV2Grad` arch35 `SimtDetermine` 模板 + canndev Sync 变体的裁剪语义。
归入 `pooling/` 分类（空间维度重采样算子族，nn 仓无 image 分类）。

## 交付件

| 交付件 | 路径 | 说明 |
| --- | --- | --- |
| OpDef | `op_host/sync_resize_bilinear_v2_grad_def.cpp` | 仅 DT_FLOAT × NCHW/NHWC（与 canndev 内置原型对齐），6 属性，仅 ascend950 |
| infershape | `op_host/sync_resize_bilinear_v2_grad_infershape.cpp` | y 跟随 original_image（shape/dtype），N/C 一致性校验 |
| tiling | `op_host/sync_resize_bilinear_v2_grad_tiling.cpp` | AscendC 方式 tiling，golden 公式计算 scale（含防除零特例） |
| kernel | `op_kernel/sync_resize_bilinear_v2_grad.py` | PyPTO-Pro SIMT 确定性 gather |
| GEIR 原型 | `op_graph/sync_resize_bilinear_v2_grad_proto.h` | `REG_OP(SyncResizeBilinearV2Grad)`，属性集与 GEIR 对齐 |
| UT | `tests/ut/` | tiling 10 例 / infershape 4 例 |
| golden | `tests/assets/golden.py` | CANN numpy golden（唯一覆盖 Sync 裁剪语义的实现） |

## 迁移适配记录（ops-cv → ops-nn）

| 适配点 | 说明 |
| --- | --- |
| 分类目录 | `image/` → `pooling/`（nn 仓无 image 分类，resize 与池化同属空间重采样算子族） |
| CMake 接入 | 重写为 nn 仓 PyPTO 接入族（参考 `examples/add_example_pypto`）：`require_pypto_pro` + `enable_pypto_kernel` + `add_all_modules_sources`；nn 仓 `add_tiling_sources` 内置 `pypto_include_tiling_gen()` 自动注入 codegen 头的 include 路径，无需 cv 仓的 `unset(PYPTO_GEN_DIR)` 规避技巧与手动 `target_include_directories` |
| tests CMake | nn 仓 UT 源由 `add_all_modules_sources` 内的 `add_all_ut_sources` 自动收集，`tests/` 三级 CMakeLists.txt 不再需要（不迁移） |
| UT 命名空间 | `Ops::Cv::AnyValue` → `Ops::NN::AnyValue`（两仓 UT 框架 `any_value.h` 仅命名空间不同） |
| UT tiling 框架签名 | nn 仓 `TilingContextPara` 构造无 `socVersion` 参数（cv 仓第 6 参为 socVersion 字符串），删除 UT 中 10 处 `"Ascend950PR"` 实参；`ExecuteTestCase` 签名两仓一致 |
| UT infershape 框架 | nn 仓 faker 头文件名为 `infer_shape_context_faker.h`（cv 仓为 `infershape_context_faker.h`），已替换；`ExecuteTestCase(para, result, expectOutputShape)` 三参签名两仓一致 |
| cv 专有头文件 | 移除 tiling.cpp 的 `#include "op_host/tiling_util.h"` 与 infershape.cpp 的 `#include "infershape_utils.h"`（cv 仓 `common/inc` 专有；nn 仓无此二头，且源文件未使用其中任何符号） |
| 编译告警 | 删除 tiling.cpp 中未使用的 `hIdx`/`wIdx` 局部变量（nn 仓 `-Wextra` 下产生 unused-variable 告警） |
| 目录 | 其余目录结构 1:1 保留（排除 `__pycache__` 运行产物） |

## 编译

```bash
source <ascend-toolkit>/set_env.sh
# PyPTO 算子要求构建 python 可导入 pypto_pro（cann-pypto run 包安装，或设置 PYTHONPATH）
bash build.sh --pkg --ops=sync_resize_bilinear_v2_grad --soc=ascend950
```

## 接入方式

在算子根目录 `CMakeLists.txt` 中接入（方式参考本仓 `examples/add_example_pypto`，PyPTO 接入先例）：

```cmake
require_pypto_pro(sync_resize_bilinear_v2_grad)
enable_pypto_kernel(sync_resize_bilinear_v2_grad)

set(SUPPORT_COMPUTE_UNIT "ascend950")
set(SUPPORT_TILING_DIR "arch35")
add_all_modules_sources(OPTYPE sync_resize_bilinear_v2_grad ACLNNTYPE aclnn_exclude
                        COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR})
```

- `require_pypto_pro(<op_name>)`：环境中没有 `pypto_pro` 时告警并跳过本算子，不会让整个 configure 失败。
- `enable_pypto_kernel(<op_file>)`：`<op_file>` 需与 `op_kernel/<op_file>.py`、算子定义里
  `ExtendCfgInfo("opFile.value", ...)` 三者保持一致；codegen 头的 include 路径由 nn 仓
  `add_tiling_sources` 内的 `pypto_include_tiling_gen()` 自动注入 tiling 目标（CMake 3.16 兼容），
  tiling 源文件显式 `#include` 这两个生成头。
- `add_all_modules_sources` 自动推断 host 目录（`op_host`）、收集 `tests/ut` 下的 UT 源，
  无需 `op_host/CMakeLists.txt` 与 `tests/` 各级 CMakeLists.txt
  （与 `pooling/adaptive_avg_pool2d` 等仓内算子一致）。

## 构建流程

`enable_pypto_kernel` 在 **configure 阶段**调用 `scripts/util/pypto_codegen.py` 对 kernel 的 `.py`
做 codegen，生成 `SyncResizeBilinearV2GradTiling_tiling.h`（tiling 结构体）与
`SyncResizeBilinearV2GradTilingKey_tilingkey.h`（ASCENDC_TPL tiling key）；codegen 目录由算子根
`CMakeLists.txt` 挂到 tiling target 的 include 路径，tiling 源文件**显式 include** 这两个头文件
（不依赖 `-include` 强制包含，规避 CMake < 3.18 的 `TARGET_DIRECTORY` 兼容性问题），因此 host 侧
tiling 无需手写结构体副本，与 kernel 共享同一份 tiling 布局。

**dtype 变体**经 kernel 的 `datatype=` schema 接入 AscendC 编译体系：OpDef 声明的每个
(grads, y) dtype 组合（×NCHW/NHWC 共 10 个变体）由构建系统传入 `-DORIG_DTYPE_GRADS=...` /
`-DORIG_DTYPE_Y=...` 宏，`pypto_compile_op` 据此对 kernel 做 dtype 特化编译（每个变体 1 个 tiling key，
共 10 次编译）。

**build 阶段**，本算子生成的 wrapper 调用 `pypto_compile_op` 而不是 `compile_op`，由它完成按
tiling key 的 codegen 并复用 AscendC 后端编出 kernel 二进制；tiling key 恒为 0（唯一确定性路径
`Deterministic=1`）。

## 算法与确定性

- **per-output gather**：每个输出元素由单线程独占，按
  `inStart = max(0, ceil((out-1+offset+srcStartW)*invScale-offset-dstStartW))` 反推贡献区间，
  区间内顺序累加（权重 `1-|clamp(src)-out|`）后单写输出，全程无原子加。
- **数值边界**：S_out<2 防除零（scale=0，该轴所有目标像素映射到源 0）；half_pixel 负坐标截断；
  上/下采样边界钳位（末行/列复制）；lerp 钳非负（正向权重恒非负）。
- **确定性验证**：同输入重跑 bitwise 一致；不同 block_dim（40/17/1）结果 bitwise 一致。
- **多核**：输出元素按核连续切分，`blockDim = min(coreNum, yTotal)`，kernel 内按
  `get_block_num()` 再做核内 256 线程分配。

## 芯片与 arch

仅注册 `ascend950`。PyPTO 的 codegen arch 由平台自动推导（本 toolkit 下为 a5/dav-c310），与
ascend950 匹配；如需支持其他芯片需先确认 `pypto_soc_to_arch` 的映射与 kernel 指令集可用性。

## 精度

FP32 累加；FP32 容差 1e-5（stat_rel_err 判据），仅支持 float32；golden 为 `tests/assets/golden.py`
（torch 接口实现；TTK L1 全量验证通过，失败例为满量程/±Inf/NaN 输入 fp32
溢出与抵消噪声等本征差异）。

## 已知限制

- **BF16 输出暂不支持**（SE 分析要求的 f32/f16/bf16 中收敛为 f32/f16）。根因：kernel 为
  SPMD 向量段标量实现（见下条），bisheng 后端不支持 bf16 的标量窄化转换
  （`fatal error: error in backend: not support bf16 type cast`）；bf16 转换可用的
  `vf.astype` 仅工作在 SIMD 寄存器路径，而标量结果进入寄存器路径需要 tile 标量写 +
  掩码/布局配合，工程代价与风险高。SE 分析的存量基线（canndev TIK）本身仅支持 FP32。
- **kernel 为 SPMD 标量实现而非 SIMT**：PyPTO 的 SIMT launch（`cce::async_invoke`）要求
  标准 `<<<numBlocks, dynUBufSize, stream>>>` launch 安装 warp 调度上下文（见 pto-isa
  MGATHER "Runtime Dispatch Requirement"）；自定义算子二进制（GE 图模式）路径按函数指针直接
  分发 kernel，跳过该初始化，SIMT kernel 在该路径下静默不执行。SPMD 形态在 JIT 与
  自定义算子二进制两条路径下行为一致。每核并行度从 256 SIMT 线程降为标量串行，功能与
  确定性不受影响；性能调优（vf 寄存器化 gather）为后续工作。
- **tile 批量输出存储 + 显式 mutex**：A5 实测并发标量 GM 写在同一 32B 块内不可靠（见
  pypto-pro KB），每核 gather 32 元素进 UB tile 后整块 `pl.store`。tile 组用 `mutex_ids=[0]`
  显式列表形式（`"auto"` 字符串形式依赖比 CI 9.2.0-beta.2 更新的 pypto）；`@pl.jit(auto_mutex=True)`
  下框架保证元素写与块存储的顺序，去掉屏障后后端软件流水会把末元素写重排到存储之后产生脏值。
- **扫描起点为纯整数闭式**（`(diff+step)//step`），不依赖浮点 scale 估计与 `pl.astype`
  （beta pypto 无标量 astype）；隐式类型提升（`int64*fp32→fp32`）承担数值转换，且整数起点
  对后端 FMA 收缩免疫。
