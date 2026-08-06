# ExtendConvTranspose 双输出风险整改实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不破坏既有单输出图和 `Conv3DBackpropInputV2` 调用方的前提下，闭环 ExtendConvTranspose 双输出在算子原型、推形、内核、FusionPass、整图精度及性能上的风险。

**Architecture:** `ops-nn` 以“第二输出可选、运行时由 `y1` 地址决定是否执行第二次写回”为唯一内核契约；`canndev_all` 仅在双 FixPipe 拓扑下连接 `y1/scale1` 并置 `dual_output=true`。两仓通过固定的输入输出序号、dtype/format 矩阵和单输出语义进行契约测试，公共 Conv3D Backprop 模板保持默认单输出实例化和资源行为不变。

**Tech Stack:** C++17、Ascend C、GE/GERT、CMake、GoogleTest、ATC/OM、Ascend 950 真机精度与性能环境。

## Global Constraints

- `ops-nn` 基线为 `master@fd6e3601c`，整改分支起点为 `support_double_output@15fbebc98`。
- `canndev_all` 基线为 `master@f6ddf1fb7d`，整改分支起点为 `support_double_output@187017dc04`。
- 正式接口固定为 `input[4]=scale0`、`input[5]=scale1`、`output[0]=y0`、`output[1]=y1`、属性 `dual_output`。
- 输出仅支持 `DT_INT8` 与 `DT_FLOAT16`，`y0/y1` 均使用 `NCDHW`。
- 双输出必须覆盖 `int8/float16`、`float16/int8`、`int8/int8`、`float16/float16`。
- 单输出图只连接 `y0`，不得执行第二次写回；缺失 `DTYPE_Y1` 时以内核内部别名回退到 `DTYPE_Y0`，但不得由此创建 `y1` 计算。
- 两路 FixPipe 的 Relu 状态必须一致；超过两个 FixPipe 或双 FixPipe 与其他消费者并存时拒绝融合。
- A16W16 的零 `fixed_shift_value` 归一为 42，A16W8 归一为 13，已有非零值保持不变。
- 每个任务形成独立、可回滚提交；在单输出功能和性能门禁通过前，不提取或扩大公共双输出写回重构。
- Windows 工作区只做静态检查；编译、UT、ATC/OM、精度和性能命令在配置好 CANN/Ascend C 的 Linux 环境执行。

---

## 风险与整改任务映射

| 风险编号 | 风险 | 等级 | 整改任务 | 退出条件 |
|---|---|---:|---|---|
| R1 | 单输出 OpDesc 因 `y1` 必选而选型失败 | P0 | Task 1 | 单输出信息库匹配、推形 UT 和 OM 编译通过 |
| R2 | 单输出推形强依赖 `y1` shape | P0 | Task 1 | 1 输出与 2 输出 context 均返回成功 |
| R3 | 单输出 kernel 无条件访问 `y1`/`DTYPE_Y1` | P0 | Task 2 | 无 `DTYPE_Y1` 变体编译通过，空 `y1` 不写回 |
| R4 | `scale1L1Que_` 影响单输出资源和性能 | P0 | Task 3、Task 9 | 单输出不申请/释放第二 queue，性能无显著回退 |
| R5 | 公共 Conv3D Backprop 模板影响其他算子 | P0 | Task 4 | ABI/模板实例与 `Conv3DBackpropInputV2` 回归通过 |
| R6 | 临时替换 scale 状态在提前返回时未恢复 | P0 | Task 3 | 所有分支无跨输出状态泄漏，连续调用测试通过 |
| R7 | 四种 dtype、标量/向量 scale 覆盖不足 | P1 | Task 5 | host/kernel 自动化矩阵全通过 |
| R8 | init-output、Split-K、HW rearrange、SmallKernel 漏测 | P1 | Task 6 | 每条特殊路径至少一个精度用例通过 |
| R9 | `dual_output/dtype0/dtype1` 上下游语义不一致 | P0 | Task 7、Task 8 | 契约测试证明属性只承载图语义，kernel 由地址/描述驱动 |
| R10 | FusionPass 双输出顺序依赖 peer anchor 遍历 | P0 | Task 7 | 不同构图/序列化顺序得到稳定分支映射 |
| R11 | FusionPass 缺少返回值检查和拓扑 UT | P1 | Task 7 | 失败在描述更新处显式返回，合法/拒绝拓扑均有 UT |
| R12 | fixed shift 改动影响既有单输出精度 | P1 | Task 7、Task 8 | 42/13/非零保持三类精度回归通过 |

## 文件结构与职责

### `ops-nn`

- Modify: `conv/extend_conv_transpose/op_graph/extend_conv_transpose_proto.h` — 对外原型，声明可选第二输出。
- Modify: `conv/extend_conv_transpose/op_host/extend_conv_transpose_def.cpp` — Ascend 950 信息库参数类型和 8 组 dtype/format 组合。
- Modify: `conv/extend_conv_transpose/op_host/extend_conv_transpose_infershape.cpp` — 单/双输出安全推形。
- Modify: `conv/extend_conv_transpose/op_kernel/extend_conv_transpose.cpp` — 单输出编译回退和空 `y1` 运行时保护。
- Modify: `conv/extend_conv_transpose/tests/ut/op_host/test_extend_conv_transpose_infershape.cpp` — 单/双输出静态、动态推形回归。
- Modify: `conv/extend_conv_transpose/tests/ut/op_host/test_extend_conv_transpose_tiling.cpp` — 单输出与四种双输出描述/tiling 矩阵。
- Create: `conv/extend_conv_transpose/tests/ut/op_kernel/test_extend_conv_transpose.cpp` — RowC、KernelSplit、SmallKernel 与特殊写回路径精度测试。
- Create: `conv/extend_conv_transpose/tests/ut/op_kernel/CMakeLists.txt` — 注册 ExtendConvTranspose kernel UT。
- Modify: `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_impl_base.h` — 第二输出上下文和 queue 生命周期。
- Modify: `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_intf_base.h` — 双输出调度与 scale 状态恢复。
- Modify: `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_kernel_split_func.h` — KernelSplit HW 第二输出写回状态隔离。
- Modify as needed after failing tests: `conv/conv3d_backprop_input_v2/op_kernel/arch35/conv3d_backprop_input_v2/conv3d_dx_{rowc,kernel_split,small_kernel}_block.h` — 仅修复具体失败分支，不改公共算法选择。

### `canndev_all`

- Modify: `ops/convolution/extend_conv_transpose/graph_plugin/fusion_pass/conv2d_transpose_fixpipe_fusion_pass.cc` — 描述更新检查、稳定输出排序及 fixed shift 行为。
- Modify: `ops/convolution/extend_conv_transpose/graph_plugin/fusion_pass/conv2d_transpose_fixpipe_fusion_pass.h` — 排序键和辅助接口声明。
- Create: `ops/convolution/extend_conv_transpose/tests/ut/graph_plugin/test_conv2d_transpose_fixpipe_fusion_pass.cpp` — 单/双输出、拒绝融合、顺序与状态清理测试。
- Modify: `ops/convolution/extend_conv_transpose/tests/ut/graph_plugin/CMakeLists.txt` — 注册 FusionPass UT；若仓内同级测试注册采用聚合文件，则追加到该聚合文件而不新建第二套入口。

---

### Task 1: 恢复单输出原型、选型与推形兼容

**Files:**
- Modify: `conv/extend_conv_transpose/op_graph/extend_conv_transpose_proto.h:96-97`
- Modify: `conv/extend_conv_transpose/op_host/extend_conv_transpose_def.cpp:94-109`
- Modify: `conv/extend_conv_transpose/op_host/extend_conv_transpose_infershape.cpp:343-352`
- Modify: `conv/extend_conv_transpose/tests/ut/op_host/test_extend_conv_transpose_infershape.cpp`

**Interfaces:**
- Consumes: 正式输出序号 `y0=0`、`y1=1`。
- Produces: `y0` 必选；`y1` 可选；若 `y1` 存在，其 shape 必须与 `y0` 完全一致。

- [ ] **Step 1: 写单输出推形失败用例**

  保留现有 `.NodeIoNum(3, 1)` 用例并显式断言 `GetOutputShape(1) == nullptr`；另新增 `.NodeIoNum(3, 2)` 用例，传入两个 `StorageShape`，断言两者均为 `[4, 256, 1, 40, 32]`。动态 shape 用例同步断言两者均为 `[-1, -1, -1, -1, -1]`。

- [ ] **Step 2: 运行 host UT，确认当前单输出用例失败**

  Run: `bash build.sh -u --ophost --ops=extend_conv_transpose --soc=ascend950 -j8`

  Expected: `test_extend_conv_transpose_infershape` 在 `CopyOutputShapeToY1` 返回 `GRAPH_FAILED`，证明 R2 被用例捕获。

- [ ] **Step 3: 将第二输出在原型和信息库中改为可选**

  在原型层使用仓内支持的可选输出声明；信息库明确修改为：

  ```cpp
  aicore_config_950.Output("y1")
      .ParamType(OPTIONAL)
      .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT8,
                 ge::DT_INT8, ge::DT_INT8, ge::DT_FLOAT16, ge::DT_FLOAT16})
      .Format({ge::FORMAT_NCDHW, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW,
               ge::FORMAT_NCDHW, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW});
  ```

  如果原型 DSL 没有 `OPTIONAL_OUTPUT`，保留 `.OUTPUT(y1, ...)`，以信息库 `OPTIONAL` 和图连接数作为兼容边界；不得伪造第二条图边。

- [ ] **Step 4: 使推形对缺失 `y1` 幂等成功**

  ```cpp
  static ge::graphStatus CopyOutputShapeToY1(gert::InferShapeContext* context)
  {
      const auto y0Shape = context->GetOutputShape(0);
      OP_CHECK_IF(y0Shape == nullptr,
                  CUBE_INNER_ERR_REPORT(context->GetNodeName(), "y0 shape is null"),
                  return ge::GRAPH_FAILED);
      auto y1Shape = context->GetOutputShape(1);
      if (y1Shape == nullptr) {
          return ge::GRAPH_SUCCESS;
      }
      *y1Shape = *y0Shape;
      return ge::GRAPH_SUCCESS;
  }
  ```

- [ ] **Step 5: 运行 host UT 并检查差异**

  Run: `bash build.sh -u --ophost --ops=extend_conv_transpose --soc=ascend950 -j8`

  Expected: 单输出及双输出静态/动态推形全部通过；`git diff --check` 无输出。

- [ ] **Step 6: 提交最小改动**

  ```bash
  git add conv/extend_conv_transpose/op_graph/extend_conv_transpose_proto.h \
          conv/extend_conv_transpose/op_host/extend_conv_transpose_def.cpp \
          conv/extend_conv_transpose/op_host/extend_conv_transpose_infershape.cpp \
          conv/extend_conv_transpose/tests/ut/op_host/test_extend_conv_transpose_infershape.cpp
  git commit -m "fix(extend-conv-transpose): preserve single-output host compatibility"
  ```

### Task 2: 恢复单输出 kernel 编译与运行时保护

**Files:**
- Modify: `conv/extend_conv_transpose/op_kernel/extend_conv_transpose.cpp:25-104`
- Create: `conv/extend_conv_transpose/tests/ut/op_kernel/test_extend_conv_transpose.cpp`
- Create: `conv/extend_conv_transpose/tests/ut/op_kernel/CMakeLists.txt`

**Interfaces:**
- Consumes: `y1 == nullptr` 表示单输出；`DTYPE_Y1` 只在双输出编译变体中保证存在。
- Produces: `ExtendConvTransposeY1Type` 始终是有效模板类型；第二输出初始化和写回只在 `y1 != nullptr` 时发生。

- [ ] **Step 1: 增加单输出 kernel 编译用例**

  编译同一 kernel 两个变体：单输出变体只定义 `DTYPE_Y0=half`，双输出变体定义 `DTYPE_Y0=half, DTYPE_Y1=int8_t`。单输出运行用例用哨兵区填充未使用输出区域，并断言运行后未变化。

- [ ] **Step 2: 运行 kernel UT，确认缺少 `DTYPE_Y1` 时编译失败**

  Run: `bash build.sh -u --opkernel --ops=extend_conv_transpose --soc=ascend950 -j8`

  Expected: 单输出变体报告 `DTYPE_Y1` 未声明；双输出变体仍可编译。

- [ ] **Step 3: 增加类型回退并保护 init-output**

  ```cpp
  #ifdef DTYPE_Y1
  using ExtendConvTransposeY1Type = DTYPE_Y1;
  #else
  using ExtendConvTransposeY1Type = DTYPE_Y0;
  #endif
  ```

  将所有模板参数中的 `DTYPE_Y1` 替换为 `ExtendConvTransposeY1Type`，并将第二输出 L0 初始化限定为：

  ```cpp
  if (y1 != nullptr) {
      Conv3dDxInitOutput<ExtendConvTransposeY1Type> opInitOutput1;
      opInitOutput1.Init(y1, &tilingData);
      opInitOutput1.Process(y1);
      opInitOutput1.Destroy();
  }
  ```

- [ ] **Step 4: 验证单/双输出 kernel 变体**

  Run: `bash build.sh -u --opkernel --ops=extend_conv_transpose --soc=ascend950 -j8`

  Expected: 两个变体均编译；单输出哨兵区不变；双输出 `y0/y1` 均被写入。

- [ ] **Step 5: 提交最小改动**

  ```bash
  git add conv/extend_conv_transpose/op_kernel/extend_conv_transpose.cpp \
          conv/extend_conv_transpose/tests/ut/op_kernel
  git commit -m "fix(extend-conv-transpose): guard optional second kernel output"
  ```

### Task 3: 隔离第二输出 scale 状态与 queue 生命周期

**Files:**
- Modify: `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_impl_base.h:178-182`
- Modify: `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_intf_base.h:204-248`
- Modify: `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_kernel_split_func.h:463-475`
- Test: `conv/extend_conv_transpose/tests/ut/op_kernel/test_extend_conv_transpose.cpp`

**Interfaces:**
- Consumes: `ctx.hasSecondOutput_` 只由非空 `y1` 设置。
- Produces: 第二 scale 的 queue 只在双输出向量量化时初始化/释放；第二输出结束后 `scaleGlobal_`、`scaleL1Buf_` 恢复为第一输出值。

- [ ] **Step 1: 写状态泄漏与单输出资源用例**

  连续执行 `y0/y1` 使用不同 scale 的双输出用例和仅 `y0` 的单输出用例；通过测试钩子记录 queue init/free 次数，期望双输出各为 1，单输出均为 0。为 Split-K 和 KernelSplit HW 各执行一次，断言第二次 `y0` 的结果仍使用 `scale0`。

- [ ] **Step 2: 运行用例并记录失败分支**

  Run: `bash build.sh -u --opkernel --ops=extend_conv_transpose --soc=ascend950 -j8`

  Expected: 当前实现至少暴露单输出无条件 `scale1L1Que_` 释放，或某条写回分支的 scale 状态检查失败。

- [ ] **Step 3: 将第二 queue 生命周期统一受 `hasSecondOutput_` 保护**

  初始化、分配、入队、出队、释放均使用同一条件：

  ```cpp
  if (ctx.hasSecondOutput_ &&
      ctx.tiling_->quantMode == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
      // init/alloc/free scale1L1Que_ and scale1L1Buf_
  }
  ```

  不以 `DTYPE_Y1` 是否存在替代运行时条件。

- [ ] **Step 4: 收口 scale 临时替换区域**

  每个第二输出调用点都在无提前返回的最小作用域内按固定顺序保存、替换、调用、恢复：

  ```cpp
  const auto scale0Global = ctx.scaleGlobal_;
  const auto scale0L1 = ctx.scaleL1Buf_;
  ctx.scaleGlobal_ = ctx.scale1Global_;
  ctx.scaleL1Buf_ = ctx.scale1L1Buf_;
  Convolution3DBackpropFunc::AccumulateSegmentOnWorkspace<Intf1>(self1, output1);
  ctx.scaleGlobal_ = scale0Global;
  ctx.scaleL1Buf_ = scale0L1;
  ```

  对 `Rearrange2Gm<Intf1>` 和其他第二输出入口执行相同审计；调用与恢复之间禁止 `return`、`continue` 或错误宏跳转。

- [ ] **Step 5: 运行 kernel UT 和静态扫描**

  Run: `bash build.sh -u --opkernel --ops=extend_conv_transpose --soc=ascend950 -j8`

  Run: `rg -n "scaleGlobal_ = .*scale1Global_|scaleL1Buf_ = .*scale1L1Buf_" conv/conv3d_backprop_input_v2/op_kernel/arch35`

  Expected: 每个替换点在同一基本块内存在成对恢复；全部 kernel UT 通过。

- [ ] **Step 6: 提交最小改动**

  ```bash
  git add conv/conv3d_backprop_input_v2/op_kernel/arch35 \
          conv/extend_conv_transpose/tests/ut/op_kernel/test_extend_conv_transpose.cpp
  git commit -m "fix(conv3d-bp): isolate optional second-output resources"
  ```

### Task 4: 验证公共模板对 Conv3DBackpropInputV2 的兼容性

**Files:**
- Test: `conv/conv3d_backprop_input_v2/tests/ut/op_kernel/test_conv3d_backprop_input_v2.cpp`
- Inspect: `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_{input_config,config_base,register,impl_base,intf_base}.h`

**Interfaces:**
- Consumes: 第二输出模板参数默认等于第一输出类型。
- Produces: 所有未显式传入第二输出类型的现有实例化保持相同类型、tiling key、结果和资源路径。

- [ ] **Step 1: 建立默认模板参数编译断言**

  在 kernel UT 增加 `static_assert(std::is_same_v<typename DefaultConfig::DstT, typename DefaultConfig::Dst1T>);`，并实例化至少 RowC、KernelSplit、SmallKernel 三种默认单输出配置。

- [ ] **Step 2: 运行公共算子 kernel 回归**

  Run: `bash build.sh -u --opkernel --ops=conv3d_backprop_input_v2,extend_conv_transpose --soc=ascend950 -j8`

  Expected: 两个算子的 kernel UT 全部通过；既有 Conv3DBackpropInputV2 用例的 tiling key 和输出未变化。

- [ ] **Step 3: 比较 master 的模板实例和二进制尺寸**

  Run: `git diff master...HEAD -- conv/conv3d_backprop_input_v2/op_kernel/arch35`

  Run: `size build_out/**/conv3d_backprop_input_v2*`

  Expected: 单输出默认实例没有新增第二写回调用；二进制尺寸增长有对应双输出模板实例来源，且没有重复生成等价默认实例。

- [ ] **Step 4: 仅在回归用例需要时提交测试增强**

  ```bash
  git add conv/conv3d_backprop_input_v2/tests/ut/op_kernel/test_conv3d_backprop_input_v2.cpp
  git commit -m "test(conv3d-bp): lock single-output template compatibility"
  ```

### Task 5: 补齐双输出 dtype 与 scale 自动化矩阵

**Files:**
- Modify: `conv/extend_conv_transpose/tests/ut/op_host/test_extend_conv_transpose_tiling.cpp`
- Modify: `conv/extend_conv_transpose/tests/ut/op_kernel/test_extend_conv_transpose.cpp`

**Interfaces:**
- Consumes: 4 个 dtype 对；`scale0/scale1` 可分别缺失；scale 支持标量和向量。
- Produces: 参数化用例名包含 `y0_dtype_y1_dtype_scale_mode_template_shape_mode_bias_mode`，失败可直接定位组合。

- [ ] **Step 1: 将 tiling 参数拆为 `y0_dtype` 与 `y1_dtype`**

  ```cpp
  struct ExtendConvTransposeTilingTestParam {
      // existing fields
      ge::DataType y0_dtype;
      ge::DataType y1_dtype;
  };
  ```

  `.NodeOutputTd(0, param.y0_dtype, ...)` 与 `.NodeOutputTd(1, param.y1_dtype, ...)` 分别设置，禁止继续复用单一 `y_dtype`。

- [ ] **Step 2: 增加最小正交 host 矩阵**

  四种 dtype 对各覆盖：有/无 bias、静态/动态 shape、两路不同 scale。另以 pairwise 方式覆盖标量/向量和单路/双路缺 scale；host 用例总数不少于 16，且四种 dtype 对出现次数相同。

- [ ] **Step 3: 增加三模板 kernel 精度矩阵**

  RowC、KernelSplit、SmallKernel 各覆盖四种 dtype 对；`scale0=0.5`、`scale1=0.25`，以同一 L0C golden 分别计算期望，int8 按 Fixpipe 规则舍入和饱和，float16 使用仓内既有误差阈值。

- [ ] **Step 4: 运行 host/kernel UT**

  Run: `bash build.sh -u --ophost --opkernel --ops=extend_conv_transpose --soc=ascend950 -j8`

  Expected: 所有参数化组合通过；日志显示 RowC、KernelSplit、SmallKernel 均被命中。

- [ ] **Step 5: 提交测试矩阵**

  ```bash
  git add conv/extend_conv_transpose/tests/ut
  git commit -m "test(extend-conv-transpose): cover dual-output dtype and scale matrix"
  ```

### Task 6: 覆盖特殊写回路径并修复定向缺陷

**Files:**
- Modify: `conv/extend_conv_transpose/tests/ut/op_kernel/test_extend_conv_transpose.cpp`
- Modify on failure only: `conv/conv3d_backprop_input_v2/op_kernel/arch35/conv3d_backprop_input_v2/conv3d_dx_{rowc,kernel_split,small_kernel}_block.h`
- Modify on failure only: `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/{conv3d_bp_kernel_split_func.h,conv3d_bp_small_kernel_func.h,impl/conv_bp_input_sub_func_store_l0c_dispatch.h}`

**Interfaces:**
- Consumes: tiling 能显式命中 L0_INIT、Split-K workspace、KernelSplit HW rearrange、group conv、C04、bias full-load/free-bias。
- Produces: 每个特殊路径都有路径断言和双输出精度断言。

- [ ] **Step 1: 为每条路径增加定向用例**

  用例分别断言对应 tiling flag/key，而不只比较输出：`initOutputFlag == L0_INIT`、`enableSplitK_`、KernelSplit HW rearrange、`groups > 1`、C04、bias full-load、free-bias。为 `scale0` 缺失、`scale1` 缺失、两者均缺失各增加一例。

- [ ] **Step 2: 运行特殊路径集合**

  Run: `bash build.sh -u --opkernel --ops=extend_conv_transpose --soc=ascend950 -j8`

  Expected: 每条路径确实命中；失败只能通过修改其对应写回文件修复，不允许改变 shape 规避路径。

- [ ] **Step 3: 对失败分支实施最小修复并复跑全矩阵**

  Run: `bash build.sh -u --ophost --opkernel --ops=extend_conv_transpose,conv3d_backprop_input_v2 --soc=ascend950 -j8`

  Expected: Task 4、Task 5 与本任务用例全部通过。

- [ ] **Step 4: 提交特殊路径整改**

  ```bash
  git add conv/extend_conv_transpose/tests/ut/op_kernel \
          conv/conv3d_backprop_input_v2/op_kernel/arch35
  git commit -m "fix(extend-conv-transpose): cover specialized dual-output writeback paths"
  ```

### Task 7: 加固 canndev FusionPass 拓扑、顺序与错误处理

**Files:**
- Modify: `ops/convolution/extend_conv_transpose/graph_plugin/fusion_pass/conv2d_transpose_fixpipe_fusion_pass.cc`
- Modify: `ops/convolution/extend_conv_transpose/graph_plugin/fusion_pass/conv2d_transpose_fixpipe_fusion_pass.h`
- Create: `ops/convolution/extend_conv_transpose/tests/ut/graph_plugin/test_conv2d_transpose_fixpipe_fusion_pass.cpp`
- Modify: `ops/convolution/extend_conv_transpose/tests/ut/graph_plugin/CMakeLists.txt`

**Interfaces:**
- Consumes: 匹配版本 op proto 的 6 输入、2 输出；每个 FixPipe 的原始输出关系、dtype、scale 和 Relu 状态。
- Produces: 稳定的 output index 映射；描述更新失败立即返回；每次 pass 前 vector 状态清空。

- [ ] **Step 1: 写合法、拒绝和连续节点图结构 UT**

  覆盖无 FixPipe、单 FixPipe、四种双输出 dtype、三 FixPipe、双 FixPipe+旁路、Relu 不一致、非法 dtype、非白名单后处理、非法 scale format，以及同一图连续两个 Conv2DTranspose。断言连接数量、`dual_output`、Squeeze 数量与每路 scale/output 目标。

- [ ] **Step 2: 写顺序稳定性用例**

  对同一语义图以相反创建顺序添加两个 FixPipe，序列化/反序列化后再次运行 pass。期望两次都按明确排序键得到相同 `scale0/y0` 与 `scale1/y1` 映射。排序键优先使用原输出 anchor index；若两者同源，则使用稳定节点标识而非容器遍历地址。

- [ ] **Step 3: 写描述更新失败用例**

  注入仅含旧 `scale/y` 的 OpDesc，期望 `UpdateInputDesc(5, ...)` 或 `UpdateOutputDesc(1, ...)` 失败时 pass 返回失败并保留原图，不执行 `MultiInOne()`。

- [ ] **Step 4: 在每个描述更新点检查返回值**

  采用仓内统一状态宏；语义等价于：

  ```cpp
  if (extend_desc->UpdateInputDesc(INPUT_SCALE_1_INDEX, scale_desc) != GRAPH_SUCCESS) {
      GELOGE(FAILED, "Update ExtendConvTranspose scale1 desc failed");
      return FAILED;
  }
  if (extend_desc->UpdateOutputDesc(OUTPUT_Y1_INDEX, y1_desc) != GRAPH_SUCCESS) {
      GELOGE(FAILED, "Update ExtendConvTranspose y1 desc failed");
      return FAILED;
  }
  ```

- [ ] **Step 5: 固化排序规则并保留 Relu 拒绝策略**

  收集完 FixPipe 后先排序，再同步重排 `fixpipeNodes_`、`fixpipeDescs_`、`fixpipeFusionOps_`；三组 vector 必须始终同索引。不同 Relu 状态继续返回“不融合”，不得将共享 `fusion_mode` 扩展为隐含的逐路行为。

- [ ] **Step 6: 增加 fixed shift 参数化 UT**

  覆盖 A16W16 零值→42、A16W8 零值→13、非零值保持、其他 dtype 不覆盖；单输出与双输出各执行一次。

- [ ] **Step 7: 运行 FusionPass UT 并提交**

  Run: 使用 `canndev_all` 仓内图插件 UT 构建入口，仅执行 `test_conv2d_transpose_fixpipe_fusion_pass`；随后执行该目录全量 UT。

  Expected: 合法拓扑融合、拒绝拓扑保持原图、描述失败无半成品节点、反向构图顺序输出一致、连续节点无成员残留。

  ```bash
  git add ops/convolution/extend_conv_transpose/graph_plugin/fusion_pass \
          ops/convolution/extend_conv_transpose/tests/ut/graph_plugin
  git commit -m "fix(extend-conv-transpose): harden dual-output fusion contract"
  ```

### Task 8: 闭环跨仓 OM、精度和属性契约

**Files:**
- Verify: `ops-nn/conv/extend_conv_transpose/op_graph/extend_conv_transpose_proto.h`
- Verify: `ops-nn/conv/extend_conv_transpose/op_host/extend_conv_transpose_def.cpp`
- Verify: `canndev_all/ops/convolution/extend_conv_transpose/graph_plugin/fusion_pass/conv2d_transpose_fixpipe_fusion_pass.cc`
- Create in validation repository: `tests/extend_conv_transpose_double_output/manifest.yaml`

**Interfaces:**
- Consumes: 匹配版本的 ops-nn proto 包和 canndev FusionPass。
- Produces: 可复现的单/双输出 ONNX→OM→运行验证清单与结果归档。

- [ ] **Step 1: 固化 12 个整图核心用例清单**

  `manifest.yaml` 包含 4 个单输出核心用例（fp16/int8、静态/动态、scale 有/无）和 8 个双输出核心用例（四 dtype 对 × 静态/动态）；每个双输出用例设置不同 `scale0/scale1`。扩展标签覆盖 bias、标量/向量 scale、Relu、group conv、C04、三种模板。

- [ ] **Step 2: 校验活动原型来源**

  在 ATC 日志中记录 ExtendConvTranspose proto 包路径和版本；检查活动 OpDesc 的输入数为 6、输出数为 2，`y1` 在单输出图中未连接但描述可参与选型。

  Expected: 任何加载旧 `scale/y` 原型的环境在编图前失败，不进入 FusionPass 重连。

- [ ] **Step 3: 编译单输出与四种双输出 OM**

  对 manifest 中全部用例执行项目标准 ATC 命令，归档选引擎、infershape、kernel 编译日志。

  Expected: 12 个核心用例全部生成 OM；单输出日志没有第二输出 kernel 写回；双输出日志的 `DTYPE_Y0/DTYPE_Y1` 与 manifest 一致。

- [ ] **Step 4: 真机执行精度与输出顺序验证**

  与 CPU golden 比较；float16 使用项目既有容差，int8 精确比较量化后结果。交换两路构图顺序后，依据稳定排序契约校验输出与各自 scale 匹配，不允许仅比较两路结果集合。

- [ ] **Step 5: 验证属性职责**

  分别检查 `dual_output=false/true`；证明 ops-nn kernel 的执行选择由 `y1` 地址是否为空决定，`dtype0/dtype1` 只与输出 TensorDesc 一致，不作为运行时分支开关。

- [ ] **Step 6: 形成集成证据提交**

  ```bash
  git add tests/extend_conv_transpose_double_output/manifest.yaml
  git commit -m "test(extend-conv-transpose): add cross-repository OM matrix"
  ```

### Task 9: 单输出性能门禁与重构决策

**Files:**
- Create in benchmark repository: `benchmarks/extend_conv_transpose_single_output/manifest.yaml`
- Modify only if regression is proven: files identified by profiler under `conv/conv3d_backprop_input_v2/op_kernel/arch35/`

**Interfaces:**
- Consumes: master 与整改分支相同 OM、相同设备、相同频率和相同 warm-up/采样策略。
- Produces: RowC、KernelSplit、SmallKernel 的单输出延迟、workspace、queue 与二进制尺寸对比。

- [ ] **Step 1: 建立三模板性能基线**

  每模板选择一个稳定 shape，master 和整改分支各 warm-up 20 次、采样 100 次，记录 P50/P95、workspace、核数和模板选择。

- [ ] **Step 2: 执行性能对比**

  Expected: 三模板 P50/P95 均无统计显著回退；默认告警线为 3%，超过 3% 必须重复三轮排除环境波动，三轮中至少两轮仍超过 3% 才判定回退。

- [ ] **Step 3: 对确认回退做定向修复**

  优先检查 `hasSecondOutput_` 分支、`scale1L1Que_` 生命周期、模板重复实例和额外同步；只修改 profiler 指向的路径并复跑 Task 4～Task 8 回归。

- [ ] **Step 4: 决定是否提取公共双输出写回函数**

  仅当功能矩阵、整图精度和性能门禁全部通过，且 `conv3d_bp_intf_base.h` 与 `conv3d_bp_kernel_split_func.h` 仍存在可证明等价的重复逻辑时，单独创建重构变更；重构前后汇编、精度和性能结果必须等价。否则保留当前结构，不扩大整改范围。

- [ ] **Step 5: 最终质量门禁**

  Run: `git diff --check master...HEAD`

  Run: `bash build.sh -u --ophost --opkernel --ops=extend_conv_transpose,conv3d_backprop_input_v2 --soc=ascend950 -j8`

  Expected: diff check 无输出，全部 UT、12 个核心 OM、精度矩阵和性能门禁通过。

---

## 里程碑与交付门禁

1. **M1 / P0 单输出闭环（Task 1～4）**：旧图选型、推形、kernel 编译/运行和 Conv3DBackpropInputV2 回归全部通过，才允许进入双输出扩面。
2. **M2 / P1 双输出内核闭环（Task 5～6）**：四 dtype 对、两类 scale、三模板和特殊路径自动化通过。
3. **M3 / FusionPass 闭环（Task 7）**：合法/拒绝拓扑、顺序稳定性、描述错误和 fixed shift 均有 UT。
4. **M4 / 跨仓发布门禁（Task 8～9）**：匹配 proto 包、OM、精度、输出顺序和单输出性能全部通过。

## 明确不纳入本轮整改

- 不支持两路 Relu 状态不同的双 FixPipe 融合。
- 不支持双 FixPipe 与其他旁路消费者共存。
- 不新增 `int8/float16` 之外的输出 dtype。
- 不让 `dual_output/dtype0/dtype1` 直接控制 ops-nn kernel 分支。
- 不在功能与性能基线完成前做公共写回大规模重构。

## 自检结果

- Handoff 中 6 个单输出已知问题、4 个 ops-nn 高风险、3 个中风险、4 个 FusionPass 高风险和 4 个中风险均已映射到任务与退出条件。
- 验证矩阵覆盖四种 dtype、bias、scale 存在性、标量/向量、静态/动态、三模板、特殊路径、拒绝融合、fixed shift 和跨仓 OM。
- 输出命名统一为 `y0/y1`，scale 命名统一为 `scale0/scale1`，内核回退类型统一为 `ExtendConvTransposeY1Type`。
- 计划不包含未定义占位项；canndev 构建命令明确要求使用该仓现有图插件 UT 入口，避免在当前未检出的仓库中臆造脚本名称。
