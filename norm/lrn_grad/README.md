# LRNGrad（PyPTO-Pro kernel）

LRN（局部响应归一化）的反向梯度算子，语义与 TensorFlow `LRNGrad` 对齐（SE 需求分析 §7.2）：

```
D_j = bias + alpha * Σ_{k∈W(j)} x_k²        W(j) = [max(0,j-r), min(C-1,j+r)]
z_j = grads_j * D_j^(-beta) - 2*alpha*beta * x_j * Σ_{k∈W(j)} y_k*grads_k/D_k
```

- 布局 NCHW，窗口沿 C 维滑动；D 从 x 重算（真值源），y 仅参与交叉项（`y*grads/D`）。
- 输入 `grads/x/y` 与输出 `z` 同形同型；dtype 支持 float16/float32（`datatype` 特化共享一份 kernel 源）。
- kernel 由 PyPTO Pro DSL 实现（`op_kernel/lrn_grad.py`），host tiling 与 kernel 共享 codegen 生成的 tiling/tilingkey 头。

## 编译

```bash
source <ascend-toolkit>/set_env.sh    # 需要可 import pypto_pro 的 python 环境
bash build.sh --pkg --ops=lrn_grad --soc=ascend950
./build_out/cann-ops-nn-custom_linux-x86_64.run --install-path=<prefix> --quiet
source <prefix>/vendors/custom_nn/bin/set_env.bash
```

## 目录结构

| 交付件 | 路径 | 说明 |
| --- | --- | --- |
| kernel（PyPTO Pro DSL） | `op_kernel/lrn_grad.py` | `@pl.jit` 入口 + TilingData/TilingKey 声明 + 四阶段 VF 流水 |
| OpDef（信息库） | `op_host/lrn_grad_def.cpp` | 输入/输出/属性规格，`opFile.value=lrn_grad`，仅注册 ascend950 |
| host tiling | `op_host/lrn_grad_tiling.cpp` | 显式 include codegen 头（`LrnGradTiling_tiling.h` 等），切分/校验/tiling key |
| infershape | `op_host/lrn_grad_infershape.cpp` | z 复制 grads 的 shape（ELMTWISE 语义） |
| GEIR 原型 | `op_graph/lrn_grad_proto.h` + `lrn_grad_graph_infer.cpp` | `REG_OP(LRNGrad)`，与 tf_plugin（仓内已有 `common/src/framework/lrn_grad_tf_plugin.cpp`）同名直通 |
| 图调用样例 | `examples/test_geir_lrn_grad.cpp` | grads/x/y→z 单算子图 + host golden 比对 |
| UT | `tests/ut/op_host/` | tiling 12 用例 + infershape 4 用例 |
| 二进制配置 | `op_host/config/ascend950/`（构建生成） | fp16/fp32 两个 dtype 组合 × 7 个 RadiusCap tiling key |

## 接入方式

算子根 `CMakeLists.txt` 遍历子目录；`op_host/CMakeLists.txt` 在 `add_modules_sources` 之前调用（详见该文件注释）：

```cmake
require_pypto_pro(lrn_grad)
enable_pypto_kernel(lrn_grad)   # configure 阶段对 op_kernel/lrn_grad.py 做 codegen
add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR}
                    OPTYPE lrn_grad ACLNNTYPE aclnn_exclude)
```

- PyPTO codegen 当前仅支持 ascend950（dav-3510）。`build.sh` 预配置 pass 不带 `--soc`（默认 soc 无
  arch 映射）时本算子自动跳过 codegen，仅在实际目标芯片包含 ascend950 时启用。
- `enable_pypto_kernel(lrn_grad)` 的 `<op_file>` 需与 `op_kernel/lrn_grad.py`、OpDef 的
  `ExtendCfgInfo("opFile.value", "lrn_grad")` 三者一致。

## Tiling 设计

- 一个 task = `CHANNEL_BLOCK(16)` 个输出通道 × `VL(64)` 个空间位置；task 按 (batch, 通道块, 空间块)
  划分，核间 `pl.range(block_idx, total_tasks, block_num)` 轮转。
- halo：x 额外携带 `2*radius`（D over W(j) 需要 x over W(W(j))），grads/y 携带 `radius`；halo 模板由
  TilingKey `RadiusCap ∈ {0,2,4,8,16,32,48}` 编译期选择，运行时 `depth_radius ≤ cap`。
- host tiling 校验：rank-4 NCHW、三输入同形、`depth_radius∈[0,48]`、`bias/alpha/beta>0`（D≥bias>0
  是 `ln/exp` 数值稳定与无除零前提）；block dim = min(核数, total_tasks)。
- tiling key = 覆盖运行时 radius 的最小 RadiusCap 桶下标（`RADIUS_CAPS` 中的 index）。

## Kernel 结构（op_kernel/lrn_grad.py）

每个 task 四个串行 `@pl.vector_function`，均为"新鲜 load 进 → 单 tile 出"的平坦数据流：

1. `_d_rows`：halo 扩展通道区间的 `D_k = bias + alpha*Σx²`
2. `_inner_rows`：`inner_k = y_k*grads_k/D_k`（除法输入全部来自 tile 重读，不消费跨循环累加器）
3. `_s_rows`：`S_j = Σ_{k∈W(j)} inner_k`
4. `_final_rows`：`z_j = grads_j*D_j^(-beta) + (-2*alpha*beta)*x_j*S_j`（`D^(-beta)=exp(-beta*ln D)`）

FP16 路径：16-bit 暂存 tile `pl.load` 后 `pl.cast` 升精度到 FP32 计算，输出 `CAST_RINT` 窄化一次。
加载/计算/写回之间插入显式 `pl.system.sync_src/sync_dst` 管道同步。

## 验证

1. **数值正确性（JIT 路径，Ascend950PR 真机）**：`lrn_grad_dev`（任务工作区）内 23/23 通过——
   AlexNet norm1/norm2、GoogLeNet、TF 默认 r=5、radius 桶边界、通道/空间尾块、多 worker 一致性、
   重复调用、x=0/grads=0、不一致 y 按输入值使用。
2. **host UT**：`bash build.sh -u --ophost --ops=lrn_grad --soc=ascend950`，16/16 通过。
3. **GEIR 图调用（真机）**：`bash build.sh --run_example lrn_grad graph --soc=ascend950`（需先安装
   算子包并 source set_env.bash）。图编译/tiling/launch/输出回传链路全通；fp16 数值通过。
   **已知工具链问题**：fp32 组合经 pypto 离线编译（pypto_compile_op→bisheng）产出的 kernel 在
   GM→UB 搬运处数据损坏（JIT 编译同一 kernel 源完全正确），详见下节。

## 已知问题（工具链，非算子侧）

- **fp32 离线编译数据损坏**：经 `asc_opc`/GE 在线编译的 fp32 kernel，其 x/g/y tile 的 TLOAD
  DMA 描述符异常（实测 `[7,8]` fp32 tile 的搬运参数 len=112，而 224 字节才覆盖有效区），tile 内容
  为残留数据；同一 kernel 源在 JIT 路径 23/23 全对，host tiling 解码经 dump 验证正确。
- **fp16 输出 subnormal 编码错误**：经离线编译的 fp16 kernel，输出落入 fp16 subnormal 区间
  （|z|<2^-14）的少量元素（实测 13/43264）按 ~2^10 倍尺度错编码。
- **内核缓存**：GE 在线编译结果缓存于 `~/atc_data/kernel_cache/<soc>/te_lrngrad_<hash>.o`，
  缓存键不含 kernel 源内容——迭代 kernel 后需删除该缓存再重测，否则命中陈旧二进制。
- 上述问题定位在 pypto_pro 0.2.1（CANN 9.3.0）的离线 codegen/bisheng 管线，建议反馈 PyPTO-Pro
  工具链维护方；算子侧 kernel 已由 JIT 真机路径证明正确。

## 调用方式

图模式（GEIR）：样例 `examples/test_geir_lrn_grad.cpp`（`op::LRNGrad` 由 `op_graph/lrn_grad_proto.h`
构造）。TensorFlow 图迁移经仓内已有 `common/src/framework/lrn_grad_tf_plugin.cpp`
（`AutoMappingFn` + `ImplyType::TVM`）自动映射，属性同名直传。
