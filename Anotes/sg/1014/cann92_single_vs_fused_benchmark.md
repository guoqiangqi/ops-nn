# CANN 9.2 单算子与融合算子性能对比方案（更新：2026-10-16 17:41:24 CST）

最新修复记录：2026-10-16 17:41:24 CST。分段定位显示v3结果搬运阶段失败；v4修复非法双目标转换并补回A5基线的×64。性能脚本仍须完整数值预检通过后计时，未取得新板端性能数据。[本轮分析与代码修改](2026-10-16_17-41-24_fixpipe_dual_target_and_scale64_v4.md)。

最新复查时间：2026-10-16 16:36:00 CST。v2融合执行仍报507015，未得到有效性能结果。当前ST/perf先做真实设备探针；设备异常立即停止，诊断分支不能计时；wrapper已修复example命令缺位置参数的问题。新增分段定位及准确验证边界见 [2026-10-16 16:36:00 复查记录](2026-10-16_16-36-00_fused_fault_reaudit_v3.md)。下文历史计时方式不构成950通过证据。

最新更新时间：2026-10-16 15:13:31 CST（Asia/Shanghai）。下文第 1～10 节保留 11:41 初版设计记录；用户随后明确改为测试最新代码。当前脚本已取消旧 workspace 目标、wheel 优先加载和 format_cast 构造路径，并加入计时前数值检查，执行时以第 11 节与其中链接的最新记录为准。

## 1. 时间与目标

- 记录时间：2026-10-16 11:41:22 CST（Asia/Shanghai）
- 目标：在 Ascend 950 上，用 A5 业务 shape 和真实数据类型/格式，对比两个串行单算子与 `GroupedMatmulSituQuant` 融合算子的性能。
- 本轮先测试「未使用 ops-tensor Phase B/C/D 实现、已验证精度」的旧融合 kernel。性能脚本只负责 ACLNN 调用，实际执行哪一版 kernel 由当前安装并 source 的 `.run` 算子包决定。

## 2. 先澄清三个算子来自哪里

| 测试项 | 算子实现来源 | Python/C++ 调用入口 | 最终 ACLNN 接口 |
|---|---|---|---|
| GMM 单算子 | CANN 9.2 | `torch_npu.npu_grouped_matmul` + op-plugin | `aclnnGroupedMatmulWeightNz` |
| SiTU + MX Quant 单算子 | ops-nn `quant/situ_mx_quant` | 直接复用 ops-nn 现有 Torch extension | `aclnnSituMxQuant` |
| GMM + SiTU + MX Quant 融合算子 | ops-nn `matmul/grouped_matmul_situ_quant` | 复用融合算子 Torch extension | `aclnnGroupedMatmulSituQuant` |

必须区分两件事：

1. CANN 9.2 提供 ACLNN 两段式调用、executor、workspace、stream 和 GMM 基线算子。
2. CANN 9.2 包里没有另一份同名的 `SituMxQuant`。本测试中的 `aclnnSituMxQuant` 是 ops-nn 算子包安装后在 `libcust_opapi.so` 中导出的自定义 ACLNN 接口。

因此，「基于 CANN 9.2 接口调用」的准确含义是：GMM 走 CANN 9.2 的 WeightNz ACLNN，两个 ops-nn 算子走 CANN 9.2 环境下的自定义 ACLNN 调用机制；并不是说三个 kernel 都由 CANN 包内置。

## 3. 为什么 GMM 可以直接用 torch_npu

op-plugin 的 `GroupedMatmulKernelNpuOpApi.cpp` 会读取 weight 的真实 NPU format。当 format 是 `FRACTAL_NZ` 或兼容的 NZ format 时，分支明确执行 `aclnnGroupedMatmulWeightNz`，而不是普通 GMM 路径。

脚本的 weight 准备流程直接对齐 op-plugin 中 Ascend950 MXFP8 × MXFP4 WeightNz 测试：

1. 生成逻辑 shape `[E,N,K]` 的 FP32 weight；
2. `torch_npu.npu_format_cast(weight, 29, torch.float8_e4m3fn)` 转成 FP8 `FRACTAL_NZ`；
3. `torch_npu.npu_convert_weight_to_int4pack` 转成 MXFP4 打包存储；
4. 按 op-plugin 基线用法交换末两维；
5. 调用前强制检查 `torch_npu.get_npu_format(weight) == 29`。

这个检查很关键。如果只是形状像 NZ，但 Tensor 真实 format 不是 29，op-plugin 就不会走 `aclnnGroupedMatmulWeightNz`，测到的不是指定基线。

`torch_npu` 和 op-plugin 的源码仅 clone 到本地不会自动注册这个算子。运行环境必须安装与 CANN 9.2 和当前 PyTorch 版本配套的 torch_npu/op-plugin 二进制构建产物。

## 4. SituMxQuant 不新建计算实现

仓内已经有完整封装：

- Python：`quant/situ_mx_quant/torch_extension/situ_mx_quant.py`
- C++ ACLNN adapter：`quant/situ_mx_quant/torch_extension/csrc/situ_mx_quant.cpp`
- 真实算子接口：`aclnnSituMxQuantGetWorkspaceSize` + `aclnnSituMxQuant`

性能脚本先尝试导入已安装的 `cann_ops_nn.ops.quant.situ_mx_quant`。如果 Torch extension 包没有该模块，才用仓内现有 C++ adapter 做 JIT 编译。JIT 文件仍然只调用 `aclnnSituMxQuant`，没有重复实现 SiTU 或 MX 量化。

脚本还会扫描已 source 的 `ASCEND_CUSTOM_OPP_PATH`/`LD_LIBRARY_PATH`，确认 `libcust_opapi.so` 中同时导出：

- `aclnnSituMxQuant`
- `aclnnGroupedMatmulSituQuant`

任意一个缺失都在计时前立即报错，避免运行到一半才发现装错包。

## 5. A5 业务描述符对齐

默认参数是：

- `E=28, M=1539, K=3584, N=6144`
- `x=[1539,3584]`, `DT_FLOAT8_EM3FN`, ND
- `weight` 逻辑值为 `[28,3584,6144]`, `DT_FLOAT4_E2M1`, `FRACTAL_NZ`
- weight 的 NZ 物理描述为 `[28,112,384,16,32]`
- `scaleB=[28,6144,56,2]`, E8M0，rank-4 按 NCHW 传给 ACLNN
- `group_list=[28]`, INT64
- `scaleA=[1539,56,2]`, E8M0，rank-3 按 NCL 传给 ACLNN
- GMM 输出 `[1539,6144]`, BF16, ND
- SituMxQuant 输出 `[1539,3072]` 和 `[1539,48,2]`
- `beta=4.0`, `linear_beta=25.0`, `activate_left=true`

scale 在 Python 中使用 `uint8` 作为 E8M0 原始 code 的存储载体，值 127 表示 scale 1。GMM 中 scaleB 的 Byte Tensor 会被 op-plugin 按 `ACL_FLOAT8_E8M0` 解释；scaleA 还显式传入 `per_token_scale_dtype=torch_npu.float8_e8m0fnu`。

业务输入只给了 `group_list` 的 shape，没给 28 个真实值。默认用尽可能均匀的分组：27 个 55 和 1 个 54，总和为 1539。因为 expert 分布会影响 GMM 性能，获得业务真实值后应通过 `--group-list` 覆盖，否则不能声称完全复现业务性能。

## 6. 计时方法和结果含义

脚本使用 NPU Event，默认 warmup 20 次，每轮重复 50 次，共 5 轮，报告 median/min/max 和每轮数据。一共测四项：

1. `cann_gmm_weight_nz`：只测 CANN 9.2 GMM；
2. `ops_nn_situ_mx_quant`：只测 ops-nn SituMxQuant，输入是预先生成的 BF16 GMM 输出；
3. `cann_gmm_then_ops_nn_situ`：在同一计时区间内真正串行执行 GMM 和 SituMxQuant；
4. `fused_grouped_matmul_situ_quant`：测融合算子。

有两个「单算子基线」数字：

- `GMM median + Situ median`：两个独立测量的中位数之和，只做辅助参考；
- `measured two-op chain`：两个算子真正前后相连的耗时，包含两次 launch 和 BF16 中间结果落 GM/重读，这是与融合算子对比的权威基线。

以下操作全部在计时区间外：

- Tensor 分配和初始化；
- FP32 -> FP8 转换；
- `npu_format_cast(..., 29)`；
- MXFP4 打包；
- Torch C++ extension 的 JIT 编译；
- 三条路径的首次调用和 shape/dtype 预检。

这些都是模型加载或 benchmark setup 成本，不应混入稳态 kernel 性能。

## 7. 编译、安装和执行

必须在「已验证精度的旧融合实现」所在的代码状态编译。不要在编译完后又 source 另一份 vendor 环境，否则 ACLNN 符号可能被错误的 `libcust_opapi.so` 覆盖。

```bash
cd /home/ops-nn

bash build.sh --pkg \
  --ops=grouped_matmul_situ_quant,situ_mx_quant \
  --soc=ascend950

./build_out/xxx.run --install-path=/home/custom
source /home/custom/vendors/custom_nn/bin/set_env.bash

pip install /home/ops-nn/torch_extension --no-deps --force-reinstall
```

上面这次多算子编译会让同一份 `libcust_opapi.so` 同时包含 `aclnnSituMxQuant` 和 `aclnnGroupedMatmulSituQuant`。

执行默认 A5 业务 shape：

```bash
python /home/ops-nn/matmul/grouped_matmul_situ_quant/tests/perf/benchmark_cann92_single_vs_fused.py \
  --warmup 20 \
  --repeats 50 \
  --rounds 5 \
  --fused-label workspace_pre_ops_tensor_accuracy_verified \
  --json-out /home/ops-nn/cann92_vs_fused_m1539.json
```

如果拿到了真实 group length，例如 `g0,...,g27`：

```bash
python /home/ops-nn/matmul/grouped_matmul_situ_quant/tests/perf/benchmark_cann92_single_vs_fused.py \
  --group-list 'g0,g1,g2,g3,g4,g5,g6,g7,g8,g9,g10,g11,g12,g13,g14,g15,g16,g17,g18,g19,g20,g21,g22,g23,g24,g25,g26,g27'
```

## 8. 前置检查和失败时如何解读

脚本会在计时前检查：

- torch_npu 是否提供 `npu_grouped_matmul`、`npu_format_cast`、`npu_convert_weight_to_int4pack`、`float8_e8m0fnu`；
- GMM weight 的 NPU format 是否真的是 29；
- 已 source 的 custom package 是否导出两个 ops-nn ACLNN API；
- GMM 输出是否为 `[1539,6144]` BF16；
- 单算子和融合算子输出 shape 是否都为 `[1539,3072]` 与 `[1539,48,2]`。

如果找不到 `aclnnSituMxQuant`，不是「CANN 9.2 少装了一个内置算子」，而是当前 ops-nn 自定义包没有编译/安装 `situ_mx_quant`，或者没有 source 正确 vendor 的 `set_env.bash`。

## 9. 已知限制

1. 脚本无法从 ACLNN 符号反查融合 kernel 是「旧 workspace 版」还是「ops-tensor Phase B/C/D 版」，所以必须由安装者保证安装包版本；`--fused-label` 只是记录标签，不是技术验证。
2. 默认 group list 是均匀假设，真实 MoE 路由分布可能让 GMM 时间不同。
3. 为了通过 torch_npu 的官方转换路径构造 FP4 NZ weight，setup 阶段会短暂创建约 2.297 GiB FP32 weight、0.574 GiB FP8 NZ weight 和 0.287 GiB FP4 weight；另外融合入口还有约 0.287 GiB 的 FP4 原始载体。这些不计时，但会影响最小可用显存。
4. 本脚本是性能对比，只做接口、dtype 和 shape 预检，不重复精度验收。精度仍使用已有 `tests/st/test_grouped_matmul_situ_quant_precision.py` 及 SituMxQuant 单算子测试。

## 10. 本次代码落盘

- 性能脚本：`matmul/grouped_matmul_situ_quant/tests/perf/benchmark_cann92_single_vs_fused.py`
- 本分析文档：`Anotes/sg/1014/cann92_single_vs_fused_benchmark.md`

本次没有新建 SiTU 计算实现，也没有修改 `quant/situ_mx_quant` 的算子代码；性能脚本只复用现有 Torch/ACLNN adapter。

## 11. 2026-10-16 15:13:31 CST — 精度与性能脚本统一针对最新代码

本次按用户更新的要求，两份脚本都改为最新版本目标。详细原因、测试数据缺陷、GMM 转置 view/stride、接口修正、同步修正、最短板端命令和验证边界，见 [最新精度与性能对比记录（2026-10-16 15:13:31 CST）](2026-10-16_15-13-31_latest_precision_performance_comparison.md)。

当前行为替代前文旧方案：

1. 基线 GMM 直接调用 CANN 的 `aclnnGroupedMatmulWeightNz`，与融合共用一份 FP4 NZ 原始 buffer；删除报错的 TorchNPU format-cast/pack8 链，不再要求 format 返回值严格等于 29。
2. 两个 ops-nn adapter 都从当前仓内 C++ 源码 JIT，默认标签为 `latest_installed`，不再优先使用旧 wheel。JIT 不更新设备 kernel，必须重装并 source 最新 .run。
3. 精度参考来自 CANN GMM → 仓内 SituMxQuant 的实际输出；性能脚本同样先检查精度，失败时不开始性能计时。
4. 输入已换成非退化固定种子数据，不再使用旧全 1 性能数据或会在 K 轴正负抵消的 ST 数据。
5. 不再需要先用 FP32 carrier 构造两份不同权重；两条路径消费相同的 FP4 字节。

本机通过 host-only 描述符/数据/入口检查，未执行真实 CANN JIT 编译和 950 性能测试。不能把本次脚本修改说成已经得到板端精度通过或性能提升结论。

## 12. 2026-10-16 15:54:16 CST — Perf 截图的实际失败阶段及融合 kernel 修正

最新记录时间：2026-10-16 15:54:16 CST（Asia/Shanghai）。IMG_7845 的第357行是融合调用后的同步，不是 standalone SiTU 同步；后者在347行已成功返回。图中 CANN GMM 也完成非零 CPU 校验。因此原始字节/NZ GMM adapter 已有这项板端成功证据，当前失败定位到融合 kernel。

本轮保留直接 ACLNN 基线与共享输入方案，只增加各算子的 launch/synchronized 标记和融合后立即同步；设备侧修正共享 UB 的标量交接、真实 M 读取、paired M_FIX 依赖及 kernel 末尾排空。精度套件增到19项，一键验证增加 A5/M1024 的性能预检和计时。详细记录见 [2026-10-16 15:54:16 AIV 异常与交接 v2](2026-10-16_15-54-16_fusion_aiv_timeout_ub_handoff_v2.md)。

截图里的 Torch weight carrier format=30 不是本轮继续改打包的依据：实际 ACL descriptor 为 FP4/NZ，且 GMM CPU 校验已经通过。不能把 fused AIV fault 再解释成“weight 没有 format_cast 成29”。本轮新设备修改尚未在本机无设备环境下取得板端通过数据。
