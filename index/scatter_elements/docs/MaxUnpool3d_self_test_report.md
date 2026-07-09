# aclnnMaxUnpool3d 自验证报告（新增 bf16 + indices int32/int64）

## 1. 概述

| 项 | 内容 |
| --- | --- |
| 算子 | `aclnnMaxUnpool3d`，`out[n][c][indices[n][c][i]] = self[n][c][i]`（其余置 0；stride/padding 为预留参数，不参与计算） |
| 本次改动 | `self`/`out` 新增 **bfloat16**；`indices` 支持 **int32 / int64** |
| 适配硬件 | Atlas A2 (ascend910b) / Atlas A3 (ascend910_93)，本报告在 **ascend910b (NPU910B3)** 实测 |
| 实现方式 | 拼接：Reshape → ZerosLike → `l0op::ScatterElements`(axis=末轴, reduction="none") → Reshape → ViewCopy；底层 ScatterElementsV2 上游即支持 bf16 + int32/int64 |
| 验证工具 | 官方 **AscendOpTest**（`run_test.py`，单算子 aclnn 真实路径），自定义 exe 链接含本次改动的 `cust_opapi` |
| 精度判据 | **AscendOpTest 默认阈值**（bf16 相对 0.004，fp16 0.001，fp32/int 0.0001 等） |
| 性能判据 | bf16 与 fp16 **持平**；indices int32 与 int64 **持平** |

> 说明：MaxUnpool 为纯值散射（reduction="none"），逐元素拷贝、其余补 0，无算术运算，各 dtype（含 bf16）理论 **bit 精确**；自测用每行唯一散射索引，golden 用 numpy `put_along_axis` 精确比对。

## 2. 构建与部署

```bash
source /home/developer/Ascend/ascend-toolkit/set_env.sh
cd ops-nn
bash build.sh --pkg --soc=ascend910b --ops=scatter_elements,scatter_elements_v2 -j16
./build_out/cann-ops-nn-custom_linux-aarch64.run --quiet         # -> vendor custom_nn
nm -D $ASCEND_HOME_PATH/opp/vendors/custom_nn/op_api/lib/libcust_opapi.so | grep MaxUnpool3d
#   -> aclnnMaxUnpool3d / aclnnMaxUnpool3dGetWorkspaceSize 已含本次 bf16 改动
```

## 3. 精度测试（AscendOpTest，默认阈值）

设计：**dtype × shape(4d/5d, 小/大) × indices(int32/int64) × 边界** 叉乘，共 **10 个 case**，全部默认阈值。
golden = `out=zeros; np.put_along_axis(out, indices, self)`（与算子语义一致）。stride/padding 取合法占位值 [1,1,1]/[0,0,0]。

| case | self dtype | indices | self shape | out shape | 结果 |
| --- | --- | --- | --- | --- | --- |
| mu3d_bf16_i64_4d | bfloat16 | int64 | (2,2,3,4) | (2,4,6,8) | ✅ pass |
| mu3d_bf16_i32_5d | bfloat16 | int32 | (2,2,2,3,3) | (2,2,4,5,6) | ✅ pass |
| mu3d_bf16_i64_lg | bfloat16 | int64 | (2,3,4,8,8) | (2,3,8,16,16) | ✅ pass |
| mu3d_fp16_i32_4d | float16 | int32 | (1,7,8,8) | (1,14,16,16) | ✅ pass |
| mu3d_fp32_i64_5d | float32 | int64 | (2,3,2,4,4) | (2,3,4,8,8) | ✅ pass |
| mu3d_int32_i32_5d | int32 | int32 | (2,2,2,4,4) | (2,2,4,8,8) | ✅ pass |
| mu3d_int16_i64_4d | int16 | int64 | (1,3,5,5) | (1,6,10,10) | ✅ pass |
| mu3d_int8_i32_5d | int8 | int32 | (2,2,3,4,4) | (2,2,6,8,8) | ✅ pass |
| mu3d_uint8_i64_4d | uint8 | int64 | (1,2,4,4) | (1,4,8,8) | ✅ pass |
| mu3d_bf16_single | bfloat16 | int32 | (1,1,1,1,1) | (1,1,2,2,2) | ✅ pass（边界：单元素） |

**精度合计：10 / 10 全部 PASS（AscendOpTest 默认阈值）。** 覆盖 7 种 dtype（重点 bf16）、4d/5d 输入、int32/int64 索引、小/大/单元素边界。

## 4. 性能测试（custom，bf16 vs fp16；int32 vs int64）

shape `[4,8,8,16,16] → [16,32,32]`，两段式 aclnn 背靠背计时，50 iters，µs/call（越小越快）：

| 变体 | bf16 + int64 | bf16 + int32 | fp16 + int64 | fp16 + int32 |
| --- | --- | --- | --- | --- |
| µs/call | 71.16 | 71.89 | 71.35 | 72.16 |

- **bf16 vs fp16**：int64 路径 71.16 vs 71.35（−0.3%）、int32 路径 71.89 vs 72.16（−0.4%）→ **持平**（bf16 甚至略快）。
- **int32 vs int64**：bf16 71.89 vs 71.16（+1.0%）、fp16 72.16 vs 71.35（+1.1%）→ **持平**。
- 结论：全部差异 ≤ ~1.1%（测量噪声量级），bf16≈fp16、int32≈int64，满足性能要求。

## 5. 复现步骤

```bash
export TORCH_DEVICE_BACKEND_AUTOLOAD=0; export PATH=$HOME/.local/bin:$PATH
V=$ASCEND_HOME_PATH/opp/vendors/custom_nn
export LD_LIBRARY_PATH=$V/op_api/lib:$LD_LIBRARY_PATH; export ASCEND_CUSTOM_OPP_PATH=$V
export CPLUS_INCLUDE_PATH=$ASCEND_HOME_PATH/../../aarch64-linux/include/aclnnop:$ASCEND_HOME_PATH/../../aarch64-linux/include/aclnnop/level2:$CPLUS_INCLUDE_PATH
cd <aot>
python3 _gen_maxunpool_cases.py        # 生成 cases3d.json + 唯一索引 bins
python3 run_test.py -i ir3d.json -c cases3d.json -a aclnn_mu3d_c --op-path $V/op_api --op-type custom -r r3d.csv
#   注意：换 case 集需用新的 -a 目录（aot exe 内嵌 case 列表）
g++ _mu_perf.cpp ... -lcust_opapi -o _mu_perf && ./_mu_perf   # 性能
```

## 6. 结论

- **精度：10/10 PASS**（AscendOpTest 默认阈值，单算子 aclnn 真实路径；7 dtype × 4d/5d × int32/int64 × 边界）。
- **性能：bf16≈fp16、int32≈int64（差异 ≤ ~1.1%）**，满足要求。
- aclnnMaxUnpool3d 新增 bf16 与 indices int32/int64 功能正确、泛化充分、性能达标。
