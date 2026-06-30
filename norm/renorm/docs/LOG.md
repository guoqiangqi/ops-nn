# renorm 算子开发日志

## 开发规则
下面开发规则需要严格遵守：
1. 使用 conda `rrh` 环境，环境变量：`source /opt/rrh/zhengbao/0609/ascend-toolkit/set_env.sh`
2. 编译时优先使用 opc 快速编译脚本（仅编译 kernel binary），再复制到 CANN 安装目录，减少全量编译耗时
3. 遇到超过 3 次修改仍未解决问题，必须把错误信息和修改思路与用户讨论，确认后再修改
4. 精度调试时优先验证简单场景：p=0 → p=1 → p=2 → p=inf，逐步递进
5. 精度测试脚本归档在 `tests/` 目录下，不要每次运行时重写
6. 不要对build和build_out目录进行删除
7. 不要再L2中进行转置或者小算子拼接，保证尽量不使用额外内存
8. 某个测试脚本精度失败时，停止其他测试脚本运行，确认问题所在
9. 代码本地修改之后不需要同步到环境上，会进行自动同步
10. 哪里不懂，直接问我，不要乱搞

## 开发环境
1. linux机器，用户名：root，密码：A#E(8eKqj4
2. conda 环境 rrh，环境变量：`source /opt/rrh/zhengbao/0609/ascend-toolkit/set_env.sh`
3. CANN 安装目录：/opt/rrh/zhengbao/0609/cann-9.1.0/opp/vendors/custom_nn/.../renorm

## opc 快速编译脚本

仅修改 kernel 代码后，无需全量 `build.sh`，可用 opc 直接编译单个 kernel binary 并替换到 build_out 目录，然后运行安装包部署：

```bash
#!/bin/bash
# quick_build.sh — renorm kernel 快速编译脚本
# 4 个功能：1.复制kernel源码到build目录 2.执行opc编译 3.检查二进制文件 4.复制二进制到build_out打包目录
# 用法: bash quick_build.sh [fp32|fp16|bf16|all]

set -e
SRC_DIR=/opt/rrh/code/ops-nn
BUILD_DIR=$SRC_DIR/build/binary/ascend910b
BUILD_OUT=$SRC_DIR/build_out

source /opt/rrh/zhengbao/0609/ascend-toolkit/set_env.sh
export ASCEND_GLOBAL_LOG_LEVEL=3

# 1. 复制 kernel 源码到 build 目录
mkdir -p $BUILD_DIR/src/arch35/common
cp $SRC_DIR/norm/renorm/op_kernel/renorm.cpp $BUILD_DIR/src/renorm.cpp
cp $SRC_DIR/norm/renorm/op_kernel/arch35/renorm.h $BUILD_DIR/src/arch35/renorm.h
cp $SRC_DIR/norm/renorm/op_kernel/arch35/renorm_tiling_data.h $BUILD_DIR/src/arch35/renorm_tiling_data.h
cp $SRC_DIR/norm/renorm/op_kernel/arch35/renorm_tiling_key.h $BUILD_DIR/src/arch35/renorm_tiling_key.h
cp $SRC_DIR/norm/renorm/op_kernel/arch35/common/renorm_common.h $BUILD_DIR/src/arch35/common/renorm_common.h
cp $SRC_DIR/norm/renorm/op_kernel/arch35/renorm_p_positive.h $BUILD_DIR/src/arch35/renorm_p_positive.h
cp $SRC_DIR/norm/renorm/op_kernel/arch35/renorm_p_zero.h $BUILD_DIR/src/arch35/renorm_p_zero.h
cp $SRC_DIR/norm/renorm/op_kernel/arch35/renorm_p_inf.h $BUILD_DIR/src/arch35/renorm_p_inf.h
cp $SRC_DIR/norm/renorm/op_kernel/arch35/renorm_maxnorm_zero.h $BUILD_DIR/src/arch35/renorm_maxnorm_zero.h

OPC_SRC=$BUILD_DIR/src/renorm.py
export BUILD_KERNEL_SRC=$BUILD_DIR/src/renorm.cpp
OUTPUT_DIR=/tmp/renorm_opc_out
mkdir -p $OUTPUT_DIR

TARGET=${1:-all}

# 2-4: 编译 + 检查 + 复制到 build_out
compile_one() {
    local DTYPE=$1
    local PARAM_JSON=$2
    local BIN_NAME=$3
    echo "[INFO] Compiling $DTYPE..."
    rm -rf $OUTPUT_DIR/*
    opc $OPC_SRC --main_func=renorm --input_param=$PARAM_JSON --soc_version=Ascend910B1 --output=$OUTPUT_DIR --impl_mode=high_performance --op_mode=dynamic
    if [ ! -f "$OUTPUT_DIR/${BIN_NAME}.o" ] || [ ! -f "$OUTPUT_DIR/${BIN_NAME}.json" ]; then
        echo "[ERROR] $DTYPE kernel binary not generated!"
        exit 1
    fi
    local DEST=$BUILD_OUT/opp/vendors/custom_nn/op_impl/ai_core/tbe/kernel/ascend910b/renorm
    mkdir -p $DEST
    cp $OUTPUT_DIR/${BIN_NAME}.o $DEST/
    cp $OUTPUT_DIR/${BIN_NAME}.json $DEST/
    echo "[OK] $DTYPE kernel → $DEST"
}

if [ "$TARGET" == "fp32" ] || [ "$TARGET" == "all" ]; then
    compile_one fp32 $BUILD_DIR/gen/renorm/Renorm_1256fb427252eee2462eaada54e75499_param.json Renorm_1256fb427252eee2462eaada54e75499
fi
if [ "$TARGET" == "fp16" ] || [ "$TARGET" == "all" ]; then
    compile_one fp16 $BUILD_DIR/gen/renorm/Renorm_dda2f6716e52355cb0d94d7dbc514d84_param.json Renorm_dda2f6716e52355cb0d94d7dbc514d84
fi
if [ "$TARGET" == "bf16" ] || [ "$TARGET" == "all" ]; then
    compile_one bf16 $BUILD_DIR/gen/renorm/Renorm_9b7966e936873ea64320fa5b115c7b56_param.json Renorm_9b7966e936873ea64320fa5b115c7b56
fi

echo "[DONE] Run install: cd $BUILD_OUT && ./cann-ops-nn-custom_linux-aarch64.run --force"
```

> **注意**：
> - 首次使用前需要先运行一次全量 `bash build.sh --ops=renorm --soc=ascend910b -j8 --pkg` 生成 build 目录和安装包
> - `opc` 命令需要传 `.py` wrapper 文件（不是 `.cpp` 目录），同时设置 `BUILD_KERNEL_SRC` 环境变量指向 `.cpp` 文件
> - 编译产物直接 cp 到 CANN vendor 目录（需要权限允许）

## 运行验证命令

```bash
conda activate rrh
source /opt/rrh/zhengbao/0609/ascend-toolkit/set_env.sh
export ASCEND_CUSTOM_OPP_PATH=/opt/rrh/zhengbao/0609/cann-9.1.0/opp/vendors/custom_nn
export LD_LIBRARY_PATH=/opt/rrh/zhengbao/0609/cann-9.1.0/opp/vendors/custom_nn/op_api/lib/:${LD_LIBRARY_PATH}

cd /opt/rrh/code/ops-nn/norm/renorm
# 按 p 值拆分的独立验证脚本
python3 tests/test_renorm_p0.py
python3 tests/test_renorm_p1.py
python3 tests/test_renorm_p2.py
python3 tests/test_renorm_p3.py
python3 tests/test_renorm_p_inf.py
# maxNorm=0 特殊路径（跨 p 值）
python3 tests/test_renorm_maxnorm_zero.py
```

## 开发状态

| 阶段 | 任务 | 状态 | 完成时间 |
|------|------|------|----------|
| 1.1 | 开发准备 | ✅ | 2026-06-13 |
| 1.2 | 需求分析 | ✅ | 2026-06-13 |
| 1.2.5 | spec 生成（9-stage PASS） | ✅ | 2026-06-13 |
| 1.2.5R | spec 自审（状态=✅） | ✅ | 2026-06-13 |
| 1.3 | 方案设计（dim 语义修正后） | ✅ | 2026-06-13 |
| 1.3R | 方案评审（状态=✅） | ✅ | 2026-06-13 |
| 1.4 | 测试设计 | ✅ | 2026-06-13 |
| 1.4R | 测试设计评审（状态=✅） | ✅ | 2026-06-13 |
| CP2 | 用户确认（dim修正反馈） | ✅ | 2026-06-13 |
| 2-迭代一 | 骨架搭建 | ✅ | 2026-06-25 |
| 2-迭代二 | 策略整合（代码重写） | ✅ | 2026-06-29 |
| 2-迭代三 | 全量覆盖 | ✅ | 2026-06-29 |
| 3.1 | 精度验收 | ✅ | 2026-06-29 68用例全PASS |
| 3.2 | 性能验收 | ⬜ | |
| 4.1 | 文档与示例 | ⬜ | |
| 4.2 | 代码检视 | ⬜ | |
| 4.3 | 开发总结 | ⬜ | |

## 用户需求

- 算子名称：renorm
- 目标架构：A5 (dav-3510) + A2 (dav-2201)
- 开发目录：/opt/rrh/code/ops-nn/norm/renorm
- 说明：不需要关注 renorm 之前文件内容，生成全新的 A5 实现
- CP2 用户修正：dim 是保留轴（切片轴），归约发生在所有非 dim 轴上

## 环境信息

- NPU 设备：Ascend910B3 (dav-2201)
- CANN Toolkit：9.1.0 (aarch64)，路径 /opt/rrh/zhengbao/0609/cann-9.1.0
- 开发模式：registry-invoke（APT 模板编程）
- 编译命令：`bash build.sh --ops=renorm --soc=ascend910b -j8 --pkg`
- 安装命令：`unset ASCEND_CUSTOM_OPP_PATH && ./cann-ops-nn-custom_linux-aarch64.run --force`
- 运行验证：`source set_env.sh && export ASCEND_CUSTOM_OPP_PATH=... && export LD_LIBRARY_PATH=...`

## 交付物清单

| 文件/目录 | 路径 | 状态 |
|-----------|------|------|
| 开发日志 | docs/LOG.md | ✅ |
| 问题目录 | issues/ | ✅ |
| 需求文档 | docs/REQUIREMENTS.md | ✅ |
| aclnnAPI 文档 | docs/aclnnRenorm.md | ✅ |
| spec.yaml | docs/spec.yaml | ✅（9-stage PASS） |
| spec 自审报告 | docs/SPEC_REVIEW.md | ✅ |
| 设计文档 | docs/DESIGN.md | ✅（dim语义已修正） |
| 方案评审报告 | docs/DESIGN_REVIEW.md | ✅ |
| 测试设计文档 | docs/TEST.md | ✅ |
| 测试设计评审 | docs/TEST_REVIEW.md | ✅ |
| 迭代执行计划 | docs/PLAN.md | ✅ |
| 算子定义 | op_host/renorm_def.cpp | ✅ |
| 形状推导 | op_host/renorm_infershape.cpp | ✅ |
| Tiling 实现 | op_host/arch35/renorm_tiling.cpp | ✅ |
| TilingData | op_kernel/arch35/renorm_tiling_data.h | ✅ |
| TilingKey | op_kernel/arch35/renorm_tiling_key.h | ✅（简化为只含 dtype） |
| Kernel 入口 | op_kernel/renorm.cpp | ✅（重命名 renorm_apt.cpp→renorm.cpp，去掉 debug 穿刺） |
| Kernel 主入口 | op_kernel/arch35/renorm.h | ✅（重写：去掉 Queue，用纯 TBuf 管理） |
| 公共工具 | op_kernel/arch35/common/renorm_common.h | ✅ |
| p>0 场景 | op_kernel/arch35/renorm_p_positive.h | ✅ |
| p=0 场景 | op_kernel/arch35/renorm_p_zero.h | ✅ |
| p=inf 场景 | op_kernel/arch35/renorm_p_inf.h | ✅ |
| maxNorm=0 场景 | op_kernel/arch35/renorm_maxnorm_zero.h | ✅ |
| maxNorm=0 穿刺验证 | tests/test_renorm_maxnorm_zero.py | ✅（10/10 PASS） |
| p=0 穿刺验证 | tests/test_renorm_p0.py | ✅（12/12 PASS） |
| p=1 穿刺验证 | tests/test_renorm_p1.py | ✅（13/13 PASS） |
| p=2 穿刺验证 | tests/test_renorm_p2.py | ✅（13/13 PASS） |
| p=3 穿刺验证 | tests/test_renorm_p3.py | ✅（10/10 PASS） |
| p=inf 穿刺验证 | tests/test_renorm_p_inf.py | ✅（11/11 PASS） |
| CMakeLists | CMakeLists.txt | ✅ |
| 手动配置 | op_host/config/ascend910b/ | ✅ |

## 开发记录

- 2026-06-13 阶段1.1 开发准备完成
- 2026-06-13 阶段1.2 需求分析完成，CP1 通过
- 2026-06-13 阶段1.2.5 spec.yaml 9-stage PASS + 1.2.5R 自审通过
- 2026-06-13 阶段1.3 方案设计 + 1.3R 方案评审通过
- 2026-06-13 阶段1.4 测试设计 + 1.4R 评审通过
- 2026-06-13 CP2 用户确认通过（dim语义修正：dim=保留轴，归约在所有其他轴）
- 2026-06-13 阶段二进入：A2编译成功，maxNorm=0穿刺验证10/10 PASS（旧安装路径不生效）
- 2026-06-13 编译修复：InitBuffer(TBuf)2参数、RoundMode::CAST_NONE、ScalarPow、GetAttrPointer、Duplicate一次性+DataCopyPad分chunk
- 2026-06-15 重新编译+安装到正确路径（opp/vendors/custom_nn），发现之前"成功"是旧安装不生效
- 2026-06-15 FP32 maxNorm=0 报错 `tiling key: 1280`，其余 9/10 PASS
- 2026-06-15 发现 simplifiedKey 只覆盖 NORM_MODE 0/1（缺少 2/3/4/5），INFERCHANNEL 编译器推断不全
- 2026-06-15 尝试 switch 分支覆盖所有 NORM_MODE → 无效，INFERCHANNEL 不通过源代码分支推断
- 2026-06-15 用户确认：simplifiedKey 中 `p=0/1` 代表 implMode（performance/precision），不是 NORM_MODE
- 2026-06-15 APT 模板简化：移除 NORM_MODE 模板参数，改为运行时分支判断 p/maxNorm
- 2026-06-15 简化后编译成功（3 个 kernel binary: FP32/FP16/BF16）
- 2026-06-15 简化后安装验证：FP32 maxNorm=0 仍报 `tiling key: 1280`
- 2026-06-15 用户指出根本原因：tilingKey 没有具体实现代码
- 2026-06-15 确认：tiling so（libcust_opmaster_rt2.0.so）中没有 renorm tiling 函数符号
- 2026-06-15 运行时使用内置算子的 tiling 函数，查找内置 kernel binary，不支持 maxNorm=0
- 2026-06-25 修复问题3：将 renorm_apt.cpp 重命名为 renorm.cpp，解决 ascendc_impl_build.py 找不到源文件的问题
- 2026-06-25 移除 renorm_apt.cpp 中 debug 穿刺代码，改为读取自定义 RenormTilingData 并调用算子
- 2026-06-25 maxNorm=0 穿刺验证 10/10 PASS（之前阻塞的 FP32 场景通过）
- 2026-06-25 发现 p>0/p=0/p=inf 精度问题：旧版 Process() 使用 TQue(inputQueue/outputQueue) 管理 buffer，buffer 大小远小于 totalElements，导致 UB 溢出覆盖 normBuf/scaleBuf
- 2026-06-25 重写 renorm.h：去掉 TQue，改为纯 TBuf 管理（dataBuf/workBuf/normBuf/scaleBuf），修复 buffer 溢出问题
- 2026-06-27 回退到代码生成阶段：发现上一版 kernel 代码违反 API 黑名单（GetValue/SetValue 循环遍历 tensor），导致性能严重下降
- 2026-06-27 全面重写 kernel 代码，用 Vector API 替换所有标量循环：
  - renorm_common.h: LoadChunkAndCastToFP32(DataCopyPad+Cast) + ComputeScaleCommon(单值GetValue/SetValue) + ScaleAndStoreChunk(Muls批量乘+DataCopyPad)
  - renorm_p_positive.h: Abs+Mul(p=2)/Abs+Log+Muls+Exp(通用p) + ReduceSum + Sqrt/Exp+Log(1/p)
  - renorm_p_zero.h: Compare(CMP_NE) + Select(VSEL_TENSOR_SCALAR) + ReduceSum
  - renorm_p_inf.h: Abs + ReduceMax
  - renorm.h: 分 chunk buffer(不存全量数据) + Process 调用各场景函数，GetValue/SetValue 仅用于单个标量
- 2026-06-27 GetValue/SetValue 使用规则确认：单值（ReduceSum/ReduceMax 输出、范数值、缩放因子）允许使用；循环遍历 tensor 禁止
- 2026-06-27 代码全部删除后重新生成（CANNBot Step 3 开发流程）：
  - 基于设计文档和 celu 参考实现，从零生成完整 kernel 代码
  - tiling: bytesPerElement 加入 zerosBuf(fp32=4) 空间，tileLength = (ubSize - 64) / (typeSize + 4 + 1 + 4)
  - renorm_common.h: LoadChunkAndCastToFP32(DataCopyPad+Duplicate+Cast) + ComputeScale + StoreScalesToGM(Cast+DataCopyPad) + ScalarSqrt + ScalarPow(Log+Muls+Exp)
  - p_positive: p=2 用 Abs+Mul，p=1 用 Abs，通用 p 用 Abs+Maxs+Log+Muls+Exp；ReduceSum 累加后 Sqrt/ScalarPow 取 1/p 次方
  - p_zero: Compare(CMP_NE) + Select(VSEL_TENSOR_SCALAR, 1, 0) + ReduceSum 统计非零计数，zerosBuf 提供 0 比较源
  - p_inf: Abs + ReduceMax 取最大绝对值
  - maxnorm_zero: Duplicate 置零 scaleBuf
  - renorm.h: TBuf 管理 7 个 buffer(data/work/mask/zeros/reduce/scale/tmp)，Process 按 normMode 分支调用场景函数
  - renorm.cpp: APT 模板入口 REGISTER_TILING_DEFAULT + GET_TILING_DATA_WITH_STRUCT
  - 交付文件清单（10 个）：
    1. op_host/arch35/renorm_tiling.cpp
    2. op_kernel/arch35/renorm_tiling_data.h
    3. op_kernel/arch35/renorm_tiling_key.h
    4. op_kernel/renorm.cpp
    5. op_kernel/arch35/renorm.h
    6. op_kernel/arch35/common/renorm_common.h
    7. op_kernel/arch35/renorm_p_positive.h
    8. op_kernel/arch35/renorm_p_zero.h
    9. op_kernel/arch35/renorm_p_inf.h
    10. op_kernel/arch35/renorm_maxnorm_zero.h
- 2026-06-29 精度调试与验收：
  - 按 p 值拆分测试脚本：test_renorm_p0/p1/p2/p3/p_inf/maxnorm_zero.py
  - 修复 BF16 精度问题：CastBackToDtype 中 FP32→BF16 的 Cast RoundMode 由 CAST_NONE 改为 CAST_RINT
  - 发现 opc 快速编译不支持 kernel printf，全量编译后 printf 正常输出
  - 修复 p=0 场景 UB buffer 溢出：alignedTileLen 从对齐到 8 改为对齐到 64（Compare API 要求 256 字节对齐），避免 alignedLen64 > alignedTileLen 导致 padding 区域读到垃圾数据
  - 全量编译 + 安装 + 全部 6 个测试脚本验证通过（68 用例全 PASS）：
    - p=0: 12/12 PASS
    - p=1: 13/13 PASS
    - p=2: 13/13 PASS
    - p=3: 10/10 PASS
    - p=inf: 11/11 PASS
    - maxNorm=0: 10/10 PASS

---

## 关键问题记录

### 问题1：APT 模板 INFERCHANNEL simplifiedKey 覆盖不全（已解决）

**现象**：INFERCHANNEL 编译器只推断出 NORM_MODE 0 和 1 的 simplifiedKey，缺少 2/3/4/5。
**原因**：INFERCHANNEL 通过运行 tiling 函数来推断 tilingKey 的可能值，不是通过源代码分支分析。
**解决方案**：简化 APT 模板，移除 NORM_MODE 作为模板参数，改为运行时判断。INFERCHANNEL 只需推断 dtype 维度（3 种），每个 dtype 生成 1 个 kernel binary。

### 问题2：ASCENDC_TPL_SEL_PARAM 多余参数（已修复）

**现象**：FP32 maxNorm=0 报错 `tiling key: 1280`（旧版），修复后报错 `tiling key: 0`。
**原因**：`renorm_tiling.cpp` 中主流程的 `ASCENDC_TPL_SEL_PARAM(context, dTypeX, static_cast<uint32_t>(tilingKey))` 传了 2 个参数（dtype + tilingKey），但简化后的 APT 模板只接受 1 个参数（dtype）。
**修复**：两处 `ASCENDC_TPL_SEL_PARAM` 改为只传 dtype：
- 空 tensor 分支：`ASCENDC_TPL_SEL_PARAM(context, static_cast<uint32_t>(dataType))`
- 主流程：`ASCENDC_TPL_SEL_PARAM(context, dTypeX)`
**结果**：funcEntry 从 1280 变为 0（FP32 dtype=DT_FLOAT 枚举值=0），但仍报错 `BinaryGetFunctionByEntry failed, funcEntry=0`。

### 问题3：funcEntry 与 simplifiedKey 映射不匹配（已解决）

**现象**：修复 ASCENDC_TPL_SEL_PARAM 后，funcEntry=0（FP32），但运行时报错 `BinaryGetFunctionByEntry failed, funcEntry=0`。
**原因**：kernel 入口文件名为 `renorm_apt.cpp`（与算子类型名 `renorm` 不匹配），导致 `ascendc_impl_build.py` 无法生成 Python 包装文件，二进制构建失败（`cp: cannot stat 'tbe/dynamic/*.py'`）。
**修复**：
1. 将 `renorm_apt.cpp` 重命名为 `renorm.cpp`（匹配算子类型名）
2. 更新 UT 引用 `#include "../../../op_kernel/renorm.cpp"`
3. 删除旧文件 `renorm_apt.cpp`
**结果**：编译成功，maxNorm=0 穿刺验证 10/10 PASS（包括之前阻塞的 FP32）。

### 问题5：p>0/p=0/p=inf 精度问题（待修复）

**现象**：maxNorm=0 场景全 PASS 后，p>0 和 p=0/p=inf 场景全部精度失败。
**影响**：
- p>0: 0/12 PASS，输出值与 golden 差异巨大（甚至符号相反）
- p=0: 0/4 PASS，输出全零但 golden 也全零，rel_diff=1.0（比较逻辑问题）
- p=inf: 0/5 PASS，结果偏大
**根因分析**：
旧版 renorm.h 使用 inputQueue/outputQueue（TQue）管理数据，buffer 大小仅为 `tileLength_`（远小于 `totalElements`）。Process() 中 `DataCopy(inputLocal, inputGM, totalElements)` 将全量数据拷入小 buffer，导致 UB 溢出覆盖 normBuf/scaleBuf，范数计算结果错误。
**修复方案**：重写 renorm.h，去掉 inputQueue/outputQueue，改为纯 TBuf 管理：
- dataBuf: 全量数据（FP32 视角），大小 = totalElements * sizeof(float)
- workBuf: 临时计算空间（ScalarPow）
- normBuf: 范数结果
- scaleBuf: 缩放因子
**状态**：代码已重写，待编译验证。

### 问题4：DISABLE_IN_OPP TRUE 导致 tiling 不编译到 so（已修复）

**现象**：CMakeLists.txt 中 `DISABLE_IN_OPP TRUE` 导致 tiling 函数不在 OPP 包中编译。
**修复**：改为 `DISABLE_IN_OPP FALSE`。
**补充发现**：链接命令中包含了 renorm tiling `.o` 文件，但 so 被 strip（`-s` 选项），符号表不可见。全局初始化仍然执行（`dlopen` 时注册 tiling 函数），`funcEntry=0` 证明自定义算子的 tiling 函数确实被使用了。

### 问题6：BF16 CastBack RoundMode 错误（已修复）

**现象**：BF16 dtype 在 p=2 场景精度失败，FP32/FP16 正常。
**原因**：`CastBackToDtype` 中 FP32→BF16 的 Cast 使用了 `CAST_NONE`，应使用 `CAST_RINT`。FP16→FP32 用 `CAST_NONE` 正确，但 BF16 的尾数精度不同，需要 RINT 舍入。
**修复**：`renorm_common.h` CastBackToDtype 中 BF16 分支的 RoundMode 由 `CAST_NONE` 改为 `CAST_RINT`。
**结果**：BF16 全部场景精度通过。

### 问题7：p=0 场景 UB buffer 对齐不足导致溢出（已修复）

**现象**：p=0 场景 `shape=(9,21,17), dim=0, maxNorm=85, dtype=float16` 精度失败，nonzero_count 计算错误（全零切片 count=32 而非 0）。
**原因**：Compare API 要求 256 字节对齐（64 个 FP32），`alignedLen64 = (alignedLen8 + 63) / 64 * 64`，但 `alignedTileLen` 只对齐到 8。当 `tileLength=352` 时 `alignedLen64=384 > alignedTileLen=352`，workBuf/zerosBuf/onesBuf 溢出 32 个元素，padding 区域读到垃圾数据，导致 Compare/Select/ReduceSum 结果错误。
**修复**：`renorm.h` Init 中 `alignedTileLen` 从 `(tileLength_ > 64) ? tileLength_ : 64` 改为 `(tileLength_ + 63) / 64 * 64`（向上对齐到 64），确保 buffer 足够容纳 `alignedLen64`。
**结果**：p=0 全部 12 用例 PASS。

---

## APT 模板简化变更记录

### 变更1：renorm_tiling_key.h

**旧版**：`ASCENDC_TPL_ARGS_DECL(Renorm, D_T_X, NORM_MODE)` — 3 dtype × 6 NORM_MODE = 18 种组合
**新版**：`ASCENDC_TPL_ARGS_DECL(Renorm, D_T_X)` — 只有 3 dtype = 3 种组合
**简化原因**：INFERCHANNEL 无法推断所有 6 个 NORM_MODE 值，导致 kernel binary 缺失

### 变更2：renorm_apt.cpp → renorm.cpp

**旧版**：`template <typename D_T_X, int NORM_MODE> __global__ __aicore__ void renorm(...)`
**新版**：`template <typename D_T_X> __global__ __aicore__ void renorm(...)`
**额外变更**：文件重命名 `renorm_apt.cpp` → `renorm.cpp`（匹配算子类型名），去掉 debug 穿刺代码

### 变更3：renorm.h（二次重写）

**旧版**：`class Renorm<T>` — 使用 TQue(inputQueue/outputQueue) 管理 buffer，NORM_MODE 运行时分支
**新版**：`class Renorm<T>` — 去掉 TQue，使用纯 TBuf(dataBuf/workBuf/normBuf/scaleBuf)，NORM_MODE 运行时分支
**重写原因**：旧版 TQue buffer 大小仅 tileLength，DataCopy(totalElements) 溢出覆盖 normBuf/scaleBuf

### 变更4：renorm_tiling.cpp

**旧版**：`ASCENDC_TPL_SEL_PARAM(context, dTypeX, static_cast<uint32_t>(tilingKey))`
**新版**：`ASCENDC_TPL_SEL_PARAM(context, dTypeX)`
**简化原因**：只传 dtype，NORM_MODE 不再作为 APT 模板参数

### 编译产物变化

| 项目 | 旧版 | 新版 |
|------|------|------|
| kernel binary 数量 | 3（每 dtype 一个，但只覆盖 NORM_MODE 0/1） | 3（每 dtype 一个，覆盖所有 NORM_MODE） |
| simplifiedKey 覆盖 | 4 个/dtype（d=0/1, p=0/1） | 4 个/dtype（d=0/1, p=0/1） |
| kernel binary 文件名 | Renorm_hash_high_performance.o | Renorm_fp32/fp16/bf16_high_performance.o |
| NORM_MODE 分支方式 | if constexpr（编译期） | if (normMode_ == ...)（运行时） |
| Buffer 管理 | TQue(inputQueue/outputQueue) | 纯 TBuf(dataBuf/workBuf/normBuf/scaleBuf) |

---

## 全量编译和安装命令备忘

> 仅在首次部署或修改了 op_host 代码时使用全量编译。日常 kernel 修改请使用 opc 快速编译脚本。

```bash
cd /opt/rrh/code/ops-nn
conda activate rrh
source /opt/rrh/zhengbao/0609/ascend-toolkit/set_env.sh

# 全量编译
rm -rf build build_out
bash build.sh --ops=renorm --soc=ascend910b -j8 --pkg

# 安装
unset ASCEND_CUSTOM_OPP_PATH
cd build_out
./cann-ops-nn-custom_linux-aarch64.run --force
```
