# p=0 场景 UB 地址未对齐调试记录

## 问题现象
- p=0 场景运行时崩溃：`The UB address accessed by the VEC instruction is not aligned`
- 错误信息：`fixp_error0 info: 0x60000bb, fixp_error1 info: 0x47, blk:2/3, subErrType:4`
- p>0（maxNorm=0）场景正常通过

## 二分法注释调试过程

### 轮次1：注释 ComputeNormPZero 中所有 Vector API（Compare/Select/ReduceSum/Duplicate）
- **结果**：仍报错
- **结论**：问题不在 ComputeNormPZero 的 Vector API

### 轮次2：修改 LoadChunkAndCastToFP32，用 DataCopyPad 的 rightPad 替代手动 Duplicate padding
- **结果**：仍报错
- **结论**：问题不在 LoadChunkAndCastToFP32 的 Duplicate padding

### 轮次3：注释 ScaleAndStoreSlice 中所有操作
- **结果**：仍报错
- **结论**：问题不在 ScaleAndStoreSlice

### 轮次4：注释 Process 整个 for 循环体
- **结果**：仍报错
- **结论**：问题不在 kernel 代码本身

### 根因发现：quick_build.sh 未安装到实际路径
- `quick_build.sh` 只将 kernel binary 复制到 `build_out/opp/vendors/custom_nn/...` 目录
- 但实际运行路径是 `/opt/rrh/zhengbao/0609/cann-9.1.0/opp/vendors/custom_nn/...`
- 所有 quick_build 调试都在测试旧 kernel，注释代码未生效
- **解决**：改用全量 `build.sh --pkg` + `cann-ops-nn-custom_linux-aarch64.run --force` 安装

## 修复结果
全量编译+安装后，UB 对齐错误消失，转为精度问题：
- p=0: 2/4 PASS（FP16 PASS，FP32 部分 FAIL）
- p=inf: 1/5 PASS（FP16 PASS，FP32 FAIL）

## 经验教训
**quick_build.sh 只复制 kernel binary 到 build_out 目录，不安装到 CANN vendor 路径。**
调试时必须使用全量编译+安装，或修改 quick_build.sh 同时复制到安装路径。
