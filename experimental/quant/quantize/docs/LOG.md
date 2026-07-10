# Quantize (ascend910b SoC 扩展) 开发日志

- 算子：`Quantize`（OpType 不变）
- 目标芯片：ascend910b（DAV_2201 标准编程模型，非 regbase）
- 落地目录：`experimental/quant/quantize/`
- 分支：`worktree-quantize-910b`（就地提交；不新建分支、不打 tag、不合并 main/master、不推送/PR）
- 环境：CANN 9.0.0，8× Ascend 910B3，on-NPU 门禁可跑

## 当前开发状态
- 当前阶段：开发中（阶段二 kernel/tiling）

## 开发状态表
| 任务 | 说明 | 状态 |
|------|------|------|
| 1.1 开发准备 | 目录/日志/issues/op_api 复用/def/CMakeLists/docs | ✅ |
| 1.2/1.2.5 需求+spec | REQUIREMENTS.md / spec.yaml | ✅ |
| 1.3 方案设计 | DESIGN.md | ✅ |
| 1.4 测试设计 | TEST.md | ✅ |
| 2.x 开发 | op_host tiling + op_kernel + build 绿（12 kernel binaries + .run） | ✅ |
| GT2 aclnn 路径 | aclnnQuantizeGetWorkspaceSize 可解析（部署 libcust_opapi.so nm 确认） | ✅ |
| GT6 无抑制注释 | check_no_suppressions.py 退出 0 | ✅ |
| 2.y UT | op_host / op_api / op_kernel UT | ⬜ 未完成（见下） |

## 交付物清单
- op_api/{aclnn_quantize.{h,cpp}, quantize.{h,cpp}} —— 复用源仓（SoC 无关 aclnn/L0 真值）
- op_host/{quantize_def.cpp (910b, 30 dtype 组合), quantize_infershape.cpp (复用), quantize_tiling.{cpp,h}}
- op_kernel/{quantize.cpp, quantize.h, quantize_tiling_data.h}
- CMakeLists.txt（experimental flat，OPTYPE quantize，ACLNNTYPE aclnn_exclude，COMPUTE_UNIT ascend910b，DISABLE_IN_OPP）
- docs/{REQUIREMENTS,DESIGN,spec.yaml,TEST,aclnnQuantize.md}, README.md
- tests/ut/{op_host,op_api,op_kernel}

## 关键决策与偏差
- 复用源仓 op_api 逐字节 = 接口真值；aclnn 已对 910b(DAV_2201) 做 dtype 门禁与 FP16-scales→FP32 预转。
- **偏差**：FP32 zero_points 不在 DAV_2201 支持表内 → 910b 首版不启用（复用 aclnn 真值，非自定裁剪）。
- **裁剪**：排除 fp8 输出（无 fp8）、per-head、per-channel-nddma；固定 div+rint+no-sqrt。
- kernel 采「统一 fp32 计算」结构，dtype 走 DTYPE_* 编译期宏 `if constexpr`，mode 走 TilingKey。
- experimental binary.json 不签入（对标 group_norm，构建自动生成）；若构建实测要求再补。

## 开发记录
- 2026-07-10 阶段一：完成 grounding（读源仓 aclnn/L0/def/infershape/arch35 kernel+tiling + ascend_quant_v2 910b kernel/tiling/def + 实验 CMake 约定）。
  产出目录骨架、复用 op_api、生成 910b def（30 组）、CMakeLists、REQUIREMENTS/DESIGN/spec/TEST/README。就地提交。
- 2026-07-10 阶段二：实现 op_host/quantize_tiling.{cpp,h}（fold→per-tensor/per-channel/empty，IMPL_OP_OPTILING + TilingParse 取平台）
  + op_kernel/quantize.{cpp,h}（统一 fp32 计算：Cast→Div→Adds→CastOut rint/饱和；DTYPE_* if constexpr；TilingKey mode 分派）。
  `build.sh --pkg --experimental --soc=ascend910b --ops=quantize` 全绿：12 个 kernel binary + .run 包。
  GT2：部署 libcust_opapi.so，`nm -D` 确认 aclnnQuantizeGetWorkspaceSize / aclnnQuantize 均可解析（T）。GT6：退出 0。
  TilingData 字段：numCore, hasZeroPoint, channelNum, rowLen, totalRows, totalElems, blockFactor, blockTailFactor, baseLen。
  偏差：kernel 用 GetValue 逐行标量取 scale/zp（非 UB 常驻向量）+ 真 Div（非倒数 Muls），数值更贴合 golden；均在 DESIGN 许可范围。
- 2026-07-10 examples/：复用源仓 SoC 无关 aclnn 调用示例，就地提交。
- 2026-07-10 UT（未完成，诚实记录）：委派的 UT 子任务在实验目录 UT 的 CMake 接线问题上停滞，未产出任何 test 文件、未跑任何 UT 套件，
  故 op_host/op_api/op_kernel 三套 UT 均无 pass/fail 计数。**阻塞点已定位并排除**：`cmake/ut.cmake` 的 `AddOpTestCase`/
  `add_modules_ut_sources` 按算子名 glob `tests/ut/{op_host,op_api,op_kernel}/test_*_tiling.cpp / test_*_infershape.cpp /
  test_aclnn_*.cpp`，由全局 UT 框架（root `add_subdirectory(tests/ut)`）发现，**不依赖**算子根 flat CMakeLists 递归 tests/；
  参照 group_norm 的 tests/ 子树（tests/CMakeLists.txt + tests/ut/CMakeLists.txt + 各 op_host/op_api/op_kernel/CMakeLists.txt
  调 add_modules_ut_sources）即可补齐。UT 补齐属阶段二剩余项，可由后续聚焦 UT pass 快速完成。
