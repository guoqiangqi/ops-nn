#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# See LICENSE in the root of the software repository for the full text of the License.

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HOST = ROOT / "op_host" / "op_tiling" / "arch35"
KERNEL = ROOT / "op_kernel" / "fused_mat_mul.cpp"


class StreamKDispatchContractTest(unittest.TestCase):
    @staticmethod
    def active_kernel():
        source = KERNEL.read_text(encoding="utf-8")
        start = source.find("#if 0 // Superseded by the dispatchers above")
        if start != -1:
            end = source.index("#endif", start) + len("#endif")
            source = source[:start] + source[end:]
        return source

    def test_kernel_has_no_merge_markers(self):
        source = KERNEL.read_text(encoding="utf-8")
        for marker in ("<<<<<<< ", "=======", ">>>>>>> "):
            with self.subTest(marker=marker):
                self.assertFalse(any(line.startswith(marker) for line in source.splitlines()))
        self.assertFalse("#if 0 // Superseded by the dispatchers above" in source, "obsolete entry remains")

    def test_basic_batch_mix_and_other_paths(self):
        source = self.active_kernel()
        streamk = source.split("void FusedMatMulStreamK(", 1)[1].split(
            "void FusedMatMulKEqZero(", 1
        )[0]
        batch, single = streamk.split("    } else {\n        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData", 1)
        # Batch Add/Mul fuses through the shared-UB Mix kernel; FP32 keeps the inherited path.
        self.assertIn("MatMulMixStreamKActKernel<", batch)
        self.assertIn("if constexpr (AscendC::IsSameType<DTYPE_Y, float>::value)", batch)
        self.assertIn("tilingData.batchDimAll, args.x3GM, tilingData.batchX3", batch)
        self.assertIn("MatMulStreamKActKernel<", batch)
        # Single-matrix Add/Mul stays on the inherited Basic Stream-K dispatch.
        self.assertIn("MatMulStreamKActKernel<", single)
        self.assertIn("args.workspaceGM, tilingData, 1, args.x3GM", single)

    def test_active_entry_and_tensor_dispatch(self):
        source = self.active_kernel()
        entry = source.split("__global__ __aicore__ void fused_mat_mul(", 1)[1]
        self.assertIn("FusedMatMulBasicDispatch<", entry)
        self.assertIn("FusedMatMulTensorDispatch<", entry)
        tensor = source.split("void FusedMatMulTensorStreamK(", 1)[1].split(
            "void FusedMatMulTensorDispatch(", 1
        )[0]
        self.assertIn("FusedMatMulAddMulStreamKKernel<", tensor)
        self.assertIn("MatMulStreamKKernel<", tensor)
        self.assertIn("FusedMatMulSigmoidAswBasicKernel<", source)
        self.assertIn("FusedMatMulWithScaleAddAswBasicKernel<", source)
        self.assertIn("FusedMatMulKEqZero<", source)

    def test_single_path_is_not_rerouted_to_mix(self):
        source = (HOST / "fused_mat_mul_basic_streamk_tiling.cpp").read_text(encoding="utf-8")
        tiling = source.split("FusedMatMulStreamKTiling::DoOpTiling()", 1)[1].split(
            "bool FusedMatMulBatchStreamKTiling::IsCapable()", 1
        )[0]
        # The single-matrix route keeps the upstream contract: no Mix admission, no slot
        # workspace, and pure SK only (a DP prefix would bypass the fusion epilogue).
        self.assertNotIn("useMixStreamK_", tiling)
        self.assertIn("basicApi_ = false", tiling)
        capable = source.split("FusedMatMulStreamKTiling::IsCapable()", 1)[1].split(
            "FusedMatMulStreamKTiling::DoOpTiling()", 1
        )[0]
        self.assertIn("totalMNCnt > compileInfo_.aicNum / NUM_TWO", capable)
        self.assertIn("MatMulV3BasicStreamKTiling::IsCapable()", capable)

    def test_workspace_is_specific_to_non_fp32_batch_mix(self):
        source = (HOST / "fused_mat_mul_basic_streamk_tiling.cpp").read_text(encoding="utf-8")
        batch = source.split("FusedMatMulBatchStreamKTiling::GetWorkspaceSize() const", 1)[1]
        # The slot budget follows the admission decision, so relu and rejected Add/Mul keep
        # the parent's workspace instead of reserving Mix slots.
        self.assertIn("if (!useMixStreamK_)", batch)
        self.assertIn("BatchMatMulV3BasicStreamKTiling::GetWorkspaceSize()", batch)
        self.assertIn("compileInfo_.aicNum * BASIC_BLOCK_SIZE_256 * BASIC_BLOCK_SIZE_256 * DATA_SIZE_FP32", batch)
        self.assertIn("RPC_WORKSIZE * MB_SIZE", batch)

    def test_batch_mix_admission_bounds_slots_and_reducer(self):
        source = (HOST / "fused_mat_mul_basic_streamk_tiling.cpp").read_text(encoding="utf-8")
        admission = source.split("FusedMatMulBatchStreamKTiling::CanUseMixStreamK() const", 1)[1]
        admission = admission.split("\nstd::vector<size_t> ", 1)[0]
        # A partial is written into a fixed 256x256 FP32 slot; a larger tile would overrun it.
        self.assertIn("baseM > SLOT_TILE || baseN > SLOT_TILE", admission)
        # A zero MN remainder means no SK tile at all.
        self.assertIn("tailTiles == 0", admission)
        # Slot count is tail tiles x K slices x batch and must fit the AIC-sized reservation.
        self.assertIn("skTasks > coreNum", admission)
        # The reducer keeps one float tile per K slice plus staging, per AIV.
        self.assertIn("kCnt + STAGING_TILES", admission)
        self.assertIn("compileInfo_.ubSize", admission)
        # Only the 1 AIC : 2 AIV platform and 16-bit outputs use this protocol.
        self.assertIn("compileInfo_.npuArch != NpuArch::DAV_3510", admission)
        self.assertIn("args_.cType != ge::DT_FLOAT16 && args_.cType != ge::DT_BF16", admission)

    def test_inherited_key_and_admission_contract(self):
        workspace = ROOT.parents[1]
        parent = (workspace / "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_basic_streamk_tiling.cpp").read_text(
            encoding="utf-8"
        )
        capable = parent.split("MatMulV3BasicStreamKTiling::IsCapable()", 1)[1].split(
            "MatMulV3BasicStreamKTiling::DoOpTiling()", 1
        )[0]
        self.assertIn("compileInfo_.aivNum != compileInfo_.aicNum * aivToAicRatio", capable)
        self.assertIn("context_->GetDeterministicLevel() > 1", capable)
        self.assertIn("!basicApi_ && !isFusedMatMul", parent)
        key = parent.split("MatMulV3BasicStreamKTiling::GetTilingKey() const", 1)[1]
        self.assertIn(".SetModel(model_)", key)
        self.assertIn("basicApi_ ? MatMulV3ApiLevel::BASIC_LEVEL : MatMulV3ApiLevel::TENSOR_LEVEL", key)

        aswt = (workspace / "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_basic_aswt_tiling.cpp").read_text(
            encoding="utf-8"
        )
        self.assertIn('strcmp(context_->GetNodeType(), "MatMulV3") == 0', aswt)
        self.assertIn("isTensorApi = isMatmul &&", aswt)
        self.assertIn("IsSplitSingleCoreK(compileInfo_, args_, isTensorApi)", aswt)

    def test_workspace_is_specific_to_non_fp32_batch_mix(self):
        source = (HOST / "fused_mat_mul_basic_streamk_tiling.cpp").read_text(encoding="utf-8")
        batch = source.split("FusedMatMulBatchStreamKTiling::GetWorkspaceSize() const", 1)[1]
        # The slot budget is tied to the admission decision, not re-derived from the op type:
        # a rejected Add/Mul must never publish the Mix key with the parent's smaller workspace.
        self.assertIn("if (!useMixStreamK_)", batch)
        self.assertIn("BatchMatMulV3BasicStreamKTiling::GetWorkspaceSize()", batch)
        self.assertIn("compileInfo_.aicNum * BASIC_BLOCK_SIZE_256 * BASIC_BLOCK_SIZE_256 * DATA_SIZE_FP32", batch)
        self.assertIn("RPC_WORKSIZE * MB_SIZE", batch)

    def test_batch_mix_admission_bounds_slots_and_reducer(self):
        source = (HOST / "fused_mat_mul_basic_streamk_tiling.cpp").read_text(encoding="utf-8")
        admission = source.split("FusedMatMulBatchStreamKTiling::CanUseMixStreamK() const", 1)[1]
        admission = admission.split("\nbool ", 1)[0]
        # A partial slot is a fixed 256x256 tile; only that exact tile keeps the producer
        # stride and the reducer row stride identical.
        self.assertIn("baseM > SLOT_TILE || baseN > SLOT_TILE", admission)
        # Zero remainder means no SK tile at all, i.e. a full DP wave.
        self.assertIn("tailTiles == 0", admission)
        # Slot count is SK tasks x K slices and must stay within the AIC-sized reservation.
        self.assertIn("skTasks > coreNum", admission)
        # The reducer keeps one float tile per K slice plus staging, per AIV.
        self.assertIn("kCnt + STAGING_TILES", admission)
        self.assertIn("compileInfo_.ubSize", admission)

    def test_single_sk_slot_mapping_under_host_bounds(self):
        for cores in (28, 32):
            for mn in range(1, 3 * cores):
                tail = mn % cores
                for parts in range(2, cores + 1):
                    if not tail or tail > cores // parts:
                        continue
                    dp = mn - tail
                    tasks = tail * parts
                    self.assertLessEqual(tasks, cores)
                    for i in range(tasks):
                        work = dp + i
                        slot = (work % cores // parts) * parts + i % parts
                        self.assertEqual(slot, i)

    def test_single_mix_ub_bound_covers_reducer_buffers(self):
        for parts in range(2, 33):
            rows = (128 + parts - 1) // parts
            tile = rows * 256
            bound = tile * (parts * 4 + 6)
            # The normal-precision result is placed one float tile after x3.
            self.assertGreaterEqual(bound, parts * tile * 4 + tile * 4 + tile * 2)
            self.assertGreaterEqual(bound, parts * tile * 4 + tile * 2)

    def test_batch_sk_slot_mapping_under_host_bounds(self):
        workspace = ROOT.parents[1]
        scheduler = (workspace / "matmul/mat_mul_v3/op_kernel/arch35/block_scheduler_streamk.h").read_text(
            encoding="utf-8"
        )
        kernel = (workspace / "matmul/common/cmct/kernel/kernel_matmul_mix_streamk.h").read_text(encoding="utf-8")
        self.assertIn("tailMNTileNum * skKTileNum_ * batch_", scheduler)
        self.assertIn("(workIdx % usedCoreNum_) / skKTileNum", kernel)
        # The host uses floor(floor(cores / batch) / mn) K slices. Rounding
        # singleCoreK up can reduce that count, but cannot increase it.
        for cores in (28, 32):
            for batch in range(1, cores + 1):
                for mn in range(1, cores + 1):
                    if batch * mn > cores // 2:
                        continue
                    k_parts = (cores // batch) // mn
                    for k in (4096, 4160, 8192):
                        single_k = (k + k_parts - 1) // k_parts
                        actual_parts = (k + single_k - 1) // single_k
                        tasks = batch * mn * actual_parts
                        with self.subTest(cores=cores, batch=batch, mn=mn, k=k):
                            self.assertLessEqual(tasks, cores)
                            for work in range(tasks):
                                per_batch = mn * actual_parts
                                batch_index, batch_task = divmod(work, per_batch)
                                k_index = (batch_task % cores) % actual_parts
                                slot = (work % cores // actual_parts) * actual_parts + k_index
                                self.assertEqual(slot, work)
                                self.assertEqual(batch_index, work // per_batch)

    def test_gelu_gate_uses_selected_geometry(self):
        source = (HOST / "fused_mat_mul_basic_streamk_tiling.cpp").read_text(encoding="utf-8")
        capable = source.split("FusedMatMulStreamKTiling::IsCapable()", 1)[1].split(
            "FusedMatMulStreamKTiling::DoOpTiling()", 1
        )[0]
        # The pure-SK gate covers Add/Mul and GELU together and uses the fixed 256 tile, the
        # geometry the parent's admission is derived from.
        self.assertIn('opType == "add" || opType == "mul" || IsGeluOpType(opType)', capable)
        self.assertIn("BASIC_BLOCK_SIZE_256", capable)
        self.assertIn("compileInfo_.aicNum / NUM_TWO", capable)
        self.assertIn("MatMulV3BasicStreamKTiling::IsCapable()", capable)

    def test_renamed_local_host_includes_exist(self):
        for source in HOST.glob("fused_mat_mul*.cpp"):
            for line in source.read_text(encoding="utf-8").splitlines():
                if line.startswith('#include "fused_mat_mul'):
                    name = line.split('"')[1]
                    with self.subTest(source=source.name, include=name):
                        self.assertTrue((HOST / name).is_file())

    def test_aswt_does_not_guess_streamk_admission(self):
        for name in (
            "fused_mat_mul_batch_asw_basic_tiling.cpp",
            "fused_mat_mul_batch_asw_al1_full_load_basic_tiling.cpp",
            "fused_mat_mul_batch_asw_bl1_full_load_basic_tiling.cpp",
        ):
            with self.subTest(name=name):
                self.assertNotIn("ShouldYieldToStreamKMix(", (HOST / name).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
