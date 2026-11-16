#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import os
import re
import runpy
import shutil
import subprocess
import tempfile
import unittest
from itertools import product
from pathlib import Path
from types import ModuleType
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
HOST = ROOT / "op_host" / "op_tiling" / "arch35"
KERNEL = ROOT / "op_kernel" / "fused_mat_mul.cpp"


class StreamKDispatchContractTest(unittest.TestCase):
    @staticmethod
    def active_kernel():
        return KERNEL.read_text(encoding="utf-8")

    def test_kernel_has_no_merge_markers(self):
        source = KERNEL.read_text(encoding="utf-8")
        for marker in ("<<<<<<< ", "=======", ">>>>>>> "):
            with self.subTest(marker=marker):
                self.assertFalse(
                    any(line.startswith(marker) for line in source.splitlines())
                )
        self.assertFalse(
            "#if 0 // Superseded by the dispatchers above" in source,
            "obsolete entry remains",
        )

    def test_basic_batch_mix_and_other_paths(self):
        source = self.active_kernel()
        streamk = source.split("void FusedMatMulStreamK(", 1)[1].split(
            "void FusedMatMulKEqZero(", 1
        )[0]
        batch, single = streamk.split(
            "    } else {\n        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData",
            1,
        )
        # Batch Add/Mul fuses through the shared-UB Mix kernel; FP32 keeps the inherited path.
        self.assertIn("MatMulMixStreamKActKernel<", batch)
        self.assertIn(
            "if constexpr (AscendC::IsSameType<DTYPE_Y, float>::value)", batch
        )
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
        source = (HOST / "fused_mat_mul_basic_streamk_tiling.cpp").read_text(
            encoding="utf-8"
        )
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
        source = (HOST / "fused_mat_mul_basic_streamk_tiling.cpp").read_text(
            encoding="utf-8"
        )
        batch = source.split(
            "FusedMatMulBatchStreamKTiling::GetWorkspaceSize() const", 1
        )[1]
        # ReLU/FP32 retain parent workspace; rejected B16 Add/Mul fail the strategy
        # before PostTiling can publish an allocation.
        self.assertIn("if (!useMixStreamK_)", batch)
        self.assertIn("BatchMatMulV3BasicStreamKTiling::GetWorkspaceSize()", batch)
        self.assertIn(
            "compileInfo_.aicNum * BASIC_BLOCK_SIZE_256 * BASIC_BLOCK_SIZE_256 * DATA_SIZE_FP32",
            batch,
        )
        self.assertIn("RPC_WORKSIZE * MB_SIZE", batch)

    def test_batch_mix_admission_bounds_slots_and_reducer(self):
        source = (HOST / "fused_mat_mul_basic_streamk_tiling.cpp").read_text(
            encoding="utf-8"
        )
        admission = source.split(
            "FusedMatMulBatchStreamKTiling::CanUseMixStreamK() const", 1
        )[1]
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
        self.assertIn(
            "args_.cType != ge::DT_FLOAT16 && args_.cType != ge::DT_BF16", admission
        )

    def test_inherited_key_and_admission_contract(self):
        workspace = ROOT.parents[1]
        parent = (
            workspace
            / "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_basic_streamk_tiling.cpp"
        ).read_text(encoding="utf-8")
        capable = parent.split("MatMulV3BasicStreamKTiling::IsCapable()", 1)[1].split(
            "MatMulV3BasicStreamKTiling::DoOpTiling()", 1
        )[0]
        self.assertIn(
            "compileInfo_.aivNum != compileInfo_.aicNum * aivToAicRatio", capable
        )
        self.assertIn("context_->GetDeterministicLevel() > 1", capable)
        self.assertIn("!basicApi_ && !isFusedMatMul", parent)
        key = parent.split("MatMulV3BasicStreamKTiling::GetTilingKey() const", 1)[1]
        self.assertIn(".SetModel(model_)", key)
        self.assertIn(
            "basicApi_ ? MatMulV3ApiLevel::BASIC_LEVEL : MatMulV3ApiLevel::TENSOR_LEVEL",
            key,
        )

        aswt = (
            workspace
            / "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_basic_aswt_tiling.cpp"
        ).read_text(encoding="utf-8")
        self.assertIn('strcmp(context_->GetNodeType(), "MatMulV3") == 0', aswt)
        self.assertIn("isTensorApi = isMatmul &&", aswt)
        self.assertIn("IsSplitSingleCoreK(compileInfo_, args_, isTensorApi)", aswt)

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
        scheduler = (
            workspace / "matmul/mat_mul_v3/op_kernel/arch35/block_scheduler_streamk.h"
        ).read_text(encoding="utf-8")
        kernel = (
            workspace / "matmul/common/cmct/kernel/kernel_matmul_mix_streamk.h"
        ).read_text(encoding="utf-8")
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
                                slot = (
                                    work % cores // actual_parts
                                ) * actual_parts + k_index
                                self.assertEqual(slot, work)
                                self.assertEqual(batch_index, work // per_batch)

    def test_gelu_gate_uses_selected_geometry(self):
        source = (HOST / "fused_mat_mul_basic_streamk_tiling.cpp").read_text(
            encoding="utf-8"
        )
        capable = source.split("FusedMatMulStreamKTiling::IsCapable()", 1)[1].split(
            "FusedMatMulStreamKTiling::DoOpTiling()", 1
        )[0]
        # The pure-SK gate covers Add/Mul and GELU together and uses the fixed 256 tile, the
        # geometry the parent's admission is derived from.
        self.assertIn(
            'opType == "add" || opType == "mul" || IsGeluOpType(opType)', capable
        )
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
        strategy = (HOST / "fused_mat_mul_builtin_tiling_strategy.h").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("ShouldYieldToStreamKMix", strategy)
        self.assertNotIn("STREAM_K_MIN_K_THRESHOLD", strategy)
        for name in (
            "fused_mat_mul_asw_basic_tiling.cpp",
            "fused_mat_mul_batch_asw_basic_tiling.cpp",
            "fused_mat_mul_batch_asw_al1_full_load_basic_tiling.cpp",
            "fused_mat_mul_batch_asw_bl1_full_load_basic_tiling.cpp",
        ):
            with self.subTest(name=name):
                self.assertNotIn(
                    "ShouldYieldToStreamKMix(",
                    (HOST / name).read_text(encoding="utf-8"),
                )

    def test_generalized_verifier_requires_positive_loops(self):
        script = ROOT / "tests/test_fmm_mix_streamk_verify.py"
        modules = {name: ModuleType(name) for name in ("torch", "torch_npu")}
        with (
            mock.patch.dict("sys.modules", modules),
            mock.patch.dict(
                os.environ, FMM_GENERALIZED_CASES="", FMM_DEVICE_INIT_RETRIES="3"
            ),
        ):
            for value in (None, "0", "-1", "-5", "1", "3"):
                with self.subTest(loops=value):
                    if value is None:
                        os.environ.pop("FMM_GENERALIZED_LOOPS", None)
                    else:
                        os.environ["FMM_GENERALIZED_LOOPS"] = value
                    if value is not None and int(value) < 1:
                        with self.assertRaisesRegex(
                            ValueError, "^FMM_GENERALIZED_LOOPS must be positive$"
                        ):
                            runpy.run_path(str(script))
                    else:
                        self.assertEqual(
                            runpy.run_path(str(script))["LOOP_COUNT"],
                            1 if value is None else int(value),
                        )

    def test_generalized_verifier_passes_batch_inputs_to_fused_ops(self):
        script = ROOT / "tests/test_fmm_mix_streamk_verify.py"
        torch = ModuleType("torch")
        torch_npu = ModuleType("torch_npu")
        torch.npu = mock.Mock()
        torch_npu.npu_fused_matmul = mock.Mock()

        class FakeTensor:
            def __init__(self, shape):
                self.shape = shape

            def unsqueeze(self, dim):
                assert dim == 0
                return FakeTensor((1, *self.shape))

            def repeat(self, batch, rows, columns):
                assert (rows, columns) == (1, 1)
                return FakeTensor((batch, *self.shape[1:]))

            def npu(self):
                return self

            def float(self):
                return self

            def __add__(self, other):
                return self

            def __mul__(self, other):
                return self

            def to(self, dtype):
                return self

        torch.matmul = lambda x1, x2: FakeTensor((*x1.shape[:-1], x2.shape[-1]))
        torch.bfloat16 = object()
        modules = {"torch": torch, "torch_npu": torch_npu}
        with (
            mock.patch.dict("sys.modules", modules),
            mock.patch.dict(
                os.environ,
                FMM_GENERALIZED_CASES="",
                FMM_GENERALIZED_LOOPS="1",
                FMM_DEVICE_INIT_RETRIES="3",
            ),
        ):
            namespace = runpy.run_path(str(script))
            run_case = namespace["run_case"]
            run_case.__globals__["make_input"] = (
                lambda shape, profile, seed: FakeTensor(shape)
            )
            run_case.__globals__["verify"] = lambda actual, golden: (True, 0, 1, 0.0)
            for case_id, name, op in (
                (1, "sk_01", "add"),
                (2, "sk_01", "mul"),
                (3, "sk_02", "add"),
            ):
                with self.subTest(name=name, op=op):
                    self.assertTrue(run_case(case_id, name, 2, 3, 4, op))
                    args, kwargs = torch_npu.npu_fused_matmul.call_args
                    batch = (2,) if name == "sk_01" else ()
                    self.assertEqual(args[0].shape, (*batch, 2, 4))
                    self.assertEqual(args[1].shape, (*batch, 4, 3))
                    self.assertEqual(kwargs["x3"].shape, (*batch, 2, 3))
                    self.assertEqual(kwargs["fused_op_type"], op)


class TilingSelectionContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = os.environ.get("STREAMK_CXX") or next(
            (
                path
                for name in ("c++", "g++", "clang++", "cpp")
                if (path := shutil.which(name))
            ),
            None,
        )
        if not compiler:
            raise unittest.SkipTest("requires a C++ preprocessor; set STREAMK_CXX")
        cls.command = [compiler]
        if Path(compiler).stem.lower() == "zig":
            cls.command.append("c++")

    def selections(self, dtype="DT_FLOAT", output_dtype=None, arch=3510, device=True):
        source = (ROOT / "op_kernel/arch35/fused_mat_mul_tilingkey.h").read_text(
            encoding="utf-8"
        )
        # Keep the real guards/macros, but omit SDK includes and leave ASCENDC_TPL_*
        # declarations unexpanded. This checks selection coverage, not SDK codegen,
        # host shape admission, template instantiation or device execution.
        source = re.sub(r"^[ \t]*#(?:include|pragma)\b[^\n]*", "", source, flags=re.M)
        defines = {"DT_FLOAT": 0, "DT_FLOAT16": 1, "DT_BF16": 27}
        if device:
            defines["__CCE_AICORE__"] = 1
            if arch is not None:
                defines["__NPU_ARCH__"] = arch
            if dtype is not None:
                defines["ORIG_DTYPE_X1"] = dtype
                defines["ORIG_DTYPE_Y"] = output_dtype or dtype
        prefix = "".join(f"#define {name} {value}\n" for name, value in defines.items())
        result = subprocess.run(
            self.command + ["-E", "-P", "-x", "c++", "-"],
            input=prefix + source,
            text=True,
            capture_output=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        keys = {}
        for entry in result.stdout.split("ASCENDC_TPL_ARGS_SEL(")[1:]:
            fields = dict(
                re.findall(
                    r"ASCENDC_TPL_UINT_SEL\((\w+),\s*ASCENDC_TPL_UI_LIST,\s*([^)]*)\)",
                    entry,
                )
            )
            self.assertEqual(len(fields), 8, entry)
            kernel = re.search(r"ASCENDC_TPL_KERNEL_TYPE_SEL\((\w+)\)", entry).group(1)
            tiling = re.search(r"ASCENDC_TPL_TILING_STRUCT_SEL\((\w+)\)", entry)
            for key in product(
                *(
                    tuple(item.strip() for item in fields[name].split(","))
                    for name in (
                        "API_LEVEL",
                        "TRANS_MODEL",
                        "BATCH_ITER_MODEL",
                        "MODEL",
                        "FULL_LOAD",
                        "L0C2OUT_MODEL",
                        "OPTYPE",
                        "INNER_PRECISE",
                    )
                )
            ):
                if key[6] in (
                    "F_OPTYPE_ADD",
                    "F_OPTYPE_MUL",
                    "F_OPTYPE_SCALE_ADD",
                    "F_OPTYPE_16CAST32",
                ):
                    self.assertNotIn(key, keys, f"duplicate selection: {key}")
                keys[key] = (kernel, tiling.group(1) if tiling else None)
        return keys

    def test_mm_tensor_add_mul_otf_and_real_1v2(self):
        for dtype in (None, "DT_FLOAT16", "DT_BF16", "DT_FLOAT"):
            with self.subTest(dtype=dtype or "host union"):
                keys = self.selections(dtype, device=dtype is not None)
                precise = ("F_INNER_PRECISE_HIGH_PERFORMANCE",)
                if dtype != "DT_FLOAT":
                    precise += ("F_INNER_PRECISE_HIGH_PRECISION",)
                outputs = ("MAT_MUL_ON_THE_FLY", "MAT_MUL_1V2_ND_ALIG_FIXPIPE")
                loads = {
                    "MAT_MUL_NO_FULL_LOAD": outputs,
                    "MAT_MUL_A_FULL_LOAD": outputs[:1],
                    "MAT_MUL_B_FULL_LOAD": outputs
                    if dtype in (None, "DT_FLOAT")
                    else outputs[:1],
                }
                expected = {}
                for load, modes in loads.items():
                    for trans, mode, op, inner in product(
                        ("F_NO_TRANS", "F_A_TRANS", "F_B_TRANS", "F_AB_TRANS"),
                        modes,
                        ("F_OPTYPE_ADD", "F_OPTYPE_MUL"),
                        precise,
                    ):
                        expected[
                            (
                                "MAT_MUL_TENSOR_LEVEL",
                                trans,
                                "MAT_MUL_FOR_BATCH",
                                "MAT_MUL_BASIC",
                                load,
                                mode,
                                op,
                                inner,
                            )
                        ] = ("ASCENDC_TPL_MIX_AIC_1_2", "MatMulV3BasicTilingData")
                actual = {
                    key: value
                    for key, value in keys.items()
                    if key[0] == "MAT_MUL_TENSOR_LEVEL"
                    and key[2] == "MAT_MUL_FOR_BATCH"
                    and key[3] == "MAT_MUL_BASIC"
                    and key[6] in ("F_OPTYPE_ADD", "F_OPTYPE_MUL")
                }
                self.assertEqual(actual, expected)
                if dtype == "DT_FLOAT":
                    # FP32 must not enable A16 to obtain scale_add or OTF coverage.
                    self.assertEqual({key[7] for key in keys}, set(precise))
                    self.assertFalse(
                        {key[6] for key in keys}
                        & {
                            "F_OPTYPE_GELU_ERF",
                            "F_OPTYPE_GELU_TANH",
                            "F_OPTYPE_SIGMOID",
                        }
                    )

    def test_basic_elemwise_split_tracks_accumulator_not_full_load(self):
        source = (ROOT / "op_kernel/arch35/fused_mat_mul_elemwise.h").read_text(
            encoding="utf-8"
        )
        selector = re.search(
            r"template <typename CType, int8_t InnerPrecise>\s*"
            r"struct FmmAccTypeSelector \{.*?\n\};",
            source,
            re.S,
        ).group()
        basic = source.split("void FusedMatMulAddMulKernel(", 1)[1].split(
            "void FusedMatMulAddMulStreamKKernel(", 1
        )[0]
        accumulator = re.search(r"using AccType = [^;]+;", basic).group()
        split = re.search(r"const uint8_t splitM = [^;]+;", basic).group()
        self.assertIn(
            "/*FusionSameDomain=*/InnerPrecise == F_INNER_PRECISE_HIGH_PERFORMANCE",
            basic,
        )
        # Compile the actual selector and split expression without CANN. This guards
        # dispatch only; the Fixpipe instruction still requires device regression.
        code = (
            """
#include <cstdint>
#include <type_traits>
namespace AscendC {
namespace Std { using std::conditional_t; }
template <typename A, typename B> using IsSameType = std::is_same<A, B>;
}
struct Half {};
struct BFloat16 {};
constexpr int MAT_MUL_NO_FULL_LOAD = 0;
constexpr int MAT_MUL_A_FULL_LOAD = 1;
constexpr int MAT_MUL_B_FULL_LOAD = 2;
"""
            + selector
        )
        code += "\ntemplate <typename CType, int8_t InnerPrecise, int FullLoadMode>\n"
        code += (
            "constexpr uint8_t SplitM() {\n"
            + accumulator
            + split
            + "return splitM;\n}\n"
        )
        for dtype, inner, load in product(
            ("Half", "BFloat16", "float"), (0, 1), range(3)
        ):
            expected = int(dtype == "float" or inner == 0)
            code += (
                f"static_assert(SplitM<{dtype}, {inner}, {load}>() == {expected});\n"
            )
        with tempfile.TemporaryDirectory(prefix="fmm-elemwise-contract-") as tmp:
            result = subprocess.run(
                self.command
                + [
                    "-std=c++17",
                    "-c",
                    "-o",
                    str(Path(tmp) / "split.o"),
                    "-x",
                    "c++",
                    "-",
                ],
                input=code,
                text=True,
                capture_output=True,
                timeout=30,
            )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_scale_add_keeps_same_dtype_and_platform_guards(self):
        dtypes = ("DT_FLOAT16", "DT_BF16", "DT_FLOAT")
        cases = [(a, b, 3510, True, a == b) for a, b in product(dtypes, repeat=2)]
        cases += [
            ("DT_FLOAT", "DT_FLOAT", arch, True, False)
            for arch in (None, 0, 9201, 9202)
        ]
        cases += [(None, None, 3510, True, False), (None, None, None, False, True)]
        expected = {
            (
                "MAT_MUL_TENSOR_LEVEL",
                "F_NO_TRANS",
                "MAT_MUL_FOR_FUSED_BATCH",
                "MAT_MUL_BASIC",
                "MAT_MUL_NO_FULL_LOAD",
                "MAT_MUL_1V2_ND_ALIG_FIXPIPE",
                "F_OPTYPE_SCALE_ADD",
                "F_INNER_PRECISE_HIGH_PERFORMANCE",
            ): ("ASCENDC_TPL_MIX_AIC_1_2", "FusedMatMulTilingData")
        }
        for dtype, output, arch, device, supported in cases:
            with self.subTest(dtype=dtype, output=output, arch=arch, device=device):
                keys = self.selections(dtype, output, arch, device)
                actual = {
                    key: value
                    for key, value in keys.items()
                    if key[6] == "F_OPTYPE_SCALE_ADD"
                }
                self.assertEqual(actual, expected if supported else {})

    def test_existing_cast32_and_batch_mix_keys(self):
        for dtype in ("DT_FLOAT16", "DT_BF16"):
            with self.subTest(dtype=dtype):
                cast = self.selections(dtype, "DT_FLOAT")
                batch = self.selections(dtype)
                for trans, mode in product(
                    ("F_NO_TRANS", "F_A_TRANS", "F_B_TRANS", "F_AB_TRANS"),
                    ("MAT_MUL_ON_THE_FLY", "MAT_MUL_1V2_ND_ALIG_FIXPIPE"),
                ):
                    for load in ("MAT_MUL_NO_FULL_LOAD", "MAT_MUL_B_FULL_LOAD"):
                        key = (
                            "MAT_MUL_BASIC_LEVEL",
                            trans,
                            "MAT_MUL_FOR_BATCH",
                            "MAT_MUL_BASIC",
                            load,
                            mode,
                            "F_OPTYPE_16CAST32",
                            "F_INNER_PRECISE_HIGH_PERFORMANCE",
                        )
                        self.assertEqual(
                            cast[key],
                            (
                                "ASCENDC_TPL_AIC_ONLY"
                                if mode == "MAT_MUL_ON_THE_FLY"
                                else "ASCENDC_TPL_MIX_AIC_1_2",
                                "MatMulV3BasicTilingData",
                            ),
                        )
                    for op, inner in product(
                        ("F_OPTYPE_ADD", "F_OPTYPE_MUL"),
                        (
                            "F_INNER_PRECISE_HIGH_PRECISION",
                            "F_INNER_PRECISE_HIGH_PERFORMANCE",
                        ),
                    ):
                        key = (
                            "MAT_MUL_BASIC_LEVEL",
                            trans,
                            "MAT_MUL_FOR_FUSED_BATCH",
                            "MAT_MUL_STREAM_K",
                            "MAT_MUL_NO_FULL_LOAD",
                            mode,
                            op,
                            inner,
                        )
                        self.assertEqual(
                            batch[key],
                            (
                                "ASCENDC_TPL_MIX_AIC_1_2",
                                "BatchMatMulV3BasicTilingData",
                            ),
                        )


if __name__ == "__main__":
    unittest.main()
