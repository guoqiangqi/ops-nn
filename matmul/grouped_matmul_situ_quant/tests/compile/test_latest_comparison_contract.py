#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Host-only test wiring/data checks. This does not execute any NPU kernel."""
import ast
import argparse
from contextlib import redirect_stdout
import io
import os
import statistics
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace

TEST_DIR = Path(__file__).resolve().parents[1]
PRECISION = TEST_DIR / "st" / "test_grouped_matmul_situ_quant_precision.py"
PERF = TEST_DIR / "perf" / "benchmark_cann92_single_vs_fused.py"


def load_subset(path, names, namespace):
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            selected.append(node)
        elif isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id in names for target in node.targets):
            selected.append(node)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


class LatestComparisonContract(unittest.TestCase):
    def run_diagnostic_main(self, statuses):
        calls = []
        def run(command, **kwargs):
            calls.append(command)
            return SimpleNamespace(returncode=statuses[len(calls) - 1])
        names = {"BETA", "LINEAR_BETA", "BUSINESS_E", "BUSINESS_K", "BUSINESS_N",
                 "_balanced_groups", "_case", "REGRESSION_CASES", "BUSINESS_CASES", "select_cases", "main"}
        ns = load_subset(PRECISION, names, {
            "argparse": argparse, "os": SimpleNamespace(environ={}), "Path": Path,
            "__file__": str(PRECISION), "DEVICE_FAILURE_EXIT": 2,
            "sys": SimpleNamespace(argv=["test", "--diagnose-pipeline"], executable="python3"),
            "subprocess": SimpleNamespace(run=run)})
        with redirect_stdout(io.StringIO()), patch("sys.argv", ["test", "--diagnose-pipeline"]):
            code = ns["main"]()
        return code, calls

    def test_diagnostic_order_and_default_reproducer(self):
        code, calls = self.run_diagnostic_main([0, 0, 0, 0])
        self.assertEqual(code, 0)
        self.assertEqual([c[-1] for c in calls], ["1", "2", "3", "0"])
        self.assertTrue(all("mx_odd_final_expert" in c for c in calls))

    def test_diagnostic_stops_on_first_failing_stage(self):
        code, calls = self.run_diagnostic_main([0, 2])
        self.assertEqual(code, 2)
        self.assertEqual(len(calls), 2)

    def test_diagnostics_attest_device_branch_and_are_not_timed(self):
        source = PRECISION.read_text(encoding="utf-8")
        self.assertIn("expected = [0x47, 0x4d, 0x53, 0x51, 5, diagnostic_stage]", source)
        self.assertIn("NO accuracy/performance conclusion", source)
        self.assertIn("diagnostic outputs cannot be benchmarked", PERF.read_text(encoding="utf-8"))
        root = Path(os.environ.get("OPS_TENSOR_ROOT", TEST_DIR.parents[2].parent / "ops-tensor"))
        epi = (root / "include/blaze/epilogue/block/block_epilogue_situ_mx_quant.h").read_text(encoding="utf-8")
        self.assertLess(epi.index("WaitSituComputeComplete()"), epi.index("mx.GroupMaxExp("))

    def test_all_business_and_regression_shapes_remain_selected(self):
        names = {"BETA", "LINEAR_BETA", "BUSINESS_E", "BUSINESS_K", "BUSINESS_N",
                 "_balanced_groups", "_case", "REGRESSION_CASES", "BUSINESS_CASES", "select_cases"}
        ns = load_subset(PRECISION, names, {})
        cases = ns["select_cases"]("all")
        self.assertEqual(len(cases), 21)
        self.assertEqual(len({case[0] for case in cases}), len(cases))
        business = ns["select_cases"]("all-business")
        self.assertEqual([c[2] for c in business], [1539, 1, 128, 512, 1024, 21504, 25600, 516096, 512000])
        self.assertEqual(business[0][1:5], (28, 1539, 3584, 6144))
        for case in cases:
            self.assertEqual(sum(case[5]), case[2])
            self.assertEqual(len(case[5]), case[1])

    def test_both_scripts_build_current_adapters(self):
        for path, functions in ((PRECISION, ("load_op", "load_single_ops")),
                                (PERF, ("_load_fused_call", "_load_situ_call"))):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for name in functions:
                node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
                text = ast.unparse(node)
                self.assertNotIn("from cann_ops_nn", text, (path, name))
                self.assertIn("_jit_load", text, (path, name))
        perf_text = PERF.read_text(encoding="utf-8")
        self.assertNotIn("torch_npu.npu_format_cast(", perf_text)
        self.assertNotIn("workspace_pre_ops_tensor_accuracy_verified", perf_text)

    def test_precision_uses_one_input_set_and_actual_single_ops(self):
        tree = ast.parse(PRECISION.read_text(encoding="utf-8"))
        run = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_mx_case")
        calls = [n for n in ast.walk(run) if isinstance(n, ast.Call)]
        gmm = next(n for n in calls if isinstance(n.func, ast.Name) and n.func.id == "gmm_call")
        fused = next(n for n in calls if isinstance(n.func, ast.Call) and
                     isinstance(n.func.func, ast.Name) and n.func.func.id == "load_op")
        for call in (gmm, fused):
            self.assertIsInstance(call.args[0], ast.Starred)
            self.assertEqual(call.args[0].value.id, "inputs")
        self.assertTrue(any(isinstance(n.func, ast.Name) and n.func.id == "situ_call" for n in calls))
        self.assertFalse(any(isinstance(n.func, ast.Name) and n.func.id == "situ_mx_reference" for n in calls))

    def test_small_tile_barrier_is_scoped_to_new_paired_path(self):
        tensor_root = Path(os.environ.get("OPS_TENSOR_ROOT", TEST_DIR.parents[2].parent / "ops-tensor"))
        source = (tensor_root / "include/blaze/gemm/block/block_mmad_wqgmm_mx_mix.h").read_text(encoding="utf-8")
        self.assertIn("ProcessTileL1<Mode == OUTPUT_MODE_KEEP_L0C>", source)
        self.assertEqual(source.count("template <bool PairedFusion, typename TensorL0C_>"), 2)
        start = source.index("if constexpr (PairedFusion)")
        end = source.index("SetFlag<HardEvent::M_MTE1>", start)
        guard = source[start:end]
        self.assertIn("!(isLastGmK && isLastL1K)", guard)
        self.assertIn("(param.mL1Size / BLOCK_CUBE) * (param.nL1Size / BLOCK_CUBE) < 10", guard)
        self.assertIn("AscendC::PipeBarrier<PIPE_M>()", guard)

    def test_paired_fixpipe_is_explicit_and_gm_load_uses_valid_m(self):
        root = Path(os.environ.get("OPS_TENSOR_ROOT", TEST_DIR.parents[2].parent / "ops-tensor"))
        source = (root / "include/blaze/gemm/block/block_mmad_wqgmm_mx_mix.h").read_text(encoding="utf-8")
        self.assertIn("SetFlag<HardEvent::M_FIX>(PAIRED_M_FIX_EVENT)", source)
        self.assertIn("WaitFlag<HardEvent::M_FIX>(PAIRED_M_FIX_EVENT)", source)
        self.assertIn("params.unit_flag = asc::te::unit_flag_mode::disable", source)
        stored_copy = source[source.index("::CopyStoredL0cToUb("):source.index("::Run(const TensorA_&")]
        self.assertIn("Blaze::Gemm::Tile::CopySituL0cToUb(tensorC, tensorL0C, m, n)", stored_copy)
        self.assertNotIn("COPY_L0C_TO_UB_ATOM.with", stored_copy)
        run = source[source.index("::Run(const TensorA_&"):]
        self.assertIn("if constexpr (Mode == OUTPUT_MODE_KEEP_L0C)", run)
        self.assertIn("attr_info::row, 1>(tensorA.layout())", run)

    def test_single_target_bf16_store_uses_real_m_without_dual_dst(self):
        root = Path(os.environ.get("OPS_TENSOR_ROOT", TEST_DIR.parents[2].parent / "ops-tensor"))
        helper = (root / "include/blaze/gemm/tile/arch35/situ_l0c_to_ub.h").read_text(encoding="utf-8")
        self.assertIn("make_copy(asc::te::copy_l0c_to_ub{})", helper)
        self.assertNotIn("CopyL0C2UBTraitSplitM{}", helper)
        self.assertIn("unit_flag_mode::disable, 0", helper)
        self.assertIn("unit_flag_mode::disable, 1", helper)
        self.assertIn("FP4_RESTORE_SCALE_BITS = 0x42800000ULL", helper)
        self.assertEqual(helper.count("src0, FP4_RESTORE_SCALE_BITS"), 1)
        self.assertEqual(helper.count("src1, FP4_RESTORE_SCALE_BITS"), 1)
        epi = (root / "include/blaze/epilogue/block/block_epilogue_situ_mx_quant.h").read_text(encoding="utf-8")
        descriptor = epi[epi.index("GetInputTensor("):epi.index("void Init(")]
        self.assertNotIn("CeilAlign", descriptor)

    def test_prologue_drain_precedes_epilogue_and_restores_credit_window(self):
        root = Path(os.environ.get("OPS_TENSOR_ROOT", TEST_DIR.parents[2].parent / "ops-tensor"))
        kernel = (root / "include/blaze/gemm/kernel/kernel_wqgmm_situ_mx.h").read_text(encoding="utf-8")
        self.assertLess(kernel.index("prologue.DrainForEpilogue()"), kernel.index("SituMxSync::WaitEpilogueReady()"))
        source = (root / "include/blaze/gemm/kernel/kernel_wqgmm_mix_weight_prologue.h").read_text(encoding="utf-8")
        drain = source[source.index("::DrainForEpilogue()"):source.index("::~GroupedWeightPrologueMx()")]
        self.assertIn("WaitAicToAiv()", drain)
        self.assertIn("WaitFlag<HardEvent::MTE3_S>", drain)
        self.assertIn("cvLoopIdx_ = 0", drain)

    def test_both_aivs_release_ub_before_either_fixpipe_store(self):
        root = Path(os.environ.get("OPS_TENSOR_ROOT", TEST_DIR.parents[2].parent / "ops-tensor"))
        kernel = (root / "include/blaze/gemm/kernel/kernel_wqgmm_situ_mx.h").read_text(encoding="utf-8")
        drain = kernel.index("prologue.DrainForEpilogue()")
        release = kernel.index("SituMxSync::NotifyPrologueUbReleased()")
        ready = kernel.index("SituMxSync::WaitEpilogueReady()")
        self.assertLess(drain, release)
        self.assertLess(release, ready)
        source = (root / "include/blaze/gemm/block/block_mmad_wqgmm_mx_mix.h").read_text(encoding="utf-8")
        pair = source[source.index("::RunPairToUb("):source.index("::CopyStoredL0cToUb(")]
        wait = pair.index("SituMxSync::WaitPrologueUbReleased()")
        self.assertGreater(wait, pair.index("PAIRED_L0C_HALF_OFFSET);"))
        self.assertLess(wait, pair.index("CopyStoredL0cToUb(tensorCLeft"))
        self.assertLess(wait, pair.index("CopyStoredL0cToUb(tensorCRight"))

    def test_validation_wrapper_requires_an_executed_example(self):
        source = (TEST_DIR / "st/verify_installed_arch35.sh").read_text(encoding="utf-8")
        self.assertIn("--run_example grouped_matmul_situ_quant eager cust", source)
        self.assertIn("grep -Fq '[EXAMPLE] fused stream synchronized successfully'", source)
        self.assertLess(source.index("preflight_device(torch)"), source.index("bash build.sh"))
        self.assertIn("set -euo pipefail", source)

    def test_st_benchmark_requires_accuracy_before_timing(self):
        tree = ast.parse(PRECISION.read_text(encoding="utf-8"))
        main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
        branch = next(n for n in ast.walk(main) if isinstance(n, ast.If) and
                      ast.unparse(n.test) == "args.benchmark" and len(n.body) == 2)
        self.assertIn("run_mx_case(case)", ast.unparse(branch.body[0]))
        self.assertIn("benchmark_case(", ast.unparse(branch.body[1]))

    def test_paired_tile_credit_accounting(self):
        # Scalar protocol accounting, not device scheduling emulation. AIC
        # returns one token per KB tile; AIV leaves at most two outstanding.
        for m in (1, 16, 55, 128, 160, 161, 255, 256):
            for n in (32, 64, 96, 128, 160, 192, 224, 256):
                if n > 128 and m > 128:
                    continue
                kb = 512 if m <= 160 and n <= 128 else 256
                for k in (64, 256, 512, 3584, 4096, 4160, 8192):
                    produced = consumed = 0
                    b_slot = scale_slot = 0
                    for _ in range(5):
                        cv = 0
                        for _half in range(2):
                            for offset in range(0, k, kb):
                                produced += 1
                                if cv > 1:
                                    consumed += 1
                                cv += 1
                                b_slot ^= 1
                                if offset % 4096 == 0:
                                    scale_slot ^= 1
                        consumed += min(cv, 2)
                        self.assertEqual(produced, consumed, (m, n, k))
                        self.assertEqual(b_slot, 0)
                        self.assertEqual(scale_slot, 0)

    def test_fusion_only_compact_ub_keeps_standalone_default(self):
        root = Path(os.environ.get("OPS_TENSOR_ROOT", TEST_DIR.parents[2].parent / "ops-tensor"))
        source = (root / "include/blaze/gemm/kernel/kernel_wqgmm_mix_weight_prologue.h").read_text(encoding="utf-8")
        self.assertIn("bool CompactWeightUb_ = false>", source)
        self.assertIn("WEIGHT_8BIT_BUFFER_NUM = UbPolicy::WEIGHT_BUFFERS", source)
        self.assertIn("WEIGHT_8BIT_LAYOUT_INNER_SIZE = VEC_REG_ELEM * WEIGHT_8BIT_BUFFER_NUM", source)
        self.assertIn("VEC_EVENT_ID_MTE3_TO_V + (ubComputeLoopIdx_ & (WEIGHT_8BIT_BUFFER_NUM - 1))", source)
        adapter = (TEST_DIR.parent / "op_kernel/arch35/gmsq_gmm_mx.h").read_text(encoding="utf-8")
        self.assertIn("GroupedWeightPrologueMx<AType, BType, BiasType, true>", adapter)

    def test_aligned_policy_uses_full_n_baseline_and_preserves_legacy_fallback(self):
        source = (TEST_DIR.parent / "op_host/op_tiling/grouped_matmul_situ_quant_tiling.cpp").read_text(encoding="utf-8")
        self.assertIn("BuildA5MxNResplit(fullN, experts, cores, baseline, 256, 128)", source)
        self.assertIn('tilePolicy == nullptr ? "aligned"', source)
        self.assertIn("GetAlignedBaselineN(uN, expertCount, aicNum)", source)
        self.assertIn("BuildA5MxNResplit(outputN, expertCount, aicNum, nResplit)", source)

    def test_profile_range_contains_exactly_thirty_calls_not_warmup_or_events(self):
        trace = []
        npu = SimpleNamespace(
            synchronize=lambda: trace.append("sync"),
            mstx=SimpleNamespace(range_start=lambda name: trace.append(name) or 7,
                                 range_end=lambda identifier: trace.append(("end", identifier))))
        ns = load_subset(PERF, {"_profile_launches"}, {"Callable": object,
                          "torch_npu": SimpleNamespace(npu=npu)})
        ns["_profile_launches"](lambda: trace.append("call") or (1, 2), 20, 30)
        start = trace.index("gmsq_measure")
        self.assertEqual(trace[:start].count("call"), 20)
        self.assertEqual(trace[start:].count("call"), 30)
        self.assertEqual(trace[start - 1], "sync")
        self.assertEqual(trace[-2:], ["sync", ("end", 7)])

    def test_profile_branch_still_requires_accuracy_before_measurement(self):
        source = PERF.read_text(encoding="utf-8")
        self.assertLess(source.index('precision.compare_quantized_outputs("perf_preflight"'),
                        source.index("_profile_launches(targets[args.profile_target]"))
        self.assertLess(source.index("_profile_launches(targets[args.profile_target]"),
                        source.index('print("=== Timing'))
        self.assertIn('"--profile-launches", type=int, default=30', source)

    def test_event_summary_mean_is_not_relabelled_as_kernel_time(self):
        ns = load_subset(PERF, {"_summary"}, {"Sequence": list, "Dict": dict, "statistics": statistics})
        self.assertEqual(ns["_summary"]([1., 2., 6.])["mean_us"], 3.)

    def test_manual_soc_entry_has_final_pipeline_drain(self):
        path = TEST_DIR.parents[0] / "op_kernel/arch35/grouped_matmul_situ_quant.cpp"
        source = path.read_text(encoding="utf-8")
        self.assertIn("AscendC::PipeBarrier<PIPE_ALL>()", source)
        self.assertGreater(source.index("AscendC::PipeBarrier<PIPE_ALL>()"),
                           source.rindex("InvokeGmmSituQuantMx<false>"))

    def test_setup_no_longer_cancels_or_aliases_gate_up(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is needed for host-only test-data checks")

        class Carrier:
            def __init__(self, values):
                self.values = values

            def numpy(self):
                return self.values

            def __getitem__(self, index):
                return Carrier(self.values[index])

        class TensorAdapter:
            from_numpy = staticmethod(Carrier)

        names = {"INPUT_PATTERN_ROWS", "MX_FP8_E4M3_CODES", "MX_FP4_E2M1_VALUES", "pack_mxfp4_zn_carrier",
                 "make_mxfp4_zn_carrier", "unpack_mxfp4_zn_expert", "make_x_patterns"}
        ns = load_subset(PRECISION, names, {"np": np, "torch": TensorAdapter})
        k, n = 256, 64
        old_x = np.resize(np.asarray([0.5, 1., -1., 2.]), (1, k))
        old_codes = (np.arange(k)[:, None] + np.arange(n)[None, :]) & 15
        self.assertTrue(np.all(old_x @ ns["MX_FP4_E2M1_VALUES"][old_codes] == 0))
        raw = ns["make_mxfp4_zn_carrier"](2, k, n)
        lut = np.zeros(256, dtype=np.float32)
        lut[ns["MX_FP8_E4M3_CODES"]] = [0.5, 1., -1., 2.]
        x = lut[ns["make_x_patterns"](k)]
        for expert in range(2):
            codes = ns["unpack_mxfp4_zn_expert"](raw[expert], k, n)
            repacked = ns["pack_mxfp4_zn_carrier"](codes[None, ...]).numpy()[0]
            np.testing.assert_array_equal(repacked, raw[expert].numpy())
            gmm = x @ ns["MX_FP4_E2M1_VALUES"][codes]
            self.assertTrue(np.any(gmm != 0))
            self.assertTrue(np.any(gmm < 0) and np.any(gmm > 0))
            self.assertTrue(np.any(gmm[:, :n // 2] != gmm[:, n // 2:]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
