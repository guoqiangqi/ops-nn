# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.

"""Source/config regression checks; NOT AscendC compilation or NPU execution.

The small directive evaluator handles only the object-like integer macros and
conditional directives used by these headers. It deliberately ignores includes
and does not expand C++ source. Run with Python 3; no third-party dependencies.
"""

import ast
import itertools
import operator
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[6]
CMCT = ROOT / "matmul/common/cmct"
CONFIG = (CMCT / "utils/qbmm_x2_pergroup_config.h").read_text(encoding="utf-8")
UTILS = (CMCT / "utils/qbmm_x2_pergroup_utils.h").read_text(encoding="utf-8")
BLOCK = (CMCT / "block/block_mmad_a8w8_fixpipe_quant_pergroup.h").read_text(encoding="utf-8")
EPILOGUE = (CMCT / "epilogue/block_epilogue_x2_pergroup.h").read_text(encoding="utf-8")
KERNEL = (CMCT / "kernel/kernel_qbmm_cube_pergroup.h").read_text(encoding="utf-8")
PREFIX = "QBMM_X2_PERGROUP_"
PAYLOAD = re.compile(
    r"AscendC::(?:DataCopy(?:Pad)?|LoadData|InitConstValue|Mmad|Fixpipe|Cast|Add|VF_CALL)\s*(?:<|\()")
SYNC = re.compile(
    r"QbmmX2PerGroup(?:Set|Wait)(?:Cv)?Flag|(?:Alloc|Release|Fetch)EventID|PipeBarrier")
LEAVES = {
    "PROFILE_AIC_MTE2_A": 1, "PROFILE_AIC_MTE2_B": 1,
    "PROFILE_AIC_MTE2_SCALE": 2, "PROFILE_AIC_MTE1": 3,
    "PROFILE_AIC_MMAD": 4, "PROFILE_AIC_FIXPIPE": 5,
    "PROFILE_AIV_COMPUTE": 6, "PROFILE_AIV_MTE2": 6,
    "PROFILE_AIV_MTE3": 7,
}


def integer_expression(expr, macros, expanding=()):
    expr = re.sub(r"defined\s*\(\s*(\w+)\s*\)|defined\s+(\w+)",
                  lambda m: str(int((m[1] or m[2]) in macros)), expr)

    def expand(match):
        name = match[0]
        if name in expanding:
            raise ValueError("recursive macro: " + name)
        return str(integer_expression(macros[name], macros, expanding + (name,))) if name in macros else "0"

    # The word boundary keeps hexadecimal literals such as 0x3f intact.
    expr = re.sub(r"\b[A-Za-z_]\w*\b", expand, expr)
    expr = expr.replace("&&", " and ").replace("||", " or ")
    expr = re.sub(r"!(?!=)", " not ", expr).strip()
    binary = {ast.BitAnd: operator.and_, ast.BitOr: operator.or_}
    compare = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
               ast.Gt: operator.gt, ast.LtE: operator.le, ast.GtE: operator.ge}

    def evaluate(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.BoolOp):
            values = [bool(evaluate(value)) for value in node.values]
            return int(all(values) if isinstance(node.op, ast.And) else any(values))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return int(not evaluate(node.operand))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -evaluate(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in binary:
            return binary[type(node.op)](evaluate(node.left), evaluate(node.right))
        if isinstance(node, ast.Compare):
            values = [evaluate(node.left)] + [evaluate(v) for v in node.comparators]
            return int(all(compare[type(op)](values[i], values[i + 1])
                           for i, op in enumerate(node.ops)))
        raise ValueError("unsupported macro expression: " + expr)

    return evaluate(ast.parse(expr, mode="eval").body)


def active_source(source, macros):
    source = re.sub(r"/\*.*?\*/", "", source, flags=re.S)
    source = re.sub(r"\\\r?\n", " ", source)
    active, stack, output = True, [], []
    for raw in source.splitlines():
        line = raw.split("//", 1)[0].strip()
        if not line.startswith("#"):
            if active:
                output.append(line)
            continue
        directive, _, arg = line[1:].strip().partition(" ")
        arg = arg.strip()
        if directive in ("if", "ifdef", "ifndef"):
            parent = active
            selected = (arg in macros if directive == "ifdef" else
                        arg not in macros if directive == "ifndef" else
                        bool(integer_expression(arg, macros))) if parent else False
            stack.append([parent, selected])
            active = parent and selected
        elif directive == "elif":
            parent, used = stack[-1]
            selected = parent and not used and bool(integer_expression(arg, macros))
            stack[-1][1] |= selected
            active = selected
        elif directive == "else":
            parent, used = stack[-1]
            active = parent and not used
            stack[-1][1] = True
        elif directive == "endif":
            active = stack.pop()[0]
        elif directive == "define" and active:
            name, _, value = arg.partition(" ")
            macros[name] = value.strip() or "1"
        elif directive == "error" and active:
            raise ValueError(arg)
        elif directive not in ("include", "pragma", "define", "error"):
            raise ValueError("unsupported directive: " + directive)
    assert not stack, "unbalanced preprocessor directives"
    return "\n".join(output)


def configured(stage=7, **overrides):
    macros = {"__NPU_ARCH__": "5102", PREFIX + "DEBUG_STAGE": str(stage)}
    macros.update({PREFIX + name: str(value) for name, value in overrides.items()})
    active_source(CONFIG, macros)
    utils = active_source(UTILS, macros)
    return macros, utils, active_source(BLOCK, macros), active_source(EPILOGUE, macros)


class TestPerGroupDebugSwitches(unittest.TestCase):
    def test_default_and_cumulative_stages(self):
        defaults = {}
        active_source(CONFIG, defaults)
        self.assertEqual(integer_expression(PREFIX + "DEBUG_STAGE", defaults), 4)
        for stage in range(8):
            macros, _, _, _ = configured(stage)
            for leaf, threshold in LEAVES.items():
                self.assertEqual(bool(integer_expression(PREFIX + leaf, macros)), stage >= threshold)

    def test_all_payloads_off_in_sync_only_variants(self):
        for fused, early, direct, async_store in itertools.product((0, 1), repeat=4):
            _, _, block, epilogue = configured(
                0, FUSED_CAST_ADD=fused, EARLY_RING_RELEASE=early,
                DIRECT_FIX_V=direct, ASYNC_STORE=async_store)
            self.assertFalse(PAYLOAD.search(block + epilogue))

    def test_expected_instructions_appear_at_each_stage(self):
        indicators = {
            "AscendC::DataCopy(aL1Local_": 1,
            "AscendC::DataCopyPad(dstBytes[": 1,
            "AscendC::DataCopyPad(scaleL1Local,": 2,
            "AscendC::InitConstValue(scaleWords,": 2,
            "AscendC::LoadData(": 3,
            "AscendC::Mmad(": 4,
            "AscendC::Fixpipe<half,": 5,
            "AscendC::Cast(": 6,
            "AscendC::Add(": 6,
            "AscendC::DataCopyPad(biasInput_,": 6,
            "AscendC::DataCopyPad(yGlobal_[": 7,
        }
        for stage in range(8):
            _, _, block, epilogue = configured(stage)
            for token, threshold in indicators.items():
                self.assertEqual(token in block + epilogue, stage >= threshold, (stage, token))

    def test_stage_changes_preserve_event_call_sequence(self):
        for fused, early, direct, async_store in itertools.product((0, 1), repeat=4):
            switches = dict(FUSED_CAST_ADD=fused, EARLY_RING_RELEASE=early,
                            DIRECT_FIX_V=direct, ASYNC_STORE=async_store)
            reference = None
            for stage in range(8):
                _, _, block, epilogue = configured(stage, **switches)
                sequence = [line for line in (block + epilogue).splitlines() if SYNC.search(line)]
                if reference is None:
                    reference = sequence
                self.assertEqual(sequence, reference)

    def test_master_switches_and_individual_override(self):
        macros, _, block, _ = configured(PROFILE_AIC_WORK=0)
        self.assertFalse(PAYLOAD.search(block))
        _, _, _, epilogue = configured(PROFILE_AIV_WORK=0, FUSED_CAST_ADD=1)
        self.assertFalse(PAYLOAD.search(epilogue))
        macros, _, block, _ = configured(0, PROFILE_AIC_MTE2_A=1)
        self.assertIn("AscendC::DataCopy(aL1Local_", block)
        self.assertEqual(integer_expression(PREFIX + "PROFILE_AIC_MTE2_B", macros), 0)

    def test_unit_flag_requires_both_instructions(self):
        for mmad, fix in itertools.product((0, 1), repeat=2):
            macros, _, _, _ = configured(PROFILE_AIC_MMAD=mmad, PROFILE_AIC_FIXPIPE=fix)
            self.assertEqual(integer_expression(PREFIX + "ENABLE_UNIT_FLAG", macros), mmad and fix)
        assignments = re.findall(r"\.unitFlag\s*=\s*([^;]+);", BLOCK)
        self.assertEqual(len(assignments), 4)
        self.assertTrue(all(PREFIX + "ENABLE_UNIT_FLAG" in assignment for assignment in assignments))

    def test_sync_mask_is_only_allowed_without_payloads(self):
        for mask in range(64):
            _, utils, _, _ = configured(0, DEBUG_SYNC_MASK=mask)
            self.assertEqual("sync.SetFlag(flagId);" in utils, bool(mask & 0x10))
            self.assertEqual("sync.WaitFlag(flagId);" in utils, bool(mask & 0x10))
        for leaf in LEAVES:
            with self.assertRaisesRegex(ValueError, "ALL computation"):
                configured(0, DEBUG_SYNC_MASK=0, **{leaf: 1})
        for stage in (-1, 8):
            with self.assertRaises(ValueError):
                configured(stage)
        for mask in (-1, 64):
            with self.assertRaises(ValueError):
                configured(0, DEBUG_SYNC_MASK=mask)

    def test_no_event_bypasses_diagnostic_wrapper(self):
        self.assertNotRegex(BLOCK + EPILOGUE, r"AscendC::(?:SetFlag|WaitFlag)<")
        events = set(re.findall(
            r"QbmmX2PerGroup(?:Set|Wait)Flag<AscendC::HardEvent::(\w+)>", BLOCK + EPILOGUE))
        classified = set(re.findall(r"Event == AscendC::HardEvent::(\w+)", UTILS))
        self.assertEqual(events, classified)
        # Each direction in a resource pair must use the same mask.
        domain = UTILS[UTILS.index("constexpr uint32_t mask ="):UTILS.index("static_assert(mask")]
        for names, mask in (
                (("MTE1_MTE2", "MTE2_MTE1"), "01"),
                (("M_MTE1", "MTE1_M", "M_S"), "02"),
                (("FIX_M", "M_FIX"), "04"),
                (("FIX_MTE2", "MTE2_FIX"), "08"),
                (("MTE2_V", "V_MTE2", "V_MTE3", "MTE3_V", "MTE3_MTE2"), "20")):
            clause = next(part for part in domain.split(" :") if "? 0x" + mask + "U" in part)
            for name in names:
                self.assertIn("Event == AscendC::HardEvent::" + name, clause)

    def test_mmad_limit_is_absent_by_default(self):
        for stage in range(8):
            macros, _, block, _ = configured(stage)
            self.assertEqual(integer_expression(PREFIX + "DEBUG_MMAD_LIMIT", macros), 0)
            self.assertNotIn("debugMmadIssued_", block)

    def test_mmad_limit_requires_loaded_inputs_and_no_consumers(self):
        for stage in range(8):
            if stage != 4:
                with self.assertRaisesRegex(ValueError, "MMAD diagnostics require"):
                    configured(stage, DEBUG_MMAD_LIMIT=1)
        for leaf, value in (
                ("PROFILE_AIC_MTE2_A", 0), ("PROFILE_AIC_MTE2_B", 0),
                ("PROFILE_AIC_MTE1", 0), ("PROFILE_AIC_MMAD", 0),
                ("PROFILE_AIC_FIXPIPE", 1), ("PROFILE_AIV_COMPUTE", 1),
                ("PROFILE_AIV_MTE2", 1), ("PROFILE_AIV_MTE3", 1)):
            with self.assertRaisesRegex(ValueError, "MMAD diagnostics require"):
                configured(4, DEBUG_MMAD_LIMIT=1, **{leaf: value})
        with self.assertRaisesRegex(ValueError, "non-negative"):
            configured(4, DEBUG_MMAD_LIMIT=-1)
        with self.assertRaisesRegex(ValueError, "ALL computation"):
            configured(4, DEBUG_MMAD_LIMIT=1, DEBUG_SYNC_MASK=0)

    def test_mmad_limit_preserves_events_and_only_gates_instruction(self):
        _, _, baseline, epilogue = configured(4)
        reference = [line for line in (baseline + epilogue).splitlines() if SYNC.search(line)]
        for limit in (1, 2, 4, 8, 16, 17, 32):
            macros, _, block, epilogue = configured(4, DEBUG_MMAD_LIMIT=limit)
            self.assertEqual(integer_expression(PREFIX + "ENABLE_UNIT_FLAG", macros), 0)
            sequence = [line for line in (block + epilogue).splitlines() if SYNC.search(line)]
            self.assertEqual(sequence, reference)
            self.assertEqual(block.count("++debugMmadIssued_;"), 1)
            self.assertEqual(block.count("debugMmadIssued_ = 0UL;"), 1)
            self.assertEqual(block.count("AscendC::Mmad("), 1)
            wrapper = block[block.index("inline void Mmad("):block.index("inline void Iterate(")]
            self.assertIn("debugMmadIssued_ >= static_cast<uint64_t>(", wrapper)
            self.assertLess(wrapper.index("return;"), wrapper.index("++debugMmadIssued_;"))
            self.assertLess(wrapper.index("++debugMmadIssued_;"), wrapper.index("AscendC::Mmad("))
            self.assertFalse(SYNC.search(wrapper))

    def test_mmad_scalar_sync_is_absent_by_default(self):
        for stage in range(8):
            macros, _, block, _ = configured(stage)
            self.assertEqual(integer_expression(PREFIX + "DEBUG_MMAD_SCALAR_SYNC", macros), 0)
            self.assertNotIn("debugMmadScalarEvent_", block)
            self.assertNotIn("HardEvent::M_S>", block)

    def test_mmad_scalar_sync_requires_safe_stage(self):
        for stage in range(8):
            if stage != 4:
                with self.assertRaisesRegex(ValueError, "MMAD diagnostics require"):
                    configured(stage, DEBUG_MMAD_SCALAR_SYNC=1)
        for leaf, value in (
                ("PROFILE_AIC_MTE2_A", 0), ("PROFILE_AIC_MTE2_B", 0),
                ("PROFILE_AIC_MTE1", 0), ("PROFILE_AIC_MMAD", 0),
                ("PROFILE_AIC_FIXPIPE", 1), ("PROFILE_AIV_COMPUTE", 1),
                ("PROFILE_AIV_MTE2", 1), ("PROFILE_AIV_MTE3", 1)):
            with self.assertRaisesRegex(ValueError, "MMAD diagnostics require"):
                configured(4, DEBUG_MMAD_SCALAR_SYNC=1, **{leaf: value})
        for value in (-1, 2):
            with self.assertRaisesRegex(ValueError, "SCALAR_SYNC must be"):
                configured(4, DEBUG_MMAD_SCALAR_SYNC=value)
        with self.assertRaisesRegex(ValueError, "ALL computation"):
            configured(4, DEBUG_MMAD_SCALAR_SYNC=1, DEBUG_SYNC_MASK=0)

    def test_mmad_scalar_sync_event_lifecycle(self):
        for limit in (0, 9, 12, 16):
            _, _, baseline, baseline_epilogue = configured(4, DEBUG_MMAD_LIMIT=limit)
            macros, _, block, epilogue = configured(
                4, DEBUG_MMAD_LIMIT=limit, DEBUG_MMAD_SCALAR_SYNC=1)
            self.assertEqual(integer_expression(PREFIX + "ENABLE_UNIT_FLAG", macros), 0)
            self.assertEqual(epilogue, baseline_epilogue)
            original_events = [line for line in baseline.splitlines() if SYNC.search(line)]
            other_events = [line for line in block.splitlines()
                            if SYNC.search(line) and "HardEvent::M_S>" not in line]
            self.assertEqual(other_events, original_events)
            self.assertEqual(block.count("AllocEventID<AscendC::HardEvent::M_S>"), 1)
            self.assertEqual(block.count("ReleaseEventID<AscendC::HardEvent::M_S>"), 1)
            self.assertEqual(block.count("SetFlag<AscendC::HardEvent::M_S>"), 1)
            self.assertEqual(block.count("WaitFlag<AscendC::HardEvent::M_S>"), 1)
            wrapper = block[block.index("inline void Mmad("):block.index("inline void Iterate(")]
            self.assertLess(wrapper.index("AscendC::Mmad("),
                            wrapper.index("SetFlag<AscendC::HardEvent::M_S>"))
            self.assertLess(wrapper.index("SetFlag<AscendC::HardEvent::M_S>"),
                            wrapper.index("WaitFlag<AscendC::HardEvent::M_S>"))
            if limit:
                self.assertLess(wrapper.index("return;"), wrapper.index("AscendC::Mmad("))

    def test_mmad_wait_mask_validation(self):
        for value in (-1, 8):
            with self.assertRaisesRegex(ValueError, "WAIT_MASK must be"):
                configured(4, DEBUG_MMAD_WAIT_MASK=value)
        for mask in range(1, 8):
            for stage in range(8):
                if stage != 4:
                    with self.assertRaisesRegex(ValueError, "MMAD diagnostics require"):
                        configured(stage, DEBUG_MMAD_WAIT_MASK=mask)
            with self.assertRaisesRegex(ValueError, "Disable DEBUG_MMAD_SCALAR_SYNC"):
                configured(4, DEBUG_MMAD_WAIT_MASK=mask, DEBUG_MMAD_SCALAR_SYNC=1)
            with self.assertRaisesRegex(ValueError, "ALL computation"):
                configured(4, DEBUG_MMAD_WAIT_MASK=mask, DEBUG_SYNC_MASK=0)
            for leaf, value in (
                    ("PROFILE_AIC_MTE2_A", 0), ("PROFILE_AIC_MTE2_B", 0),
                    ("PROFILE_AIC_MTE1", 0), ("PROFILE_AIC_MMAD", 0),
                    ("PROFILE_AIC_FIXPIPE", 1), ("PROFILE_AIV_COMPUTE", 1),
                    ("PROFILE_AIV_MTE2", 1), ("PROFILE_AIV_MTE3", 1)):
                with self.assertRaisesRegex(ValueError, "MMAD diagnostics require"):
                    configured(4, DEBUG_MMAD_WAIT_MASK=mask, **{leaf: value})

    def test_mmad_wait_mask_preserves_default_and_original_events(self):
        for stage in range(8):
            macros, _, block, _ = configured(stage)
            self.assertEqual(integer_expression(PREFIX + "DEBUG_MMAD_WAIT_MASK", macros), 0)
            self.assertNotIn("DebugWaitMmadAtExit", block + active_source(KERNEL, macros.copy()))
            self.assertNotIn("DebugWaitForMmadSlot", block)
        _, _, baseline, baseline_epilogue = configured(4)
        reference = [line for line in baseline.splitlines() if SYNC.search(line)]
        for mask in range(1, 8):
            macros, _, block, epilogue = configured(4, DEBUG_MMAD_WAIT_MASK=mask)
            self.assertEqual(integer_expression(PREFIX + "ENABLE_UNIT_FLAG", macros), 0)
            self.assertEqual(epilogue, baseline_epilogue)
            original_events = [line for line in block.splitlines()
                               if SYNC.search(line) and "HardEvent::M_S>" not in line]
            self.assertEqual(original_events, reference)

    def test_mmad_wait_mask_has_only_requested_probe_sites(self):
        for mask in range(1, 8):
            macros, _, block, _ = configured(4, DEBUG_MMAD_WAIT_MASK=mask)
            kernel = active_source(KERNEL, macros.copy())
            self.assertEqual("debugL0Event_" in block, bool(mask & 2))
            self.assertEqual("debugL0cEvent_" in block, bool(mask & 4))
            self.assertEqual("DebugWaitMmadAtExit" in block + kernel, bool(mask & 1))
            wrapper = block[block.index("inline void Mmad("):block.index("inline void Iterate(")]
            self.assertNotIn("WaitFlag<AscendC::HardEvent::M_S>", wrapper)
            self.assertEqual("SetFlag<AscendC::HardEvent::M_S>" in wrapper, bool(mask & 2))
            if mask & 1:
                self.assertLess(kernel.index("DebugWaitMmadAtExit();"), kernel.index("WaitAllRingCredits();"))
                self.assertLess(kernel.index("DebugWaitMmadAtExit();"), kernel.index("epilogueOp_.EndProcess();"))
            if mask & 2:
                self.assertEqual(block.count("DebugWaitForMmadSlot(debugL0Event_[l0PingPong_"), 2)
                self.assertIn("debugL0Event_[l0BufferId]", wrapper)
                self.assertLess(wrapper.index("AscendC::Mmad("),
                                wrapper.index("SetFlag<AscendC::HardEvent::M_S>"))
            if mask & 4:
                self.assertIn("if (mmadParams.cmatrixInitVal)", wrapper)
                self.assertIn("l0cOffset / HALF_L0C_SIZE", wrapper)
                self.assertIn("DebugWaitForMmadSlot(debugL0cEvent_[slot]", wrapper)
                self.assertLess(wrapper.index("DebugWaitForMmadSlot(debugL0cEvent_[slot]"),
                                wrapper.index("AscendC::Mmad("))
                fix_group = block[block.index("inline void FixGroupResult("):]
                self.assertLess(fix_group.index("SetFlag<AscendC::HardEvent::M_S>"),
                                fix_group.index("SetFlag<AscendC::HardEvent::M_FIX>"))
            for event, pending, enabled in (
                    ("debugL0Event_", "debugL0Pending_", mask & 2),
                    ("debugL0cEvent_", "debugL0cPending_", mask & 4)):
                if enabled:
                    self.assertIn(event + "[slot] = pipe_->AllocEventID<AscendC::HardEvent::M_S>();", block)
                    self.assertIn("DebugWaitForMmadSlot(" + event + "[slot], " + pending + "[slot]);", block)
                    self.assertIn("ReleaseEventID<AscendC::HardEvent::M_S>(" + event + "[slot]);", block)
            if mask & 6:
                helper = block[block.index("inline void DebugWaitForMmadSlot("):block.index("inline void InitAFullLoad(")]
                self.assertIn("if (pending)", helper)
                self.assertIn("pending = false;", helper)
                self.assertNotIn("SetFlag", helper)

    def test_checked_in_config_uses_corrected_l0_without_m_s_probes(self):
        macros = {"__NPU_ARCH__": "5102"}
        active_source(CONFIG, macros)
        expected = {
            "DEBUG_STAGE": 4, "DEBUG_SYNC_MASK": 0x3f, "DEBUG_MMAD_LIMIT": 0,
            "DEBUG_MMAD_SCALAR_SYNC": 0, "DEBUG_MMAD_WAIT_MASK": 0,
            "DEBUG_WAIT_BEFORE_B_PREFETCH": 0, "DEBUG_WAIT_BEFORE_GROUP_LOAD": 0,
            "MTE2_SEGMENTED": 1, "MTE2_BASEK_COUNT": 4,
        }
        for name, value in expected.items():
            self.assertEqual(integer_expression(PREFIX + name, macros), value)
        for name, threshold in LEAVES.items():
            self.assertEqual(bool(integer_expression(PREFIX + name, macros)), threshold <= 4)
        block = active_source(BLOCK, macros.copy())
        kernel = active_source(KERNEL, macros.copy())
        self.assertNotIn("HardEvent::M_S>", block)
        self.assertNotIn("DebugWaitMmad", block + kernel)

    def test_l0_addresses_use_operand_capacities_and_shared_accessors(self):
        _, _, block, _ = configured(4)
        self.assertNotRegex(block, r"\b(?:ASC_L0[AB]_SIZE|L0[AB]_SIZE|HALF_L0_SIZE|l0abOffset)\b")
        self.assertIn("AscendC::TOTAL_L0A_SIZE / DOUBLE_BUFFER_COUNT / sizeof(AType)", block)
        self.assertIn("AscendC::TOTAL_L0B_SIZE / DOUBLE_BUFFER_COUNT * WeightPolicy::ELEMENTS_PER_BYTE", block)
        self.assertIn("l0aLocal_[static_cast<uint64_t>(bufferId) * HALF_L0A_ELEMENTS]", block)
        self.assertIn("l0bLocal_[static_cast<uint64_t>(bufferId) * HALF_L0B_ELEMENTS]", block)
        self.assertIn("HALF_L0A_ELEMENTS > 0 && HALF_L0B_ELEMENTS > 0", block)
        self.assertRegex(block, r"l0aLocal_\{AscendC::TPosition::A2, 0,\s*AscendC::TOTAL_L0A_SIZE / sizeof\(AType\)\}")
        self.assertRegex(block, r"l0bLocal_\{AscendC::TPosition::B2, 0,\s*AscendC::TOTAL_L0B_SIZE \* WeightPolicy::ELEMENTS_PER_BYTE\}")
        for method, next_method in (("IterateGroupInL1Window", "ComputeGroupInL1Window"),
                                   ("Iterate", "CopyFixpipeScalar")):
            region = block[block.index("inline void " + method + "("):
                           block.index("inline void " + next_method + "(")]
            self.assertIn("CopyInL0A(GetA2(l0BufferId)", region)
            self.assertIn("CopyInL0B(GetB2(l0BufferId)", region)
            self.assertRegex(region, r"Mmad\(\w+, l0cOffset, l0BufferId\);")
        wrapper = block[block.index("inline void Mmad("):block.index("inline void Iterate(")]
        self.assertIn("GetA2(l0BufferId), GetB2(l0BufferId)", wrapper)

    def test_submission_probes_require_safe_config(self):
        probes = ("DEBUG_WAIT_BEFORE_B_PREFETCH", "DEBUG_WAIT_BEFORE_GROUP_LOAD")
        for probe in probes:
            for value in (-1, 2):
                with self.assertRaisesRegex(ValueError, "must be 0 or 1"):
                    configured(4, **{probe: value})
            for stage in range(8):
                if stage != 4:
                    with self.assertRaisesRegex(ValueError, "MMAD diagnostics require"):
                        configured(stage, **{probe: 1})
            for old in ("DEBUG_MMAD_SCALAR_SYNC", "DEBUG_MMAD_WAIT_MASK"):
                with self.assertRaisesRegex(ValueError, "before testing submission-site"):
                    configured(4, **{probe: 1, old: 1})
            for leaf, value in (
                    ("PROFILE_AIC_MTE2_A", 0), ("PROFILE_AIC_MTE2_B", 0),
                    ("PROFILE_AIC_MTE1", 0), ("PROFILE_AIC_MMAD", 0),
                    ("PROFILE_AIC_FIXPIPE", 1), ("PROFILE_AIV_COMPUTE", 1),
                    ("PROFILE_AIV_MTE2", 1), ("PROFILE_AIV_MTE3", 1)):
                with self.assertRaisesRegex(ValueError, "MMAD diagnostics require"):
                    configured(4, **{probe: 1, leaf: value})
            with self.assertRaisesRegex(ValueError, "ALL computation"):
                configured(4, DEBUG_SYNC_MASK=0, **{probe: 1})
        with self.assertRaisesRegex(ValueError, "B-prefetch probe requires"):
            configured(4, DEBUG_WAIT_BEFORE_B_PREFETCH=1, MTE2_SEGMENTED=0)
        configured(4, DEBUG_WAIT_BEFORE_GROUP_LOAD=1, MTE2_SEGMENTED=0)

    def test_submission_probes_default_off_and_event_lifecycle(self):
        for stage in range(8):
            macros, _, block, _ = configured(stage)
            self.assertEqual(integer_expression(PREFIX + "DEBUG_MMAD_SUBMIT_SYNC", macros), 0)
            self.assertNotIn("debugMmadSubmitEvent_", block)
            self.assertNotIn("DebugWaitMmadBeforeSubmit", block)
        for prefetch, group, limit in itertools.product((0, 1), (0, 1), (0, 9, 12)):
            if not (prefetch or group):
                continue
            _, _, baseline, original_epilogue = configured(4, DEBUG_MMAD_LIMIT=limit)
            _, _, block, epilogue = configured(
                4, DEBUG_MMAD_LIMIT=limit, DEBUG_WAIT_BEFORE_B_PREFETCH=prefetch,
                DEBUG_WAIT_BEFORE_GROUP_LOAD=group)
            self.assertEqual(epilogue, original_epilogue)
            self.assertEqual([s for s in baseline.splitlines() if SYNC.search(s)],
                             [s for s in block.splitlines() if SYNC.search(s) and "HardEvent::M_S>" not in s])
            self.assertEqual(block.count("AllocEventID<AscendC::HardEvent::M_S>"), 1)
            self.assertEqual(block.count("ReleaseEventID<AscendC::HardEvent::M_S>"), 1)
            self.assertEqual(block.count("SetFlag<AscendC::HardEvent::M_S>"), 1)
            self.assertEqual(block.count("WaitFlag<AscendC::HardEvent::M_S>"), 1)
            helper = block[block.index("inline void DebugWaitMmadBeforeSubmit("):
                           block.index("inline void InitAFullLoad(")]
            self.assertLess(helper.index("SetFlag<AscendC::HardEvent::M_S>"),
                            helper.index("WaitFlag<AscendC::HardEvent::M_S>"))
            self.assertNotIn("if (", helper)  # Always fresh Set/Wait, no stale slot marker.
            self.assertEqual(block.count("DebugWaitMmadBeforeSubmit();"), prefetch + group * 2)
            wrapper = block[block.index("inline void Mmad("):block.index("inline void Iterate(")]
            self.assertNotIn("DebugWaitMmadBeforeSubmit", wrapper)

    def test_b_prefetch_probe_precedes_only_next_segment(self):
        _, _, block, _ = configured(4, DEBUG_WAIT_BEFORE_B_PREFETCH=1)
        region = block[block.index("inline void WaitBInL1Ready("):block.index("inline void PrepareL1Window(")]
        self.assertLess(region.index("if (currentEnd < problemK_)"), region.index("DebugWaitMmadBeforeSubmit();"))
        self.assertLess(region.index("DebugWaitMmadBeforeSubmit();"), region.index("CopyBInL1Segment("))
        self.assertLess(region.index("CopyBInL1Segment("), region.index("WaitFlag<AscendC::HardEvent::MTE2_MTE1>"))
        prepare = block[block.index("inline void PrepareL1Window("):block.index("inline void IterateGroupInL1Window(")]
        self.assertNotIn("DebugWaitMmadBeforeSubmit", prepare)  # First segment is unchanged.

    def test_group_load_probe_once_per_group_after_prefetch(self):
        for segmented in (0, 1):
            _, _, block, _ = configured(4, DEBUG_WAIT_BEFORE_GROUP_LOAD=1, MTE2_SEGMENTED=segmented)
            for method, next_method, condition in (
                    ("IterateGroupInL1Window", "ComputeGroupInL1Window", "if (iter1 == 0UL)"),
                    ("Iterate", "CopyFixpipeScalar", "if (l1Iter == 0UL && iter1 == 0)")):
                region = block[block.index("inline void " + method + "("):
                               block.index("inline void " + next_method + "(")]
                self.assertLess(region.index(condition), region.index("DebugWaitMmadBeforeSubmit();"))
                self.assertLess(region.index("DebugWaitMmadBeforeSubmit();"), region.index("CopyInL0A("))
                self.assertLess(region.index("DebugWaitMmadBeforeSubmit();"), region.index("CopyInL0B("))
                if segmented and method == "IterateGroupInL1Window":
                    self.assertLess(region.index("WaitBInL1Ready("), region.index("DebugWaitMmadBeforeSubmit();"))

    def test_mmad_slot_probes_precede_both_reuse_paths(self):
        _, _, block, _ = configured(4, DEBUG_MMAD_WAIT_MASK=6)
        for phase in ("1UL", "0x1"):
            wait = "DebugWaitForMmadSlot(debugL0Event_[l0PingPong_ & " + phase
            start = block.index(wait)
            following = block[start:]
            self.assertLess(following.index(wait), following.index("CopyInL0A("))
            self.assertLess(following.index(wait), following.index("CopyInL0B("))
        for method, next_method in (("IterateGroupInL1Window", "ComputeGroupInL1Window"),
                                    ("Iterate", "CopyFixpipeScalar")):
            region = block[block.index("inline void " + method + "("):
                           block.index("inline void " + next_method + "(")]
            self.assertLess(region.index("CopyInL0A("), region.index("Mmad("))
            self.assertLess(region.index("CopyInL0B("), region.index("Mmad("))
        _, _, limited, _ = configured(4, DEBUG_MMAD_WAIT_MASK=4, DEBUG_MMAD_LIMIT=9)
        wrapper = limited[limited.index("inline void Mmad("):limited.index("inline void Iterate(")]
        self.assertLess(wrapper.index("DebugWaitForMmadSlot(debugL0cEvent_[slot]"), wrapper.index("return;"))


if __name__ == "__main__":
    unittest.main()
