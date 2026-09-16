# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Licensed under the CANN Open Software License Agreement Version 2.0.
"""CPU regression: python -m unittest discover -s tests/golden -p 'test_*.py'."""

import ctypes
import importlib.util
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import torch

_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("augru_reference", _ROOT / "tests/assets/golden.py")
g = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g)


def inputs(time=3, batch=1, hidden=1, state_dtype=torch.float32):
    return dict(x=torch.zeros(time, batch, 1, dtype=torch.float16),
                weight_input=torch.zeros(1, 3 * hidden, dtype=torch.float16),
                weight_hidden=torch.zeros(hidden, 3 * hidden, dtype=torch.float16),
                weight_att=torch.zeros(time, batch, dtype=torch.float16),
                init_h=torch.ones(1, batch, hidden, dtype=state_dtype))


class GoldenTests(unittest.TestCase):
    def test_seven_outputs_hand_computed_recurrence(self):
        for dtype in (torch.float16, torch.float32):
            for wide in (False, True):
                with self.subTest(dtype=dtype, wide=wide), patch.object(g, "_use_compensation", return_value=wide):
                    result = g.dynamic_augru_golden(**inputs(state_dtype=dtype))
                expected = torch.tensor([0.5, 0.25, 0.125], dtype=dtype).reshape(3, 1, 1)
                for name in ("y", "output_h"):
                    torch.testing.assert_close(result[name], expected, rtol=0, atol=0)
                for name in ("update", "update_att", "reset"):
                    torch.testing.assert_close(result[name], torch.full_like(expected, 0.5), rtol=0, atol=0)
                for name in ("new", "hidden_new"):
                    torch.testing.assert_close(result[name], torch.zeros_like(expected), rtol=0, atol=0)

    def test_attention_and_gate_order(self):
        args = inputs(time=2)
        args["bias_input"] = torch.tensor([0.7, -0.4, 0.2])
        args["bias_hidden"] = torch.tensor([0.1, 0.2, -0.3])
        args["weight_att"][:] = 1
        zrh = g.dynamic_augru_golden(**args)
        for name in ("bias_input", "bias_hidden"):
            args[name] = args[name][[1, 0, 2]]
        rzh = g.dynamic_augru_golden(**args, gate_order="rzh")
        for name in zrh:
            torch.testing.assert_close(zrh[name], rzh[name], rtol=0, atol=0)
        torch.testing.assert_close(zrh["y"], zrh["new"], rtol=0, atol=0)
        self.assertTrue(bool((zrh["update_att"] == 0).all()))

    def test_dense_recurrence_against_scalar_mathematical_reference(self):
        torch.manual_seed(42)
        args = inputs(time=3, batch=2, hidden=2)
        for name in ("x", "weight_input", "weight_hidden", "weight_att", "init_h"):
            args[name] = (torch.randn_like(args[name]) * 0.2).to(args[name].dtype)
        args["bias_input"] = torch.randn(6) * 0.2
        args["bias_hidden"] = torch.randn(6) * 0.2
        x, wi, wh, att, initial = (args[n].tolist() for n in ("x", "weight_input", "weight_hidden", "weight_att", "init_h"))
        bi, bh = args["bias_input"].tolist(), args["bias_hidden"].tolist()
        expected = torch.empty(7, 3, 2, 2)
        previous = initial[0]
        for t in range(3):
            next_state = [[0.0] * 2 for _ in range(2)]
            for b in range(2):
                gx = [x[t][b][0] * wi[0][j] + bi[j] for j in range(6)]
                gh = [sum(previous[b][k] * wh[k][j] for k in range(2)) + bh[j] for j in range(6)]
                for h in range(2):
                    z = 1.0 / (1.0 + math.exp(-gx[h] - gh[h]))
                    r = 1.0 / (1.0 + math.exp(-gx[2 + h] - gh[2 + h]))
                    n = math.tanh(gx[4 + h] + r * gh[4 + h])
                    za = (1.0 - att[t][b]) * z
                    current = n + za * (previous[b][h] - n)
                    next_state[b][h] = current
                    expected[:, t, b, h] = torch.tensor([current, current, z, za, r, n, gh[4 + h]])
            previous = next_state
        for wide in (False, True):
            with patch.object(g, "_use_compensation", return_value=wide):
                result = g.dynamic_augru_golden(**args)
            torch.testing.assert_close(torch.stack(list(result.values())), expected, rtol=2e-6, atol=2e-7)

    def test_length_padding_selects_previous_despite_nan(self):
        for wide in (False, True):
            args = inputs()
            args["weight_att"][1:] = float("nan")
            args["seq_length"] = torch.tensor([1], dtype=torch.int32)
            with patch.object(g, "_use_compensation", return_value=wide):
                result = g.dynamic_augru_golden(**args)
            torch.testing.assert_close(result["y"], torch.full((3, 1, 1), 0.5), rtol=0, atol=0)
            self.assertTrue(bool(torch.isnan(result["update_att"][1:]).all()))
            args["seq_length"] = torch.zeros(3, 1, 1, dtype=torch.float16)
            with patch.object(g, "_use_compensation", return_value=wide):
                self.assertTrue(bool(torch.isnan(g.dynamic_augru_golden(**args)["y"][1:]).all()))

    def test_optional_inputs_and_invalid_contract(self):
        args = inputs()
        args.pop("init_h")
        result = g.dynamic_augru_golden(**args)
        self.assertEqual(result["y"].dtype, torch.float16)
        self.assertEqual(result["y"].count_nonzero(), 0)
        for changes in ({"x": args["x"].float()}, {"gate_order": "invalid"},
                        {"bias_input": torch.zeros(3), "init_h": torch.zeros(1, 1, 1, dtype=torch.float16)},
                        {"seq_length": torch.zeros(3, dtype=torch.int32)},
                        {"x": torch.zeros(0, 1, 1, dtype=torch.float16)}):
            with self.subTest(changes=tuple(changes)), self.assertRaises(ValueError):
                g.dynamic_augru_golden(**(args | changes))

    def test_comparator_checks_shape_dtype_and_nonfinite_classes(self):
        expected = torch.tensor([float("nan"), float("inf"), float("-inf"), 1.0])
        self.assertTrue(all(r["pass"] for r in g.DynamicAUGRUTestSpec.compare(*([expected] * 14))))
        for bad in (expected.half(), expected.reshape(2, 2), torch.tensor([0.0, float("inf"), float("inf"), 1.0])):
            self.assertFalse(g.DynamicAUGRUTestSpec.compare(*([bad] * 7 + [expected] * 7))[0]["pass"])
        with self.assertRaises(ValueError):
            g.DynamicAUGRUTestSpec.compare(expected, expected)

    def test_compensation_policy_boundaries(self):
        for time, hidden, expected in ((4, 1024, False), (5, 1024, True), (129, 128, False),
                                       (128, 256, False), (129, 256, True), (32, 512, False),
                                       (33, 512, True), (16, 768, False), (17, 768, True)):
            self.assertEqual(g._use_compensation(time, hidden), expected)

    def test_real_compensated_shape_and_numpy_bridge(self):
        import numpy as np
        spec = importlib.util.spec_from_file_location("augru_cpu", _ROOT / "tests/golden/cpu_golden.py")
        cpu = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cpu)
        args = inputs(time=5, hidden=769)
        args = {name: value.numpy() for name, value in args.items()}
        result = cpu.DynamicAUGRUTestSpec.golden(**args)
        self.assertEqual(len(result), 7)
        self.assertEqual(result[0].shape, (5, 1, 769))
        self.assertEqual(result[0].dtype, np.float32)
        # The previous public NumPy dtype argument remains a supported I/O bridge.
        small = {name: value[:1] if name in ("x", "weight_att") else value for name, value in args.items()}
        direct = cpu.dynamic_augru_golden(**small, state_dtype=np.float32)
        self.assertEqual(direct["y"].dtype, np.float32)
        expected = torch.tensor([0.5, 0.25, 0.125, 0.0625, 0.03125]).reshape(5, 1, 1).expand(5, 1, 769)
        torch.testing.assert_close(torch.from_numpy(result[0]), expected, rtol=0, atol=0)


@unittest.skipUnless(shutil.which("g++"), "g++ is required for production arithmetic comparison")
class ProductionMathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        root = Path(cls.temp.name)
        source = root / "wide.cpp"
        source.write_text(r'''#include <cmath>
#define __simt_callee__
#define __aicore__
namespace AscendC { namespace Simt {
inline bool IsInf(float x) { return std::isinf(x); }
inline bool IsNan(float x) { return std::isnan(x); }
inline float Fma(float a, float b, float c) { return std::fma(a, b, c); }
inline float Ldexp(float a, int b) { return std::ldexp(a, b); }
}}
#include "dynamic_augru_compensated_math.h"
extern "C" void evaluate(int op, const float* a, const float* b, float* out, int count) {
  using namespace DynamicAUGRU;
  for (int i = 0; i < count; ++i) {
    WideFloat x = {a[2*i], a[2*i+1]}, y = {b[2*i], b[2*i+1]}, result;
    if (op == 0) result = WideAdd(x, y);
    else if (op == 1) result = WideMul(x, y);
    else if (op == 2) result = WideDiv(x, y);
    else if (op == 3) result = WideSigmoid(x);
    else result = WideTanh(x);
    out[2*i] = result.hi; out[2*i+1] = result.lo;
  }
}
''')
        library = root / "wide.so"
        subprocess.run(["g++", "-shared", "-fPIC", "-O2", "-ffp-contract=off", "-std=c++17",
                        "-I", str(_ROOT / "op_kernel/arch35"), str(source), "-o", str(library)], check=True)
        cls.library = ctypes.CDLL(str(library))
        cls.library.evaluate.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]

    def test_torch_pairs_against_production_kernel_arithmetic(self):
        torch.manual_seed(42)
        hi = torch.cat((torch.randn(512) * 8, torch.tensor([0., 90., -90., 100., -100., float("inf"), -float("inf"), float("nan")])))
        lo = torch.randn_like(hi) * 1e-7
        a = torch.stack((hi, lo), dim=-1).contiguous()
        b = torch.stack((torch.randn_like(hi) + 1.5, torch.randn_like(hi) * 1e-7), dim=-1).contiguous()
        for op, fn in enumerate((g._add, g._mul, g._div, g._sigmoid, g._tanh)):
            with self.subTest(operation=fn.__name__):
                expected = torch.empty_like(a)
                self.library.evaluate(op, a.data_ptr(), b.data_ptr(), expected.data_ptr(), a.shape[0])
                aa, bb = (a[:, 0], a[:, 1]), (b[:, 0], b[:, 1])
                result = fn(aa, bb) if op < 3 else fn(aa)
                # Compare each component, not just the rounded public output.
                torch.testing.assert_close(torch.stack(result, dim=-1), expected, rtol=0, atol=0, equal_nan=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
