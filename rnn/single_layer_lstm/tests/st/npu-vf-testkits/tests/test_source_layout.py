"""CPU-only build-selection contracts. These do not compile or run an NPU op."""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
OPERATOR = ROOT.parents[2]
FIELDS = ("HOST_SRCS", "HOST_INCLUDE_DIRS", "DIRECT_LAUNCH_SRCS", "DIRECT_LAUNCH_INCLUDE_DIRS")


class SourceLayoutTests(unittest.TestCase):
    def plan(self, *backends):
        # Missing cmake is an error, not a skipped acceptance check.
        cmake = shutil.which("cmake")
        self.assertIsNotNone(cmake, "cmake is required for source-selection tests")
        script = f'include("{ROOT}/cmake/sources.cmake")\n'
        for backend in backends:
            script += f'npu_vf_select_sources("{backend}" "{ROOT}" "{OPERATOR}")\n'
        for field in FIELDS:
            script += f'message("PLAN:{field}=${{TESTKIT_{field}}}")\n'
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.cmake"
            path.write_text(script)
            result = subprocess.run([cmake, "-P", str(path)], text=True,
                                    capture_output=True, timeout=30)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
        return {key: [Path(p) for p in value.split(";") if p]
                for key, value in re.findall(r"^PLAN:(\w+)=(.*)$", result.stderr, re.M)}

    def test_default_is_only_public_host_bridge(self):
        plan = self.plan("aclnn")
        self.assertEqual(plan["HOST_SRCS"], [
            ROOT / "csrc/bindings/lstm_aclnn_register.cpp",
            ROOT / "csrc/adapters/lstm_aclnn.cpp",
        ])
        self.assertEqual(plan["DIRECT_LAUNCH_SRCS"], [])
        self.assertEqual(plan["HOST_INCLUDE_DIRS"], [])
        self.assertEqual(plan["DIRECT_LAUNCH_INCLUDE_DIRS"], [])
        # The common module-init TU is added separately by top-level CMake.
        build = (ROOT / "CMakeLists.txt").read_text()
        self.assertIn('set(NPU_VF_FORWARD_BACKEND "aclnn"', build)
        self.assertIn('/csrc/extension.cpp)', build)
        self.assertIn("if(TESTKIT_DIRECT_LAUNCH_SRCS)", build)
        self.assertNotIn("add_subdirectory(csrc)", build)

    def test_raw_uses_three_forward_launchers_and_one_backward(self):
        plan = self.plan("raw_diagnostic")
        self.assertEqual({p.name for p in plan["DIRECT_LAUNCH_SRCS"]}, {
            "lstm_launch_fp32.cpp", "lstm_launch_fp16.cpp",
            "lstm_launch_bf16.cpp", "lstm_grad_launch.cpp",
        })
        self.assertEqual({p.name for p in plan["HOST_SRCS"]}, {
            "lstm_diagnostic.cpp", "lstm_tiling.cpp", "lstm_grad_tiling.cpp",
        })

    def test_l0_forward_is_production_but_backward_is_diagnostic(self):
        plan = self.plan("l0op")
        self.assertEqual([p.name for p in plan["DIRECT_LAUNCH_SRCS"]], ["lstm_grad_launch.cpp"])
        self.assertIn(OPERATOR / "op_api/single_layer_lstm.cpp", plan["HOST_SRCS"])
        self.assertIn(ROOT / "csrc/diagnostics/lstm_l0.cpp", plan["HOST_SRCS"])
        self.assertNotIn(ROOT / "csrc/adapters/lstm_aclnn.cpp", plan["HOST_SRCS"])

    def test_backend_switch_does_not_retain_previous_sources(self):
        backends = ("aclnn", "l0op", "raw_diagnostic")
        for before in backends:
            for after in backends:
                with self.subTest(before=before, after=after):
                    self.assertEqual(self.plan(before, after), self.plan(after))

    def test_unknown_or_empty_backend_is_rejected(self):
        for backend in ("", "auto", "cudnn"):
            with self.subTest(backend=backend):
                with self.assertRaisesRegex(RuntimeError, "Unknown NPU_VF_FORWARD_BACKEND"):
                    self.plan(backend)

    def test_selected_sources_and_include_directories_exist(self):
        for backend in ("aclnn", "l0op", "raw_diagnostic"):
            for field, paths in self.plan(backend).items():
                for path in paths:
                    with self.subTest(backend=backend, field=field, path=path):
                        self.assertTrue(path.is_file() if field.endswith("SRCS") else path.is_dir())

    def test_local_relative_includes_resolve_after_moves(self):
        for path in (ROOT / "csrc").rglob("*"):
            if path.suffix not in (".cpp", ".h", ".inc"):
                continue
            for include in re.findall(r'^#include "([^"]+)"', path.read_text(), re.M):
                # CANN/production headers use the explicit include directories;
                # relocated testkit-relative includes must resolve locally.
                if "/" in include and not include.startswith(("torch_npu/", "aclnn/", "opdev/")):
                    with self.subTest(path=path, include=include):
                        self.assertTrue((path.parent / include).is_file())

    def test_device_computation_still_comes_from_production(self):
        direct = ROOT / "csrc/diagnostics/direct_launch"
        self.assertIn('#include "single_layer_lstm.cpp"', (direct / "lstm_launch.inc").read_text())
        self.assertIn('#include "single_layer_lstm_grad_regbase_small.h"',
                      (direct / "lstm_grad_launch.cpp").read_text())
        self.assertFalse(list((ROOT / "csrc").rglob("single_layer_lstm.cpp")))
        for folder in ("bindings", "adapters"):
            for path in (ROOT / "csrc" / folder).glob("*"):
                text = path.read_text()
                self.assertNotIn("<<<", text)
                self.assertNotIn("__aicore__", text)

    def test_registrations_have_same_schema_and_no_cross_route_branch(self):
        binding = (ROOT / "csrc/bindings/lstm_aclnn_register.cpp").read_text()
        diagnostic = (ROOT / "csrc/diagnostics/lstm_diagnostic.cpp").read_text()
        def schema(text):
            block = re.search(r'm\.def\((.*?)\);', text, re.S).group(1)
            return "".join(re.findall(r'"([^"]*)"', block))
        self.assertEqual(schema(binding), schema(diagnostic))
        self.assertNotIn("NPU_VF_FORWARD_ACLNN", diagnostic)
        self.assertNotIn("LstmAclnn", diagnostic)
        self.assertNotIn("lstm_autograd", binding)

    def test_autograd_calls_public_backward_without_raw_adaptation(self):
        adapter = (ROOT / "csrc/adapters/lstm_aclnn.cpp").read_text()
        binding = (ROOT / "csrc/bindings/lstm_aclnn_register.cpp").read_text()
        self.assertIn('m.impl("lstm", npu_vf_testkits::LstmAclnnAutograd)', binding)
        for required in ('aclnnLstmBackwardGetWorkspaceSize', 'aclnnLstmBackward',
                         'NPU_VF_ACLNN_BACKWARD_LIBRARY', 'ctx->save_for_backward(saved)',
                         'ctx->get_saved_variables()', 'ctx->set_materialize_grads(false)',
                         'does not implement double backward', 'at::zeros_like(saved[3 + count + k])'):
            self.assertIn(required, adapter)
        for forbidden in ('RunOneLayer', 'PadTail', 'FuseWeights', 'lstm_grad_launch', '.to(at::kFloat)'):
            self.assertNotIn(forbidden, adapter)


if __name__ == "__main__":
    unittest.main(verbosity=2)
