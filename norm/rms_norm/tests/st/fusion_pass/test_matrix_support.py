# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU regressions for matrix input contracts and compiler-child cleanup."""

import signal
import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from google.protobuf import text_format
from onnx import AttributeProto, ModelProto
import torch

import audit_matrix
import ge_rms_norm_matrix as matrix
from ge_runner_device import input_device


class RunnerDeviceTest(unittest.TestCase):
    def test_cpu_inputs_use_the_explicit_device(self):
        with mock.patch.dict(matrix.os.environ, {"RMSNORM_TEST_DEVICE": "3"}):
            self.assertEqual(input_device(torch.empty(1), torch.empty(1)), "3")

    def test_npu_input_overrides_inherited_device(self):
        device = mock.Mock(type="npu", index=2)
        x, gamma = mock.Mock(device=device), mock.Mock(device=device)
        with mock.patch.dict(matrix.os.environ, {"RMSNORM_TEST_DEVICE": "0"}):
            self.assertEqual(input_device(x, gamma), "2")

    def test_cpu_golden_follows_the_worker_npu_context(self):
        npu = mock.Mock()
        npu.is_initialized.return_value = True
        npu.current_device.return_value = 2
        with (
            mock.patch.object(torch, "npu", npu, create=True),
            mock.patch.dict(matrix.os.environ, {"RMSNORM_TEST_DEVICE": "0"}),
        ):
            self.assertEqual(input_device(torch.empty(1), torch.empty(1)), "2")

    def test_cpu_input_does_not_initialize_an_unused_npu(self):
        npu = mock.Mock()
        npu.is_initialized.return_value = False
        with (
            mock.patch.object(torch, "npu", npu, create=True),
            mock.patch.dict(matrix.os.environ, {"RMSNORM_TEST_DEVICE": "3"}),
        ):
            self.assertEqual(input_device(torch.empty(1), torch.empty(1)), "3")
            npu.current_device.assert_not_called()

    def test_mixed_devices_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "same device"):
            input_device(mock.Mock(device="npu:0"), mock.Mock(device="npu:1"))

    def test_invalid_cpu_device_is_rejected(self):
        for value in ("", "-1", "1junk", "1.0", "2147483648", "１"):
            with (
                self.subTest(value=value),
                mock.patch.dict(matrix.os.environ, {"RMSNORM_TEST_DEVICE": value}),
            ):
                with self.assertRaisesRegex(ValueError, "nonnegative device index"):
                    input_device(torch.empty(1), torch.empty(1))


class MatrixSupportTest(unittest.TestCase):
    def tearDown(self):
        matrix._STATES = {}
        matrix._DEVICE = None
        matrix._REPLAY = None

    def test_replay_preserves_bytes_and_rejects_corrupted_inputs(self):
        case = {
            "name": "test",
            "shape": [2],
            "dtype": 1,
            "gamma_shape": [2],
            "gamma_dtype": 1,
            "extra": "",
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            values = [
                torch.tensor([0.00001, -0.00003], dtype=torch.float16),
                torch.tensor([1, 2], dtype=torch.float16),
            ]
            fingerprints = []
            for i, value in enumerate(values):
                raw = value.view(torch.uint8).numpy().tobytes()
                (root / f"input{i}.bin").write_bytes(raw)
                fingerprints.append(hashlib.sha256(raw).hexdigest())
            request = root / "request.json"
            request.write_text(
                json.dumps(
                    {"case": case, "values": "normal", "input_sha256": fingerprints}
                )
            )
            manifest = root / "replay.json"
            manifest.write_text(json.dumps({"test\tnormal": str(request)}))
            with mock.patch.dict(
                matrix.os.environ, {"RMSNORM_MATRIX_REPLAY": str(manifest)}
            ):
                replay = matrix._inputs(torch.zeros(2), torch.zeros(2), case, "normal")
                for actual, expected in zip(replay, values):
                    self.assertTrue(
                        torch.equal(
                            actual.view(torch.uint8), expected.view(torch.uint8)
                        )
                    )
                self.assertIsNotNone(
                    matrix._replay_inputs(dict(case, expected_fusions=0), "normal")
                )
                with self.assertRaisesRegex(ValueError, "current catalog"):
                    matrix._replay_inputs(dict(case, shape=[1, 2]), "normal")
                (root / "input0.bin").write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    matrix._replay_inputs(case, "normal")

    def test_device_change_restarts_the_ge_process_with_the_selected_device(self):
        old = mock.Mock(pid=123)
        old.poll.return_value = 0
        matrix._STATES = {0: (old, None, None)}
        matrix._DEVICE = "0"
        process = mock.Mock(pid=456)

        def spawn(command, **kwargs):
            process.args = command
            return process

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runner = root / "runner"
            runner.write_bytes(b"fixture")
            (root / "librms_norm_fusion.so").write_bytes(b"fixture")
            environment = {
                "RMSNORM_MATRIX_RUNNER": str(runner),
                "RMSNORM_MATRIX_ARTIFACTS": str(root / "artifacts"),
                "RMSNORM_TEST_SOC": "test_soc",
                "RMSNORM_TEST_DEVICE": "0",
            }
            with (
                mock.patch.dict(matrix.os.environ, environment),
                mock.patch.object(
                    matrix, "_expected", return_value={("test", "normal")}
                ),
                mock.patch.object(
                    matrix.subprocess, "Popen", side_effect=spawn
                ) as launch,
            ):
                state = matrix._server("1", 1)
                self.assertIs(state[0], process)
                self.assertEqual(
                    launch.call_args.kwargs["env"]["RMSNORM_TEST_DEVICE"], "1"
                )
                self.assertEqual(matrix._DEVICE, "1")
                old.stdout.close.assert_called_once()

    def test_catalog_shape_and_dtype_checked_before_process_launch(self):
        case = {
            "shape": [2, 4, 16],
            "gamma_shape": [4, 16],
            "dtype": 1,
            "gamma_dtype": 1,
        }
        with (
            mock.patch.object(matrix, "_catalog", return_value={"case": case}),
            mock.patch.object(matrix, "_server") as server,
        ):
            for x, gamma in (
                (
                    torch.empty(2, 64, dtype=torch.float16),
                    torch.empty(4, 16, dtype=torch.float16),
                ),
                (
                    torch.empty(2, 4, 16, dtype=torch.float32),
                    torch.empty(4, 16, dtype=torch.float16),
                ),
                (
                    torch.empty(2, 4, 16, dtype=torch.float16),
                    torch.empty(64, dtype=torch.float16),
                ),
            ):
                with self.assertRaisesRegex(ValueError, "does not match catalog"):
                    matrix.fused(x, gamma, case_name="case")
            server.assert_not_called()

    def test_scalar_runtime_epsilon_keeps_storage_dtype(self):
        tensors = matrix._inputs(
            torch.ones(2, 64), torch.ones(64), {"extra": "epsilon"}, "normal"
        )
        epsilon = tensors[-1]
        self.assertEqual(epsilon.shape, torch.Size([]))
        self.assertEqual(epsilon.dtype, torch.float32)
        self.assertEqual(
            len(epsilon.reshape(-1).view(torch.uint8).numpy().tobytes()), 4
        )

    def test_timeout_terminates_the_owned_process_group(self):
        process = mock.Mock(pid=123456789)
        process.poll.return_value = None
        process.wait.side_effect = [subprocess.TimeoutExpired("runner", 45), 0]
        matrix._STATES = {0: (process, None, None)}
        with mock.patch.object(matrix.os, "killpg") as terminate:
            matrix.shutdown()
        terminate.assert_called_once_with(process.pid, signal.SIGTERM)
        self.assertEqual(matrix._STATES, {})

    def test_unresponsive_group_is_killed_after_termination_timeout(self):
        process = mock.Mock(pid=123456789)
        process.poll.return_value = None
        process.wait.side_effect = [
            subprocess.TimeoutExpired("runner", 45),
            subprocess.TimeoutExpired("runner", 5),
            0,
        ]
        matrix._STATES = {0: (process, None, None)}
        with mock.patch.object(matrix.os, "killpg") as terminate:
            matrix.shutdown()
        self.assertEqual(
            terminate.call_args_list,
            [
                mock.call(process.pid, signal.SIGTERM),
                mock.call(process.pid, signal.SIGKILL),
            ],
        )


class MatrixAuditTest(unittest.TestCase):
    @staticmethod
    def rounding_graph():
        def node(name, kind, edges):
            return {
                "id": name,
                "op_type": "ge:" + kind,
                "inputs": [
                    {"from_node": source, "from_port": port} for source, port in edges
                ],
            }

        return {
            "nodes": [
                node("norm", "RmsNorm", [("x", 0), ("gamma", 0)]),
                node("scale", "Cast", [("norm", 1)]),
                node("normalized", "Mul", [("x", 0), ("scale", 0)]),
                node("y", "Mul", [("normalized", 0), ("gamma", 0)]),
                node("output", "NetOutput", [("y", 0)]),
            ]
        }

    def test_t1_requires_the_rstd_rounding_chain(self):
        graph = self.rounding_graph()
        audit_matrix.check_statistics_removed(graph, low_precision=True)
        graph["nodes"][1]["inputs"][0]["from_port"] = 0
        with self.assertRaisesRegex(AssertionError, "must use rstd"):
            audit_matrix.check_statistics_removed(graph, low_precision=True)

    def test_t1_cannot_bypass_gamma_or_output_rounding(self):
        for index in (3, 4):
            graph = self.rounding_graph()
            graph["nodes"][index]["inputs"][0]["from_node"] = "norm"
            with self.subTest(index=index), self.assertRaises(AssertionError):
                audit_matrix.check_statistics_removed(graph, low_precision=True)

    def test_t1_does_not_hide_surviving_statistics(self):
        graph = self.rounding_graph()
        graph["nodes"].append({"id": "mean", "op_type": "ge:ReduceMean", "inputs": []})
        with self.assertRaisesRegex(AssertionError, "statistical chain survived"):
            audit_matrix.check_statistics_removed(graph, low_precision=True)

    @staticmethod
    def residual_graph(source="cast", port=0):
        return {
            "nodes": [
                {"id": "norm", "op_type": "ge:RmsNorm", "inputs": []},
                {
                    "id": "cast",
                    "op_type": "ge:Cast",
                    "inputs": [{"from_node": "norm", "from_port": 0}],
                },
                {"id": "residual", "op_type": "ge:Data", "inputs": []},
                {
                    "id": "add",
                    "op_type": "ge:Add",
                    "inputs": [
                        {"from_node": source, "from_port": port},
                        {"from_node": "residual", "from_port": 0},
                    ],
                },
            ]
        }

    def test_residual_add_is_kept_outside_the_fused_chain(self):
        audit_matrix.check_statistics_removed(self.residual_graph(), residual=True)
        with self.assertRaisesRegex(AssertionError, "unexpected Add"):
            audit_matrix.check_statistics_removed(self.residual_graph())

    def test_unrelated_add_or_rstd_is_not_an_output_residual(self):
        for source, port in (("residual", 0), ("norm", 1)):
            with (
                self.subTest(source=source, port=port),
                self.assertRaisesRegex(AssertionError, "disconnected"),
            ):
                audit_matrix.check_statistics_removed(
                    self.residual_graph(source, port), residual=True
                )

    def test_residual_does_not_hide_surviving_statistics(self):
        graph = self.residual_graph()
        graph["nodes"].append({"id": "mean", "op_type": "ge:ReduceMean", "inputs": []})
        with self.assertRaisesRegex(AssertionError, "statistical chain survived"):
            audit_matrix.check_statistics_removed(graph, residual=True)

    @staticmethod
    def normalized_without_shapes(path):
        model = ModelProto()
        text_format.Parse(path.read_text(), model)
        return {
            "nodes": [
                {
                    "name": node.name,
                    "op_type": node.op_type,
                    "inputs": [{} for _ in node.input],
                    "shape": {},
                    "dtype": {"input:0": "DT_FLOAT"},
                    "format": {"input:0": {"storage": "ND", "origin": "ND"}},
                }
                for node in model.graph.node
            ]
        }

    def normalize(self, model, integrity=None):
        evidence = mock.Mock()
        evidence._load_graph.side_effect = self.normalized_without_shapes
        evidence._graph_integrity.side_effect = integrity or (lambda graph: [])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "graph.pbtxt"
            path.write_text(text_format.MessageToString(model))
            return audit_matrix.normalize(path, evidence)

    def test_explicit_empty_shape_is_a_scalar_output(self):
        model = ModelProto()
        node = model.graph.node.add(name="out", op_type="ge:NetOutput")
        node.input.append("constant:0")
        node.attribute.add(name="input_desc_shape:0", type=AttributeProto.INTS)
        graph = self.normalize(model)
        self.assertEqual(audit_matrix.signature(graph)[0]["shape"], [])

    def test_missing_shape_is_not_guessed_to_be_scalar(self):
        model = ModelProto()
        node = model.graph.node.add(name="out", op_type="ge:NetOutput")
        node.input.append("constant:0")
        with self.assertRaises(KeyError):
            audit_matrix.signature(self.normalize(model))

    @staticmethod
    def nested_graph():
        model = ModelProto()
        container = model.graph.node.add(name="dynamic", op_type="subgraph")
        child = container.attribute.add(name="body", type=AttributeProto.GRAPH).g
        child.node.add(name="rms", op_type="ge:RmsNorm")
        return model

    def test_operator_count_includes_dynamic_subgraphs(self):
        graph = self.normalize(self.nested_graph())
        self.assertEqual(audit_matrix.operator_types(graph)["ge:RmsNorm"], 1)

    def test_invalid_subgraph_edges_fail_the_audit(self):
        with self.assertRaisesRegex(AssertionError, "invalid data/control edge"):
            self.normalize(self.nested_graph(), [[], ["dangling child edge"]])


if __name__ == "__main__":
    unittest.main()
