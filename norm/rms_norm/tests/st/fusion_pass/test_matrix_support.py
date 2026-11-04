# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU regressions for matrix input contracts and compiler-child cleanup."""

import signal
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


class MatrixSupportTest(unittest.TestCase):
    def tearDown(self):
        matrix._STATE = None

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
        matrix._STATE = process, None, None
        with mock.patch.object(matrix.os, "killpg") as terminate:
            matrix.shutdown()
        terminate.assert_called_once_with(process.pid, signal.SIGTERM)
        self.assertIsNone(matrix._STATE)

    def test_unresponsive_group_is_killed_after_termination_timeout(self):
        process = mock.Mock(pid=123456789)
        process.poll.return_value = None
        process.wait.side_effect = [
            subprocess.TimeoutExpired("runner", 45),
            subprocess.TimeoutExpired("runner", 5),
            0,
        ]
        matrix._STATE = process, None, None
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
