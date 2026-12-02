#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Device regression for returning default values without looking up a bucket."""

import ctypes
import struct
import unittest

import acl
from ge.error import GeError
from ge.es import GraphBuilder
from ge.ge_global import GeApi
from ge.graph.tensor import Tensor
from ge.graph.types import DataType, Format
from ge.session import Session
from es_nn import EmbeddingHashTableLookupOrInsert


class FilteredZeroBuckets(unittest.TestCase):
    def setUp(self):
        self.assertEqual(acl.init(), 0)
        self.addCleanup(acl.finalize)
        self.assertEqual(acl.rt.set_device(0), 0)
        self.addCleanup(acl.rt.reset_device, 0)
        GeApi.ge_initialize({"ge.exec.deviceId": "0"})
        self.addCleanup(GeApi.ge_finalize)

        # The handle and its backing storage share one allocation.
        size = 128
        self.handle, ret = acl.rt.malloc(size, 0)
        self.assertEqual(ret, 0)
        self.addCleanup(acl.rt.free, self.handle)
        self.initial = struct.pack("<Q", self.handle + 64).ljust(size, b"\0")
        self.assertEqual(
            acl.rt.memcpy(
                self.handle, size, acl.util.bytes_to_ptr(self.initial), size, 1
            ),
            0,
        )
        self.session = Session()
        self.addCleanup(delattr, self, "session")

    def add_graph(self, graph_id, capacity, dim):
        graph = GraphBuilder()
        table = graph.create_input(0, data_type=DataType.DT_INT64, shape=[1])
        keys = graph.create_input(1, data_type=DataType.DT_INT64, shape=[-1])
        values = EmbeddingHashTableLookupOrInsert(
            table,
            keys,
            bucket_size=capacity,
            embedding_dim=dim,
            filter_key_flag=True,
            filter_key=-1,
            default_key_or_value=False,
            default_value=3.5,
        )
        graph.set_graph_output(values, 0)
        self.session.add_graph(graph_id, graph.build_and_reset())
        self.addCleanup(self.session.remove_graph, graph_id)

    def run_keys(self, graph_id, keys):
        inputs = [
            Tensor(
                data,
                data_type=DataType.DT_INT64,
                format=Format.FORMAT_ND,
                shape=[len(data)],
            )
            for data in ([self.handle], keys)
        ]
        (out,) = self.session.run_graph(graph_id, inputs)
        return out

    def test_default_values(self):
        for graph_id, (capacity, dim, count) in enumerate(
            [(0, 2, 1), (-1, 7, 5), (0, 33, 517)], start=1
        ):
            with self.subTest(bucket_size=capacity, dim=dim, count=count):
                self.add_graph(graph_id, capacity, dim)
                out = self.run_keys(graph_id, [-1] * count)
                self.assertEqual(list(out.shape), [count, dim])
                self.assertEqual(out.data_type, DataType.DT_FLOAT)
                self.assertEqual(out.get_data(), [[3.5] * dim] * count)
                size = len(self.initial)
                snapshot = ctypes.create_string_buffer(size)
                self.assertEqual(
                    acl.rt.memcpy(
                        ctypes.addressof(snapshot), size, self.handle, size, 2
                    ),
                    0,
                )
                self.assertEqual(snapshot.raw, self.initial)

    def test_mixed_keys(self):
        self.add_graph(1, 0, 2)
        self.assertEqual(self.run_keys(1, [-1, -1]).get_data(), [[3.5, 3.5]] * 2)
        with self.assertRaisesRegex(
            GeError, r"(?is)RunGraph failed.*vector core exception"
        ):
            self.run_keys(1, [-1, 43])


if __name__ == "__main__":
    unittest.main()
