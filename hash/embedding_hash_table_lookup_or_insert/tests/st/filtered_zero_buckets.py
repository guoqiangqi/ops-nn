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
from ge.es import GraphBuilder
from ge.ge_global import GeApi
from ge.graph.tensor import Tensor
from ge.graph.types import DataType, Format
from ge.session import Session
from es_nn import EmbeddingHashTableLookupOrInsert


class FilteredZeroBuckets(unittest.TestCase):
    def test_default_values(self):
        self.assertEqual(acl.init(), 0)
        self.addCleanup(acl.finalize)
        self.assertEqual(acl.rt.set_device(0), 0)
        self.addCleanup(acl.rt.reset_device, 0)
        GeApi.ge_initialize({"ge.exec.deviceId": "0"})
        self.addCleanup(GeApi.ge_finalize)

        # Keep a valid handle and backing storage, and detect any writes to either.
        size = 128
        handle, ret = acl.rt.malloc(size, 0)
        self.assertEqual(ret, 0)
        self.addCleanup(acl.rt.free, handle)
        initial = struct.pack("<Q", handle + 64).ljust(size, b"\0")
        self.assertEqual(
            acl.rt.memcpy(handle, size, acl.util.bytes_to_ptr(initial), size, 1), 0
        )

        session = Session()
        for graph_id, (capacity, dim, count) in enumerate(
            [(0, 2, 1), (-1, 7, 5), (0, 33, 517)], start=1
        ):
            with self.subTest(bucket_size=capacity, dim=dim, count=count):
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
                session.add_graph(graph_id, graph.build_and_reset())
                try:
                    inputs = [
                        Tensor(
                            data,
                            data_type=DataType.DT_INT64,
                            format=Format.FORMAT_ND,
                            shape=[len(data)],
                        )
                        for data in ([handle], [-1] * count)
                    ]
                    (out,) = session.run_graph(graph_id, inputs)
                    self.assertEqual(list(out.shape), [count, dim])
                    self.assertEqual(out.data_type, DataType.DT_FLOAT)
                    self.assertEqual(out.get_data(), [[3.5] * dim] * count)
                    snapshot = ctypes.create_string_buffer(size)
                    self.assertEqual(
                        acl.rt.memcpy(
                            ctypes.addressof(snapshot), size, handle, size, 2
                        ),
                        0,
                    )
                    self.assertEqual(snapshot.raw, initial)
                finally:
                    session.remove_graph(graph_id)


if __name__ == "__main__":
    unittest.main()
