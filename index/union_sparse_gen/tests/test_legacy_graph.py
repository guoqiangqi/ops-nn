# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compare old/new GE outputs, allowing only documented shape/padding changes."""
import argparse
import itertools
import json
from pathlib import Path

import torch
from test_legacy_equivalence import FAMILIES, present, digest
from test_graph_and_aclnn import Graph, base_spec, make_inputs, padded_reference, shapes
from executor_union_sparse_gen import geometry

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--version', choices=('baseline', 'latest'), required=True)
    p.add_argument('--run', required=True)
    args = p.parse_args()
    root = Path(args.run)
    root.mkdir(parents=True, exist_ok=True)
    torch.npu.set_device(0)
    graph = Graph()
    rows = []
    (root/(args.version+'_graph.jsonl')).write_text('')
    for i, (qf, kf, mask, capacity_change) in enumerate(itertools.product(FAMILIES, FAMILIES, (0, 1), (False, True))):
        s = base_spec(128, present(qf, kf))
        s.update(mask_type=mask)
        if capacity_change:
            s.update(heads=1, top_k=1, q_storage=[3], q_used=[3], kv_storage=[2177], kv_used=[2177],
                     max_q_seqlen=-1 if s['presence'][0] else 3)
        inputs, qo, eq, ek = make_inputs(s)
        if capacity_change:
            inputs[0][0, :, 0] = torch.tensor([0,17,17],dtype=torch.int32)
            inputs[1].fill_(1)
        _, g, logical = geometry(s, eq, ek)
        old_u = min(8*s['top_k'], logical)
        u = old_u if args.version == 'baseline' else logical
        expected = padded_reference(s, inputs, qo, eq, ek, g, u)
        graph.compile(i, s, g, logical, expected)
        actual = graph.run(i, inputs, shapes(s['heads'],g,u,128))
        exact = [torch.equal(a,b) for a,b in zip(actual,expected)]
        # Compare the complete old-sized tensor region; any new capacity is padding.
        common = (actual[0][:,:,:old_u], actual[1], actual[2][:,:,:old_u*128])
        row = dict(id=i, q=qf, kv=kf, mask=mask, capacity_change=capacity_change,
                   input_sha=digest(inputs), shape=[list(t.shape) for t in actual],
                   common_sha=digest(common), output_sha=digest(actual), exact=exact)
        assert all(exact), row
        rows.append(row)
        with (root/(args.version+'_graph.jsonl')).open('a') as f:
            f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
        assert graph.lib.UsgGraphRemove(i) == 0
    # With zero effective Q the new metadata-only default G includes empty padding.
    for mask in (0, 1):
        s = base_spec(128, (True, True, True, True))
        s.update(heads=1, top_k=1, mask_type=mask, q_storage=[3,5], q_used=[0,0],
                 kv_storage=[129,257], kv_used=[129,257])
        inputs, qo, eq, ek = make_inputs(s)
        g = 0 if args.version == 'baseline' else 2
        expected = padded_reference(s, inputs, qo, eq, ek, g, 3)
        graph.compile(36+mask, s, 0, 3, expected)
        actual = graph.run(36+mask, inputs, shapes(1,g,3,128))
        assert all(torch.equal(a,b) for a,b in zip(actual,expected))
        row = dict(id=36+mask, mask=mask, input_sha=digest(inputs),
                   shape=[list(t.shape) for t in actual], exact=[True]*3,
                   common_sha=digest([t[:, :0] for t in actual]), all_padding=True)
        rows.append(row)
        with (root/(args.version+'_graph.jsonl')).open('a') as f:
            f.write(json.dumps(row)+'\n')
        assert graph.lib.UsgGraphRemove(36+mask) == 0
    assert graph.lib.UsgGraphFinalize() == 0
    print(json.dumps(dict(version=args.version,graph_passed=len(rows))),flush=True)


if __name__ == "__main__":
    main()
