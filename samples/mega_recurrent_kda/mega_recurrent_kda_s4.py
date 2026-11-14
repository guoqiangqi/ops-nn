from cannbotdsl.tensor import from_tensor as reinterpret
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""TP8 S4 schedules adapted from the validated 0.7.1 v2 implementation.

The PA checkpoint/replay accessors and FP32 replay-U arithmetic come from the
current operator. Only task ordering, transfers and output publication change.
"""
from cannbotdsl import MemLoc, dtypes, make_layout
from cannbotdsl.buffer import Buffer
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.constexpr import const_expr
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id
from cannbotdsl.ops.memcpy import mem_copy, copy_options
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.sync import cube_sync_all, vec_sync_all, global_sync_all, onchip_rewind
from cannbotdsl.tensor import ceil_div, tile_slice, make_tiler
if __package__:
    from .mega_recurrent_kda_common import Schedule, _QKWorkspace, _qk_data, _qk_tile, _qk_view
    from .mega_recurrent_kda_frontend import (ProjectionScheduleOperationsFrontendOperations,
        N384ProjectionStage, N256ProjectionStage, ConvSiluStage, ProjectionStage,
        S4ProjectionStage, S4LowRankStage)
    from .mega_recurrent_kda_backend import (RecurrentStage, OutputGateStage, OutputProjectionStage,
        prefetch_recurrent_item, prefetch_checkpoint_state, run_recurrent_wave,
        publish_vector_grid_to_cube)
else:
    from mega_recurrent_kda_common import Schedule, _QKWorkspace, _qk_data, _qk_tile, _qk_view
    from mega_recurrent_kda_frontend import (ProjectionScheduleOperationsFrontendOperations,
        N384ProjectionStage, N256ProjectionStage, ConvSiluStage, ProjectionStage,
        S4ProjectionStage, S4LowRankStage)
    from mega_recurrent_kda_backend import (RecurrentStage, OutputGateStage, OutputProjectionStage,
        prefetch_recurrent_item, prefetch_checkpoint_state, run_recurrent_wave,
        publish_vector_grid_to_cube)

class S4RecurrentStage(RecurrentStage):
    def __init__(self, state_buffer_depth=1, preactivated_beta=False, precomputed_qk_norms=False):
        super().__init__(128, 12, Schedule(), state_buffer_depth=state_buffer_depth, preactivated_beta=preactivated_beta, precomputed_qk_norms=precomputed_qk_norms)

class S4Projection(ProjectionScheduleOperationsFrontendOperations):
    def __init__(self, heads, width, qkv_only=False):
        self.heads = heads
        self.num_heads = heads
        self.seq_len = 4
        self.width = width
        self.qkv_only = bool(qkv_only)
        self.row_capacity = 128 if width == 384 else 256

    @jit
    def main384(
        self,
        q,
        k,
        v,
        gate,
        x,
        wqkv,
        wz,
        conv,
        indices,
        accepted,
        wc,
        logical_rows,
        policy,
    ):
        self.main_rows = logical_rows
        self.main_policy = policy
        groups = x.shape[0] // logical_rows
        subblock = get_subblock_id()
        batches = logical_rows // 8
        for task in range(
            get_block_idx(),
            groups * (self.heads if self.qkv_only else 4 * self.heads // 3),
            get_block_num(),
        ):
            macro = task // groups
            group = task % groups
            onchip_rewind(reset_sync_id=True)
            projection = N384ProjectionStage(logical_rows, 0, 0)
            projection.weight_l2_cache_ctl = policy
            convolution = ConvSiluStage(4, logical_rows // 2, 64)
            history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((144 * 128,))).view(3 * batches * 3, 128)
            if macro < self.heads:
                projection.matmul_hidden3(x, wqkv, group, macro, 56)
            else:
                projection.matmul_hidden3(x, wz, group, macro - self.heads, 56)
            self._consume_n384_triplet(
                projection,
                convolution,
                history,
                q,
                k,
                v,
                gate,
                conv,
                indices,
                accepted,
                wc,
                group,
                macro,
                group * (logical_rows // 4) + subblock * batches,
                batches,
                subblock,
            )

    @jit
    def execute(
        self, q, k, v, gate, x, wqkv, wz, conv, indices, accepted, wc, policy, tile_m
    ):
        rows = x.shape[0]
        full = rows // tile_m * tile_m
        if full > 0:
            self.main(
                _qk_view(q, 0, full, 0, _qk_data(q).shape[1]),
                _qk_view(k, 0, full, 0, _qk_data(k).shape[1]),
                v[0:full, None],
                gate[0:full, None],
                x[0:full, None],
                wqkv,
                wz,
                conv,
                indices[0 : full // 4,],
                accepted[0 : full // 4,],
                wc,
                tile_m,
                policy,
            )
        if rows > full:
            global_sync_all()
            onchip_rewind(reset_sync_id=True)
            self.main(
                _qk_view(q, full, rows, 0, _qk_data(q).shape[1]),
                _qk_view(k, full, rows, 0, _qk_data(k).shape[1]),
                v[full:rows, None],
                gate[full:rows, None],
                x[full:rows, None],
                wqkv,
                wz,
                conv,
                indices[full // 4 : rows // 4,],
                accepted[full // 4 : rows // 4,],
                wc,
                rows - full,
                policy,
            )
        # Auxiliary Cube work can overlap the final Conv Vector publications.
        # The frontend completion barrier still precedes every consumer.
        if get_block_num() == 32:
            cube_sync_all()
        else:
            global_sync_all()
        onchip_rewind(reset_sync_id=True)

    @jit
    def main(
        self,
        q,
        k,
        v,
        gate,
        x,
        wqkv,
        wz,
        conv,
        indices,
        accepted,
        wc,
        logical_rows,
        policy,
    ):
        if const_expr(self.width == 384):
            self.main384(
                q,
                k,
                v,
                gate,
                x,
                wqkv,
                wz,
                conv,
                indices,
                accepted,
                wc,
                logical_rows,
                policy,
            )
        else:
            self.main_rows = logical_rows
            self.main_policy = policy
            groups = ceil_div(x.shape[0], logical_rows)
            subblock = get_subblock_id()
            batches = logical_rows // 8
            for task in range(
                get_block_idx(), groups * 2 * self.heads, get_block_num()
            ):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = N256ProjectionStage(logical_rows, True)
                projection.weight_l2_cache_ctl = policy
                convolution = ConvSiluStage(4, logical_rows // 2, 128)
                history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((288 * 128,))).view(2 * batches * 3, 128)
                batch_base = group * (logical_rows // 4) + subblock * batches
                if macro < 3 * self.heads // 2:
                    projection.matmul_hidden2(x, wqkv, group, macro)
                else:
                    projection.matmul_hidden2(x, wz, group, macro - 3 * self.heads // 2)
                h0 = history[0 : batches * 3, 0:128]
                h1 = history[batches * 3 : 2 * batches * 3, 0:128]
                self._prefetch_n256_panel(
                    convolution,
                    h0,
                    conv,
                    indices,
                    accepted,
                    wc,
                    macro,
                    batch_base,
                    batches,
                    0,
                )
                self._prefetch_n256_panel(
                    convolution,
                    h1,
                    conv,
                    indices,
                    accepted,
                    wc,
                    macro,
                    batch_base,
                    batches,
                    1,
                )
                vec_sync_all()
                projection.acquire_result0()
                self._consume_n384_panel(
                    projection,
                    convolution,
                    h0,
                    tile_slice(convolution.weight, (4, 128), (0, 0)),
                    q,
                    k,
                    v,
                    gate,
                    conv,
                    indices,
                    group,
                    0,
                    batch_base,
                    batches,
                    subblock,
                    macro * 2,
                )
                projection.acquire_result1()
                self._consume_n384_panel(
                    projection,
                    convolution,
                    h1,
                    tile_slice(convolution.weight, (4, 128), (1, 0)),
                    q,
                    k,
                    v,
                    gate,
                    conv,
                    indices,
                    group,
                    0,
                    batch_base,
                    batches,
                    subblock,
                    macro * 2 + 1,
                )

class S4BetaK256(ProjectionStage):
    """Keep the full NZ beta allocation resident; use the reference K256/K128 walk."""
    def __init__(self, rows, width):
        super().__init__(rows,0,0,tile_width=width,row_capacity=64)
        # S4Auxiliary drains Cube and Vector after each publication.
        self.drain_beta_copy = False

    @jit
    def matmul_hidden(self,hidden,weight,column,k_tiles):
        c = reinterpret(self.l0c.next_write(), layout=make_layout(self.l0c_shape), data_format='nz')
        resident = Buffer(MemLoc.L1,weight.dtype,weight.layout,physical_layout=weight.physical_layout)
        mem_copy(resident,weight)
        for kc in range(28):
            a = reinterpret(self.a_l1.next_write(), layout=make_layout(self.a_l1_shape), data_format='nz')
            mem_copy(a,tile_slice(hidden,make_tiler((self.row_count,256),alignment=(16,16)),(0,kc)))
            for ks in range(2):
                la = reinterpret(self.l0a.next_write(), layout=make_layout(self.l0a_shape), data_format='nz')
                lb = self.l0b.next_write()
                mem_copy(la,tile_slice(a,(64,128),(0,ks))[0:self.row_count,None])
                mem_copy(lb,tile_slice(resident,(self.tile_width,128),(0,kc*2+ks)))
                matmul(c,la,lb,init=kc==0 and ks==0)

class S4Auxiliary:
    def __init__(self, heads):
        self.heads = heads
        self.rotate = 0
        self.offset = 0

    @jit
    def execute_split(self, decay, beta, fa, x, wa, wb, wbeta, ma):
        rows = x.shape[0]
        groups = ceil_div(rows, ma)
        width = 32 if const_expr(self.heads == 24) else 16
        rank = get_block_idx()
        owners = get_block_num() // 2
        if self.rotate != 0:
            rank = (rank - self.offset + get_block_num()) % get_block_num()
            if groups < owners:
                owners = groups
        if rank < owners:
            for group in range(rank, groups, owners):
                valid = rows - group * ma
                if valid > ma:
                    valid = ma
                onchip_rewind(reset_sync_id=True)
                stage = S4BetaK256(
                    valid, width
                )
                stage.project_to_gm(
                    x[group * ma : group * ma + valid, None],
                    wbeta,
                    beta[group * ma : group * ma + valid, None],
                    0,
                    56,
                )
                cube_sync_all()
                vec_sync_all()
        else:
            for group in range(rank - owners, groups, owners):
                valid = rows - group * ma
                if valid > ma:
                    valid = ma
                onchip_rewind(reset_sync_id=True)
                stage = S4ProjectionStage(valid)
                stage.project_to_gm(
                    x[group * ma : group * ma + valid, None],
                    wa,
                    fa[group * ma : group * ma + valid, None],
                    0,
                    56,
                )
                cube_sync_all()
                vec_sync_all()
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        for task in range(get_block_idx(), groups * self.heads, get_block_num()):
            group = task // self.heads
            head = task % self.heads
            valid = rows - group * ma
            if valid > ma:
                valid = ma
            onchip_rewind(reset_sync_id=True)
            stage = S4ProjectionStage(valid)
            a = reinterpret(RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128 * 128,)), depth=1, data_format='nd').next_write(), layout=make_layout((valid, 128)), data_format='nz')
            b = Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((128,128)))
            mem_copy(a, fa[group * ma : group * ma + valid, None])
            mem_copy(b, tile_slice(wb, (128, 128), (head, 0)))
            stage.matmul_resident(a, b)
            stage.publish_result(
                tile_slice(
                    decay[group * ma : group * ma + valid, None],
                    make_tiler((valid, 128), alignment=(16, 16)),
                    (0, head),
                )
            )
            cube_sync_all()
            vec_sync_all()
        global_sync_all()
        onchip_rewind(reset_sync_id=True)

    @jit
    def execute(self, decay, beta, fa, x, wa, wb, wbeta, ma):
        if x.shape[0] == 160 and get_block_num() == 32:
            rows = x.shape[0]
            groups = ceil_div(rows,ma)
            rank = get_block_idx()
            if rank >= 24 and rank < 27:
                for group in range(rank-24,groups,3):
                    valid = min(ma,rows-group*ma)
                    onchip_rewind(reset_sync_id=True)
                    stage = S4BetaK256(valid,16)
                    stage.project_to_gm(x[group*ma:group*ma+valid,None],wbeta,
                        beta[group*ma:group*ma+valid,None],0,56)
                    cube_sync_all()
                    vec_sync_all()
            elif rank >= 27:
                for group in range(rank-27,groups,5):
                    valid = min(ma,rows-group*ma)
                    onchip_rewind(reset_sync_id=True)
                    stage = S4ProjectionStage(valid)
                    low_rank = S4LowRankStage(stage,self.heads)
                    low_rank.project(decay[group*ma:group*ma+valid,None],
                        x[group*ma:group*ma+valid,None],wa,wb,56,get_subblock_id())
                    cube_sync_all()
                    vec_sync_all()
            global_sync_all()
            onchip_rewind(reset_sync_id=True)
        else:
            self.execute_split(decay,beta,fa,x,wa,wb,wbeta,ma)

class S4PersistentOutput(OutputProjectionStage):
    def __init__(self, rows):
        super().__init__(256, rows, kc=256, row_capacity=rows, num_heads=12,
                         allow_tail=True, resident_weight=False, tiles_per_core=1)

    @jit
    def project(self,out,q,weight,heads,chunk):
        q = _qk_data(q)
        valid = out.shape[0]-chunk*self.row_count
        if valid > self.row_count:
            valid = self.row_count
        c = reinterpret(self.l0c.next_write(), layout=make_layout((valid, 256)), data_format='nz')
        for kc in range(6):
            a = reinterpret(self.a_l1.next_write(), layout=make_layout(self.a_l1_shape), data_format='nz')
            mem_copy(a[0:valid,None],_qk_view(q, chunk*self.row_count, chunk*self.row_count+valid, kc*256, (kc+1)*256),options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            b = self.b_l1.next_write()
            mem_copy(b,tile_slice(weight,(256,256),(get_block_idx(),kc)),options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
            for ks in range(4):
                la = reinterpret(self.l0a.next_write(), layout=make_layout((valid, 64)), data_format='nz')
                lb = self.l0b.next_write()
                mem_copy(la,tile_slice(a,(self.row_capacity,64),(0,ks))[0:valid,None])
                mem_copy(lb,tile_slice(b,(256,64),(0,ks)))
                matmul(c,la,lb,init=kc==0 and ks==0)
        for row in range(valid//16):
            mem_copy(tile_slice(out[chunk*self.row_count:chunk*self.row_count+valid,None],(16,256),(row,get_block_idx())),tile_slice(c,(16,256),(row,0)))

class S4HeadStreamOutput(OutputProjectionStage):
    def __init__(self):
        super().__init__(224,128,kc=256,row_capacity=128,num_heads=12,
                         allow_tail=True,resident_weight=False,tiles_per_core=1)
        self.accumulator = self.l0c.next_write()

    @jit
    def prefetch_panel(self,weight,panel):
        mem_copy(self.b_l1.next_write(),tile_slice(weight,(224,256),(get_block_idx(),panel)),options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))

    @jit
    def accumulate_panel(self,q,panel,chunk,valid):
        q = _qk_data(q)
        a = reinterpret(self.a_l1.next_write(), layout=make_layout(self.a_l1_shape), data_format='nz')
        mem_copy(a[0:valid,None],_qk_view(q, chunk*128, chunk*128+valid, panel*256, (panel+1)*256),options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
        b = self.b_l1.next_read()
        c = reinterpret(self.accumulator, layout=make_layout((valid, 224)), data_format='nz')
        for ks in range(4):
            la = reinterpret(self.l0a.next_write(), layout=make_layout((valid, 64)), data_format='nz')
            lb = self.l0b.next_write()
            mem_copy(la,tile_slice(a,(128,64),(0,ks))[0:valid,None])
            mem_copy(lb,tile_slice(b,(224,64),(0,ks)))
            matmul(c,la,lb,init=panel==0 and ks==0)

    @jit
    def finish(self,out,chunk,valid):
        c = reinterpret(self.accumulator, layout=make_layout((valid, 224)), data_format='nz')
        for row in range(valid//16):
            mem_copy(tile_slice(out[chunk*128:chunk*128+valid,None],(16,224),(row,get_block_idx())),tile_slice(c,(16,224),(row,0)))

@jit
def _s4_head_backend(
    out,
    q,
    k,
    v,
    decay,
    gate,
    beta,
    gamma,
    wo,
    alog,
    bias,
    initial,
    replay_u,
    replay_k,
    replay_decay,
    scale,
    lower,
    eps,
):
    """Runtime batch windows share the same six head-pair output panels."""
    onchip_rewind(reset_sync_id=True)
    recurrent = S4RecurrentStage(state_buffer_depth=2, preactivated_beta=beta.dtype == dtypes.float32, precomputed_qk_norms=isinstance(q, _QKWorkspace))
    recurrent.load_policy = dtypes.int32(4)
    output_gate = OutputGateStage()
    recurrent.load_gate_params(alog, bias)
    output_gate.load_gamma(gamma)
    output = S4HeadStreamOutput()
    first = get_block_idx() * 2 + get_subblock_id()
    batch_size = replay_decay.indices.shape[0]
    if first < batch_size * 12:
        prefetch_recurrent_item(
            recurrent,
            output_gate,
            q,
            k,
            v,
            decay,
            gate,
            beta,
            first,
            batch_size,
            4,
            12,
            128,
            nb_group_batch=32,
        )
        prefetch_checkpoint_state(
            recurrent,
            initial,
            replay_k,
            replay_decay,
            first,
            batch_size,
            4,
            12,
            128,
            nb_group_batch=32,
        )
    for chunk in range(ceil_div(batch_size, 32)):
        valid_batch = batch_size - chunk * 32
        if valid_batch > 32:
            valid_batch = 32
        valid_rows = valid_batch * 4
        total = valid_batch * 12
        output.prefetch_panel(wo, 0)
        for wave in range(ceil_div(total, 64)):
            local_item = wave * 64 + first
            item = chunk * 384 + local_item
            if local_item < total:
                run_recurrent_wave(
                    recurrent,
                    output_gate,
                    q,
                    k,
                    v,
                    decay,
                    gate,
                    beta,
                    initial,
                    replay_u,
                    replay_k,
                    replay_decay,
                    item,
                    item + 1,
                    batch_size,
                    4,
                    12,
                    128,
                    scale,
                    lower,
                    eps,
                    defer_final_snapshot=True,
                    first_inputs_prefetched=True,
                    first_state_prefetched=True,
                    next_item_stride=64,
                    nb_group_batch=32,
                    checkpoint_prefetched=True,
                )
            before = wave * 64
            after = (wave + 1) * 64
            if after > total:
                after = total
            panel_before = before // (valid_batch * 2)
            panel_after = after // (valid_batch * 2)
            if panel_after > panel_before:
                publish_vector_grid_to_cube(3, 4, ack_flag=5)
                for panel in range(panel_before, panel_after):
                    output.accumulate_panel(q, panel, chunk, valid_rows)
                    if panel + 1 < 6:
                        output.prefetch_panel(wo, panel + 1)
        output.finish(out, chunk, valid_rows)
        cube_sync_all()
        vec_sync_all()
    global_sync_all()

@jit
def _s4_prefetch_backend(out,q,k,v,decay,gate,beta,gamma,wo,alog,bias,initial,u,rk,rd,scale,lower,eps,publish_rows):
    onchip_rewind(reset_sync_id=True)
    recurrent = S4RecurrentStage(state_buffer_depth=2, preactivated_beta=beta.dtype == dtypes.float32, precomputed_qk_norms=isinstance(q, _QKWorkspace))
    recurrent.load_policy = dtypes.int32(4)
    output_gate = OutputGateStage()
    output = S4PersistentOutput(publish_rows)
    recurrent.load_gate_params(alog,bias)
    output_gate.load_gamma(gamma)
    first = 2*get_block_idx()+get_subblock_id()
    total = rd.indices.shape[0]*12
    group_tasks = publish_rows//4*12
    if first < total:
        prefetch_recurrent_item(recurrent,output_gate,q,k,v,decay,gate,beta,first,rd.indices.shape[0],4,12,128,nb_group_batch=publish_rows//4)
        prefetch_checkpoint_state(recurrent,initial,rk,rd,first,rd.indices.shape[0],4,12,128,nb_group_batch=publish_rows//4)
    for slot in range(ceil_div(total,64)):
        item = slot*64+first
        if item < total:
            run_recurrent_wave(recurrent,output_gate,q,k,v,decay,gate,beta,initial,u,rk,rd,item,item+1,rd.indices.shape[0],4,12,128,scale,lower,eps,defer_final_snapshot=True,first_inputs_prefetched=True,first_state_prefetched=True,next_item_stride=64,nb_group_batch=publish_rows//4,checkpoint_prefetched=True)
        before = slot*64
        after = (slot+1)*64
        if after > total:
            after = total
        ready_before = before//group_tasks
        ready_after = after//group_tasks
        if after == total:
            ready_after = ceil_div(after,group_tasks)
        if ready_after > ready_before:
            publish_vector_grid_to_cube(3,4,ack_flag=5)
            if get_block_idx() < 28:
                for chunk in range(ready_before,ready_after):
                    output.project(out,q,wo,12,chunk)
            cube_sync_all()
    global_sync_all()

class S4TP8Stage:
    def __init__(self):
        self.main384 = S4Projection(12,384)
        self.main256 = S4Projection(12,256)
        self.aux = S4Auxiliary(12)

    @jit
    def execute(self,out,q,k,v,decay,gate,beta,fa,x,wqkv,wz,wa,wb,wbeta,gamma,wo,alog,bias,initial,u,rk,rd,conv,indices,accepted,wc,scale,lower,eps,main_rows,width,policy,aux_rows,publish_rows):
        policy = dtypes.int32(policy)
        if width == 384:
            self.main384.main(q,k,v,gate,x,wqkv,wz,conv,indices,accepted,wc,main_rows,policy)
        else:
            self.main256.main(q,k,v,gate,x,wqkv,wz,conv,indices,accepted,wc,main_rows,policy)
        cube_sync_all()
        onchip_rewind(reset_sync_id=True)
        groups = x.shape[0]//main_rows
        if x.shape[0]%main_rows != 0:
            groups = 1
        tasks = groups*12
        if width == 256:
            tasks = groups*18
        self.aux.rotate = dtypes.int32(1)
        self.aux.offset = tasks%get_block_num()
        self.aux.execute(decay,beta,fa,x,wa,wb,wbeta,aux_rows)
        onchip_rewind(reset_sync_id=True)
        if x.shape[0] <= 256:
            _s4_head_backend(out,q,k,v,decay,gate,beta,gamma,wo,alog,bias,initial,u,rk,rd,scale,lower,eps)
        elif publish_rows == 256:
            _s4_prefetch_backend(out,q,k,v,decay,gate,beta,gamma,wo,alog,bias,initial,u,rk,rd,scale,lower,eps,256)
        else:
            _s4_prefetch_backend(out,q,k,v,decay,gate,beta,gamma,wo,alog,bias,initial,u,rk,rd,scale,lower,eps,128)
