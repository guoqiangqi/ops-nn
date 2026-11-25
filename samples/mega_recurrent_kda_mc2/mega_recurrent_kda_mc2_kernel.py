# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.

"""TP8 producer using MegaKDA's S4/S8 calculation and the MC2 publication layout."""

import cannbotdsl
from cannbotdsl import PIPE, TensorSpec, dtypes
from cannbotdsl.lang.constexpr import const_expr
from cannbotdsl.lang.host import host
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.ops.arch import get_block_idx
from cannbotdsl.ops.scalar import cube_store_bypass
from cannbotdsl.ops.sync import (
    cube_busy_wait,
    cube_sync_block_arrive,
    cube_sync_block_wait,
    global_sync_all,
)
if __package__:
    from .mega_recurrent_kda_mc2_compute import (
        _MX_FORMATS, _mxfp8_specification, _optimized_specification, _tp8_s4_optimized_specification,
        implementation,
    )
    from .mega_recurrent_kda_mc2_common import (
        D, HIDDEN_SIZE, ReplayPool, S4_SEQUENCE_LENGTH, S8_SEQUENCE_LENGTH, TP8_HEADS, TP8_TP_DEGREE,
        _CheckpointPool, _ConvPool, _MXQKVWeight, _QKWorkspace,
    )
    from .mega_recurrent_kda_mc2_schedule import (
        HEAD_STREAM_MIN_ROWS, HEAD_STREAM_ROWS, S4ParallelSchedule, S4ShortRowConcurrentProjection, S4TP8Stage, TP8S8Dispatch,
        _tp8_plan, _tp8_plan_s4, _tp8_prefer_streamed_main,
    )
else:
    from mega_recurrent_kda_mc2_compute import (
        _MX_FORMATS, _mxfp8_specification, _optimized_specification, _tp8_s4_optimized_specification,
        implementation,
    )
    from mega_recurrent_kda_mc2_common import (
        D, HIDDEN_SIZE, ReplayPool, S4_SEQUENCE_LENGTH, S8_SEQUENCE_LENGTH, TP8_HEADS, TP8_TP_DEGREE,
        _CheckpointPool, _ConvPool, _MXQKVWeight, _QKWorkspace,
    )
    from mega_recurrent_kda_mc2_schedule import (
        HEAD_STREAM_MIN_ROWS, HEAD_STREAM_ROWS, S4ParallelSchedule, S4ShortRowConcurrentProjection, S4TP8Stage, TP8S8Dispatch,
        _tp8_plan, _tp8_plan_s4, _tp8_prefer_streamed_main,
    )


class _CCUPublication:
    def __init__(self, flags):
        self.flags = flags

    @jit
    def publish(self, chunk):
        # All AICs must finish their FixPipe shard before AIC0 signals CCU.
        cube_sync_block_arrive(PIPE.FIXPIPE, 14, mode=0)
        cube_sync_block_wait(PIPE.S, 14, mode=0)
        if get_block_idx() == 0:
            cube_store_bypass(self.flags.ptr((chunk, 0)), 1)


class TP8MC2Producer:
    """Keep one MIX kernel and write the CCU-registered source by destination."""

    def __init__(self, sequence, fp8_type=None):
        self.sequence = sequence
        self.fp8_type = fp8_type
        if sequence == S8_SEQUENCE_LENGTH:
            self.stage = TP8S8Dispatch(TP8_HEADS)
        else:
            self.stage = S4TP8Stage()
            self.parallel = S4ParallelSchedule()
            self.short = S4ShortRowConcurrentProjection()

    @kernel(profile=cannbotdsl.ProfileSpec(
        name='mega_recurrent_kda_mc2_tp8',
        op_type='MegaRecurrentKDAMC2',
        inputs=('x', 'wqkv', 'wa', 'wb', 'wbeta', 'wz', 'gamma', 'wo', 'alog',
                'bias', 'checkpoint', 'indices', 'accepted', 'wc'),
        outputs=('out',),
        inouts=('conv', 'replay_u', 'replay_k', 'replay_decay'),
    ))
    def device(self, out, q, k, v, decay, gate, beta, fa, norm, x,
        wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, checkpoint, conv,
        indices, accepted, wc, replay_u, replay_k, replay_decay,
        checkpoint_stride0, conv_stride0, conv_length, u_stride0, k_stride0, decay_stride0,
        record_s, scale, lower, eps, main_rows, width, policy, selector, auxiliary_rows, publish_rows,
        raw_beta, packed_gated, flags, done, mx_scale=0):
        if get_block_idx() == 0:
            cube_store_bypass(done.ptr((0,)), 0)
        if const_expr(self.sequence == S8_SEQUENCE_LENGTH):
            norms = norm[D * D:,].view((q.shape[1] // D, q.shape[0] // self.sequence, 16))
            q = _QKWorkspace(q, norms, 0, 0, self.sequence, 0)
            k = _QKWorkspace(k, norms, 0, 0, self.sequence, 8)
            norm = norm[0:D * D,].view((D, D))
        else:
            out = out.view((out.shape[0] * out.shape[1], HIDDEN_SIZE))
            x = x.view((x.shape[0] * x.shape[1], HIDDEN_SIZE))
        if const_expr(self.fp8_type is not None):
            wqkv = _MXQKVWeight(wqkv, mx_scale, self.fp8_type)
        initial = _CheckpointPool(checkpoint, indices, checkpoint_stride0)
        conv = _ConvPool(conv, conv_stride0, conv_length, 3 * TP8_HEADS * D)
        u = ReplayPool(replay_u, indices, u_stride0, TP8_HEADS, record_s)
        rk = ReplayPool(replay_k, indices, k_stride0, TP8_HEADS, record_s)
        rd = ReplayPool(replay_decay, indices, decay_stride0, TP8_HEADS, record_s)
        publication = _CCUPublication(flags)
        if const_expr(self.sequence == S8_SEQUENCE_LENGTH):
            self.stage.execute(out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb,
                wbeta, wz, gamma, wo, alog, bias, initial, u, rk, rd, conv, indices, accepted, wc,
                scale, lower, eps, main_rows, width, policy, selector,
                packed_gated=packed_gated, publication=publication, mc2_publish_rows=publish_rows)
        elif selector == 4:
            # Latest TP8 S4 B1..B4: retain the concurrent QKV/auxiliary producer.
            self.short.execute(out,q,k,v,decay,gate,beta,fa,x,wqkv,wz,wa,wb,wbeta,
                gamma,wo,alog,bias,initial,u,rk,rd,conv,indices,accepted,wc,scale,lower,eps,
                packed_gated=packed_gated,publication=publication)
        elif selector == 1:
            # The B1/B2 S4 path uses raw BF16 beta and its full-row projection.
            self.parallel.execute(out,q,k,v,decay,gate,raw_beta,fa,norm,x,wqkv,wa,wb,
                wbeta,wz,gamma,wo,alog,bias,initial,u,rk,rd,conv,indices,accepted,wc,scale,lower,eps,
                main_rows,width,policy,main_rows,packed_gated=packed_gated,publication=publication)
        else:
            self.stage.execute(out,q,k,v,decay,gate,beta,fa,x,wqkv,wz,wa,wb,wbeta,
                gamma,wo,alog,bias,initial,u,rk,rd,conv,indices,accepted,wc,scale,lower,eps,
                main_rows,width,policy,auxiliary_rows,publish_rows,
                packed_gated=packed_gated,publication=publication)
        global_sync_all()
        if get_block_idx() == 0:
            # CCU finish joins local reduction and all peers' source reads.
            cube_busy_wait(done[0], dtypes.int32(1))
            cube_busy_wait(done[2], dtypes.int32(0))
            for chunk in range(indices.shape[0] // TP8_TP_DEGREE):
                cube_store_bypass(flags.ptr((chunk, 0)), 0)
        global_sync_all()

    @host
    def run(self, out, q, k, v, decay, gate, beta, fa, norm, x,
        wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, checkpoint, conv,
        indices, accepted, wc, replay_u, replay_k, replay_decay,
        checkpoint_stride0, conv_stride0, conv_length, u_stride0, k_stride0, decay_stride0,
        record_s, scale, lower, eps, main_rows, width, policy, selector, auxiliary_rows, publish_rows,
        raw_beta, packed_gated, flags, done, mx_scale=0):
        self.device[32](out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta,
            wz, gamma, wo, alog, bias, checkpoint, conv, indices, accepted, wc, replay_u,
            replay_k, replay_decay, checkpoint_stride0, conv_stride0, conv_length, u_stride0,
            k_stride0, decay_stride0, record_s, scale, lower, eps, main_rows, width, policy, selector,
            auxiliary_rows, publish_rows, raw_beta, packed_gated, flags, done, mx_scale)


def publication_rows(sequence, mb):
    """Return the number of producer rows covered by each readiness word."""
    chunk_rows = TP8_TP_DEGREE * sequence
    if sequence == S8_SEQUENCE_LENGTH:
        if mb in (3, 4, 6, 7):
            return chunk_rows
        rows = mb * chunk_rows
        plan = _tp8_plan(mb, TP8_TP_DEGREE, 32)
        if rows % HEAD_STREAM_ROWS == 0 and (rows >= HEAD_STREAM_MIN_ROWS or
                _tp8_prefer_streamed_main(rows, TP8_HEADS, 32, plan['main_m'], plan['main_n'])):
            return HEAD_STREAM_ROWS
        return chunk_rows
    plan = _tp8_plan_s4(mb, TP8_TP_DEGREE, 32)
    if plan['template'] == 1:
        return plan['main_rows']
    return 128 if mb * chunk_rows <= 256 else plan['publish_rows']


def compile_tp8_producer(sequence, qkv_dtype=None):
    specification = _optimized_specification(sequence, TP8_HEADS, TP8_TP_DEGREE)
    if sequence == S4_SEQUENCE_LENGTH:
        specification = _tp8_s4_optimized_specification(specification)
    logical_batch = specification[21].shape[0]
    packed_gated = TensorSpec(specification[1].shape, dtypes.bfloat16)
    flags = TensorSpec((logical_batch // TP8_TP_DEGREE, 16), dtypes.int32)
    done = TensorSpec((16,), dtypes.int32)
    geometry = (dtypes.int64,) * 6
    raw_beta = TensorSpec(specification[6].shape, dtypes.bfloat16)
    spec = (*specification[:-5], *geometry, raw_beta, packed_gated, flags, done)
    if qkv_dtype is not None:
        spec = _mxfp8_specification(spec, TP8_HEADS)
    fp8_type = None if qkv_dtype is None else _MX_FORMATS[qkv_dtype]
    return cannbotdsl.compile(TP8MC2Producer(sequence, fp8_type).run, *spec)


def prepare_tp8_producer(arguments, source, packed_gated, flags, done, workspaces):
    batch, sequence = arguments['hidden_states'].shape[:2]
    launch, geometry, _, tail, _ = implementation(TP8_HEADS).prepare_optimized(
        arguments, batch, sequence, 32, out=source, workspaces=workspaces)
    if sequence == S4_SEQUENCE_LENGTH:
        raw_beta, *tail = tail
    else:
        geometry += (0, publication_rows(sequence, batch // TP8_TP_DEGREE))
        raw_beta = launch[6]
    return (*launch, *geometry, raw_beta, packed_gated, flags, done, *tail)
