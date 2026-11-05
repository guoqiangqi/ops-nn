"""Full-D, row-owned32 preprocessing shared by the paired64 templates.

The two32 halves remain one affine64 update: the lower-left32 score and
inverse blocks are retained. Gate exchange publishes each half's total and
center; prefix correction makes the second half use the exact first-half state.
"""
from cannbotdsl import PIPE, dtypes
from cannbotdsl.lang import vf
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.constexpr import range_constexpr, const_expr
from cannbotdsl.lang.control_flow import range as dsl_range
from cannbotdsl.ops import reg as r
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.ops.sync import (vec_sync_notify, vec_sync_wait, vec_sync_block_arrive, vec_sync_block_wait)


@jit
def normalize_rows(q, k, scratch, rows: int = 32):
    """Reduce full-D locally, evaluate inverse norms in two vector operations."""
    with vf(mode="simd"):
        m, _ = r.update_mask(64, elem_bits=32)
        scalar, _ = r.update_mask(1, elem_bits=32)
        for row in dsl_range(0, rows, 1, unroll=2):
            q0 = r.vcast(r.vload_unpack(q, row * 128, unpack_mode=r.UnpackMode.B16_TO_B32), dtypes.float32, mask=m)
            q1 = r.vcast(r.vload_unpack(q, row * 128 + 64, unpack_mode=r.UnpackMode.B16_TO_B32), dtypes.float32, mask=m)
            k0 = r.vcast(r.vload_unpack(k, row * 128, unpack_mode=r.UnpackMode.B16_TO_B32), dtypes.float32, mask=m)
            k1 = r.vcast(r.vload_unpack(k, row * 128 + 64, unpack_mode=r.UnpackMode.B16_TO_B32), dtypes.float32, mask=m)
            qs = r.vadd(r.vreduce_sum(r.vmul(q0, q0, mask=m), mask=m), r.vreduce_sum(r.vmul(q1, q1, mask=m), mask=m), mask=scalar)
            ks = r.vadd(r.vreduce_sum(r.vmul(k0, k0, mask=m), mask=m), r.vreduce_sum(r.vmul(k1, k1, mask=m), mask=m), mask=scalar)
            r.vstore_first(scratch, row, qs)
            r.vstore_first(scratch, rows + row, ks)
        r.vmem_bar("vst_vld")
        norm_mask, _ = r.update_mask(rows, elem_bits=32)
        one = r.vdups(1.0, dtypes.float32, mask=norm_mask)
        qi = r.vdiv(one, r.vsqrt(r.vadds(r.vload(scratch, 0), 1e-6, mask=norm_mask), mask=norm_mask), mask=norm_mask)
        ki = r.vdiv(one, r.vsqrt(r.vadds(r.vload(scratch, rows), 1e-6, mask=norm_mask), mask=norm_mask), mask=norm_mask)
        r.vstore(scratch, 0, qi, norm_mask)
        r.vstore(scratch, rows, ki, norm_mask)
        r.vmem_bar("vst_vld")
        for row in dsl_range(0, rows, 1, unroll=2):
            qi = r.vload_broadcast(scratch, row)
            ki = r.vload_broadcast(scratch, rows + row)
            for d in range_constexpr(2):
                off = row * 128 + d * 64
                qv = r.vcast(r.vload_unpack(q, off, unpack_mode=r.UnpackMode.B16_TO_B32), dtypes.float32, mask=m)
                kv = r.vcast(r.vload_unpack(k, off, unpack_mode=r.UnpackMode.B16_TO_B32), dtypes.float32, mask=m)
                r.vstore_pack(q, off, r.vcast(r.vmul(qv, qi, mask=m), dtypes.bfloat16, mask=m), m, pack_mode=r.PackMode.B32_TO_B16)
                r.vstore_pack(k, off, r.vcast(r.vmul(kv, ki, mask=m), dtypes.bfloat16, mask=m), m, pack_mode=r.PackMode.B32_TO_B16)
        r.vmem_bar("vst_vld")


@jit
def activate_gate(raw, bias, alpha, bound, valid, cs, outgoing):
    """Two independent64-wide prefix chains advance through only32 rows."""
    with vf(mode="simd"):
        m, _ = r.update_mask(64, elem_bits=32)
        one = r.vdups(1.0, dtypes.float32, mask=m)
        b = r.vdups(bound, dtypes.float32, mask=m)
        neg_a = r.vmuls(r.vexp(r.vload_broadcast(alpha, 0), mask=m), -1.0, mask=m)
        bias0 = r.vload(bias, 0)
        bias1 = r.vload(bias, 64)
        prefix0 = r.vdups(0.0, dtypes.float32, mask=m)
        prefix1 = r.vdups(0.0, dtypes.float32, mask=m)
        for row in dsl_range(0, valid, 1, unroll=2):
            g0 = r.vcast(r.vload_unpack(raw, row * 128, unpack_mode=r.UnpackMode.B16_TO_B32), dtypes.float32, mask=m)
            g1 = r.vcast(r.vload_unpack(raw, row * 128 + 64, unpack_mode=r.UnpackMode.B16_TO_B32), dtypes.float32, mask=m)
            gate0 = r.vdiv(b, r.vadd(one, r.vexp(r.vmul(neg_a, r.vadd(g0, bias0, mask=m), mask=m), mask=m), mask=m), mask=m)
            gate1 = r.vdiv(b, r.vadd(one, r.vexp(r.vmul(neg_a, r.vadd(g1, bias1, mask=m), mask=m), mask=m), mask=m), mask=m)
            prefix0 = r.vadd(prefix0, gate0, mask=m)
            prefix1 = r.vadd(prefix1, gate1, mask=m)
            r.vstore(cs, row * 128, prefix0, m)
            r.vstore(cs, row * 128 + 64, prefix1, m)
        for row in dsl_range(valid, 32, 1, unroll=2):
            r.vstore(cs, row * 128, prefix0, m)
            r.vstore(cs, row * 128 + 64, prefix1, m)
        r.vstore(outgoing, 0, prefix0, m)
        r.vstore(outgoing, 64, prefix1, m)
        r.vmem_bar("vst_vld")
        r.vstore(outgoing, 128, r.vload(cs, 16 * 128), m)
        r.vstore(outgoing, 192, r.vload(cs, 16 * 128 + 64), m)
        r.vstore(outgoing, 256, r.vload(cs, 0), m)
        r.vstore(outgoing, 320, r.vload(cs, 64), m)
        r.vmem_bar("vst_vld")


@jit
def begin_exchange_gate(gm, block, subblock, outgoing, incoming, event_out: int, event_in: int):
    vec_sync_notify(PIPE.V, PIPE.MTE3, event_out)
    vec_sync_wait(PIPE.V, PIPE.MTE3, event_out)
    mem_copy(gm[block, subblock, 0:outgoing.shape[0] * 2, None].reshape((outgoing.shape[0] * 2, 64)), outgoing.reshape((outgoing.shape[0] * 2, 64)))
    vec_sync_block_arrive(PIPE.MTE3, 10, mode=1)
    vec_sync_block_wait(PIPE.MTE2, 10, mode=1)
    mem_copy(incoming.reshape((incoming.shape[0] * 2, 64)), gm[block, 1 - subblock, 0:incoming.shape[0] * 2, None].reshape((incoming.shape[0] * 2, 64)))
    vec_sync_notify(PIPE.MTE2, PIPE.V, event_in)


@jit
def finish_exchange_gate(event_in: int):
    vec_sync_wait(PIPE.MTE2, PIPE.V, event_in)
    vec_sync_block_arrive(PIPE.MTE2, 11, mode=1)
    vec_sync_block_wait(PIPE.MTE3, 11, mode=1)


@jit
def exchange_gate(gm, block, subblock, outgoing, incoming, event_out: int, event_in: int):
    begin_exchange_gate(gm, block, subblock, outgoing, incoming, event_out, event_in)
    finish_exchange_gate(event_in)


@jit
def compute_row_norm_scales(q0, q1, k0, k1, norms):
    with vf(mode="simd"):
        mask, _ = r.update_mask(64, elem_bits=32)
        scalar, _ = r.update_mask(1, elem_bits=32)
        for panel in range_constexpr(2):
            q = q0 if panel == 0 else q1
            k = k0 if panel == 0 else k1
            for row in dsl_range(0, 16, 1, unroll=2):
                qa = r.vcast(r.vload_unpack(q, row * 128, unpack_mode=r.UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                qb = r.vcast(r.vload_unpack(q, row * 128 + 64, unpack_mode=r.UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                ka = r.vcast(r.vload_unpack(k, row * 128, unpack_mode=r.UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                kb = r.vcast(r.vload_unpack(k, row * 128 + 64, unpack_mode=r.UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                qs = r.vadd(r.vreduce_sum(r.vmul(qa, qa, mask=mask), mask=mask), r.vreduce_sum(r.vmul(qb, qb, mask=mask), mask=mask), mask=scalar)
                ks = r.vadd(r.vreduce_sum(r.vmul(ka, ka, mask=mask), mask=mask), r.vreduce_sum(r.vmul(kb, kb, mask=mask), mask=mask), mask=scalar)
                r.vstore_first(norms, panel * 16 + row, qs)
                r.vstore_first(norms, 32 + panel * 16 + row, ks)
        r.vmem_bar("vst_vld")
        norms_mask, _ = r.update_mask(32, elem_bits=32)
        one = r.vdups(1.0, dtypes.float32, mask=norms_mask)
        for kind in range_constexpr(2):
            value = r.vload(norms, kind * 32)
            inv = r.vdiv(one, r.vsqrt(r.vadds(value, 1e-6, mask=norms_mask), mask=norms_mask), mask=norms_mask)
            r.vstore(norms, kind * 32, inv, norms_mask)
        r.vmem_bar("vst_vld")


@jit
def compute_row_norm_scales_cached(q0, q1, k0, k1, norms, qcache, kcache):
    with vf(mode="simd"):
        mask, _ = r.update_mask(64, elem_bits=32)
        scalar, _ = r.update_mask(1, elem_bits=32)
        for panel in range_constexpr(2):
            q = q0 if panel == 0 else q1
            k = k0 if panel == 0 else k1
            for row in dsl_range(0, 16, 1, unroll=2):
                qa = r.vcast(r.vload_unpack(q, row * 128, unpack_mode=r.UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                qb = r.vcast(r.vload_unpack(q, row * 128 + 64, unpack_mode=r.UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                ka = r.vcast(r.vload_unpack(k, row * 128, unpack_mode=r.UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                kb = r.vcast(r.vload_unpack(k, row * 128 + 64, unpack_mode=r.UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                off = (panel * 16 + row) * 128
                r.vstore(qcache, off, qa, mask)
                r.vstore(qcache, off + 64, qb, mask)
                r.vstore(kcache, off, ka, mask)
                r.vstore(kcache, off + 64, kb, mask)
                qs = r.vadd(r.vreduce_sum(r.vmul(qa, qa, mask=mask), mask=mask), r.vreduce_sum(r.vmul(qb, qb, mask=mask), mask=mask), mask=scalar)
                ks = r.vadd(r.vreduce_sum(r.vmul(ka, ka, mask=mask), mask=mask), r.vreduce_sum(r.vmul(kb, kb, mask=mask), mask=mask), mask=scalar)
                r.vstore_first(norms, panel * 16 + row, qs)
                r.vstore_first(norms, 32 + panel * 16 + row, ks)
        r.vmem_bar("vst_vld")
        norms_mask, _ = r.update_mask(32, elem_bits=32)
        one = r.vdups(1.0, dtypes.float32, mask=norms_mask)
        for kind in range_constexpr(2):
            value = r.vload(norms, kind * 32)
            inv = r.vdiv(one, r.vsqrt(r.vadds(value, 1e-6, mask=norms_mask), mask=norms_mask), mask=norms_mask)
            r.vstore(norms, kind * 32, inv, norms_mask)
        r.vmem_bar("vst_vld")


@jit
def compose_gate(cs, outgoing, incoming, refs, total, subblock, per16: bool = False):
    """Convert local prefixes to64-token coordinates and retain exact total."""
    with vf(mode="simd"):
        m, _ = r.update_mask(64, elem_bits=32)
        for d in range_constexpr(2):
            own_total = r.vload(outgoing, d * 64)
            peer_total = r.vload(incoming, d * 64)
            own_center = r.vload(outgoing, 128 + d * 64)
            peer_center = r.vload(incoming, 128 + d * 64)
            front = own_center
            back = r.vadd(own_total, peer_center, mask=m)
            full_total = r.vadd(own_total, peer_total, mask=m)
            if subblock == 1:
                front = peer_center
                back = r.vadd(peer_total, own_center, mask=m)
                full_total = r.vadd(peer_total, own_total, mask=m)
                for row in dsl_range(0, 32, 1, unroll=2):
                    local = r.vload(cs, row * 128 + d * 64)
                    r.vstore(cs, row * 128 + d * 64, r.vadd(peer_total, local, mask=m), m)
            r.vstore(refs, 128 + d * 64, front, m)
            r.vstore(refs, 384 + d * 64, back, m)
            if const_expr(per16):
                own_first = r.vload(outgoing, 256 + d * 64)
                peer_first = r.vload(incoming, 256 + d * 64)
                front0 = own_first
                back0 = r.vadd(own_total, peer_first, mask=m)
                if subblock == 1:
                    front0 = peer_first
                    back0 = r.vadd(peer_total, own_first, mask=m)
                r.vstore(refs, d * 64, front0, m)
                r.vstore(refs, 256 + d * 64, back0, m)
            r.vstore(total, d * 64, full_total, m)
        r.vmem_bar("vst_vld")


@jit
def snapshot_gate_boundaries(outgoing, incoming, refs, total, offset, subblock, per16: bool = False):
    """Save boundary constants only; leave both local32 prefixes unchanged."""
    with vf(mode="simd"):
        m, _ = r.update_mask(64, elem_bits=32)
        zero = r.vdups(0.0, dtypes.float32, mask=m)
        for d in range_constexpr(2):
            own_total = r.vload(outgoing, d * 64)
            peer_total = r.vload(incoming, d * 64)
            own_center = r.vload(outgoing, 128 + d * 64)
            peer_center = r.vload(incoming, 128 + d * 64)
            front = own_center
            back = r.vadd(own_total, peer_center, mask=m)
            full_total = r.vadd(own_total, peer_total, mask=m)
            peer_offset = zero
            if subblock == 1:
                front = peer_center
                back = r.vadd(peer_total, own_center, mask=m)
                full_total = r.vadd(peer_total, own_total, mask=m)
                peer_offset = peer_total
            r.vstore(refs, 128 + d * 64, front, m)
            r.vstore(refs, 384 + d * 64, back, m)
            if per16:
                own_first = r.vload(outgoing, 256 + d * 64)
                peer_first = r.vload(incoming, 256 + d * 64)
                front0 = own_first
                back0 = r.vadd(own_total, peer_first, mask=m)
                if subblock == 1:
                    front0 = peer_first
                    back0 = r.vadd(peer_total, own_first, mask=m)
                r.vstore(refs, d * 64, front0, m)
                r.vstore(refs, 256 + d * 64, back0, m)
            r.vstore(total, d * 64, full_total, m)
            r.vstore(offset, d * 64, peer_offset, m)
        r.vmem_bar("vst_vld")
