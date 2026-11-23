"""Independent AIV0 latent publication / AIV1 front and Dispatch roles.

The caller consumes the actual all-producer Router/Down FIX dependencies.
All counters below are reset by the unchanged baseline initialization before
the two private role chains fork. No mode0 all-AIV join occurs in this module.
"""
from __future__ import annotations

from src.api082_compat import Buffer, mem_copy, reinterpret

from cannbotdsl import CmpOp, dtypes, jit, range_constexpr, range as dsl_range
from cannbotdsl.ops import scalar

from cannbotdsl.ops.sync import PIPE, dci, vec_sync_all, vec_sync_notify, vec_sync_wait
from cannbotdsl.tensor import MemLoc, Tensor
from src.api082_compat import tile_view
from cannbotdsl.types._numeric import Int32, Int64

from src.ep_comm import PROTOCOL_WAIT_POLL_LIMIT, acquire_generation, gm_i32, gm_u8, wait_ep_peer_generation
from src.quantization import mx_quantize_row
from src.routed import DISPATCH_PROTOCOL_FATAL, _compact_expert_indices, _fill_i32, _route_token


@jit
def _front_wait(control, index, target, error):
    acquired = acquire_generation(control.ptr(index), target, PROTOCOL_WAIT_POLL_LIMIT, cmp=CmpOp.GE)
    if not acquired:
        scalar.vec_store_bypass(error.ptr(0), Int32(DISPATCH_PROTOCOL_FATAL))
    return acquired


@jit
def _publish_latent_chunk(ctx, routed, control, error, sequence, *, token, column, cols: int, dispatch):
    """One complete set of MXK32 groups; scale DMA has its exact valid length."""
    src = Buffer(MemLoc.UB, (cols,), dtypes.bfloat16)
    q = Buffer(MemLoc.UB, (cols,), dtypes.float8_e4m3fn)
    # The VF uses full 64-lane amax reads. Extra UB bytes never enter GM DMA.
    scale = Buffer(MemLoc.UB, (32,), dtypes.uint8)
    amax = Buffer(MemLoc.UB, (64,), dtypes.int32)
    mem_copy(src.view(1, cols), routed[token:token + 1, column:column + cols])
    vec_sync_notify(PIPE.MTE2, PIPE.V, 3)
    vec_sync_wait(PIPE.MTE2, PIPE.V, 3)
    mx_quantize_row(q, scale, amax, src, cols)
    vec_sync_notify(PIPE.V, PIPE.MTE3, 3)
    vec_sync_wait(PIPE.V, PIPE.MTE3, 3)
    rank = dispatch.accessor.rank(ctx)
    address = dispatch.accessor.peer_base(ctx, rank) + Int64(dispatch.layout.dispatch_offset) + Int64(token) * dispatch.layout.dispatch_input_stride
    mem_copy(gm_u8(address + Int64(column), cols).view(1, cols), reinterpret(q, dtypes.uint8).view(1, cols))
    scale_bytes = cols // 32
    scale_address = address + Int64(dispatch.config.expert_hidden) + Int64(column // 32)
    # cols512 writes16B; cols1024 writes32B. Never round the tail to32B.
    mem_copy(gm_u8(scale_address, scale_bytes).view(1, scale_bytes), reinterpret(scale, shape=(scale_bytes,)).view(1, scale_bytes))
    vec_sync_notify(PIPE.MTE3, PIPE.S, 4)
    vec_sync_wait(PIPE.MTE3, PIPE.S, 4)
    # No fetch-return assumption: all four producers only perform atomic+1.
    scalar.atomic_add(control.ptr(token * 16), Int32(1))


class WaveDispatchScratch:
    def __init__(self, roles):
        stride = roles.dispatch.layout.dispatch_input_stride
        self.ping = Buffer(MemLoc.UB, (stride,), dtypes.uint8)
        self.pong = Buffer(MemLoc.UB, (stride,), dtypes.uint8)
        # The index loads require a 32-byte aligned destination.
        self.prefix_words = (roles.config.world_size + 7) // 8 * 8
        self.counts_and_indices = Buffer(MemLoc.UB, (self.prefix_words + roles.config.tokens,), dtypes.int32)


class FrontVectorRoles:
    """Full-M64 front helpers; call each method on its designated32 AIVs only."""

    def __init__(self, front, dispatch):
        if front.block_dim != 32 or dispatch.config.expert_hidden != 3584:
            raise ValueError('This isolated front schedule requires32 AIC and latent3584')
        if dispatch.config.tokens != front.tokens:
            raise ValueError('Front/communication token counts differ')
        # Reuse the existing initialized metadata allocation. BS8: first512B
        # are8 token lanes; subsequent16-int lines are independent counters.
        base = dispatch.config.tokens * 16
        capacity = dispatch.config.world_size * dispatch.config.tokens * 16
        if base + 64 > capacity:
            raise ValueError('dispatch_token_done cannot hold token lanes and front counters')
        self.front = front
        self.dispatch = dispatch
        self.config = dispatch.config
        self.workers = front.block_dim
        # Supported EP sizes are powers of two. One probe per binary level
        # strictly bounds every prefix-table index to this topology.
        self.source_search_levels = (self.config.world_size - 1).bit_length()
        self.topk_done = base
        self.route_done = base + 16
        self.finish_done = base + 32
        # An unused word in the finish counter's reset cache line.
        self.expert_m_groups = base + 33
        self.payload_join_ready = base + 48

    @jit
    def topk32(self, bias, logits, weights, ids, control, error, *, worker):
        """AIV1 worker=block; BS8 workers0..7 publish exactly8 outputs."""
        for token in dsl_range(worker, self.front.tokens, self.workers):
            _route_token(self.front, logits, bias, weights, ids, token)
            vec_sync_notify(PIPE.MTE3, PIPE.S, 3)
            vec_sync_wait(PIPE.MTE3, PIPE.S, 3)
            scalar.atomic_add(control.ptr(self.topk_done), Int32(1))

    @jit
    def build_routes32(self, ctx, topk_ids, control, error, sequence, *, worker):
        """AIV1 stable compact records; original algorithm/format,32 senders."""
        topk_ready = _front_wait(control, self.topk_done, Int32(self.config.tokens), error)
        if topk_ready:
            rank = self.dispatch.accessor.rank(ctx)
            items = self.config.tokens * self.config.topk
            ids = Buffer(MemLoc.UB, (items,), dtypes.int32)
            compact = Buffer(MemLoc.UB, (self.dispatch.layout.compact_route_payload_bytes // 4,), dtypes.int32)
            epoch = sequence % 128 + 128
            vec_sync_notify(PIPE.S, PIPE.MTE2, 3)
            vec_sync_wait(PIPE.S, PIPE.MTE2, 3)
            mem_copy(ids, topk_ids.view((items,)))
            vec_sync_notify(PIPE.MTE2, PIPE.V, 3)
            vec_sync_wait(PIPE.MTE2, PIPE.V, 3)
            for expert in dsl_range(worker, self.config.active_experts, self.workers):
                _compact_expert_indices(ids, compact, expert, items)
                vec_sync_all()
                count = compact[0] // 4
                dst = expert // self.config.local_experts
                le = expert % self.config.local_experts
                slot = le * self.config.world_size + rank
                peer = self.dispatch.accessor.peer_base(ctx, dst)
                address = peer + Int64(self.dispatch.layout.compact_routes_offset) + Int64(slot) * self.dispatch.layout.compact_route_stride
                _fill_i32(compact, 1, (epoch - 256) * 16777216 + count)
                vec_sync_all()
                mem_copy(gm_i32(address, self.config.tokens + 1), reinterpret(compact, shape=(self.config.tokens + 1,)))
                vec_sync_all()
        # All32 workers, including an idle sender, contribute exactly once.
        # This is a done count. Consumers additionally check the error flag.
        vec_sync_notify(PIPE.MTE3, PIPE.S, 3)
        vec_sync_wait(PIPE.MTE3, PIPE.S, 3)
        scalar.atomic_add(control.ptr(self.route_done), Int32(1))

    @jit
    def publish_latent_tokens(self, ctx, routed, control, error, sequence, *, worker):
        """Quantize and publish each rank-local token once."""
        hidden = self.config.expert_hidden
        scale_bytes = hidden // 32
        scratch = Buffer(MemLoc.UB, (16896,), dtypes.uint8)
        src = reinterpret(reinterpret(scratch, shape=(2 * hidden,), offset=0), dtypes.bfloat16, shape=(hidden,))
        q = reinterpret(reinterpret(scratch, shape=(hidden,), offset=7168), dtypes.float8_e4m3fn, shape=(hidden,))
        scale = reinterpret(scratch, shape=(scale_bytes,), offset=10752)
        amax = reinterpret(reinterpret(scratch, shape=(4 * scale_bytes,), offset=10880), dtypes.int32, shape=(scale_bytes,))
        rank = self.dispatch.accessor.rank(ctx)
        local = self.dispatch.accessor.peer_base(ctx, rank)
        for token in dsl_range(worker, self.config.tokens, self.workers):
            mem_copy(src, routed[token, None])
            vec_sync_notify(PIPE.MTE2, PIPE.V, 3)
            vec_sync_wait(PIPE.MTE2, PIPE.V, 3)
            mx_quantize_row(q, scale, amax, src, hidden)
            vec_sync_notify(PIPE.V, PIPE.MTE3, 3)
            vec_sync_wait(PIPE.V, PIPE.MTE3, 3)
            address = local + Int64(self.dispatch.layout.dispatch_offset) + Int64(token) * self.dispatch.layout.dispatch_input_stride
            mem_copy(gm_u8(address, hidden), reinterpret(q, dtypes.uint8))
            mem_copy(gm_u8(address + Int64(hidden), scale_bytes), scale)
            vec_sync_notify(PIPE.MTE3, PIPE.S, 4)
            vec_sync_wait(PIPE.MTE3, PIPE.S, 4)
            scalar.vec_store_bypass(control.ptr(token * 16), Int32(1))
            scalar.vec_store_bypass(control.ptr(token * 16 + 8), sequence)

    @jit
    def publish_latent32(self, ctx, routed, control, error, sequence, *, worker):
        """AIV0 worker=block: token×4 chunks occupy all32 workers at BS8."""
        for task in dsl_range(worker, self.config.tokens * 4, self.workers):
            token = task // 4
            chunk = task % 4
            column = chunk * 1024
            if chunk < 3:
                _publish_latent_chunk(ctx, routed, control, error, sequence,
                                      token=token, column=column, cols=1024, dispatch=self.dispatch)
            else:
                _publish_latent_chunk(ctx, routed, control, error, sequence,
                                      token=token, column=column, cols=512, dispatch=self.dispatch)
            if chunk == 0:
                # A fixed owner avoids depending on atomic fetch-return.
                # Other chunks never wait for this token's completion.
                complete = _front_wait(control, token * 16, Int32(4), error)
                if complete:
                    scalar.vec_store_bypass(control.ptr(token * 16 + 8), sequence)

    @jit
    def prepare_dispatch_counts32(self, ctx, groups, source_counts, control, error, sequence, *, worker):
        """Prepare only current-epoch route counts/prefix; no latent/payload read."""
        route_ready = _front_wait(control, self.route_done, Int32(self.workers), error)
        # Prepare only epoch-validated counts/prefix while latent may still
        # be produced. An epoch header does NOT prove indices/payload ready.
        # The original payload join, complete peer handshake, finish32 and B1
        # still gate every route-index and q/scale consumer below.
        if route_ready:
            if scalar.load_bypass(error.ptr(0)) == 0:
                local = self.dispatch.accessor.peer_base(ctx, self.dispatch.accessor.rank(ctx))
                epoch = sequence % 128 + 128
                groups_owned = Int32(0)
                m = self.dispatch.ready_m
                for expert in dsl_range(worker, self.config.local_experts, self.workers):
                    rows = Int32(0)
                    expert_ok = Int32(1)
                    for source in dsl_range(self.config.world_size):
                        slot = expert * self.config.world_size + source
                        ptr = gm_i32(local + Int64(self.dispatch.layout.compact_routes_offset) + Int64(slot) * self.dispatch.layout.compact_route_stride, 1).ptr(0)
                        word = scalar.load_bypass(ptr)
                        attempts = Int32(0)
                        while ((Int64(word) + 4294967296) // 16777216) != epoch and attempts < PROTOCOL_WAIT_POLL_LIMIT:
                            word = scalar.load_bypass(ptr)
                            attempts = attempts + 1
                        if ((Int64(word) + 4294967296) // 16777216) != epoch:
                            scalar.vec_store_bypass(error.ptr(0), Int32(DISPATCH_PROTOCOL_FATAL))
                            expert_ok = Int32(0)
                        count = Int32((Int64(word) + 4294967296) % 16777216)
                        rows = rows + count
                        scalar.vec_store_bypass(source_counts.ptr(slot), rows)
                    if expert_ok != 0:
                        scalar.vec_store_bypass(groups.ptr(expert), rows)
                        groups_owned += (rows + m - 1) // m
                if groups_owned != 0:
                    # The existing finish vote retires this atomic before the
                    # seed or Wave scheduler reads the aggregate.
                    scalar.atomic_add(control.ptr(self.expert_m_groups), groups_owned)
        ready = Int32(0)
        if route_ready:
            ready = Int32(1)
        return ready

    @jit
    def finish_dispatch32(self, ctx, groups, source_counts, control, error, sequence, *, worker, counts_ready):
        """Keep payload/peer handshake, cleanup and final publication after Down."""
        route_ready = counts_ready != 0
        if worker == 0:
            payload_ok = Int32(1)
            for token in dsl_range(self.config.tokens):
                acquired = _front_wait(control, token * 16 + 8, sequence, error)
                if not acquired:
                    payload_ok = Int32(0)
            if payload_ok != 0:
                scalar.vec_store_bypass(control.ptr(self.payload_join_ready), sequence)
        payload_ready = _front_wait(control, self.payload_join_ready, sequence, error)
        local_good = Int32(1)
        if not route_ready:
            local_good = Int32(0)
        if not payload_ready:
            local_good = Int32(0)
        if scalar.load_bypass(error.ptr(0)) != 0:
            local_good = Int32(0)
        if local_good != 0:
            rank = self.dispatch.accessor.rank(ctx)
            local = self.dispatch.accessor.peer_base(ctx, rank)
            epoch = sequence % 128 + 128
            for peer_rank in dsl_range(worker, self.config.world_size, self.workers):
                peer = self.dispatch.accessor.peer_base(ctx, peer_rank)
                scalar.vec_store_bypass(gm_i32(peer + Int64(self.dispatch.layout.route_handshake_offset) + Int64(rank) * 64, 1).ptr(0), sequence)
                seen = wait_ep_peer_generation(
                    gm_i32(local + Int64(self.dispatch.layout.route_handshake_offset) + Int64(peer_rank) * 64, 1).ptr(0),
                    sequence,
                )
                if seen < sequence:
                    scalar.vec_store_bypass(error.ptr(0), Int32(DISPATCH_PROTOCOL_FATAL))
        # Publish bypass-written prefix metadata before its done counter.
        vec_sync_all()
        dci()
        scalar.atomic_add(control.ptr(self.finish_done), Int32(1))
        finished = _front_wait(control, self.finish_done, Int32(self.workers), error)
        good = Int32(1)
        if not finished:
            good = Int32(0)
        if scalar.load_bypass(error.ptr(0)) != 0:
            good = Int32(0)
        if good != 0:
            dci()
            vec_sync_notify(PIPE.S, PIPE.MTE2, 3)
            vec_sync_wait(PIPE.S, PIPE.MTE2, 3)
        else:
            # A Finish_done waiter can time out just as another sees32. Any
            # failed owner clears every group, rather than relying on uniform
            # failure decisions to partition this cleanup. B1 is still kept.
            for failed_expert in dsl_range(self.config.local_experts):
                scalar.vec_store_bypass(groups.ptr(failed_expert), Int32(0))
            dci()
        return good

    @jit
    def dispatch_experts32(self, ctx, views, *, worker):
        """Call only after finish_dispatch32 returned1; no wave plan/table."""
        index = Int32(0)
        owner_cursor = Int32(0)
        for expert in dsl_range(self.config.local_experts):
            rows = views.groups[expert]
            for m0 in dsl_range(0, rows, self.dispatch.ready_m):
                valid_m = min(self.dispatch.ready_m, rows - m0)
                self._pull_expert_routes32(ctx, views.expand_q, views.expand_scale, views.triplets,
                                           views.source_counts, views.dispatch_m_ready,
                                           expert=expert, m0=m0, row_begin=index * self.dispatch.ready_m,
                                           valid_m=valid_m, worker=worker, owner_begin=owner_cursor)
                owner_cursor = owner_cursor + valid_m
                index = index + 1

    @jit
    def _dispatch_group_start(self, groups, expert, expert_row):
        rows = groups[expert]
        while expert_row >= rows and expert + 1 < self.config.local_experts:
            expert = expert + 1
            expert_row = Int32(0)
            rows = groups[expert]
        return expert, expert_row, rows

    @jit
    def dispatch_wave32(self, ep, views, first_group, wave_end, state, *, worker, seed, scratch):
        """Dispatch the whole seed wave or the next expert slice of a steady wave."""
        expert, expert_row, owner_cursor = state
        expert, expert_row, rows = self._dispatch_group_start(views.groups, expert, expert_row)
        end_group = wave_end
        if not seed:
            expert_groups = (rows - expert_row + self.dispatch.ready_m - 1) // self.dispatch.ready_m
            end_group = min(wave_end, first_group + expert_groups)

        # Map padded M groups to the actual continuous row interval.
        end_expert, end_row = expert, expert_row
        row_count = Int32(0)
        for _ in dsl_range(first_group, end_group):
            end_expert, end_row, expert_rows = self._dispatch_group_start(views.groups, end_expert, end_row)
            row_count = row_count + min(self.dispatch.ready_m, expert_rows - end_row)
            end_row = end_row + self.dispatch.ready_m

        # Match CalcDispatchCoreRowRange / GetRotatedBalancedWorkRange.
        logical_owner = (worker + self.workers - owner_cursor % self.workers) % self.workers
        base = row_count // self.workers
        remainder = row_count % self.workers
        owned_begin = logical_owner * base + min(logical_owner, remainder)
        owned_end = (logical_owner + 1) * base + min(logical_owner + 1, remainder)

        if owned_begin < owned_end:
            row_prefix = Int32(0)
            index = first_group
            while index < end_group:
                expert, expert_row, expert_rows = self._dispatch_group_start(views.groups, expert, expert_row)
                groups_left = (expert_rows - expert_row + self.dispatch.ready_m - 1) // self.dispatch.ready_m
                next_index = min(index + groups_left, end_group)
                interval_rows = min(expert_rows - expert_row, (next_index - index) * self.dispatch.ready_m)
                rel_begin = max(0, owned_begin - row_prefix)
                rel_end = min(interval_rows, owned_end - row_prefix)
                if rel_begin < rel_end:
                    self._pull_dispatch_row_range32(
                        ep, views.expand_q, views.expand_scale, views.triplets,
                        views.source_counts, views.dispatch_m_ready,
                        expert=expert, m0=expert_row, row_begin=index * self.dispatch.ready_m,
                        rel_begin=rel_begin, rel_end=rel_end, scratch=scratch,
                    )
                row_prefix = row_prefix + interval_rows
                expert_row = expert_row + (next_index - index) * self.dispatch.ready_m
                index = next_index
        return end_expert, end_row, owner_cursor + row_count, end_group

    @jit
    def _pull_dispatch_row_range32(self, ctx, expand_q, expand_scale, triplets, source_counts, ready_counts,
                                   *, expert, m0, row_begin, rel_begin, rel_end, scratch):
        """Pull one expert interval, then publish its actual rows to every touched M tile."""
        ping, pong = scratch.ping, scratch.pong
        local = self.dispatch.accessor.peer_base(ctx, self.dispatch.accessor.rank(ctx))
        pending_row = Int32(0)
        pending_source = Int32(0)
        pending_flat = Int32(0)
        next_slot = Int32(0)
        has_pending = Int32(0)
        counts = reinterpret(scratch.counts_and_indices, shape=(self.config.world_size,))
        indices = reinterpret(scratch.counts_and_indices, shape=(self.config.tokens,),
                              offset=scratch.prefix_words * 4)
        mem_copy(counts.view(1, self.config.world_size), tile_view(source_counts, (self.config.world_size,), (expert,)).view(1, self.config.world_size))
        vec_sync_notify(PIPE.MTE2, PIPE.S, 3)
        vec_sync_wait(PIPE.MTE2, PIPE.S, 3)
        vec_sync_notify(PIPE.MTE3, PIPE.MTE2, 4)
        vec_sync_notify(PIPE.MTE3, PIPE.MTE2, 5)
        source = Int32(0)
        source_begin = Int32(0)
        source_end = Int32(0)
        segment_start = Int32(0)
        segment_end = Int32(0)
        single_index = Int32(0)
        expert_route_address = Int64(0)
        first_ordinal = m0 + rel_begin
        for level in range_constexpr(self.source_search_levels):
            probe = source + (self.config.world_size >> (level + 1))
            probe_end = counts[probe - 1]
            if first_ordinal >= probe_end:
                source = probe
                source_begin = probe_end
        source_end = counts[source]
        expert_route_address = (
            local + Int64(self.dispatch.layout.compact_routes_offset)
            + Int64(expert * self.config.world_size) * self.dispatch.layout.compact_route_stride
        )
        for rel in dsl_range(rel_begin, rel_end):
            ordinal = m0 + rel
            if ordinal >= segment_end:
                # A repeated prefix means this source has no matching rows.
                while ordinal >= source_end:
                    source = source + Int32(1)
                    source_begin = source_end
                    source_end = counts[source]
                segment_start = Int32(ordinal)
                segment_end = Int32(min(source_end, m0 + rel_end))
                length = segment_end - segment_start
                address = (
                    expert_route_address + Int64(source) * self.dispatch.layout.compact_route_stride
                    + Int64(1 + ordinal - source_begin) * 4
                )
                if length == 1:
                    single_index = scalar.load_bypass(gm_i32(address, 1).ptr(0))
                else:
                    # Retire scalar reads before reuse, then acquire the complete index run.
                    vec_sync_notify(PIPE.S, PIPE.MTE2, 3)
                    vec_sync_wait(PIPE.S, PIPE.MTE2, 3)
                    mem_copy(reinterpret(indices, shape=(length,)), gm_i32(address, length))
                    vec_sync_notify(PIPE.MTE2, PIPE.S, 3)
                    vec_sync_wait(PIPE.MTE2, PIPE.S, 3)
            flat = single_index
            if segment_end - segment_start > 1:
                flat = indices[ordinal - segment_start]
            task = source * self.config.tokens + flat // self.config.topk
            row = row_begin + rel
            if next_slot == 0:
                self.dispatch._pull_dispatch_token(ctx, ping, task, event_id=4)
                if has_pending != 0:
                    self.dispatch._store_expert_token(pong, pending_row, pending_source, pending_flat, expand_q, expand_scale, triplets, ready_counts, event_id=5, publish_ready=False)
                next_slot = Int32(1)
            else:
                self.dispatch._pull_dispatch_token(ctx, pong, task, event_id=5)
                self.dispatch._store_expert_token(ping, pending_row, pending_source, pending_flat, expand_q, expand_scale, triplets, ready_counts, event_id=4, publish_ready=False)
                next_slot = Int32(0)
            pending_row = Int32(row)
            pending_source = source
            pending_flat = flat
            has_pending = Int32(1)
        if has_pending != 0:
            if next_slot == 1:
                self.dispatch._store_expert_token(ping, pending_row, pending_source, pending_flat, expand_q, expand_scale, triplets, ready_counts, event_id=4, publish_ready=False)
            else:
                self.dispatch._store_expert_token(pong, pending_row, pending_source, pending_flat, expand_q, expand_scale, triplets, ready_counts, event_id=5, publish_ready=False)
        vec_sync_wait(PIPE.MTE3, PIPE.MTE2, 4)
        vec_sync_wait(PIPE.MTE3, PIPE.MTE2, 5)
        # Both ping/pong leases above still retire before reuse.
        # Complete every payload write before publishing this worker's
        # row contribution to the same original M-tile counter.
        vec_sync_notify(PIPE.MTE3, PIPE.S, 3)
        vec_sync_wait(PIPE.MTE3, PIPE.S, 3)
        first = rel_begin // self.dispatch.ready_m
        last = (rel_end - 1) // self.dispatch.ready_m
        for m_tile in dsl_range(first, last + 1):
            m_begin = m_tile * self.dispatch.ready_m
            begin = max(rel_begin, m_begin)
            end = min(rel_end, m_begin + self.dispatch.ready_m)
            scalar.atomic_add(ready_counts.ptr((row_begin // self.dispatch.ready_m + m_tile) * 16),
                              Int32(end - begin))

    @jit
    def _pull_expert_routes32(self, ctx, expand_q, expand_scale, triplets, source_counts, ready_counts,
                              *, expert, m0, row_begin, valid_m, worker, owner_begin):
        """Original ping/pong algorithm with32 owners; up to two rows at M64."""
        ping = Buffer(MemLoc.UB, (self.dispatch.layout.dispatch_input_stride,), dtypes.uint8)
        pong = Buffer(MemLoc.UB, (self.dispatch.layout.dispatch_input_stride,), dtypes.uint8)
        local = self.dispatch.accessor.peer_base(ctx, self.dispatch.accessor.rank(ctx))
        pending_row = Int32(0)
        pending_source = Int32(0)
        pending_flat = Int32(0)
        next_slot = Int32(0)
        has_pending = Int32(0)
        first_row = (worker + self.workers - owner_begin % self.workers) % self.workers
        counts = Buffer(MemLoc.UB, (self.config.world_size,), dtypes.int32)
        if first_row < valid_m:
            mem_copy(counts.view(1, self.config.world_size), tile_view(source_counts, (self.config.world_size,), (expert,)).view(1, self.config.world_size))
            vec_sync_notify(PIPE.MTE2, PIPE.S, 3)
            vec_sync_wait(PIPE.MTE2, PIPE.S, 3)
            vec_sync_notify(PIPE.MTE3, PIPE.MTE2, 4)
            vec_sync_notify(PIPE.MTE3, PIPE.MTE2, 5)
            for rel in dsl_range(first_row, valid_m, self.workers):
                ordinal = m0 + rel
                source = Int32(0)
                begin = Int32(0)
                for candidate in range_constexpr(self.config.world_size - 1):
                    end = counts[candidate]
                    if ordinal >= end:
                        source = Int32(candidate + 1)
                        begin = end
                address = local + Int64(self.dispatch.layout.compact_routes_offset) + Int64(
                    expert * self.config.world_size + source) * self.dispatch.layout.compact_route_stride + Int64(1 + ordinal - begin) * 4
                flat = scalar.load_bypass(gm_i32(address, 1).ptr(0))
                task = source * self.config.tokens + flat // self.config.topk
                row = row_begin + rel
                if next_slot == 0:
                    self.dispatch._pull_dispatch_token(ctx, ping, task, event_id=4)
                    if has_pending != 0:
                        self.dispatch._store_expert_token(pong, pending_row, pending_source, pending_flat, expand_q, expand_scale, triplets, ready_counts, event_id=5, publish_ready=False)
                    next_slot = Int32(1)
                else:
                    self.dispatch._pull_dispatch_token(ctx, pong, task, event_id=5)
                    self.dispatch._store_expert_token(ping, pending_row, pending_source, pending_flat, expand_q, expand_scale, triplets, ready_counts, event_id=4, publish_ready=False)
                    next_slot = Int32(0)
                pending_row = Int32(row)
                pending_source = source
                pending_flat = flat
                has_pending = Int32(1)
            if has_pending != 0:
                if next_slot == 1:
                    self.dispatch._store_expert_token(ping, pending_row, pending_source, pending_flat, expand_q, expand_scale, triplets, ready_counts, event_id=4, publish_ready=False)
                else:
                    self.dispatch._store_expert_token(pong, pending_row, pending_source, pending_flat, expand_q, expand_scale, triplets, ready_counts, event_id=5, publish_ready=False)
            vec_sync_wait(PIPE.MTE3, PIPE.MTE2, 4)
            vec_sync_wait(PIPE.MTE3, PIPE.MTE2, 5)
            # Both ping/pong leases above still retire before reuse.
            # Complete every payload write before publishing this worker's
            # row contribution to the same original M-tile counter.
            vec_sync_notify(PIPE.MTE3, PIPE.S, 3)
            vec_sync_wait(PIPE.MTE3, PIPE.S, 3)
            owned_rows = Int32((valid_m - 1 - first_row) // self.workers + 1)
            scalar.atomic_add(ready_counts.ptr(row_begin // self.dispatch.ready_m * 16), owned_rows)
